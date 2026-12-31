import json
import re
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from tests.mock_model import MockAgent
from server import ROOT, create_app

DEMO = (ROOT / "demo/simulated_pv.csv").read_bytes()


class WebTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.restart()

    def restart(self):
        if hasattr(self, "client"):
            self.client.close()
        self.client = TestClient(create_app(self.tmp.name, MockAgent()))
        self.addCleanup(self.client.close)

    def new(self):
        tid = self.client.post("/api/sessions").json()["id"]
        return "/api/sessions/" + tid

    def upload(self, p, data=DEMO):
        return self.client.post(p + "/file", files={"file": ("simulated_pv.csv", data)})

    def send(self, p, text):
        version = self.client.get(p).json()["version"]
        r = self.client.post(p + "/messages", json={"version": version, "text": text})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def resume(self, p, card, choices, extra=""):
        return self.client.post(
            p + "/resume",
            json={"interrupt_id": card["id"], "choices": choices, "extra": extra},
        )

    def test_upload_isolation_and_delete(self):
        a, b = self.new(), self.new()
        self.assertEqual(self.upload(a).json()["precheck"]["dataset_status"], "ready")
        old = (ROOT / "data/simulated_pv.csv").read_bytes()
        self.assertEqual(
            self.upload(b, old).json()["precheck"]["dataset_status"], "ready"
        )
        self.assertEqual(self.client.delete(a + "/file").status_code, 200)
        self.assertIsNone(self.client.get(a).json()["filename"])
        self.assertEqual(self.client.get(b).json()["filename"], "simulated_pv.csv")

    def test_incomplete_stops_tools(self):
        a = self.new()
        self.upload(a, b"sample_id,actual\nA,\n")
        c = self.send(a, "分析")["interrupt"]
        self.assertIn("predicted", c["question"])
        self.assertIn("2", c["question"])
        response = self.resume(a, c, [], "继续").json()
        self.assertEqual(response["status"], "finished")
        self.assertNotIn("report", response["messages"][-1])

    def test_two_interrupts_checkpoint_and_report(self):
        a, b = self.new(), self.new()
        self.upload(a)
        self.upload(b, DEMO.replace(b"PV", b"XX"))
        c = self.send(a, "帮我分析一下这份数据。")["interrupt"]
        self.assertEqual(self.client.delete(a + "/file").status_code, 409)
        selected = c["options"][:2]
        self.restart()
        self.assertEqual(self.client.get(a).json()["interrupt"]["id"], c["id"])
        s = self.resume(a, c, selected, "同时回查原始样本").json()
        self.assertEqual(s["interrupt"]["kind"], "report_confirm")
        self.assertIn(
            "\n".join([*selected, "同时回查原始样本"]),
            [m["text"] for m in s["messages"]],
        )
        self.assertEqual(self.resume(a, c, selected).status_code, 409)
        choices = ["误差排名", "原始样本", "原始行与误差核验"]
        done = self.resume(a, s["interrupt"], choices, "记录图表要求").json()
        self.assertEqual(done["status"], "analyzed")
        url = done["messages"][-1]["generate"]
        self.assertIn("主要发现", done["messages"][-1]["text"])
        self.restart()
        self.assertEqual(self.client.get(a).json()["status"], "analyzed")
        self.assertEqual(self.client.get(url).status_code, 404)
        done = self.client.post(url).json()
        self.assertEqual(done["status"], "ready")
        url = done["messages"][-1]["report"]
        page = self.client.get(url).text
        raw = re.search(
            '<script type="application/json" id="report-data">(.*?)</script>',
            page,
            re.S,
        )[1]
        data = json.loads(raw)
        self.assertEqual(data["sections"], choices)
        self.assertFalse(data["groups"])
        self.assertEqual(data["extra"], "记录图表要求")
        ranking = data["rankings"][0]
        self.assertEqual(ranking["eid"], "E1")
        for row in ranking["ranking"]:
            line = DEMO.decode().splitlines()[row["csv_line"] - 1].split(",")
            self.assertEqual(
                [row["sample_id"], row["actual"], row["predicted"]],
                [line[0], float(line[1]), float(line[2])],
            )
            source = next(s for s in data["source"] if s["line"] == row["csv_line"])
            self.assertEqual(source["raw"]["actual"], line[1])
            self.assertAlmostEqual(row["error"], float(line[2]) - float(line[1]))
        self.assertIn(
            "attachment",
            self.client.get(url + "?download=true").headers["content-disposition"],
        )
        self.assertEqual(self.client.get(url.replace(a, b)).status_code, 404)
        self.assertEqual(self.client.get(b).json()["status"], "idle")
        other = self.send(b, "找出前 3 个并回查")
        other_done = self.resume(b, other["interrupt"], ["误差排名"]).json()
        other_done = self.client.post(other_done["messages"][-1]["generate"]).json()
        other_page = self.client.get(other_done["messages"][-1]["report"]).text
        self.assertIn('"sample_id": "XX', other_page)
        self.assertNotIn('"sample_id": "PV', other_page)
        self.restart()
        self.assertEqual(self.client.get(url).text, page)
        again = self.send(a, "找出前 2 个")
        self.assertTrue(any(m.get("report") == url for m in again["messages"]))

    def test_stale_message_cannot_replace_active_interrupt(self):
        p = self.new()
        self.upload(p)
        card = self.send(p, "帮我分析一下这份数据。")["interrupt"]
        stale = self.client.post(
            p + "/messages", json={"version": "", "text": "新请求"}
        )
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(self.client.get(p).json()["interrupt"]["id"], card["id"])
        self.assertEqual(self.resume(p, card, ["越界选项"]).status_code, 422)

    def test_upload_diagnostics_and_same_name_attachments(self):
        p = self.new()
        invalid = self.upload(p, b"sample_id,actual,predicted\nA,1,no\n")
        self.assertIn("predicted", invalid.json()["issues_text"])
        self.assertIn("2", invalid.json()["issues_text"])
        rejected = self.client.post(p + "/file", files={"file": ("bad.xlsx", DEMO)})
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(self.client.get(p).json()["filename"], "simulated_pv.csv")

    def test_rank_only_html_keeps_source_and_omits_unselected_sections(self):
        p = self.new()
        self.upload(p)
        card = self.send(p, "找出误差最大的 3 个样本并回查")["interrupt"]
        result = self.resume(p, card, ["误差排名"], "请精简呈现。").json()
        result = self.client.post(result["messages"][-1]["generate"]).json()
        html = self.client.get(result["messages"][-1]["report"]).text
        data = json.loads(re.search(r'id="report-data">(.*?)</script>', html, re.S)[1])
        self.assertEqual(data["extra"], "请精简呈现。")
        self.assertEqual(data["rankings"][0]["top_k"], 3)
        self.assertEqual(data["sections"], ["误差排名"])
        self.assertEqual(len(data["source"]), data["total"])
        for key in ("samples", "groups", "summary"):
            self.assertFalse(data[key])

    def test_deferred_report_uses_original_snapshot_after_new_upload(self):
        p = self.new()
        data = b'sample_id,actual,predicted,notes\nA,1,1,"long\ntext"\n\nB,2,12,</script>\nC,2,1,ok\n'
        self.upload(p, data)
        card = self.send(p, "找出前 2 个并回查")["interrupt"]
        result = self.resume(p, card, ["误差排名", "原始样本"]).json()
        url = result["messages"][-1]["generate"]
        self.assertEqual(self.client.get(url).status_code, 404)
        self.upload(p, DEMO)
        self.send(p, "帮我分析一下这份数据。")
        self.restart()
        self.assertEqual(self.client.post(url).status_code, 200)
        self.assertEqual(self.client.post(url).status_code, 200)
        self.assertEqual(self.client.get(p).json()["status"], "paused")
        html = self.client.get(url).text
        payload = json.loads(
            re.search(r'id="report-data">(.*?)</script>', html, re.S)[1]
        )
        self.assertEqual([r["line"] for r in payload["source"]], [3, 5, 6])
        self.assertEqual(payload["source"][1]["raw"]["notes"], "</script>")
        self.assertEqual(payload["rankings"][0]["ranking"][0]["csv_line"], 5)
        self.assertNotIn("PV04", html)
        self.assertEqual(self.client.post(url.replace(p, self.new())).status_code, 404)
