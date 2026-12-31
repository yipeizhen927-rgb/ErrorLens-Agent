// Run against an isolated local server; this creates one real analysis thread.
import { chromium, expect } from "@playwright/test";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";
import fs from "node:fs";
const root = fileURLToPath(new URL("../../", import.meta.url));
const origin = process.env.TEST_URL || "http://127.0.0.1:8030";
const browser = await chromium.launch({ channel: "chrome" });
const context = await browser.newContext({
  viewport: { width: 1280, height: 820 },
});
const page = await context.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.setDefaultTimeout(180000);
try {
  await page.goto(origin);
  await expect(
    page.getByRole("heading", { name: "你好，我是 ErrorLens" }),
  ).toBeVisible();
  await page
    .locator("input[type=file]")
    .setInputFiles(path.join(root, "demo/simulated_pv.csv"));
  await page.getByRole("button", { name: "发送", exact: true }).click();
  await page.getByRole("heading", { name: "选择分析方向" }).waitFor();
  let choices = page.getByRole("checkbox");
  console.log("Clarification options", await choices.count());
  await choices.nth(0).check({ force: true });
  await choices.nth(1).check({ force: true });
  await page
    .getByLabel("补充分析方向", { exact: false })
    .fill("请回查所选高误差样本的原始行，并比较它们与其余样本的数值特征。");
  await page.getByRole("button", { name: "确认分析", exact: true }).click();
  await page.getByRole("heading", { name: "确认报告栏目" }).waitFor();
  console.log(
    "Report confirmation",
    await page.locator(".card p").first().innerText(),
  );
  await page.reload();
  await page.getByRole("heading", { name: "确认报告栏目" }).waitFor();
  const keep = [
    "误差排名",
    "原始样本",
    "原始行与误差核验",
    "偏差原因假设",
    "进一步核查建议",
  ];
  for (const name of await page.locator(".options label").allTextContents()) {
    const input = page.getByRole("checkbox", { name, exact: true });
    await input.setChecked(keep.includes(name), { force: true });
  }
  await page
    .getByLabel("补充报告要求", { exact: false })
    .fill("请结合原始行号说明核查建议。");
  await page.getByRole("button", { name: "确认生成报告" }).click();
  const create = page.getByRole("button", { name: "生成数据报告" });
  await create.waitFor();
  await expect(page.getByText("主要发现", { exact: false })).toBeVisible();
  await expect(page.getByRole("link", { name: "查看报告" })).toHaveCount(0);
  await page.reload();
  await create.click();
  await page.getByRole("link", { name: "查看报告" }).waitFor();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("link", { name: "下载 HTML" }).click();
  const folder = path.join(root, "test-results");
  fs.mkdirSync(folder, { recursive: true });
  const filename = path.join(folder, "acceptance-report.html");
  await (await downloadPromise).saveAs(filename);
  await context.setOffline(true);
  const report = await context.newPage();
  report.on("pageerror", (e) => errors.push(e.message));
  const network = [];
  report.on("request", (req) => {
    if (/^https?:/.test(req.url())) network.push(req.url());
  });
  await report.goto(pathToFileURL(filename).href);
  const model = await report
    .locator("#report-data")
    .evaluate((el) => JSON.parse(el.textContent));
  expect(model.status).toBe("completed");
  expect([...model.sections].sort()).toEqual([...keep].sort());
  expect(model.groups).toHaveLength(0);
  expect(model.extra).toContain("原始行号");
  const rows = model.rankings[0].ranking;
  expect(rows).toHaveLength(10);
  await expect(report.locator(".rankrow")).toHaveCount(rows.length);
  const row = report.locator(".rankrow").nth(1);
  await expect(row.locator(".jump")).toHaveCSS("opacity", "0");
  await row.hover();
  await expect(row.locator(".jump")).toHaveCSS("opacity", "1");
  await row.locator(".value").click();
  await expect(report.locator(".page-title:visible")).toHaveText("样本详情");
  await report.locator(".intro:visible .source-id").click();
  await expect(report.locator(".target-row")).toContainText(rows[1].sample_id);
  await expect(report.locator(".target-row th")).toHaveText(
    String(rows[1].csv_line),
  );
  await report.getByRole("button", { name: "关闭", exact: true }).click();
  await report
    .getByRole("button", { name: "返回误差排名", exact: false })
    .click();
  await expect(report.locator(".rankrow.sel")).toContainText(rows[1].sample_id);
  expect(network).toEqual([]);
  expect(errors).toEqual([]);
  console.log(
    "Offline passed",
    rows.map((r) => [r.sample_id, r.csv_line, r.error]),
    Object.keys(model.references),
  );
  await context.setOffline(false);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload();
  await page.getByRole("button", { name: "展开侧栏" }).click();
  await page
    .getByRole("button", { name: "新建分析", exact: true })
    .first()
    .click();
  await expect(
    page.getByRole("heading", { name: "你好，我是 ErrorLens" }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
  console.log("Mobile passed");
} finally {
  await browser.close();
}
