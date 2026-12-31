import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  PanelLeft,
  SquarePen,
  MessageSquare,
  Paperclip,
  ArrowUp,
  FileSpreadsheet,
  X,
  Download,
  ArrowUpRight,
  SlidersHorizontal,
  ListChecks,
  LoaderCircle,
} from "lucide-react";
import "./style.css";

function Mark({ large = false }) {
  return (
    <svg
      className={large ? "mark large" : "mark"}
      viewBox="0 0 32 32"
      aria-hidden="true"
    >
      <path
        d="M12 5H7a2 2 0 0 0-2 2v5m15-7h5a2 2 0 0 1 2 2v5M5 20v5a2 2 0 0 0 2 2h5m8 0h5a2 2 0 0 0 2-2v-5M10 16h12"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
    </svg>
  );
}
async function api(path, method = "GET", body) {
  const form = body instanceof FormData;
  const res = await fetch("/api/sessions" + path, {
    method,
    headers: body && !form ? { "Content-Type": "application/json" } : {},
    body: form ? body : JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw Error(
      typeof detail.detail === "string"
        ? detail.detail
        : "操作未完成，请刷新后重试。",
    );
  }
  return res.json();
}
function Card({ card, busy, onConfirm, onNew }) {
  const report = card.kind === "report_confirm";
  const blocked = card.precheck?.dataset_status === "incomplete";
  const [choices, setChoices] = useState(report ? card.recommended : []);
  const [extra, setExtra] = useState("");
  const Icon = report ? ListChecks : SlidersHorizontal;
  return (
    <section className="card">
      <h2>
        <Icon size={19} />
        {report ? "确认报告栏目" : blocked ? "数据需要修正" : "选择分析方向"}
      </h2>
      <p>{card.notice || card.question}</p>
      {blocked ? (
        <button className="primary" disabled={busy} onClick={onNew}>
          新建分析并更换 CSV
        </button>
      ) : (
        <fieldset disabled={busy}>
          <div className="options">
            {card.options.map((label) => (
              <label
                key={label}
                className={choices.includes(label) ? "picked" : ""}
              >
                <input
                  type="checkbox"
                  checked={choices.includes(label)}
                  onChange={(e) =>
                    setChoices(
                      e.target.checked
                        ? [...choices, label]
                        : choices.filter((s) => s !== label),
                    )
                  }
                />
                {label}
              </label>
            ))}
          </div>
          <label className="input-label">
            补充{report ? "报告要求" : "分析方向"}
            <span>选填</span>
            <textarea
              rows="2"
              value={extra}
              onChange={(e) => setExtra(e.target.value)}
              placeholder={
                report
                  ? "还有哪些内容需要体现在报告中？"
                  : "写下你想进一步核查的问题…"
              }
            />
          </label>
          {card.error && <p role="alert">{card.error}</p>}
          <button
            className="primary"
            disabled={!choices.length && (report || !extra.trim())}
            onClick={() => onConfirm({ interrupt_id: card.id, choices, extra })}
          >
            {report ? "确认生成报告" : "确认分析"} <ArrowUpRight size={15} />
          </button>
        </fieldset>
      )}
    </section>
  );
}
const empty = {
  id: "",
  filename: null,
  messages: [],
  version: "",
  status: "idle",
};
function App() {
  const [list, setList] = useState([]),
    [state, setState] = useState(empty),
    [text, setText] = useState("");
  const [open, setOpen] = useState(() => innerWidth > 760),
    [busy, setBusy] = useState(true),
    [error, setError] = useState("");
  const [progress, setProgress] = useState(""),
    [pending, setPending] = useState("");
  const file = useRef(),
    end = useRef(),
    active = useRef(""),
    guard = useRef(false);
  async function load(id) {
    active.current = id;
    let s = await api("/" + id);
    while (s.status === "running" && active.current === id) {
      setProgress("分析进行中…");
      await new Promise((r) => setTimeout(r, 650));
      s = await api("/" + id);
    }
    if (active.current === id) {
      setState(s);
      localStorage.setItem("errorlens-thread", id);
    }
    return id;
  }
  async function act(fn, label = "") {
    if (guard.current) return;
    guard.current = true;
    setBusy(true);
    setError("");
    setProgress(label);
    try {
      await fn();
      setList(await api(""));
    } catch (e) {
      setError(e.message);
      if (active.current)
        try {
          await load(active.current);
        } catch {}
    } finally {
      guard.current = false;
      setBusy(false);
      setProgress("");
      setPending("");
    }
  }
  useEffect(() => {
    act(async () => {
      const history = await api("");
      setList(history);
      const id = localStorage.getItem("errorlens-thread");
      if (history.some((s) => s.id === id)) await load(id);
    });
  }, []);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [state.version, state.id, pending]);
  async function fresh(clearDraft = true) {
    const { id } = await api("", "POST");
    await load(id);
    if (clearDraft) setText("");
    if (innerWidth <= 760) setOpen(false);
    return id;
  }
  function select(id) {
    act(async () => {
      await load(id);
      setText("");
      if (innerWidth <= 760) setOpen(false);
    });
  }
  async function upload(f) {
    if (!f) return;
    if (!f.name.toLowerCase().endsWith(".csv")) {
      setError("请选择 CSV 文件。");
      return;
    }
    await act(async () => {
      const id = state.id || (await fresh(false));
      const form = new FormData();
      form.append("file", f);
      const result = await api("/" + id + "/file", "POST", form);
      await load(id);
      if (result.precheck.dataset_status === "incomplete")
        setError(
          result.issues_text +
            "。请修正 CSV 后重新上传，或发送以查看数据检查结果。",
        );
    }, "正在读取 CSV…");
  }
  const paused = !!state.interrupt,
    waiting = state.status === "recoverable";
  function send() {
    if (busy || paused || waiting || !state.filename) return;
    const msg = text.trim() || "帮我分析一下这份数据。";
    act(async () => {
      setPending(msg);
      setState(
        await api("/" + state.id + "/messages", "POST", {
          text: msg,
          version: state.version,
        }),
      );
      setText("");
    }, "正在分析数据…");
  }
  const title =
    state.title && state.title !== "新建分析" ? state.title : "新建分析";
  return (
    <div className={"shell " + (open ? "expanded" : "")}>
      {open && (
        <button
          className="scrim"
          aria-label="关闭侧栏"
          onClick={() => setOpen(false)}
        />
      )}
      <aside inert={!open} aria-label="会话侧栏">
        <div className="brand">
          <Mark />
          ErrorLens
          <button
            className="icon ml-auto"
            title="收起侧栏"
            onClick={() => setOpen(false)}
          >
            <PanelLeft size={17} />
          </button>
        </div>
        <button className="new" disabled={busy} onClick={() => act(fresh)}>
          <SquarePen size={17} />
          新建分析
        </button>
        <h2 className="history-title">历史会话</h2>
        <nav>
          {list.map((s) => (
            <button
              disabled={busy}
              className={state.id === s.id ? "current" : ""}
              key={s.id}
              onClick={() => select(s.id)}
            >
              <MessageSquare size={15} />
              <span>{s.title}</span>
            </button>
          ))}
        </nav>
      </aside>
      <main>
        <header>
          {!open && (
            <button
              className="icon"
              aria-label="展开侧栏"
              onClick={() => setOpen(true)}
            >
              <PanelLeft size={18} />
            </button>
          )}
          <span>{title}</span>
        </header>
        <div className="scroll-area">
          {!state.messages.length && !pending && !paused ? (
            <div className="welcome">
              <div className="hero-mark">
                <Mark large />
              </div>
              <h1>你好，我是 ErrorLens</h1>
              <p>上传预测数据，帮助你定位误差最大的样本并核查原因。</p>
            </div>
          ) : (
            <div className="conversation">
              {[
                ...state.messages,
                ...(pending ? [{ role: "user", text: pending }] : []),
              ].map((m, i) => (
                <article key={i} className={m.role}>
                  {m.role === "assistant" && (
                    <div className="signature">
                      <Mark />
                      ErrorLens
                    </div>
                  )}
                  <div className="bubble">
                    {m.role === "assistant" ? (
                      <Markdown remarkPlugins={[remarkGfm]} skipHtml allowedElements={["p","h1","h2","h3","h4","h5","h6","strong","em","ul","ol","li","table","thead","tbody","tr","td","th","code","pre","br","blockquote","del"]} unwrapDisallowed>
                        {m.text}
                      </Markdown>
                    ) : m.text}
                  </div>
                  {m.generate && (
                    <div className="report-actions">
                      <button
                        className="primary generate"
                        disabled={busy}
                        onClick={() =>
                          act(
                            async () =>
                              setState(
                                await api(
                                  m.generate.slice("/api/sessions".length),
                                  "POST",
                                ),
                              ),
                            "正在生成数据报告…",
                          )
                        }
                      >
                        生成数据报告 <ArrowUpRight size={16} />
                      </button>
                    </div>
                  )}
                  {m.report && (
                    <div className="report-actions">
                      <a
                        className="primary"
                        href={m.report}
                        target="_blank"
                        rel="noreferrer"
                      >
                        查看报告 <ArrowUpRight size={15} />
                      </a>
                      <a href={m.report + "?download=true"}>
                        <Download size={15} />
                        下载 HTML
                      </a>
                    </div>
                  )}
                </article>
              ))}
              {paused && (
                <Card
                  key={state.interrupt.id}
                  card={state.interrupt}
                  busy={busy}
                  onNew={() => act(fresh)}
                  onConfirm={(answer) =>
                    act(
                      async () =>
                        setState(
                          await api("/" + state.id + "/resume", "POST", answer),
                        ),
                      state.interrupt.kind === "clarify"
                        ? "正在收集证据…"
                        : "正在整理分析结论…",
                    )
                  }
                />
              )}
              {waiting && (
                <button
                  className="primary"
                  onClick={() =>
                    act(async () =>
                      setState(await api("/" + state.id + "/continue", "POST")),
                    )
                  }
                >
                  继续上次任务
                </button>
              )}
            </div>
          )}
          <div ref={end} />
        </div>
        <footer>
          <div className="composer-wrap">
            {error && (
              <p className="feedback" role="alert">
                {error}
              </p>
            )}
            {progress && (
              <p className="progress" role="status">
                <LoaderCircle size={15} />
                {progress}
              </p>
            )}
            <div
              className="composer"
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                if (!busy && !paused && !waiting)
                  upload(e.dataTransfer.files[0]);
              }}
            >
              {state.filename && (
                <div className="attachment">
                  <FileSpreadsheet size={16} />
                  {state.filename}
                  {!paused && (
                    <button
                      title="移除文件"
                      disabled={busy || waiting}
                      onClick={() =>
                        act(async () => {
                          await api("/" + state.id + "/file", "DELETE");
                          await load(state.id);
                        })
                      }
                    >
                      <X size={14} />
                    </button>
                  )}
                </div>
              )}
              <textarea
                aria-label="分析需求"
                disabled={busy || paused || waiting}
                rows="2"
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder={
                  paused ? "请在上方卡片中确认…" : "输入你的分析需求…"
                }
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !e.shiftKey &&
                    !e.nativeEvent.isComposing &&
                    e.keyCode !== 229
                  ) {
                    e.preventDefault();
                    send();
                  }
                }}
              />
              <div className="toolbar">
                <input
                  type="file"
                  accept=".csv,text/csv"
                  hidden
                  ref={file}
                  onChange={(e) => {
                    upload(e.target.files[0]);
                    e.target.value = "";
                  }}
                />
                <button
                  disabled={busy || paused || waiting}
                  className="attach-btn"
                  onClick={() => file.current.click()}
                >
                  <Paperclip size={16} />
                  上传 CSV
                </button>
                <button
                  className="send"
                  title={state.filename ? "发送" : "请先上传 CSV"}
                  aria-label="发送"
                  disabled={busy || paused || waiting || !state.filename}
                  onClick={send}
                >
                  <ArrowUp size={19} />
                </button>
              </div>
            </div>
          </div>
        </footer>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
