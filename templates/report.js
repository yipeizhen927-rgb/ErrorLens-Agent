"use strict";
const data = JSON.parse(document.getElementById("report-data").textContent);
const app = document.querySelector("#app");
const tip = document.querySelector("#tip");
const has = (name) => data.sections.includes(name);
const unit = data.unit,
  errorUnit = data.errorUnit;
let rankScroll = 0;
const esc = (v) =>
  String(v).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const dl = (pairs) =>
  '<dl class="record">' +
  pairs
    .map(([k, v]) => "<dt>" + esc(k) + "</dt><dd>" + esc(v) + "</dd>")
    .join("") +
  "</dl>";
function preview(r, e, el) {
  tip.innerHTML =
    "<b>" +
    esc(r.sample_id) +
    "</b>" +
    dl([
      ["实际值", r.actual + unit],
      ["预测值", r.predicted + unit],
      ["预测误差", signed(r.error) + errorUnit],
    ]);
  tip.hidden = false;
  const rect = el.getBoundingClientRect(),
    x = e.clientX ?? rect.left + 100,
    y = e.clientY ?? rect.top;
  tip.style.left =
    Math.max(4, Math.min(innerWidth - tip.offsetWidth - 8, x + 16)) + "px";
  tip.style.top =
    Math.max(4, Math.min(innerHeight - tip.offsetHeight - 8, y + 14)) + "px";
}
function openSource(link) {
  const line = Number(link.dataset.line);
  const record = data.source.find(
    (row) => row.line === line && row.sample_id === link.dataset.id,
  );
  if (!record) return;
  const headers = data.headers;

  const dialog = document.createElement("dialog");
  dialog.id = "original-sheet";
  dialog.setAttribute("aria-labelledby", "source-title");
  dialog.innerHTML = `<div class="viewer-head"><div><h2 id="source-title">${esc(data.filename)}</h2><span class="muted">CSV · ${esc(link.dataset.id)} · 第 ${line} 行 · 按文件物理行计数，含表头，多行记录取末行</span></div><button class="secondary" autofocus>关闭</button></div>
    <div class="sheet-scroll" tabindex="0" aria-label="原始工作表"><table class="sheet-grid"><thead><tr><th></th>${headers.map((_, i) => "<th>" + (i + 1) + "</th>").join("")}</tr>
    <tr><th>1</th>${headers.map((h) => "<th>" + esc(h) + "</th>").join("")}</tr></thead><tbody>
    ${data.source.map((row) => `<tr${row.line === line ? ' class="target-row"' : ""}><th scope="row">${row.line}</th>${headers.map((key) => "<td>" + esc(row.raw[key] ?? "") + "</td>").join("")}</tr>`).join("")}</tbody></table></div>`;
  const returnY = window.scrollY;
  document.body.append(dialog);
  dialog.querySelector("button").onclick = () => dialog.close();
  dialog.onclose = () => {
    dialog.remove();
    link.focus({ preventScroll: true });
    window.scrollTo(0, returnY);
  };
  dialog.showModal();
  const viewport = dialog.querySelector(".sheet-scroll");
  const target = dialog.querySelector(".target-row");
  viewport.scrollTop =
    target.getBoundingClientRect().top -
    viewport.getBoundingClientRect().top -
    (viewport.clientHeight - target.offsetHeight) / 2;
}
function signed(value) {
  return (value > 0 ? "+" : "") + value;
}
const direction = (err) => (err > 0 ? "高估" : err < 0 ? "低估" : "一致");
function nav(name) {
  tip.hidden = true;
  document.body.dataset.page =
    name === "发现异常" ? "analysis" : "verification";
  document.querySelector("#context").textContent = data.target + " / " + name;
}
function section(title, content) {
  return (
    '<section class="panel"><h2>' +
    esc(title) +
    "</h2>" +
    content +
    "</section>"
  );
}
const original = new Map(data.source.map((row) => [row.sample_id, row]));
const records = new Map(data.samples.map((r) => [r.sample_id, r]));
for (const g of data.rankings) {
  for (const r of g.ranking) records.set(r.sample_id, { ...r, eid: g.eid });
}
const overview = document.createElement("div");
const details = document.createElement("div");
app.append(overview, details);
function recordFor(id) {
  const row = original.get(id);
  return (
    records.get(id) || {
      sample_id: id,
      csv_line: row.line,
      actual: row.raw[data.actualCol],
      predicted: row.raw[data.predictedCol],
    }
  );
}
const pvFields = new Map([
  ["irradiance_w_m2", ["辐照度", "W/m²"]],
  ["module_temp_c", ["组件温度", "°C"]],
  ["shade_pct", ["遮阴比例", "%"]],
]);
function fieldName(key) {
  if (key === data.actualCol) return "实际值";
  if (key === data.predictedCol) return "预测值";
  if (key === "sample_id") return "样本编号";
  return pvFields.get(key)?.[0] || key;
}
function fieldUnit(key) {
  if ([data.actualCol, data.predictedCol].includes(key)) return unit;
  return data.featureUnits[key] || pvFields.get(key)?.[1] || "";
}
function sampleLink(id) {
  const row = original.get(id);
  return (
    '<button class="sample-link source-id" data-id="' +
    esc(id) +
    '" data-line="' +
    row.line +
    '">' +
    esc(id) +
    "</button>"
  );
}
function publicText(text) {
  // Strip only validated receipt identifiers; a CSV sample can itself be named E1.
  const clean = text
    .replace(/[（(]E\d+(?:[、，,，\s]+E\d+)*[）)]/g, "")
    .replace(/\bE\d+\b/g, (id) =>
      Object.hasOwn(data.references, id) && !original.has(id) ? "" : id,
    );
  const ids = [...original.keys()]
    .filter((id) => clean.includes(id))
    .sort((a, b) => b.length - a.length);
  if (!ids.length) return esc(clean);
  const pattern = ids
    .map((id) => id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("|");
  return clean
    .split(
      new RegExp("(?<![A-Za-z0-9_])(" + pattern + ")(?![A-Za-z0-9_])", "g"),
    )
    .map((part, i) => (i % 2 ? sampleLink(part) : esc(part)))
    .join("");
}
function groupPanels() {
  if (!has("特征对比")) return "";
  const tables = data.groups
    .map((g) => {
      const rows = Object.entries(g.features)
        .map(([key, f]) => {
          const u = fieldUnit(key);
          return (
            "<tr><td>" +
            esc(fieldName(key)) +
            "</td>" +
            [f.selected_mean, f.other_mean]
              .map((v) => "<td>" + esc(v + " " + u) + "</td>")
              .join("") +
            "<td>" +
            esc(signed(f.difference) + " " + (u === "%" ? "个百分点" : u)) +
            "</td></tr>"
          );
        })
        .join("");
      return (
        '<div class="scroll"><table><thead><tr><th>特征</th><th>入选组均值（' +
        g.selected_count +
        "）</th><th>对照组均值（" +
        g.other_count +
        "）</th><th>均值差</th></tr></thead><tbody>" +
        rows +
        "</tbody></table></div>"
      );
    })
    .join("");
  return section("组间特征对比", tables || "本次未取得分组对比回执。");
}
function inspection(r) {
  if (!has("原始样本")) return "";
  const peers = Object.hasOwn(data.peers, r.sample_id)
    ? data.peers[r.sample_id]
    : {};
  const group = data.groups.find((g) => g.selected_ids.includes(r.sample_id));
  const options = group?.other_ids
    .map((id) => "<option>" + esc(id) + "</option>")
    .join("");
  return section(
    "样本核查与对照",
    (options && !peers.counter_id
      ? '<label>对照组样本　<select id="peer">' + options + "</select></label>"
      : "") + '<div class="scroll" id="peer-table"></div>',
  );
}
function bindInspection(r) {
  const table = details.querySelector("#peer-table");
  if (!table) return;
  const peers = Object.hasOwn(data.peers, r.sample_id)
    ? data.peers[r.sample_id]
    : {};
  const select = details.querySelector("#peer");
  function update() {
    const columns = [
      ["当前样本", r.sample_id],
      ["支持样本", peers.support_id],
      ["对照样本", peers.counter_id || select?.value],
    ].filter(([, id]) => original.has(id));
    const header = columns
      .map(([role, id]) => "<th>" + role + " · " + sampleLink(id) + "</th>")
      .join("");
    const rows = data.headers
      .filter(
        (k) =>
          k !== "sample_id" &&
          (columns.length > 1 ||
            ![data.actualCol, data.predictedCol].includes(k)),
      )
      .map(
        (k) =>
          "<tr><td>" +
          esc(fieldName(k)) +
          (fieldUnit(k) ? "（" + esc(fieldUnit(k)) + "）" : "") +
          "</td>" +
          columns
            .map(
              ([, id]) =>
                "<td>" + esc(original.get(id).raw[k] ?? "—") + "</td>",
            )
            .join("") +
          "</tr>",
      )
      .join("");
    table.innerHTML =
      "<table><thead><tr><th>字段</th>" +
      header +
      "</tr></thead><tbody>" +
      rows +
      "</tbody></table>";
  }
  if (select) select.onchange = update;
  update();
}
function hypothesis(r) {
  if (!has("偏差原因假设")) return "";
  const statement = data.summary["偏差原因假设"] || "";
  const group = data.groups.find((g) => g.selected_ids.includes(r.sample_id));
  const shade = original.get(r.sample_id).raw.shade_pct;
  const baseline = group?.features.shade_pct?.other_mean;
  const relevant =
    shade != null &&
    String(shade).trim() !== "" &&
    Number.isFinite(baseline) &&
    ((r.error > 0 &&
      +shade > baseline &&
      /高遮[阴挡].{0,18}高估/.test(statement)) ||
      (r.error < 0 &&
        +shade < baseline &&
        /低遮[阴挡].{0,18}低估/.test(statement)));
  const body = relevant
    ? sampleLink(r.sample_id) +
      " 的遮阴比例为 " +
      esc(shade) +
      "%，对照组均值为 " +
      esc(baseline) +
      "%，该样本出现" +
      direction(r.error) +
      "。可据此核查模型对遮阴的处理，现有记录尚不能确定原因。"
    : "现有回执未给出可单独归因于该样本的证据。";
  return section("AI 原因假设", "<p>" + body + "</p>");
}
function detail(r) {
  nav("样本详情");
  overview.hidden = true;
  details.hidden = false;
  const row = original.get(r.sample_id);
  const max = Math.max(Math.abs(r.actual), Math.abs(r.predicted), 0.01);
  const bars = [
    ["实际值", r.actual],
    ["预测值", r.predicted],
  ]
    .map(
      ([label, v], i) =>
        '<div class="compare"><div>' +
        label +
        "<b>" +
        esc(v + unit) +
        '</b></div><div class="track"><div class="bar ' +
        (i ? "" : "low") +
        '" style="width:' +
        (Math.abs(v) / max) * 100 +
        '%"></div></div></div>',
    )
    .join("");
  const error =
    r.error == null
      ? "该样本暂无误差回执"
      : direction(r.error) + "　" + signed(r.error) + errorUnit;
  const ids = [
    ...new Set([
      ...data.rankings.flatMap((g) =>
        g.ranking.slice(0, 10).map((x) => x.sample_id),
      ),
      ...data.samples.map((x) => x.sample_id),
    ]),
  ];
  const index = ids.indexOf(r.sample_id);
  const step = (i, label) =>
    ids[i] !== undefined && index >= 0
      ? '<button class="secondary move" data-id="' +
        esc(ids[i]) +
        '">' +
        label +
        "</button>"
      : "";
  details.innerHTML =
    '<div class="backrow"><h1 class="page-title">样本详情</h1><span class="detail-nav">' +
    step(index - 1, "上一个") +
    step(index + 1, "下一个") +
    '<button id="back" class="secondary">← 返回误差排名</button></span></div>' +
    '<p class="intro">' +
    esc(data.filename) +
    " · " +
    sampleLink(r.sample_id) +
    " · CSV 第 " +
    row.line +
    " 行</p>" +
    section(
      "实际值、预测值与误差",
      bars + "<b>预测误差　" + esc(error) + "</b>",
    ) +
    inspection(r) +
    hypothesis(r);
  details
    .querySelectorAll(".move")
    .forEach(
      (button) => (button.onclick = () => detail(recordFor(button.dataset.id))),
    );
  bindInspection(r);
  details.querySelector("#back").onclick = () => {
    nav("发现异常");
    details.hidden = true;
    overview.hidden = false;
    overview.querySelector(".sel .jump")?.focus({ preventScroll: true });
    scrollTo(0, rankScroll);
  };
  scrollTo(0, 0);
}
app.addEventListener("click", (e) => {
  const link = e.target.closest(".source-id");
  if (link) openSource(link);
});
function rank() {
  nav("发现异常");
  let html =
    '<h1 class="page-title">发现异常</h1><p class="intro">' +
    esc(data.filename) +
    " · " +
    esc(data.target) +
    " · " +
    data.total +
    " 个样本</p>";
  if (data.core)
    html += section("核心发现", "<p>" + publicText(data.core) + "</p>");
  if (data.notice) html += "<p>" + esc(data.notice) + "</p>";
  if (data.status !== "completed")
    html += "<p>任务状态：" + esc(data.status) + "</p>";
  for (const g of data.rankings) {
    const top = g.ranking.slice(0, 10);
    const axis = top.reduce((max, r) => Math.max(max, r.abs_error), 0) || 1;
    html +=
      '<section class="panel"><div class="panelhead"><div><h2>预测误差 Top ' +
      top.length +
      '</h2><span class="muted">' +
      "按绝对误差降序 " +
      esc(errorUnit) +
      '</span></div><span class="legend"><span class="orange">● 高估</span>　<span class="green">● 低估</span></span></div>' +
      '<div class="charthead"><span>排名</span><span>样本</span><span class="actual">实际值</span><span class="predicted">预测值</span><div class="axis"><span>−' +
      axis +
      "</span><span>0</span><span>+" +
      axis +
      "</span></div><span>误差</span></div>" +
      top
        .map(
          (r, i) =>
            '<div class="rankrow"><span class="num">' +
            String(i + 1).padStart(2, "0") +
            '</span><span class="identity"><b>' +
            esc(r.sample_id) +
            '</b><button class="jump" data-id="' +
            esc(r.sample_id) +
            '" aria-label="查看样本 ' +
            esc(r.sample_id) +
            '">→</button></span>' +
            '<span class="actual">' +
            r.actual +
            '</span><span class="predicted">' +
            r.predicted +
            '</span><div class="track"><div class="bar ' +
            (r.error < 0 ? "low" : "") +
            '" style="width:' +
            Math.abs(r.error / axis) * 50 +
            '%"></div></div><span class="value">' +
            signed(r.error) +
            "</span></div>",
        )
        .join("") +
      '<p class="muted">误差 = 预测值 − 实际值 · 点击样本行查看详情</p></section>';
  }
  html += groupPanels();
  for (const label of ["样本差值", "进一步核查建议"]) {
    if (has(label) && data.summary[label])
      html += section(label, "<p>" + publicText(data.summary[label]) + "</p>");
  }
  const ranked = new Set(
    data.rankings.flatMap((g) =>
      g.ranking.slice(0, 10).map((r) => r.sample_id),
    ),
  );
  const others = data.samples.filter((r) => !ranked.has(r.sample_id));
  if (others.length)
    html += section(
      "回查样本",
      others
        .map(
          (r) =>
            '<button class="secondary to-detail" data-id="' +
            esc(r.sample_id) +
            '">' +
            esc(r.sample_id) +
            " →</button>",
        )
        .join(" "),
    );
  if (!ranked.size && !others.length && has("原始行与误差核验"))
    html += section(
      "原始记录",
      data.source.map((r) => sampleLink(r.sample_id)).join(" "),
    );
  if (data.extra) html += section("补充要求", "<p>" + esc(data.extra) + "</p>");
  overview.innerHTML = html;
  overview.querySelectorAll(".rankrow").forEach((row) => {
    const record = recordFor(row.querySelector(".jump").dataset.id);
    row.onpointermove = (event) => {
      if (event.pointerType !== "touch") preview(record, event, row);
    };
    row.onpointerleave = () => (tip.hidden = true);
  });
  overview.onclick = (e) => {
    const row = e.target.closest(".rankrow");
    const entry = row?.querySelector(".jump") || e.target.closest(".to-detail");
    if (!entry) return;
    rankScroll = scrollY;
    overview.querySelector(".sel")?.classList.remove("sel");
    row?.classList.add("sel");
    detail(recordFor(entry.dataset.id));
  };
}
rank();
