const $ = (id) => document.getElementById(id);
const api = document.querySelector('meta[name="vsa-api"]').content;
const locale = new Intl.NumberFormat("zh-CN");
let bundle;
let activeRequest;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function status(message = "", error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
  $("status").hidden = !message;
}

function renderTable(record) {
  const head = node("thead");
  const header = node("tr");
  for (const name of record.columns) {
    const column = node("th", name);
    column.scope = "col";
    header.append(column);
  }
  head.append(header);
  const body = node("tbody");
  for (const row of record.rows) {
    const line = node("tr");
    for (const value of row) line.append(node("td", value ?? "NULL"));
    body.append(line);
  }
  $("results").replaceChildren(head, body);
  $("results").hidden = !record.columns.length;
  $("row-label").textContent = record.row_count == null
    ? "没有可用的执行结果"
    : `SQLite 实际执行返回 ${locale.format(record.row_count)} 行${record.row_count > record.rows.length ? " · 显示前 20 行" : ""}`;
}

function svgBar(support, total, color) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 100 8");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  svg.classList.add("bar");
  for (const [width, fill] of [[100, "#edf1ed"], [100 * support / total, color]]) {
    const rect = document.createElementNS(svg.namespaceURI, "rect");
    rect.setAttribute("width", width);
    rect.setAttribute("height", 8);
    rect.setAttribute("rx", 2);
    rect.setAttribute("fill", fill);
    svg.append(rect);
  }
  return svg;
}

function invalidReason(sample) {
  return sample.invalid_reason || (sample.step_limit ? "达到步数上限" : "执行失败");
}

function renderSamples(record) {
  const {consistency, samples, groups} = record;
  $("sample-caption").textContent = `有效采样 ${consistency.valid}/${consistency.total} · 按 SQL 执行结果归组投票`;
  const rows = groups.map((group) => ({
    label: `结果组 ${group.id}${group.winner ? " · 胜出" : ""}${group.empty ? " · 空结果" : ""}`,
    support: group.support,
    preview: group.rows[0]?.map((value) => value ?? "NULL").join(" · "),
    color: group.empty ? "#9b661e" : group.winner ? "#27634d" : "#819d8d",
  }));
  for (const label of ["执行失败", "达到步数上限", "执行超时", "结果过大"]) {
    const count = samples.filter((sample) => !sample.valid && invalidReason(sample) === label).length;
    if (count) rows.push({label, support: count, color: "#a35743", invalid: true});
  }
  $("groups").replaceChildren(...rows.map(({label, support, preview, color, invalid}) => {
    const row = node("div", null, "group");
    const description = node("span", label);
    if (preview != null) {
      const summary = preview.length > 96 ? preview.slice(0, 96) + "…" : preview;
      const firstRow = node("small", summary, "group-preview metadata mono");
      firstRow.title = summary;
      description.append(firstRow);
    }
    const count = invalid ? `${support} 个` : `${support} 票`;
    row.append(description, svgBar(support, consistency.total, color), node("span", count, "mono"));
    return row;
  }));
  $("samples").replaceChildren(...samples.map((sample) => {
    const details = node("details");
    const group = groups.find((candidate) => candidate.samples.includes(sample.sample));
    const label = group ? `结果组 ${group.id} · ${group.support} 票`
      : invalidReason(sample);
    details.append(node("summary", `样本 ${sample.sample} · ${label}`), node("pre", sample.sql || "未提交 SQL"));
    return details;
  }));
}

function renderTimeline(record) {
  const steps = record.timeline.filter((step) => step.sample === record.selected_sample);
  const selection = record.consistency.support ? "展示胜出样本" : "展示首个样本";
  $("trace-meta").textContent = `${selection}（样本 ${record.selected_sample}）· 5 次采样共触发守卫 ${record.guard_hits} 次`;
  $("timeline").replaceChildren(...steps.map((step) => {
    const item = node("li", null, step.guard_hit ? "hit" : "");
    const details = node("details");
    const label = step.tool + (step.guard_hit ? " · 触发 JOIN 扇出守卫" : "") + (step.forced_submit ? " · 末步强制提交" : "");
    const summary = node("summary");
    summary.append(node("span", `第 ${step.step} 步`, "step-number"), node("code", label));
    details.append(summary, node("pre", `参数\n${step.arguments || "—"}\n\n返回摘要\n${step.result}`));
    item.append(details);
    return item;
  }));
  if (!steps.length) $("timeline").append(node("li", "选中样本没有工具调用记录。"));
  $("timeline").scrollTop = 0;
}

function render(record) {
  $("answer").hidden = $("audit").hidden = false;
  $("answer").dataset.caseId = record.id ?? "";
  $("case-meta").textContent = [record.id == null ? "" : `#${record.id}`, record.db_id, record.difficulty].filter(Boolean).join(" · ");
  $("question").textContent = record.question;
  $("evidence").hidden = !record.evidence;
  $("evidence").open = $("sample-detail").open = false;
  $("evidence").querySelector("p").textContent = record.evidence || "";
  const review = record.decision === "needs_review";
  $("decision-box").classList.toggle("review", review);
  $("decision").textContent = review ? "转人工复核" : "自动放行（直接返回）";
  $("support").textContent = `${record.consistency.support}/${record.consistency.total} 票`;
  $("correct").hidden = typeof record.correct !== "boolean";
  $("correct").classList.toggle("wrong", record.correct === false);
  $("correct").textContent = record.correct ? "离线答案核对：正确" : "离线答案核对：错误";
  $("reasons").replaceChildren(...record.reasons.map((reason) => node("li", reason)));
  $("copy-sql").disabled = !record.sql;
  $("copy-sql").textContent = "复制 SQL";
  $("sql").textContent = record.sql || "未提交 SQL";
  $("usage").textContent = `5 次采样合计：输入 ${locale.format(record.prompt_tokens)} token · 输出 ${locale.format(record.completion_tokens)} token · 并发耗时 ${record.elapsed_s.toFixed(2)} 秒`;
  renderTable(record);
  renderSamples(record);
  renderTimeline(record);
}

function renderMetrics(metrics) {
  const percent = (value) => `${value.toFixed(2)}%`;
  const entries = [
    ["单轮提示基线", percent(metrics.baseline_ex)],
    ["单次运行（旧版）", percent(metrics.old_greedy_ex)],
    ["单次运行（新版：结构骨架 + 末步强制提交）", percent(metrics.greedy_ex)],
    ["5 次投票", percent(metrics.vote_ex)],
    ["一致性判别 AUC", metrics.auc.toFixed(4)],
    ["0.80 阈值转人工率", percent(metrics.review_rate)],
    ["自动放行题准确率", percent(metrics.retained_ex)],
  ];
  $("metrics").replaceChildren(...entries.map(([label, value]) => {
    const item = node("div");
    item.append(node("dt", label), node("dd", value));
    return item;
  }));
  $("savings").textContent = `早停策略（离线回放）：节省 ${metrics.sample_savings}% 采样、${metrics.token_savings}% token，${metrics.matching_winners}/${metrics.count} 题胜出样本完全一致。`;
  $("metrics-panel").hidden = false;
}

async function request(question, dbId, online, signal) {
  const response = await fetch(`${api}/api/ask${online ? "?online=true" : ""}`, {
    method: "POST", signal, headers: {"Content-Type": "application/json"},
    body: JSON.stringify({question, db_id: dbId}),
  });
  if (!response.ok) {
    const body = await response.json();
    throw new Error(typeof body.detail === "string" ? body.detail : "请求失败。");
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  const record = {timeline: [], samples: []};
  let buffer = "";
  let complete = false;
  try {
    while (!complete) {
      const {done, value} = await reader.read();
      if (done) break;
      const frames = (buffer + value).split("\n\n");
      buffer = frames.pop();
      for (const frame of frames) {
        const [event, data] = frame.split("\n");
        const name = event.slice(7);
        const payload = JSON.parse(data.slice(6));
        if (name === "error") throw new Error(payload.message);
        if (name === "step") {
          record.timeline.push(payload);
        } else if (name === "sample_done") {
          record.samples.push(payload);
          if (online) status(`已完成 ${record.samples.length}/5 次采样…`);
        } else {
          Object.assign(record, payload);
          if (name === "done") complete = true;
        }
      }
    }
  } finally {
    await reader.cancel();
  }
  if (!complete) throw new Error("结果流已中断。");
  record.samples.sort((left, right) => left.sample - right.sample);
  return record;
}

function setMode(online) {
  activeRequest?.abort();
  $("online-panel").hidden = !online;
  $("replay-mode").setAttribute("aria-pressed", !online);
  $("online-mode").setAttribute("aria-pressed", online);
  $("answer").hidden = $("audit").hidden = true;
  status();
  if (online && !bundle.online_configured) {
    status("在线模式不可用。服务端尚未设置 VSA_VLLM_BASE_URL。", true);
  } else if (online && !bundle.online_databases.length) {
    status("在线模式不可用。本地未准备 SQLite 数据库。", true);
  }
}

async function showCase(record) {
  setMode(false);
  for (const button of $("case-list").children) {
    button.setAttribute("aria-current", +button.dataset.caseId === record.id);
  }
  if (!api) {
    render(record);
    return;
  }
  const controller = new AbortController();
  activeRequest = controller;
  try {
    const replay = await request(record.question, record.db_id, false, controller.signal);
    if (!controller.signal.aborted) render(replay);
  } catch (error) {
    if (!controller.signal.aborted) status(error.message, true);
  }
}

async function start() {
  const response = await fetch(api ? `${api}/api/cases` : "./data/cases.json");
  if (!response.ok) throw new Error("无法读取回放数据。");
  bundle = await response.json();
  $("metadata").textContent = `${bundle.model} · ${bundle.dataset} · 录制于 ${bundle.recorded_on}`;
  $("online-mode").hidden = !api;
  for (const dbId of bundle.online_databases || []) {
    $("database").append(new Option(dbId, dbId));
  }
  $("ask").disabled = !bundle.online_configured || !bundle.online_databases?.length;
  for (const record of bundle.cases) {
    const button = node("button", null, "case");
    button.type = "button";
    button.id = record.id;
    button.dataset.caseId = record.id;
    button.append(node("strong", record.label), node("small", `#${record.id} · ${record.db_id}`, "metadata mono"));
    button.addEventListener("click", () => showCase(record));
    $("case-list").append(button);
  }
  renderMetrics(bundle.metrics);
  $("online-mode").addEventListener("click", () => {
    setMode(true);
    for (const button of $("case-list").children) button.removeAttribute("aria-current");
  });
  $("replay-mode").addEventListener("click", () => showCase(bundle.cases[0]));
  const counterexample = bundle.cases.find((record) => record.id === 59);
  $("counterexample").addEventListener("click", () => showCase(counterexample));
  await showCase(location.hash === "#59" ? counterexample : bundle.cases[0]);
}

$("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question-input").value.trim();
  if (!question || $("ask").disabled) return;
  setMode(true);
  const controller = new AbortController();
  activeRequest = controller;
  $("ask").disabled = true;
  status("正在并发运行 5 次采样…");
  try {
    const record = await request(question, $("database").value, true, controller.signal);
    if (!controller.signal.aborted) {
      render(record);
      status();
    }
  } catch (error) {
    if (!controller.signal.aborted) status(error.message, true);
  } finally {
    $("ask").disabled = !bundle.online_configured || !bundle.online_databases.length;
  }
});

$("copy-sql").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("sql").textContent);
    $("copy-sql").textContent = "已复制";
  } catch {
    $("copy-sql").textContent = "请手动复制";
  }
});

start().catch((error) => status(error.message, true));
