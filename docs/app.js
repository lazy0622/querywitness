const $ = (id) => document.getElementById(id);
const api = document.querySelector('meta[name="vsa-api"]').content;
const locale = new Intl.NumberFormat("zh-CN");
let bundle;
let activeRequest;
let sessionId;
let reviewerToken = "";
let section = "business";
const businessDb = "cn_ecommerce";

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
  $("samples-heading").textContent = samples.length + " 次采样投票";
  const savings = record.early_stop_saved ? " · 早停节省 " + record.early_stop_saved + " 次采样" : "";
  $("sample-caption").textContent = `有效采样 ${consistency.valid}/${consistency.total} · 按 SQL 执行结果归组投票${savings}`;
  const rows = groups.map((group) => ({
    label: `结果组 ${group.id}${group.winner ? (group.support > 1 ? " · 胜出" : " · 展示样本") : ""}${group.empty ? " · 空结果" : ""}`,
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
  $("trace-meta").textContent = `${selection}（样本 ${record.selected_sample}）· ${record.samples.length} 次采样共触发守卫 ${record.guard_hits} 次`;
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

function metricDetails(metric) {
  const details = node("details");
  details.append(
    node("summary", metric.category + "｜" + metric.name + "（识别词：" + metric.term + "）"),
    node("p", "业务定义：" + metric.definition), node("p", "查库约束：" + metric.sql_hint),
  );
  return details;
}

function renderMetricContext(context, record) {
  const card = $("metric-context");
  card.hidden = !context;
  card.replaceChildren();
  if (!context) return;
  card.className = "metric-context " + (context.metric_limit || context.out_of_range?.length ? "conflict" : context.status);
  const title = context.metric_limit ? "指标过多，请拆分问题"
    : {matched: "已对齐业务口径", conflict: "口径有歧义，需先确认", none: "未匹配到预置口径"}[context.status];
  const coverage = context.coverage ? ` · 数据覆盖 ${context.coverage.start} 至 ${context.coverage.end}` : "";
  card.append(node("h3", title), node("p", "口径版本 " + context.version + coverage, "metadata"));
  if (context.out_of_range?.length) {
    card.append(node("p", `所问时间（${context.out_of_range.join("、")}）超出当前数据范围，未执行查库`, "metric-range"));
  }
  if (context.status === "matched") {
    card.append(...context.matched.map((metric, index) => {
      const details = metricDetails(metric);
      details.open = index === 0;
      return details;
    }));
  } else if (context.status === "conflict" && !context.metric_limit) {
    const options = node("div", null, "metric-options");
    const links = node("div", null, "metric-links");
    for (const metric of context.candidates) {
      const details = metricDetails(metric);
      details.open = true;
      const item = node("article");
      item.append(details);
      options.append(item);
      if (record.online) {
        const term = context.conflicts.length > 1 ? metric.term + " · " : "";
        const button = node("button", "选这个口径继续 · " + term + metric.name);
        button.type = "button";
        button.disabled = Boolean(record.pending);
        button.addEventListener("click", () => askOnline(record.question, record.db_id, metric.id));
        links.append(button);
        continue;
      }
      const caseId = {gmv: "business-1", net_sales: "business-2"}[metric.id];
      if (!caseId) continue;
      const target = bundle.business_cases.find((record) => record.id === caseId);
      const button = node("button", "对照查看「" + metric.name + "」案例");
      button.type = "button";
      button.disabled = !target;
      if (target) button.addEventListener("click", () => showSection("business", target));
      else button.title = "该口径对应案例暂未录制";
      links.append(button);
    }
    card.append(options, links);
  } else if (!context.metric_limit) {
    card.append(node("p", context.rules.length
      ? "未匹配到预置指标，仍套用默认规则，由 5 次采样投票把关。"
      : "未匹配到预置指标，本题按问题要求不过滤测试账号，由 5 次采样投票把关。"));
  }
  if (context.suggestions?.length) {
    card.append(node("p", "可能相关的口径：" + context.suggestions.map((item) => item.name).join("、"), "metadata"));
  }
  if (context.rules.length) {
    const rules = node("details");
    rules.append(node("summary", `默认规则（${context.rules.length} 条）`), ...context.rules.map((rule) => node("p", rule)));
    card.append(rules);
  }
}

function renderQuestion(record) {
  $("answer").hidden = false;
  $("answer").dataset.caseId = record.id ?? "";
  const businessIndex = (bundle.business_cases || []).indexOf(record);
  $("case-meta").textContent = businessIndex >= 0
    ? `案例 ${businessIndex + 1}/${bundle.business_cases.length} · 合成电商库`
    : [record.id == null ? "" : `#${record.id}`, record.db_id, record.difficulty].filter(Boolean).join(" · ");
  $("question").textContent = record.question;
  const lang = record.metric_context || record.db_id === businessDb ? "zh-CN" : "en";
  $("question").lang = $("evidence").querySelector("p").lang = lang;
  $("evidence").hidden = !record.evidence;
  $("evidence").open = $("sample-detail").open = false;
  $("evidence").querySelector("p").textContent = record.evidence || "";
  renderMetricContext(record.metric_context, record);
}

function render(record) {
  renderQuestion(record);
  const context = record.metric_context;
  const conflict = context?.status === "conflict" || Boolean(context?.out_of_range?.length || context?.metric_limit);
  $("audit").hidden = $("support").hidden = $("result-content").hidden = conflict;
  $("conflict-note").hidden = !conflict || Boolean(context?.metric_limit);
  $("answer").classList.toggle("paused", conflict);
  $("conflict-note").textContent = context?.status === "conflict"
    ? (record.online ? "已暂停查库，请在上方选择口径继续。"
      : "已在生成 SQL 和查库前暂停（0 次采样）。可点上方按钮对照查看两种口径各自的回放案例。")
    : "已在生成 SQL 和查库前暂停（0 次采样），避免对没有数据的月份返回误导性的 0 或空表。";
  $("decision-box").hidden = false;
  const review = record.decision === "needs_review";
  $("decision-box").classList.toggle("review", review);
  $("decision").textContent = context?.metric_limit ? "已暂停 · 指标过多"
    : context?.status === "conflict" ? "已暂停 · 待确认口径"
    : conflict ? "已暂停 · 超出数据时间范围" : review ? "转人工复核" : "自动放行 · 直接返回";
  $("support").textContent = `${record.consistency.support}/${record.consistency.total} 票`;
  $("correct").hidden = typeof record.correct !== "boolean";
  $("correct").classList.toggle("wrong", record.correct === false);
  $("correct").textContent = record.correct ? "离线答案核对：正确" : "离线答案核对：错误";
  $("reasons").replaceChildren(...record.reasons.map((reason) => node("li", reason)));
  renderReview(record);
  if (conflict) return;
  $("copy-sql").disabled = !record.sql;
  $("copy-sql").textContent = "复制 SQL";
  $("sql").textContent = record.sql || "未提交 SQL";
  $("usage").textContent = `${record.samples.length} 次采样合计：输入 ${locale.format(record.prompt_tokens)} token · 输出 ${locale.format(record.completion_tokens)} token · 并发耗时 ${record.elapsed_s.toFixed(2)} 秒`;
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

function renderReview(record) {
  const controls = $("review-actions");
  controls.replaceChildren();
  controls.hidden = !bundle.reviewer_enabled || !record.online || !record.review_id;
  if (controls.hidden) return;
  const tokenInput = node("input");
  tokenInput.type = "password";
  tokenInput.autocomplete = "off";
  tokenInput.placeholder = "审核人令牌";
  tokenInput.setAttribute("aria-label", "审核人令牌");
  tokenInput.hidden = Boolean(reviewerToken);
  const message = node("span", "", "metadata");
  message.setAttribute("role", "status");
  const actions = [["approve", "采纳", "已采纳"], ["reject", "驳回", "已驳回"]];
  const buttons = actions.map(([action, label, confirmed]) => {
    const button = node("button", label);
    button.type = "button";
    button.addEventListener("click", async () => {
      const supplied = tokenInput.value || reviewerToken;
      if (!supplied) {
        message.textContent = "请输入审核人令牌。";
        tokenInput.focus();
        return;
      }
      tokenInput.value = "";
      buttons.forEach((item) => { item.disabled = true; });
      try {
        const response = await fetch(api + "/api/reviews/" + record.review_id + "/" + action, {
          method: "POST", headers: {"X-Reviewer-Token": supplied},
        });
        if (response.ok || response.status === 409) {
          reviewerToken = supplied;
          tokenInput.hidden = true;
          message.textContent = response.ok ? confirmed : "该复核项已处理。";
        } else if (response.status === 403) {
          reviewerToken = "";
          tokenInput.hidden = false;
          tokenInput.focus();
          throw new Error("审核人令牌无效或服务端未启用审核。");
        } else {
          throw new Error("操作失败，请重试。");
        }
      } catch (error) {
        message.textContent = error.message;
        buttons.forEach((item) => { item.disabled = false; });
      }
    });
    return button;
  });
  controls.append(tokenInput, ...buttons, message);
}

async function request(question, dbId, online, signal, metricId) {
  if (online && !sessionId) {
    const created = await fetch(api + "/api/sessions", {method: "POST", signal});
    if (!created.ok) throw new Error("无法创建问数会话。");
    sessionId = (await created.json()).session_id;
  }
  const endpoint = online ? "/api/sessions/" + sessionId + "/ask" : "/api/ask";
  const response = await fetch(api + endpoint, {
    method: "POST", signal, headers: {"Content-Type": "application/json"},
    body: JSON.stringify({question, db_id: dbId, metric_id: metricId}),
  });
  if (!response.ok) {
    const body = await response.json();
    throw new Error(typeof body.detail === "string" ? body.detail : "请求失败。");
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  const record = {timeline: [], samples: [], online};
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
        if (name === "metric_context") {
          record.metric_context = payload;
          if (online && !signal.aborted) {
            renderQuestion({question, db_id: dbId, metric_context: payload, online, pending: true});
            $("decision-box").hidden = $("result-content").hidden = $("conflict-note").hidden = true;
            status(payload.metric_limit || payload.status === "conflict" || payload.out_of_range?.length ? "" : "正在并发运行 5 次采样…");
          }
        } else if (name === "step") {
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
  activeRequest = null;
  $("online-panel").hidden = !online;
  $("replay-mode").setAttribute("aria-pressed", !online);
  $("online-mode").setAttribute("aria-pressed", online);
  $("answer").hidden = $("audit").hidden = true;
  $("metrics-panel").hidden = online || section === "business";
  status();
  updateAsk();
  if (online && !bundle.online_databases.length) {
    status("在线模式不可用。本地未准备 SQLite 数据库。", true);
  } else if (online) {
    onlineStatus();
  }
}

function onlineStatus() {
  if (bundle.online_configured) return;
  const business = $("database").value === businessDb;
  status(business ? "可检查业务口径。运行采样需要配置模型。"
    : "在线模式不可用。服务端尚未设置 VSA_VLLM_BASE_URL。", !business);
}

function updateAsk() {
  const dbId = $("database").value;
  $("ask").disabled = !dbId || (!bundle.online_configured && dbId !== businessDb);
}

async function showCase(record) {
  setMode(false);
  for (const button of $("case-list").children) {
    button.setAttribute("aria-current", button.dataset.caseId === String(record.id));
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

function showSection(name, selected) {
  section = name;
  const business = section === "business";
  const records = business ? bundle.business_cases : bundle.cases;
  $("business-section").setAttribute("aria-pressed", business);
  $("bird-section").setAttribute("aria-pressed", !business);
  $("subtitle").textContent = business ? "先对齐业务口径再查库 · 歧义或超出数据范围先确认 · 多次采样不一致转人工"
    : "真实执行 SQL · 5 次采样投票 · 票数不足转人工";
  $("metadata").textContent = business
    ? "合成中文电商数据（2026-07 至 2026-10），只演示口径对齐与拦截流程，不报准确率；量化结果见「BIRD 500」"
    : `${bundle.model} · ${bundle.dataset} · 录制于 ${bundle.recorded_on}`;
  $("pending-recording").hidden = !business || records.length > 0;
  $("case-list").replaceChildren(...records.map((record) => {
    const button = node("button", null, "case");
    button.type = "button";
    button.id = record.id;
    button.dataset.caseId = record.id;
    if (business) button.classList.add(record.decision === "answer" ? "passed" : "held");
    button.append(node("strong", record.label));
    if (!business) button.append(node("small", `#${record.id} · ${record.db_id}`, "metadata mono"));
    button.addEventListener("click", () => showCase(record));
    return button;
  }));
  if (selected || records.length) return showCase(selected || records[0]);
  setMode(false);
}

async function staticBusinessCases() {
  const response = await fetch("./data/business_cases.json");
  if (response.status === 404) return [];
  if (!response.ok) throw new Error("业务回放数据加载失败，请刷新页面重试。");
  const body = await response.text();
  return body.trim() ? (JSON.parse(body)?.cases || []) : [];
}

async function start() {
  const response = await fetch(api ? `${api}/api/cases` : "./data/cases.json");
  if (!response.ok) throw new Error("回放数据加载失败，请刷新页面重试。");
  bundle = await response.json();
  bundle.business_cases = api ? (bundle.business_cases || []) : await staticBusinessCases();
  $("online-mode").hidden = !api;
  for (const dbId of bundle.online_databases || []) {
    $("database").append(new Option(dbId, dbId));
  }
  if (bundle.online_databases?.includes(businessDb)) $("database").value = businessDb;
  $("database").addEventListener("change", () => {
    setMode(true);
  });
  renderMetrics(bundle.metrics);
  $("business-section").addEventListener("click", () => showSection("business"));
  $("bird-section").addEventListener("click", () => showSection("bird"));
  $("online-mode").addEventListener("click", () => {
    setMode(true);
    for (const button of $("case-list").children) button.removeAttribute("aria-current");
  });
  $("replay-mode").addEventListener("click", () => showSection(section));
  const counterexample = bundle.cases.find((record) => record.id === 59);
  $("counterexample").addEventListener("click", () => showSection("bird", counterexample));
  const linked = (bundle.business_cases || []).find((record) => "#" + record.id === location.hash);
  if (location.hash === "#59") await showSection("bird", counterexample);
  else await showSection("business", linked);
}

async function askOnline(question, dbId, metricId) {
  setMode(true);
  const controller = new AbortController();
  activeRequest = controller;
  $("ask").disabled = true;
  status(dbId === businessDb ? "正在处理问题…" : "正在并发运行 5 次采样…");
  try {
    const record = await request(question, dbId, true, controller.signal, metricId);
    if (!controller.signal.aborted) {
      render(record);
      status();
    }
  } catch (error) {
    if (!controller.signal.aborted) status(error.message, true);
  } finally {
    if (activeRequest === controller) updateAsk();
  }
}

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question-input").value.trim();
  if (question && !$("ask").disabled) askOnline(question, $("database").value);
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
