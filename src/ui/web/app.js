/* ---------- data: read from shared/ through python -m perception.serve ---------- */
async function getJson(url, optional) {
  const r = await fetch(url);
  if (optional && r.status === 404) return null;
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}
const [FACILITIES, RAW, RANKING, SAMPLES, GIVEN, SAVED] = await Promise.all([
  getJson("/shared/facilities.json"), getJson("/shared/work_orders.json"), getJson("/shared/facility_ranking.json", true),
  getJson("/cases.json"), getJson("/shared/plan.json", true).catch(() => "unreadable"), getJson("/api/session").then(x => x.session)
]).catch(e => {
  document.querySelector("main").textContent = "页面数据没有读到，请检查服务窗口后刷新。" + e.message;
  throw e;
});
const LOAD = {T1: .48, B1: .52, B2: .50, E1: .55};                 // traffic load per facility, illustrative
const FAC = Object.fromEntries(FACILITIES.map(f => [f.id, {type: {tunnel: "隧道", bridge: "桥梁", elevated: "高架"}[f.type] || f.type, name: f.name.replace(/(\D)(\d)$/, "$1 $2"), near: f.neighbors, load: LOAD[f.id] ?? .5}]));
const {cases: CASES, pair_test: PAIR_TEST} = SAMPLES;              // perception.fusion.compare: real test samples
const DEFECT = {crack: "裂缝", spalling: "剥落", equipment_noise: "风机异响", water_leakage: "渗水", pothole: "坑槽", joint_damage: "伸缩缝损伤"};
const MODS = {visual: "图像", audio: "声音", vibration: "振动"};
// What the evidence of a work order (interface format) was measured with. Sound on concrete is impact echo; vibration in the tunnel is a fan bearing.
const isFan = r => ["equipment_noise", "water_leakage"].includes(r.defect_type);
const srcName = (r, m) => m === "audio" && !isFan(r) ? "敲击回波" : m === "vibration" && isFan(r) ? "轴承振动" : MODS[m];
const INDIRECT = {spalling: "裂缝模型不能确认剥落，需要核对现场记录。", pothole: "裂缝模型不能确认坑槽，需要核对路面记录。",
  joint_damage: "裂缝模型不能确认伸缩缝损伤，需要检查接缝。", water_leakage: "目前没有渗水专用检测，需要现场检查渗水和排水设备。"};
// Work orders carry need_review without a reason, so it is derived from the rules in 数据接口对齐说明.md
function reviewReason(r) {
  const ev = Object.keys(MODS).filter(m => r.evidence[m]), score = ev.map(m => r.evidence[m].score);
  if (r.confidence < .6 && Math.max(...score) - Math.min(...score) >= .5)
    return ["证据互相矛盾", `${ev.map(m => r.evidence[m].note).join("；")}。各来源结论不一致，置信度只有 ${r.confidence.toFixed(2)}，低于 0.60。`];
  if (INDIRECT[r.defect_type]) return ["病害超出识别范围", INDIRECT[r.defect_type]];
  if (ev.length === 1) return ["只有一个来源", `只有${srcName(r, ev[0])}一个来源，需要补充证据。`];
  if (r.confidence < .6) return ["置信度不足", `置信度只有 ${r.confidence.toFixed(2)}，低于 0.60。`];
  return ["程度需要核查", "有来源报警，但严重度不高，需要核查。"];
}
const round2 = x => Math.round(x * 100) / 100;
// x: extra fields of uploaded orders (summary, state, media, kind, why)
function makeOrder(r, x = {}) {
  const [kind, why] = !r.need_review ? ["", ""] : x.why ? [x.kind, x.why] : reviewReason(r);
  return {id: r.order_id, fac: r.facility_id, defect: DEFECT[r.defect_type], sev: r.severity, conf: r.confidence, ev: r.evidence,
    raw: r, state: null, media: null, imported: false, ...x, kind, why};
}
// summary of an order whose magnitudes are unknown
const bare = r => ({order_id: r.order_id, probability: null, degree: null, severity: r.severity, confidence: r.confidence, main_source: null, severity_percentile: null});
const ORDERS = [], byId = {};
function setOrder(o) {
  const i = ORDERS.findIndex(q => q.id === o.id);
  if (i < 0) ORDERS.push(o); else ORDERS[i] = o;
  byId[o.id] = o;
}
function resetOrders() {
  ORDERS.length = 0;
  Object.keys(byId).forEach(i => delete byId[i]);
  const summary = Object.fromEntries((RANKING || []).flatMap(f => f.ranking.map(x => [x.order_id, x])));
  RAW.forEach(r => setOrder(makeOrder(r, {summary: summary[r.order_id] || bare(r)})));
}
// media: figures of uploaded orders; published orders point to files below shared/
const figure = (o, m) => o.ev[m]?.figure && "/shared/" + o.ev[m].figure;
const media = (o, m) => o.media ? o.media[m] : figure(o, m);
const sound = o => !isFan(o.raw) ? null : o.media ? o.media.wav : figure(o, "audio")?.replace(/\.png$/, ".wav");

/* ---------- calendar: night n is the evening of START + n, work runs 00:00-05:00 the next morning ---------- */
const WEEK = ["周日", "周一", "周二", "周三", "周四", "周五", "周六"];
const TRAFFIC_WEEK = [1.05, 1, 1, 1.03, 1, 1.12, 1.15];            // Sunday first, illustrative
const RAIN = [0, 0.4, 0, 3.2, 0, 0, 0.8], RAIN_MAX = 2;            // mm/h, illustrative
const DAYS = [], TRAFFIC = [];
let START;
const midnight = d => new Date(d.getFullYear(), d.getMonth(), d.getDate());
const plus = (d, n) => new Date(d.getFullYear(), d.getMonth(), d.getDate() + n);
const daysBetween = (a, b) => Math.round((midnight(b) - midnight(a)) / 864e5);
const iso = d => [d.getFullYear(), d.getMonth() + 1, d.getDate()].map(x => String(x).padStart(2, "0")).join("-");
const today = () => midnight(new Date());
function setStart(d) {
  START = midnight(d);
  for (let n = 0; n < 7; n++) {
    const w = plus(START, n).getDay();
    DAYS[n] = WEEK[w];
    TRAFFIC[n] = TRAFFIC_WEEK[w];
  }
}
setStart(today());
const level = o => o.sev >= .7 ? "high" : o.sev >= .4 ? "mid" : "low";
const LEVEL = {high: "高风险", mid: "中风险", low: "低风险"};
const label = o => `${o.id}（${FAC[o.fac].name} · ${o.defect}）`;

// BPR: extra travel time when one of two lanes is closed (12 min free-flow, illustrative)
function delay(o, n) {
  const x = FAC[o.fac].load * TRAFFIC[n];
  return 12 * .15 * ((2 * x) ** 4 - x ** 4);
}

/* ---------- state ---------- */
// skip: orders a reviewer judged to be false alarms
const fresh = () => ({blocks: [], rain: [...RAIN], crew: 2, relaxed: [], skip: []});
let cons, plan, prev;
const clone = c => JSON.parse(JSON.stringify(c));
const active = c => ORDERS.filter(o => !c.skip.includes(o.id));
const rainy = (c, n) => c.rain[n] > RAIN_MAX;
const isBlocked = (c, o, n) => c.blocks.some(b => b.nights.includes(n) && (b.fac === o.fac || b.order === o.id));

/* ---------- scheduler: exhaustive search with pruning ---------- */
function solve(c, old) {
  const list = active(c).sort((p, q) => q.sev - p.sev);
  const options = list.map(o => {
    const opt = [];
    for (let n = 0; n < 7; n++) {
      if (rainy(c, n) || isBlocked(c, o, n)) continue;
      let cost = delay(o, n) + (level(o) === "high" && n < 2 ? 0 : .6 * o.sev * n);   // earlier for severe orders
      if (level(o) === "high" && n > 1) cost += 1000 * (n - 1) * (.5 + o.sev);   // 48 h limit, most severe first
      if (old && old[o.id] !== n) cost += 3;                      // avoid needless changes
      opt.push([n, cost]);
    }
    opt.push([null, {high: 1e5, mid: 1e4, low: 40}[level(o)]]);
    return opt.sort((p, q) => p[1] - q[1]);
  });
  const rest = Array(list.length + 1).fill(0);
  for (let i = list.length - 1; i >= 0; i--) rest[i] = rest[i + 1] + options[i][0][1];
  const nights = Array.from({length: 7}, () => []);
  let best = Infinity, result = null;
  const cur = Object.fromEntries(ORDERS.map(o => [o.id, null]));
  (function go(i, cost) {
    if (cost + rest[i] >= best - 1e-9) return;
    if (i === list.length) { best = cost; result = {...cur}; return; }
    const o = list[i];
    for (const [n, extra] of options[i]) {
      if (n !== null) {
        if (nights[n].length >= c.crew || nights[n].some(f => FAC[o.fac].near.includes(f))) continue;
        nights[n].push(o.fac);
      }
      cur[o.id] = n;
      go(i + 1, cost + extra);
      if (n !== null) nights[n].pop();
    }
  })(0, 0);
  return result;
}
const violations = (c, p) => active(c).filter(o => !c.relaxed.includes(o.id) &&
  (level(o) === "high" ? p[o.id] === null || p[o.id] > 1 : level(o) === "mid" && p[o.id] === null));

// Independent check of every hard rule, shown to the user after each change
function verify(c, p) {
  if (c.skip.some(i => p[i] !== null)) return false;
  for (let n = 0; n < 7; n++) {
    const on = ORDERS.filter(o => p[o.id] === n);
    if (on.length > c.crew || (on.length && rainy(c, n)) || on.some(o => isBlocked(c, o, n)) ||
        on.some(o => on.some(q => FAC[o.fac].near.includes(q.fac)))) return false;
  }
  return !violations(c, p).length;
}

/* ---------- rendering ---------- */
const $ = id => document.getElementById(id);
function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}
const chip = (cls, t) => el("span", {className: "chip " + cls, textContent: t});
const btn = (t, onclick, cls = "") => el("button", {type: "button", className: "btn " + cls, textContent: t, onclick});
function scoreBars(o, notes) {
  return Object.entries(MODS).flatMap(([m, t]) => {
    const s = o.ev[m] ? o.ev[m].score : null, fill = el("b");
    fill.style.width = (s || 0) * 100 + "%";
    const bar = el("div", {className: "score"}, o.ev[m] ? srcName(o.raw, m) : t, el("i", {}, fill), s === null ? "缺失" : s.toFixed(2));
    return notes && s !== null ? [bar, el("p", {className: "note", textContent: o.ev[m].note})] : [bar];
  });
}
const where = n => n === null ? "本周不排" : DAYS[n] + "晚";
const waiting = o => plan[o.id] === null && level(o) !== "low" && !cons.relaxed.includes(o.id) && !cons.skip.includes(o.id);
const whereOf = o => cons.skip.includes(o.id) ? "已移出排班" : waiting(o) ? "待排班" : where(plan[o.id]);

function draw() {
  const g = $("grid");
  g.replaceChildren();
  const head = el("tr", {}, el("th", {textContent: "设施"}));
  DAYS.forEach((d, n) => head.append(el("th", {className: rainy(cons, n) ? "rain" : ""}, d + "晚",
    el("small", {textContent: `${plus(START, n).getMonth() + 1}/${plus(START, n).getDate()}`}), ...(cons.rain[n] ? [el("small", {textContent: `雨 ${cons.rain[n]} mm/h`})] : []))));
  g.append(head);
  for (const f in FAC) {
    const tr = el("tr", {}, el("th", {}, FAC[f].name, el("small", {textContent: f})));
    for (let n = 0; n < 7; n++) {
      const off = rainy(cons, n) || cons.blocks.some(b => b.fac === f && b.nights.includes(n));
      const td = el("td", {className: off ? "blocked" : n < 2 ? "window" : ""});
      for (const o of ORDERS.filter(o => o.fac === f)) {
        const was = prev && prev[o.id] !== plan[o.id];
        if (plan[o.id] === n) {
          const b = el("button", {type: "button", className: `order ${level(o)}${was ? " moved" : ""}`, title: "点击查看排班理由"},
            el("strong", {textContent: o.id}), el("small", {textContent: o.defect}));
          if (o.why) b.append(el("small", {textContent: done[o.id] ? RESULT[done[o.id].result].short : "待复核"}));
          b.onclick = () => send(`${o.id} 为什么这样排？`);
          td.append(b);
        } else if (was && prev[o.id] === n) td.append(el("div", {className: "ghost"}, el("span", {textContent: o.id}),
          el("span", {textContent: cons.skip.includes(o.id) ? "已移出" : "原位置"})));
      }
      tr.append(td);
    }
    g.append(tr);
  }
  drawShifts();
  const tags = consTags();
  $("cons").replaceChildren("已加入的约束：", ...(tags.length ? tags.map(t => el("span", {textContent: t})) : ["暂无"]));
  const all = active(cons), set = all.filter(o => plan[o.id] !== null), high = all.filter(o => level(o) === "high");
  const inTime = high.filter(o => plan[o.id] !== null && plan[o.id] < 2).length;
  const avg = set.length ? set.reduce((s, o) => s + delay(o, plan[o.id]), 0) / set.length : 0;
  const ok = verify(cons, plan);
  $("stats").replaceChildren(...[
    [`${set.length} / ${all.length}`, "已排工单"], [`${inTime} / ${high.length}`, "高风险 48 小时内", inTime < high.length],
    [!ok ? "未通过" : cons.relaxed.length ? `例外 ${cons.relaxed.length} 项` : "通过", "约束校验", !ok || cons.relaxed.length],
    [`${avg.toFixed(1)} 分钟`, "平均延误（示意）"]
  ].map(([v, t, w]) => el("div", {className: w ? "warn" : ""}, el("b", {textContent: v}), t)));
  $("source").textContent = "排班来源：" + (!given ? `页面内置排班（${noPlan}）` : ORDERS.some(o => plan[o.id] !== given.plan[o.id]) ? "协调模块 plan.json，已在页面内调整" : "协调模块 plan.json");
  drawQuick();
  drawQueue();
  drawArchive();
  drawApi();
  save();
}
// The same schedule as a list, with the fields of plan.json
function drawShifts() {
  const rows = [...ORDERS].sort((p, q) => (plan[p.id] ?? 9) - (plan[q.id] ?? 9) || q.sev - p.sev);
  $("shifts").replaceChildren(
    el("thead", {}, el("tr", {}, ...["工单", "作业时间", "封道车道", "延误（分钟）", "排班理由"].map(t => el("th", {textContent: t})))),
    el("tbody", {}, ...rows.map(o => {
      const r = planRecord(o), id = el("td", {}, el("button", {type: "button", textContent: o.id, onclick: () => open(o.id)}), " ", chip(level(o), LEVEL[level(o)]),
        el("div", {textContent: `${FAC[o.fac].name} · ${o.defect}`}));
      const cells = r ? [`${where(plan[o.id])}\n${r.start.slice(5, 10).replace("-", "/")} ${r.start.slice(11, 16)}–${r.end.slice(11, 16)}`, r.lanes_closed, r.est_delay_min.toFixed(1), r.reasons.filter(t => !t.startsWith("夜间低流量窗口")).join("；")]   // the window has its own column
        : [whereOf(o), "", "", ""];
      const tr = el("tr", {className: prev && prev[o.id] !== plan[o.id] ? "moved" : ""}, id, ...cells.map(t => el("td", {textContent: t})));
      tr.children[1].style.whiteSpace = "pre";
      return tr;
    })));
}
function setView(v) {
  for (const b of $("view").children) b.setAttribute("aria-pressed", b.dataset.view === v);
  $("grid").hidden = v !== "grid";
  $("rows").hidden = v !== "list";
  document.querySelector(".legend").hidden = v !== "grid";
}
function consTags() {
  const tags = cons.blocks.map(b => `${b.fac ? FAC[b.fac].name : b.order}：${b.nights.map(n => DAYS[n]).join("、")}晚不作业`);
  cons.rain.forEach((r, n) => { if (r !== RAIN[n]) tags.push(`${DAYS[n]}晚：降雨超限`); });
  if (cons.crew !== 2) tags.push(`每晚最多 ${cons.crew} 个作业`);
  cons.relaxed.forEach(i => tags.push(`${i}：允许超过期限`));
  return tags;
}

/* ---------- pages ---------- */
let page = "chat", toastTimer;
function show(name) {
  page = name;
  for (const t of $("tabs").children) t.setAttribute("aria-selected", t.dataset.page === name);
  for (const p of document.querySelectorAll(".page")) p.hidden = p.id !== "p-" + name;
  document.querySelectorAll("audio").forEach(a => a.pause());
  if (name === "chat") log.scrollTop = log.scrollHeight;
}
function toast(t) {
  $("toast").textContent = t;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 4500);
}

/* ---------- scene comparison ---------- */
const LV = {crack: {tiny: "微小", medium: "中等", large: "明显"}, fan: {normal: "正常", slight: "轻微", strong: "明显"}};
const space = f => FAC[f].name + (/\d$/.test(FAC[f].name) ? " " : "");
const gap = t => /^W/.test(t) ? " " + t : t;
// Orders judged to be false alarms leave the ranking.
function ranked(f) {
  const rows = active(cons).filter(o => o.fac === f).map(o => o.summary).sort((a, b) => b.severity - a.severity ||
    (b.severity_percentile || 0) - (a.severity_percentile || 0) || (a.order_id < b.order_id ? -1 : 1));
  return {rows, pairs: rows.flatMap((a, i) => rows.slice(i + 1).map(b => compare(a, b)))};
}
// Same rule as compare() in perception/fusion/compare.py
function compare(a, b) {
  if (b.severity > a.severity) [a, b] = [b, a];
  const reasons = [], p = a.severity_percentile, q = b.severity_percentile;
  if (a.severity - b.severity < .1) reasons.push("严重度接近");
  if (p === null || q === null) reasons.push("缺少同类分位数，无法核对");
  else if (p <= q) reasons.push("按同类分位数比较，结论相反");
  const low = [a, b].filter(x => x.confidence < .6).map(x => x.order_id);
  if (low.length) reasons.push(`${low.join("、")} 置信度低于 0.60`);
  return {more_severe: a.order_id, less_severe: b.order_id, verdict: a.severity < .4 ? "both_low" : reasons.length ? "tentative" : "clear",
    gap: round2(a.severity - b.severity), ratio: b.severity > 0 ? round2(a.severity / b.severity) : null, reasons};
}
// a: more severe, b: less severe; both are summaries from the perception output
function verdictText(c, a, b, na, nb) {
  const head = {clear: `${na}更严重`, tentative: `暂定${gap(na)}更严重`, both_low: "两者都是低风险"}[c.verdict], lines = [];
  if (c.verdict === "both_low") return [head, ["严重度都低于 0.40，不需要优先处理。"]];
  if (a.probability !== null && b.probability !== null && Math.abs(a.probability - b.probability) < .05) lines.push(`两者的异常概率接近（${a.probability.toFixed(2)} 与 ${b.probability.toFixed(2)}），差别在程度：${a.degree.toFixed(2)} 对 ${b.degree.toFixed(2)}。`);
  else lines.push(`严重度 ${a.severity.toFixed(2)} 对 ${b.severity.toFixed(2)}。`);
  for (const t of c.reasons) lines.push(t.includes("结论相反")
    ? `换一种尺度，看各自在同类异常中的大小，${nb}更突出（${b.severity_percentile.toFixed(2)} 对 ${a.severity_percentile.toFixed(2)}），因此需要人工确认。` : t + "，需要人工确认。");
  if (c.verdict === "clear") lines.push("换成同类异常中的相对大小来比，结论不变。");
  if (c.ratio && c.ratio < 10) lines.push(`如果认为${gap(nb)}的后果更重，权重超过 ${c.ratio.toFixed(1)} 倍时顺序才会反转。`);
  return [head, lines];
}
const zoom = (src, title) => { $("ztitle").textContent = title; $("zimg").src = src; $("zimg").alt = title; $("zoom").showModal(); };
const orderName = i => `${i} ${byId[i].defect}`;
function topVerdict(f) {
  const {rows, pairs} = ranked(f);
  if (rows.length < 2) return null;
  const c = pairs.find(c => [c.more_severe, c.less_severe].every(i => i === rows[0].order_id || i === rows[1].order_id));
  const find = i => rows.find(x => x.order_id === i);
  return [c, find(c.more_severe), find(c.less_severe), orderName(c.more_severe), orderName(c.less_severe)];
}
// Comparison shown in the detail panel: with the most severe order of the facility, or the runner-up.
function peerVerdict(o) {
  const {rows, pairs} = ranked(o.fac), peer = rows.find(x => x.order_id !== o.id);
  if (!peer || !rows.some(x => x.order_id === o.id)) return [];
  const c = pairs.find(c => [c.more_severe, c.less_severe].every(i => i === o.id || i === peer.order_id));
  const find = i => rows.find(x => x.order_id === i);
  const [head, lines] = verdictText(c, find(c.more_severe), find(c.less_severe), orderName(c.more_severe), orderName(c.less_severe));
  const line = c.verdict === "tentative" ? lines.find(t => t.includes("人工确认")) : lines[0];
  return [el("h3", {textContent: "同场景比较"}), el("div", {className: "verdict " + c.verdict}, el("strong", {textContent: head}), line)];
}

/* ---------- queue and review ---------- */
const RESULT = {
  confirm: {name: "确认病害", short: "已确认", cls: "ok"},
  site:    {name: "转现场核查", short: "现场核查", cls: "todo"},
  dismiss: {name: "判为误报", short: "误报", cls: "none"}};
let done = {}, history = [], cur = RAW[0].order_id, mod = null;
const pending = () => ORDERS.filter(o => o.why && !done[o.id]).sort((p, q) => q.sev - p.sev);
const FILTER = {
  all: ["全部工单", () => true], todo: ["待复核", o => o.why && !done[o.id]], high: ["高风险", o => level(o) === "high"],
  clash: ["证据矛盾", o => o.kind === "证据互相矛盾"], done: ["已处理", o => done[o.id]],
  ...Object.fromEntries(Object.entries(FAC).map(([f, v]) => [f, [v.name, o => o.fac === f]]))};
const TILES = [
  ["todo", "待人工复核", "#E4EDF5", "#08477E", "M9 4h6v3H9zM7 5H5v16h14V5h-2M9 14l2 2 4-4"],
  ["high", "高风险工单", "#FBE5D6", "#A84A0C", "M12 4 2.5 20h19zM12 10v5M12 17.5v.5"],
  ["clash", "证据互相矛盾", "#FDF0DC", "#8A5A00", "M3 8h15l-4-4M21 16H6l4 4"],
  ["done", "已处理", "#E9F3E2", "#3F6B27", "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M8 12l3 3 5-6"]];
const stateChip = o => done[o.id] ? chip(RESULT[done[o.id].result].cls, RESULT[done[o.id].result].name) : o.why ? chip("todo", "待复核") : chip("none", "无需复核");
const now = () => new Date().toLocaleTimeString("zh-CN", {hour12: false});
const record = t => { history.unshift([now(), t]); save(); };

function open(id) { cur = id; mod = null; $("filter").value = "all"; drawQueue(); show("queue"); document.querySelector(".item[aria-current=true]").scrollIntoView({block: "nearest"}); }
function drawQueue() {
  $("badge").textContent = pending().length;
  $("badge").hidden = !pending().length;
  const f = $("filter").value || "all";
  $("tiles").replaceChildren(...TILES.map(([k, t, bg, fg, d]) => {
    const b = el("button", {type: "button", className: "card tile", onclick() { $("filter").value = f === k ? "all" : k; pickFirst(); }});
    b.setAttribute("aria-pressed", f === k);
    b.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="--bgc:${bg};--fgc:${fg}" aria-hidden="true"><path d="${d}"/></svg>`;
    b.append(el("span", {}, t, el("b", {textContent: ORDERS.filter(FILTER[k][1]).length})));
    return b;
  }));
  const rank = o => (FAC[f] ? cons.skip.includes(o.id) : !o.why || done[o.id]) * 10 - o.sev;   // one facility: by severity only
  const list = ORDERS.filter(FILTER[f][1]).sort((p, q) => rank(p) - rank(q));
  const top = $("list").scrollTop;
  $("list").replaceChildren(...list.map(o => {
    const b = el("button", {type: "button", className: "item", onclick() { cur = o.id; mod = null; drawQueue(); }},
      el("span", {className: "row"}, el("strong", {textContent: o.id}), stateChip(o)),
      el("span", {className: "row"}, `${FAC[o.fac].name} · ${o.defect}`, chip(level(o), `${LEVEL[level(o)]} ${o.sev.toFixed(2)}`)),
      el("small", {textContent: o.kind || "各来源结论一致"}));
    b.setAttribute("aria-current", o.id === cur);
    return b;
  }));
  if (!list.length) $("list").append(el("div", {className: "empty", textContent: "没有符合条件的工单"}));
  $("list").scrollTop = top;
  drawDetail(byId[cur]);
}
function pickFirst() {
  const hit = ORDERS.filter(FILTER[$("filter").value][1]);
  if (hit.length && !hit.includes(byId[cur])) { cur = hit.sort((p, q) => q.sev - p.sev)[0].id; mod = null; }
  drawQueue();
}
function drawDetail(o) {
  const have = Object.keys(MODS).filter(m => o.ev[m]);
  if (!have.includes(mod)) mod = have[0];
  $("dhead").replaceChildren(
    el("div", {className: "title"}, el("h2", {textContent: `${o.id} · ${FAC[o.fac].name}${/\d$/.test(FAC[o.fac].name) ? " " : ""}${o.defect}`}), chip(level(o), LEVEL[level(o)]), stateChip(o)),
    btn("询问排班理由", () => { show("chat"); send(`${o.id} 为什么这样排？`); }));

  const seg = el("div", {className: "seg"}, ...Object.entries(MODS).map(([m, t]) => {
    const b = el("button", {type: "button", textContent: o.ev[m] ? srcName(o.raw, m) : t + "（缺失）", disabled: !o.ev[m], onclick() { mod = m; drawDetail(o); }});
    b.setAttribute("aria-pressed", m === mod);
    return b;
  }));
  const title = `${o.id} ${srcName(o.raw, mod)}证据`;
  const fig = el("figure", {}, el("button", {type: "button", className: "shot", title: "点击放大", onclick() {
    zoom(media(o, mod), title);
  }}, el("img", {src: media(o, mod) || "", alt: title})));
  if (!media(o, mod)) fig.replaceChildren(el("div", {className: "empty", textContent: "导入的文件没有附带证据图"}));
  if (mod === "audio" && sound(o)) fig.prepend(el("audio", {controls: true, src: sound(o)}));
  fig.append(el("figcaption", {}, o.ev[mod].note + (!o.media && o.raw.defect_type === "water_leakage" && mod !== "visual" ? "（用风机样本代替排水泵）" : ""), " ", el("span", {className: "hint", textContent: media(o, mod) ? "点击图片可放大" : ""})));

  const rows = [["严重度", o.sev.toFixed(2)], ["置信度", o.conf.toFixed(2)], ["当前排班", whereOf(o)],
    ["处理期限", {high: "48 小时内", mid: "7 天内", low: "可不排入本周"}[level(o)]]];
  if (done[o.id]) rows.push(["复核结论", RESULT[done[o.id].result].name], ["备注", done[o.id].note || "无"]);
  $("detail").replaceChildren(
    el("div", {className: "why" + (o.why && !done[o.id] ? "" : " calm"), textContent: done[o.id] ? `已处理：${RESULT[done[o.id].result].name}。原复核原因：${o.why}` : o.why ? "需要复核：" + o.why : "各来源结论一致，置信度达标，不需要人工复核。"}),
    el("div", {}, seg, fig),
    el("aside", {}, el("h3", {textContent: "各来源的异常评分"}), ...scoreBars(o, true), el("h3", {textContent: "工单信息"}),
      el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", {textContent: k}), el("dd", {textContent: v})])), ...peerVerdict(o)));

  const acts = $("acts"), next = pending().find(q => q !== o);
  const goNext = () => { cur = next.id; mod = null; if ($("filter").value === "done") $("filter").value = "todo"; drawQueue(); };
  acts.replaceChildren();
  if (o.why && !done[o.id]) {
    const note = el("input", {placeholder: "复核备注（可不填）", maxLength: 60});
    note.setAttribute("aria-label", "复核备注");
    acts.append(note, btn("确认病害", () => review(o, "confirm", note.value), "main"), btn("转现场核查", () => review(o, "site", note.value)),
      btn("判为误报", () => review(o, "dismiss", note.value), "warn"));
  } else {
    acts.append(el("span", {className: "grow", textContent: done[o.id] ? `${done[o.id].time} 已处理：${RESULT[done[o.id].result].name}` : "这张工单不需要处理"}));
    if (done[o.id]) acts.append(btn("撤回结论", () => unreview(o)));
    if (next) acts.append(btn("下一张待复核", goNext, "main"));
  }
}
// A false alarm leaves the schedule, so the remaining orders are solved again.
function review(o, result, note) {
  done[o.id] = {result, note: note.trim(), time: now()};
  let text = `${o.id} 复核结论：${RESULT[result].name}`;
  if (result === "dismiss") {
    const c = clone(cons), before = plan;
    c.skip.push(o.id);
    const p = solve(c, plan), others = diff(before, p).filter(q => q !== o);
    text += "，已移出排班" + (others.length ? `，并调整 ${others.map(q => q.id).join("、")}` : "，其他工单不变");
    if (violations(c, p).length) text += "。仍有高风险工单没有按期排入";
    record(text);
    apply(c, p);
  } else {
    text += result === "site" ? "，作业前先到现场核查" : "，按原排班执行";
    record(text);
    draw();
  }
  toast(text);
  if (!busy) bot(P(text + "。"));
}
function unreview(o) {
  if (cons.skip.includes(o.id)) {
    const c = clone(cons);
    c.skip = c.skip.filter(i => i !== o.id);
    const p = solve(c, plan);
    if (violations(c, p).length) return toast("按目前的约束，这张工单排不回去。请先在对话中清除约束。");
    delete done[o.id];
    record(`${o.id} 撤回复核结论，重新排入`);
    apply(c, p);
  } else {
    delete done[o.id];
    record(`${o.id} 撤回复核结论`);
    draw();
  }
  toast(`${o.id} 已恢复为待复核`);
  if (!busy) bot(P(`${o.id} 的复核结论已撤回，恢复为待复核。`));
}

/* ---------- archive and interface data ---------- */
function meter(x) {
  const fill = el("b");
  fill.style.width = x * 100 + "%";
  return el("div", {className: "meter"}, el("i", {}, fill), x.toFixed(2));
}
function drawSites() {
  $("sites").replaceChildren(...Object.entries(FAC).map(([f, v]) => {
    const list = active(cons).filter(o => o.fac === f).sort((p, q) => q.sev - p.sev), top = list[0], todo = list.filter(o => o.why && !done[o.id]).length;
    return el("button", {type: "button", className: "card site", title: "查看这处设施的工单", onclick() { $("filter").value = f; pickFirst(); show("queue"); }},
      el("span", {className: "row"}, el("strong", {textContent: v.name}), top ? chip(level(top), `${LEVEL[level(top)]} ${top.sev.toFixed(2)}`) : chip("none", "没有工单")),
      el("span", {textContent: `${v.type} · ${list.length} 张工单 · ${todo} 张待复核`}),
      el("span", {textContent: `相邻：${v.near.map(n => FAC[n].name).join("、")}，不同夜封道`}));
  }));
}
function drawArchive() {
  drawSites();
  $("arch").replaceChildren(
    el("thead", {}, el("tr", {}, ...["工单", "设施", "病害", ...Object.values(MODS), "严重度", "置信度", "排班", "复核状态"].map(t => el("th", {textContent: t})))),
    el("tbody", {}, ...ORDERS.map(o => el("tr", {}, el("td", {}, el("button", {type: "button", textContent: o.id, onclick: () => open(o.id)})),
      ...[FAC[o.fac].name, o.defect].map(t => el("td", {textContent: t})),
      ...Object.keys(MODS).map(m => el("td", {className: o.ev[m]?.score >= .5 ? "alarm" : "", textContent: o.ev[m] ? o.ev[m].score.toFixed(2) : "—"})),
      el("td", {}, chip(level(o), `${LEVEL[level(o)]} ${o.sev.toFixed(2)}`)), el("td", {}, meter(o.conf)), el("td", {textContent: whereOf(o)}), el("td", {}, stateChip(o))))));
  $("hist").replaceChildren(...history.map(([t, s]) => el("li", {}, el("time", {textContent: t}), s)));
}
function planRecord(o) {
  const n = plan[o.id];
  if (n === null) return null;
  if (given && given.plan[o.id] === n) return given.records[o.id];
  const day = iso(plus(START, n + 1));
  const mates = ORDERS.filter(q => q !== o && plan[q.id] === n);
  return {order_id: o.id, start: day + "T00:00", end: day + "T05:00", lanes_closed: 1, est_delay_min: +delay(o, n).toFixed(1),
    reasons: ["夜间低流量窗口 00:00-05:00",
      {high: cons.relaxed.includes(o.id) ? "超过 48 小时，已经人工确认" : "高风险工单须在 48 小时内处理", mid: "中风险工单安排在 7 天内", low: "低风险工单使用空余窗口"}[level(o)],
      `相邻设施 ${FAC[o.fac].near.join("、")} 当夜不封道`, ...(mates.length ? [`与 ${mates.map(q => q.id).join("、")} 同夜，不冲突`] : [])],
    review_points: o.why && (!done[o.id] || done[o.id].result === "site") ? [o.why] : []};
}
function drawApi() {
  const o = byId[$("pick").value || cur], json = x => JSON.stringify(x, null, 2);
  $("j1").textContent = json(o.raw);
  $("j2").textContent = json({constraints: consTags(), max_jobs_per_night: cons.crew,
    review: done[o.id] ? {order_id: o.id, result: done[o.id].result, note: done[o.id].note} : null});
  $("j3").textContent = json(planRecord(o)) + (plan[o.id] === null ? `\n\n// ${o.id}：${whereOf(o)}` : "");
}

/* ---------- chat ---------- */
const log = $("log");
const add = node => { log.append(node); log.scrollTop = log.scrollHeight; return node; };
const P = t => el("p", {textContent: t});
const UL = items => el("ul", {}, ...items.map(t => el("li", {textContent: t})));
function bot(...kids) { return add(el("div", {className: "msg bot"}, ...kids)); }
function choices(list) {
  const box = el("div", {className: "opts"});
  for (const [t, fn, keep] of list) box.append(el("button", {type: "button", textContent: t, onclick() {
    if (keep) return fn();
    if (busy) return;
    box.querySelectorAll("button").forEach(b => b.disabled = true);
    typeof fn === "string" ? send(fn) : fn();
  }}));
  return box;
}
let busy = false, session = 0;
const wait = ms => new Promise(r => setTimeout(r, ms));
async function trace(cmd, steps) {
  const id = session, box = add(el("div", {className: "steps"}, "识别指令", el("code", {textContent: JSON.stringify(cmd)})));
  for (const s of steps) {
    await wait(550);
    if (id !== session) return false;
    box.append(el("div", {textContent: (s.includes("未通过") ? "✗ " : "✓ ") + s}));
    log.scrollTop = log.scrollHeight;
  }
  await wait(350);
  return id === session;
}

/* ---------- understanding ---------- */
function parse(raw) {
  const t = raw.replace(/\s/g, "").toUpperCase().replace(/(\d)号(桥|隧道|高架)/g, "$2$1")
    .replace(/桥一/g, "桥1").replace(/桥(二|两)(?!座)/g, "桥2");
  const orders = [...new Set((t.match(/W\d{1,3}/g) || []).map(x => "W" + x.slice(1).padStart(3, "0")))];
  const nights = new Set();
  for (const m of t.matchAll(/(?:周|星期|礼拜)([一二三四五六日天])/g)) nights.add(DAYS.indexOf("周" + m[1].replace("天", "日")));
  for (const m of t.matchAll(/第([一二三四五六七1-7])(?:晚|天)/g)) nights.add("一二三四五六七".indexOf(m[1]) >= 0 ? "一二三四五六七".indexOf(m[1]) : +m[1] - 1);
  if (/周末/.test(t)) { nights.add(DAYS.indexOf("周六")); nights.add(DAYS.indexOf("周日")); }
  for (const [re, k] of [[/今晚|今天/, 0], [/明晚|明天/, 1], [/后天/, 2]]) {
    const n = daysBetween(START, today()) + k;
    if (re.test(t) && n >= 0 && n < 7) nights.add(n);
  }
  const facs = [];
  if (/隧道|T1/.test(t)) facs.push("T1");
  if (/桥1|B1|两座桥|所有桥/.test(t)) facs.push("B1");
  if (/桥2|B2|两座桥|所有桥/.test(t)) facs.push("B2");
  if (/高架|E1/.test(t)) facs.push("E1");
  const crew = t.match(/(?:最多|只有|只能)(?:安排|做|有|派)?([一二两三123])(?:个|支|队)/);
  // "微小裂缝和明显异响": crack and fan levels, read from the words next to each defect
  const near = (word, table, other) => {
    const m = t.match(new RegExp(`([^，,、。和与跟比]{0,6})(?:${word})([^，,、。和与跟比]{0,5})`));
    return m && ((table.find(([re]) => re.test(m[1] + m[2].split(/哪|谁/)[0])) || [, other])[1]);
  };
  const crackLv = near("裂缝|开裂", [[/微|细|小|轻/, "tiny"], [/中/, "medium"], [/明显|大|宽|严重/, "large"]], "medium");
  const fanLv = near("异响|噪声|噪音|风机", [[/正常/, "normal"], [/轻|小|微/, "slight"]], "strong");
  const sample = !orders.length && crackLv && fanLv ? [crackLv, fanLv] : null;
  return {t, orders, sample, nights: [...nights].sort(), facs, crew: crew && ("一1".includes(crew[1]) ? 1 : "三3".includes(crew[1]) ? 3 : 2),
    rain: /雨/.test(t), no: /不能|不可|不行|不要|不许|禁止|避开|别|取消|不封|不施工|不作业|有活动|保通/.test(t)};
}

async function handle(raw) {
  const q = parse(raw);
  if (/重置|重新开始|恢复|撤销|清空|清除/.test(q.t)) return undoAll();
  const bad = q.orders.filter(i => !byId[i]);
  if (bad.length) return bot(P(`没有找到工单 ${bad.join("、")}。目前的工单是 ${ORDERS[0].id} 到 ${ORDERS.at(-1).id}。`));
  if (/更严重|最严重|更要紧|哪个严重|谁严重|比较|对比/.test(q.t)) return severityAnswer(q);
  const ask = /为什么|为何|为啥|怎么|解释|原因|理由|说明|[?？]/.test(q.t);
  if (q.orders.length && (ask || !q.no)) return explain(byId[q.orders[0]], /复核/.test(q.t));
  if (/复核/.test(q.t)) return listReview();
  if (q.crew) return change({type: "crew_limit", max_per_night: q.crew}, c => { c.crew = q.crew; });
  if (q.rain && !q.facs.length) {
    if (!q.nights.length) return bot(P("哪一晚有雨？"), choices(DAYS.slice(0, 3).map(d => [d + "晚", `${d}晚上有大雨`])));
    return change({type: "weather", nights: q.nights.map(n => DAYS[n]), rain: "over_limit"}, c => q.nights.forEach(n => { c.rain[n] = Math.max(5, c.rain[n]); }));
  }
  if (q.no) {
    if (q.orders.length && q.nights.length)
      return change({type: "add_constraint", order: q.orders, not_on: q.nights.map(n => DAYS[n])},
        c => q.orders.forEach(i => c.blocks.push({order: i, nights: q.nights})));
    if (!q.facs.length && !q.nights.length) return help("这条约束我还缺少设施和时间。可以这样说：");
    if (!q.facs.length) return bot(P(`${q.nights.map(n => DAYS[n]).join("、")}晚，是哪一处设施不能封道？`),
      choices(Object.values(FAC).map(f => [f.name, `${q.nights.map(n => DAYS[n]).join("、")}晚上${f.name}不能封道`])));
    if (!q.nights.length) return bot(P(`${q.facs.map(f => FAC[f].name).join("、")}哪一晚不能封道？`),
      choices(DAYS.map(d => [d + "晚", `${d}晚上${q.facs.map(f => FAC[f].name).join("、")}不能封道`])));
    return change({type: "add_constraint", facility: q.facs, not_on: q.nights.map(n => DAYS[n])},
      c => q.facs.forEach(f => c.blocks.push({fac: f, nights: q.nights})));
  }
  return help("这条指令暂不支持。目前支持五类：");
}
function help(text) {
  bot(P(text), UL(["上传照片、录音、敲击回波、振动数据或工单 JSON，识别后自动更新排班", "增加约束并重排，例如“周三晚上桥 1 不能封道”", "解释某张工单，例如“W004 为什么要复核？”", "列出全部需要复核的工单", "比较同一场景的严重程度，例如“隧道 1 哪个更严重？”或“微小裂缝和明显异响哪个更严重？”"]));
}

/* ---------- understanding with a large language model: perception/llm.py ---------- */
let model = {ready: false};
async function post(url, data) {
  const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});
  return r.json();
}
// The data the model may use. Files and figures are never included.
function situation() {
  const dialog = [...log.querySelectorAll(".msg")].slice(-9, -1).map(m => ({from: m.classList.contains("me") ? "用户" : "系统",
    text: [...m.childNodes].filter(k => !k.classList?.contains("opts")).map(k => k.innerText ?? k.textContent).join("\n").slice(0, 500)}));
  return {today: `${iso(today())} ${WEEK[today().getDay()]}`,
    nights: DAYS.map((d, n) => ({name: d, date: iso(plus(START, n)), rain_mm_h: cons.rain[n]})),
    facilities: Object.entries(FAC).map(([id, v]) => ({id, name: v.name, type: v.type, neighbors: v.near})),
    rules: `高风险（严重度不低于 0.7）48 小时内处理，中风险（不低于 0.4）7 天内处理，低风险可以不排；每晚最多 ${cons.crew} 个作业；相邻设施不同夜封道；降雨超过 ${RAIN_MAX} mm/h 不作业；严重度 = 异常概率 × 程度`,
    constraints: consTags(),
    orders: ORDERS.map(o => ({id: o.id, facility: o.fac, defect: o.defect, severity: o.sev, level: LEVEL[level(o)], confidence: o.conf, scheduled: whereOf(o),
      ...(plan[o.id] === null ? {} : {delay_min_illustrative: +delay(o, plan[o.id]).toFixed(1)}),
      evidence: Object.fromEntries(Object.keys(MODS).filter(m => o.ev[m]).map(m => [srcName(o.raw, m), {score: o.ev[m].score, note: o.ev[m].note}])),
      review: done[o.id] ? `已处理：${RESULT[done[o.id].result].name}` : o.why ? `待复核：${o.why}` : "不需要"})),
    dialog};
}
// One action of the model in the terms of this page, or null when anything in it is unknown or missing
function readAction(a) {
  const list = k => Array.isArray(a[k]) ? [...new Set(a[k])] : [];
  const facs = list("facilities"), orders = list("orders"), nights = list("nights").map(d => DAYS.indexOf(d)).sort(), names = nights.map(n => DAYS[n]);
  if (facs.some(f => !Object.hasOwn(FAC, f)) || orders.some(i => !Object.hasOwn(byId, i)) || nights.includes(-1)) return null;
  switch (a.type) {
    case "add_constraint": return nights.length && (facs.length || orders.length) ? {cmd: {type: a.type, ...(facs.length ? {facility: facs} : {}), ...(orders.length ? {order: orders} : {}), not_on: names},
      edit(c) { facs.forEach(fac => c.blocks.push({fac, nights})); orders.forEach(order => c.blocks.push({order, nights})); }} : null;
    case "weather": return nights.length ? {cmd: {type: a.type, nights: names, rain: "over_limit"}, edit(c) { nights.forEach(n => { c.rain[n] = Math.max(5, c.rain[n]); }); }} : null;
    case "crew_limit": return [1, 2, 3].includes(a.max_per_night) ? {cmd: {type: a.type, max_per_night: a.max_per_night}, edit(c) { c.crew = a.max_per_night; }} : null;
    case "clear_constraints": return {clear: true};
    case "explain_schedule": case "explain_review":
      return orders.length ? {async run() { for (const i of orders.slice(0, 3)) await explain(byId[i], a.type === "explain_review"); }} : null;
    case "compare_severity": {
      const sample = !orders.length && !facs.length && Object.hasOwn(LV.crack, a.crack) && Object.hasOwn(LV.fan, a.fan) ? [a.crack, a.fan] : null;
      return {run: () => severityAnswer({orders, facs, sample})};
    }
    case "list_review": return {run: listReview};
  }
  return null;
}
async function ask(text) {
  const id = session, step = await steps("大模型理解指令", model.model), context = situation();
  let r;
  try { r = await post("/api/chat", {text, context}); } catch { r = {error: "本机服务没有响应。"}; }
  if (id !== session) return;
  const todo = r.error ? [] : r.actions.map(readAction);
  const problem = r.error || (todo.includes(null) ? "返回的操作不完整或编号不存在，没有执行。" : !todo.length && !r.reply && !r.unhandled ? "没有给出操作或回答。" : "");
  if (problem) return await step(problem + "改用关键词规则", false) && handle(text);
  if (!await step(todo.length ? `得到 ${todo.length} 个操作，编号和夜晚核对通过` : "没有需要执行的操作，直接回答")) return;
  const edits = todo.filter(a => a.edit), quote = t => bot(...t.split(/\n+/).map(P), el("p", {className: "hint", textContent: "由大模型生成，数值以工单为准"}));
  if (todo.some(a => a.clear)) undoAll();
  if (edits.length) {                                              // all constraints of one sentence are solved together
    const before = cons;
    await change(edits.length === 1 ? edits[0].cmd : edits.map(a => a.cmd), c => edits.forEach(a => a.edit(c)));
    if (id !== session || cons === before) return;                  // the user has to decide first
  }
  for (const a of todo.filter(a => a.run)) {
    await a.run();
    if (id !== session) return;
  }
  if (!todo.length && r.reply) quote(r.reply);
  if (r.unhandled) quote("没有处理的部分：" + r.unhandled);
}

/* settings; the key goes to the local service and never comes back */
const SERVICES = [["DeepSeek", "openai", "https://api.deepseek.com"], ["通义千问（阿里云百炼）", "openai", "https://dashscope.aliyuncs.com/compatible-mode/v1"],
  ["智谱 GLM", "openai", "https://open.bigmodel.cn/api/paas/v4"], ["Kimi", "openai", "https://api.moonshot.cn/v1"], ["Claude", "claude", "https://api.anthropic.com", "claude-opus-5-6"],
  ["本机 Ollama", "openai", "http://127.0.0.1:11434/v1"], ["其他 OpenAI 兼容接口", "openai", ""]];
function drawModel() {
  $("llm").textContent = model.ready ? `大模型：${model.model}` : "大模型未接入";
  $("llm").className = "chip " + (model.ready ? "ok" : "none");
  $("llmnote").textContent = model.ready ? "输入的话由大模型理解，对话和工单摘要会发送给所配置的服务；按钮和备用方案使用关键词规则。" : "指令由关键词规则识别，尚未接入大模型。";
}
async function loadModel() {
  try { model = await getJson("/api/llm"); } catch { model = {ready: false}; }
  drawModel();
}
function say(text, cls = "") {
  $("llmmsg").textContent = text;
  $("llmmsg").className = cls;
  $("llmmsg").hidden = !text;
}
const settings = () => ({kind: SERVICES[$("llmkind").value][1], base_url: $("llmurl").value, model: $("llmmodel").value, key: $("llmkey").value});
function pickService() {
  const [, , url, name = ""] = SERVICES[$("llmkind").value];
  $("llmurl").value = url;
  $("llmmodel").value = name;
  $("llmkey").value = "";
  $("llmmodels").replaceChildren();
  keyHint();
}
function keyHint() {
  const s = settings(), kept = model.has_key && s.kind === model.kind && s.base_url.trim().replace(/\/+$/, "") === model.base_url;
  $("llmkey").placeholder = kept ? "已保存，不修改可留空" : /^http:\/\//.test(s.base_url) ? "本机服务可不填" : "粘贴服务商提供的密钥";
}
function openModel() {
  if (model.ready) {
    const i = SERVICES.findIndex(([, k, u]) => k === model.kind && u === model.base_url);
    $("llmkind").value = i >= 0 ? i : model.kind === "claude" ? SERVICES.findIndex(s => s[1] === "claude") : SERVICES.length - 1;
    pickService();
    $("llmurl").value = model.base_url;
    $("llmmodel").value = model.model;
    keyHint();
  } else pickService();
  $("llmremove").hidden = !model.ready;
  say("");
  $("llmbox").showModal();
}
async function modelRequest(url, data, text) {
  const list = $("llmform").querySelectorAll("button");
  list.forEach(b => b.disabled = true);
  say(text);
  let r;
  try { r = await post(url, data); } catch { r = {error: "本机服务没有响应，请检查服务窗口。"}; }
  list.forEach(b => b.disabled = false);
  say(r.error || "", "bad");
  return r.error ? null : r;
}

/* ---------- actions ---------- */
const diff = (a, b) => ORDERS.filter(o => a[o.id] !== b[o.id]);
function changeTable(list, a, b) {
  return el("table", {}, el("tr", {}, ...["工单", "原来", "现在"].map(t => el("th", {textContent: t}))),
    ...list.map(o => el("tr", {}, ...[label(o), a[o.id] === undefined ? "新工单" : a[o.id] === null && level(o) !== "low" ? "未排入" : where(a[o.id]), where(b[o.id])].map(t => el("td", {textContent: t})))));
}
function apply(c, p) { prev = plan; cons = c; plan = p; draw(); }

async function change(cmd, edit) {
  const base = cons, c = clone(cons);
  edit(c);
  const p = solve(c, plan), late = violations(c, p);
  if (!await trace(cmd, ["写入约束，交给协调层", "重新搜索可行排班", late.length ? "校验未通过：部分工单无法按期完成" : "校验通过"])) return;
  const stale = () => cons !== base && bot(P("排班在此期间已经改过，请重新输入这条约束。"));
  if (stale()) return;
  const before = plan, list = diff(before, p);
  const commit = extra => {
    const had = consTags();
    cons = c;
    const added = consTags().filter(t => !had.includes(t));
    record(`${added.length ? "加入约束：" + added.join("；") : "约束未变"}。调整 ${list.length} 张工单${extra}`);
    apply(c, p);
  };
  if (late.length) {
    const high = late.filter(o => level(o) === "high"), mid = late.filter(o => level(o) !== "high");
    const items = high.map(o => p[o.id] === null ? `${label(o)}：本周排不进去` : `${label(o)}：只能排到${where(p[o.id])}，超过 48 小时`)
      .concat(mid.map(o => `${label(o)}：本周排不进去`));
    return bot(P("加入这条约束后，没有满足全部规则的排法："), UL(items), P("排班表暂未改动，请决定："), choices([
      ["接受延后", () => {
        add(el("div", {className: "msg me", textContent: "接受延后"}));
        if (stale()) return;
        c.relaxed.push(...late.map(o => o.id));
        commit("，例外经人工确认");
        bot(P(`已按你的决定更新，共调整 ${list.length} 张工单。`), changeTable(list, before, p),
          P(`${late.map(o => o.id).join("、")} 已标记为经人工确认的例外。`));
      }],
      ["放弃这条约束", () => {
        add(el("div", {className: "msg me", textContent: "放弃这条约束"}));
        bot(P("好的，保持原来的排班。"));
      }]]));
  }
  commit("");
  if (!list.length) return bot(P("已加入约束。现有排班本来就满足，不需要调整。"));
  const direct = list.filter(o => before[o.id] !== null && (isBlocked(c, o, before[o.id]) || rainy(c, before[o.id])));
  const kids = [P(`已加入约束并重新排班，共调整 ${list.length} 张工单。`), changeTable(list, before, p)];
  if (direct.length && direct.length < list.length)
    kids.push(P(`直接受影响的是 ${direct.map(o => o.id).join("、")}。其他工单一起调整，是为了避开相邻设施，并守住 48 小时期限和每晚 ${c.crew} 个作业的上限。`));
  bot(...kids);
}

function whyNot(o, n) {
  if (level(o) === "high" && n > 1 && !cons.relaxed.includes(o.id)) return "超过 48 小时期限";
  if (rainy(cons, n)) return "降雨超过阈值";
  if (isBlocked(cons, o, n)) return "已有约束，不能作业";
  const on = ORDERS.filter(q => q !== o && plan[q.id] === n), near = on.filter(q => FAC[o.fac].near.includes(q.fac));
  if (near.length) return `相邻的${[...new Set(near.map(q => FAC[q.fac].name))].join("、")} 当晚封道`;
  if (on.length >= cons.crew) return `当晚已有 ${on.length} 个作业`;
  return null;
}
async function explain(o, review) {
  if (!await trace({type: "explain", order: o.id, topic: review ? "review" : "schedule"}, [review ? "读取感知层证据" : "读取排班与约束"])) return;
  const n = plan[o.id], link = ["查看证据", () => open(o.id), true];
  if (review) {
    const kids = [P(o.why ? `${label(o)}需要复核：${o.why}` : `${label(o)}不需要复核，各来源结论一致，置信度 ${o.conf.toFixed(2)}。`),
      ...scoreBars(o), P(`严重度 ${o.sev.toFixed(2)}，${LEVEL[level(o)]}；置信度 ${o.conf.toFixed(2)}。`)];
    if (done[o.id]) kids.push(P(`复核结论：${RESULT[done[o.id].result].name}。`));
    return bot(...kids, choices([link]));
  }
  if (cons.skip.includes(o.id)) return bot(P(`${label(o)}已由人工判为误报，移出排班。`), choices([link]));
  if (waiting(o)) return bot(P(`${label(o)}还没有排入：在现有约束下，没有满足全部规则的排法。`), choices([["查看处理办法", () => settle(clone(cons), plan, [])], link]));
  if (n === null) return bot(P(level(o) === "low" ? `${label(o)}为低风险，本周没有合适的窗口，暂不排入。` : `${label(o)}本周排不进去，已由人工确认延后。`), choices([link]));
  const mates = ORDERS.filter(q => q !== o && plan[q.id] === n);
  const limit = {high: "须在 48 小时内处理", mid: "须在 7 天内处理", low: "可以不排入本周，有空余窗口时补充"}[level(o)];
  const items = [`严重度 ${o.sev.toFixed(2)}，${LEVEL[level(o)]}，${limit}`,
    mates.length ? `同晚还有 ${mates.map(label).join("、")}，` + (mates.every(q => q.fac === o.fac) ? "为同一设施" : "两处设施不相邻") : "当晚没有其他作业",
    `当晚降雨 ${cons.rain[n]} mm/h，未超过 ${RAIN_MAX} mm/h；预计延误 ${delay(o, n).toFixed(1)} 分钟（示意）`];
  if (cons.relaxed.includes(o.id) && n > 1) items.push("超过 48 小时，已由人工确认");
  const own = given && given.plan[o.id] === n ? given.records[o.id].reasons : [];
  const groups = {};
  DAYS.forEach((d, i) => { const w = i === n ? null : whyNot(o, i); if (w) (groups[w] = groups[w] || []).push(d); });
  const others = Object.entries(groups).map(([w, d]) => [d.join("、"), w]);
  const kids = [P(`${label(o)}排在${where(n)}，理由如下：`), UL(items), ...(own.length ? [P("协调模块给出的理由："), UL(own)] : [])];
  if (others.length) kids.push(P("其他夜晚排不了的原因："), UL(others.map(([d, r]) => `${d}：${r}`)));
  bot(...kids, choices([...(o.why ? [["为什么要复核？", `${o.id} 为什么要复核？`]] : []), link]));
}
async function severityAnswer(q) {
  if (!await trace({type: "compare_severity", ...(q.sample ? {crack: q.sample[0], fan: q.sample[1]} : q.orders.length ? {orders: q.orders} : {facility: q.facs.length ? q.facs : "all"})}, ["读取同一场景的融合结果", "比较严重度，并用第二种尺度核对"])) return;
  const go = f => ["在工单队列中查看", () => { open(ranked(f).rows[0]?.order_id || ORDERS.find(o => o.fac === f).id); $("filter").value = f; drawQueue(); }, true];
  const say = v => { const [head, lines] = verdictText(...v); return [P(head + "。"), ...lines.map(P)]; };
  if (q.sample) {
    const [cl, fl] = q.sample, c = CASES.samples.crack[cl], f = CASES.samples.fan[fl], v = CASES.cases[`${cl}/${fl}`], t = PAIR_TEST[0];
    const names = {crack: LV.crack[cl] + "裂缝", fan: fl === "normal" ? "正常风机" : LV.fan[fl] + "异响"}, of = {crack: c, fan: f};
    const row = k => el("tr", {}, ...[names[k], of[k].probability, of[k].degree, of[k].severity].map(x => el("td", {textContent: typeof x === "number" ? x.toFixed(2) : x})));
    const rest = say([v, of[v.more_severe], of[v.less_severe], names[v.more_severe], names[v.less_severe]]);
    if (cl === "tiny" && fl === "strong") rest.push(P(`在 ${t.pairs.toLocaleString("en-US")} 组这类样本中，只看异常概率有 ${(t.probability_tied * 100).toFixed(0)}% 分不出高低，所以要乘上程度。`));
    return bot(P("取两个真实测试样本比较："), el("table", {}, el("tr", {}, ...["样本", "异常概率", "程度", "严重度"].map(t => el("th", {textContent: t}))), row("crack"), row("fan")), ...rest);
  }
  if (q.orders.length > 1) {
    const [x, y] = q.orders, f = byId[x].fac;
    if (byId[y].fac !== f) return bot(P(`${x} 在${FAC[f].name}，${y} 在${FAC[byId[y].fac].name}。目前只比较同一场景内的病害。`));
    const {rows, pairs} = ranked(f), c = pairs.find(c => [x, y].every(i => i === c.more_severe || i === c.less_severe));
    if (!c) return bot(P("其中有工单已判为误报，不再参与比较。"));
    const find = i => rows.find(r => r.order_id === i);
    return bot(...say([c, find(c.more_severe), find(c.less_severe), orderName(c.more_severe), orderName(c.less_severe)]), choices([go(f)]));
  }
  const facs = q.facs.length ? q.facs : q.orders.length ? [byId[q.orders[0]].fac] : Object.keys(FAC);
  if (facs.length === 1) {
    const top = topVerdict(facs[0]);
    return bot(P(`${space(facs[0])}的工单按严重度排序：${ranked(facs[0]).rows.map(x => `${orderName(x.order_id)} ${x.severity.toFixed(2)}`).join("，")}。`), ...(top ? say(top) : []), choices([go(facs[0])]));
  }
  bot(P("各场景最严重的工单："), UL(facs.map(f => { const v = topVerdict(f), x = ranked(f).rows[0];
    return x ? `${FAC[f].name}：${orderName(x.order_id)}，严重度 ${x.severity.toFixed(2)}${v && v[0].verdict === "tentative" ? "，暂定" : ""}` : `${FAC[f].name}：没有工单`; })), choices([go(facs[0])]));
}
async function listReview() {
  if (!await trace({type: "list_review"}, ["读取感知层复核标记"])) return;
  const list = pending(), total = ORDERS.filter(o => o.why).length, groups = {};
  if (!list.length) return bot(P(`${total} 张需要复核的工单都已处理。`));
  list.forEach(o => (groups[o.kind] = groups[o.kind] || []).push(o));
  const high = list.filter(o => level(o) === "high");
  bot(P(list.length === total ? `共有 ${total} 张工单需要人工复核：` : `还有 ${list.length} 张工单待复核，已处理 ${total - list.length} 张：`),
    el("table", {}, el("tr", {}, el("th", {textContent: "原因"}), el("th", {textContent: "工单"})),
      ...Object.entries(groups).map(([k, v]) => el("tr", {}, el("td", {textContent: k}), el("td", {textContent: v.map(label).join("、")})))),
    ...(high.length ? [P(`其中高风险 ${high.length} 张，建议优先核查：${high.map(o => o.id).join("、")}。`)] : []),
    choices([["打开工单队列", () => { open(list[0].id); $("filter").value = "todo"; drawQueue(); }, true]]));
}
function undoAll() {
  const before = plan, c = {...fresh(), skip: cons.skip}, p = solve(c);
  const had = consTags().length;
  if (had) record("清除全部约束");
  if (violations(c, p).length) {
    bot(P("已清除全部约束，复核结论和上传的工单保持不变。"));
    return settle(c, before, []);
  }
  apply(c, p);
  bot(P(had || diff(before, p).length ? "已清除全部约束，恢复初始排班。复核结论保持不变。" : "当前没有约束，已经是初始排班。"));
}

/* ---------- uploads ---------- */
const TYPES = {jpg: "visual", jpeg: "visual", png: "visual", bmp: "visual", wav: "audio", csv: "vibration", txt: "impact_echo", mat: "bearing", json: "orders"};
const MOD_OF = {impact_echo: "audio", bearing: "vibration"};       // evidence source -> modality, when they differ
const MAX_FILE = 15 * 1024 * 1024, MAX_ORDERS = 16, TYPE_NAME = {...MODS, impact_echo: "敲击回波", bearing: "轴承振动", orders: "工单"};
let queued = [];
const typeOf = f => TYPES[f.name.split(".").pop().toLowerCase()];
const readUrl = f => new Promise((ok, fail) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => fail(r.error); r.readAsDataURL(f); });
const fileTag = (f, remove) => el("span", {className: "file"}, `${TYPE_NAME[typeOf(f)]} · ${f.name}`, ...(remove ? [remove] : []));
function drawFiles() {
  $("files").hidden = !queued.length;
  $("files").replaceChildren(...queued.map(f => {
    const x = el("button", {type: "button", textContent: "×", onclick() { queued = queued.filter(q => q !== f); drawFiles(); }});
    x.setAttribute("aria-label", `移除 ${f.name}`);
    return fileTag(f, x);
  }));
}
function pickFiles(list) {
  for (const f of list) {
    if (!typeOf(f)) toast(`不支持 ${f.name}。可以上传 jpg、png、bmp、wav、csv、txt、mat 和 json。`);
    else if (f.size > MAX_FILE) toast(`${f.name} 超过 15 MB`);
    else if (queued.some(q => typeOf(q) === typeOf(f))) toast(`一次只能上传一个${TYPE_NAME[typeOf(f)]}文件`);
    else queued.push(f);
  }
  drawFiles();
  $("input").focus();
}
async function steps(title, code) {
  const id = session, box = add(el("div", {className: "steps"}, title, el("code", {textContent: code})));
  return async (t, ok = true) => {
    await wait(350);
    if (id !== session) return false;
    box.append(el("div", {textContent: (ok ? "✓ " : "✗ ") + t}));
    log.scrollTop = log.scrollHeight;
    return true;
  };
}

// Put orders into the queue, then solve the schedule again.
function settle(c, before, changed) {
  for (const o of ORDERS) if (!(o.id in plan)) plan[o.id] = null;
  const p = solve(c, before), late = violations(c, p), list = ORDERS.filter(o => before[o.id] !== p[o.id]);
  if (!late.length) {
    record(`${changed.length ? changed.join("、") + " 更新后" : ""}重新排班，调整 ${list.length} 张工单`);
    apply(c, p);
    return bot(P(list.length ? `排班已同步更新，涉及 ${list.length} 张工单：` : "现有排班仍然满足全部规则，不需要调整。"), ...(list.length ? [changeTable(list, before, p)] : []));
  }
  // No schedule keeps every rule: keep the current one and let the user decide.
  prev = null;
  cons = c;
  plan = Object.fromEntries(ORDERS.map(o => [o.id, c.skip.includes(o.id) ? null : before[o.id] ?? null]));
  for (const o of ORDERS) if (plan[o.id] !== null && (rainy(c, plan[o.id]) || isBlocked(c, o, plan[o.id]))) plan[o.id] = null;
  draw();
  const base = cons, more = {...clone(c), crew: c.crew + 1}, q = solve(more, before), extra = !violations(more, q).length;
  const use = (text, c2, p2, note) => () => {
    add(el("div", {className: "msg me", textContent: text}));
    if (cons !== base) return bot(P("排班在此期间已经改过，请重新选择。"));
    const moved = ORDERS.filter(o => before[o.id] !== p2[o.id]);
    record(`${text}。调整 ${moved.length} 张工单`);
    apply(c2, p2);
    bot(P(`已更新排班，涉及 ${moved.length} 张工单。${note}`), changeTable(moved, before, p2));
  };
  const relaxed = {...clone(c), relaxed: [...new Set([...c.relaxed, ...late.map(o => o.id)])]};
  bot(P("现在没有满足全部规则的排法。按原来的人手，最好的结果是："),
    UL(late.map(o => p[o.id] === null ? `${label(o)}：本周排不进去` : `${label(o)}：只能排到${where(p[o.id])}，超过 48 小时`)),
    P("排班暂未改动，请决定："), choices([
      ...(extra ? [[`每晚增加到 ${more.crew} 个作业`, use(`每晚增加到 ${more.crew} 个作业`, more, q, "全部高风险工单都在 48 小时内。")]] : []),
      ["接受延后", use("接受延后", relaxed, p, `${late.map(o => o.id).join("、")} 已标记为经人工确认的例外。`)]]));
}
function commitOrders(list) {
  const before = {...plan}, c = clone(cons), ids = list.map(o => o.id);
  for (const o of list) { setOrder(o); delete done[o.id]; }
  ORDERS.sort((a, b) => a.id < b.id ? -1 : 1);
  c.skip = c.skip.filter(i => !ids.includes(i));
  c.relaxed = c.relaxed.filter(i => !ids.includes(i));
  drawPick();
  settle(c, before, ids);
}
const room = added => {
  const n = ORDERS.length + added;
  if (n <= MAX_ORDERS) return true;
  bot(P(`页面内置排班最多支持 ${MAX_ORDERS} 张工单，加入后会有 ${n} 张。可以点“重新开始”清空上传的内容。`));
  return false;
};

/* work orders in the interface format: read in the page, no service needed */
function checkOrders(data) {
  const list = Array.isArray(data) ? data : [data], errors = [], seen = new Set(), unit = x => typeof x === "number" && x >= 0 && x <= 1;
  if (!list.length) errors.push("文件里没有工单");
  list.forEach((r, i) => {
    const bad = t => errors.push(`${typeof r?.order_id === "string" ? r.order_id : `第 ${i + 1} 条`}：${t}`);
    if (!r || typeof r !== "object" || !/^W\d{3}$/.test(r.order_id)) return bad("order_id 应为 W 加三位数字");
    if (seen.has(r.order_id)) bad("编号重复");
    seen.add(r.order_id);
    if (!Object.hasOwn(FAC, r.facility_id)) bad(`facility_id 应为 ${Object.keys(FAC).join("、")}`);
    if (!Object.hasOwn(DEFECT, r.defect_type)) bad(`defect_type 应为 ${Object.keys(DEFECT).join("、")}`);
    if (!unit(r.severity) || !unit(r.confidence)) bad("severity 和 confidence 应在 0 到 1 之间");
    if (typeof r.need_review !== "boolean") bad("need_review 应为 true 或 false");
    const ev = r.evidence, have = ev && typeof ev === "object" ? Object.keys(MODS).filter(m => ev[m]) : [];
    if (!have.length) return bad("evidence 至少需要一类来源");
    if (have.some(m => !unit(ev[m].score) || typeof ev[m].note !== "string")) return bad("每类来源需要 score 和 note");
    const claim = ["visual", "audio"].some(m => ev[m] && ev[m].score >= .5);
    if (!r.need_review && (r.confidence < .6 || have.length === 1 || (claim && r.severity < .5))) bad("按复核规则，need_review 应为 true");
  });
  return [list, errors];
}
const plain = r => JSON.stringify([r.order_id, r.facility_id, r.defect_type, r.severity, r.confidence, r.need_review,
  Object.keys(MODS).map(m => r.evidence[m] ? [r.evidence[m].score, r.evidence[m].note] : null)]);
async function importOrders(file) {
  const step = await steps("读取工单文件", file.name);
  let list, errors;
  try { [list, errors] = checkOrders(JSON.parse((await file.text()).replace(/^\uFEFF/, ""))); } catch { errors = ["文件不是有效的 JSON"]; }
  if (!await step(errors.length ? "格式校验未通过" : `格式校验通过，共 ${list.length} 张工单`, !errors.length)) return;
  if (errors.length) return bot(P("这个文件没有导入，请修改后再上传："), UL(errors.slice(0, 6).concat(errors.length > 6 ? [`另有 ${errors.length - 6} 处问题`] : [])));
  const fresh = list.filter(r => !byId[r.order_id] || plain(byId[r.order_id].raw) !== plain(r));
  if (!fresh.length) return bot(P("文件里的工单和当前完全一致，排班不变。"));
  if (!room(fresh.filter(r => !byId[r.order_id]).length)) return;
  const orders = fresh.map(r => {
    const old = byId[r.order_id], img = {};
    for (const m in MODS) if (old && old.ev[m] && r.evidence[m] && old.ev[m].score === r.evidence[m].score && old.ev[m].note === r.evidence[m].note) img[m] = media(old, m);
    if (img.audio) img.wav = sound(old);
    return makeOrder({...r, evidence: Object.fromEntries(Object.keys(MODS).map(m => [m, r.evidence[m] || null]))}, {imported: true, media: img,
      kind: "感知层标记复核", why: "导入的工单标记为需要复核，文件中没有写明原因。",
      summary: bare(r)});
  });
  const added = orders.filter(o => !byId[o.id]), updated = orders.filter(o => byId[o.id]);
  bot(P(`已导入 ${orders.length} 张工单：新增 ${added.length} 张，更新 ${updated.length} 张。`),
    UL(orders.slice(0, 8).map(o => `${label(o)}，严重度 ${o.sev.toFixed(2)}，${LEVEL[level(o)]}`).concat(orders.length > 8 ? [`另有 ${orders.length - 8} 张`] : [])));
  commitOrders(orders);
}

/* photos, recordings and vibration tables: scored by python -m perception.serve */
async function health() {
  let s = "down";
  try { s = (await getJson("/api/health")).models ? "ready" : "none"; } catch { /* the service was closed */ }
  $("service").textContent = {ready: "识别模型已就绪", none: "识别模型未载入", down: "服务未连接"}[s];
  $("service").className = "chip " + {ready: "ok", none: "none", down: "todo"}[s];
  return s;
}
function reviewKind(x) {
  const t = x.reasons.join("；");
  return /无法确认|无渗水/.test(t) ? "病害超出识别范围" : x.conflict >= .3 && /置信度低于/.test(t) ? "证据互相矛盾" : /单一来源/.test(t) ? "只有一个来源"
    : /置信度低于/.test(t) ? "置信度不足" : "程度需要核查";
}
async function perceive(files, to) {
  const kinds = files.map(typeOf), names = files.map(f => f.name).join("、");
  const again = more => () => run(() => perceive(files, {...to, ...more}));
  const service = await health();
  if (service === "down") return bot(P("本机服务没有响应，请检查服务窗口是否还开着，然后刷新页面。"));
  if (service === "none") return bot(P("这台电脑没有载入识别模型，暂时不能识别照片、录音和振动数据。"),
    P("请按 perception/README.md 配置环境并准备模型权重，再重新启动服务。工单 JSON 不需要模型，可以直接上传。"));
  const fanKinds = kinds.filter(k => k === "audio" || k === "bearing"), hasFan = fanKinds.length > 0;
  if (!to.order && !to.fac) {
    if (hasFan) to = {...to, fac: "T1"};                           // the fan models only apply to the tunnel
    else if (kinds.includes("visual")) return bot(P(`${names} 属于哪处设施？将为它新建工单。`),
      choices(Object.keys(FAC).filter(f => f !== "T1" || !kinds.includes("vibration")).map(f => [FAC[f].name, again({fac: f})])),
      P("如果要补充到已有工单，请上传时写上编号，例如“W006”。"));
  }
  if (!to.order && !hasFan && !kinds.includes("visual")) {
    const bridge = kinds.includes("vibration");
    const at = ORDERS.filter(o => (bridge ? o.fac !== "T1" : !isFan(o.raw)) && !o.imported && (!to.fac || o.fac === to.fac));
    return bot(P(`${bridge ? "振动数据反映整座桥的状态，需要补充到一张桥梁工单。" : "敲击回波用来核实混凝土内部，需要补充到一张已有的工单。"}选择哪一张？`), choices(at.map(o => [`${o.id} ${FAC[o.fac].name}`, again({order: o.id})])));
  }
  if (kinds.includes("audio") && !to.fan) {
    const m = files[kinds.indexOf("audio")].name.match(/id_?(\d\d)/i);
    if (m && ["00", "02", "04", "06"].includes(m[1])) to = {...to, fan: m[1]};
    else return bot(P("这段录音来自哪台风机？模型要和同一台风机的正常声音比较。"), choices(["00", "02", "04", "06"].map(i => [`风机 ${i}`, again({fan: i})])));
  }
  if (!to.order && !room(hasFan && fanKinds.length < kinds.length ? 2 : 1)) return;

  const id = session, target = to.order && byId[to.order];
  const step = await steps("读取上传文件", JSON.stringify({type: "perceive", files: files.map(f => f.name), ...(to.order ? {order: to.order} : {facility: to.fac}), ...(to.fan ? {fan: to.fan} : {})}));
  await step(`识别文件类型：${kinds.map(k => TYPE_NAME[k]).join("、")}`);
  let urls, reply;
  try {
    urls = await Promise.all(files.map(readUrl));
    const r = await fetch("/api/perceive", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({
      files: files.map((f, i) => ({name: f.name, data: urls[i].slice(urls[i].indexOf(",") + 1)})), facility: to.fac || null, fan: to.fan || null,
      next_id: Math.max(...ORDERS.map(o => +o.id.slice(1))) + 1,
      order: target ? {order_id: target.id, facility_id: target.fac, defect_type: target.raw.defect_type, state: target.state, imported: target.imported} : null})});
    reply = await r.json();
  } catch { reply = {error: "本机服务没有响应，请检查服务窗口是否还开着。"}; }
  if (id !== session) return;
  if (reply.error) { await step("没有得到识别结果", false); return id === session && bot(P(reply.error)); }
  if (!await step("运行识别模型，得到评分和证据图") || !await step("按融合规则计算严重度和置信度")) return;

  const keep = [];
  for (const x of reply.orders) {
    const r = x.record, old = byId[r.order_id], img = old ? Object.fromEntries(Object.keys(MODS).map(m => [m, media(old, m)])) : {};
    if (old) img.wav = sound(old);
    Object.assign(img, x.figures);
    if (x.figures.audio && kinds.includes("audio")) img.wav = urls[kinds.indexOf("audio")];
    const o = makeOrder(r, {summary: x.summary, state: x.state, media: img, kind: reviewKind(x), why: x.reasons.join("；") + "。"});
    const create = x.updated || x.abnormal, main = Object.keys(x.figures)[0];
    const s = x.summary, has = Object.keys(MODS).filter(m => o.ev[m]), namesOf = list => list.map(m => srcName(r, m)).join("、");
    bot(P(x.updated ? `已把${namesOf(Object.keys(x.figures))}证据${x.replaced.length ? "换到" : "补充到"}${gap(label(o))}，严重度从 ${old.sev.toFixed(2)} 变为 ${o.sev.toFixed(2)}。`
        : create ? `已新建 ${label(o)}，${has.length > 1 ? `融合了${namesOf(has)}${has.length === 3 ? "三" : "两"}类来源` : `目前只有${srcName(r, has[0])}一类来源`}。` : `${space(o.fac)}的${namesOf(has)}没有发现异常，不新建工单，排班不变。`),
      el("button", {type: "button", className: "shot", title: "点击放大", onclick: () => zoom(img[main], o.ev[main].note)}, el("img", {src: img[main], alt: o.ev[main].note, onload() { log.scrollTop = log.scrollHeight; }})),
      ...scoreBars(o), ...has.filter(m => x.figures[m]).map(m => P(`${srcName(r, m)}：${o.ev[m].note}`)),
      ...(create ? [P(`严重度 ${o.sev.toFixed(2)}（异常概率 ${s.probability.toFixed(2)} × 程度 ${s.degree.toFixed(2)}），${LEVEL[level(o)]}；置信度 ${o.conf.toFixed(2)}。` + (o.why ? `需要复核：${o.why}` : "不需要复核。"))] : []),
      ...x.warnings.map(P), ...(create ? [choices([["查看工单", () => open(o.id), true]])] : []));
    if (create) keep.push(o);
  }
  if (!keep.length) return record(`上传 ${names}，未发现异常`);
  record(`上传 ${names}，${keep.map(o => (byId[o.id] ? "更新 " : "新建 ") + o.id).join("，")}`);
  if (keep.length === 2) {
    keep.forEach(setOrder);
    const [a, b] = keep.map(o => o.summary), c = compare(a, b), of = i => i === a.order_id ? a : b;
    const [head, lines] = verdictText(c, of(c.more_severe), of(c.less_severe), orderName(c.more_severe), orderName(c.less_severe));
    bot(P(head + "。"), ...lines.map(P));
  }
  commitOrders(keep);
}
// Run a follow-up started by a button, with the same lock as a typed command
async function run(fn) {
  if (busy) return;
  busy = true;
  const id = session;
  try { await fn(); } finally { if (id === session) busy = false; }
}
function upload(files, text) {
  return run(async () => {
    const id = session, photo = files.find(f => typeOf(f) === "visual"), box = el("div", {className: "msg me"}, text, el("div", {}, ...files.map(f => fileTag(f))));
    add(box);
    if (photo) {
      const img = el("img", {src: await readUrl(photo), alt: photo.name});
      box.append(img);
      await img.decode().catch(() => img.remove());
      log.scrollTop = log.scrollHeight;
    }
    if (id !== session) return;
    const q = parse(text), table = files.find(f => typeOf(f) === "orders"), rest = files.filter(f => f !== table);
    const bad = q.orders.filter(i => !byId[i]);
    if (bad.length) return bot(P(`没有找到工单 ${bad.join("、")}，文件没有处理。`));
    if (q.orders.length > 1) return bot(P("一次只能补充一张工单，请只写一个编号。"));
    if (q.facs.length > 1) return bot(P("一次只能处理一处设施，请分开上传。"));
    if (table) await importOrders(table);
    if (rest.length && id === session) {
      const fan = text.match(/风机\s*(0[0246])(?!\d)/);
      await perceive(rest, {order: q.orders[0], fac: q.facs[0], fan: fan && fan[1]});
    }
  });
}
function drawPick() {
  const v = $("pick").value;
  $("pick").replaceChildren(...ORDERS.map(o => el("option", {value: o.id, textContent: label(o)})));
  $("pick").value = byId[v] ? v : ORDERS[0].id;
}

// typed: written by the user. Buttons send fixed sentences, which the keyword rules always understand.
async function send(text, typed) {
  text = text.trim();
  if (!text || busy) return;
  busy = true;
  const id = session;
  add(el("div", {className: "msg me", textContent: text}));
  try { await (typed && model.ready ? ask(text) : handle(text)); } finally { if (id === session) busy = false; }
}
/* ---------- plan.json from the coordination module ---------- */
let given = null, noPlan = "";                                     // given: {plan, records} when plan.json passes every check
function readPlan() {
  given = null;
  if (GIVEN === null) return ["plan.json 尚未提供"];
  if (!Array.isArray(GIVEN) || !GIVEN.length) return ["plan.json 无法读取"];
  const time = GIVEN.map(r => [new Date(r?.start), new Date(r?.end)]);
  if (GIVEN.some((r, i) => !r || !byId[r.order_id] || time[i].some(t => isNaN(t)) || !Array.isArray(r.reasons)) ||
      new Set(GIVEN.map(r => r.order_id)).size !== GIVEN.length) return ["plan.json 的工单号、时间或理由不符合约定"];
  const first = midnight(new Date(Math.min(...time.map(t => t[0]))));
  if (first <= today()) return [`plan.json 从 ${iso(first)} 开始，已经过期`];
  if (time.some(([s, e]) => e <= s || iso(s) !== iso(e) || e.getHours() * 60 + e.getMinutes() > 300)) return ["plan.json 有作业不在 00:00–05:00 窗口内"];
  if (time.some(([s]) => daysBetween(first, s) > 6)) return ["plan.json 超出 7 天"];
  setStart(plus(first, -1));
  const p = Object.fromEntries(ORDERS.map(o => [o.id, null])), c = {...fresh(), rain: Array(7).fill(0)};
  GIVEN.forEach((r, i) => { p[r.order_id] = daysBetween(first, time[i][0]); });
  const late = violations(c, p);
  if (late.length) return [`plan.json 中 ${late.map(o => o.id).join("、")} 没有按期限排入`];
  if (!verify(c, p)) return ["plan.json 有夜晚超过作业数上限，或相邻设施同夜封道"];
  given = {plan: p, records: Object.fromEntries(GIVEN.map(r => [r.order_id, r]))};
  return [];
}
function exportPlan() {
  const out = ORDERS.map(o => [o, planRecord(o)]), left = out.filter(([, r]) => !r).map(([o]) => o.id);
  const a = el("a", {href: URL.createObjectURL(new Blob([JSON.stringify(out.map(([, r]) => r).filter(Boolean), null, 2) + "\n"], {type: "application/json"})), download: "plan.json"});
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
  toast(left.length ? `已导出 plan.json。${left.join("、")} 没有排入，不在文件中。` : "已导出 plan.json");
}

/* ---------- saved session: kept by the service in runtime/session.json ---------- */
// A session belongs to one version of the shared files.
const BASE = [...new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(JSON.stringify([RAW, FACILITIES, GIVEN]))))]
  .map(x => x.toString(16).padStart(2, "0")).join("");
let ready = false, saveTimer, saving = Promise.resolve();
const published = o => RAW.includes(o.raw);
const touched = () => Object.keys(done).length > 0 || consTags().length > 0 || cons.skip.length > 0 || ORDERS.some(o => !published(o));
function save() {
  if (!ready) return;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    const body = JSON.stringify({session: {base: BASE, start: iso(START), rain: RAIN, orders: ORDERS.filter(o => !published(o)), cons, plan, done, history}});
    saving = saving.then(() => fetch("/api/session", {method: "POST", headers: {"Content-Type": "application/json"}, body}))
      .then(r => { if (!r.ok) throw new Error(r.status); }).catch(() => toast("刚才的改动没有保存，请检查服务窗口。"));
  }, 300);
}
function begin() {
  session++;
  busy = false;
  resetOrders();
  setStart(today());
  queued = [];
  drawFiles();
  prev = null;
  done = {};
  history = [];
  mod = null;
  $("filter").value = "all";
  $("toast").hidden = true;
  log.replaceChildren();
  noPlan = readPlan().join("；");
  if (!given) setStart(today());
  RAIN.splice(0, 7, ...(given ? Array(7).fill(0) : [0, 0.4, 0, 3.2, 0, 0, 0.8]));
  cons = fresh();
  plan = given ? {...given.plan} : Object.fromEntries(ORDERS.map(o => [o.id, null]));
}
function finish() {
  cur = (pending()[0] || ORDERS[0]).id;
  drawPick();
  $("pick").value = cur;
  show("chat");
  ready = true;
}
function start() {
  begin();
  record(`读取 ${ORDERS.length} 张工单，${given ? "采用协调模块的 plan.json" : "生成初始排班"}`);
  finish();
  const p = given ? plan : solve(cons), fits = !violations(cons, p).length;
  bot(P(`已读取 ${ORDERS.length} 张工单，${given ? "并采用协调模块提供的排班" : fits ? "并生成未来 7 天的排班" : "正在安排未来 7 天的排班"}。你可以增加约束、询问某张工单、比较同一场景的严重程度，也可以上传照片、录音、敲击回波、振动数据或工单文件，排班会同步更新。`));
  if (fits) { plan = p; draw(); } else settle(cons, plan, []);
}
function restore(s) {
  begin();
  setStart(new Date(s.start + "T00:00"));
  if (START < today()) given = null;
  s.orders.forEach(setOrder);
  ORDERS.sort((a, b) => a.id < b.id ? -1 : 1);
  RAIN.splice(0, 7, ...s.rain);
  ({cons, plan, done, history} = s);
  finish();
  draw();
  bot(P(`已恢复上次的内容：${ORDERS.length} 张工单，已复核 ${Object.keys(done).length} 张，约束 ${consTags().length} 条。`));
  if (START >= today()) return;
  bot(P(`这份排班从 ${s.start} 开始，今天是 ${iso(today())}。更新后会清除按星期设置的约束，工单和复核结论保留。`), choices([["从今天重新排班", () => {
    setStart(today());
    const c = {...fresh(), skip: cons.skip};
    plan = Object.fromEntries(ORDERS.map(o => [o.id, null]));
    settle(c, plan, []);
  }]]));
}
$("form").onsubmit = e => {
  e.preventDefault();
  if (busy) return;
  const files = queued, text = $("input").value;
  if (!files.length && !text.trim()) return;
  $("input").value = "";
  queued = [];
  drawFiles();
  files.length ? upload(files, text.trim()) : send(text, true);
};
$("input").onkeydown = e => { if (e.key === "Enter" && e.isComposing) e.preventDefault(); };
$("attach").onclick = () => $("picker").click();
$("picker").onchange = () => { pickFiles([...$("picker").files]); $("picker").value = ""; };
for (const t of ["dragover", "dragleave", "drop"]) document.addEventListener(t, e => {
  if (!e.dataTransfer || !e.dataTransfer.types.includes("Files")) return;
  e.preventDefault();                                              // never navigate away to a dropped file
  const over = !!e.target.closest?.("#chat");
  $("chat").classList.toggle("drop", t === "dragover" && over);
  if (t === "drop" && over) pickFiles([...e.dataTransfer.files]);
});
$("llmkind").append(...SERVICES.map(([t], i) => el("option", {value: i, textContent: t})));
$("llmkind").onchange = () => { pickService(); say(""); };
$("llmurl").oninput = keyHint;
$("llm").onclick = openModel;
$("llmclose").onclick = () => $("llmbox").close();
$("llmbox").onclose = () => { $("llmkey").value = ""; };
$("llmlist").onclick = async () => {
  const r = await modelRequest("/api/llm/models", settings(), "正在获取模型列表…");
  if (!r) return;
  $("llmmodels").replaceChildren(...r.models.map(m => el("option", {value: m})));
  say(r.models.length ? `可用的模型：${r.models.slice(0, 12).join("、")}${r.models.length > 12 ? ` 等 ${r.models.length} 个` : ""}` : "服务没有提供模型列表，请直接填写模型名称。");
};
$("llmform").onsubmit = async e => {
  e.preventDefault();
  const r = await modelRequest("/api/llm", settings(), "正在发送一条测试消息…");
  if (!r) return;
  model = r;
  drawModel();
  $("llmkey").value = "";
  $("llmremove").hidden = false;
  keyHint();
  say(`测试通过，已接入 ${model.model}。`, "good");
};
$("llmremove").onclick = async () => {
  const r = await modelRequest("/api/llm", {remove: true}, "正在移除…");
  if (!r) return;
  model = r;
  drawModel();
  pickService();
  $("llmremove").hidden = true;
  say("已移除接口设置和密钥，改用关键词规则。", "good");
};
$("reset").onclick = () => {
  if (!touched()) return start();
  show("chat");
  bot(P("重新开始会清除上传的工单、约束和复核结论，无法恢复。"), choices([["确认清除", start, true], ["取消", () => bot(P("好的，保持现在的内容。"))]]));
};
$("export").onclick = exportPlan;
$("tabs").onclick = e => { const t = e.target.closest("[data-page]"); if (t) show(t.dataset.page); };
$("filter").append(...Object.entries(FILTER).map(([k, [t]]) => el("option", {value: k, textContent: t})));
$("filter").onchange = pickFirst;
$("view").onclick = e => { if (e.target.dataset.view) setView(e.target.dataset.view); };
setView("grid");
$("pick").onchange = drawApi;
$("zclose").onclick = () => $("zoom").close();
$("zoom").onclick = e => { if (e.target === $("zoom")) $("zoom").close(); };
function drawQuick() {
  const o = ORDERS.find(o => level(o) === "high" && plan[o.id] !== null), r = pending()[0];
  $("quick").replaceChildren(...[o && `${DAYS[plan[o.id]]}晚上${space(o.fac)}不能封道，请重新排班`, "隧道 1 哪个更严重？",
    r && `${r.id} 为什么要复核？`, "列出全部需复核项", `${DAYS[0]}晚上有大雨`].filter(Boolean).map(t => el("button", {type: "button", textContent: t, onclick: () => send(t)})));
}
health();
loadModel();
if (SAVED && SAVED.base === BASE) restore(SAVED);
else {
  start();
  if (SAVED && (SAVED.orders.length || SAVED.cons.blocks.length || Object.keys(SAVED.done).length)) bot(P("共享数据已更新，上次的约束、复核结论和上传的工单不再适用，已重新开始。"));
}
