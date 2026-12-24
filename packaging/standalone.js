/* Replaces the local service inside the single-file demo page. Added to index.html by packaging/build_page.py.

   Data and evidence figures are embedded. Uploads are recognised by their content: the results of the
   real models for the sample files were computed when the page was built, other files are refused.
   The language model is called from the browser, so the service has to accept requests from web pages (CORS). */
(() => {
  const data = JSON.parse(document.getElementById("offline").textContent);
  const SESSION = "tjagent-demo-session", LLM = "tjagent-demo-llm", TIMEOUT = 60000;
  const MODALITY = {visual: "visual", audio: "audio", impact_echo: "audio", vibration: "vibration", bearing: "vibration"};
  const fail = text => { throw new Error(text); };

  /* ---------- uploads ---------- */
  async function perceive(q) {
    const files = await Promise.all(q.files.map(async f => {
      const raw = Uint8Array.from(atob(f.data), c => c.charCodeAt(0));
      const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", raw))].map(x => x.toString(16).padStart(2, "0")).join("");
      return data.files[hash] || fail(`${f.name} 不在演示样本中。单文件演示页不含识别模型，只能读取“演示样本”文件夹中的文件。`);
    }));
    const order = q.order, kinds = files.map(f => f.kind), names = list => new Set(list).size < list.length;
    if (names(kinds) || (order && names(kinds.map(k => MODALITY[k])))) fail(data.errors.twice);
    let groups;
    if (order) {
      const state = order.state || (!order.imported && data.base[order.order_id] ? {root: order.order_id, ...data.base[order.order_id]} : null);
      if (!state) fail(`${order.order_id} 来自导入的文件，没有程度测量值，不能直接补充证据。请新建工单。`);
      groups = [{id: order.order_id, scope: `${order.facility_id}:${order.defect_type}`, state, files, updated: true}];
    } else {
      const fan = files.filter(f => ["audio", "bearing"].includes(f.kind)), rest = files.filter(f => !fan.includes(f));
      if (rest.length && !rest.some(f => f.kind === "visual")) fail(rest.map(f => data.scope[`${q.facility}:crack`][f.kind]).find(Boolean) || data.errors.no_image);
      groups = [[rest, "crack"], [fan, "equipment_noise"]].filter(([list]) => list.length).map(([list, defect], i) =>
        ({id: "W" + String(q.next_id + i).padStart(3, "0"), scope: `${q.facility}:${defect}`, state: {root: `${q.facility}:${defect}`}, files: list, updated: false}));
    }
    for (const g of groups) for (const f of g.files) if (data.scope[g.scope][f.kind]) fail(data.scope[g.scope][f.kind]);
    return {orders: groups.map(g => {
      const state = {...g.state}, figures = {}, replaced = [];
      for (const f of g.files) {
        const m = MODALITY[f.kind], item = f.kind === "audio" ? f.fans[q.fan] || fail("请选择这段录音对应的风机编号。") : f;
        if (state[m]) replaced.push(m);
        state[m] = item.id;
        figures[m] = item.figure;
      }
      const r = data.results[[state.root, state.visual, state.audio, state.vibration].map(x => x || "-").join("|")];
      return {...r, record: {...r.record, order_id: g.id}, summary: {...r.summary, order_id: g.id}, state, updated: g.updated, replaced, figures, warnings: g.files.flatMap(f => f.warnings)};
    })};
  }

  /* ---------- language model, the same rules as perception/llm.py ---------- */
  const saved = () => JSON.parse(sessionStorage.getItem(LLM) || "null");
  const open = s => s ? {ready: true, has_key: true, kind: s.kind, base_url: s.base_url, model: s.model} : {ready: false};
  function check(q) {
    const old = saved(), url = q.base_url.trim().replace(/\/+$/, "").replace(/\/chat\/completions$/, "");
    let u;
    try { u = new URL(url); } catch { fail("接口地址不正确，应类似 https://api.example.com/v1 。"); }
    if (!["http:", "https:"].includes(u.protocol) || u.username || u.search || u.hash || /\s/.test(url)) fail("接口地址不正确，应类似 https://api.example.com/v1 。");
    const local = ["127.0.0.1", "localhost"].includes(u.hostname);
    if (u.protocol === "http:" && !local) fail("接口地址应以 https:// 开头，否则密钥会明文传输。");
    const key = q.key.trim() || (old && old.base_url === url ? old.key : "");
    if (!key && !local) fail("请填写密钥。更换服务或接口地址后需要重新填写。");
    if (!/^[\x21-\x7e]*$/.test(key)) fail("密钥中有空格或非英文字符，请重新复制。");
    return {kind: "openai", base_url: url, model: q.model.trim(), key};
  }
  const STATUS = {401: "密钥无效", 402: "账户余额不足", 403: "没有权限使用这个模型", 404: "接口地址或模型名不正确，地址通常以 /v1 结尾", 429: "请求太频繁或额度用完"};
  async function call(s, path, body) {
    const headers = {Accept: "application/json"};
    if (body) headers["Content-Type"] = "application/json";
    if (s.key) headers.Authorization = "Bearer " + s.key;
    let r, text;
    try {
      r = await network(s.base_url + path, {method: body ? "POST" : "GET", headers, body: body && JSON.stringify(body), redirect: "error", credentials: "omit", referrerPolicy: "no-referrer", signal: AbortSignal.timeout(TIMEOUT)});
      text = await r.text();
    } catch (e) {
      fail(e.name === "TimeoutError" ? "大模型在 60 秒内没有响应。" : "连接不上大模型服务。请检查网络和接口地址；如果都没有问题，说明这个服务不允许网页直接访问（CORS），需要换一个服务。");
    }
    let d = null;
    try { d = JSON.parse(text); } catch { /* reported below */ }
    if (!r.ok) {
      const e = d?.error ?? d, detail = String((typeof e === "object" ? e?.message : e) ?? "").replaceAll(s.key || "\0", "***").replace(/\s+/g, " ").slice(0, 160);
      throw Object.assign(new Error(`${STATUS[r.status] || (r.status >= 500 ? "大模型服务出错，请稍后再试" : "请求被拒绝")}（HTTP ${r.status}${detail ? "：" + detail : ""}）。`), {status: r.status});
    }
    return d && typeof d === "object" ? d : fail("接口返回的不是 JSON，请检查接口地址，通常以 /v1 结尾。");
  }
  async function chat(s, text, context, results) {
    if (!s.model) fail("请填写模型名称。");
    const body = {model: s.model, stream: false, response_format: {type: "json_object"}, messages: [{role: "system", content: data.system},
      {role: "user", content: `数据：\n${JSON.stringify(context)}\n\n${results?.length ? `工具结果：\n${JSON.stringify(results)}\n\n` : ""}用户的话：\n${text}`}]};
    let d;
    try { d = await call(s, "/chat/completions", body); } catch (e) {
      if (![400, 422].includes(e.status)) throw e;
      delete body.response_format;                                 // not every model has a JSON mode
      d = await call(s, "/chat/completions", body);
    }
    const choice = d.choices?.[0];
    if (!choice?.message) fail("接口返回的格式不符合约定，请检查接口地址。");
    if (choice.finish_reason === "length") fail("大模型的回答过长，被截断。");
    const answer = String(choice.message.content ?? "").replace(/<think>[\s\S]*?<\/think>/g, "");
    let a;
    try { a = JSON.parse(answer.slice(answer.indexOf("{"), answer.lastIndexOf("}") + 1)); } catch { /* reported below */ }
    const reply = a?.reply || "", unhandled = a?.unhandled || "";
    const tools = a?.tools || [], actions = a?.actions || [], list = v => Array.isArray(v) && v.every(x => x && typeof x === "object" && !Array.isArray(x));
    if (!["tools", "actions", "reply"].some(k => a && k in a) || !list(tools) || !list(actions) || typeof reply !== "string" || typeof unhandled !== "string")
      fail("大模型返回的内容不符合约定格式。");
    return {tools, actions, reply: reply.trim(), unhandled: unhandled.trim()};
  }

  /* ---------- the addresses of perception/serve.py ---------- */
  const POST = {
    "/api/perceive": perceive,
    "/api/session": q => { localStorage.setItem(SESSION, JSON.stringify(q.session)); return {saved: true}; },
    "/api/chat": q => chat(saved() || fail("还没有接入大模型。"), q.text, q.context, q.results),
    "/api/llm/models": async q => {
      const list = (await call(check(q), "/models")).data;
      return {models: Array.isArray(list) ? list.map(m => m?.id).filter(i => typeof i === "string").sort() : []};
    },
    "/api/llm": async q => {
      if (q.remove) { sessionStorage.removeItem(LLM); return open(null); }
      const s = check(q);
      await chat(s, "你能做什么？请在 reply 中用一句话回答。", {});
      sessionStorage.setItem(LLM, JSON.stringify(s));
      return open(s);
    }
  };
  const GET = {
    "/api/health": () => ({models: true}),
    "/api/session": () => { try { return {session: JSON.parse(localStorage.getItem(SESSION))}; } catch { return {session: null}; } },
    "/api/llm": () => open(saved())
  };
  const network = window.fetch.bind(window);
  window.fetch = async (url, options = {}) => {
    if (typeof url !== "string" || !url.startsWith("/")) return network(url, options);
    const json = (body, status = 200) => new Response(JSON.stringify(body), {status});
    if (url.startsWith("/shared/")) return url.slice(8) in data.shared ? json(data.shared[url.slice(8)]) : json({}, 404);
    try { return json(await (options.method === "POST" ? POST[url](JSON.parse(options.body)) : GET[url]())); } catch (e) { return json({error: e.message}, 400); }
  };
  window.OFFLINE = {file: path => data.media[path]};

  addEventListener("click", e => {                                 // the page with the fusion steps
    if (!e.target.closest?.('a[href="/shared/evidence/index.html"]')) return;
    e.preventDefault();
    const html = data.viewer.replace(/(src=")([^":]+)"/g, (all, a, path) => data.media["evidence/" + path] ? `${a}${data.media["evidence/" + path]}"` : all);
    window.open(URL.createObjectURL(new Blob([html], {type: "text/html;charset=utf-8"})));
  }, true);
})();
