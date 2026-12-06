"use strict";
const $ = id => document.getElementById(id);
const pages = ["ask", "impact", "graph", "compare", "settings"];
let repo, activeAsk, graph, points = [], settingsKey = "", symbolSearch = 0, analyzeVersion = 0;
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function action(label, fn) {
  const b = el("button", label);
  b.type = "button";
  b.onclick = fn;
  return b;
}
function panel(title, open = false) {
  const d = el("details"); d.append(el("summary", title)); d.open = open; return d;
}
function info(message) { $("notice").textContent = message; }
function navigate() {
  const page = pages.includes(location.hash.slice(1)) ? location.hash.slice(1) : "ask";
  for (const name of pages) {
    $(name).hidden = name !== page;
    const link = document.querySelector('nav a[href="#' + name + '"]');
    if (name === page) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
}
onhashchange = navigate; navigate();
async function request(path, data, signal) {
  const res = await fetch(path, data ? {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(data), signal} : {signal});
  const result = await res.json();
  if (!res.ok && !result.status) throw new Error(result.error || "Request failed.");
  return result;
}
const serialize = obj => JSON.stringify(obj, null, 2);
function show(value) { return value == null ? "Unavailable" : typeof value === "object" ? serialize(value) : String(value); }
function table(values) {
  const t = el("table");
  for (const [key, value] of Object.entries(values)) {
    const tr = el("tr"); tr.append(el("th", key.replaceAll("_"," ")), el("td",show(value),"text")); t.append(tr);
  }
  return t;
}
function copy(label, text) {
  return action(label, async e => {
    const b = e.currentTarget;
    try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; }
    catch {info("Clipboard unavailable. Select and copy the text manually.");}
  });
}
function pytestCommand(root, instruction) {
  if (!instruction) return;
  const cmd = instruction.replace(/^From the repository root: /, "");
  root.append(el("pre",cmd)); if (cmd.startsWith("python -m pytest")) root.append(copy("Copy command",cmd));
}
async function status(initialize = false) {
  try {
    const s = await request("/api/status"), stages = Object.entries(s.readiness);
    if (initialize) {
      $("jedi").defaultChecked = $("jedi").checked = s.use_jedi;
      $("neo").defaultChecked = $("neo").checked = s.neo4j_configured;
      if (s.neo4j_configured) $("uri").defaultValue = $("uri").value = "";
    }
    const done = stages.filter(([,v])=>v.state === "done").length;
    const failed = stages.filter(([,v])=>v.state === "failed").map(([k])=>k);
    const running = stages.filter(([,v])=>v.state === "running").map(([k])=>k);
    $("ready").textContent = (running.length ? "Warming up: "+running.join(", ") : failed.length ?
      "Warm-up failed: "+failed.join(", ") : done === 4 ? "Ready" : "Warming up") + " · "+done+"/4";
    $("indexNotice").textContent = s.readiness.index.state === "done" ? "" :
      s.readiness.index.state === "failed" ? "Index warm-up failed. Ranked questions may take longer." :
      "Index still building, this question may take longer.";
    $("model").textContent = s.model+" · "+(s.key_present ? "Key present" : "Key missing");
    $("privacy").textContent = "For generated answers, retrieved excerpts are sent to "+s.model+".";
  } catch(e) { $("ready").textContent = "Server unavailable"; }
}
function repoQuery() {
  const query = new URLSearchParams({repo:$("repo").value, use_jedi:$("jedi").checked,
    include_docs:$("docs").checked, max_chars:$("chars").value});
  for (const [name,id] of [["source_roots","roots"],["exclude_dirs","excludes"]]) {
    const lines = $(id).value.split("\n").map(s=>s.trim()).filter(Boolean);
    for (const line of lines.length ? lines : [""]) query.append(name,line);
  }
  return query;
}
async function analyze() {
  const version = ++analyzeVersion, query = repoQuery();
  activeAsk?.abort();
  repo = null; graph = null; points = []; draw();
  for (const id of ["answer","impactResult","arms","symbols","inspect","snippet"]) $(id).replaceChildren();
  $("snapshot").textContent = "Re-analyzing repository…"; info("");
  try {
    const result = await request("/api/analyze?"+query);
    if (version !== analyzeVersion) return;
    repo = result; settingsKey = query.toString();
    $("settingRepo").value = $("repo").value;
    $("snapshot").textContent = [repo.snapshot.slice(0,10),repo.counts.total_nodes+" nodes",
      "commit "+(repo.commit || "unavailable").slice(0,11),repo.dirty == null ? "no Git status" : repo.dirty ? "dirty" : "clean"].join(" · ");
    $("target").value = "";
    for (const id of ["impactSymbol","graphSymbol","compareSymbol"]) $(id).value = repo.default_symbol;
    searchSymbols(""); status();
  } catch(e) {if (version === analyzeVersion) $("snapshot").textContent = e.message;}
}
async function searchSymbols(q) {
  if (!repo) return;
  const seq = ++symbolSearch;
  try {
    const r = await request("/api/symbols?"+new URLSearchParams({q,limit:35,snapshot:repo.snapshot}));
    if (repo && seq === symbolSearch) $("symbols").replaceChildren(...r.symbols.map(s=>new Option(s,s)));
  } catch(e) { info(e.message); }
}
let searchTimer;
for (const field of document.querySelectorAll("input[list=symbols]")) field.oninput = () => {
  clearTimeout(searchTimer); searchTimer = setTimeout(()=>searchSymbols(field.value),140);
};
$("repoForm").onsubmit = e => {e.preventDefault();analyze();};
function applySettings() {
  document.documentElement.dataset.theme = $("theme").value;
  $("repo").value = $("settingRepo").value;
  if (repoQuery().toString() !== settingsKey) analyze(); else {draw();info("Settings applied.");}
}
$("options").onsubmit = e => {e.preventDefault();applySettings();};
$("reset").onclick = () => {$("options").reset();applySettings();};
for (const a of document.querySelectorAll("[data-question]")) a.onclick = e => {
  e.preventDefault(); $("question").value = a.dataset.question;
  if (repo && a.dataset.question.includes("symbol")) $("target").value = repo.default_symbol;
  $("question").focus();
};
function tokens(r) {
  const calls = r.provider_calls || [];
  if (calls.some(c=>c.usage?.input_tokens == null || c.usage?.output_tokens == null)) return null;
  return calls.reduce((sum,c)=>sum+c.usage.input_tokens+c.usage.output_tokens,0);
}
function clarification(r) {return r.clarification_skipped ? "skipped" : r.status==="clarification" ? "asked" : "not needed";}
function sourcePanel(sources) {
  const d = panel("Sources ("+sources.length+")");
  for (const s of sources) {
    d.append(el("code","["+s.id+"] "+s.file+":"+s.start+"-"+s.end+
      (s.selection==="supplemental" ? " · outside graph scope" : "")));
    if (s.owner_symbol) d.append(el("p",s.owner_symbol+" · call at line "+s.call_line));
    d.append(el("pre",s.excerpt));
  }
  return d;
}
function metricsPanel(r, ms) {
  const d = panel("Metrics", $("metrics").checked), times = r.timings_ms || {};
  const bar = el("div",null,"bar"); bar.setAttribute("aria-label","Exclusive query stages, proportional to server elapsed time");
  // Provider timings are nested inside generation. Plot only the parent here.
  for (const name of ["preparation","graph_lookup","embedding_import","embedding_init","retrieval","generation"]) {
    const n = times[name]; if (!n) continue;
    const part = el("span"); part.style.width = (100*n/Math.max(r.elapsed_ms,1))+"%";
    part.title = name+" "+n+" ms"; bar.append(part);
  }
  d.append(el("h2","Query timings (ms)"),bar,el("small","Provider import and request are included in generation. The remaining width is other server work."));
  const stages = Object.fromEntries(["preparation","graph_lookup","embedding_import","embedding_init","retrieval",
    "provider_import","provider_request","generation"].map(k=>[k,times[k]]));
  d.append(table({...stages, server_elapsed:r.elapsed_ms,client_HTTP:ms}),el("h2","Startup at request arrival"),
    table(Object.fromEntries(Object.entries(r.warmup||{}).map(([k,v])=>[k,v.state+" · "+v.elapsed_ms+" ms"]))),
    el("small","Warm-up runs in the background. A cold request can wait for a running stage."),
    el("h2","Provider calls ("+(r.provider_calls||[]).length+")"));
  for (const c of r.provider_calls || []) d.append(table({model:c.reported_model||c.model,status:c.status,
    retries_configured:c.retries_configured,input_tokens:null,output_tokens:null,cached_input_tokens:null,reported_cost:null,...c.usage}));
  d.append(el("h2","Evidence"), table({retrieved_hits:r.retrieved_hits,verified_hits:r.verified_hits,
    model_claim_count:r.model_claim_count,accepted_claims:r.claims?.length,rejected_claims:r.rejected_claims,
    claim_warnings:r.claim_warnings,scoped_chunks:r.scoped_chunk_count,total_chunks:r.total_chunk_count}),
    el("h2","Context"),table({route:r.route,reason:r.reason,operation:r.operation,target:r.target,backend:r.graph_backend,
    snapshot:r.snapshot,commit:r.commit,dirty:r.dirty,skipped_files:r.skipped_files,clarification:clarification(r),cold:r.cold}));
  const raw = panel("Raw model output");raw.append(el("pre",r.raw_answer??"No model output."));d.append(raw,copy("Copy as JSON",serialize(r)));
  return d;
}
function renderAnswer(r, payload, ms) {
  const root = el("article");
  const color = r.status==="answered" ? "ok" : ["partial","unverified","verification_failed"].includes(r.status) ?
    "warn" : ["error","invalid_answer","provider_error"].includes(r.status) ? "error" : "";
  root.append(el("span",r.status||"Unknown","badge "+color));
  if (r.route) root.append(el("span",r.route,"badge"),el("p",r.reason));
  if (payload.clarify === false && !r.clarification_skipped) root.append(el("small","Clarification is off."));
  if (r.clarification_skipped) {
    root.append(el("p",r.error ? "Clarification is off. Repository-wide search was attempted." :
      "Clarification is off. Answered by repository-wide search.","warn"),
      action("Ask with clarification",()=>runAsk({...payload,clarify:true})),el("p",r.clarification_message));
  }
  root.append(el("p",r.answer || r.error,"text"));
  if (r.status === "clarification") for (const sym of r.candidates || [])
    root.append(action(sym,()=>{ $("target").value=sym;runAsk({...payload,symbol:sym}); }));
  if (r.dynamic_warning) root.append(el("p","Dynamic coverage warning: static analysis may miss runtime calls.","warn"));
  for (const warning of r.claim_warnings||[]) {
    const notice = panel("Generated claim needs review", true);
    notice.append(el("p",warning.claim?.text || show(warning)));
    for (const reason of warning.reasons || []) notice.append(el("p",reason));
    if (warning.claim?.evidence_ids?.length) notice.append(el("small","Cited sources: "+warning.claim.evidence_ids.join(", ")));
    root.append(notice);
  }
  pytestCommand(root,r.pytest_instruction);
  if (r.sources?.length) root.append(sourcePanel(r.sources));
  const count = tokens(r);
  const summary = [r.route||"—",(ms/1000).toFixed(2)+" s",count==null?"Tokens unavailable":count+" tokens"].join(" | ");
  root.append(el("p",summary,"numbers"),metricsPanel(r,ms));
  $("answer").replaceChildren(root);
  $("history").prepend(el("li",[payload.question,summary,r.status,clarification(r)].join(" · ")));
}
async function runAsk(payload) {
  activeAsk?.abort();
  const controller = new AbortController(); activeAsk = controller;
  $("cancel").hidden = false; $("answer").replaceChildren();info("Asking…");
  let timedOut = false;
  const slow = setTimeout(()=>info("Still working. A cold index or provider request can take longer."),5000);
  const timeout = setTimeout(()=>{timedOut=true;controller.abort();},300000);
  const start = performance.now();
  try {
    const r = await request("/api/ask",payload,controller.signal);
    if (activeAsk === controller) { info("");renderAnswer(r,payload,Math.round(performance.now()-start)); }
  } catch(e) {
    if (activeAsk === controller) info(controller.signal.aborted ? timedOut ? "Request timed out after 5 minutes." :
      "Request cancelled. Server work already running may finish." : e.message);
  } finally {
    clearTimeout(slow);clearTimeout(timeout);
    if (activeAsk === controller) {activeAsk=null;$("cancel").hidden=true;}
  }
}
$("cancel").onclick = ()=>activeAsk?.abort();
$("askForm").onsubmit = e=>{
  e.preventDefault();if (!repo) return info("Analyze the repository first.");
  runAsk({repo:repo.repo_path,snapshot:repo.snapshot,question:$("question").value,symbol:$("target").value,
    clarify:$("clarify").checked,route:$("mode").value.toLowerCase(),top_k:Number($("topK").value),
    max_hops:$("maxHops").value===""?null:Number($("maxHops").value),include_containers:$("containers").checked,
    neo4j_uri:$("neo").checked?($("uri").value||null):"",neo4j_user:$("neoUser").value});
};


function formTask(form, run) {
  $(form).onsubmit = async e => {
    e.preventDefault(); if (!repo) return info("Analyze the repository first.");
    const button = e.submitter; if (button) button.disabled = true;
    info("Loading…"); try { await run(); info(""); } catch(error) {info(error.message);}
    finally {if (button) button.disabled = false;}
  };
}
formTask("impactForm",async()=>{
  const r = await request("/api/blast?"+new URLSearchParams({symbol:$("impactSymbol").value,
    hop_limit:$("maxHops").value,include_containers:$("containers").checked,snapshot:repo.snapshot}));
  const root=$("impactResult");root.replaceChildren();
  for (const [name,rows] of Object.entries(r.groups)) {
    root.append(el("h2",name+" ("+rows.length+")"));
    if (!rows.length) root.append(el("p","None found."));
    const list=el("ul");for (const row of rows) list.append(el("li",row.id+" · "+row.file+":"+row.line,"numbers"));
    root.append(list);
  }
  pytestCommand(root,r.pytest_instruction);
});
function draw() {
  const canvas=$("canvas"),ctx=canvas.getContext("2d"),css=getComputedStyle(document.body);
  ctx.fillStyle=css.getPropertyValue("--panel");ctx.fillRect(0,0,canvas.width,canvas.height); if (!graph) return;
  const enabled=new Set([...$("edges").querySelectorAll(":checked")].map(c=>c.value));
  const edges=graph.edges.filter(e=>enabled.has(e[2]));
  const visible=new Set([graph.nodes[0]]),neighbors=new Map();
  for(const [a,b] of edges){
    if(!neighbors.has(a)) neighbors.set(a,[]);
    if(!neighbors.has(b)) neighbors.set(b,[]);
    neighbors.get(a).push(b);neighbors.get(b).push(a);
  }
  for(const id of visible) for(const n of neighbors.get(id)||[]) visible.add(n);
  const nodes=graph.nodes.filter(n=>visible.has(n)),n=nodes.length;
  points=nodes.map((id,i)=>{
    if(i===0)return {id,x:480,y:235};
    const ring=Math.floor(Math.sqrt(i-1)/2)+1;
    const start=4*(ring-1)**2+1,slots=Math.min(n-start,8*ring-4);
    const angle=2*Math.PI*(i-start)/slots;
    const radius=ring/(Math.floor(Math.sqrt(Math.max(0,n-2))/2)+1);
    return {id,x:480+420*radius*Math.cos(angle),y:235+190*radius*Math.sin(angle)};
  });
  const byId=new Map(points.map(p=>[p.id,p]));
  ctx.strokeStyle=css.getPropertyValue("--line");
  for (const [a,b] of edges) {
    const p=byId.get(a),q=byId.get(b);if(!p||!q) continue;
    ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.stroke();
  }
  ctx.font="12px monospace";ctx.textAlign="center";
  for(const p of points){
    ctx.fillStyle=css.getPropertyValue(p.id === $("inspect").value ? "--accent":"--ink");
    ctx.beginPath();ctx.arc(p.x,p.y,5,0,2*Math.PI);ctx.fill();
    if(n<18||p.id===$("inspect").value)ctx.fillText(p.id.split(".").pop(),p.x,p.y+18);
  }
}
async function inspect() {
  const id=$("inspect").value; if (!id || !repo) return;
  const result=await request("/api/symbol?"+new URLSearchParams({id,snapshot:repo.snapshot}));
  if($("inspect").value===id) $("snippet").textContent=id+" · "+result.file+":"+result.start_line+"\n"+result.code_snippet;
  draw();
}
formTask("graphForm",async()=>{
  graph=await request("/api/graph?"+new URLSearchParams({symbol:$("graphSymbol").value,hops:$("hops").value,
    max_nodes:$("maxNodes").value,snapshot:repo.snapshot}));
  $("inspect").replaceChildren(...graph.nodes.map(s=>new Option(s,s)));draw();await inspect();
});
$("edges").onchange=draw;
$("inspect").onchange=()=>inspect().catch(e=>info(e.message));
$("canvas").onclick=e=>{
  const bounds=e.currentTarget.getBoundingClientRect();
  const x=(e.clientX-bounds.left)*960/bounds.width,y=(e.clientY-bounds.top)*470/bounds.height;
  const p=points.find(o=>Math.hypot(o.x-x,o.y-y)<12);
  if(p){$("inspect").value=p.id;inspect().catch(e=>info(e.message));}
};
formTask("compareForm",async()=>{
  $("arms").replaceChildren();
  const r=await request("/api/compare",{repo:repo.repo_path,question:$("compareQuestion").value,
    symbol:$("compareSymbol").value,top_k:Number($("topK").value),snapshot:repo.snapshot});
  for(const [key,arm] of Object.entries(r.arms)){
    const card=el("article");card.append(el("h2",key==="global_dense"?"Global dense":"Graph-scoped hybrid"),
      el("span",arm.status,"badge"),el("p",arm.answer||arm.error||"No generated answer.","text"),
      table({retrieval_ms:arm.retrieval_ms,generation_ms:arm.generation_ms,rejected_hits:arm.rejected_hits}),
      sourcePanel(arm.sources));
    $("arms").append(card);
  }
});
requestAnimationFrame(()=>setTimeout(async()=>{await status(true);analyze();setInterval(status,2500);},0));

