"""Operator dashboard: what agents spent, what was blocked, and the kill switch."""

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ActionPlane — agent action control</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131822; --panel2: #1a2130; --line: #263145;
    --text: #e6edf7; --dim: #8b9bb4; --ok: #3ddc97; --warn: #ffc857; --bad: #ff6b6b; --accent: #6aa5ff;
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); }
  header {
    display: flex; align-items: center; gap: 16px; padding: 18px 28px;
    border-bottom: 1px solid var(--line); background: linear-gradient(180deg, #131822, #0e131c);
    position: sticky; top: 0; z-index: 5;
  }
  header h1 { font-size: 17px; margin: 0; letter-spacing: .2px; }
  header .tag { font-size: 12px; color: var(--dim); }
  .spacer { flex: 1; }
  input, button, select {
    font: inherit; border-radius: 8px; border: 1px solid var(--line);
    background: var(--panel2); color: var(--text); padding: 8px 12px;
  }
  input { min-width: 260px; }
  button { cursor: pointer; transition: border-color .15s, background .15s; }
  button:hover { border-color: var(--accent); }
  button.danger { border-color: #5a2330; background: #2a1620; color: #ffb3b3; }
  button.danger:hover { border-color: var(--bad); }
  button.good { border-color: #1f4d3c; background: #12241d; color: #b6f0d5; }
  button.good:hover { border-color: var(--ok); }
  main { padding: 24px 28px 60px; max-width: 1180px; margin: 0 auto; }
  section { margin-bottom: 28px; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .12em; color: var(--dim); margin: 0 0 12px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; }
  .card .who { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }
  .card .id { font-weight: 600; }
  .card .owner { font-size: 12px; color: var(--dim); }
  .spend { font-size: 24px; margin: 12px 0 4px; font-variant-numeric: tabular-nums; }
  .of { font-size: 13px; color: var(--dim); }
  .bar { height: 6px; border-radius: 999px; background: #222c3d; margin-top: 12px; overflow: hidden; }
  .bar > div { height: 100%; background: var(--ok); }
  .pill { font-size: 11px; padding: 3px 8px; border-radius: 999px; border: 1px solid var(--line); color: var(--dim); }
  .pill.live { color: var(--ok); border-color: #1f4d3c; }
  .pill.killed { color: var(--bad); border-color: #5a2330; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; color: var(--dim); font-weight: 500; padding: 8px 10px; border-bottom: 1px solid var(--line); }
  td { padding: 8px 10px; border-bottom: 1px solid #1b2331; vertical-align: top; }
  td.mono, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  .out { font-weight: 600; }
  .out.allow { color: var(--ok); }
  .out.needs_approval { color: var(--warn); }
  .out.denied { color: var(--bad); }
  .reason { color: var(--dim); }
  .approval { background: var(--panel); border: 1px solid #4a3a12; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; }
  .approval .head { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  .empty { color: var(--dim); font-size: 13px; padding: 10px 0; }
  .chain { font-size: 13px; }
  .chain.ok { color: var(--ok); }
  .chain.bad { color: var(--bad); }
  .err { color: var(--bad); font-size: 13px; }
</style>
</head>
<body>
<header>
  <h1>ActionPlane</h1>
  <span class="tag">no agent acts without identity, budget, audit, and a kill switch</span>
  <span class="spacer"></span>
  <input id="token" type="password" placeholder="operator token" autocomplete="off" />
  <button id="connect">Connect</button>
  <span id="live" class="pill">offline</span>
</header>

<main>
  <div id="error" class="err"></div>

  <section>
    <h2>Agents today</h2>
    <div id="agents" class="cards"></div>
  </section>

  <section>
    <h2>Kill switch</h2>
    <button id="killAll" class="danger">Stop every agent</button>
    <button id="resumeAll" class="good">Resume every agent</button>
    <span id="killState" class="pill"></span>
  </section>

  <section>
    <h2>Waiting for a human</h2>
    <div id="approvals"></div>
  </section>

  <section>
    <h2>Audit log <span id="chain" class="chain"></span></h2>
    <table>
      <thead><tr><th>#</th><th>time</th><th>agent</th><th>action</th><th>outcome</th><th>cost</th><th>why</th></tr></thead>
      <tbody id="audit"></tbody>
    </table>
  </section>
</main>

<script>
const el = (id) => document.getElementById(id);
let token = sessionStorage.getItem("ap_token") || "";
el("token").value = token;

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { "authorization": "Bearer " + token, "content-type": "application/json", ...(options.headers || {}) },
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function setLive(on) {
  el("live").textContent = on ? "live" : "offline";
  el("live").className = "pill " + (on ? "live" : "killed");
}

function renderAgents(status) {
  el("agents").innerHTML = Object.entries(status.agents).map(([id, a]) => {
    const pct = a.daily_budget_usd ? Math.min(100, (a.spend_usd_today / a.daily_budget_usd) * 100) : 0;
    const color = pct > 90 ? "var(--bad)" : pct > 60 ? "var(--warn)" : "var(--ok)";
    return `<div class="card">
      <div class="who"><span class="id">${id}</span>
        <span class="pill ${a.killed ? "killed" : "live"}">${a.killed ? "stopped" : "running"}</span></div>
      <div class="owner">owner ${a.owner}</div>
      <div class="spend">$${a.spend_usd_today.toFixed(4)}</div>
      <div class="of">of $${a.daily_budget_usd.toFixed(2)} daily budget</div>
      <div class="bar"><div style="width:${pct}%;background:${color}"></div></div>
    </div>`;
  }).join("");
  const g = status.global_kill;
  el("killState").textContent = g.engaged ? ("global stop: " + (g.reason || "no reason given")) : "all clear";
  el("killState").className = "pill " + (g.engaged ? "killed" : "live");
}

function outcomeClass(outcome) {
  if (outcome === "allow") return "allow";
  if (outcome === "needs_approval") return "needs_approval";
  return "denied";
}

function renderAudit(records) {
  const rows = records.filter(r => r.type === "decision").reverse().map(r => `<tr>
      <td class="mono">${r.seq}</td>
      <td class="mono">${(r.ts || "").slice(11, 23)}</td>
      <td>${r.agent}</td>
      <td class="mono">${r.tool}.${r.action}</td>
      <td class="out ${outcomeClass(r.outcome)}">${r.outcome.replace("denied_", "blocked: ")}</td>
      <td class="mono">$${Number(r.cost_usd || 0).toFixed(4)}</td>
      <td class="reason">${r.reason || ""}</td>
    </tr>`).join("");
  el("audit").innerHTML = rows || `<tr><td colspan="7" class="empty">no decisions yet</td></tr>`;
}

function renderApprovals(items) {
  if (!items.length) { el("approvals").innerHTML = `<div class="empty">nothing waiting</div>`; return; }
  el("approvals").innerHTML = items.map(i => `<div class="approval">
      <div class="head">
        <div>
          <div class="mono">${i.tool}.${i.action}</div>
          <div class="owner">${i.agent} · $${Number(i.cost_usd).toFixed(2)} · ${i.reason || "no reason given"}</div>
        </div>
        <div>
          <button class="good" onclick="decideApproval('${i.approval_id}', true)">Approve</button>
          <button class="danger" onclick="decideApproval('${i.approval_id}', false)">Deny</button>
        </div>
      </div>
      <div class="mono owner">${JSON.stringify(i.params)}</div>
    </div>`).join("");
}

async function decideApproval(id, approve) {
  await api(`/v1/approvals/${id}`, { method: "POST", body: JSON.stringify({ approve, by: "operator@dashboard" }) });
  refresh();
}

async function refresh() {
  if (!token) return;
  try {
    const [status, audit, approvals, chain] = await Promise.all([
      api("/v1/status"), api("/v1/audit?limit=100"), api("/v1/approvals"), api("/v1/audit/verify"),
    ]);
    renderAgents(status);
    renderAudit(audit.records);
    renderApprovals(approvals.pending);
    el("chain").textContent = chain.ok
      ? `· ${chain.records} records, hash chain intact`
      : `· TAMPERED at record ${chain.broken_at}: ${chain.reason}`;
    el("chain").className = "chain " + (chain.ok ? "ok" : "bad");
    el("error").textContent = "";
    setLive(true);
  } catch (err) {
    el("error").textContent = String(err.message || err);
    setLive(false);
  }
}

el("connect").onclick = () => {
  token = el("token").value.trim();
  sessionStorage.setItem("ap_token", token);
  refresh();
};
el("killAll").onclick = async () => {
  await api("/v1/kill", { method: "POST", body: JSON.stringify({ reason: "stopped from dashboard" }) });
  refresh();
};
el("resumeAll").onclick = async () => {
  await api("/v1/resume", { method: "POST", body: JSON.stringify({ reason: "resumed from dashboard" }) });
  refresh();
};

setInterval(refresh, 2000);
refresh();
</script>
</body>
</html>
"""
