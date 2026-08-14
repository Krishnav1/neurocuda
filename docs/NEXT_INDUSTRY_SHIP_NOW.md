# What to build now (NeuroCUDA ignored)

**Date:** 14 August 2026  
**Constraint:** Ship fast. Solo software/architecture. LLMs as the factory. Need something people and companies will actually use.  
**This brief does not use NeuroCUDA as the product.**

---

## 1. The timeline (what the next industries are)

| Horizon | What the money and talent move toward | What a software person can own |
|---------|----------------------------------------|--------------------------------|
| **Now–2027** | Agents that are supposed to *do work* inside companies. Most of them fail in production. | Control, cost, audit, kill-switch, evals — the layer demos skip |
| **2026–2030** | **Physical AI**: robots, warehouses, factories, vehicles. Jensen Huang / Gartner / Goldman are already on this. | Picks-and-shovels: deploy, test, observe, simulate — not the humanoid |
| **2030–2035** | World models (predict what happens next in reality, not the next word). Energy as the hard limit. Biology/dynamics beyond AlphaFold. | Too capital-heavy to start as a solo founder. You arrive here *if* you already own a runtime/control plane |

There is no clean “after AI” noun like “internet.” Chat was wave 1. Wave 2 is **agents that act in software**. Wave 3 is **machines that act in the world**. Wave 4 is **models of the world itself** (physics, molecules). Energy sits under all of them.

Goldman-class numbers (treat as order of magnitude, not accounting): humanoids tens of billions by 2035; broader physical AI much larger. SoftBank has called physical AI a trillion-dollar category. That is the *industry*. It is not what you can deploy next week.

---

## 2. The fact that decides “what now”

Gartner (June 2025, still the 2026 talking point): **over 40% of agentic AI projects canceled by end of 2027** — cost, unclear value, weak risk controls. Not “the model is too dumb.”

Other 2026 signals in the same direction:

- Many enterprises *embed* an agent; far fewer run one that they trust in production.
- Median time-to-value on agent work is months, not days.
- EU AI Act high-risk rules became enforceable August 2026: documented risk, human oversight, evidence of controls.
- MCP (Anthropic’s “USB-C for tools”) is in production stacks. 10k–17k community servers. Enterprises now buy **gateways**: SSO, audit, RBAC, “who did this tool call.” Composio, TrueFoundry, Docker, Cloudflare are already in that race.
- Langfuse, LangSmith, Braintrust, Arize, Datadog LLM obs already exist. A generic “LLM dashboard” is too late.

India-specific: 2,100+ GCCs, ~$100B sector, moving from cheap IT to **AI command centres**. Indian enterprises: high share exploring agentic AI; **speed** is the buy-vs-build reason. They will pay for something that ships this quarter and can be governed.

Cursor’s lesson (fastest SaaS scale in this cycle): sit inside a workflow people already live in; solve one pain Copilot did not (whole-repo edits). They spent a year on a product nobody wanted first. The thing that worked was the second thing.

---

## 3. What not to start this month

| Idea | Why not *now* |
|------|----------------|
| Another coding IDE | Cursor already won that interface |
| Generic agent observability | Langfuse / LangSmith / Datadog already there |
| Generic MCP gateway | Funded category; Docker/Cloudflare/Composio |
| Humanoid / robot hardware | Capital, supply chain, China manufacturing |
| World model / biology model | Datacentre science; DeepMind / NVIDIA / LeCun labs |
| Wrapper chatbot | Commodity; GCCs already drowning in them |

---

## 4. Ranked things you *can* develop now

Scored for: **weeks to a real user**, whether a **company pays**, and whether it still matters in **5–10 years**.

### Rank 1 — Ship this month: a control plane for things that *act*

**Product (v1, software only):**  
Every tool call an AI agent makes goes through you: identity, budget, allow-list, audit log, kill switch, cost-per-finished-task (not cost-per-token).

**Why companies care this quarter:** that is exactly why Gartner says projects die. CISOs and CFOs will not sign off on an agent that can email, pay, or change a ticket with no log and no cap.

**Why it is not “another Langfuse”:** Langfuse watches. You **authorize**. Difference: the agent cannot call the tool unless the control plane says yes. Same pattern as an API gateway, which every big company already understands.

**Deploy time:** 2–4 weeks for a thin open-source proxy in front of MCP or OpenAI tool-calling + a one-page dashboard (who, what, $ , kill). One design partner (a GCC team or a SaaS with an agent in staging).

**5 years:** the same object becomes the permission layer for **robot actions** (joint commands, warehouse AMRs). Generation IM’s physical-AI thesis: hardware needs Grafana/Datadog-class tools. You got there by owning “nothing acts without a logged, budgeted permission.”

**10 years:** world-model agents still need a governor. The governor is the product.

**First vertical (do not boil the ocean):** one workflow Indian GCCs already run — Jira/ServiceNow ticket actions, or GitHub PR actions. Not “all enterprise software.”

### Rank 2 — Fast revenue, less unique: one job-doing agent with Rank 1 baked in

Pick **one** expensive, measurable job:

- Support ticket deflection with a human kill switch
- Invoice / GST / AP matching (India-shaped, companies feel it)
- QA: generate + run tests, block merge on fail

Ship in 3–6 weeks. Sell to one GCC. Price on **cost per completed task vs human**.

This can pay rent. It will not make you the default infrastructure of the decade unless you extract Rank 1 as the platform.

### Rank 3 — Best 5-year unique, slower first dollar: robot **deploy + test** CLI (no humanoid)

LeRobot (Hugging Face) is the PyTorch of robot learning. Official ROS2 integration was asked for and **not taken as an internal HF project** (GitHub issue #2093, closed not_planned). Labs glue this by hand.

**Product:** `deploy(policy) → sim or cheap arm`, plus a test harness: “did the gripper actually succeed?” (HF added reward models like Robometer; the **industrial** test/observe layer is still thin.) Generation IM literally named simulation, testing, and robot observability as the software picks-and-shovels.

**Deploy time:** 4–8 weeks for a **sim-only** demo (no waiting on motors). Real SO-ARM101 later.

**Companies that will care later:** anyone buying AMRs, cobots, factory AI — ABB, warehouse automation, Indian manufacturing GCCs. Not this week’s procurement cycle unless you already have a robot customer.

Do this **after** Rank 1 has a user, or as a weekend open-source track — not as the only bet if “ship now” is the rule.

### Rank 4 — India wedge, not global uniqueness: GCC “agent ops” for BFSI

Audit trails, on-prem, data residency. Rasa-class buyers in banking. Good services business. Weaker as a global product unless you productize Rank 1.

---

## 5. The one recommendation (deploy time first)

**Build Rank 1 this month.**

Name the job in one line:

> No AI agent is allowed to act on a real system unless the action is identified, budgeted, logged, and killable.

That is important to big companies **today** (cancellations, EU AI Act, MCP chaos). It is the same architecture robots will need in five years. You can demo it on a laptop. You do not need a GPU cluster, a chip, or a journal.

**Week 1–2:** proxy in front of one MCP server or one tool (GitHub or ServiceNow). Allow-list, max $ / max actions per hour, JSON audit log, kill endpoint.  
**Week 3–4:** one design partner, one dashboard, one “this agent spent $X and closed N tickets.”  
**Month 2–3:** SSO, SIEM export, second tool. Charge a small SaaS or support contract.  
**Year 2:** same control plane emits robot-safe action traces (Rank 3).

Use Cursor-class LLMs to write the proxy, tests, and dashboard. The product is the **policy**, not the model.

---

## 6. 5 years vs 10 years (so you do not confuse the map with the first commit)

**2026–2027:** companies that survive agent rollouts are the ones with controls. That is your customer.

**2028–2030:** physical AI leaves the demo. Factories and warehouses, not homes. The winners on software are deploy/test/observe vendors (the Datadog of robots), not the 50th humanoid brand.

**2031–2035:** world models (Cosmos-class, LeCun-class) and possibly molecular dynamics. Energy and regulation decide who can even train. You do not start there. You arrive if your control plane is already the thing those systems must call.

---

## Sources

- Gartner: >40% agentic AI projects canceled by 2027 (cost, value, risk)
- NVIDIA CES 2026 / Gartner Physical AI as a top strategic trend
- Generation IM: physical-AI software picks-and-shovels (test, observe, simulate)
- MCP Dev Summit / gateway buyers’ guides 2026; Composio, TrueFoundry, Docker, Cloudflare
- Langfuse / LangSmith / Braintrust / Arize market (observability already exists)
- Hugging Face LeRobot; ROS2 integration issue #2093 (not planned internally)
- Nasscom–Zinnov GCC Landscape 2026; India enterprise agentic exploration
- Cursor scale-up pattern: existing workflow + one missing capability
- World-model 2026–2035 writing (LeCun AMI Labs, DeepMind Genie, NVIDIA Cosmos; biology-as-dynamics papers)
