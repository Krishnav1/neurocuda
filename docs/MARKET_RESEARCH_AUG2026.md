# NeuroCUDA Market Research — August 2026

**Date:** 14 August 2026
**Purpose:** Honest map of the neuromorphic field, where NeuroCUDA sits today, and what to build next so people actually use it.
**Method:** Public market reports, company announcements, IEA energy data, Open Neuromorphic, NIR, and live NeuroCUDA distribution stats. Older internal notes in `STRATEGY.md` and `docs/GROWTH_STRATEGY.md` are from June 2026 and are stale on several points (ROS2 now exists; SpiNNaker-1 and BrainScaleS-2 silicon runs exist; GitHub traction is still near zero).

This is a systems/positioning brief, not a science paper. NeuroCUDA’s identity stays: a compiler and deployment layer. Not a new neuron model. Not a chip. Not a SOTA accuracy claim.

---

## 0. Git status (this request)

`origin/master` already contains the current codebase. HEAD = `6f575b3` (“Fix pyproject license metadata for modern setuptools”). There was nothing uncommitted to force onto master.

Live distribution as of 14 August 2026:

| Channel | Number |
|---------|--------|
| GitHub stars | 2 |
| GitHub forks | 0 |
| PyPI | `neurocuda` 0.2.0 |
| HuggingFace models | 8 |
| HuggingFace downloads (highest) | 12 (`resnet18-cifar10-snn`) |
| HuggingFace likes | 0 across all models |

The product exists. The users do not. That is the real bottleneck for NeuroCUDA, not missing chips.

---

## 1. The bottleneck in AI right now (the world problem)

Three separate bottlenecks are colliding. Neuromorphic only helps two of them, and only in a narrow slice.

### 1.1 Power is now the constraint, not chips

IEA (2025–2026): global data-centre electricity was ~415 TWh in 2024 (~1.5% of world electricity). Central projection: roughly double to ~950 TWh by 2030. AI-focused data-centre load grew ~50% in 2025. Power availability and grid interconnection, not GPU supply, are the binding constraints on how fast large AI can scale.

This is the public narrative. It is real. It is also mostly a **data-centre / GPU training + LLM inference** problem. Neuromorphic chips do not replace H100s for training GPT-class models. Claiming that is how this field loses credibility.

Where neuromorphic is relevant to the energy story:

- Always-on **edge** inference that today requires a GPU or a waking MCU (15–300 W class vs milliwatt–sub-watt).
- Sparse, event-driven sensing (cameras, mics, IMUs) where most of the input is silence.
- Battery, thermal, and privacy constraints that make cloud round-trips unacceptable.

Jon Peddie Research (2025/26 neuromorphic processor report): neuromorphic is **not** a GPU/NPU replacement. It is a new subsegment: device inference and IoT where always-on sensing and sub-milliwatt budgets make conventional AI silicon impractical. Chip-only market: roughly $87–$340M in 2025, forecast ~50% CAGR toward $3–$4B in the early 2030s. Broader “neuromorphic computing” reports quote $2–6B today depending on how much software and services they include. Treat those as order-of-magnitude, not accounting.

### 1.2 Edge AI cannot stay always-on on a GPU

Published edge comparisons (Loihi 2 / Akida / Jetson-class boards) repeatedly show the same pattern:

- Event-driven neuromorphic: ~0.6–5 W, sometimes milliwatts, sub-millisecond latency on sparse input.
- Conventional edge GPU: tens of watts, frame-based, needs cooling.
- Example class of result (not NeuroCUDA’s measurement): Loihi 2 on sparse temporal data ~1.8 W vs Jetson ~18.5 W; BrainChip Akida keyword spotting at <1 W; Akida AKD1500 claims <300 mW PCIe / <200 mW serial.

The accuracy tax is real: several independent surveys put a **2–4% accuracy gap** versus dense ANNs, plus immature software. That gap is why conversion quality (NeuroCUDA’s actual job) matters more than another neuron paper.

### 1.3 Software, not silicon, is why people are not using this

Hardware is shipping. Software is fragmented.

| What an ML engineer has for GPUs | Neuromorphic equivalent in 2026 |
|----------------------------------|----------------------------------|
| `pip install torch` | Vendor SDK per chip (Lava, MetaTF, Sinabs, Talamo, PyNN) |
| ONNX | NIR (format only; Nature Communications 2024) |
| HuggingFace Hub (hundreds of thousands of models) | Synfire (launched March 2026, still empty / early) + a handful of HF SNN checkpoints |
| TensorBoard / W&B | Almost nothing |
| CUDA as one programming model | No equivalent |

NIR is the closest thing to ONNX: a graph of shared primitives (LIF, convolution, etc.) that can move between ~9 simulators and ~5 hardware platforms. It does **not** train, convert, or execute a production model by itself. That gap — **PyTorch model → calibrated SNN → NIR → a backend that actually runs** — is the layer NeuroCUDA already occupies.

Open Neuromorphic’s own workflow writing (2025) makes the same diagnosis: the neuromorphic path from idea to running system is missing the infrastructure conventional ML takes for granted.

---

## 2. What “neuromorphic” actually is in the market

Two different products get mixed together. Keep them separate.

### 2.1 Event sensors (already more commercial than the chips)

These are cameras and mics that emit spikes/events, not frames.

| Company | Product | Status (2026) | Use |
|---------|---------|---------------|-----|
| **Prophesee** (France) + **Sony** | IMX636/IMX637 event sensors, Metavision → **Hearth** software, **Mantara** drone-detection system | Mantara launched 15 June 2026; €20M raise; dual-use civil/defence | Drone detect/track, industrial inspection, ADAS, eye tracking |
| **iniVation** | DAVIS / DVXplorer event cameras | Shipping research + industrial kits (~$400–800 starter) | Robotics labs, machine vision |
| **SynSense Speck** | Sensor + compute SoC | Demo kit historically ~$199 | Always-on vision at milliwatts |

This is the part of the industry that already has **buyers**: defence, security, factory inspection, high-speed robotics. Prophesee’s June 2026 move from “sensor vendor” to “full stack for drone detection” is the clearest production signal in the field.

Important: most event-camera production software still converts events **back into frames** and runs a normal CNN. That throws away the energy and latency advantage. True spike-native pipelines are still rare. That is a software hole, not a sensor hole.

### 2.2 Neuromorphic processors (research giants vs volume MCUs)

**Research / not a product you can buy:**

| Platform | Org | Scale | Access | Honest label |
|----------|-----|-------|--------|--------------|
| **Loihi 2** | Intel | ~1M neurons, 120M synapses / chip | INRC + Neuromorphic Research Cloud only. Not an Intel product. | Research flagship |
| **Hala Point** | Intel @ Sandia | 1,152× Loihi 2, 1.15B neurons | Lab research | Largest digital neuromorphic system |
| **NorthPole** | IBM | In-memory, mostly non-spike | IBM research | Efficiency claims on conventional nets, not SNN CUDA |
| **SpiNNaker-1** | Manchester / EBRAINS | Multi-chip ARM mesh | Academic jobs (NeuroCUDA has two confirmed jobs) | Physical silicon, academic |
| **BrainScaleS-2** | Heidelberg / EBRAINS | Analog neurons | Academic | Physical analog silicon, mismatch is real |
| **SpiNNaker2** | SpiNNcloud | Large programmable digital | Research / some enterprise (Sandia, Leipzig, UTSA) | Next-gen SpiNNaker |

**Commercial / you can design into a product:**

| Platform | Company | What it is | 2026 signal |
|----------|---------|------------|-------------|
| **Akida AKD1500** | BrainChip | Digital event-based NPU, <300 mW | Production shipments announced 30 June 2026; defence + wearables customers receiving volume |
| **Akida Pico / AkidaTag** | BrainChip | Microwatt always-on co-processor + Nordic reference wearable | Embedded World March 2026: keyword, IMU anomaly, on-device learning |
| **Pulsar** | Innatera | First mass-market neuromorphic **MCU** (hybrid analog/digital SNN + RISC-V), TSMC 28 nm | Computex 2025 launch, CES 2026 with real partner devices; Joya ODM aiming at high-volume IoT; Talamo SDK maps PyTorch/TF |
| **Speck / Xylo** | SynSense | Vision SoC (Speck), audio/IMU (Xylo) at µW–mW | Shipping kits; Rockpool / Sinabs software |
| **Qualcomm / others** | Incumbents | Sparse / event-inspired features inside NPUs | Blurs the category; they will eat easy wins |

**How to read this:** Intel and IBM own the **research narrative**. BrainChip, Innatera, and SynSense own the **units that can ship in a wearable or a sensor**. Prophesee/Sony own the **sensor that already has a market**. NeuroCUDA should talk to all three, but the first *users* will not be Hala Point. They will be people with a Pulsar EVK, an Akida board, a Speck kit, a Prophesee camera, or a robot with a DVS topic in ROS2.

---

## 3. Production use cases that actually exist

Ignore “replace ChatGPT.” The workloads that fit neuromorphic physics are sparse, always-on, and close to a sensor.

| Use case | Why neuromorphic fits | Who is already there | When people start using it |
|----------|----------------------|----------------------|----------------------------|
| **Always-on keyword / wake-word** | Mic is silent 99% of the time; MCU sleep vs milliwatt listen | BrainChip Pico, SynSense Xylo-Audio, Innatera Pulsar | **Now.** This is the volume wedge. |
| **Industrial anomaly (vibration, acoustic)** | Coin-cell sensor, years of life, report only on events | AkidaTag, Xylo-IMU, Pulsar + Joya IoT | **Now–2027** as ODMs integrate |
| **Event-camera drone / robot reflexes** | Microsecond pixels, no blur, 100–1000× less data | Prophesee Mantara (full product, June 2026); academic Loihi drone papers (ETH, etc.) | **Now for sensors; SNN compute still mostly research** |
| **Wearable health (on-device, private)** | No cloud, days of battery, rare events (fall, arrhythmia) | Innatera healthcare demos, BrainChip wearables | **Pilots now, products 2026–2028** |
| **Smart home / presence** | Always-on radar/audio/IMU at µW | Pulsar CES 2026 partner devices | **Design-in now, volume if ODMs hit 2027** |
| **Defence / ISR / drone tripwire** | Battery in the field, no GPU thermal signature | BrainChip AKD1500 defence shipments; neuromorphic virtual tripwire papers (year-on-battery claims) | **Procurement cycles; high value, slow** |
| **Automotive ADAS preprocess** | Event cameras + sparse front-end | BrainChip–Renesas / PreAct LiDAR notes; Prophesee automotive history | **Long cycle; do not bet the company here first** |

**Where production users sit:**

1. **OEM/ODM firmware teams** putting Pulsar or Akida next to a mic or IMU.
2. **Robotics teams** already on ROS2 who have (or can buy) an event camera.
3. **Defence integrators** who need measured joules, not papers.
4. **University labs** who need one command instead of four SDKs.

People will not “start using neuromorphic” because a journal reviews a paper. They start when a kit + a 5-minute path produces a number they care about: battery hours, milliwatts, or “it caught the drone.”

---

## 4. The software map — who owns which layer

```
Application     drones, wearables, IoT, inspection, defence
Deployment      ROS2, Docker, MCU firmware, edge runtime     ← still empty as a standard
Model hub       HuggingFace (ANN), Synfire (SNN, early)      ← Innatera claimed the name
IR / format     NIR  (Nature Comm 2024)                      ← format, not a product
Conversion      NeuroCUDA, SNNToolBox (stale), vendor tools  ← this is the job
Training        snnTorch, SpikingJelly, Norse, Rockpool      ← mature enough
Hardware SDK    Lava, MetaTF, Sinabs, Talamo, PyNN           ← vendor locked
Silicon         Loihi / Akida / Pulsar / Speck / SpiNNaker
```

| Tool | Role | Limit |
|------|------|-------|
| snnTorch / SpikingJelly | Train SNNs in PyTorch | No conversion of existing ANNs, no multi-chip deploy |
| Lava | Loihi programming | Loihi-centric, heavy |
| MetaTF | Akida | Proprietary, Akida-only |
| Sinabs / Rockpool | SynSense | Vendor-shaped |
| Talamo | Pulsar | Innatera path from PyTorch/TF |
| SNNToolBox | Classic ANN→SNN | Not a modern maintained product |
| NIR | Interchange | No `convert()`, no hub, no one-line deploy |
| Synfire | SNN model registry on NIR | Needs models; SDK was early-access as of June 2026 |
| NeuroBench | Benchmark protocol | Nature Comm 2025; adoption still thin |

**NeuroCUDA’s honest slot:** the only pip-installable path this repo implements from a trained ReLU ANN → QCFS calibration → IF/LIF SNN → NIR → GPU/CPU/Loihi-sim/SpiNNaker/BrainScaleS/FPGA stubs, with ROS2 nodes and a small HF hub.

That is a **compiler**. It is the CUDA analogy only if it becomes the thing every backend accepts. CUDA won because developers could stay in one API while hardware changed. Lava/MetaTF/Talamo are the opposite: new API per chip.

Do not compete with snnTorch on training. Do not compete with Intel on chips. Do not compete with Synfire on being “HuggingFace.” Feed Synfire. Be the converter those hubs cannot live without.

---

## 5. Why the academic community feels dead (and why that is the opening)

Open Neuromorphic Discord: ~3,100 members (August 2026). Compare to PyTorch/ML: millions. A paper sitting 1–2 months with no review is normal in a field this small. Reviewers are the same 50 labs. Systems/tooling papers are a poor fit for NeurIPS/CVPR and a slow fit for niche journals.

This is not proof the technology is worthless. It is proof **distribution through journals will not create a market.**

CUDA (2006–2008) did not win by publishing. It won by making GPUs programmable for people who already had a job to do. The neuromorphic field is repeating the pre-CUDA mistake: hardware papers, tiny software communities, no default toolchain.

**The opposite play (recommended):**

| Academic default (downturn) | Opposite |
|-----------------------------|----------|
| Wait for review | Ship a 5-minute demo and a pip package |
| Novel neuron / SOTA table | Honest conversion of models people already trained |
| Another MNIST paper | One real sensor loop (mic, IMU, or DVS) |
| Cite 40 papers | Get 40 GitHub stars from people who ran it |
| Vendor-specific SDK paper | Vendor-neutral `convert()` + NIR |
| “Community will come” | Go to where users already are: ONM, ROS Discourse, r/robotics, Show HN, HF Spaces |

A quiet field is only an opportunity if someone becomes the default tool. It is a trap if we keep adding backends and papers that nobody runs.

---

## 6. What NeuroCUDA has actually built (inventory, August 2026)

From the repo README and hardware logs, not from marketing copy.

**Working and tested at some level**

- `pip install neurocuda` — conversion API, QCFS + IF, BPTT fine-tune
- Multi-backend: GPU, CPU (bit-exact vs GPU), Loihi 2 **simulator** (equation-level)
- NIR export round-trip (0.000000 max abs diff claimed in-repo)
- HuggingFace hub: 8 converted models
- ROS2 Jazzy package (lifecycle nodes, Gazebo/Foxglove path in-tree)
- NeuroBench-style report generator
- SpiNNaker-1 **physical** jobs #420148 and #420186 (2-neuron LIF, correct spike counts)
- BrainScaleS-2 **physical** 138-neuron deploy; analog mismatch and weight-programming limits documented

**Not at product grade yet**

- SpiNNaker confirmation is a 2-neuron smoke test, not MNIST/CNN on silicon
- Loihi 2 physical chip: not run (INRC access still the gate)
- FPGA: HLS/NIR path, not a bitstream
- GitHub 2 stars, HF downloads in the single digits to low teens
- GATE 6 (ship: clean examples, people reproducing without us) still open
- No live “upload a model, see spikes” Space that a stranger can click

**Accuracy (as published in README; some rows are still 1-seed in CLAUDE.md — do not mix those tables carelessly)**

- CNN / N-MNIST: SNN 99.88% ± 0.02% vs ANN 99.70% (3 seeds) — conversion can beat the ANN on this task
- ResNet-18 / CIFAR-10: SNN 94.61% ± 0.14% vs ANN 95.56% ± 0.11%, gap 0.95% at T=32
- MLP / MNIST: 97.4% vs 97.8% (README; CLAUDE.md still flags 1-seed on some older rows)

The conversion story is real enough to show. The distribution story is not.

---

## 7. Unique position — what to claim, what not to claim

**Claim (true, useful, defensible)**

> NeuroCUDA is a pip-installable compiler: trained PyTorch ANN → spiking network → NIR → more than one backend, with measured conversion gaps and a ROS2 package.

**Do not claim**

- “CUDA of neuromorphic” as a fact. It is a **goal**. CUDA had NVIDIA’s hardware monopoly behind it. NeuroCUDA does not.
- Replacement for GPUs or LLMs.
- Physical Loihi 2, FPGA production, or large SpiNNaker networks.
- That the field has no tools. It has many tools. It lacks one **default** conversion+deploy path that a non-specialist finishes in minutes.

**Positioning sentence for humans who are not neuromorphic researchers**

> You already trained a PyTorch model. If the job is always-on sensing on a battery — keyword, vibration, event camera, small robot — NeuroCUDA turns that model into spikes and aims it at the chips and simulators that spend milliwatts instead of watts.

That is the unit: **convert → measure (accuracy, sparsity, energy estimate) → deploy**. Not a new science lab.

---

## 8. What level of software is worth building

Ranked by “will a stranger use this” × “fits what we already have.”

### Must do first (recognition comes from use, not from more chips)

1. **One killer loop, 5 minutes, no neuromorphic PhD**
   - Path A (best fit): ROS2 event-camera topic → `neurocuda` model → `cmd_vel` or detection. Record a 30-second video.
   - Path B (higher volume, more hardware-dependent): keyword or IMU anomaly on a laptop mic/IMU, then a note that the same graph targets Pulsar/Akida/Xylo.
   - If the demo needs EBRAINS or INRC, it is not a first demo.

2. **Click-to-convert (HuggingFace Space)**
   - Pick MNIST/CIFAR example or upload `.pt` → show ANN vs SNN accuracy, sparsity, spike raster, download NIR.
   - This is how people who will never clone the repo still touch the product.

3. **Go to the 3,100 people who already care**
   - Open Neuromorphic Discord + Awesome list PR.
   - NIR GitHub discussions: “converter that emits NIR.”
   - Synfire: publish the 8 models the day the SDK allows it.
   - Show HN only after (1) and (2) work for a stranger.

4. **Finish GATE 6 as a product, not a paper**
   - One README path that a new user completes without us.
   - `reproduce.py` on documented hardware.
   - Honest limitation list at the top, not the bottom.

### Do next (credibility with the people who buy chips)

5. **One commercial kit, end-to-end**
   - Highest leverage: Innatera Pulsar (Talamo already speaks PyTorch; volume MCU) **or** BrainChip Akida (already shipping) **or** SynSense Speck (event camera + compute in one).
   - Measure real milliwatts. Publish the measurement method.
   - Intel Loihi 2 physical remains valuable for papers and defence labs; it is not how 10,000 developers try the tool.

6. **Streaming / stateful inference API**
   - `nc.stream(...)` that keeps membrane state across events. Batch-of-frames is the thing 2026 papers say destroys online accuracy.

7. **Independent conversion leaderboard**
   - Same models, full test sets, ≥3 seeds, gap + sparsity. Become the boring table other papers cite. This is how a small tool becomes infrastructure.

### Do not do yet

- New neuron models, transformers-on-spikes SOTA hunts, “neuromorphic LLM.”
- More backends that only run a 2-neuron toy.
- Another unsolicited journal paper as the main growth plan.
- Website and branding before a stranger can run the demo.

---

## 9. Suggested 90-day sequence

```
NOW                         NEXT                          THEN
pip package exists          5-min public demo             one commercial kit
8 HF models, 2 stars   →    HF Space + ROS2 video    →    Pulsar or Akida watts
SpiNNaker 2-neuron          ONM + NIR + Synfire           streaming API
GATE 6 open                 GATE 6 closed for real users  leaderboard others cite
```

**Week 1–2:** Make the existing convert path foolproof (Docker or Space). Record the terminal GIF. Join ONM. Submit Awesome list.

**Week 3–6:** One real-input demo (DVS **or** mic). ROS2 if the audience is robots; otherwise a laptop script. Publish a 5-minute tutorial, not a paper.

**Week 7–12:** First commercial-chip mapping (pick one vendor). Real energy number. Only then write the short arXiv **systems** note: “here is a compiler, here are the gaps, here is the hardware we actually ran.”

That paper will still be slow to review. It will matter more if 100 people have already `pip install`ed it.

---

## 10. How to use Cursor / LLMs on this (without faking science)

Good uses:

- Convert more public PyTorch checkpoints and write honest model cards.
- ROS2 node polish, Docker, HF Space, comparison tables.
- Vendor SDK adapters behind the same `nc.compile(target=...)`.
- Tests that fail if conversion gap or NIR round-trip regresses.

Bad uses:

- Generating “results” without running full test sets and ≥3 seeds.
- Inventing use cases or silicon claims.
- Mass-producing papers instead of one working demo.

The honesty rules in `CLAUDE.md` stay in force: failed runs are bugs, hardware labels must be precise, no marketing language.

---

## 11. Direct answers to the questions in this request

**Is the code on master?** Yes. `origin/master` is current. This document is the incremental work.

**What is the world’s bottleneck?** Electricity and always-on edge inference. Neuromorphic helps the edge/sensor slice, not LLM training.

**How is neuromorphic entering the market?** Through milliwatt MCUs (Pulsar, Akida Pico, Xylo) and event cameras (Prophesee/Sony, iniVation), not through replacing the GPU cloud.

**What chips matter?** Buyable: Akida, Pulsar, Speck/Xylo. Research: Loihi 2 / Hala Point, SpiNNaker, BrainScaleS-2, NorthPole.

**What is a neuromorphic kit for?** Always-on keyword, vibration, presence, event-vision reflexes, wearable health. Measure milliwatts, latency, battery life, and conversion gap — not ImageNet SOTA.

**What software level is “real”?** One command from a trained model to a running sparse SNN on a laptop, then the same graph on one cheap kit. That is the CUDA-shaped product. Extra chips without that path are inventory.

**Why is research in a downturn / paper not reviewed?** The field is small; tooling papers are orphaned; there is no user base to create citations. Treat that as a distribution problem.

**What should NeuroCUDA do first?** Stop waiting on journals. Finish a stranger-runnable convert+demo, put it where ONM/ROS/HF people already are, then lock one commercial kit with a real watt number.

**What is unique?** Not a new algorithm. A vendor-neutral compiler plus honest numbers, sitting in the hole between PyTorch and the seven incompatible SDKs.

---

## Sources (accessed August 2026)

- IEA, *Energy and AI* / *Key Questions on Energy and AI* (data-centre TWh, AI load growth)
- Jon Peddie Research, *Neuromorphic AI Processors* (chip TAM, “not a GPU replacement”)
- Roots Analysis / TBRC neuromorphic market summaries (Innatera–Joya, BrainChip funding, Hala Point)
- Intel: Loihi 2 brief, INRC access, Hala Point @ Sandia
- BrainChip: AKD1500 production shipments (30 June 2026); AkidaTag (March 2026)
- Innatera: Pulsar CES 2026; Computex 2025; Talamo SDK
- Prophesee: Mantara + Hearth + €20M (15 June 2026)
- SynSense: Speck / Xylo kits
- NIR: Nature Communications 15:8122 (2024); https://neuroir.org / https://github.com/neuromorphs/NIR
- NeuroBench: Nature Communications 2025
- Open Neuromorphic: https://open-neuromorphic.org (Discord 3100+)
- Live NeuroCUDA stats: GitHub `Krishnav1/neurocuda`, PyPI `neurocuda` 0.2.0, HuggingFace `Krishnav1234/*`
