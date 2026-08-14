<div align="center">
  <img src="https://raw.githubusercontent.com/Krishnav1/Krishnav1/main/assets/header.svg" alt="QuantaraCore Technologies" width="100%">
</div>

<br>

# 👋 Krishna Varma — Founder, QuantaraCore Technologies

**Building infrastructure, intelligence, and social tools — solo, self-funded, shipping from India.**

[![Website](https://img.shields.io/badge/quantaracore.in-000?style=flat-square&logo=google-chrome)](https://quantaracore.in)
[![NeuroCUDA](https://img.shields.io/badge/pypi-neurocuda-blue?style=flat-square&logo=python)](https://pypi.org/project/neurocuda/)
[![FinInsight](https://img.shields.io/badge/fininsight.in-000?style=flat-square&logo=chartdotjs)](https://fininsight.in)
[![Memoria](https://img.shields.io/badge/memorias.in-000?style=flat-square&logo=android)](https://memorias.in)
[![Email](https://img.shields.io/badge/kvarma00011@gmail.com-000?style=flat-square&logo=gmail)](mailto:kvarma00011@gmail.com)

---

## 🏢 QuantaraCore Technologies LLP

**Three products. One founder. Zero outside funding.**

| Product | Layer | What It Does | Status |
|---------|-------|-------------|--------|
| [**NeuroCUDA**](https://github.com/Krishnav1/neurocuda) | Infrastructure | PyTorch → Neuromorphic toolkit. One-line ANN→SNN conversion. Multi-backend deployment (GPU, CPU, Loihi 2 sim, SpiNNaker, FPGA) built on NIR. | `pip install neurocuda` · MIT |
| [**FinInsight**](https://fininsight.in) | Intelligence | Automated market intelligence engine. Reads NSE/BSE/AMFI daily. Sector rotation, FII/DII flows, regime classification. 11+ years historical data. Zero human commentary. | Live · Updated daily |
| [**Memoria**](https://memorias.in) | Social | Private photo & memory sharing. AI-organized journals. Collaborative albums. No public feed. No ads. No algorithms. Built on the opposite premise of social media. | Android · Live |

---

## 🧠 NeuroCUDA — The Infrastructure Layer

An open-source, PyTorch-first, pip-installable toolkit for ANN→SNN conversion and multi-backend neuromorphic deployment, built on the Neuromorphic Intermediate Representation (NIR).

```python
import neurocuda as nc
snn, stats = nc.convert(model, data)      # ANN → Spiking SNN (one line)
snn_model = nc.hub.load("cnn-nmnist-snn") # Pre-converted models from HuggingFace
nir_graph = nc.to_nir(snn, T=16)           # Export to Loihi 2, SpiNNaker, FPGA
```

| Metric | Value |
|--------|-------|
| ResNet-18 / CIFAR-10 conversion gap | **0.95% ± 0.14%** at T=32 (3 seeds) |
| Activation Sparsity | **93.67%** (T=32, single seed) |
| Backends | GPU, CPU, Loihi 2 sim, SpiNNaker, BrainScaleS-2, FPGA (via NIR) |
| Silicon | SpiNNaker-1 hardware bring-up (2-neuron LIF test) |
| Tests | 76 passing, 2 skipped (portable suite) |

> Some earlier headline figures (N-MNIST 99.88%, ResNet-18 94.61%) are **provisional** — pending a clean 3-seed, full-test-set re-run. See the [repo README verification note](https://github.com/Krishnav1/neurocuda#results--verification-status).

---

## 📊 FinInsight — The Intelligence Layer

Automated market intelligence. No opinions. No recommendations. Just data.

```
NSE + BSE + AMFI → Daily Processing → Regime Detection → Public Dashboard
                                     → Sector Rotation   → fininsight.in
                                     → FII/DII Flows
                                     → Pattern Matching (11yr history)
```

---

## 📸 Memoria — The Social Layer

Private memory sharing for people who don't want a social network.

```
Photo + Memory → AI Organization → Private Circle → Collaborative Album
              → Zero Ads         → No Feed       → No Algorithms
```

---

## 🛠️ Tech Stack

**Systems & Infrastructure:** Python · PyTorch · CUDA · ROS2 · Docker · NIR · Linux
**Compilers & Hardware:** SNN Conversion · Neuromorphic (Loihi 2, SpiNNaker, FPGA) · QCFS · BPTT
**Data & Intelligence:** Market Microstructure · Time Series · NSE/BSE/AMFI APIs · Regime Detection
**Mobile & Web:** React Native · Expo · Node.js · MongoDB

---

## 📈 GitHub Stats

<div align="center">
  <img src="https://github-readme-stats.vercel.app/api?username=Krishnav1&show_icons=true&theme=dark&hide_border=true&count_private=true" height="150">
  <img src="https://github-readme-stats.vercel.app/api/top-langs?username=Krishnav1&layout=compact&theme=dark&hide_border=true" height="150">
</div>

---

## 🌐 Links

| Platform | URL |
|----------|-----|
| **Company** | [quantaracore.in](https://quantaracore.in) |
| **NeuroCUDA** | [github.com/Krishnav1/neurocuda](https://github.com/Krishnav1/neurocuda) · [pypi.org/project/neurocuda](https://pypi.org/project/neurocuda) |
| **FinInsight** | [fininsight.in](https://fininsight.in) |
| **Memoria** | [memorias.in](https://memorias.in) |
| **HuggingFace** | [huggingface.co/Krishnav1234](https://huggingface.co/Krishnav1234) |
| **LinkedIn** | [krishna-varma-76a385187](https://linkedin.com/in/krishna-varma-76a385187) |
| **Email** | [kvarma00011@gmail.com](mailto:kvarma00011@gmail.com) |

---

<div align="center">
  <sub>© 2026 QuantaraCore Technologies LLP · Built from Amravati, India · Solo, self-funded, shipping</sub>
</div>
