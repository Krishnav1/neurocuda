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
| [**NeuroCUDA**](https://github.com/Krishnav1/neurocuda) | Infrastructure | Experimental PyTorch → SNN conversion toolkit. Software backends (GPU, CPU, Loihi-style simulator); experimental script generators for neuromorphic targets. Hardware execution of converted models not demonstrated by the available evidence. | Experimental · accuracy figures under re-evaluation · MIT |
| [**FinInsight**](https://fininsight.in) | Intelligence | Automated market intelligence engine. Reads NSE/BSE/AMFI daily. Sector rotation, FII/DII flows, regime classification. 11+ years historical data. Zero human commentary. | Live · Updated daily |
| [**Memoria**](https://memorias.in) | Social | Private photo & memory sharing. AI-organized journals. Collaborative albums. No public feed. No ads. No algorithms. Built on the opposite premise of social media. | Android · Live |

---

## 🧠 NeuroCUDA — The Infrastructure Layer

An experimental, open-source PyTorch → spiking neural network conversion toolkit. Evidence status for every claim: [docs/EVIDENCE_STATUS.md](https://github.com/Krishnav1/neurocuda/blob/master/docs/EVIDENCE_STATUS.md).

```python
import neurocuda as nc
snn, stats = nc.convert(model, data)      # ANN → spiking SNN
snn_model = nc.hub.load("cnn-nmnist-snn") # Hub registry (some entries not loadable yet)
nir_graph = nc.to_nir(snn, T=16)           # Graph export (experimental)
```

| Metric | Value |
|--------|-------|
| Accuracy figures | Historical records under re-evaluation (evaluation quality varies: subsets, single seeds, test-set selection); see the repository |
| Backends | Software: GPU, CPU, Loihi-style simulator. Experimental generators: Loihi 2 (Lava), SpiNNaker, BrainScaleS-2, FPGA |
| PyPI Downloads | [![PyPI](https://img.shields.io/pypi/dm/neurocuda?color=blue)](https://pypi.org/project/neurocuda/) |
| HuggingFace | [huggingface.co/Krishnav1234](https://huggingface.co/Krishnav1234) |
| Tests | 76 passed, 2 skipped (portable CPU subset) |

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
**Compilers & Hardware:** SNN Conversion · Neuromorphic targets (experimental) · QCFS · BPTT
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
