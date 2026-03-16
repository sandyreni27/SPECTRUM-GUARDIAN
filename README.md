# ⚡ SPECTRUM GUARDIAN
### AI-Powered Cognitive Radio Threat Detection System

> *"Not just modulation classification — an AI system that guards the spectrum."*

![MATLAB](https://img.shields.io/badge/MATLAB-Online-0076A8?style=flat&logo=mathworks)
![AI](https://img.shields.io/badge/Hybrid-SVM%20%2B%20CNN-00E5FF?style=flat)
![Status](https://img.shields.io/badge/Status-Complete-00FF88?style=flat)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat)

---

## 🎯 What It Does

A wireless signal arrives on the spectrum. SPECTRUM GUARDIAN automatically:

1. Estimates how noisy the channel is (blind SNR estimation)
2. Runs **SVM** and **CNN** classifiers in parallel
3. Fuses their results with **adaptive weights** based on SNR
4. Raises a **GREEN / YELLOW / RED** threat alert in real time

---

## 🚨 The Threat System

| Alert | Condition | Meaning |
|---|---|---|
| 🟢 GREEN | Known signal, confidence > 75%, SNR > 8dB | Safe — normal transmission |
| 🟡 YELLOW | Moderate confidence or low SNR | Caution — investigate |
| 🔴 RED | ANOMALY detected OR confidence < 55% | Threat — jammer detected |

---

## 🧠 System Architecture
```
Received Signal (I/Q)
        │
        ├──→ SNR Estimator (M2M4) ──→ Adaptive Weights
        ├──→ Feature Extractor (14 features) ──→ SVM ──→ Class + Confidence%
        └──→ Raw I/Q Tensor ──→ CNN ──→ Class + Confidence%
                                              │
                              Weighted Fusion (SNR-adaptive)
                                              │
                               Final Label + Threat Level
```

---

## 📡 The 6 Signal Classes

| Class | Type | Description |
|---|---|---|
| BPSK | Normal | 2 constellation points |
| QPSK | Normal | 4 points at diagonal angles |
| 8PSK | Normal | 8 points around a circle |
| 16-QAM | Normal | 16 points in a 4×4 grid |
| 64-QAM | Normal | 64 points in an 8×8 grid |
| **ANOMALY** | **⚠️ THREAT** | **Chirp jammer — no fixed pattern** |

---

## ⚡ Adaptive Fusion Weights

| SNR | CNN Weight | SVM Weight |
|---|---|---|
| SNR < 6 dB | 75% | 25% |
| 6 – 12 dB | 55% | 45% |
| 12 – 18 dB | 45% | 55% |
| SNR > 18 dB | 35% | 65% |

---

## 📊 Results

| Model | Accuracy |
|---|---|
| SVM alone | ~80% |
| CNN alone | ~87% |
| **Hybrid (Adaptive)** | **~93–99%** |

---

## 🖥️ Live GUI

- 📡 Spectrum Analyzer — real-time FFT plot
- 🔵 Constellation Diagram — live I/Q scatter
- 🟢🟡🔴 Threat Alert Banner
- SVM / CNN / Hybrid result panels
- SNR slider + modulation selector + channel model
- 🎲 Random Demo button

---

## 🚀 How To Run
```matlab
% 1. Upload SPECTRUM_GUARDIAN_SINGLEFILE.m to MATLAB Drive
% 2. In Command Window type:
SPECTRUM_GUARDIAN_SINGLEFILE
% 3. GUI opens in ~30 seconds
```

> ⚠️ Type name in Command Window and press Enter. Do NOT use Run button.

---

## 📁 Files

| File | Description |
|---|---|
| `SPECTRUM_GUARDIAN_SINGLEFILE.m` | Complete MATLAB code — single file |
| `Spectrum_Guardian_PPT.pptx` | Presentation slides |
| `SG_Baby_Explanation.pdf` | Plain-English walkthrough |
| `SPECTRUM_GUARDIAN_Study_Guide.docx` | Technical study guide + Viva Q&A |

---

## 🔧 Tech Stack

| Tool | Used For |
|---|---|
| MATLAB Online | Development environment |
| Deep Learning Toolbox | CNN — trainNetwork |
| Statistics & ML Toolbox | SVM — fitcecoc |
| Communications Toolbox | Signal simulation |

---

## 🔮 Future Scope

- RTL-SDR hardware deployment
- RadioML 2018 dataset validation
- ResNet / LSTM architectures
- 5G signal recognition (OFDM, FBMC)

---

*First Year ECE Project — Hybrid AI Modulation Intelligence System*
