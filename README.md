# QGAM: Training-Free Causal Intervention for Dynamic Visual Hallucination Mitigation in MLLMs

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

[cite_start]This is the official implementation for the paper: **Training-Free Causal Intervention for Dynamic Visual Hallucination Mitigation in Multi-Modal Large Language Models**[cite: 191].

## 📖 Abstract

[cite_start]Multi-modal Large Language Models (MLLMs) suffer from severe visual hallucinations, often generating objects that do not exist due to spurious correlations learned during training (e.g., over-relying on background context)[cite: 195, 196]. 

[cite_start]This repository introduces a novel, **training-free framework** based on a Structural Causal Model (SCM) to dynamically detect and mitigate background-induced visual hallucinations[cite: 198]. [cite_start]By utilizing **Question-Guided Attention Masking (QGAM)**, we decouple the background confounder from the target object to perform counterfactual intervention[cite: 199, 200, 221]. [cite_start]Combined with a dynamic confidence calibration gating mechanism, our method effectively suppresses hallucinations while preserving the base model's accuracy on in-distribution data[cite: 202].

## 🚀 Key Features

* [cite_start]**Training-Free & Plug-and-Play:** Requires no computationally expensive model retraining or parameter updates[cite: 218].
* [cite_start]**SCM Decoupling:** Mathematically decouples the image background (confounder) from target object features[cite: 220].
* [cite_start]**Dynamic Gating:** Intelligently triggers intervention only when hallucination is detected via logit distance, balancing debiasing efficacy with base performance preservation[cite: 223, 281].
* [cite_start]**Model Agnostic:** Seamlessly integrates with multiple architectures (e.g., LLaVA-1.5, Qwen-VL-Chat)[cite: 302].

## 🛠️ Methodology

*(Please upload your methodology flowchart `figure2.png` to the `assets` folder)*
![Methodology](assets/figure2.png) 

[cite_start]Our framework constructs an SCM with observable nodes (Image $I$, Question $Q$, Answer $A$) and an unobservable confounder (Background $Z$) [cite: 240-244]. [cite_start]By cutting off the true causal path ($I \rightarrow A$) using QGAM, we isolate the pure effect of the background bias and subtract this causal effect from the original log-probability [cite: 261-263, 277].

## ⚙️ Installation

Clone the repository and install the required dependencies:

```bash
git clone [https://github.com/your-username/QGAM-MLLM-Hallucination.git](https://github.com/your-username/QGAM-MLLM-Hallucination.git)
cd QGAM-MLLM-Hallucination
pip install -r requirements.txt
