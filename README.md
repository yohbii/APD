# Revolutionizing Training-Free NAS: Towards Efficient Automatic Proxy Discovery via Large Language Models (APD)

**Official implementation of Revolutionizing Training-Free NAS: Towards Efficient Automatic Proxy Discovery via Large Language Models.**

<p align="center">
  <img src="./assets/overview.png" width="750"/>
</p>

APD automates the design of _zero-cost proxies_ (ZCPs).  
On NAS-Bench-201 we achieve **Spearman ≥ 0.80 within 30 generations** (≈ 1 GPU h on a single RTX-4090), surpassing prior manual proxy baselines.

---

## 📋 Requirements

```bash
pip install -r requirements.txt
```
**You have to make sure that prompt folder has initialization.md.**

---

## 🚀 Quick Start

```bash
python main.py \
    --benchmark nasbench201
    --llm chatgpt
    --model chatgpt4o
    --openai_api_key <your api key>
    --data_path ...
```
