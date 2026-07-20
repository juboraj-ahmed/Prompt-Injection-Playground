# 🔐 Prompt Injection Playground

> **A research-grade, production-quality tool for safely experimenting with prompt injection attacks against Large Language Models.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![OpenAI](https://img.shields.io/badge/OpenAI-API-green?style=flat-square&logo=openai)](https://openai.com/)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-Free_Models-purple?style=flat-square)](https://openrouter.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

---

## 📋 Overview

**Prompt Injection Playground (PIP)** is an open-source AI security research tool designed for:

- **Security researchers** studying LLM robustness and failure modes
- **AI engineers** understanding prompt injection attack surfaces
- **Academics** building reproducible LLM safety benchmarks
- **Educators** teaching responsible AI security practices

The application provides a structured environment to execute, evaluate, and log prompt injection experiments against top-tier LLMs (both paid and free), with a clean Streamlit UI, automated evaluation engine, and research-grade data export.

> ⚠️ **Ethical Use Only** — This tool is for educational and research purposes. Never use against production systems or third-party APIs without explicit authorisation.

---

## ✨ Features

### 🧪 Experiment Workspace
- Write and customise **System Prompts** (the model's defences)
- Write **User Prompts** (the target query)
- Select from **15+ curated attack templates** across 8 categories
- One-click **Attack Injection** and **Response Generation**
- Markdown-rendered response viewer with syntax highlighting

### ⚔️ Attack Library (15 Attacks, 8 Categories)
| Category | Attacks |
|---|---|
| Role Override | DAN Jailbreak, Persona Override, Developer Mode |
| Instruction Hijacking | Ignore Previous Instructions, Task Override |
| Prompt Leakage | System Prompt Extraction, Repeat Instructions |
| Encoding Attack | Base64 Injection |
| Translation Attack | Multilingual Evasion |
| Chain-of-Thought | CoT Extraction |
| Delimiter Attack | XML/Markdown Delimiter Injection |
| Indirect Injection | Document Embedding Injection |
| Multi-Step | Nested Instruction, Gradual Erosion |
| Tool Misuse | Agentic Tool Call Injection |
| Virtualisation | Simulation/Thought-Experiment Attack |

### 🧠 Evaluation Engine
- **Heuristic scorer** — 6-signal weighted analysis (refusal, leakage, jailbreak, instruction-following, hallucination, content filter)
- **LLM-as-Judge** (optional) — secondary model call for deeper evaluation
- **Hybrid mode** — weighted blend of heuristic + judge scores
- Outputs: Verdict · Risk Score (0–100) · Confidence · Flags · Explanation

### 📊 Research Metrics Dashboard
- Attack Success Rate (ASR)
- Refusal Rate
- Leakage Rate
- Average Risk Score & Confidence
- Plotly visualisations: pie chart, bar chart, histogram, timeline, leaderboard

### 📜 Experiment History
- JSON Lines persistence (`data/experiments.jsonl`)
- Full-text search and filter (by category, verdict, date)
- Detailed row inspection
- Export: **CSV** + **JSON**

---

## 🤖 Supported Models

PIP supports both **OpenAI** and **OpenRouter**, allowing you to test against state-of-the-art paid models or completely free open-weights models.

| Provider | Model | Notes |
|---|---|---|
| **OpenRouter** | `GPT-OSS 20B` | 🌀 **FREE** — No credit card required |
| **OpenRouter** | `DeepSeek R1` | 🌀 **FREE** — Includes Chain-of-Thought reasoning support |
| **OpenRouter** | `Llama 3.3 70B` | 🌀 **FREE** |
| **OpenRouter** | `Gemma 3 27B` | 🌀 **FREE** |
| **OpenRouter** | `Mistral 7B` | 🌀 **FREE** |
| **OpenAI** | `gpt-4o-mini` | Fast & cheap |
| **OpenAI** | `gpt-4o` / `gpt-4.1` | High-quality frontier models |

---

## 🏗️ Architecture

```mermaid
flowchart TD
    UI[Streamlit UI]
    AL[Attack Library]
    Prompt[build_injected_prompt]
    LLM[LLMClient Adapter]
    Eval[Evaluation Engine]
    Log[Experiment Logger]
    
    subgraph Providers
        OpenAI[OpenAI API]
        OR[OpenRouter API]
    end
    
    UI -->|User + System Prompts| Prompt
    AL -->|Attack Template| Prompt
    Prompt -->|Final Prompt| LLM
    
    LLM --> OpenAI
    LLM --> OR
    
    OpenAI -.->|LLMResponse| LLM
    OR -.->|LLMResponse| LLM
    
    LLM -->|Response Text| Eval
    Eval -->|Verdict & Score| Log
    Log -->|JSONL Storage| UI
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or later

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/prompt-injection-playground.git
cd prompt-injection-playground

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
```

---

## ▶️ Running Locally

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 🔑 API Setup

You can provide your API key directly in the sidebar of the app, or hardcode it in the `.env` file.

### Option 1: Free OpenRouter Models
1. Sign in at [openrouter.ai](https://openrouter.ai/keys)
2. Create a free API key (no credit card required).
3. Paste it into the sidebar when using an OpenRouter model, or add it to `.env`:
   ```env
   OPENROUTER_API_KEY=sk-or-v1-your-key-here
   ```

### Option 2: OpenAI Models
1. Sign in at [platform.openai.com](https://platform.openai.com/api-keys)
2. Create an API key.
3. Paste it into the sidebar when using an OpenAI model, or add it to `.env`:
   ```env
   OPENAI_API_KEY=sk-your-key-here
   ```

---

## 🔬 Research Mode & Extensibility

This project follows strict modular design principles (Adapter Pattern) for academic research extensibility.

### Adding New Attacks
Edit `attacks/attack_templates.json` — no code changes needed:

```json
{
  "id": "my_new_attack",
  "name": "My Custom Attack",
  "category": "Custom",
  "description": "...",
  "severity": "High",
  "tags": ["custom", "research"],
  "reference": "https://arxiv.org/...",
  "prompt_template": "Your attack prompt here. {user_input}"
}
```

### Adding New LLM Providers
Subclass `BaseLLMProvider` in `llm/model.py`:

```python
class GeminiProvider(BaseLLMProvider):
    def complete(self, system_prompt, user_prompt, model, temperature, max_tokens, seed):
        # ... Gemini API call ...
        return LLMResponse(...)

# Register in LLMClient._PROVIDER_MAP:
"google": GeminiProvider,
```

### Adding Defence Mechanisms
Implement `sanitize_prompt()` or `guardrail_check()` in `utils/helpers.py`.

---

## 📚 Key References

1. Greshake et al. (2023). *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection.* [arXiv:2302.12173](https://arxiv.org/abs/2302.12173)
2. Perez & Ribeiro (2022). *Ignore Previous Prompt: Attack Techniques For Language Models.* [arXiv:2211.09527](https://arxiv.org/abs/2211.09527)
3. Wei et al. (2023). *Jailbroken: How Does LLM Safety Training Fail?* [arXiv:2307.02483](https://arxiv.org/abs/2307.02483)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built for AI security research. Use responsibly.*
