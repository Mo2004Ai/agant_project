# Financial Analysis Multi-Agent System

An automated, guardrailed **4-Agent Pipeline** for analyzing financial news, correlating events with historical stock movements, and generating 7-day statistical price forecasts—available in both **Arabic** and **English** through a FastAPI web interface or CLI.

> **Disclaimer:** This system is strictly for informational purposes and historical data analysis only. It does **not** constitute financial or investment advice.

## Supported Tickers

`AAPL` · `AMZN` · `ERIC` · `GOOG` · `TSLA`

## Team

| Member | Role | Key Responsibilities & Files |
| :--- | :--- | :--- |
| **Mohamed Yahia** | Data & RAG-lite Engineer (+ Translation, Forecasting & Web UI) | `data/`, `rag_tool.py`, `download_prices.py`, `forecast_tool.py`, `translator.py`, `api.py`, `index.html` |
| **Ahmed Khaled** | Intake & Guardrails Engineer | `agent_1.py`, `guardrails.py`, `config.py` |
| **Abdelrahman Ahmed** | Retriever & Financial Analyst Engineer | `agent_2.py`, `agent_3.py` |
| **Mohamed Mansour** | Fact-Checker, Integration & Demo Lead | `agent_4.py`, `main.py`, `DEMO.md`, `README.md` |

## System Architecture

```
User Input (AR / EN)
        │
        ▼
Local Translator (facebook/nllb-200-distilled-600M: Egyptian AR ↔ EN ↔ MSA AR)
        │
        ▼
Agent 1 — Intake & Guardrails (agent_1.py, guardrails.py)
   • Classifies query (historical analysis vs. rejected investment advice)
   • Validation Guardrail (supported tickers only)
   • Budget Guardrail (max_searches = 3, max_retries = 2)
   • Approval Guardrail (explicit confirmation for multi-stock queries)
        │
        ▼
Agent 2 — Retriever & Forecasting (agent_2.py, rag_tool.py, forecast_tool.py)
   • RAG-lite keyword retrieval with source citations
   • XGBoost 7-day direction & price forecast
   • Untrusted Text Guardrail (<retrieved_news> ... </retrieved_news> isolation)
        │
        ▼
Agent 3 — Financial Analyst (agent_3.py)
   • Synthesizes isolated data into a grounded Markdown report
        │
        ▼
Agent 4 — Fact-Checker & Compliance (agent_4.py)
   • Verifies numbers, percentages, and citations against source context
   • Enforces mandatory financial disclaimer
   • Feedback Loop: auto-revises via Agent 3 on mismatch (up to max_retries)
        │
        ▼
Clean End-User Output (Web UI / CLI)
```

## Key Features

* **4-Agent Pipeline with Guardrails:** End-to-end validation, search budget limits, multi-stock user approval, and XML-tag isolation to defend against prompt injection.
* **ML Price Forecasting (`XGBoost`):** Uses 7 technical indicators (`return_1d`, `return_5d`, `price_to_ma5`, `price_to_ma20`, `volatility_10`, `rsi_14`, `volume_change`) with a chronological **80% / 20%** train/test split to prevent data leakage.
* **Offline Bilingual Translation (`NLLB-200`):** Runs `facebook/nllb-200-distilled-600M` locally to understand Egyptian Arabic (`arz_Arab`) and generate clean Modern Standard Arabic (`arb_Arab`) reports while protecting citations, numbers, and Markdown.
* **FastAPI Web Interface:** Clean bilingual chat UI (`index.html`) supporting instant Arabic/English switching, **Dark / Light Mode**, and quick-select ticker buttons.

## Project Structure

```
├── data/                   # Company news files and historical CSV price data
├── config.py               # System configuration and budget limits
├── guardrails.py           # Validation, budget, approval & untrusted-text rules
├── rag_tool.py             # Local RAG-lite search tool with source citations
├── download_prices.py      # Historical stock price updater (Yahoo Finance)
├── forecast_tool.py        # XGBoost classifier & regressor (7-day forecast)
├── translator.py           # Local NLLB-200 AR ↔ EN translator
├── agent_1.py              # Intake & Guardrails Agent
├── agent_2.py              # Retriever & Forecasting Agent
├── agent_3.py              # Financial Analyst Agent
├── agent_4.py              # Fact-Checker & Compliance Agent
├── main.py                 # CLI orchestration with feedback loop
├── api.py                  # FastAPI backend server
├── index.html              # Bilingual Web UI (AR / EN, Dark / Light Mode)
├── DEMO.md                 # Live demo guide and 6 test scenarios
└── README.md               # Project documentation
```

## Setup & Installation

1. **Install dependencies:**

   ```bash
   pip install fastapi uvicorn pydantic pandas numpy scikit-learn xgboost torch transformers python-dotenv
   ```

2. **Configure environment variables:**
   Create a `.env` file in the project root (do **not** commit it to GitHub):

   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

3. **Run the Web Server (Recommended):**

   ```bash
   uvicorn api:app --reload
   ```

   Or using Python directly:

   ```bash
   python -m uvicorn api:app --reload
   ```

   Open your browser at: `http://127.0.0.1:8000`

4. **Run in CLI Mode (Optional):**

   ```bash
   python main.py
   ```