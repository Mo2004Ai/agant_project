# Financial Analysis Multi-Agent System

An AI-powered, guardrailed **4-Agent Pipeline** designed to analyze stock-related news, correlate events with historical market impact, and generate 7-day statistical price forecasts—available in both **Arabic** and **English** through a **FastAPI** web interface or CLI.

> **Disclaimer:** This project is strictly for educational and informational purposes only. It does **not** constitute financial or investment advice. Always conduct independent research before making financial decisions.

---

## 1. Team

| Member | Role | Key Responsibilities & Files |
| :--- | :--- | :--- |
| **Mohamed Yahia** | Data & RAG-lite Engineer (+ Translation, Forecasting & Web UI) | `data/`, `rag_tool.py`, `download_prices.py`, `forecast_tool.py`, `translator.py`, `api.py`, `index.html` |
| **Ahmed Khaled** | Intake & Guardrails Engineer | `agent_1.py`, `guardrails.py`, `config.py` |
| **Abdelrahman Ahmed** | Retriever & Financial Analyst Engineer | `agent_2.py`, `agent_3.py` |
| **Mohamed Mansour** | Fact-Checker, Integration & Demo Lead | `agent_4.py`, `main.py`, `DEMO.md`, `README.md` |

---

## 2. Supported Tickers & Dataset Description

The project uses local news datasets (130 analyzed news headlines across 5 stock tickers) and historical price CSV files stored inside the `data/` directory:

* `AAPL_news.txt` — Apple (`AAPL`)
* `AMZN_news.txt` — Amazon (`AMZN`)
* `ERIC_news.txt` — Ericsson (`ERIC`)
* `GOOG_news.txt` — Google (`GOOG`)
* `TSLA_news.txt` — Tesla (`TSLA`)

Historical stock prices are stored in `data/prices/` and updated via `download_prices.py` (Yahoo Finance). Stocks outside this supported list are rejected during validation.

---

## 3. System Architecture

```text
User Input (AR / EN — Web UI or CLI)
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
   • RAG-lite keyword retrieval with source filenames & record IDs
   • XGBoost 7-day direction & price forecast
   • Untrusted Text Guardrail (<retrieved_news> ... </retrieved_news> isolation)
        │
        ▼
Agent 3 — Financial Analyst (agent_3.py)
   • Uses Google Gemini API to synthesize isolated context into a Markdown report
   • Includes source references and mandatory disclaimer
        │
        ▼
Agent 4 — Fact-Checker & Compliance (agent_4.py)
   • Validates numerical references, source citations, and disclaimer presence
   • Feedback Loop: auto-revises via Agent 3 on mismatch (up to max_retries)
        │
        ▼
Clean End-User Output (Web UI / CLI)
```

---

## 4. Key Features

* **4-Agent Pipeline with Guardrails:** End-to-end validation, search budget limits, multi-stock user approval, and XML-tag isolation to defend against prompt injection.
* **ML Price Forecasting (`XGBoost`):** Uses 7 technical indicators (`return_1d`, `return_5d`, `price_to_ma5`, `price_to_ma20`, `volatility_10`, `rsi_14`, `volume_change`) with a chronological **80% / 20%** train/test split to prevent data leakage.
* **Offline Bilingual Translation (`NLLB-200`):** Runs `facebook/nllb-200-distilled-600M` locally to understand Egyptian Arabic (`arz_Arab`) and generate clean Modern Standard Arabic (`arb_Arab`) reports while protecting citations, numbers, and Markdown.
* **FastAPI Web Interface:** Clean bilingual chat UI (`index.html`) supporting instant Arabic/English switching, **Dark / Light Mode**, and quick-select ticker buttons.

---

## 5. Technologies Used

* **Core & AI:** Python 3.11+, Google Gemini API (`google-genai`), Regular Expressions, Decimal, JSON
* **ML & NLP:** `xgboost`, `scikit-learn`, `pandas`, `numpy`, `torch`, `transformers` (`facebook/nllb-200-distilled-600M`)
* **Backend & Web UI:** `fastapi`, `uvicorn`, `pydantic`, HTML/CSS/JS
* **Testing & Config:** `unittest`, `python-dotenv`

---

## 6. Project Structure

```text
project/
├── data/                         # Company news files and historical CSV price data
├── config.py                     # System configuration and budget limits
├── guardrails.py                 # Validation, budget, approval & untrusted-text rules
├── rag_tool.py                   # Local RAG-lite search tool with source citations
├── download_prices.py            # Historical stock price updater (Yahoo Finance)
├── forecast_tool.py              # XGBoost classifier & regressor (7-day forecast)
├── translator.py                 # Local NLLB-200 AR ↔ EN translator
├── agent_1.py                    # Intake & Guardrails Agent
├── agent_2.py                    # Retriever & Forecasting Agent
├── agent_3.py                    # Financial Analyst Agent
├── agent_4.py                    # Fact-Checker & Compliance Agent
├── main.py                       # CLI orchestration with feedback loop
├── api.py                        # FastAPI backend server
├── index.html                    # Bilingual Web UI (AR / EN, Dark / Light Mode)
├── gemini_connection_check.py    # API connectivity test script
├── test_agent_4.py               # Unit tests for Fact-Checker
├── test_guardrails.py            # Unit tests for Guardrails
├── requirements.txt              # Python dependencies
├── .gitignore                    # Excludes .env and local caches
├── DEMO.md                       # Live demo guide and 6 test scenarios
└── README.md                     # Project documentation
```

---

## 7. Installation & Setup

### Requirements
* Python 3.11+
* A Google Gemini API key

### Install Dependencies
```bash
pip install -r requirements.txt
```
*(Or install directly: `pip install fastapi uvicorn pydantic pandas numpy scikit-learn xgboost torch transformers python-dotenv google-genai`)*

### Configure Environment Variables
Create a `.env` file in the project root directory (never commit it to GitHub):
```env
GEMINI_API_KEY=your_api_key_here
```

---

## 8. How to Run

### Web Interface (Recommended)
```bash
uvicorn api:app --reload
```
Or using Python directly:
```bash
python -m uvicorn api:app --reload
```
Open your browser at: `http://127.0.0.1:8000`

### CLI Mode (Optional)
```bash
python main.py
```
Example prompt:
```text
Analyze AAPL stock performance and recent news.
```

---

## 9. Testing

Run all unit tests:
```bash
python -m unittest discover -v
```

Check the Gemini API connection:
```bash
python gemini_connection_check.py
```

### Verified Test Results
* **13 unit tests passed.**
* Gemini API connection test succeeded.
* `AAPL` end-to-end analysis completed successfully.
* **Agent 4** approved the corrected report.
* Unsupported `NVDA` request was correctly rejected by **Agent 1**.

---

## 10. Limitations

* The retrieval component uses keyword matching (`RAG-lite`) rather than vector embeddings.
* News retrieval is based on local datasets and does not fetch live breaking news.
* The system does not currently execute live trading or provide real-time brokerage feeds.
* Fact-checking validates numerical presence, source references, and disclaimers; it does not guarantee complete financial or mathematical correctness.
* News sentiment does not establish a causal relationship with stock price movements.
* Generated reports are informational and should not be treated as investment recommendations.

---

## 11. Disclaimer

This project is for educational and informational purposes only. It does not constitute financial or investment advice. Always conduct independent research before making financial decisions.