import re
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent_1 import IntakeAgent
from agent_2 import RetrieverAgent
from agent_3 import FinancialAnalystAgent
from agent_4 import FactCheckerAgent
from download_prices import TICKERS
from translator import LocalTranslator

app = FastAPI(title="Financial Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load translator once at startup
translator = LocalTranslator()


def clean_report_for_user(text: str) -> str:
    """Remove internal source citations, extra brackets, and ML model labels for the end user."""
    # Remove citations like [AAPL_prices.csv | Record: FORECAST] or [AAPL_news.txt | Record: 1]]
    text = re.sub(r"\s*\[[^\[\]]+\|[^\[\]]+\]+\.?", "", text)
    # Remove standalone Model line (English or Arabic)
    text = re.sub(r"^\s*[-*]\s*\*\*(Model|النموذج):\*\*.*\n?", "", text, flags=re.MULTILINE)
    # Clean up extra spaces before punctuation or at end of lines
    text = re.sub(r"\s+([.,])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class ChatRequest(BaseModel):
    question: str
    lang: str = "ar"
    approved: bool = False


class ChatResponse(BaseModel):
    status: str  # "completed" | "approval_required" | "stopped" | "error"
    message: str = ""
    tickers: List[str] = []
    report_en: str = ""
    report_ar: str = ""
    verified: Optional[bool] = None
    searches_used: str = ""
    forecasts_count: int = 0


@app.get("/")
def serve_ui():
    index_path = Path(__file__).parent / "index.html"
    return FileResponse(index_path)


@app.get("/tickers")
def get_tickers():
    return {"tickers": list(TICKERS)}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        return ChatResponse(
            status="error",
            message="Please enter a question." if req.lang == "en" else "من فضلك اكتب سؤالك أولاً."
        )

    if req.lang == "ar":
        working_question = translator.ar_to_en(question)
    else:
        working_question = question

    intake_agent = IntakeAgent()
    retriever_agent = RetrieverAgent(budget=intake_agent.budget)
    analyst_agent = FinancialAnalystAgent()
    fact_checker = FactCheckerAgent()

    # Step 1: Intake & Guardrails
    intake_result = intake_agent.process_request(working_question, approved=req.approved)

    if intake_result["status"] == "approval_required":
        tickers = intake_result.get("tickers", [])
        msg = (
            f"This request involves multiple stocks ({', '.join(tickers)}). Do you approve proceeding?"
            if req.lang == "en"
            else f"هذا الطلب يشمل أكثر من شركة ({'، '.join(tickers)}). هل توافق على المتابعة؟"
        )
        return ChatResponse(
            status="approval_required",
            message=msg,
            tickers=tickers
        )

    if intake_result["status"] != "accepted":
        msg = intake_result.get("message", "Request stopped during validation.")
        if req.lang == "ar" and msg:
            msg = translator.en_to_ar(msg)
        return ChatResponse(status="stopped", message=msg)

    # Step 2: Retrieval & ML Forecasting
    retriever_result = retriever_agent.retrieve(
        question=working_question,
        intake_output=intake_result,
        top_k=3
    )

    if retriever_result["status"] not in ("retrieved", "budget_exceeded"):
        return ChatResponse(
            status="stopped",
            message=retriever_result.get("message", "Retrieval failed.")
        )

    # Step 3: Financial Analyst
    analyst_result = analyst_agent.analyze(
        question=working_question,
        retriever_output=retriever_result,
        feedback=None
    )

    if analyst_result["status"] != "analyzed":
        return ChatResponse(
            status="error",
            message=analyst_result.get("message", "Analysis failed.")
        )

    # Step 4: Fact Checker & Feedback Loop
    check_result = None
    for attempt in range(intake_agent.budget.max_retries + 1):
        check_result = fact_checker.verify(
            analyst_result["report"],
            retriever_result["isolated_context"]
        )
        if check_result["approved"]:
            break
        if attempt == intake_agent.budget.max_retries:
            break
        retry_result = intake_agent.budget.consume_retry()
        if not retry_result.allowed:
            break
        analyst_result = analyst_agent.analyze(
            question=working_question,
            retriever_output=retriever_result,
            feedback=check_result["feedback"]
        )
        if analyst_result["status"] != "analyzed":
            return ChatResponse(
                status="error",
                message=analyst_result.get("message", "Correction failed.")
            )

    raw_report_en = analyst_result["report"]
    report_en = clean_report_for_user(raw_report_en)
    report_ar = (
        clean_report_for_user(translator.en_to_ar(raw_report_en))
        if req.lang == "ar"
        else ""
    )

    return ChatResponse(
        status="completed",
        tickers=intake_result.get("tickers", []),
        report_en=report_en,
        report_ar=report_ar,
        verified=bool(check_result["approved"]) if check_result else False,
        searches_used=f"{intake_agent.budget.search_count}/{intake_agent.budget.max_searches}",
        forecasts_count=len(retriever_result.get("forecasts", []))
    )