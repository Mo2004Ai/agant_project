import json
from typing import Optional

from agent_1 import IntakeAgent
from agent_2 import RetrieverAgent
from agent_3 import FinancialAnalystAgent
from agent_4 import FactCheckerAgent
from translator import LocalTranslator


def run_pipeline(
    question: str,
    lang: str = "en",
    translator: Optional[LocalTranslator] = None
):
    if lang == "ar" and translator is None:
        translator = LocalTranslator()

    if lang == "ar":
        print("\n[0/4] Translating your question to English...")
        working_question = translator.ar_to_en(question)
        print(f"-> Translated Question: {working_question}")
    else:
        working_question = question

    print("\n" + "=" * 55)
    print("   Financial Analysis System (Agents 1 -> 4)")
    print("=" * 55)

    intake_agent = IntakeAgent()
    retriever_agent = RetrieverAgent(budget=intake_agent.budget)
    analyst_agent = FinancialAnalystAgent()
    fact_checker = FactCheckerAgent()

    # Step 1: Agent 1
    print("\n[1/4] Running Agent 1 (Intake & Guardrails)...")

    intake_result = intake_agent.process_request(working_question)

    if intake_result["status"] == "approval_required":
        print("\nApproval Required:", intake_result["message"])
        print("Tickers:", ", ".join(intake_result["tickers"]))

        prompt_msg = (
            "هل توافق على المتابعة؟ (y/n): "
            if lang == "ar"
            else "Do you approve? (y/n): "
        )
        answer = input(prompt_msg).strip().lower()

        if answer in ("y", "yes", "نعم", "اه", "آه"):
            intake_result = intake_agent.process_request(
                working_question,
                approved=True
            )
        else:
            print("\n[STOPPED] Request rejected by user.")
            return

    if intake_result["status"] != "accepted":
        msg = intake_result.get("message", "")
        print(f"\n[STOPPED at {intake_result.get('stage')}] {msg}")
        if lang == "ar" and translator and msg:
            print(f"-> بالعربي: {translator.en_to_ar(msg)}")
        return

    print("-> Accepted! Tickers:", ", ".join(intake_result["tickers"]))
    print("-> Request Type:", intake_result["classification"]["request_type"])

    # Step 2: Agent 2
    print("\n[2/4] Running Agent 2 (Retriever & Untrusted Text Guardrail)...")

    retriever_result = retriever_agent.retrieve(
        question=working_question,
        intake_output=intake_result,
        top_k=3
    )

    if retriever_result["status"] not in ("retrieved", "budget_exceeded"):
        print(
            f"\n[STOPPED at {retriever_result.get('stage')}] "
            f"{retriever_result.get('message')}"
        )
        return

    if retriever_result["status"] == "budget_exceeded":
        print(
            f"\n[WARNING] {retriever_result.get('message')} "
            "— continuing with retrieved data so far."
        )

    print(
        f"-> Retrieved {len(retriever_result.get('records', []))} record(s) "
        f"| Searches used: {intake_agent.budget.search_count}/"
        f"{intake_agent.budget.max_searches}"
    )

    forecasts = retriever_result.get("forecasts", [])
    if forecasts:
        print(f"-> Forecasts generated: {len(forecasts)} (XGBoost)")

    # Step 3: Agent 3
    print("\n[3/4] Running Agent 3 (Financial Analyst)...")

    analyst_result = analyst_agent.analyze(
        question=working_question,
        retriever_output=retriever_result,
        feedback=None
    )

    if analyst_result["status"] != "analyzed":
        print(
            f"\n[STOPPED at {analyst_result.get('stage')}] "
            f"{analyst_result.get('message')}"
        )
        return

    print("\n" + "-" * 55)
    print("DRAFT REPORT (From Agent 3 - Pre Fact-Check)")
    print("-" * 55)
    print(analyst_result["report"])
    print("-" * 55)

    print("\nSources Used:")
    print(
        json.dumps(
            analyst_result["sources_used"],
            indent=2,
            ensure_ascii=False
        )
    )

    # Step 4: Agent 4 - Fact Checker & Feedback Loop
    print("\n[4/4] Running Agent 4 (Fact Checker)...")

    check_result = None

    for attempt in range(intake_agent.budget.max_retries + 1):
        check_result = fact_checker.verify(
            analyst_result["report"],
            retriever_result["isolated_context"]
        )

        print("\n" + "-" * 55)
        print(f"FACT CHECKER - Attempt {attempt + 1}")
        print("-" * 55)

        print("Approved:", check_result["approved"])
        print(
            "Checks:",
            json.dumps(
                check_result["checks"],
                indent=2,
                ensure_ascii=False
            )
        )

        if check_result["approved"]:
            print("\n[SUCCESS] Report approved by Fact Checker.")
            break

        print("\n[REJECTED] Report needs correction.")
        print("Feedback:", check_result["feedback"])

        if attempt == intake_agent.budget.max_retries:
            print("\n[WARNING] Maximum retries reached.")
            break

        retry_result = intake_agent.budget.consume_retry()

        if not retry_result.allowed:
            print("\n[BLOCKED] " + retry_result.message)
            break

        print("[RETRY] " + retry_result.message)
        print("\nSending feedback to Agent 3...")

        analyst_result = analyst_agent.analyze(
            question=working_question,
            retriever_output=retriever_result,
            feedback=check_result["feedback"]
        )

        if analyst_result["status"] != "analyzed":
            print("\n[ERROR] Agent 3 failed to correct the report.")
            print(analyst_result.get("message"))
            return

    # Final Report
    final_report = analyst_result["report"]

    print("\n" + "=" * 55)
    print("FINAL REPORT (EN)")
    print("=" * 55)
    print(final_report)
    print("=" * 55)

    if lang == "ar" and translator:
        print("\nTranslating final report to Arabic...")
        final_report_ar = translator.en_to_ar(final_report)
        print("\n" + "=" * 55)
        print("FINAL REPORT (AR)")
        print("=" * 55)
        print(final_report_ar)
        print("=" * 55)

    print("\nFinal Verification:", check_result["approved"])


if __name__ == "__main__":
    print("=== Choose Language / اختر اللغة ===")
    print("1 - العربية (Arabic)")
    print("2 - English")
    choice = input("Select (1/2): ").strip()

    lang = "ar" if choice == "1" else "en"

    if lang == "ar":
        user_question = input("\nاكتب سؤالك المالي (بالعامية أو الفصحى): ").strip()
    else:
        user_question = input("\nEnter your financial question: ").strip()

    run_pipeline(user_question, lang=lang)