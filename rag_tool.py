import os
import re
from typing import List, Dict

DATA_DIR = "data"

def get_available_tickers() -> List[str]:
    """
    دالة مساعدة للدور الثاني (Validation Guardrail):
    ترجع قائمة بالأسهم المتاحة فعلياً في مجلد الداتا.
    """
    tickers = set()
    if not os.path.exists(DATA_DIR):
        return []
    for filename in os.listdir(DATA_DIR):
        if filename.endswith("_news.txt"):
            ticker = filename.split("_")[0].upper()
            tickers.add(ticker)
    return sorted(list(tickers))

def search_documents(ticker: str, query: str = "", top_k: int = 3) -> List[Dict]:
    """
    أداة البحث (RAG-lite Tool) للدور الثالث والرابع:
    تسترجع الملخص الإحصائي للسهم + أهم الفقرات الإخبارية المطابقة مع اسم الملف المصدر.
    """
    ticker = ticker.upper().strip()
    filepath = os.path.join(DATA_DIR, f"{ticker}_news.txt")

    if not os.path.exists(filepath):
        return [{"error": f"Ticker '{ticker}' not found in local database."}]

    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # تقسيم الملف إلى بلوكات بناءً على السطر الفارغ
    blocks = [b.strip() for b in content.split("\n\n") if b.strip()]
    
    # أول بلوك دائماً هو الملخص الإحصائي (Summary Header)
    summary_block = blocks[0] if blocks else ""
    news_blocks = blocks[1:] if len(blocks) > 1 else []

    query_words = set(re.findall(r'\w+', query.lower()))
    scored_news = []

    for idx, block in enumerate(news_blocks, start=1):
        block_words = set(re.findall(r'\w+', block.lower()))
        score = len(query_words.intersection(block_words)) if query_words else 1
        scored_news.append({
            "source_file": f"{ticker}_news.txt",
            "record_id": idx,
            "score": score,
            "text": block
        })

    # ترتيب الأخبار من الأعلى تطابقاً للأقل
    scored_news.sort(key=lambda x: x["score"], reverse=True)
    top_results = scored_news[:top_k]

    # إرفاق الملخص الإحصائي في بداية النتائج لتسهيل التدقيق الحسابي
    final_results = [{
        "source_file": f"{ticker}_news.txt",
        "record_id": "SUMMARY",
        "score": 999,
        "text": summary_block
    }] + top_results

    return final_results

# اختبار سريع للتأكد أن الأداة تعمل وتسترجع الجملة المحقونة
if __name__ == "__main__":
    print("Available Tickers:", get_available_tickers())
    print("\n--- Testing Search on TSLA (Deliveries) ---")
    for res in search_documents("TSLA", "deliveries", top_k=2):
        print(f"[{res['source_file']} | Record: {res['record_id']}]:\n{res['text']}\n")