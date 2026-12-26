import re
from typing import List, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class LocalTranslator:
    """
    Local Arabic (Egyptian dialect input / MSA report output) <-> English
    translator using Hugging Face NLLB-200 (distilled 600M).
    """

    MODEL_NAME = "facebook/nllb-200-distilled-600M"
    SRC_EGY_AR = "arz_Arab"   # Egyptian Arabic
    SRC_MSA_AR = "arb_Arab"   # Modern Standard Arabic (for clean reports)
    LANG_EN = "eng_Latn"      # English

    # Exact translations for fixed Markdown report headings & field labels
    LABEL_MAP = {
        "News & Market Impact Summary": "ملخص الأخبار وتأثير السوق",
        "Market & News Summary": "ملخص الأخبار وتأثير السوق",
        "Statistical Price Forecast (ML Estimate)": "توقعات الأسعار الإحصائية (تقدير تعلم الآلة ML)",
        "Selected News Events and Reported Price Movements": "أبرز الأحداث الإخبارية وتحركات الأسعار المعلنة",
        "Key News Events and Stock Price Movements": "أبرز الأحداث الإخبارية وتحركات الأسعار المعلنة",
        "Total Analyzed Headlines:": "إجمالي العناوين المحللة:",
        "Positive Impact News:": "أخبار ذات تأثير إيجابي:",
        "Negative Impact News:": "أخبار ذات تأثير سلبي:",
        "Neutral Impact News:": "أخبار ذات تأثير محايد:",
        "As of Date:": "اعتباراً من التاريخ:",
        "Last Close Price:": "آخر سعر إغلاق:",
        "Forecast Horizon:": "أفق التوقعات:",
        "Predicted Direction:": "الاتجاه المتوقع:",
        "Predicted Price:": "السعر المتوقع:",
        "Predicted Change (%):": "نسبة التغيير المتوقعة (%):",
        "Model Confidence (%):": "ثقة النموذج (%):",
        "Direction Accuracy (%):": "دقة الاتجاه التاريخية (%):",
        "Model:": "النموذج:",
    }

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None

    def _ensure_loaded(self):
        if self.model is not None and self.tokenizer is not None:
            return
        print(f"Loading translation model ({self.MODEL_NAME}) on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.MODEL_NAME,
            dtype=dtype
        ).to(self.device)
        self.model.eval()

    def _translate_batch(self, texts: List[str], src_lang: str, tgt_lang: str) -> List[str]:
        if not texts:
            return []
        self._ensure_loaded()
        self.tokenizer.src_lang = src_lang
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256
        ).to(self.device)

        forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_lang)
        # num_beams=2 gives better semantic fidelity on GPU without hurting speed much
        beams = 2 if self.device == "cuda" else 1

        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_length=256,
                num_beams=beams,
                do_sample=False
            )
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True)

    def _translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        return self._translate_batch([text], src_lang=src_lang, tgt_lang=tgt_lang)[0]

    def _protect_tokens(self, text: str) -> Tuple[str, List[Tuple[str, str]]]:
        """Protect citations like [AAPL_prices.csv | Record: FORECAST] from translation."""
        placeholders: List[Tuple[str, str]] = []

        def replacer(match: re.Match) -> str:
            token = f"[[{len(placeholders)}]]"
            placeholders.append((token, match.group(0)))
            return token

        protected = re.sub(r"\[[^\[\]]+\|[^\[\]]+\]", replacer, text)
        return protected, placeholders

    def _restore_tokens(self, text: str, placeholders: List[Tuple[str, str]]) -> str:
        for token, original in placeholders:
            if token in text:
                text = text.replace(token, original)
            else:
                idx = token.strip("[]")
                single_bracket = re.compile(rf"\[\s*{re.escape(idx)}\s*\]")
                if single_bracket.search(text):
                    text = single_bracket.sub(original, text, count=1)
                else:
                    text = f"{text} {original}"

        # Clean up any leftover stray numeric placeholders like [0] or [1]
        text = re.sub(r"\s*\[\d+\]\s*", " ", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        return text

    def _normalize_company_tickers(self, text: str) -> str:
        """Replace translated English company names with supported tickers."""
        company_map = {
            r"\bapple\b": "AAPL",
            r"\bamazon\b": "AMZN",
            r"\bericsson\b": "ERIC",
            r"\bgoogle\b": "GOOG",
            r"\balphabet\b": "GOOG",
            r"\btesla\b": "TSLA",
        }
        result = text
        for pattern, ticker in company_map.items():
            if re.search(pattern, result, flags=re.IGNORECASE):
                result = re.sub(pattern, ticker, result, flags=re.IGNORECASE)
        return result

    def _clean_source_en(self, text: str) -> str:
        """Remove inline markdown emphasis on negation words so NLLB never drops them."""
        text = re.sub(r"\*\*(never|not|no)\*\*", r"\1", text, flags=re.IGNORECASE)
        text = re.sub(r"^\*(Note:.*)\*$", r"\1", text.strip())
        return text

    def _match_fixed_heading(self, content: str) -> str:
        stripped = content.strip()
        if stripped in self.LABEL_MAP:
            return self.LABEL_MAP[stripped]
        if stripped.startswith("Financial Analysis Report:"):
            suffix = stripped.replace("Financial Analysis Report:", "", 1).strip()
            return f"تقرير التحليل المالي: {suffix}"
        return ""

    def _translate_structured_value(self, key: str, value: str) -> str:
        """Translate values of known forecast/summary fields accurately without LLM/NLLB drift."""
        val_no_cite, placeholders = self._protect_tokens(value.strip())
        val_clean = val_no_cite.strip()

        if key == "Predicted Direction:":
            upper = val_clean.upper()
            if upper == "UP":
                return self._restore_tokens("صعود (UP)", placeholders)
            if upper == "DOWN":
                return self._restore_tokens("هبوط (DOWN)", placeholders)

        if key == "Forecast Horizon:":
            m = re.match(r"^(\d+)\s+days?$", val_clean, flags=re.IGNORECASE)
            if m:
                return self._restore_tokens(f"{m.group(1)} أيام", placeholders)

        if key == "Model:" and "xgboost" in val_clean.lower():
            return self._restore_tokens("نموذج XGBoost ML", placeholders)

        # Pure numbers, dates, percentages need no translation
        if re.match(r"^[+-]?\d[\d.,:%\-\s]*$", val_clean):
            return self._restore_tokens(val_clean, placeholders)

        return ""

    def _post_process_arabic(self, line: str, original_en: str) -> str:
        if original_en.strip().lower().startswith("disclaimer:"):
            return (
                "إخلاء مسؤولية: هذا التحليل لأغراض معلوماتية وتحليل البيانات التاريخية فقط، "
                "ولا يُشكّل نصيحة مالية أو استثمارية."
            )

        orig_lower = original_en.lower()

        # Guard against flipped sentiment in NLLB output
        if "positive market impact" in orig_lower and "increased" in orig_lower:
            line = line.replace("بأثر سلبي على السوق", "بأثر إيجابي على السوق")
            line = line.replace("بتأثير سلبي على السوق", "بتأثير إيجابي على السوق")
            line = line.replace("تأثير السوق المبلغ عنه: سلبي", "تأثير السوق المبلغ عنه: إيجابي")

        if "negative market impact" in orig_lower and "decreased" in orig_lower:
            line = line.replace("بأثر إيجابي على السوق", "بأثر سلبي على السوق")
            line = line.replace("بتأثير إيجابي على السوق", "بتأثير سلبي على السوق")
            line = line.replace("تأثير السوق المبلغ عنه: إيجابي", "تأثير السوق المبلغ عنه: سلبي")

        replacements = {
            "تقدير المعدل المعدني": "تقدير تعلم الآلة ML",
            "XGBoost ML النموذج": "نموذج XGBoost ML",
            "دقة التوجيه": "دقة الاتجاه",
            "دقة التاريخية في الاتجاه": "دقة الاتجاه التاريخية",
            "أسعار القفل الأخيرة": "آخر سعر إغلاق",
            "آخر سعر مقفل": "آخر سعر إغلاق",
            "آخر مقربة": "آخر سعر إغلاق",
            "أسعار القريبة الأخيرة": "آخر سعر إغلاق",
            "أخبار الموجب": "ملخص الأخبار",
            "شحن الكوارث": "شحن بطاريات Powerpacks",
            "لاحظة:": "ملاحظة:",
            "** أبدا **": "أبداً",
            "** لا **": "لا",
            "ويجب تفسيرها أبدا كتنبؤ مضمون": "ولا يجب تفسيرها أبداً كتنبؤ مضمون",
            "ويجب تفسيرها أبداً كتنبؤ مضمون": "ولا يجب تفسيرها أبداً كتنبؤ مضمون",
            "وهو لا توقع مضمون": "وهو ليس توقعاً مضموناً",
            "هذا تقدير إحصائي صارم و أبداً توقعات مضمونة": "هذا تقدير إحصائي وليس أبداً توقعاً مضموناً",
            "هذا ليس توقع مضمون": "هذا ليس توقعاً مضموناً",
            "التوجه المتوقع:** UP": "الاتجاه المتوقع:** صعود (UP)",
            "التوجه المتوقع:** DOWN": "الاتجاه المتوقع:** هبوط (DOWN)",
            "الاتجاه المتوقع:** أسفل": "الاتجاه المتوقع:** هبوط (DOWN)",
            "الاتجاه المتوقع:** أعلى": "الاتجاه المتوقع:** صعود (UP)",
        }
        for wrong, correct in replacements.items():
            line = line.replace(wrong, correct)

        return re.sub(r"\s{2,}", " ", line).strip()

    def _split_sentences(self, text: str) -> List[str]:
        """Split a long line into sentences while avoiding breaks on abbreviations like Inc. or decimals like 14.6."""
        protected = re.sub(r"\b(Inc|Corp|Ltd|Mr|Mrs|Dr|St|U\.S)\.", r"\1<DOT>", text)
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
        parts = re.split(r"(?<=[.!?])\s+", protected.strip())
        return [p.replace("<DOT>", ".") for p in parts if p.strip()]

    def ar_to_en(self, text: str) -> str:
        if not text.strip():
            return text
        # Fix common typos and support "all available companies" intent
        normalized = text.replace("الشاريكات", "الشركات").replace("شاريكات", "شركات")
        if any(p in normalized for p in ["الشركات المتاحه", "الشركات المتاحة", "كل الشركات", "جميع الشركات"]):
            return "Provide stock price forecasts for all supported companies: AAPL, AMZN, ERIC, GOOG, TSLA"
        translated = self._translate(normalized, src_lang=self.SRC_EGY_AR, tgt_lang=self.LANG_EN)
        return self._normalize_company_tickers(translated)

    def en_to_ar(self, text: str) -> str:
        """Translates line-by-line (batched) with exact field mapping, sentiment guards, and preserved Markdown."""
        if not text.strip():
            return text

        lines_info = []
        batch_sentences: List[str] = []

        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped in ("---", "***"):
                lines_info.append(("raw", line))
                continue

            prefix_match = re.match(r"^(\s*(?:#+\s*|[-*]\s+|\d+\.\s+))", line)
            prefix = prefix_match.group(1) if prefix_match else ""
            content = line[len(prefix):]

            # 1. Exact legal disclaimer
            if content.strip().lower().startswith("disclaimer:"):
                lines_info.append(("disclaimer", prefix, content))
                continue

            # 2. Exact fixed Markdown headings
            fixed_heading = self._match_fixed_heading(content)
            if fixed_heading:
                lines_info.append(("raw", f"{prefix}{fixed_heading}"))
                continue

            # 3. Exact structured bullet fields like **Last Close Price:** 289.2 [cite]
            field_match = re.match(r"^\*\*([^*]+:)\*\*\s*(.*)$", content.strip())
            if field_match:
                en_key, en_val = field_match.group(1).strip(), field_match.group(2).strip()
                if en_key in self.LABEL_MAP:
                    ar_key = self.LABEL_MAP[en_key]
                    ar_val = self._translate_structured_value(en_key, en_val)
                    if ar_val:
                        lines_info.append(("raw", f"{prefix}**{ar_key}** {ar_val}"))
                        continue
                    # Translate only the value while keeping the exact Arabic key
                    protected_val, placeholders = self._protect_tokens(self._clean_source_en(en_val))
                    sentences = self._split_sentences(protected_val)
                    start_idx = len(batch_sentences)
                    batch_sentences.extend(sentences)
                    lines_info.append(("field", prefix, ar_key, en_val, placeholders, start_idx, len(sentences)))
                    continue

            # 4. General prose line
            cleaned = self._clean_source_en(content)
            protected, placeholders = self._protect_tokens(cleaned)
            sentences = self._split_sentences(protected)
            start_idx = len(batch_sentences)
            batch_sentences.extend(sentences)
            lines_info.append(("translate", prefix, content, placeholders, start_idx, len(sentences)))

        translated_batch = self._translate_batch(
            batch_sentences,
            src_lang=self.LANG_EN,
            tgt_lang=self.SRC_MSA_AR
        )

        translated_lines: List[str] = []
        for item in lines_info:
            kind = item[0]
            if kind == "raw":
                translated_lines.append(item[1])
            elif kind == "disclaimer":
                _, prefix, content = item
                translated_lines.append(f"{prefix}{self._post_process_arabic('', content)}")
            elif kind == "field":
                _, prefix, ar_key, en_val, placeholders, start_idx, count = item
                joined = " ".join(s.strip() for s in translated_batch[start_idx:start_idx + count])
                restored = self._restore_tokens(joined, placeholders)
                restored = self._post_process_arabic(restored, en_val)
                translated_lines.append(f"{prefix}**{ar_key}** {restored}")
            else:
                _, prefix, content, placeholders, start_idx, count = item
                joined = " ".join(s.strip() for s in translated_batch[start_idx:start_idx + count])
                restored = self._restore_tokens(joined, placeholders)
                restored = self._post_process_arabic(restored, content)
                translated_lines.append(f"{prefix}{restored}")

        return "\n".join(translated_lines)


if __name__ == "__main__":
    t = LocalTranslator()
    q_ar = input("اكتب جملة بالعامية أو الفصحى لتجربة الترجمة: ").strip()
    print("AR -> EN:", t.ar_to_en(q_ar))
    sample_en = (
        "## Statistical Price Forecast (ML Estimate)\n"
        "- **Last Close Price:** 289.2 [GOOG_prices.csv | Record: FORECAST]\n"
        "- **Predicted Direction:** DOWN [GOOG_prices.csv | Record: FORECAST]\n"
        "- **Forecast Horizon:** 7 days [GOOG_prices.csv | Record: FORECAST]"
    )
    print("EN -> AR:\n" + t.en_to_ar(sample_en))