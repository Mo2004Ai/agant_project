import re
from decimal import Decimal, InvalidOperation


DISCLAIMER_KEYWORDS = [
    "not financial advice",
    "not a financial advisor",
    "informational purposes",
    "does not constitute financial or investment advice",
    "not constitute investment advice",
    "ليست نصيحة مالية",
    "ليست توصية استثمارية",
    "لأغراض المعلومات فقط"
]


class FactCheckerAgent:

    def __init__(self):
        self.name = "Fact Checker Agent"

    def extract_records(self, context):

        pattern = r'<retrieved_news\s+([^>]*)>(.*?)</retrieved_news>'
        matches = re.findall(pattern, context, re.DOTALL)

        records = []

        for attributes, content in matches:

            source = re.search(r'source="([^"]+)"', attributes)
            record_id = re.search(r'record_id="([^"]+)"', attributes)

            records.append({
                "source": source.group(1) if source else "",
                "record_id": record_id.group(1) if record_id else "",
                "content": content.strip()
            })

        return records

    def extract_numbers(self, text):

        text = re.sub(r'\[[^\]]*\]', '', text)
        text = re.sub(r'^\s*[-*]\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)

        pattern = r'(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?%?'

        numbers = re.findall(pattern, text)

        extracted = set()

        for number in numbers:

            normalized = (
                number.replace(",", "")
                .replace("%", "")
                .strip()
            )

            try:
                value = Decimal(normalized)

                if value.is_finite():
                    extracted.add(value.normalize())

            except InvalidOperation:
                continue

        return extracted

    def check_numbers(self, report, context):

        report_numbers = self.extract_numbers(report)
        context_numbers = self.extract_numbers(context)

        unsupported = report_numbers - context_numbers

        return {
            "passed": len(unsupported) == 0,
            "unsupported_numbers": sorted(
                str(number) for number in unsupported
            ),
            "report_numbers_count": len(report_numbers),
            "context_numbers_count": len(context_numbers)
        }

    def check_sources(self, report, records):

        if not records:
            return {
                "passed": False,
                "message": "No retrieved records were found."
            }

        valid_references = []

        for record in records:

            source = record["source"]
            record_id = record["record_id"]

            if not source or not record_id:
                continue

            reference_pattern = (
                re.escape(source)
                + r'\s*\|\s*Record:\s*'
                + re.escape(record_id)
            )

            if re.search(reference_pattern, report, re.IGNORECASE):
                valid_references.append({
                    "source": source,
                    "record_id": record_id
                })

        return {
            "passed": len(valid_references) > 0,
            "valid_references": valid_references,
            "message": (
                "Valid source references found."
                if valid_references
                else "No valid source references found in the report."
            )
        }

    def check_disclaimer(self, report):

        report_lower = report.lower()

        passed = any(
            keyword in report_lower
            for keyword in DISCLAIMER_KEYWORDS
        )

        return {
            "passed": passed,
            "message": (
                "Financial disclaimer found."
                if passed
                else "Financial disclaimer is missing."
            )
        }

    def verify(self, report, isolated_context):

        records = self.extract_records(isolated_context)

        number_check = self.check_numbers(
            report,
            isolated_context
        )

        source_check = self.check_sources(
            report,
            records
        )

        disclaimer_check = self.check_disclaimer(report)

        checks = {
            "numbers": number_check,
            "sources": source_check,
            "disclaimer": disclaimer_check
        }

        errors = []

        if not number_check["passed"]:
            errors.append(
                "Unsupported numerical claims: "
                + ", ".join(number_check["unsupported_numbers"])
            )

        if not source_check["passed"]:
            errors.append(source_check["message"])

        if not disclaimer_check["passed"]:
            errors.append(disclaimer_check["message"])

        approved = len(errors) == 0

        feedback = (
            "The report passed all verification checks."
            if approved
            else "Please correct the following issues:\n"
            + "\n".join(errors)
        )

        return {
            "approved": approved,
            "checks": checks,
            "errors": errors,
            "feedback": feedback
        }