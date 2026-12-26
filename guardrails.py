import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class GuardrailResult:
    allowed: bool
    message: str
    tickers: Optional[List[str]] = None


class ValidationGuardrail:
    """
    Validates user input and checks whether requested stock tickers
    exist in the available dataset.
    """

    def __init__(self, available_tickers: List[str]):
        self.available_tickers = {
            ticker.upper() for ticker in available_tickers
        }

    def extract_tickers(self, user_input: str) -> List[str]:
        """Extract valid ticker symbols mentioned in the user input."""

        found_tickers = []

        for ticker in self.available_tickers:
            pattern = rf"\b{re.escape(ticker)}\b"

            if re.search(pattern, user_input, re.IGNORECASE):
                found_tickers.append(ticker)

        return sorted(found_tickers)

    def validate(self, user_input: str) -> GuardrailResult:
        """Validate the input before passing it to the next agent."""

        if not user_input or not user_input.strip():
            return GuardrailResult(
                allowed=False,
                message="Please enter a valid question."
            )

        tickers = self.extract_tickers(user_input)

        if not tickers:
            return GuardrailResult(
                allowed=False,
                message=(
                    "No supported stock ticker was found. "
                    f"Available tickers: {', '.join(sorted(self.available_tickers))}"
                )
            )

        return GuardrailResult(
            allowed=True,
            message="Input validation passed.",
            tickers=tickers
        )


class BudgetGuardrail:
    """
    Controls search operations, retries, and approval
    for requests involving multiple stocks.
    """

    def __init__(
        self,
        max_searches: int = 5,
        max_retries: int = 2
    ):
        self.max_searches = max_searches
        self.max_retries = max_retries

        self.search_count = 0
        self.retry_count = 0

    def check_search_budget(self) -> GuardrailResult:
        """Check whether another search operation is allowed."""

        if self.search_count >= self.max_searches:
            return GuardrailResult(
                allowed=False,
                message="Search budget exceeded."
            )

        return GuardrailResult(
            allowed=True,
            message="Search operation allowed."
        )

    def consume_search(self) -> GuardrailResult:
        """Register one search operation."""

        result = self.check_search_budget()

        if not result.allowed:
            return result

        self.search_count += 1

        return GuardrailResult(
            allowed=True,
            message=(
                f"Search approved. "
                f"Usage: {self.search_count}/{self.max_searches}"
            )
        )

    def consume_retry(self) -> GuardrailResult:
        """Register one retry attempt."""

        if self.retry_count >= self.max_retries:
            return GuardrailResult(
                allowed=False,
                message="Maximum retry attempts exceeded."
            )

        self.retry_count += 1

        return GuardrailResult(
            allowed=True,
            message=(
                f"Retry approved. "
                f"Usage: {self.retry_count}/{self.max_retries}"
            )
        )

    def check_multiple_tickers(
        self,
        tickers: List[str],
        approved: bool = False
    ) -> GuardrailResult:
        """Require user approval before comparing multiple stocks."""

        if len(tickers) > 1 and not approved:
            return GuardrailResult(
                allowed=False,
                message=(
                    "This request involves multiple stocks. "
                    "User approval is required before proceeding."
                ),
                tickers=tickers
            )

        return GuardrailResult(
            allowed=True,
            message="Ticker count approved.",
            tickers=tickers
        )

    def reset(self):
        """Reset counters for a new user request."""

        self.search_count = 0
        self.retry_count = 0