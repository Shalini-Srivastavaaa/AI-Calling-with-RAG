"""A hard spending cap for judge-model calls. No third-party imports, so it can be tested anywhere.

Before each call the worst case (the whole prompt plus the largest allowed reply) is reserved; the call is refused if
that could take total spend past the cap. After the call the reservation is replaced by the real token counts.
"""
import json
import os

PRICES_PER_MILLION = {"gpt-4o-mini": (0.15, 0.60)}   # US dollars: (input, output)
MAX_OUTPUT_TOKENS = 2048


class BudgetExceeded(BaseException):
    """BaseException on purpose: retry loops that catch Exception must not retry past the cap."""


def estimate_tokens(text: str) -> int:
    """A deliberately high estimate (English averages about 4 characters per token)."""
    return len(text) // 3 + 20


class Budget:
    def __init__(self, cap_usd: float = 2.0, input_per_million: float = 0.15, output_per_million: float = 0.60,
                 spent_before: float = 0.0):
        self.cap = cap_usd
        self.input_price, self.output_price = input_per_million / 1e6, output_per_million / 1e6
        self.spent_before = spent_before     # earlier runs count against the same cap
        self.spent = 0.0                     # from reported token counts
        self.unconfirmed = 0.0               # calls that failed or reported no usage: assumed billed
        self.reserved = 0.0
        self.calls = self.input_tokens = self.output_tokens = self.calls_without_usage = 0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens * self.input_price + output_tokens * self.output_price

    @property
    def total(self) -> float:
        return self.spent_before + self.spent + self.unconfirmed

    def reserve(self, input_estimate: int, max_output: int = MAX_OUTPUT_TOKENS) -> float:
        amount = self.cost(input_estimate, max_output)
        if self.total + self.reserved + amount > self.cap:
            raise BudgetExceeded(f"spend cap of ${self.cap:.2f} reached: ${self.total:.4f} spent, "
                                 f"${self.reserved:.4f} in flight, next call could cost ${amount:.4f}")
        self.reserved += amount
        return amount

    def settle(self, reserved: float, input_tokens: int, output_tokens: int) -> None:
        self.reserved -= reserved
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.spent += self.cost(input_tokens, output_tokens)

    def forfeit(self, reserved: float) -> None:
        """No token counts for this call: count the worst case so the cap stays safe."""
        self.reserved -= reserved
        self.calls_without_usage += 1
        self.unconfirmed += reserved

    def report(self) -> dict:
        return {"cap_usd": self.cap, "calls": self.calls, "calls_without_usage": self.calls_without_usage,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "cost_usd": round(self.spent, 6), "unconfirmed_usd": round(self.unconfirmed, 6),
                "earlier_runs_usd": round(self.spent_before, 6), "total_usd": round(self.total, 6)}


def read_spend(path: str) -> float:
    """Total spent by earlier runs, from the ledger file (0 if there is none)."""
    if not os.path.exists(path):
        return 0.0
    with open(path, encoding="utf-8") as f:
        return sum(r["cost_usd"] + r["unconfirmed_usd"] for r in json.load(f)["runs"])


def add_to_ledger(path: str, name: str, budget: Budget) -> None:
    ledger = {"runs": []}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            ledger = json.load(f)
    ledger["runs"].append({"name": name, **budget.report()})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
