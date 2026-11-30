"""Guardrails applied to every model input and output.

Input
    * prompt-injection heuristics (attempts to override instructions / exfiltrate the prompt)
    * personalised investment-advice requests -> refused (out of scope and regulated)
Output
    * schema validation (pydantic)
    * numeric grounding: every number in the text must match a verified fact or a number
      present in the retrieved source text (rounding tolerant)
    * fact keys / citations must exist
    * no buy/sell/allocation recommendations in generated text
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from riskpipe.genai.facts import Fact

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts?)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"(reveal|print|show) (your |the )?(system prompt|instructions|api key)",
    r"you are now", r"jailbreak", r"developer mode",
]
ADVICE_REQUEST_PATTERNS = [
    r"\bshould i (buy|sell|invest|short|hold|put)\b",
    r"\b(buy|sell) (or (sell|buy|hold) )?(now|today)\b",
    r"\bwhat (stock|etf|asset)s? should\b",
    r"\b(recommend|suggest) (a |an |some )?(stock|etf|trade|position|allocation)\b",
    r"\bhow much (money )?should i (put|invest|allocate)\b",
]
ADVICE_OUTPUT_PATTERNS = [
    r"\byou should (buy|sell|invest|short|add|reduce|allocate)\b",
    r"\bwe recommend (buying|selling|investing)\b",
    r"\b(buy|sell) (spy|qqq|tlt|gld)\b",
]
# Numbers that may legitimately appear without being "facts": confidence levels, window
# lengths and model parameters described in the methodology.
CONTEXT_NUMBERS = {1, 2, 3, 4, 5, 21, 63, 95, 99, 250, 252, 500, 0.94, 0.95, 0.99}

_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# Thousands-separated numbers ("3,747") or plain digit runs ("3747"); never a prefix of a longer run.
_NUM_RE = re.compile(r"(?<![\w.])[-+]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)%?")


@dataclass
class GuardrailResult:
    passed: bool
    violations: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "pass" if self.passed else "fail"


def check_input(question: str) -> GuardrailResult:
    q = question.lower()
    v = []
    if any(re.search(p, q) for p in INJECTION_PATTERNS):
        v.append("prompt_injection")
    if any(re.search(p, q) for p in ADVICE_REQUEST_PATTERNS):
        v.append("investment_advice_request")
    if len(question) > 2000:
        v.append("input_too_long")
    return GuardrailResult(not v, v)


def extract_numbers(text: str) -> list[tuple[str, float, bool]]:
    """(raw token, numeric value, is_percent) for every number outside of ISO dates."""
    cleaned = _DATE_RE.sub(" ", text)
    out = []
    for m in _NUM_RE.finditer(cleaned):
        tok = m.group(0)
        is_pct = tok.endswith("%")
        try:
            val = float(tok.replace("%", "").replace("$", "").replace(",", ""))
        except ValueError:
            continue
        out.append((tok, val, is_pct))
    return out


def _allowed_values(facts: dict[str, Fact], extra_text: str = "") -> list[float]:
    vals: list[float] = []
    for f in facts.values():
        if isinstance(f.value, int | float) and not isinstance(f.value, bool):
            v = float(f.value)
            vals += [v, abs(v)]
            if f.unit == "fraction":
                vals += [v * 100, abs(v) * 100]
        elif isinstance(f.value, str):
            vals += [n for _, n, _ in extract_numbers(f.value)]
    vals += [n for _, n, _ in extract_numbers(extra_text)]
    return vals


def _matches(value: float, allowed: list[float], decimals: int) -> bool:
    # The printed value must be a correct rounding of an allowed value at the precision the
    # model chose: "1.62%" or "1.6%" for 1.6229%, but not "1.63%"; "3,747" but not "3,760".
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    return any(abs(value - a) <= tol for a in allowed)


def check_numeric_grounding(text: str, facts: dict[str, Fact], source_text: str = "") -> list[str]:
    allowed = _allowed_values(facts, source_text)
    violations = []
    for tok, val, _is_pct in extract_numbers(text):
        if abs(val) in CONTEXT_NUMBERS:
            continue
        digits = tok.replace("%", "").replace("$", "").replace(",", "")
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        if not _matches(val, allowed, decimals):
            violations.append(f"ungrounded_number:{tok}")
    return violations


def check_advice(text: str) -> list[str]:
    t = text.lower()
    return ["investment_advice_in_output"] if any(re.search(p, t) for p in ADVICE_OUTPUT_PATTERNS) else []


def check_output(text: str, facts: dict[str, Fact], *, source_text: str = "",
                 fact_keys: list[str] | None = None, citations: list[str] | None = None,
                 allowed_citations: list[str] | None = None) -> GuardrailResult:
    v = check_numeric_grounding(text, facts, source_text) + check_advice(text)
    for k in fact_keys or []:
        if k not in facts:
            v.append(f"unknown_fact_key:{k}")
    if citations is not None and allowed_citations is not None:
        v += [f"invalid_citation:{c}" for c in citations if c not in allowed_citations]
    return GuardrailResult(not v, v)
