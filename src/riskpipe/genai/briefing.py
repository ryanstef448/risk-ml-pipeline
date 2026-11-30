"""Daily risk briefing: an LLM-written narrative constrained to verified facts.

If the model's output still fails guardrails after self-correction, the deterministic
template briefing is published instead and the fallback is recorded -- a hallucinated
number is never shown to a reader.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from riskpipe.genai.facts import Fact, facts_for_prompt
from riskpipe.genai.guarded import guarded_generate
from riskpipe.genai.guardrails import GuardrailResult, check_output
from riskpipe.genai.llm import LLMClient
from riskpipe.genai.prompting import CallLogger, load_prompt

SYSTEM = "You are a careful market-risk analyst. You never state a number that is not in the verified facts."


class RiskBriefing(BaseModel):
    headline: str
    current_regime: str
    summary: str
    key_risks: list[str] = Field(min_length=1, max_length=5)
    caveats: list[str] = Field(min_length=1, max_length=4)
    facts_used: list[str]


@dataclass
class BriefingResult:
    briefing: RiskBriefing
    status: str  # "llm" | "template" (mock provider) | "fallback_template"
    attempts: int
    guardrail: GuardrailResult
    provider: str
    model: str


def template_briefing(f: dict[str, Fact]) -> RiskBriefing:
    """Deterministic briefing built only from facts (offline mode and safety fallback)."""
    d = {k: v.display for k, v in f.items()}
    regime = d["current_regime"]
    used = ["current_regime", "current_regime_since", "var_95_current_regime", "es_95_current_regime",
            "var_95", "return_last_21d", "current_drawdown", "top_es_contributor",
            "top_es_contributor_share", "backtest_method_99", "backtest_exceptions_99",
            "backtest_expected_99", "backtest_verdict_99", "as_of_date"]
    return RiskBriefing(
        headline=f"Portfolio in {regime} regime; 95% one-day VaR at {d['var_95_current_regime']}",
        current_regime=regime,
        summary=(f"As of {d['as_of_date']}, the market has been in the {regime} regime since "
                 f"{d['current_regime_since']}. In this regime the portfolio's 95% one-day VaR is "
                 f"{d['var_95_current_regime']} (vs {d['var_95']} across all days), and the average loss on "
                 f"the worst 5% of days is {d['es_95_current_regime']}. The portfolio returned "
                 f"{d['return_last_21d']} over the last 21 trading days and is {d['current_drawdown']} "
                 f"from its peak."),
        key_risks=[
            f"Tail risk is elevated: 95% Expected Shortfall in the current regime is {d['es_95_current_regime']}.",
            f"{d['top_es_contributor']} drives {d['top_es_contributor_share']} of portfolio tail risk "
            f"despite an equal capital weight.",
            f"The portfolio is in a {d['current_drawdown']} drawdown from its peak.",
        ],
        caveats=[
            f"In out-of-sample testing at 99%, the {d['backtest_method_99']} method had "
            f"{d['backtest_exceptions_99']} exceptions vs {d['backtest_expected_99']} expected "
            f"(verdict: {d['backtest_verdict_99']}); extreme losses can exceed model estimates.",
            "Regime labels come from a walk-forward model and recognise regime changes with a lag.",
        ],
        facts_used=used,
    )


def _check(f: dict[str, Fact]):
    def check(b: RiskBriefing) -> GuardrailResult:
        text = " ".join([b.headline, b.summary, *b.key_risks, *b.caveats])
        res = check_output(text, f, fact_keys=b.facts_used)
        if b.current_regime != f["current_regime"].value:
            res.violations.append("regime_mismatch")
            res.passed = False
        return res
    return check


def generate_briefing(client: LLMClient, facts: dict[str, Fact], *, logger: CallLogger,
                      max_retries: int = 1, temperature: float = 0.2) -> BriefingResult:
    prompt = load_prompt("briefing")
    rendered = prompt.render(facts=facts_for_prompt(facts))
    fallback = template_briefing(facts)
    parsed, guard, attempts = guarded_generate(
        client, prompt, rendered, system=SYSTEM, schema=RiskBriefing, check=_check(facts),
        logger=logger, task="briefing", max_retries=max_retries, temperature=temperature,
        mock_payload=fallback.model_dump())
    if parsed is None:
        return BriefingResult(fallback, "fallback_template", attempts, guard, client.provider, client.model)
    status = "template" if client.provider == "mock" else "llm"
    return BriefingResult(parsed, status, attempts, guard, client.provider, client.model)


def to_markdown(r: BriefingResult, as_of: str) -> str:
    b = r.briefing
    lines = [f"# Risk briefing - {as_of}", "", f"**{b.headline}**", "", f"*Regime:* {b.current_regime}", "",
             b.summary, "", "## Key risks", *[f"- {x}" for x in b.key_risks], "", "## Caveats",
             *[f"- {x}" for x in b.caveats], "", "---",
             f"_Generated by {r.provider}/{r.model} - status: {r.status} - attempts: {r.attempts} - "
             f"guardrails: {r.guardrail.status}. Every number above is checked against the "
             f"verified-facts table before publication._"]
    return "\n".join(lines) + "\n"


def save_briefing(r: BriefingResult, as_of: str, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / f"briefing_{as_of}.md"
    out.write_text(to_markdown(r, as_of), encoding="utf-8")
    return out
