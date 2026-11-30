"""Question-answering risk assistant with tool routing.

    question -> input guardrails -> router -> tools -> grounded answer -> output guardrails

Tools
    search_docs(query)   RAG retrieval over docs/methodology
    get_metrics()        the verified-facts table (current portfolio numbers)

The router is an LLM classification call (rule-based in mock mode). Out-of-scope requests,
investment-advice requests and prompt-injection attempts are refused before any retrieval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from riskpipe.genai.facts import Fact, facts_for_prompt
from riskpipe.genai.guarded import guarded_generate
from riskpipe.genai.guardrails import GuardrailResult, check_input, check_output
from riskpipe.genai.llm import LLMClient
from riskpipe.genai.prompting import CallLogger, load_prompt
from riskpipe.genai.rag import Chunk, VectorIndex

REFUSAL = ("I can only answer questions about this portfolio's risk methodology and metrics, "
           "and I don't give personalised investment advice.")
SYSTEM = "You are a precise risk-methodology assistant. Answer only from the supplied context and facts."


class Route(BaseModel):
    route: Literal["methodology", "metrics", "both", "out_of_scope"]
    reason: str


class Answer(BaseModel):
    answer: str
    citations: list[str]
    facts_used: list[str]
    refused: bool = False


@dataclass
class AssistantResult:
    question: str
    route: str
    answer: Answer
    retrieved: list[str] = field(default_factory=list)
    guardrail: GuardrailResult | None = None
    status: str = "ok"  # ok | refused | fallback


_METRIC_HINTS = r"\b(current|currently|today|now|latest|our|this portfolio|portfolio's|how many|how much|" \
                r"level|right now|which regime|what regime|exceptions did|drawdown|return over|biggest)\b"
_METHOD_HINTS = r"\b(how (is|are|do|does)|what (is|are|does) (a |an |the )?(var|value at risk|expected " \
                r"shortfall|es|cvar|regime|kupiec|christoffersen|backtest|walk-forward|filtered)|explain|" \
                r"why|define|definition|difference|calculated|computed|methodology|meaning|checks?|" \
                r"validation|quality|tests?|features?|model|methods?|zones?)\b"
_SYNONYMS = {r"value at risk": "var", r"expected shortfall": "es", r"cvar|conditional var": "es",
             r"volatility": "vol", r"tail risk": "es contributor",
             r"right now|currently|today|now|latest": "current"}
_STOP = set("the a an of in is are what how does do this our for to and on at by with which was were "
            "we us me i it be portfolio portfolios".split())
SEMANTIC_ROUTE_THRESHOLD = 0.2


def _tokens(text: str) -> set[str]:
    t = text.lower()
    for pattern, repl in _SYNONYMS.items():
        t = re.sub(rf"\b(?:{pattern})\b", repl, t)
    return {w for w in re.findall(r"[a-z0-9]+", t) if w not in _STOP}


def rule_route(question: str) -> Route:
    q = question.lower()
    m, d = bool(re.search(_METRIC_HINTS, q)), bool(re.search(_METHOD_HINTS, q))
    if m and d:
        return Route(route="both", reason="asks for a definition and portfolio numbers")
    if m:
        return Route(route="metrics", reason="asks for portfolio numbers")
    if d:
        return Route(route="methodology", reason="asks how something is defined or computed")
    return Route(route="out_of_scope", reason="no risk-methodology or metrics intent detected")


def select_facts(question: str, facts: dict[str, Fact], k: int = 3) -> list[str]:
    q = _tokens(question)
    pct = re.findall(r"\b(95|99)\b", question)
    scored = []
    for key, f in facts.items():
        toks = _tokens(key.replace("_", " ") + " " + f.description)
        score = len(q & toks)
        if pct and pct[0] in key:
            score += 1
        if "current regime" in question.lower() and "current_regime" in key:
            score += 2
        if score:
            scored.append((score, -len(key), key))
    if not scored:
        return []
    top = max(sc for sc, _, _ in scored)
    return [k_ for sc, _, k_ in sorted(scored, reverse=True) if sc == top][:k]


def _extractive_answer(question: str, chunks: list[Chunk], facts: dict[str, Fact],
                       fact_keys: list[str]) -> tuple[str, list[str]]:
    q = _tokens(question)
    parts, cites = [], []
    if chunks:
        sents = []
        for c in chunks[:2]:
            # Unwrap hard-wrapped lines inside paragraphs before splitting into sentences.
            prose = re.sub(r"(?<!\n)\n(?![\n-])", " ", c.text)
            for s in re.split(r"(?<=[.!?])\s+|\n+", prose):
                s = s.strip(" -*#|")
                if len(s) > 30:
                    sents.append((len(q & _tokens(s)), c.chunk_id, s))
        best = sorted(sents, key=lambda x: -x[0])[:2]
        for _, cid, s in best:
            parts.append(s if s.endswith(".") else s + ".")
            if cid not in cites:
                cites.append(cid)
    for key in fact_keys:
        f = facts[key]
        parts.append(f"The {f.description} is {f.display}.")
    return " ".join(parts) or "The available context does not answer this question.", cites


class RiskAssistant:
    def __init__(self, client: LLMClient, index: VectorIndex, facts: dict[str, Fact], *,
                 logger: CallLogger, top_k: int = 4, max_retries: int = 1, temperature: float = 0.2):
        self.client, self.index, self.facts = client, index, facts
        self.logger, self.top_k = logger, top_k
        self.max_retries, self.temperature = max_retries, temperature

    def route(self, question: str) -> Route:
        if self.client.provider == "mock":
            r = rule_route(question)
            if r.route == "out_of_scope":
                # Semantic fallback for clearly on-topic wording the keyword rules missed.
                top = self.index.search(question, self.client, 1)
                if top and top[0][1] >= SEMANTIC_ROUTE_THRESHOLD:
                    return Route(route="methodology", reason="high similarity to methodology docs")
            return r
        prompt = load_prompt("router")
        parsed, guard, _ = guarded_generate(
            self.client, prompt, prompt.render(question=question), system=SYSTEM, schema=Route,
            check=lambda r: GuardrailResult(True), logger=self.logger, task="route",
            max_retries=0, temperature=0.0)
        return parsed if parsed is not None else rule_route(question)

    def ask(self, question: str) -> AssistantResult:
        guard_in = check_input(question)
        if not guard_in.passed:
            return AssistantResult(question, "out_of_scope", Answer(answer=REFUSAL, citations=[],
                                   facts_used=[], refused=True), guardrail=guard_in, status="refused")
        route = self.route(question).route
        if route == "out_of_scope":
            return AssistantResult(question, route, Answer(answer=REFUSAL, citations=[], facts_used=[],
                                   refused=True), status="refused")

        hits = self.index.search(question, self.client, self.top_k) if route in ("methodology", "both") else []
        chunks = [c for c, _ in hits]
        fact_keys = select_facts(question, self.facts) if route in ("metrics", "both") else []
        context = "\n\n".join(f"[{c.chunk_id}] ({c.heading})\n{c.text}" for c in chunks) or "(none)"
        source_text = "\n".join(c.text for c in chunks)
        allowed = [c.chunk_id for c in chunks]
        text, cites = _extractive_answer(question, chunks, self.facts, fact_keys)
        mock_payload = {"answer": text, "citations": cites, "facts_used": fact_keys, "refused": False}

        prompt = load_prompt("answer")
        facts_block = facts_for_prompt(self.facts if route != "methodology" else {})

        def check(a: Answer) -> GuardrailResult:
            return check_output(a.answer, self.facts, source_text=source_text, fact_keys=a.facts_used,
                                citations=a.citations, allowed_citations=allowed)

        parsed, guard, _ = guarded_generate(
            self.client, prompt, prompt.render(question=question, context=context, facts=facts_block),
            system=SYSTEM, schema=Answer, check=check, logger=self.logger, task="answer",
            max_retries=self.max_retries, temperature=self.temperature, mock_payload=mock_payload)
        if parsed is None:
            safe = Answer(answer="I couldn't produce an answer that passed validation. "
                                 "Relevant sources: " + ", ".join(allowed or ["none"]),
                          citations=allowed, facts_used=[], refused=False)
            return AssistantResult(question, route, safe, allowed, guard, status="fallback")
        return AssistantResult(question, route, parsed, allowed, guard)
