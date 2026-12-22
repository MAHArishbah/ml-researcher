"""Brief audit: an LLM judge checks each source-specific claim in a study brief (what a paper, repo, video, note
or code file says) against the findings the brief was written from, and flags claims with no support.

Only the latest research turn's findings are kept in a conversation's state, so only its latest brief can be
audited. One judge call per brief (JUDGE_MODEL, paced like every call).

    UI: sidebar -> "Check the brief's claims"
    python -m ml_researcher.evaluate audit [--thread NAME]     # every conversation's latest brief, or one
"""
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .config import JUDGE_MODEL
from .prompts import prompt

MAX_FINDINGS = 120_000             # characters of findings sent to the judge


class Claim(BaseModel):
    claim: str = Field(description="the claim, briefly, as the brief states it")
    source: str = Field(description="the paper / repo / video / file the brief attributes it to")
    verdict: Literal["supported", "unsupported"]
    evidence: str = Field(description="shortest supporting quote from the findings, or why it is unsupported")


class Audit(BaseModel):
    claims: list[Claim]


_judge = None


def _model():
    global _judge
    if _judge is None:
        from .llm import chat_model, structured
        _judge = structured(chat_model(JUDGE_MODEL, effort="low"), Audit)
    return _judge


def findings_of(state: dict) -> str:
    """Everything the brief was written from (the same text the synthesizer saw)."""
    from .graph import _findings
    # by now state["brief"] is the brief being audited: its own outline must not count as evidence for it
    return _findings({**state, "brief": ""})


def audit_brief(brief: str, findings: str) -> dict:
    """{"claims": [...], "supported": n, "unsupported": n, "score": supported / checked (None if none)}."""
    if not findings.strip():
        raise ValueError("no findings stored for this brief (only the latest research turn's are kept)")
    out = _model().invoke([SystemMessage(prompt("AUDIT")),
                           HumanMessage(f"<findings>\n{findings[:MAX_FINDINGS]}\n</findings>\n\n"
                                        f"<brief>\n{brief}\n</brief>")])
    claims = [c.model_dump() for c in out.claims]
    ok = sum(c["verdict"] == "supported" for c in claims)
    return {"claims": claims, "supported": ok, "unsupported": len(claims) - ok,
            "score": round(ok / len(claims), 3) if claims else None}
