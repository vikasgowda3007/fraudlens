"""Constrained LLM analyst rationale.

The detector decides; the LLM only narrates a whitelisted EvidencePacket (refs [12], [13], [20]).
Pipeline: build packet -> privacy scan -> LLM client -> output guard -> template fallback.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Protocol

from fraudlens.features.anonymize import contains_raw_identifier
from fraudlens.xai.shap_explainer import Contribution

SYSTEM_PROMPT = (
    "You are a fraud-analyst assistant. Using ONLY the JSON evidence provided, write exactly 2 short sentences. "
    "Sentence 1: state the risk band (use the exact word given: low, medium or high) and the risk score. Sentence 2: name the top drivers in plain words and "
    "whether each raises or lowers risk. Do not speculate, do not invent facts, names, people or numbers, and do "
    "not mention merchants, night-time or emptied accounts unless the evidence says so. Do not recommend any "
    "action on the account; a human analyst decides."
)

FEATURE_PHRASES = {
    "orig_drained": "the origin account was emptied",
    "amount_to_balance": "the amount is a large share of the account balance",
    "orig_balance_error": "the origin balance does not reconcile with the amount",
    "dest_balance_error": "the destination balance does not reconcile with the amount",
    "is_night": "the transaction happened at night",
    "hour_of_day": "the time of day",
    "dest_was_empty": "the destination account was previously empty",
    "dest_is_merchant": "the destination is a merchant",
    "log_amount": "the transaction amount", "amount": "the transaction amount",
    "newbalanceDest": "the destination's balance after the transaction",
    "oldbalanceDest": "the destination's balance before the transaction",
    "newbalanceOrig": "the origin's balance after the transaction",
    "oldbalanceOrg": "the origin's balance before the transaction",
    "type_TRANSFER": "it is a transfer", "type_CASH_OUT": "it is a cash-out", "type_PAYMENT": "it is a payment",
    "type_CASH_IN": "it is a cash-in", "type_DEBIT": "it is a debit",
}
# Neutral names for drivers that LOWER risk (the phrases above describe the risky state).
FEATURE_NEUTRAL = {
    "orig_drained": "the origin balance left after the transaction",
    "amount_to_balance": "the amount relative to the account balance",
    "orig_balance_error": "the origin balance reconciliation",
    "dest_balance_error": "the destination balance reconciliation",
    "is_night": "the time of day", "hour_of_day": "the time of day",
    "dest_was_empty": "the destination's prior balance", "dest_is_merchant": "the merchant destination",
    "log_amount": "the transaction amount", "amount": "the transaction amount",
    "newbalanceDest": "the destination's balance after the transaction",
    "oldbalanceDest": "the destination's balance before the transaction",
    "newbalanceOrig": "the origin's balance after the transaction",
    "oldbalanceOrg": "the origin's balance before the transaction",
    "type_TRANSFER": "the transaction type", "type_CASH_OUT": "the transaction type", "type_PAYMENT": "the transaction type",
    "type_CASH_IN": "the transaction type", "type_DEBIT": "the transaction type",
}


def driver_phrase(d: dict) -> str:
    table = FEATURE_PHRASES if d["direction"] == "raises risk" else FEATURE_NEUTRAL
    return table.get(d["feature"], d["feature"].replace("_", " "))


def _dedupe(xs: list[str]) -> list[str]:
    return list(dict.fromkeys(xs))


ALLOWED_KEYS = {"risk_score", "risk_band", "transaction", "top_drivers"}


@dataclass
class EvidencePacket:
    risk_score: float
    risk_band: str
    transaction: dict       # output of deidentified_summary()
    top_drivers: list[dict]  # [{feature, direction}] -- no raw values beyond coarse flags

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def risk_band(score: float) -> str:
    return "high" if score >= 0.8 else "medium" if score >= 0.5 else "low"


def build_packet(score: float, summary: dict, contribs: list[Contribution]) -> EvidencePacket:
    drivers = [{"feature": c.feature, "direction": c.direction} for c in contribs]
    pkt = EvidencePacket(round(float(score), 3), risk_band(score), summary, drivers)
    assert set(asdict(pkt)) == ALLOWED_KEYS
    return pkt


class PrivacyError(RuntimeError):
    pass


def privacy_scan(text: str) -> None:
    if contains_raw_identifier(text) or re.search(r"[\w.]+@[\w.]+\.\w+", text) or re.search(r"\b\d{9,}\b", text):
        raise PrivacyError("identifier-like content found in outbound prompt")


class LLMClient(Protocol):
    def generate(self, system: str, user: str) -> str: ...


FLAGGED_CLOSING = " Analyst review is required before any action."
NOT_FLAGGED_CLOSING = " No alert was raised because the score is below the review threshold; an analyst can still review it."


class TemplateClient:
    """Deterministic offline fallback; also the default so the system works with no model."""

    def generate(self, system: str, user: str) -> str:
        ev = json.loads(user)
        tx = ev["transaction"]
        up = _dedupe([driver_phrase(d) for d in ev["top_drivers"] if d["direction"] == "raises risk"])[:3]
        down = _dedupe([driver_phrase(d) for d in ev["top_drivers"] if d["direction"] == "lowers risk"])[:2]
        head = (f"This {tx['type'].replace('_', ' ').lower()} (amount {tx['amount_bucket']}) was rated "
                f"{ev['risk_band']} risk ({ev['risk_score']}).")
        if ev["risk_band"] == "low":  # lead with what kept the score low (report case C)
            body = (f" Signals that kept it low: {'; '.join(down)}." if down else "") + \
                   (f" Weaker signals that raised it: {'; '.join(up)}." if up else "")
        else:
            body = f" Main factors: {'; '.join(up) if up else 'the model' + chr(39) + 's combined signals'}." + \
                   (f" Offsetting: {'; '.join(down)}." if down else "")
        return head + body + FLAGGED_CLOSING


class HFLocalClient:
    """Local Hugging Face text-generation model (raw data never leaves the machine)."""

    def __init__(self, model: str = "Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens: int = 120):
        from transformers import pipeline  # lazy: heavy optional dependency
        self.pipe = pipeline("text-generation", model=model)
        self.max_new_tokens = max_new_tokens

    def generate(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = self.pipe(msgs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return out[0]["generated_text"][-1]["content"]


_ACTION = (r"(block(s|ed|ing)?|freez(e|es|ing)|froze(n)?|clos(e|es|ed|ing)|suspend(s|ed|ing)?|"
           r"terminat(e|es|ed|ing)|lock(s|ed|ing)?|disabl(e|es|ed|ing)|deactivat(e|es|ed|ing)|shut(s|ting)? down)")
# Account-action advice in either word order ("close the account" / "the account should be closed").
BANNED = re.compile(rf"\b{_ACTION}\b.*\baccounts?\b|\baccounts?\b.*\b{_ACTION}\b", re.I)


def contradicts_evidence(text: str, packet: EvidencePacket) -> bool:
    """Cheap meaning check: reject claims about flags that the evidence packet marks false."""
    tx, t = packet.transaction, text.lower()
    night = tx.get("hour_of_day") in (22, 23, 0, 1, 2, 3, 4, 5)
    checks = [
        (r"\bmerchant", tx.get("destination_is_merchant")),
        (r"\b(night|overnight|late hours?|after hours)\b", night),
        (r"\b(drain(ed|s|ing)?|emptied|empties|wiped)\b", tx.get("origin_account_drained")),
    ]
    if any(re.search(pat, t) and not ok for pat, ok in checks):
        return True
    # risk level words must agree with the packet's band ("moderate" counts as medium)
    said = {{"moderate": "medium"}.get(w, w) for w in re.findall(r"\b(low|moderate|medium|high)\b(?=[\w\s-]{0,25}\brisk)", t)}
    return bool(said - {packet.risk_band})


def guard_output(text: str, packet: EvidencePacket) -> bool:
    """Reject empty/overlong text, identifiers, action advice, contradicted flags, or numbers absent from evidence."""
    if not text.strip() or len(text) > 800 or BANNED.search(text) or contains_raw_identifier(text):
        return False
    if contradicts_evidence(text, packet):
        return False
    allowed = packet.to_json() + " 2 3"
    return all(n in allowed for n in re.findall(r"\d+(?:\.\d+)?", text))


@dataclass
class Rationale:
    text: str
    source: str  # "llm" or "template_fallback"


def evidence_digest(packet: EvidencePacket) -> str:
    """Plain-language restatement of the packet (no new data) so small models keep directions straight."""
    up = _dedupe([driver_phrase(d) for d in packet.top_drivers if d["direction"] == "raises risk"])
    down = _dedupe([driver_phrase(d) for d in packet.top_drivers if d["direction"] == "lowers risk"])
    return (f"Risk band: {packet.risk_band}. Risk score: {packet.risk_score}. "
            f"Raises risk: {'; '.join(up) or 'none'}. Lowers risk: {'; '.join(down) or 'none'}.")


def _template_closing(text: str, flagged: bool | None) -> str:
    """The packet carries the band, not the threshold decision, so the caller supplies `flagged`."""
    return text.removesuffix(FLAGGED_CLOSING) + NOT_FLAGGED_CLOSING if flagged is False else text


def generate_rationale(packet: EvidencePacket, client: LLMClient | None = None,
                       flagged: bool | None = None) -> Rationale:
    user = packet.to_json()
    privacy_scan(SYSTEM_PROMPT + user)
    client = client or TemplateClient()
    prompt = user if isinstance(client, TemplateClient) else f"{user}\n\nEvidence in words: {evidence_digest(packet)}"
    privacy_scan(prompt)
    try:
        text = client.generate(SYSTEM_PROMPT, prompt).strip()
    except Exception:
        text = ""
    if guard_output(text, packet):
        if isinstance(client, TemplateClient):
            return Rationale(_template_closing(text, flagged), "template")
        return Rationale(text, "llm")
    return Rationale(_template_closing(TemplateClient().generate(SYSTEM_PROMPT, user), flagged), "template_fallback")
