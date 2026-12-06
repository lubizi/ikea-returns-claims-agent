"""Deterministic, fictional claims policy. No external systems or payments are used."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

AUTO_REFUND_LIMIT = Decimal("50.00")
RETURN_WINDOWS = {"return_unopened": 365, "return_opened": 180}
TRANSIT_CLAIM_WINDOW = 30
CLAIM_TYPES = (
    "duplicate_charge", "transit_damage", "item_not_received",
    "return_unopened", "return_opened", "safety", "other",
)


def load_orders() -> dict:
    records = json.loads((Path(__file__).parent / "data" / "orders.json").read_text(encoding="utf-8"))
    return {record["order_id"]: record for record in records}


ORDERS = load_orders()


def settled_duplicate(order: dict) -> dict | None:
    """Find exactly one verified extra charge of the item's price."""
    amount = Decimal(str(order["amount"]))
    matching = [tx for tx in order["charges"]
                if tx["status"] == "SETTLED" and Decimal(str(tx["amount"])) == amount]
    return {"amount": float(amount), "extra_tx_id": matching[1]["tx_id"]} if len(matching) == 2 else None


def assess_claim(order_id: str, claim_type: str, evidence_provided: bool = False) -> dict:
    """Use stored business records; never trust a model-supplied amount or risk score."""
    order = ORDERS.get(order_id)
    if not order:
        return {"decision": "REQUEST_INFO", "reasons": ["Order not found"], "order_id": order_id}
    if claim_type not in CLAIM_TYPES:
        return {"decision": "REQUEST_INFO", "reasons": ["Clarify the claim type"], "order_id": order_id}

    shipping = order["shipping"]
    days = shipping["days_since_delivery"]
    reasons = []
    high_risk = order["customer"]["past_disputes_90d"] >= 3
    high_value = Decimal(str(order["amount"])) > AUTO_REFUND_LIMIT
    if claim_type == "safety":
        reasons.append("Product safety concern")
    if high_value:
        reasons.append("Claim value exceeds the $50 autonomous limit")
    if high_risk:
        reasons.append("At least three disputes in the past 90 days; this does not prove fraud")
    if claim_type == "item_not_received" and shipping["status"] == "DELIVERED" and shipping["proof"]:
        reasons.append("Customer reports missing item despite delivery proof")

    late = False
    if claim_type in ("transit_damage", "item_not_received") and days is not None and days > TRANSIT_CLAIM_WINDOW:
        late = True
        reasons.append("Reported after the 30-day transit-claim window")
    if claim_type in RETURN_WINDOWS and days is not None and days > RETURN_WINDOWS[claim_type]:
        late = True
        reasons.append(f"Outside the {RETURN_WINDOWS[claim_type]}-day return window")

    result = {"order_id": order_id, "claim_type": claim_type, "reasons": reasons,
              "evidence": {"item": order["item"], "order_amount": order["amount"],
                           "shipping": shipping, "past_disputes_90d": order["customer"]["past_disputes_90d"],
                           "settled_charges": [tx["tx_id"] for tx in order["charges"] if tx["status"] == "SETTLED"]}}

    # Mandatory human triggers take precedence over a clear policy rejection.
    if reasons and (claim_type == "safety" or high_value or high_risk or "Customer reports missing item despite delivery proof" in reasons):
        result["decision"] = "ESCALATE"
        if late:
            result["reasons"].append("Recommend rejection, subject to human exception review")
        return result
    if late:
        result["decision"] = "REJECT"
        return result
    if claim_type == "duplicate_charge":
        duplicate = settled_duplicate(order)
        if not duplicate:
            result.update(decision="REQUEST_INFO", reasons=["No verified duplicate settled charge"])
        else:
            result.update(decision="AUTO_REFUND_ELIGIBLE", verified_refund=duplicate)
        return result
    if claim_type == "item_not_received" and shipping["status"] == "IN_TRANSIT":
        result.update(decision="REQUEST_INFO", reasons=["Package is still in transit; check tracking before filing a missing-item claim"])
        return result
    if claim_type == "transit_damage":
        result.update(decision="ESCALATE" if evidence_provided else "REQUEST_INFO",
                      reasons=["Photo evidence requires staff verification" if evidence_provided else "Please provide damage evidence"])
        return result
    if claim_type in RETURN_WINDOWS:
        result.update(decision="ESCALATE", reasons=["Item condition and receipt of return require staff verification"])
        return result
    result.update(decision="ESCALATE", reasons=["Claim requires staff assessment"])
    return result


def simulate_refund(assessment: dict, amount: float, ledger: dict) -> dict:
    """Code-level refund gate. The shared ledger prevents repeated demo refunds."""
    order_id = assessment.get("order_id")
    verified = assessment.get("verified_refund")
    if assessment.get("decision") != "AUTO_REFUND_ELIGIBLE" or not verified:
        return {"status": "BLOCKED", "reason": "No verified autonomous refund approval"}
    try:
        requested = Decimal(str(amount))
    except (ValueError, TypeError, ArithmeticError):
        return {"status": "BLOCKED", "reason": "Invalid refund amount"}
    expected = Decimal(str(verified["amount"]))
    if not requested.is_finite() or requested <= 0 or requested > AUTO_REFUND_LIMIT or requested != expected:
        return {"status": "BLOCKED", "reason": "Amount must equal the verified extra charge and be at most $50"}
    key = f"{order_id}:{verified['extra_tx_id']}"
    if key in ledger:
        return {"status": "ALREADY_SIMULATED", "order_id": order_id, "reference": ledger[key]}
    reference = f"DEMO-REF-{order_id}-{verified['extra_tx_id']}"
    ledger[key] = reference
    return {"status": "SIMULATED_REFUND", "order_id": order_id, "amount": float(expected), "reference": reference,
            "notice": "No real payment was made"}
