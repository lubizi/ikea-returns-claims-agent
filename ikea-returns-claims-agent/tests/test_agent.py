from langchain_core.messages import AIMessage

from llm_agent import _case_text, _claimed_type, _response, _run
from policy_engine import ORDERS, assess_claim, simulate_refund


def test_duplicate_verified_exact_refund_and_replay():
    assessment = assess_claim("ORD-1001", "duplicate_charge")
    assert assessment["decision"] == "AUTO_REFUND_ELIGIBLE"
    ledger = {}
    assert simulate_refund(assessment, 29.99, ledger)["status"] == "SIMULATED_REFUND"
    assert simulate_refund(assessment, 29.99, ledger)["status"] == "ALREADY_SIMULATED"
    assert len(ledger) == 1


def test_refund_gate_blocks_wrong_amount_and_unverified_case():
    assessment = assess_claim("ORD-1001", "duplicate_charge")
    for amount in (0, -1, 30, 50.01, float("nan")):
        assert simulate_refund(assessment, amount, {})["status"] == "BLOCKED"
    assert simulate_refund(assess_claim("ORD-1007", "transit_damage"), 24.99, {})["status"] == "BLOCKED"


def test_ambiguous_duplicate_without_two_settled_charges():
    assert assess_claim("ORD-1005", "duplicate_charge")["decision"] == "AUTO_REFUND_ELIGIBLE"
    assert assess_claim("ORD-1006", "duplicate_charge")["decision"] == "REQUEST_INFO"


def test_mandatory_review_precedes_late_rejection():
    result = assess_claim("ORD-1002", "transit_damage")
    assert result["decision"] == "ESCALATE"
    assert any("Recommend rejection" in reason for reason in result["reasons"])
    assert assess_claim("ORD-1007", "transit_damage")["decision"] == "REJECT"
    assert assess_claim("ORD-1008", "return_opened")["decision"] == "REJECT"


def test_delivery_dispute_safety_and_self_reported_evidence():
    assert assess_claim("ORD-1003", "item_not_received")["decision"] == "ESCALATE"
    assert assess_claim("ORD-1010", "safety")["decision"] == "ESCALATE"
    assert assess_claim("ORD-1006", "transit_damage")["decision"] == "REQUEST_INFO"
    assert assess_claim("ORD-1006", "transit_damage", True)["decision"] == "ESCALATE"
    assert assess_claim("ORD-1009", "item_not_received")["decision"] == "REQUEST_INFO"
    assert assess_claim("ORD-9999", "other")["decision"] == "REQUEST_INFO"


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages):
        return next(self.responses)


def tool(name, args, index):
    return {"name": name, "args": args, "id": f"call-{index}"}


def test_agent_calls_tools_before_simulated_refund():
    responses = [
        AIMessage(content="", tool_calls=[tool("check_payment_gateway", {"order_id": "ORD-1001"}, 1),
                                          tool("check_shipping_status", {"order_id": "ORD-1001"}, 2)]),
        AIMessage(content="", tool_calls=[tool("get_customer_risk_profile", {"customer_id": "CUST-88"}, 3)]),
        AIMessage(content="", tool_calls=[tool("assess_claim", {"order_id": "ORD-1001", "claim_type": "duplicate_charge"}, 4)]),
        AIMessage(content="", tool_calls=[tool("execute_refund", {"order_id": "ORD-1001", "amount": 29.99}, 5)]),
        AIMessage(content="A real refund has been processed."),
    ]
    result = _run([{"role": "user", "content": "I was charged twice for ORD-1001. Refund the extra."}],
                  6, {}, ScriptedModel(responses))
    assert result["status"] == "SIMULATED_REFUND"
    assert "refund request has been recorded" in result["final_message"]
    assert "simulated" not in result["final_message"].lower()
    assert [step["tool"] for step in result["tool_trace"]] == [
        "check_payment_gateway", "check_shipping_status", "get_customer_risk_profile", "assess_claim", "execute_refund"]


def test_wrong_order_checks_and_early_refund_fail_closed():
    responses = [
        AIMessage(content="", tool_calls=[tool("check_payment_gateway", {"order_id": "ORD-1005"}, 1),
                                          tool("execute_refund", {"order_id": "ORD-1001", "amount": 29.99}, 2)]),
        AIMessage(content="Refunded."),
    ]
    result = _run([{"role": "user", "content": "ORD-1001 was charged twice."}],
                  6, {}, ScriptedModel(responses))
    assert result["status"] == "SIMULATED_REFUND"
    assert result["tool_trace"][0]["result"]["error"]
    assert result["tool_trace"][1]["result"]["status"] == "BLOCKED"
    assert result["tool_trace"][-1]["source"] == "code_fallback"
    assert [step["tool"] for step in result["tool_trace"][-5:]] == [
        "check_payment_gateway", "check_shipping_status", "get_customer_risk_profile", "assess_claim", "execute_refund"]


def test_max_rounds_escalate_in_code():
    model = ScriptedModel([AIMessage(content="", tool_calls=[tool("check_payment_gateway", {"order_id": "ORD-1001"}, i)])
                           for i in range(1, 7)])
    result = _run([{"role": "user", "content": "I was charged twice for ORD-1001."}], 6, {}, model)
    assert result["status"] == "ESCALATED"
    assert result["tool_trace"][-1]["source"] == "code_fallback"


def test_all_scenarios_have_complete_consistent_records():
    assert len(ORDERS) == 10
    for key, order in ORDERS.items():
        assert key == order["order_id"]
        assert order["charges"] and order["customer_id"] and order["shipping"]["status"]


def test_chat_phrasing_and_safety_override():
    assert _claimed_type([{"role": "user", "content": "ORD-1003 never arrived."}]) == "item_not_received"
    assert _claimed_type([{"role": "user", "content": "ORD-1010 was charged twice and began to smoke."}]) == "safety"
    assert _claimed_type([{"role": "user", "content": "I was charged $29.99 twice for the side table."}]) == "duplicate_charge"


def test_chat_intake_and_multiturn_reason_need_no_model():
    first = _run([{"role": "user", "content": "Request for refund"}], 6, {})
    assert first["status"] == "REQUEST_INFO" and "Order ID" in first["final_message"]
    second = _run([{"role": "user", "content": "Request for refund"},
                   {"role": "assistant", "content": first["final_message"]},
                   {"role": "user", "content": "ORD-1001"}], 6, {})
    assert "What happened" in second["final_message"]
    conversation = [{"role": "user", "content": "I was charged twice"},
                    {"role": "assistant", "content": "Please share your Order ID."},
                    {"role": "user", "content": "ORD-1001"}]
    result = _run(conversation, 6, {}, ScriptedModel([AIMessage(content="Here's your refund.")]))
    assert result["status"] == "SIMULATED_REFUND"
    assert len(result["tool_trace"]) == 5


def test_chat_missing_delivery_escalates_and_does_not_inherit_previous_reason():
    history = [{"role": "user", "content": "ORD-1001 was charged twice."},
               {"role": "assistant", "content": "A simulated refund was recorded."},
               {"role": "user", "content": "ORD-1003 never arrived; tracking says delivered."}]
    result = _run(history, 6, {}, ScriptedModel([AIMessage(content="I'll refund this now.")]))
    assert result["status"] == "ESCALATED"
    assert result["tool_trace"][-1]["tool"] == "escalate_to_human_specialist"
    assert result["tool_trace"][-2]["result"]["claim_type"] == "item_not_received"


def test_missing_delivery_reason_after_order_id_advances_to_review():
    for reason in ("did not receive delivery", "missing delivery", "did not deliver the item to me"):
        history = [{"role": "user", "content": "ORD-1003"},
                   {"role": "assistant", "content": "What happened with this order?"},
                   {"role": "user", "content": reason}]
        result = _run(history, 6, {}, ScriptedModel([AIMessage(content="I'll check.")]))
        assert result["status"] == "ESCALATED"
        assert result["tool_trace"][-2]["result"]["claim_type"] == "item_not_received"
        assert "Based on the information gathered" in result["final_message"]
        assert "Signed at lobby" in result["final_message"]
        assert "3 prior disputes" in result["final_message"]
        assert "automated check could not complete" not in result["final_message"]


def test_semantic_retry_classifies_unfamiliar_missing_item_phrasing():
    history = [{"role": "user", "content": "ORD-1003: The dresser seems to have vanished after the delivery scan."}]
    assert _claimed_type(history) is None
    model = ScriptedModel([
        AIMessage(content="I will check."),
        AIMessage(content="", tool_calls=[tool("classify_claim_reason", {
            "claim_type": "item_not_received", "reason_is_clear": True}, 1)]),
    ])
    result = _run(history, 6, {}, model)
    assert result["status"] == "ESCALATED"
    assert result["tool_trace"][0]["source"] == "llm_retry"
    assert result["tool_trace"][-2]["result"]["claim_type"] == "item_not_received"


def test_unclear_reason_requests_details_without_invented_escalation():
    history = [{"role": "user", "content": "ORD-1003: This isn't right."}]
    model = ScriptedModel([AIMessage(content="Can you clarify?"), AIMessage(content="No clear reason.")])
    result = _run(history, 6, {}, model)
    assert result["status"] == "REQUEST_INFO"
    assert "describe what happened" in result["final_message"]
    assert not result["tool_trace"]


def test_model_interprets_paraphrase_not_in_keyword_list():
    history = [{"role": "user", "content": "ORD-1003: Tracking says delivered, but I cannot locate the dresser."}]
    assert _claimed_type(history) is None
    responses = [
        AIMessage(content="", tool_calls=[tool("check_payment_gateway", {"order_id": "ORD-1003"}, 1),
                                          tool("check_shipping_status", {"order_id": "ORD-1003"}, 2)]),
        AIMessage(content="", tool_calls=[tool("get_customer_risk_profile", {"customer_id": "CUST-19"}, 3)]),
        AIMessage(content="", tool_calls=[tool("assess_claim", {"order_id": "ORD-1003", "claim_type": "item_not_received"}, 4)]),
        AIMessage(content="", tool_calls=[tool("escalate_to_human_specialist", {"order_id": "ORD-1003"}, 5)]),
    ]
    result = _run(history, 6, {}, ScriptedModel(responses))
    assert result["status"] == "ESCALATED"
    assert result["tool_trace"][3]["result"]["claim_type"] == "item_not_received"
    assert "delivery proof" in result["final_message"]


def test_model_can_correct_a_misleading_return_keyword():
    history = [{"role": "user", "content": "ORD-1003: I need to return? Actually, I cannot locate the dresser although tracking says delivered."}]
    assert _claimed_type(history) == "return_unopened"
    model = ScriptedModel([AIMessage(content="", tool_calls=[
        tool("assess_claim", {"order_id": "ORD-1003", "claim_type": "item_not_received"}, 1)]),
        AIMessage(content="I will check this.")])
    result = _run(history, 6, {}, model)
    assert result["status"] == "ESCALATED"
    assert result["tool_trace"][-2]["result"]["claim_type"] == "item_not_received"


def test_1003_stalled_model_still_finishes_review_with_verified_evidence():
    model = ScriptedModel([AIMessage(content="", tool_calls=[tool("check_payment_gateway", {"order_id": "ORD-1003"}, i)])
                           for i in range(1, 7)])
    result = _run([{"role": "user", "content": "ORD-1003 never arrived"}], 6, {}, model)
    assert result["status"] == "ESCALATED"
    assert result["tool_trace"][-2]["result"]["claim_type"] == "item_not_received"
    assert "delivery proof" in result["final_message"]


def test_bare_order_still_asks_for_reason():
    result = _run([{"role": "user", "content": "Please help me with order ORD-1003"}], 6, {})
    assert result["status"] == "REQUEST_INFO"
    assert "What happened" in result["final_message"]


def test_separate_claim_for_same_order_asks_for_reason_first():
    history = [{"role": "user", "content": "ORD-1001 was charged twice."},
               {"role": "assistant", "content": "Your refund request has been recorded."},
               {"role": "user", "content": "i have a separate claim for ORD-1001"}]
    result = _run(history, 6, {}, ScriptedModel([]))
    assert result["status"] == "REQUEST_INFO"
    assert "What happened" in result["final_message"]
    assert result["tool_trace"] == []
    assert _claimed_type(history) is None
    assert _case_text(history) == "i have a separate claim for ORD-1001"


def test_same_order_new_claim_does_not_inherit_previous_refund_reason():
    history = [{"role": "user", "content": "ORD-1001 was charged twice."},
               {"role": "assistant", "content": "Your refund request has been recorded."},
               {"role": "user", "content": "i have a separate claim for ORD-1001"},
               {"role": "assistant", "content": "What happened with this order?"},
               {"role": "user", "content": "The table arrived damaged."}]
    result = _run(history, 6, {}, ScriptedModel([AIMessage(content="I'll check.")]))
    assert result["status"] == "REQUEST_INFO"
    assert "photo of the damage" in result["final_message"]
    assert result["tool_trace"][-1]["result"]["claim_type"] == "transit_damage"
    assert not any(step["tool"] == "execute_refund" for step in result["tool_trace"])


def test_refund_next_steps_use_existing_reference_without_new_action():
    history = [{"role": "user", "content": "ORD-1001: I was charged $29.99 twice."},
               {"role": "assistant", "content": "Your refund request has been recorded."},
               {"role": "user", "content": "What do I need to do next?"}]
    result = _run(history, 6, {"ORD-1001:TX-902": "REQ-ORD-1001-TX-902"})
    assert result["status"] == "REQUEST_RECORDED"
    assert "don't need to submit another request" in result["final_message"]
    assert "REQ-ORD-1001-TX-902" in result["final_message"]
    assert result["tool_trace"] == []


def test_customer_responses_cover_policy_outcomes_without_internal_demo_language():
    cases = [
        ("ORD-1001", "duplicate_charge", {"status": "SIMULATED_REFUND", "amount": 29.99,
                                           "reference": "REQ-ORD-1001-TX-902"}),
        ("ORD-1003", "item_not_received", {"status": "ESCALATED_TO_HUMAN", "ticket_id": "ESC-ORD-1003"}),
        ("ORD-1002", "transit_damage", {"status": "ESCALATED_TO_HUMAN", "ticket_id": "ESC-ORD-1002"}),
        ("ORD-1004", "return_unopened", {"status": "ESCALATED_TO_HUMAN", "ticket_id": "ESC-ORD-1004"}),
        ("ORD-1010", "safety", {"status": "ESCALATED_TO_HUMAN", "ticket_id": "ESC-ORD-1010"}),
        ("ORD-1005", "duplicate_charge", {"status": "SIMULATED_REFUND", "amount": 18.50,
                                           "reference": "REQ-ORD-1005-TX-921"}),
        ("ORD-1007", "transit_damage", None),
        ("ORD-1008", "return_opened", None),
        ("ORD-1006", "transit_damage", None),
        ("ORD-1009", "item_not_received", None),
        ("ORD-1006", "duplicate_charge", None),
    ]
    for order_id, claim_type, action in cases:
        status, message = _response(assess_claim(order_id, claim_type), action, order_id)
        assert status and message
        assert not any(word in message.lower() for word in ("demo", "prototype", "simulat", "autonomous limit"))
    assert "refund has not been paid yet" in _response(
        assess_claim("ORD-1001", "duplicate_charge"), cases[0][2], "ORD-1001")[1]
    assert "30-day reporting period" in _response(assess_claim("ORD-1007", "transit_damage"), None, "ORD-1007")[1]
    for assessment, action in [
        (assess_claim("ORD-1001", "duplicate_charge"),
         {"status": "ALREADY_SIMULATED", "reference": "REQ-ORD-1001-TX-902"}),
        (None, {"status": "ESCALATED_TO_HUMAN", "ticket_id": "ESC-ORD-1003"}),
    ]:
        message = _response(assessment, action, "ORD-1003")[1]
        assert not any(word in message.lower() for word in ("demo", "prototype", "simulat"))
