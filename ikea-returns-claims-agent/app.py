"""Streamlit classroom demo for the fictional returns and claims agent."""

import streamlit as st

from llm_agent import run_llm_agent, run_llm_agent_with_history
from policy_engine import ORDERS

st.set_page_config(page_title="Returns & Claims Agent Demo", page_icon="🛋️", layout="wide")
st.title("Returns & Claims AI Agent")
st.caption("Classroom simulation using fictional records and policy. No real orders or payments are connected.")

# Streamlit Cloud can briefly run a new app script with an older imported data module
# while a multi-file GitHub update is being deployed. Show a useful diagnostic in
# that state instead of crashing halfway through the page.
REQUIRED_ORDER_FIELDS = {"order_id", "item", "amount", "charges", "shipping", "customer", "demo"}
if not ORDERS or any(not REQUIRED_ORDER_FIELDS.issubset(order) for order in ORDERS.values()):
    st.error("The deployed order data is out of sync with this app. Reboot the app after the GitHub update completes.")
    st.stop()

DEMO_CASES = {
    "ORD-1001 · duplicate $29.99": ("ORD-1001", "duplicate_charge", "I was charged $29.99 twice for the LACK side table. Please refund the extra charge."),
    "ORD-1002 · late damage and >$50": ("ORD-1002", "transit_damage", "The bookcase arrived damaged 65 days ago. I want a refund."),
    "ORD-1003 · delivered but missing": ("ORD-1003", "item_not_received", "The dresser never arrived, but tracking says delivered."),
    "ORD-1004 · high-value return": ("ORD-1004", "return_unopened", "I want to return the unopened rug because it does not fit my room."),
    "ORD-1005 · duplicate $18.50": ("ORD-1005", "duplicate_charge", "I was charged twice for this bag set. Please refund the extra $18.50."),
    "ORD-1006 · recent damage": ("ORD-1006", "transit_damage", "My lamp arrived damaged five days ago. I have a photo."),
    "ORD-1007 · late low-value damage": ("ORD-1007", "transit_damage", "The stool arrived damaged 45 days ago. I want a refund."),
    "ORD-1008 · opened return too late": ("ORD-1008", "return_opened", "I want to return my opened table after 200 days."),
    "ORD-1009 · package still in transit": ("ORD-1009", "item_not_received", "I haven't received the trolley. Is it missing?"),
    "ORD-1010 · urgent safety concern": ("ORD-1010", "safety", "The lamp gave me an electric shock and produced smoke."),
    "ORD-9999 · unknown order": ("ORD-9999", "other", "Please check my refund request for an unknown order."),
}


def load_demo():
    order_id, claim_type, description = DEMO_CASES[st.session_state.demo_choice]
    st.session_state.order_id = order_id
    st.session_state.claim_type = claim_type
    st.session_state.description = description
    st.session_state.evidence = False


with st.sidebar:
    st.header("Demo scenarios")
    st.selectbox("Select a case", list(DEMO_CASES), key="demo_choice")
    st.button("Load into claim form", on_click=load_demo, use_container_width=True)
    st.caption("Start a fresh chat before demonstrating a second order. The demo refund ledger persists for this browser session.")

tab_claim, tab_chat, tab_workflow, tab_roi = st.tabs(
    ["Assess claim", "Chat with agent", "Agent workflow", "Illustrative ROI"]
)

with tab_claim:
    st.subheader("Structured claim")
    with st.form("claim_form"):
        st.text_input("Order ID", key="order_id")
        st.selectbox("Claim type", ["duplicate_charge", "transit_damage", "item_not_received",
                                   "return_unopened", "return_opened", "safety", "other"], key="claim_type")
        st.text_area("Describe what happened", key="description")
        st.checkbox("Customer says photo evidence is available (not verified by this demo)", key="evidence")
        submitted = st.form_submit_button("Assess claim", type="primary")

    if submitted:
        if not st.session_state.order_id.strip() or not st.session_state.description.strip():
            st.error("Enter an Order ID and a reason for the claim.")
        else:
            ticket = (f"Order ID: {st.session_state.order_id.strip().upper()}\n"
                      f"Claim type: {st.session_state.claim_type}\n"
                      f"Reason: {st.session_state.description}\n"
                      f"Photo evidence claimed: {st.session_state.evidence}")
            try:
                with st.spinner("Checking fictional business records..."):
                    st.session_state.result = run_llm_agent(ticket, ledger=st.session_state.setdefault("refund_ledger", {}))
            except ValueError as exc:
                st.error(str(exc))

    result = st.session_state.get("result")
    if result:
        st.write(f"Outcome: **{result['status']}**")
        st.info(result["final_message"])
        with st.expander("Internal tool-call audit trail (demo)"):
            for step in result["tool_trace"]:
                st.write(f"**{step['tool']}**" + (" · code fallback" if step.get("source") else ""))
                st.json({"arguments": step["args"], "result": step["result"]})

with tab_chat:
    st.subheader("Customer conversation")
    st.caption("Describe a claim in your own words, or try one of the two presentation cases.")
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    demo_col1, demo_col2, reset_col = st.columns([1, 1, 1])
    demo_prompt = None
    if demo_col1.button("Try ORD-1001 · duplicate charge", use_container_width=True):
        demo_prompt = "ORD-1001: " + DEMO_CASES["ORD-1001 · duplicate $29.99"][2]
    if demo_col2.button("Try ORD-1003 · missing delivery", use_container_width=True):
        demo_prompt = "ORD-1003: " + DEMO_CASES["ORD-1003 · delivered but missing"][2]
    if reset_col.button("Reset demo conversation", use_container_width=True):
        st.session_state.chat_messages = []
        st.session_state.chat_trace = []
        st.session_state.refund_ledger = {}
        st.rerun()
    st.caption("Reset clears this browser session's fictional conversation and simulated refund records.")
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    prompt = demo_prompt or st.chat_input("For example: I was charged twice for ORD-1001...")
    if prompt:
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        try:
            with st.spinner("Checking claim..."):
                outcome = run_llm_agent_with_history(st.session_state.chat_messages,
                                                     ledger=st.session_state.setdefault("refund_ledger", {}))
            st.session_state.chat_messages.append({"role": "assistant", "content": outcome["final_message"]})
            st.session_state.chat_trace = outcome["tool_trace"]
            st.session_state.chat_status = outcome["status"]
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    if st.session_state.get("chat_trace"):
        with st.expander(f"Internal audit trail · latest response: {st.session_state.get('chat_status', 'unknown')}"):
            st.caption("These are fictional lookup and policy results for the latest reply. Customers would not see this staff view.")
            for step in st.session_state.chat_trace:
                st.write(f"**{step['tool']}**" + (" · completed by code" if step.get("source") else ""))
                st.json({"arguments": step["args"], "result": step["result"]})

with tab_workflow:
    st.subheader("How the decision is made")
    st.markdown("""
1. The LLM interprets the customer's message and calls the payment, shipping and customer-risk tools.
2. `assess_claim` applies fictional policy in Python. The assessment requires all three matching checks.
3. `execute_refund` accepts only a verified extra settled charge of at most $50, exactly matching its amount.
4. Other outcomes ask for information, reject a clear late claim or generate a fictional human-review ticket.
5. A six-round limit and a code fallback route unfinished cases to review. No real payment or staff ticket is created.
""")
    st.caption("Return windows: unopened 365 days, opened 180 days, transit damage or missing-item reports 30 days. A mandatory review trigger takes precedence over a late-claim rejection.")
    st.subheader("Fictional orders")
    st.dataframe([{"Order": o["order_id"], "Item": o["item"], "Amount ($)": o["amount"],
                   "Scenario": o["demo"]} for o in ORDERS.values()], hide_index=True, use_container_width=True)

with tab_roi:
    st.subheader("Illustrative capacity model")
    c1, c2, c3, c4 = st.columns(4)
    monthly_claims = c1.number_input("Claims/month (assumption)", 100, 100000, 5000, step=100)
    assisted_pct = c2.slider("Cases benefiting from agent (%)", 0, 100, 100)
    minutes_saved = c3.number_input("Staff minutes saved per assisted case", 0, 30, 6)
    hourly_cost = c4.number_input("Staff cost/hour (HK$)", 50, 1000, 160)
    hours = monthly_claims * assisted_pct / 100 * minutes_saved / 60
    st.metric("Staff hours freed/month", f"{hours:,.0f}")
    st.metric("Gross capacity value/year (HK$)", f"{hours * hourly_cost * 12:,.0f}")
    st.caption("The 100% baseline reproduces the slide's optimistic 500-hour example. Lower the assisted share for a conservative scenario. These are assumptions, not IKEA measurements or net savings; model, integration, human-review and error costs are excluded.")

st.divider()
st.caption("Academic prototype. Fictional policies and orders. Not affiliated with IKEA.")
