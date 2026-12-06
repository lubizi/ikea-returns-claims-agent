# Returns & Claims AI Agent (classroom prototype)

An LLM-controlled, tool-using Streamlit demonstration for a retail claims workflow. All records, policies, refunds and escalation tickets are fictional. This project is not affiliated with IKEA.

## Mechanism

1. The model interprets the customer request and chooses business tools.
2. Three checks retrieve the matching order's settled payments, delivery record and customer dispute count.
3. `assess_claim` applies policy in deterministic Python. The code refuses to assess a claim until all three matching checks complete.
4. For a verified duplicate charge only, `execute_refund` simulates a refund. It requires the exact verified extra charge, a positive amount at most $50 and a prior approval. A session ledger prevents a second simulated refund of the same transaction.
5. Other cases ask for more information, receive a clear policy rejection or are sent to `escalate_to_human_specialist`. The tool creates a fictional evidence brief and ticket ID. If the model stops early or reaches six rounds, code completes identifiable cases using verified records and applies policy. If the first model pass cannot classify a free-form reason, a focused model classification retries once; unclear cases request clarification. A timeout cannot trigger an automatic refund.
6. The final customer message comes from the confirmed tool and policy outcome, so the LLM cannot claim a real refund that the tools did not perform. The demo trace contains verifiable tool inputs and results, not hidden model reasoning.

Customer-facing replies use normal service language and explain the verified facts, the policy outcome and the next step. They do not expose classroom or implementation terminology. A recorded refund request is never described as a completed payment; a case needing specialist review is never described as approved. The no-payment and no-live-queue limitations remain documented here and enforced in code.

The six-round budget is a demonstration choice, not an industry standard. One reasoning round may contain several tool calls. The model interprets customer wording and selects a claim type; keyword matching supplies a fallback, rather than blocking unfamiliar phrasing before the model sees it. Explicit form choices and safety reports remain enforced.

A statement that a customer has a separate claim is an intake request, not a claim reason. The agent asks what happened before assessing it. A new claim starts a fresh case context even when it concerns the same order, so details from an earlier claim do not influence its classification.

## Fictional policy

- Unopened returns: 365 days after delivery; opened returns: 180 days.
- Transit damage and missing-item reports: 30 days after delivery.
- Verified duplicate settled charges: eligible for a simulated automatic refund of the extra charge if it is at most $50 and no mandatory human trigger applies.
- Human review: order value above $50, at least three disputes within 90 days, conflicting delivery proof, product safety, or evidence requiring physical inspection. Prior disputes are a review signal, not proof of fraud.
- Mandatory human review takes precedence over a clear rejection. For example, a $89 damage claim made 65 days after delivery receives a recommendation to reject, but staff decide whether to grant an exception.
- Photos, customer identity and item condition cannot be independently verified here. Return and damage cases therefore do not execute an automatic refund merely because a customer reports having evidence.

These are simulated rules, not official IKEA policies.

## Demo cases

| Order | What to say | Expected result |
|---|---|---|
| ORD-1001 | I was charged $29.99 twice. Refund the extra charge. | Simulated refund of $29.99 |
| ORD-1002 | My bookcase arrived damaged 65 days ago. | Human review; recommend rejecting an out-of-window claim |
| ORD-1003 | Tracking says delivered, but my dresser never arrived. | Human review for delivery conflict, high value and dispute history |
| ORD-1004 | I want to return my unopened rug. | Human review above $50 |
| ORD-1005 | I was charged twice for the bag set. | Second simulated refund scenario, $18.50 |
| ORD-1006 | My lamp arrived damaged five days ago. I have a photo. | Human verifies photo and damage |
| ORD-1007 | The stool arrived damaged 45 days ago. | Reject, beyond the 30-day damage window |
| ORD-1008 | I want to return my opened table after 200 days. | Reject, beyond the 180-day opened-return window |
| ORD-1009 | I have not received the trolley. Is it missing? | Request more information; parcel still in transit |
| ORD-1010 | The lamp gave me an electric shock and produced smoke. | Urgent human review |
| ORD-9999 | I want a refund for this order. | Request a valid Order ID |

The sidebar loads a case into the structured form. The chat offers one-click ORD-1001 and ORD-1003 demonstrations and accepts plain-English prompts. Reset the demo conversation between orders; this also clears its fictional refund ledger so a presentation can be repeated. The internal trace can be expanded separately from the customer message.

## Run and test

Install dependencies from `requirements.txt` and set `HKUST_OPENAI_API_KEY` and `HKUST_OPENAI_BASE_URL` in the environment or Streamlit Community Cloud secrets. Do not commit keys to Git.

```bash
python -m pip install -r requirements.txt
streamlit run app.py
python -m pytest -q
```

In Streamlit Community Cloud, set the main file to `ikea-returns-claims-agent/app.py` if deploying this repository's root. The app uses GPT-4o-mini through the configured HKUST endpoint.

## Files and limits

- `app.py`: demo interface and adjustable ROI assumptions.
- `llm_agent.py`: tool schemas, model loop, per-run checks and fail-safe result handling.
- `policy_engine.py`: policy decisions and simulated refund guardrails.
- `data/orders.json`: one source of fictional payment, shipping and customer records.
- `tests/test_agent.py`: policy boundaries, repeated refunds, mocked tool calls and loop fallback.

The ROI model displays gross staff capacity value, not measured IKEA savings or net ROI. The prototype has no real identity check, real payment transfer, photo verification, persistent audit database or live staff queue. Its fictional refund ledger persists for the current Streamlit browser session only.
