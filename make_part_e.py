import pandas as pd
from src.memory import Memory
from src.agent import run_agent

TURNS = ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.",
 "Will I get any compensation for it?", "Also what is the refund timeline for UPI?",
 "Can I use two promo codes next time?", "How do I change my registered mobile number?",
 "Do Gold members get free delivery?", "The app freezes on the cart page.",
 "What is the cancellation fee after the restaurant accepts?",
 "Is Cash on Delivery allowed for a 2500 rupee order?",
 "Remind me which order I complained about and what is my name?",
 "What did I ask earlier about changing my number?"]

session = Memory()
lines = []
for i, msg in enumerate(TURNS, 1):
    before_recall = session.recall(msg, k=2) if i == 12 else []
    result = run_agent(msg, session)
    recalled = [r for r in before_recall if r["text"] != msg]
    lines.append(f"### Turn {i}\n- User: {msg}\n- Answer: {result['answer']}\n"
                 f"- Tools called: {result['tools_called']}\n"
                 f"- Buffer size in tokens (approx words): {session.buffer_tokens()}\n"
                 f"- Older turns dropped from buffer view: {session.dropped_turns()}\n"
                 f"- Recalled turns: {recalled if recalled else 'none'}\n"
                 f"- Trace: {result['trace']}\n")

SCEN = ["ORD000266 was delivered so late, what do I get?",
 "Order ORD000047 arrived late", "ORD000009 reached after a long wait",
 "ORD000001 was a bit late", "ORD000002 was fine, just checking the status",
 "ORD999999 never reached me", "Where is ORD00026?",
 "How long does a card refund take?"]
EXPECTED = ["delay 104, INR 100, P01", "delay 58, INR 50, P01", "delay 30, INR 50, P01",
 "delay 29, INR 0", "delay 8, INR 0", "only get_order_details, polite refusal",
 "malformed, no tool", "search_policy, P02 cited"]
rows = []
for msg, exp in zip(SCEN, EXPECTED):
    r = run_agent(msg, Memory())
    comp = ""
    for t in r["trace"]:
        if t["action"] == "check_delay_compensation":
            comp = t["observation"]
    rows.append({"message": msg, "tools_called": ", ".join(r["tools_called"]) or "none",
                 "compensation": comp, "answer": r["answer"], "expected": exp})
scen = pd.DataFrame(rows)

# validation cases
val = []
for msg in ["Where is ORD00026?", "   ", "ORD999999 never reached me"]:
    r = run_agent(msg, Memory())
    val.append({"message": repr(msg), "tools_called": ", ".join(r["tools_called"]) or "none",
                "answer": r["answer"]})

report = f"""# Agent Report (Part E)

## Tools
Four tools in src/tools.py, each with a docstring and returning a dictionary: get_order_details, check_delay_compensation, predict_refund_risk, search_policy. Malformed or missing order IDs return an error key instead of raising.

## Rule table
| Situation | Tools called |
|---|---|
| Empty message | none, polite refusal |
| Malformed order ID | none, polite refusal |
| Valid order ID in message (any category) | get_order_details, then check_delay_compensation if found |
| Valid order ID not found | get_order_details only, then polite refusal |
| No order ID but remembered order and lateness/compensation question | get_order_details, check_delay_compensation with remembered ID |
| Policy question, no order path | search_policy |
| Refund risk / probability question with order ID | also predict_refund_risk |
| Name / which order question | key facts memory, no tool |
| What did I ask earlier question | vector memory recall, no tool |
| Introduction with name/city | none, key facts stored |

run_agent does Perceive, Reason, Act, Observe in order. Every trace entry has thought, action, action_input and observation. The prompt includes key facts through the memory chunk where needed, the buffer view from history_for_prompt, and recalled turns for recall questions. MAX_CONTEXT_TOKENS is 150 approximated as whitespace words.

## Validation behaviour

{pd.DataFrame(val).to_markdown(index=False)}

## Scripted 12-turn session

""" + "\n".join(lines) + f"""
Memory notes: turn 3 was answered from the remembered order ID in key facts. Turn 11 was answered from key facts (name and last order ID) after older turns were dropped from the buffer view. Turn 12 was answered using vector-memory recall of turn 6, with the recalled turn number and similarity score shown in that turn above.

## Scenario evaluation

{scen.to_markdown(index=False)}

## Single agent or several
I built a single agent because all four tools serve one care conversation and share the same memory.
One agent keeps the order ID, name and history in one place, so follow-up questions work without passing state between agents.
The rule table is small and easy to test, which matters more here than scale.
I would split it if different teams owned different parts, or if one part needed separate permissions or a much larger model.
Then I would use a triage agent, an order agent, a policy agent and a memory agent.
Triage would hand category and order ID to the order or policy agent, and each would hand its tool results back for the final answer.
"""
open("docs/agent_report.md", "w").write(report)
print(scen[["tools_called", "answer"]].to_string())
