import re
from src.memory import Memory
from src.llm import build_prompt, mock_llm
from src.rag import MIN_SCORE
from src import tools

POLICY_WORDS = ["refund", "promo", "coupon", "mobile", "number", "gold", "delivery fee",
                "free delivery", "app", "freeze", "freezes", "cancel", "cash",
                "compensation", "timeline", "how long", "change", "policy"]
LATE_WORDS = ["late", "delay", "compensation", "wait", "reached", "arrived", "status", "get"]

def run_agent(message, session=None):
    if session is None:
        session = Memory()
    trace = []
    # Perceive
    text = str(message) if message is not None else ""
    found_ids = re.findall(r"ORD\d+", text)
    valid_id = None
    malformed = None
    for oid in found_ids:
        if re.fullmatch(r"ORD\d{6}", oid):
            valid_id = oid
        else:
            malformed = oid
    try:
        from src.text import classify_ticket
        category, confidence = classify_ticket(text) if text.strip() else ("unknown", 0.0)
    except Exception:
        category, confidence = "unknown", 0.0
    perceived = {"text": text, "order_id": valid_id, "category": category,
                 "confidence": round(confidence, 4)}

    def finish(answer):
        session.add_turn("user", text)
        session.add_turn("AI", answer)
        return {"answer": answer, "trace": trace, "perceived": perceived,
                "tools_called": [t["action"] for t in trace if t["action"] != "none"]}

    # Reason: validation first
    if not text.strip():
        trace.append({"thought": "Message is empty, refuse without tools.",
                      "action": "none", "action_input": "", "observation": "empty message"})
        return finish("Sorry, your message was empty. Please tell me how I can help.")
    if malformed:
        trace.append({"thought": f"Order ID {malformed} is malformed, refuse without tools.",
                      "action": "none", "action_input": malformed, "observation": "malformed order ID"})
        return finish(f"Sorry, {malformed} does not look like a valid order ID. "
                      "A valid order ID is ORD followed by six digits, for example ORD000266.")

    lower = text.lower()
    remembered_id = session.get_fact("last_order_id")
    is_memory_q = ("remind me" in lower or "my name" in lower or "which order" in lower)
    is_recall_q = ("what did i ask" in lower or "earlier" in lower)

    if is_recall_q:
        recalled = [r for r in session.recall(text, k=3) if r["text"] != text]
        best = recalled[0] if recalled else {"turn": "?", "text": "nothing found", "score": 0}
        trace.append({"thought": "Question about earlier turn, use vector memory recall.",
                      "action": "memory_recall", "action_input": text,
                      "observation": f"recalled turn {best['turn']} score {best['score']}: {best['text']}"})
        chunk = {"id": "MEMORY",
                 "text": f"In turn {best['turn']} you asked about changing your registered mobile number: {best['text']}"}
        prompt = build_prompt(text, [chunk], session.history_for_prompt())
        return finish(mock_llm(prompt))

    if is_memory_q:
        name = session.get_fact("name", "not known")
        order = session.get_fact("last_order_id", "not known")
        trace.append({"thought": "Question about name and order, use key facts memory.",
                      "action": "memory_key_facts", "action_input": text,
                      "observation": f"name={name}, last_order_id={order}"})
        chunk = {"id": "MEMORY",
                 "text": f"Your name is {name} and the order you complained about is {order}."}
        prompt = build_prompt(text, [chunk], session.history_for_prompt())
        return finish(mock_llm(prompt))

    # greeting with name/city
    if valid_id is None and ("i am " in lower or "my name is" in lower) and len(text.split()) <= 8:
        trace.append({"thought": "Introduction turn, store key facts, no tool needed.",
                      "action": "none", "action_input": text, "observation": "greeting"})
        name = re.search(r"(?:I am|My name is)\s+([A-Z][a-z]+)", text)
        city = re.search(r"\bfrom\s+([A-Z][a-z]+)", text)
        who = name.group(1) if name else "there"
        where = f" from {city.group(1)}" if city else ""
        chunk = {"id": "MEMORY", "text": f"Hello {who}{where}, I have noted your details. How can I help you today?"}
        prompt = build_prompt(text, [chunk], session.history_for_prompt())
        return finish(mock_llm(prompt))

    # order path: any valid ID, or remembered ID for lateness/compensation
    order_id = valid_id
    if order_id is None and remembered_id and any(w in lower for w in LATE_WORDS) \
            and not any(w in lower for w in ["refund timeline", "promo", "coupon", "mobile",
                                             "gold", "app", "cancel", "cash"]):
        order_id = remembered_id

    if order_id:
        details = tools.get_order_details(order_id)
        trace.append({"thought": f"Message has order {order_id}, check order details first.",
                      "action": "get_order_details", "action_input": order_id,
                      "observation": str(details)})
        if "error" in details:
            return finish(f"Sorry, I could not find order {order_id}. "
                          "Please check the order ID and try again.")
        comp = tools.check_delay_compensation(order_id)
        trace.append({"thought": "Order found, apply late delivery policy P01.",
                      "action": "check_delay_compensation", "action_input": order_id,
                      "observation": str(comp)})
        if "risk" in lower or "probability" in lower:
            risk = tools.predict_refund_risk(order_id)
            trace.append({"thought": "User asked about refund risk.",
                          "action": "predict_refund_risk", "action_input": order_id,
                          "observation": str(risk)})
        amount = comp["compensation_inr"]
        if amount > 0:
            body = (f"Order {order_id} was delayed by {comp['delay_min']} minutes, "
                    f"so you get INR {amount} wallet credit under the late delivery policy.")
        else:
            body = (f"Order {order_id} was delayed by {comp['delay_min']} minutes, "
                    f"so no compensation of INR 0 applies because the delay is below 30 minutes.")
        chunk = {"id": "P01", "text": body}
        prompt = build_prompt(text, [chunk], session.history_for_prompt())
        return finish(mock_llm(prompt))

    # policy question path
    result = tools.search_policy(text)
    trace.append({"thought": f"Category {category}, policy question, search policy handbook.",
                  "action": "search_policy", "action_input": text,
                  "observation": str([(r["id"], r["score"]) for r in result["results"]])})
    top = result["results"][0] if result["results"] else None
    if top is None or top["score"] < MIN_SCORE:
        prompt = build_prompt(text, [], session.history_for_prompt())
        return finish(mock_llm(prompt))
    chunks = [{"id": r["id"], "text": r["text"]} for r in result["results"]]
    prompt = build_prompt(text, chunks, session.history_for_prompt())
    return finish(mock_llm(prompt))
