import re
import pandas as pd

ORDER_RE = re.compile(r"^ORD\d{6}$")

def _orders():
    return pd.read_csv("data/processed/orders_clean.csv")

def get_order_details(order_id):
    """Look up one order in the cleaned order table."""
    if not ORDER_RE.match(str(order_id)):
        return {"error": f"Malformed order ID: {order_id}"}
    df = _orders()
    row = df[df["order_id"] == order_id]
    if row.empty:
        return {"error": f"Order {order_id} not found"}
    r = row.iloc[0]
    return {"order_id": r["order_id"], "city": r["city"], "payment_mode": r["payment_mode"],
            "promised_eta_min": int(r["promised_eta_min"]),
            "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]),
            "membership_level": r["membership_level"]}

def check_delay_compensation(order_id):
    """Apply policy P01 exactly for one order."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay,
            "compensation_inr": amount, "policy_id": "P01"}

def predict_refund_risk(order_id):
    """Predict refund risk for one order with the Part B champion model."""
    if not ORDER_RE.match(str(order_id)):
        return {"error": f"Malformed order ID: {order_id}"}
    df = _orders()
    row = df[df["order_id"] == order_id]
    if row.empty:
        return {"error": f"Order {order_id} not found"}
    from src.predict import predict_one, RISK_THRESHOLD
    order = row.iloc[0].drop(labels=["refund_requested"]).to_dict()
    prob = predict_one(order)
    return {"order_id": order_id, "risk_probability": round(prob, 4),
            "threshold": RISK_THRESHOLD, "flag": bool(prob >= RISK_THRESHOLD)}

def search_policy(query):
    """Search the care policy handbook, returns top 3 chunks."""
    from src.rag import retrieve
    results = retrieve(query, k=3)
    return {"query": query, "results": [
        {"id": r["id"], "text": r["text"], "score": round(r["score"], 4)} for r in results]}
