import json, subprocess, sys, time
import pandas as pd
import requests
from src.predict import predict_one, predict_batch

# start server
proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
base = "http://127.0.0.1:8000"
try:
    for _ in range(60):
        try:
            if requests.get(base + "/health", timeout=2).status_code == 200:
                break
        except Exception:
            time.sleep(1)
    clean = pd.read_csv("data/processed/orders_clean.csv")
    order = clean.iloc[0].drop(labels=["refund_requested"]).to_dict()
    # json-safe types
    order = {k: (v.item() if hasattr(v, "item") else v) for k, v in order.items()}
    order["is_high_value_order"] = bool(order["is_high_value_order"])
    cases = {
        "/predict-risk": [order, {**order, "order_id": "ORD000266"}, {"order_id": "ORD1"}],
        "/triage": [{"text": "my order is very late"}, {"text": "where is my refund"},
                    {"text": ""}],
        "/ask": [{"message": "How long does a card refund take?", "session_id": "s1"},
                 {"message": "ORD000266 was delivered so late, what do I get?", "session_id": "s1"},
                 {"message": "", "session_id": "s1"}],
    }
    # fix second predict case to a real different order
    o2 = clean[clean.order_id == "ORD000266"].iloc[0].drop(labels=["refund_requested"]).to_dict()
    cases["/predict-risk"][1] = {k: (v.item() if hasattr(v, "item") else v) for k, v in o2.items()}
    cases["/predict-risk"][1]["is_high_value_order"] = bool(cases["/predict-risk"][1]["is_high_value_order"])

    sections = []
    health = requests.get(base + "/health").json()
    for endpoint, payloads in cases.items():
        sections.append(f"## POST {endpoint}\n")
        for payload in payloads:
            t0 = time.time()
            r = requests.post(base + endpoint, json=payload)
            ms = (time.time() - t0) * 1000
            sections.append(f"Request:\n```json\n{json.dumps(payload, indent=2, default=str)}\n```\n"
                            f"Response ({r.status_code}, {ms:.1f} ms):\n```json\n{json.dumps(r.json(), indent=2, default=str)}\n```\n")
finally:
    proc.terminate()

# batch vs real-time timing
orders = pd.read_csv("data/processed/orders_clean.csv")
sample = orders.head(100).drop(columns=["refund_requested"]).to_dict("records")
t0 = time.time()
for o in sample:
    predict_one(o)
one_total = time.time() - t0
t0 = time.time()
out = predict_batch("data/processed/orders_clean.csv", "data/processed/orders_risk_batch.csv")
batch_total = time.time() - t0
# agreement check on 20 orders
diffs = [abs(predict_one(o) - float(out.iloc[i]["risk_probability"]))
         for i, o in enumerate(orders.head(20).drop(columns=["refund_requested"]).to_dict("records"))]
max_diff = max(diffs)

log = f"""# API Log (Part F)

Start command: `uvicorn app:app --host 127.0.0.1 --port 8000`

GET /health response: `{json.dumps(health)}`

""" + "\n".join(sections) + f"""
## Batch versus real-time

| Mode | Total time | Per order |
|---|---|---|
| 100 predict_one calls | {one_total:.3f} s | {one_total/100*1000:.2f} ms |
| 1 predict_batch over 4000 orders | {batch_total:.3f} s | {batch_total/4000*1000:.2f} ms |

Agreement check: max difference between predict_one and predict_batch on 20 orders is {max_diff:.2e}.

Use real-time predict_one for a live chat message, where one order needs an answer now. Use predict_batch for a nightly list of orders to check proactively, where thousands of orders are scored together. Batch is faster per order because the model and data are loaded once. Real-time is slower per order but gives an immediate result for the agent.
"""
open("docs/api_log.md", "w").write(log)
print(one_total, batch_total, max_diff)
