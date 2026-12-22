# API Log (Part F)

Start command: `uvicorn app:app --host 127.0.0.1 --port 8000`

GET /health response: `{"status": "ok", "model_version": "v2"}`

## POST /predict-risk

Request:
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
Response (200, 1986.8 ms):
```json
{
  "risk_probability": 0.188,
  "threshold": 0.2,
  "flag": false
}
```

Request:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```
Response (200, 65.1 ms):
```json
{
  "risk_probability": 0.797,
  "threshold": 0.2,
  "flag": true
}
```

Request:
```json
{
  "order_id": "ORD1"
}
```
Response (422, 2.7 ms):
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_date"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "cuisine_category"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "delivery_distance_km"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "promised_eta_min"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "actual_delivery_min"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "restaurant_rating"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_age"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_tenure_days"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "orders_last_90d"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "avg_order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD1"
      }
    }
  ]
}
```

## POST /triage

Request:
```json
{
  "text": "my order is very late"
}
```
Response (200, 32.7 ms):
```json
{
  "category": "late_delivery",
  "confidence": 0.4412
}
```

Request:
```json
{
  "text": "where is my refund"
}
```
Response (200, 3.8 ms):
```json
{
  "category": "refund_status",
  "confidence": 0.7914
}
```

Request:
```json
{
  "text": ""
}
```
Response (422, 2.0 ms):
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## POST /ask

Request:
```json
{
  "message": "How long does a card refund take?",
  "session_id": "s1"
}
```
Response (200, 16507.6 ms):
```json
{
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]",
  "trace": [
    {
      "thought": "Category refund_status, policy question, search policy handbook.",
      "action": "search_policy",
      "action_input": "How long does a card refund take?",
      "observation": "[('P02', 0.7222), ('P01', 0.379), ('P05', 0.3724)]"
    }
  ]
}
```

Request:
```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "s1"
}
```
Response (200, 1000.3 ms):
```json
{
  "answer": "Order ORD000266 was delayed by 104 minutes, so you get INR 100 wallet credit under the late delivery policy. [P01]",
  "trace": [
    {
      "thought": "Message has order ORD000266, check order details first.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": "{'order_id': 'ORD000266', 'city': 'Bengaluru', 'payment_mode': 'UPI', 'promised_eta_min': 30, 'actual_delivery_min': 134, 'delay_min': 104, 'order_value_inr': 406, 'membership_level': 'Gold'}"
    },
    {
      "thought": "Order found, apply late delivery policy P01.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": "{'order_id': 'ORD000266', 'delay_min': 104, 'compensation_inr': 100, 'policy_id': 'P01'}"
    }
  ]
}
```

Request:
```json
{
  "message": "",
  "session_id": "s1"
}
```
Response (422, 21.4 ms):
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## Batch versus real-time

| Mode | Total time | Per order |
|---|---|---|
| 100 predict_one calls | 9.465 s | 94.65 ms |
| 1 predict_batch over 4000 orders | 0.199 s | 0.05 ms |

Agreement check: max difference between predict_one and predict_batch on 20 orders is 5.55e-17.

Use real-time predict_one for a live chat message, where one order needs an answer now. Use predict_batch for a nightly list of orders to check proactively, where thousands of orders are scored together. Batch is faster per order because the model and data are loaded once. Real-time is slower per order but gives an immediate result for the agent.
