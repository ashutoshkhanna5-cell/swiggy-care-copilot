from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional

app = FastAPI(title="Swiggy Care Copilot")
sessions = {}

class PredictInput(BaseModel):
    order_id: str
    customer_id: str
    order_date: str
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: Optional[bool] = False

class TriageInput(BaseModel):
    text: str = Field(min_length=1)

class AskInput(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)

@app.get("/health")
def health():
    return {"status": "ok", "model_version": "v2"}

@app.post("/predict-risk")
def predict_risk(data: PredictInput):
    try:
        from src.predict import predict_one, RISK_THRESHOLD
        prob = predict_one(data.model_dump())
        return {"risk_probability": round(prob, 4), "threshold": RISK_THRESHOLD,
                "flag": bool(prob >= RISK_THRESHOLD)}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

@app.post("/triage")
def triage(data: TriageInput):
    if not data.text.strip():
        return JSONResponse(status_code=422, content={"error": "text must not be empty"})
    from src.text import classify_ticket
    category, confidence = classify_ticket(data.text)
    return {"category": category, "confidence": round(confidence, 4)}

@app.post("/ask")
def ask(data: AskInput):
    if not data.message.strip():
        return JSONResponse(status_code=422, content={"error": "message must not be empty"})
    from src.memory import Memory
    from src.agent import run_agent
    if data.session_id not in sessions:
        sessions[data.session_id] = Memory()
    result = run_agent(data.message, sessions[data.session_id])
    return {"answer": result["answer"], "trace": result["trace"]}
