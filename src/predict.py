import joblib
import pandas as pd
from src.data import clean_orders
from src.features import build_features

RISK_THRESHOLD = 0.2  # updated after Part B threshold table

_cache = {}
def load_model(version="v2"):
    if version not in _cache:
        _cache[version] = joblib.load(f"models/model_{version}.pkl")
    return _cache[version]

def _prepare(df):
    # df is cleaned orders (may or may not have refund_requested)
    if "is_high_value_order" not in df.columns:
        df = clean_orders(df)
    feats = build_features(df)
    if "seg" not in _cache:
        _cache["seg"] = pd.read_csv("data/processed/customer_segments.csv")
    seg = _cache["seg"]
    feats = feats.merge(seg, on="customer_id", how="left")
    feats["segment"] = feats["segment"].fillna(-1).astype(int)
    feats = pd.get_dummies(feats, columns=["segment"], prefix="segment", dtype=int)
    return feats

def _proba(df):
    bundle = load_model("v2")
    feats = _prepare(df)
    cols = bundle["feature_columns"]
    for c in cols:
        if c not in feats.columns:
            feats[c] = 0
    return bundle["model"].predict_proba(feats[cols])[:, 1]

def predict_one(order_dict):
    df = pd.DataFrame([order_dict])
    return float(_proba(df)[0])

def predict_batch(input_csv, output_csv):
    df = pd.read_csv(input_csv)
    probs = _proba(df)
    out = df.copy()
    out["risk_probability"] = probs
    out["flag"] = probs >= RISK_THRESHOLD
    out.to_csv(output_csv, index=False)
    return out
