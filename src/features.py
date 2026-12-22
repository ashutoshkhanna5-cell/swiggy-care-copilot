import pandas as pd

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_EDGES = [0, 2, 4, 6, 9, 15]
DISTANCE_LABELS = ["0-2 km", "2-4 km", "4-6 km", "6-9 km", "9-15 km"]

def build_features(df):
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.dayofweek
    df["is_weekend"] = (df["order_dayofweek"] >= 5).astype(int)
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["delay_ratio"] = df["delay_min"] / df["promised_eta_min"]
    df["value_per_item"] = df["order_value_inr"] / df["items_count"]
    df["distance_band"] = pd.cut(df["delivery_distance_km"], bins=DISTANCE_EDGES,
                                 labels=DISTANCE_LABELS, include_lowest=True)
    df["distance_band"] = df["distance_band"].astype(str)
    df["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_MAP)
    df = pd.get_dummies(df, columns=["city_tier", "cuisine_category", "payment_mode", "weather"],
                        drop_first=False, dtype=int)
    return df

if __name__ == "__main__":
    clean = pd.read_csv("data/processed/orders_clean.csv", parse_dates=["order_date"])
    feats = build_features(clean)
    feats.to_csv("data/processed/orders_features.csv", index=False)
    print(feats.shape)
    print([c for c in feats.columns if c not in clean.columns])
