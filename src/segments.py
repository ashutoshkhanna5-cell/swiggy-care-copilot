import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

def customer_table(df):
    # one row per customer, these values are same for all orders of a customer
    return df.drop_duplicates("customer_id")[["customer_id"] + SEG_COLS].reset_index(drop=True)

def evaluate_k(cust):
    X = StandardScaler().fit_transform(cust[SEG_COLS])
    rows = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"k": k, "inertia": round(float(km.inertia_), 2),
                     "silhouette": round(float(silhouette_score(X, km.labels_)), 4)})
    return rows

def fit_segments(feats, k=3):
    cust = customer_table(feats)
    scaler = StandardScaler()
    X = scaler.fit_transform(cust[SEG_COLS])
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    cust["segment"] = km.labels_
    joined = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    joblib.dump({"scaler": scaler, "kmeans": km, "cols": SEG_COLS}, "models/segmenter.pkl")
    cust[["customer_id", "segment"]].to_csv("data/processed/customer_segments.csv", index=False)
    joined.to_csv("data/processed/orders_model.csv", index=False)
    return cust, joined

if __name__ == "__main__":
    feats = pd.read_csv("data/processed/orders_features.csv")
    cust = customer_table(feats)
    print("customers", len(cust))
    for r in evaluate_k(cust):
        print(r)
    cust, joined = fit_segments(feats, k=3)
    print(joined.shape)
    print(cust["segment"].value_counts().to_dict())
