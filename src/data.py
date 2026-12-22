import pandas as pd

def read_orders(path="data/raw/orders.csv"):
    return pd.read_csv(path)

def read_tickets(path="data/raw/tickets.csv"):
    return pd.read_csv(path)

def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "duplicated_rows": int(df.duplicated().sum()),
        "describe": df.describe(include="number"),
    }

def clean_orders(df):
    df = df.drop_duplicates(keep="first").copy()
    df["order_date"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y")
    # median is safe here because both columns have outliers / skew
    df["restaurant_rating"] = df["restaurant_rating"].fillna(df["restaurant_rating"].median())
    df["customer_age"] = df["customer_age"].fillna(df["customer_age"].median())
    q1 = df["order_value_inr"].quantile(0.25)
    q3 = df["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    lower = q1 - 1.5 * iqr
    df["is_high_value_order"] = (df["order_value_inr"] > upper) | (df["order_value_inr"] < lower)
    return df.reset_index(drop=True)

if __name__ == "__main__":
    raw = read_orders()
    clean = clean_orders(raw)
    clean.to_csv("data/processed/orders_clean.csv", index=False)
    print("raw", raw.shape, "clean", clean.shape, "missing", int(clean.isna().sum().sum()))
