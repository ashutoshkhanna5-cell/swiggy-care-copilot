import pandas as pd, numpy as np, platform, sys
from src.data import read_orders, audit_orders, clean_orders
from src.features import build_features, DISTANCE_EDGES, DISTANCE_LABELS

raw = read_orders(); a = audit_orders(raw)
clean = clean_orders(raw); clean.to_csv("data/processed/orders_clean.csv", index=False)
feats = build_features(clean); feats.to_csv("data/processed/orders_features.csv", index=False)

def md_table(df):
    return df.to_markdown(index=False)

missing = pd.DataFrame({"column": raw.columns, "dtype": [str(raw[c].dtype) for c in raw.columns],
                        "missing": [int(raw[c].isna().sum()) for c in raw.columns]})
desc = a["describe"].round(2).reset_index().rename(columns={"index": "statistic"})
audit = f"""# Data Audit (Part A)

## Raw orders
- Shape: {raw.shape[0]} rows x {raw.shape[1]} columns
- Fully duplicated rows: {a['duplicated_rows']}
- Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}

## Columns, types and missing values

{md_table(missing)}

## Numeric summary (describe)

{md_table(desc)}

## Cleaning choices
- Exact duplicate rows were removed keeping the first occurrence, leaving {len(clean)} rows.
- `order_date` was converted to datetime with the explicit format %d-%m-%Y.
- Missing `restaurant_rating` ({int(raw['restaurant_rating'].isna().sum())} in raw) was filled with the median. Median suits a rating because it is not pulled by extreme values and keeps a typical rating.
- Missing `customer_age` ({int(raw['customer_age'].isna().sum())} in raw) was filled with the median. Median suits age because age is skewed by a few older customers and the median is a typical customer age.
- `is_high_value_order` flags order_value_inr outliers by the IQR rule instead of deleting them. Deleting them would be wrong here because high-value orders are real orders a care team still has to handle, and removing them would bias the refund model. Flagged rows: {int(clean['is_high_value_order'].sum())}.
- Cleaned data: {len(clean)} rows, {int(clean.isna().sum().sum())} missing values, {clean['order_id'].nunique()} unique order_id values.

## Feature choices
- Distance band edges: {DISTANCE_EDGES} with labels {DISTANCE_LABELS}. Every row lands in a band: {int(feats['distance_band'].isna().sum())} missing bands.
- `membership_level_code` uses Basic=0, Silver=1, Gold=2. An alphabetical integer encoding would be wrong because alphabetically Basic, Gold, Silver would put Gold below Silver. That would tell the model Silver is higher than Gold, which is the opposite of the real order.
- Scaling is not done in `build_features`. It is done inside modelling on the training part only, so test rows never influence the scaler mean or standard deviation. This keeps the test set honest. Known simplification: the cleaning medians and the segmentation statistics in Parts A and B are computed on all rows by design, as the brief allows.
- Feature table shape: {feats.shape[0]} rows x {feats.shape[1]} columns.
"""
open("docs/data_audit.md", "w").write(audit)

# EDA on cleaned data
cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
rows, out_rows = [], []
for c in cols:
    s = clean[c]
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    rows.append({"column": c, "min": round(s.min(),2), "Q1": round(q1,2), "median": round(med,2),
                 "Q3": round(q3,2), "max": round(s.max(),2), "skew": round(float(s.skew()),3)})
    out_rows.append({"column": c, "lower_fence": round(lo,2), "upper_fence": round(hi,2),
                     "outliers": int(((s < lo) | (s > hi)).sum())})
five = pd.DataFrame(rows); outs = pd.DataFrame(out_rows)
most = five.loc[five["skew"].abs().idxmax(), "column"]
corr = clean.corr(numeric_only=True)["refund_requested"].drop("refund_requested")
corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
corr_df = pd.DataFrame({"column": corr.index, "correlation_with_refund": corr.round(4).values})
def rates(col):
    g = clean.groupby(col)["refund_requested"].agg(["count", "mean"]).reset_index()
    g["refund_rate_percent"] = (g["mean"] * 100).round(2)
    return g.drop(columns=["mean"])
eda = f"""# EDA Findings (Part A)

## (a) Five-number summary

{md_table(five)}

Most skewed column: {most}. It is most skewed because its maximum is far above its Q3 and median, so a small number of very large values pull the distribution to the right.

## (b) Outliers by 1.5 x IQR rule

{md_table(outs)}

## (c) Correlation with refund_requested (sorted by absolute value)

{md_table(corr_df)}

## (d) Refund rate by group

### By city_tier

{md_table(rates('city_tier'))}

### By payment_mode

{md_table(rates('payment_mode'))}

### By weather

{md_table(rates('weather'))}

Overall refund rate: {clean['refund_requested'].mean()*100:.3f} percent ({int(clean['refund_requested'].sum())} of {len(clean)} orders).
"""
open("docs/eda_findings.md", "w").write(eda)
print(clean.shape, feats.shape)
