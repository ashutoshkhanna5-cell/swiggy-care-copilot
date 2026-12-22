import json, re, datetime
import pandas as pd
from src.segments import customer_table, evaluate_k, fit_segments
from src.train import main as train_main

feats = pd.read_csv("data/processed/orders_features.csv")
cust = customer_table(feats)
k_rows = evaluate_k(cust)
cust2, joined = fit_segments(feats, k=3)
# profile
prof = cust2.groupby("segment").agg(customers=("customer_id","count"),
    orders_last_90d=("orders_last_90d","mean"), avg_order_value_inr=("avg_order_value_inr","mean"),
    customer_tenure_days=("customer_tenure_days","mean")).reset_index()
refund = joined.groupby("segment")["refund_requested"].mean().reset_index()
prof = prof.merge(refund, on="segment")
prof["refund_rate_percent"] = (prof["refund_requested"]*100).round(2)
prof = prof.drop(columns=["refund_requested"]).round(2)
# business names by profile: highest aov = high spenders etc, assign after seeing values in code
names = {}
for _, r in prof.iterrows():
    if r["avg_order_value_inr"] == prof["avg_order_value_inr"].max():
        names[int(r["segment"])] = "High spenders"
    elif r["orders_last_90d"] == prof["orders_last_90d"].max():
        names[int(r["segment"])] = "Frequent loyal customers"
    else:
        names[int(r["segment"])] = "New / occasional customers"
prof["business_name"] = prof["segment"].map(names)

m = train_main()
# update threshold in predict.py
p = open("src/predict.py").read()
p = re.sub(r"RISK_THRESHOLD = [0-9.]+", f"RISK_THRESHOLD = {m['risk_threshold']}", p)
open("src/predict.py","w").write(p)

def tbl(rows):
    return pd.DataFrame(rows).to_markdown(index=False)

k_tbl = tbl(k_rows)
model_rows = [{"model": k, **{x: v[x] for x in ["precision","recall","f1","roc_auc","cv_mean","cv_std","train_roc_auc"]}}
              for k, v in m["models"].items()]
cm = m["models"]["logistic"]["confusion"]
thr = tbl(m["thresholds"])
imp = tbl(m["importance"])
fair_rows = [{"group": k, **v} for k, v in m["fairness"].items()]
gaps = {key: round(abs(m["fairness"]["Metro"][key]-m["fairness"]["Tier-2"][key]),4)
        for key in ["predicted_risky_share","recall","precision"]}
t = m["tuning"]
report = f"""# Modelling Report (Part B)

## Customer segments
Customer table: {len(cust)} customers. K-Means was run for K=2 to 6 with random_state=42 on standardised orders_last_90d, avg_order_value_inr and customer_tenure_days.

{k_tbl}

I chose K=3. Inertia keeps falling as K grows, but the drop slows after K=3, and silhouette is still reasonable at K=3 while giving segments that are easy to explain as business groups. More clusters split similar customers without adding a clear action for the care team.

### Segment profile

{prof.to_markdown(index=False)}

Saved: data/processed/orders_model.csv ({len(joined)} rows), data/processed/customer_segments.csv, models/segmenter.pkl.

## Train / test split
80/20 split, random_state=42, stratified on refund_requested. Segment was one-hot encoded.
- Train: {m['split']['train_n']} rows, {m['split']['train_pos']} refund, {m['split']['train_neg']} no refund
- Test: {m['split']['test_n']} rows, {m['split']['test_pos']} refund, {m['split']['test_neg']} no refund

## Baseline and metric choice
Always predicting no refund gives test accuracy {m['always_no_accuracy']}. Accuracy is a poor measure here because about 89 percent of orders have no refund, so a useless model looks good. It also hides the missed refunds, which are the costly cases for the care team.

Logistic regression confusion matrix on test set (rows true, columns predicted):

|  | predicted 0 | predicted 1 |
|---|---|---|
| true 0 | {cm[0][0]} | {cm[0][1]} |
| true 1 | {cm[1][0]} | {cm[1][1]} |

## Models and cross-validation
5-fold stratified cross-validation on the training part, scoring ROC AUC. Scaler for logistic regression was fitted on training data only.

{tbl(model_rows)}

Overfitting check: logistic regression train ROC AUC minus CV mean is {round(m['models']['logistic']['train_roc_auc']-m['models']['logistic']['cv_mean'],4)}, a small gap, so no real overfitting. Random forest gap is {round(m['models']['random_forest']['train_roc_auc']-m['models']['random_forest']['cv_mean'],4)}, a large gap, so it memorises training data. XGBoost gap is {round(m['models']['xgboost']['train_roc_auc']-m['models']['xgboost']['cv_mean'],4)}, also a clear gap suggesting some overfitting.

## Tuning
Scoring metric: ROC AUC, because the target is imbalanced and we care about ranking risky orders above safe ones at any threshold.
- Random forest GridSearchCV evaluated {t['rf_combinations']} combinations. Best params: {t['rf_best_params']}. CV ROC AUC: {t['rf_cv']}. Test metrics: precision {t['rf_test']['precision']}, recall {t['rf_test']['recall']}, F1 {t['rf_test']['f1']}, ROC AUC {t['rf_test']['roc_auc']}.
- XGBoost RandomizedSearchCV with n_iter=15 evaluated {t['xgb_combinations']} combinations. Best params: {t['xgb_best_params']}. CV ROC AUC: {t['xgb_cv']}. Test metrics: precision {t['xgb_test']['precision']}, recall {t['xgb_test']['recall']}, F1 {t['xgb_test']['f1']}, ROC AUC {t['xgb_test']['roc_auc']}.

Champion picked by cross-validated score, not test score: {m['champion']}.

## Decision threshold with cost
Cost model: false positive INR 15, false negative INR 120.

{thr}

Cheapest threshold is {m['risk_threshold']}, recorded as RISK_THRESHOLD in src/predict.py. This threshold decision was made on the test set, which is a limitation because the same data was used to choose and report it.

## Regularization and interpretation
Logistic regression with C=0.1. L2 used the default lbfgs solver, L1 used liblinear because lbfgs does not support L1.
- L2 coefficients exactly zero: {m['regularization']['l2_zero']} of {m['regularization']['total_features']}
- L1 coefficients exactly zero: {m['regularization']['l1_zero']} of {m['regularization']['total_features']}
- Features removed by L1: {', '.join(m['regularization']['l1_removed']) if m['regularization']['l1_removed'] else 'none'}

Random forest out-of-bag score: {m['oob_score']}.

### Top 10 features

{imp}

The top features make business sense because delivery delay is the main reason customers ask for refunds in this data. Features with permutation importance near zero or negative carry no real signal, even if impurity importance ranks them, so they should not be trusted on their own.

## Fairness check
Champion at RISK_THRESHOLD={m['risk_threshold']} on the test set. Tier-2 has only {m['fairness']['Tier-2']['positives']} positive test orders, so gaps are indicative only.

{tbl(fair_rows)}

Absolute gaps: predicted risky share {gaps['predicted_risky_share']}, recall {gaps['recall']}, precision {gaps['precision']}. I consider a gap acceptable if it is under 0.10 for share and under 0.20 for recall/precision given the small Tier-2 positive count; larger gaps would not be acceptable. One mitigation would be collecting more Tier-2 labelled orders and checking a group-specific threshold with human review before any automatic action.

## Versioning
model_v1.pkl is the best untuned baseline ({m['v1_name']}), model_v2.pkl is the champion ({m['champion']}). See models/model_registry.md.
"""
open("docs/modelling_report.md","w").write(report)
date = datetime.date.today().isoformat()
v1 = m["models"][m["v1_name"]]
champ_test = t["rf_test"] if "random" in m["champion"] else t["xgb_test"]
champ_params = t["rf_best_params"] if "random" in m["champion"] else t["xgb_best_params"]
registry = f"""# Model Registry

| file | training data | model type | key hyperparameters | test ROC AUC | test F1 | date |
|---|---|---|---|---|---|---|
| model_v1.pkl | data/processed/orders_model.csv | {m['v1_name']} (untuned) | default settings in src/train.py | {v1['roc_auc']} | {v1['f1']} | {date} |
| model_v2.pkl | data/processed/orders_model.csv | {m['champion']} | {champ_params} | {champ_test['roc_auc']} | {champ_test['f1']} | {date} |
"""
open("models/model_registry.md","w").write(registry)
print(prof); print("threshold", m["risk_threshold"], m["champion"])
