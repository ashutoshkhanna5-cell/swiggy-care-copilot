import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DROP = ["order_id", "customer_id", "order_date", "city", "membership_level",
        "distance_band", "refund_requested"]

def make_xy(df):
    df = pd.get_dummies(df, columns=["segment"], prefix="segment", dtype=int)
    X = df.drop(columns=[c for c in DROP if c in df.columns])
    X = X.select_dtypes(include=[np.number, bool]).astype(float)
    return X, df["refund_requested"].astype(int)

def metrics(y, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {"precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y, prob)), 4),
            "confusion": confusion_matrix(y, pred).tolist()}

def main():
    df = pd.read_csv("data/processed/orders_model.csv")
    X, y = make_xy(df)
    cols = list(X.columns)
    Xtr, Xte, ytr, yte, dtr, dte = train_test_split(
        X, y, df, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    out = {"feature_columns": cols,
           "split": {"train_n": len(ytr), "test_n": len(yte),
                     "train_pos": int(ytr.sum()), "train_neg": int((ytr == 0).sum()),
                     "test_pos": int(yte.sum()), "test_neg": int((yte == 0).sum())},
           "always_no_accuracy": round(float(accuracy_score(yte, np.zeros(len(yte)))), 4)}

    models = {
        "logistic": Pipeline([("scaler", StandardScaler()),
                              ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        "random_forest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=42, n_jobs=-1),
        "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                                 random_state=42, n_jobs=-1),
    }
    out["models"] = {}
    fitted = {}
    for name, model in models.items():
        cv_scores = cross_val_score(model, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=-1)
        model.fit(Xtr, ytr)
        fitted[name] = model
        train_auc = roc_auc_score(ytr, model.predict_proba(Xtr)[:, 1])
        m = metrics(yte, model.predict_proba(Xte)[:, 1])
        m.update({"cv_mean": round(float(cv_scores.mean()), 4),
                  "cv_std": round(float(cv_scores.std()), 4),
                  "train_roc_auc": round(float(train_auc), 4)})
        out["models"][name] = m
        print(name, m)

    # tuning, scoring roc_auc because target is imbalanced
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {"n_estimators": [200, 300, 400], "max_depth": [None, 8, 12],
         "min_samples_leaf": [1, 3, 5]},
        cv=cv, scoring="roc_auc", n_jobs=-1)
    rf_grid.fit(Xtr, ytr)
    xgb_search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
        {"n_estimators": [150, 250, 350, 450], "max_depth": [3, 4, 5, 6],
         "learning_rate": [0.03, 0.05, 0.08, 0.1], "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.7, 0.85, 1.0]},
        n_iter=15, cv=cv, scoring="roc_auc", random_state=42, n_jobs=-1)
    xgb_search.fit(Xtr, ytr)
    out["tuning"] = {
        "rf_combinations": int(len(rf_grid.cv_results_["params"])),
        "xgb_combinations": int(len(xgb_search.cv_results_["params"])),
        "rf_best_params": {k: str(v) for k, v in rf_grid.best_params_.items()},
        "rf_cv": round(float(rf_grid.best_score_), 4),
        "rf_test": metrics(yte, rf_grid.best_estimator_.predict_proba(Xte)[:, 1]),
        "xgb_best_params": {k: str(v) for k, v in xgb_search.best_params_.items()},
        "xgb_cv": round(float(xgb_search.best_score_), 4),
        "xgb_test": metrics(yte, xgb_search.best_estimator_.predict_proba(Xte)[:, 1]),
    }
    print(out["tuning"])
    # champion by CV score among tuned models
    if rf_grid.best_score_ >= xgb_search.best_score_:
        champion, champ_name = rf_grid.best_estimator_, "tuned random forest"
    else:
        champion, champ_name = xgb_search.best_estimator_, "tuned XGBoost"
    out["champion"] = champ_name

    # threshold cost table on test set (stated limitation in report)
    prob = champion.predict_proba(Xte)[:, 1]
    rows = []
    for thr in [0.2, 0.3, 0.4, 0.5]:
        pred = (prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        cost = int(fp * 15 + fn * 120)
        rows.append({"threshold": thr, "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
                     "precision": round(float(precision_score(yte, pred, zero_division=0)), 4),
                     "recall": round(float(recall_score(yte, pred, zero_division=0)), 4),
                     "f1": round(float(f1_score(yte, pred, zero_division=0)), 4), "cost_inr": cost})
    out["thresholds"] = rows
    best_thr = min(rows, key=lambda r: r["cost_inr"])["threshold"]
    out["risk_threshold"] = best_thr
    print(rows, "best", best_thr)

    # L1 vs L2 logistic
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    l2 = LogisticRegression(penalty="l2", C=0.1, max_iter=1000, random_state=42).fit(Xtr_s, ytr)
    l1 = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", random_state=42).fit(Xtr_s, ytr)
    out["regularization"] = {
        "l2_zero": int((np.abs(l2.coef_[0]) < 1e-10).sum()),
        "l1_zero": int((np.abs(l1.coef_[0]) < 1e-10).sum()),
        "l1_removed": [cols[i] for i in range(len(cols)) if abs(l1.coef_[0][i]) < 1e-10],
        "total_features": len(cols)}

    # feature importance from untuned RF (has oob)
    rf = fitted["random_forest"]
    imp = sorted(zip(cols, rf.feature_importances_), key=lambda x: -x[1])[:10]
    perm = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=42)
    perm_map = dict(zip(cols, perm.importances_mean))
    out["oob_score"] = round(float(rf.oob_score_), 4)
    out["importance"] = [{"feature": f, "impurity": round(float(v), 4),
                          "permutation": round(float(perm_map[f]), 4)} for f, v in imp]

    # fairness on test set at chosen threshold
    dte = dte.copy()
    dte["pred"] = (prob >= best_thr).astype(int)
    dte["y"] = yte.values
    fair = {}
    for group in ["Metro", "Tier-2"]:
        g = dte[dte["city_tier_Metro"] == (1 if group == "Metro" else 0)]
        fair[group] = {"n": len(g), "positives": int(g["y"].sum()),
                       "predicted_risky_share": round(float(g["pred"].mean()), 4),
                       "recall": round(float(recall_score(g["y"], g["pred"], zero_division=0)), 4),
                       "precision": round(float(precision_score(g["y"], g["pred"], zero_division=0)), 4)}
    out["fairness"] = fair

    # save v1 = best untuned baseline by CV, v2 = champion
    best_untuned = max(out["models"], key=lambda k: out["models"][k]["cv_mean"])
    out["v1_name"] = best_untuned
    joblib.dump({"model": fitted[best_untuned], "feature_columns": cols}, "models/model_v1.pkl")
    joblib.dump({"model": champion, "feature_columns": cols}, "models/model_v2.pkl")
    with open("data/processed/modelling_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved v1", best_untuned, "v2", champ_name)
    return out

if __name__ == "__main__":
    main()
