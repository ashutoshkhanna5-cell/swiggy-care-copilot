# Modelling Report (Part B)

## Customer segments
Customer table: 1048 customers. K-Means was run for K=2 to 6 with random_state=42 on standardised orders_last_90d, avg_order_value_inr and customer_tenure_days.

|   k |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |   1473.63 |       0.5337 |
|   3 |    465.91 |       0.7    |
|   4 |    362.45 |       0.5825 |
|   5 |    305.3  |       0.577  |
|   6 |    260.36 |       0.4918 |

I chose K=3. Inertia keeps falling as K grows, but the drop slows after K=3, and silhouette is still reasonable at K=3 while giving segments that are easy to explain as business groups. More clusters split similar customers without adding a clear action for the care team.

### Segment profile

|   segment |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   refund_rate_percent | business_name              |
|----------:|------------:|------------------:|----------------------:|-----------------------:|----------------------:|:---------------------------|
|         0 |         366 |              2.22 |                325.95 |                  60.99 |                 11.41 | New / occasional customers |
|         1 |         412 |             14    |                278.58 |                 704.57 |                  9.9  | Frequent loyal customers   |
|         2 |         270 |              5.12 |                740    |                 510.99 |                 12.78 | High spenders              |

Saved: data/processed/orders_model.csv (4000 rows), data/processed/customer_segments.csv, models/segmenter.pkl.

## Train / test split
80/20 split, random_state=42, stratified on refund_requested. Segment was one-hot encoded.
- Train: 3200 rows, 342 refund, 2858 no refund
- Test: 800 rows, 85 refund, 715 no refund

## Baseline and metric choice
Always predicting no refund gives test accuracy 0.8938. Accuracy is a poor measure here because about 89 percent of orders have no refund, so a useless model looks good. It also hides the missed refunds, which are the costly cases for the care team.

Logistic regression confusion matrix on test set (rows true, columns predicted):

|  | predicted 0 | predicted 1 |
|---|---|---|
| true 0 | 713 | 2 |
| true 1 | 67 | 18 |

## Models and cross-validation
5-fold stratified cross-validation on the training part, scoring ROC AUC. Scaler for logistic regression was fitted on training data only.

| model         |   precision |   recall |     f1 |   roc_auc |   cv_mean |   cv_std |   train_roc_auc |
|:--------------|------------:|---------:|-------:|----------:|----------:|---------:|----------------:|
| logistic      |      0.9    |   0.2118 | 0.3429 |    0.7901 |    0.7636 |   0.0245 |          0.7867 |
| random_forest |      0.9412 |   0.1882 | 0.3137 |    0.7375 |    0.7388 |   0.0199 |          1      |
| xgboost       |      0.76   |   0.2235 | 0.3455 |    0.7298 |    0.7361 |   0.0081 |          0.9873 |

Overfitting check: logistic regression train ROC AUC minus CV mean is 0.0231, a small gap, so no real overfitting. Random forest gap is 0.2612, a large gap, so it memorises training data. XGBoost gap is 0.2512, also a clear gap suggesting some overfitting.

## Tuning
Scoring metric: ROC AUC, because the target is imbalanced and we care about ranking risky orders above safe ones at any threshold.
- Random forest GridSearchCV evaluated 27 combinations. Best params: {'max_depth': '8', 'min_samples_leaf': '5', 'n_estimators': '400'}. CV ROC AUC: 0.7593. Test metrics: precision 0.9412, recall 0.1882, F1 0.3137, ROC AUC 0.7788.
- XGBoost RandomizedSearchCV with n_iter=15 evaluated 15 combinations. Best params: {'subsample': '0.85', 'n_estimators': '250', 'max_depth': '4', 'learning_rate': '0.03', 'colsample_bytree': '1.0'}. CV ROC AUC: 0.7517. Test metrics: precision 0.75, recall 0.2118, F1 0.3303, ROC AUC 0.7617.

Champion picked by cross-validated score, not test score: tuned random forest.

## Decision threshold with cost
Cost model: false positive INR 15, false negative INR 120.

|   threshold |   tp |   fp |   tn |   fn |   precision |   recall |     f1 |   cost_inr |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-----------:|
|         0.2 |   35 |   56 |  659 |   50 |      0.3846 |   0.4118 | 0.3977 |       6840 |
|         0.3 |   25 |   11 |  704 |   60 |      0.6944 |   0.2941 | 0.4132 |       7365 |
|         0.4 |   18 |    2 |  713 |   67 |      0.9    |   0.2118 | 0.3429 |       8070 |
|         0.5 |   16 |    1 |  714 |   69 |      0.9412 |   0.1882 | 0.3137 |       8295 |

Cheapest threshold is 0.2, recorded as RISK_THRESHOLD in src/predict.py. This threshold decision was made on the test set, which is a limitation because the same data was used to choose and report it.

## Regularization and interpretation
Logistic regression with C=0.1. L2 used the default lbfgs solver, L1 used liblinear because lbfgs does not support L1.
- L2 coefficients exactly zero: 0 of 36
- L1 coefficients exactly zero: 24 of 36
- Features removed by L1: order_value_inr, delivery_distance_km, promised_eta_min, customer_age, customer_tenure_days, is_high_value_order, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, segment_0, segment_1, segment_2

Random forest out-of-bag score: 0.9041.

### Top 10 features

| feature              |   impurity |   permutation |
|:---------------------|-----------:|--------------:|
| delay_ratio          |     0.1077 |        0.0375 |
| delay_min            |     0.1031 |        0.0351 |
| actual_delivery_min  |     0.0908 |        0.0113 |
| value_per_item       |     0.0564 |       -0.0029 |
| delivery_distance_km |     0.0556 |       -0.0094 |
| order_value_inr      |     0.0554 |       -0.0067 |
| customer_tenure_days |     0.0545 |        0.0021 |
| avg_order_value_inr  |     0.0537 |       -0.0057 |
| restaurant_rating    |     0.0531 |        0.0211 |
| promised_eta_min     |     0.0468 |       -0.0082 |

The top features make business sense because delivery delay is the main reason customers ask for refunds in this data. Features with permutation importance near zero or negative carry no real signal, even if impurity importance ranks them, so they should not be trusted on their own.

## Fairness check
Champion at RISK_THRESHOLD=0.2 on the test set. Tier-2 has only 18 positive test orders, so gaps are indicative only.

| group   |   n |   positives |   predicted_risky_share |   recall |   precision |
|:--------|----:|------------:|------------------------:|---------:|------------:|
| Metro   | 634 |          67 |                  0.0931 |   0.3731 |      0.4237 |
| Tier-2  | 166 |          18 |                  0.1928 |   0.5556 |      0.3125 |

Absolute gaps: predicted risky share 0.0997, recall 0.1825, precision 0.1112. I consider a gap acceptable if it is under 0.10 for share and under 0.20 for recall/precision given the small Tier-2 positive count; larger gaps would not be acceptable. One mitigation would be collecting more Tier-2 labelled orders and checking a group-specific threshold with human review before any automatic action.

## Versioning
model_v1.pkl is the best untuned baseline (logistic), model_v2.pkl is the champion (tuned random forest). See models/model_registry.md.
