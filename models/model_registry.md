# Model Registry

| file | training data | model type | key hyperparameters | test ROC AUC | test F1 | date |
|---|---|---|---|---|---|---|
| model_v1.pkl | data/processed/orders_model.csv | logistic (untuned) | default settings in src/train.py | 0.7901 | 0.3429 | 2026-12-22 |
| model_v2.pkl | data/processed/orders_model.csv | tuned random forest | {'max_depth': '8', 'min_samples_leaf': '5', 'n_estimators': '400'} | 0.7788 | 0.3137 | 2026-12-22 |
