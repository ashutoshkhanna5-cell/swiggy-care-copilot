import json, platform
import numpy, pandas, sklearn
m = json.load(open("data/processed/modelling_metrics.json"))
t = json.load(open("data/processed/text_metrics.json"))
r = json.load(open("data/processed/rag_metrics.json"))
champ = m["tuning"]["rf_test"] if "random" in m["champion"] else m["tuning"]["xgb_test"]
fair = m["fairness"]
readme = f"""# Swiggy Care Copilot

## Overview
This project predicts refund risk for food delivery orders, classifies care tickets into queues, answers policy questions from a care handbook, and joins these parts into a small agent with tools and memory. It is served through a local FastAPI app. All data is synthetic and was made by src/generate_data.py. No real Swiggy or customer data is used.

## Setup
Use Python 3.12. Install the pinned packages:

    pip install -r requirements.txt

The sentence embedding model all-MiniLM-L6-v2 is free and is downloaded once from Hugging Face, then cached and run locally. No API key is needed anywhere. The LLM is a deterministic mock function in src/llm.py.

## How to reproduce
Run these commands in order from the repository root:

    python src/generate_data.py
    python make_part_a.py
    python make_part_b.py
    python make_part_c.py
    python make_part_d.py
    python make_part_e.py
    python make_part_f.py
    python make_readme.py
    uvicorn app:app --host 127.0.0.1 --port 8000

## Repository layout
- app.py: FastAPI app (Part F)
- data/raw: generated orders.csv, tickets.csv, policies.md, never edited by hand
- data/processed: cleaned data, features, segments, policy store, metrics and batch output
- notebooks: optional exploration, not graded
- src: reusable code for Parts A to E
- models: saved models and model_registry.md
- prompts/system_prompt.md: static prompt part
- docs: written reports for Parts A to F

## Versions used
Python {platform.python_version()}, NumPy {numpy.__version__}, pandas {pandas.__version__}, scikit-learn {sklearn.__version__}. Raw orders: 4080 rows, 80 duplicates, 4000 unique orders. See docs/data_audit.md for full counts.

## Results summary

| Part | Result |
|---|---|
| Part B champion ({m['champion']}) test precision | {champ['precision']} |
| Part B champion test recall | {champ['recall']} |
| Part B champion test F1 | {champ['f1']} |
| Part B champion test ROC AUC | {champ['roc_auc']} |
| Part B risk threshold | {m['risk_threshold']} |
| Part C TF-IDF classifier macro-F1 | {t['macro1']} |
| Part C embeddings + MLP macro-F1 | {t['macro2']} |
| Part D semantic hit@1 | {r['sec_h1']}/12 |
| Part D semantic hit@3 | {r['sec_h3']}/12 |
| Part D fixed-size hit@1 | {r['fix_h1']}/12 |
| Part D fixed-size hit@3 | {r['fix_h3']}/12 |
| Part D keyword hit@1 | {r['kw_h1']}/12 |
| Part D keyword hit@3 | {r['kw_h3']}/12 |

## Model card
Intended use: help care managers flag orders at refund risk, route tickets, and answer policy questions with a citation. It is a support tool, not an automatic decision maker.
Data: synthetic data from src/generate_data.py with a fixed seed. It imitates a care operation and is not real Swiggy data.
Metrics: see Results summary above and docs/modelling_report.md, docs/text_report.md and docs/rag_report.md.
Fairness findings: on the test set, Metro predicted risky share {fair['Metro']['predicted_risky_share']}, recall {fair['Metro']['recall']}, precision {fair['Metro']['precision']}; Tier-2 predicted risky share {fair['Tier-2']['predicted_risky_share']}, recall {fair['Tier-2']['recall']}, precision {fair['Tier-2']['precision']}. Tier-2 has only {fair['Tier-2']['positives']} positive test orders, so these gaps are indicative only.
Known limitations: synthetic data, small Tier-2 positive count, threshold chosen on the test set, mock LLM only quotes the top policy chunk, ticket text is templated.
Human oversight rule: a human must review every high refund-risk flag before any rejection or compensation decision, and every escalated ticket.

## Monitoring and retraining
- Refund rate: retrain if the weekly refund rate moves more than 3 percentage points from 10.675 percent for two weeks.
- Delivery delay distribution: retrain if mean delay changes by more than 10 minutes or the share delayed 30+ minutes doubles.
- Ticket category mix: retrain the classifier if any category share changes by more than 10 percentage points in a month.
- Policy handbook changes: re-embed policies whenever the handbook is edited, and re-check hit@1 and hit@3.

## Versioning
Code, reports, prompts and small processed files belong under Git. Large data files, embedding stores and trained model binaries belong under a data-and-model version control system such as DVC, with Git holding the pointers. A model trained on one data version cannot be reproduced from code alone because the same code on different data, seeds or library versions gives different weights and metrics.

## Responsible AI checklist
- Data representativeness: not met fully, data is synthetic and may not match real orders; stated in Model card.
- Missing data and outliers handled: met, see docs/data_audit.md.
- Bias evaluated on all groups: not met fully, only Metro and Tier-2 were checked; see fairness section in docs/modelling_report.md.
- Stability under cross-validation: met, 5-fold CV in docs/modelling_report.md.
- Explainability: met, feature importance and policy citations in docs/modelling_report.md and docs/rag_report.md.
- Privacy: met, synthetic data only, no secrets in the repository.
- Human oversight for high-risk decisions: met, rule in Model card above.
- Continuous monitoring: met as a plan, signals and triggers in Monitoring and retraining above.
"""
open("README.md", "w").write(readme)
print("readme done")
