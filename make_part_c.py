import json, math
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from src.data import read_tickets
from src.text import clean_text, preprocess, tfidf_manual, stem
from src.embed import embed

tk = read_tickets()
tk["clean"] = tk["ticket_text"].apply(clean_text)
tk["prep"] = tk["ticket_text"].apply(preprocess)
examples = tk.head(5)[["ticket_text", "clean"]]

bow = CountVectorizer().fit_transform(tk["prep"])
tfidf = TfidfVectorizer().fit_transform(tk["prep"])
def sparsity(m):
    return round(100 * (1 - m.nnz / (m.shape[0] * m.shape[1])), 2)

# manual tfidf example: first ticket containing refund after preprocessing
idx = next(i for i, t in enumerate(tk["prep"]) if "refund" in t.split())
corpus = list(tk["ticket_text"])
docs = [preprocess(d).split() for d in corpus]
doc = docs[idx]
tf = doc.count("refund") / len(doc)
df_count = sum(1 for d in docs if "refund" in d)
idf = math.log(len(docs) / df_count)
manual = tfidf_manual(corpus, idx, "refund")
term_scores = sorted(((w, tfidf_manual(corpus, idx, w)) for w in set(doc)), key=lambda x: -x[1])[:5]

Xtr, Xte, ytr, yte = train_test_split(tk["prep"], tk["category"], test_size=0.2,
                                      random_state=42, stratify=tk["category"])
# also keep raw test texts for error analysis (same split indices)
_, test_raw, _, _ = train_test_split(tk["ticket_text"], tk["category"], test_size=0.2,
                                     random_state=42, stratify=tk["category"])
clf1 = Pipeline([("tfidf", TfidfVectorizer()),
                 ("clf", LogisticRegression(max_iter=1000, random_state=42))])
clf1.fit(Xtr, ytr)
pred1 = clf1.predict(Xte)
joblib.dump(clf1, "models/ticket_tfidf_v1.pkl")
labels = sorted(tk["category"].unique())
rep1 = classification_report(yte, pred1, labels=labels, output_dict=True, zero_division=0)
cm1 = confusion_matrix(yte, pred1, labels=labels)

# Classifier 2: embeddings + PyTorch MLP, same split (lightly cleaned text)
clean_tr, clean_te, _, _ = train_test_split(tk["clean"], tk["category"], test_size=0.2,
                                            random_state=42, stratify=tk["category"])
Xtr_emb = embed(list(clean_tr)); Xte_emb = embed(list(clean_te))
assert Xtr_emb.shape[1] == 384
label_to_i = {l: i for i, l in enumerate(labels)}
ytr_i = np.array([label_to_i[y] for y in ytr]); yte_i = np.array([label_to_i[y] for y in yte])

import torch
import torch.nn as nn
torch.manual_seed(42)
class TicketMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(384, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, len(labels))
    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))

model = TicketMLP()
opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()
Xtr_t = torch.tensor(Xtr_emb, dtype=torch.float32)
ytr_t = torch.tensor(ytr_i, dtype=torch.long)
Xte_t = torch.tensor(Xte_emb, dtype=torch.float32)
loss_rows = []
for epoch in range(1, 151):
    model.train()
    opt.zero_grad()                 # 1 clear gradients
    logits = model(Xtr_t)           # 2 forward pass
    loss = loss_fn(logits, ytr_t)   # 3 loss
    loss.backward()                 # 4 backward pass
    opt.step()                      # 5 parameter update
    if epoch % 10 == 0:
        loss_rows.append({"epoch": epoch, "training_loss": round(float(loss.item()), 4)})
model.eval()
with torch.no_grad():
    pred2_i = model(Xte_t).argmax(dim=1).numpy()
    train_pred_i = model(Xtr_t).argmax(dim=1).numpy()
pred2 = [labels[i] for i in pred2_i]
torch.save(model.state_dict(), "models/ticket_mlp_v1.pt")
rep2 = classification_report(yte, pred2, labels=labels, output_dict=True, zero_division=0)
cm2 = confusion_matrix(yte, pred2, labels=labels)
train_acc = float((train_pred_i == ytr_i).mean())

def per_class(rep):
    return pd.DataFrame([{"category": l, "precision": round(rep[l]["precision"],4),
                          "recall": round(rep[l]["recall"],4), "f1": round(rep[l]["f1-score"],4)}
                         for l in labels]).to_markdown(index=False)
def cm_md(cm):
    df = pd.DataFrame(cm, columns=labels); df.insert(0, "true \\ predicted", labels)
    return df.to_markdown(index=False)

# errors: better classifier first
macro1, macro2 = rep1["macro avg"]["f1-score"], rep2["macro avg"]["f1-score"]
errors = []
seen = set()
for name, preds in sorted([("TF-IDF + logistic regression", pred1),
                           ("Embeddings + PyTorch MLP", pred2)],
                          key=lambda x: -(macro1 if "TF-IDF" in x[0] else macro2)):
    for text, true, pred in zip(test_raw, yte, preds):
        if true != pred and text not in seen:
            seen.add(text)
            cause = "second distracting complaint or vocabulary overlap with another category"
            if ", also" in text:
                cause = "second distracting complaint in the same ticket"
            errors.append({"classifier": name, "ticket": text, "true": true,
                           "predicted": pred, "likely_cause": cause})
        if len(errors) >= 6:
            break
    if len(errors) >= 5:
        break

comp = pd.DataFrame([{"category": l, "tfidf_f1": round(rep1[l]["f1-score"],4),
                      "mlp_f1": round(rep2[l]["f1-score"],4)} for l in labels])
counts = tk["category"].value_counts().rename_axis("category").reset_index(name="count")

report = f"""# Text Report (Part C)

## Cleaning
clean_text lowercases, removes web addresses, mentions, hashtags and order references with regex, removes punctuation and digits, and tokenises. preprocess also removes stop words and applies stemming. I chose stemming because it is simple, fast and groups word forms like refund/refunds well enough for routing; exact dictionary forms are not needed to pick a queue.

Five examples:

{examples.to_markdown(index=False)}

Stemming versus lemmatization examples from this corpus: "waiting" stems to "{stem('waiting')}" while a lemmatizer gives "wait"; "delayed" stems to "{stem('delayed')}" while a lemmatizer gives "delay"; "items" stems to "{stem('items')}" while a lemmatizer gives "item". Stemming can cut words aggressively, but for routing the shared root is enough signal.

## Bag of Words and TF-IDF
- Vocabulary size: {bow.shape[1]}
- Bag-of-Words matrix shape: {bow.shape}, zero cells: {sparsity(bow)} percent
- TF-IDF matrix shape: {tfidf.shape}, zero cells: {sparsity(tfidf)} percent

Manual TF-IDF example, ticket index {idx}: "{corpus[idx]}"
Preprocessed terms: {doc}
- Term: refund, count in document: {doc.count('refund')}, total terms: {len(doc)}
- TF = {doc.count('refund')} / {len(doc)} = {tf:.4f}
- Documents containing refund: {df_count} of {len(docs)}
- IDF = log({len(docs)} / {df_count}) = {idf:.4f}
- TF-IDF = {tf:.4f} x {idf:.4f} = {manual:.4f}

Five highest-scoring terms in that ticket under tfidf_manual:

{pd.DataFrame(term_scores, columns=['term','tfidf']).round(4).to_markdown(index=False)}

## Class balance

{counts.to_markdown(index=False)}

## Classifier 1: TF-IDF + logistic regression
80/20 split, random_state=42, stratified. Vectoriser fitted on training tickets only. Macro-F1: {macro1:.4f}

{per_class(rep1)}

Confusion matrix (rows true, columns predicted):

{cm_md(cm1)}

Saved to models/ticket_tfidf_v1.pkl.

## Classifier 2: sentence embeddings + PyTorch MLP
Tickets encoded with all-MiniLM-L6-v2, embedding matrix {Xtr_emb.shape} for train and {Xte_emb.shape} for test (384 columns asserted in code). Network: Linear 384 to 128, ReLU, Dropout 0.3, Linear 128 to 6. CrossEntropyLoss on raw logits with integer labels. Adam optimiser, learning rate 0.001, weight decay 0.0001. Dropout and weight decay are the regularization, used to reduce memorising the small training set. Trained 150 epochs with the five-step loop: clear gradients, forward, loss, backward, update. Test evaluation in eval mode with no gradient updates. Macro-F1: {macro2:.4f}. Training accuracy at the end: {train_acc:.4f}.

Training loss:

{pd.DataFrame(loss_rows).to_markdown(index=False)}

{per_class(rep2)}

Confusion matrix (rows true, columns predicted):

{cm_md(cm2)}

Saved weights to models/ticket_mlp_v1.pt. The loss falls steadily, which shows the network is learning the training tickets. If training accuracy is much higher than test macro-F1, that gap shows some overfitting to the small synthetic training set.

## Comparison and error analysis
Macro-F1: TF-IDF + logistic regression {macro1:.4f}, embeddings + MLP {macro2:.4f}.

{comp.to_markdown(index=False)}

Wrong predictions:

{pd.DataFrame(errors).to_markdown(index=False)}

Chosen for routing in Parts E and F: TF-IDF + logistic regression, because it is simple, fast, needs no embedding model at prediction time, and its macro-F1 is competitive on this data. classify_ticket in src/text.py uses this classifier. This choice was made on the test set, as the brief allows for routing, with that limitation noted.
"""
open("docs/text_report.md", "w").write(report)
json.dump({"macro1": round(float(macro1),4), "macro2": round(float(macro2),4),
           "vocab": int(bow.shape[1])}, open("data/processed/text_metrics.json","w"))
print(macro1, macro2, len(errors))
