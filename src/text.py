import math
import re
from collections import Counter

STOP = set("""a an the and or but if then else when at by for with about into through after over
between out against during without before under around among i me my we our you your he she it
they them this that am is are was were be been being have has had do does did will would shall
should can could may might must of to in on from as so than too very just""".split())

def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"\[?https?://\S+\]?(\(\S+\))?", " ", s)   # web addresses
    s = re.sub(r"www\.\S+", " ", s)
    s = re.sub(r"order\s*#?ord\d+", " ", s)              # order references
    s = re.sub(r"#?ord\d+", " ", s)
    s = re.sub(r"@\w+", " ", s)                          # mentions
    s = re.sub(r"#\w+", " ", s)                          # hashtags
    s = re.sub(r"[^a-z\s]", " ", s)                      # punctuation and digits
    return re.sub(r"\s+", " ", s).strip()

def stem(word):
    # simple suffix stemmer, enough for routing words
    for suf, rep in [("ingly", ""), ("edly", ""), ("ing", ""), ("edly", ""),
                     ("ies", "y"), ("ied", "y"), ("es", ""), ("ed", ""), ("ly", ""), ("s", "")]:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[:len(word) - len(suf)] + rep
    return word

def preprocess(s):
    words = clean_text(s).split()
    return " ".join(stem(w) for w in words if w not in STOP)

def tfidf_manual(corpus, doc_index, term):
    docs = [preprocess(d).split() for d in corpus]
    term = stem(term.lower())
    doc = docs[doc_index]
    tf = doc.count(term) / len(doc) if doc else 0.0
    df = sum(1 for d in docs if term in d)
    idf = math.log(len(docs) / df) if df else 0.0
    return tf * idf

_model = None
def classify_ticket(text):
    global _model
    if _model is None:
        import joblib
        _model = joblib.load("models/ticket_tfidf_v1.pkl")
    proba = _model.predict_proba([preprocess(text)])[0]
    i = int(proba.argmax())
    return str(_model.classes_[i]), float(proba[i])
