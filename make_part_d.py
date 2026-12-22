import json, re
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from src.rag import section_chunks, fixed_chunks, cosine_sim, build_store, retrieve, keyword_retrieve
from src.embed import embed
from src.llm import build_prompt, mock_llm

QUESTIONS = [
 ("My food reached after an hour, do I get anything for the wait?", "P01"),
 ("How long until the money is back in my bank account after cancelling?", "P02"),
 ("They forgot to include my raita", "P03"),
 ("The biryani was stone cold and soggy when it arrived", "P04"),
 ("Amount debited from my UPI but the order did not go through", "P05"),
 ("Can I pay by cash for a 3000 rupee order?", "P06"),
 ("I changed my mind right after placing the order, any charge?", "P07"),
 ("Can I use two coupons together?", "P08"),
 ("I got a new SIM and need to update my registered number", "P09"),
 ("The app freezes whenever I open the cart", "P10"),
 ("Do Gold members pay delivery fee on small orders?", "P11"),
 ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OOS = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
       "How do I invest in mutual funds?"]

sec = section_chunks(); fixed = fixed_chunks()
store = build_store()
sec_vecs = embed([c["text"] for c in sec]); fixed_vecs = embed([c["text"] for c in fixed])
assert sec_vecs.shape[1] == 384 and fixed_vecs.shape[1] == 384

# cosine check on 20+ pairs
diffs = []
for i in range(24):
    a, b = sec_vecs[i % 12], fixed_vecs[i % len(fixed_vecs)]
    diffs.append(abs(cosine_sim(a, b) - float(cosine_similarity([a], [b])[0][0])))
max_diff = max(diffs)

# which policy section does a fixed chunk overlap?
handbook = open("data/raw/policies.md").read()
sec_ranges = []
for c in sec:
    start = handbook.index(c["text"][:40])
    sec_ranges.append((c["id"], start, start + len(c["text"])))
def fixed_policy(chunk_text):
    start = handbook.find(chunk_text[:60])
    if start < 0:
        return "?"
    end = start + len(chunk_text)
    hits = [pid for pid, s, e in sec_ranges if start < e and end > s]
    return hits[0] if hits else "?"

def eval_method(get_top3):
    rows, hit1, hit3 = [], 0, 0
    for q, correct in QUESTIONS:
        top = get_top3(q)
        ids = [t["id"] for t in top]
        hit1 += int(ids[0] == correct); hit3 += int(correct in ids)
        rows.append({"question": q, "correct": correct, "top1": ids[0],
                     "top3": ", ".join(ids), "top1_score": round(float(top[0]["score"]), 4)})
    return rows, hit1, hit3

sec_rows, sec_h1, sec_h3 = eval_method(lambda q: retrieve(q, k=3, store=store))
def fixed_top(q):
    qv = embed([q])[0]
    scored = [{"id": fixed_policy(c["text"]), "chunk": c["id"], "text": c["text"],
               "score": cosine_sim(qv, v)} for c, v in zip(fixed, fixed_vecs)]
    scored.sort(key=lambda x: -x["score"])
    return scored[:3]
fix_rows, fix_h1, fix_h3 = eval_method(fixed_top)
kw_rows, kw_h1, kw_h3 = eval_method(lambda q: keyword_retrieve(q, sec, k=3))

table = pd.DataFrame([{"#": i+1, "question": q, "correct": c,
                       "semantic_top1": sec_rows[i]["top1"],
                       "fixed_top1": fix_rows[i]["top1"],
                       "keyword_top1": kw_rows[i]["top1"]}
                      for i, (q, c) in enumerate(QUESTIONS)])

# choose MIN_SCORE from evidence
in_scores = [r["top1_score"] for r in sec_rows]
oos_scores = [round(float(retrieve(q, k=1, store=store)[0]["score"]), 4) for q in OOS]
min_in, max_oos = min(in_scores), max(oos_scores)
if max_oos < min_in:
    min_score = round((max_oos + min_in) / 2, 3)
else:
    min_score = round(max_oos + 0.01, 3)
# write it into rag.py
p = open("src/rag.py").read()
p = re.sub(r"MIN_SCORE = [0-9.]+", f"MIN_SCORE = {min_score}", p)
open("src/rag.py", "w").write(p)

# now answer with that threshold (manual, same logic as llm.answer)
def answer_with(q):
    res = retrieve(q, k=3, store=store)
    if res[0]["score"] < min_score:
        return mock_llm(build_prompt(q, [])), res[0]["score"], res[0]["id"]
    return mock_llm(build_prompt(q, res)), res[0]["score"], res[0]["id"]

ans_rows = []
correct_ids = 0; refused_in = 0
for q, correct in QUESTIONS:
    ans, score, top = answer_with(q)
    ok = f"[{correct}]" in ans
    correct_ids += int(ok); refused_in += int(ans == "No policy found for this question.")
    ans_rows.append({"question": q, "correct": correct, "top1": top, "top1_score": round(score,4), "answer": ans})
oos_rows = []
refused_oos = 0
for q in OOS:
    ans, score, top = answer_with(q)
    refused_oos += int(ans == "No policy found for this question.")
    oos_rows.append({"question": q, "top1": top, "top1_score": round(score,4), "answer": ans})

# three fixed chunks cut mid-word/sentence
mid = []
for c in fixed:
    t = c["text"]
    if t and (t[0].islower() or not t.rstrip().endswith((".", ":", "#"))):
        mid.append(c)
    if len(mid) == 3:
        break

# keyword fails, semantic succeeds analysis
notes = []
for i, (q, correct) in enumerate(QUESTIONS):
    if kw_rows[i]["top1"] != correct and sec_rows[i]["top1"] == correct:
        notes.append(f"- Q{i+1} ({correct}): keyword failed, semantic succeeded. Vocabulary gap: the question uses different words than the policy heading/body, so exact word counting missed it.")
    if sec_rows[i]["top1"] != correct:
        notes.append(f"- Q{i+1} ({correct}): semantic top-1 was {sec_rows[i]['top1']}. Likely reason: the question is close in meaning to another policy, so embeddings rank that policy higher.")
if not notes:
    notes = ["- No question where keyword failed and semantic succeeded, and no semantic top-1 failures."]

report = f"""# RAG Report (Part D)

## Chunking
- Section chunker: {len(sec)} chunks, one per policy P01 to P12, each keeping its policy ID.
- Fixed-size chunker: {len(fixed)} chunks of 200 characters.

Three fixed-size chunks that begin or end in the middle of a word or sentence:

"""
for c in mid:
    report += f"- {c['id']}: \"{c['text'][:80]}...{c['text'][-40:]}\"\n"
report += """
Cutting in the middle of a word or sentence breaks meaning because the chunk loses the start or end of the rule. A number or condition can be separated from the sentence it belongs to, so retrieval can return a fragment that does not answer the question.

## Embeddings and similarity
Both chunk sets were embedded with all-MiniLM-L6-v2. Section matrix shape: """ + str(sec_vecs.shape) + f""", fixed matrix shape: {fixed_vecs.shape}, both 384 columns asserted in code.
cosine_sim was checked against sklearn cosine_similarity on {len(diffs)} vector pairs. Largest absolute difference: {max_diff:.2e}.

Section store saved to data/processed/policy_store.json with chunk ID, text and vector for every entry. retrieve returns top k sorted by descending cosine score.

## Retrieval evaluation

{table.to_markdown(index=False)}

- Semantic section chunks: hit@1 {sec_h1}/12 ({sec_h1/12*100:.1f} percent), hit@3 {sec_h3}/12 ({sec_h3/12*100:.1f} percent)
- Semantic fixed-size chunks: hit@1 {fix_h1}/12 ({fix_h1/12*100:.1f} percent), hit@3 {fix_h3}/12 ({fix_h3/12*100:.1f} percent)
- Keyword baseline: hit@1 {kw_h1}/12 ({kw_h1/12*100:.1f} percent), hit@3 {kw_h3}/12 ({kw_h3/12*100:.1f} percent)

Failure notes:
""" + "\n".join(notes) + f"""

## Prompt, mock LLM and hallucination check
build_prompt has Goal, Context, Constraint, Format and Example sections, with policy IDs in the context and two worked examples. Static part saved in prompts/system_prompt.md. mock_llm is deterministic, parses the Context section, answers only from the first chunk and ends with its source tag. It never calls a network service.

MIN_SCORE = {min_score}. Evidence: lowest in-scope top-1 score is {min_in}, highest out-of-scope top-1 score is {max_oos}, so the threshold was set from those real scores to separate them.

In-scope answers ({correct_ids}/12 return the correct policy ID, {refused_in} wrongly refused):

{pd.DataFrame(ans_rows).to_markdown(index=False)}

Out-of-scope answers ({refused_oos}/3 correctly refused):

{pd.DataFrame(oos_rows).to_markdown(index=False)}

## RAG versus fine-tuning
Retrieval suits a care policy handbook because policies change often, for example the 30-minute and 60-minute delay limits in P01.
With RAG, updating the handbook text and re-embedding is enough, and the answer can cite the exact policy ID.
Fine-tuning would need new training data and retraining for every small policy change, and the model could still invent a rule.
Retrieval also makes checking easy because a human can open the retrieved chunk and verify the answer.
A trained model is better for the Part B refund-risk prediction, because that task learns a pattern from thousands of labelled orders.
There is no document to quote for a risk probability, so retrieval cannot do that job.
"""
open("docs/rag_report.md", "w").write(report)
json.dump({"sec_h1": sec_h1, "sec_h3": sec_h3, "fix_h1": fix_h1, "fix_h3": fix_h3,
           "kw_h1": kw_h1, "kw_h3": kw_h3, "min_score": min_score,
           "correct_ids": correct_ids, "refused_oos": refused_oos},
          open("data/processed/rag_metrics.json", "w"))
print(sec_h1, sec_h3, fix_h1, fix_h3, kw_h1, kw_h3, min_score, correct_ids, refused_oos)
