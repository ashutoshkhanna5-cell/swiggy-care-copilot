import re
from src.rag import retrieve, MIN_SCORE

SYSTEM = """Goal: Answer the customer care question using only the context given below.
Constraint: Answer only from the context. Cite the policy ID like [P01]. If the context does not contain the answer, say so plainly. Keep the answer under 80 words.
Format: One short answer paragraph, ending with the source tag in square brackets.
Example:
Question: How long does a UPI refund take?
Answer: UPI refunds take 2 to 3 business days after the refund is approved. [P02]
Question: What is the capital of Australia?
Answer: No policy found for this question."""

def build_prompt(query, chunks, history=None):
    # chunks: list of dicts with id and text
    if chunks:
        context = "\n\n".join(f"[{c['id']}] {c['text']}" for c in chunks)
    else:
        context = "INSUFFICIENT_CONTEXT"
    hist = ""
    if history:
        hist = "\n".join(f"{h['role']}: {h['text']}" for h in history)
    return f"""Goal:
Answer the customer care question using only the context given below.

Context:
{context}

History:
{hist}

Constraint:
Answer only from the context, cite the policy ID, say so plainly when the context does not contain the answer, and keep the answer under 80 words.

Format:
One short answer paragraph, ending with the source tag in square brackets, for example [P05] or [MEMORY].

Example:
Question: How long does a UPI refund take?
Answer: UPI refunds take 2 to 3 business days after the refund is approved. [P02]
Question: What is the capital of Australia?
Answer: No policy found for this question.

Question:
{query}
Answer:"""

def mock_llm(prompt):
    # deterministic, no network. Reads only the Context section.
    m = re.search(r"Context:\n(.*?)\n\nHistory:", prompt, flags=re.S)
    if not m or "INSUFFICIENT_CONTEXT" in m.group(1):
        return "No policy found for this question."
    context = m.group(1).strip()
    first = context.split("\n\n")[0].strip()
    tag_match = re.match(r"\[(P\d\d|MEMORY)\]\s*(.*)", first, flags=re.S)
    if not tag_match:
        return "No policy found for this question."
    tag, body = tag_match.group(1), tag_match.group(2).strip()
    # use first 2 sentences of the chunk body, remove heading line
    lines = [ln for ln in body.splitlines() if not ln.startswith("##")]
    text = " ".join(lines).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    answer = " ".join(sentences[:2]).strip()
    words = answer.split()
    if len(words) > 70:
        answer = " ".join(words[:70])
    return f"{answer} [{tag}]"

def answer(query):
    results = retrieve(query, k=3)
    if not results or results[0]["score"] < MIN_SCORE:
        prompt = build_prompt(query, [])
        return mock_llm(prompt)
    prompt = build_prompt(query, results)
    return mock_llm(prompt)
