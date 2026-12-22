import re
from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150

class Memory:
    def __init__(self):
        self.buffer = []        # list of {role, text}
        self.key_facts = {}
        self.vector_memory = []  # list of {turn, text, vector}
        self.turn = 0

    def add_turn(self, role, text):
        self.buffer.append({"role": role, "text": text})
        if role == "user":
            self.turn += 1
            self._update_facts(text)
            try:
                from src.embed import embed
                vec = embed([text])[0]
                self.vector_memory.append({"turn": self.turn, "text": text,
                                           "vector": [float(x) for x in vec]})
            except Exception:
                pass

    def _update_facts(self, text):
        m = re.search(r"(?:I am|My name is)\s+([A-Z][a-z]+)", text)
        if m:
            self.key_facts["name"] = m.group(1)
        m = re.search(r"\bfrom\s+([A-Z][a-z]+)", text)
        if m:
            self.key_facts["city"] = m.group(1)
        m = re.search(r"ORD\d{6}", text)
        if m:
            self.key_facts["last_order_id"] = m.group(0)

    def get_fact(self, key, default=None):
        return self.key_facts.get(key, default)

    def recall(self, query, k=2):
        if not self.vector_memory:
            return []
        from src.embed import embed
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"],
                   "score": round(cosine_sim(q, v["vector"]), 4)}
                  for v in self.vector_memory]
        scored.sort(key=lambda x: -x["score"])
        return scored[:k]

    def history_for_prompt(self):
        # most recent turns that fit in MAX_CONTEXT_TOKENS words
        kept, total = [], 0
        for turn in reversed(self.buffer):
            n = len(turn["text"].split())
            if total + n > MAX_CONTEXT_TOKENS:
                break
            kept.append(turn)
            total += n
        return list(reversed(kept))

    def buffer_tokens(self):
        return sum(len(t["text"].split()) for t in self.history_for_prompt())

    def dropped_turns(self):
        return len(self.buffer) - len(self.history_for_prompt())
