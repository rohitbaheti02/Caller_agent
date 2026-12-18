import re
from rank_bm25 import BM25Plus  # BM25Plus never gives negative scores on tiny corpora

# If the whole knowledge base is smaller than this, retrieval is pointless:
# just send everything to the LLM (cheaper than losing an answer).
SMALL_KB_WORDS = 150

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did", "you", "your",
    "we", "our", "i", "me", "my", "can", "could", "would", "will", "to", "of", "in",
    "on", "for", "and", "or", "with", "what", "which", "who", "how", "about", "tell",
    "please", "it", "this", "that", "have", "has", "any", "also", "yes", "no", "ok",
    "work", "provide", "offer", "serve", "help", "need", "want", "like", "know",
}

# Query-side synonyms (keys and values are already in tokenized form).
# Add the words your customers actually use. Do NOT add pricing words here:
# pricing questions should find nothing and escalate to an executive.
SYNONYMS = {
    "ev": ["mobility", "transportation"],
    "automobile": ["transportation", "mobility"],
    "automotive": ["transportation", "mobility"],
    "car": ["transportation", "mobility"],
    "vehicle": ["transportation", "mobility"],
    "medical": ["medical", "device"],
    "healthcare": ["medical", "device"],
    "machine": ["machinery", "industrial"],
    "factory": ["plant", "manufacturing", "layout"],
    "plant": ["plant", "manufacturing", "layout"],
    "robot": ["automation", "industrial"],
    "plc": ["automation", "industrial"],
    "ai": ["ai", "vision", "digital", "twin"],
    "ml": ["ai", "vision"],
    "camera": ["vision", "ai"],
    "software": ["software", "ai", "digital"],
    "iot": ["embedded", "digital"],
    "firmware": ["embedded"],
    "cad": ["mechanical", "design"],
    "manual": ["technical", "documentation"],
    "documentation": ["technical", "documentation"],
    "office": ["india", "mumbai", "pune", "hyderabad", "america", "europe"],
    "location": ["india", "mumbai", "pune", "hyderabad", "america", "europe"],
    "employee": ["engineer", "1000"],
    "size": ["engineer", "1000"],
    "founded": ["1999", "established"],
    "year": ["1999", "established"],
    "group": ["technocraft", "mumbai"],
}


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        if len(w) > 3 and w.endswith("s"):  # crude plurals: services -> service
            w = w[:-1]
        out.append(w)
    return out


def expand(tokens):
    expanded = list(tokens)
    for t in tokens:
        expanded.extend(SYNONYMS.get(t, []))
    return expanded


def split_long(chunk, max_words=120, overlap=20):
    words = chunk.split()
    if len(words) <= max_words:
        return [chunk]
    pieces, start = [], 0
    while start < len(words):
        pieces.append(" ".join(words[start:start + max_words]))
        start += max_words - overlap
    return pieces


def load_chunks(path, max_words=120):
    raw = open(path, encoding="utf-8").read()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    chunks = []
    for p in paragraphs:
        chunks.extend(split_long(p, max_words=max_words))
    return chunks


class KnowledgeBase:
    def __init__(self, path="knowledge.txt", max_words=120):
        self.chunks = load_chunks(path, max_words=max_words)
        self.total_words = sum(len(c.split()) for c in self.chunks)
        self.bm25 = BM25Plus([tokenize(c) for c in self.chunks])
        print(f"[KB] {len(self.chunks)} chunks, {self.total_words} words loaded")

    def search(self, query, k=3):
        # Small knowledge base: no need to retrieve, return everything
        if self.total_words <= SMALL_KB_WORDS:
            return list(self.chunks)

        q = expand(tokenize(query))
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top = [(i, scores[i]) for i in ranked[:k] if scores[i] > 0]
        print("[KB] scores:", [(i, round(s, 2)) for i, s in top])
        return [self.chunks[i] for i, _ in top]