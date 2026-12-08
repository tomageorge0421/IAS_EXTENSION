"""Shared data loading, retrieval and scoring for the Gorilla extension experiments."""
import json, re, os, sys, hashlib
import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "gorilla", "data")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OLLAMA = "http://localhost:11434"

# ---- run configuration (environment variables), so every output is traceable to model / temperature / repeat
MODEL = os.environ.get("GORILLA_MODEL", "qwen2.5-coder:7b")
TEMP = float(os.environ.get("GORILLA_TEMP", "0"))      # 0 = greedy (pilot setting)
REP = int(os.environ.get("GORILLA_REP", "0"))          # repeat index, also used as the sampling seed
PHASE = os.environ.get("GORILLA_PHASE", "main")        # pilot | main | check


def chat_extras():
    """Extra request fields per model family. Qwen3 has a 'thinking' mode; we switch it off so it answers with the call only."""
    return {"think": False} if MODEL.lower().startswith("qwen3") else {}


def model_tag():
    return re.sub(r"[^a-z0-9.]+", "-", MODEL.lower()).strip("-")


def out_dir():
    d = os.path.join(RES, PHASE, f"{model_tag()}_t{TEMP:g}_r{REP}")
    os.makedirs(d, exist_ok=True)
    return d


def report(summary, out_path=None):
    """Print a run summary and append it to results/run_registry.jsonl."""
    import time as _t
    print(json.dumps(summary), flush=True)
    entry = {"time": _t.strftime("%Y-%m-%d %H:%M:%S"), "model": MODEL, "temp": TEMP, "rep": REP, "phase": PHASE,
             "script": os.path.basename(sys.argv[0]), "args": sys.argv[1:], "file": os.path.relpath(out_path, RES) if out_path else None, **summary}
    with open(os.path.join(RES, "run_registry.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")
HUBS = {"torchhub": ("torchhub_api.jsonl", "torchhub_eval.json"),
        "tensorflowhub": ("tensorflowhub_api.jsonl", "tensorflow_eval.json"),
        "huggingface": ("huggingface_api.jsonl", "huggingface_eval.json")}


def load_hub(hub):
    api_f, ev_f = HUBS[hub]
    db = [json.loads(l) for l in open(os.path.join(DATA, "api", api_f))]
    ev = [json.loads(l) for l in open(os.path.join(DATA, "apibench", ev_f))]
    idx = {}
    for i, d in enumerate(db):
        idx.setdefault(d["api_call"], i)
    questions = []
    for e in ev:
        m = re.search(r"###Instruction:\s*(.*?)\s*###Output", e["code"], re.S)
        q = (m.group(1) if m else e["code"]).strip()
        questions.append({"q": q, "gold": idx.get(e["api_call"], -1), "domain": e["api_data"]["domain"]})
    return db, questions


# ---------- document representations ----------
def doc_paper(d):
    """What the paper's BM25 indexes: the whole record as a string."""
    return str(d)


def doc_text(d):
    """Compact, semantically rich text: the fields a user request would paraphrase."""
    return " | ".join(str(d.get(k, "")) for k in ("domain", "functionality", "api_name", "description"))


def toks(s):
    return re.findall(r"[a-z0-9]+", s.lower())


# ---------- retrievers: each returns a ranked list of db indices ----------
class BM25Paper:
    name = "bm25_paper"
    def __init__(self, db):
        from rank_bm25 import BM25Okapi
        self.bm = BM25Okapi([doc_paper(d).split(" ") for d in db])
    def scores(self, q):
        return np.array(self.bm.get_scores(q.split(" ")))


class BM25Clean:
    name = "bm25_clean"
    def __init__(self, db):
        from rank_bm25 import BM25Okapi
        self.bm = BM25Okapi([toks(doc_text(d)) for d in db])
    def scores(self, q):
        return np.array(self.bm.get_scores(toks(q)))


def embed(texts, prefix, model="nomic-embed-text", batch=32):
    out = []
    for i in range(0, len(texts), batch):
        r = requests.post(f"{OLLAMA}/api/embed", json={"model": model, "input": [prefix + t[:6000] for t in texts[i:i+batch]]}, timeout=600)
        r.raise_for_status()
        out += r.json()["embeddings"]
    a = np.array(out, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


class Dense:
    name = "dense"
    def __init__(self, db, cache=None):
        cache = cache or os.path.join(RES, "emb_" + hashlib.md5(doc_text(db[0]).encode()).hexdigest()[:6] + f"_{len(db)}.npy")
        if os.path.exists(cache):
            self.D = np.load(cache)
        else:
            self.D = embed([doc_text(d) for d in db], "search_document: ")
            np.save(cache, self.D)
    def scores(self, q):
        return self.D @ embed([q], "search_query: ")[0]


class Hybrid:
    """Reciprocal rank fusion of BM25 (clean) and dense."""
    name = "hybrid_rrf"
    def __init__(self, db, k=60):
        self.a, self.b, self.k = BM25Clean(db), Dense(db), k
    def scores(self, q):
        out = np.zeros(len(self.a.bm.doc_len))
        for r in (self.a, self.b):
            s = r.scores(q)
            rank = np.empty(len(s)); rank[np.argsort(-s)] = np.arange(len(s))
            out += 1.0 / (self.k + rank + 1)
        return out


RETRIEVERS = {"bm25_paper": BM25Paper, "bm25_clean": BM25Clean, "dense": Dense, "hybrid_rrf": Hybrid}


def rank(ret, q):
    return list(np.argsort(-ret.scores(q)))


# ---------- parsing and scoring of generated calls (Torch Hub) ----------
def norm_repo(s):
    return re.sub(r":v?\d[\w.]*$", "", s)


def th_key(call):
    strs = [norm_repo(x) for x in re.findall(r"['\"]([^'\"]+)['\"]", call)]
    return set(strs)


def extract_call(text):
    """First torch.hub.load(...) call with balanced parentheses, else None."""
    i = text.find("torch.hub.load")
    if i < 0:
        return None
    j = text.find("(", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += text[k] == "("
        depth -= text[k] == ")"
        if depth == 0:
            return text[i:k + 1]
    return text[i:]


class TorchScorer:
    """Replicates the repo's idea (match against the database) with two strictness levels."""
    def __init__(self, db):
        self.db = db
        self.keys = []
        for d in db:
            r = re.search(r"repo_or_dir='([^']+)'", d["api_call"])
            m = re.search(r"model='([^']+)'", d["api_call"])
            self.keys.append((norm_repo(r.group(1)) if r else None, m.group(1) if m else None))

    def match(self, call):
        if call is None:
            return []
        strs = th_key(call)
        return [i for i, (r, m) in enumerate(self.keys) if r in strs and m in strs]

    def score(self, call, gold_idx, gold_domain):
        """Returns dict: parsed, hallucination, domain_correct (paper-style), exact_correct (strict)."""
        m = self.match(call)
        if call is None:
            return {"parsed": False, "halluc": False, "domain_ok": False, "exact_ok": False}
        if not m:
            return {"parsed": True, "halluc": True, "domain_ok": False, "exact_ok": False}
        return {"parsed": True, "halluc": False,
                "domain_ok": any(self.db[i]["domain"] == gold_domain for i in m),
                "exact_ok": gold_idx in m}
