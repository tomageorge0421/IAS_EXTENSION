"""Experiment B extension: end-to-end runs on TensorFlow Hub / HuggingFace (seeded subsample).
Usage: python generic_run.py <hub> <retriever|none|oracle> <k> [n]"""
import sys, json, re, os, time, random
from common import *
from run_llm import generate, build_prompt

SYSTEMS = {
    "tensorflowhub": "You answer with exactly one line of Python: a call to hub.KerasLayer(...) or hub.load(...) that loads the most suitable pretrained model from TensorFlow Hub for the user's request. Reply with only that call, no explanation.",
    "huggingface": "You answer with exactly one line of Python: a call such as pipeline(...) or AutoModel*.from_pretrained(...) that loads the most suitable pretrained model from the Hugging Face Hub for the user's request. Reply with only that call, no explanation.",
}


def ids(call_str):
    return {x.rstrip("/") for x in re.findall(r"['\"]([^'\"\s]*/[^'\"\s]+)['\"]", call_str)}


def first_line_v1(text):
    """Parser used until 2026-11-14: first non-empty line. Kept to check determinism when old rows are regenerated."""
    t = re.sub(r"```\w*", "", text)
    for line in t.splitlines():
        if line.strip():
            return line.strip()
    return None


def first_call_line(text):
    """First line that contains a call and is not an import or a comment; falls back to the first non-empty line.
    (Fix of 2026-11-14: replies starting with 'from transformers import ...' were scored on the import line.)"""
    t = re.sub(r"```\w*", "", text)
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    for l in lines:
        if "(" in l and not re.match(r"(from|import)\s|#", l):
            return l
    return lines[0] if lines else None


class GenericScorer:
    def __init__(self, db):
        self.db = db
        self.ids = [ids(d["api_call"]) for d in db]
        self.all = set().union(*self.ids)

    def score(self, line, gold_idx, gold_domain):
        if line is None:
            return {"parsed": False, "halluc": False, "domain_ok": False, "exact_ok": False}
        c = ids(line)
        hit = c & self.all
        if not hit:
            return {"parsed": True, "halluc": True, "domain_ok": False, "exact_ok": False}
        m = [i for i, s in enumerate(self.ids) if s & hit]
        return {"parsed": True, "halluc": False, "domain_ok": any(self.db[i]["domain"] == gold_domain for i in m),
                "exact_ok": bool(self.ids[gold_idx] & hit)}


def run(hub, name, k, n=120):
    db, qs = load_hub(hub)
    scorer = GenericScorer(db)
    pool = [(i, q) for i, q in enumerate(qs) if q["gold"] >= 0 and scorer.ids[q["gold"]]]
    sample = random.Random(0).sample(pool, min(n, len(pool)))
    ret = None if name in ("none", "oracle") else RETRIEVERS[name](db)
    out = os.path.join(out_dir(), f"llm_{hub}_{name}_k{k}.jsonl")
    done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) else set()
    f = open(out, "a"); t0 = time.time()
    for i, q in sample:
        if i in done:
            continue
        docs = [] if name == "none" else [db[q["gold"]]] if name == "oracle" else [db[j] for j in rank(ret, q["q"])[:k]]
        text = generate(build_prompt(q["q"], docs), SYSTEMS[hub], qi=i); line = first_call_line(text)
        s = scorer.score(line, q["gold"], q["domain"]); s.update({"i": i, "call": line, "raw": text})
        f.write(json.dumps(s) + "\n"); f.flush()
    f.close()
    rows = [json.loads(l) for l in open(out)]; N = len(rows)
    report({"hub": hub, "config": f"{name}_k{k}", "n": N, "halluc": round(sum(r["halluc"] for r in rows) / N, 3),
                      "domain_acc": round(sum(r["domain_ok"] for r in rows) / N, 3), "exact_acc": round(sum(r["exact_ok"] for r in rows) / N, 3), "sec": round(time.time() - t0)}, out)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 120)
