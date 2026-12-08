"""Experiment C: constraint-aware API selection. Synthetic questions with exact ground truth built from Torch Hub metadata
('image classification model with at least T% top-1 ImageNet accuracy'). Compares:
 plain    : LLM, no documentation
 retr     : dense top-k docs, LLM must reason about accuracy itself (paper-style)
 prefilter: LLM extracts the constraint to JSON, symbolic filter on metadata, dense retrieval inside filtered set, LLM answers
 oracle_f : same but with the true constraint (upper bound for the extraction step)
Usage: python constraint_eval.py <plain|retr|prefilter|oracle_f> [limit]"""
import sys, json, re, os, time
from common import *
from run_llm import generate, build_prompt, MODEL
import requests

K = 5


def top1(doc):
    p = doc.get("performance")
    if isinstance(p, list):
        p = p[0] if p else {}
    if not isinstance(p, dict) or "imagenet" not in json.dumps(p).lower() or doc["domain"] != "Classification":
        return None
    vals = []
    def rec(o, path):
        if isinstance(o, dict):
            for k, v in o.items(): rec(v, path + [str(k).lower()])
        elif isinstance(o, (int, float)) and any("top" in x and "1" in x and "5" not in x for x in path):
            vals.append((path, o))
    rec(p, [])
    if not vals:
        return None
    path, v = vals[0]
    if any("error" in x for x in path) or (v < 50 and not any("acc" in x for x in path)):
        v = 100 - v
    return round(v, 2)


TEMPLATES = ["I need an image classification model from Torch Hub with at least {t}% top-1 accuracy on ImageNet.",
             "Which pretrained ImageNet classifier on Torch Hub reaches a top-1 accuracy of {t}% or more?",
             "Find me a Torch Hub image classification API whose ImageNet top-1 accuracy is no lower than {t}%."]


def build_questions(db):
    acc = {i: top1(d) for i, d in enumerate(db)}
    accs = [a for a in acc.values() if a is not None]
    qs = []
    for t in range(int(min(accs)) + 1, int(max(accs))):
        valid = {i for i, a in acc.items() if a is not None and a >= t}
        if 1 <= len(valid) <= 0.8 * len(accs):
            for k, tpl in enumerate(TEMPLATES):
                qs.append({"q": tpl.format(t=t), "t": t, "valid": sorted(valid), "tpl": k})
    return qs, acc


def extract_constraint(question):
    r = requests.post(f"{OLLAMA}/api/chat", json={"model": MODEL, "stream": False, **chat_extras(), "format": "json",
        "messages": [{"role": "user", "content": 'Extract the numeric constraint from this request as JSON {"min_top1_accuracy": <number or null>}. Request: ' + question}],
        "options": {"temperature": 0, "seed": 0}}, timeout=300)
    try:
        v = json.loads(r.json()["message"]["content"]).get("min_top1_accuracy")
        return float(v) if v is not None else None
    except Exception:
        return None


def run(mode, limit=None):
    db, _ = load_hub("torchhub")
    scorer = TorchScorer(db)
    qs, acc = build_questions(db)
    ret = Dense(db) if mode != "plain" else None
    out = os.path.join(out_dir(), f"constraint_{mode}.jsonl")
    done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) else set()
    f = open(out, "a"); t0 = time.time()
    for i, q in enumerate(qs[:limit]):
        if i in done:
            continue
        t_hat = None
        if mode == "plain":
            docs = []
        elif mode == "retr":
            docs = [db[j] for j in rank(ret, q["q"])[:K]]
        else:
            t_hat = extract_constraint(q["q"]) if mode == "prefilter" else float(q["t"])
            allowed = [j for j, a in acc.items() if a is not None and (t_hat is None or a >= t_hat)]
            order = [j for j in rank(ret, q["q"]) if j in set(allowed)]
            docs = [db[j] for j in order[:K]]
        text = generate(build_prompt(q["q"], docs))
        call = extract_call(text)
        m = scorer.match(call)
        rec = {"i": i, "t": q["t"], "t_hat": t_hat, "call": call, "matched": m,
               "valid": bool(set(m) & set(q["valid"])), "halluc": call is not None and not m, "format_fail": call is None,
               "violates": bool(m) and not (set(m) & set(q["valid"]))}
        f.write(json.dumps(rec) + "\n"); f.flush()
    f.close()
    rows = [json.loads(l) for l in open(out)]; n = len(rows)
    s = {"mode": mode, "n": n, "valid": round(sum(r["valid"] for r in rows) / n, 3), "violates": round(sum(r["violates"] for r in rows) / n, 3),
         "halluc": round(sum(r["halluc"] for r in rows) / n, 3), "format_fail": round(sum(r["format_fail"] for r in rows) / n, 3), "sec": round(time.time() - t0)}
    if mode == "prefilter":
        s["extraction_acc"] = round(sum(r["t_hat"] is not None and abs(r["t_hat"] - r["t"]) < 1e-6 for r in rows) / n, 3)
    report(s, out)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
