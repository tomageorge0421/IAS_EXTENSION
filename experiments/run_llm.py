"""Experiment B, part 2: end-to-end API-call generation on Torch Hub with a local model, per retrieval configuration.
Usage: python run_llm.py <retriever|none|oracle> <k> [limit]"""
import sys, json, time, os
from common import *

SYS = ("You are an assistant that answers with exactly one Python call to torch.hub.load(...) "
       "that loads the most suitable pretrained model from PyTorch Hub for the user's request. "
       "Reply with only the call, no explanation.")


def build_prompt(q, docs):
    p = q
    if docs:
        p += "\nUse this API documentation for reference:\n" + "\n".join(json.dumps(d) for d in docs)
    return p


def generate(prompt, system=SYS, qi=0):
    """qi = question index. Greedy runs use seed REP (0). Sampled runs use one seed per question (REP * 1000003 + qi), so that
    questions do not share the same random draws (fix of 2026-11-14, see LAB_NOTEBOOK.md)."""
    seed = REP if TEMP == 0 else REP * 1000003 + qi
    r = requests.post(f"{OLLAMA}/api/chat", json={"model": MODEL, "stream": False, **chat_extras(),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "options": {"temperature": TEMP, "seed": seed, "num_ctx": 8192, "num_predict": 160}}, timeout=900)
    r.raise_for_status()
    return r.json()["message"]["content"]


def run(name, k, limit=None, hub="torchhub"):
    db, qs = load_hub(hub)
    scorer = TorchScorer(db)
    ret = None if name in ("none", "oracle") else RETRIEVERS[name](db)
    out = os.path.join(out_dir(), f"llm_{hub}_{name}_k{k}.jsonl")
    done = {}
    if os.path.exists(out):
        done = {json.loads(l)["i"]: 1 for l in open(out)}
    f = open(out, "a")
    t0 = time.time()
    for i, q in enumerate(qs[:limit]):
        if i in done:
            continue
        if name == "none":
            docs = []
        elif name == "oracle":
            docs = [db[q["gold"]]]
        else:
            docs = [db[j] for j in rank(ret, q["q"])[:k]]
        text = generate(build_prompt(q["q"], docs), qi=i)
        call = extract_call(text)
        s = scorer.score(call, q["gold"], q["domain"])
        s.update({"i": i, "call": call, "raw": text, "doc_has_gold": q["gold"] in [db.index(d) for d in docs] if docs else None})
        f.write(json.dumps(s) + "\n"); f.flush()
    f.close()
    rows = [json.loads(l) for l in open(out)]
    n = len(rows)
    summ = {"config": f"{name}_k{k}", "n": n, "format_fail": round(sum(not r["parsed"] for r in rows) / n, 3),
            "halluc": round(sum(r["halluc"] for r in rows) / n, 3), "domain_acc": round(sum(r["domain_ok"] for r in rows) / n, 3),
            "exact_acc": round(sum(r["exact_ok"] for r in rows) / n, 3), "sec": round(time.time() - t0)}
    report(summ, out)
    return summ


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
