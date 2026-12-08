"""Experiment A2: conflicting documentation. The prompt contains BOTH the original (stale) doc and the mutated (new) doc.
dated=1: the new doc carries last_updated 2025-06 and the stale one 2021-03. dated=0: no dates, so order/position is the only cue.
Usage: python drift_conflict.py <rename|move> <dated 0|1> <new_first|stale_first> [n]"""
import sys, json, os, random, time
from common import *
from run_llm import generate, build_prompt
from drift_eval import mutate, classify


def run(kind, dated, order, n=100):
    db, qs = load_hub("torchhub")
    rng = random.Random(0)
    pool = [i for i, q in enumerate(qs) if q["gold"] >= 0 and mutate(db[q["gold"]], kind, random.Random(0), db) is not None]
    sample = random.Random(1).sample(pool, min(n, len(pool)))
    out = os.path.join(out_dir(), f"conflict_{kind}_d{dated}_{order}.jsonl")
    done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) else set()
    f = open(out, "a"); t0 = time.time()
    for i in sample:
        if i in done:
            continue
        q = qs[i]
        new, repo, model, new_repo, new_model = mutate(db[q["gold"]], kind, rng, db)
        old = dict(db[q["gold"]])
        if dated:
            new = dict(new); new["last_updated"] = "2025-06"; old["last_updated"] = "2021-03"
        docs = [new, old] if order == "new_first" else [old, new]
        text = generate(build_prompt(q["q"], docs))
        call = extract_call(text)
        f.write(json.dumps({"i": i, "outcome": classify(call, repo, model, new_repo, new_model, kind), "call": call}) + "\n"); f.flush()
    f.close()
    rows = [json.loads(l) for l in open(out)]; N = len(rows); c = {}
    for r in rows:
        c[r["outcome"]] = c.get(r["outcome"], 0) + 1
    report({"conflict": kind, "dated": dated, "order": order, "n": N, **{k: round(v / N, 3) for k, v in sorted(c.items())}, "sec": round(time.time() - t0)}, out)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 100)
