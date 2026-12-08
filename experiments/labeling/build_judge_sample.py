"""Amendment 1: build the judged-validity labelling set from Step 3 greedy outputs (see ANALYSIS_PLAN.md section 7)."""
import json, random, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import *
from run_llm import TorchScorer
from generic_run import GenericScorer, ids
MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]; SETTINGS = ["none_k0", "bm25_paper_k1", "dense_k1"]
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "judge"); os.makedirs(os.path.join(OUT, "private"), exist_ok=True)
items, key, cells = {}, {}, {}
for hub in HUBS:
    db, qs = load_hub(hub); sc = TorchScorer(db) if hub == "torchhub" else GenericScorer(db)
    def matched(call):
        if call is None: return []
        if hub == "torchhub": return sc.match(call)
        hit = ids(call) & sc.all
        return [i for i, s in enumerate(sc.ids) if s & hit]
    rows = {(m, s): {json.loads(l)["i"]: json.loads(l) for l in open(os.path.join(RES, "main", f"{m}_t0_r0", f"llm_{hub}_{s}.jsonl"))} for m in MODELS for s in SETTINGS}
    common = sorted(set.intersection(*[set(v) for v in rows.values()]))
    sample = sorted(random.Random(0).sample(common, 50))
    for (m, s), rr in rows.items():
        for i in sample:
            r = rr[i]; mt = matched(r["call"])
            if not mt: verdict = "halluc"
            elif r["exact_ok"]: verdict = "exact"
            else:
                pid = f"{hub}|{i}|{mt[0]}"; verdict = pid
                if pid not in items:
                    d = db[mt[0]]
                    items[pid] = {"hub": hub, "request": qs[i]["q"], "answer": {"api_call": d["api_call"], "api_name": d["api_name"], "domain": d["domain"], "functionality": d.get("functionality"),
                                  "description": str(d.get("description", ""))[:700], "performance": json.dumps(d.get("performance"))[:300]}}
            cells[f"{hub}|{m}|{s}|{i}"] = verdict
order = list(items); random.Random(1).shuffle(order)
with open(os.path.join(OUT, "items.jsonl"), "w") as f:
    for n, pid in enumerate(order):
        key[pid] = f"j{n:04d}"; f.write(json.dumps({"id": key[pid], **items[pid]}) + "\n")
json.dump({"pair_to_id": key, "cells": cells}, open(os.path.join(OUT, "private", "key.json"), "w"))
print("unique pairs to label:", len(order), "| cells:", len(cells), "| halluc:", sum(v == "halluc" for v in cells.values()), "exact:", sum(v == "exact" for v in cells.values()))
