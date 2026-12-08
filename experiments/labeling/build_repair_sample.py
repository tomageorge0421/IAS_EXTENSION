"""Step 4: judged-validity cells AFTER cand_q repair, for the SAME 50 questions per hub as Step 3.
Unflagged answers keep their Step 3 cell; flagged answers take the repaired call. New (question, API) pairs that
have no label yet go to judge/items_repair.jsonl; key in judge/private/key_repair.json. Step 3 key is not modified."""
import json, random, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import *
from generic_run import GenericScorer, ids
ARM = "cand_q"
MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]; SETTINGS = ["none_k0", "bm25_paper_k1", "dense_k1"]
J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge")
K = json.load(open(os.path.join(J, "private", "key.json"))); p2id, old = dict(K["pair_to_id"]), K["cells"]; cells = {}; new = {}; nrep = 0
for hub in HUBS:
    db, qs = load_hub(hub); sc = TorchScorer(db) if hub == "torchhub" else GenericScorer(db)
    def matched(call):
        if call is None: return []
        if hub == "torchhub": return sc.match(call)
        hit = ids(call) & sc.all
        return [i for i, s in enumerate(sc.ids) if s & hit]
    sample = sorted({int(k.split("|")[3]) for k in old if k.startswith(hub + "|")})
    for m in MODELS:
        for s in SETTINGS:
            rep = {json.loads(l)["i"]: json.loads(l) for l in open(os.path.join(RES, "main", f"{m}_t0_r0", f"repair_{ARM}_{hub}_{s}.jsonl"))}
            for i in sample:
                k = f"{hub}|{m}|{s}|{i}"
                if i not in rep: cells[k] = old[k]; continue
                assert old[k] == "halluc", (k, old[k])
                nrep += 1; r = rep[i]; mt = matched(r["call"])
                if not mt: v = "halluc"
                elif r["exact_ok"]: v = "exact"
                else:
                    v = f"{hub}|{i}|{mt[0]}"
                    if v not in p2id and v not in new:
                        d = db[mt[0]]
                        new[v] = {"hub": hub, "request": qs[i]["q"], "answer": {"api_call": d["api_call"], "api_name": d["api_name"], "domain": d["domain"], "functionality": d.get("functionality"),
                                  "description": str(d.get("description", ""))[:700], "performance": json.dumps(d.get("performance"))[:300]}}
                cells[k] = v
n0 = len(p2id); order = sorted(new); random.Random(4).shuffle(order)
with open(os.path.join(J, "items_repair.jsonl"), "w") as f:
    for n, pid in enumerate(order):
        p2id[pid] = f"j{n0 + n:04d}"; f.write(json.dumps({"id": p2id[pid], **new[pid]}) + "\n")
json.dump({"arm": ARM, "pair_to_id": p2id, "cells": cells, "new_ids": [p2id[p] for p in order]}, open(os.path.join(J, "private", "key_repair.json"), "w"))
import collections
c = collections.Counter("halluc" if v == "halluc" else "exact" if v == "exact" else "other" for k, v in cells.items() if old[k] == "halluc")
print("cells:", len(cells), "| repaired cells in sample:", nrep, dict(c), "| new pairs to label:", len(new), "| already labelled pairs reused:", sum(1 for k, v in cells.items() if old[k] == "halluc" and v in K["pair_to_id"]))
