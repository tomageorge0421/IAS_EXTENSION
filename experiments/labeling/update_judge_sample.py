"""After the greedy parse fix (2026-11-14): recompute the judged-validity cells for the SAME 50 questions per hub and
list the (question, answered API) pairs that still need a label. Old key is kept as private/key_v1.json."""
import json, random, os, sys, shutil
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import *
from generic_run import GenericScorer, ids
MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]; SETTINGS = ["none_k0", "bm25_paper_k1", "dense_k1"]
J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge"); KP = os.path.join(J, "private", "key.json")
if not os.path.exists(KP.replace("key.json", "key_v1.json")): shutil.copy(KP, KP.replace("key.json", "key_v1.json"))
K = json.load(open(KP)); p2id, old = K["pair_to_id"], K["cells"]; cells = {}; new = {}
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
            rr = {json.loads(l)["i"]: json.loads(l) for l in open(os.path.join(RES, "main", f"{m}_t0_r0", f"llm_{hub}_{s}.jsonl"))}
            for i in sample:
                r = rr[i]; mt = matched(r["call"])
                if not mt: v = "halluc"
                elif r["exact_ok"]: v = "exact"
                else:
                    v = f"{hub}|{i}|{mt[0]}"
                    if v not in p2id and v not in new:
                        d = db[mt[0]]
                        new[v] = {"hub": hub, "request": qs[i]["q"], "answer": {"api_call": d["api_call"], "api_name": d["api_name"], "domain": d["domain"], "functionality": d.get("functionality"),
                                  "description": str(d.get("description", ""))[:700], "performance": json.dumps(d.get("performance"))[:300]}}
                cells[f"{hub}|{m}|{s}|{i}"] = v
changed = [k for k in cells if cells[k] != old[k]]
n0 = len(p2id)
with open(os.path.join(J, "items_add.jsonl"), "w") as f:
    for n, pid in enumerate(sorted(new)):
        p2id[pid] = f"j{n0 + n:04d}"; f.write(json.dumps({"id": p2id[pid], **new[pid]}) + "\n")
json.dump({"pair_to_id": p2id, "cells": cells}, open(KP, "w"))
print("cells changed:", len(changed), "| new pairs to label:", len(new))
for k in changed: print(" ", k, ":", old[k][:40], "->", cells[k][:60], "(needs label)" if cells[k] in new else "")
