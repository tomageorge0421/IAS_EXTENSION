"""Experiment B, part 1: retrieval quality only (no LLM). Recall@k and MRR of each retriever on every hub."""
import json, sys, time
import numpy as np
from common import *

rows = []
for hub in ["torchhub", "tensorflowhub", "huggingface"]:
    db, qs = load_hub(hub)
    qs = [q for q in qs if q["gold"] >= 0]
    for name, cls in RETRIEVERS.items():
        t = time.time(); ret = cls(db)
        ranks = []; dranks = []
        for q in qs:
            order = rank(ret, q["q"])
            ranks.append(order.index(q["gold"]) + 1)
            dranks.append(next(j for j, i in enumerate(order) if db[i]["domain"] == q["domain"]) + 1)
        r = np.array(ranks); dr = np.array(dranks)
        row = {"hub": hub, "retriever": name, "n": len(qs), "R@1": (r <= 1).mean(), "R@3": (r <= 3).mean(), "R@5": (r <= 5).mean(), "R@10": (r <= 10).mean(), "MRR": (1.0 / r).mean(), "dom@1": (dr <= 1).mean(), "dom@3": (dr <= 3).mean(), "dom@5": (dr <= 5).mean(), "sec": round(time.time() - t, 1)}
        rows.append(row); row = {k: (round(float(v), 3) if not isinstance(v, (str, int)) else v) for k, v in row.items()}; print(row, flush=True)
json.dump(rows, open(os.path.join(RES, "retrieval_metrics.json"), "w"), indent=1)
