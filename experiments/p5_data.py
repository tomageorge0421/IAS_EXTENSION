"""Step 7 (P5): build the three training variants (ANALYSIS_PLAN.md section 10). Needs Ollama (query embeddings for V2).
Output: p5_data/{v0_none,v1_oracle,v2_dense}/{train,valid}.jsonl (mlx-lm chat format) and p5_data/meta.json."""
import json, os, re, random, sys
from common import *
from run_llm import SYS, build_prompt
from generic_run import SYSTEMS, ids
MODEL_HF = "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit"
SYS_ALL = {"torchhub": SYS, **SYSTEMS}
TRAIN_F = {"torchhub": "torchhub_train.json", "tensorflowhub": "tensorflow_train.json", "huggingface": "huggingface_train.json"}
QUOTA = {"torchhub": (800, 50), "tensorflowhub": (1100, 50), "huggingface": (1100, 50)}
MAXLEN = 2048
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "p5_data")


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def question_of(code):
    m = re.search(r"###Instruction:\s*(.*?)\s*###Output", code, re.S) or re.search(r"'Instruction':\s*(.*?),\s*'Output':", code, re.S)
    return m.group(1).strip() if m else None


def same(hub, a, b):
    return th_key(a) == th_key(b) if hub == "torchhub" else bool(ids(a) & ids(b))


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_HF)
    VAR = ["v0_none", "v1_oracle", "v2_dense"]; data = {v: {"train": [], "valid": []} for v in VAR}; meta = {"hubs": {}}
    for hub in HUBS:
        db, evq = load_hub(hub); idx = {}
        for i, d in enumerate(db): idx.setdefault(d["api_call"], i)
        evset = {norm(q["q"]) for q in evq}
        rows = [json.loads(l) for l in open(os.path.join(DATA, "apibench", TRAIN_F[hub]))]
        pool, st = [], {"train_rows": len(rows), "no_question": 0, "not_in_db": 0, "same_text_as_eval": 0}
        for r in rows:
            q = question_of(r["code"])
            if not q: st["no_question"] += 1; continue
            g = idx.get(r["api_call"], -1)
            if g < 0: st["not_in_db"] += 1; continue
            if norm(q) in evset: st["same_text_as_eval"] += 1; continue
            pool.append({"q": q, "gold": g, "target": r["api_call"]})
        random.Random(5).shuffle(pool)
        nt, nv = QUOTA[hub]; ret = Dense(db); keep, dropped = [], 0
        for ex in pool:
            if len(keep) >= nt + nv: break
            top = rank(ret, ex["q"])[0]; ex["dense_top"] = top
            texts = {"v0_none": build_prompt(ex["q"], []), "v1_oracle": build_prompt(ex["q"], [db[ex["gold"]]]), "v2_dense": build_prompt(ex["q"], [db[top]])}
            L = max(len(tok(tok.apply_chat_template([{"role": "system", "content": SYS_ALL[hub]}, {"role": "user", "content": t}, {"role": "assistant", "content": ex["target"]}], tokenize=False))["input_ids"]) for t in texts.values())
            if L > MAXLEN: dropped += 1; continue
            ex["texts"] = texts; keep.append(ex)
        for k, ex in enumerate(keep):
            part = "valid" if k < nv else "train"
            for v in VAR:
                data[v][part].append({"messages": [{"role": "system", "content": SYS_ALL[hub]}, {"role": "user", "content": ex["texts"][v]}, {"role": "assistant", "content": ex["target"]}]})
        tr = keep[nv:]
        meta["hubs"][hub] = {**st, "usable_pool": len(pool), "dropped_too_long": dropped, "train": len(tr), "valid": min(nv, len(keep)),
                             "dense_top1_is_gold_record": round(sum(e["dense_top"] == e["gold"] for e in tr) / max(1, len(tr)), 3),
                             "dense_top1_same_api": round(sum(same(hub, db[e["dense_top"]]["api_call"], e["target"]) for e in tr) / max(1, len(tr)), 3)}
        print(hub, meta["hubs"][hub], flush=True)
    for v in VAR:
        os.makedirs(os.path.join(OUT, v), exist_ok=True)
        for part in ("train", "valid"):
            rows = data[v][part]; r = random.Random(6); r.shuffle(rows)  # same order in every variant
            with open(os.path.join(OUT, v, part + ".jsonl"), "w") as f:
                for x in rows: f.write(json.dumps(x) + "\n")
    meta["n_train"], meta["n_valid"] = len(data["v0_none"]["train"]), len(data["v0_none"]["valid"])
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1); print(meta["n_train"], meta["n_valid"])


if __name__ == "__main__":
    main()
