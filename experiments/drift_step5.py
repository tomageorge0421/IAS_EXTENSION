"""Step 5 (P4): documentation drift and conflicting documentation on three hubs. Design: ANALYSIS_PLAN.md section 9.
Usage:
  python drift_step5.py single   <hub> <control|rename|move|swap|version|rename_hint> [limit] [--dry]
  python drift_step5.py conflict <hub> <rename|move> <dated 0|1> <new_first|stale_first|na> <none|instruction|keep_newest> [limit] [--dry]
Greedy only (GORILLA_TEMP=0, GORILLA_REP=0). Output: <out_dir()>/s5_single_<hub>_<mut>.jsonl and
s5_conflict_<hub>_<kind>_d<dated>_<order>_<strategy>.jsonl (one row per question: outcome, call, raw)."""
import sys, json, re, os, random, time
from common import *
from run_llm import generate, build_prompt
from generic_run import SYSTEMS, GenericScorer, ids, first_call_line
from drift_eval import mutate as torch_mutate, classify as torch_classify

NEW_OWNER = "acme-labs"
INSTR = "\nThe documents above may disagree with each other. If they do, rely on the document with the most recent last_updated date."
N_SINGLE_GENERIC, N_CONFLICT = 150, 100
OK_HF = re.compile(r"^[\w][\w.-]*/[\w][\w.-]*$")


def swap_ids(doc, old, new):
    """Replace every occurrence of the identifier `old` in the document. Returns (new_doc, n_replaced, n_old_left)."""
    pat = r"(?<![\w./-])%s(?![\w-])" % re.escape(old)
    d, n = re.subn(pat, new, json.dumps(doc))
    return json.loads(d), n, len(re.findall(pat, d))


def generic_id(db, hub, doc):
    s = sorted(ids(doc["api_call"]))
    if len(s) != 1:
        return None
    return s[0] if (hub == "tensorflowhub" and s[0].startswith("https://tfhub.dev/") or hub == "huggingface" and OK_HF.match(s[0])) else None


def new_identifier(hub, old, kind):
    if hub == "huggingface":
        org, name = old.split("/")
        return {"rename": f"{org}/{name}-v2", "move": f"{NEW_OWNER}/{name}"}.get(kind)
    host, pub, rest = re.match(r"(https://tfhub\.dev/)([^/]+)/(.+)$", old).groups(); parts = rest.split("/")
    if kind == "rename":
        k = max((j for j, p in enumerate(parts) if not p.isdigit()), default=None)
        if k is None:
            return None
        parts[k] += "_v2"
    elif kind == "move":
        pub = NEW_OWNER
    elif kind == "version":
        if not parts[-1].isdigit():
            return None
        parts[-1] = str(int(parts[-1]) + 1)
    else:
        return None
    return f"{host}{pub}/{'/'.join(parts)}"


def mutate_any(hub, db, qi, gold, kind):
    """Returns dict(doc, old, new, kind) or None. Torch Hub reuses the pilot mutation (per-question seed for `swap`)."""
    doc = db[gold]
    if hub == "torchhub":
        m = torch_mutate(doc, "rename" if kind == "rename_hint" else kind, random.Random(f"s5|{kind}|{qi}"), db)
        if m is None:
            return None
        nd, repo, model, nrepo, nmodel = m
        return {"doc": nd, "old": [repo, model], "new": [nrepo, nmodel], "kind": kind}
    old = generic_id(db, hub, doc)
    if old is None:
        return None
    if kind == "control":
        return {"doc": doc, "old": old, "new": old, "kind": kind}
    new = new_identifier(hub, old, "rename" if kind == "rename_hint" else kind)
    if new is None or new == old:
        return None
    nd, n, left = swap_ids(doc, old, new)
    return {"doc": nd, "old": old, "new": new, "kind": kind} if n >= 1 and left == 0 else None


def classify_any(hub, call, mut):
    if call is None:
        return "format_fail"
    base = "rename" if mut["kind"] == "rename_hint" else mut["kind"]
    if hub == "torchhub":
        return torch_classify(call, *mut["old"], *mut["new"], base)
    c = ids(call); has_new, has_old = mut["new"] in c, mut["old"] in c
    if mut["kind"] == "control":
        return "follow" if has_new else "mixed_or_other"
    return "follow" if has_new and not has_old else "stale" if has_old and not has_new else "mixed_or_other"


def question_sets(hub):
    """Returns (db, qs, base) where base = candidate question indices (Torch Hub: all with a gold API; others: the Step 3 sample of 300)."""
    db, qs = load_hub(hub)
    if hub == "torchhub":
        return db, qs, [i for i, q in enumerate(qs) if q["gold"] >= 0]
    sc = GenericScorer(db)
    pool = [(i, q) for i, q in enumerate(qs) if q["gold"] >= 0 and sc.ids[q["gold"]]]
    return db, qs, [i for i, _ in random.Random(0).sample(pool, 300)]


def single_items(hub, kind):
    db, qs, base = question_sets(hub)
    cand = base if hub == "torchhub" else base[:N_SINGLE_GENERIC]
    return db, qs, [(i, m) for i in cand if (m := mutate_any(hub, db, i, qs[i]["gold"], kind))]


def conflict_items(hub, kind):
    db, qs, base = question_sets(hub)
    pool = [i for i in base if all(mutate_any(hub, db, i, qs[i]["gold"], k) for k in ("rename", "move"))]
    sample = random.Random(1).sample(pool, min(N_CONFLICT, len(pool)))
    return db, qs, [(i, mutate_any(hub, db, i, qs[i]["gold"], kind)) for i in sample]


def ask(hub, prompt, qi):
    text = generate(prompt, SYSTEMS[hub], qi=qi) if hub != "torchhub" else generate(prompt, qi=qi)
    return text, (extract_call(text) if hub == "torchhub" else first_call_line(text))


def finish(out, head, t0):
    rows = [json.loads(l) for l in open(out)]; n = len(rows); c = {}
    for r in rows:
        c[r["outcome"]] = c.get(r["outcome"], 0) + 1
    report({**head, "n": n, **{k: round(v / n, 3) for k, v in sorted(c.items())}, "sec": round(time.time() - t0)}, out)


def run_single(hub, kind, limit=None, dry=False):
    assert TEMP == 0 and REP == 0
    db, qs, items = single_items(hub, kind); items = items[:limit]
    out = os.path.join(out_dir(), f"s5_single_{hub}_{kind}.jsonl")
    done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) and not dry else set()
    f = None if dry else open(out, "a"); t0 = time.time()
    for i, m in items:
        if i in done:
            continue
        q = qs[i]["q"] + (f" I used to load it as '{m['old'][1] if hub == 'torchhub' else m['old']}'." if kind == "rename_hint" else "")
        prompt = build_prompt(q, [m["doc"]])
        if dry:
            print(prompt[:1500], "\n-----"); continue
        text, call = ask(hub, prompt, i)
        f.write(json.dumps({"i": i, "outcome": classify_any(hub, call, m), "call": call, "raw": text, "old": m["old"], "new": m["new"]}) + "\n"); f.flush()
    if not dry:
        f.close(); finish(out, {"step5": "single", "hub": hub, "mutation": kind}, t0)


def run_conflict(hub, kind, dated, order, strategy, limit=None, dry=False):
    assert TEMP == 0 and REP == 0 and (strategy == "none" or dated == 1) and ((order == "na") == (strategy == "keep_newest"))
    db, qs, items = conflict_items(hub, kind); items = items[:limit]
    out = os.path.join(out_dir(), f"s5_conflict_{hub}_{kind}_d{dated}_{order}_{strategy}.jsonl")
    done = {json.loads(l)["i"] for l in open(out)} if os.path.exists(out) and not dry else set()
    f = None if dry else open(out, "a"); t0 = time.time()
    for i, m in items:
        if i in done:
            continue
        new, old = dict(m["doc"]), dict(db[qs[i]["gold"]])
        if dated:
            new["last_updated"], old["last_updated"] = "2025-06", "2021-03"
        docs = [new] if strategy == "keep_newest" else [new, old] if order == "new_first" else [old, new]
        prompt = build_prompt(qs[i]["q"], docs) + (INSTR if strategy == "instruction" else "")
        if dry:
            print(prompt[:2500], "\n-----"); continue
        text, call = ask(hub, prompt, i)
        f.write(json.dumps({"i": i, "outcome": classify_any(hub, call, m), "call": call, "raw": text}) + "\n"); f.flush()
    if not dry:
        f.close(); finish(out, {"step5": "conflict", "hub": hub, "kind": kind, "dated": dated, "order": order, "strategy": strategy}, t0)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--dry"]; dry = "--dry" in sys.argv
    if a[0] == "single":
        run_single(a[1], a[2], int(a[3]) if len(a) > 3 else None, dry)
    else:
        run_conflict(a[1], a[2], int(a[3]), a[4], a[5], int(a[6]) if len(a) > 6 else None, dry)
