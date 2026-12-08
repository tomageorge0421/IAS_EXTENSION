"""Step 2 (P2): equivalence-aware metric (design v2).

Two APIs are placed in the same equivalence group when they are interchangeable for a typical request:
  R1  identical model handle that identifies a model (contains org/model or a URL), e.g. hub.load vs hub.KerasLayer of one URL;
      generic calls such as joblib.load('model.joblib') are NOT merged
  R3  same domain label AND same informative training dataset (e.g. all ImageNet classifiers), merged on top of R1/R2
  R2  same domain label AND documented `functionality` texts that are similar: complete-link clustering on content-word Jaccard >= tau
      (every pair in a cluster must be similar, so there is no chaining into giant groups). Direction-aware: "speech to text" is not
      "text to speech".
Uses only metadata fields domain, functionality and the call target. It does NOT use descriptions or any embedding, so it is independent
of the retrievers under evaluation. Alternatives for sensitivity: tau 1.0 (identical word sets), tau 0.34, handle only (= exact), domain only.
Known limit: it inherits label noise of the dataset's own `domain` field (notably TF Hub and HuggingFace)."""
import re, json, sys, collections
from common import *

STOP = set("a an the of for and or to in on with from using use based via by is are that this it its as at into model models api apis "
           "pretrained pre trained deep learning network networks neural load loading".split())


def stem(w):
    w = w.lower()
    if w.endswith("ies") and len(w) > 4: return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3: return w[:-1]
    return w


def words(x):
    if isinstance(x, list): x = " ".join(map(str, x))
    x = re.sub(r"(\w+)[\s-]to[\s-](\w+)", lambda m: m.group(1).lower() + "2" + m.group(2).lower(), str(x), flags=re.I)
    return frozenset(stem(w) for w in re.findall(r"[a-zA-Z0-9]+", x) if w.lower() not in STOP and len(w) > 1)


def handle(d):
    """Model handle: the quoted ids / URLs in the call (version-stripped repo, model name)."""
    return tuple(sorted(norm_repo(x) for x in re.findall(r"['\"]([^'\"]+)['\"]", d["api_call"]) if x not in ("pretrained", "True")))


GENERIC_DS = {"various", "n/a", "na", "none", "unknown", "not specified", "not provided", "not applicable", "multiple", "custom", "other", "", "null"}


def dataset(d):
    p = d.get("performance")
    if isinstance(p, list): p = p[0] if p else {}
    if not isinstance(p, dict): return None
    x = p.get("dataset")
    if isinstance(x, dict): x = x.get("name") or x.get("dataset")
    if isinstance(x, list): x = x[0] if x else None
    x = str(x).strip().lower() if x else ""
    return None if (x in GENERIC_DS or "distinct datasets" in x) else x


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


class UF:
    def __init__(self, n): self.p = list(range(n))
    def f(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def u(self, a, b): self.p[self.f(a)] = self.f(b)


def groups(db, tau=0.5, domain_only=False, use_dataset=True):
    n = len(db); uf = UF(n)
    by_handle = collections.defaultdict(list)
    for i, d in enumerate(db):
        h = handle(d)
        if any("/" in x for x in h): by_handle[h].append(i)                  # only handles that identify a model (org/model, URL)
    for v in by_handle.values():
        for j in v[1:]: uf.u(v[0], j)                                         # R1
    by_dom = collections.defaultdict(list)
    for i, d in enumerate(db): by_dom[d["domain"]].append(i)
    W = [words(d.get("functionality", "")) for d in db]
    for v in by_dom.values():
        if domain_only:
            for j in v[1:]: uf.u(v[0], j); continue
        clusters = []                                                         # R2: greedy complete-link, deterministic order
        for i in v:
            for c in clusters:
                if W[i] and all(jac(W[i], W[j]) >= tau for j in c):
                    c.append(i); uf.u(c[0], i); break
            else:
                clusters.append([i])
    if use_dataset and not domain_only:                                      # R3: same domain and same informative training dataset
        by_ds = collections.defaultdict(list)
        for i, d in enumerate(db):
            if dataset(d): by_ds[(d["domain"], dataset(d))].append(i)
        for v in by_ds.values():
            for j in v[1:]: uf.u(v[0], j)
    roots = {}
    return [roots.setdefault(uf.f(i), len(roots)) for i in range(n)]


VARIANTS = {"primary": dict(tau=0.5), "no_dataset": dict(tau=0.5, use_dataset=False), "identical_words": dict(tau=1.0, use_dataset=False), "handle_only": dict(tau=2.0, use_dataset=False), "domain_only": dict(domain_only=True)}


def describe(hub, db, g):
    sizes = collections.Counter(g)
    dist = sorted(sizes.values(), reverse=True)
    return {"hub": hub, "apis": len(db), "groups": len(sizes), "largest": dist[:5], "singletons": sum(1 for s in dist if s == 1),
            "domains": len({d["domain"] for d in db})}


if __name__ == "__main__":
    out = []
    review = ["# Equivalence groups: review sample (primary variant)\n"]
    for hub in HUBS:
        db, qs = load_hub(hub)
        for name, kw in VARIANTS.items():
            g = groups(db, **kw); r = describe(hub, db, g); r["variant"] = name; out.append(r)
            print(r)
        g = groups(db, **VARIANTS["primary"])
        members = collections.defaultdict(list)
        for i, gi in enumerate(g): members[gi].append(i)
        gold_groups = collections.Counter(g[q["gold"]] for q in qs if q["gold"] >= 0)
        review.append(f"\n## {hub}: {len(members)} groups over {len(db)} APIs; test gold items fall in {len(gold_groups)} groups\n")
        big = sorted(members.values(), key=len, reverse=True)[:6]
        mid = [v for v in members.values() if 2 <= len(v) <= 8]
        import random; random.Random(0).shuffle(mid)
        for title, sel in (("Largest groups", big), ("Random mid-size groups", mid[:10])):
            review.append(f"\n### {title}\n")
            for v in sel:
                d0 = db[v[0]]
                handles = sorted({" ".join(handle(db[i]))[-48:] for i in v})
                review.append(f"- **{len(v)} APIs**, domain *{d0['domain']}*, functionality: {sorted({str(db[i].get('functionality'))[:40] for i in v})[:4]}; names: {sorted({str(db[i]['api_name'])[:24] for i in v})[:5]}; handles: {handles[:4]}")
    json.dump(out, open(os.path.join(RES, "equiv_variants_summary.json"), "w"), indent=1)
    open(os.path.join(RES, "equiv_groups_review.md"), "w").write("\n".join(review))
