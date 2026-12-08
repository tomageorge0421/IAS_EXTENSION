"""Step 6: figures for the paper and the deck, drawn only from the stored analysis files (no model calls).
Usage: python step6_figures.py   -> figures/*.png (200 dpi) and figures/*.pdf"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, "results"); FIG = os.path.join(H, "figures"); os.makedirs(FIG, exist_ok=True)
J = lambda n: json.load(open(os.path.join(RES, n))) if os.path.exists(os.path.join(RES, n)) else None
S3, J3, S4, J4, S5 = J("step3_analysis.json"), J("step3_judged_validity.json"), J("step4_analysis.json"), J("step4_judged_validity.json"), J("step5_analysis.json")
HUBS = ["torchhub", "tensorflowhub", "huggingface"]; HUB_T = {"torchhub": "Torch Hub", "tensorflowhub": "TensorFlow Hub", "huggingface": "HuggingFace"}
MODELS = ["qwen2.5-coder-7b", "llama3.1-8b", "qwen3-8b"]; MOD_T = {"qwen2.5-coder-7b": "Qwen2.5-Coder 7B", "llama3.1-8b": "Llama 3.1 8B", "qwen3-8b": "Qwen3 8B"}
COL = {"qwen2.5-coder-7b": "#4C78A8", "llama3.1-8b": "#E58606", "qwen3-8b": "#5BA053"}
SET_T = {"none_k0": "no docs", "bm25_paper_k1": "paper BM25", "dense_k1": "dense", "oracle_k1": "oracle"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold"})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight"); fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight"); plt.close(fig)


def grouped(ax, groups, series, get, colors, width=0.8, labels=None, ylim=None):
    """groups: x categories; series: bars within group; get(group, series) -> (value, lo, hi) or None."""
    n = len(series); w = width / n; x = np.arange(len(groups))
    for k, s in enumerate(series):
        vals = [get(g, s) for g in groups]
        v = np.array([a[0] if a else np.nan for a in vals]); lo = np.array([a[0] - a[1] if a else 0 for a in vals]); hi = np.array([a[2] - a[0] if a else 0 for a in vals])
        ax.bar(x + (k - (n - 1) / 2) * w, v, w * 0.92, color=colors[s], label=(labels or {}).get(s, s), yerr=[lo, hi], error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": "#333333"})
    ax.set_xticks(x); ax.set_xticklabels([(labels or {}).get(g, g) if False else g for g in groups])
    if ylim: ax.set_ylim(*ylim)


# ---------------------------------------------------------------- Figure 1: main grid (Step 3)
if S3:
    fig, axs = plt.subplots(3, 3, figsize=(10.5, 8.2), sharey="row")
    rows = [("halluc", "Hallucination (%)", (0, 100)), ("domain", "Domain accuracy (%)", (0, 105)), ("exact", "Exact match (%)", (0, 105))]
    sets = ["none_k0", "bm25_paper_k1", "dense_k1", "oracle_k1"]
    for r, (met, yl, lim) in enumerate(rows):
        for c, hub in enumerate(HUBS):
            ax = axs[r, c]
            grouped(ax, [SET_T[s] for s in sets], MODELS, lambda g, m: S3["greedy"][f"{hub}|{m}|{[k for k, v in SET_T.items() if v == g][0]}"][met], COL, ylim=lim)
            if met == "domain": ax.axhline(S3["baselines"][hub]["constant_domain"], color="#444", lw=1, ls="--")
            if met == "exact": ax.axhline(S3["baselines"][hub]["constant_exact"], color="#444", lw=1, ls="--")
            if r == 0: ax.set_title(HUB_T[hub])
            if c == 0: ax.set_ylabel(yl)
    from matplotlib.lines import Line2D
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h + [Line2D([0], [0], color="#444", lw=1, ls="--")], [MOD_T[m] for m in MODELS] + ["constant-answer baseline (always the commonest domain / API)"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, "fig1_main_grid")

# ---------------------------------------------------------------- Figure 2: judged validity (Step 3a)
if J3:
    fig, axs = plt.subplots(1, 4, figsize=(11.5, 3.2), sharey=True)
    sets = ["none_k0", "bm25_paper_k1", "dense_k1"]
    for c, hub in enumerate(HUBS + ["pooled"]):
        ax = axs[c]
        key = (lambda m, s: J3["both_ge1"]["pooled_over_hubs"][f"{m}|{s}"]) if hub == "pooled" else (lambda m, s: J3["both_ge1"]["rates"][f"{hub}|{m}|{s}"])
        grouped(ax, [SET_T[s] for s in sets], MODELS, lambda g, m: key(m, [k for k, v in SET_T.items() if v == g][0]), COL, ylim=(0, 105))
        ax.set_title("All three hubs" if hub == "pooled" else HUB_T[hub])
        if c == 0: ax.set_ylabel("LLM-judged valid answers (%)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, [MOD_T[m] for m in MODELS], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06)); fig.tight_layout(); save(fig, "fig2_judged_validity")

# ---------------------------------------------------------------- Figure 3: verify-and-repair, no-docs setting (Step 4)
if S4:
    ARM_T = {"before": "before repair", "retry": "retry only", "cand_c": "candidates from flagged call", "cand_q": "candidates from question"}
    ARM_C = {"before": "#9a9a9a", "retry": "#c9b458", "cand_c": "#d98a6c", "cand_q": "#2a6f97"}
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.8), sharey="row")
    for r, (met, yl, lim) in enumerate([("halluc", "Hallucination (%)", (0, 100)), ("domain", "Domain accuracy (%)", (0, 105))]):
        for c, hub in enumerate(HUBS):
            def get(m, a):
                d = S4["before_after"][f"{hub}|{[k for k, v in MOD_T.items() if v == m][0]}|none_k0|cand_q"][met]
                return d["before"] if a == "before" else S4["before_after"][f"{hub}|{[k for k, v in MOD_T.items() if v == m][0]}|none_k0|{a}"][met]["after"]
            grouped(axs[r, c], [MOD_T[m] for m in MODELS], ["before", "retry", "cand_c", "cand_q"], get, ARM_C, ylim=lim, labels=ARM_T)
            axs[r, c].tick_params(axis="x", labelsize=7.5)
            if r == 0: axs[r, c].set_title(HUB_T[hub] + " (no documents)")
            if c == 0: axs[r, c].set_ylabel(yl)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, [ARM_T[a] for a in ["before", "retry", "cand_c", "cand_q"]], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, "fig3_repair_nodocs")

# ---------------------------------------------------------------- Figure 4: judged validity after repair (Step 4a)
if J4:
    VC = {"none": "#9a9a9a", "none_r": "#2a6f97", "dense": "#d98a6c", "dense_r": "#8c3b1f"}
    VT = {"none": "no docs", "none_r": "no docs + repair", "dense": "dense top-1", "dense_r": "dense top-1 + repair"}
    fig, axs = plt.subplots(1, 4, figsize=(11.5, 3.3), sharey=True)
    for c, hub in enumerate(HUBS + ["pooled"]):
        def get(m, v):
            m = [k for k, x in MOD_T.items() if x == m][0]
            R = J4["both_ge1"]["pooled_over_hubs"] if hub == "pooled" else J4["both_ge1"]["rates"]
            k = (lambda s: f"{m}|{s}") if hub == "pooled" else (lambda s: f"{hub}|{m}|{s}")
            return {"none": R[k("none_k0")]["before"], "none_r": R[k("none_k0")]["after"], "dense": R[k("dense_k1")]["before"], "dense_r": R[k("dense_k1")]["after"]}[v]
        grouped(axs[c], [MOD_T[m] for m in MODELS], ["none", "none_r", "dense", "dense_r"], get, VC, ylim=(0, 105), labels=VT)
        axs[c].set_title("All three hubs" if hub == "pooled" else HUB_T[hub]); axs[c].tick_params(axis="x", labelsize=7)
        if c == 0: axs[c].set_ylabel("LLM-judged valid answers (%)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, [VT[k] for k in VC], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07)); fig.tight_layout(); save(fig, "fig4_repair_judged_validity")

# ---------------------------------------------------------------- Figure 5: context, paper Table 1 (zero-shot) next to this work
PAPER = {"GPT-3.5": {"torchhub": (48.38, 18.81), "huggingface": (16.81, 35.73), "tensorflowhub": (41.75, 47.88)},
         "GPT-4": {"torchhub": (38.70, 36.55), "huggingface": (19.80, 37.16), "tensorflowhub": (18.20, 78.65)},
         "Claude": {"torchhub": (18.81, 65.59), "huggingface": (6.19, 77.65), "tensorflowhub": (9.19, 88.46)},
         "Gorilla (fine-tuned)": {"torchhub": (59.13, 6.98), "huggingface": (71.68, 10.95), "tensorflowhub": (83.79, 5.40)}}
if S3:
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for c, hub in enumerate(HUBS):
        ax = axs[c]; names = list(PAPER) + [MOD_T[m] + " (this work)" for m in MODELS]
        hall = [PAPER[p][hub][1] for p in PAPER] + [S3["greedy"][f"{hub}|{m}|none_k0"]["halluc"][0] for m in MODELS]
        colors = ["#b8b8b8"] * 3 + ["#6b6b6b"] + [COL[m] for m in MODELS]
        ax.barh(range(len(names)), hall, color=colors); ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7.5); ax.invert_yaxis(); ax.set_xlim(0, 100)
        for i, v in enumerate(hall): ax.text(v + 1, i, f"{v:.0f}", va="center", fontsize=7.5)
        ax.set_title(HUB_T[hub]); ax.set_xlabel("Hallucination, no documents (%)"); ax.grid(axis="y", visible=False)
    fig.text(0.5, -0.04, "Context only: the paper's rows are its Table 1 (own prompts, AST scorer, own test split); this work's rows use local 7-8B models, a different scorer and different test items.", ha="center", fontsize=7.5, color="#444")
    fig.tight_layout(); save(fig, "fig5_paper_context")

# ---------------------------------------------------------------- Figure 6: drift and conflict (Step 5)
if S5 and any(k.startswith("torchhub|") for k in S5.get("conflict", {})):
    fig, axs = plt.subplots(2, 3, figsize=(10.8, 6.2), sharey=True)
    for c, hub in enumerate(HUBS):
        ax = axs[0, c]; muts = [m for m in ["control", "rename", "move", "swap", "version", "rename_hint"] if any(k.startswith(f"{hub}|") and k.endswith("|" + m) for k in S5["single"])]
        grouped(ax, muts, MODELS, lambda g, m: S5["single"].get(f"{hub}|{m}|{g}", {}).get("follow"), COL, ylim=(0, 105)); ax.set_title(HUB_T[hub] + ": one changed document")
        ax.tick_params(axis="x", labelsize=7.5)
        if c == 0: ax.set_ylabel("Follows the new documentation (%)")
        ax = axs[1, c]; cells = [("undated", 0, "new_first"), ("undated", 0, "stale_first"), ("dated", 1, "new_first"), ("dated", 1, "stale_first")]
        def get(g, m):
            for (n, d, o) in cells:
                if n + "\n" + ("new doc first" if o == "new_first" else "new doc last") == g:
                    return S5["conflict_avg"].get(f"{hub}|{m}|d{d}|{o}|none")
        grouped(ax, [n + "\n" + ("new doc first" if o == "new_first" else "new doc last") for (n, d, o) in cells], MODELS, get, COL, ylim=(0, 105)); ax.set_title(HUB_T[hub] + ": two conflicting documents")
        ax.tick_params(axis="x", labelsize=7.5)
        if c == 0: ax.set_ylabel("Follows the new documentation (%)")
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, [MOD_T[m] for m in MODELS], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01)); fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, "fig6_drift_conflict")
print("figures:", sorted(f for f in os.listdir(FIG) if f.endswith(".png")))
