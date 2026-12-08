"""Step 7 (P5): resumable LoRA training of one variant (ANALYSIS_PLAN.md section 10). Usage: python p5_train.py <v0_none|v1_oracle|v2_dense>
Segments: a restart continues from the latest checkpoint (adapter weights; the optimizer state is NOT saved by mlx-lm and restarts) on the
remaining examples. Final adapter: p5_models/<variant>/final/. Marker: p5_models/<variant>/DONE. Log: p5_models/<variant>/train.log."""
import sys, os, re, json, glob, shutil, subprocess
H = os.path.dirname(os.path.abspath(__file__)); v = sys.argv[1]; D = os.path.join(H, "p5_models", v); os.makedirs(D, exist_ok=True)
MODEL = "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit"; PY = os.path.join(H, "..", ".venv_mlx", "bin", "python")
if os.path.exists(os.path.join(D, "DONE")):
    print("already done"); sys.exit(0)
rows = open(os.path.join(H, "p5_data", v, "train.jsonl")).read().splitlines(); N = len(rows)
segs = sorted(glob.glob(os.path.join(D, "seg_*")), key=lambda p: int(p.split("_")[-1]))
best = (0, None)  # absolute iterations done, checkpoint path
for s in segs:
    off = int(s.split("_")[-1])
    for c in glob.glob(os.path.join(s, "*_adapters.safetensors")):
        k = off + int(os.path.basename(c).split("_")[0])
        if k > best[0]: best = (k, c)
done, ck = best
if done >= N - 0:
    pass
off = done; seg = os.path.join(D, f"seg_{off}"); data = os.path.join(D, f"data_{off}"); os.makedirs(seg, exist_ok=True); os.makedirs(data, exist_ok=True)
with open(os.path.join(data, "train.jsonl"), "w") as f: f.write("\n".join(rows[off:]) + "\n")
shutil.copy(os.path.join(H, "p5_data", v, "valid.jsonl"), os.path.join(data, "valid.jsonl"))
cmd = [PY, "-m", "mlx_lm", "lora", "--model", MODEL, "--train", "--data", data, "--adapter-path", seg, "--fine-tune-type", "lora", "--num-layers", "16",
       "--batch-size", "1", "--grad-accumulation-steps", "4", "--iters", str(N - off), "--learning-rate", "1e-4", "--mask-prompt", "--max-seq-length", "2048",
       "--steps-per-report", "50", "--steps-per-eval", "250", "--val-batches", "150", "--save-every", "100", "--seed", "0"]
if ck: cmd += ["--resume-adapter-file", ck]
with open(os.path.join(D, "train.log"), "a") as lg:
    lg.write(f"\n=== segment start: {off}/{N} examples done, resume={ck}\n"); lg.flush()
    rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT)
if rc != 0: sys.exit(rc)
fin = os.path.join(D, "final"); os.makedirs(fin, exist_ok=True)
for fn in ("adapters.safetensors", "adapter_config.json"): shutil.copy(os.path.join(seg, fn), os.path.join(fin, fn))
txt = re.sub(r"\x1b\[[0-9;]*m", "", open(os.path.join(D, "train.log")).read())
val = [(int(a), float(b)) for a, b in re.findall(r"^\s*(\d+)\s+val\s+([\d.]+)", txt, re.M)]; trn = [(int(a), float(b)) for a, b in re.findall(r"^\s*(\d+)\s+([\d.]+)\s+[▼▲ ]*\s+[\d.]+\s+[\d.]+k", txt, re.M)]
json.dump({"variant": v, "n_train": N, "val_loss": val, "train_loss": trn}, open(os.path.join(D, "train_summary.json"), "w"), indent=1)
open(os.path.join(D, "DONE"), "w").write("ok\n"); print("trained", v, val[:1], val[-1:])
