"""Run the remaining heavy detectors ONE AT A TIME with a hard memory cap (default 5 GB).

- PYTORCH_MPS_HIGH_WATERMARK_RATIO caps the MPS allocator (OOM error instead of system swap-death).
- A watchdog polls the real macOS footprint (`footprint -p`, includes Metal/MPS memory) of the job's
  process tree every 3 s and kills the job if it exceeds the cap. Then the next job starts.
Usage: .venv/bin/python -I scripts/run_limited.py [--cap-gb 5] [--only name1,name2]
Log: results/analysis/run_limited.log
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
D = "scripts/detectors/"
JOBS = [
    ("zeroshot_qwen", [D + "zeroshot_lm.py", "--base", "Qwen/Qwen2.5-0.5B", "--inst", "Qwen/Qwen2.5-0.5B-Instruct",
                       "--tag", "qwen2.5-0.5b", "--dtype", "float16"],
     ["binoculars_qwen2.5-0.5b", "fastdetectgpt_qwen2.5-0.5b", "fastdetectgpt_qwen2.5-0.5b_instref", "logppl_qwen2.5-0.5b"]),
    ("hf_bibbbu", [D + "hf_classifier.py", "--model", "bibbbu/multilingual-ai-human-detector_xlm-roberta-base",
                   "--name", "hf_bibbbu_xlmr", "--ai-index", "1", "--bs", "4"], ["hf_bibbbu_xlmr"]),
    ("hf_chatgpt_en", [D + "hf_classifier.py", "--model", "Hello-SimpleAI/chatgpt-detector-roberta",
                       "--name", "hf_chatgpt_roberta_en", "--ai-index", "1", "--bs", "4"], ["hf_chatgpt_roberta_en"]),
    # embeddings frozen (no --train_emb): full XLM-R training needs ~5+ GB with Adam states
    ("xlmr_base", [D + "finetune_classifier.py", "--model", "FacebookAI/xlm-roberta-base", "--name", "xlmr_base",
                   "--epochs", "4", "--bs", "4", "--accum", "4", "--grad_ckpt"], ["xlmr_base"]),
    # scoring only, from the best checkpoint saved during training (used when training was stopped by the cap)
    ("xlmr_base_infer", [D + "finetune_classifier.py", "--model", "FacebookAI/xlm-roberta-base", "--name", "xlmr_base",
                         "--bs", "4", "--max_len", "512", "--infer_from", "models/xlmr_base_best_trainable.pt"],
     ["xlmr_base"]),
    ("ukr_roberta_base_infer", [D + "finetune_classifier.py", "--model", "youscan/ukr-roberta-base", "--name",
                                "ukr_roberta_base", "--bs", "4", "--max_len", "512",
                                "--infer_from", "models/ukr_roberta_base_ep1_backup.pt"], ["ukr_roberta_base"]),
    ("ukr_roberta_base", [D + "finetune_classifier.py", "--model", "youscan/ukr-roberta-base", "--name",
                          "ukr_roberta_base", "--epochs", "4", "--bs", "4", "--accum", "4", "--grad_ckpt",
                          "--device", "cpu"],
     ["ukr_roberta_base"]),  # embeddings frozen too (full training OOMs at 5 GB); same setup as xlmr_base
    # --- MamayLM texts (run with DETECTION_DIR=data/final/detection_mamay): models trained on Claude only
    ("zeroshot_qwen_mamay", [D + "zeroshot_lm.py", "--base", "Qwen/Qwen2.5-0.5B", "--inst", "Qwen/Qwen2.5-0.5B-Instruct",
                             "--tag", "qwen2.5-0.5b_mamay", "--dtype", "float16"], []),
    ("hf_bibbbu_mamay", [D + "hf_classifier.py", "--model", "bibbbu/multilingual-ai-human-detector_xlm-roberta-base",
                         "--name", "hf_bibbbu_xlmr_mamay", "--ai-index", "1", "--bs", "4"], []),
    ("xlmr_base_mamay", [D + "finetune_classifier.py", "--model", "FacebookAI/xlm-roberta-base", "--name",
                         "xlmr_base_mamay", "--bs", "4", "--infer_from", "models/xlmr_base_best_trainable.pt"], []),
    ("ukr_roberta_base_mamay", [D + "finetune_classifier.py", "--model", "youscan/ukr-roberta-base", "--name",
                                "ukr_roberta_base_mamay", "--bs", "4", "--infer_from",
                                "models/ukr_roberta_base_ep1_backup.pt"], []),
]
UNIT = {"B": 1 / 2**20, "KB": 1 / 1024, "MB": 1, "GB": 1024}


def footprint_mb(pid):
    try:
        out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"Footprint:\s*([\d.]+)\s*(B|KB|MB|GB)", out)
        if m:
            return float(m.group(1)) * UNIT[m.group(2)]
    except Exception:
        pass
    try:
        return psutil.Process(pid).memory_info().rss / 2**20
    except psutil.NoSuchProcess:
        return 0.0


def tree_mb(proc):
    try:
        pids = [proc.pid] + [c.pid for c in proc.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0.0
    return sum(footprint_mb(p) for p in pids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-gb", type=float, default=5.0)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    cap = a.cap_gb * 1024
    env = dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.30", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.2",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
    log = open(ROOT / "results" / "analysis" / "run_limited.log", "a", buffering=1)

    def say(*x):
        s = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(s, flush=True)
        log.write(s + "\n")

    only = set(a.only.split(",")) if a.only else None
    for name, args, preds in JOBS:
        if only and name not in only:
            continue
        say(f"=== START {name} (cap {a.cap_gb} GB)")
        t0, peak = time.time(), 0.0
        with open(ROOT / "results" / "analysis" / f"{name}_run.log", "w") as jl:
            p = subprocess.Popen([PY, "-I", *args], cwd=ROOT, env=env, stdout=jl, stderr=subprocess.STDOUT)
            proc = psutil.Process(p.pid)
            killed = False
            while p.poll() is None:
                mb = tree_mb(proc)
                peak = max(peak, mb)
                if mb > cap:
                    say(f"!!! {name}: {mb:.0f} MB > cap -> kill")
                    for c in proc.children(recursive=True):
                        c.kill()
                    p.kill()
                    killed = True
                    break
                time.sleep(3)
            p.wait()
        say(f"=== END {name}: rc={p.returncode} killed={killed} peak={peak:.0f} MB time={time.time()-t0:.0f}s")
        ok = [f"results/preds/{x}.jsonl" for x in preds if (ROOT / f"results/preds/{x}.jsonl").exists()]
        if p.returncode == 0 and ok:
            r = subprocess.run([PY, "-I", "scripts/metrics.py", *ok], cwd=ROOT, capture_output=True, text=True)
            say(f"metrics {name}: rc={r.returncode}\n{r.stdout[-3000:]}{r.stderr[-1500:]}")


if __name__ == "__main__":
    main()
