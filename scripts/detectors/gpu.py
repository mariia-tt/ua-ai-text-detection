"""Run the final detector stages sequentially on one CUDA GPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from scripts.data.external import ROOT, benchmark_splits

ENCODERS = {
    "xlmr": "FacebookAI/xlm-roberta-base",
    "ukr_roberta": "youscan/ukr-roberta-base",
    "mdeberta": "microsoft/mdeberta-v3-base",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["encoders", "lodo", "zeroshot", "pretrained", "all"])
    parser.add_argument("--encoder", choices=ENCODERS, help="Run just this encoder in the encoders stage")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="fp16")
    parser.add_argument("--max-len", type=int, default=384, help="Encoder token budget")
    parser.add_argument("--zero-shot-max-len", type=int, default=512)
    parser.add_argument("--observer-cpu", action="store_true")
    parser.add_argument("--skip-extra", action="store_true", help="Skip human_extra at scoring time")
    parser.add_argument("--output", type=Path, default=ROOT / "results/final_local/gpu")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.encoder and args.stage != "encoders":
        parser.error("--encoder requires the encoders stage")
    output = args.output.resolve()
    env = dict(os.environ, DETECTION_RESULTS=str(output))
    if args.skip_extra:
        env["DETECTION_SKIP_EXTRA"] = "1"

    def run(script, *params):
        command = [sys.executable, "-m", f"scripts.{script}", *params]
        print(" ".join(command), flush=True)
        if not args.plan:
            subprocess.run(command, cwd=ROOT, env=env, check=True)

    def evaluate(names):
        run("evaluation.metrics", *(str(output / "preds" / f"{name}.jsonl") for name in names))

    def train(encoder, name, *extra):
        run("detectors.finetune_classifier", "--model", ENCODERS[encoder], "--name", name,
            "--epochs", "4", "--bs", "1", "--accum", "16", "--max_len", str(args.max_len),
            "--train_emb", "--grad_ckpt", "--device", "cuda", "--precision", args.precision, *extra)
        evaluate([name])

    if not args.plan:
        import torch
        if not torch.cuda.is_available():
            parser.error("This stage needs CUDA-enabled PyTorch and an NVIDIA GPU")
    if args.stage in ("encoders", "all"):
        for encoder in [args.encoder] if args.encoder else ENCODERS:
            train(encoder, f"final_{encoder}")
    if args.stage in ("lodo", "all"):
        base, _ = benchmark_splits()
        domains = {r["domain"] for r in base["test"]}
        for domain in sorted(domains):
            train("xlmr", f"final_xlmr_lodo_{domain}", "--train_domains",
                  ",".join(sorted(domains - {domain})), "--test_domain", domain, "--no-save")
    if args.stage in ("zeroshot", "all"):
        tag = "final_qwen2.5-1.5b"
        extra = ["--observer-device", "cpu"] if args.observer_cpu else []
        run("detectors.zeroshot_lm", "--base", "Qwen/Qwen2.5-1.5B", "--inst", "Qwen/Qwen2.5-1.5B-Instruct",
            "--tag", tag, "--max-len", str(args.zero_shot_max_len), "--device", "cuda", *extra)
        evaluate([f"binoculars_{tag}", f"fastdetectgpt_{tag}", f"fastdetectgpt_{tag}_instref", f"logppl_{tag}"])
    if args.stage in ("pretrained", "all"):
        name = "final_roberta_gpt2"
        run("detectors.hf_classifier", "--model", "openai-community/roberta-base-openai-detector",
            "--name", name, "--ai-index", "0")
        evaluate([name])


if __name__ == "__main__":
    main()
