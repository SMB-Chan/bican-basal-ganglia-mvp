"""Generate pinned zenz candidates for every reading prefix of AJIMEE-Bench (one prefix per typed kana).

Each prefix of the katakana reading stands for the state of live conversion after that kana is typed.
Candidates come from the same prompt, beam search and exact rescoring as prepare_candidates.py.
Needs torch + transformers (selection/requirements-lm.txt); the basal ganglia runs only read the JSON.
"""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

from selection.prepare_candidates import (BENCH_COMMIT, BENCH_FILE, BENCH_SHA256, BOS_ID, END_ID, MODEL, REVISION,
                                          candidates_for)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("INDEX", "COUNT"),
                        help="process items with number %% COUNT == INDEX (for parallel runs)")
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    torch.set_num_threads(1)
    path = args.bench / BENCH_FILE
    if hashlib.sha256(path.read_bytes()).hexdigest() != BENCH_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}")
    items = json.loads(path.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    index, count = args.shard
    rows = []
    for number, item in enumerate(items):
        if number % count != index:
            continue
        steps = []
        for length in range(1, len(item["input"]) + 1):
            prefix = {**item, "input": item["input"][:length]}
            steps.append([{"text": c["text"], "logprob": c["logprob"]}
                          for c in candidates_for(prefix, tok, model, torch, args.k, args.beams)])
        rows.append({"item": number, "index": item["index"], "steps": steps})
        print(f"item {number:>3}  {len(steps)} prefixes", flush=True)
    manifest = {"model": MODEL, "revision": REVISION, "benchmark_commit": BENCH_COMMIT, "benchmark_file": BENCH_FILE,
                "benchmark_sha256": BENCH_SHA256, "k": args.k, "beams": args.beams, "end_token_id": END_ID,
                "bos_token_id": BOS_ID, "shard": [index, count],
                "software": {"python": platform.python_version(), "torch": torch.__version__,
                             "transformers": version("transformers")},
                "license": "CC-BY-SA 4.0"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"manifest": manifest, "items": rows}, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
