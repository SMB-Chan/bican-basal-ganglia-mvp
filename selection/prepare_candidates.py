"""Generate pinned zenz kana-kanji candidates for AJIMEE-Bench (run once; needs torch + transformers).

The basal ganglia experiment never calls the language model. It reads the JSON written here:
for each benchmark item, the top-K distinct complete conversions from beam search, each rescored
by one exact forward pass as log P(candidate + end token | prompt).
"""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

MODEL = "Miwa-Keita/zenz-v3.1-small"
REVISION = "344612e331bf3ba752a9bfef6633c93c6b933ebb"
BENCH_COMMIT = "401666cd56d1a570c2021798b64b6da4396bfd45"
BENCH_FILE = "JWTD_v2/v1/evaluation_items.json"
BENCH_SHA256 = "e9eb668fd6aa14b1e26436f429b5550108af0a1dfd443b8cea0bcb3ab3028fca"
INPUT_TAG, OUTPUT_TAG, CONTEXT_TAG = "\uEE00", "\uEE01", "\uEE02"
# The checkpoint's config.json says eos=2, but the model emits "</s>" (id 3) after a conversion
# and the tokenizer maps "<s>" to id 2; generation therefore stops on id 3 and prompts start with id 2.
END_ID, BOS_ID, PAD_ID = 3, 2, 1


def prompt_text(item):
    # Same layout as azooKey's v3 candidate prompt: [context tag + last 40 chars] input tag, reading, output tag.
    context = item["context_text"][-40:]
    text = (CONTEXT_TAG + context if context else "") + INPUT_TAG + item["input"] + OUTPUT_TAG
    return text.replace(" ", "\u3000").replace("\n", "")


def candidates_for(item, tok, model, torch, k, beams):
    prompt = [BOS_ID] + tok(prompt_text(item)).input_ids
    x = torch.tensor([prompt])
    with torch.no_grad():
        out = model.generate(
            x, attention_mask=torch.ones_like(x), num_beams=beams, num_return_sequences=beams,
            max_new_tokens=len(item["input"]) + 16, do_sample=False, length_penalty=0.0,
            early_stopping=True, eos_token_id=END_ID, pad_token_id=PAD_ID,
        )
    texts = []
    for seq in out[:, len(prompt):].tolist():
        if END_ID not in seq:
            continue  # incomplete beam
        text = tok.decode(seq[:seq.index(END_ID)], skip_special_tokens=False)
        if text and text not in texts:
            texts.append(text)
    scored = []
    for text in texts:
        target = tok(text).input_ids + [END_ID]
        ids = torch.tensor([prompt + target])
        with torch.no_grad():
            logp = torch.log_softmax(model(ids).logits[0, len(prompt) - 1:-1].double(), dim=-1)
        total = float(logp[torch.arange(len(target)), torch.tensor(target)].sum())
        scored.append({"text": text, "logprob": total, "n_tokens": len(target),
                       "correct": text in item["expected_output"]})
    scored.sort(key=lambda c: -c["logprob"])
    return scored[:k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True, help="AJIMEE-Bench checkout at the pinned commit")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--beams", type=int, default=8)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    torch.set_num_threads(4)
    path = args.bench / BENCH_FILE
    if hashlib.sha256(path.read_bytes()).hexdigest() != BENCH_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}; check out commit {BENCH_COMMIT}")
    items = json.loads(path.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    rows = []
    for i, item in enumerate(items):
        cands = candidates_for(item, tok, model, torch, args.k, args.beams)
        rows.append({"index": item["index"], "has_context": bool(item["context_text"]), "input": item["input"],
                     "expected_output": item["expected_output"], "candidates": cands})
        print(f"{i + 1:>3}/{len(items)}  {len(cands)} candidates  top1 correct={cands[0]['correct'] if cands else None}",
              flush=True)
    manifest = {
        "model": MODEL, "revision": REVISION, "benchmark": "azooKey/AJIMEE-Bench", "benchmark_commit": BENCH_COMMIT,
        "benchmark_file": BENCH_FILE, "benchmark_sha256": BENCH_SHA256,
        "k": args.k, "beams": args.beams, "end_token_id": END_ID, "bos_token_id": BOS_ID,
        "software": {"python": platform.python_version(), "platform": platform.platform(),
                     "torch": torch.__version__, "transformers": version("transformers")},
        "licenses": {"benchmark": "CC-BY-SA 3.0 (derived from JWTD v2)", "model": "CC-BY-SA 4.0",
                     "this_file": "CC-BY-SA 4.0"},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"manifest": manifest, "items": rows}, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
