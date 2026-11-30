"""Rejection-sampling fine-tuning (RFT) data: sample K solutions per GSM8K *train*
problem from the Instruct model, keep only those whose boxed answer is correct.
Writes JSONL incrementally so it can be resumed.

python scripts/gen_rft_data.py --k 4 --start 0 --end 7473 --out data/rft_train.jsonl
"""
import argparse, json, sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "evals"))
from eval_gsm8k import load_model, batched_generate, extract_pred, correct, gt_of  # noqa
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=7473)
ap.add_argument("--chunk", type=int, default=256)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--max-new-tokens", type=int, default=640)
ap.add_argument("--out", default=str(BACKEND / "data" / "rft_train.jsonl"))
args = ap.parse_args()

out = Path(args.out)
out.parent.mkdir(exist_ok=True, parents=True)
done = set()
if out.exists():
    for line in open(out, encoding="utf8"):
        done.add(json.loads(line)["idx"])

ds = load_dataset("gsm8k", "main", split="train")
tok, model = load_model("Qwen/Qwen2.5-Math-1.5B-Instruct", None)
todo = [i for i in range(args.start, min(args.end, len(ds))) if i not in done]
print(f"{len(todo)} problems to do", flush=True)

for c in range(0, len(todo), args.chunk):
    idxs = todo[c:c + args.chunk]
    qs = [ds[i]["question"] for i in idxs]
    outs = batched_generate(tok, model, qs, args.max_new_tokens, args.batch_size, do_sample=True,
                            temperature=args.temperature, num_return_sequences=args.k,
                            desc=f"chunk {c//args.chunk}")
    with open(out, "a", encoding="utf8") as f:
        for i, q, samples in zip(idxs, qs, outs):
            gt = gt_of(ds[i]["answer"])
            good = [s for s in samples if correct(extract_pred(s), gt) and "\\boxed" in s]
            f.write(json.dumps({"idx": i, "question": q, "gt": gt, "pass_rate": len(good) / len(samples),
                                "correct": list(dict.fromkeys(good))}) + "\n")
    print(f"wrote through {c + len(idxs)}/{len(todo)}", flush=True)
