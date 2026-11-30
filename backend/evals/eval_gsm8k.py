"""Reproducible GSM8K accuracy eval for the SLM math solver.

Modes:
  cot   : pure model reasoning (base or base+LoRA), batched greedy decoding
  tools : full tool-calling loop via MathSolverInference.solve(use_tools=True)

Examples:
  python evals/eval_gsm8k.py --mode cot --subset 200
  python evals/eval_gsm8k.py --mode cot --adapter models/lora_adapter --subset 0   # 0 = full 1319
  python evals/eval_gsm8k.py --mode tools --subset 200
"""
import argparse, json, os, re, sys, time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
os.chdir(BACKEND)

import torch
from datasets import load_dataset

QWEN_COT_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


# ---------------------------------------------------------------- grading
def last_boxed(text):
    if not text:
        return None
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = text.find("{", idx)
    if i == -1:
        return None
    depth, j = 0, i
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
        j += 1
    return None


def to_number(s):
    if s is None:
        return None
    s = str(s)
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace("\\!", "").replace("\\,", "")
    s = s.replace("\\%", "").replace("%", "").strip()
    m = re.fullmatch(r"\\[dt]?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except Exception:
            return None
    try:
        return float(s)
    except ValueError:
        pass
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(nums[-1]) if nums else None


def extract_pred(text):
    """Prefer the last \\boxed{}, then 'answer is X', then the last number."""
    b = last_boxed(text)
    if b is not None:
        v = to_number(b)
        if v is not None:
            return v
    m = re.findall(r"answer is[:\s]*\$?(-?[\d,]*\.?\d+)", text or "")
    if m:
        return to_number(m[-1])
    return to_number(text) if text else None


def gt_of(answer_field):
    return float(re.search(r"####\s*([\-\d,\.]+)", answer_field).group(1).replace(",", ""))


def correct(pred, gt):
    return pred is not None and abs(pred - gt) < 1e-4


def load_problems(subset, split="test"):
    ds = load_dataset("gsm8k", "main", split=split)
    if subset:
        ds = ds.shuffle(seed=42).select(range(subset))
    return [{"question": r["question"], "gt": gt_of(r["answer"])} for r in ds]


# ---------------------------------------------------------------- cot mode
def load_model(base_id, adapter):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()  # merged = same speed as base
    model.eval()
    return tok, model


@torch.no_grad()
def batched_generate(tok, model, prompts, max_new_tokens, batch_size, sys_prompt=QWEN_COT_PROMPT,
                     do_sample=False, temperature=1.0, num_return_sequences=1, desc=""):
    texts = [tok.apply_chat_template([{"role": "system", "content": sys_prompt},
                                      {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True) for p in prompts]
    # sort by length to reduce padding waste
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                             temperature=temperature if do_sample else None,
                             top_p=0.95 if do_sample else None, top_k=None,
                             num_return_sequences=num_return_sequences,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for k, i in enumerate(idx):
            outs[i] = dec[k * num_return_sequences:(k + 1) * num_return_sequences]
        done = min(b + batch_size, len(order))
        el = time.time() - t0
        print(f"{desc} {done}/{len(order)}  {el/60:.1f}m elapsed, eta {el/done*(len(order)-done)/60:.1f}m", flush=True)
    return outs


def run_cot(args):
    probs = load_problems(args.subset)
    tok, model = load_model(args.base, args.adapter)
    t0 = time.time()
    k = args.vote_k
    outs = batched_generate(tok, model, [p["question"] for p in probs], args.max_new_tokens,
                            max(1, args.batch_size // k), desc=args.label, do_sample=k > 1,
                            temperature=0.7, num_return_sequences=k)
    dt = time.time() - t0
    rows = []
    from collections import Counter
    for p, o in zip(probs, outs):
        votes = [v for v in (extract_pred(x) for x in o) if v is not None]
        pred = Counter(round(v, 4) for v in votes).most_common(1)[0][0] if votes else None
        rows.append({**p, "pred": pred, "correct": correct(pred, p["gt"]), "output": o[0]})
    return rows, dt


# ---------------------------------------------------------------- tools mode
def run_tools(args):
    """Full tool loop (same ToolLoop class the API uses), batched."""
    from src.tools.tool_registry import tool_registry
    from src.tools.sympy_solver import SymPySolver
    from src.tools.numpy_calculator import NumpyCalculator
    from src.tools.code_executor import CodeExecutor
    from src.generation.tool_loop import ToolLoop, TIR_SYSTEM_PROMPT
    for t in (SymPySolver(), NumpyCalculator(), CodeExecutor()):
        tool_registry.register(t)
    probs = load_problems(args.subset)
    tok, model = load_model(args.base, args.adapter)
    loop = ToolLoop(model, tok, max_tool_calls=5)
    msgs = [[{"role": "system", "content": TIR_SYSTEM_PROMPT}, {"role": "user", "content": p["question"]}]
            for p in probs]
    t0 = time.time()
    rows = []
    from collections import Counter
    k = args.vote_k
    for c in range(0, len(msgs), 64):
        chunk = [m for m in msgs[c:c + 64] for _ in range(k)]
        allouts = loop.run(chunk, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                           temperature=0.7 if k > 1 else 0.0)
        outs = []
        for j in range(0, len(allouts), k):
            group = allouts[j:j + k]
            votes = [v for v in (extract_pred(g["solution"]) for g in group) if v is not None]
            best = Counter(round(v, 4) for v in votes).most_common(1)[0][0] if votes else None
            o = next((g for g in group if extract_pred(g["solution"]) is not None
                      and round(extract_pred(g["solution"]), 4) == best), group[0])
            outs.append(o)
        for p, o in zip(probs[c:c + 64], outs):
            pred = extract_pred(o["solution"])
            rows.append({**p, "pred": pred, "correct": correct(pred, p["gt"]), "output": o["solution"],
                         "n_tool_calls": len(o["tool_calls"]),
                         "tool_ok": sum(bool(x["result"].get("success")) for x in o["tool_calls"])})
        acc = sum(r["correct"] for r in rows) / len(rows)
        print(f"{len(rows)}/{len(probs)} acc={acc:.3f} {(time.time()-t0)/60:.1f}m", flush=True)
    return rows, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cot", "tools"], default="cot")
    ap.add_argument("--base", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--subset", type=int, default=200, help="0 = full test set")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--label", default=None)
    ap.add_argument("--vote-k", type=int, default=1, help="self-consistency: majority vote over k samples")
    args = ap.parse_args()
    args.label = args.label or f"{args.mode}_{'lora' if args.adapter else 'base'}_{args.subset or 'full'}"

    rows, dt = run_cot(args) if args.mode == "cot" else run_tools(args)
    acc = sum(r["correct"] for r in rows) / len(rows)
    out = BACKEND / "evals" / "results" / f"{args.label}.json"
    out.parent.mkdir(exist_ok=True)
    summary = {"label": args.label, "mode": args.mode, "adapter": args.adapter, "n": len(rows),
               "accuracy": acc, "seconds": round(dt, 1), "sec_per_problem": round(dt / len(rows), 3)}
    if args.mode == "tools":
        summary["frac_using_tools"] = sum(r["n_tool_calls"] > 0 for r in rows) / len(rows)
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1)
    print("RESULT", json.dumps(summary))
