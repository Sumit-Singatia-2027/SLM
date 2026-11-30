"""LoRA SFT of Qwen2.5-Math-1.5B-Instruct on RFT data (loss on assistant tokens only).

python scripts/train_lora.py --data data/rft_train.jsonl --out models/lora_adapter_v2
"""
import argparse, json, math, random, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

BACKEND = Path(__file__).resolve().parents[1]
SYS = "Please reason step by step, and put your final answer within \\boxed{}."

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(BACKEND / "data" / "rft_train.jsonl"))
ap.add_argument("--out", default=str(BACKEND / "models" / "lora_adapter_v2"))
ap.add_argument("--base", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
ap.add_argument("--per-problem", type=int, default=2, help="max correct samples kept per problem")
ap.add_argument("--hard-only", type=float, default=1.01, help="keep problems with pass_rate < this")
ap.add_argument("--easy-n", type=int, default=-1, help="keep only N random pass_rate==1 problems (1 sample each); -1 = all")
ap.add_argument("--hard-per-problem", type=int, default=4)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--micro-bs", type=int, default=4)
ap.add_argument("--grad-accum", type=int, default=8)
ap.add_argument("--max-len", type=int, default=896)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
random.seed(args.seed); torch.manual_seed(args.seed)

tok = AutoTokenizer.from_pretrained(args.base)
examples = []
rows = [json.loads(l) for l in open(args.data, encoding="utf8")]
easy = [d for d in rows if d["pass_rate"] == 1.0 and d["correct"]]
hard = [d for d in rows if 0 < d["pass_rate"] < 1.0]
if args.easy_n >= 0:
    random.shuffle(easy)
    for d in easy[:args.easy_n]:
        examples.append((d["question"], min(d["correct"], key=len)))
    for d in hard:  # problems the model is inconsistent on: all distinct correct paths
        for sol in sorted(d["correct"], key=len)[:args.hard_per_problem]:
            examples.append((d["question"], sol))
else:
    for d in rows:
        if d["pass_rate"] >= args.hard_only or not d["correct"]:
            continue
        # prefer shorter correct solutions (less rambling), keep up to N
        for sol in sorted(d["correct"], key=len)[:args.per_problem]:
            examples.append((d["question"], sol))
random.shuffle(examples)
print(f"{len(examples)} training examples", flush=True)


def encode(q, a):
    prompt = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": q}],
                                     tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(a + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:args.max_len]
    labels = ([-100] * len(p_ids) + a_ids)[:args.max_len]
    return ids, labels


data = [encode(q, a) for q, a in examples]
model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="cuda")
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                         "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
# LoRA params in fp32 for stable updates
for n, p in model.named_parameters():
    if p.requires_grad:
        p.data = p.data.float()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
steps_per_epoch = math.ceil(len(data) / (args.micro_bs * args.grad_accum))
total = max(1, int(steps_per_epoch * args.epochs))
sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)


def batches():
    while True:
        order = sorted(range(len(data)), key=lambda i: len(data[i][0]))  # length-bucket
        chunks = [order[i:i + args.micro_bs] for i in range(0, len(order), args.micro_bs)]
        random.shuffle(chunks)
        for ch in chunks:
            L = max(len(data[i][0]) for i in ch)
            ids = torch.full((len(ch), L), tok.pad_token_id or tok.eos_token_id)
            lab = torch.full((len(ch), L), -100)
            att = torch.zeros((len(ch), L), dtype=torch.long)
            for k, i in enumerate(ch):
                x, y = data[i]
                ids[k, :len(x)] = torch.tensor(x); lab[k, :len(y)] = torch.tensor(y); att[k, :len(x)] = 1
            yield ids.cuda(), lab.cuda(), att.cuda()


it = batches()
model.train()
t0 = time.time()
for step in range(total):
    tot_loss = 0.0
    for _ in range(args.grad_accum):
        ids, lab, att = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / args.grad_accum
        loss.backward()
        tot_loss += loss.item()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    if step % 10 == 0 or step == total - 1:
        el = time.time() - t0
        print(f"step {step+1}/{total} loss {tot_loss:.4f} lr {sched.get_last_lr()[0]:.2e} "
              f"{el/60:.1f}m eta {el/(step+1)*(total-step-1)/60:.1f}m", flush=True)

model.save_pretrained(args.out)
json.dump(vars(args) | {"n_examples": len(data)}, open(Path(args.out) / "train_args.json", "w"), indent=1)
print("saved", args.out)
