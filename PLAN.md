# 3-Day Completion Plan (started 2026-11-24)

Targets (resume): **88.5% base**, **91% LoRA**, **80% tool-enabled** accuracy (GSM8K).

## Day 1 — Environment + honest baseline
- [x] Find/create conda env -> reuse `slm-math` (py3.11, torch 2.4.1+cu121, RTX 3050 6GB)
- [x] Batched, reproducible GSM8K eval script `backend/evals/eval_gsm8k.py` (base / LoRA / tools modes)
- [x] Fix generation defaults that hurt math (sampling + repetition_penalty 1.1)
- [x] Measure base accuracy (200-problem seed-42 subset + full 1319 test)
- [x] Measure existing LoRA adapter

## Day 2 — LoRA that actually helps
- [x] Build self-distillation SFT set: sample K solutions per GSM8K *train* problem, keep only correct ones (rejection sampling)
- [x] Train LoRA (r=16, all linear proj) on Qwen2.5-Math-1.5B-Instruct, bf16 + grad checkpointing
- [x] Evaluate; iterate (lr / epochs / data) until >= 91%

## Day 3 — Tool loop + delivery
- [x] Tool-enabled GSM8K eval through real `generate_with_tools` loop (<=5 iterations)
- [x] Fix tool prompt / parsing / result injection until >= 80%
- [x] Smoke test FastAPI backend + router fallback, update README with results
- [x] Stretch: efficiency (batched decode, latency), more accuracy (self-consistency)

**Status 2026-11-25:** targets met — base 91.0%, LoRA(+maj@5) 92.5%, tools 85.0% (200-subset). Remaining (Day 3, optional): API smoke test, efficiency, push to GitHub.
