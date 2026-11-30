"""Regex-routed tool loop (<= 5 tool calls), batched.

The model writes reasoning; whenever it emits either
  * a fenced ```python ... ``` block (Qwen2.5-Math's native tool-integrated
    reasoning format) -> routed to the sandboxed `code_executor` tool, or
  * a <tool_call> ... </tool_call> block (the project's JSON tool format)
    -> routed through ToolRouter to sympy/numpy/matplotlib/code/wolfram,
generation stops, the tool runs, its output is appended *inside the same
assistant turn* and generation resumes. This replaces the old loop, which
opened a brand-new assistant turn after each tool result (the model then
lost the thread and often restarted the solution).
"""
import re
from typing import Dict, List

import torch

from src.tools.tool_router import ToolRouter
from src.tools.tool_registry import tool_registry
from src.tools.code_executor import CodeExecutor

TIR_SYSTEM_PROMPT = (
    "Please integrate natural language reasoning with programs to solve the problem above, "
    "and put your final answer within \\boxed{}."
)
STOP_STRINGS = ["```output", "</tool_call>"]
PY_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
MAX_OUTPUT_CHARS = 800


class ToolLoop:
    def __init__(self, model, tokenizer, max_tool_calls: int = 5):
        self.model = model
        self.tok = tokenizer
        self.max_tool_calls = max_tool_calls
        self.router = ToolRouter()
        self.code_exec = tool_registry.get("code_executor") or CodeExecutor()

    # ----------------------------------------------------------- routing
    def route(self, text: str, state: dict = None):
        """Look at the tail of the generated text and run the tool it asks for.
        Returns (injected_text, call_record) or (None, None) if no call."""
        if text.rstrip().endswith("```output"):
            blocks = PY_BLOCK.findall(text)
            if not blocks:
                return None, None
            code = blocks[-1]
            res = self.code_exec(code=code, state=state if state is not None else {})
            if res["success"]:
                r = res["result"]
                out = r["output"].strip() or (str(r["result"]) if r["result"] is not None else "")
            else:
                out = res["error"]
            out = out[:MAX_OUTPUT_CHARS]
            return f"\n{out}\n```\n", {"tool": "code_executor", "params": {"code": code}, "result": res}
        if text.rstrip().endswith("</tool_call>"):
            m = list(TOOL_CALL.finditer(text))
            call = self.router.parse_tool_call(m[-1].group(0)) if m else None
            if call is None:
                res = {"success": False, "error": "could not parse tool_call"}
            else:
                res = self.router.execute_tool(call)
            body = res.get("formatted") if res.get("success") else f"Error: {res.get('error')}"
            return (f"\n<tool_result>{str(body)[:MAX_OUTPUT_CHARS]}</tool_result>\n",
                    {"tool": call["tool_name"] if call else None,
                     "params": call["params"] if call else {}, "result": res})
        return None, None

    # ----------------------------------------------------------- generation
    @torch.no_grad()
    def _generate(self, prompts: List[str], max_new_tokens: int, temperature: float, batch_size: int):
        outs = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            sample = temperature > 0
            gen = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=sample,
                temperature=temperature if sample else None, top_p=0.95 if sample else None, top_k=None,
                stop_strings=STOP_STRINGS, tokenizer=self.tok,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for k, i in enumerate(idx):
                ids = new[k]
                ended = bool((ids == self.tok.eos_token_id).any() or
                             (ids == self.tok.convert_tokens_to_ids("<|im_end|>")).any())
                outs[i] = (self.tok.decode(ids, skip_special_tokens=True), ended)
        return outs

    def run(self, messages_batch: List[List[Dict]], max_new_tokens: int = 1024, temperature: float = 0.0,
            batch_size: int = 16) -> List[Dict]:
        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                   for m in messages_batch]
        n = len(prompts)
        text = [""] * n
        calls = [[] for _ in range(n)]
        states = [{} for _ in range(n)]  # per-solution persistent code namespace
        budget = [max_new_tokens] * n
        active = list(range(n))
        while active:
            res = self._generate([prompts[i] + text[i] for i in active],
                                 max(64, min(budget[i] for i in active)), temperature, batch_size)
            nxt = []
            for i, (piece, ended) in zip(active, res):
                # stop_strings halts on the token containing the stop string;
                # cut anything decoded past it so routing sees a clean tail.
                for st in STOP_STRINGS:
                    k = piece.find(st)
                    if k != -1:
                        piece, ended = piece[:k + len(st)], False
                        break
                text[i] += piece
                budget[i] -= len(self.tok(piece, add_special_tokens=False)["input_ids"])
                if ended or budget[i] <= 0:
                    continue
                if len(calls[i]) >= self.max_tool_calls:
                    continue
                inj, rec = self.route(text[i], states[i])
                if inj is None:
                    continue
                text[i] += inj
                calls[i].append(rec)
                nxt.append(i)
            active = nxt
        return [{"solution": text[i], "tool_calls": calls[i]} for i in range(n)]
