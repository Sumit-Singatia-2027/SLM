"""Text generation with tool calling support"""
import torch
from typing import List, Dict, Optional
from src.tools.tool_router import ToolRouter

class MathGenerator:
    """Handles text generation with tool calling"""
    
    def __init__(self, model_wrapper):
        self.model_wrapper = model_wrapper
        self.model = model_wrapper.get_model()
        self.tokenizer = model_wrapper.get_tokenizer()
        self.device = model_wrapper.device
        self.tool_router = ToolRouter()
        self.max_tool_iterations = 5  # Prevent infinite loops
    
    def generate_with_tools(
        self,
        messages: List[Dict],
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        **kwargs
    ) -> Dict:
        """Generate with the regex-routed tool loop (<= max_tool_iterations
        tool calls, results injected into the same assistant turn).
        See src/generation/tool_loop.py."""
        if not hasattr(self, "_tool_loop"):
            from src.generation.tool_loop import ToolLoop
            self._tool_loop = ToolLoop(self.model, self.tokenizer, max_tool_calls=self.max_tool_iterations)
        out = self._tool_loop.run([messages], max_new_tokens=max_new_tokens,
                                  temperature=temperature, batch_size=1)[0]
        return {
            "final_answer": out["solution"],
            "tool_calls": out["tool_calls"],
            "iterations": len(out["tool_calls"]),
        }

    def generate(
        self, 
        messages: List[Dict],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = None,
        do_sample: bool = None,
        repetition_penalty: float = 1.0
    ) -> str:
        """Generate response from messages"""
        if do_sample is None:
            do_sample = temperature is not None and temperature > 0
        
        # Format prompt using chat template
        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                top_k=top_k,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
                eos_token_id=self.model_wrapper.get_eos_token_id(),
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=False
        )
        
        return generated_text
    
    def extract_answer(self, generated_text: str) -> str:
        """Extract just the assistant's response"""
        if "<|im_start|>assistant" in generated_text:
            answer = generated_text.split("<|im_start|>assistant")[-1]
            answer = answer.replace("<|im_end|>", "").strip()
            return answer
        return generated_text.strip()