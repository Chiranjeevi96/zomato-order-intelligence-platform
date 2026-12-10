"""Shared local language model for Part D: Qwen 2.5 0.5B Instruct on CPU with greedy decoding.

Every Part D step that needs a language model (ticket triage, grounded answers, the level-2
injection check and the answer judge) calls generate(). The model loads once per process.
If it cannot be loaded (package missing, no download, too little memory), generate() returns
None and the caller switches to its deterministic fallback, as the brief allows.
Set the environment variable ZOMATO_LLM=stub to force the fallback on purpose.
"""

import os

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

_state = {"model": None, "tokenizer": None, "error": None, "tried": False}


def load_model() -> bool:
    """Load the tokenizer and model on first use; return True if the model is available."""
    if _state["tried"]:
        return _state["model"] is not None
    _state["tried"] = True
    if os.environ.get("ZOMATO_LLM", "").lower() == "stub":
        _state["error"] = "ZOMATO_LLM=stub was set"
        return False
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(42)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32)
        model.eval()
        _state.update(model=model, tokenizer=tokenizer)
    except Exception as exc:          # any load failure means: use the fallback
        _state["error"] = f"{type(exc).__name__}: {exc}"
    return _state["model"] is not None


def model_status() -> str:
    """One line saying which path is in use, for printing at the top of each script."""
    if load_model():
        return f"{MODEL_NAME} (local, CPU, greedy decoding)"
    return f"deterministic fallback ({_state['error']})"


def generate(prompt: str, max_new_tokens: int = 32) -> str | None:
    """Reply to one user message with greedy decoding (the temperature-0 setting); None if no model."""
    if not load_model():
        return None
    import torch

    tokenizer, model = _state["tokenizer"], _state["model"]
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                temperature=None, top_p=None, top_k=None,
                                pad_token_id=tokenizer.eos_token_id)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
