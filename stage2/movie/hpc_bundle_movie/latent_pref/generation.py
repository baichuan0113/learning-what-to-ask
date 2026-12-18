"""Small instruction-tuned LLM used for free-form text generation.

Used for two complementary roles in the dialogue demo:

* The **system** uses it to phrase clarification questions to the user.
* The **user simulator** uses it to phrase a textual response that is
  consistent with its hidden latent preferences.

We default to ``Qwen/Qwen2.5-0.5B-Instruct`` -- a 500M-parameter
instruction-tuned causal LM that runs comfortably on CPU and produces
coherent short responses. Any HuggingFace causal LM with a chat
template works.
"""

from __future__ import annotations

import os

# Force the PyTorch backend before any transformers import (some machines
# have a TF build that aborts on AVX-less CPUs).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class TextGenerator:
    """Thin wrapper around an instruction-tuned causal LM."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str | None = None,
        max_new_tokens: int = 64,
    ) -> None:
        self.device = torch.device(device) if device else torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.max_new_tokens = max_new_tokens

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_new_tokens: int | None = None,
        do_sample: bool = True,
        temperature: float = 0.8,
        top_p: float = 0.95,
    ) -> str:
        """Generate a chat completion.

        ``prompt`` is the user-role content; ``system_prompt`` is an
        optional system-role preamble that defines persona/constraints.
        """
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})

        # Render the chat template to a plain string, then tokenize.
        # Going through tokenize=False avoids a transformers-5.x bug
        # where apply_chat_template returns a BatchEncoding that fails
        # downstream shape inspection inside generate().
        text = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        # Decode only the *new* tokens (causal LMs echo the prompt).
        new_tokens = out[0][inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
