"""Student-backbone support for the rebuttal experiments (2026-11-10): one place that knows how a backbone's chat
template renders an assistant turn, so that training (assistant-only masking) and interactive evaluation (generation
prompt) are consistent turn by turn for every backbone.

Identical copies of this file live in the circuit, movie and word bundles (each bundle is self-contained).

Backbones
---------
* ``model_default`` -- the tokenizer's own template.  Used for Llama-3.1-8B-Instruct (the paper) and Llama-3.2-3B-Instruct:
  assistant span ``<|start_header_id|>assistant<|end_header_id|>\\n\\n{content}<|eot_id|>``; pad ``<|finetune_right_pad_id|>``.
  Nothing changes for these models: the Llama path renders, tokenizes and masks exactly as before (regression-checked by
  ``tests_backbones.py``).
* ``qwen3_nothink_chatml`` -- a FIXED ChatML template for Qwen3 in non-thinking mode.  Qwen3's stock template puts the empty
  ``<think>\\n\\n</think>\\n\\n`` block only on the LAST assistant turn (and in the generation prompt when
  ``enable_thinking=False``), so a multi-turn training dialogue and the per-turn inference prompt would disagree on every
  intermediate turn.  The fixed template puts the block on EVERY assistant turn, in training and at inference alike:

      <|im_start|>system\\n{...}<|im_end|>
      \\n<|im_start|>user\\n{...}<|im_end|>
      \\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{content}<|im_end|>
      ...
      generation prompt: \\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n

  The newline that ChatML puts after ``<|im_end|>`` is attached to the FOLLOWING message, so that the supervised span of
  an assistant turn is exactly ``{content}<|im_end|>`` (mirrors ``{content}<|eot_id|>`` for Llama) and the rendered text
  of the whole dialogue is byte-identical to standard ChatML minus the trailing newline.  Pad ``<|endoftext|>`` (never the
  eos ``<|im_end|>``).

* ``llama31_fixed_date`` -- the Llama-3.1-8B-Instruct template string applied to another Llama-3.x tokenizer (Llama-3.2-3B):
  Llama-3.2's own template stamps today's date into the system prompt (strftime_now), which would change between the
  training and evaluation days; with the 3.1 template the 3B model's prompts are byte-identical to the paper's.

Config keys
-----------
Training configs: ``chat_template`` (``model_default`` | ``qwen3_nothink_chatml``) and ``pad_token``.
Evaluation configs: ``decoding.chat_template`` and ``decoding.pad_token`` (same values as the students' training configs;
the evaluator verifies that the evaluation tokenizer fingerprint equals every student's saved training tokenizer).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

QWEN3_NOTHINK_CHATML = (
    "{%- for message in messages -%}"
    "{%- if loop.index0 > 0 -%}{{ '\\n' }}{%- endif -%}"
    "{%- if message['role'] == 'assistant' -%}"
    "{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' + message['content'] + '<|im_end|>' }}"
    "{%- else -%}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{ '\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif -%}"
)

# The Llama-3.1-8B-Instruct template verbatim (sha256 e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65).  Llama-3.2's stock template
# renders TODAY's date through strftime_now, so the system prompt would differ between the training day and the evaluation day and
# from the paper's Llama-3.1 prompts; with this template Llama-3.2-3B renders every dialogue byte-identically to Llama-3.1-8B.
LLAMA31_FIXED_DATE_TEMPLATE = '{{- bos_token }}\n{%- if custom_tools is defined %}\n    {%- set tools = custom_tools %}\n{%- endif %}\n{%- if not tools_in_user_message is defined %}\n    {%- set tools_in_user_message = true %}\n{%- endif %}\n{%- if not date_string is defined %}\n    {%- set date_string = "26 Jul 2024" %}\n{%- endif %}\n{%- if not tools is defined %}\n    {%- set tools = none %}\n{%- endif %}\n\n{#- This block extracts the system message, so we can slot it into the right place. #}\n{%- if messages[0][\'role\'] == \'system\' %}\n    {%- set system_message = messages[0][\'content\']|trim %}\n    {%- set messages = messages[1:] %}\n{%- else %}\n    {%- set system_message = "" %}\n{%- endif %}\n\n{#- System message + builtin tools #}\n{{- "<|start_header_id|>system<|end_header_id|>\\n\\n" }}\n{%- if builtin_tools is defined or tools is not none %}\n    {{- "Environment: ipython\\n" }}\n{%- endif %}\n{%- if builtin_tools is defined %}\n    {{- "Tools: " + builtin_tools | reject(\'equalto\', \'code_interpreter\') | join(", ") + "\\n\\n"}}\n{%- endif %}\n{{- "Cutting Knowledge Date: December 2023\\n" }}\n{{- "Today Date: " + date_string + "\\n\\n" }}\n{%- if tools is not none and not tools_in_user_message %}\n    {{- "You have access to the following functions. To call a function, please respond with JSON for a function call." }}\n    {{- \'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.\' }}\n    {{- "Do not use variables.\\n\\n" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- "\\n\\n" }}\n    {%- endfor %}\n{%- endif %}\n{{- system_message }}\n{{- "<|eot_id|>" }}\n\n{#- Custom tools are passed in a user message with some extra guidance #}\n{%- if tools_in_user_message and not tools is none %}\n    {#- Extract the first user message so we can plug it in here #}\n    {%- if messages | length != 0 %}\n        {%- set first_user_message = messages[0][\'content\']|trim %}\n        {%- set messages = messages[1:] %}\n    {%- else %}\n        {{- raise_exception("Cannot put tools in the first user message when there\'s no first user message!") }}\n{%- endif %}\n    {{- \'<|start_header_id|>user<|end_header_id|>\\n\\n\' -}}\n    {{- "Given the following functions, please respond with a JSON for a function call " }}\n    {{- "with its proper arguments that best answers the given prompt.\\n\\n" }}\n    {{- \'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.\' }}\n    {{- "Do not use variables.\\n\\n" }}\n    {%- for t in tools %}\n        {{- t | tojson(indent=4) }}\n        {{- "\\n\\n" }}\n    {%- endfor %}\n    {{- first_user_message + "<|eot_id|>"}}\n{%- endif %}\n\n{%- for message in messages %}\n    {%- if not (message.role == \'ipython\' or message.role == \'tool\' or \'tool_calls\' in message) %}\n        {{- \'<|start_header_id|>\' + message[\'role\'] + \'<|end_header_id|>\\n\\n\'+ message[\'content\'] | trim + \'<|eot_id|>\' }}\n    {%- elif \'tool_calls\' in message %}\n        {%- if not message.tool_calls|length == 1 %}\n            {{- raise_exception("This model only supports single tool-calls at once!") }}\n        {%- endif %}\n        {%- set tool_call = message.tool_calls[0].function %}\n        {%- if builtin_tools is defined and tool_call.name in builtin_tools %}\n            {{- \'<|start_header_id|>assistant<|end_header_id|>\\n\\n\' -}}\n            {{- "<|python_tag|>" + tool_call.name + ".call(" }}\n            {%- for arg_name, arg_val in tool_call.arguments | items %}\n                {{- arg_name + \'="\' + arg_val + \'"\' }}\n                {%- if not loop.last %}\n                    {{- ", " }}\n                {%- endif %}\n                {%- endfor %}\n            {{- ")" }}\n        {%- else  %}\n            {{- \'<|start_header_id|>assistant<|end_header_id|>\\n\\n\' -}}\n            {{- \'{"name": "\' + tool_call.name + \'", \' }}\n            {{- \'"parameters": \' }}\n            {{- tool_call.arguments | tojson }}\n            {{- "}" }}\n        {%- endif %}\n        {%- if builtin_tools is defined %}\n            {#- This means we\'re in ipython mode #}\n            {{- "<|eom_id|>" }}\n        {%- else %}\n            {{- "<|eot_id|>" }}\n        {%- endif %}\n    {%- elif message.role == "tool" or message.role == "ipython" %}\n        {{- "<|start_header_id|>ipython<|end_header_id|>\\n\\n" }}\n        {%- if message.content is mapping or message.content is iterable %}\n            {{- message.content | tojson }}\n        {%- else %}\n            {{- message.content }}\n        {%- endif %}\n        {{- "<|eot_id|>" }}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- \'<|start_header_id|>assistant<|end_header_id|>\\n\\n\' }}\n{%- endif %}\n'
LLAMA31_FIXED_DATE_TEMPLATE_SHA256 = 'e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65'
assert __import__("hashlib").sha256(LLAMA31_FIXED_DATE_TEMPLATE.encode()).hexdigest() == LLAMA31_FIXED_DATE_TEMPLATE_SHA256

TEMPLATES: Dict[str, str] = {"qwen3_nothink_chatml": QWEN3_NOTHINK_CHATML, "llama31_fixed_date": LLAMA31_FIXED_DATE_TEMPLATE}

# family -> (text that ends the assistant header, markers that must never be supervised)
FAMILIES: Dict[str, dict] = {
    "llama3": {"assistant_header_end": "<|end_header_id|>\n\n",
               "header_markers": ("<|start_header_id|>", "<|end_header_id|>"),
               "default_pad_token": "<|finetune_right_pad_id|>"},
    "chatml": {"assistant_header_end": "<think>\n\n</think>\n\n",
               "header_markers": ("<|im_start|>",),
               "default_pad_token": "<|endoftext|>"},
}

DEFAULT_PAD_TOKEN = FAMILIES["llama3"]["default_pad_token"]      # the frozen Stage-2 value


def template_family(tokenizer) -> str:
    """'llama3' or 'chatml', decided from the tokenizer's (possibly overridden) chat template."""
    t = tokenizer.chat_template or ""
    if "<|start_header_id|>" in t:
        return "llama3"
    if "<|im_start|>" in t:
        return "chatml"
    raise RuntimeError("unsupported chat template: neither Llama-3 header tokens nor ChatML tokens found")


def family_spec(tokenizer) -> dict:
    return FAMILIES[template_family(tokenizer)]


def configure_tokenizer(tokenizer, chat_template: str = "model_default", pad_token: str = None, padding_side: str = None):
    """Apply the backbone's chat template (if not the model default) and pad token; assert pad != eos.  Returns the tokenizer.

    The same call is made by the trainer (padding_side right) and by every evaluator (padding_side left), so the saved
    training tokenizer and the evaluation tokenizer carry the same template string and the same pad token."""
    name = chat_template or "model_default"
    if name != "model_default":
        if name not in TEMPLATES:
            raise KeyError(f"unknown chat_template {name!r}; known: model_default, {sorted(TEMPLATES)}")
        tokenizer.chat_template = TEMPLATES[name]
    if pad_token:
        tokenizer.pad_token = pad_token
    if padding_side:
        tokenizer.padding_side = padding_side
    if name == "llama31_fixed_date":
        assert template_family(tokenizer) == "llama3" and "<|finetune_right_pad_id|>" in tokenizer.get_vocab()
    if name == "qwen3_nothink_chatml":
        assert template_family(tokenizer) == "chatml"
        assert tokenizer.eos_token == "<|im_end|>", f"Qwen3 tokenizer expected eos <|im_end|>, got {tokenizer.eos_token!r}"
    assert tokenizer.pad_token_id is not None and tokenizer.pad_token_id != tokenizer.eos_token_id, \
        f"pad token {tokenizer.pad_token!r} must exist and differ from eos {tokenizer.eos_token!r}"
    return tokenizer


def generation_prompt_suffix(tokenizer) -> str:
    """What add_generation_prompt=True appends after a dialogue (used by the self-check below)."""
    probe = [{"role": "user", "content": "x"}]
    a = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)
    b = tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
    assert b.startswith(a), "chat template: generation prompt is not an extension of the dialogue rendering"
    return b[len(a):]


def self_check(tokenizer, messages: List[dict]) -> Dict[str, bool]:
    """Template invariants that training-time masking and inference-time prompting both rely on, for one dialogue:
    prefix property, every assistant header identical to the generation prompt, and (for ChatML) the think block on every
    assistant turn.  Raises AssertionError on failure; returns the check dict."""
    spec = family_spec(tokenizer)
    render = lambda ms, gen=False: tokenizer.apply_chat_template(ms, tokenize=False, add_generation_prompt=gen)  # noqa: E731
    prev = ""
    headers = []
    for i in range(len(messages)):
        cur = render(messages[: i + 1])
        assert cur.startswith(prev), f"prefix property violated at message {i}"
        span = cur[len(prev):]
        if messages[i]["role"] == "assistant":
            k = span.index(spec["assistant_header_end"]) + len(spec["assistant_header_end"])
            headers.append(span[:k])
            assert span[k:] == messages[i]["content"] + tokenizer.eos_token, "assistant body != content + eos"
        prev = cur
    gen_suffix = generation_prompt_suffix(tokenizer)
    # the generation prompt must equal the header of every assistant turn as rendered inside a dialogue
    user_turn_idx = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    for i in user_turn_idx:
        before = render(messages[:i])
        with_gen = render(messages[:i], gen=True)
        assert with_gen == before + gen_suffix, f"generation prompt differs before assistant turn {i}"
        assert render(messages[: i + 1]).startswith(with_gen), f"assistant turn {i} does not start where generation would"
    checks = {"prefix_property": True, "assistant_body_is_content_plus_eos": True,
              "generation_prompt_matches_every_assistant_header": True,
              "n_assistant_turns": len(headers)}
    if template_family(tokenizer) == "chatml":
        checks["think_block_on_every_assistant_turn"] = all(h.endswith("<think>\n\n</think>\n\n") for h in headers) and gen_suffix.endswith("<think>\n\n</think>\n\n")
        assert checks["think_block_on_every_assistant_turn"]
    return checks


def describe(tokenizer) -> dict:
    import hashlib
    return {"family": template_family(tokenizer),
            "chat_template_sha256": hashlib.sha256((tokenizer.chat_template or "").encode()).hexdigest(),
            "eos_token": tokenizer.eos_token, "eos_token_id": tokenizer.eos_token_id,
            "pad_token": tokenizer.pad_token, "pad_token_id": tokenizer.pad_token_id, "vocab_size": len(tokenizer)}
