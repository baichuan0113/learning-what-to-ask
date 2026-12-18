import json
import os

import pytest

from evaluation.tests.helpers import BUNDLE


def test_base_uses_no_adapter(cfg):
    import inspect
    import model_loader
    src = inspect.getsource(model_loader.load_model)
    # the adapter is attached ONLY inside the student branch
    assert 'if condition == "elbo_eig_student":' in src and src.count("PeftModel.from_pretrained") == 1
    assert src.index('if condition == "elbo_eig_student"') < src.index("PeftModel.from_pretrained")
    assert cfg["base_model"] == "meta-llama/Llama-3.1-8B-Instruct"


def test_student_uses_expected_adapter(cfg):
    ad = os.path.join(BUNDLE, cfg["student_adapter"])
    assert ad.endswith("elbo_eig_llama31_8b_lora_seed0/adapter_final")
    for fn in ("adapter_config.json", "adapter_model.safetensors"):
        assert os.path.exists(os.path.join(ad, fn)), fn
    ac = json.load(open(os.path.join(ad, "adapter_config.json")))
    assert ac["base_model_name_or_path"] == cfg["base_model"] and ac["peft_type"] == "LORA" and ac["r"] == 32
    rep = open(os.path.join(BUNDLE, cfg["student_training_report"])).read()
    assert "TRAINING COMPLETE" in rep and "format smoke-test    = PASS" in rep
    assert "base model           = meta-llama/Llama-3.1-8B-Instruct" in rep


def test_has_adapter_detects_lora():
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from model_loader import has_adapter
    tiny = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    assert not has_adapter(tiny)
    from peft import LoraConfig, get_peft_model
    wrapped = get_peft_model(tiny, LoraConfig(r=2, lora_alpha=4, target_modules=["0"]))
    assert has_adapter(wrapped)


def test_pad_token_matches_training(cfg):
    from model_loader import PAD_TOKEN
    assert PAD_TOKEN == cfg["decoding"]["pad_token"] == "<|finetune_right_pad_id|>"
