"""Task-balanced SFT on paired microbatches (stage3 plan rev 2, decision D8):

    L_cross = 0.5 * tokmean_A(microbatch) + 0.5 * tokmean_B(microbatch)

Every microbatch holds one A-part and one B-part (PadCollator on PairedDataset items), each forwarded separately, so the
0.5/0.5 weighting is exact per microbatch whatever the token counts; gradient accumulation and DDP then average balanced
losses (the HF Trainer divides each microbatch loss by the accumulation steps because the paired inputs carry no top-level
``labels``, and ``model_accepts_loss_kwargs`` is forced False so the token-count normalisation over the accumulation window
is never used).  Validation: two plain datasets; ``evaluate`` returns eval_a_loss, eval_b_loss and eval_loss = their 0.5/0.5
combination (the checkpoint-selection metric).  Per-task training losses are logged next to the Trainer's ``loss``."""

from __future__ import annotations

from typing import Optional

import torch
from transformers import Trainer, TrainerCallback


class PairingCallback(TrainerCallback):
    """Re-draw the A/B pairing at the start of every epoch (PairedDataset.set_epoch)."""

    def __init__(self, dataset):
        self.dataset = dataset

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.dataset.set_epoch(int(round(state.epoch or 0)))
        return control


class BalancedTrainer(Trainer):
    def __init__(self, *args, eval_sets=None, task_weights=(0.5, 0.5), **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False          # mean-based losses; the Trainer divides by the accumulation steps
        self.eval_sets = eval_sets or {}
        self.task_weights = tuple(float(w) for w in task_weights)
        assert abs(sum(self.task_weights) - 1.0) < 1e-9, self.task_weights
        self._acc = {"a": 0.0, "b": 0.0, "n": 0}

    # -- loss ------------------------------------------------------------------------------------------------------------
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "a" in inputs and "b" in inputs:                  # paired training microbatch
            out_a = model(**inputs["a"])
            out_b = model(**inputs["b"])
            loss_a, loss_b = out_a["loss"], out_b["loss"]
            loss = self.task_weights[0] * loss_a + self.task_weights[1] * loss_b
            if model.training:
                self._acc["a"] += float(loss_a.detach())
                self._acc["b"] += float(loss_b.detach())
                self._acc["n"] += 1
            return (loss, {"loss_a": loss_a, "loss_b": loss_b}) if return_outputs else loss
        outputs = model(**inputs)                            # plain (validation) batch
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        return (loss, outputs) if return_outputs else loss

    # -- logging ---------------------------------------------------------------------------------------------------------
    def log(self, logs, start_time: Optional[float] = None):
        if "loss" in logs and self._acc["n"] > 0:
            n = self._acc["n"]
            logs = dict(logs, loss_a=round(self._acc["a"] / n, 6), loss_b=round(self._acc["b"] / n, 6), microbatches=n)
            self._acc = {"a": 0.0, "b": 0.0, "n": 0}
        return super().log(logs, start_time)

    # -- evaluation ------------------------------------------------------------------------------------------------------
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        if not self.eval_sets:
            return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        ma = super().evaluate(self.eval_sets["a"], ignore_keys, metric_key_prefix="eval_a")
        mb = super().evaluate(self.eval_sets["b"], ignore_keys, metric_key_prefix="eval_b")
        bal = self.task_weights[0] * ma["eval_a_loss"] + self.task_weights[1] * mb["eval_b_loss"]
        metrics = {**ma, **mb, "eval_loss": float(bal)}
        self.log({"eval_loss": float(bal), "eval_a_loss": ma["eval_a_loss"], "eval_b_loss": mb["eval_b_loss"]})
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics
