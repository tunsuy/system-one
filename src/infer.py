"""Inference API for the trained choice model.

predict(state, question, answer_options) -> {selected_index, probabilities}
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from model import ChoiceModel  # noqa: E402
from serialize import serialize_decision  # noqa: E402


class MiniChoice:
    def __init__(self, run_dir: str, base: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = self._load_tokenizer(base)
        self.model = ChoiceModel(base).to(self.device)
        self._load(run_dir)
        self.model.eval()

    def _load_tokenizer(self, base):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(base, trust_remote_code=True)

    def _load(self, run_dir):
        d = Path(run_dir)
        import safetensors.torch as st
        sd = torch.load(d / "head.pt", map_location=self.device)
        self.model.head.load_state_dict(sd)
        # peft saves keys relative to the PeftModel wrapper, which is exactly
        # what ChoiceModel.backbone is -> load directly, no key rewriting
        adapter = st.load_file(str(d / "adapter_model.safetensors"))
        missing, unexpected = self.model.backbone.load_state_dict(adapter, strict=False)
        lora_missing = [m for m in missing if "lora" in m]
        if lora_missing or unexpected:
            raise RuntimeError(
                f"adapter mismatch: missing={lora_missing[:3]} unexpected={list(unexpected)[:3]}")
        print(f"loaded adapter+head from {run_dir}")

    @torch.no_grad()
    def predict(self, state: dict, answer_options: list, question: str | None = None,
                max_len: int = 4096) -> dict:
        row = {"state": state, "answer_options": answer_options}
        if question:
            row["question"] = question
        dec = serialize_decision(row)
        if dec is None:
            raise ValueError("unusable decision (need >=2 options)")
        branches = dec.branches()
        encs = [self.tok(b, truncation=False)["input_ids"][-max_len:] for b in branches]
        T = max(len(e) for e in encs)
        pad_id = self.tok.pad_token_id or self.tok.eos_token_id
        ids = torch.full((len(encs), T), pad_id, dtype=torch.long)
        attn = torch.zeros((len(encs), T), dtype=torch.long)
        for i, e in enumerate(encs):
            ids[i, : len(e)] = torch.tensor(e)
            attn[i, : len(e)] = 1
        scores = self.model(ids.to(self.device), attn.to(self.device)).cpu()
        probs = torch.softmax(scores, dim=0)
        return {
            "selected_index": int(probs.argmax()),
            "selected_id": dec.option_ids[int(probs.argmax())],
            "probabilities": [round(p, 4) for p in probs.tolist()],
            "n_candidates": dec.n_candidates,
        }
