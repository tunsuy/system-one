"""Decision model v2: Qwen3.5 text tower + layer truncation + scalar head + option fork.

Architecture (per Sieve-0.8B, adapted):
- Backbone: Qwen3.5-0.8B text tower only (vision tower dropped)
- Layer truncation: only first `read_layer` decoder blocks run
- Readout: forward hook on the last kept layer; scalar head (LN→Linear→GELU→Dropout→Linear)
- Fork: prefix encoded once → DynamicCache replicated per option → options continue
  from identical copies, isolated by construction (never see siblings)

Qwen3.5 hybrid attention facts (verified from config):
- 24 layers = 18 linear_attention (Gated DeltaNet) + 6 full_attention (interval 4)
- config is nested: text params live under config.text_config
- DeltaNet layers IGNORE 4-D attention masks → isolation must be physical fork,
  not masking. DynamicCache + reorder_cache handles DeltaNet recurrent state.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScalarHead(nn.Module):
    """LayerNorm → Linear(H,512) → GELU → Dropout → Linear(512,1). fp32."""

    def __init__(self, hidden: int, width: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )

    def forward(self, x):
        return self.net(x.float()).squeeze(-1)


class DecisionModel(nn.Module):
    """Text-tower fork model. Handles both train (grad through prefix) and infer (no_grad)."""

    def __init__(
        self,
        base_path: str,
        read_layer: int = 16,
        head_width: int = 512,
        head_dropout: float = 0.1,
        lora: dict | None = None,          # {"r":64,"alpha":128,"targets":[...]} or None for full FT
        dtype=torch.bfloat16,
    ):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoConfig

        cfg = AutoConfig.from_pretrained(base_path)
        text_cfg = getattr(cfg, "text_config", cfg)
        self.num_layers = text_cfg.num_hidden_layers
        self.read_layer = min(read_layer, self.num_layers)
        self.hidden = text_cfg.hidden_size

        lm = AutoModelForCausalLM.from_pretrained(
            base_path, dtype=dtype, attn_implementation="sdpa")
        self.model = lm.model                 # text tower only; drops vision tower
        del lm
        # layer truncation: nothing past read_layer ever runs
        self.model.layers = self.model.layers[: self.read_layer]
        # grad-ckpt safety (v1 lesson): use_cache must be off for ckpt to engage
        self.model.config.use_cache = False
        self.dtype = dtype

        # readout hook on last kept layer
        self._captured = {}
        self._recording = False
        self.model.layers[-1].register_forward_hook(self._grab)

        # LoRA (inject, not PeftModel wrapper — keeps hook/cache paths clean)
        self.lora = lora
        if lora is not None:
            from peft import LoraConfig, inject_adapter_in_model
            lc = LoraConfig(
                r=lora.get("r", 64),
                lora_alpha=lora.get("alpha", 128),
                lora_dropout=lora.get("dropout", 0.0),
                target_modules=lora.get("targets",
                    ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj",
                     "in_proj_qkv", "in_proj_ba", "out_proj"]),  # incl. DeltaNet proj names
                bias="none",
            )
            inject_adapter_in_model(lc, self.model, adapter_name="default")

        self.head = ScalarHead(self.hidden, head_width, head_dropout)

    # ---- hook ----
    def _grab(self, _mod, _inp, out):
        if self._recording:
            self._captured["h"] = out[0] if isinstance(out, tuple) else out

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Training path (branch mode, DDP-safe): full forward, pool last real
        token of each row, head -> scalar score per row.

        Reads last_hidden_state (post-final-norm) — the SAME tensor the fork
        path (forward_options) reads, so train/serve stay equivalent (M1).
        Head starts with LayerNorm so post-norm input is fine (Sieve uses a
        pre-norm hook; we use post-norm output to avoid hook×grad-checkpoint
        interactions — mathematically both feed the head a normalized vector).
        """
        out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         use_cache=False)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        last = attention_mask.sum(dim=1) - 1
        pooled = h[torch.arange(h.shape[0], device=h.device), last]
        return self.head(pooled.float())

    def trainable_parameters(self):
        if self.lora is not None:
            return [p for n, p in self.model.named_parameters() if p.requires_grad] + \
                   list(self.head.parameters())
        # full FT: train every linear proj of kept blocks; freeze embeddings + norms
        params = []
        for n, p in self.model.named_parameters():
            if any(k in n for k in ("proj", "gate", "up_proj", "down_proj", "in_proj", "out_proj")):
                p.requires_grad = True
                params.append(p)
            else:
                p.requires_grad = False
        return params + list(self.head.parameters())

    def forward_options(self, prefix_cache, prefix_att, prefix_len, option_ids, option_att):
        """Continue n options from a shared prefix cache. Returns hidden at each option's last token.

        prefix_cache: DynamicCache (batch 1) from prefix pass
        option_ids/option_att: [R, Omax] RIGHT-padded
        Returns: [R, hidden]
        """
        R, Omax = option_ids.shape
        device = option_ids.device
        # replicate prefix cache for R rows
        src = torch.zeros(R, dtype=torch.long, device=device)
        prefix_cache.reorder_cache(src)
        # positions continue from prefix_len
        pos = torch.zeros(R, Omax, dtype=torch.long, device=device)
        for r in range(R):
            n = int(option_att[r].sum())
            pos[r, :n] = torch.arange(prefix_len, prefix_len + n, device=device)
            pos[r, n:] = prefix_len + n           # pad positions pinned (Sieve detail)
        full_att = torch.cat(
            [prefix_att.expand(R, prefix_att.shape[1]), option_att], dim=1)

        out = self.model(
            input_ids=option_ids,
            attention_mask=full_att,
            position_ids=pos,
            past_key_values=prefix_cache,
            use_cache=False,                   # options don't extend cache
        )
        # post-final-norm hidden (last_hidden_state) — MUST match forward()'s
        # convention so train (branch) and serve (fork) stay equivalent (M1).
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        lens = option_att.sum(dim=1) - 1          # last real option token
        return h[torch.arange(R, device=device), lens]

    def forward_prefix(self, prefix_ids, prefix_att, use_cache=True):
        """Encode the shared prefix once. LEFT-padded. Returns (cache, att)."""
        from transformers import DynamicCache
        device = prefix_ids.device
        pos = torch.zeros_like(prefix_ids)
        for b in range(prefix_ids.shape[0]):
            n = int(prefix_att[b].sum())
            P = prefix_ids.shape[1]
            pos[b, P - n:] = torch.arange(n, device=device)   # left-pad: pos starts at 0 for first real token
        cache = DynamicCache(config=self.model.config) if use_cache else None
        self._recording = False
        out = self.model(
            input_ids=prefix_ids,
            attention_mask=prefix_att,
            position_ids=pos,
            past_key_values=cache,
            use_cache=use_cache,
        )
        return (out.past_key_values if use_cache else None), prefix_att

    def save(self, out_dir: str):
        import os, json
        os.makedirs(out_dir, exist_ok=True)
        if self.lora is not None:
            # save only trainable (lora) params
            sd = {k: v for k, v in self.model.state_dict().items() if "lora" in k}
            torch.save(sd, f"{out_dir}/lora.pt")
        else:
            sd = {k: v for k, v in self.model.state_dict().items()
                  if any(t in k for t in ("proj", "gate", "up_", "down_"))}
            torch.save(sd, f"{out_dir}/backbone_ft.pt")
        torch.save(self.head.state_dict(), f"{out_dir}/head.pt")
        json.dump({"read_layer": self.read_layer, "hidden": self.hidden,
                   "lora": self.lora}, open(f"{out_dir}/model_config.json", "w"))


def composite_loss(scores: torch.Tensor, target: int,
                   soft_target: torch.Tensor | None = None,
                   brier_w: float = 0.3) -> torch.Tensor:
    """CE (+ soft-target CE) + brier_w × multi-class Brier. scores: [n]."""
    n = scores.shape[0]
    if soft_target is None:
        ce = F.cross_entropy(scores.unsqueeze(0), torch.tensor([target], device=scores.device))
        onehot = F.one_hot(torch.tensor(target, device=scores.device), n).float()
    else:
        logp = F.log_softmax(scores, dim=-1)
        ce = -(soft_target * logp).sum()
        onehot = soft_target
    probs = F.softmax(scores, dim=-1)
    brier = ((probs - onehot) ** 2).sum()
    return ce + brier_w * brier
