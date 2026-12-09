"""System One serving for the v2 decision model (TypeSafe wire format).

Exposes POST /v1/systemone so the Decision Index `http` engine (and any Jev
client) can drive our fork model. The request/response contract matches the
DI kit exactly (docs/engines.md, docs/format.md):

  req : {"model", "state", "questions": {key: {"type","instructions","criteria"}}}
  resp: {"model", "answers": {key: {"type":"choice","choice":k,"probabilities":{k:p}}}}
        noul -> {"type":"noul","noul":p_yes}

Formatting is IDENTICAL to training: render_prefix (question-first +
anti-injection + listed options + state), each option scored by the fork path
(prefix encoded once -> DynamicCache replicated per option -> continue -> pool
at option's last token -> scalar head). M1-proven equivalent to branch training.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import sys
sys.path.insert(0, str(Path(__file__).parent))
from model_v2 import DecisionModel                      # noqa: E402
from prepare_v2 import render_prefix                     # noqa: E402

# ------------------------------------------------------------------ globals
OPT_BUDGET = 512          # match prepare_v2 option_budget
PREFIX_CAP = 3072         # match training prefix_cap
CHUNK = 64                # max options per fork batch (bounds cache replication)

_G: dict[str, Any] = {}   # model / tokenizer / device, filled by load()


def load(base: str, weights: str, read_layer: int, device: str = "cuda"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = DecisionModel(base, read_layer=read_layer, lora=None,
                          dtype=torch.bfloat16).to(device)
    wd = Path(weights)
    sd = torch.load(wd / "backbone_ft.pt", map_location=device)
    missing, unexpected = model.model.load_state_dict(sd, strict=False)
    model.head.load_state_dict(torch.load(wd / "head.pt", map_location=device))
    model.eval()
    _G.update(model=model, tok=tok, pad_id=pad_id, device=device,
              base=base, read_layer=read_layer)
    print(f"[serve] loaded {weights} on {device} "
          f"(missing={len(missing)} unexpected={len(unexpected)})", flush=True)


# ------------------------------------------------------------------ fork scoring
@torch.no_grad()
def _fork_scores(instr: str, opts: list[str], state_str: str) -> torch.Tensor:
    """Return raw scalar scores, one per option, via the fork path."""
    model, tok, pad_id, device = _G["model"], _G["tok"], _G["pad_id"], _G["device"]

    prefix = render_prefix(instr, opts, state_str)
    p_ids = tok(prefix, add_special_tokens=False).input_ids
    if len(p_ids) > PREFIX_CAP:
        # question-first: protect head, trim the STATE tail (mirror prepare_v2)
        over = len(p_ids) - PREFIX_CAP
        state_str = state_str[int(over * 3.6):]
        prefix = render_prefix(instr, opts, "...[state truncated]\n" + state_str)
        p_ids = tok(prefix, add_special_tokens=False).input_ids
        p_ids = p_ids[-PREFIX_CAP:]
    P = len(p_ids)
    prefix_ids = torch.tensor([p_ids], dtype=torch.long, device=device)
    prefix_att = torch.ones((1, P), dtype=torch.long, device=device)

    opt_ids = []
    for o in opts:
        t = tok(o, add_special_tokens=False).input_ids[-OPT_BUDGET:]
        opt_ids.append(t if t else [pad_id])
    R = len(opt_ids)

    scores = torch.empty(R, dtype=torch.float32, device=device)
    for start in range(0, R, CHUNK):
        chunk = opt_ids[start:start + CHUNK]
        cache, patt = model.forward_prefix(prefix_ids, prefix_att, use_cache=True)
        Omax = max(len(o) for o in chunk)
        r = len(chunk)
        oids = torch.full((r, Omax), pad_id, dtype=torch.long, device=device)
        oatt = torch.zeros((r, Omax), dtype=torch.long, device=device)
        for i, o in enumerate(chunk):
            oids[i, :len(o)] = torch.tensor(o, dtype=torch.long, device=device)
            oatt[i, :len(o)] = 1
        hidden = model.forward_options(cache, patt, P, oids, oatt)
        scores[start:start + r] = model.head(hidden).float()
    return scores


def _state_to_str(state: Any) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False)


def answer_question(q: dict) -> dict:
    qtype = q.get("type")
    instr = q.get("instructions") or ""
    if isinstance(instr, dict):
        instr = json.dumps(instr, ensure_ascii=False)
    state_str = _state_to_str(_G.get("_cur_state", ""))

    if qtype == "noul":
        # trained as ordered [no, yes]; return P(yes)
        s = _fork_scores(instr, ["no", "yes"], state_str)
        p = torch.softmax(s, dim=0)
        return {"type": "noul", "noul": float(p[1])}

    # choice (and score-style multi-option): criteria is {key: description}
    crit = q.get("criteria") or {}
    if not isinstance(crit, dict) or len(crit) < 2:
        raise HTTPException(status_code=422, detail="choice needs >=2 criteria")
    keys = list(crit.keys())
    opts = [str(crit[k]) for k in keys]
    if len(opts) > 255:
        raise HTTPException(status_code=413,
                            detail="maximum options per choice exceeded (255)")
    s = _fork_scores(instr, opts, state_str)
    p = torch.softmax(s, dim=0)
    best = int(p.argmax())
    return {"type": "choice", "choice": keys[best],
            "probabilities": {k: float(pp) for k, pp in zip(keys, p.tolist())}}


# ------------------------------------------------------------------ API
app = FastAPI(title="Decision Model v2 — System One")


class SystemOneReq(BaseModel):
    model: str = "decision-v2"
    state: Any = ""
    questions: dict


@app.get("/health")
def health():
    # deliberately expose NO internal paths / model locations (public-facing service)
    return {"status": "ok", "read_layer": _G.get("read_layer")}


@app.post("/v1/systemone")
def systemone(req: SystemOneReq):
    t0 = time.time()
    _G["_cur_state"] = req.state
    answers = {}
    for qkey, q in req.questions.items():
        try:
            answers[qkey] = answer_question(q)
        except HTTPException:
            raise
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise HTTPException(status_code=413,
                                detail="maximum context length exceeded")
    return {"model": req.model, "answers": answers,
            "usage": {"wall_ms": round((time.time() - t0) * 1000, 1)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="$SLM_ROOT/models/Qwen3.5-0.8B-Base")
    ap.add_argument("--weights", default="$SLM_ROOT/runs/main_v2_full/selected")
    ap.add_argument("--read_layer", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    load(args.base, args.weights, args.read_layer, args.device)
    import uvicorn
    print(f"[serve] starting uvicorn on {args.host}:{args.port}", flush=True)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    except BaseException as e:                            # noqa: BLE001
        import traceback
        print("[serve] uvicorn.run raised:", flush=True)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
