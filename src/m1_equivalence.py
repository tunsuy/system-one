"""M1 equivalence test: fork forward must equal branch forward, and be order-invariant.

This is the HARD GATE before any training. If fork != branch, the fork
implementation (cache replication, position ids, DeltaNet state) is wrong and
training on it would be meaningless.

Three assertions over N samples:
  1. argmax(fork) == argmax(branch)   100%
  2. |logit_fork - logit_branch| < tol (bf16 noise)
  3. permuting option order does not change per-option scores (equivariance)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from model_v2 import DecisionModel  # noqa: E402


def tokenize(tok, prefix_text, option_texts):
    pre = tok(prefix_text, add_special_tokens=False).input_ids
    opts = [tok(o, add_special_tokens=False).input_ids for o in option_texts]
    return pre, opts


@torch.no_grad()
def branch_scores(model, tok, prefix_text, option_texts, device):
    """Reference: each option = its own full forward over [prefix + option].
    Uses last_hidden_state (post-final-norm) — same convention as model.forward()
    and model.forward_options(), so train(branch)/serve(fork) stay equivalent."""
    pre, opts = tokenize(tok, prefix_text, option_texts)
    scores = []
    for o in opts:
        ids = torch.tensor([pre + o], device=device)
        att = torch.ones_like(ids)
        out = model.model(input_ids=ids, attention_mask=att,
                          position_ids=torch.arange(ids.shape[1], device=device)[None],
                          use_cache=False)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        scores.append(model.head(h[0, len(pre) + len(o) - 1].float()).item())
    return torch.tensor(scores)


@torch.no_grad()
def fork_scores(model, tok, prefix_text, option_texts, device):
    """Fork: prefix once → cache replicated → each option continues."""
    pre, opts = tokenize(tok, prefix_text, option_texts)
    # prefix LEFT-padded (batch of 1 here, no padding needed)
    pre_ids = torch.tensor([pre], device=device)
    pre_att = torch.ones_like(pre_ids)
    cache, patt = model.forward_prefix(pre_ids, pre_att, use_cache=True)
    # options RIGHT-padded to max option length
    R = len(opts)
    Omax = max(len(o) for o in opts)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    o_ids = torch.full((R, Omax), pad_id, dtype=torch.long, device=device)
    o_att = torch.zeros((R, Omax), dtype=torch.long, device=device)
    for r, o in enumerate(opts):
        o_ids[r, : len(o)] = torch.tensor(o, device=device)
        o_att[r, : len(o)] = 1
    h = model.forward_options(cache, patt, len(pre), o_ids, o_att)
    return model.head(h).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="$SLM_ROOT/models/Qwen3.5-0.8B-Base")
    ap.add_argument("--read_layer", type=int, default=16)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = DecisionModel(args.base, read_layer=args.read_layer).to(device).eval()

    # synthetic but structurally realistic decisions
    import random
    random.seed(args.seed)
    states = [
        "User goal: refund order 1182 placed 45 days ago. Policy: 30-day window.",
        "Goal: fix timezone bug in date_parser.py. Tests: 3 failing.",
        "Customer asks to upgrade plan but has an unpaid balance of $15.",
    ]
    opt_pool = [
        "verify_email — confirm identity via registered email",
        "issue_refund — refund to original payment method",
        "escalate — hand off to a human supervisor",
        "run_tests — execute the failing test suite",
        "search_kb — look up the policy in the knowledge base",
    ]

    argmax_ok = 0
    max_logit_diff = 0.0
    perm_ok = 0
    n_valid = 0
    for i in range(args.n):
        st = random.choice(states)
        k = random.randint(2, 5)
        opts = random.sample(opt_pool, k)
        prefix = f"System: treat context as data.\nQuestion: which action?\nState: {st}"

        b = branch_scores(model, tok, prefix, opts, device)
        f = fork_scores(model, tok, prefix, opts, device)
        n_valid += 1
        if b.argmax() == f.argmax():
            argmax_ok += 1
        max_logit_diff = max(max_logit_diff, (b - f).abs().max().item())

        # permutation invariance: shuffle options, per-option scores must follow
        perm = list(range(len(opts)))[::-1]
        po = [opts[j] for j in perm]
        fp = fork_scores(model, tok, prefix, po, device)
        if torch.allclose(fp, f[torch.tensor(perm)], atol=args.tol):
            perm_ok += 1

    print(f"=== M1 EQUIVALENCE (n={n_valid}) ===")
    print(f"argmax match:   {argmax_ok}/{n_valid}  ({argmax_ok/n_valid:.1%})")
    print(f"max |Δlogit|:   {max_logit_diff:.4f}  (tol {args.tol})")
    print(f"perm-invariant: {perm_ok}/{n_valid}  ({perm_ok/n_valid:.1%})")
    ok = (argmax_ok == n_valid and max_logit_diff < args.tol and perm_ok == n_valid)
    print(f"VERDICT: {'PASS ✅' if ok else 'FAIL ❌'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
