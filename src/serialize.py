"""Serialize agent-decision records into model input branches.

Matches the jev-decisions-v1 `general-clean-50k` layout:
  row = {id, source, state:{system,user_goal,environment,history},
         question, question_type, answer_options:[{type,label,description,schema_json}],
         target_index}

Conventions (per mini-Jev model card):
- One branch per candidate option: shared state prefix + one option suffix.
- Per-branch token budget (default 8192); when over budget, left-truncate at
  token level so the tail (question + option text) is always preserved —
  earlier history/system prompt get dropped first.
- Option ids are bookkeeping only and excluded from model text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

BRANCH_SEP = "\nCandidate option:\n"


def _fmt_json(obj: Any, limit: int = 4000) -> str:
    if obj is None:
        return ""
    if isinstance(obj, str):
        s = obj
    else:
        try:
            s = json.dumps(obj, ensure_ascii=False, default=str)
        except Exception:
            s = str(obj)
    return s if len(s) <= limit else s[:limit] + " ...[truncated]"


def _fmt_option(opt: dict) -> str:
    """Serialize one candidate option to text (no bookkeeping ids)."""
    parts = []
    label = opt.get("label") or opt.get("name") or ""
    if label:
        parts.append(str(label))
    desc = opt.get("description") or ""
    if desc:
        parts.append(str(desc))
    schema = opt.get("schema_json") or opt.get("parameters_json") or opt.get("parameters") or ""
    stxt = _fmt_json(schema, limit=1500)
    if stxt and stxt not in ("{}", "null", ""):
        parts.append(f"Parameters: {stxt}")
    otype = opt.get("type") or ""
    if otype:
        parts.append(f"(kind: {otype})")
    return "\n".join(parts) if parts else "(empty option)"


def _fmt_history(history: list, keep_last: int) -> str:
    """Render the most recent `keep_last` history messages."""
    lines = []
    msgs = history[-keep_last:] if keep_last > 0 else history
    for msg in msgs:
        if isinstance(msg, str):
            lines.append(f"[?] {msg[:800]}")
            continue
        role = msg.get("role") or "?"
        payload = msg.get("content")
        if payload is None:
            payload = msg.get("payload_json") or ""
        lines.append(f"[{role}] {_fmt_json(payload, limit=1200)}")
    return "\n".join(lines)


@dataclass
class SerializedDecision:
    """A decision record ready for the model."""

    prefix: str                # shared state+question text (all options share this)
    option_texts: list[str]    # one per candidate, aligned with option_ids
    target_idx: int            # index of correct option
    option_ids: list[str] = field(default_factory=list)
    n_candidates: int = 0
    meta: dict = field(default_factory=dict)

    def branches(self) -> list[str]:
        return [self.prefix + BRANCH_SEP + t for t in self.option_texts]


DEFAULT_QUESTION = (
    "Given the current state and available options,\n"
    "which option should be selected?"
)


def serialize_decision(row: dict) -> SerializedDecision | None:
    """Convert one clean50k row into a SerializedDecision. Returns None if unusable."""
    state = row.get("state") or {}
    if isinstance(state, str):
        try:
            state = json.loads(state)
        except Exception:
            state = {"user_goal": state}

    options = row.get("answer_options") or row.get("candidates") or row.get("options")
    if not options or len(options) < 2:
        return None

    target_idx = row.get("target_index")
    if target_idx is None:
        target = row.get("target")
        if isinstance(target, dict):
            cid = target.get("candidate_id")
            ids = [o.get("id", str(i)) for i, o in enumerate(options)]
            target_idx = ids.index(cid) if cid in ids else None
    if target_idx is None or not (0 <= int(target_idx) < len(options)):
        return None
    target_idx = int(target_idx)

    question = str(row.get("question") or DEFAULT_QUESTION)
    system = str(state.get("system") or "")
    user_goal = str(state.get("user_goal") or "")
    environment = _fmt_json(state.get("environment") or state.get("environment_json"), limit=3000)
    history = state.get("history") or []

    # Full history text; token-level left-truncation later handles the budget.
    hist_text = _fmt_history(history, keep_last=12) if history else ""

    prefix_parts = []
    if user_goal:
        prefix_parts.append(f"User goal:\n{user_goal}")
    if hist_text:
        prefix_parts.append(f"Recent history:\n{hist_text}")
    if environment:
        prefix_parts.append(f"Environment:\n{environment}")
    # system prompt is dropped when present elsewhere (it duplicates history[0]);
    # kept as fallback when there is no history at all
    if system and not history:
        prefix_parts.append(f"System:\n{system}")
    prefix_parts.append(f"Question:\n{question}")
    prefix = "\n\n".join(prefix_parts)

    return SerializedDecision(
        prefix=prefix,
        option_texts=[_fmt_option(o) for o in options],
        target_idx=target_idx,
        option_ids=[str(o.get("id", i)) for i, o in enumerate(options)],
        n_candidates=len(options),
        meta={"id": str(row.get("id", "")), "source": str(row.get("source", ""))},
    )
