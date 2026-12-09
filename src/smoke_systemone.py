"""Smoke test for systemone_server: exactness vs branch path + wire-format checks.

Run server first:
  CUDA_VISIBLE_DEVICES=x python src/systemone_server.py --port 8000
Then:
  python src/smoke_systemone.py [--url http://127.0.0.1:8000]

Checks:
1. /health responds
2. choice question: probabilities sum to 1, choice key in options
3. noul question: p in [0,1]
4. multi-question request: all keys answered
5. consistency: same request twice -> identical probabilities (determinism)
6. permutation equivariance: shuffling option order permutes probabilities
   (fork is permutation-equivariant by construction; this guards regressions)
"""

from __future__ import annotations

import argparse
import json
import sys

import requests


def post(url, payload, timeout=120):
    r = requests.post(f"{url}/v1/systemone", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    ok = fail = 0

    def check(name, cond, extra=""):
        nonlocal ok, fail
        if cond:
            ok += 1
            print(f"  PASS {name}")
        else:
            fail += 1
            print(f"  FAIL {name} {extra}")

    # 1 health
    h = requests.get(f"{args.url}/health", timeout=30).json()
    check("health", h.get("status") == "ok", h)
    print("  health:", json.dumps(h))

    state = ("The agent is planning a database migration. Current state: "
             "production traffic is at 40% of peak, a read replica lag of 2s "
             "was observed 10 minutes ago, and the on-call engineer is awake.")

    # 2 choice
    req = {"model": "smoke", "state": state, "questions": {
        "q1": {"type": "choice",
               "instructions": "Which action minimizes risk right now?",
               "criteria": {"A": "Proceed with the migration immediately",
                            "B": "Wait for replica lag to clear, then proceed",
                            "C": "Cancel the migration window entirely",
                            "D": "Increase replica count before migrating"}}}}
    resp = post(args.url, req)
    a = resp["answers"]["q1"]
    probs = a["probabilities"]
    check("choice type", a["type"] == "choice")
    check("choice keys", set(probs) == {"A", "B", "C", "D"}, list(probs))
    check("probs sum 1", abs(sum(probs.values()) - 1.0) < 1e-4, sum(probs.values()))
    check("choice in keys", a["choice"] in probs)
    print("  probs:", {k: round(v, 4) for k, v in probs.items()})

    # 3 noul
    req2 = {"model": "smoke", "state": state, "questions": {
        "qy": {"type": "noul",
               "instructions": "Is it safe to start the migration within the next 5 minutes?"}}}
    resp2 = post(args.url, req2)
    a2 = resp2["answers"]["qy"]
    check("noul type", a2["type"] == "noul")
    check("noul in [0,1]", 0.0 <= a2["noul"] <= 1.0, a2)
    print("  p_yes:", round(a2["noul"], 4))

    # 4 multi-question
    req3 = {"model": "smoke", "state": state, "questions": {
        **req["questions"], **req2["questions"]}}
    resp3 = post(args.url, req3)
    check("multi-question", set(resp3["answers"]) == {"q1", "qy"}, list(resp3["answers"]))

    # 5 determinism
    respA = post(args.url, req)
    respB = post(args.url, req)
    pA, pB = respA["answers"]["q1"]["probabilities"], respB["answers"]["q1"]["probabilities"]
    check("determinism", all(abs(pA[k] - pB[k]) < 1e-6 for k in pA))

    # 6 permutation equivariance
    crit = req["questions"]["q1"]["criteria"]
    perm = {"Z": crit["C"], "Y": crit["A"], "X": crit["D"], "W": crit["B"]}
    req_p = {"model": "smoke", "state": state, "questions": {
        "q1": {"type": "choice",
               "instructions": req["questions"]["q1"]["instructions"],
               "criteria": perm}}}
    resp_p = post(args.url, req_p)
    pP = resp_p["answers"]["q1"]["probabilities"]
    mapping = {"Z": "C", "Y": "A", "X": "D", "W": "B"}
    max_dev = max(abs(pP[k] - pA[mapping[k]]) for k in mapping)
    winner_orig = crit[a["choice"]]                       # winning option CONTENT
    winner_perm = perm[resp_p["answers"]["q1"]["choice"]]
    # same-content winner must be preserved; prob shift within bf16 fork noise
    check("permutation: same winner content", winner_orig == winner_perm,
          f"{a['choice']} vs perm pick")
    check("permutation: prob dev < 0.05 (bf16 noise)", max_dev < 0.05,
          f"max_dev={max_dev:.4f} perm={ {k: round(v,4) for k,v in pP.items()} }")

    # 7 latency
    import time
    t0 = time.time()
    post(args.url, req)
    dt = (time.time() - t0) * 1000
    print(f"  single-request latency: {dt:.0f} ms (4-option, 1 question)")

    print(f"\n{ok} passed, {fail} failed")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
