"""v2.4 augmentation: v2.2 volumes restored (v2.3 slimming backfired: ANLI 40k->12k
lost 14 skill, HoVer 18k->8k lost 8.6) + v2.3's fixed GSM8K recipe kept +
iSarcasm dropped (3 tries, zero transfer).

Changes vs v2.2 (see results.md v2.2 section):
  1. GSM8K distractors switched to the gsm8k_v3 "answer-groups" distribution:
     distractors are OTHER train problems' gold answers of similar magnitude
     (v2.2 used gold+-offset perturbations, which anti-correlated with the
     0.3 test distribution -> skill crashed 9.1 -> 0.6).
  2. iSarcasm class-balanced (v2.2 collapsed to always-"no" -> sarcastic F1=0).
  3. Volume slimmed 234k -> ~115k: big wins kept in full (CLINC/BANKING/
     ContractNLI/Humicroedit/NLI4CT), already-strong or low-yield sources
     trimmed (ANLI 40k->12k, WinoGrande 40k->8k, VAST 13k->5k, HoVer 18k->8k,
     ESCI 60k->30k) to cut the dilution that cost FinEntity/MuSR/When2Call/
     cfcolor/API-Bank points in v2.2.

All instruction/criteria/state renderings mirror the DI adapters verbatim;
only train/practice splits are used (never DI-evaluated test splits).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sqlite3
import sys
import unicodedata
import zipfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from prepare_v2 import SCHEMA, h01, render_prefix  # noqa: E402

RAW = Path("$SLM_ROOT/di_work/artifacts/benchmark-suite/raw")
REPOS = RAW / "repos"
SRC = Path("$SLM_ROOT/di_train_src")
SEED = 20260917


def state_str(s) -> str:
    if isinstance(s, str):
        return s
    return json.dumps(s, ensure_ascii=False)


class Out:
    def __init__(self, tok, prefix_budget=3072, option_budget=512):
        self.tok = tok
        self.prefix_budget = prefix_budget
        self.option_budget = option_budget
        self.rows = []
        self.stats = Counter()
        self.caps = {}          # source -> max rows (0 = unlimited)
        self.seen = Counter()   # candidates seen per source (for sampling info)

    def set_caps(self, **caps):
        self.caps = dict(caps)

    def full(self, source) -> bool:
        c = self.caps.get(source, 0)
        return c > 0 and self.seen[source] >= c

    def add(self, source: str, sid, instructions: str, options: list,
            gold_idx: int, state=""):
        self.seen[source] += 1
        if self.full(source):
            return
        if len(options) < 2 or len(options) > 255 or not (0 <= gold_idx < len(options)):
            self.stats[f"drop_bad:{source}"] += 1
            return
        ss = state_str(state)
        prefix = render_prefix(instructions, options, ss)
        p_ids = self.tok(prefix, add_special_tokens=False).input_ids
        if len(p_ids) > self.prefix_budget:
            over = len(p_ids) - self.prefix_budget
            ss2 = "...[state truncated]\n" + ss[int(over * 3.6):]
            prefix = render_prefix(instructions, options, ss2)
            p_ids = self.tok(prefix, add_special_tokens=False).input_ids
            if len(p_ids) > self.prefix_budget:
                self.stats[f"drop_long:{source}"] += 1
                return
            self.stats[f"trunc:{source}"] += 1
        o_ids = []
        for o in options:
            t = self.tok(str(o), add_special_tokens=False).input_ids[-self.option_budget:]
            if not t:
                self.stats[f"drop_opt:{source}"] += 1
                return
            o_ids.append(t)
        dist = [0.0] * len(options)
        dist[gold_idx] = 1.0
        self.rows.append({
            "id": f"aug-{source}-{sid}", "source": "di-train-aug", "upstream": f"aug/{source}",
            "qtype": "choice", "n_options": len(options), "target_idx": gold_idx,
            "target_dist": dist, "prefix_ids": p_ids, "option_ids": o_ids,
            "option_lens": [len(x) for x in o_ids],
        })
        self.stats[f"ok:{source}"] += 1


# ------------------------------------------------------------------ sources
def s_clinc(out: Out):
    obj = json.loads((RAW / "clinc150/data_full.json").read_text())
    labels = sorted({p[1] for p in obj["train"]} | {"oos"})
    descs = ["out of scope: none of the listed intents" if l == "oos" else l.replace("_", " ") for l in labels]
    instr = "Classify the intent of this user request, or choose out of scope if none applies:\n"
    rows = obj["train"] + obj["oos_train"]
    random.Random(3).shuffle(rows)
    for i, (text, label) in enumerate(rows):
        out.add("clinc150", i, instr + text, descs, labels.index(label))


def s_banking(out: Out):
    labels = json.loads((RAW / "banking77/categories.json").read_text())
    instr = "Classify the banking intent of this user request:\n"
    rows = list(csv.DictReader((RAW / "banking77/train.csv").open(newline="", encoding="utf-8")))
    random.Random(3).shuffle(rows)
    for i, r in enumerate(rows):
        out.add("banking77", i, instr + r["text"], labels, labels.index(r["category"]))


def s_anli(out: Out):
    mapping = ["entailment", "neutral", "contradiction"]
    instr = "Classify the relationship between the premise and hypothesis.\nPremise: "
    rows = []
    for pf in sorted(SRC.glob("facebook__anli__*train*.parquet")):
        rows += pq.read_table(pf, columns=["uid", "premise", "hypothesis", "label"]).to_pylist()
    random.Random(7).shuffle(rows)
    for r in rows:
        out.add("anli", r["uid"], instr + r["premise"] + "\nHypothesis: " + r["hypothesis"],
                mapping, int(r["label"]))


def s_nli4ct(out: Out):
    rows = json.loads((REPOS / "nli4ct/practice_test.json").read_text())
    criteria = {"Entailment": "The clinical trial evidence entails the statement.",
                "Contradiction": "The clinical trial evidence contradicts the statement."}
    opts, keys = list(criteria.values()), list(criteria.keys())
    instr0 = "Classify the statement against the supplied clinical trial evidence:\n"
    with zipfile.ZipFile(REPOS / "nli4ct/training_data.zip") as z:
        for uid, row in rows.items():
            section = row["Section_id"]
            state = {}
            for key, role in [("Primary_id", "primary_trial"), ("Secondary_id", "secondary_trial")]:
                if key in row:
                    trial = json.loads(z.read("CT json/" + row[key] + ".json"))
                    state[role] = {"id": row[key], "section": section, "text": trial[section]}
            lab = row.get("Label")
            if lab not in keys:
                continue
            out.add("nli4ct", uid, instr0 + row["Statement"], opts, keys.index(lab), state)


def s_hover(out: Out):
    db = sqlite3.connect(f"file:{RAW}/hover/wiki_wo_links.db?mode=ro", uri=True)
    data = json.loads((REPOS / "cand-hover/data/hover/hover_train_release_v1.1.json").read_text())
    opts = ["The evidence supports the claim.", "The evidence does not support the claim."]
    keys = ["SUPPORTED", "NOT_SUPPORTED"]
    random.Random(9).shuffle(data)
    for r in data:
        if out.full("hover"):
            break
        evidence, ok = [], True
        for t in dict.fromkeys(t for t, _ in r["supporting_facts"]):
            found = db.execute("SELECT id, text FROM documents WHERE id=?",
                               (unicodedata.normalize("NFD", t),)).fetchall()
            if len(found) != 1:
                ok = False
                break
            evidence.append({"title": t, "text": found[0][1]})
        if not ok or r["label"] not in keys:
            out.stats["drop:hover"] += 1
            continue
        out.add("hover", r["uid"], "Is the claim supported by the evidence?", opts,
                keys.index(r["label"]), {"claim": r["claim"], "evidence": evidence})
    db.close()


def s_contractnli(out: Out):
    with zipfile.ZipFile(REPOS / "contractnli/resources/contract-nli.zip") as z:
        data = json.loads(z.read("contract-nli/train.json"))
    criteria = {"Entailment": "The contract entails the hypothesis.",
                "Contradiction": "The contract contradicts the hypothesis.",
                "NotMentioned": "The hypothesis is neither entailed nor contradicted by the contract."}
    opts, keys = list(criteria.values()), list(criteria.keys())
    for doc in data["documents"]:
        ann = doc["annotation_sets"][0]["annotations"]
        for hkey, label in data["labels"].items():
            a = ann.get(hkey)
            if not a or a["choice"] not in keys:
                continue
            out.add("contractnli", f'{doc["id"]}:{hkey}',
                    "Classify the relationship between the contract and this hypothesis:\n" + label["hypothesis"],
                    opts, keys.index(a["choice"]), doc["text"])


def s_isarcasm(out: Out):
    """Class-balanced: task A (binary) 50/50, task C pairs. Task B dropped
    (6 correlated binaries, low DI weight, high volume)."""
    path = REPOS / "isarcasm/train/train.En.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
    pos = [r for r in rows if r["sarcastic"] == "1"]
    neg = [r for r in rows if r["sarcastic"] == "0"]
    rng = random.Random(11)
    rng.shuffle(pos)
    rng.shuffle(neg)
    # balance A: all positives + equal number of negatives
    n_bal = min(len(pos), len(neg))
    for i, r in enumerate(pos[:n_bal] + neg[:n_bal]):
        y = 1 if r["sarcastic"] == "1" else 0
        out.add("isarcasmA", i, "Is this text intended to be sarcastic?",
                ["No", "Yes"], y, r["tweet"])
    # C pairs from the same balanced set (sarcastic tweet vs its rephrase)
    for i, r in enumerate(pos[:n_bal]):
        if not r.get("rephrase"):
            continue
        pair, gold = ([r["rephrase"], r["tweet"]], 1)
        out.add("isarcasmC", i, "Which of these two texts is the sarcastic one?", pair, gold)


def s_humicroedit(out: Out):
    member = "semeval-2020-task-7-dataset/subtask-2/train.csv"
    with zipfile.ZipFile(RAW / "downloads/humicroedit-full.zip") as z:
        rows = list(csv.DictReader(io.StringIO(z.read(member).decode("utf-8-sig"))))
    for r in rows:
        if r["label"] not in {"1", "2"}:
            continue
        crit, ok = {}, True
        for n in (1, 2):
            rendered, cnt = re.subn(r"<[^<>]+/>", lambda _: r[f"edit{n}"], r[f"original{n}"])
            if cnt != 1:
                ok = False
                break
            crit[f"headline_{n}"] = rendered
        if not ok:
            continue
        out.add("humicroedit", r["id"], "Which edited news headline is funnier?",
                list(crit.values()), int(r["label"]) - 1)


def s_vast(out: Out):
    path = RAW / "vast/data/VAST/vast_train.csv"
    labels = ["against", "favor", "neutral"]
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    random.Random(13).shuffle(rows)
    for r in rows:
        lab = int(r["label"])
        if not 0 <= lab < 3:
            continue
        prompt = f"Topic: {r['topic_str']}\nPost: {r['post']}\nDetermine the stance of the post toward the topic."
        out.add("vast", r.get("new_id", r.get("id", "")), prompt, labels, lab)


def _num(n):
    return format(Decimal(n).normalize(), "f")


def s_gsm8k(out: Out):
    """gsm8k_v3-style distractors: other train problems' gold answers of
    similar magnitude (NOT gold+offset perturbations, which anti-correlated
    with the 0.3 test distribution in v2.2)."""
    pf = list(SRC.glob("openai__gsm8k__*train*.parquet"))[0]
    rows = pq.read_table(pf, columns=["question", "answer"]).to_pylist()
    golds = []
    for r in rows:
        try:
            golds.append(Decimal(r["answer"].split("####")[-1].strip().replace(",", "")))
        except Exception:
            golds.append(None)
    # magnitude bands by digit count; pool = golds in same band from other problems
    by_band = {}
    for i, g in enumerate(golds):
        if g is None:
            continue
        by_band.setdefault(len(_num(abs(g)).replace(".", "")), []).append((i, g))
    all_vals = sorted({g for g in golds if g is not None})
    rng = random.Random(SEED)
    order = [i for i, g in enumerate(golds) if g is not None]
    rng.shuffle(order)
    for i in order:
        gold = golds[i]
        band = len(_num(abs(gold)).replace(".", ""))
        pool = [v for _, v in by_band.get(band, []) if _ != i and v != gold]
        pool = list(dict.fromkeys(pool))          # dedupe, keep order
        if len(pool) < 9:                          # widen: nearest magnitudes
            near = sorted(all_vals, key=lambda v: abs(len(_num(abs(v))) - band))
            pool += [v for v in near if v != gold and v not in pool]
        rng2 = random.Random(f"{SEED}:v23:{i}")
        rng2.shuffle(pool)
        for count in (4, 10):
            opts = [_num(gold)] + [_num(x) for x in pool[:count - 1]]
            rng2.shuffle(opts)
            out.add("gsm8k", f"{i}:{count}",
                    "Choose the numeric answer to the problem in state. Do not provide reasoning. This is a named multiple-choice adaptation of GSM8K.",
                    opts, opts.index(_num(gold)),
                    {"question": rows[i]["question"], "task": f"GSM8K deterministic {count}-choice numeric selection"})


def s_winogrande(out: Out):
    pf = list(SRC.glob("allenai__winogrande__*train*.parquet"))[0]
    rows = pq.read_table(pf, columns=["sentence", "option1", "option2", "answer"]).to_pylist()
    random.Random(17).shuffle(rows)
    for i, r in enumerate(rows):
        ans = str(r["answer"])
        if ans not in ("1", "2"):
            continue
        out.add("winogrande", i, "Which option correctly fills the blank?\n" + r["sentence"],
                [r["option1"], r["option2"]], int(ans) - 1)


def s_esci(out: Out):
    ex = pq.read_table(REPOS / "esci/shopping_queries_dataset/shopping_queries_dataset_examples.parquet",
                       filters=[("split", "=", "train")])
    pr = pq.read_table(REPOS / "esci/shopping_queries_dataset/shopping_queries_dataset_products.parquet")
    joined = ex.join(pr, ["product_locale", "product_id"], join_type="left outer")
    criteria = {"E": "Exact: the product satisfies the search query.",
                "S": "Substitute: a product that could substitute for the requested product.",
                "C": "Complement: a product that complements the requested product.",
                "I": "Irrelevant: the product does not address the requested product need."}
    opts, keys = list(criteria.values()), list(criteria.keys())
    rng = random.Random(5)
    rows = joined.to_pylist()
    rng.shuffle(rows)
    per_class = Counter()
    cap_per_class = out.caps.get("esci_per_class", 7500)
    for row in rows:
        lab = row["esci_label"]
        if lab not in keys or per_class[lab] >= cap_per_class or row.get("product_title") is None:
            continue
        per_class[lab] += 1
        product = {k.removeprefix("product_"): row[k] for k in
                   ["product_title", "product_description", "product_bullet_point",
                    "product_brand", "product_color"] if row.get(k) is not None}
        out.add("esci", row["example_id"],
                "Classify the relevance of this product to the search query using the ESCI categories.",
                opts, keys.index(lab), {"search_query": row["query"], "product": product})
        if all(per_class[k] >= cap_per_class for k in keys):
            break


# ------------------------------------------------------------------ main
CAPS = {
    "clinc150": 0,        # all ~15k
    "banking77": 0,       # all ~10k
    "anli": 40000,        # RESTORED (v2.3's 12k lost 14 skill)
    "nli4ct": 0,          # ~200
    "hover": 0,           # RESTORED all ~18k (v2.3's 8k lost 8.6 skill)
    "contractnli": 0,     # ~5.8k
    "humicroedit": 0,     # ~8.4k
    "vast": 13000,        # RESTORED (v2.3's 5k lost 4.5)
    "gsm8k": 8000,        # v2.3 fixed recipe (gsm8k_v3-style distractors)
    "winogrande": 0,      # all ~40k (v2.2 volume)
    "esci_per_class": 15000,  # RESTORED 60k total (v2.3's 30k lost 4.8)
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="$SLM_ROOT/models/Qwen3.5-0.8B-Base")
    ap.add_argument("--out_dir", default="$SLM_ROOT/prepared_v24_aug")
    ap.add_argument("--dev_n", type=int, default=2000)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    out = Out(tok)
    out.set_caps(**CAPS)

    for fn in (s_clinc, s_banking, s_anli, s_nli4ct, s_hover, s_contractnli,
               s_humicroedit, s_vast, s_gsm8k, s_winogrande, s_esci):
        print(f"--- {fn.__name__}", flush=True)
        try:
            fn(out)
        except Exception as e:
            import traceback
            print(f"  ERROR in {fn.__name__}: {e!r}", flush=True)
            traceback.print_exc()
            out.stats[f"error:{fn.__name__}"] += 1
        print(f"  rows so far: {len(out.rows)}", flush=True)

    dev = [r for r in out.rows if h01(r["id"]) < int(args.dev_n / max(len(out.rows), 1) * 10000)]
    dev_ids = {id(r) for r in dev[:args.dev_n]}
    train = [r for r in out.rows if id(r) not in dev_ids]
    dev = [r for r in out.rows if id(r) in dev_ids]

    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    for name, rs in (("aug_train", train), ("aug_dev", dev)):
        cols = {k: [r[k] for r in rs] for k in SCHEMA.names}
        pq.write_table(pa.table(cols, schema=SCHEMA), od / f"{name}.parquet")
        print(f"wrote {name}: {len(rs)}", flush=True)

    big = sum(1 for r in out.rows if r["n_options"] > 32)
    print("option-count profile: >32-option rows =", big,
          "| max =", max((r["n_options"] for r in out.rows), default=0), flush=True)
    (od / "aug_stats.json").write_text(json.dumps(
        {"stats": dict(out.stats), "n_train": len(train), "n_dev": len(dev),
         "gt32_option_rows": big, "caps": CAPS}, indent=1))
    print(json.dumps(dict(out.stats), indent=1), flush=True)


if __name__ == "__main__":
    main()
