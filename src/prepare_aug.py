"""v2.2 augmentation: convert DI-benchmark TRAIN splits into decision rows.

Mirrors the EXACT instruction/criteria/state formats the DI adapters use for
each benchmark (normalize_direct.py / normalize_text.py / adapters_*.py), so
training distribution matches evaluation distribution — but built ONLY from
train splits (never the test splits DI evaluates on).

Sources (all already on disk under $SLM_ROOT/di_work + $SLM_ROOT/di_train_src):
  CLINC150 train+oos_train (15.1k)   BANKING77 train (10k)
  ANLI train r1-r3 (cap 40k)         NLI4CT practice (2.1k)
  HoVer train (18.2k, wiki db)       ContractNLI train (423 docs x 17 hyp)
  iSarcasm En train (A/B/C styles)   Humicroedit subtask-2 train (9.4k)
  VAST train (32k)                   GSM8K train (7.5k x {4,10}-choice)
  WinoGrande train (9.7k)            ESCI train (stratified 60k)

Output: same parquet schema as prepare_v2 (prefix_ids/option_ids/...),
splits: aug_train / aug_dev (2k held out by hash for monitoring).

State rendering mirrors systemone_server._state_to_str: str passes through,
dict/list -> json.dumps(ensure_ascii=False).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
SRC = Path("$SLM_ROOT/di_train_src")          # HF-downloaded train parquets
SEED = 20260917                              # DI's own seed for GSM8K recipe


def state_str(s) -> str:
    if isinstance(s, str):
        return s
    return json.dumps(s, ensure_ascii=False)


def keys_for(n: int) -> list[str]:
    """DI choice_row key convention: A.. up to 26, else option_i."""
    return [chr(65 + i) if n <= 26 else f"option_{i}" for i in range(n)]


class Out:
    def __init__(self, tok, prefix_budget=3072, option_budget=512):
        self.tok = tok
        self.prefix_budget = prefix_budget
        self.option_budget = option_budget
        self.rows = []
        self.stats = Counter()

    def add(self, source: str, sid, instructions: str, options: list[str],
            gold_idx: int, state=""):
        if len(options) < 2 or len(options) > 255 or not (0 <= gold_idx < len(options)):
            self.stats[f"drop_bad:{source}"] += 1
            return
        ss = state_str(state)
        prefix = render_prefix(instructions, options, ss)
        p_ids = self.tok(prefix, add_special_tokens=False).input_ids
        if len(p_ids) > self.prefix_budget:
            over = len(p_ids) - self.prefix_budget
            # protect head (System/Question/Options): trim STATE from its front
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
def s_clinc(out: Out, cap=0):
    obj = json.loads((RAW / "clinc150/data_full.json").read_text())
    labels = sorted({p[1] for p in obj["train"]} | {"oos"})
    descs = ["out of scope: none of the listed intents" if l == "oos" else l.replace("_", " ") for l in labels]
    instr = "Classify the intent of this user request, or choose out of scope if none applies:\n"
    rows = obj["train"] + obj["oos_train"]
    for i, (text, label) in enumerate(rows):
        out.add("clinc150", i, instr + text, descs, labels.index(label))


def s_banking(out: Out, cap=0):
    labels = json.loads((RAW / "banking77/categories.json").read_text())
    instr = "Classify the banking intent of this user request:\n"
    with (RAW / "banking77/train.csv").open(newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            out.add("banking77", i, instr + r["text"], labels, labels.index(r["category"]))


def s_anli(out: Out, cap=40000):
    mapping = ["entailment", "neutral", "contradiction"]
    instr = "Classify the relationship between the premise and hypothesis.\nPremise: "
    rows = []
    import glob as _g
    for pf in sorted(SRC.glob("facebook__anli__*train*.parquet")):
        rows += pq.read_table(pf, columns=["uid", "premise", "hypothesis", "label"]).to_pylist()
    rng = random.Random(7)
    rng.shuffle(rows)
    for r in rows[:cap]:
        out.add("anli", r["uid"], instr + r["premise"] + "\nHypothesis: " + r["hypothesis"],
                mapping, int(r["label"]))


def s_nli4ct(out: Out, cap=0):
    rows = json.loads((REPOS / "nli4ct/practice_test.json").read_text())
    criteria = {"Entailment": "The clinical trial evidence entails the statement.",
                "Contradiction": "The clinical trial evidence contradicts the statement."}
    opts = list(criteria.values())
    keys = list(criteria.keys())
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
                out.stats["drop_nolabel:nli4ct"] += 1
                continue
            out.add("nli4ct", uid, instr0 + row["Statement"], opts, keys.index(lab), state)


def s_hover(out: Out, cap=0):
    db = sqlite3.connect(f"file:{RAW}/hover/wiki_wo_links.db?mode=ro", uri=True)
    data = json.loads((REPOS / "cand-hover/data/hover/hover_train_release_v1.1.json").read_text())
    opts = ["The evidence supports the claim.", "The evidence does not support the claim."]
    keys = ["SUPPORTED", "NOT_SUPPORTED"]
    for r in data:
        evidence = []
        ok = True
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


def s_contractnli(out: Out, cap=0):
    with zipfile.ZipFile(REPOS / "contractnli/resources/contract-nli.zip") as z:
        data = json.loads(z.read("contract-nli/train.json"))
    criteria = {"Entailment": "The contract entails the hypothesis.",
                "Contradiction": "The contract contradicts the hypothesis.",
                "NotMentioned": "The hypothesis is neither entailed nor contradicted by the contract."}
    opts = list(criteria.values())
    keys = list(criteria.keys())
    for doc in data["documents"]:
        ann = doc["annotation_sets"][0]["annotations"]
        for hkey, label in data["labels"].items():
            a = ann.get(hkey)
            if not a or a["choice"] not in keys:
                continue
            out.add("contractnli", f'{doc["id"]}:{hkey}',
                    "Classify the relationship between the contract and this hypothesis:\n" + label["hypothesis"],
                    opts, keys.index(a["choice"]), doc["text"])


def s_isarcasm(out: Out, cap=0):
    path = REPOS / "isarcasm/train/train.En.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labels6 = ["sarcasm", "irony", "satire", "understatement", "overstatement", "rhetorical_question"]
    rng = random.Random(11)
    for i, r in enumerate(rows):
        tweet, reph = r["tweet"], r["rephrase"]
        # C-style pair (random order)
        pair = [tweet, reph]
        gold = 0
        if r["sarcastic"] == "1":
            if rng.random() < 0.5:
                pair = [reph, tweet]
                gold = 1
        else:
            gold = -1  # neither sarcastic -> skip C (no valid gold)
        if gold >= 0:
            out.add("isarcasmC", i, "Which of these two texts is the sarcastic one?",
                    pair, gold)
        # A-style
        out.add("isarcasmA", i, "Is this text intended to be sarcastic?",
                ["No", "Yes"], int(r["sarcastic"] == "1"), tweet)
        # B-style (6 independent binary questions)
        for lab in labels6:
            if r.get(lab) in ("0", "1"):
                out.add("isarcasmB", f"{i}:{lab}",
                        f"Does this text exhibit {lab.replace('_', ' ')}? Evaluate this category independently.",
                        ["No", "Yes"], int(r[lab] == "1"), tweet)


def s_humicroedit(out: Out, cap=0):
    member = "semeval-2020-task-7-dataset/subtask-2/train.csv"
    with zipfile.ZipFile(RAW / "downloads/humicroedit-full.zip") as z:
        rows = list(csv.DictReader(io.StringIO(z.read(member).decode("utf-8-sig"))))
    for r in rows:
        if r["label"] not in {"1", "2"}:
            continue
        crit = {}
        ok = True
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


def s_vast(out: Out, cap=0):
    path = RAW / "vast/data/VAST/vast_train.csv"
    labels = ["against", "favor", "neutral"]
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lab = int(r["label"])
            if not 0 <= lab < 3:
                continue
            prompt = f"Topic: {r['topic_str']}\nPost: {r['post']}\nDetermine the stance of the post toward the topic."
            out.add("vast", r.get("new_id", r.get("id", "")), prompt, labels, lab)


def _num(n):
    return format(n.normalize(), "f")


def s_gsm8k(out: Out, cap=0):
    pf = list(SRC.glob("openai__gsm8k__*train*.parquet"))[0]
    rows = pq.read_table(pf, columns=["question", "answer"]).to_pylist()
    for i, r in enumerate(rows):
        try:
            gold = Decimal(r["answer"].split("####")[-1].strip().replace(",", ""))
            pool = sorted(({gold + Decimal(d) for d in [-10, -5, -2, -1, 1, 2, 5, 10]} |
                           {gold * 2, gold * 10} |
                           ({gold // 2} if gold >= 0 else set())) - {gold})
        except Exception:
            out.stats["drop_badnum:gsm8k"] += 1
            continue
        if len(pool) < 9:
            continue
        random.Random(f"{SEED}:GSM:{i}").shuffle(pool)
        for count in (4, 10):
            opts = [_num(gold)] + [_num(x) for x in pool[:count - 1]]
            order = list(range(count))
            random.Random(f"{SEED}:GSM:{i}:{count}").shuffle(order)
            ordered = [opts[j] for j in order]
            out.add("gsm8k", f"{i}:{count}",
                    "Choose the numeric answer to the problem in state. Do not provide reasoning. This is a named multiple-choice adaptation of GSM8K.",
                    ordered, ordered.index(_num(gold)),
                    {"question": r["question"], "task": f"GSM8K deterministic {count}-choice numeric selection"})


def s_winogrande(out: Out, cap=0):
    pf = list(SRC.glob("allenai__winogrande__*train*.parquet"))[0]
    rows = pq.read_table(pf, columns=["sentence", "option1", "option2", "answer"]).to_pylist()
    for i, r in enumerate(rows):
        ans = str(r["answer"])
        if ans not in ("1", "2"):
            continue
        out.add("winogrande", i, "Which option correctly fills the blank?\n" + r["sentence"],
                [r["option1"], r["option2"]], int(ans) - 1)


def s_esci(out: Out, cap_per_class=15000):
    ex = pq.read_table(REPOS / "esci/shopping_queries_dataset/shopping_queries_dataset_examples.parquet",
                       filters=[("split", "=", "train")])
    pr = pq.read_table(REPOS / "esci/shopping_queries_dataset/shopping_queries_dataset_products.parquet")
    joined = ex.join(pr, ["product_locale", "product_id"], join_type="left outer")
    criteria = {"E": "Exact: the product satisfies the search query.",
                "S": "Substitute: a product that could substitute for the requested product.",
                "C": "Complement: a product that complements the requested product.",
                "I": "Irrelevant: the product does not address the requested product need."}
    opts = list(criteria.values())
    keys = list(criteria.keys())
    rng = random.Random(5)
    per_class = Counter()
    rows = joined.to_pylist()
    rng.shuffle(rows)
    for row in rows:
        lab = row["esci_label"]
        if lab not in keys or per_class[lab] >= cap_per_class:
            continue
        if row.get("product_title") is None:
            continue
        per_class[lab] += 1
        product = {k.removeprefix("product_"): row[k] for k in
                   ["product_title", "product_description", "product_bullet_point",
                    "product_brand", "product_color"] if row.get(k) is not None}
        out.add("esci", row["example_id"],
                "Classify the relevance of this product to the search query using the ESCI categories.",
                opts, keys.index(lab), {"search_query": row["query"], "product": product})
        if all(v >= cap_per_class for v in per_class.values()):
            break


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="$SLM_ROOT/models/Qwen3.5-0.8B-Base")
    ap.add_argument("--out_dir", default="$SLM_ROOT/prepared_v2_aug")
    ap.add_argument("--dev_n", type=int, default=2000)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    out = Out(tok)

    for fn in (s_clinc, s_banking, s_anli, s_nli4ct, s_hover, s_contractnli,
               s_isarcasm, s_humicroedit, s_vast, s_gsm8k, s_winogrande, s_esci):
        print(f"--- {fn.__name__}", flush=True)
        try:
            fn(out)
        except Exception as e:
            print(f"  ERROR in {fn.__name__}: {e!r}", flush=True)
            out.stats[f"error:{fn.__name__}"] += 1
        print(f"  rows so far: {len(out.rows)}", flush=True)

    # split off a small dev by hash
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

    nopt = Counter(min(r["n_options"], 200) for r in out.rows)
    big = sum(v for k, v in nopt.items() if k > 32)
    print("option-count profile: >32-option rows =", big,
          "| max =", max(nopt) if nopt else 0, flush=True)
    (od / "aug_stats.json").write_text(json.dumps(
        {"stats": dict(out.stats), "n_train": len(train), "n_dev": len(dev),
         "gt32_option_rows": big}, indent=1))
    print(json.dumps(dict(out.stats), indent=1), flush=True)


if __name__ == "__main__":
    main()
