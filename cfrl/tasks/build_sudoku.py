"""Build HF-datasets splits for Sudoku in ELF's conditional format.

Schema (matches embedded-language-flows/wmt14_de-en_*_t5 and data/wmt14_de-en_test_t5_v2):
  condition_input_ids : int64 list  = T5 ids of the spaced puzzle  + EOS
  input_ids           : int32 list  = T5 ids of the spaced solution + EOS
  input, target       : the raw spaced strings
Every cell must map to exactly one T5 token (asserted), so len(ids) == 82 for both fields.

Usage:
  python cfrl/tasks/build_sudoku.py --csv sudoku-extreme/train.csv --out data/sudoku/train \
      --n 200000 --max_rating 30 --seed 0
"""
import argparse, csv, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cfrl.tasks.sudoku import to_spaced, str_to_grid, is_valid_solution  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--min_rating", type=float, default=None)
    ap.add_argument("--max_rating", type=float, default=None)
    ap.add_argument("--min_clues", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--blank", default=".", help="blank symbol in the model string")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from datasets import Dataset

    tok = AutoTokenizer.from_pretrained("t5-small")
    eos = tok.eos_token_id
    cell_ids = {}
    for sym in list("123456789") + [args.blank]:
        ids = tok(sym, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, f"symbol {sym!r} is not a single T5 token: {ids}"
        cell_ids[sym] = ids[0]

    rows = []
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            rating = float(r["rating"])
            q, a = r["question"], r["answer"]
            clues = 81 - q.count(".")
            if args.min_rating is not None and rating < args.min_rating:
                continue
            if args.max_rating is not None and rating > args.max_rating:
                continue
            if args.min_clues is not None and clues < args.min_clues:
                continue
            rows.append((q, a, rating, clues, r["source"]))
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.n]
    print(f"selected {len(rows)} puzzles")

    def encode(s):
        s = s.replace(".", args.blank)
        return [cell_ids[c] for c in s] + [eos]

    recs = {"condition_input_ids": [], "input_ids": [], "input": [], "target": [], "rating": [], "clues": [], "source": []}
    for q, a, rating, clues, src in rows:
        assert is_valid_solution(str_to_grid(a))
        cq, ca = encode(q), encode(a)
        # sanity: the spaced string tokenizes to the same ids
        if len(recs["input"]) < 3:
            assert tok(to_spaced(q.replace(".", args.blank)), add_special_tokens=False)["input_ids"] == cq[:-1], "spaced string tokenization mismatch"
        recs["condition_input_ids"].append(cq)
        recs["input_ids"].append(ca)
        recs["input"].append(to_spaced(q.replace(".", args.blank)))
        recs["target"].append(to_spaced(a))
        recs["rating"].append(rating)
        recs["clues"].append(clues)
        recs["source"].append(src)
    ds = Dataset.from_dict(recs)
    ds = ds.cast_column("input_ids", ds.features["input_ids"].__class__(ds.features["input_ids"].feature.__class__("int32")))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ds.save_to_disk(args.out)
    print(ds)
    print("example:", ds[0]["input"][:40], "->", ds[0]["target"][:40], "| lens", len(ds[0]["condition_input_ids"]), len(ds[0]["input_ids"]))


if __name__ == "__main__":
    main()
