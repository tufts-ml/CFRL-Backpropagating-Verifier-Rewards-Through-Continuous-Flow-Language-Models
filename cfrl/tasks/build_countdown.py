"""Generate Countdown problems and save ELF-format HF datasets.
Usage: python cfrl/tasks/build_countdown.py --n_nums 5 --n 500000 --out data/countdown/train --seed 0
Columns: condition_input_ids, input_ids (T5 ids + EOS), input, target, nums (list), tgt (int), n_nums.
One random valid derivation per problem is stored as the SFT target; evaluation accepts ANY valid derivation.
"""
import argparse, os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cfrl.tasks.countdown import generate, format_condition, format_target  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_nums", type=int, default=5); ap.add_argument("--n", type=int, default=500000)
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--lo", type=int, default=1); ap.add_argument("--hi", type=int, default=99)
    ap.add_argument("--tlo", type=int, default=10); ap.add_argument("--thi", type=int, default=100); ap.add_argument("--exclude", default=None,
                    help="dataset dir whose (nums,target) pairs must not appear (dedupe valid/test vs train)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from datasets import Dataset, load_from_disk
    tok = AutoTokenizer.from_pretrained("t5-small"); eos = tok.eos_token_id
    banned = set()
    if a.exclude:
        d = load_from_disk(a.exclude); banned = set(zip((tuple(x) for x in d["nums"]), d["tgt"]))
    rng = random.Random(a.seed); seen = set(); recs = {k: [] for k in ["condition_input_ids", "input_ids", "input", "target", "nums", "tgt", "n_nums"]}
    while len(recs["input"]) < a.n:
        nums, t, eqs = generate(a.n_nums, rng, lo=a.lo, hi=a.hi, tlo=a.tlo, thi=a.thi)
        key = (tuple(nums), t)
        if key in seen or key in banned: continue
        seen.add(key)
        c, s = format_condition(nums, t), format_target(eqs)
        recs["condition_input_ids"].append(tok(c, add_special_tokens=False)["input_ids"] + [eos])
        recs["input_ids"].append(tok(s, add_special_tokens=False)["input_ids"] + [eos])
        recs["input"].append(c); recs["target"].append(s); recs["nums"].append(list(nums)); recs["tgt"].append(int(t)); recs["n_nums"].append(a.n_nums)
    if a.index: recs["index"] = list(range(a.n))
    ds = Dataset.from_dict(recs)
    ds = ds.cast_column("input_ids", ds.features["input_ids"].__class__(ds.features["input_ids"].feature.__class__("int32")))
    ds.save_to_disk(a.out); print(ds); print("example:", ds[0]["input"], "||", ds[0]["target"])


if __name__ == "__main__":
    main()
