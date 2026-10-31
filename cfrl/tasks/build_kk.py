"""Build Knights-and-Knaves ELF-format datasets. Usage:
python cfrl/tasks/build_kk.py --n 300000 --out data/kk/train --seed 0 [--nmin 4 --nmax 6] [--exclude DIR]"""
import argparse, os, sys, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cfrl.tasks.kk import gen_instance, format_condition, format_target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--nmin", type=int, default=4); ap.add_argument("--nmax", type=int, default=6)
    ap.add_argument("--exclude", default=None); ap.add_argument("--index", action="store_true")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from datasets import Dataset, load_from_disk
    tok = AutoTokenizer.from_pretrained("t5-small"); eos = tok.eos_token_id
    banned = set()
    if a.exclude:
        banned = set(load_from_disk(a.exclude)["input"])
    rng = random.Random(a.seed); seen = set()
    recs = {k: [] for k in ["condition_input_ids", "input_ids", "input", "target", "n_nums"]}
    while len(recs["input"]) < a.n:
        n = rng.randint(a.nmin, a.nmax)
        try: sts, sol = gen_instance(n, rng)
        except RuntimeError: continue
        c = format_condition(n, sts)
        if c in seen or c in banned: continue
        seen.add(c)
        t = format_target(n, sol)
        recs["condition_input_ids"].append(tok(c, add_special_tokens=False)["input_ids"] + [eos])
        recs["input_ids"].append(tok(t, add_special_tokens=False)["input_ids"] + [eos])
        recs["input"].append(c); recs["target"].append(t); recs["n_nums"].append(n)
    if a.index: recs["index"] = list(range(a.n))
    ds = Dataset.from_dict(recs)
    ds.save_to_disk(a.out); print(ds)
    ml_c = max(len(x) for x in recs["condition_input_ids"]); ml_t = max(len(x) for x in recs["input_ids"])
    print("example:", ds[0]["input"], "||", ds[0]["target"], f"|| max cond ids {ml_c} max tgt ids {ml_t}")


if __name__ == "__main__":
    main()
