"""Build the Game24 datasets, split by number set.
Every multiset of four numbers in 1..13 that can reach 24 is assigned to the training or the held-out side;
the model never sees any ordering of a held-out set. Each ordering of a training set is one training example
with one random valid derivation as the SFT target; each ordering of a held-out set is one evaluation prompt.
Usage: python cfrl/tasks/build_game24.py --out_dir data/game24 [--held_frac 0.2 --seed 0]
(The released data/game24 was produced by an earlier version of this procedure: 1,177 training sets with
 13,150 orderings and 168 held-out sets with 1,601 orderings. This script gives a split of the same form, not
 that exact one; a different --seed gives a different split of the sets.)"""
import argparse, itertools, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cfrl.tasks.countdown import apply, format_condition, format_target, OPS  # noqa: E402


def derivation(nums, target, rng):
    """A random valid chain of binary operations from `nums` to `target`, or None."""
    if len(nums) == 1:
        return [] if nums[0] == target else None
    idx = list(itertools.permutations(range(len(nums)), 2)); rng.shuffle(idx)
    for i, j in idx:
        a, b = nums[i], nums[j]; rest = [v for k, v in enumerate(nums) if k not in (i, j)]
        ops = list(OPS); rng.shuffle(ops)
        for op in ops:
            r = apply(a, b, op)
            if r is None or r > 9999: continue
            tail = derivation(rest + [r], target, rng)
            if tail is not None: return [f"{a}{op}{b}={r}"] + tail
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", required=True); ap.add_argument("--held_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    from transformers import AutoTokenizer
    from datasets import Dataset
    tok = AutoTokenizer.from_pretrained("t5-small"); eos = tok.eos_token_id; rng = random.Random(a.seed)
    sets = [s for s in itertools.combinations_with_replacement(range(1, 14), 4) if derivation(list(s), 24, rng) is not None]
    rng.shuffle(sets); n_held = round(a.held_frac * len(sets)); held, train = sets[:n_held], sets[n_held:]
    print(f"{len(sets)} solvable sets: {len(train)} training, {len(held)} held-out")
    for name, group in (("train", train), ("valid", held)):
        recs = {k: [] for k in ["condition_input_ids", "input_ids", "input", "target", "nums", "tgt", "n_nums"]}
        for s in group:
            for order in sorted(set(itertools.permutations(s))):
                eqs = derivation(list(order), 24, rng); c, t = format_condition(order, 24), format_target(eqs)
                recs["condition_input_ids"].append(tok(c, add_special_tokens=False)["input_ids"] + [eos])
                recs["input_ids"].append(tok(t, add_special_tokens=False)["input_ids"] + [eos])
                recs["input"].append(c); recs["target"].append(t); recs["nums"].append(list(order)); recs["tgt"].append(24); recs["n_nums"].append(4)
        if name == "valid": recs["index"] = list(range(len(recs["input"])))
        ds = Dataset.from_dict(recs); ds.save_to_disk(os.path.join(a.out_dir, name)); print(name, ds)


if __name__ == "__main__":
    main()
