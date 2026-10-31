"""Countdown (numbers game): from N numbers reach a target with +,-,*,/ (each number used at most once,
intermediate results positive integers). Text format (Ye et al. 2024 style):
  condition: "97 38 3 17 -> 14"          target: "97-38=59 , 59-17=42 , 42/3=14"
Utilities: forward generation of solvable problems with one trace, a memoised solvability oracle
(remaining multiset + target), a full-derivation verifier, and per-equation (process) rewards.
"""
from __future__ import annotations
import random, re
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

OPS = ("+", "-", "*", "/")


def apply(a: int, b: int, op: str) -> Optional[int]:
    if op == "+": return a + b
    if op == "*": return a * b
    if op == "-": return a - b if a - b > 0 else None
    if op == "/": return a // b if b != 0 and a % b == 0 else None
    return None


def generate(n_nums: int, rng: random.Random, lo: int = 1, hi: int = 99, tlo: int = 10, thi: int = 100,
             max_tries: int = 1000) -> Tuple[List[int], int, List[str]]:
    """Sample numbers and a random valid derivation whose final value is in [tlo, thi].
    Returns (numbers, target, equations). Every intermediate is a positive integer."""
    for _ in range(max_tries):
        nums = [rng.randint(lo, hi) for _ in range(n_nums)]
        pool = list(nums); eqs = []
        ok = True
        while len(pool) > 1:
            i, j = rng.sample(range(len(pool)), 2)
            a, b = pool[i], pool[j]
            cands = []
            for op in OPS:
                for x, y in ((a, b), (b, a)):
                    r = apply(x, y, op)
                    if r is not None and r <= 9999:
                        cands.append((x, y, op, r))
            if not cands:
                ok = False; break
            x, y, op, r = rng.choice(cands)
            eqs.append(f"{x}{op}{y}={r}")
            pool = [v for k, v in enumerate(pool) if k not in (i, j)] + [r]
        if ok and tlo <= pool[0] <= thi:
            return nums, pool[0], eqs
    raise RuntimeError("generation failed")


@lru_cache(maxsize=2_000_000)
def solvable(nums: Tuple[int, ...], target: int) -> bool:
    """Can the multiset `nums` (sorted tuple) reach `target` using each number at most once?"""
    if target in nums:
        return True
    n = len(nums)
    if n == 1:
        return False
    for i in range(n):
        for j in range(i + 1, n):
            a, b = nums[i], nums[j]
            rest = nums[:i] + nums[i + 1:j] + nums[j + 1:]
            for op in OPS:
                for x, y in ((a, b), (b, a)):
                    r = apply(x, y, op)
                    if r is None or r > 9999:
                        continue
                    if solvable(tuple(sorted(rest + (r,))), target):
                        return True
                    if op in ("+", "*"):
                        break
    return False


EQ_RE = re.compile(r"^\s*(\d+)\s*([+\-*/])\s*(\d+)\s*=\s*(\d+)\s*$")


def parse_equations(text: str) -> List[Tuple[Optional[Tuple[int, str, int, int]], str]]:
    """Split model output on ',' ; return [(parsed or None, raw)]."""
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        m = EQ_RE.match(part)
        out.append(((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))) if m else None, part))
    return out


def step_rewards(nums: Sequence[int], target: int, text: str, check_solvable: bool = True) -> Tuple[List[float], dict]:
    """Per-equation oracle process reward and sequence metrics for a derivation `text`.
    Equation k gets 1 iff (a) it parses, (b) both operands are available in the current pool,
    (c) the arithmetic is right (positive integer), and (d) the remaining pool can still reach the target.
    Returns (per_eq rewards, {"correct": final==target with all steps valid and exactly n-1 steps,
                              "valid_frac", "n_eq", "first_bad"})."""
    pool = sorted(nums)
    eqs = parse_equations(text)
    rewards = []
    all_valid = True
    for k, (p, raw) in enumerate(eqs):
        r_k = 0.0
        if p is not None and all_valid:
            a, op, b, r = p
            tmp = list(pool)
            if a in tmp:
                tmp.remove(a)
                if b in tmp:
                    tmp.remove(b)
                    if apply(a, b, op) == r:
                        new_pool = sorted(tmp + [r])
                        if (not check_solvable) or solvable(tuple(new_pool), target):
                            r_k = 1.0
                            pool = new_pool
        if r_k == 0.0:
            all_valid = False
        rewards.append(r_k)
    n_needed = len(nums) - 1
    correct = all_valid and len(eqs) == n_needed and len(pool) == 1 and pool[0] == target
    first_bad = next((k for k, v in enumerate(rewards) if v == 0.0), -1)
    return rewards, {"correct": float(correct), "valid_frac": (sum(rewards) / n_needed) if n_needed else 0.0,
                     "n_eq": len(eqs), "first_bad": first_bad}


def format_condition(nums: Sequence[int], target: int) -> str:
    return " ".join(str(v) for v in nums) + " -> " + str(target)


def format_target(eqs: Sequence[str]) -> str:
    return " , ".join(eqs)



def canon(text: str) -> str:
    """Canonicalise a derivation to the dataset format "a+b=c , c-d=e": strips spaces inside equations and
    joins with " , ". Model outputs decoded by the T5 tokenizer lose the space before ',' (clean-up), so
    re-tokenising raw text gives different pieces than the model's own ids; always canonicalise first."""
    eqs = [raw.strip() for _, raw in parse_equations(text)]
    return " , ".join(e.replace(" ", "") for e in eqs)
