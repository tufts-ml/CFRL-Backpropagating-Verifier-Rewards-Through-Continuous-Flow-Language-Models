"""9x9 Sudoku utilities: solver, generator, string codec, and verifiable rewards.

Grid encoding: an 81-char string, row-major, digits '1'-'9', '*' for empty
('.' and '0' are accepted on input).
Sequence encoding for the model (one token per cell, T5 sentencepiece):
cells separated by spaces, e.g. "5 3 * * 7 * * * * 6 ..." (81 items). '*' is chosen
because ' *' is a single T5 token (id 1429) whereas ' .' / ' 0' / ' _' split into two.
"""
from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import numpy as np

N = 9
EMPTY = "*"
BLANKS = {"*", ".", "0", "#"}


# ----------------------------------------------------------------------------- codec
def grid_to_str(grid: Sequence[int]) -> str:
    return "".join(EMPTY if v == 0 else str(v) for v in grid)


def str_to_grid(s: str) -> List[int]:
    s = s.replace(" ", "")
    assert len(s) == 81, f"expected 81 chars, got {len(s)}"
    return [0 if c in BLANKS else int(c) for c in s]


def to_spaced(s: str) -> str:
    """'53..7....' -> '5 3 . . 7 . . . .' (one model token per cell)."""
    return " ".join(s.replace(" ", ""))


def from_spaced(text: str) -> str:
    """Model output -> 81-char string. Tolerant: keeps only digit/blank items, pads/truncates."""
    items = []
    for tok in text.split():
        for ch in tok:
            if ch.isdigit() or ch in BLANKS:
                items.append(EMPTY if ch in BLANKS else ch)
    items = items[:81]
    items += [EMPTY] * (81 - len(items))
    return "".join(items)


# ----------------------------------------------------------------------------- checks
def _units() -> List[List[int]]:
    units = []
    for r in range(N):
        units.append([r * N + c for c in range(N)])
    for c in range(N):
        units.append([r * N + c for r in range(N)])
    for br in range(3):
        for bc in range(3):
            units.append([(br * 3 + r) * N + bc * 3 + c for r in range(3) for c in range(3)])
    return units


UNITS = _units()
CELL_UNITS = [[u for u in range(27) if i in UNITS[u]] for i in range(81)]


def is_valid_solution(sol: Sequence[int]) -> bool:
    if len(sol) != 81 or any(v < 1 or v > 9 for v in sol):
        return False
    return all(sorted(sol[i] for i in u) == list(range(1, 10)) for u in UNITS)


def n_conflicts(sol: Sequence[int]) -> int:
    """Number of (unit, digit) duplicate incidences; 0 iff every filled unit is a permutation."""
    cnt = 0
    for u in UNITS:
        vals = [sol[i] for i in u if 1 <= sol[i] <= 9]
        cnt += len(vals) - len(set(vals))
    return cnt


# ----------------------------------------------------------------------------- solver
def solve(grid: Sequence[int], max_solutions: int = 1, rng: Optional[random.Random] = None) -> List[List[int]]:
    """Backtracking solver with MRV. Returns up to max_solutions solutions."""
    g = list(grid)
    cand = [set() for _ in range(81)]
    sols: List[List[int]] = []

    def options(i: int) -> set:
        used = set()
        for u in CELL_UNITS[i]:
            for j in UNITS[u]:
                if g[j]:
                    used.add(g[j])
        return set(range(1, 10)) - used

    def rec() -> bool:
        best, best_opts = -1, None
        for i in range(81):
            if g[i] == 0:
                o = options(i)
                if not o:
                    return False
                if best_opts is None or len(o) < len(best_opts):
                    best, best_opts = i, o
                    if len(o) == 1:
                        break
        if best == -1:
            sols.append(list(g))
            return len(sols) >= max_solutions
        opts = list(best_opts)
        if rng is not None:
            rng.shuffle(opts)
        for v in opts:
            g[best] = v
            if rec():
                return True
            g[best] = 0
        return False

    rec()
    return sols


def generate(n_clues: int, rng: random.Random, unique: bool = True) -> Tuple[str, str]:
    """Generate (puzzle, solution) 81-char strings with exactly n_clues givens.

    Fills a random full grid, then removes cells in random order while the puzzle stays
    uniquely solvable (if unique=True). If uniqueness blocks reaching n_clues, returns the
    puzzle with the fewest clues reached (>= n_clues).
    """
    full = solve([0] * 81, max_solutions=1, rng=rng)[0]
    puzzle = list(full)
    order = list(range(81))
    rng.shuffle(order)
    clues = 81
    for i in order:
        if clues <= n_clues:
            break
        v = puzzle[i]
        puzzle[i] = 0
        if unique and len(solve(puzzle, max_solutions=2)) != 1:
            puzzle[i] = v
        else:
            clues -= 1
    return grid_to_str(puzzle), grid_to_str(full)


# ----------------------------------------------------------------------------- rewards
def cell_rewards(puzzle: str, hyp: str, sol: str) -> np.ndarray:
    """Per-cell reward in {0,1}: 1 iff the hypothesis digit equals the solution digit.
    Given cells count too (the model must copy them). Length 81."""
    h = str_to_grid(hyp)
    s = str_to_grid(sol)
    return np.array([1.0 if h[i] == s[i] else 0.0 for i in range(81)], dtype=np.float32)


def sequence_reward(puzzle: str, hyp: str, sol: str) -> dict:
    """Sequence-level rewards: solved (0/1), cell accuracy, fraction of empty cells correct,
    conflict count, and givens preserved."""
    p = str_to_grid(puzzle)
    h = str_to_grid(hyp)
    s = str_to_grid(sol)
    empty = [i for i in range(81) if p[i] == 0]
    acc = sum(h[i] == s[i] for i in range(81)) / 81.0
    acc_empty = sum(h[i] == s[i] for i in empty) / max(1, len(empty))
    givens_ok = all(h[i] == p[i] for i in range(81) if p[i] != 0)
    return {
        "solved": float(is_valid_solution(h) and givens_ok),
        "cell_acc": acc,
        "empty_acc": acc_empty,
        "conflicts": float(n_conflicts(h)),
        "givens_ok": float(givens_ok),
    }



# ----------------------------------------------------------------------------- label-free verifier
def unit_ok_frac(h: Sequence[int]) -> float:
    """Fraction of the 27 units whose filled digits are all distinct and complete (a permutation)."""
    return sum(1 for u in UNITS if sorted(h[i] for i in u) == list(range(1, 10))) / 27.0


def per_cell_verify(puzzle: str, hyp: str) -> np.ndarray:
    """Label-free per-cell reward in {0,1}: cell i gets 1 iff it holds a digit, does not clash with any
    other cell in its row/column/box, and (if given) equals the given digit. No reference solution used."""
    p = str_to_grid(puzzle)
    h = str_to_grid(hyp)
    out = np.zeros(81, dtype=np.float32)
    for i in range(81):
        v = h[i]
        if v < 1 or v > 9:
            continue
        if p[i] != 0 and v != p[i]:
            continue
        clash = False
        for u in CELL_UNITS[i]:
            for j in UNITS[u]:
                if j != i and h[j] == v:
                    clash = True
                    break
            if clash:
                break
        out[i] = 0.0 if clash else 1.0
    return out


def verifier_reward(puzzle: str, hyp: str) -> dict:
    """Label-free sequence rewards: valid (0/1: complete valid grid preserving givens),
    dense = 0.5*unit_ok_frac + 0.5*givens_preserved_frac."""
    p = str_to_grid(puzzle)
    h = str_to_grid(hyp)
    givens = [i for i in range(81) if p[i] != 0]
    gfrac = sum(1 for i in givens if h[i] == p[i]) / max(1, len(givens))
    valid = float(is_valid_solution(h) and gfrac == 1.0)
    return {"valid": valid, "dense": 0.5 * unit_ok_frac(h) + 0.5 * gfrac, "givens_frac": gfrac}
