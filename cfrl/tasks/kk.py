"""Knights-and-Knaves: n islanders, each a knight (truth-teller) or knave (liar).
Statements (one per person, about one other person or a conjunction of two claims):
  "A says B is a knight" / "A says B is a knave" / "A says B and C are the same" / "... different"
A statement made by a knight is true; by a knave, false. Instances are generated with a UNIQUE
solution. Condition: "A: B knave . B: C same A . ..." (compact); target: "A knight B knave C knight".
Verifier: parse an assignment, check it satisfies all statements AND is the unique one (we know
uniqueness at generation; correctness vs the stored solution string suffices, but the standalone
verifier re-checks consistency label-free)."""
import random
from itertools import product
from typing import List, Tuple

NAMES = ["A", "B", "C", "D", "E", "F", "G", "H"]

def eval_statement(st, assign):
    kind = st[0]
    if kind == "is":
        _, i, j, claim = st            # person i says person j is (claim: True=knight)
        truth = (assign[j] == claim)
    elif kind == "same":
        _, i, j, k2 = st
        truth = (assign[j] == assign[k2])
    else:  # diff
        _, i, j, k2 = st
        truth = (assign[j] != assign[k2])
    return truth == assign[st[1]]      # knight speaks truth, knave lies

def solutions(n, sts):
    sols = []
    for bits in product([True, False], repeat=n):
        if all(eval_statement(st, bits) for st in sts):
            sols.append(bits)
            if len(sols) > 1: return sols
    return sols

def gen_instance(n, rng: random.Random, max_tries=4000):
    for _ in range(max_tries):
        sts = []
        for i in range(n):
            r = rng.random(); others = [j for j in range(n) if j != i]
            j = rng.choice(others)
            if r < 0.5:
                sts.append(("is", i, j, rng.random() < 0.5))
            else:
                k2 = rng.choice([x for x in others if x != j] or others)
                sts.append(("same" if r < 0.75 else "diff", i, j, k2))
        sols = solutions(n, sts)
        if len(sols) == 1:
            return sts, sols[0]
    raise RuntimeError("no unique instance found")

def format_condition(n, sts):
    parts = []
    for st in sts:
        i = st[1]
        if st[0] == "is":
            parts.append(f"{NAMES[i]}: {NAMES[st[2]]} {'knight' if st[3] else 'knave'}")
        else:
            parts.append(f"{NAMES[i]}: {NAMES[st[2]]} {st[0]} {NAMES[st[3]]}")
    return " . ".join(parts) + f" -> {n}"

def format_target(n, assign):
    return " ".join(f"{NAMES[i]} {'knight' if assign[i] else 'knave'}" for i in range(n))

def parse_assignment(n, text):
    toks = text.replace(",", " ").split(); assign = {}
    i = 0
    while i + 1 < len(toks) + 1 and i < len(toks):
        if toks[i] in NAMES[:n] and i + 1 < len(toks) and toks[i + 1] in ("knight", "knave"):
            assign[NAMES.index(toks[i])] = (toks[i + 1] == "knight"); i += 2
        else: i += 1
    if len(assign) != n: return None
    return tuple(assign[i] for i in range(n))

def verify(n, sts, text):
    """Label-free: 1 iff the parsed assignment satisfies all statements."""
    a = parse_assignment(n, text)
    if a is None: return 0.0
    return float(all(eval_statement(st, a) for st in sts))

def sts_from_condition(cond):
    """Re-parse statements from a formatted condition string.
    Robust to tokenizer round-trips (T5 decode collapses ' .' -> '.', may alter spacing around '->')."""
    import re
    c = re.sub(r"\s*\.\s*", " . ", cond)
    c = re.sub(r"\s*->\s*", " -> ", c)
    c = re.sub(r"\s+", " ", c).strip()
    body, tail = c.rsplit("->", 1)
    n = int(tail.strip()); body = body.strip(" .")
    sts = []
    for part in body.split(" . "):
        part = part.strip()
        if not part: continue
        who, rest = part.split(":", 1); i = NAMES.index(who.strip()); toks = rest.split()
        if len(toks) == 2 and toks[1] in ("knight", "knave"):
            sts.append(("is", i, NAMES.index(toks[0]), toks[1] == "knight"))
        else:
            sts.append((toks[1], i, NAMES.index(toks[0]), NAMES.index(toks[2])))
    return n, sts
