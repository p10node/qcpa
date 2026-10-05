"""Seeded synthetic corpus of 16-step rhythmic onset patterns.

Encoding
--------
Every pattern is a 16-character string over ``{'0', '1'}``: one 4/4 bar at
sixteenth-note resolution (the standard drum-machine / Toussaint (2005) grid),
read left to right as steps 0..15, step 0 = the downbeat. ``'1'`` = an onset
("hit") at that step. For the two-instrument kick+snare genre generators
below, a step is ``'1'`` if *either* the kick or the snare sounds there (the
union of onsets) -- we do not encode which instrument played; a two-channel
(32-bit) encoding is future work, see README Discussion.

Bit ``i`` of the qubit-ordered computational basis state ``|x>`` used by the
QCBM/IQP models corresponds to step ``i`` (qubit 0 = step 0 = the
most-significant bit of the integer index, matching qcore's big-endian
statevector convention -- see qcore/src/qcore/backend.py docstring, and
``bits_to_index`` / ``index_to_bits`` below).

Corpus composition
-------------------
(a) **Genre grids**: rule-based two-instrument (kick+snare) generators for
    rock, funk/syncopated, techno (four-on-the-floor) and breakbeat, each
    with a fixed skeleton plus Bernoulli "controlled randomness" (ghost
    notes, occasional syncopated displacement). Labelled by genre.
(b) **Euclidean rhythms** E(k, 16) for k in {3, 5, 7, 9, 11} (Bjorklund's
    algorithm; Toussaint, BRIDGES 2005, "The Euclidean Algorithm Generates
    Traditional Musical Rhythms"), all 16 rotations of each. Single onset
    track, labelled ``"euclidean"``.
(c) **Named patterns**: hand-typed well-known cells (son/rumba/bossa-nova
    clave in both 3-2 and 2-3 form, tresillo, cinquillo, four-on-the-floor,
    "We Will Rock You", backbeat, Charleston, calypso- and samba-style
    cells) plus their standard 4- and 8-step re-barrings (an 8-step
    rotation is exactly the musical 3-2 <-> 2-3 clave flip; 4-step
    rotations are included only for corpus coverage and are labelled as
    derived, not claimed as independently named traditional rhythms).
    Labelled ``"named"``.

Honesty note: several "named" cells below (calypso/samba/Bo-Diddley-style)
are commonly-cited *approximations* used for corpus diversity, not a
musicological ground truth -- exact transcriptions vary by source and
tradition. The quantitative results of this experiment rest on the
rule-based genre grids and the exactly-defined Euclidean family, not on the
precision of these hand-typed cells.
"""
from __future__ import annotations

import numpy as np

N_STEPS = 16


# --------------------------------------------------------------------- encoding
def bits_to_index(bits) -> int:
    """'1001...' or [1,0,0,1,...] -> int, bit 0 = MSB (qcore big-endian convention)."""
    s = bits if isinstance(bits, str) else "".join(str(int(b)) for b in bits)
    return int(s, 2)


def index_to_bits(idx: int, n_steps: int = N_STEPS) -> str:
    return format(idx, f"0{n_steps}b")


def onsets_to_bits(onsets, n_steps: int = N_STEPS) -> str:
    x = [0] * n_steps
    for i in onsets:
        x[i % n_steps] = 1
    return "".join(map(str, x))


def rotate(bits: str, k: int) -> str:
    """Cyclic left-rotation by k steps (step i -> step i-k, i.e. pattern starts k steps later)."""
    n = len(bits)
    k %= n
    return bits[k:] + bits[:k]


def popcount(bits: str) -> int:
    return bits.count("1")


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


# --------------------------------------------------------------------- Euclidean rhythms
def euclidean_rhythm(k: int, n: int) -> list[int]:
    """Bjorklund's algorithm: distribute k onsets as evenly as possible over n steps.

    Toussaint, "The Euclidean Algorithm Generates Traditional Musical Rhythms", BRIDGES 2005.
    Reference check: euclidean_rhythm(3, 8) == [1,0,0,1,0,0,1,0]  (tresillo, "x..x..x.").
    """
    if k <= 0:
        return [0] * n
    if k >= n:
        return [1] * n
    a = [[1] for _ in range(k)]
    b = [[0] for _ in range(n - k)]
    while len(b) > 1:
        m = min(len(a), len(b))
        new_a = [a[i] + b[i] for i in range(m)]
        leftover = a[m:] if len(a) > m else b[m:]
        a, b = new_a, leftover
    return [x for group in a for x in group] + [x for group in b for x in group]


def euclidean_bits(k: int, n: int = N_STEPS) -> str:
    return "".join(map(str, euclidean_rhythm(k, n)))


# --------------------------------------------------------------------- genre generators (a)
def _positions(onsets) -> set[int]:
    return set(onsets)


def gen_rock(rng: np.random.Generator) -> str:
    """Kick on beats 1 & 3 (steps 0, 8), snare backbeat on 2 & 4 (steps 4, 12)."""
    kick = _positions({0, 8})
    if rng.random() < 0.3:
        kick.add(int(rng.choice([2, 6, 10, 14])))  # occasional driving 8th-note kick
    snare = _positions({4, 12})
    if rng.random() < 0.15:
        snare.add(int(rng.choice([2, 6, 10, 14])))  # ghost snare
    return onsets_to_bits(kick | snare)


def gen_funk(rng: np.random.Generator) -> str:
    """Syncopated kick anticipating the beat, ghost snare notes."""
    kick = _positions({0})
    for cand in (3, 6, 10, 11, 14):
        if rng.random() < 0.5:
            kick.add(cand)
    snare = _positions({4, 12})
    for cand in (7, 9, 15):
        if rng.random() < 0.35:
            snare.add(cand)
    return onsets_to_bits(kick | snare)


def gen_techno(rng: np.random.Generator) -> str:
    """Four-on-the-floor kick, backbeat clap, occasional off-beat accent."""
    kick = _positions({0, 4, 8, 12})
    snare = _positions({4, 12})
    extra = set()
    if rng.random() < 0.25:
        extra.add(int(rng.choice([2, 6, 10, 14])))
    return onsets_to_bits(kick | snare | extra)


def gen_breakbeat(rng: np.random.Generator) -> str:
    """Syncopated break: displaced kick, backbeat snare + ghost note."""
    kick = _positions({0})
    kick.add(10 if rng.random() < 0.6 else int(rng.choice([6, 11])))
    snare = _positions({4, 12})
    if rng.random() < 0.5:
        snare.add(14)
    if rng.random() < 0.3:
        snare.add(7)
    return onsets_to_bits(kick | snare)


GENRE_GENERATORS = {"rock": gen_rock, "funk": gen_funk, "techno": gen_techno, "breakbeat": gen_breakbeat}


# --------------------------------------------------------------------- named patterns (c)
_NAMED_CORE = {
    "son_clave_3_2": {0, 3, 6, 10, 12},
    "rumba_clave_3_2": {0, 3, 7, 10, 12},
    "bossa_nova_clave": {0, 3, 6, 10, 13},
    "tresillo": {0, 6, 12},
    "cinquillo": {0, 4, 6, 10, 12},
    "four_on_the_floor": {0, 4, 8, 12},
    "we_will_rock_you": {0, 4, 8},
    "backbeat_only": {4, 12},
    "charleston": {0, 6},
    "calypso_bell_approx": {0, 3, 4, 6, 8, 10, 11, 14},
    "samba_partido_alto_approx": {0, 3, 4, 7, 8, 10, 12, 15},
    "bo_diddley_approx": {0, 3, 6, 8, 11},
    "shuffle_triplet_approx": {0, 4, 6, 8, 12, 14},
    "reggaeton_dembow_approx": {0, 3, 4, 6, 8, 10, 12, 14},
}


def named_patterns() -> dict[str, str]:
    """Hand-typed cells plus their 3-2/2-3-style re-barrings (8-step rotation) and, for the
    5 clave-family cells, additional 4-step rotations for corpus coverage. Returns a dict
    name -> 16-bit string, roughly 30 entries total (see module docstring)."""
    out: dict[str, str] = {}
    clave_family = {"son_clave_3_2", "rumba_clave_3_2", "bossa_nova_clave", "cinquillo", "tresillo"}
    for name, onsets in _NAMED_CORE.items():
        base = onsets_to_bits(onsets)
        out[name] = base
        out[f"{name}_2_3"] = rotate(base, 8)
        if name in clave_family:
            out[f"{name}_rot4"] = rotate(base, 4)
            out[f"{name}_rot12"] = rotate(base, 12)
    return out


# --------------------------------------------------------------------- corpus assembly
def build_corpus(seed: int = 0, n_genre_per_class: int = 70) -> list[dict]:
    """Return a list of {"bits": str, "category": str, "genre": str|None} rows.

    n_genre_per_class controls the size of category (a); (b) contributes
    5*16=80 rows; (c) contributes len(named_patterns()) rows (~30, deduplicated
    is NOT enforced -- repeated / near-identical rows are realistic and kept).
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for genre, gen in GENRE_GENERATORS.items():
        for _ in range(n_genre_per_class):
            rows.append({"bits": gen(rng), "category": "genre", "genre": genre})

    for k in (3, 5, 7, 9, 11):
        base = euclidean_bits(k, N_STEPS)
        for r in range(N_STEPS):
            rows.append({"bits": rotate(base, r), "category": "euclidean", "genre": f"euclidean_k{k}"})

    for name, bits in named_patterns().items():
        rows.append({"bits": bits, "category": "named", "genre": "named"})

    return rows


def build_corpus_small(seed: int = 0, n_steps: int = 8, n_per_class: int = 25) -> list[dict]:
    """Lightweight n_steps=8 corpus for `--quick` (a fast smoke/correctness run, not the
    scientific corpus -- see README S4). Same three categories, scaled down."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    def rock(rng):
        kick = {0, n_steps // 2}
        if rng.random() < 0.3:
            kick.add(int(rng.choice([2, 6]) % n_steps))
        return onsets_to_bits(kick | {2, 6}, n_steps)

    def funk(rng):
        kick = {0}
        for c in (1, 3, 5, 6):
            if rng.random() < 0.5:
                kick.add(c % n_steps)
        return onsets_to_bits(kick | {2, 6}, n_steps)

    def techno(rng):
        return onsets_to_bits({0, 2, 4, 6} | {2, 6}, n_steps)

    def breakbeat(rng):
        kick = {0, 5 if rng.random() < 0.6 else 3}
        snare = {2, 6}
        if rng.random() < 0.3:
            snare.add(7 % n_steps)
        return onsets_to_bits(kick | snare, n_steps)

    for genre, gen in {"rock": rock, "funk": funk, "techno": techno, "breakbeat": breakbeat}.items():
        for _ in range(n_per_class):
            rows.append({"bits": gen(rng), "category": "genre", "genre": genre})

    for k in (2, 3, 5):
        base = euclidean_bits(k, n_steps)
        for r in range(n_steps):
            rows.append({"bits": rotate(base, r), "category": "euclidean", "genre": f"euclidean_k{k}"})

    named = {"tresillo8": {0, 3, 6}, "four_on_floor8": {0, 2, 4, 6}, "clave_like8": {0, 3, 5},
             "backbeat8": {2, 6}, "charleston8": {0, 3}}
    for name, onsets in named.items():
        rows.append({"bits": onsets_to_bits(onsets, n_steps), "category": "named", "genre": "named"})

    return rows


def train_test_split(rows: list[dict], test_frac: float = 0.2, seed: int = 0):
    """Stratified (by category) shuffle-split so every category appears in both splits."""
    rng = np.random.default_rng(seed)
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    train, test = [], []
    for cat, items in by_cat.items():
        idx = rng.permutation(len(items))
        n_test = max(1, int(round(len(items) * test_frac)))
        test_idx = set(idx[:n_test].tolist())
        for i, item in enumerate(items):
            (test if i in test_idx else train).append(item)
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test
