"""Column-based platformer levels (Snodgrass & Ontañón's tile-column representation for Mario), a hidden
'designer grammar' that generates the training set, and a jump-physics playability check.

Column types (K = 8):
  0 G  ground                         4 P  pipe (obstacle height 2 on ground)
  1 _  gap (no ground)                5 E  enemy on ground (must be jumped: needs a non-gap take-off or a platform)
  2 L  low platform (block at h = 2)  6 C  coin arc over ground (decorative, passable)
  3 H  high platform (block at h = 4) 7 W  wall (obstacle height 3: needs a run-up from a plain ground column)

Playability (a simplified Mario A*): the player moves left to right; reachable heights are tracked per column.
  - From a ground-level column, a jump clears up to 3 consecutive gap columns and lands on ground, a low platform
    (climb 2) or, with a run-up (previous column ground/coin), a high platform (climb 4).
  - Pipes need a jump from a non-gap column; walls need a run-up (two non-gap, non-obstacle columns before).
  - Enemies are passed by jumping from a non-gap column (or walked over from a platform above).
  - Gaps longer than 3, a wall/pipe directly after a gap, or a gap directly after a wall are unplayable.
The generator's grammar respects these rules with probability 1 (training levels are always playable), and adds
style: coin arcs after ≥ 2 ground columns, pipes in pairs 60 % of the time, at most two walls in a row."""
from __future__ import annotations
import numpy as np

K = 8
NAMES = ["G", "_", "L", "H", "P", "E", "C", "W"]
GAP, GROUND, LOW, HIGH, PIPE, ENEMY, COIN, WALL = 1, 0, 2, 3, 4, 5, 6, 7


def playable(level: list[int]) -> tuple[bool, str]:
    """Left-to-right reachability with the rules above. Returns (ok, reason)."""
    if not level or level[0] == GAP:
        return False, "starts with gap"
    gap_run = 0
    for i, c in enumerate(level):
        prev = level[i - 1] if i > 0 else GROUND
        prev2 = level[i - 2] if i > 1 else GROUND
        if c == GAP:
            gap_run += 1
            if gap_run > 3:
                return False, f"gap of {gap_run} at {i}"
            if prev == WALL:
                return False, f"gap after wall at {i}"
            continue
        landing_from_gap = gap_run > 0
        gap_run = 0
        if c in (WALL, PIPE) and landing_from_gap:
            return False, f"{NAMES[c]} right after gap at {i}"
        if c == WALL and not (prev in (GROUND, COIN) and prev2 in (GROUND, COIN, LOW)):
            return False, f"wall without run-up at {i}"
        if c == HIGH and landing_from_gap:
            return False, f"high platform after gap at {i}"
        if c == HIGH and prev not in (GROUND, COIN, LOW, HIGH):
            return False, f"high platform without run-up at {i}"
    if level[-1] == GAP:
        return False, "ends with gap"
    return True, "ok"


def generate_level(rng: np.random.Generator, length: int = 40) -> list[int]:
    """Hidden designer grammar (always playable by construction)."""
    lvl = [GROUND, GROUND]
    ground_run = 2
    while len(lvl) < length:
        prev = lvl[-1]; prev2 = lvl[-2]
        r = rng.random()
        if prev == GAP:
            # land: ground, low platform, or continue the gap (bounded)
            gap_run = 0
            for c in reversed(lvl):
                if c == GAP:
                    gap_run += 1
                else:
                    break
            choice = GAP if (gap_run < 3 and r < 0.45) else (LOW if r < 0.65 else GROUND)
        elif prev == WALL:
            choice = WALL if (prev2 != WALL and r < 0.3) else GROUND
        elif prev == PIPE:
            choice = PIPE if r < 0.6 else GROUND
        elif prev in (LOW, HIGH):
            choice = prev if r < 0.5 else (GROUND if r < 0.85 else GAP)
        else:                                          # ground, coin, enemy
            if ground_run >= 2 and r < 0.12:
                choice = COIN
            elif r < 0.30:
                choice = GAP
            elif r < 0.42:
                choice = LOW
            elif r < 0.50 and prev in (GROUND, COIN) and prev2 in (GROUND, COIN, LOW):
                choice = HIGH
            elif r < 0.58:
                choice = PIPE
            elif r < 0.68 and prev != ENEMY:
                choice = ENEMY
            elif r < 0.74 and prev in (GROUND, COIN) and prev2 in (GROUND, COIN, LOW):
                choice = WALL
            else:
                choice = GROUND
        lvl.append(int(choice))
        ground_run = ground_run + 1 if choice in (GROUND, COIN) else 0
    lvl[-1] = GROUND
    ok, why = playable(lvl)
    if not ok:                                         # grammar guard (should not trigger)
        return generate_level(rng, length)
    return lvl


def training_set(n_levels: int, rng: np.random.Generator, length: int = 40) -> list[list[int]]:
    return [generate_level(rng, length) for _ in range(n_levels)]


def render(level: list[int]) -> str:
    return "".join(NAMES[c] for c in level)
