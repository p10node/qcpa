import numpy as np
import pytest

from hp_fold.hp import (build_landscape, decode, enumerate_bits, n_qubits, walk_string,
                        bits_to_bonds, benchmark_sequences)
from hp_fold.classical import dfs_fold


def _bits(*v):
    return np.array([list(v)], dtype=np.uint8)


def test_decoder_bond_lengths_and_fixed_prefix():
    """Every decoded chain is a lattice walk: consecutive beads are Manhattan distance 1 apart,
    the first bond is +x and the second is +x or +y."""
    for N in (4, 6, 8):
        n = n_qubits(N)
        pos = decode(enumerate_bits(n), N)
        d = np.abs(np.diff(pos, axis=1)).sum(axis=2)
        assert (d == 1).all()
        assert (pos[:, 0] == 0).all()
        assert (pos[:, 1] == np.array([1, 0])).all()          # b_1 = +x
        second = pos[:, 2] - pos[:, 1]
        assert set(map(tuple, np.unique(second, axis=0))) == {(1, 0), (0, 1)}


def test_walk_string_roundtrip():
    assert walk_string(_bits(1, 0, 1)[0], 4) == "RUL"          # b2=+y, b3=-x
    assert walk_string(_bits(0, 0, 0)[0], 4) == "RRR"
    assert walk_string(_bits(1, 1, 1)[0], 4) == "RUD"


def test_overlap_detection():
    """RUD folds bead 3 back onto bead 1; RUL is the self-avoiding square."""
    L = build_landscape("HHHH")
    bits = enumerate_bits(L.n)
    k_bad = int("111", 2)
    k_ok = int("101", 2)
    assert walk_string(bits[k_bad], 4) == "RUD" and L.overlaps[k_bad] == 1 and not L.feasible[k_bad]
    assert walk_string(bits[k_ok], 4) == "RUL" and L.overlaps[k_ok] == 0 and L.feasible[k_ok]
    assert L.backtracks[k_bad] == 1 and L.backtracks[k_ok] == 0
    assert L.distinct[k_bad] == 3 and L.distinct[k_ok] == 4
    # exactly 6 of the 8 direction triples are self-avoiding (RUD and RDU are the overlaps)
    assert int(L.feasible.sum()) == 6


def test_contact_count_on_hand_built_conformation():
    """HHHHHH folded as R,U,L,L,D occupies the 2x3 block
        (-1,1) (0,1) (1,1)
        (-1,0) (0,0) (1,0)
    with exactly two non-consecutive H-H contacts: (0,3) and (0,5)."""
    seq = "HHHHHH"
    L = build_landscape(seq)
    bits = _bits(1, 0, 1, 0, 1, 1, 1)
    assert walk_string(bits[0], 6) == "RULLD"
    pos = decode(bits, 6)[0]
    assert [tuple(p) for p in pos] == [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]
    k = int("".join(map(str, bits[0])), 2)
    assert L.contacts_all[k] == 2 and L.feasible[k] and L.E_true[k] == -2.0
    assert L.contacts_clean[k] == 2


def test_exhaustive_optimum_tiny_sequence():
    """HHHH: the only non-consecutive pair is (0,3); it touches only in the unit square,
    so E_min = -1 with exactly one conformation (up to the encoded symmetry)."""
    L = build_landscape("HHHH")
    assert L.E_min == -1.0
    assert int(L.optimal.sum()) == 1
    assert walk_string(enumerate_bits(L.n)[int(np.argmin(L.E_true))], 4) == "RUL"
    # HPPH has the same single H-H pair -> same optimum
    assert build_landscape("HPPH").E_min == -1.0
    # HPHP can never form a contact (even separation -> same lattice parity)
    assert build_landscape("HPHP").E_min == 0.0


def test_surrogates_agree_with_true_energy_on_feasible_bitstrings():
    for N in (6, 7):
        for _, seq in benchmark_sequences(N, seed=0, n_random=1):
            L = build_landscape(seq, lam=2.0, mu=1.0, lam1=1.0)
            f = L.feasible
            assert np.allclose(L.E_pen[f], L.E_true[f])
            assert np.allclose(L.E_free[f], L.E_true[f])
            assert (L.backtracks[f] == 0).all() and (L.distinct[f] == N).all()


@pytest.mark.parametrize("seq", ["HHHH", "HPHPPH", "HHHHHHH", "HPHPPHHP"])
def test_dfs_matches_exhaustive_enumeration(seq):
    L = build_landscape(seq)
    d = dfs_fold(seq)
    assert d["E_min"] == L.E_min
    assert d["n_optimal"] == int(L.optimal.sum())
