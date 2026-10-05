import numpy as np
from qcore import get_backend, Circuit
from qseqalign.dna import make_instance, matching_offsets, scan_mismatch, encode_reads
from qseqalign.oracle import grover_circuit, layout, load_read, barrel_shift, _cycle_swaps, oracle_a, oracle_b
from qseqalign.simulate import success_aer, ddsim_run, k_opt, theory


def test_swap_network_is_left_shift():
    for L, t in ((4, 1), (7, 2), (7, 4), (11, 4), (19, 8)):
        x = list(range(L))
        for i, j in _cycle_swaps(L, t):
            x[i], x[j] = x[j], x[i]
        assert x == [(i + t) % L for i in range(L)]


def test_barrel_shifter_aligns_read_for_every_offset():
    be = get_backend("numpy")
    inst = make_instance(2, 2, seed=1)                       # n_r = 5 bases, 10 data qubits
    lay = layout(2, inst["n_r"], 2, "B")
    for s in range(4):
        c = Circuit(lay.n_qubits)
        load_read(c, lay, inst["read"])
        for b in range(2):
            if (s >> b) & 1: c.x(lay.O[b])
        barrel_shift(c, lay)
        psi = be.statevector(c); k = int(np.argmax(np.abs(psi))); n = c.n_qubits
        bits = [(k >> (n - 1 - q)) & 1 for q in range(n)]
        bases = "".join("ACGT"[bits[lay.D[2 * j]] | (bits[lay.D[2 * j + 1]] << 1)] for j in range(inst["n_r"]))
        expected = inst["read"][s:] + inst["read"][:s]
        assert bases == expected, (s, bases, expected)


def test_oracle_a_and_b_mark_exactly_the_matches():
    be = get_backend("numpy")
    inst = make_instance(3, 2, seed=2); M = matching_offsets(inst["read"], inst["barcode"], 2, 0)
    for style in ("A", "B"):
        lay = layout(2, inst["n_r"], 3, style); c = Circuit(lay.n_qubits)
        if style == "B": load_read(c, lay, inst["read"])
        for q in lay.O: c.h(q)
        (oracle_a(c, lay, M) if style == "A" else oracle_b(c, lay, inst["barcode"], 0))
        psi = be.statevector(c); n = c.n_qubits
        for k in range(len(psi)):
            if abs(psi[k]) < 1e-12: continue
            bits = [(k >> (n - 1 - q)) & 1 for q in range(n)]
            off = sum(bits[lay.O[i]] << i for i in range(2))
            assert abs(psi[k] * 2 - (-1 if off in M else 1)) < 1e-9


def test_success_matches_theory_and_ddsim_matches_aer():
    be = get_backend("aer")
    inst = make_instance(4, 2, seed=0); M = matching_offsets(inst["read"], inst["barcode"], 2, 0)
    for style in ("A", "B"):
        for k in (0, 1):
            c, lay = grover_circuit(inst, style, k, 0, M)
            assert abs(success_aer(be, c, lay, set(M)) - theory(4, len(M), k)) < 1e-9
    c, lay = grover_circuit(inst, "B", 1, 0, M)
    r = ddsim_run(c, lay, set(M), shots=2000)
    assert abs(r["success"] - 1.0) < 0.05


def test_mismatch_scan_and_le1_oracle():
    inst = make_instance(4, 2, seed=5, mismatches=1)
    assert matching_offsets(inst["read"], inst["barcode"], 2, 0) == []
    M1 = matching_offsets(inst["read"], inst["barcode"], 2, 1); assert inst["planted_offset"] in M1
    enc = encode_reads([inst["read"]]); assert scan_mismatch(enc, inst["barcode"], 1)[0] == M1[0]
    be = get_backend("aer"); c, lay = grover_circuit(inst, "B", k_opt(4, len(M1)), 1, M1)
    assert abs(success_aer(be, c, lay, set(M1)) - theory(4, len(M1), k_opt(4, len(M1)))) < 1e-9
