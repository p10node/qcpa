"""DNA encoding, instance generation and classical baselines for barcode-in-read search."""
from __future__ import annotations
import time
import numpy as np

BASES = "ACGT"
CODE = {b: i for i, b in enumerate(BASES)}      # A=00 C=01 G=10 T=11 (bit 0 = low bit)


def random_dna(n: int, rng: np.random.Generator) -> str:
    return "".join(rng.choice(list(BASES), n))


def make_instance(n_q: int, n_o: int, seed: int, mismatches: int = 0) -> dict:
    """Read length n_r = n_q + 2**n_o - 1 so that every value of the n_o-bit offset register is a
    legal alignment start. The barcode is planted at a random offset with `mismatches` substitutions."""
    rng = np.random.default_rng(seed)
    n_r = n_q + (1 << n_o) - 1
    read = list(random_dna(n_r, rng)); barcode = random_dna(n_q, rng)
    s = int(rng.integers(0, 1 << n_o))
    planted = list(barcode)
    for j in rng.choice(n_q, mismatches, replace=False):
        planted[j] = rng.choice([b for b in BASES if b != planted[j]])
    read[s:s + n_q] = planted
    read = "".join(read)
    return {"read": read, "barcode": barcode, "n_r": n_r, "n_q": n_q, "n_o": n_o, "planted_offset": s, "planted_mismatches": mismatches}


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def matching_offsets(read: str, barcode: str, n_o: int, max_mismatch: int = 0) -> list[int]:
    n_q = len(barcode)
    return [s for s in range(1 << n_o) if hamming(read[s:s + n_q], barcode) <= max_mismatch]


# ---------------------------------------------------------------- classical baselines
def find_exact(read: str, barcode: str) -> int:
    return read.find(barcode)


def scan_mismatch(reads: np.ndarray, barcode: str, max_mismatch: int) -> np.ndarray:
    """Vectorised scan: reads as (R, n_r) uint8 codes; returns the first offset with <= max_mismatch per read (-1 if none)."""
    q = np.array([CODE[b] for b in barcode], dtype=np.uint8)
    R, n_r = reads.shape; n_q = len(q)
    n_off = n_r - n_q + 1
    windows = np.lib.stride_tricks.sliding_window_view(reads, n_q, axis=1)   # (R, n_off, n_q)
    mism = (windows != q[None, None, :]).sum(axis=2)
    ok = mism <= max_mismatch
    first = np.where(ok.any(axis=1), ok.argmax(axis=1), -1)
    return first


def encode_reads(reads: list[str]) -> np.ndarray:
    return np.array([[CODE[b] for b in r] for r in reads], dtype=np.uint8)


def time_classical(n_r: int, n_q: int, seed: int, n_reads: int = 20000) -> dict:
    rng = np.random.default_rng(seed)
    reads = [random_dna(n_r, rng) for _ in range(n_reads)]; barcode = random_dna(n_q, rng)
    t0 = time.perf_counter()
    for r in reads:
        r.find(barcode)
    t_find = (time.perf_counter() - t0) / n_reads
    enc = encode_reads(reads)
    t0 = time.perf_counter(); scan_mismatch(enc, barcode, 1); t_scan = (time.perf_counter() - t0) / n_reads
    return {"n_reads": n_reads, "str_find_s_per_read": t_find, "numpy_scan_le1_s_per_read": t_scan,
            "illumina_1e8_reads_find_s": t_find * 1e8, "illumina_1e8_reads_scan_s": t_scan * 1e8}
