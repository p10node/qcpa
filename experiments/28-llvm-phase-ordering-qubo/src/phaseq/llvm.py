"""Thin wrapper over Homebrew LLVM's `clang` and `opt`: compile the C kernels in programs/ to unoptimised IR
(-O0 with optnone disabled so opt can work on it), run a pass pipeline, and count IR instructions.
Cost = IR instruction count after the pipeline (CompilerGym's IrInstructionCount metric,
arXiv:2109.08267). All pipeline evaluations are memoised in programs/cache_<program>.json so the
experiment reproduces without LLVM installed."""
from __future__ import annotations
import json
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

PROGRAMS = Path(__file__).resolve().parents[2] / "programs"
LLVM_BIN = Path(os.environ.get("QCPA_LLVM_BIN", "/opt/homebrew/opt/llvm/bin"))
_INSTR = re.compile(r"^\s+(%[\w.]+ = )?[a-z]")


def tool(name: str) -> str | None:
    p = LLVM_BIN / name
    if p.exists():
        return str(p)
    return shutil.which(name)


def llvm_available() -> bool:
    return tool("opt") is not None


def compile_all(force: bool = False) -> list[str]:
    """C -> .ll for every programs/*.c (needs clang; skipped when the .ll exists)."""
    names = []
    for c in sorted(PROGRAMS.glob("*.c")):
        ll = c.with_suffix(".ll")
        if force or not ll.exists():
            clang = tool("clang")
            if clang is None:
                raise RuntimeError("clang not found and %s missing" % ll)
            subprocess.run([clang, "-O0", "-Xclang", "-disable-O0-optnone", "-S", "-emit-llvm", "-o", str(ll), str(c)], check=True)
        names.append(c.stem)
    return names


def count_instructions(ir_text: str) -> int:
    n = 0; inside = False
    for line in ir_text.splitlines():
        if line.startswith("define "):
            inside = True; continue
        if inside and line.startswith("}"):
            inside = False; continue
        if inside and _INSTR.match(line):
            n += 1
    return n


class Evaluator:
    """cost(program, pipeline) with an on-disk cache; counts real opt calls."""

    def __init__(self, prefix: tuple[str, ...] = ("mem2reg",), use_cache: bool = True):
        self.prefix = tuple(prefix)
        self.use_cache = use_cache
        self.calls = 0
        self._cache: dict[str, dict[str, int]] = {}

    def _cache_path(self, program: str) -> Path:
        return PROGRAMS / f"cache_{program}.json"

    def _load(self, program: str) -> dict[str, int]:
        if program not in self._cache:
            p = self._cache_path(program)
            self._cache[program] = json.loads(p.read_text()) if (self.use_cache and p.exists()) else {}
        return self._cache[program]

    def save(self) -> None:
        for program, d in self._cache.items():
            self._cache_path(program).write_text(json.dumps(d, indent=0, sort_keys=True))

    def cost(self, program: str, passes: tuple[str, ...]) -> int:
        key = ",".join(self.prefix + tuple(passes))
        d = self._load(program)
        if key in d:
            return d[key]
        opt = tool("opt")
        if opt is None:
            raise RuntimeError(f"opt not found and pipeline '{key}' for {program} is not cached")
        ll = PROGRAMS / f"{program}.ll"
        out = subprocess.run([opt, f"-passes={key}", "-S", str(ll)], check=True, capture_output=True, text=True).stdout
        self.calls += 1
        d[key] = count_instructions(out)
        return d[key]

    def baseline(self, program: str) -> int:
        return self.cost(program, ())

    def o2(self, program: str) -> int:
        """Reference: LLVM's full -O2 pipeline (not a permutation of our passes)."""
        d = self._load(program)
        if "default<O2>" in d:
            return d["default<O2>"]
        opt = tool("opt")
        out = subprocess.run([opt, "-passes=default<O2>", "-S", str(PROGRAMS / f"{program}.ll")], check=True, capture_output=True, text=True).stdout
        self.calls += 1
        d["default<O2>"] = count_instructions(out)
        return d["default<O2>"]
