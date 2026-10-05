"""CNF data structure: variables 0..n-1, literal encoding l = +/- (var_index + 1) (DIMACS-style)."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Sequence


@dataclass
class CNF:
    n_vars: int
    clauses: list[list[int]]
    var_names: list[str] = field(default_factory=list)   # optional human-readable names, index = var
    clause_descriptions: list[str] = field(default_factory=list)

    def __post_init__(self):
        for c in self.clauses:
            for l in c:
                if l == 0 or abs(l) > self.n_vars:
                    raise ValueError(f"bad literal {l} for {self.n_vars} vars")
        if not self.var_names:
            self.var_names = [f"x{i}" for i in range(self.n_vars)]

    @property
    def n_clauses(self) -> int:
        return len(self.clauses)

    @property
    def max_clause_len(self) -> int:
        return max((len(c) for c in self.clauses), default=0)

    def eval_clause(self, clause: Sequence[int], assignment: Sequence[int]) -> bool:
        return any((assignment[abs(l) - 1] == 1) if l > 0 else (assignment[abs(l) - 1] == 0) for l in clause)

    def is_satisfied(self, assignment: Sequence[int]) -> bool:
        return all(self.eval_clause(c, assignment) for c in self.clauses)

    def is_satisfied_bitstring(self, bits: str) -> bool:
        """bits[q] = value of variable q ('0'/'1'), qcore qubit-ordered convention."""
        return self.is_satisfied([int(b) for b in bits])

    def all_satisfying_assignments(self) -> list[tuple[int, ...]]:
        """Brute force enumeration. Only for small n_vars (<= ~20)."""
        out = []
        for bits in product((0, 1), repeat=self.n_vars):
            if self.is_satisfied(bits):
                out.append(bits)
        return out

    def to_dict(self) -> dict:
        return {"n_vars": self.n_vars, "clauses": self.clauses, "var_names": self.var_names,
                "clause_descriptions": self.clause_descriptions}

    @classmethod
    def from_dict(cls, d: dict) -> "CNF":
        return cls(d["n_vars"], [list(c) for c in d["clauses"]], list(d.get("var_names", [])),
                    list(d.get("clause_descriptions", [])))
