"""Unified representation of orthogonal bases, biorthogonal bases, tight frames,
overcomplete dictionaries, and analysis (co-sparse) operators.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ncs.core.operators import LinearOperator


@dataclass(frozen=True)
class Transform:
    """Linear signal representation pairing analysis Ψ and synthesis D operators.

    Conventions:
      - ``analysis`` (Ψ): ``ℝⁿ → ℝᵖ`` maps time-domain signal ``z`` to coefficients ``x = Ψ z``.
      - ``synthesis`` (D): ``ℝᵖ → ℝⁿ`` maps coefficients ``x`` to time-domain signal ``z = D x``.
      - For orthogonal bases: ``p = n``, ``D = Ψ^*``, ``D Ψ = Ψ D = Iₙ``.
      - For biorthogonal bases: ``p = n``, ``D Ψ = Iₙ`` (``D ≠ Ψ^*``).
      - For Parseval tight frames: ``p > n``, ``D = Ψ^*``, ``D Ψ = Iₙ``, ``‖Ψ z‖₂ = ‖z‖₂``.
      - For general overcomplete dictionaries: ``p > n``, ``synthesis`` is given and
        ``analysis`` may be ``D^*`` or a pseudoinverse; ``has_exact_inverse`` flags
        whether ``D Ψ = Iₙ``.
      - For pure analysis / co-sparse operators (e.g. TV ``Ω = D₁``): ``synthesis`` is ``None``.
    """

    name: str
    n: int
    p: int
    analysis: LinearOperator
    synthesis: LinearOperator | None
    is_orthogonal: bool = False
    is_tight_frame: bool = False
    has_exact_inverse: bool = True
    frame_bound: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def forward(self, z: np.ndarray) -> np.ndarray:
        return self.analysis.matvec(z)

    def inverse(self, x: np.ndarray) -> np.ndarray:
        if self.synthesis is None:
            raise ValueError(f"Transform '{self.name}' is analysis-only (no synthesis operator)")
        return self.synthesis.matvec(x)

    def check_properties(self, seed: int = 0, tol: float = 1e-8) -> dict[str, float]:
        """Verify adjointness and (if applicable) perfect reconstruction and Parseval energy."""
        out: dict[str, float] = {}
        out["analysis_adjoint_err"] = self.analysis.check_adjoint(seed=seed, tol=tol)
        if self.synthesis is not None:
            out["synthesis_adjoint_err"] = self.synthesis.check_adjoint(seed=seed + 1, tol=tol)
            if self.has_exact_inverse:
                rng = np.random.default_rng(seed + 2)
                z = rng.standard_normal(self.n)
                c = self.forward(z)
                z_rec = self.inverse(c)
                pr_err = float(np.linalg.norm(z - z_rec) / max(float(np.linalg.norm(z)), 1e-12))
                if pr_err > tol:
                    raise AssertionError(
                        f"Perfect reconstruction failed for {self.name}: rel_err={pr_err:.3e}"
                    )
                out["pr_rel_err"] = pr_err
                if self.is_tight_frame or self.is_orthogonal:
                    energy_ratio = float(np.sum(np.abs(c) ** 2) / np.sum(np.abs(z) ** 2))
                    if abs(energy_ratio - self.frame_bound) > max(tol, 1e-6):
                        raise AssertionError(
                            f"Tight-frame bound violated for {self.name}: "
                            f"ratio={energy_ratio:.6f}, expected {self.frame_bound:.6f}"
                        )
                    out["energy_ratio"] = energy_ratio
        return out
