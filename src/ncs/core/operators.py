"""Matrix-free linear operator algebra for compressive sensing.

Every sensing operator Φ: ℝⁿ → ℝᵐ and linear transform Ψ: ℝⁿ → ℝᵖ is
represented as a :class:`LinearOperator` exposing exact forward (``matvec``)
and adjoint (``rmatvec``) actions, operator composition, support restriction,
and matrix-free least-squares solves via LSQR.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator as ScipyLinearOperator
from scipy.sparse.linalg import lsqr

MatVecFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class LinearOperator:
    """Matrix-free linear operator A: ℝⁿ → ℝᵐ (or ℂⁿ → ℂᵐ).

    Attributes:
        shape: Tuple ``(m, n)`` giving output and input dimensions.
        _matvec: Forward action ``x ↦ A x``.
        _rmatvec: Adjoint action ``y ↦ A^* y`` satisfying
            ``<A x, y> = <x, A^* y>`` under the real or complex Euclidean inner
            product.
        name: Human-readable operator label for diagnostics and reporting.
        dtype: Numeric dtype of operator outputs (default ``np.float64``).
    """

    shape: tuple[int, int]
    _matvec: MatVecFn
    _rmatvec: MatVecFn
    name: str = "LinearOperator"
    dtype: np.dtype = np.dtype(np.float64)

    def __post_init__(self) -> None:
        m, n = self.shape
        if m <= 0 or n <= 0:
            raise ValueError(f"Operator shape must be positive, got {self.shape}")
        object.__setattr__(self, "dtype", np.dtype(self.dtype))

    @property
    def m(self) -> int:
        return self.shape[0]

    @property
    def n(self) -> int:
        return self.shape[1]

    def matvec(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x)
        if arr.ndim != 1 or arr.shape[0] != self.n:
            raise ValueError(f"{self.name}.matvec expected shape ({self.n},), got {arr.shape}")
        out = np.asarray(self._matvec(arr))
        if out.shape != (self.m,):
            raise ValueError(f"{self.name}.matvec returned shape {out.shape}, expected ({self.m},)")
        return out

    def rmatvec(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y)
        if arr.ndim != 1 or arr.shape[0] != self.m:
            raise ValueError(f"{self.name}.rmatvec expected shape ({self.m},), got {arr.shape}")
        out = np.asarray(self._rmatvec(arr))
        if out.shape != (self.n,):
            raise ValueError(f"{self.name}.rmatvec returned shape {out.shape}, expected ({self.n},)")
        return out

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.matvec(x)

    def __matmul__(self, other: LinearOperator | np.ndarray) -> LinearOperator | np.ndarray:
        if isinstance(other, LinearOperator):
            return self.compose(other)
        arr = np.asarray(other)
        if arr.ndim == 1:
            return self.matvec(arr)
        if arr.ndim == 2:
            if arr.shape[0] != self.n:
                raise ValueError(f"Shape mismatch: {self.shape} @ {arr.shape}")
            cols = [self.matvec(arr[:, j]) for j in range(arr.shape[1])]
            return np.column_stack(cols)
        raise ValueError(f"Unsupported operand ndim={arr.ndim}")

    @property
    def T(self) -> LinearOperator:
        """Hermitian adjoint operator A^*: ℝᵐ → ℝⁿ."""
        return LinearOperator(
            shape=(self.n, self.m),
            _matvec=self._rmatvec,
            _rmatvec=self._matvec,
            name=f"{self.name}^*",
            dtype=self.dtype,
        )

    def compose(self, other: LinearOperator) -> LinearOperator:
        """Return the composed operator ``self ∘ other``."""
        if self.n != other.m:
            raise ValueError(
                f"Cannot compose {self.name}{self.shape} with {other.name}{other.shape}"
            )
        out_dtype = np.result_type(self.dtype, other.dtype)

        def fwd(x: np.ndarray) -> np.ndarray:
            return self.matvec(other.matvec(x))

        def adj(y: np.ndarray) -> np.ndarray:
            return other.rmatvec(self.rmatvec(y))

        return LinearOperator(
            shape=(self.m, other.n),
            _matvec=fwd,
            _rmatvec=adj,
            name=f"({self.name} ∘ {other.name})",
            dtype=out_dtype,
        )

    def scale(self, factor: float) -> LinearOperator:
        """Return scalar multiple ``factor * self``."""
        f = float(factor)
        return LinearOperator(
            shape=self.shape,
            _matvec=lambda x: f * self.matvec(x),
            _rmatvec=lambda y: f * self.rmatvec(y),
            name=f"{f:.3g}*{self.name}",
            dtype=self.dtype,
        )

    def restrict_columns(self, support: Sequence[int] | np.ndarray) -> LinearOperator:
        """Return column-restricted operator A_T: ℝ^{|T|} → ℝᵐ."""
        idx = np.asarray(support, dtype=int)
        if idx.ndim != 1:
            raise ValueError("support must be 1-D")
        k = int(idx.size)
        if k == 0:
            raise ValueError("support must be non-empty")
        n = self.n
        in_dtype = self.dtype

        def fwd(x_sub: np.ndarray) -> np.ndarray:
            full = np.zeros(n, dtype=np.result_type(x_sub.dtype, in_dtype))
            full[idx] = x_sub
            return self.matvec(full)

        def adj(y: np.ndarray) -> np.ndarray:
            return self.rmatvec(y)[idx]

        return LinearOperator(
            shape=(self.m, k),
            _matvec=fwd,
            _rmatvec=adj,
            name=f"{self.name}|_T({k})",
            dtype=self.dtype,
        )

    def to_scipy(self) -> ScipyLinearOperator:
        """Wrap as a ``scipy.sparse.linalg.LinearOperator``."""
        return ScipyLinearOperator(
            shape=self.shape,
            matvec=self.matvec,
            rmatvec=self.rmatvec,
            dtype=self.dtype,
        )

    def solve_ls_on_support(
        self,
        y: np.ndarray,
        support: Sequence[int] | np.ndarray,
        damp: float = 1e-6,
        atol: float = 1e-7,
        btol: float = 1e-7,
        iter_lim: int | None = None,
    ) -> np.ndarray:
        """Solve ``min_{supp(x) ⊆ T} ||A x - y||_2^2 + damp^2 ||x||_2^2`` matrix-free.

        Returns a full-length vector in ℝⁿ supported on ``support``.
        """
        idx = np.unique(np.asarray(support, dtype=int))
        out = np.zeros(self.n, dtype=np.result_type(self.dtype, np.asarray(y).dtype))
        if idx.size == 0:
            return out

        restricted = self.restrict_columns(idx).to_scipy()
        max_it = iter_lim if iter_lim is not None else min(2 * int(idx.size) + 15, 100)
        res = lsqr(
            restricted,
            np.asarray(y),
            damp=damp,
            atol=atol,
            btol=btol,
            iter_lim=max_it,
        )
        out[idx] = res[0]
        return out

    def materialize(self) -> np.ndarray:
        """Explicitly form the dense ``(m, n)`` matrix (for small diagnostics only)."""
        eye_cols = []
        for j in range(self.n):
            e = np.zeros(self.n, dtype=float)
            e[j] = 1.0
            eye_cols.append(self.matvec(e))
        return np.column_stack(eye_cols)

    def spectral_norm(self, n_iter: int = 30, seed: int = 0) -> float:
        """Estimate operator 2-norm ``||A||_2`` via power iteration on ``A^* A``."""
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self.n)
        v /= np.linalg.norm(v) + 1e-15
        sigma = 0.0
        for _ in range(n_iter):
            u = self.matvec(v)
            sigma = float(np.linalg.norm(u))
            if sigma < 1e-15:
                return 0.0
            v = self.rmatvec(u)
            v_norm = float(np.linalg.norm(v))
            if v_norm < 1e-15:
                return 0.0
            v = v / v_norm
        return sigma

    def check_adjoint(self, n_trials: int = 5, seed: int = 0, tol: float = 1e-8) -> float:
        """Verify ``<A x, y> == <x, A^* y>`` over random pairs.

        Returns the maximum relative discrepancy across trials and raises
        :class:`AssertionError` if it exceeds ``tol``.
        """
        rng = np.random.default_rng(seed)
        max_rel_err = 0.0
        is_complex = np.issubdtype(self.dtype, np.complexfloating)
        for _ in range(n_trials):
            x = rng.standard_normal(self.n)
            y = rng.standard_normal(self.m)
            if is_complex:
                x = x + 1j * rng.standard_normal(self.n)
                y = y + 1j * rng.standard_normal(self.m)
            ax = self.matvec(x)
            aty = self.rmatvec(y)
            lhs = np.vdot(y, ax)
            rhs = np.vdot(aty, x)
            denom = max(float(np.linalg.norm(ax) * np.linalg.norm(y)), 1e-12)
            rel_err = float(abs(lhs - rhs) / denom)
            max_rel_err = max(max_rel_err, rel_err)
        if max_rel_err > tol:
            raise AssertionError(
                f"Adjoint test failed for {self.name}: max_rel_err={max_rel_err:.3e} > tol={tol:.3e}"
            )
        return max_rel_err


def from_matrix(matrix: np.ndarray, name: str = "MatrixOp") -> LinearOperator:
    """Wrap an explicit 2-D NumPy matrix as a :class:`LinearOperator`."""
    mat = np.asarray(matrix)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2-D matrix, got shape {mat.shape}")
    mat_h = mat.conj().T
    return LinearOperator(
        shape=(mat.shape[0], mat.shape[1]),
        _matvec=lambda x: mat @ x,
        _rmatvec=lambda y: mat_h @ y,
        name=name,
        dtype=mat.dtype,
    )


def identity_operator(n: int, name: str = "I") -> LinearOperator:
    """Return the n × n identity :class:`LinearOperator`."""
    return LinearOperator(
        shape=(n, n),
        _matvec=lambda x: np.array(x, dtype=float, copy=True),
        _rmatvec=lambda y: np.array(y, dtype=float, copy=True),
        name=name,
        dtype=np.dtype(np.float64),
    )


def stack_operators(
    ops: Sequence[LinearOperator],
    weights: Sequence[float] | None = None,
    name: str = "StackedOp",
) -> LinearOperator:
    """Vertically stack linear operators ``[w_0 A_0; w_1 A_1; ...]`` sharing input dim ``n``."""
    if not ops:
        raise ValueError("stack_operators requires at least one operator")
    n = ops[0].n
    if any(op.n != n for op in ops):
        raise ValueError("All stacked operators must share the same input dimension n")
    w = [1.0] * len(ops) if weights is None else [float(v) for v in weights]
    if len(w) != len(ops):
        raise ValueError("weights length must match ops length")
    slices: list[tuple[int, int]] = []
    pos = 0
    for op in ops:
        slices.append((pos, pos + op.m))
        pos += op.m
    total_m = pos

    def fwd(x: np.ndarray) -> np.ndarray:
        return np.concatenate([wi * op.matvec(x) for wi, op in zip(w, ops)])

    def adj(y: np.ndarray) -> np.ndarray:
        acc = np.zeros(n, dtype=np.float64)
        for wi, op, (s0, s1) in zip(w, ops, slices):
            acc += wi * op.rmatvec(y[s0:s1])
        return acc

    return LinearOperator((total_m, n), fwd, adj, name=name)
