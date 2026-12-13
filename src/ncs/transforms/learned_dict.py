"""Data-driven orthogonal Karhunen-Loève (PCA) basis and learned overcomplete dictionaries."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import MiniBatchDictionaryLearning

from ncs.core.operators import LinearOperator
from ncs.transforms.base import Transform


def fit_block_kl_basis(
    train_windows: np.ndarray,
    block_size: int = 64,
    lapped: bool = True,
) -> Transform:
    """Learn an empirical Karhunen-Loève (PCA) orthogonal basis on nanopore patches.

    When ``lapped=False``, applies the learned ``block_size × block_size`` orthogonal
    basis independently on non-overlapping blocks of a length-``n`` window (exact
    orthogonal basis). When ``lapped=True``, combines it with a 50%-overlap periodic
    sine window to yield a 2x Parseval tight frame with zero block-edge seams!
    """
    data = np.asarray(train_windows, dtype=np.float64)
    n_win, n = data.shape
    b = int(block_size)
    if n % b != 0:
        raise ValueError(f"Window length n={n} must be divisible by block_size={b}")

    # Extract patches across training windows; keep DC atom explicitly as first basis vector!
    patches = data.reshape(-1, b)
    # Construct exact DC unit vector e_dc and learn PCA strictly on the orthogonal complement
    e_dc = np.full(b, 1.0 / np.sqrt(b), dtype=np.float64)
    ac_patches = patches - (patches @ e_dc)[:, None] * e_dc[None, :]
    cov = (ac_patches.T @ ac_patches) / max(len(ac_patches), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending and drop the tiny eigenvector parallel to e_dc
    order = np.argsort(eigvals)[::-1]
    ac_basis = eigvecs[:, order[: b - 1]]  # (b, b-1)
    # Gram-Schmidt re-orthogonalize against e_dc to guarantee machine-precision orthogonality
    q_mat, _ = np.linalg.qr(np.column_stack([e_dc, ac_basis]))
    # Ensure first atom is +e_dc
    if np.dot(q_mat[:, 0], e_dc) < 0:
        q_mat[:, 0] = -q_mat[:, 0]
    u_t = q_mat.T  # (b, b): rows are orthonormal atoms

    if not lapped:
        n_blocks = n // b

        def fwd(z: np.ndarray) -> np.ndarray:
            return (np.asarray(z, dtype=np.float64).reshape(n_blocks, b) @ q_mat).reshape(n)

        def inv(c: np.ndarray) -> np.ndarray:
            return (np.asarray(c, dtype=np.float64).reshape(n_blocks, b) @ u_t).reshape(n)

        analysis = LinearOperator((n, n), fwd, inv, name=f"KL(B={b})")
        synthesis = LinearOperator((n, n), inv, fwd, name=f"IKL(B={b})")
        return Transform(
            name=f"kl_B{b}",
            n=n,
            p=n,
            analysis=analysis,
            synthesis=synthesis,
            is_orthogonal=True,
            is_tight_frame=True,
            has_exact_inverse=True,
            frame_bound=1.0,
            metadata={"family": "learned_kl", "block_size": b, "basis": q_mat},
        )

    hop = b // 2
    n_blocks = n // hop
    win = np.sin(np.pi * (np.arange(b, dtype=np.float64) + 0.5) / b)
    p = n_blocks * b

    def fwd_lap(z: np.ndarray) -> np.ndarray:
        sig = np.asarray(z, dtype=np.float64)
        ext = np.concatenate([sig, sig[:hop]])
        out = np.empty((n_blocks, b), dtype=np.float64)
        for i in range(n_blocks):
            s0 = i * hop
            out[i] = (win * ext[s0 : s0 + b]) @ q_mat
        return out.reshape(p)

    def inv_lap(c: np.ndarray) -> np.ndarray:
        blocks = np.asarray(c, dtype=np.float64).reshape(n_blocks, b)
        acc = np.zeros(n + hop, dtype=np.float64)
        for i in range(n_blocks):
            s0 = i * hop
            acc[s0 : s0 + b] += win * (blocks[i] @ u_t)
        acc[:hop] += acc[n : n + hop]
        return acc[:n]

    analysis = LinearOperator((p, n), fwd_lap, inv_lap, name=f"LappedKL(B={b})")
    synthesis = LinearOperator((n, p), inv_lap, fwd_lap, name=f"ILappedKL(B={b})")
    return Transform(
        name=f"lapped_kl_B{b}",
        n=n,
        p=p,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=False,
        is_tight_frame=True,
        has_exact_inverse=True,
        frame_bound=1.0,
        metadata={"family": "learned_kl_lapped", "block_size": b, "redundancy": 2, "basis": q_mat},
    )


def fit_overcomplete_patch_dictionary(
    train_windows: np.ndarray,
    block_size: int = 64,
    n_atoms: int = 128,
    alpha: float = 0.5,
    max_iter: int = 150,
    seed: int = 0,
) -> Transform:
    """Learn a non-orthogonal overcomplete patch dictionary on ``train_windows``.

    Includes an explicit constant DC atom plus ``n_atoms - 1`` unit-norm AC atoms
    learned via online sparse dictionary learning on ``cliveome`` training patches.
    Lifted to full window length ``n`` via block synthesis ``D ∈ ℝ^{n × (n/B * n_atoms)}``.
    """
    data = np.asarray(train_windows, dtype=np.float64)
    _, n = data.shape
    b = int(block_size)
    if n % b != 0:
        raise ValueError(f"Window length n={n} must be divisible by block_size={b}")
    n_blocks = n // b

    patches = data.reshape(-1, b)
    ac_patches = patches - np.mean(patches, axis=1, keepdims=True)
    # Normalize patch scale for numerical stability during dictionary learning
    scale = float(np.std(ac_patches)) + 1e-12
    ac_normed = ac_patches / scale

    rng = np.random.default_rng(seed)
    max_patches = min(len(ac_normed), 4000)
    idx = rng.choice(len(ac_normed), size=max_patches, replace=False)

    dl = MiniBatchDictionaryLearning(
        n_components=n_atoms - 1,
        alpha=alpha,
        batch_size=128,
        max_iter=max_iter,
        fit_algorithm="lars",
        transform_algorithm="lasso_lars",
        random_state=seed,
    )
    dl.fit(ac_normed[idx])
    ac_atoms = dl.components_.T  # (b, n_atoms - 1)
    # Remove any residual mean and normalize each AC atom to unit L2 norm
    ac_atoms = ac_atoms - np.mean(ac_atoms, axis=0, keepdims=True)
    norms = np.linalg.norm(ac_atoms, axis=0, keepdims=True)
    ac_atoms = ac_atoms / np.maximum(norms, 1e-12)

    dc_atom = np.full((b, 1), 1.0 / np.sqrt(b), dtype=np.float64)
    D_patch = np.hstack([dc_atom, ac_atoms])  # (b, n_atoms)
    D_pinv = np.linalg.pinv(D_patch)          # (n_atoms, b)
    p = n_blocks * n_atoms

    def syn_fwd(x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64).reshape(n_blocks, n_atoms) @ D_patch.T).reshape(n)

    def syn_adj(z: np.ndarray) -> np.ndarray:
        return (np.asarray(z, dtype=np.float64).reshape(n_blocks, b) @ D_patch).reshape(p)

    def ana_fwd(z: np.ndarray) -> np.ndarray:
        return (np.asarray(z, dtype=np.float64).reshape(n_blocks, b) @ D_pinv.T).reshape(p)

    def ana_adj(x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64).reshape(n_blocks, n_atoms) @ D_pinv).reshape(n)

    analysis = LinearOperator((p, n), ana_fwd, ana_adj, name=f"DL_pinv(B={b},P={n_atoms})")
    synthesis = LinearOperator((n, p), syn_fwd, syn_adj, name=f"DL(B={b},P={n_atoms})")
    return Transform(
        name=f"dict_B{b}_P{n_atoms}",
        n=n,
        p=p,
        analysis=analysis,
        synthesis=synthesis,
        is_orthogonal=False,
        is_tight_frame=False,
        has_exact_inverse=True,
        metadata={
            "family": "learned_dictionary",
            "block_size": b,
            "n_atoms": n_atoms,
            "D_patch": D_patch,
        },
    )
