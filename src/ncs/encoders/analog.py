"""Analog-feasible linear measurement operators for nanopore acquisition (Direction 1).

All operators are strictly matrix-free (:class:`LinearOperator`), satisfy exact
adjointness ``<Φ z, y> = <z, Φᵀ y>``, and include hardware-feasible scaling:
- ``make_uniform_decimation``: every q-th sample (e.g. q=3)
- ``make_jittered_subsampling``: stratified jittered clock subsampling
- ``make_integrate_and_dump``: analog boxcar integrator + q-decimation
- ``make_analog_fir_decimation``: short causal/symmetric analog FIR (LPF or random ±1) + q-decimation
- ``make_random_demodulator``: TRUE Tropp et al. (2010) ±1 chipping + integrator (boxcar or leaky RC) + decimation
- ``make_hadamard_encoder``: uniform subsampled O(n log n) sequency-ordered WHT
- ``make_hadamard_multilevel_encoder``: importance-weighted multilevel WHT with E[Φᵀ Φ] = Iₙ
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pywt
from scipy.signal import firwin

from ncs.core.operators import LinearOperator
from ncs.transforms.orthogonal import fwht_sequency, ifwht_sequency


@dataclass(frozen=True)
class Encoder:
    """Named measurement operator with hardware metadata and compression rate."""

    name: str
    op: LinearOperator
    analog_feasible: bool
    decimation_stride: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def m(self) -> int:
        return self.op.m

    @property
    def n(self) -> int:
        return self.op.n

    @property
    def rate(self) -> float:
        return float(self.op.m / self.op.n)

    def encode(self, z: np.ndarray) -> np.ndarray:
        return self.op.matvec(z)


def make_uniform_decimation(n: int, q: int = 3, offset: int = 0) -> Encoder:
    """Take every q-th time-domain sample (normalized by ``sqrt(n / m)``)."""
    if q < 1:
        raise ValueError(f"Decimation stride q must be >= 1, got {q}")
    if not (0 <= offset < q):
        raise ValueError(f"offset must satisfy 0 <= offset < {q}, got {offset}")
    indices = np.arange(offset, n, q, dtype=int)
    m = int(indices.size)
    scale = float(np.sqrt(n / m))

    def fwd(z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float64)[indices] * scale

    def adj(y: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        out[indices] = np.asarray(y, dtype=np.float64) * scale
        return out

    op = LinearOperator((m, n), fwd, adj, name=f"Decim(q={q})")
    return Encoder(
        name=f"decim_q{q}",
        op=op,
        analog_feasible=True,
        decimation_stride=q,
        metadata={"indices": indices, "q": q, "offset": offset, "scale": scale},
    )


def make_jittered_subsampling(
    n: int,
    m: int,
    stratified: bool = True,
    seed: int = 0,
) -> Encoder:
    """Jittered-clock time-domain subsampling (1 sample per stratum if ``stratified=True``)."""
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    rng = np.random.default_rng(seed)
    if stratified:
        edges = np.linspace(0, n, m + 1, dtype=int)
        indices = np.array(
            [int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1]))) for i in range(m)],
            dtype=int,
        )
    else:
        indices = np.sort(rng.choice(n, size=m, replace=False))
    scale = float(np.sqrt(n / m))

    def fwd(z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float64)[indices] * scale

    def adj(y: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        out[indices] = np.asarray(y, dtype=np.float64) * scale
        return out

    label = "jitter_strat" if stratified else "subsample_unif"
    op = LinearOperator((m, n), fwd, adj, name=f"{label}(m={m})")
    return Encoder(
        name=label,
        op=op,
        analog_feasible=True,
        metadata={"indices": indices, "scale": scale, "stratified": stratified},
    )


def make_integrate_and_dump(n: int, m: int | None = None, q: int | None = None) -> Encoder:
    """Analog integrate-and-dump ADC: averages consecutive bins of width ``~n/m``.

    Physically realized by a single switched capacitor integrator before a reduced-rate
    ADC. Rows are strictly orthogonal with unit-norm scaling ``1 / sqrt(bin_len)``
    (or ``sqrt(n/m) / bin_len`` so energy is preserved on constant/low-freq signals).
    Specifically, using ``scale_i = 1 / sqrt(bin_len_i)`` makes ``Φ Φᵀ = I_m`` exact!
    """
    if q is not None:
        edges = np.arange(0, n + 1, q, dtype=int)
        if edges[-1] < n:
            edges = np.append(edges, n)
        # Drop tiny remainder bin if exact stride desired? Keep full coverage via m = n // q bins
        m_eff = n // q
        edges = np.linspace(0, n, m_eff + 1, dtype=int)
        stride: int | None = q if n % q == 0 else None
    elif m is not None:
        if not (1 <= m < n):
            raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
        m_eff = int(m)
        edges = np.linspace(0, n, m_eff + 1, dtype=int)
        stride = n // m_eff if n % m_eff == 0 else None
    else:
        raise ValueError("Provide either m or q")

    starts = edges[:-1]
    ends = edges[1:]
    lengths = (ends - starts).astype(np.float64)
    # Tight-row normalization: ||row_i||_2 = 1 => Φ Φᵀ = I_m (and E[||Φz||²] = (m/n)||z||² for white noise,
    # while preserving low-freq energy ||Φ 1||² = ||1||² = n!)
    inv_sqrt_len = 1.0 / np.sqrt(lengths)

    if stride is not None:
        # Fast vectorized reshape path
        inv_sqrt_q = 1.0 / np.sqrt(float(stride))

        def fwd(z: np.ndarray) -> np.ndarray:
            return np.sum(np.asarray(z, dtype=np.float64).reshape(m_eff, stride), axis=1) * inv_sqrt_q

        def adj(y: np.ndarray) -> np.ndarray:
            return np.repeat(np.asarray(y, dtype=np.float64) * inv_sqrt_q, stride)
    else:
        def fwd(z: np.ndarray) -> np.ndarray:
            arr = np.asarray(z, dtype=np.float64)
            cs = np.concatenate(([0.0], np.cumsum(arr)))
            return (cs[ends] - cs[starts]) * inv_sqrt_len

        def adj(y: np.ndarray) -> np.ndarray:
            arr = np.asarray(y, dtype=np.float64) * inv_sqrt_len
            out = np.empty(n, dtype=np.float64)
            for i in range(m_eff):
                out[starts[i] : ends[i]] = arr[i]
            return out

    op = LinearOperator((m_eff, n), fwd, adj, name=f"IntDump(m={m_eff})")
    return Encoder(
        name="integrate_dump",
        op=op,
        analog_feasible=True,
        decimation_stride=stride,
        metadata={"starts": starts, "ends": ends},
    )


def make_analog_fir_decimation(
    n: int,
    m: int,
    mode: str = "lowpass",
    taps: int = 11,
    seed: int = 0,
) -> Encoder:
    """Short analog FIR filter (circular/symmetric convolution) + decimation to ``m`` samples.

    Modes:
      - ``lowpass``: analog anti-aliasing windowed-sinc LPF (cutoff ``0.95 * m / n``) + decimation.
      - ``random_rademacher``: Romberg-style random ±1 short-tap FIR (analog tapped delay line) + decimation.
      - ``random_gaussian``: random Gaussian short-tap FIR + decimation.
    """
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    rng = np.random.default_rng(seed)
    taps = int(taps)
    if taps % 2 == 0:
        taps += 1

    if mode == "lowpass":
        cutoff = min(0.95 * (m / n), 0.99)
        h = firwin(taps, cutoff=cutoff, window="hamming")
        # Normalize so ||h||_2 = 1 (energy-matched to integrate-and-dump)
        h = h / np.linalg.norm(h)
    elif mode == "random_rademacher":
        h = rng.choice([-1.0, 1.0], size=taps).astype(np.float64)
        h = h / np.linalg.norm(h)
    elif mode == "random_gaussian":
        h = rng.standard_normal(taps)
        h = h / np.linalg.norm(h)
    else:
        raise ValueError(f"Unknown analog FIR mode '{mode}'")

    # Sample indices evenly spaced across [0, n) with exact stride n/m when m divides n
    indices = np.floor(np.arange(m) * (n / m)).astype(int)

    half = taps // 2
    # FFT-based exact circular convolution (zero edge artifacts in periodic model & exact adjoint!)
    h_pad = np.zeros(n, dtype=np.float64)
    # Center kernel at index 0 (zero-phase / circularly wrapped)
    for k_idx in range(taps):
        shift = (k_idx - half) % n
        h_pad[shift] = h[k_idx]
    h_fft = np.fft.rfft(h_pad)
    scale = float(np.sqrt(n / m)) if mode != "lowpass" else 1.0

    def fwd(z: np.ndarray) -> np.ndarray:
        conv = np.fft.irfft(np.fft.rfft(np.asarray(z, dtype=np.float64)) * h_fft, n=n)
        return conv[indices] * scale

    def adj(y: np.ndarray) -> np.ndarray:
        up = np.zeros(n, dtype=np.float64)
        up[indices] = np.asarray(y, dtype=np.float64) * scale
        return np.fft.irfft(np.fft.rfft(up) * np.conj(h_fft), n=n)

    stride = n // m if n % m == 0 else None
    label = f"fir_{mode}_t{taps}"
    op = LinearOperator((m, n), fwd, adj, name=label)
    return Encoder(
        name=label,
        op=op,
        analog_feasible=True,
        decimation_stride=stride,
        metadata={"kernel": h, "indices": indices, "mode": mode, "taps": taps, "scale": scale},
    )


def make_analog_bessel_decimation(
    n: int,
    m: int,
    order: int = 4,
    cutoff_scale: float = 0.90,
) -> Encoder:
    """Passive causal analog Bessel low-pass filter (maximally flat group delay) + decimation.

    Models an Oxford Nanopore ASIC analog front-end filter before a reduced-rate ADC.
    Uses ``scipy.signal.bessel`` + causal ``lfilter`` (exact O(n) forward, exact
    time-reversed ``lfilter`` Euclidean adjoint to machine precision!).
    """
    from scipy.signal import bessel, lfilter

    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    cutoff = min(cutoff_scale * (m / n), 0.95)
    b_coef, a_coef = bessel(order, cutoff, btype="low", norm="phase")
    indices = np.floor(np.arange(m) * (n / m)).astype(int)
    # Match DC gain scale cleanly: lfilter has unity DC gain (sum(b)/sum(a) == 1)
    # Normalize by sqrt(m / n) or keep unity gain with exact adjoint
    scale = 1.0

    def fwd(z: np.ndarray) -> np.ndarray:
        filtered = lfilter(b_coef, a_coef, np.asarray(z, dtype=np.float64))
        return filtered[indices] * scale

    def adj(y: np.ndarray) -> np.ndarray:
        up = np.zeros(n, dtype=np.float64)
        up[indices] = np.asarray(y, dtype=np.float64) * scale
        # Exact transpose of causal lower-triangular Toeplitz IIR is time-reversed IIR
        return lfilter(b_coef, a_coef, up[::-1])[::-1]

    stride = n // m if n % m == 0 else None
    op = LinearOperator((m, n), fwd, adj, name=f"BesselLPF(ord={order},m={m})")
    return Encoder(
        name=f"bessel_lpf_o{order}",
        op=op,
        analog_feasible=True,
        decimation_stride=stride,
        metadata={"b": b_coef, "a": a_coef, "indices": indices, "order": order, "scale": scale},
    )


def make_random_demodulator(
    n: int,
    m: int,
    accumulator: str = "boxcar",
    rc_alpha: float = 0.85,
    seed: int = 0,
) -> Encoder:
    """TRUE Tropp et al. (2010) Random Demodulator: ±1 chipping → analog accumulator → decimation.

    Fixes the v1 bug where chipping was applied pointwise before bare subsampling
    (which only flipped signs without mixing samples!). Here every output sample
    genuinely integrates across multiple chipped input samples:
      - ``accumulator='boxcar'``: integrate-and-dump over disjoint bins (orthogonal rows, ``Φ Φᵀ = (n/m) I`` or normalized ``I``).
      - ``accumulator='leaky_rc'``: continuous-time-analog 1st-order leaky RC integrator
        ``v[t] = α v[t-1] + r[t] z[t]`` sampled at ``m`` evenly spaced ADC ticks.
    """
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    rng = np.random.default_rng(seed)
    chip = rng.choice([-1.0, 1.0], size=n).astype(np.float64)

    if accumulator == "boxcar":
        iad = make_integrate_and_dump(n, m=m)
        # Scale by sqrt(n / m) so E[||Φ z||²] = ||z||² for any signal!
        # Wait: for boxcar with 1/sqrt(len) rows, row norm is 1 => E[(r^T z)^2] = (1/len)*sum(z^2),
        # summed over m bins gives ||z||^2 / (n/m) = (m/n) ||z||^2! So multiply by sqrt(n/m)!
        scale = float(np.sqrt(n / m))
        iad_op = iad.op

        def fwd(z: np.ndarray) -> np.ndarray:
            return iad_op.matvec(chip * np.asarray(z, dtype=np.float64)) * scale

        def adj(y: np.ndarray) -> np.ndarray:
            return chip * iad_op.rmatvec(np.asarray(y, dtype=np.float64) * scale)

        op = LinearOperator((m, n), fwd, adj, name=f"RandDemod_boxcar(m={m})")
        return Encoder(
            name="rand_demod_boxcar",
            op=op,
            analog_feasible=True,
            decimation_stride=iad.decimation_stride,
            metadata={"chip": chip, "accumulator": "boxcar", "scale": scale},
        )

    if accumulator == "leaky_rc":
        alpha = float(rc_alpha)
        edges = np.linspace(0, n, m + 1, dtype=int)
        sample_idx = np.maximum(edges[1:] - 1, 0)
        # Steady-state variance of leaky RC output on unit white input is 1 / (1 - alpha^2)
        scale = float(np.sqrt((1.0 - alpha**2) * (n / m)))

        def fwd_rc(z: np.ndarray) -> np.ndarray:
            chipped = chip * np.asarray(z, dtype=np.float64)
            v = np.empty(n, dtype=np.float64)
            acc = 0.0
            for t in range(n):
                acc = alpha * acc + chipped[t]
                v[t] = acc
            return v[sample_idx] * scale

        def adj_rc(y: np.ndarray) -> np.ndarray:
            # Exact adjoint of causal IIR v[t] = alpha * v[t-1] + u[t] is anti-causal recursion!
            u = np.zeros(n, dtype=np.float64)
            u[sample_idx] = np.asarray(y, dtype=np.float64) * scale
            w = np.empty(n, dtype=np.float64)
            acc = 0.0
            for t in range(n - 1, -1, -1):
                acc = alpha * acc + u[t]
                w[t] = acc
            return chip * w

        op = LinearOperator((m, n), fwd_rc, adj_rc, name=f"RandDemod_RC(m={m},a={alpha})")
        return Encoder(
            name="rand_demod_rc",
            op=op,
            analog_feasible=True,
            metadata={"chip": chip, "accumulator": "leaky_rc", "rc_alpha": alpha, "sample_idx": sample_idx},
        )

    raise ValueError(f"Unknown accumulator '{accumulator}' (use 'boxcar' or 'leaky_rc')")


def _dyadic_wht_bands(n: int) -> list[tuple[int, int]]:
    r = int(np.log2(n))
    bands = [(0, 2)]
    for lvl in range(2, r + 1):
        bands.append((2 ** (lvl - 1), 2**lvl))
    return bands


def _allocate_capped(weights: np.ndarray, total: int, capacities: np.ndarray) -> np.ndarray:
    """Water-filling / capped largest-remainder integer allocation summing to ``total``."""
    caps = np.asarray(capacities, dtype=int)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    if np.sum(w) <= 0:
        w = np.ones_like(w)
    alloc = np.zeros_like(caps)
    rem = int(total)
    active = np.ones(len(caps), dtype=bool)
    # Iteratively saturate bands whose proportional share exceeds capacity
    while rem > 0 and np.any(active):
        w_act = w * active
        if np.sum(w_act) <= 0:
            w_act = active.astype(np.float64)
        raw = rem * (w_act / np.sum(w_act))
        over = active & (raw >= (caps - alloc))
        if np.any(over):
            for i in np.nonzero(over)[0]:
                add = int(caps[i] - alloc[i])
                alloc[i] += add
                rem -= add
                active[i] = False
        else:
            floors = np.floor(raw).astype(int)
            alloc += floors
            rem -= int(np.sum(floors))
            frac = raw - floors
            order = np.argsort(-frac)
            for idx in order:
                if rem == 0:
                    break
                if alloc[idx] < caps[idx]:
                    alloc[idx] += 1
                    rem -= 1
            break
    return alloc


def make_hadamard_encoder(n: int, m: int, seed: int = 0) -> Encoder:
    """Uniformly subsampled O(n log n) sequency-ordered Walsh-Hadamard encoder (E[Φᵀ Φ] = Iₙ)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard encoder requires power-of-two n, got {n}")
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(n, size=m, replace=False))
    scale = float(np.sqrt(n / m))

    def fwd(z: np.ndarray) -> np.ndarray:
        return fwht_sequency(np.asarray(z, dtype=np.float64))[indices] * scale

    def adj(y: np.ndarray) -> np.ndarray:
        buf = np.zeros(n, dtype=np.float64)
        buf[indices] = np.asarray(y, dtype=np.float64) * scale
        return ifwht_sequency(buf)

    op = LinearOperator((m, n), fwd, adj, name=f"WHT_unif(m={m})")
    return Encoder(
        name="hadamard_unif",
        op=op,
        analog_feasible=True,
        metadata={"indices": indices, "scale": scale},
    )


def make_hadamard_multilevel_encoder(
    n: int,
    m: int,
    wavelet: str = "coif3",
    local_sparsities: np.ndarray | None = None,
    power_law: float | None = None,
    seed: int = 0,
) -> Encoder:
    """Importance-weighted Multilevel Sequency Walsh-Hadamard encoder with EXACT ``E[Φᵀ Φ] = Iₙ``.

    Fixes the v1 bug where all bands were scaled by a single global ``sqrt(n/m)``.
    Each sampled row in dyadic band ``k`` (of size ``N_k`` with ``m_k`` sampled rows)
    is scaled by ``w_k = sqrt(N_k / m_k)``. Consequently:
        E[Φᵀ Φ] = Hᵀ diag(E[w_i² 1_{i ∈ Ω}]) H = Hᵀ diag((N_k/m_k)*(m_k/N_k)) H = Iₙ
    provided ``m_k >= 1`` for every band!
    """
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Multilevel Hadamard requires power-of-two n, got {n}")
    if not (1 <= m < n):
        raise ValueError(f"m must satisfy 1 <= m < n={n}, got {m}")
    rng = np.random.default_rng(seed)
    bands = _dyadic_wht_bands(n)
    r = len(bands)
    band_sizes = np.array([b1 - b0 for (b0, b1) in bands], dtype=int)

    if power_law is not None:
        # Smooth variable-density allocation concentrating on low-sequency nanopore bands
        raw_weights = np.array(
            [band_sizes[k] * (2.0 ** (-power_law * k)) for k in range(r)], dtype=np.float64
        )
    else:
        wobj = pywt.Wavelet(wavelet)
        alpha = max((wobj.dec_len - 1) / 2.0, 1.0)
        nu = float(wobj.vanishing_moments_psi or 1.0)
        if local_sparsities is not None:
            s = np.asarray(local_sparsities, dtype=np.float64)
            if s.size != r:
                # Resample/pad if DWT has r+1 bands vs WHT r bands
                s = np.interp(np.linspace(0, 1, r), np.linspace(0, 1, s.size), s)
        else:
            # Typical decaying nanopore local sparsity across scales
            s = np.array([band_sizes[k] * (0.65**k) for k in range(r)], dtype=np.float64)
        raw_weights = np.zeros(r, dtype=np.float64)
        for k in range(r):
            nb = float(np.max(s[max(0, k - 1) : min(r, k + 2)]))
            c2f = sum(float(s[j] * 2.0 ** (-(alpha - 0.5) * (k - j))) for j in range(k))
            f2c = sum(float(s[j] * 2.0 ** (-nu * (j - k))) for j in range(k + 1, r))
            raw_weights[k] = nb + c2f + f2c

    # Guarantee at least 1 sample per band whenever m >= r so E[Φᵀ Φ] = Iₙ holds strictly
    if m >= r:
        base = np.minimum(np.ones(r, dtype=int), band_sizes)
        extra = _allocate_capped(raw_weights, m - int(np.sum(base)), band_sizes - base)
        alloc = base + extra
    else:
        alloc = _allocate_capped(raw_weights, m, band_sizes)

    idx_list: list[np.ndarray] = []
    weight_list: list[np.ndarray] = []
    for (b0, b1), m_k, n_k in zip(bands, alloc, band_sizes):
        if m_k <= 0:
            continue
        chosen = np.sort(rng.choice(np.arange(b0, b1), size=int(m_k), replace=False))
        idx_list.append(chosen)
        weight_list.append(np.full(int(m_k), np.sqrt(float(n_k) / float(m_k)), dtype=np.float64))

    indices = np.concatenate(idx_list)
    row_weights = np.concatenate(weight_list)

    def fwd(z: np.ndarray) -> np.ndarray:
        return fwht_sequency(np.asarray(z, dtype=np.float64))[indices] * row_weights

    def adj(y: np.ndarray) -> np.ndarray:
        buf = np.zeros(n, dtype=np.float64)
        buf[indices] = np.asarray(y, dtype=np.float64) * row_weights
        return ifwht_sequency(buf)

    op = LinearOperator((m, n), fwd, adj, name=f"WHT_ML(m={m})")
    return Encoder(
        name="hadamard_multilevel",
        op=op,
        analog_feasible=True,
        metadata={
            "indices": indices,
            "row_weights": row_weights,
            "bands": bands,
            "allocations": alloc,
        },
    )
