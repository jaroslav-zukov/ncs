# Nanopore Compressive Sensing (NCS) — Problem Specification & Ground-Up Revamp Plan

## 1. Solidified Problem Statement

### 1.1 Objective
Given an arbitrary-length Oxford Nanopore Technologies (ONT) ionic-current read ("squiggle") $z \in \mathbb{R}^L$ sampled at $f_s = 4000\,\text{Hz}$, determine the **minimum linear (or learned) measurement rate** $\rho = m / n$ (targeting $\rho < 0.5$, aiming for $\rho \le 1/3$ and below) from which $z$ can be reconstructed with low **relative $\ell_2$ error**, using **analog-feasible acquisition** on the encoder side and an optimal **sparsifying transform + reconstruction algorithm** on the decoder side.

Two complementary research directions drive the revamp:
1. **Direction 1 — The Encoder ($\Phi$):** Progress from mathematically grounded analog-feasible linear acquisition operators (e.g., uniform/jittered subsampling, integrate-and-dump, short analog FIR + decimation, true random demodulation, Walsh-Hadamard multiplexing) with dense Gaussian as the theoretical lower-bound baseline, to **jointly optimized sensing matrices** (constrained to analog-feasible structures as well as unconstrained) and **neural autoencoders** (paving the way for future compressed-domain Dorado front-end fine-tuning).
2. **Direction 2 — The Sparsifying Representation ($\Psi$) & Coherence:** Search broadly across orthogonal bases, **redundant frames**, **non-orthogonal dictionaries**, **analysis/TV operators**, **learned dictionaries**, and **complex/quaternion transforms**, paired with **any effective sparsity structure** (plain $k$-sparse, rooted tree-sparse, sparsity-in-levels, group/block-sparse, and analysis/piecewise-constant co-sparsity), optimizing the joint tradeoff between *real-squiggle compressibility* and *incoherence with $\Phi$*.

Quantization ($Q(\Phi z)$) and downstream Dorado basecalling validation are intentionally deferred until the continuous-valued reconstruction pipeline establishes strong operating points.

---

### 1.2 Empirical Ground Truth from `cliveome.pod5`
Initial profiling of [cliveome.pod5](../../data/raw/cliveome.pod5) (4,000 reads, `sqk-ulk114` / `FLO-PRO114M`, $f_s = 4000\,\text{Hz}$) reveals key physical properties that must shape the math:

| Property | Measured Value | Modeling Implication |
| :--- | :--- | :--- |
| Read length $L$ | Min 11,031 · Median 275,085 · Max 7,803,933 | Truncating to a single power-of-2 discards >95% of data; **full windowed streaming** is essential. |
| Calibrated current (`signal_pa`) | Mean $92.3 \pm 3.8\,\text{pA}$, Std $23.4 \pm 3.5\,\text{pA}$ | **>94% of raw signal energy is DC offset.** Raw relative $\ell_2$ error is ~5× smaller than AC error and can mask bad reconstructions. |
| AC spectral concentration | 84.8% below $0.1\,f_{\text{Nyq}}$, 93.6% below $0.2\,f_{\text{Nyq}}$, 96.2% below $0.3\,f_{\text{Nyq}}$ | Strong low-frequency concentration + sharp $k$-mer plateau transitions (~10 samples/base). |
| Oracle best-$k$ AC rel. $\ell_2$ ($n=4096$) | At 20%: Haar `0.136`, Coif3 `0.147`, Coif9 `0.155`, RFFT `0.188`; at 30%: Haar `0.077`, Coif9 `0.104` | Real squiggles are **compressible, never strictly sparse**; long-filter wavelets (`coif9`) lose raw sparsity compared to short wavelets (`haar`/`coif3`) at moderate $k/n$. |

> [!IMPORTANT]
> **Evaluation Metrics:** Every experiment will report **both** raw relative $\ell_2$ error $\frac{\|\hat{z} - z\|_2}{\|z\|_2}$ and **centered (AC) relative $\ell_2$ error** $\frac{\|\hat{z} - z\|_2}{\|z - \bar{z}\|_2}$ (plus SNR in dB and the ratio to the oracle best-$k$ error in $\Psi$). Reporting centered error prevents trivial DC-preserving methods from appearing artificially accurate.

---

## 2. Mathematical Foundation & Lean 4 Formalization

### 2.1 Unified Problem Formulation (Synthesis & Analysis)
For a signal window $z \in \mathbb{R}^n$ and measurement vector $y = \Phi z + e \in \mathbb{R}^m$:
- **Synthesis model** (orthogonal basis or overcomplete dictionary $D \in \mathbb{R}^{n \times p}$, $p \ge n$):
  $$z = D x, \quad y = (\Phi D) x + e, \qquad x \in \mathcal{M}_k \text{ or } \min_x \|W x\|_1 \text{ s.t. } \|\Phi D x - y\|_2 \le \varepsilon$$
- **Analysis / Co-sparse model** (redundant frame or finite-difference operator $\Omega \in \mathbb{R}^{p \times n}$, e.g. TV $\Omega = D_1$, SWT, DT-CWT):
  $$\min_{z \in \mathbb{R}^n} \|W \Omega z\|_1 \quad \text{s.t.} \quad \|\Phi z - y\|_2 \le \varepsilon$$

### 2.2 The Core Coherence / Nullspace Mechanism for Analog Acquisition
Taking every $q$-th sample ($y = S_q z$, e.g. $q=3$) introduces a fundamental mathematical constraint:
- Any compactly supported fine-scale atom (e.g., level-1 Haar wavelet supported on 2 adjacent samples) can lie entirely inside $\ker(S_q)$, yielding $\mu(S_q, \Psi) = O(1)$ and making exact recovery impossible.
- Two mathematically principled resolutions (which we will test head-to-head and combine):
  1. **Analog Front-End Delocalization (Direction 1):** Replace bare point-sampling with analog-implementable linear mixing prior to the reduced-rate ADC — **integrate-and-dump** (boxcar over $q$ samples), **short analog FIR low-pass/random filter + decimation** (Toeplitz random convolution), **true Random Demodulator** ($\pm 1$ chipping $\to$ accumulate/LPF $\to$ decimate, fixing the broken pointwise-only implementation in the legacy code), **jittered/non-uniform time sampling**, or **Walsh-Hadamard multiplexing** (with exact per-band importance weights $\sqrt{N_k / m_k}$).
  2. **Delocalized / Analysis Representations (Direction 2):** Pair time-domain subsampling with transforms whose synthesis atoms are spread across time — **Total Variation / step-function cumulative-sum dictionaries** (matching piecewise-constant $k$-mer plateaus!), **deep Wavelet Packets / DCT / Gabor frames**, **Dual-Tree Complex / Quaternion analytic frames**, and **coherence-minimized learned dictionaries**.

### 2.3 Formalization in Lean 4 (`formal/`)
We will create a standalone Lean 4 Lake project (`formal/`) proving the exact mathematical backbone of our framework (targeting core, verifiable theorems rather than hand-waving):
1. **Operator & Frame Algebra:** Exact adjoint identities $\langle \Phi z, y \rangle = \langle z, \Phi^\top y \rangle$, tight-frame / Parseval reconstruction $D D^\top = c I$, and proper importance-weighted multilevel isometry $\mathbb{E}[\Phi^\top \Phi] = I$.
2. **Coherence & Identifiability Theorems:**
   - Mutual coherence $\mu(A)$ lower bound (Welch-type / normalized Gram bound) and $\ell_0$/$\ell_1$ unique recovery condition via Spark / Null Space Property (NSP) / coherence ($k < \frac{1}{2}(1 + 1/\mu(A))$).
   - **Impossibility / Blind-Spot Lemma for Uniform Decimation vs. Compact Atoms:** Formal proof that uniform $q$-decimation $S_q$ has a nontrivial kernel containing 2-tap fine Haar atoms for $q \ge 3$, quantifying why analog mixing or delocalized/analysis priors are mathematically necessary.
   - **Norm-Preservation / Frame Bounds for Selected Transform:** Formalize the exact invertibility / unitary or tight-frame property of the winning transformation (including any complex/quaternion lifting transform we adopt).

---

## 3. Architectural Scope of the Ground-Up Revamp

### 3.1 Clean-Slate Package Structure
Replace the ad-hoc legacy modules in `src/ncs/` with a clean, matrix-free, testable research codebase:

```text
ncs/
├── formal/                       # Lean 4 Lake project (coherence, NSP, frame & encoder proofs)
├── src/ncs/
│   ├── data/
│   │   ├── pod5_dataset.py       # Streaming cliveome.pod5 reader, pA calibration, deterministic train/val/test split
│   │   └── windowing.py          # Full-read overlap-add / COLA Hann & block windowing + stitching
│   ├── core/
│   │   ├── operators.py          # Matrix-free LinearOperator (matvec, rmatvec, composition, adjoint check)
│   │   ├── metrics.py            # Raw & centered rel-L2, SNR (dB), oracle gap, compression ratio, runtime
│   │   └── diagnostics.py        # Mutual coherence, local coherence matrix, empirical Model-RIP, Gram diagnostics
│   ├── encoders/                 # Direction 1
│   │   ├── analog.py             # Uniform decimation, jittered subsampling, integrate-and-dump, analog FIR+decim,
│   │   │                         # true Random Demodulator (chip+LPF+decim), Toeplitz random conv, Hadamard (unif & multilevel)
│   │   ├── baselines.py          # Gaussian (lower bound), real-DOF-matched Fourier/DCT subsampling
│   │   ├── joint_opt.py          # Jointly trained (Φ, D) via coherence minimization + analog-feasibility projection
│   │   └── neural.py             # PyTorch CPU 1D-Conv / Wavelet / Linear-Frontend Autoencoders & unrolled LISTA
│   ├── transforms/               # Direction 2
│   │   ├── orthogonal.py         # PyWavelets orthogonal DWTs, DCT, DST, WHT, real Fourier
│   │   ├── packets.py            # Corpus-optimal Wavelet Packet best-basis (non-oracle!)
│   │   ├── frames.py             # Biorthogonal DWT, Undecimated SWT, Dual-Tree CWT, Gabor/STFT, TV/Finite-Diff
│   │   ├── quaternion.py         # Quaternion / hypercomplex analytic / polyphase wavelet frame (with exact inverse)
│   │   └── learned_dict.py       # K-SVD / Online Dictionary Learning / Learned filterbanks on cliveome
│   ├── sparsity/
│   │   ├── projections.py        # Hard thresholding, Exact Cartis-Thompson tree proj (optimized/vectorized),
│   │   │                         # Fast approx tree proj, block/group proj, sparsity-in-levels weights
│   │   └── denoisers.py          # Exact O(n) 1D TV denoiser (Condat), wavelet shrinkage, tree denoiser (for D-AMP/PnP)
│   ├── solvers/                  # Full Reconstruction Suite (matrix-free!)
│   │   ├── greedy.py             # OMP, Tree-OMP, IHT, Model-IHT, HTP, Model-HTP, CoSaMP, Model-CoSaMP (CG/LSQR on support)
│   │   ├── convex.py             # BPDN (L1), Multilevel Weighted L1, Iteratively Reweighted L1, Analysis L1 / TV (ADMM & Chambolle-Pock PDHG)
│   │   └── amp.py                # D-AMP (Onsager via Monte-Carlo divergence) & PnP-ADMM / VAMP
│   └── experiments/              # Reproducible benchmark harnesses & report/figure generators
└── tests/                        # Unit + mathematical property tests (adjointness, Parseval, exact recovery on toy signals)
```

> [!NOTE]
> **Hardware Constraint Awareness:** This VM has 2 CPU cores and 7.8 GB RAM (no GPU). All linear operators will be **matrix-free** ($O(n)$ or $O(n \log n)$), least-squares inside CoSaMP/HTP/OMP will use **support-restricted CG/LSQR** rather than dense $m \times n$ materialization, and neural/joint-optimization models will use lightweight 1D convolutional / compact-window architectures on CPU PyTorch so experiments run reliably and reproducibly.

---

## 4. Phased Execution Roadmap

1. **Phase 1 — Data, Windowing & Mathematical Core:**
   - Install needed dependencies (`scipy`, `scikit-learn`, CPU `torch`, plus Lean 4 via `elan` if permitted/feasible).
   - Build streaming `pod5` loader with deterministic train/val/test read splits on [cliveome.pod5](../../data/raw/cliveome.pod5) and full-read overlap-add/block windowing + stitching.
   - Build `LinearOperator`, automated adjoint/Parseval property tests, coherence & empirical RIP diagnostics, and unified relative $\ell_2$ metrics (raw + centered).
2. **Phase 2 — Direction 2 Survey (Transforms, Frames, Dictionaries & Sparsity Models):**
   - Implement orthogonal wavelets, DCT/WHT/FFT, corpus-optimal Wavelet Packets, biorthogonal wavelets, undecimated SWT, Dual-Tree CWT, Gabor frames, finite-difference/TV operators, a mathematically verified quaternion polyphase/analytic wavelet frame, and learned dictionaries (K-SVD / online DL).
   - Run an **oracle compressibility + coherence benchmark** across real `cliveome` reads to map out the Pareto frontier of `(compressibility vs. coherence with analog encoders)`.
3. **Phase 3 — Direction 1A (Analog-Feasible Encoders) & Full Solver Suite:**
   - Implement all analog-feasible linear encoders (fixing all legacy math bugs: true Random Demodulator, importance-weighted multilevel Hadamard, real-DOF Fourier/DCT, uniform/jittered subsampling, integrate-and-dump, short analog FIR + decimation).
   - Implement and unit-test all reconstruction algorithms: **OMP, Tree-OMP, IHT, Model-IHT, HTP, Model-HTP, CoSaMP, Model-CoSaMP, BPDN ($\ell_1$), Multilevel Weighted $\ell_1$, Iteratively Reweighted $\ell_1$, Analysis $\ell_1$/TV (ADMM & Chambolle-Pock), D-AMP, and PnP-ADMM**.
   - Run synthetic exact-recovery sanity checks, then full **Encoder × Transform × Solver** sweeps on real windowed `cliveome` reads across $\rho \in \{0.15, 0.25, 1/3, 0.50\}$.
4. **Phase 4 — Direction 1B & 1C (Jointly Trained Sensing Matrices & Neural Autoencoders):**
   - Jointly optimize $(\Phi, D)$ on `cliveome` training reads (both unconstrained and projected onto analog-feasible Toeplitz/binary/Rademacher sets) and benchmark against Phase 3 winners.
   - Train and evaluate lightweight neural models: (a) analog-feasible linear front-end + learned decoder (unrolled LISTA / 1D-CNN), and (b) full 1D-Conv / Wavelet Autoencoder — measuring how much headroom nonlinear encoding/decoding adds over linear CS.
5. **Phase 5 — Lean 4 Formalization (`formal/`) & Final Synthesis Report:**
   - Formalize and machine-check (`lake build`) the core mathematical theorems (adjoint/frame identities, coherence/NSP uniqueness, decimation nullspace lemma, and properties of our top transform/encoder pair).
   - Produce a consolidated final technical report with reproducible benchmark tables, full-read reconstruction curves, and concrete recommendations for the future compressed-domain Dorado experiment.

---

### Confirm Before Proceeding
Does this solidified problem definition, mathematical scope, and phased revamp plan match what you have in mind? Let me know if you want to adjust any priorities (for example, keeping legacy files in an archive branch vs. replacing `src/ncs/` cleanly on a new branch, or specific Lean 4 theorems you care most about), and I will start executing!
