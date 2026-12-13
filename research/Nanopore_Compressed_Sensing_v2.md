# Nanopore Compressive Sensing (v2)

**Author:** Jaroslav Zukov  
**Working Group:** Andreas Hauser, Johannes Maly, Jaroslav Zukov  
**Date:** December 2026  
**Status:** Ground-up mathematical revamp, Lean 4 machine-checked proofs, Dorado `fast`/`hac` & Cliveome genomic validation, and compressed-domain Dorado stem fine-tuning proof-of-concept completed (`revamp/v2`).

---

## Abstract

Long-read Oxford Nanopore Technologies (ONT) sequencing produces ultra-long ionic-current waveforms ("squiggles") whose multi-terabyte raw acquisition volume bottlenecks storage, telemetry, and downstream basecalling. Following our initial v1 proposal (December 2025) — which formulated synthetic tree-sparse wavelet recovery with Haar/CoSaMP — this v2 study rebuilds the mathematical, algorithmic, and empirical foundations from the ground up on **4,000 real human ONT reads** (`cliveome.pod5`, `sqk-ulk114`, `FLO-PRO114M`, 4,000 Hz) validated directly through **Dorado basecalling** and **Clive Brown's personal 2.95 Gb Flye v2.9 genome assembly**.

Empirical analysis establishes three structural shifts:
1. **Signal Physics & Winning Regularizer:** Over 94% of raw squiggle energy is DC offset ($92.3 \pm 3.8\,\text{pA}$ mean vs. $23.4 \pm 3.5\,\text{pA}$ AC std), while 93.6% of AC energy concentrates below $0.2\,f_{\text{Nyq}}$ across piecewise-constant $k$-mer plateaus ($\approx 10\,\text{samples/base}$). Consequently, **1-D Analysis Total Variation (`TV-FISTA` / `Hybrid TV1+TV2`)** paired with hardware-feasible **analog anti-aliasing FIR + uniform $q$-decimation (`fir_lowpass`)** and zero-overhead **50%-overlap COLA Hann streaming** achieves **0.0943 centered relative $\ell_2$ (20.83 dB)** at $\rho = 0.50$ and **0.1384 (17.44 dB)** at $\rho = 1/3$ on held-out test windows — tying or beating an unconstrained deep `Conv1D_Autoencoder`, outperforming dense Gaussian CS by **+3.3 to +7.4 dB**, and avoiding the **3.53 dB irreversible aliasing penalty** of bare decimation.
2. **Formal Verification:** Thirty-eight theorems across five **Lean 4.16.0 + Mathlib** modules establish machine-checked proofs (zero `sorry`s) of the Uniform Decimation Blind-Spot Theorem, Hamilton Quaternion $SO(4)$ Cayley–Klein orthogonality, 4-Phase Quaternion Parseval frame tightness, COLA Hann partition of unity, Coherence $\implies$ RIP $\implies$ Strict NSP $\implies \ell_1$ recovery, 1-D TV global strong-convexity KKT optimality, Analysis-TV recovery via Strict TV-NSP, and Hybrid $D_2$ affine-ramp invariance.
3. **Signal Fidelity vs. Biological Basecalling & Compressed-Domain Adaptation:** Passing reconstructed streams into a *frozen* Dorado basecaller reveals a noise-texture domain shift where overly clean TV plateaus trigger spurious insertions and classical baselines drop to **0% genomic mapping** at $3\times$ compression. Restoring out-of-band pore noise strictly inside the encoder's high-pass nullspace (`NS-Dither`) boosts `hac@v4.1.0` Cliveome genomic identity to **92.54% (93.93% gap-compressed)** at $2\times$ and **81.62% (100% mapped)** at $3\times$. Finally, **85-second CPU Teacher–Student distillation** of Dorado's convolutional stem and first two LSTM layers removes iterative CS reconstruction entirely at inference and raises `fast@v4.1.0` Cliveome identity to **89.21%** ($2\times$ FIR), **83.32%** ($3\times$ FIR), and **82.69%** ($3\times$ passive Bessel LPF, **100% mapped**), charting a concrete GPU CRF scaling path toward the commercial $\le 0.1\%$ (Q30+) bar.

---

## 1. Signal Physics, Legacy Bugs & Problem Formulation

Streaming inspection of `data/raw/cliveome.pod5` (4,000 reads; lengths 11,031 to 7,803,933 samples, median 275,085; calibrated in picoamps via `signal_pa = (adc + offset) * scale`) reveals why standard naive compressive sensing metrics and architectures misled early prototypes:

- **Centered vs. Raw Relative $\ell_2$ Metrics:** Because $\mu \approx 92.3\,\text{pA}$ and $\sigma_{\text{AC}} \approx 23.4\,\text{pA}$, a trivial constant-mean prediction achieves $\approx 0.24$ raw relative $\ell_2$ error. We evaluate every method using both raw and **centered (AC) relative $\ell_2$** alongside centered SNR (dB) and Pearson $r$:
  $$\mathrm{rel\_\ell_2^{\text{centered}}}(x, \hat{x}) = \frac{\|x - \hat{x}\|_2}{\|x - \bar{x}\|_2}, \qquad \mathrm{rel\_\ell_2^{\text{raw}}}(x, \hat{x}) = \frac{\|x - \hat{x}\|_2}{\|x\|_2}.$$
- **Arbitrary-Length Leak-Free Splits:** Reads are partitioned at the read ID level (`70% train / 15% val / 15% test`), and full un-truncated test reads are processed via [`reconstruct_stream_ola`](../src/ncs/data/windowing.py) (exact 50%-overlap COLA $\sin^2$ Hann stitching across one single continuous hardware measurement stream — zero sample-rate overhead).
- **Four Legacy v1 Mathematical Bugs Eliminated:** (i) v1's Random Demodulator applied pointwise chipping without accumulation (mathematically identical to bare subsampling); v2 implements Tropp et al.'s true boxcar and leaky-RC integrators. (ii) v1's multilevel Hadamard scaling used uniform $\sqrt{n/m}$ instead of per-band $\sqrt{N_k / m_k}$, breaking $\mathbb{E}[\Phi^\top \Phi] = I_n$. (iii) v1's Fourier encoder counted complex `rfft` bins as $m$, granting $\approx 2\times$ real measurements. (iv) v1 materialized dense $m \times n$ matrices inside CoSaMP; v2 is strictly matrix-free with machine-precision adjoint tests.

---

## 2. Mathematical Methods & Machine-Checked Lean 4 Proofs

### 2.1 Direction 1 — Encoders $\Phi$ (Analog Hardware, Joint Optimization & Neural Models)
- **Analog-Feasible Front-Ends (`src/ncs/encoders/analog.py`):** Uniform $q$-decimation (`decim`), jittered subsampling (`jitter_strat`), switched-capacitor boxcar integrate-and-dump (`integrate_dump`), short analog FIR anti-aliasing (`fir_lowpass`) and Romberg $\pm 1$ FIR (`fir_rand_rad`) + decimation, **passive causal 4th-order analog Bessel LPF (`bessel_lpf_o4`) + decimation** matching ONT's ASIC anti-aliasing stage, true Tropp Random Demodulator (`rand_demod_box`, `rand_demod_rc`), and uniform/importance-weighted $O(n\log n)$ sequency Hadamard (`hadamard_ml`).
- **Jointly Trained & Neural Baselines (`joint_opt.py`, `neural.py`):** Learned analog FIR taps (`learned_fir_t15`), jointly optimized continuous and STE $\pm 1$ binary block sensing matrices + unrolled ISTA dictionaries (`joint_linear_phi`, `joint_binary_phi`), fast **1-D Residual CNN** decoders operating directly on analog measurement streams (`ResCNN`), and unconstrained **1-D Convolutional Autoencoders** (`Conv1D_Autoencoder`) as neural upper bounds.

### 2.2 Direction 2 — Transforms, Redundant Frames, Quaternions & Solvers
- **31 Transforms Across 11 Families (`src/ncs/transforms/`):** Orthogonal DWTs (`haar`, `db2`, `db4`, `db8`, `sym4`, `sym8`, `coif1..9`), DCT/DST/Real-DOF FFT/Sequency FWHT, corpus-optimal non-oracle Wavelet Packets, biorthogonal DWTs (`bior2.2`, `bior4.4` with exact dual adjoints), Parseval tight frames (`swt`, Dual-Tree `sym4`, 50%-overlap sine-windowed `lapped_dct_B64`, `union_dct_haar`), empirical Karhunen–Loève bases (`kl_B64`, `lapped_kl_B64`), finite-difference analysis operators (`tv_d1`, `tv_d2`, Hybrid `D_1 + 0.25 D_2`), and two **Quaternion transforms** (`src/ncs/transforms/quaternion.py`):
  1. **`QuaternionMROT` (`qmrot_learned_L6`):** Groups 4 samples into $q_t \in \mathbb{H} \cong \mathbb{R}^4$ and applies multiscale 2-sample lapped butterflies parameterized by Cayley–Klein rotations $q \mapsto u \otimes q \otimes v^*$ ($u, v \in \mathbb{S}^3$), which cover $SO(4)$ and preserve exact orthogonality ($Q^\top Q = I_n$) while optimizing $\ell_1 + \ell_{2,1}$ sparsity on training squiggles.
  2. **4-Phase Quaternion Wavelet Tight Frame (`qframe_coif3`):** Packs all 4 cyclic phase shifts $\{0,1,2,3\}$ of `coif3` DWT scaled by $1/2$ into quaternion 4-tuples, yielding an exact $4\times$ shift-invariant Parseval tight frame ($\|\Psi z\|_2 = \|z\|_2$).
- **Sparsity & 19 Reconstruction Solvers (`src/ncs/sparsity/`, `src/ncs/solvers/`):** Exact vectorized $O(nk)$ Cartis–Thompson tree projection (`tree_k`), Adcock sparsity-in-levels (`levels_k`), group sparsity, and Condat's exact $O(n)$ 1-D TV proximal solver (`tv_fista`), alongside `OMP`/`Tree-OMP` (incremental QR), Normalized `IHT`/`HTP`, matrix-free `CoSaMP`, `FISTA-L1`, multilevel `Weighted-L1`, `IRLS`, Chambolle–Pock PDHG (`CP-BPDN-TV1`, `CP-Analysis-TV2`, Hybrid TV), `D-AMP`, `PnP-ADMM`, and linear Tikhonov `Linear(D2)` / `CubicSpline` baselines.

### 2.3 Machine-Checked Lean 4 Formalization (`formal/NcsFormal/`)

All foundational guarantees and empirically winning structures were formally verified in **Lean 4.16.0 + Mathlib** with **zero `sorry`s** (`cd formal && lake build`):

| Module | Theorem Count | Formalized Guarantees |
| :--- | :---: | :--- |
| [`Operators.lean`](../formal/NcsFormal/Operators.lean) | 7 | Adjoint identity, Parseval tight-frame energy & reconstruction ($\Psi^\top \Psi = c I_n$), unbiased multilevel isometry ($\mathbb{E}[\Phi^\top \Phi] = I_n$), exact COLA Hann partition of unity ($\sin^2\theta + \sin^2(\theta + \pi/2) = 1$). |
| [`Coherence.lean`](../formal/NcsFormal/Coherence.lean) | 7 | End-to-end chain: $\mu < \frac{1}{2k-1} \implies$ lower RIP $(1-(k-1)\mu)\|x\|_2^2 \le \|Ax\|_2^2 \implies$ $\ell_0$ uniqueness, Strict NSP, and exact $\ell_1$ Basis Pursuit recovery. |
| [`DecimationNullspace.lean`](../formal/NcsFormal/DecimationNullspace.lean) | 4 | **Uniform Decimation Blind-Spot Theorem:** for any $q \ge 3$, an explicit unit-norm fine-scale Haar atom lies in $\ker(\Phi_{\text{decim}})$ (non-identifiable); integrate-and-dump preserves full DC plateau energy. |
| [`QuaternionTransform.lean`](../formal/NcsFormal/QuaternionTransform.lean) | 11 | Euler 4-square norm product, Cayley–Klein $SO(4)$ isometry/left-inverse/adjoint, 8-D Q-MROT butterfly orthogonality & perfect reconstruction, analytic plateau concentration into scalar channel $q_0$. |
| [`WinningTransform.lean`](../formal/NcsFormal/WinningTransform.lean) | 9 | Discrete divergence adjoint ($D_1^\top$), DC invariance of $\|D_1 x\|_1$, global strong-convexity KKT optimality & exact mean conservation of 1-D TV proximal denoising, Analysis-TV recovery via Strict TV-NSP, analog FIR DC sensitivity, 4-phase Quaternion Wavelet Parseval tight frame, and $D_2$ affine-ramp nullspace. |

---

## 3. Signal-Domain Results (Transforms, Solvers & Multi-Rate Reconstruction)

### 3.1 Transform & Coherence Survey ($n=1024$)

![Transform Compressibility and Coherence Pareto Frontier](../figures/fig1_transform_pareto.png)

- **Why v1's `coif9` Failed:** `coif9` (tap length 54) caps PyWavelets decomposition depth at 4 levels (`root_count = 64` for $n=1024$), blowing up to `1.529` centered relative $\ell_2$ at $k=5\%$. Short wavelets (`dwt_haar` `0.1321`, `bior2.2` `0.1353`, `bior4.4` `0.1371`, `dwt_coif3` `0.1430` at $k=20\%$) outperform `coif9` (`0.1513`) at every budget.
- **`levels_k > tree_k` on Real Noisy Squiggles:** On smooth wavelets (`dwt_coif3`), Adcock's `levels_k` (`0.1453` at $20\%$) consistently beats `tree_k` (`0.1524`) because coarse/mid bands carry plateau signal energy without strict fine-scale tree persistence into pore noise.
- **Quaternions & Tight Frames:** Learning Q-MROT rotations on $\mathbb{S}^3$ (`qmrot_learned_L6`) **cuts analytic error in half** (`0.3441 -> 0.1765` at $20\%$), outperforming DCT (`0.1787`) and real FFT (`0.1810`). Under `decim_q3`, **16.8% of Haar columns vanish** ($\mu = 1.0$) and DCT aliases ($\mu = 0.994$); among synthesis dictionaries on analog encoders, shift-invariant tight frames lead (`qframe_coif3` #1 on `integrate_dump` at `0.1756`; `lapped_dct_B64` `0.1652` on `fir_lowpass`).

### 3.2 Solver Showdown & Five-Rate Held-Out Test Benchmark

![Stage 5A Solver Showdown](../figures/fig2_solver_showdown.png)

Across 19 solvers at $\rho = 1/3$ (Stage 5A), convex **Analysis Total Variation (`TV-FISTA`: `0.1300` / 17.79 dB on `fir_lowpass`, `0.1798` / 14.98 dB on `gaussian`)** and multilevel `Weighted-L1` (`0.1883` FIR / `0.2898` Gaussian, gaining +3.07 dB over unweighted `FISTA-L1`) beat all greedy methods (`OMP`/`HTP`/`CoSaMP`: `0.226–0.232` FIR, `0.370–0.623` Gaussian) and `D-AMP` (`0.2165` FIR, `0.4616` Gaussian — 4–8 dB behind `TV-FISTA`).

![Master Rate-Distortion Curve on Held-Out Test Reads](../figures/fig3_master_rate_distortion.png)

On **20 strictly held-out test reads** across 5 sampling rates (centered relative $\ell_2$, lower = better):

| Pipeline | Analog? | $\rho = 0.50$ | $\rho = 1/3$ | $\rho = 0.25$ | $\rho = 0.20$ | $\rho = 0.15$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fir_lowpass + TV-FISTA`** | **Yes** | **0.0943** *(20.83 dB)* | **0.1384** *(17.44 dB)* | 0.1812 *(15.12 dB)* | 0.2256 *(13.19 dB)* | 0.2905 *(10.95 dB)* |
| **`fir_lowpass + Hybrid(TV1+TV2)`** | **Yes** | 0.0985 *(20.37 dB)* | 0.1445 *(17.02 dB)* | 0.1809 *(15.07 dB)* | **0.2147** *(13.59 dB)* | **0.2702** *(11.56 dB)* |
| **`fir_lowpass + ResCNN`** | **Yes** | 0.1021 *(20.02 dB)* | 0.1407 *(17.23 dB)* | **0.1751** *(15.35 dB)* | **0.2067** *(13.92 dB)* | **0.2564** *(12.01 dB)* |
| **`bessel_lpf + TV-FISTA`** | **Yes** | 0.1014 *(20.15 dB)* | 0.1499 *(16.74 dB)* | 0.1935 *(14.55 dB)* | 0.2349 *(12.84 dB)* | 0.3044 *(10.52 dB)* |
| `fir_lowpass + Linear(D2)` *(baseline)* | **Yes** | 0.1233 *(18.35 dB)* | 0.1701 *(15.57 dB)* | 0.2078 *(13.82 dB)* | 0.2417 *(12.52 dB)* | 0.2899 *(10.92 dB)* |
| `decim + ResCNN` *(aliasing ablation)* | **Yes** | 0.1495 *(16.67 dB)* | 0.2109 *(13.70 dB)* | 0.2594 *(11.91 dB)* | 0.3039 *(10.52 dB)* | 0.3729 *(8.74 dB)* |
| `Conv1D_Autoencoder` *(non-analog)* | No | 0.1092 *(19.41 dB)* | **0.1384** *(17.39 dB)* | **0.1692** *(15.66 dB)* | **0.1978** *(14.31 dB)* | **0.2372** *(12.68 dB)* |
| `gaussian + TV-FISTA` *(non-analog)* | No | 0.1292 *(18.10 dB)* | 0.2064 *(14.10 dB)* | 0.2790 *(11.48 dB)* | 0.3555 *(9.32 dB)* | 0.4576 *(7.12 dB)* |
| `gaussian + WeightedL1(coif3)` *(v1)* | No | 0.2216 *(13.33 dB)* | 0.3207 *(10.08 dB)* | 0.3989 *(8.18 dB)* | 0.4548 *(7.05 dB)* | 0.5469 *(5.46 dB)* |

Zero-training `fir_lowpass + TV-FISTA` beats the unconstrained `Conv1D_Autoencoder` by **+1.42 dB** at $\rho=0.50$, ties it at $\rho=1/3$, and preserves sharp $k$-mer transitions instead of smearing them like linear interpolation. At $\rho \le 0.20$ (below the $\sim 0.20$ dwell Nyquist), `Hybrid(TV1+TV2)` and `ResCNN` overcome $D_1$ staircasing.

![Waveform Zoom Comparing Reconstructions on Real k-mer Plateaus](../figures/fig4_squiggle_waveform_zoom.png)

![Full-Read Validation and COLA Seam Error Reduction](../figures/fig5_full_read_cola_validation.png)

On **6 full arbitrary-length test reads** (15,725–43,981 samples, $\rho=1/3$), zero-overhead `COLA_stream` hits exact rate `0.33335`, cuts boundary seam RMSE (`3.94 -> 3.62 pA`), and achieves **0.1325** centered (**3.08% raw**, **17.58 dB**, $r=0.9912$) for `fir_lowpass + TV-FISTA [COLA]`, while `fir_lowpass + ResCNN [COLA]` runs at **101.75 kS/s** on 2 CPU cores (**>25× real-time** 4 kHz ONT acquisition) at **0.1409** centered (`17.04 dB`).

---

## 4. Basecalling Verification, Nullspace Dither & Fine-Tuning PoC

### 4.1 Dorado Evaluation on Clive Brown's Cliveome Assembly
To test real biological fidelity rather than signal MSE alone, we built a bit-exact `int16` `.pod5` writer and evaluated full-read reconstructions using ONT **Dorado `v0.9.6`** (`dna_r10.4.1_e8.2_400bps_{fast,hac}@v4.1.0`, the last Dorado release supporting 4 kHz chemistry) aligned (`minimap2 --eqx`) directly against Clive Brown's **2.95 Gb Flye v2.9 de novo Cliveome assembly** (`flye.v29.cliveome.q20.ont.35x.fasta`). Raw `hac@v4.1.0` maps at **97.67% identity** (**100% mapped**, **91.49% homopolymer exact**); raw `fast@v4.1.0` maps at **94.58%** (**100% mapped**, **77.58% HP exact**).

![Dorado Basecalling & Cliveome Genomic Validation](../figures/fig6_dorado_basecalling_validation.png)

### 4.2 Why Signal $\ell_2$ Misleads Frozen Dorado & The `NS-Dither` Discovery
Frozen Dorado relies on native high-frequency pore noise ($\sigma_{\text{pore}} \approx 1.5\text{--}2.5\,\text{pA}$) for event timing; smooth MSE/TV reconstructions trigger spurious insertions (`lenR = 1.05–1.25`). Restoring Gaussian pore noise strictly inside the encoder's high-pass nullspace ($\eta_\perp \in \ker(\Phi)$, $\sigma_{\text{HF}} \approx 1.45\,\text{pA}$, [`apply_nullspace_hp_dither`](../src/ncs/experiments/validate_basecalling.py)) trades $-1.5\,\text{dB}$ signal SNR for **+4.2 to +5.6 pp DNA identity** and eliminates the mapping collapse seen in classical baselines:

- **$\rho = 0.50$ ($2\times$, `hac@v4.1.0`, 4 reads):** `fir_lowpass + TV-FISTA + NS-Dither` reaches **92.54% true Cliveome identity (93.93% gc, 79.21% genomic HP, 100% mapped)** vs. **80.78%** for `Linear(D2)` (**+11.76 pp**).
- **$\rho = 1/3$ ($3\times$, `hac@v4.1.0` / `fast@v4.1.0`):** `decim + CubicSpline` and `Linear(D2)` collapse (**0% / 0% mapped** on `hac`; **0% / 12.5%** on `fast`), while **`fir_lowpass + TV-FISTA + NS-Dither`** preserves **100% mappability** at **81.62% (`hac`, 85.35% gc)** and **80.98% (`fast`, 83.87% gc)** — and stays **87.5% mapped** even at **$4\times$ compression ($\rho=0.25$)** where `ResCNN` and `Linear(D2)` drop to **0%**.

### 4.3 Compressed-Domain Dorado Stem+RNN2 Distillation (CPU PoC)
Instead of running slow iterative CS solvers and synthesizing artificial pore noise for a frozen basecaller, [`dorado_model.py`](../src/ncs/basecalling/dorado_model.py) + [`finetune.py`](../src/ncs/basecalling/finetune.py) load Dorado into PyTorch, distill `convs[0..2] + rnns[0..1]` (`179,664 / 427,728` params) on `200` chunks in **84–90 s on CPU** directly from trivially upsampled analog streams (**zero CS solver at inference**), and export bit-verified C++ Dorado `.tensor` weights:

![Dorado Stem-Distillation PoC vs Frozen and Iterative CS](../figures/fig7_dorado_finetune_poc.png)

| Rate ($q$) | Analog Front-End | Regime (`fast@v4.1.0`, 8 test reads) | Cliveome Map% | True Cliveome ID% (GC%) | Genomic HP Exact% |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1.00 | `raw_unmodified` | Raw Full-Rate Baseline | 100% | **94.58%** (95.37%) | 77.58% |
| 0.50 ($2\times$) | `fir_cubic` | Frozen Dorado / Fine-Tuned `stem_rnn2` | 100% / **100%** | 73.10% $\to$ **89.21%** (90.88%) | 52.19% $\to$ **66.20%** |
| 0.33 ($3\times$) | `fir_cubic` | Frozen Dorado / Fine-Tuned `stem_rnn2` | 0% / **100%** | UNMAPPED $\to$ **83.32%** (86.28%) | — $\to$ **54.93%** |
| 0.33 ($3\times$) | `bessel_linear` *(passive ASIC)* | Frozen Dorado / Fine-Tuned `stem_rnn2` | 0% / **100%** | UNMAPPED $\to$ **82.69%** (85.71%) | — $\to$ **52.21%** |

Across every rate and front-end (including passive causal Bessel LPF), 85 s CPU distillation gains **+16 to +23 pp** over frozen Dorado and beats iterative `TV-FISTA + NS-Dither` (`87.97%` at $2\times$, `80.98%` FIR / `79.20%` Bessel at $3\times$) with **zero iterative CS reconstruction overhead**.

---

## 5. Discussion, Business Viability & Next Steps

From a commercial sequencing perspective, moving from our current **83.3% Cliveome identity at $3\times$ (`~16.7%` error, CPU `fast@v4.1.0` PoC)** and **92.5% at $2\times$ (`~7.5%` error, frozen `hac`)** down toward **$\le 0.1\%$ (Q30+)** defines the concrete Phase 2 engineering agenda (detailed in [`docs/reports/04_dorado_finetuning_strategy_and_poc.md`](../docs/reports/04_dorado_finetuning_strategy_and_poc.md)):
1. **GPU End-to-End CRF Fine-Tuning (`hac` / `sup`):** Train full `6.2M+`-parameter `hac`/`sup` backbones with exact log-space [`crf_sequence_nll_loss`](../src/ncs/basecalling/finetune.py) and progressive unfreezing on `100k–500k` reference-anchored chunks (`A100/H100`).
2. **Native Stride-Reduced Convolutional Stem:** Replace upsampling with direct stride adjustment in `conv2` (`stride 6 -> 2` for $3\times$) so inference cost drops alongside sampling rate.
3. **Supervised Quaternion Base-Space Projection & Quantization:** Combine ADC bit-depth compression (Laska–Baraniuk) with consensus/duplex basecalling to measure Q30+ consensus yield at $2\times\text{--}3\times$ lower hardware bandwidth.

---

## References

1. F. Bach et al., *Structured sparsity through convex optimization*, arXiv:1109.2397 (2012).
2. R. G. Baraniuk et al., *Model-Based Compressive Sensing*, IEEE Trans. Inf. Theory **56**(4), 1982–2001 (2010).
3. C. Cartis and A. Thompson, *An Exact Tree Projection Algorithm for Wavelets*, IEEE Signal Process. Lett. **20**(11), 1026–1029 (2013).
4. A. Chambolle and T. Pock, *A First-Order Primal-Dual Algorithm for Convex Problems*, J. Math. Imaging Vis. **40**, 120–145 (2011).
5. L. Condat, *A Direct Algorithm for 1-D Total Variation Denoising*, IEEE Signal Process. Lett. **20**(11), 1054–1057 (2013).
6. B. Adcock et al., *Breaking the Coherence Barrier: A New Theory for Compressed Sensing*, Forum Math. Sigma **5**, e4 (2017).
7. J. N. Tropp et al., *Beyond Nyquist: Efficient Sampling of Sparse Bandlimited Signals*, IEEE Trans. Inf. Theory **56**(1), 520–544 (2010).
8. J. Romberg, *Compressive Sensing by Random Convolution*, SIAM J. Imaging Sci. **2**(4), 1098–1128 (2009).
9. C. La and M. N. Do, *Tree-Based Orthogonal Matching Pursuit Algorithm for Signal Reconstruction*, ICIP (2006).
10. J. N. Laska and R. G. Baraniuk, *Regime Change: Bit-Depth versus Measurement-Rate in Compressive Sensing*, IEEE TSP **60**(7) (2012).
11. C. A. Metzler, A. Maleki, and R. G. Baraniuk, *From Denoising to Compressed Sensing*, IEEE Trans. Inf. Theory **62**(9) (2016).
12. M. Kolmogorov et al., *Assembly of long, error-prone reads using repeat graphs* (Flye v2.9 / Cliveome 35× Q20), Nature Biotechnology **37** (2019), Zenodo record 5228989.
13. Oxford Nanopore Technologies, *Dorado & Bonito CRF Basecaller (`dna_r10.4.1_e8.2_400bps`)*, GitHub `nanoporetech/dorado` (v0.9.6).
