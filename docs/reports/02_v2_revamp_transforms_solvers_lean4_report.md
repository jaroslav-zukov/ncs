# Nanopore Compressive Sensing (NCS v2) — Ground-Up Revamp Report

> [!IMPORTANT]
> **Headline Result:** At $3\times$ compression ($\rho = 1/3$), a **zero-training, hardware-feasible analog front-end** — short causal anti-aliasing FIR + uniform $q=3$ decimation paired with exact-proximal **1-D Analysis Total Variation (`TV-FISTA`)** — achieves **0.1384 centered relative $\ell_2$ error** (**3.05% raw**, **17.44 dB SNR**, $r = 0.9897$) on held-out `cliveome.pod5` test reads, **tying an unconstrained deep 1-D Convolutional Autoencoder** (`0.1384`, 17.39 dB), beating dense Gaussian CS + `TV-FISTA` by **+3.34 dB**, beating v1-style Gaussian + Weighted-$\ell_1$ (`coif3`) by **+7.36 dB**, and outperforming classical linear Tikhonov interpolation (`Linear(D2)`) by **+1.87 dB**. At $2\times$ compression ($\rho = 0.50$), `fir_lowpass + TV-FISTA` reaches **0.0943 centered relative $\ell_2$** (**2.07% raw**, **20.83 dB**), beating the deep autoencoder by **+1.42 dB**. Replacing the iterative TV solver with our trained **`ResCNN`** decoder on the exact same analog front-end delivers **101.75 kSamples/s** on 2 CPU cores (**>25× real-time** 4 kHz ONT acquisition) at **0.1409** centered relative $\ell_2$ across full arbitrary-length reads with zero-overhead 50%-overlap COLA Hann streaming. Every core mathematical property — including the Uniform Decimation Blind-Spot Theorem, Quaternion Cayley-Klein $SO(4)$ orthogonality, 1-D TV global KKT optimality, Analysis-TV exact recovery via Strict TV-NSP, and the 4-phase Quaternion Wavelet Parseval tight frame — is **machine-checked in Lean 4.16.0 with zero `sorry`s**.

---

## 1. Executive Recommendations & Current State

### Recommended Sampling & Reconstruction Architectures

| Deployment Regime | Recommended Encoder $\Phi$ (Hardware) | Recommended Decoder / Prior | Held-Out Performance | Why Choose It |
| :--- | :--- | :--- | :--- | :--- |
| **Best Zero-Training Analog CS** ($\rho \in [0.25, 0.50]$) | Short Analog Anti-Aliasing FIR + $q$-Decimation (`fir_lowpass`) | Exact-Prox **TV-FISTA** (`tv_d1`) + 50% COLA Streaming | $\rho=1/2$: **0.0943** (20.83 dB)<br>$\rho=1/3$: **0.1384** (17.44 dB)<br>Full read ($\rho=1/3$): **0.1325** (17.58 dB) | Zero training data required; ties or beats deep autoencoders at $\rho \ge 1/3$; sharp $k$-mer plateaus preserved; proved exact via Lean 4 TV-NSP & KKT optimality. |
| **Real-Time / Edge ONT Decoding** ($\rho \in [0.15, 0.50]$) | Same Analog FIR + $q$-Decimation (`fir_lowpass`) | **1-D Residual CNN** (`ResCNN`) + 50% COLA Streaming | $\rho=1/3$: **0.1407** (17.23 dB)<br>Full read ($\rho=1/3$): **0.1409** (17.04 dB), **101.75 kS/s** | Same analog front-end; **>25× real-time** (4 kHz) on CPU; lowest block-seam RMSE (`3.42 pA`); strongest analog-feasible method at aggressive rates ($\rho \le 0.25$). |
| **Passive ONT-ASIC Analog Front-End** | 4th-Order Causal Analog **Bessel LPF** + $q$-Decimation (`bessel_lpf_o4`) | **TV-FISTA** (zero-training) or **ResCNN** (fast) | $\rho=1/3$: **0.1499** TV / **0.1456** ResCNN<br>Full read TV: **0.1443** (16.83 dB) | Matches ONT's existing linear-phase analog anti-aliasing circuitry before the ADC; minimal silicon modification. |
| **Aggressive Compression** ($\rho \in [0.15, 0.20]$, $5\times\text{--}6.7\times$) | `fir_lowpass` (analog) or `Conv1D_Enc` (learned) | **Hybrid TV1+TV2** (zero-training) or **ResCNN / Conv1D AE** | $\rho=0.20$: **0.2147** HybridTV / **0.2067** ResCNN / **0.1978** AE<br>$\rho=0.15$: **0.2702** HybridTV / **0.2564** ResCNN / **0.2372** AE | Below the $k$-mer dwell Nyquist ($\approx 0.20$), pure TV1 staircasing saturates; adding $D_2$ curvature (`Hybrid TV1+TV2`) recovers +0.61 dB at $\rho=0.15$ without training. |
| **Switched-Capacitor Low-Power Front-End** | Boxcar **Integrate-and-Dump** (`integrate_dump`) | **Hybrid TV1+TV2** (`11.25 kS/s`) or **4-Phase QFrame** (`qframe_coif3`) | Full read ($\rho=1/3$): **0.1507** HybridTV (16.45 dB) | Simplest passive analog integrator (single reset switch + capacitor); eliminates bare-decimation blind spots. |

### Current Repository & Verification State

- **Git Branch:** [`revamp/v2`](file:///home/antigravity/jaroslav-zukov/ncs) (created cleanly off `master`; `master` remains untouched as the v1 archive; local changes ready for review and not pushed remotely).
- **Dataset:** Real Oxford Nanopore dataset [`cliveome.pod5`](../../data/raw/cliveome.pod5) (1.9 GB, 4,000 reads) fetched locally with deterministic read-level 70/15/15 `train/val/test` split cached at [`cliveome_index.parquet`](../../data/processed/cliveome_index.parquet).
- **Test Suite:** `uv run pytest` — **26/26 passed** (11.27 s) across core algebra, streaming/windowing, all transforms/frames/quaternions, all encoders/solvers, and joint/neural trainers.
- **Static Lint:** `uv run ruff check src/ncs tests` — **All checks passed (0 errors)**.
- **Lean 4 Proofs:** `cd formal && lake build` — **Build completed successfully**, **38 proved lemmas/theorems across 5 modules**, **0 `sorry`s**, **0 warnings**.

---

## 2. Dataset Physics (`cliveome.pod5`), Legacy v1 Fixes & Evaluation Protocol

Streaming analysis of [`cliveome.pod5`](../../data/raw/cliveome.pod5) (`sqk-ulk114` / `FLO-PRO114M`, $f_s = 4{,}000\,\text{Hz}$) reveals four physical properties that govern compressed sensing design:

1. **Dominant DC Offset (>94% of Raw Energy):** Calibrated ionic currents average $92.3 \pm 3.8\,\text{pA}$ with AC standard deviation $23.4 \pm 3.5\,\text{pA}$. Consequently, a trivial constant-mean prediction achieves $\approx 0.24$ *raw* relative $\ell_2$ error! All NCS v2 experiments therefore report **centered (AC) relative $\ell_2$ error** as the primary metric alongside raw relative $\ell_2$, centered SNR (dB), and Pearson $r$ ([`metrics.py`](../../src/ncs/core/metrics.py)):
   $$\mathrm{rel\_\ell_2^{\text{centered}}}(x, \hat{x}) = \frac{\|x - \hat{x}\|_2}{\|x - \bar{x}\|_2}, \qquad \mathrm{rel\_\ell_2^{\text{raw}}}(x, \hat{x}) = \frac{\|x - \hat{x}\|_2}{\|x\|_2}.$$
2. **Piecewise-Constant $k$-mer Plateaus:** DNA/RNA translocation dwells for $\approx 8\text{--}12$ samples per base, producing sharp step transitions separated by flat plateaus with modest drift and Gaussian pore noise — making **first-order differences $D_1 x$** (and second-order $D_2 x$ across drift/ramps) far more compressible than oscillatory wavelet or Fourier atoms.
3. **Strong Low-Frequency AC Concentration:** **84.8%** of AC spectral energy lies below $0.1\,f_{\text{Nyq}}$, **93.6%** below $0.2\,f_{\text{Nyq}}$, and **96.2%** below $0.3\,f_{\text{Nyq}}$. High-frequency energy is predominantly thermal/electronic noise that aliases catastrophically under unfiltered uniform decimation.
4. **Arbitrary Read Lengths:** Lengths span 11,031 to 7,803,933 samples (median 275,085), necessitating arbitrary-length streaming windowing ([`windowing.py`](../../src/ncs/data/windowing.py)).

### Critical v1 Mathematical Bugs Eliminated in v2

- **Broken Random Demodulator:** v1's `random_modulation` computed pointwise $S(r \odot x)$ without an integrator (mathematically identical to bare subsampling). v2 implements Tropp's true boxcar and leaky-RC Random Demodulator in [`analog.py`](../../src/ncs/encoders/analog.py).
- **Biased Multilevel Hadamard Scaling:** v1 used uniform $\sqrt{n/m}$ weights across unevenly sampled dyadic bands, breaking $\mathbb{E}[\Phi^\top \Phi] = I_n$. v2 implements exact per-band $\sqrt{N_k / m_k}$ normalization (verified numerically in [`test_encoders_and_solvers.py`](../../tests/test_encoders_and_solvers.py) and proved in Lean 4).
- **2× Fourier DOF Accounting Bug:** v1 counted complex `rfft` bins as $m$, giving Fourier encoders ~2× real measurements. v2 enforces strict real-DOF orthonormal accounting ([`rfft_real`](../../src/ncs/transforms/orthogonal.py)).
- **Dense CoSaMP Bottleneck:** v1 materialized dense $m \times n$ matrices inside CoSaMP. v2 provides a 100% matrix-free [`LinearOperator`](../../src/ncs/core/operators.py) abstraction with exact adjoint verification and support-restricted LSQR.

---

## 3. Direction 2 — Transform, Redundant Frame, Quaternion & Sparsity Survey

We benchmarked **31 transforms/frames** across 11 mathematical families and 4 sparsity structures (`plain_k`, exact Cartis-Thompson `tree_k`, Adcock `levels_k`, and 4-channel `group4_k`) on validation windows ($n=1024$) in [`bench_transforms.py`](../../src/ncs/experiments/bench_transforms.py) ([`transform_compressibility_survey.csv`](../../results/transform_compressibility_survey.csv), [`transform_coherence_survey.csv`](../../results/transform_coherence_survey.csv)).

![Transform Compressibility and Coherence Pareto Frontier](../../figures/fig1_transform_pareto.png)

### Best-k Nonlinear Approximation (Centered Relative $\ell_2$, $n=1024$)

| Transform | Family | Redundancy | Sparsity Model | $k=5\%$ | $k=10\%$ | $k=15\%$ | $k=20\%$ | $k=30\%$ |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`dwt_haar`** | Orthogonal DWT | 1.0 | `plain_k` | 0.4325 | 0.2691 | 0.1833 | **0.1321** | **0.0784** |
| **`wp_haar`** | Corpus Wavelet Packet | 1.0 | `plain_k` | 0.4869 | 0.2804 | 0.1872 | 0.1339 | 0.0788 |
| **`bior_bior2.2`** | Biorthogonal DWT | 1.0 | `plain_k` | 0.4184 | 0.2589 | **0.1809** | 0.1353 | 0.0856 |
| **`bior_bior4.4`** | Biorthogonal DWT | 1.0 | `plain_k` | 0.4171 | **0.2570** | 0.1813 | 0.1371 | 0.0883 |
| **`dwt_sym4`** | Orthogonal DWT | 1.0 | `plain_k` | **0.4143** | 0.2627 | 0.1866 | 0.1419 | 0.0913 |
| **`dwt_coif3`** | Orthogonal DWT | 1.0 | `plain_k` | 0.4493 | 0.2641 | 0.1868 | 0.1430 | 0.0932 |
| **`dwt_coif3`** | Orthogonal DWT | 1.0 | `levels_k` | 0.4535 | 0.2688 | 0.1903 | 0.1453 | 0.0948 |
| **`dwt_coif3`** | Orthogonal DWT | 1.0 | `tree_k` | 0.4612 | 0.2785 | 0.1977 | 0.1524 | 0.1006 |
| `dwt_coif9` *(v1 default)* | Orthogonal DWT | 1.0 | `plain_k` | **1.5291** | 0.2848 | 0.1984 | 0.1513 | 0.0982 |
| **`kl_B64`** | Learned KL / PCA | 1.0 | `plain_k` | 0.4278 | 0.2811 | 0.2139 | 0.1736 | 0.1229 |
| **`qmrot_learned_L6`** | **Quaternion $SO(4)$ MROT** | 1.0 | `plain_k` | 0.4850 | 0.3110 | 0.2256 | **0.1765** | **0.1182** |
| `dct` | Harmonic (DCT-II) | 1.0 | `plain_k` | 0.4150 | 0.2818 | 0.2168 | 0.1787 | 0.1297 |
| `rfft_real` | Harmonic (Real-DOF FFT) | 1.0 | `plain_k` | 0.4159 | 0.2835 | 0.2194 | 0.1810 | 0.1311 |
| `qmrot_lap` *(analytic)* | Quaternion $SO(4)$ MROT | 1.0 | `plain_k` | 0.7253 | 0.5547 | 0.4335 | 0.3441 | 0.2206 |

### Key Direction 2 Findings

1. **Why v1's `coif9` Was Suboptimal:** With filter length 54, `coif9` caps PyWavelets decomposition depth at 4 levels (`root_count = 64` for $n=1024$), so $k=5\%$ ($51 < 64$) drops coarse approximation atoms and blows up to `1.529` centered relative $\ell_2$. Short-support wavelets (`haar`, `bior2.2`, `bior4.4`, `sym4`, `coif3`) beat `coif9` across every single sparsity budget.
2. **Sparsity-in-Levels (`levels_k`) Beats `tree_k` on Smooth Wavelets:** Because real noisy squiggles carry substantial energy in coarse and mid scales without strict parent-child persistence through fine-scale pore noise, Adcock's `levels_k` consistently outperforms exact `tree_k` on `coif3` (`0.1453` vs `0.1524` at 20%), `sym4`, and `bior4.4`.
3. **Quaternion Transforms Succeed Mathematically & Empirically:** Parameterizing multi-resolution lifting butterflies via unit-quaternion Cayley-Klein $SO(4)$ rotations $q \mapsto u q v$ ($u, v \in \mathbb{S}^3$, [`quaternion.py`](../../src/ncs/transforms/quaternion.py)) guarantees **exact orthogonality to machine precision** during gradient optimization. Learning the $\mathbb{S}^3$ rotations on `train` reads (`qmrot_learned_L6`) **cut analytic error in half** (`0.3441 -> 0.1765` at $k=20\%$), outperforming both DCT (`0.1787`) and real FFT (`0.1810`). Furthermore, our 4-phase shift-invariant **Quaternion Wavelet Parseval Frame (`qframe_coif3`)** achieved the **#1 synthesis-frame reconstruction error on `integrate_dump`** (`0.1756`, beating orthogonal wavelets, DCT, and SWT).
4. **Coherence & the Uniform Decimation Blind-Spot:** Under bare $q=3$ decimation (`decim_q3`), **16.8% of Haar columns are identically zero** ($\mu = 1.0$, `col_norm_ratio = 1.2e12` — formalized in [`DecimationNullspace.lean`](../../formal/NcsFormal/DecimationNullspace.lean)), and DCT aliases severely ($\mu = 0.994$). Randomizing sample times (`jitter_q3`) or chopping (`rand_demod_q3`) slashes harmonic mutual coherence to **0.29–0.44** (`wht`: `0.294`, `rfft_real`: `0.369`, `dct`: `0.390`), though anti-aliasing FIR / Bessel / integrate-and-dump filtering is far more decisive in reconstruction because it suppresses out-of-band pore noise before aliasing occurs.
5. **Shift-Invariant Tight Frames Beat Orthogonal Bases Under Analog Encoders:** In [`stage5a_encoder_transform_matrix.csv`](../../results/stage5a_encoder_transform_matrix.csv), `tv_d1` (`TV-FISTA`) wins on 7 of 11 encoders, and among synthesis dictionaries, Parseval tight frames (`lapped_dct_B64`: `0.1652` on `fir_lowpass`; `qframe_coif3`: `0.1756` on `integrate_dump`; `union_dct_haar`: `0.2743` on `fourier_ml`) consistently beat orthogonal DWTs.

---

## 4. Reconstruction Solver Showdown (Stage 5A)

We benchmarked **19 distinct reconstruction algorithms** across greedy (`OMP`, `Tree-OMP`, `IHT`, `Tree-IHT`, `HTP`, `Tree-HTP`, `CoSaMP`, `Tree-CoSaMP`, `Levels-CoSaMP`), convex synthesis (`FISTA-L1`, `Weighted-L1`, `IRLS-Reweighted-L1`), convex analysis (`TV-FISTA`, `CP-BPDN-TV1`, `CP-Analysis-TV2`), and message-passing/Plug-and-Play (`D-AMP(TV)`, `D-AMP(SWT)`, `PnP-ADMM(TV)`, `PnP-ADMM(SWT)`) at $\rho = 1/3$ ([`bench_reconstruction.py`](../../src/ncs/experiments/bench_reconstruction.py), [`stage5a_solver_showdown.csv`](../../results/stage5a_solver_showdown.csv)).

![Stage 5A Solver Showdown](../../figures/fig2_solver_showdown.png)

### Solver Comparison at $\rho = 1/3$ (Validation Set, Centered Relative $\ell_2$ & SNR dB)

| Rank | Solver (`Transform`) | `fir_lowpass` Err (SNR) | `gaussian` Err (SNR) | Key Takeaway |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **`TV-FISTA` (`tv_d1`)** | **0.1300 (17.79 dB)** | **0.1798 (14.98 dB)** | Exact $O(n)$ Condat TV proximal operator; globally optimal; wins on both encoders. |
| 2 | **`PnP-ADMM` (`tv_d1`)** | 0.1310 (17.70 dB) | 0.2358 (12.63 dB) | Virtually ties `TV-FISTA` on `fir_lowpass` at 3.7× faster runtime (`157 ms` vs `574 ms`). |
| 3 | **`CP-BPDN-TV1` (`tv_d1`)** | 0.1374 (17.30 dB) | — | Constrained noise-ball BPDN via Chambolle-Pock PDHG (`88 ms`). |
| 4 | **`CP-Analysis-TV2` (`tv_d2`)** | 0.1679 (15.53 dB) | 0.2651 (11.55 dB) | Smooth curvature prior; excels on `integrate_dump` (`0.1740`) and when combined with $D_1$. |
| 5 | **`Weighted-L1` (`dwt_coif3`)** | 0.1883 (14.56 dB) | 0.2898 (10.82 dB) | Multilevel scale weights gain **+3.07 dB** over unweighted `FISTA-L1` on Gaussian (`0.2898` vs `0.4118`). |
| 6 | **`IRLS-Reweighted-L1` (`dwt_coif3`)** | 0.1931 (14.34 dB) | 0.3093 (10.25 dB) | Strong non-convex surrogate for $\ell_0$, close behind multilevel `Weighted-L1`. |
| 7 | **`FISTA-L1` (`dwt_coif3`)** | 0.1903 (14.47 dB) | 0.4118 (7.75 dB) | Unweighted $\ell_1$ suffers severely under incoherent Gaussian sensing without scale weighting. |
| 8 | **`D-AMP` (`tv_d1`)** | 0.2165 (13.50 dB) | 0.4616 (6.77 dB) | **Confirms hypothesis:** non-Gaussian structure & tight-frame/non-i.i.d. sensing degrade Onsager divergence; trails `TV-FISTA` by **4.3–8.2 dB**. |
| 9 | **Greedy (`Tree-HTP`/`Tree-OMP`/`OMP`/`CoSaMP`)** | 0.2255–0.2316 (12.8–13.0 dB) | 0.3701–0.6226 (4.2–8.7 dB) | Hard $k$-truncation loses the compressible wavelet tail on real noisy squiggles; `Tree-HTP` (`0.3701`) improves +4.5 dB over plain `HTP` (`0.6226`) under Gaussian, yet still trails `TV-FISTA` by **6.3 dB**. |

---

## 5. Direction 1 — Master Five-Rate Held-Out Test Benchmark

We evaluated **23 encoder/decoder pipelines** spanning classical linear baselines, analog-feasible CS, dense CS baselines, **jointly trained linear & $\pm 1$ binary sensing matrices** ([`joint_opt.py`](../../src/ncs/encoders/joint_opt.py)), **analog-frontend Residual CNN decoders**, and **end-to-end 1-D Convolutional Autoencoders** ([`neural.py`](../../src/ncs/encoders/neural.py)) across **5 sampling rates** ($\rho \in \{0.50, 1/3, 0.25, 0.20, 0.15\}$) on **20 strictly held-out `test` reads** ($n=1024$) ([`bench_master_multirate.py`](../../src/ncs/experiments/bench_master_multirate.py), [`master_multirate_test_benchmark.csv`](../../results/master_multirate_test_benchmark.csv)).

![Master Rate-Distortion Curve on Held-Out Test Reads](../../figures/fig3_master_rate_distortion.png)

### Held-Out Test Centered Relative $\ell_2$ Error (Lower = Better) & Centered SNR Across All 5 Rates

| Method | Category | Analog? | $\rho = 0.50$ | $\rho = 1/3$ | $\rho = 0.25$ | $\rho = 0.20$ | $\rho = 0.15$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fir_lowpass + TV-FISTA`** | CS Analog | **Yes** | **0.0943** *(20.83 dB)* | **0.1384** *(17.44 dB)* | 0.1812 *(15.12 dB)* | 0.2256 *(13.19 dB)* | 0.2905 *(10.95 dB)* |
| **`fir_lowpass + Hybrid(TV1+TV2)`** | CS Analog | **Yes** | 0.0985 *(20.37 dB)* | 0.1445 *(17.02 dB)* | 0.1809 *(15.07 dB)* | **0.2147** *(13.59 dB)* | **0.2702** *(11.56 dB)* |
| **`fir_lowpass + ResCNN`** | Neural Analog | **Yes** | 0.1021 *(20.02 dB)* | 0.1407 *(17.23 dB)* | **0.1751** *(15.35 dB)* | **0.2067** *(13.92 dB)* | **0.2564** *(12.01 dB)* |
| **`bessel_lpf + TV-FISTA`** | CS Analog | **Yes** | 0.1014 *(20.15 dB)* | 0.1499 *(16.74 dB)* | 0.1935 *(14.55 dB)* | 0.2349 *(12.84 dB)* | 0.3044 *(10.52 dB)* |
| **`bessel_lpf + ResCNN`** | Neural Analog | **Yes** | 0.1028 *(19.95 dB)* | 0.1456 *(16.95 dB)* | 0.1806 *(15.07 dB)* | 0.2153 *(13.54 dB)* | 0.2673 *(11.62 dB)* |
| **`integrate_dump + Hybrid(TV1+TV2)`** | CS Analog | **Yes** | 0.1143 *(19.04 dB)* | 0.1598 *(16.14 dB)* | 0.1976 *(14.28 dB)* | 0.2275 *(13.07 dB)* | 0.2792 *(11.27 dB)* |
| **`integrate_dump + ResCNN`** | Neural Analog | **Yes** | 0.1148 *(19.00 dB)* | 0.1507 *(16.68 dB)* | 0.1843 *(14.91 dB)* | 0.2124 *(13.69 dB)* | 0.2637 *(11.77 dB)* |
| **`learned_fir_t15 + TV-FISTA`** | Joint Analog | **Yes** | 0.1110 *(19.38 dB)* | 0.1405 *(17.29 dB)* | 0.1825 *(15.07 dB)* | 0.2241 *(13.25 dB)* | 0.3025 *(10.58 dB)* |
| **`fir_lowpass + LappedDCT-L1`** | CS Analog | **Yes** | 0.1284 *(17.97 dB)* | 0.1749 *(15.31 dB)* | 0.2151 *(13.51 dB)* | 0.2517 *(12.15 dB)* | 0.3079 *(10.39 dB)* |
| **`integrate_dump + QFrame(coif3)`** | CS Analog | **Yes** | 0.1433 *(17.03 dB)* | 0.1894 *(14.63 dB)* | 0.2238 *(13.17 dB)* | 0.2585 *(11.92 dB)* | 0.3222 *(10.02 dB)* |
| **`hadamard_ml + TV-FISTA`** | CS Analog | **Yes** | 0.1098 *(19.52 dB)* | 0.1796 *(15.34 dB)* | 0.2544 *(12.28 dB)* | 0.3601 *(9.23 dB)* | 0.4595 *(7.06 dB)* |
| **`joint_binary_phi + UnrolledISTA`** | Joint Analog ($\pm 1$) | **Yes** | 0.1601 *(16.07 dB)* | 0.2042 *(13.95 dB)* | 0.2303 *(12.93 dB)* | 0.2718 *(11.47 dB)* | 0.3024 *(10.55 dB)* |
| `fir_lowpass + Linear(D2)` *(baseline)* | Linear Analog | **Yes** | 0.1233 *(18.35 dB)* | 0.1701 *(15.57 dB)* | 0.2078 *(13.82 dB)* | 0.2417 *(12.52 dB)* | 0.2899 *(10.92 dB)* |
| `decim + ResCNN` *(aliasing ablation)* | Neural Analog | **Yes** | 0.1495 *(16.67 dB)* | 0.2109 *(13.70 dB)* | 0.2594 *(11.91 dB)* | 0.3039 *(10.52 dB)* | 0.3729 *(8.74 dB)* |
| *Reference (Non-Analog)* `Conv1D_Autoencoder` | Neural AE | No | 0.1092 *(19.41 dB)* | **0.1384** *(17.39 dB)* | **0.1692** *(15.66 dB)* | **0.1978** *(14.31 dB)* | **0.2372** *(12.68 dB)* |
| *Reference (Non-Analog)* `dct_lowpass + TV-FISTA` | CS Ref | No | **0.0924** *(20.99 dB)* | **0.1361** *(17.64 dB)* | 0.1767 *(15.35 dB)* | 0.2207 *(13.38 dB)* | 0.2841 *(11.14 dB)* |
| *Reference (Non-Analog)* `joint_linear_phi + TV-FISTA` | Joint Linear | No | 0.0946 *(20.76 dB)* | 0.1397 *(17.40 dB)* | 0.1843 *(15.02 dB)* | 0.2196 *(13.46 dB)* | 0.2741 *(11.47 dB)* |
| *Reference (Non-Analog)* `joint_linear_phi + UnrolledISTA` | Joint Linear | No | 0.1249 *(18.23 dB)* | 0.1677 *(15.70 dB)* | 0.2011 *(14.15 dB)* | 0.2245 *(13.19 dB)* | 0.2693 *(11.59 dB)* |
| *Reference (Non-Analog)* `gaussian + TV-FISTA` | CS Ref | No | 0.1292 *(18.10 dB)* | 0.2064 *(14.10 dB)* | 0.2790 *(11.48 dB)* | 0.3555 *(9.32 dB)* | 0.4576 *(7.12 dB)* |
| *Reference (v1-style)* `gaussian + WeightedL1(coif3)` | CS Ref | No | 0.2216 *(13.33 dB)* | 0.3207 *(10.08 dB)* | 0.3989 *(8.18 dB)* | 0.4548 *(7.05 dB)* | 0.5469 *(5.46 dB)* |

### Four Structural Insights from the Master Benchmark

1. **Zero-Training Analog CS Matches/Beats Deep Autoencoders at $\rho \ge 1/3$:** Because ONT squiggles are piecewise-constant $k$-mer signals, the exact physics prior (`TV-FISTA`) paired with anti-aliasing analog sampling achieves **20.83 dB** at $\rho=0.50$ (**+1.42 dB over `Conv1D_Autoencoder`**) and ties `Conv1D_Autoencoder` at $\rho=1/3$ (`0.1384` vs `0.1384`, slightly higher SNR `17.44` vs `17.39 dB`), with zero risk of pore-chemistry overfitting.
2. **Real CS Gain Over Linear Filtering:** `fir_lowpass + TV-FISTA` beats the optimal linear Tikhonov smoother (`fir_lowpass + Linear(D2)`) by **+2.49 dB** at $\rho=0.50$, **+1.87 dB** at $\rho=1/3$, and **+1.30 dB** at $\rho=0.25$ by recovering sharp sub-sample $k$-mer transitions instead of smearing them (see Figure 4).
3. **Aliasing Cannot Be Undone Even by Deep Learning:** Comparing `decim + ResCNN` (`0.2109`, 13.70 dB) vs `fir_lowpass + ResCNN` (`0.1407`, 17.23 dB) at $\rho=1/3$ proves a **3.53 dB irreversible penalty** from sampling without analog anti-aliasing — validating our Uniform Decimation Blind-Spot Theorem empirically even for nonlinear neural decoders.
4. **Regime Crossover Below the $k$-mer Dwell Nyquist ($\rho \le 0.20$):** Once sampling falls below ~2 samples per $k$-mer dwell ($\rho \le 0.20$), pure $D_1$ TV staircasing flattens short plateaus (`0.2905` vs `0.2899` linear at $\rho=0.15$). Switching to **Hybrid `TV1+TV2`** (`0.2702`), **jointly trained $(\Phi, D)$** (`0.2693`), **`fir_lowpass + ResCNN`** (`0.2564`), or **`Conv1D_Autoencoder`** (`0.2372`) restores +0.6 to +1.7 dB of accuracy.

---

## 6. Full Arbitrary-Length Test Read Validation & COLA Streaming

To verify end-to-end production readiness without truncation or artificial power-of-2 padding, we validated 8 streaming pipelines on **6 complete held-out `test` reads** spanning **15,725 to 43,981 samples** (169,489 total samples) at $\rho = 1/3$ ([`validate_full_reads.py`](../../src/ncs/experiments/validate_full_reads.py), [`full_read_validation.csv`](../../results/full_read_validation.csv)).

Crucially, [`reconstruct_stream_ola`](../../src/ncs/data/windowing.py) performs **zero-overhead 50%-overlap COLA Hann stitching**: the physical analog sensor samples the read **once** at exact rate $\rho = 1/3$, and the decoder slices overlapping 1020-sample windows from that single measurement stream and blends them with $\sin^2$ Hann weights (proved exact in [`cola_hann_partition_of_unity`](../../formal/NcsFormal/Operators.lean#L102)).

![Waveform Zoom Comparing Reconstructions on Real k-mer Plateaus](../../figures/fig4_squiggle_waveform_zoom.png)

![Full-Read Validation and COLA Seam Error Reduction](../../figures/fig5_full_read_cola_validation.png)

### Full-Read Validation Results (Mean Across 6 Un-Truncated Test Reads, $\rho = 1/3$)

| Method | Windowing | Effective Rate | Centered Rel-$\ell_2$ | Raw Rel-$\ell_2$ | Centered SNR | Pearson $r$ | Seam RMSE (pA) | Interior RMSE (pA) | Throughput (kS/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fir_lowpass + TV-FISTA [COLA]`** | `COLA_stream` | **0.33335** | **0.1325** | **3.08%** | **17.58 dB** | **0.9912** | 3.62 | **3.00** | 1.00 |
| `fir_lowpass + TV-FISTA [Block]` | `block` | 0.34183 | 0.1328 | 3.09% | 17.55 dB | 0.9911 | 3.94 | 3.00 | 2.00 |
| **`fir_lowpass + ResCNN [COLA]`** | `COLA_stream` | **0.33335** | **0.1409** | **3.28%** | **17.04 dB** | **0.9900** | **3.42** | 3.20 | **101.75** |
| **`bessel_lpf_o4 + TV-FISTA [COLA]`** | `COLA_stream` | **0.33335** | 0.1443 | 3.36% | 16.83 dB | 0.9895 | 3.84 | 3.27 | 0.94 |
| **`integrate_dump + HybridTV [COLA]`** | `COLA_stream` | **0.33335** | 0.1507 | 3.50% | 16.45 dB | 0.9886 | 3.63 | 3.42 | 11.25 |
| `fir_lowpass + Linear(D2) [COLA]` | `COLA_stream` | 0.33335 | 0.1596 | 3.71% | 15.96 dB | 0.9871 | 3.73 | 3.63 | 52.41 |
| `hadamard_ml + TV-FISTA [Block]` | `block` | 0.33922 | 0.1661 | 3.86% | 15.62 dB | 0.9860 | 4.12 | 3.77 | 1.88 |
| `decim_q3 + CubicSpline (stream)` | `stream` | 0.33335 | 0.2089 | 4.86% | 13.62 dB | 0.9780 | 4.98 | 4.74 | 10,787.8 |

> [!TIP]
> Zero-overhead `COLA_stream` simultaneously removes padding-rate overhead (`0.34183 -> 0.33335`, exact $1/3$), eliminates block-boundary discontinuities (**Seam RMSE drops from `3.94` to `3.62 pA`** for `TV-FISTA` and **`3.42 pA`** for `ResCNN`), and improves full-read accuracy (`0.1325` centered, `3.08%` raw, $r = 0.9912$).

---

## 7. Machine-Checked Lean 4 Formalization (`formal/`)

All foundational compressive sensing theorems AND the exact mathematical guarantees of our empirically winning transforms and encoders are formally proved in **Lean 4.16.0 + Mathlib** under [`formal/NcsFormal/`](../../formal/NcsFormal/) (root module [`NcsFormal.lean`](../../formal/NcsFormal.lean)), verified by `lake build` with **zero `sorry`s** and **zero warnings**.

| Module | Proved Theorems / Lemmas | Mathematical Guarantee Formalized |
| :--- | :--- | :--- |
| [**`Operators.lean`**](../../formal/NcsFormal/Operators.lean) | [`matrix_adjoint_identity`](../../formal/NcsFormal/Operators.lean#L49), [`tight_frame_energy`](../../formal/NcsFormal/Operators.lean#L63), [`tight_frame_perfect_reconstruction`](../../formal/NcsFormal/Operators.lean#L77), [`multilevel_unbiased_isometry`](../../formal/NcsFormal/Operators.lean#L88), [`cola_hann_partition_of_unity`](../../formal/NcsFormal/Operators.lean#L102) (+2 helper lemmas) | Adjoint correctness, Parseval tight-frame energy & reconstruction ($\Psi^\top \Psi = c I_n$), exact unbiasedness of our fixed multilevel Hadamard weights ($\mathbb{E}[\Phi^\top \Phi] = I_n$), and exact 50%-overlap COLA Hann partition of unity ($\sin^2\theta + \sin^2(\theta+\pi/2) = 1$). |
| [**`Coherence.lean`**](../../formal/NcsFormal/Coherence.lean) | [`coherence_implies_rip_lower`](../../formal/NcsFormal/Coherence.lean#L78), [`coherence_implies_l0_uniqueness`](../../formal/NcsFormal/Coherence.lean#L173), [`nsp_implies_l1_exact_recovery`](../../formal/NcsFormal/Coherence.lean#L214), [`coherence_implies_strict_nsp`](../../formal/NcsFormal/Coherence.lean#L257), [`coherence_implies_l1_exact_recovery`](../../formal/NcsFormal/Coherence.lean#L336) (+2 lemmas) | End-to-end recovery chain: mutual coherence $\mu < \frac{1}{2k-1} \implies$ lower RIP bound $(1 - (k-1)\mu)\|x\|_2^2 \le \|Ax\|_2^2$, unique $\ell_0$ recovery, Strict Null Space Property, and exact unique Basis Pursuit ($\ell_1$) recovery. |
| [**`DecimationNullspace.lean`**](../../formal/NcsFormal/DecimationNullspace.lean) | [`haarBlindAtom_unit_norm`](../../formal/NcsFormal/DecimationNullspace.lean#L30), [`uniform_decimation_kills_haar_atom`](../../formal/NcsFormal/DecimationNullspace.lean#L62), [`uniform_decimation_non_identifiable`](../../formal/NcsFormal/DecimationNullspace.lean#L81), [`integrate_and_dump_preserves_dc_energy`](../../formal/NcsFormal/DecimationNullspace.lean#L96) | **Uniform Decimation Blind-Spot Theorem:** for any decimation factor $q \ge 3$, an explicit unit-norm fine-scale Haar atom lies identically in $\ker(\Phi_{\text{decim}})$, proving non-identifiability (no solver can recover it); contrasts with integrate-and-dump preserving full DC plateau energy. |
| [**`QuaternionTransform.lean`**](../../formal/NcsFormal/QuaternionTransform.lean) | [`qnormSq_mul`](../../formal/NcsFormal/QuaternionTransform.lean#L68), [`cayleyKlein_normSq`](../../formal/NcsFormal/QuaternionTransform.lean#L103), [`cayleyKlein_left_inv`](../../formal/NcsFormal/QuaternionTransform.lean#L111), [`cayleyKlein_adjoint`](../../formal/NcsFormal/QuaternionTransform.lean#L118), [`qButterfly_preserves_energy`](../../formal/NcsFormal/QuaternionTransform.lean#L140), [`qButterfly_perfect_reconstruction`](../../formal/NcsFormal/QuaternionTransform.lean#L162), [`analytic_dc_quaternion_concentrates_plateau`](../../formal/NcsFormal/QuaternionTransform.lean#L196) (+4 lemmas) | Full proof of our **Quaternion Multi-Resolution Orthogonal Transform (`QuaternionMROT`)**: Euler's 4-square norm identity, Cayley-Klein $SO(4)$ isometry/invertibility/adjoint, 8-D Givens+Cayley-Klein butterfly orthogonality & perfect reconstruction, and exact plateau concentration into channel 0. |
| [**`WinningTransform.lean`**](../../formal/NcsFormal/WinningTransform.lean) | [`diff1_adjoint_identity`](../../formal/NcsFormal/WinningTransform.lean#L59), [`diff1Adj_sum_zero`](../../formal/NcsFormal/WinningTransform.lean#L90), [`diff1_eq_zero_iff_const`](../../formal/NcsFormal/WinningTransform.lean#L99), [`tvNorm_add_const`](../../formal/NcsFormal/WinningTransform.lean#L125), [`tv_prox_kkt_global_optimality`](../../formal/NcsFormal/WinningTransform.lean#L141), [`tv_nsp_implies_exact_recovery`](../../formal/NcsFormal/WinningTransform.lean#L212), [`analog_fir_nonzero_dc_sensitivity`](../../formal/NcsFormal/WinningTransform.lean#L272), [`four_phase_quaternion_frame_parseval`](../../formal/NcsFormal/WinningTransform.lean#L289), [`diff2_kills_affine_ramp`](../../formal/NcsFormal/WinningTransform.lean#L328) | **Proofs of our empirically winning mechanisms:** exact $D_1$ discrete divergence adjoint, DC invariance of $\|D_1 x\|_1$, global strong-convexity KKT optimality & exact mean preservation of Condat's TV proximal operator, unique Analysis-TV exact recovery under Strict TV-NSP, non-zero DC sensitivity of positive-sum analog FIR/Bessel/IAD encoders, Parseval tight-frame identity of the 4-phase Quaternion Wavelet Frame (`qframe`), and affine-ramp nullspace of $D_2$ explaining Hybrid `TV1+TV2`'s drift robustness. |

---

## 8. Clean-Slate v2 Package Architecture & Future Roadmap

### Package Structure (`src/ncs/`)

- [`core/`](../../src/ncs/core/): [`operators.py`](../../src/ncs/core/operators.py), [`metrics.py`](../../src/ncs/core/metrics.py), [`diagnostics.py`](../../src/ncs/core/diagnostics.py)
- [`data/`](../../src/ncs/data/): [`pod5_dataset.py`](../../src/ncs/data/pod5_dataset.py), [`windowing.py`](../../src/ncs/data/windowing.py)
- [`sparsity/`](../../src/ncs/sparsity/): [`projections.py`](../../src/ncs/sparsity/projections.py), [`denoisers.py`](../../src/ncs/sparsity/denoisers.py)
- [`transforms/`](../../src/ncs/transforms/): [`base.py`](../../src/ncs/transforms/base.py), [`orthogonal.py`](../../src/ncs/transforms/orthogonal.py), [`packets.py`](../../src/ncs/transforms/packets.py), [`frames.py`](../../src/ncs/transforms/frames.py), [`quaternion.py`](../../src/ncs/transforms/quaternion.py), [`learned_dict.py`](../../src/ncs/transforms/learned_dict.py)
- [`encoders/`](../../src/ncs/encoders/): [`analog.py`](../../src/ncs/encoders/analog.py), [`baselines.py`](../../src/ncs/encoders/baselines.py), [`joint_opt.py`](../../src/ncs/encoders/joint_opt.py), [`neural.py`](../../src/ncs/encoders/neural.py)
- [`solvers/`](../../src/ncs/solvers/): [`greedy.py`](../../src/ncs/solvers/greedy.py), [`convex.py`](../../src/ncs/solvers/convex.py), [`amp.py`](../../src/ncs/solvers/amp.py)
- [`experiments/`](../../src/ncs/experiments/): [`bench_transforms.py`](../../src/ncs/experiments/bench_transforms.py), [`bench_reconstruction.py`](../../src/ncs/experiments/bench_reconstruction.py), [`bench_master_multirate.py`](../../src/ncs/experiments/bench_master_multirate.py), [`validate_full_reads.py`](../../src/ncs/experiments/validate_full_reads.py), [`generate_figures.py`](../../src/ncs/experiments/generate_figures.py)

### Next Steps for Future Research Phases

1. **Downstream Basecalling (Dorado) Evaluation:** Pass the reconstructed `.pod5` streams from `fir_lowpass + TV-FISTA [COLA]`, `fir_lowpass + ResCNN [COLA]`, and `bessel_lpf_o4 + TV-FISTA [COLA]` through ONT Dorado to measure Q-score / read-identity retention vs compression ratio $\rho \in \{0.50, 1/3, 0.25, 0.20\}$.
2. **Direct Compressed-Domain Dorado Front-End Fine-Tuning:** Because Dorado's first 3 strided convolutional layers already downsample raw 4 kHz squiggles by $5\times\text{--}6\times$ before the LSTM/Transformer backbone, replacing or fine-tuning Dorado's input convolutional stem to ingest `fir_lowpass` or `bessel_lpf_o4` measurements at $\rho = 1/3$ (effective stride reduced from 6 to 2) directly bypasses reconstruction entirely — achieving end-to-end compressed-domain basecalling with lower compute than full-rate Dorado.
3. **Quantization & Bit-Rate Budget:** Extend [`analog.py`](../../src/ncs/encoders/analog.py) with finite-bit ADC models (6–10 bit uniform/$\Sigma\Delta$ quantization) and optimize joint rate-distortion in bits-per-base rather than samples-per-second alone.
