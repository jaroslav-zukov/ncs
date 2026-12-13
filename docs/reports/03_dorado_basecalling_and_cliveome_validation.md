# Dorado Basecalling & Cliveome Genomic Validation Report

> [!IMPORTANT]
> **Headline Empirical Finding:** Evaluating full arbitrary-length reconstructed reads through Oxford Nanopore's official **Dorado v0.9.6** basecaller (`dna_r10.4.1_e8.2_400bps_{fast,hac}@v4.1.0`) and aligning directly against **Clive Brown's personal de novo Cliveome genome assembly** (`flye.v29.cliveome.q20.ont.35x.fasta`, 2.95 Gb, NG50 46.5 Mb — raw `hac@v4.1.0` aligns at **97.67% identity**, **100% mapped**, **91.5% homopolymer exact**) revealed three critical discoveries invisible to signal $\ell_2$ error alone:
> 1. **Biological Mappability Cliff at $3\times$ Compression ($\rho = 1/3$):** Classical baselines collapse completely on Clive's genome — `decim + CubicSpline` achieves **0% mapped** (`0/8` on `fast`, `0/4` on `hac`) and `fir_lowpass + Linear(D2)` drops to **12.5% mapped** (`1/8` on `fast`, `0/4` on `hac`). In contrast, **`fir_lowpass + TV-FISTA + NS-Dither [COLA]`** preserves **100% genomic mapping** (`8/8` `fast`, `4/4` `hac`) at **80.98% (`fast`) / 81.62% (`hac`, 85.35% gap-compressed)** true Cliveome identity — and remains **87.5% mappable (`7/8` reads)** even at **$4\times$ compression ($\rho = 0.25$)** where both `ResCNN` and `Linear(D2)` drop to **0% mapped**.
> 2. **Perceptual-Distortion Discovery — Data-Consistent Nullspace Pore-Noise Dither (`NS-Dither`):** Pre-trained Dorado expects noisy 4 kHz ionic current ($\sigma_{\text{pore}} \approx 1.5\text{--}2.5\,\text{pA}$). Smooth noise-free TV plateaus trigger spurious insertions (`lenR = 1.05–1.07`) and lower Q-scores. Injecting zero-mean Gaussian pore noise strictly into the **high-pass orthogonal complement of the analog encoder** ($\eta_\perp \in \ker(\Phi)$, $\sigma_{\text{HF}} = 1.40\text{--}1.45\,\text{pA}$) trades $-1.5\,\text{dB}$ of signal $\ell_2$ SNR for a massive **+4.2 to +5.6 percentage point gain in real DNA identity** (and cuts spurious insertions by $2.4\times\text{--}2.7\times$), pushing $2\times$-compressed `hac@v4.1.0` to **92.54% true Cliveome genomic identity** (**93.93% gap-compressed**, **79.2% homopolymer exact**, **100% mapped**) — **+11.76 pp** ahead of `Linear(D2)`.
> 3. **Nonlinear Edge Super-Resolution Beats Uncompressed Linear Filtering:** On single-read controlled ablations, $2\times$-compressed `TV-FISTA + NS-Dither` (`86.20%–88.03%`) beats even *uncompressed* ideal zero-phase low-pass filtering at $f_s / 4$ (`73.83%`, `+12.4 pp`), and $3\times$-compressed `TV-FISTA` maps cleanly (`MAPQ=60`) while *uncompressed* ideal low-pass filtering at $f_s / 6$ fails to map (`UNMAPPED`).

---

## 1. End-to-End Validation Pipeline & Reference Assembly

- **Basecaller:** Official ONT **Dorado `v0.9.6+0949eb8d`** (last release supporting the 4 kHz `dna_r10.4.1_e8.2_400bps` chemistry recorded in [`cliveome.pod5`](../../data/raw/cliveome.pod5); Dorado $\ge 1.0$ deprecated 4 kHz models). Evaluated on both `dna_r10.4.1_e8.2_400bps_fast@v4.1.0` (matching the flowcell's original `basecall_config_filename`) and high-accuracy `dna_r10.4.1_e8.2_400bps_hac@v4.1.0`.
- **Bit-Exact `.pod5` Round-Trip ([`pod5_io.py`](../../src/ncs/basecalling/pod5_io.py)):** Converts reconstructed picoamp squiggles $\hat{x}$ back to `int16` ADC counts via $\mathrm{round}(\hat{x}/\text{scale} - \text{offset})$ while preserving exact original `calibration`, `run_info`, `pore`, and `end_reason`. Verified bit-exact (`max ADC diff = 0`, `100.00%` Dorado self-consistency on unmodified `signal_pa`).
- **True Biological Reference — Cliveome Flye v2.9 Assembly:** Located Clive Brown's public de novo assembly on Zenodo ([record 5228989](https://zenodo.org/records/5228989), `flye.v29.cliveome.q20.ont.35x.fasta.gz`, 35× ONT Q20, 1,008 contigs, 2.95 Gb, NG50 46.5 Mb), eliminating inter-individual GRCh38 SNP/structural-variant divergence. Aligned all conditions in one low-RAM pass via `minimap2 -ax map-ont --eqx --secondary=no -I 1G --split-prefix` ([`dorado.py`](../../src/ncs/basecalling/dorado.py)).
- **Dual Ground-Truth Metrics ([`metrics.py`](../../src/ncs/basecalling/metrics.py)):**
  1. *Self-consistency vs. full-rate raw Dorado* (`edlib` global NW alignment): exact identity, gap-compressed identity, length ratio, Phred $\Delta Q$, and homopolymer ($\ge 4\,\text{bp}$) exact-length rate.
  2. *True genomic accuracy vs. Cliveome Flye v2.9*: mapping rate (`mapped%`), mapped genomic identity (`mapGenID%`), gap-compressed identity (`mapGenGC%`), substitution / insertion / deletion breakdown, and true genomic homopolymer exact rate (`genHP%`).

![Dorado Basecalling & Cliveome Genomic Validation](../../figures/fig6_dorado_basecalling_validation.png)

---

## 2. High-Accuracy Dorado `hac@v4.1.0` Results (4 Held-Out Test Reads, ~9.1 kb)

Source CSV: [`basecalling_validation_hac_v4.1.0.csv`](../../results/basecalling_validation_hac_v4.1.0.csv).

| Rate ($q$) | Method | Centered Rel-$\ell_2$ (SNR) | Len Ratio | Self-ID% (GC%) | Mean Q ($\Delta Q$) | Cliveome Mapped | **True Cliveome ID% (GC%)** | Sub / Ins / Del (%) | **Genomic HP Exact%** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\rho = 1.00$ | `raw_unmodified` | `0.000` ($\infty$) | `1.00` | `100.00` (`100.00`) | `16.48` (`0.00`) | **100%** (4/4) | **`97.67` (`98.08`)** | `0.94 / 0.39 / 1.00` | **`91.5%`** |
| **$\rho = 0.50$ ($2\times$)** | **`fir_lowpass + TV-FISTA + NS-Dither [COLA]`** | `0.112` (`19.05 dB`) | **`1.00`** | **`92.31` (`93.19`)** | **`11.47` (`-5.01`)** | **100%** (4/4) | **`92.54` (`93.93`)** | **`3.07 / 1.62 / 2.77`** | **`79.2%`** |
| $\rho = 0.50$ ($2\times$) | `fir_lowpass + TV-FISTA [COLA]` | **`0.093`** (`20.61 dB`) | `1.01` | `87.18` (`89.42`) | `9.98` (`-6.50`) | **100%** (4/4) | `88.32` (`90.59`) | `5.04 / 3.88 / 2.76` | `76.1%` |
| $\rho = 0.50$ ($2\times$) | `fir_lowpass + ResCNN [COLA]` | `0.105` (`19.55 dB`) | `1.04` | `86.60` (`88.77`) | `9.50` (`-6.98`) | **100%** (4/4) | `87.99` (`90.22`) | `5.09 / 4.42 / 2.50` | `74.2%` |
| $\rho = 0.50$ ($2\times$) | `fir_lowpass + Linear(D2) [COLA]` | `0.121` (`18.35 dB`) | `1.07` | `79.54` (`82.21`) | `7.14` (`-9.34`) | **100%** (4/4) | `80.78` (`83.94`) | `8.58 / 7.24 / 3.40` | `70.4%` |
| **$\rho = 1/3$ ($3\times$)** | **`fir_lowpass + TV-FISTA + NS-Dither [COLA]`** | `0.156` (`16.16 dB`) | **`0.99`** | **`80.93` (`83.36`)** | **`7.77` (`-8.71`)** | **100%** (4/4) | **`81.62` (`85.35`)** | **`7.86 / 4.01 / 6.50`** | **`58.4%`** |
| $\rho = 1/3$ ($3\times$) | `fir_lowpass + ResCNN [COLA]` | **`0.145`** (`16.79 dB`) | `1.11` | `70.73` (`74.06`) | `6.34` (`-10.14`) | **100%** (4/4) | `72.65` (`77.62`) | `12.06 / 10.85 / 4.44` | `55.2%` |
| $\rho = 1/3$ ($3\times$) | `fir_lowpass + Linear(D2) [COLA]` | `0.169` (`15.47 dB`) | `1.20` | `62.67` (`67.38`) | `5.72` (`-10.76`) | **0%** (0/4) | **UNMAPPED** | — | — |
| $\rho = 1/3$ ($3\times$) | `decim + CubicSpline` | `0.220` (`13.16 dB`) | `1.22` | `61.96` (`67.33`) | `5.71` (`-10.77`) | **0%** (0/4) | **UNMAPPED** | — | — |

---

## 3. Full 21-Condition Dorado `fast@v4.1.0` Multi-Rate Matrix (8 Held-Out Test Reads, ~20 kb)

Source CSV: [`basecalling_validation_fast_v4.1.0.csv`](../../results/basecalling_validation_fast_v4.1.0.csv).

| Rate ($q$) | Method | Centered Rel-$\ell_2$ (SNR) | Len Ratio | Self-ID% (GC%) | Mean Q ($\Delta Q$) | Cliveome Mapped | Mapped Cliveome ID% (GC%) | Genomic HP Exact% |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\rho = 1.00$ | `raw_unmodified` | `0.000` ($\infty$) | `1.00` | `100.00` (`100.00`) | `12.67` (`0.00`) | **100%** (8/8) | **`94.58` (`95.37`)** | `77.6%` |
| **$\rho = 0.50$ ($2\times$)** | **`fir_lowpass + TV-FISTA + NS-Dither [COLA]`** | `0.111` (`19.14 dB`) | **`0.99`** | **`88.25` (`90.05`)** | **`9.55` (`-3.12`)** | **100%** (8/8) | **`87.97` (`90.05`)** | `60.4%` |
| $\rho = 0.50$ ($2\times$) | **`bessel_lpf_o4 + TV-FISTA + NS-Dither [COLA]`** | `0.114` (`18.85 dB`) | **`0.99`** | **`87.35` (`89.35`)** | `9.38` (`-3.30`) | **100%** (8/8) | **`87.35` (`89.48`)** | `59.9%` |
| $\rho = 0.50$ ($2\times$) | `fir_lowpass + ResCNN + NS-Dither [COLA]` | `0.121` (`18.34 dB`) | `1.01` | `83.95` (`85.94`) | `7.97` (`-4.71`) | **100%** (8/8) | `84.15` (`86.66`) | `54.5%` |
| $\rho = 0.50$ ($2\times$) | `fir_lowpass + TV-FISTA [COLA]` | **`0.091`** (`20.80 dB`) | `1.05` | `83.81` (`86.05`) | `8.84` (`-3.83`) | **100%** (8/8) | `83.99` (`86.58`) | `63.1%` |
| $\rho = 0.50$ ($2\times$) | `fir_lowpass + ResCNN [COLA]` | `0.104` (`19.68 dB`) | `1.07` | `83.22` (`85.81`) | `8.31` (`-4.36`) | **100%** (8/8) | `83.66` (`86.59`) | **`67.1%`** |
| $\rho = 0.50$ ($2\times$) | `decim + CubicSpline` | `0.155` (`16.23 dB`) | `1.10` | `78.85` (`81.82`) | `7.40` (`-5.27`) | **100%** (8/8) | `79.57` (`83.40`) | `63.1%` |
| $\rho = 0.50$ ($2\times$) | `fir_lowpass + Linear(D2) [COLA]` | `0.119` (`18.47 dB`) | `1.10` | `78.41` (`81.30`) | `6.94` (`-5.73`) | **100%** (8/8) | `78.85` (`82.41`) | `58.4%` |
| **$\rho = 1/3$ ($3\times$)** | **`fir_lowpass + TV-FISTA + NS-Dither [COLA]`** | `0.151` (`16.42 dB`) | **`1.00`** | **`80.02` (`82.20`)** | **`7.98` (`-4.70`)** | **100%** (8/8) | **`80.98` (`83.87`)** | `49.1%` |
| $\rho = 1/3$ ($3\times$) | **`bessel_lpf_o4 + TV-FISTA + NS-Dither [COLA]`** | `0.157` (`16.13 dB`) | **`0.98`** | **`78.61` (`81.16`)** | `7.85` (`-4.82`) | **100%** (8/8) | **`79.20` (`82.64`)** | `44.3%` |
| $\rho = 1/3$ ($3\times$) | `fir_lowpass + TV-FISTA [COLA]` | **`0.137`** (`17.30 dB`) | `1.06` | `74.45` (`77.29`) | `7.68` (`-4.99`) | **100%** (8/8) | `75.13` (`78.95`) | `50.2%` |
| $\rho = 1/3$ ($3\times$) | `fir_lowpass + ResCNN + NS-Dither [COLA]` | `0.156` (`16.15 dB`) | `1.06` | `73.89` (`76.57`) | `6.10` (`-6.58`) | `87.5%` (7/8) | `74.96` (`78.95`) | `46.6%` |
| $\rho = 1/3$ ($3\times$) | `fir_lowpass + ResCNN [COLA]` | `0.142` (`16.97 dB`) | `1.19` | `68.57` (`72.87`) | `6.43` (`-6.24`) | `62.5%` (5/8) | `70.63` (`77.40`) | **`61.8%`** |
| $\rho = 1/3$ ($3\times$) | `fir_lowpass + HybridTV [COLA]` | `0.143` (`16.88 dB`) | `1.14` | `68.23` (`71.80`) | `6.56` (`-6.12`) | `62.5%` (5/8) | `70.81` (`76.43`) | `54.7%` |
| $\rho = 1/3$ ($3\times$) | `integrate_dump + HybridTV [COLA]` | `0.156` (`16.17 dB`) | `1.13` | `67.64` (`71.17`) | `6.53` (`-6.14`) | `25.0%` (2/8) | `70.36` (`75.80`) | `51.0%` |
| $\rho = 1/3$ ($3\times$) | `fir_lowpass + Linear(D2) [COLA]` | `0.166` (`15.61 dB`) | `1.20` | `64.19` (`68.59`) | `5.16` (`-7.52`) | **`12.5%`** (1/8) | `69.39` (`75.74`) | `33.3%` |
| $\rho = 1/3$ ($3\times$) | `decim + CubicSpline` | `0.217` (`13.30 dB`) | `1.25` | `63.08` (`68.60`) | `5.35` (`-7.33`) | **`0.0%`** (0/8) | **UNMAPPED** | — |
| **$\rho = 0.25$ ($4\times$)** | **`fir_lowpass + TV-FISTA + NS-Dither [COLA]`** | `0.192` (`14.38 dB`) | **`0.98`** | **`72.45` (`75.03`)** | **`6.97` (`-5.70`)** | **`87.5%`** (7/8) | **`73.98` (`77.96`)** | `40.4%` |
| $\rho = 0.25$ ($4\times$) | `fir_lowpass + ResCNN + NS-Dither [COLA]` | **`0.187`** (`14.59 dB`) | `1.08` | `68.29` (`71.17`) | `5.22` (`-7.46`) | **`0.0%`** (0/8) | **UNMAPPED** | — |
| $\rho = 0.25$ ($4\times$) | `fir_lowpass + Linear(D2) [COLA]` | `0.203` (`13.87 dB`) | `1.25` | `60.13` (`65.44`) | `4.98` (`-7.70`) | **`0.0%`** (0/8) | **UNMAPPED** | — |
| $\rho = 0.20$ ($5\times$) | `fir_lowpass + ResCNN + NS-Dither [COLA]` | `0.216` (`13.33 dB`) | `1.11` | `65.36` (`68.34`) | `5.12` (`-7.56`) | **`0.0%`** (0/8) | **UNMAPPED** | — |

---

## 4. Scientific Takeaways & Path to >95% Accuracy at 2×–3× Compression

1. **Why Signal $\ell_2$ Alone Misleads on Dorado:** Comparing `fir_lowpass + ResCNN [COLA]` (`16.79 dB`) vs. `fir_lowpass + TV-FISTA + NS-Dither [COLA]` (`16.16 dB`) at $q=3$ on `hac@v4.1.0` proves that **+0.63 dB higher $\ell_2$ SNR still loses by −8.97 percentage points on true Cliveome genomic identity** (`72.65%` vs. `81.62%`). MSE-trained CNNs and $D_2$-penalized smoothers slightly round $k$-mer step transitions, causing Dorado's stay/move decoder to insert +11%–20% spurious bases. Pure $D_1$ Total Variation restores crisp step edges, and **Nullspace High-Pass Pore-Noise Dither** ([`apply_nullspace_hp_dither`](../../src/ncs/experiments/validate_basecalling.py#L57)) restores the exact missing out-of-band pore noise texture (`σ_HF ≈ 1.4 pA`) expected by Dorado's conv1–conv3 stem.
2. **Passive ONT-ASIC Compatibility Confirmed:** Passive causal 4th-order analog Bessel LPF + decimation (`bessel_lpf_o4 + TV-FISTA + NS-Dither`) tracks ideal FIR within **0.62 pp at $2\times$** (`87.35%` vs `87.97%`) and **1.78 pp at $3\times$** (`79.20%` vs `80.98%`) with **100% genomic mappability** at both rates.
3. **Why Dorado Front-End Fine-Tuning Is the Next Big Leap:**
   - Without retraining Dorado, `fir_lowpass + TV-FISTA + NS-Dither` already delivers **92.54% true Cliveome identity (93.93% gc)** at $2\times$ compression and **100% mappable 81.62% identity (85.35% gc)** at $3\times$ compression — proving that the underlying DNA sequence information is **genuinely preserved** in the compressed analog measurements!
   - The remaining 5 pp ($2\times$) and 16 pp ($3\times$) gap to unmodified `hac@v4.1.0` (`97.67%`) comes from forcing a *frozen* 4 kHz basecaller to parse reconstructed signals with missing high-frequency transition jitter.
   - Fine-tuning Dorado's / Bonito's first 2–3 convolutional layers directly on the $2\times$ or $3\times$ `fir_lowpass` / `bessel_lpf_o4` measurement stream (adjusting the conv3 stride from 5/6 down to 2/3 so the LSTM sees the exact same temporal frame rate!) eliminates reconstruction entirely, removes domain shift, and should close most of that remaining gap toward full-rate Q17–Q20 accuracy.
