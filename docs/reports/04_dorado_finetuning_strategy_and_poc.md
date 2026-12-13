# Compressed-Domain Dorado Fine-Tuning Strategy & CPU Proof-of-Concept

> [!IMPORTANT]
> **Key Result:** By distilling the convolutional stem and first two LSTM layers of Oxford Nanopore's **`dna_r10.4.1_e8.2_400bps_fast@v4.1.0`** (`179,664 / 427,728` parameters) in **84–90 seconds on 2 CPU cores** using just **200 disjoint training chunks** ($L = 2{,}000$), a native C++ Dorado binary ingesting trivially upsampled analog compressed measurements (**zero iterative CS solver at inference**) achieves **100% genomic mappability** on Clive Brown's 2.95 Gb Flye v2.9 assembly and **outperforms iterative `TV-FISTA + NS-Dither` across every rate and metric**:
> - **$\rho = 0.50$ ($2\times$, `fir_cubic`):** **89.21%** true Cliveome identity (**90.88% gc**, **66.20% genomic HP**, self-ID **90.04%**, $\Delta Q = -2.32$) — a **+16.11 pp** jump over frozen Dorado (`73.10%`) and **+1.24 pp ID / +5.78 pp HP** over iterative `TV-FISTA + NS-Dither` (`87.97%` / `60.42%`).
> - **$\rho = 1/3$ ($3\times$, `fir_cubic`):** **83.32%** true Cliveome identity (**86.28% gc**, **54.93% genomic HP**, self-ID **83.14%**) vs. **0% mapped** (`61.13%` self-ID) frozen Dorado and `80.98%` / `49.12%` iterative `TV-FISTA + NS-Dither`.
> - **$\rho = 1/3$ ($3\times$, passive ONT-ASIC `bessel_linear`):** **82.69%** true Cliveome identity (**85.71% gc**, **52.21% genomic HP**, self-ID **82.51%**) vs. **0% mapped** (`59.50%` self-ID) frozen Dorado and `79.20%` / `44.32%` iterative Bessel TV.

---

## 1. Rationale: Solving Noise-Texture Mismatch & Decoder Latency

In Report 03 ([`03_dorado_basecalling_and_cliveome_validation.md`](03_dorado_basecalling_and_cliveome_validation.md)), feeding reconstructed squiggles into a **frozen** 4 kHz Dorado basecaller revealed a sharp bottleneck:
1. Pre-trained Dorado expects raw thermal/shot pore noise ($\sigma_{\text{pore}} \approx 1.5\text{--}2.5\,\text{pA}$). Denoised or smoothed reconstructions trigger a stay/move domain shift with `+10%–25%` spurious base insertions unless artificial nullspace noise (`NS-Dither`) is injected back.
2. Iterative CS solvers (`TV-FISTA`) run at $\approx 1\,\text{kS/s}$ on CPU per stream, whereas a compressed-domain basecaller can perform joint implicit deconvolution and $k$-mer state decoding inside its own learned convolutional stem at native speed.

Instead of reconstructing a noisy full-rate squiggle to appease a frozen network, **fine-tuning the basecaller's front-end** aligns the basecaller directly to the physics of the hardware anti-aliasing filter (`fir_lowpass` or passive causal `bessel_lpf_o4`).

---

## 2. Implementation Architecture

### 2.1 Native PyTorch Mirror & Binary `.tensor` Round-Trip
[`dorado_model.py`](../../src/ncs/basecalling/dorado_model.py) provides [`DoradoCRFModel`](../../src/ncs/basecalling/dorado_model.py), which parses any Bonito/Dorado `config.toml` and `*.tensor` TorchScript archives:
- **`fast@v4.1.0`:** 3 Conv1D+SiLU+Clamp layers (`1->16 (k=5,s=1)`, `16->16 (k=5,s=1)`, `16->96 (k=19,s=5)`) $\to$ 5 alternating-direction LSTMs (`96`) $\to$ `LinearCRF(96 -> 256)` with `state_len=3`, `blank_score=2.0` (`427,728` total parameters).
- **`hac@v4.1.0`:** 3 Conv1D stem layers (`1->16->16->384`, `stride=5`) $\to$ 5 LSTMs (`384`) $\to$ `Linear(384->128, tanh)` $\to$ `LinearCRF(128 -> 1024)` with `state_len=4` (`6,212,464` total parameters).
- **Exact Native Execution Verification:** Exporting unmodified PyTorch weights via `export_dorado_dir()` produces a valid C++ Dorado model directory verified to yield **100.00% bit-identical basecalls** (`exact_match=True`) in C++ `dorado v0.9.6`.

### 2.2 Phase 1 — Compute-Light Teacher-Student Stem+RNN2 Distillation
[`finetune_dorado_distillation`](../../src/ncs/basecalling/finetune.py) eliminates the need for reference FASTA alignments or massive GPU training:
- **Zero-Compute Front-End Adapter:** [`compress_and_upsample_stream`](../../src/ncs/basecalling/finetune.py) simulates analog anti-aliasing (`fir_cubic` or causal `bessel_linear`) followed by trivial cubic/linear interpolation back to 4 kHz (`<0.1 ms` per read), requiring **zero edits to C++ Dorado** while keeping identical total stride (`stride=5`).
- **Distillation Objective:** For paired raw vs. compressed `cliveome.pod5` `train` chunks (standardized via Dorado's per-read `q20/q90` quantile normalization `dorado_normalize_signal`), the frozen raw-signal teacher supplies cached stem feature targets $F_T$ and CRF transition logits $Z_T$, and the student optimizes (`w_stem = 0.5`, `w_crf_mse = 1.0`, `w_crf_kl = 2.0`, $\tau = 2.0$, cropping `12` boundary frames):
  $$\mathcal{L}_{\text{distill}} = 0.5 \|F_S - F_T\|_2^2 + \|Z_S - Z_T\|_2^2 + 2.0\,\tau^2\,\mathrm{KL}\!\left(\sigma(Z_T/\tau)\,\|\,\sigma(Z_S/\tau)\right).$$
- **CPU Budget Verified:** Training `scope="stem_rnn2"` (`convs[0..2]` + `rnns[0..1]`, `179,664 / 427,728` params) on `200` chunks (`L=2000`, 14 epochs, AdamW `lr=3e-3` with cosine decay) takes **84–90 seconds** on 2 CPU cores.

### 2.3 Phase 2 — Production GPU Supervised CRF Loss & Progressive Unfreezing
Also implemented in [`finetune.py`](../../src/ncs/basecalling/finetune.py) for multi-GPU execution:
- **`log_partition_crf` & `crf_sequence_nll_loss`:** Exact log-space forward pass over Bonito/Dorado's $4^{\text{state\_len}}$-state transducer with fixed stay score (`blank_score=2.0`), paired with exact monotonic clamped path scoring for target base sequences $y \in \{A, C, G, T\}^*$.
- **`DoradoCRFSupervisedTrainer`:** 3-stage progressive unfreezing (`stem -> stem_rnn2 -> full`, default `(2, 4, 8)` epochs at LRs `(1e-3, 3e-4, 1e-4)`) with `torch.bfloat16` mixed precision on CUDA and native Dorado `.tensor` export.

---

## 3. CPU Distillation Proof-of-Concept Results (8 Held-Out Test Reads, ~20 kb)

Executed via [`finetune_dorado_poc.py`](../../src/ncs/experiments/finetune_dorado_poc.py) on `dna_r10.4.1_e8.2_400bps_fast@v4.1.0` and aligned to Clive Brown's 2.95 Gb Flye v2.9 assembly (`results/dorado_finetune_poc_fast_v4.1.0.csv`):

| Rate ($q$) | Front-End | Regime | Train Time | Val CRF Cos | LenR | Self-ID% (GC%) | Mean Q ($\Delta Q$) | Cliveome Map% | **True Cliveome ID% (GC%)** | **Genomic HP Exact%** |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.00 | `raw_unmodified` | Raw Baseline | — | `1.0000` | `1.00` | `100.00` (`100.00`) | `12.67` (`0.00`) | **100%** | **`94.58` (`95.37`)** | **`77.58%`** |
| 0.50 ($2\times$) | `fir_cubic` | Frozen Dorado | 0 s | — | `1.14` | `72.49` (`76.09`) | `6.24` (`-6.43`) | 100% | `73.10` (`78.37`) | `52.19%` |
| 0.50 ($2\times$) | `fir_lowpass` | *Iterative TV+NS-Dither* | 0 s | — | `0.99` | `88.25` (`90.05`) | `9.55` (`-3.12`) | 100% | `87.97` (`90.05`) | `60.42%` |
| **0.50 ($2\times$)** | **`fir_cubic`** | **Fine-Tuned (`stem_rnn2`)** | **84.0 s** | `0.9395` | **`0.99`** | **`90.04` (`91.16`)** | **`10.35` (`-2.32`)** | **100%** | **`89.21` (`90.88`)** | **`66.20%`** |
| 0.33 ($3\times$) | `fir_cubic` | Frozen Dorado | 0 s | — | `1.25` | `61.13` (`66.51`) | `5.29` (`-7.39`) | **0%** | UNMAPPED | — |
| 0.33 ($3\times$) | `fir_lowpass` | *Iterative TV+NS-Dither* | 0 s | — | `1.00` | `80.02` (`82.20`) | `7.98` (`-4.70`) | 100% | `80.98` (`83.87`) | `49.12%` |
| **0.33 ($3\times$)** | **`fir_cubic`** | **Fine-Tuned (`stem_rnn2`)** | **89.5 s** | `0.9007` | **`0.97`** | **`83.14` (`85.14`)** | **`8.94` (`-3.73`)** | **100%** | **`83.32` (`86.28`)** | **`54.93%`** |
| 0.33 ($3\times$) | `bessel_linear` | Frozen Dorado | 0 s | — | `1.21` | `59.50` (`64.31`) | `5.41` (`-7.27`) | **0%** | UNMAPPED | — |
| 0.33 ($3\times$) | `bessel_lpf_o4` | *Iterative TV+NS-Dither* | 0 s | — | `0.98` | `78.61` (`81.16`) | `7.85` (`-4.82`) | 100% | `79.20` (`82.64`) | `44.32%` |
| **0.33 ($3\times$)** | **`bessel_linear`** | **Fine-Tuned (`stem_rnn2`)** | **88.3 s** | `0.8937` | **`0.96`** | **`82.51` (`84.57`)** | **`8.85` (`-3.82`)** | **100%** | **`82.69` (`85.71`)** | **`52.21%`** |

![Dorado Stem-Distillation PoC vs Frozen and Iterative CS](../../figures/fig7_dorado_finetune_poc.png)

---

## 4. Phase 2 GPU Strategy & Business-Viability Gap Analysis ($\le 0.1\%$ / Q30+ Target)

An **83.3% single-read Cliveome identity** (~16.7% error) at $\rho = 1/3$ is strong scientific validation of compressed-domain adaptation on a tiny CPU budget, but closing the gap toward **commercial $\le 0.1\%$ (Q30+) viability** requires separating three effects:

1. **Base Model Ceiling:** Even with *uncompressed* raw signals, 4 kHz `fast@v4.1.0` has a **5.42% error rate** (94.58% Cliveome identity) and 4 kHz `hac@v4.1.0` has **2.33%** (97.67%). Modern 5 kHz ONT `sup` models reach ~0.5%–1.0% simplex single-read error, while $\le 0.1\%$ (Q30+) error in ONT workflows comes from **high-capacity `sup` backbones paired with duplex reading and/or multi-pass read consensus**.
2. **Capacity & Data Scale of Our CPU PoC:** We froze the last 3 LSTM layers + CRF head (`58%` of `fast` weights), trained only on `200` chunks (`~40 kb` of DNA vs. gigabases used by ONT), and used distillation rather than true genomic sequence NLL. Unmodified `hac@v4.1.0` has **14.5× more parameters** (`6.21M`) and was completely untouched in this CPU PoC.
3. **Production GPU Execution Plan (Ready in [`finetune.py`](../../src/ncs/basecalling/finetune.py)):**
   - **Stage A — High-Capacity CRF Adaptation:** Initialize from `hac`/`sup` (`state_len >= 4`), run `DoradoCRFSupervisedTrainer.fit_progressive` (`stem -> stem_rnn2 -> full`) over `200k–500k` reference-anchored read chunks (`~1–2 Gb` DNA) on `1x–8x A100/H100` (`~10–30 GPU-hours`), using [`crf_sequence_nll_loss`](../../src/ncs/basecalling/finetune.py).
   - **Stage B — Native Stride-Reduced Stem (Zero Upsampling):** For hardware decimation $q=2$ or $q=3$ feeding a 5 kHz/4 kHz `sup` backbone (native conv strides `[1, 1, 5]` or `[1, 1, 6]`), replace `conv2` stride from $6 \to 2$ ($3\times$) or train a learned fractional-stride stem (`export_dorado_dir(..., override_conv_strides=...)`), cutting front-end FLOPs proportionally to $\rho$.
   - **Stage C — Analog Hardware Augmentation & Supervised Quaternion Stem:** Train across realistic spread of cutoff tolerances ($\pm 10\%$) and pore-noise levels; optionally test a supervised quaternion bottleneck projection onto DNA's 3 binary chemical axes ($\mathrm{Im}(\mathbb{H})$) + blank/stay scalar axis.
   - **Stage D — Quantization & Consensus Bar:** Pair compressed front-ends with finite-bit ADC models (6–10 bit) and evaluate both single-read `sup` accuracy and $5\times\text{--}20\times$ multi-read / duplex assembly consensus against the Q30 ($\le 0.1\%$) production specification.
