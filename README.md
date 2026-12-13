# Nanopore Compressive Sensing (NCS v2)

Ground-up mathematical, algorithmic, and Lean 4 formal revamp of compressed sensing for Oxford Nanopore Technologies (ONT) ionic-current ("squiggle") sequencing data.

## Highlights

- **Leak-free streaming data pipeline** (`ncs.data`): streams `data/raw/cliveome.pod5` directly (4,000 reads, 4,000 Hz, calibrated picoamps) with deterministic read-level `train / val / test` splits and exact zero-overhead 50%-overlap COLA Hann full-read stitching for arbitrary non-power-of-two read lengths.
- **Matrix-free linear operator algebra & diagnostics** (`ncs.core`): exact adjoint verification, support-restricted LSQR, mutual coherence, Babel function, Welch bound, local coherence, and raw + centered (AC) relative $\ell_2$ metrics.
- **Direction 1 — Encoders** (`ncs.encoders`):
  - *Analog-feasible*: uniform $q$-decimation, jittered subsampling, switched-capacitor integrate-and-dump, short analog FIR (low-pass & Romberg random $\pm 1$) + decimation, passive causal analog Bessel LPF + decimation, true Tropp Random Demodulator (boxcar & leaky RC), uniform & importance-weighted multilevel $O(n\log n)$ sequency FWHT.
  - *Jointly optimized*: learned analog FIR + decimation, jointly trained continuous and $\pm 1$ binary block sensing matrices + dictionaries (unrolled ISTA + Gram coherence regularization).
  - *Neural*: analog-frontend 1-D Residual CNN decoders and end-to-end 1-D Convolutional Autoencoders.
  - *Baselines*: dense Gaussian, Rademacher, real-DOF Fourier, and DCT encoders.
- **Direction 2 — Transforms, Frames & Sparsity Models** (`ncs.transforms`, `ncs.sparsity`):
  - Orthogonal DWTs, DCT-II, DST-II, Real-DOF Fourier, $O(n\log n)$ sequency FWHT, corpus-optimal non-oracle Wavelet Packets, biorthogonal DWTs (with exact dual adjoints), undecimated SWT Parseval frames, Dual-Tree wavelet frames, 50%-overlap Lapped DCT Gabor frames, multi-basis unions, empirical Karhunen-Loève bases, overcomplete learned dictionaries, Total Variation ($D_1$, $D_2$, Hybrid $D_1 + \beta D_2$), and **Quaternion transforms** (strictly orthogonal $\mathbb{S}^3$-learned Q-MROT and 4-phase Quaternion Wavelet Parseval Frame).
  - Vectorized $O(nk)$ exact Cartis-Thompson tree projection, sparsity-in-levels, group sparsity, and Condat's exact $O(n)$ 1-D TV proximal denoiser.
- **Full Reconstruction Solver Suite** (`ncs.solvers`):
  - Greedy & model-based: OMP, Tree-OMP (La & Do), Normalized/Model-IHT, Normalized/Model-HTP, Matrix-free CoSaMP / Tree-CoSaMP / Levels-CoSaMP.
  - Convex & Analysis: FISTA-$\ell_1$, Multilevel Weighted-$\ell_1$, Group-$\ell_{2,1}$, Iteratively Reweighted $\ell_1$ (IRLS), Exact-Prox TV-FISTA, Chambolle-Pock PDHG (penalized & constrained Analysis-BPDN), and linear Tikhonov smoothing baselines.
  - Message passing & Plug-and-Play: D-AMP (Monte-Carlo Onsager divergence) and matrix-free PnP-ADMM.
- **Dorado Basecalling, Cliveome Validation & Fine-Tuning** (`ncs.basecalling`):
  - Bit-exact `int16` `.pod5` round-trip writer, Dorado `v0.9.6` wrapper (`fast@v4.1.0` & `hac@v4.1.0`), single-pass low-RAM `minimap2 --eqx` alignment against Clive Brown's 2.95 Gb Flye v2.9 Cliveome assembly, Data-Consistent Nullspace Pore-Noise Dither (`NS-Dither`), and exact PyTorch [`DoradoCRFModel`](src/ncs/basecalling/dorado_model.py) + Phase 1 distillation / Phase 2 GPU CRF fine-tuning ([`finetune.py`](src/ncs/basecalling/finetune.py)) with `.tensor` export back into C++ Dorado.
- **Machine-Checked Lean 4 Formalization** (`formal/`):
  - Zero-`sorry` Lean 4.16.0 / Mathlib proofs covering adjoint identities, Parseval tight frames, unbiased multilevel isometry, COLA Hann partition of unity, Coherence $\implies$ RIP $\implies$ NSP $\implies \ell_1$ exact recovery, the Uniform $q$-Decimation Blind-Spot Theorem, Hamilton Quaternion Cayley-Klein $SO(4)$ & Q-MROT butterfly orthogonality, 1-D TV global strong-convexity KKT optimality, Analysis-TV exact recovery via Strict TV-NSP, analog FIR DC sensitivity, Hybrid $D_2$ affine-ramp kernel, and 4-phase Quaternion Wavelet Parseval tight frame.
- **Study Manuscript & Archived Reports**:
  - Updated consolidated study: [`research/Nanopore_Compressed_Sensing_v2.md`](research/Nanopore_Compressed_Sensing_v2.md)
  - Milestone reports & tables index: [`docs/reports/README.md`](docs/reports/README.md)

## Usage

```bash
# Install environment (Python 3.12 + uv)
uv sync

# Run full test suite
uv run pytest

# Run reproducible benchmarks (requires data/raw/cliveome.pod5)
uv run python -m ncs.experiments.bench_transforms
uv run python -m ncs.experiments.bench_reconstruction --part 5a1
uv run python -m ncs.experiments.bench_reconstruction --part 5a2
uv run python -m ncs.experiments.bench_master_multirate --rates 0.15 0.20 0.25 0.3333333 0.50
uv run python -m ncs.experiments.validate_full_reads
uv run python -m ncs.experiments.generate_figures

# Run Dorado basecalling + Cliveome genomic alignment validation (requires Dorado v0.9.6 + minimap2)
uv run python -m ncs.experiments.validate_basecalling --n-reads 8
uv run python -m ncs.experiments.validate_basecalling --n-reads 4 --hac-finalists
uv run python -m ncs.experiments.finetune_dorado_poc --n-reads 8
uv run python -m ncs.experiments.generate_basecalling_figures

# Verify all Lean 4 machine-checked proofs
cd formal && lake build
```
