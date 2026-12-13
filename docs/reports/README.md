# NCS v2 Research Reports & Artifact Archive

All milestone research reports, experimental tables, figures, and formal proofs are archived permanently inside the repository on branch `revamp/v2` so they can be compiled directly into a publication:

## Milestone Reports (`docs/reports/`)

1. [**`01_problem_formulation_and_plan.md`**](01_problem_formulation_and_plan.md) — Mathematical problem formulation, legacy v1 bug audit, and 8-step clean-slate revamp plan.
2. [**`02_v2_revamp_transforms_solvers_lean4_report.md`**](02_v2_revamp_transforms_solvers_lean4_report.md) — Full signal-domain study: `cliveome.pod5` physics, 31-transform & Quaternion survey, 19-solver showdown, 5-rate held-out test benchmark, full arbitrary-length COLA read validation, and 38-lemma Lean 4 formalization inventory.
3. [**`03_dorado_basecalling_and_cliveome_validation.md`**](03_dorado_basecalling_and_cliveome_validation.md) — End-to-end Oxford Nanopore Dorado (`fast@v4.1.0` & `hac@v4.1.0`) basecalling and Clive Brown Flye v2.9 genomic alignment validation, including the biological mappability cliff and Nullspace Pore-Noise Dither discovery.
4. [**`04_dorado_finetuning_strategy_and_poc.md`**](04_dorado_finetuning_strategy_and_poc.md) — Compressed-domain Dorado stem fine-tuning architecture, Phase 1 CPU distillation proof-of-concept results, and Phase 2 multi-GPU roadmap toward <0.1% error rate (Q30+).

## Consolidated Study Manuscript (`research/`)

- [**`research/Nanopore_Compressed_Sensing_v2.md`**](../../research/Nanopore_Compressed_Sensing_v2.md) — Succinct, updated Markdown revision of `research/Nanopore_Compressed_Sensing.pdf` synthesizing rationale, mathematical methods, Lean 4 proofs, empirical signal + basecalling results, business-viability gap analysis, and compressed-domain basecaller strategy.

## Supporting Machine-Readable Data & Visuals

- **Benchmark CSVs:** [`results/`](../../results/) (`transform_compressibility_survey.csv`, `transform_coherence_survey.csv`, `stage5a_solver_showdown.csv`, `stage5a_encoder_transform_matrix.csv`, `master_multirate_test_benchmark.csv`, `full_read_validation.csv`, `basecalling_validation_fast_v4.1.0.csv`, `basecalling_validation_hac_v4.1.0.csv`, `dorado_finetune_poc_fast_v4.1.0.csv`).
- **Publication Figures:** [`figures/`](../../figures/) (`fig1_transform_pareto.png` through `fig6_dorado_basecalling_validation.png`).
- **Machine-Checked Lean 4 Proofs:** [`formal/NcsFormal/`](../../formal/NcsFormal/).
