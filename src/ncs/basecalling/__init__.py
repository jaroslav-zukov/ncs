"""Dorado basecalling integration, POD5 round-trip I/O, and alignment evaluation."""

from ncs.basecalling.dorado import (
    BasecalledRead,
    ensure_dorado_model,
    find_dorado_binary,
    parse_bam_reads,
    run_dorado_aligner,
    run_dorado_aligner_dir,
    run_dorado_basecaller,
    run_minimap2_align_bams,
)
from ncs.basecalling.dorado_model import (
    DoradoCRFModel,
    DoradoModelSpec,
    dorado_normalize_signal,
    load_dorado_tensor,
    save_dorado_tensor,
)
from ncs.basecalling.finetune import (
    DistillationConfig,
    DistillationResult,
    DoradoCRFSupervisedTrainer,
    SupervisedFineTuneConfig,
    compress_and_upsample_stream,
    crf_sequence_nll_loss,
    finetune_dorado_distillation,
    log_partition_crf,
)
from ncs.basecalling.metrics import (
    AlignmentStats,
    SelfConsistencyStats,
    evaluate_alignment_bam,
    evaluate_self_consistency,
    phred_mean_qscore,
)
from ncs.basecalling.pod5_io import (
    picoamps_to_adc_int16,
    write_raw_subset_pod5,
    write_reconstructed_pod5,
)

__all__ = [
    "AlignmentStats",
    "BasecalledRead",
    "DistillationConfig",
    "DistillationResult",
    "DoradoCRFModel",
    "DoradoCRFSupervisedTrainer",
    "DoradoModelSpec",
    "SelfConsistencyStats",
    "SupervisedFineTuneConfig",
    "compress_and_upsample_stream",
    "crf_sequence_nll_loss",
    "dorado_normalize_signal",
    "ensure_dorado_model",
    "evaluate_alignment_bam",
    "evaluate_self_consistency",
    "find_dorado_binary",
    "finetune_dorado_distillation",
    "load_dorado_tensor",
    "log_partition_crf",
    "parse_bam_reads",
    "phred_mean_qscore",
    "picoamps_to_adc_int16",
    "run_dorado_aligner",
    "run_dorado_aligner_dir",
    "run_dorado_basecaller",
    "run_minimap2_align_bams",
    "save_dorado_tensor",
    "write_raw_subset_pod5",
    "write_reconstructed_pod5",
]
