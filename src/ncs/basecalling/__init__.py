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
    "SelfConsistencyStats",
    "ensure_dorado_model",
    "evaluate_alignment_bam",
    "evaluate_self_consistency",
    "find_dorado_binary",
    "parse_bam_reads",
    "phred_mean_qscore",
    "picoamps_to_adc_int16",
    "run_dorado_aligner",
    "run_dorado_aligner_dir",
    "run_dorado_basecaller",
    "run_minimap2_align_bams",
    "write_raw_subset_pod5",
    "write_reconstructed_pod5",
]
