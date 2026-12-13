"""Core linear algebra, metrics, and coherence diagnostics."""

from ncs.core.diagnostics import (
    babel_function,
    column_mutual_coherence,
    column_norm_stats,
    empirical_isometry,
    local_coherence_matrix,
    transform_coherence,
    welch_lower_bound,
)
from ncs.core.metrics import (
    ReconstructionMetrics,
    ac_rel_l2_error,
    centered_rel_l2_error,
    evaluate_reconstruction,
    pearson_corr,
    rel_l2_error,
    snr_db,
)
from ncs.core.operators import LinearOperator, from_matrix, identity_operator, stack_operators

__all__ = [
    "LinearOperator",
    "ReconstructionMetrics",
    "ac_rel_l2_error",
    "babel_function",
    "centered_rel_l2_error",
    "column_mutual_coherence",
    "column_norm_stats",
    "empirical_isometry",
    "evaluate_reconstruction",
    "from_matrix",
    "identity_operator",
    "local_coherence_matrix",
    "pearson_corr",
    "rel_l2_error",
    "snr_db",
    "stack_operators",
    "transform_coherence",
    "welch_lower_bound",
]
