"""Analog-feasible, baseline, jointly-optimized, and neural encoders."""

from ncs.encoders.analog import (
    Encoder,
    make_analog_bessel_decimation,
    make_analog_fir_decimation,
    make_hadamard_encoder,
    make_hadamard_multilevel_encoder,
    make_integrate_and_dump,
    make_jittered_subsampling,
    make_random_demodulator,
    make_uniform_decimation,
)
from ncs.encoders.baselines import (
    make_dct_encoder,
    make_fourier_real_encoder,
    make_gaussian_encoder,
    make_rademacher_encoder,
)
from ncs.encoders.joint_opt import (
    JointOptResult,
    fit_joint_block_sensing_and_basis,
    fit_learned_analog_fir,
)
from ncs.encoders.neural import (
    Conv1DAutoencoderNet,
    ResidualRefinementCNN,
    TrainedNeuralModel,
    fit_analog_frontend_cnn_decoder,
    fit_conv1d_autoencoder,
)

__all__ = [
    "Conv1DAutoencoderNet",
    "Encoder",
    "JointOptResult",
    "ResidualRefinementCNN",
    "TrainedNeuralModel",
    "fit_analog_frontend_cnn_decoder",
    "fit_conv1d_autoencoder",
    "fit_joint_block_sensing_and_basis",
    "fit_learned_analog_fir",
    "make_analog_bessel_decimation",
    "make_analog_fir_decimation",
    "make_dct_encoder",
    "make_fourier_real_encoder",
    "make_gaussian_encoder",
    "make_hadamard_encoder",
    "make_hadamard_multilevel_encoder",
    "make_integrate_and_dump",
    "make_jittered_subsampling",
    "make_rademacher_encoder",
    "make_random_demodulator",
    "make_uniform_decimation",
]
