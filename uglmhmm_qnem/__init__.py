"""
uglmhmm_qnem: Numba-accelerated Unbalanced GLM-HMM with exact analytical
Fisher-score gradients, 1/N-scaled Safeguarded U-QNEM, Monotone SQUAREM,
entity-clustered Sandwich SEs, and causal quantile pseudo-residuals.
"""

from .data import FlatPanelData, PanelDataset, PanelSequence
from .diagnostics import (
    adjusted_rand_index,
    benchmark_solvers,
    bspline_basis,
    causal_out_of_sample_metrics,
    quantile_pseudo_residuals,
    sandwich_covariance,
    state_recovery_metrics,
)
from .families import (
    BinomialFamily,
    ExponentialFamily,
    GammaFamily,
    GaussianFamily,
    InverseGaussianFamily,
    NegativeBinomialFamily,
    PoissonFamily,
    TweedieFamily,
    get_family,
)
from .kernels import (
    HAS_NUMBA,
    backend_info,
    batch_filter_predict_log,
    batch_forward_backward_log,
    batch_viterbi_log,
    tweedie_dunn_smyth_log_and_dlogphi,
)
from .models import (
    FastAutoregressiveUGLMHMM,
    FastHeterogeneousUGLMHMM,
    FastHomogeneousUGLMHMM,
    FastUnbalancedGLMHMM,
)
from .parameterization import ModelParams, ModelSpec, ParameterEngine
from .simulation import generate_scenario, sample_emission, simulate_panel
from .solvers import SolverResult, solve_qnem, solve_squarem, solve_uem

__version__ = "0.2.0"

__all__ = [
    "PanelSequence",
    "PanelDataset",
    "FlatPanelData",
    "ExponentialFamily",
    "PoissonFamily",
    "NegativeBinomialFamily",
    "BinomialFamily",
    "GaussianFamily",
    "GammaFamily",
    "InverseGaussianFamily",
    "TweedieFamily",
    "get_family",
    "HAS_NUMBA",
    "backend_info",
    "batch_forward_backward_log",
    "batch_viterbi_log",
    "batch_filter_predict_log",
    "tweedie_dunn_smyth_log_and_dlogphi",
    "ModelSpec",
    "ModelParams",
    "ParameterEngine",
    "SolverResult",
    "solve_uem",
    "solve_squarem",
    "solve_qnem",
    "FastUnbalancedGLMHMM",
    "FastHomogeneousUGLMHMM",
    "FastHeterogeneousUGLMHMM",
    "FastAutoregressiveUGLMHMM",
    "sample_emission",
    "simulate_panel",
    "generate_scenario",
    "bspline_basis",
    "adjusted_rand_index",
    "state_recovery_metrics",
    "causal_out_of_sample_metrics",
    "sandwich_covariance",
    "quantile_pseudo_residuals",
    "benchmark_solvers",
]
