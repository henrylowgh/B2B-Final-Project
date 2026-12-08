"""CPU & GPU Accelerated HMM Suite for tMAVEN (Verma et al., Biophysical Journal 2024)."""

__version__ = "0.2.0"

from .baselines import (
    HMMResult,
    baseline_consensus_vb_hmm,
    baseline_vmp_hhmm,
    default_consensus_priors,
    init_consensus_params,
    init_hhmm_2level,
    flatten_hhmm_params,
    orig_forward_backward,
    orig_viterbi,
)
from .math_utils import gen_mc_acf_fast, gen_mc_acf_orig, steady_state
from .simulate import simulate_hom, simulate_hetstat, simulate_hetdyn, true_acf
from .consensus_cpu import consensus_vb_hmm_cpu, viterbi_batch_cpu
from .composite_cpu import composite_vb_hmm_cpu
from .hhmm_cpu import vmp_hhmm_cpu
from .eb_cpu import eb_hmm_cpu
from .gpu_cuda import (
    has_cuda_gpu,
    consensus_vb_hmm_cuda,
    vmp_hhmm_cuda,
    viterbi_batch_cuda,
)
from .auto import (
    consensus_vb_hmm_ragged_cpu,
    select_optimal_backend,
    fit_consensus_hmm,
    fit_hhmm,
    decode_viterbi,
)

__all__ = [
    "__version__",
    "HMMResult",
    "fit_consensus_hmm",
    "fit_hhmm",
    "decode_viterbi",
    "select_optimal_backend",
    "consensus_vb_hmm_cpu",
    "consensus_vb_hmm_ragged_cpu",
    "composite_vb_hmm_cpu",
    "vmp_hhmm_cpu",
    "eb_hmm_cpu",
    "viterbi_batch_cpu",
    "has_cuda_gpu",
    "consensus_vb_hmm_cuda",
    "vmp_hhmm_cuda",
    "viterbi_batch_cuda",
    "baseline_consensus_vb_hmm",
    "baseline_vmp_hhmm",
    "default_consensus_priors",
    "init_consensus_params",
    "init_hhmm_2level",
    "flatten_hhmm_params",
    "orig_forward_backward",
    "orig_viterbi",
    "gen_mc_acf_fast",
    "gen_mc_acf_orig",
    "steady_state",
    "simulate_hom",
    "simulate_hetstat",
    "simulate_hetdyn",
    "true_acf",
]
