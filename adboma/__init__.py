"""AD-BOMA: Amplitude-Dependent Bayesian Operational Modal Analysis.

Core anonymized library and synthetic benchmark suite accompanying:

    Jun Hu and Heung-fai Lam. Amplitude-Dependent Bayesian Operational Modal
    Analysis for tall buildings under typhoon excitation: Field evidence and
    identifiability limits. Mechanical Systems and Signal Processing 263
    (2027) 115163. DOI: 10.1016/j.ymssp.2026.115163
"""

from adboma.closely_spaced import (
    SyntheticTowerGroundTruth,
    compute_bic,
    fit_closely_spaced_modes,
    generate_spectral_matrix,
    joint_amplitude_fit,
    log_linear_damp,
    multi_lorentzian,
    power_law_freq,
    sdof_transfer,
)
from adboma.damage import (
    DamageBenchmarkResult,
    run_damage_detection_benchmark,
    synthetic_typhoon_amplitudes,
)
from adboma.identifiability import (
    FisherIdentifiabilityReport,
    empirical_staleness,
    fisher_alpha_gamma_analysis,
    posterior_contraction_ratio,
    staleness_linear_bound,
)
from adboma.models import (
    AmplitudeModelA,
    AmplitudeModelB,
    AmplitudeModelC,
    FreqDomainLikelihood,
    ModalBand,
    WindowCache,
    compute_frf_squared,
)
from adboma.sat_mcmc import AffineCouplingLayer, LatentHMC, RealNVPFlow

__all__ = [
    "AmplitudeModelA",
    "AmplitudeModelB",
    "AmplitudeModelC",
    "ModalBand",
    "WindowCache",
    "FreqDomainLikelihood",
    "compute_frf_squared",
    "SyntheticTowerGroundTruth",
    "sdof_transfer",
    "generate_spectral_matrix",
    "multi_lorentzian",
    "fit_closely_spaced_modes",
    "joint_amplitude_fit",
    "power_law_freq",
    "log_linear_damp",
    "compute_bic",
    "FisherIdentifiabilityReport",
    "fisher_alpha_gamma_analysis",
    "posterior_contraction_ratio",
    "empirical_staleness",
    "staleness_linear_bound",
    "DamageBenchmarkResult",
    "synthetic_typhoon_amplitudes",
    "run_damage_detection_benchmark",
    "AffineCouplingLayer",
    "RealNVPFlow",
    "LatentHMC",
]
