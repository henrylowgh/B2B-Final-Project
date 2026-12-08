"""Fit a shared two-state transition matrix with fixed Gaussian or contaminated emissions"""

import numpy as np

from .inference import forward_backward, viterbi

# constants used for both the standard Gaussian and robust Gaussian-mixture emission models
MEANS = np.array([0.0, 1.0])
CLEAN_SD = 1 / 9
BROAD_SD = 9 * CLEAN_SD
INITIAL = np.array([0.6, 0.4])
START_TRANSITION = np.array([[0.9, 0.1], [0.1, 0.9]])
START_EPSILON = 0.01
MAX_UPDATES = 200
TOL_PER_FRAME = 1e-9


def gaussian_log_density(x, sd):
    """Log density for each molecule, frame, and possible fluorescence state."""
    residual = (x[:, :, None] - MEANS) / sd
    return -np.log(sd * np.sqrt(2 * np.pi)) - 0.5 * residual**2


def emission_terms(clean, broad, epsilon):
    """Log emission density and probability of a broad observation given each state."""
    if epsilon == 0:
        return clean, None
    if epsilon == 1:
        return broad, np.ones_like(broad)
    log_broad = np.log(epsilon) + broad
    log_emission = np.logaddexp(np.log1p(-epsilon) + clean, log_broad)
    return log_emission, np.exp(log_broad - log_emission)


def fit(x, robust):
    """Fit from fluorescence alone, then decode each molecule at the converged parameters."""
    clean = gaussian_log_density(x, CLEAN_SD)
    broad = gaussian_log_density(x, BROAD_SD) if robust else None
    transition = START_TRANSITION.copy()
    epsilon = START_EPSILON if robust else 0.0
    previous = -np.inf

    for updates in range(MAX_UPDATES + 1):
        log_emission, prob_broad = emission_terms(clean, broad, epsilon)
        posterior, counts, likelihood = forward_backward(log_emission, transition, INITIAL)
        gain = (likelihood - previous) / x.size
        if gain < -1e-12:
            raise ArithmeticError("EM log likelihood decreased")
        if gain <= TOL_PER_FRAME:
            path = viterbi(log_emission, transition, INITIAL)
            return transition, epsilon, updates, path
        if updates == MAX_UPDATES:
            break

        # keep the previous row if the ensemble has no expected departures from that state
        departures = counts.sum(axis=1, keepdims=True)
        np.divide(counts, departures, out=transition, where=departures > 0)
        if prob_broad is not None:
            # average over the unknown state to get one broad probability per frame
            epsilon = (posterior * prob_broad).sum() / x.size
            if not 0 <= epsilon <= 1:
                raise ArithmeticError("Invalid fitted contamination fraction")
        previous = likelihood

    raise RuntimeError(f"EM did not converge after {MAX_UPDATES} updates")
