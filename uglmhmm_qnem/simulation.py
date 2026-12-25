"""
Self-contained unbalanced panel simulator for U-GLM-HMM benchmarks across
all 7 emission families and 4 manuscript scenarios (balanced, random entry/exit,
exposure & irregular gaps, MNAR informative exit).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.special import expit, logsumexp

from .data import PanelDataset, PanelSequence
from .families import ExponentialFamily, get_family


def sample_emission(
    family: ExponentialFamily,
    eta: np.ndarray,
    dispersion: float,
    offset: Optional[np.ndarray],
    trials: Optional[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    total = eta if offset is None else eta + offset
    mu = family.mean(eta, offset=offset, trials=trials)
    name = family.name

    if name == "poisson":
        return rng.poisson(lam=np.clip(mu, 1e-12, 1e9)).astype(np.float64)
    if name == "negative_binomial":
        alpha = max(float(dispersion), 1e-6)
        r = 1.0 / alpha
        lam = rng.gamma(shape=r, scale=np.maximum(mu, 1e-12) / r)
        return rng.poisson(lam=np.clip(lam, 1e-12, 1e9)).astype(np.float64)
    if name == "binomial":
        n = np.ones_like(mu, dtype=np.int64) if trials is None else np.rint(trials).astype(np.int64)
        return rng.binomial(n=n, p=expit(np.clip(total, -30.0, 30.0))).astype(np.float64)
    if name == "gaussian":
        return rng.normal(loc=mu, scale=np.sqrt(max(float(dispersion), 1e-8)))
    if name == "gamma":
        phi = max(float(dispersion), 1e-6)
        return rng.gamma(shape=1.0 / phi, scale=np.maximum(mu, 1e-12) * phi)
    if name == "inverse_gaussian":
        phi = max(float(dispersion), 1e-6)
        return rng.wald(mean=np.maximum(mu, 1e-12), scale=1.0 / phi)
    if name == "tweedie":
        p = float(getattr(family, "power", 1.5))
        phi = max(float(dispersion), 1e-6)
        mu_s = np.maximum(mu, 1e-12)
        lam = (mu_s ** (2.0 - p)) / (phi * (2.0 - p))
        alpha_g = (2.0 - p) / (p - 1.0)
        theta_g = phi * (p - 1.0) * (mu_s ** (p - 1.0))
        n_claims = rng.poisson(lam=np.clip(lam, 0.0, 1e7))
        y = np.zeros_like(mu, dtype=np.float64)
        pos = n_claims > 0
        if np.any(pos):
            y[pos] = rng.gamma(shape=n_claims[pos] * alpha_g, scale=theta_g[pos])
        return y
    raise ValueError(f"Sampling not implemented for family '{name}'.")


def simulate_panel(
    n_entities: int = 300,
    T_max: int = 8,
    n_states: int = 2,
    family: Union[str, ExponentialFamily] = "poisson",
    family_kwargs: Optional[Dict[str, Any]] = None,
    betas: Optional[np.ndarray] = None,
    dispersions: Optional[np.ndarray] = None,
    pi: Optional[np.ndarray] = None,
    init_zeta: Optional[np.ndarray] = None,
    transition_type: str = "homogeneous",
    parameterization: str = "diagonal_reference",
    Q: Optional[np.ndarray] = None,
    trans_intercepts: Optional[np.ndarray] = None,
    trans_slopes: Optional[np.ndarray] = None,
    ar_transform: Optional[Callable[[float], float]] = None,
    include_log_delta_t: bool = False,
    entry_exit_mode: str = "random_unbalanced",
    min_length: int = 1,
    dropout_omegas: Optional[np.ndarray] = None,
    varying_exposure: bool = False,
    irregular_gaps: bool = False,
    binomial_trials: int = 1,
    random_state: Optional[int] = 42,
) -> Tuple[PanelDataset, Dict[str, Any]]:
    fam = get_family(family, **(family_kwargs or {}))
    rng = np.random.default_rng(random_state)
    K = int(n_states)

    if betas is None:
        if fam.name == "gaussian":
            betas = np.column_stack([np.linspace(-2.0, 2.0, K), np.linspace(0.4, 1.2, K), np.linspace(-0.8, 0.3, K)])
        elif fam.name == "binomial":
            betas = np.column_stack([np.linspace(-1.8, 1.2, K), np.linspace(0.3, 0.9, K), np.linspace(-0.6, 0.4, K)])
        elif fam.name in ("gamma", "inverse_gaussian"):
            betas = np.column_stack([np.linspace(0.5, 2.2, K), np.linspace(0.2, 0.7, K), np.linspace(-0.4, 0.3, K)])
        else:
            betas = np.column_stack([np.linspace(-1.4, 0.6, K), np.linspace(0.25, 0.75, K), np.linspace(-0.45, 0.25, K)])
    else:
        betas = np.asarray(betas, dtype=np.float64)
    p_emit = betas.shape[1]

    if dispersions is None:
        if fam.name == "gaussian":
            dispersions = np.linspace(0.4, 1.0, K)
        elif fam.name == "negative_binomial":
            dispersions = np.linspace(0.25, 0.7, K)
        elif fam.name in ("gamma", "inverse_gaussian"):
            dispersions = np.linspace(0.2, 0.5, K)
        elif fam.name == "tweedie":
            dispersions = np.linspace(0.6, 1.2, K)
        else:
            dispersions = np.ones(K, dtype=np.float64)
    else:
        dispersions = np.asarray(dispersions, dtype=np.float64)

    if pi is None:
        pi = np.full(K, 1.0 / K, dtype=np.float64)
    else:
        pi = np.asarray(pi, dtype=np.float64)
        pi = pi / np.sum(pi)

    if transition_type == "homogeneous":
        if Q is None:
            Q = np.full((K, K), 0.15 / max(K - 1, 1), dtype=np.float64)
            np.fill_diagonal(Q, 0.85)
        else:
            Q = np.asarray(Q, dtype=np.float64)
    else:
        n_cov = max(p_emit - 1, 1)
        extra = (1 if transition_type == "autoregressive" else 0) + (1 if include_log_delta_t else 0)
        p_z = n_cov + extra
        if trans_intercepts is None:
            if parameterization == "diagonal_reference":
                trans_intercepts = np.full((K, K - 1), -1.6, dtype=np.float64)
            else:
                trans_intercepts = np.full((K, K - 1), -1.0, dtype=np.float64)
                for l in range(K - 1):
                    trans_intercepts[l, l] = 1.6
                trans_intercepts[K - 1, :] = -1.6
        if trans_slopes is None:
            if parameterization in ("diagonal_reference", "source_shared"):
                trans_slopes = np.zeros((K, p_z), dtype=np.float64)
                trans_slopes[:, 0] = np.full(K, 0.5) if parameterization == "diagonal_reference" else np.linspace(-0.5, 0.5, K)
                if transition_type == "autoregressive":
                    trans_slopes[:, n_cov] = np.linspace(-0.6, -0.3, K)
                if include_log_delta_t:
                    trans_slopes[:, -1] = np.linspace(-0.4, 0.4, K)
            else:
                trans_slopes = np.zeros((K, K - 1, p_z), dtype=np.float64)
                for l in range(K):
                    for k in range(K - 1):
                        trans_slopes[l, k, 0] = 0.4 if l == k else -0.4

    if entry_exit_mode == "informative_dropout" and dropout_omegas is None:
        dropout_omegas = np.column_stack([np.linspace(-2.4, -0.5, K), np.full(K, 0.35)])

    ar_fn = ar_transform if ar_transform is not None else (lambda v: float(v))
    sequences: List[PanelSequence] = []
    off_idx = [[k for k in range(K) if k != l] for l in range(K)]

    for i in range(n_entities):
        if entry_exit_mode == "balanced":
            a_i, horizon = 0, T_max
        elif entry_exit_mode == "random_unbalanced":
            a_i = int(rng.integers(0, max(1, T_max // 2)))
            max_len = T_max - a_i
            horizon = int(rng.integers(min(min_length, max_len), max_len + 1))
        elif entry_exit_mode == "informative_dropout":
            a_i = int(rng.integers(0, max(1, T_max // 3)))
            horizon = T_max - a_i
        else:
            raise ValueError("Invalid entry_exit_mode.")

        W_init = None
        if init_zeta is not None:
            W_init = np.array([1.0, float(rng.normal(0.0, 1.0))], dtype=np.float64)
            eta_i = np.zeros(K, dtype=np.float64)
            eta_i[:-1] = init_zeta @ W_init
            pi_i = np.exp(eta_i - float(logsumexp(eta_i)))
        else:
            pi_i = pi

        if irregular_gaps and horizon > 1:
            gaps = rng.choice([0.5, 1.0, 2.0, 3.0], size=horizon - 1, p=[0.2, 0.45, 0.25, 0.1])
            times = float(a_i) + np.concatenate([[0.0], np.cumsum(gaps)])
        else:
            times = np.arange(a_i, a_i + horizon, dtype=np.float64)

        X_cov = rng.normal(0.0, 1.0, size=(horizon, p_emit - 1))
        X_full = np.column_stack([np.ones(horizon), X_cov]) if p_emit > 1 else np.ones((horizon, 1))
        X_trans = X_cov.copy() if transition_type != "homogeneous" else None

        if varying_exposure and fam.name in ("poisson", "negative_binomial", "tweedie"):
            exposure = rng.uniform(0.25, 1.5, size=horizon)
            offset = np.log(exposure)
        else:
            exposure = None
            offset = np.zeros(horizon, dtype=np.float64)

        trials = np.full(horizon, float(binomial_trials)) if fam.name == "binomial" else np.ones(horizon)
        Z_drop = (
            np.column_stack([np.ones(horizon), rng.normal(0.0, 1.0, size=horizon)])
            if entry_exit_mode == "informative_dropout"
            else None
        )

        states_list, y_list, drop_list = [], [], []
        for t in range(horizon):
            if t == 0:
                c_t = int(rng.choice(K, p=pi_i))
            else:
                if transition_type == "homogeneous":
                    probs_t = Q[states_list[-1]]
                else:
                    l = states_list[-1]
                    z_parts = [X_cov[t]]
                    if transition_type == "autoregressive":
                        z_parts.append(np.array([ar_fn(y_list[-1])], dtype=np.float64))
                    if include_log_delta_t:
                        z_parts.append(np.array([np.log(max(float(times[t] - times[t - 1]), 1e-12))]))
                    z_t = np.concatenate(z_parts)
                    eta_q = np.zeros(K, dtype=np.float64)
                    if parameterization == "diagonal_reference":
                        eta_q[off_idx[l]] = trans_intercepts[l] + float(z_t @ trans_slopes[l])
                    elif parameterization == "source_shared":
                        eta_q[:-1] = trans_intercepts[l] + float(z_t @ trans_slopes[l])
                    else:
                        eta_q[:-1] = trans_intercepts[l] + (trans_slopes[l] @ z_t)
                    eta_q = np.clip(eta_q, -30.0, 30.0)
                    probs_t = np.exp(eta_q - float(logsumexp(eta_q)))
                c_t = int(rng.choice(K, p=probs_t))

            y_t = float(
                sample_emission(
                    fam,
                    np.array([float(X_full[t] @ betas[c_t])]),
                    float(dispersions[c_t]),
                    np.array([offset[t]]),
                    np.array([trials[t]]),
                    rng,
                )[0]
            )
            states_list.append(c_t)
            y_list.append(y_t)
            if entry_exit_mode == "informative_dropout":
                d_t = float(rng.binomial(1, float(expit(float(Z_drop[t] @ dropout_omegas[c_t])))))
                drop_list.append(d_t)
                if d_t == 1.0:
                    break

        T_i = len(y_list)
        sequences.append(
            PanelSequence(
                entity_id=i,
                y=np.array(y_list, dtype=np.float64),
                X=X_full[:T_i],
                X_trans=None if X_trans is None else X_trans[:T_i],
                W_init=W_init,
                Z_dropout=None if Z_drop is None else Z_drop[:T_i],
                dropout=np.array(drop_list, dtype=np.float64) if drop_list else None,
                exposure=None if exposure is None else exposure[:T_i],
                offset=offset[:T_i],
                trials=trials[:T_i],
                time=times[:T_i],
                states=np.array(states_list, dtype=np.int64),
            )
        )

    ds = PanelDataset(
        sequences=sequences,
        feature_names_emit=["intercept"] + [f"x_{j}" for j in range(1, p_emit)],
        feature_names_trans=[f"x_{j}" for j in range(1, p_emit)] if transition_type != "homogeneous" else None,
        feature_names_init=["intercept", "w_entry"] if init_zeta is not None else None,
        feature_names_dropout=["intercept", "z_exit"] if entry_exit_mode == "informative_dropout" else None,
    )
    truth = {
        "family": fam.name,
        "n_states": K,
        "betas": betas,
        "dispersions": dispersions,
        "pi": pi,
        "Q": Q,
        "trans_intercepts": trans_intercepts,
        "trans_slopes": trans_slopes,
        "dropout_omegas": dropout_omegas,
    }
    return ds, truth


def generate_scenario(
    scenario_id: int,
    family: Union[str, ExponentialFamily] = "poisson",
    family_kwargs: Optional[Dict[str, Any]] = None,
    n_entities: int = 300,
    T_max: int = 8,
    n_states: int = 2,
    random_state: Optional[int] = 42,
) -> Tuple[PanelDataset, Dict[str, Any]]:
    if scenario_id == 1:
        return simulate_panel(
            n_entities=n_entities, T_max=T_max, n_states=n_states,
            family=family, family_kwargs=family_kwargs,
            transition_type="homogeneous", entry_exit_mode="balanced",
            random_state=random_state,
        )
    if scenario_id == 2:
        return simulate_panel(
            n_entities=n_entities, T_max=T_max, n_states=n_states,
            family=family, family_kwargs=family_kwargs,
            transition_type="heterogeneous", parameterization="diagonal_reference",
            entry_exit_mode="random_unbalanced", min_length=1,
            random_state=random_state,
        )
    if scenario_id == 3:
        return simulate_panel(
            n_entities=n_entities, T_max=T_max, n_states=n_states,
            family=family, family_kwargs=family_kwargs,
            transition_type="heterogeneous", parameterization="diagonal_reference",
            include_log_delta_t=True, entry_exit_mode="random_unbalanced", min_length=2,
            varying_exposure=True, irregular_gaps=True, random_state=random_state,
        )
    if scenario_id == 4:
        return simulate_panel(
            n_entities=n_entities, T_max=T_max, n_states=n_states,
            family=family, family_kwargs=family_kwargs,
            transition_type="autoregressive", parameterization="diagonal_reference",
            entry_exit_mode="informative_dropout", varying_exposure=True,
            random_state=random_state,
        )
    raise ValueError("scenario_id must be 1, 2, 3, or 4.")
