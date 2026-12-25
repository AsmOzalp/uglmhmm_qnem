"""
Diagnostics, out-of-sample causal evaluation, Sandwich (robust) standard
errors, causal quantile pseudo-residuals, B-spline basis expansion,
and solver comparison utilities for uglmhmm_qnem.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp, ndtri
from scipy.stats import kstest, kurtosis, norm, skew

from .data import PanelDataset
from .kernels import batch_filter_predict_log
from .models import FastUnbalancedGLMHMM


def bspline_basis(
    x: np.ndarray,
    df: int = 4,
    degree: int = 3,
    include_intercept: bool = False,
) -> Tuple[np.ndarray, List[str]]:
    """Construct cubic B-spline basis matrix and column names."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n_internal = max(df - degree - (1 if include_intercept else 0), 0)
    x_min, x_max = float(np.min(x)), float(np.max(x))
    if n_internal > 0:
        qs = np.linspace(0.0, 1.0, n_internal + 2)[1:-1]
        internal = np.quantile(x, qs)
    else:
        internal = np.array([], dtype=np.float64)
    knots = np.concatenate(
        [np.repeat(x_min, degree + 1), internal, np.repeat(x_max, degree + 1)]
    )
    n_basis = len(knots) - degree - 1
    B = np.empty((x.shape[0], n_basis), dtype=np.float64)
    for j in range(n_basis):
        c = np.zeros(n_basis, dtype=np.float64)
        c[j] = 1.0
        B[:, j] = BSpline(knots, c, degree, extrapolate=True)(x)
    mat = B if include_intercept else B[:, 1:]
    names = [f"spline_{j + 1}" for j in range(mat.shape[1])]
    return mat, names


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    n = y_true.shape[0]
    if n < 2:
        return 1.0
    _, t_idx = np.unique(y_true, return_inverse=True)
    _, p_idx = np.unique(y_pred, return_inverse=True)
    n_t = int(t_idx.max()) + 1
    n_p = int(p_idx.max()) + 1
    cont = np.zeros((n_t, n_p), dtype=np.int64)
    np.add.at(cont, (t_idx, p_idx), 1)

    def comb2(arr):
        return arr * (arr - 1) / 2.0

    sum_comb = float(np.sum(comb2(cont)))
    sum_a = float(np.sum(comb2(np.sum(cont, axis=1))))
    sum_b = float(np.sum(comb2(np.sum(cont, axis=0))))
    total = n * (n - 1) / 2.0
    expected = (sum_a * sum_b) / total if total > 0 else 0.0
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    return 1.0 if abs(denom) < 1e-12 else float((sum_comb - expected) / denom)


def state_recovery_metrics(
    true_states: np.ndarray, pred_states: np.ndarray, n_states: int
) -> Dict[str, float]:
    true_states = np.asarray(true_states, dtype=np.int64).reshape(-1)
    pred_states = np.asarray(pred_states, dtype=np.int64).reshape(-1)
    conf = np.zeros((n_states, n_states), dtype=np.int64)
    for t, p in zip(true_states, pred_states):
        if 0 <= t < n_states and 0 <= p < n_states:
            conf[t, p] += 1
    row_ind, col_ind = linear_sum_assignment(-conf)
    acc = float(conf[row_ind, col_ind].sum()) / max(true_states.shape[0], 1)
    return {"accuracy": acc, "ari": adjusted_rand_index(true_states, pred_states)}


def causal_out_of_sample_metrics(
    model: FastUnbalancedGLMHMM,
    test_dataset: PanelDataset,
    include_past_survival: bool = False,
) -> Dict[str, float]:
    model._check_is_fitted()
    assert model.engine_ is not None and model.params_ is not None

    flat = model._pack_dataset(test_dataset)
    K = model.n_states
    eta_lin = flat.X @ model.params_.betas.T
    mu_all = np.empty((flat.N, K), dtype=np.float64)
    log_em = np.empty((flat.N, K), dtype=np.float64)
    for k in range(K):
        mu_all[:, k] = model.family.mean(eta_lin[:, k], offset=flat.offset, trials=flat.trials)
        ll_k = model.family.log_prob(
            flat.y, eta_lin[:, k], dispersion=float(model.params_.dispersions[k]),
            offset=flat.offset, trials=flat.trials,
        )
        log_em[:, k] = flat.weights * ll_k

    log_em_filter = log_em.copy()
    if (
        include_past_survival
        and model.informative_dropout
        and model.params_.omegas is not None
        and flat.U_drop is not None
    ):
        eta_d = np.clip(flat.U_drop @ model.params_.omegas.T, -30.0, 30.0)
        log_em_filter = log_em_filter - np.logaddexp(0.0, eta_d)

    log_pi = model.engine_.compute_log_pi_all(model.params_, flat)
    log_tr, is_homog = model.engine_.compute_log_trans_all(model.params_, flat)
    _, pred_w = batch_filter_predict_log(
        log_pi, log_em_filter, log_tr, flat.obs_offsets, flat.trans_offsets,
        homogeneous_trans=is_homog, use_numba=model.use_numba,
    )

    log_pred_w = np.log(np.clip(pred_w, 1e-300, 1.0))
    pred_ll_obs = logsumexp(log_pred_w + log_em, axis=1)
    yhat = np.sum(pred_w * mu_all, axis=1)

    mean_disp = float(np.mean(model.params_.dispersions))
    total_dev = model.family.deviance(
        flat.y, yhat, weights=flat.weights, dispersion=mean_disp, trials=flat.trials
    )
    resid = flat.y - yhat
    cal_ratio = float(np.sum(yhat) / max(float(np.sum(flat.y)), 1e-12))

    return {
        "oos_ll_per_obs": float(np.mean(pred_ll_obs)),
        "mean_deviance": float(total_dev / max(flat.N, 1)),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "mae": float(np.mean(np.abs(resid))),
        "cal_ratio": cal_ratio,
    }


def sandwich_covariance(
    model: FastUnbalancedGLMHMM,
    dataset: PanelDataset,
    eps: float = 1e-5,
    small_sample_correction: bool = True,
    alpha: float = 0.05,
    eig_floor: float = 1e-8,
) -> Dict[str, Any]:
    """
    Entity-clustered Huber-White sandwich (robust) covariance matrix and
    standard errors for a fitted U-GLM-HMM:

        Cov_sandwich = B^{-1} M B^{-1},
        B = -nabla^2 ell_pen(theta_hat)   (central FD of exact analytical gradient),
        M = c_M * sum_{i=1}^M s_i^{pen}(theta_hat) s_i^{pen}(theta_hat)^T,

    where s_i^{pen} are exact entity-level Fisher scores adjusted for the
    per-entity ridge penalty gradient, and c_M = M/(M-1) if
    `small_sample_correction=True`.

    Active box-boundary parameters (e.g. Q -> I_K or pinned dispersions)
    are excluded from the Hessian inversion and flagged in `at_boundary`.
    """
    model._check_is_fitted()
    assert model.engine_ is not None and model.params_ is not None and model.spec_ is not None

    engine = model.engine_
    flat = model._pack_dataset(dataset)
    v_hat = engine.pack(model.params_)
    D = engine.n_packed
    M = flat.M

    # 1. Entity-level penalized Fisher scores S: (M, D)
    S = engine.entity_scores(v_hat, flat, include_penalty=True)
    c_m = (float(M) / float(M - 1)) if (small_sample_correction and M > 1) else 1.0
    meat = c_m * (S.T @ S)

    # 2. Symmetric negative observed Hessian B = -nabla^2 ell_pen(v_hat)
    bread = engine.observed_hessian_neg(v_hat, flat, eps=eps)

    # 3. Identify active box-boundary parameters
    bnds = engine.bounds()
    at_boundary = np.zeros(D, dtype=bool)
    for j, (lo, hi) in enumerate(bnds):
        if lo is not None and v_hat[j] <= lo + 1e-5:
            at_boundary[j] = True
        if hi is not None and v_hat[j] >= hi - 1e-5:
            at_boundary[j] = True

    free_idx = np.where(~at_boundary)[0]
    cov_sandwich = np.full((D, D), np.nan, dtype=np.float64)
    cov_naive = np.full((D, D), np.nan, dtype=np.float64)

    min_eig = np.nan
    cond_num = np.nan
    is_psd = False
    n_clipped_eigs = 0

    if free_idx.size > 0:
        B_sub = bread[np.ix_(free_idx, free_idx)]
        M_sub = meat[np.ix_(free_idx, free_idx)]
        eigvals, eigvecs = np.linalg.eigh(B_sub)
        min_eig = float(eigvals[0])
        max_eig = float(eigvals[-1])
        is_psd = bool(min_eig > 0.0)

        if max_eig > 0.0:
            thresh = max(eig_floor, 1e-12 * max_eig)
            n_clipped_eigs = int(np.sum(eigvals < thresh))
            inv_eigs = np.where(eigvals >= thresh, 1.0 / np.maximum(eigvals, thresh), 0.0)
            pos_eigs = eigvals[eigvals >= thresh]
            cond_num = float(max_eig / pos_eigs[0]) if pos_eigs.size > 0 else np.inf
            B_inv = (eigvecs * inv_eigs[None, :]) @ eigvecs.T
        else:
            B_inv = np.linalg.pinv(B_sub)
            cond_num = np.inf

        C_sw_sub = B_inv @ M_sub @ B_inv
        C_sw_sub = 0.5 * (C_sw_sub + C_sw_sub.T)
        cov_sandwich[np.ix_(free_idx, free_idx)] = C_sw_sub
        cov_naive[np.ix_(free_idx, free_idx)] = 0.5 * (B_inv + B_inv.T)

    se_sw = np.sqrt(np.maximum(np.diag(cov_sandwich), 0.0))
    se_nv = np.sqrt(np.maximum(np.diag(cov_naive), 0.0))
    se_sw[at_boundary] = np.nan
    se_nv[at_boundary] = np.nan

    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    ci_lo = v_hat - z_crit * se_sw
    ci_hi = v_hat + z_crit * se_sw
    with np.errstate(divide="ignore", invalid="ignore"):
        z_stat = np.where(se_sw > 0.0, v_hat / se_sw, np.nan)
        p_val = 2.0 * (1.0 - norm.cdf(np.abs(z_stat)))

    names = engine.param_names(flat)
    summary_df = pd.DataFrame(
        {
            "parameter": names,
            "estimate": v_hat,
            "sandwich_se": se_sw,
            "naive_se": se_nv,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "z_stat": z_stat,
            "p_value": p_val,
            "at_boundary": at_boundary,
        }
    )

    # Map structured standard errors (with delta method for dispersions phi = exp(log_phi))
    K = model.n_states
    betas_se = se_sw[engine.sl_beta].reshape(K, model.spec_.p_emit)
    if model.family.has_dispersion:
        log_phi_se = se_sw[engine.sl_disp]
        dispersions_se = model.params_.dispersions * log_phi_se
    else:
        dispersions_se = np.zeros(K, dtype=np.float64)

    omegas_se: Optional[np.ndarray] = None
    if engine.sl_drop.stop > engine.sl_drop.start:
        omegas_se = se_sw[engine.sl_drop].reshape(K, model.spec_.p_drop)

    trans_slopes_se: Optional[np.ndarray] = None
    if engine.sl_ts.stop > engine.sl_ts.start:
        trans_slopes_se = se_sw[engine.sl_ts].reshape(model.params_.trans_slopes.shape)

    return {
        "summary": summary_df,
        "cov_sandwich": cov_sandwich,
        "cov_naive": cov_naive,
        "bread_hessian": bread,
        "meat_scores": meat,
        "entity_scores": S,
        "betas_se": betas_se,
        "dispersions_se": dispersions_se,
        "omegas_se": omegas_se,
        "trans_slopes_se": trans_slopes_se,
        "condition_number": cond_num,
        "min_eig": min_eig,
        "is_psd": is_psd,
        "n_boundary_params": int(np.sum(at_boundary)),
        "n_clipped_eigs": n_clipped_eigs,
    }


def quantile_pseudo_residuals(
    model: FastUnbalancedGLMHMM,
    dataset: PanelDataset,
    include_past_survival: bool = False,
    random_state: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Compute strictly causal one-step-ahead quantile pseudo-residuals
    (Zucchini et al., 2016; Dunn & Smyth, 1996) for model adequacy checking:

        F_{i,t|t-1}(y) = sum_{k=1}^K p_{i,t|t-1, k} F_k(y | x_{i,t}),
        u_{i,t} ~ Uniform(F^-_{i,t|t-1}(y_{i,t}), F_{i,t|t-1}(y_{i,t})),
        r_{i,t} = Phi^{-1}(u_{i,t}).

    Under a correctly specified U-GLM-HMM, r_{i,t} are i.i.d. N(0, 1).
    """
    model._check_is_fitted()
    assert model.engine_ is not None and model.params_ is not None

    flat = model._pack_dataset(dataset)
    K = model.n_states
    eta_lin = flat.X @ model.params_.betas.T

    # Causal one-step-ahead predictive state weights p_{i,t|t-1, k}
    log_pi = model.engine_.compute_log_pi_all(model.params_, flat)
    log_tr, is_homog = model.engine_.compute_log_trans_all(model.params_, flat)
    log_em, _, _, _ = model.engine_.compute_log_emit_all(
        model.params_, flat, include_dropout=False, need_grads=False
    )
    if (
        include_past_survival
        and model.informative_dropout
        and model.params_.omegas is not None
        and flat.U_drop is not None
    ):
        eta_d = np.clip(flat.U_drop @ model.params_.omegas.T, -30.0, 30.0)
        log_em = log_em - np.logaddexp(0.0, eta_d)

    _, pred_w = batch_filter_predict_log(
        log_pi, log_em, log_tr, flat.obs_offsets, flat.trans_offsets,
        homogeneous_trans=is_homog, use_numba=model.use_numba,
    )

    # Evaluate state-conditional CDF F_k(y) and left-limit F^-_k(y)
    F_hi = np.zeros(flat.N, dtype=np.float64)
    F_lo = np.zeros(flat.N, dtype=np.float64)
    for k in range(K):
        disp_k = float(model.params_.dispersions[k])
        c_hi = model.family.cdf(
            flat.y, eta_lin[:, k], dispersion=disp_k,
            offset=flat.offset, trials=flat.trials,
        )
        c_lo = model.family.cdf_minus(
            flat.y, eta_lin[:, k], dispersion=disp_k,
            offset=flat.offset, trials=flat.trials,
        )
        F_hi += pred_w[:, k] * c_hi
        F_lo += pred_w[:, k] * c_lo

    F_lo = np.clip(F_lo, 0.0, 1.0)
    F_hi = np.clip(np.maximum(F_hi, F_lo), 0.0, 1.0)

    rng = np.random.default_rng(random_state)
    u_rand = F_lo + rng.uniform(0.0, 1.0, size=flat.N) * (F_hi - F_lo)
    u_mid = 0.5 * (F_lo + F_hi)

    eps_u = 1e-12
    u_rand_s = np.clip(u_rand, eps_u, 1.0 - eps_u)
    u_mid_s = np.clip(u_mid, eps_u, 1.0 - eps_u)

    resid = ndtri(u_rand_s)
    resid_mid = ndtri(u_mid_s)

    # Within-entity lag-1 autocorrelation of residuals
    r_prev_list, r_curr_list = [], []
    for i in range(flat.M):
        s, e = int(flat.obs_offsets[i]), int(flat.obs_offsets[i + 1])
        if e - s > 1:
            r_prev_list.append(resid[s : e - 1])
            r_curr_list.append(resid[s + 1 : e])
    if r_prev_list:
        rp = np.concatenate(r_prev_list)
        rc = np.concatenate(r_curr_list)
        lag1_acf = float(np.corrcoef(rp, rc)[0, 1]) if rp.size > 2 else np.nan
    else:
        lag1_acf = np.nan

    ks_res = kstest(resid, "norm")
    summary = {
        "n_obs": int(flat.N),
        "mean": float(np.mean(resid)),
        "std": float(np.std(resid, ddof=1)) if flat.N > 1 else np.nan,
        "skewness": float(skew(resid)),
        "kurtosis_excess": float(kurtosis(resid)),
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
        "lag1_autocorr": lag1_acf,
    }

    per_entity = [
        resid[int(flat.obs_offsets[i]) : int(flat.obs_offsets[i + 1])].copy()
        for i in range(flat.M)
    ]

    return {
        "residuals": resid,
        "residuals_mid": resid_mid,
        "pit_rand": u_rand_s,
        "pit_mid": u_mid_s,
        "cdf_lower": F_lo,
        "cdf_upper": F_hi,
        "per_entity": per_entity,
        "summary": summary,
    }


def benchmark_solvers(
    dataset: PanelDataset,
    model_kwargs: Dict[str, Any],
    solvers: Tuple[str, ...] = ("uem", "squarem", "qnem"),
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for sname in solvers:
        kw = dict(model_kwargs)
        kw["solver"] = sname
        model = FastUnbalancedGLMHMM(**kw).fit(dataset)
        info = model.solver_summary()
        info["aic"] = model.aic()
        info["bic"] = model.bic(dataset)
        rows.append(info)
    df = pd.DataFrame(rows)
    if "uem" in df["solver"].values:
        uem_time = float(df.loc[df["solver"] == "uem", "elapsed_sec"].iloc[0])
        df["speedup_vs_uem"] = uem_time / np.maximum(df["elapsed_sec"], 1e-9)
    return df
