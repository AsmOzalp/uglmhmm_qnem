"""
Application 1 (Full Portfolio, M = 40,284 policies) with uglmhmm_qnem (v0.2.0):
- Uses the entire Spanish motor insurance portfolio (data/data_ex.csv) with
  safeguarded 1/N-scaled U-QNEM (Numba-accelerated).
- Temporal hold-out: train on years 1..4, evaluate prospectively on year 5 via
  strictly causal filtering with observed past survival (D_{i,s} = 0, s < t).
- Benchmarks against Pooled GLM, Marginal-Exit Random-Intercept Poisson GLMM,
  Shared-Parameter Random-Intercept Poisson GLMM (exit linked via gamma * u_i),
  and Static Finite-Mixture Poisson (K=2).
- Reports solver_summary() convergence diagnostics, past-survival ablation,
  BIC(log N) vs BIC(log M), and causal quantile pseudo-residuals.
"""

import os
import sys
import time

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp

from uglmhmm_qnem import (
    FastAutoregressiveUGLMHMM,
    FastHomogeneousUGLMHMM,
    PanelDataset,
    backend_info,
)

DATA_PATH = os.path.join(ROOT_DIR, "data", "data_ex.csv")
OUT_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

CUTOFF_YEAR = 4.0
TWEEDIE_SCALE = 1000.0
TWEEDIE_POWER = 1.5


def _std(s: pd.Series) -> pd.Series:
    sd = float(s.std())
    return (s - float(s.mean())) / (sd if sd > 1e-12 else 1.0)


def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu_c = np.clip(mu, 1e-12, None)
    term = np.where(y > 0, y * np.log(np.clip(y, 1e-12, None) / mu_c), 0.0)
    return float(2.0 * np.mean(term - (y - mu_c)))


def _tweedie_deviance(y: np.ndarray, mu: np.ndarray, p: float = 1.5) -> float:
    mu_c = np.clip(mu, 1e-12, None)
    y_pos = np.where(y > 0, y, 1.0)
    t1 = np.where(y > 0, (y_pos ** (2.0 - p)) / ((1.0 - p) * (2.0 - p)), 0.0)
    t2 = (y * (mu_c ** (1.0 - p))) / (1.0 - p)
    t3 = (mu_c ** (2.0 - p)) / (2.0 - p)
    return float(2.0 * np.mean(t1 - t2 + t3))


# =========================================================================
# Vectorized Random-Intercept Poisson GLMM (Marginal & Shared-Parameter)
# =========================================================================
class VectorizedPoissonGLMM:
    """
    Exact marginal MLE Random-Intercept Poisson GLMM via 21-point Gauss-Hermite
    quadrature. When shared_exit=True, couples the non-renewal logistic hazard
    directly to the random intercept: logit h_{i,t}(u_i) = u_{i,t}^T omega + gamma * u_i.
    """

    def __init__(self, n_quad: int = 21, l2_reg: float = 0.05, shared_exit: bool = False):
        self.n_quad = int(n_quad)
        self.l2_reg = float(l2_reg)
        self.shared_exit = bool(shared_exit)
        nodes, weights = np.polynomial.hermite.hermgauss(self.n_quad)
        self._gh_nodes = np.sqrt(2.0) * nodes
        self._log_gh_w = np.log(weights / np.sqrt(np.pi))

        self.beta_ = None
        self.sigma_u_ = 0.5
        self.omega_ = None
        self.gamma_exit_ = 0.0

    @staticmethod
    def _pack_df(df: pd.DataFrame, emit_cols, drop_cols):
        y = df["NClaims1"].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(df)), df[emit_cols].to_numpy(dtype=float)])
        d = df["non_renewal"].to_numpy(dtype=float)
        U = np.column_stack([np.ones(len(df)), df[drop_cols].to_numpy(dtype=float)])
        lengths = df.groupby("PolID", sort=False).size().to_numpy(dtype=int)
        starts = np.cumsum(np.concatenate(([0], lengths[:-1])))
        log_fact = gammaln(y + 1.0)
        return y, X, d, U, lengths, starts, log_fact

    def fit(self, df_train: pd.DataFrame, emit_cols, drop_cols):
        y, X, d, U, lengths, starts, log_fact = self._pack_df(df_train, emit_cols, drop_cols)
        p_em, p_dr = X.shape[1], U.shape[1]
        reg_em = np.ones(p_em, dtype=float)
        reg_em[0] = 0.0
        reg_dr = np.ones(p_dr, dtype=float)
        reg_dr[0] = 0.0

        # Warm-start marginal Poisson and marginal logistic exit
        rate_y = max(float(np.mean(y)), 1e-4)
        b0 = np.zeros(p_em, dtype=float)
        b0[0] = np.log(rate_y)
        rate_d = float(np.clip(np.mean(d), 1e-3, 1.0 - 1e-3))
        w0 = np.zeros(p_dr, dtype=float)
        w0[0] = np.log(rate_d / (1.0 - rate_d))

        def _fit_marginal_exit():
            def obj(w_vec):
                eta = np.clip(U @ w_vec, -30.0, 30.0)
                nll = -float(np.sum(d * eta - np.logaddexp(0.0, eta)))
                pen = 0.5 * 1e-4 * float(np.sum((w_vec ** 2) * reg_dr))
                grad = U.T @ (expit(eta) - d) + 1e-4 * (w_vec * reg_dr)
                return nll + pen, grad
            res = minimize(obj, w0, method="L-BFGS-B", jac=True, options={"maxiter": 150})
            return res.x.copy()

        if not self.shared_exit:
            self.omega_ = _fit_marginal_exit()
            self.gamma_exit_ = 0.0
            init_vec = np.concatenate([b0, [np.log(0.8)]])

            def obj_and_grad(params):
                beta = params[:p_em]
                log_su = float(np.clip(params[p_em], -8.0, 2.5))
                su = float(np.exp(log_su))
                eta_q = np.clip((X @ beta)[:, None] + (su * self._gh_nodes)[None, :], -20.0, 20.0)
                mu_q = np.exp(eta_q)
                ll_obs = y[:, None] * eta_q - mu_q - log_fact[:, None]
                ll_ent = np.add.reduceat(ll_obs, starts, axis=0)
                log_num = ll_ent + self._log_gh_w[None, :]
                lse = logsumexp(log_num, axis=1, keepdims=True)
                w_obs = np.repeat(np.exp(log_num - lse), lengths, axis=0)
                resid = y[:, None] - mu_q

                g_beta = X.T @ np.sum(w_obs * resid, axis=1) - self.l2_reg * (beta * reg_em)
                g_lsu = float(np.sum(w_obs * resid * (su * self._gh_nodes)[None, :]))
                pen = 0.5 * self.l2_reg * float(np.sum((beta ** 2) * reg_em))
                return -(float(np.sum(lse)) - pen), -np.concatenate([g_beta, [g_lsu]])

            res = minimize(obj_and_grad, init_vec, method="L-BFGS-B", jac=True, options={"maxiter": 200})
            self.beta_ = res.x[:p_em].copy()
            self.sigma_u_ = float(np.exp(np.clip(res.x[p_em], -8.0, 2.5)))
        else:
            w_init = _fit_marginal_exit()
            init_vec = np.concatenate([b0, [np.log(0.8)], w_init, [0.2]])

            def obj_and_grad_shared(params):
                beta = params[:p_em]
                log_su = float(np.clip(params[p_em], -8.0, 2.5))
                su = float(np.exp(log_su))
                omega = params[p_em + 1 : p_em + 1 + p_dr]
                gam = float(np.clip(params[-1], -10.0, 10.0))

                u_grid = su * self._gh_nodes
                eta_em = np.clip((X @ beta)[:, None] + u_grid[None, :], -20.0, 20.0)
                mu_em = np.exp(eta_em)
                ll_em = y[:, None] * eta_em - mu_em - log_fact[:, None]

                eta_ex = np.clip((U @ omega)[:, None] + (gam * u_grid)[None, :], -25.0, 25.0)
                p_ex = expit(eta_ex)
                ll_ex = d[:, None] * eta_ex - np.logaddexp(0.0, eta_ex)

                ll_ent = np.add.reduceat(ll_em + ll_ex, starts, axis=0)
                log_num = ll_ent + self._log_gh_w[None, :]
                lse = logsumexp(log_num, axis=1, keepdims=True)
                w_obs = np.repeat(np.exp(log_num - lse), lengths, axis=0)

                r_em = y[:, None] - mu_em
                r_ex = d[:, None] - p_ex

                g_beta = X.T @ np.sum(w_obs * r_em, axis=1) - self.l2_reg * (beta * reg_em)
                g_omega = U.T @ np.sum(w_obs * r_ex, axis=1) - 1e-4 * (omega * reg_dr)
                g_gam = float(np.sum(w_obs * r_ex * u_grid[None, :]))
                g_lsu = float(np.sum(w_obs * (r_em + gam * r_ex) * u_grid[None, :]))

                pen = (
                    0.5 * self.l2_reg * float(np.sum((beta ** 2) * reg_em))
                    + 0.5 * 1e-4 * float(np.sum((omega ** 2) * reg_dr))
                )
                return -(float(np.sum(lse)) - pen), -np.concatenate([g_beta, [g_lsu], g_omega, [g_gam]])

            res = minimize(obj_and_grad_shared, init_vec, method="L-BFGS-B", jac=True, options={"maxiter": 250})
            self.beta_ = res.x[:p_em].copy()
            self.sigma_u_ = float(np.exp(np.clip(res.x[p_em], -8.0, 2.5)))
            self.omega_ = res.x[p_em + 1 : p_em + 1 + p_dr].copy()
            self.gamma_exit_ = float(res.x[-1])

        return self

    @property
    def n_parameters(self) -> int:
        return len(self.beta_) + 1 + len(self.omega_) + (1 if self.shared_exit else 0)

    def score(self, df: pd.DataFrame, emit_cols, drop_cols) -> float:
        y, X, d, U, _, starts, log_fact = self._pack_df(df, emit_cols, drop_cols)
        u_grid = self.sigma_u_ * self._gh_nodes
        eta_em = np.clip((X @ self.beta_)[:, None] + u_grid[None, :], -20.0, 20.0)
        ll_em = y[:, None] * eta_em - np.exp(eta_em) - log_fact[:, None]
        if self.shared_exit:
            eta_ex = np.clip((U @ self.omega_)[:, None] + (self.gamma_exit_ * u_grid)[None, :], -25.0, 25.0)
            ll_ex = d[:, None] * eta_ex - np.logaddexp(0.0, eta_ex)
            ll_ent = np.add.reduceat(ll_em + ll_ex, starts, axis=0)
            return float(np.sum(logsumexp(ll_ent + self._log_gh_w[None, :], axis=1)))
        ll_ent = np.add.reduceat(ll_em, starts, axis=0)
        eta_ex = np.clip(U @ self.omega_, -25.0, 25.0)
        ll_ex_marg = float(np.sum(d * eta_ex - np.logaddexp(0.0, eta_ex)))
        return float(np.sum(logsumexp(ll_ent + self._log_gh_w[None, :], axis=1))) + ll_ex_marg

    def evaluate_year5_causal(self, df_full: pd.DataFrame, emit_cols, drop_cols, cutoff: float = 4.0) -> dict:
        """Strictly causal Empirical Bayes filtering of u_i through year 4 -> year 5."""
        surv_ids = set(df_full.loc[df_full["year"] > cutoff, "PolID"].unique())
        sub = df_full[df_full["PolID"].isin(surv_ids)].copy()
        tr_sub = sub[sub["year"] <= cutoff]
        te_sub = sub[sub["year"] > cutoff]

        u_grid = self.sigma_u_ * self._gh_nodes
        y_tr, X_tr, _, U_tr, _, starts_tr, lf_tr = self._pack_df(tr_sub, emit_cols, drop_cols)
        eta_em_tr = np.clip((X_tr @ self.beta_)[:, None] + u_grid[None, :], -20.0, 20.0)
        ll_tr = y_tr[:, None] * eta_em_tr - np.exp(eta_em_tr) - lf_tr[:, None]
        if self.shared_exit:
            # All surviving policies have D_{i,s} = 0 for s <= cutoff
            eta_ex_tr = np.clip((U_tr @ self.omega_)[:, None] + (self.gamma_exit_ * u_grid)[None, :], -25.0, 25.0)
            ll_tr = ll_tr - np.logaddexp(0.0, eta_ex_tr)
        ll_ent_tr = np.add.reduceat(ll_tr, starts_tr, axis=0)
        log_post = ll_ent_tr + self._log_gh_w[None, :]
        log_post -= logsumexp(log_post, axis=1, keepdims=True)
        w_post = np.exp(log_post)

        # Align te_sub entity order with tr_sub
        tr_ids = tr_sub.groupby("PolID", sort=False).ngroup()
        tr_order = tr_sub.drop_duplicates("PolID")["PolID"].to_numpy()
        te_sub = te_sub.set_index("PolID").loc[tr_order].reset_index()

        y_te = te_sub["NClaims1"].to_numpy(dtype=float)
        X_te = np.column_stack([np.ones(len(te_sub)), te_sub[emit_cols].to_numpy(dtype=float)])
        eta_te = np.clip((X_te @ self.beta_)[:, None] + u_grid[None, :], -20.0, 20.0)
        mu_te = np.exp(eta_te)
        pred_y = np.sum(w_post * mu_te, axis=1)
        ll_te_q = y_te[:, None] * eta_te - mu_te - gammaln(y_te + 1.0)[:, None]
        oos_ll = float(np.mean(logsumexp(log_post + ll_te_q, axis=1)))
        return {
            "oos_ll_per_obs": oos_ll,
            "mean_deviance": _poisson_deviance(y_te, pred_y),
            "rmse": float(np.sqrt(np.mean((y_te - pred_y) ** 2))),
            "cal_ratio": float(np.sum(pred_y) / np.sum(y_te)),
        }


# =========================================================================
# Fast Vectorized Static Finite-Mixture Poisson (K=2) with Informative Exit
# =========================================================================
class StaticFiniteMixturePoisson:
    """Exact vectorized K-component Static Finite-Mixture Poisson + Logistic Exit (Q = I_K)."""

    def __init__(self, n_states: int = 2, l2_reg: float = 0.05, max_iter: int = 150, tol: float = 1e-6):
        self.K = int(n_states)
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    @staticmethod
    def _pack(df: pd.DataFrame, emit_cols, drop_cols):
        y = df["NClaims1"].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(df)), df[emit_cols].to_numpy(dtype=float)])
        d = df["non_renewal"].to_numpy(dtype=float)
        U = np.column_stack([np.ones(len(df)), df[drop_cols].to_numpy(dtype=float)])
        lengths = df.groupby("PolID", sort=False).size().to_numpy(dtype=int)
        starts = np.cumsum(np.concatenate(([0], lengths[:-1])))
        lf = gammaln(y + 1.0)
        return y, X, d, U, lengths, starts, lf

    def fit(self, df_train: pd.DataFrame, emit_cols, drop_cols):
        y, X, d, U, lengths, starts, lf = self._pack(df_train, emit_cols, drop_cols)
        p_em, p_dr = X.shape[1], U.shape[1]
        reg_em = np.ones(p_em); reg_em[0] = 0.0
        reg_dr = np.ones(p_dr); reg_dr[0] = 0.0

        self.pi_ = np.full(self.K, 1.0 / self.K)
        self.betas_ = np.zeros((self.K, p_em))
        self.betas_[:, 0] = np.linspace(-5.5, -2.0, self.K)
        self.omegas_ = np.zeros((self.K, p_dr))
        self.omegas_[:, 0] = np.linspace(-1.5, -0.5, self.K)

        prev_ll = -np.inf
        for _ in range(self.max_iter):
            ll_ent = np.empty((len(starts), self.K))
            for k in range(self.K):
                eta_e = np.clip(X @ self.betas_[k], -20.0, 20.0)
                eta_d = np.clip(U @ self.omegas_[k], -25.0, 25.0)
                ll_obs = (y * eta_e - np.exp(eta_e) - lf) + (d * eta_d - np.logaddexp(0.0, eta_d))
                ll_ent[:, k] = np.add.reduceat(ll_obs, starts) + np.log(np.clip(self.pi_[k], 1e-12, 1.0))

            lse = logsumexp(ll_ent, axis=1, keepdims=True)
            pen = (
                0.5 * self.l2_reg * float(np.sum((self.betas_ ** 2) * reg_em[None, :]))
                + 0.5 * 1e-4 * float(np.sum((self.omegas_ ** 2) * reg_dr[None, :]))
            )
            pen_ll = float(np.sum(lse)) - pen
            if abs(pen_ll - prev_ll) <= self.tol * (1.0 + abs(prev_ll)):
                break
            prev_ll = pen_ll

            gamma_ent = np.exp(ll_ent - lse)
            self.pi_ = np.clip(np.mean(gamma_ent, axis=0), 1e-8, 1.0)
            self.pi_ /= self.pi_.sum()
            gamma_obs = np.repeat(gamma_ent, lengths, axis=0)

            for k in range(self.K):
                wk = gamma_obs[:, k]
                def obj_em(b):
                    eta = np.clip(X @ b, -20.0, 20.0)
                    mu = np.exp(eta)
                    nll = -float(np.sum(wk * (y * eta - mu))) + 0.5 * self.l2_reg * float(np.sum((b ** 2) * reg_em))
                    grad = X.T @ (wk * (mu - y)) + self.l2_reg * (b * reg_em)
                    return nll, grad
                self.betas_[k] = minimize(obj_em, self.betas_[k], method="L-BFGS-B", jac=True, options={"maxiter": 40}).x

                def obj_dr(w):
                    eta = np.clip(U @ w, -25.0, 25.0)
                    nll = -float(np.sum(wk * (d * eta - np.logaddexp(0.0, eta)))) + 0.5 * 1e-4 * float(np.sum((w ** 2) * reg_dr))
                    grad = U.T @ (wk * (expit(eta) - d)) + 1e-4 * (w * reg_dr)
                    return nll, grad
                self.omegas_[k] = minimize(obj_dr, self.omegas_[k], method="L-BFGS-B", jac=True, options={"maxiter": 40}).x

        return self

    @property
    def n_parameters(self) -> int:
        return (self.K - 1) + self.K * self.betas_.shape[1] + self.K * self.omegas_.shape[1]

    def score(self, df: pd.DataFrame, emit_cols, drop_cols) -> float:
        y, X, d, U, _, starts, lf = self._pack(df, emit_cols, drop_cols)
        ll_ent = np.empty((len(starts), self.K))
        for k in range(self.K):
            eta_e = np.clip(X @ self.betas_[k], -20.0, 20.0)
            eta_d = np.clip(U @ self.omegas_[k], -25.0, 25.0)
            ll_obs = (y * eta_e - np.exp(eta_e) - lf) + (d * eta_d - np.logaddexp(0.0, eta_d))
            ll_ent[:, k] = np.add.reduceat(ll_obs, starts) + np.log(np.clip(self.pi_[k], 1e-12, 1.0))
        return float(np.sum(logsumexp(ll_ent, axis=1)))

    def evaluate_year5_causal(self, df_full: pd.DataFrame, emit_cols, drop_cols, cutoff: float = 4.0, include_past_survival: bool = True) -> dict:
        surv_ids = set(df_full.loc[df_full["year"] > cutoff, "PolID"].unique())
        sub = df_full[df_full["PolID"].isin(surv_ids)].copy()
        tr_sub = sub[sub["year"] <= cutoff]
        te_sub = sub[sub["year"] > cutoff]

        y_tr, X_tr, _, U_tr, _, starts_tr, lf_tr = self._pack(tr_sub, emit_cols, drop_cols)
        log_post = np.empty((len(starts_tr), self.K))
        for k in range(self.K):
            eta_e = np.clip(X_tr @ self.betas_[k], -20.0, 20.0)
            ll_obs = y_tr * eta_e - np.exp(eta_e) - lf_tr
            if include_past_survival:
                eta_d = np.clip(U_tr @ self.omegas_[k], -25.0, 25.0)
                ll_obs = ll_obs - np.logaddexp(0.0, eta_d)
            log_post[:, k] = np.add.reduceat(ll_obs, starts_tr) + np.log(np.clip(self.pi_[k], 1e-12, 1.0))
        log_post -= logsumexp(log_post, axis=1, keepdims=True)
        w_post = np.exp(log_post)

        tr_order = tr_sub.drop_duplicates("PolID")["PolID"].to_numpy()
        te_sub = te_sub.set_index("PolID").loc[tr_order].reset_index()
        y_te = te_sub["NClaims1"].to_numpy(dtype=float)
        X_te = np.column_stack([np.ones(len(te_sub)), te_sub[emit_cols].to_numpy(dtype=float)])

        mu_te = np.column_stack([np.exp(np.clip(X_te @ self.betas_[k], -20.0, 20.0)) for k in range(self.K)])
        pred_y = np.sum(w_post * mu_te, axis=1)
        ll_te = np.column_stack([y_te * np.clip(X_te @ self.betas_[k], -20.0, 20.0) - mu_te[:, k] - gammaln(y_te + 1.0) for k in range(self.K)])
        return {
            "oos_ll_per_obs": float(np.mean(logsumexp(log_post + ll_te, axis=1))),
            "mean_deviance": _poisson_deviance(y_te, pred_y),
            "rmse": float(np.sqrt(np.mean((y_te - pred_y) ** 2))),
            "cal_ratio": float(np.sum(pred_y) / np.sum(y_te)),
        }


# =========================================================================
# Leak-Free Year-5 Temporal Hold-Out Evaluator for FastUnbalancedGLMHMM
# =========================================================================
def evaluate_motor_year5_qnem(
    model,
    df_surv: pd.DataFrame,
    y_col: str,
    emit_cols,
    trans_cols,
    drop_cols,
    deviance_type: str = "poisson",
    include_past_survival: bool = True,
) -> dict:
    """
    Strictly causal Year-5 evaluation using each surviving policy's Years 1..4 history.
    Uses exact marginalization over D_{i,5} in {0, 1} for OOS emission log-likelihood
    via public model.score() / model.predict() APIs only.
    """
    ds_full = PanelDataset.from_dataframe(
        df=df_surv, id_col="PolID", time_col="year", y_col=y_col,
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="non_renewal", dropout_cov_cols=drop_cols,
    )
    preds_list = model.predict(
        ds_full, mode="predicted", include_dropout=False, include_past_survival=include_past_survival
    )
    y_te = np.array([seq.y[-1] for seq in ds_full], dtype=float)
    p_te = np.array([p[-1] for p in preds_list], dtype=float)

    # Exact causal OOS emission log-likelihood on Year 5
    df_tr_surv = df_surv[df_surv["year"] <= CUTOFF_YEAR].copy()
    ds_tr_surv = PanelDataset.from_dataframe(
        df=df_tr_surv, id_col="PolID", time_col="year", y_col=y_col,
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="non_renewal", dropout_cov_cols=drop_cols,
    )

    if not include_past_survival or model.omegas_ is None:
        ll_full = model.score(ds_full, include_dropout=False)
        ll_tr = model.score(ds_tr_surv, include_dropout=False)
        oos_ll_per_obs = (ll_full - ll_tr) / len(y_te)
    else:
        # P(Y_5 | Y_{1:4}, D_{1:4}=0) = [P(Y_{1:5}, D_{1:4}=0, D_5=0) + P(Y_{1:5}, D_{1:4}=0, D_5=1)] / P(Y_{1:4}, D_{1:4}=0)
        df_d0 = df_surv.copy()
        df_d1 = df_surv.copy()
        df_d0.loc[df_d0["year"] > CUTOFF_YEAR, "non_renewal"] = 0.0
        df_d1.loc[df_d1["year"] > CUTOFF_YEAR, "non_renewal"] = 1.0

        ds_d0 = PanelDataset.from_dataframe(
            df=df_d0, id_col="PolID", time_col="year", y_col=y_col,
            emit_cols=emit_cols, trans_cols=trans_cols,
            dropout_col="non_renewal", dropout_cov_cols=drop_cols,
        )
        ds_d1 = PanelDataset.from_dataframe(
            df=df_d1, id_col="PolID", time_col="year", y_col=y_col,
            emit_cols=emit_cols, trans_cols=trans_cols,
            dropout_col="non_renewal", dropout_cov_cols=drop_cols,
        )

        # Compute per-entity log-likelihoods cleanly
        total_oos_ll = 0.0
        for s0, s1, str_ in zip(ds_d0, ds_d1, ds_tr_surv):
            ll0 = model.score(PanelDataset([s0]), include_dropout=True)
            ll1 = model.score(PanelDataset([s1]), include_dropout=True)
            llt = model.score(PanelDataset([str_]), include_dropout=True)
            total_oos_ll += float(np.logaddexp(ll0, ll1) - llt)
        oos_ll_per_obs = total_oos_ll / len(y_te)

    mean_dev = (
        _poisson_deviance(y_te, p_te)
        if deviance_type == "poisson"
        else _tweedie_deviance(y_te, p_te, p=TWEEDIE_POWER)
    )
    return {
        "oos_ll_per_obs": oos_ll_per_obs,
        "mean_deviance": mean_dev,
        "rmse": float(np.sqrt(np.mean((y_te - p_te) ** 2))),
        "cal_ratio": float(np.sum(p_te) / np.sum(y_te)),
    }


def main():
    print("=== Application 1: Full Spanish Motor Portfolio (uglmhmm_qnem v0.2.0) ===")
    print("Backend:", backend_info())

    df = pd.read_csv(DATA_PATH, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.sort_values(["PolID", "year"]).drop_duplicates(subset=["PolID", "year"], keep="last")
    df["non_renewal"] = (1 - df["Retention"].astype(int)).astype(float)
    df["claims_scaled"] = df["Claims1"].astype(float).clip(lower=0.0) / TWEEDIE_SCALE

    df["age_z"] = _std(df["Age_client"].astype(float))
    df["car_age_z"] = _std(df["age_of_car_M"].astype(float))
    df["power_z"] = _std(df["Car_power_M"].astype(float))
    df["seniority_z"] = _std(df["Client_Seniority"].astype(float))

    emit_cols = ["gender", "age_z", "car_age_z", "power_z", "Car_2ndDriver_M", "seniority_z"]
    trans_cols = ["age_z", "seniority_z", "car_age_z"]
    drop_cols = ["age_z", "seniority_z", "Car_2ndDriver_M"]

    df_tr = df[df["year"] <= CUTOFF_YEAR].copy()
    surv_ids = set(df.loc[df["year"] > CUTOFF_YEAR, "PolID"].unique())
    df_surv = df[df["PolID"].isin(surv_ids)].copy()
    df_te = df[df["year"] > CUTOFF_YEAR].copy()

    print(
        f"Full Portfolio: M={df['PolID'].nunique():,} policies, N={len(df):,} obs | "
        f"Train (yr<=4): {len(df_tr):,} obs (mean NClaims1={df_tr['NClaims1'].mean():.5f}) | "
        f"Test (yr=5): {len(df_te):,} policies ({int(df_te['NClaims1'].sum())} claims, mean={df_te['NClaims1'].mean():.5f})"
    )

    tr_f = PanelDataset.from_dataframe(
        df=df_tr, id_col="PolID", time_col="year", y_col="NClaims1",
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="non_renewal", dropout_cov_cols=drop_cols,
    )
    print("Train PanelDataset summary:", tr_f.summary())

    # ------------------------------------------------------------------
    # PART 1A: CLAIM FREQUENCY (FULL 40,284 POLICIES)
    # ------------------------------------------------------------------
    qnem_common = dict(
        informative_dropout=True,
        emission_l2_reg=0.05,
        dropout_l2_reg=1e-4,
        solver="qnem",
        max_iter=200,
        tol=1e-6,
        gtol=1e-5,
        use_numba=True,
        random_state=42,
    )

    freq_qnem_models = {
        "Pooled Poisson GLM (K=1)": FastHomogeneousUGLMHMM(
            n_states=1, family="poisson", n_init=1, **qnem_common
        ),
        "U-GLM-HMM Homog. Poisson (K=2)": FastHomogeneousUGLMHMM(
            n_states=2, family="poisson", n_init=3, **qnem_common
        ),
        "U-GLM-HMM AR Diag-Ref Poisson (K=2)": FastAutoregressiveUGLMHMM(
            n_states=2, family="poisson", parameterization="diagonal_reference",
            ar_transform="log1p", transition_l2_reg=0.1, n_init=3, **qnem_common
        ),
        "U-GLM-HMM AR Diag-Ref Poisson (K=3)": FastAutoregressiveUGLMHMM(
            n_states=3, family="poisson", parameterization="diagonal_reference",
            ar_transform="log1p", transition_l2_reg=0.2, n_init=3, **qnem_common
        ),
        "U-GLM-HMM AR Extended Poisson (K=3)": FastAutoregressiveUGLMHMM(
            n_states=3, family="poisson", parameterization="source_target",
            ar_transform="log1p", transition_l2_reg=0.2, n_init=3, **qnem_common
        ),
        "U-GLM-HMM Homog. NB2 (K=2)": FastHomogeneousUGLMHMM(
            n_states=2, family="negative_binomial", n_init=3, **qnem_common
        ),
    }

    rows_a = []
    solver_rows = []

    # 1) Fit non-HMM panel baselines
    print("\nFitting panel baselines (GLMM marginal, GLMM shared-parameter, Static Mixture K=2)...")
    for bname, bmod in (
        ("Random-Intercept Poisson GLMM (marg. exit)", VectorizedPoissonGLMM(n_quad=21, l2_reg=0.05, shared_exit=False)),
        ("Shared-Param. Random-Intercept GLMM", VectorizedPoissonGLMM(n_quad=21, l2_reg=0.05, shared_exit=True)),
        ("Static Finite-Mixture Poisson (K=2)", StaticFiniteMixturePoisson(n_states=2, l2_reg=0.05)),
    ):
        t0 = time.perf_counter()
        bmod.fit(df_tr, emit_cols, drop_cols)
        el = time.perf_counter() - t0
        ll_tr = bmod.score(df_tr, emit_cols, drop_cols)
        nu = bmod.n_parameters
        ev = bmod.evaluate_year5_causal(df, emit_cols, drop_cols, cutoff=CUTOFF_YEAR)
        rows_a.append({
            "model": bname,
            "n_params": nu,
            "aic": -2.0 * ll_tr + 2.0 * nu,
            "bic_N": -2.0 * ll_tr + nu * np.log(len(df_tr)),
            "bic_M": -2.0 * ll_tr + nu * np.log(df_tr["PolID"].nunique()),
            **ev,
            "elapsed_sec": el,
        })
        if isinstance(bmod, VectorizedPoissonGLMM):
            print(f"  {bname}: sigma_u={bmod.sigma_u_:.4f}, gamma_exit={bmod.gamma_exit_:.4f} ({el:.1f}s)")

    # 2) Fit uglmhmm_qnem frequency models
    fitted_freq = {}
    for name, mod in freq_qnem_models.items():
        print(f"Fitting {name}...")
        mod.fit(tr_f)
        fitted_freq[name] = mod
        ss = mod.solver_summary()
        solver_rows.append({"panel": "Motor-Freq", "model": name, **ss})

        ll_tr = mod.score(tr_f, include_dropout=True)
        nu = mod.n_parameters
        ev = evaluate_motor_year5_qnem(
            mod, df_surv, "NClaims1", emit_cols, trans_cols, drop_cols,
            deviance_type="poisson", include_past_survival=True,
        )
        rows_a.append({
            "model": name,
            "n_params": nu,
            "aic": -2.0 * ll_tr + 2.0 * nu,
            "bic_N": -2.0 * ll_tr + nu * np.log(tr_f.n_obs),
            "bic_M": -2.0 * ll_tr + nu * np.log(tr_f.n_entities),
            **ev,
            "elapsed_sec": ss["elapsed_sec"],
        })

    df_a = pd.DataFrame(rows_a).set_index("model")
    print("\n--- Part 1A: Full-Portfolio Claim Frequency (M=40,284; Year-5 Causal Filter w/ Past Survival) ---")
    print(df_a.round(4).to_string())
    df_a.to_csv(os.path.join(OUT_DIR, "app1_motor_full_freq.csv"))

    # Past-survival causal filter ablation
    print("\n--- Past-Survival Ablation on Year-5 Causal Filter (Full Portfolio) ---")
    for mname in ("U-GLM-HMM Homog. Poisson (K=2)", "U-GLM-HMM AR Diag-Ref Poisson (K=3)", "U-GLM-HMM Homog. NB2 (K=2)"):
        mod = fitted_freq[mname]
        ev0 = evaluate_motor_year5_qnem(mod, df_surv, "NClaims1", emit_cols, trans_cols, drop_cols, "poisson", False)
        ev1 = evaluate_motor_year5_qnem(mod, df_surv, "NClaims1", emit_cols, trans_cols, drop_cols, "poisson", True)
        print(
            f"{mname:38s} | No-Surv: LL={ev0['oos_ll_per_obs']:.4f}, Dev={ev0['mean_deviance']:.4f}, Cal={ev0['cal_ratio']:.4f} "
            f"| With-Surv: LL={ev1['oos_ll_per_obs']:.4f}, Dev={ev1['mean_deviance']:.4f}, Cal={ev1['cal_ratio']:.4f}"
        )

    # Quantile pseudo-residuals for Homog. NB2 (K=2) and AR Diag-Ref (K=3)
    ds_surv_f = PanelDataset.from_dataframe(
        df=df_surv, id_col="PolID", time_col="year", y_col="NClaims1",
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="non_renewal", dropout_cov_cols=drop_cols,
    )
    print("\n--- Causal Quantile Pseudo-Residuals (Surviving Cohort) ---")
    for mname in ("Pooled Poisson GLM (K=1)", "U-GLM-HMM Homog. Poisson (K=2)", "U-GLM-HMM Homog. NB2 (K=2)"):
        qr = fitted_freq[mname].quantile_residuals(ds_surv_f, include_past_survival=True, random_state=42)
        print(f"  {mname:35s} -> {qr['summary']}")

    # ------------------------------------------------------------------
    # PART 1B: AGGREGATE CLAIM COST VIA TWEEDIE (p=1.5, FULL 40,284 POLICIES)
    # ------------------------------------------------------------------
    print(f"\n=== Part 1B: Full-Portfolio Tweedie (p={TWEEDIE_POWER}) Aggregate Cost ===")
    tr_tw = PanelDataset.from_dataframe(
        df=df_tr, id_col="PolID", time_col="year", y_col="claims_scaled",
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="non_renewal", dropout_cov_cols=drop_cols,
    )
    tw_models = {
        "Pooled Tweedie GLM (K=1)": FastHomogeneousUGLMHMM(
            n_states=1, family="tweedie", family_kwargs={"power": TWEEDIE_POWER},
            n_init=1, **qnem_common
        ),
        "U-GLM-HMM Homog. Tweedie (K=2)": FastHomogeneousUGLMHMM(
            n_states=2, family="tweedie", family_kwargs={"power": TWEEDIE_POWER},
            n_init=2, **qnem_common
        ),
        "U-GLM-HMM AR Diag-Ref Tweedie (K=2)": FastAutoregressiveUGLMHMM(
            n_states=2, family="tweedie", family_kwargs={"power": TWEEDIE_POWER},
            parameterization="diagonal_reference", ar_transform="log1p",
            transition_l2_reg=0.1, n_init=2, **qnem_common
        ),
    }

    rows_b = []
    for name, mod in tw_models.items():
        print(f"Fitting {name}...")
        mod.fit(tr_tw)
        ss = mod.solver_summary()
        solver_rows.append({"panel": "Motor-Tweedie", "model": name, **ss})

        ll_tr = mod.score(tr_tw, include_dropout=True)
        nu = mod.n_parameters
        ev = evaluate_motor_year5_qnem(
            mod, df_surv, "claims_scaled", emit_cols, trans_cols, drop_cols,
            deviance_type="tweedie", include_past_survival=True,
        )
        rows_b.append({
            "model": name,
            "n_params": nu,
            "aic": -2.0 * ll_tr + 2.0 * nu,
            "bic_N": -2.0 * ll_tr + nu * np.log(tr_tw.n_obs),
            "bic_M": -2.0 * ll_tr + nu * np.log(tr_tw.n_entities),
            **ev,
            "elapsed_sec": ss["elapsed_sec"],
        })

    df_b = pd.DataFrame(rows_b).set_index("model")
    print("\n--- Part 1B: Full-Portfolio Tweedie Aggregate Cost Comparison ---")
    print(df_b.round(4).to_string())
    df_b.to_csv(os.path.join(OUT_DIR, "app1_motor_full_tweedie.csv"))

    df_sol = pd.DataFrame(solver_rows)
    print("\n--- Solver Convergence Diagnostics (uglmhmm_qnem) ---")
    cols_show = ["panel", "model", "converged", "n_iter", "n_fallbacks", "scaled_grad_inf_norm", "elapsed_sec"]
    print(df_sol[[c for c in cols_show if c in df_sol.columns]].to_string(index=False))
    df_sol.to_csv(os.path.join(OUT_DIR, "app1_motor_solver_diagnostics.csv"), index=False)


if __name__ == "__main__":
    main()