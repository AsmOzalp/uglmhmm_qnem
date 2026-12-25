"""
Applications 2 & 3 Diagnostics with uglmhmm_qnem (v0.2.0):
1) Solver benchmark (U-EM vs. SQUAREM vs. safeguarded U-QNEM) on pbcseq and EmplUK.
2) PBC (Mayo Clinic):
   - Shared-Parameter Random-Intercept Gamma GLMM (exit linked via gamma * u_i).
   - Entity-clustered Sandwich SEs for K=3 Gamma Diag-Ref + log(Delta_t).
   - Causal quantile pseudo-residuals (KS test & lag-1 autocorrelation).
   - Conditional independence sensitivity check: adding current log(bili_{i,t})
     into the exit hazard u_{i,t}.
3) EmplUK (Arellano & Bond):
   - K=3 Homogeneous Gaussian B-spline U-GLM-HMM with Sandwich SE boundary
     detection (Q -> I_3) and causal quantile pseudo-residuals.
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
    FastHeterogeneousUGLMHMM,
    FastHomogeneousUGLMHMM,
    PanelDataset,
    backend_info,
    benchmark_solvers,
    bspline_basis,
    causal_out_of_sample_metrics,
)

PBC_PATH = os.path.join(ROOT_DIR, "data", "pbcseq.csv")
EMPLUK_PATH = os.path.join(ROOT_DIR, "data", "EmplUK.csv")
OUT_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def _std(s: pd.Series) -> pd.Series:
    sd = float(s.std())
    return (s - float(s.mean())) / (sd if sd > 1e-12 else 1.0)


def _gamma_logpdf(y: np.ndarray, eta: np.ndarray, phi: float) -> np.ndarray:
    """Gamma(log-link) log-density with dispersion phi = 1 / shape."""
    shape = 1.0 / max(phi, 1e-8)
    mu = np.exp(np.clip(eta, -15.0, 15.0))
    return (
        shape * np.log(shape)
        - gammaln(shape)
        + (shape - 1.0) * np.log(np.clip(y, 1e-12, None))
        - shape * np.clip(eta, -15.0, 15.0)
        - shape * (y / mu)
    )


def _gamma_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu_c = np.clip(mu, 1e-12, None)
    y_c = np.clip(y, 1e-12, None)
    return float(2.0 * np.mean((y_c - mu_c) / mu_c - np.log(y_c / mu_c)))


class SharedParamGammaGLMM:
    """
    Exact marginal MLE Shared-Parameter Random-Intercept Gamma GLMM (25-pt GH):
      log mu_{i,t}(u_i) = x_{i,t}^T beta + u_i,
      logit h_{i,t}(u_i) = u_{i,t}^T omega + gamma_exit * u_i.
    """

    def __init__(self, n_quad: int = 25):
        self.n_quad = int(n_quad)
        nodes, weights = np.polynomial.hermite.hermgauss(self.n_quad)
        self._gh_nodes = np.sqrt(2.0) * nodes
        self._log_gh_w = np.log(weights / np.sqrt(np.pi))

    @staticmethod
    def _pack(df: pd.DataFrame, emit_cols, drop_cols):
        y = df["bili"].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(df)), df[emit_cols].to_numpy(dtype=float)])
        d = df["clinical_exit"].to_numpy(dtype=float)
        U = np.column_stack([np.ones(len(df)), df[drop_cols].to_numpy(dtype=float)])
        lengths = df.groupby("id", sort=False).size().to_numpy(dtype=int)
        starts = np.cumsum(np.concatenate(([0], lengths[:-1])))
        return y, X, d, U, lengths, starts

    def fit(self, df_train: pd.DataFrame, emit_cols, drop_cols):
        y, X, d, U, _, starts = self._pack(df_train, emit_cols, drop_cols)
        p_em, p_dr = X.shape[1], U.shape[1]
        b0 = np.zeros(p_em); b0[0] = np.log(np.mean(y))
        w0 = np.zeros(p_dr); w0[0] = -2.5
        init_vec = np.concatenate([b0, [np.log(0.3), np.log(0.8)], w0, [1.0]])

        def neg_ll(params):
            beta = params[:p_em]
            phi = float(np.exp(np.clip(params[p_em], -7.0, 4.0)))
            su = float(np.exp(np.clip(params[p_em + 1], -7.0, 3.0)))
            omega = params[p_em + 2 : p_em + 2 + p_dr]
            gam = float(np.clip(params[-1], -10.0, 10.0))

            u_grid = su * self._gh_nodes
            eta_em = (X @ beta)[:, None] + u_grid[None, :]
            ll_em = _gamma_logpdf(y[:, None], eta_em, phi)

            eta_ex = np.clip((U @ omega)[:, None] + (gam * u_grid)[None, :], -25.0, 25.0)
            ll_ex = d[:, None] * eta_ex - np.logaddexp(0.0, eta_ex)

            ll_ent = np.add.reduceat(ll_em + ll_ex, starts, axis=0)
            val = -float(np.sum(logsumexp(ll_ent + self._log_gh_w[None, :], axis=1)))
            return val if np.isfinite(val) else 1e12

        res = minimize(neg_ll, init_vec, method="L-BFGS-B", options={"maxiter": 400})
        self.beta_ = res.x[:p_em].copy()
        self.phi_ = float(np.exp(np.clip(res.x[p_em], -7.0, 4.0)))
        self.sigma_u_ = float(np.exp(np.clip(res.x[p_em + 1], -7.0, 3.0)))
        self.omega_ = res.x[p_em + 2 : p_em + 2 + p_dr].copy()
        self.gamma_exit_ = float(res.x[-1])
        self.n_parameters_ = p_em + 2 + p_dr + 1
        return self

    def score(self, df: pd.DataFrame, emit_cols, drop_cols) -> float:
        y, X, d, U, _, starts = self._pack(df, emit_cols, drop_cols)
        u_grid = self.sigma_u_ * self._gh_nodes
        ll_em = _gamma_logpdf(y[:, None], (X @ self.beta_)[:, None] + u_grid[None, :], self.phi_)
        eta_ex = np.clip((U @ self.omega_)[:, None] + (self.gamma_exit_ * u_grid)[None, :], -25.0, 25.0)
        ll_ex = d[:, None] * eta_ex - np.logaddexp(0.0, eta_ex)
        ll_ent = np.add.reduceat(ll_em + ll_ex, starts, axis=0)
        return float(np.sum(logsumexp(ll_ent + self._log_gh_w[None, :], axis=1)))

    def evaluate_causal_oos(self, df_test: pd.DataFrame, emit_cols, drop_cols) -> dict:
        u_grid = self.sigma_u_ * self._gh_nodes
        y_list, p_list = [], []
        total_ll = 0.0
        for _, grp in df_test.groupby("id", sort=False):
            y = grp["bili"].to_numpy(dtype=float)
            X = np.column_stack([np.ones(len(grp)), grp[emit_cols].to_numpy(dtype=float)])
            U = np.column_stack([np.ones(len(grp)), grp[drop_cols].to_numpy(dtype=float)])
            log_post = self._log_gh_w.copy()
            preds = np.empty(len(grp), dtype=float)
            for t in range(len(grp)):
                eta_tq = (X[t] @ self.beta_) + u_grid
                w_post = np.exp(log_post - logsumexp(log_post))
                preds[t] = float(np.sum(w_post * np.exp(np.clip(eta_tq, -15.0, 15.0))))
                ll_em_t = _gamma_logpdf(y[t], eta_tq, self.phi_)
                total_ll += float(logsumexp(log_post + ll_em_t) - logsumexp(log_post))
                # Update with emission + past survival (D_{i,t} = 0 for future t+1)
                eta_ex_t = np.clip((U[t] @ self.omega_) + self.gamma_exit_ * u_grid, -25.0, 25.0)
                log_surv_t = -np.logaddexp(0.0, eta_ex_t)
                log_post = log_post + ll_em_t + log_surv_t
                log_post -= logsumexp(log_post)
            y_list.append(y)
            p_list.append(preds)
        y_all = np.concatenate(y_list)
        p_all = np.concatenate(p_list)
        return {
            "oos_ll_per_obs": total_ll / len(y_all),
            "mean_deviance": _gamma_deviance(y_all, p_all),
            "rmse": float(np.sqrt(np.mean((y_all - p_all) ** 2))),
            "mae": float(np.mean(np.abs(y_all - p_all))),
        }


def load_pbc_df():
    df = pd.read_csv(PBC_PATH)
    df = df.dropna(subset=["id", "day", "bili", "age", "sex", "albumin", "protime", "status"]).copy()
    df["time_years"] = df["day"].astype(float) / 365.25
    df = df.sort_values(["id", "time_years"]).drop_duplicates(subset=["id", "time_years"], keep="last")
    df = df[df["bili"] > 0].copy()

    is_last = df.groupby("id").cumcount(ascending=False) == 0
    df["clinical_exit"] = (is_last & (df["status"].isin([1, 2]))).astype(float)
    df["female"] = (df["sex"].astype(str).str.lower().str.startswith("f")).astype(float)
    df["trt_drug"] = (pd.to_numeric(df["trt"], errors="coerce").fillna(0) == 1).astype(float)
    df["age_z"] = _std(df["age"].astype(float))
    df["albumin_z"] = _std(df["albumin"].astype(float))
    df["protime_z"] = _std(df["protime"].astype(float))
    df["log_bili_z"] = _std(np.log(df["bili"].astype(float)))
    return df


def load_empluk_df():
    df = pd.read_csv(EMPLUK_PATH)
    df = df.dropna(subset=["firm", "year", "emp", "wage", "capital", "output"]).copy()
    df = df[(df["emp"] > 0) & (df["wage"] > 0) & (df["capital"] > 0) & (df["output"] > 0)].copy()
    df = df.sort_values(["firm", "year"]).drop_duplicates(subset=["firm", "year"], keep="last")

    df["log_emp"] = np.log(df["emp"].astype(float))
    df["log_wage_z"] = _std(np.log(df["wage"].astype(float)))
    df["log_capital_z"] = _std(np.log(df["capital"].astype(float)))
    df["log_output_z"] = _std(np.log(df["output"].astype(float)))

    sp_mat, sp_names = bspline_basis(df["log_capital_z"].to_numpy(), df=4, degree=3, include_intercept=False)
    for j, name in enumerate(sp_names):
        df[f"cap_{name}"] = sp_mat[:, j]
    emit_cols = [f"cap_{name}" for name in sp_names] + ["log_wage_z", "log_output_z"]
    return df, emit_cols


def main():
    print("=== Applications 2 & 3 Diagnostics (uglmhmm_qnem v0.2.0) ===")
    print("Backend:", backend_info())

    # ------------------------------------------------------------------
    # PART A: PBC (MAYO CLINIC)
    # ------------------------------------------------------------------
    df_pbc = load_pbc_df()
    emit_pbc = ["age_z", "female", "trt_drug", "albumin_z", "protime_z"]
    trans_pbc = ["age_z", "trt_drug", "albumin_z"]
    drop_pbc = ["age_z", "albumin_z"]

    ds_pbc = PanelDataset.from_dataframe(
        df=df_pbc, id_col="id", time_col="time_years", y_col="bili",
        emit_cols=emit_pbc, trans_cols=trans_pbc,
        dropout_col="clinical_exit", dropout_cov_cols=drop_pbc,
    )
    tr_g, te_g = ds_pbc.train_test_split_by_entity(test_size=0.25, random_state=2026)

    # 1) Solver benchmark on PBC (K=3 Gamma Diag-Ref + logGap)
    print("\n--- 1) Solver Benchmark on PBC (K=3 Gamma Diag-Ref + logGap) ---")
    pbc_kwargs = dict(
        n_states=3,
        family="gamma",
        transition_type="heterogeneous",
        parameterization="diagonal_reference",
        include_log_delta_t=True,
        informative_dropout=True,
        transition_l2_reg=0.2,
        n_init=3,
        max_iter=300,
        tol=1e-6,
        gtol=1e-5,
        random_state=42,
    )
    bench_pbc = benchmark_solvers(tr_g, pbc_kwargs, solvers=("uem", "squarem", "qnem"))
    print(bench_pbc.to_string(index=False))
    bench_pbc.to_csv(os.path.join(OUT_DIR, "benchmark_solvers_pbc.csv"), index=False)

    # 2) Fit K=3 Gamma Diag-Ref via QNEM + Sandwich SE + Quantile Residuals
    mod_pbc = FastHeterogeneousUGLMHMM(
        n_states=3, family="gamma", parameterization="diagonal_reference",
        include_log_delta_t=True, informative_dropout=True,
        transition_l2_reg=0.2, solver="qnem", n_init=10, max_iter=300,
        tol=1e-6, gtol=1e-5, random_state=42,
    ).fit(tr_g)

    print("\n--- 2) PBC K=3 Gamma Diag-Ref (U-QNEM) Solver & OOS Summary ---")
    print("Solver:", mod_pbc.solver_summary())
    oos_pbc = causal_out_of_sample_metrics(mod_pbc, te_g, include_past_survival=True)
    print("Causal OOS (w/ past survival):", oos_pbc)

    sw_pbc = mod_pbc.sandwich_se(tr_g)
    print(
        f"Sandwich SE Diagnostics | PSD={sw_pbc['is_psd']} | cond={sw_pbc['condition_number']:.2e} "
        f"| min_eig={sw_pbc['min_eig']:.2e} | n_boundary={sw_pbc['n_boundary_params']}"
    )
    print(sw_pbc["summary"].round(4).to_string())
    sw_pbc["summary"].to_csv(os.path.join(OUT_DIR, "pbc_k3_sandwich_se.csv"))

    qr_pbc = mod_pbc.quantile_residuals(te_g, include_past_survival=True, random_state=42)
    print("PBC Held-Out Causal Quantile Pseudo-Residuals:", qr_pbc["summary"])

    # 3) Conditional Independence Sensitivity Check: include current log(bili_{i,t}) in exit u_{i,t}
    print("\n--- 3) PBC Conditional Independence Sensitivity: Adding Current log(bili_{i,t}) to Exit ---")
    ds_pbc_sens = PanelDataset.from_dataframe(
        df=df_pbc, id_col="id", time_col="time_years", y_col="bili",
        emit_cols=emit_pbc, trans_cols=trans_pbc,
        dropout_col="clinical_exit", dropout_cov_cols=drop_pbc + ["log_bili_z"],
    )
    tr_s, te_s = ds_pbc_sens.train_test_split_by_entity(test_size=0.25, random_state=2026)
    mod_sens = FastHeterogeneousUGLMHMM(
        n_states=3, family="gamma", parameterization="diagonal_reference",
        include_log_delta_t=True, informative_dropout=True,
        transition_l2_reg=0.2, solver="qnem", n_init=10, max_iter=300,
        tol=1e-6, gtol=1e-5, random_state=42,
    ).fit(tr_s)
    print(f"Baseline (u=[age, alb])        | nu={mod_pbc.n_parameters} | AIC={mod_pbc.aic(tr_g):.2f} | BIC={mod_pbc.bic(tr_g):.2f} | OOS={oos_pbc}")
    oos_sens = causal_out_of_sample_metrics(mod_sens, te_s, include_past_survival=True)
    print(f"Sensitivity (+current log_bili)| nu={mod_sens.n_parameters} | AIC={mod_sens.aic(tr_s):.2f} | BIC={mod_sens.bic(tr_s):.2f} | OOS={oos_sens}")
    print("Sensitivity Exit Table (omega_k):\n", mod_sens.dropout_table().round(4))

    # 4) Shared-Parameter Random-Intercept Gamma GLMM (apples-to-apples joint comparison)
    print("\n--- 4) PBC Shared-Parameter Random-Intercept Gamma GLMM (25-pt GH) ---")
    tr_ids_pbc = {s.entity_id for s in tr_g}
    df_pbc_tr = df_pbc[df_pbc["id"].isin(tr_ids_pbc)].copy()
    df_pbc_te = df_pbc[~df_pbc["id"].isin(tr_ids_pbc)].copy()

    t0 = time.perf_counter()
    sp_glmm = SharedParamGammaGLMM(n_quad=25).fit(df_pbc_tr, emit_pbc, drop_pbc)
    ll_sp = sp_glmm.score(df_pbc_tr, emit_pbc, drop_pbc)
    nu_sp = sp_glmm.n_parameters_
    ev_sp = sp_glmm.evaluate_causal_oos(df_pbc_te, emit_pbc, drop_pbc)
    print(
        f"Shared-Param Gamma GLMM | nu={nu_sp} | sigma_u={sp_glmm.sigma_u_:.4f} | gamma_exit={sp_glmm.gamma_exit_:.4f} "
        f"| AIC={-2*ll_sp + 2*nu_sp:.2f} | BIC={-2*ll_sp + nu_sp*np.log(len(df_pbc_tr)):.2f} "
        f"| OOS={ev_sp} ({time.perf_counter()-t0:.1f}s)"
    )

    # ------------------------------------------------------------------
    # PART B: EmplUK (ARELLANO & BOND)
    # ------------------------------------------------------------------
    print("\n=== Part B: EmplUK Solver Benchmark, Boundary Sandwich SE & Pseudo-Residuals ===")
    df_emp, emit_emp = load_empluk_df()
    ds_emp = PanelDataset.from_dataframe(
        df=df_emp, id_col="firm", time_col="year", y_col="log_emp",
        emit_cols=emit_emp, trans_cols=["log_wage_z", "log_output_z"],
    )
    tr_e, _ = ds_emp.temporal_holdout_split(cutoff_time=1982.0)

    emp_kwargs = dict(
        n_states=3,
        family="gaussian",
        transition_type="homogeneous",
        n_init=3,
        max_iter=300,
        tol=1e-6,
        gtol=1e-5,
        random_state=42,
    )
    bench_emp = benchmark_solvers(tr_e, emp_kwargs, solvers=("uem", "squarem", "qnem"))
    print("\n--- 5) Solver Benchmark on EmplUK (K=3 Homog. Gaussian B-Spline) ---")
    print(bench_emp.to_string(index=False))
    bench_emp.to_csv(os.path.join(OUT_DIR, "benchmark_solvers_empluk.csv"), index=False)

    mod_emp = FastHomogeneousUGLMHMM(
        n_states=3, family="gaussian", solver="qnem", n_init=10,
        max_iter=300, tol=1e-6, gtol=1e-5, random_state=42,
    ).fit(tr_e)
    print("\nEmplUK Homog. K=3 Solver:", mod_emp.solver_summary())
    print("Diagonal persistence Q_kk:", np.round(np.diag(mod_emp.Q_), 4))

    sw_emp = mod_emp.sandwich_se(tr_e)
    print(
        f"EmplUK Sandwich SE | PSD={sw_emp['is_psd']} | cond={sw_emp['condition_number']:.2e} "
        f"| n_boundary={sw_emp['n_boundary_params']}"
    )
    qr_emp = mod_emp.quantile_residuals(ds_emp, include_past_survival=False, random_state=42)
    print("EmplUK Causal Quantile Pseudo-Residuals (full panel):", qr_emp["summary"])


if __name__ == "__main__":
    main()