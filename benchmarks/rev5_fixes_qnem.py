"""
Revision 5 Verification Suite (uglmhmm_qnem v0.2.0):
1) PBC K in {2, 3, 4, 5, 6} scan (AIC, BIC, OOS, train/test pseudo-residual ACF(1)).
2) PBC K=3 Cluster Bootstrap (B=100) with Hungarian alignment to full-sample MLE,
   comparing Sandwich SE, Naive SE, Bootstrap SD, and robust Bootstrap IQR/1.349.
3) Sandwich SE vs. Naive SE 95% Empirical Coverage Simulation (R=200):
   (a) Well-specified Gamma (K=2, unbalanced Scenario 2)
   (b) Misspecified Poisson fit to overdispersed NB2 data (K=2, unbalanced)
4) K=3 Unbalanced Gamma (DGP-A Diag-Ref vs. DGP-B Target-Dep., R=50) with
   paired MCSE and t-statistics.
5) Full Motor Portfolio (M=40,284):
   (a) Re-run AR Diag-Ref Poisson (K=3) to clean convergence
   (b) Static Finite-Mixture Tweedie (p=1.5, K=2) benchmark for Panel B.
"""

import inspect
import os
import sys
import time

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.special import expit, gammaln, logsumexp

from uglmhmm_qnem import (
    FastAutoregressiveUGLMHMM,
    FastHeterogeneousUGLMHMM,
    FastHomogeneousUGLMHMM,
    PanelDataset,
    adjusted_rand_index,
    backend_info,
    causal_out_of_sample_metrics,
)

PBC_PATH = os.path.join(ROOT_DIR, "data", "pbcseq.csv")
MOTOR_PATH = os.path.join(ROOT_DIR, "data", "data_ex.csv")
OUT_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def _std(s: pd.Series) -> pd.Series:
    sd = float(s.std())
    return (s - float(s.mean())) / (sd if sd > 1e-12 else 1.0)


def _load_pbc():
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

    emit_cols = ["age_z", "female", "trt_drug", "albumin_z", "protime_z"]
    trans_cols = ["age_z", "trt_drug", "albumin_z"]
    drop_cols = ["age_z", "albumin_z"]
    ds = PanelDataset.from_dataframe(
        df=df, id_col="id", time_col="time_years", y_col="bili",
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="clinical_exit", dropout_cov_cols=drop_cols,
    )
    tr, te = ds.train_test_split_by_entity(test_size=0.25, random_state=2026)
    return ds, tr, te


# =========================================================================
# 1) PBC K in {2, 3, 4, 5, 6} SCAN
# =========================================================================
def run_pbc_k_scan(tr_g, te_g):
    print("\n=== 1) PBC K-Scan: K in {2, 3, 4, 5, 6} (Gamma, Diag-Ref + logGap + Exit) ===")
    rows = []
    mod_k3 = None
    for K in (2, 3, 4, 5, 6):
        t_reg = 0.1 if K == 2 else 0.2
        n_init = 10 if K <= 4 else 6
        mod = FastHeterogeneousUGLMHMM(
            n_states=K, family="gamma", parameterization="diagonal_reference",
            include_log_delta_t=True, informative_dropout=True,
            transition_l2_reg=t_reg, solver="qnem", n_init=n_init,
            max_iter=300, tol=1e-6, gtol=1e-5, random_state=42,
        ).fit(tr_g)
        if K == 3:
            mod_k3 = mod
        ss = mod.solver_summary()
        oos = causal_out_of_sample_metrics(mod, te_g, include_past_survival=True)
        qr_tr = mod.quantile_residuals(tr_g, include_past_survival=True, random_state=42)["summary"]
        qr_te = mod.quantile_residuals(te_g, include_past_survival=True, random_state=42)["summary"]
        rows.append({
            "K": K,
            "n_params": mod.n_parameters,
            "converged": ss["converged"],
            "scaled_grad": ss["scaled_grad_inf_norm"],
            "AIC": mod.aic(tr_g),
            "BIC_N": mod.bic(tr_g),
            "OOS_LL": oos["oos_ll_per_obs"],
            "Mean_Dev": oos["mean_deviance"],
            "RMSE": oos["rmse"],
            "MAE": oos["mae"],
            "train_ACF1": qr_tr["lag1_autocorr"],
            "test_ACF1": qr_te["lag1_autocorr"],
            "elapsed_sec": ss["elapsed_sec"],
        })
        print(
            f"  K={K} | nu={mod.n_parameters:2d} | conv={ss['converged']} | AIC={rows[-1]['AIC']:.2f} "
            f"| BIC={rows[-1]['BIC_N']:.2f} | OOS_LL={oos['oos_ll_per_obs']:.4f} | Dev={oos['mean_deviance']:.4f} "
            f"| tr_ACF1={qr_tr['lag1_autocorr']:.3f} | te_ACF1={qr_te['lag1_autocorr']:.3f} ({ss['elapsed_sec']:.1f}s)"
        )
    df_k = pd.DataFrame(rows)
    df_k.to_csv(os.path.join(OUT_DIR, "rev5_pbc_k_scan.csv"), index=False)
    return mod_k3


# =========================================================================
# 2) PBC K=3 ALIGNED CLUSTER BOOTSTRAP (B=100) vs. SANDWICH SE
# =========================================================================
def _extract_pbc_key_vec(mod):
    """Extract emission betas (3x6), log_phi (3), omegas (3x3), and Diag-Ref trans slopes (alb, logGap)."""
    # trans_cols = ["age_z", "trt_drug", "albumin_z"] + log_delta_t -> indices 2 and 3
    sw_df = mod.sandwich_se(mod._last_ds_ref)["summary"] if hasattr(mod, "_last_ds_ref") else None
    return sw_df


def run_pbc_bootstrap_vs_sandwich(tr_g, mod_k3, B: int = 100):
    print(f"\n=== 2) PBC K=3 Aligned Cluster Bootstrap (B={B}) vs. Sandwich SE ===")
    sw = mod_k3.sandwich_se(tr_g)
    sw_df = sw["summary"].set_index("parameter")

    # Reference signature per state for Hungarian alignment: [beta_intercept, log_phi, omega_intercept]
    ref_sig = np.column_stack([
        mod_k3.betas_[:, 0],
        np.log(mod_k3.dispersions_),
        mod_k3.omegas_[:, 0],
    ])
    ref_betas = mod_k3.betas_.copy()
    ref_logphi = np.log(mod_k3.dispersions_)
    ref_omegas = mod_k3.omegas_.copy()

    # Helper to pull Diag-Ref transition slopes from sandwich summary / model
    trans_names = [
        "trans[state_0]:albumin_z", "trans[state_1]:albumin_z", "trans[state_2]:albumin_z",
        "trans[state_0]:log_delta_t", "trans[state_1]:log_delta_t", "trans[state_2]:log_delta_t",
    ]

    seqs = list(tr_g)
    M = len(seqs)
    rng = np.random.default_rng(2026)

    boot_betas = []
    boot_logphi = []
    boot_omegas = []
    boot_trans_alb = []
    boot_trans_gap = []

    t0 = time.perf_counter()
    for b in range(B):
        idx = rng.integers(0, M, size=M)
        boot_ds = PanelDataset([seqs[i] for i in idx])
        try:
            mb = FastHeterogeneousUGLMHMM(
                n_states=3, family="gamma", parameterization="diagonal_reference",
                include_log_delta_t=True, informative_dropout=True,
                transition_l2_reg=0.2, solver="qnem", n_init=3,
                max_iter=200, tol=1e-5, gtol=1e-4, random_state=1000 + b,
            ).fit(boot_ds)
        except Exception:
            continue

        # Hungarian alignment to MLE states
        cand_sig = np.column_stack([
            mb.betas_[:, 0],
            np.log(mb.dispersions_),
            mb.omegas_[:, 0],
        ])
        cost = np.linalg.norm(ref_sig[:, None, :] - cand_sig[None, :, :], axis=2)
        _, perm = linear_sum_assignment(cost)

        boot_betas.append(mb.betas_[perm])
        boot_logphi.append(np.log(mb.dispersions_[perm]))
        boot_omegas.append(mb.omegas_[perm])

        # Extract transition slopes from fitted transition model or odds_ratios()
        or_df = mb.odds_ratios()
        # Fallback: read from parameter vector via sandwich_se? Too slow; use odds_ratios() or trans_slopes
        if "log_or" in or_df.columns:
            pass
        # Direct extraction via model's transition slopes if attribute exists, else odds_ratios()
        if hasattr(mb, "trans_slopes_") and mb.trans_slopes_ is not None:
            sl = np.asarray(mb.trans_slopes_)
            boot_trans_alb.append(sl[perm, 2])
            boot_trans_gap.append(sl[perm, 3])
        else:
            # Extract from log(odds_ratios)
            try:
                log_or = np.log(or_df.select_dtypes(include=[np.number]).to_numpy())
                if log_or.shape[0] == 3 and log_or.shape[1] >= 4:
                    boot_trans_alb.append(log_or[perm, 2])
                    boot_trans_gap.append(log_or[perm, 3])
            except Exception:
                pass

        if (b + 1) % 25 == 0:
            print(f"  Bootstrap progress: {b+1}/{B} ({time.perf_counter()-t0:.1f}s)")

    boot_betas = np.asarray(boot_betas)
    boot_logphi = np.asarray(boot_logphi)
    boot_omegas = np.asarray(boot_omegas)

    def _robust_se(arr):
        q75, q25 = np.percentile(arr, [75, 25], axis=0)
        return (q75 - q25) / 1.3489795

    rows = []
    emit_labels = ["intercept", "age_z", "female", "trt_drug", "albumin_z", "protime_z"]
    for k in range(3):
        for j, col in enumerate(emit_labels):
            pname = f"emit[state_{k}]:{col}"
            est = float(sw_df.loc[pname, "estimate"])
            se_sw = float(sw_df.loc[pname, "sandwich_se"])
            se_nv = float(sw_df.loc[pname, "naive_se"])
            se_bs = float(np.std(boot_betas[:, k, j], ddof=1))
            se_iqr = float(_robust_se(boot_betas[:, k, j]))
            rows.append(dict(param=pname, est=est, sandwich_se=se_sw, naive_se=se_nv, boot_sd=se_bs, boot_iqr_se=se_iqr))
        pname = f"disp[state_{k}]:log_phi"
        rows.append(dict(
            param=pname,
            est=float(sw_df.loc[pname, "estimate"]),
            sandwich_se=float(sw_df.loc[pname, "sandwich_se"]),
            naive_se=float(sw_df.loc[pname, "naive_se"]),
            boot_sd=float(np.std(boot_logphi[:, k], ddof=1)),
            boot_iqr_se=float(_robust_se(boot_logphi[:, k])),
        ))
    exit_labels = ["intercept", "age_z", "albumin_z"]
    for k in range(3):
        for j, col in enumerate(exit_labels):
            pname = f"exit[state_{k}]:{col}"
            rows.append(dict(
                param=pname,
                est=float(sw_df.loc[pname, "estimate"]),
                sandwich_se=float(sw_df.loc[pname, "sandwich_se"]),
                naive_se=float(sw_df.loc[pname, "naive_se"]),
                boot_sd=float(np.std(boot_omegas[:, k, j], ddof=1)),
                boot_iqr_se=float(_robust_se(boot_omegas[:, k, j])),
            ))

    if len(boot_trans_alb) >= 10:
        b_alb = np.asarray(boot_trans_alb)
        b_gap = np.asarray(boot_trans_gap)
        for k in range(3):
            for pname, arr in (
                (f"trans[state_{k}]:albumin_z", b_alb[:, k]),
                (f"trans[state_{k}]:log_delta_t", b_gap[:, k]),
            ):
                rows.append(dict(
                    param=pname,
                    est=float(sw_df.loc[pname, "estimate"]),
                    sandwich_se=float(sw_df.loc[pname, "sandwich_se"]),
                    naive_se=float(sw_df.loc[pname, "naive_se"]),
                    boot_sd=float(np.std(arr, ddof=1)),
                    boot_iqr_se=float(_robust_se(arr)),
                ))

    df_bs = pd.DataFrame(rows)
    print(df_bs.round(4).to_string(index=False))
    df_bs.to_csv(os.path.join(OUT_DIR, "rev5_pbc_bootstrap_vs_sandwich.csv"), index=False)


# =========================================================================
# 3) SANDWICH SE vs. NAIVE SE 95% COVERAGE SIMULATION (R=200)
# =========================================================================
def _sim_unbalanced_k2(rng, family: str, M: int = 300, T_max: int = 8):
    """Self-contained Scenario 2 DGP (Gamma or NB2) returning PanelDataset and true betas."""
    if family == "gamma":
        betas = np.array([[0.50, 0.20, -0.40], [2.20, 0.70, 0.30]], dtype=float)
        phis = np.array([0.20, 0.50], dtype=float)
    else:  # nb2
        betas = np.array([[-1.40, 0.25, -0.45], [0.60, 0.75, 0.25]], dtype=float)
        phis = np.array([0.35, 0.80], dtype=float)  # alpha_k overdispersion

    a_off = -1.6
    delta = np.array([0.5, 0.5], dtype=float)

    rows = []
    for i in range(M):
        a_i = int(rng.integers(0, 4))
        T_i = int(rng.integers(1, T_max - a_i + 1))
        c = int(rng.integers(0, 2))
        for step in range(T_i):
            t = a_i + step
            x1, x2 = rng.normal(0.0, 1.0, size=2)
            if step > 0:
                p_sw = expit(a_off + delta[c] * x1)
                if rng.random() < p_sw:
                    c = 1 - c
            eta = betas[c, 0] + betas[c, 1] * x1 + betas[c, 2] * x2
            mu = float(np.exp(eta))
            if family == "gamma":
                shape = 1.0 / phis[c]
                y = float(rng.gamma(shape=shape, scale=mu * phis[c]))
            else:
                r = 1.0 / phis[c]
                prob = r / (r + mu)
                y = float(rng.negative_binomial(r, prob))
            rows.append((i, t, y, x1, x2, c))

    df = pd.DataFrame(rows, columns=["id", "t", "y", "x1", "x2", "state"])
    ds = PanelDataset.from_dataframe(
        df=df, id_col="id", time_col="t", y_col="y",
        emit_cols=["x1", "x2"], trans_cols=["x1"], state_col="state",
    )
    return ds, betas


def run_sandwich_coverage(R: int = 200):
    print(f"\n=== 3) Sandwich SE vs. Naive SE 95% Coverage Simulation (R={R}) ===")
    z_crit = 1.959963984540054
    summary_rows = []

    for label, dgp_fam, fit_fam in (
        ("Well-specified Gamma (K=2)", "gamma", "gamma"),
        ("Misspecified: NB2 data -> Poisson fit (K=2)", "nb2", "poisson"),
    ):
        rng = np.random.default_rng(2026 if dgp_fam == "gamma" else 3026)
        cov_sw = []
        cov_nv = []
        t0 = time.perf_counter()
        for r in range(R):
            ds, true_betas = _sim_unbalanced_k2(rng, family=dgp_fam, M=300, T_max=8)
            try:
                mod = FastHeterogeneousUGLMHMM(
                    n_states=2, family=fit_fam, parameterization="diagonal_reference",
                    emission_l2_reg=1e-6, transition_l2_reg=1e-3,
                    solver="qnem", n_init=2, max_iter=150, tol=1e-6, gtol=1e-5,
                    random_state=100 + r,
                ).fit(ds)
                sw = mod.sandwich_se(ds)
                sw_df = sw["summary"].set_index("parameter")
            except Exception:
                continue

            # Align states by emission intercept
            perm = [0, 1] if mod.betas_[0, 0] <= mod.betas_[1, 0] else [1, 0]
            hit_sw = np.zeros((2, 3), dtype=float)
            hit_nv = np.zeros((2, 3), dtype=float)
            cols = ["intercept", "x1", "x2"]
            for k_true, k_hat in enumerate(perm):
                for j, col in enumerate(cols):
                    pname = f"emit[state_{k_hat}]:{col}"
                    est = float(sw_df.loc[pname, "estimate"])
                    se_s = float(sw_df.loc[pname, "sandwich_se"])
                    se_n = float(sw_df.loc[pname, "naive_se"])
                    tb = true_betas[k_true, j]
                    if np.isfinite(se_s):
                        hit_sw[k_true, j] = float(abs(est - tb) <= z_crit * se_s)
                    if np.isfinite(se_n):
                        hit_nv[k_true, j] = float(abs(est - tb) <= z_crit * se_n)
            cov_sw.append(hit_sw.ravel())
            cov_nv.append(hit_nv.ravel())

        cov_sw = np.asarray(cov_sw)
        cov_nv = np.asarray(cov_nv)
        # Per-replication average coverage across the 6 beta parameters
        rep_sw = np.mean(cov_sw, axis=1)
        rep_nv = np.mean(cov_nv, axis=1)
        mean_sw = float(np.mean(rep_sw))
        mcse_sw = float(np.std(rep_sw, ddof=1) / np.sqrt(len(rep_sw)))
        mean_nv = float(np.mean(rep_nv))
        mcse_nv = float(np.std(rep_nv, ddof=1) / np.sqrt(len(rep_nv)))

        print(
            f"  {label:44s} | n_ok={len(rep_sw)} | Sandwich={100*mean_sw:.2f}% (MCSE {100*mcse_sw:.2f}%) "
            f"| Naive={100*mean_nv:.2f}% (MCSE {100*mcse_nv:.2f}%) ({time.perf_counter()-t0:.1f}s)"
        )
        summary_rows.append({
            "setting": label,
            "n_reps": len(rep_sw),
            "sandwich_cov_pct": 100.0 * mean_sw,
            "sandwich_mcse_pct": 100.0 * mcse_sw,
            "naive_cov_pct": 100.0 * mean_nv,
            "naive_mcse_pct": 100.0 * mcse_nv,
        })

    pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "rev5_sandwich_coverage.csv"), index=False)


# =========================================================================
# 4) K=3 UNBALANCED GAMMA PAIRED MCSE (R=50)
# =========================================================================
def _sim_k3_gamma(rng, dgp_type: str, M: int = 300, T_max: int = 8):
    betas = np.array([
        [0.00, 0.20, -0.35],
        [1.15, 0.55,  0.10],
        [2.30, 0.85,  0.40],
    ], dtype=float)
    phis = np.array([0.15, 0.25, 0.40], dtype=float)
    # Off-diagonal intercepts a_{l,k}
    a_mat = np.array([
        [0.0, -1.7, -2.5],
        [-1.9, 0.0, -1.7],
        [-2.5, -1.9, 0.0],
    ], dtype=float)
    delta_diag = np.array([0.70, 0.60, -0.70], dtype=float)
    # Target-dependent slopes (l, k)
    delta_ext = np.array([
        [0.0,  0.20,  1.20],
        [-1.10, 0.0,  1.10],
        [-1.20, -0.20, 0.0],
    ], dtype=float)

    rows = []
    for i in range(M):
        a_i = int(rng.integers(0, 3))
        T_i = int(rng.integers(1, T_max - a_i + 1))
        c = int(rng.integers(0, 3))
        for step in range(T_i):
            t = a_i + step
            x1, x2 = rng.normal(0.0, 1.0, size=2)
            if step > 0:
                logits = np.zeros(3, dtype=float)
                for k in range(3):
                    if k != c:
                        if dgp_type == "A":
                            logits[k] = a_mat[c, k] + delta_diag[c] * x1
                        else:
                            logits[k] = a_mat[c, k] + delta_ext[c, k] * x1
                probs = np.exp(logits - logsumexp(logits))
                c = int(rng.choice(3, p=probs))
            mu = float(np.exp(betas[c, 0] + betas[c, 1] * x1 + betas[c, 2] * x2))
            y = float(rng.gamma(shape=1.0 / phis[c], scale=mu * phis[c]))
            rows.append((i, t, y, x1, x2, c))

    df = pd.DataFrame(rows, columns=["id", "t", "y", "x1", "x2", "state"])
    ds = PanelDataset.from_dataframe(
        df=df, id_col="id", time_col="t", y_col="y",
        emit_cols=["x1", "x2"], trans_cols=["x1"], state_col="state",
    )
    return ds, betas, phis


def run_k3_paired_mcse(R: int = 50):
    print(f"\n=== 4) K=3 Unbalanced Gamma: Diag-Ref vs. Extended Paired MCSE (R={R}) ===")
    out_rows = []
    for dgp_type, dgp_label in (("A", "DGP-A (Diag-Ref)"), ("B", "DGP-B (Target-Dep.)")):
        rng = np.random.default_rng(4000 if dgp_type == "A" else 5000)
        diffs = {k: [] for k in ("beta_rmse", "disp_rmse", "aic", "bic", "oos_ll", "ari")}
        vals_dr = {k: [] for k in diffs}
        vals_ex = {k: [] for k in diffs}

        for r in range(R):
            ds, true_betas, true_phis = _sim_k3_gamma(rng, dgp_type=dgp_type, M=300, T_max=8)
            tr, te = ds.train_test_split_by_entity(test_size=0.25, random_state=700 + r)

            res_pair = {}
            for tag, param in (("DR", "diagonal_reference"), ("EX", "source_target")):
                mod = FastHeterogeneousUGLMHMM(
                    n_states=3, family="gamma", parameterization=param,
                    emission_l2_reg=1e-6, transition_l2_reg=1e-2,
                    solver="qnem", n_init=2, max_iter=150, tol=1e-6, gtol=1e-5,
                    random_state=800 + r,
                ).fit(tr)
                # Align to true_betas
                cost = np.linalg.norm(true_betas[:, None, :] - mod.betas_[None, :, :], axis=2)
                _, perm = linear_sum_assignment(cost)
                b_rmse = float(np.sqrt(np.mean((mod.betas_[perm] - true_betas) ** 2)))
                p_rmse = float(np.sqrt(np.mean((mod.dispersions_[perm] - true_phis) ** 2)))
                oos = causal_out_of_sample_metrics(mod, te, include_past_survival=False)
                pred_st = np.concatenate(mod.predict_states(te, method="viterbi", include_dropout=False))
                true_st = np.concatenate([s.states for s in te])
                ari = float(adjusted_rand_index(true_st, pred_st))
                res_pair[tag] = dict(
                    beta_rmse=b_rmse, disp_rmse=p_rmse,
                    aic=mod.aic(tr), bic=mod.bic(tr),
                    oos_ll=oos["oos_ll_per_obs"], ari=ari,
                )

            for k in diffs:
                vals_dr[k].append(res_pair["DR"][k])
                vals_ex[k].append(res_pair["EX"][k])
                diffs[k].append(res_pair["DR"][k] - res_pair["EX"][k])

        print(f"  {dgp_label}:")
        for k in diffs:
            arr = np.asarray(diffs[k])
            md = float(np.mean(arr))
            mcse = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
            tstat = md / mcse if mcse > 1e-12 else 0.0
            print(
                f"    {k:10s} | DR={np.mean(vals_dr[k]):9.4f} | EX={np.mean(vals_ex[k]):9.4f} "
                f"| Diff(DR-EX)={md:+9.4f} (MCSE={mcse:.4f}, t={tstat:+.2f})"
            )
            out_rows.append(dict(
                dgp=dgp_label, metric=k,
                mean_DR=float(np.mean(vals_dr[k])), mean_EX=float(np.mean(vals_ex[k])),
                diff_DR_minus_EX=md, mcse=mcse, t_stat=tstat,
            ))

    pd.DataFrame(out_rows).to_csv(os.path.join(OUT_DIR, "rev5_k3_paired_mcse.csv"), index=False)


# =========================================================================
# 5) FULL MOTOR PORTFOLIO: (a) AR Diag-Ref K=3 Convergence, (b) Static Mix Tweedie K=2
# =========================================================================
def _tweedie_logpdf_p15(y: np.ndarray, eta: np.ndarray, phi: float) -> np.ndarray:
    """Exact log-density for Compound Poisson-Gamma Tweedie (p=1.5) via Dunn-Smyth series."""
    eta_c = np.clip(eta, -15.0, 10.0)
    mu = np.exp(eta_c)
    inv_phi = 1.0 / max(phi, 1e-8)
    # Canonical exponential part: (y * mu^(-0.5) / (-0.5) - mu^(0.5) / 0.5) / phi
    ll = inv_phi * (-2.0 * y / np.sqrt(mu) - 2.0 * np.sqrt(mu))

    pos = y > 0
    if np.any(pos):
        yp = y[pos]
        # For p=1.5: W_j = (4*y / phi^2)^j / (j! * (j-1)!); j_max ~ 2*sqrt(y)/phi
        log_z = np.log(4.0 * yp) - 2.0 * np.log(max(phi, 1e-8))
        j_center = np.maximum(1, np.round(2.0 * np.sqrt(yp) * inv_phi).astype(int))
        # Evaluate a window around j_center (sufficient for machine precision)
        offsets = np.arange(-25, 26, dtype=int)
        j_mat = np.maximum(1, j_center[:, None] + offsets[None, :])
        # Deduplicate clipped j=1 by masking duplicates
        mask = np.ones_like(j_mat, dtype=bool)
        mask[:, 1:] = j_mat[:, 1:] != j_mat[:, :-1]
        log_w = j_mat * log_z[:, None] - gammaln(j_mat + 1.0) - gammaln(j_mat)
        log_w = np.where(mask, log_w, -np.inf)
        ll[pos] += logsumexp(log_w, axis=1) - np.log(yp)
    return ll


def _tweedie_deviance_p15(y: np.ndarray, mu: np.ndarray) -> float:
    mu_c = np.clip(mu, 1e-12, None)
    y_pos = np.where(y > 0, y, 1.0)
    t1 = np.where(y > 0, (y_pos ** 0.5) / (-0.5 * 0.5), 0.0)
    t2 = (y * (mu_c ** -0.5)) / (-0.5)
    t3 = (mu_c ** 0.5) / 0.5
    return float(2.0 * np.mean(t1 - t2 + t3))


def run_motor_fixes():
    print("\n=== 5) Full Motor Portfolio (M=40,284): (a) AR Diag-Ref K=3 & (b) Static Mix Tweedie K=2 ===")
    df = pd.read_csv(MOTOR_PATH, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.sort_values(["PolID", "year"]).drop_duplicates(subset=["PolID", "year"], keep="last")
    df["non_renewal"] = (1 - df["Retention"].astype(int)).astype(float)
    df["claims_scaled"] = df["Claims1"].astype(float).clip(lower=0.0) / 1000.0
    df["age_z"] = _std(df["Age_client"].astype(float))
    df["car_age_z"] = _std(df["age_of_car_M"].astype(float))
    df["power_z"] = _std(df["Car_power_M"].astype(float))
    df["seniority_z"] = _std(df["Client_Seniority"].astype(float))

    emit_cols = ["gender", "age_z", "car_age_z", "power_z", "Car_2ndDriver_M", "seniority_z"]
    trans_cols = ["age_z", "seniority_z", "car_age_z"]
    drop_cols = ["age_z", "seniority_z", "Car_2ndDriver_M"]

    df_tr = df[df["year"] <= 4.0].copy()
    surv_ids = set(df.loc[df["year"] > 4.0, "PolID"].unique())
    df_surv = df[df["PolID"].isin(surv_ids)].copy()

    # --- 5a) Re-run AR Diag-Ref Poisson K=3 with higher max_iter to converge cleanly ---
    tr_f = PanelDataset.from_dataframe(
        df=df_tr, id_col="PolID", time_col="year", y_col="NClaims1",
        emit_cols=emit_cols, trans_cols=trans_cols,
        dropout_col="non_renewal", dropout_cov_cols=drop_cols,
    )
    kwargs_k3 = dict(
        n_states=3, family="poisson", parameterization="diagonal_reference",
        ar_transform="log1p", informative_dropout=True,
        emission_l2_reg=0.05, transition_l2_reg=0.2, dropout_l2_reg=1e-4,
        solver="qnem", max_iter=400, tol=1e-6, gtol=1e-5, n_init=3,
        use_numba=True, random_state=123,
    )
    sig = inspect.signature(FastAutoregressiveUGLMHMM.__init__)
    if "qnem_warmup_iters" in sig.parameters:
        kwargs_k3["qnem_warmup_iters"] = 25

    print("  5a) Fitting AR Diag-Ref Poisson (K=3, max_iter=400)...")
    mod_k3 = FastAutoregressiveUGLMHMM(**kwargs_k3).fit(tr_f)
    ss = mod_k3.solver_summary()
    ll_tr = mod_k3.score(tr_f, include_dropout=True)
    nu = mod_k3.n_parameters
    print(
        f"  AR Diag-Ref K=3 | conv={ss['converged']} | n_iter={ss['n_iter']} | fallbacks={ss['n_fallbacks']} "
        f"| scaled_grad={ss['scaled_grad_inf_norm']:.2e} | time={ss['elapsed_sec']:.1f}s "
        f"| AIC={-2*ll_tr+2*nu:.2f} | BIC_N={-2*ll_tr+nu*np.log(tr_f.n_obs):.2f}"
    )

    # Evaluate Year-5 causal OOS (with past survival)
    from benchmarks.app1_motor_full_qnem import evaluate_motor_year5_qnem
    ev_k3 = evaluate_motor_year5_qnem(
        mod_k3, df_surv, "NClaims1", emit_cols, trans_cols, drop_cols,
        deviance_type="poisson", include_past_survival=True,
    )
    print(f"  AR Diag-Ref K=3 Year-5 Causal OOS: {ev_k3}")

    # --- 5b) Static Finite-Mixture Tweedie (p=1.5, K=2) on full 40,284 policies ---
    print("  5b) Fitting Static Finite-Mixture Tweedie (p=1.5, K=2) on full portfolio...")
    t0 = time.perf_counter()
    y = df_tr["claims_scaled"].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(df_tr)), df_tr[emit_cols].to_numpy(dtype=float)])
    d = df_tr["non_renewal"].to_numpy(dtype=float)
    U = np.column_stack([np.ones(len(df_tr)), df_tr[drop_cols].to_numpy(dtype=float)])
    lengths = df_tr.groupby("PolID", sort=False).size().to_numpy(dtype=int)
    starts = np.cumsum(np.concatenate(([0], lengths[:-1])))
    p_em, p_dr = X.shape[1], U.shape[1]
    reg_em = np.ones(p_em); reg_em[0] = 0.0
    reg_dr = np.ones(p_dr); reg_dr[0] = 0.0

    K = 2
    pi = np.array([0.75, 0.25], dtype=float)
    betas = np.zeros((K, p_em), dtype=float)
    betas[:, 0] = [-5.0, -2.0]
    phis = np.array([2.0, 4.0], dtype=float)
    omegas = np.zeros((K, p_dr), dtype=float)
    omegas[:, 0] = [-1.4, -0.5]

    prev_ll = -np.inf
    for it in range(80):
        ll_ent = np.empty((len(starts), K))
        for k in range(K):
            ll_em = _tweedie_logpdf_p15(y, X @ betas[k], phis[k])
            eta_d = np.clip(U @ omegas[k], -25.0, 25.0)
            ll_dr = d * eta_d - np.logaddexp(0.0, eta_d)
            ll_ent[:, k] = np.add.reduceat(ll_em + ll_dr, starts) + np.log(np.clip(pi[k], 1e-12, 1.0))

        lse = logsumexp(ll_ent, axis=1, keepdims=True)
        pen = 0.5 * 0.05 * float(np.sum((betas ** 2) * reg_em[None, :])) + 0.5 * 1e-4 * float(np.sum((omegas ** 2) * reg_dr[None, :]))
        pen_ll = float(np.sum(lse)) - pen
        if it > 0 and abs(pen_ll - prev_ll) <= 1e-6 * (1.0 + abs(prev_ll)):
            break
        prev_ll = pen_ll

        gamma_ent = np.exp(ll_ent - lse)
        pi = np.clip(np.mean(gamma_ent, axis=0), 1e-8, 1.0)
        pi /= pi.sum()
        gamma_obs = np.repeat(gamma_ent, lengths, axis=0)

        for k in range(K):
            wk = gamma_obs[:, k]
            inv_phi = 1.0 / phis[k]
            def obj_b(b):
                eta = np.clip(X @ b, -15.0, 10.0)
                mu = np.exp(eta)
                sm = np.sqrt(mu)
                nll = -inv_phi * float(np.sum(wk * (-2.0 * y / sm - 2.0 * sm))) + 0.5 * 0.05 * float(np.sum((b ** 2) * reg_em))
                # d/d(eta) of (-2y mu^-0.5 - 2 mu^0.5) = y mu^-0.5 - mu^0.5
                grad = inv_phi * (X.T @ (wk * (sm - y / sm))) + 0.05 * (b * reg_em)
                return nll, grad
            betas[k] = minimize(obj_b, betas[k], method="L-BFGS-B", jac=True, options={"maxiter": 30}).x

            eta_k = X @ betas[k]
            res_phi = minimize_scalar(
                lambda lp: -float(np.sum(wk * _tweedie_logpdf_p15(y, eta_k, float(np.exp(lp))))),
                bounds=(-3.0, 4.0), method="bounded", options={"xatol": 1e-3},
            )
            phis[k] = float(np.exp(res_phi.x))

            def obj_w(w):
                eta = np.clip(U @ w, -25.0, 25.0)
                nll = -float(np.sum(wk * (d * eta - np.logaddexp(0.0, eta)))) + 0.5 * 1e-4 * float(np.sum((w ** 2) * reg_dr))
                grad = U.T @ (wk * (expit(eta) - d)) + 1e-4 * (w * reg_dr)
                return nll, grad
            omegas[k] = minimize(obj_w, omegas[k], method="L-BFGS-B", jac=True, options={"maxiter": 30}).x

    # Unpenalized train LL
    ll_ent = np.empty((len(starts), K))
    for k in range(K):
        ll_em = _tweedie_logpdf_p15(y, X @ betas[k], phis[k])
        eta_d = np.clip(U @ omegas[k], -25.0, 25.0)
        ll_dr = d * eta_d - np.logaddexp(0.0, eta_d)
        ll_ent[:, k] = np.add.reduceat(ll_em + ll_dr, starts) + np.log(np.clip(pi[k], 1e-12, 1.0))
    ll_tw = float(np.sum(logsumexp(ll_ent, axis=1)))
    nu_tw = (K - 1) + K * p_em + K + K * p_dr  # 1 + 14 + 2 + 8 = 25

    # Year-5 causal evaluation with past survival
    tr_s = df_surv[df_surv["year"] <= 4.0]
    te_s = df_surv[df_surv["year"] > 4.0]
    y_ts = tr_s["claims_scaled"].to_numpy(dtype=float)
    X_ts = np.column_stack([np.ones(len(tr_s)), tr_s[emit_cols].to_numpy(dtype=float)])
    U_ts = np.column_stack([np.ones(len(tr_s)), tr_s[drop_cols].to_numpy(dtype=float)])
    len_ts = tr_s.groupby("PolID", sort=False).size().to_numpy(dtype=int)
    st_ts = np.cumsum(np.concatenate(([0], len_ts[:-1])))

    log_post = np.empty((len(st_ts), K))
    for k in range(K):
        ll_em = _tweedie_logpdf_p15(y_ts, X_ts @ betas[k], phis[k])
        eta_d = np.clip(U_ts @ omegas[k], -25.0, 25.0)
        log_post[:, k] = np.add.reduceat(ll_em - np.logaddexp(0.0, eta_d), st_ts) + np.log(np.clip(pi[k], 1e-12, 1.0))
    log_post -= logsumexp(log_post, axis=1, keepdims=True)
    w_post = np.exp(log_post)

    tr_order = tr_s.drop_duplicates("PolID")["PolID"].to_numpy()
    te_s = te_s.set_index("PolID").loc[tr_order].reset_index()
    y_te = te_s["claims_scaled"].to_numpy(dtype=float)
    X_te = np.column_stack([np.ones(len(te_s)), te_s[emit_cols].to_numpy(dtype=float)])

    mu_te = np.column_stack([np.exp(np.clip(X_te @ betas[k], -15.0, 10.0)) for k in range(K)])
    pred_y = np.sum(w_post * mu_te, axis=1)
    ll_te = np.column_stack([_tweedie_logpdf_p15(y_te, X_te @ betas[k], phis[k]) for k in range(K)])
    oos_ll = float(np.mean(logsumexp(log_post + ll_te, axis=1)))
    dev = _tweedie_deviance_p15(y_te, pred_y)
    rmse = float(np.sqrt(np.mean((y_te - pred_y) ** 2)))
    cal = float(np.sum(pred_y) / np.sum(y_te))

    print(
        f"  Static Mix Tweedie (K=2) | nu={nu_tw} | iters={it+1} | time={time.perf_counter()-t0:.1f}s "
        f"| AIC={-2*ll_tw+2*nu_tw:.2f} | BIC_N={-2*ll_tw+nu_tw*np.log(len(df_tr)):.2f} "
        f"| OOS_LL={oos_ll:.4f} | Dev={dev:.4f} | RMSE={rmse:.4f} | Cal={cal:.4f}"
    )


def main():
    print("=== Revision 5 Verification Suite (uglmhmm_qnem v0.2.0) ===")
    print("Backend:", backend_info())
    _, tr_g, te_g = _load_pbc()

    mod_k3 = run_pbc_k_scan(tr_g, te_g)
    run_pbc_bootstrap_vs_sandwich(tr_g, mod_k3, B=100)
    run_sandwich_coverage(R=200)
    run_k3_paired_mcse(R=50)
    run_motor_fixes()
    print("\n=== All Revision 5 checks completed. ===")


if __name__ == "__main__":
    main()