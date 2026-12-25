"""
Final Revision Checks:
1) PBC K=5 (R_init=10) and K=6 (R_init=12) pseudo-residual ACF(1) on converged fits.
2) Misspecified NB2 -> Poisson (K=2, M=300, R=200) Sandwich vs. Naive 95% coverage
   evaluated against the pseudo-true target beta* (approximated at M=20,000).
"""

import os
import sys
import time

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
from benchmarks.rev5_fixes_qnem import _load_pbc, _sim_unbalanced_k2
from uglmhmm_qnem import FastHeterogeneousUGLMHMM, backend_info


def check_pbc_acf():
    print("=== 1) PBC K=5 (R_init=10) and K=6 (R_init=12) Pseudo-Residual ACF(1) ===")
    _, tr, te = _load_pbc()
    for K, r_init in ((5, 10), (6, 12)):
        mod = FastHeterogeneousUGLMHMM(
            n_states=K, family="gamma", parameterization="diagonal_reference",
            include_log_delta_t=True, informative_dropout=True,
            transition_l2_reg=0.2, solver="qnem", n_init=r_init,
            max_iter=300, tol=1e-6, gtol=1e-5, random_state=42,
        ).fit(tr)
        qr_tr = mod.quantile_residuals(tr, include_past_survival=True, random_state=42)["summary"]
        qr_te = mod.quantile_residuals(te, include_past_survival=True, random_state=42)["summary"]
        print(
            f"  K={K} (R_init={r_init}) | conv={mod.solver_summary()['converged']} "
            f"| AIC={mod.aic(tr):.2f} | BIC={mod.bic(tr):.2f} "
            f"| train_ACF1={qr_tr['lag1_autocorr']:.3f} | test_ACF1={qr_te['lag1_autocorr']:.3f}"
        )


def check_pseudo_true_coverage(R: int = 200, M_pseudo: int = 20000):
    print(f"\n=== 2) Misspecified NB2 -> Poisson Coverage vs. Pseudo-True beta* (M_pseudo={M_pseudo:,}, R={R}) ===")
    t0 = time.perf_counter()
    rng_big = np.random.default_rng(9999)
    ds_big, beta_dgp = _sim_unbalanced_k2(rng_big, family="nb2", M=M_pseudo, T_max=8)
    mod_big = FastHeterogeneousUGLMHMM(
        n_states=2, family="poisson", parameterization="diagonal_reference",
        emission_l2_reg=1e-6, transition_l2_reg=1e-3,
        solver="qnem", n_init=3, max_iter=150, tol=1e-6, gtol=1e-5,
        random_state=42,
    ).fit(ds_big)
    perm_big = [0, 1] if mod_big.betas_[0, 0] <= mod_big.betas_[1, 0] else [1, 0]
    beta_star = mod_big.betas_[perm_big].copy()
    print(f"  Pseudo-true beta* estimated in {time.perf_counter()-t0:.1f}s:")
    print("  DGP beta_0:\n", np.round(beta_dgp, 4))
    print("  Pseudo-true beta*:\n", np.round(beta_star, 4))

    z_crit = 1.959963984540054
    rng = np.random.default_rng(3026)
    cov_sw, cov_nv = [], []
    t1 = time.perf_counter()
    for r in range(R):
        ds, _ = _sim_unbalanced_k2(rng, family="nb2", M=300, T_max=8)
        try:
            mod = FastHeterogeneousUGLMHMM(
                n_states=2, family="poisson", parameterization="diagonal_reference",
                emission_l2_reg=1e-6, transition_l2_reg=1e-3,
                solver="qnem", n_init=2, max_iter=150, tol=1e-6, gtol=1e-5,
                random_state=100 + r,
            ).fit(ds)
            sw_df = mod.sandwich_se(ds)["summary"].set_index("parameter")
        except Exception:
            continue

        perm = [0, 1] if mod.betas_[0, 0] <= mod.betas_[1, 0] else [1, 0]
        hit_sw = np.zeros((2, 3), dtype=float)
        hit_nv = np.zeros((2, 3), dtype=float)
        for k_true, k_hat in enumerate(perm):
            for j, col in enumerate(("intercept", "x1", "x2")):
                pname = f"emit[state_{k_hat}]:{col}"
                est = float(sw_df.loc[pname, "estimate"])
                se_s = float(sw_df.loc[pname, "sandwich_se"])
                se_n = float(sw_df.loc[pname, "naive_se"])
                tb = beta_star[k_true, j]
                if np.isfinite(se_s):
                    hit_sw[k_true, j] = float(abs(est - tb) <= z_crit * se_s)
                if np.isfinite(se_n):
                    hit_nv[k_true, j] = float(abs(est - tb) <= z_crit * se_n)
        cov_sw.append(hit_sw.ravel())
        cov_nv.append(hit_nv.ravel())

    rep_sw = np.mean(np.asarray(cov_sw), axis=1)
    rep_nv = np.mean(np.asarray(cov_nv), axis=1)
    print(
        f"  Target beta* (n_ok={len(rep_sw)}, {time.perf_counter()-t1:.1f}s) | "
        f"Sandwich={100*np.mean(rep_sw):.2f}% (MCSE {100*np.std(rep_sw, ddof=1)/np.sqrt(len(rep_sw)):.2f}%) | "
        f"Naive={100*np.mean(rep_nv):.2f}% (MCSE {100*np.std(rep_nv, ddof=1)/np.sqrt(len(rep_nv)):.2f}%)"
    )


if __name__ == "__main__":
    print("Backend:", backend_info())
    check_pbc_acf()
    check_pseudo_true_coverage(R=200, M_pseudo=20000)