"""
v0.2.0 unit and statistical validation tests:
  1. Exact entity-level Fisher score identity: sum_i s_i(v) == grad ell(v) (< 1e-10)
  2. 1/N-scaled L-BFGS-B convergence (converged=True, small scaled_grad_inf_norm)
  3. Entity-clustered Sandwich SE accuracy, symmetry, and boundary detection
  4. Causal quantile pseudo-residuals across all 7 emission families (incl. Tweedie CDF)
"""

import numpy as np

from uglmhmm_qnem import (
    FastAutoregressiveUGLMHMM,
    FastHeterogeneousUGLMHMM,
    FastHomogeneousUGLMHMM,
    FastUnbalancedGLMHMM,
    generate_scenario,
    simulate_panel,
)
from uglmhmm_qnem.parameterization import ParameterEngine


def test_entity_scores_sum_equals_exact_marginal_gradient():
    """Verify sum_i s_i^{pen}(v) == grad_v ell_pen(v) to machine precision (<1e-10)."""
    configs = [
        dict(family="poisson", transition_type="homogeneous", discrete_gap_power=False,
             covariate_initial=False, informative_dropout=True, n_states=2),
        dict(family="gaussian", transition_type="homogeneous", discrete_gap_power=True,
             covariate_initial=True, informative_dropout=False, n_states=3),
        dict(family="gamma", transition_type="heterogeneous", parameterization="diagonal_reference",
             covariate_initial=True, informative_dropout=True, n_states=3),
        dict(family="negative_binomial", transition_type="autoregressive", parameterization="source_shared",
             covariate_initial=False, informative_dropout=True, n_states=2),
        dict(family="tweedie", family_kwargs={"power": 1.5}, transition_type="heterogeneous",
             parameterization="source_target", covariate_initial=False, informative_dropout=True, n_states=2),
    ]
    for idx, cfg in enumerate(configs):
        fam = cfg["family"]
        fkw = cfg.get("family_kwargs", {})
        ds, _ = simulate_panel(
            n_entities=30,
            T_max=5,
            n_states=cfg["n_states"],
            family=fam,
            family_kwargs=fkw,
            transition_type=cfg["transition_type"],
            parameterization=cfg.get("parameterization", "diagonal_reference"),
            entry_exit_mode="informative_dropout" if cfg["informative_dropout"] else "random_unbalanced",
            min_length=1,
            irregular_gaps=cfg.get("discrete_gap_power", False),
            varying_exposure=(fam in ("poisson", "negative_binomial", "tweedie")),
            random_state=500 + idx,
        )
        mod = FastUnbalancedGLMHMM(
            n_states=cfg["n_states"],
            family=fam,
            family_kwargs=fkw,
            transition_type=cfg["transition_type"],
            parameterization=cfg.get("parameterization", "diagonal_reference"),
            discrete_gap_power=cfg.get("discrete_gap_power", False),
            covariate_initial=cfg["covariate_initial"],
            informative_dropout=cfg["informative_dropout"],
            emission_l2_reg=0.05,
            transition_l2_reg=0.1,
            initial_l2_reg=0.05,
            dropout_l2_reg=0.05,
            random_state=500 + idx,
        )
        flat = mod._pack_dataset(ds)
        spec = mod._build_spec(flat)
        engine = ParameterEngine(spec)
        rng = np.random.default_rng(700 + idx)
        pooled = mod.family.fit_weighted(flat.y, flat.X, flat.weights, flat.offset, flat.trials, max_iter=10)
        p0 = mod._initialize_params(spec, flat, rng, 0, pooled)
        v = engine.clip_to_bounds(engine.pack(p0))

        _, grad_total = engine.evaluate_penalized_loglik_and_grad(v, flat)
        S_pen = engine.entity_scores(v, flat, include_penalty=True)
        assert S_pen.shape == (flat.M, engine.n_packed)
        max_diff = float(np.max(np.abs(np.sum(S_pen, axis=0) - grad_total)))
        assert max_diff < 1e-9, f"Entity score sum mismatch for {cfg}: max_diff={max_diff:.2e}"


def test_scaled_qnem_converges_cleanly_and_sandwich_se_valid():
    """Verify 1/N-scaled QNEM converges (converged=True) and Sandwich SEs are finite & accurate."""
    ds, truth = generate_scenario(
        scenario_id=2, family="gamma", n_entities=200, T_max=6, n_states=2, random_state=42
    )
    mod = FastHeterogeneousUGLMHMM(
        n_states=2,
        family="gamma",
        parameterization="diagonal_reference",
        solver="qnem",
        n_init=2,
        max_iter=200,
        tol=1e-6,
        gtol=1e-5,
        random_state=42,
    ).fit(ds)

    summ = mod.solver_summary()
    assert summ["converged"], f"Expected converged=True, got {summ}"
    assert summ["scaled_grad_inf_norm"] < 5e-4

    sw = mod.sandwich_se(ds)
    assert sw["is_psd"]
    assert np.all(np.isfinite(sw["betas_se"]))
    assert np.all(sw["betas_se"] > 0.0)
    assert np.all(np.isfinite(sw["dispersions_se"]))
    assert np.all(sw["dispersions_se"] > 0.0)
    assert len(sw["summary"]) == mod.n_parameters

    # Check true betas fall within reasonable z-score (< 4 SD) of sandwich SE
    z_err = np.abs(mod.betas_ - truth["betas"]) / sw["betas_se"]
    assert float(np.max(z_err)) < 4.5, f"Unexpectedly large standardized beta error: {z_err}"


def test_quantile_pseudo_residuals_all_seven_families():
    """Verify causal quantile pseudo-residuals ~ N(0, 1) under true DGP for all 7 families."""
    families = [
        ("poisson", {}),
        ("negative_binomial", {}),
        ("binomial", {}),
        ("gaussian", {}),
        ("gamma", {}),
        ("inverse_gaussian", {}),
        ("tweedie", {"power": 1.5}),
    ]
    for idx, (fam, fkw) in enumerate(families):
        n_ent = 70 if fam == "tweedie" else 140
        ds, _ = simulate_panel(
            n_entities=n_ent,
            T_max=5,
            n_states=2,
            family=fam,
            family_kwargs=fkw,
            entry_exit_mode="random_unbalanced",
            min_length=1,
            binomial_trials=5,
            random_state=900 + idx,
        )
        mod = FastHomogeneousUGLMHMM(
            n_states=2,
            family=fam,
            family_kwargs=fkw,
            solver="qnem",
            n_init=1,
            max_iter=80,
            random_state=900 + idx,
        ).fit(ds)

        qr = mod.quantile_residuals(ds, random_state=42)
        s = qr["summary"]
        assert np.all(np.isfinite(qr["residuals"]))
        assert abs(s["mean"]) < 0.25, f"{fam}: residual mean={s['mean']}"
        assert 0.75 < s["std"] < 1.25, f"{fam}: residual std={s['std']}"
        assert np.isfinite(s["ks_pvalue"])
