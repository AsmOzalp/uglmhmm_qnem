"""
Solver monotonicity, equivalence, permutation invariance, and causal prediction
tests for U-EM, Monotone SQUAREM, and Safeguarded U-QNEM.
"""

import numpy as np

from uglmhmm_qnem import (
    FastAutoregressiveUGLMHMM,
    FastHeterogeneousUGLMHMM,
    FastHomogeneousUGLMHMM,
    causal_out_of_sample_metrics,
    generate_scenario,
    simulate_panel,
    state_recovery_metrics,
)


def test_solver_monotonicity_and_equivalence():
    ds, truth = generate_scenario(
        scenario_id=2, family="gamma", n_entities=120, T_max=6, n_states=2, random_state=42
    )
    results = {}
    for solver_name in ("uem", "squarem", "qnem"):
        mod = FastHeterogeneousUGLMHMM(
            n_states=2,
            family="gamma",
            parameterization="diagonal_reference",
            solver=solver_name,
            n_init=2,
            max_iter=150,
            tol=1e-7,
            random_state=42,
        ).fit(ds)

        hist = np.asarray(mod.penalized_loglik_history_, dtype=float)
        diffs = np.diff(hist)
        assert np.all(diffs >= -1e-6), f"{solver_name} violated monotonicity: min diff={diffs.min()}"
        results[solver_name] = mod

    # All three solvers must reach the same optimum (within tight numerical tolerance)
    ll_uem = results["uem"].penalized_loglik_
    ll_sq = results["squarem"].penalized_loglik_
    ll_qn = results["qnem"].penalized_loglik_
    assert abs(ll_qn - ll_uem) < 1e-2, f"QNEM vs U-EM mismatch: {ll_qn} vs {ll_uem}"
    assert abs(ll_sq - ll_uem) < 1e-2, f"SQUAREM vs U-EM mismatch: {ll_sq} vs {ll_uem}"
    assert ll_qn >= ll_uem - 1e-3


def test_mnar_qnem_and_causal_metrics():
    ds, truth = generate_scenario(
        scenario_id=4, family="poisson", n_entities=160, T_max=7, n_states=2, random_state=31
    )
    tr, te = ds.train_test_split_by_entity(test_size=0.25, random_state=31)
    mod = FastAutoregressiveUGLMHMM(
        n_states=2,
        family="poisson",
        parameterization="diagonal_reference",
        informative_dropout=True,
        solver="qnem",
        n_init=2,
        max_iter=150,
        random_state=31,
    ).fit(tr)

    assert mod.omegas_ is not None
    assert mod.omegas_[1, 0] > mod.omegas_[0, 0]

    pred_states = np.concatenate(mod.predict_states(te, method="viterbi"))
    true_states = np.concatenate([s.states for s in te])
    rec = state_recovery_metrics(true_states, pred_states, n_states=2)
    assert rec["accuracy"] > 0.70

    oos = causal_out_of_sample_metrics(mod, te, include_past_survival=True)
    assert np.isfinite(oos["oos_ll_per_obs"])
    assert np.isfinite(oos["mean_deviance"])


def test_diagonal_reference_k3_permutation_invariance():
    ds, _ = simulate_panel(
        n_entities=40, T_max=5, n_states=3, family="gaussian",
        transition_type="heterogeneous", parameterization="diagonal_reference",
        random_state=55,
    )
    mod = FastHeterogeneousUGLMHMM(
        n_states=3, family="gaussian", parameterization="diagonal_reference",
        solver="qnem", n_init=1, max_iter=30, order_states=False, random_state=55,
    ).fit(ds)

    ll_before = mod.score(ds)
    flat = mod._pack_dataset(ds)
    z0 = np.array([0.5, -0.3])
    Q_before = mod.transition_matrix_at(z0)

    order = np.array([2, 0, 1])
    new_p = mod._reorder_params(
        mod.params_, mod.spec_, mod.engine_, flat,
        ref_x=mod.reference_x_, ref_u=mod.reference_u_,
    )
    # Direct likelihood invariance under canonical reordering
    ll_after, _, _, _ = mod.engine_.e_step(new_p, flat)
    assert np.isclose(ll_before, ll_after, atol=1e-9)
    assert Q_before.shape == (3, 3)


def test_tweedie_qnem_fit():
    ds, _ = simulate_panel(
        n_entities=50, T_max=4, n_states=2, family="tweedie",
        family_kwargs={"power": 1.5}, entry_exit_mode="random_unbalanced",
        varying_exposure=True, random_state=77,
    )
    mod = FastHomogeneousUGLMHMM(
        n_states=2, family="tweedie", family_kwargs={"power": 1.5},
        solver="qnem", n_init=1, max_iter=60, random_state=77,
    ).fit(ds)
    assert np.isfinite(mod.penalized_loglik_)
    assert mod.betas_.shape == (2, 3)
    assert np.all(mod.dispersions_ > 0)
