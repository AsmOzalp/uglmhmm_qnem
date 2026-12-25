"""
Exact analytical vs central finite-difference gradient verification tests
covering all 7 emission families, all transition parameterizations,
discrete_gap_power Fréchet derivative, covariate_initial, and informative_dropout.
"""

import numpy as np

from uglmhmm_qnem import FastUnbalancedGLMHMM, simulate_panel


def _central_fd_grad(engine, v, flat, eps=1e-6):
    grad_fd = np.zeros_like(v)
    for j in range(v.shape[0]):
        v_plus = v.copy()
        v_minus = v.copy()
        v_plus[j] += eps
        v_minus[j] -= eps
        f_plus, _ = engine.evaluate_penalized_loglik_and_grad(v_plus, flat)
        f_minus, _ = engine.evaluate_penalized_loglik_and_grad(v_minus, flat)
        grad_fd[j] = (f_plus - f_minus) / (2.0 * eps)
    return grad_fd


def _check_grad_config(
    family,
    family_kwargs=None,
    n_states=2,
    transition_type="heterogeneous",
    parameterization="diagonal_reference",
    covariate_initial=False,
    informative_dropout=False,
    discrete_gap_power=False,
    include_log_delta_t=False,
    seed=101,
):
    ds, _ = simulate_panel(
        n_entities=25,
        T_max=5,
        n_states=n_states,
        family=family,
        family_kwargs=family_kwargs or {},
        transition_type="homogeneous" if transition_type == "homogeneous" else transition_type,
        parameterization=parameterization,
        include_log_delta_t=include_log_delta_t,
        entry_exit_mode="informative_dropout" if informative_dropout else "random_unbalanced",
        min_length=1,
        varying_exposure=(family in ("poisson", "negative_binomial", "tweedie")),
        irregular_gaps=(include_log_delta_t or discrete_gap_power),
        binomial_trials=5,
        random_state=seed,
    )
    mod = FastUnbalancedGLMHMM(
        n_states=n_states,
        family=family,
        family_kwargs=family_kwargs or {},
        transition_type=transition_type,
        parameterization=parameterization,
        covariate_initial=covariate_initial,
        informative_dropout=informative_dropout,
        discrete_gap_power=discrete_gap_power,
        include_log_delta_t=include_log_delta_t,
        emission_l2_reg=0.05,
        transition_l2_reg=0.1,
        initial_l2_reg=0.05,
        dropout_l2_reg=0.05,
        use_numba=True,
        random_state=seed,
    )
    flat = mod._pack_dataset(ds)
    spec = mod._build_spec(flat)
    from uglmhmm_qnem.parameterization import ParameterEngine

    engine = ParameterEngine(spec)
    rng = np.random.default_rng(seed + 7)
    pooled = mod.family.fit_weighted(
        flat.y, flat.X, flat.weights, flat.offset, flat.trials, max_iter=10
    )
    init_p = mod._initialize_params(spec, flat, rng, 0, pooled)
    v = engine.clip_to_bounds(engine.pack(init_p))

    _, g_ana = engine.evaluate_penalized_loglik_and_grad(v, flat)
    g_fd = _central_fd_grad(engine, v, flat, eps=1e-6)

    max_abs = float(np.max(np.abs(g_ana - g_fd)))
    rel_err = float(np.max(np.abs(g_ana - g_fd) / np.maximum(1.0, np.abs(g_fd))))
    assert rel_err < 1e-5, (
        f"Gradient mismatch for {family}/{transition_type}/{parameterization}: "
        f"max_abs={max_abs:.2e}, rel_err={rel_err:.2e}"
    )
    return rel_err


def test_all_seven_families_exact_gradients():
    configs = [
        ("poisson", {}),
        ("negative_binomial", {}),
        ("binomial", {}),
        ("gaussian", {}),
        ("gamma", {}),
        ("inverse_gaussian", {}),
        ("tweedie", {"power": 1.5}),
    ]
    for fam, fkw in configs:
        _check_grad_config(
            family=fam,
            family_kwargs=fkw,
            n_states=2,
            transition_type="heterogeneous",
            parameterization="diagonal_reference",
            covariate_initial=True,
            informative_dropout=True,
        )


def test_transition_parameterizations_k3_exact_gradients():
    for param in ("diagonal_reference", "source_shared", "source_target"):
        _check_grad_config(
            family="gamma",
            n_states=3,
            transition_type="autoregressive",
            parameterization=param,
            include_log_delta_t=True,
            informative_dropout=True,
            seed=202,
        )


def test_homogeneous_and_discrete_gap_power_exact_gradients():
    _check_grad_config(
        family="poisson",
        n_states=3,
        transition_type="homogeneous",
        discrete_gap_power=False,
        seed=303,
    )
    _check_grad_config(
        family="gaussian",
        n_states=3,
        transition_type="homogeneous",
        discrete_gap_power=True,
        seed=304,
    )
