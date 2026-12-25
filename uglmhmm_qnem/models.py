"""
High-level FastUnbalancedGLMHMM model interface and convenience wrappers
supporting compiled U-EM, Monotone SQUAREM, and Safeguarded U-QNEM.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

from .data import FlatPanelData, PanelDataset
from .families import ExponentialFamily, get_family
from .kernels import (
    batch_filter_predict_log,
    batch_forward_backward_log,
    batch_viterbi_log,
)
from .parameterization import (
    VALID_PARAMETERIZATIONS,
    VALID_TRANSITION_TYPES,
    ModelParams,
    ModelSpec,
    ParameterEngine,
    homogeneous_Q_from_intercepts,
    homogeneous_intercepts_from_Q,
    homogeneous_logits_from_pi,
    homogeneous_pi_from_logits,
    off_diag_indices,
)
from .solvers import SolverResult, solve_qnem, solve_squarem, solve_uem

VALID_SOLVERS = ("qnem", "squarem", "uem")


class FastUnbalancedGLMHMM:
    """
    Numba-accelerated Unbalanced GLM-HMM (U-GLM-HMM) with exact analytical
    marginal gradients and Safeguarded QNEM / SQUAREM / U-EM solvers.
    """

    def __init__(
        self,
        n_states: int = 2,
        family: Union[str, ExponentialFamily] = "poisson",
        family_kwargs: Optional[Dict[str, Any]] = None,
        transition_type: str = "homogeneous",
        parameterization: str = "diagonal_reference",
        ar_transform: Union[str, Callable[[np.ndarray], np.ndarray]] = "identity",
        include_covariates_trans: bool = True,
        include_log_delta_t: bool = False,
        discrete_gap_power: bool = False,
        covariate_initial: bool = False,
        informative_dropout: bool = False,
        emission_l2_reg: float = 1e-6,
        transition_l2_reg: float = 1e-3,
        initial_l2_reg: float = 1e-4,
        dropout_l2_reg: float = 1e-4,
        penalize_intercept: bool = False,
        solver: str = "qnem",
        max_iter: int = 300,
        tol: float = 1e-6,
        gtol: float = 1e-5,
        qnem_warmup_iters: int = 5,
        qnem_lbfgs_block: int = 60,
        qnem_fallback_em_iters: int = 3,
        n_init: int = 3,
        order_states: bool = True,
        use_numba: bool = True,
        random_state: Optional[int] = 42,
        verbose: bool = False,
    ) -> None:
        if n_states < 1:
            raise ValueError("n_states must be >= 1.")
        if transition_type not in VALID_TRANSITION_TYPES:
            raise ValueError(f"transition_type must be in {VALID_TRANSITION_TYPES}.")
        if parameterization not in VALID_PARAMETERIZATIONS:
            raise ValueError(f"parameterization must be in {VALID_PARAMETERIZATIONS}.")
        if solver not in VALID_SOLVERS:
            raise ValueError(f"solver must be one of {VALID_SOLVERS}, got '{solver}'.")

        self.n_states = int(n_states)
        fkwargs = dict(family_kwargs or {})
        if isinstance(family, str) and family.strip().lower() == "tweedie":
            fkwargs.setdefault("use_numba", use_numba)
        self.family: ExponentialFamily = get_family(family, **fkwargs)
        self.transition_type = transition_type
        self.parameterization = parameterization
        self.ar_transform = ar_transform
        self.include_covariates_trans = bool(include_covariates_trans)
        self.include_log_delta_t = bool(include_log_delta_t)
        self.discrete_gap_power = bool(discrete_gap_power)
        self.covariate_initial = bool(covariate_initial)
        self.informative_dropout = bool(informative_dropout)

        self.emission_l2_reg = float(emission_l2_reg)
        self.transition_l2_reg = float(transition_l2_reg)
        self.initial_l2_reg = float(initial_l2_reg)
        self.dropout_l2_reg = float(dropout_l2_reg)
        self.penalize_intercept = bool(penalize_intercept)

        self.solver = solver
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.gtol = float(gtol)
        self.qnem_warmup_iters = int(qnem_warmup_iters)
        self.qnem_lbfgs_block = int(qnem_lbfgs_block)
        self.qnem_fallback_em_iters = int(qnem_fallback_em_iters)
        self.n_init = max(1, int(n_init))
        self.order_states = bool(order_states)
        self.use_numba = bool(use_numba)
        self.random_state = random_state
        self.verbose = bool(verbose)

        self.spec_: Optional[ModelSpec] = None
        self.engine_: Optional[ParameterEngine] = None
        self.params_: Optional[ModelParams] = None
        self.solver_result_: Optional[SolverResult] = None
        self.betas_: Optional[np.ndarray] = None
        self.dispersions_: Optional[np.ndarray] = None
        self.omegas_: Optional[np.ndarray] = None
        self.loglik_: float = -np.inf
        self.penalized_loglik_: float = -np.inf
        self.loglik_history_: List[float] = []
        self.penalized_loglik_history_: List[float] = []
        self.converged_: bool = False
        self.n_iter_: int = 0
        self.elapsed_sec_: float = 0.0
        self.feature_names_emit_: List[str] = []
        self.feature_names_trans_: List[str] = []
        self.feature_names_init_: List[str] = []
        self.feature_names_dropout_: List[str] = []
        self.reference_x_: Optional[np.ndarray] = None
        self.reference_u_: Optional[np.ndarray] = None
        self._is_fitted: bool = False

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self.params_ is None or self.engine_ is None:
            raise RuntimeError("Model is not fitted yet. Call .fit(dataset) first.")

    def _pack_dataset(self, dataset: PanelDataset) -> FlatPanelData:
        return FlatPanelData.from_panel_dataset(
            dataset=dataset,
            transition_type=self.transition_type,
            include_covariates_trans=self.include_covariates_trans,
            include_log_delta_t=self.include_log_delta_t,
            ar_transform=self.ar_transform,
            informative_dropout=self.informative_dropout,
        )

    def _build_spec(self, flat: FlatPanelData) -> ModelSpec:
        return ModelSpec(
            n_states=self.n_states,
            family=self.family,
            covariate_initial=self.covariate_initial,
            transition_type=self.transition_type,
            parameterization=self.parameterization,
            discrete_gap_power=self.discrete_gap_power,
            informative_dropout=self.informative_dropout,
            emission_l2_reg=self.emission_l2_reg,
            transition_l2_reg=self.transition_l2_reg,
            initial_l2_reg=self.initial_l2_reg,
            dropout_l2_reg=self.dropout_l2_reg,
            penalize_intercept=self.penalize_intercept,
            p_emit=int(flat.X.shape[1]),
            p_init=int(flat.W_init.shape[1]),
            p_z=int(flat.Z_trans.shape[1]),
            p_drop=int(flat.U_drop.shape[1]) if flat.U_drop is not None else 0,
            use_numba=self.use_numba,
        )

    def _initialize_params(
        self,
        spec: ModelSpec,
        flat: FlatPanelData,
        rng: np.random.Generator,
        restart_idx: int,
        pooled_fit: Tuple[np.ndarray, float],
    ) -> ModelParams:
        K = spec.n_states
        beta_pool, disp_pool = pooled_fit

        if K == 1:
            init_p = np.empty(0, dtype=np.float64)
        elif not spec.covariate_initial:
            raw = rng.uniform(0.7, 1.3, size=K)
            init_p = homogeneous_logits_from_pi(raw / np.sum(raw), spec.logit_bound)
        else:
            init_p = rng.normal(0.0, 0.1, size=(K - 1, spec.p_init))

        if K == 1:
            ti = np.zeros((1, 0), dtype=np.float64)
            ts = np.empty(0, dtype=np.float64)
        elif spec.transition_type == "homogeneous":
            Q = rng.uniform(0.05, 0.25, size=(K, K))
            np.fill_diagonal(Q, rng.uniform(0.6, 0.9, size=K))
            Q /= np.sum(Q, axis=1, keepdims=True)
            ti = homogeneous_intercepts_from_Q(Q, spec.logit_bound)
            ts = np.empty(0, dtype=np.float64)
        elif spec.parameterization == "diagonal_reference":
            ti = -1.2 + rng.normal(0.0, 0.2, size=(K, K - 1))
            ts = rng.normal(0.0, 0.05, size=(K, spec.p_z))
        else:
            ti = rng.normal(0.0, 0.2, size=(K, K - 1))
            for l in range(K - 1):
                ti[l, l] += 1.2
            ti[K - 1, :] -= 1.2
            if spec.parameterization == "source_shared":
                ts = rng.normal(0.0, 0.05, size=(K, spec.p_z))
            else:
                ts = rng.normal(0.0, 0.05, size=(K, K - 1, spec.p_z))

        if K == 1:
            betas = beta_pool[None, :].copy()
            dispersions = np.array([disp_pool], dtype=np.float64)
        else:
            betas = np.tile(beta_pool, (K, 1))
            if spec.family.name == "gaussian":
                scale = max(float(np.sqrt(disp_pool)), 0.5)
                shifts = np.linspace(-scale, scale, K)
            else:
                shifts = np.linspace(-0.7, 0.7, K)
            noise = 0.05 if restart_idx == 0 else 0.15
            betas[:, 0] += shifts + rng.normal(0.0, noise, size=K)
            if spec.p_emit > 1:
                betas[:, 1:] += rng.normal(0.0, noise, size=(K, spec.p_emit - 1))
            dispersions = np.full(K, disp_pool, dtype=np.float64)
            if spec.family.has_dispersion:
                lo, hi = spec.family.dispersion_bounds()
                dispersions = np.clip(dispersions * rng.uniform(0.8, 1.25, size=K), lo, hi)

        omegas: Optional[np.ndarray] = None
        if spec.informative_dropout and spec.p_drop > 0:
            if flat.dropout is not None:
                rate = float(np.clip(np.mean(flat.dropout), 1e-3, 1.0 - 1e-3))
            else:
                rate = 0.1
            base_logit = float(np.log(rate / (1.0 - rate)))
            omegas = np.zeros((K, spec.p_drop), dtype=np.float64)
            if K == 1:
                omegas[0, 0] = base_logit
            else:
                omegas[:, 0] = base_logit + np.linspace(-0.5, 0.5, K) + rng.normal(0.0, 0.05, size=K)
                if spec.p_drop > 1:
                    omegas[:, 1:] = rng.normal(0.0, 0.05, size=(K, spec.p_drop - 1))

        return ModelParams(
            init_params=init_p,
            trans_intercepts=ti,
            trans_slopes=ts,
            betas=betas,
            dispersions=dispersions,
            omegas=omegas,
        )

    def _reorder_params(
        self,
        params: ModelParams,
        spec: ModelSpec,
        engine: ParameterEngine,
        flat: FlatPanelData,
        ref_x: np.ndarray,
        ref_u: Optional[np.ndarray],
    ) -> ModelParams:
        K = spec.n_states
        if K <= 1:
            return params

        keys = []
        for k in range(K):
            mu_k = float(spec.family.mean(np.array([float(ref_x @ params.betas[k])]))[0])
            disp_k = float(params.dispersions[k])
            if params.omegas is not None and ref_u is not None:
                exit_k = float(expit(np.clip(float(ref_u @ params.omegas[k]), -30.0, 30.0)))
            else:
                exit_k = 0.0
            keys.append((round(mu_k, 10), round(disp_k, 10), round(exit_k, 10), k))

        order = np.array([item[3] for item in sorted(keys)], dtype=np.int64)
        if np.array_equal(order, np.arange(K)):
            return params

        new_p = params.copy()
        new_p.betas = params.betas[order].copy()
        new_p.dispersions = params.dispersions[order].copy()
        if params.omegas is not None:
            new_p.omegas = params.omegas[order].copy()

        if not spec.covariate_initial:
            pi = homogeneous_pi_from_logits(params.init_params, K)[order]
            new_p.init_params = homogeneous_logits_from_pi(pi, spec.logit_bound)
        else:
            full = np.vstack([params.init_params, np.zeros((1, spec.p_init), dtype=np.float64)])
            perm = full[order]
            new_p.init_params = (perm[:-1] - perm[-1:]).copy()

        off_idx = off_diag_indices(K)
        if spec.transition_type == "homogeneous":
            Q = homogeneous_Q_from_intercepts(params.trans_intercepts, K)
            Q_perm = Q[np.ix_(order, order)]
            new_p.trans_intercepts = homogeneous_intercepts_from_Q(Q_perm, spec.logit_bound)
        elif spec.parameterization == "diagonal_reference":
            new_ti = np.empty_like(params.trans_intercepts)
            new_ts = params.trans_slopes[order].copy()
            for new_l, old_l in enumerate(order):
                old_off = off_idx[int(old_l)]
                old_map = {old_k: params.trans_intercepts[int(old_l), idx] for idx, old_k in enumerate(old_off)}
                for idx, new_k in enumerate(off_idx[new_l]):
                    new_ti[new_l, idx] = old_map[int(order[new_k])]
            new_p.trans_intercepts = new_ti
            new_p.trans_slopes = new_ts
        elif spec.parameterization == "source_target":
            new_ti = np.empty_like(params.trans_intercepts)
            new_ts = np.empty_like(params.trans_slopes)
            for new_l, old_l in enumerate(order):
                full_a = np.append(params.trans_intercepts[int(old_l)], 0.0)
                full_s = np.vstack([params.trans_slopes[int(old_l)], np.zeros((1, spec.p_z))])
                perm_a = full_a[order]
                perm_s = full_s[order]
                new_ti[new_l] = perm_a[:-1] - perm_a[-1]
                new_ts[new_l] = perm_s[:-1] - perm_s[-1:]
            new_p.trans_intercepts = new_ti
            new_p.trans_slopes = new_ts
        else:
            if K == 2:
                if order[0] == 1 and order[1] == 0:
                    new_p.trans_intercepts = -params.trans_intercepts[order].copy()
                    new_p.trans_slopes = -params.trans_slopes[order].copy()
            elif order[-1] == K - 1:
                sub = order[:-1]
                new_p.trans_intercepts = params.trans_intercepts[np.ix_(order, sub)].copy()
                new_p.trans_slopes = params.trans_slopes[order].copy()
            else:
                _, _, gamma_all, xi_all = engine.e_step(params, flat)
                xi_perm = xi_all[:, order, :][:, :, order] if xi_all.shape[0] > 0 else xi_all
                new_p = engine.m_step(new_p, flat, gamma_all[:, order], xi_perm)

        return new_p

    def fit(self, dataset: PanelDataset) -> "FastUnbalancedGLMHMM":
        flat = self._pack_dataset(dataset)
        self.family.validate_response(flat.y, trials=flat.trials)
        spec = self._build_spec(flat)
        engine = ParameterEngine(spec)

        pooled_fit = self.family.fit_weighted(
            y=flat.y,
            X=flat.X,
            weights=flat.weights,
            offset=flat.offset,
            trials=flat.trials,
            dispersion=self.family.default_dispersion(),
            l2_reg=max(self.emission_l2_reg, 1e-4),
            penalize_intercept=self.penalize_intercept,
            max_iter=30,
        )

        rng = np.random.default_rng(self.random_state)
        n_restarts = 1 if self.n_states == 1 else self.n_init
        best_res: Optional[SolverResult] = None
        total_elapsed = 0.0

        for r in range(n_restarts):
            init_params = self._initialize_params(spec, flat, rng, r, pooled_fit)
            try:
                if self.n_states == 1:
                    _, _, g1, x1 = engine.e_step(init_params, flat)
                    p1 = engine.m_step(init_params, flat, g1, x1)
                    v1 = engine.pack(p1)
                    pen_ll1, grad1 = engine.evaluate_penalized_loglik_and_grad(v1, flat)
                    ll1 = pen_ll1 + engine.compute_penalty(p1)
                    res = SolverResult(
                        params=p1,
                        loglik=ll1,
                        penalized_loglik=pen_ll1,
                        converged=True,
                        n_iter=1,
                        n_em_steps=1,
                        n_lbfgs_evals=1,
                        n_fallbacks=0,
                        grad_inf_norm=float(np.max(np.abs(grad1))) if grad1.size else 0.0,
                        scaled_grad_inf_norm=(float(np.max(np.abs(grad1))) / max(float(flat.N), 1.0)) if grad1.size else 0.0,
                        elapsed_sec=0.0,
                        loglik_history=[ll1],
                        pen_loglik_history=[pen_ll1],
                        solver_name=self.solver,
                    )
                elif self.solver == "uem":
                    res = solve_uem(
                        engine, init_params, flat,
                        max_iter=self.max_iter, tol=self.tol,
                        verbose=self.verbose, restart_idx=r,
                    )
                elif self.solver == "squarem":
                    res = solve_squarem(
                        engine, init_params, flat,
                        max_iter=self.max_iter, tol=self.tol,
                        verbose=self.verbose, restart_idx=r,
                    )
                else:
                    res = solve_qnem(
                        engine, init_params, flat,
                        max_iter=self.max_iter, tol=self.tol, gtol=self.gtol,
                        qnem_warmup_iters=self.qnem_warmup_iters,
                        qnem_lbfgs_block=self.qnem_lbfgs_block,
                        qnem_fallback_em_iters=self.qnem_fallback_em_iters,
                        verbose=self.verbose, restart_idx=r,
                    )
                total_elapsed += res.elapsed_sec
                if best_res is None or res.penalized_loglik > best_res.penalized_loglik:
                    best_res = res
            except FloatingPointError:
                if self.verbose:
                    print(f"[restart {r + 1}] Numerical failure; skipping.")
                continue

        if best_res is None:
            raise RuntimeError("All optimization restarts failed due to numerical errors.")

        self.spec_ = spec
        self.engine_ = engine
        self.reference_x_ = np.mean(flat.X, axis=0)
        self.reference_u_ = (
            np.mean(flat.U_drop, axis=0) if flat.U_drop is not None else None
        )

        params_final = best_res.params
        if self.order_states and self.n_states > 1:
            params_final = self._reorder_params(
                params_final, spec, engine, flat, self.reference_x_, self.reference_u_
            )

        ll_final, pen_final, _, _ = engine.e_step(params_final, flat)

        self.params_ = params_final
        self.solver_result_ = best_res
        self.betas_ = params_final.betas
        self.dispersions_ = params_final.dispersions
        self.omegas_ = params_final.omegas
        self.loglik_ = float(ll_final)
        self.penalized_loglik_ = float(pen_final)
        self.loglik_history_ = list(best_res.loglik_history)
        self.penalized_loglik_history_ = list(best_res.pen_loglik_history)
        self.converged_ = bool(best_res.converged)
        self.n_iter_ = int(best_res.n_iter)
        self.elapsed_sec_ = float(total_elapsed)
        self.feature_names_emit_ = list(flat.feature_names_emit)
        self.feature_names_trans_ = list(flat.feature_names_trans)
        self.feature_names_init_ = list(flat.feature_names_init)
        self.feature_names_dropout_ = list(flat.feature_names_dropout)
        self._is_fitted = True
        return self

    @property
    def n_parameters(self) -> int:
        self._check_is_fitted()
        assert self.engine_ is not None
        return int(self.engine_.n_packed)

    @property
    def pi_(self) -> np.ndarray:
        self._check_is_fitted()
        assert self.params_ is not None and self.spec_ is not None
        if self.spec_.covariate_initial:
            raise AttributeError("pi_ is entity-specific when covariate_initial=True.")
        return homogeneous_pi_from_logits(self.params_.init_params, self.n_states)

    @property
    def Q_(self) -> np.ndarray:
        self._check_is_fitted()
        assert self.params_ is not None and self.spec_ is not None
        if self.spec_.transition_type != "homogeneous":
            return self.transition_matrix_at(None)
        return homogeneous_Q_from_intercepts(self.params_.trans_intercepts, self.n_states)

    def transition_matrix_at(self, z: Optional[np.ndarray] = None) -> np.ndarray:
        self._check_is_fitted()
        assert self.params_ is not None and self.spec_ is not None
        K = self.n_states
        if K == 1:
            return np.ones((1, 1), dtype=np.float64)
        if self.spec_.transition_type == "homogeneous":
            return homogeneous_Q_from_intercepts(self.params_.trans_intercepts, K)

        z_arr = (
            np.zeros((1, self.spec_.p_z), dtype=np.float64)
            if z is None
            else np.asarray(z, dtype=np.float64).reshape(1, self.spec_.p_z)
        )
        eta = np.zeros((1, K, K), dtype=np.float64)
        off_idx = off_diag_indices(K)
        if self.spec_.parameterization == "diagonal_reference":
            lin = z_arr @ self.params_.trans_slopes.T if self.spec_.p_z > 0 else np.zeros((1, K))
            for l in range(K):
                eta[0, l, off_idx[l]] = self.params_.trans_intercepts[l] + lin[0, l]
        elif self.spec_.parameterization == "source_shared":
            lin = z_arr @ self.params_.trans_slopes.T if self.spec_.p_z > 0 else np.zeros((1, K))
            eta[0, :, :-1] = self.params_.trans_intercepts + lin[0, :, None]
        else:
            lin = (
                np.einsum("np,lkp->nlk", z_arr, self.params_.trans_slopes)
                if self.spec_.p_z > 0
                else np.zeros((1, K, K - 1))
            )
            eta[0, :, :-1] = self.params_.trans_intercepts + lin[0]
        eta = np.clip(eta, -30.0, 30.0)
        return np.exp(eta[0] - logsumexp(eta[0], axis=1, keepdims=True))

    def expected_state_durations(self, z: Optional[np.ndarray] = None) -> np.ndarray:
        Q = self.transition_matrix_at(z)
        if self.n_states == 1:
            return np.array([np.inf], dtype=np.float64)
        return 1.0 / (1.0 - np.clip(np.diag(Q), 0.0, 1.0 - 1e-12))

    def score(self, dataset: PanelDataset, include_dropout: bool = True) -> float:
        self._check_is_fitted()
        assert self.engine_ is not None and self.params_ is not None
        flat = self._pack_dataset(dataset)
        log_pi = self.engine_.compute_log_pi_all(self.params_, flat)
        log_tr, is_homog = self.engine_.compute_log_trans_all(self.params_, flat)
        log_em, _, _, _ = self.engine_.compute_log_emit_all(
            self.params_, flat, include_dropout=include_dropout, need_grads=False
        )
        ll, _, _ = batch_forward_backward_log(
            log_pi, log_em, log_tr, flat.obs_offsets, flat.trans_offsets,
            homogeneous_trans=is_homog, use_numba=self.use_numba,
        )
        return float(ll)

    def aic(self, dataset: Optional[PanelDataset] = None) -> float:
        ll = self.loglik_ if dataset is None else self.score(dataset)
        return float(-2.0 * ll + 2.0 * self.n_parameters)

    def bic(self, dataset: PanelDataset) -> float:
        ll = self.score(dataset)
        return float(-2.0 * ll + self.n_parameters * np.log(max(dataset.n_obs, 1)))

    def predict_posterior(
        self, dataset: PanelDataset, include_dropout: bool = True
    ) -> List[Dict[str, Any]]:
        self._check_is_fitted()
        assert self.engine_ is not None and self.params_ is not None
        flat = self._pack_dataset(dataset)
        log_pi = self.engine_.compute_log_pi_all(self.params_, flat)
        log_tr, is_homog = self.engine_.compute_log_trans_all(self.params_, flat)
        log_em, _, _, _ = self.engine_.compute_log_emit_all(
            self.params_, flat, include_dropout=include_dropout, need_grads=False
        )
        _, gamma_all, xi_all = batch_forward_backward_log(
            log_pi, log_em, log_tr, flat.obs_offsets, flat.trans_offsets,
            homogeneous_trans=is_homog, use_numba=self.use_numba,
        )
        results: List[Dict[str, Any]] = []
        for i, seq in enumerate(dataset):
            s, e = int(flat.obs_offsets[i]), int(flat.obs_offsets[i + 1])
            ts, te = int(flat.trans_offsets[i]), int(flat.trans_offsets[i + 1])
            results.append(
                {
                    "entity_id": seq.entity_id,
                    "gamma": gamma_all[s:e].copy(),
                    "xi": xi_all[ts:te].copy(),
                }
            )
        return results

    def predict_states(
        self,
        dataset: PanelDataset,
        method: str = "viterbi",
        include_dropout: bool = True,
    ) -> List[np.ndarray]:
        self._check_is_fitted()
        assert self.engine_ is not None and self.params_ is not None
        if method not in ("viterbi", "posterior"):
            raise ValueError("method must be 'viterbi' or 'posterior'.")
        flat = self._pack_dataset(dataset)
        log_pi = self.engine_.compute_log_pi_all(self.params_, flat)
        log_tr, is_homog = self.engine_.compute_log_trans_all(self.params_, flat)
        log_em, _, _, _ = self.engine_.compute_log_emit_all(
            self.params_, flat, include_dropout=include_dropout, need_grads=False
        )
        if method == "viterbi":
            states_all, _ = batch_viterbi_log(
                log_pi, log_em, log_tr, flat.obs_offsets, flat.trans_offsets,
                homogeneous_trans=is_homog, use_numba=self.use_numba,
            )
        else:
            _, gamma_all, _ = batch_forward_backward_log(
                log_pi, log_em, log_tr, flat.obs_offsets, flat.trans_offsets,
                homogeneous_trans=is_homog, use_numba=self.use_numba,
            )
            states_all = np.argmax(gamma_all, axis=1).astype(np.int64)

        return [
            states_all[int(flat.obs_offsets[i]) : int(flat.obs_offsets[i + 1])].copy()
            for i in range(flat.M)
        ]

    def predict(
        self,
        dataset: PanelDataset,
        mode: str = "predicted",
        include_dropout: bool = False,
        include_past_survival: bool = True,
    ) -> List[np.ndarray]:
        self._check_is_fitted()
        assert self.engine_ is not None and self.params_ is not None
        if mode not in ("predicted", "filtered", "smoothed"):
            raise ValueError("mode must be 'predicted', 'filtered', or 'smoothed'.")

        flat = self._pack_dataset(dataset)
        K = self.n_states
        eta_lin = flat.X @ self.params_.betas.T
        mu_all = np.empty((flat.N, K), dtype=np.float64)
        for k in range(K):
            mu_all[:, k] = self.family.mean(eta_lin[:, k], offset=flat.offset, trials=flat.trials)

        log_pi = self.engine_.compute_log_pi_all(self.params_, flat)
        log_tr, is_homog = self.engine_.compute_log_trans_all(self.params_, flat)
        log_em, _, _, _ = self.engine_.compute_log_emit_all(
            self.params_,
            flat,
            include_dropout=(include_dropout if mode == "smoothed" else False),
            need_grads=False,
        )
        if (
            mode != "smoothed"
            and include_past_survival
            and self.informative_dropout
            and self.params_.omegas is not None
            and flat.U_drop is not None
        ):
            eta_d = np.clip(flat.U_drop @ self.params_.omegas.T, -30.0, 30.0)
            log_em = log_em - np.logaddexp(0.0, eta_d)

        if mode == "smoothed":
            _, w_all, _ = batch_forward_backward_log(
                log_pi, log_em, log_tr, flat.obs_offsets, flat.trans_offsets,
                homogeneous_trans=is_homog, use_numba=self.use_numba,
            )
        else:
            filt_all, pred_all = batch_filter_predict_log(
                log_pi, log_em, log_tr, flat.obs_offsets, flat.trans_offsets,
                homogeneous_trans=is_homog, use_numba=self.use_numba,
            )
            w_all = pred_all if mode == "predicted" else filt_all

        yhat_all = np.sum(w_all * mu_all, axis=1)
        return [
            yhat_all[int(flat.obs_offsets[i]) : int(flat.obs_offsets[i + 1])].copy()
            for i in range(flat.M)
        ]

    def emission_table(self) -> pd.DataFrame:
        self._check_is_fitted()
        assert self.betas_ is not None and self.dispersions_ is not None
        df = pd.DataFrame(
            self.betas_.T,
            index=self.feature_names_emit_,
            columns=[f"state_{k}" for k in range(self.n_states)],
        )
        if self.family.has_dispersion:
            df = pd.concat(
                [df, pd.DataFrame([self.dispersions_], index=["dispersion_phi"], columns=df.columns)],
                axis=0,
            )
        return df

    def dropout_table(self) -> pd.DataFrame:
        self._check_is_fitted()
        if self.omegas_ is None:
            return pd.DataFrame()
        return pd.DataFrame(
            self.omegas_.T,
            index=self.feature_names_dropout_,
            columns=[f"state_{k}" for k in range(self.n_states)],
        )

    def odds_ratios(self) -> pd.DataFrame:
        self._check_is_fitted()
        assert self.params_ is not None and self.spec_ is not None
        if self.n_states == 1 or self.spec_.transition_type == "homogeneous":
            return pd.DataFrame()
        K = self.n_states
        rows = []
        if self.spec_.parameterization in ("diagonal_reference", "source_shared"):
            for l in range(K):
                for j, fname in enumerate(self.feature_names_trans_):
                    coef = float(self.params_.trans_slopes[l, j])
                    target = (
                        f"switch (vs stay {l})"
                        if self.spec_.parameterization == "diagonal_reference"
                        else f"non_ref (vs {K - 1})"
                    )
                    rows.append(
                        {
                            "source_state": l,
                            "target_state": target,
                            "feature": fname,
                            "coef": coef,
                            "odds_ratio": float(np.exp(np.clip(coef, -30.0, 30.0))),
                        }
                    )
        else:
            for l in range(K):
                for k in range(K - 1):
                    for j, fname in enumerate(self.feature_names_trans_):
                        coef = float(self.params_.trans_slopes[l, k, j])
                        rows.append(
                            {
                                "source_state": l,
                                "target_state": f"{k} (vs {K - 1})",
                                "feature": fname,
                                "coef": coef,
                                "odds_ratio": float(np.exp(np.clip(coef, -30.0, 30.0))),
                            }
                        )
        return pd.DataFrame(rows)

    def sandwich_se(
        self,
        dataset: PanelDataset,
        eps: float = 1e-5,
        small_sample_correction: bool = True,
        alpha: float = 0.05,
        eig_floor: float = 1e-8,
    ) -> Dict[str, Any]:
        """Compute entity-clustered Huber-White sandwich standard errors."""
        from .diagnostics import sandwich_covariance
        return sandwich_covariance(
            self,
            dataset,
            eps=eps,
            small_sample_correction=small_sample_correction,
            alpha=alpha,
            eig_floor=eig_floor,
        )

    def quantile_residuals(
        self,
        dataset: PanelDataset,
        include_past_survival: bool = False,
        random_state: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """Compute strictly causal one-step-ahead quantile pseudo-residuals."""
        from .diagnostics import quantile_pseudo_residuals
        return quantile_pseudo_residuals(
            self,
            dataset,
            include_past_survival=include_past_survival,
            random_state=random_state,
        )

    def solver_summary(self) -> Dict[str, Any]:
        self._check_is_fitted()
        assert self.solver_result_ is not None
        r = self.solver_result_
        return {
            "solver": r.solver_name,
            "converged": r.converged,
            "loglik": self.loglik_,
            "penalized_loglik": self.penalized_loglik_,
            "n_iter": r.n_iter,
            "n_em_steps": r.n_em_steps,
            "n_lbfgs_evals": r.n_lbfgs_evals,
            "n_fallbacks": r.n_fallbacks,
            "grad_inf_norm": r.grad_inf_norm,
            "scaled_grad_inf_norm": r.scaled_grad_inf_norm,
            "elapsed_sec": self.elapsed_sec_,
        }


class FastHomogeneousUGLMHMM(FastUnbalancedGLMHMM):
    def __init__(self, n_states: int = 2, family: Union[str, ExponentialFamily] = "poisson", **kwargs: Any) -> None:
        kwargs["transition_type"] = "homogeneous"
        super().__init__(n_states=n_states, family=family, **kwargs)


class FastHeterogeneousUGLMHMM(FastUnbalancedGLMHMM):
    def __init__(
        self,
        n_states: int = 2,
        family: Union[str, ExponentialFamily] = "poisson",
        parameterization: str = "diagonal_reference",
        **kwargs: Any,
    ) -> None:
        kwargs["transition_type"] = "heterogeneous"
        kwargs["parameterization"] = parameterization
        super().__init__(n_states=n_states, family=family, **kwargs)


class FastAutoregressiveUGLMHMM(FastUnbalancedGLMHMM):
    def __init__(
        self,
        n_states: int = 2,
        family: Union[str, ExponentialFamily] = "poisson",
        parameterization: str = "diagonal_reference",
        ar_transform: Union[str, Callable[[np.ndarray], np.ndarray]] = "identity",
        **kwargs: Any,
    ) -> None:
        kwargs["transition_type"] = "autoregressive"
        kwargs["parameterization"] = parameterization
        kwargs["ar_transform"] = ar_transform
        super().__init__(n_states=n_states, family=family, **kwargs)
