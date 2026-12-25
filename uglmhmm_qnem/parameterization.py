"""
Unconstrained parameter packing, exact Fisher-score analytical marginal
log-likelihood gradients, and compiled U-EM step primitives for U-GLM-HMM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from .data import FlatPanelData
from .families import ExponentialFamily
from .kernels import batch_forward_backward_log

VALID_TRANSITION_TYPES = ("homogeneous", "heterogeneous", "autoregressive")
VALID_PARAMETERIZATIONS = ("diagonal_reference", "source_shared", "source_target")


@dataclass
class ModelSpec:
    """Immutable architectural specification of a U-GLM-HMM instance."""

    n_states: int
    family: ExponentialFamily
    covariate_initial: bool
    transition_type: str
    parameterization: str
    discrete_gap_power: bool
    informative_dropout: bool
    emission_l2_reg: float
    transition_l2_reg: float
    initial_l2_reg: float
    dropout_l2_reg: float
    penalize_intercept: bool
    p_emit: int
    p_init: int
    p_z: int
    p_drop: int
    use_numba: bool = True
    logit_bound: float = 18.0
    min_prob: float = 1e-8


@dataclass
class ModelParams:
    """Structured parameter container in native coordinates."""

    init_params: np.ndarray
    trans_intercepts: np.ndarray
    trans_slopes: np.ndarray
    betas: np.ndarray
    dispersions: np.ndarray
    omegas: Optional[np.ndarray] = None

    def copy(self) -> "ModelParams":
        return ModelParams(
            init_params=self.init_params.copy(),
            trans_intercepts=self.trans_intercepts.copy(),
            trans_slopes=self.trans_slopes.copy(),
            betas=self.betas.copy(),
            dispersions=self.dispersions.copy(),
            omegas=None if self.omegas is None else self.omegas.copy(),
        )


def off_diag_indices(K: int) -> List[List[int]]:
    return [[k for k in range(K) if k != l] for l in range(K)]


def homogeneous_pi_from_logits(init_logits: np.ndarray, K: int) -> np.ndarray:
    if K == 1:
        return np.array([1.0], dtype=np.float64)
    eta = np.zeros(K, dtype=np.float64)
    eta[:-1] = init_logits
    return np.exp(eta - float(logsumexp(eta)))


def homogeneous_logits_from_pi(pi: np.ndarray, logit_bound: float = 18.0) -> np.ndarray:
    K = pi.shape[0]
    if K == 1:
        return np.empty(0, dtype=np.float64)
    p_safe = np.clip(pi, 1e-12, 1.0)
    p_safe /= np.sum(p_safe)
    logits = np.log(p_safe[:-1]) - np.log(p_safe[-1])
    return np.clip(logits, -logit_bound, logit_bound)


def homogeneous_Q_from_intercepts(trans_intercepts: np.ndarray, K: int) -> np.ndarray:
    if K == 1:
        return np.ones((1, 1), dtype=np.float64)
    eta = np.zeros((K, K), dtype=np.float64)
    for l in range(K):
        off = [k for k in range(K) if k != l]
        eta[l, off] = trans_intercepts[l]
    return np.exp(eta - logsumexp(eta, axis=1, keepdims=True))


def homogeneous_intercepts_from_Q(Q: np.ndarray, logit_bound: float = 18.0) -> np.ndarray:
    K = Q.shape[0]
    if K == 1:
        return np.zeros((1, 0), dtype=np.float64)
    Q_safe = np.clip(Q, 1e-12, 1.0)
    Q_safe /= np.sum(Q_safe, axis=1, keepdims=True)
    a = np.empty((K, K - 1), dtype=np.float64)
    for l in range(K):
        off = [k for k in range(K) if k != l]
        a[l] = np.log(Q_safe[l, off]) - np.log(Q_safe[l, l])
    return np.clip(a, -logit_bound, logit_bound)


class ParameterEngine:
    """
    Handles unconstrained vector packing/unpacking, exact box bounds,
    vectorized log-probability assembly, exact analytical Fisher-score
    gradients, and compiled penalized U-EM updates.
    """

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self._off_diag = off_diag_indices(spec.n_states)
        self._compute_slices()

    def _compute_slices(self) -> None:
        s = self.spec
        K = s.n_states
        idx = 0

        if K <= 1:
            n_init = 0
        elif s.covariate_initial:
            n_init = (K - 1) * s.p_init
        else:
            n_init = K - 1
        self.sl_init = slice(idx, idx + n_init)
        idx += n_init

        if K <= 1:
            n_ti = 0
            n_ts = 0
        else:
            n_ti = K * (K - 1)
            if s.transition_type == "homogeneous":
                n_ts = 0
            elif s.parameterization in ("diagonal_reference", "source_shared"):
                n_ts = K * s.p_z
            else:
                n_ts = K * (K - 1) * s.p_z
        self.sl_ti = slice(idx, idx + n_ti)
        idx += n_ti
        self.sl_ts = slice(idx, idx + n_ts)
        idx += n_ts

        n_beta = K * s.p_emit
        self.sl_beta = slice(idx, idx + n_beta)
        idx += n_beta

        n_disp = K if s.family.has_dispersion else 0
        self.sl_disp = slice(idx, idx + n_disp)
        idx += n_disp

        n_drop = (K * s.p_drop) if (s.informative_dropout and s.p_drop > 0) else 0
        self.sl_drop = slice(idx, idx + n_drop)
        idx += n_drop

        self.n_packed = idx

    def pack(self, params: ModelParams) -> np.ndarray:
        s = self.spec
        v = np.empty(self.n_packed, dtype=np.float64)
        if self.sl_init.stop > self.sl_init.start:
            v[self.sl_init] = params.init_params.ravel()
        if self.sl_ti.stop > self.sl_ti.start:
            v[self.sl_ti] = params.trans_intercepts.ravel()
        if self.sl_ts.stop > self.sl_ts.start:
            v[self.sl_ts] = params.trans_slopes.ravel()
        v[self.sl_beta] = params.betas.ravel()
        if s.family.has_dispersion:
            phi_lo, phi_hi = s.family.dispersion_bounds()
            v[self.sl_disp] = np.log(np.clip(params.dispersions, phi_lo, phi_hi))
        if self.sl_drop.stop > self.sl_drop.start:
            assert params.omegas is not None
            v[self.sl_drop] = params.omegas.ravel()
        return v

    def unpack(self, v: np.ndarray) -> ModelParams:
        s = self.spec
        K = s.n_states

        if K <= 1:
            init_p = np.empty(0, dtype=np.float64)
        elif s.covariate_initial:
            init_p = v[self.sl_init].reshape(K - 1, s.p_init).copy()
        else:
            init_p = v[self.sl_init].copy()

        if K <= 1:
            ti = np.zeros((1, 0), dtype=np.float64)
            ts = np.empty(0, dtype=np.float64)
        else:
            ti = v[self.sl_ti].reshape(K, K - 1).copy()
            if s.transition_type == "homogeneous":
                ts = np.empty(0, dtype=np.float64)
            elif s.parameterization in ("diagonal_reference", "source_shared"):
                ts = v[self.sl_ts].reshape(K, s.p_z).copy()
            else:
                ts = v[self.sl_ts].reshape(K, K - 1, s.p_z).copy()

        betas = v[self.sl_beta].reshape(K, s.p_emit).copy()
        if s.family.has_dispersion:
            phi_lo, phi_hi = s.family.dispersion_bounds()
            log_disp = np.clip(v[self.sl_disp], np.log(phi_lo), np.log(phi_hi))
            dispersions = np.exp(log_disp)
        else:
            dispersions = np.full(K, s.family.default_dispersion(), dtype=np.float64)

        omegas: Optional[np.ndarray] = None
        if self.sl_drop.stop > self.sl_drop.start:
            omegas = v[self.sl_drop].reshape(K, s.p_drop).copy()

        return ModelParams(
            init_params=init_p,
            trans_intercepts=ti,
            trans_slopes=ts,
            betas=betas,
            dispersions=dispersions,
            omegas=omegas,
        )

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        s = self.spec
        b: List[Tuple[Optional[float], Optional[float]]] = [(None, None)] * self.n_packed
        lb = s.logit_bound

        if not s.covariate_initial:
            for j in range(self.sl_init.start, self.sl_init.stop):
                b[j] = (-lb, lb)
        if s.transition_type == "homogeneous":
            for j in range(self.sl_ti.start, self.sl_ti.stop):
                b[j] = (-lb, lb)
        else:
            for j in range(self.sl_ti.start, self.sl_ti.stop):
                b[j] = (-25.0, 25.0)

        if s.family.has_dispersion:
            phi_lo, phi_hi = s.family.dispersion_bounds()
            lo, hi = float(np.log(phi_lo)), float(np.log(phi_hi))
            for j in range(self.sl_disp.start, self.sl_disp.stop):
                b[j] = (lo, hi)

        return b

    def clip_to_bounds(self, v: np.ndarray) -> np.ndarray:
        out = v.copy()
        for j, (lo, hi) in enumerate(self.bounds()):
            if lo is not None and out[j] < lo:
                out[j] = lo
            if hi is not None and out[j] > hi:
                out[j] = hi
        return out

    def compute_penalty(self, params: ModelParams) -> float:
        s = self.spec
        pen = 0.0

        if s.emission_l2_reg > 0.0 and s.p_emit > 0:
            start_c = 0 if s.penalize_intercept else 1
            if start_c < s.p_emit:
                pen += 0.5 * s.emission_l2_reg * float(np.sum(params.betas[:, start_c:] ** 2))

        if s.covariate_initial and s.n_states > 1 and s.initial_l2_reg > 0.0 and s.p_init > 0:
            start_c = 0 if s.penalize_intercept else 1
            if start_c < s.p_init:
                pen += 0.5 * s.initial_l2_reg * float(
                    np.sum(params.init_params[:, start_c:] ** 2)
                )

        if (
            s.transition_type != "homogeneous"
            and s.n_states > 1
            and s.transition_l2_reg > 0.0
            and params.trans_slopes.size > 0
        ):
            pen += 0.5 * s.transition_l2_reg * float(np.sum(params.trans_slopes ** 2))

        if (
            s.informative_dropout
            and params.omegas is not None
            and s.dropout_l2_reg > 0.0
            and s.p_drop > 0
        ):
            start_c = 0 if s.penalize_intercept else 1
            if start_c < s.p_drop:
                pen += 0.5 * s.dropout_l2_reg * float(np.sum(params.omegas[:, start_c:] ** 2))

        return pen

    def compute_log_pi_all(self, params: ModelParams, flat: FlatPanelData) -> np.ndarray:
        s = self.spec
        K = s.n_states
        if K == 1:
            return np.zeros((flat.M, 1), dtype=np.float64)
        if not s.covariate_initial:
            eta = np.zeros(K, dtype=np.float64)
            eta[:-1] = params.init_params
            log_pi = eta - float(logsumexp(eta))
            return np.broadcast_to(log_pi[None, :], (flat.M, K)).copy()
        eta = np.zeros((flat.M, K), dtype=np.float64)
        eta[:, :-1] = np.clip(flat.W_init @ params.init_params.T, -30.0, 30.0)
        return eta - logsumexp(eta, axis=1, keepdims=True)

    def compute_log_trans_all(
        self, params: ModelParams, flat: FlatPanelData
    ) -> Tuple[np.ndarray, bool]:
        s = self.spec
        K = s.n_states
        if K == 1:
            return np.zeros((1, 1, 1), dtype=np.float64), True

        if s.transition_type == "homogeneous":
            eta = np.zeros((K, K), dtype=np.float64)
            for l in range(K):
                eta[l, self._off_diag[l]] = params.trans_intercepts[l]
            log_Q = eta - logsumexp(eta, axis=1, keepdims=True)
            if not s.discrete_gap_power or flat.N_tr == 0 or np.allclose(flat.delta_t, 1.0):
                return log_Q[None, :, :].copy(), True
            Q = np.exp(log_Q)
            steps = np.maximum(1, np.rint(flat.delta_t).astype(np.int64))
            unique_steps = np.unique(steps)
            out = np.empty((flat.N_tr, K, K), dtype=np.float64)
            for m in unique_steps:
                Qm = np.linalg.matrix_power(Q, int(m))
                Qm = np.clip(Qm, 1e-15, 1.0)
                Qm /= np.sum(Qm, axis=1, keepdims=True)
                out[steps == m] = np.log(Qm)
            return out, False

        if flat.N_tr == 0:
            return np.zeros((0, K, K), dtype=np.float64), False

        eta = np.zeros((flat.N_tr, K, K), dtype=np.float64)
        if s.parameterization == "diagonal_reference":
            lin = (
                flat.Z_trans @ params.trans_slopes.T
                if s.p_z > 0
                else np.zeros((flat.N_tr, K), dtype=np.float64)
            )
            for l in range(K):
                off = self._off_diag[l]
                eta[:, l, off] = params.trans_intercepts[l][None, :] + lin[:, l : l + 1]
        elif s.parameterization == "source_shared":
            lin = (
                flat.Z_trans @ params.trans_slopes.T
                if s.p_z > 0
                else np.zeros((flat.N_tr, K), dtype=np.float64)
            )
            eta[:, :, :-1] = params.trans_intercepts[None, :, :] + lin[:, :, None]
        else:
            if s.p_z > 0:
                lin = np.einsum("np,lkp->nlk", flat.Z_trans, params.trans_slopes)
            else:
                lin = np.zeros((flat.N_tr, K, K - 1), dtype=np.float64)
            eta[:, :, :-1] = params.trans_intercepts[None, :, :] + lin

        eta = np.clip(eta, -30.0, 30.0)
        return eta - logsumexp(eta, axis=2, keepdims=True), False

    def compute_log_emit_all(
        self,
        params: ModelParams,
        flat: FlatPanelData,
        include_dropout: bool = True,
        need_grads: bool = False,
    ) -> Tuple[
        np.ndarray,
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        s = self.spec
        K = s.n_states
        eta_lin = flat.X @ params.betas.T

        log_emit = np.empty((flat.N, K), dtype=np.float64)
        d_eta = np.empty((flat.N, K), dtype=np.float64) if need_grads else None
        d_logphi = (
            np.empty((flat.N, K), dtype=np.float64)
            if (need_grads and s.family.has_dispersion)
            else None
        )

        for k in range(K):
            disp_k = float(params.dispersions[k])
            if need_grads:
                ll_k, de_k, dp_k = s.family.log_prob_and_grad(
                    y=flat.y,
                    eta=eta_lin[:, k],
                    dispersion=disp_k,
                    offset=flat.offset,
                    trials=flat.trials,
                )
                log_emit[:, k] = flat.weights * ll_k
                assert d_eta is not None
                d_eta[:, k] = de_k
                if d_logphi is not None and dp_k is not None:
                    d_logphi[:, k] = dp_k
            else:
                ll_k = s.family.log_prob(
                    y=flat.y,
                    eta=eta_lin[:, k],
                    dispersion=disp_k,
                    offset=flat.offset,
                    trials=flat.trials,
                )
                log_emit[:, k] = flat.weights * ll_k

        p_drop_hat: Optional[np.ndarray] = None
        if (
            include_dropout
            and s.informative_dropout
            and params.omegas is not None
            and flat.U_drop is not None
            and flat.dropout is not None
        ):
            eta_d = np.clip(flat.U_drop @ params.omegas.T, -30.0, 30.0)
            log_emit += flat.dropout[:, None] * eta_d - np.logaddexp(0.0, eta_d)
            if need_grads:
                p_drop_hat = expit(eta_d)

        return log_emit, d_eta, d_logphi, p_drop_hat

    def evaluate_penalized_loglik_and_grad(
        self, v: np.ndarray, flat: FlatPanelData
    ) -> Tuple[float, np.ndarray]:
        s = self.spec
        K = s.n_states
        params = self.unpack(v)

        log_pi_all = self.compute_log_pi_all(params, flat)
        log_trans_all, is_homog_single = self.compute_log_trans_all(params, flat)
        log_emit_all, d_eta, d_logphi, p_drop_hat = self.compute_log_emit_all(
            params, flat, include_dropout=True, need_grads=True
        )

        ll, gamma_all, xi_all = batch_forward_backward_log(
            log_pi_all=log_pi_all,
            log_emit_all=log_emit_all,
            log_trans_all=log_trans_all,
            obs_offsets=flat.obs_offsets,
            trans_offsets=flat.trans_offsets,
            homogeneous_trans=is_homog_single,
            use_numba=s.use_numba,
        )

        pen = self.compute_penalty(params)
        pen_ll = ll - pen
        grad = np.zeros(self.n_packed, dtype=np.float64)

        # Block 1: Initial state gradient
        if K > 1:
            gamma_init = gamma_all[flat.obs_offsets[:-1]]
            pi_all = np.exp(log_pi_all)
            diff_init = gamma_init[:, :-1] - pi_all[:, :-1]
            if not s.covariate_initial:
                grad[self.sl_init] = np.sum(diff_init, axis=0)
            else:
                g_zeta = diff_init.T @ flat.W_init
                if s.initial_l2_reg > 0.0:
                    start_c = 0 if s.penalize_intercept else 1
                    if start_c < s.p_init:
                        g_zeta[:, start_c:] -= s.initial_l2_reg * params.init_params[:, start_c:]
                grad[self.sl_init] = g_zeta.ravel()

        # Block 2: Transition gradient
        if K > 1 and flat.N_tr > 0:
            if s.transition_type == "homogeneous":
                if is_homog_single:
                    C = np.sum(xi_all, axis=0)
                    C_row = np.sum(C, axis=1)
                    Q = np.exp(log_trans_all[0])
                    g_ti = np.empty((K, K - 1), dtype=np.float64)
                    for l in range(K):
                        off = self._off_diag[l]
                        g_ti[l] = C[l, off] - C_row[l] * Q[l, off]
                    grad[self.sl_ti] = g_ti.ravel()
                else:
                    Q = homogeneous_Q_from_intercepts(params.trans_intercepts, K)
                    steps = np.maximum(1, np.rint(flat.delta_t).astype(np.int64))
                    G_Q = np.zeros((K, K), dtype=np.float64)
                    for m in np.unique(steps):
                        m_int = int(m)
                        S_m = np.sum(xi_all[steps == m], axis=0)
                        powers = [np.eye(K, dtype=np.float64)]
                        for _ in range(m_int):
                            powers.append(powers[-1] @ Q)
                        Q_m = np.clip(powers[m_int], 1e-15, 1.0)
                        D_m = S_m / Q_m
                        for r in range(m_int):
                            G_Q += powers[r].T @ D_m @ powers[m_int - 1 - r].T
                    row_dot = np.sum(Q * G_Q, axis=1)
                    g_ti = np.empty((K, K - 1), dtype=np.float64)
                    for l in range(K):
                        off = self._off_diag[l]
                        g_ti[l] = Q[l, off] * (G_Q[l, off] - row_dot[l])
                    grad[self.sl_ti] = g_ti.ravel()
            else:
                Q_all = np.exp(log_trans_all)
                xi_row = np.sum(xi_all, axis=2, keepdims=True)
                R_all = xi_all - xi_row * Q_all

                if s.parameterization == "diagonal_reference":
                    g_ti = np.empty((K, K - 1), dtype=np.float64)
                    g_ts = np.empty((K, s.p_z), dtype=np.float64)
                    for l in range(K):
                        off = self._off_diag[l]
                        R_off = R_all[:, l, off]
                        g_ti[l] = np.sum(R_off, axis=0)
                        if s.p_z > 0:
                            r_sum = np.sum(R_off, axis=1)
                            g_ts[l] = flat.Z_trans.T @ r_sum - s.transition_l2_reg * params.trans_slopes[l]
                    grad[self.sl_ti] = g_ti.ravel()
                    if s.p_z > 0:
                        grad[self.sl_ts] = g_ts.ravel()

                elif s.parameterization == "source_shared":
                    R_nonref = R_all[:, :, :-1]
                    g_ti = np.sum(R_nonref, axis=0)
                    grad[self.sl_ti] = g_ti.ravel()
                    if s.p_z > 0:
                        r_sum = np.sum(R_nonref, axis=2)
                        g_ts = r_sum.T @ flat.Z_trans - s.transition_l2_reg * params.trans_slopes
                        grad[self.sl_ts] = g_ts.ravel()

                else:
                    R_nonref = R_all[:, :, :-1]
                    g_ti = np.sum(R_nonref, axis=0)
                    grad[self.sl_ti] = g_ti.ravel()
                    if s.p_z > 0:
                        g_ts = (
                            np.einsum("nlk,np->lkp", R_nonref, flat.Z_trans)
                            - s.transition_l2_reg * params.trans_slopes
                        )
                        grad[self.sl_ts] = g_ts.ravel()

        # Block 3: Emission betas and log-dispersions
        assert d_eta is not None
        eff_w = gamma_all * flat.weights[:, None]
        g_betas = (eff_w * d_eta).T @ flat.X
        if s.emission_l2_reg > 0.0:
            start_c = 0 if s.penalize_intercept else 1
            if start_c < s.p_emit:
                g_betas[:, start_c:] -= s.emission_l2_reg * params.betas[:, start_c:]
        grad[self.sl_beta] = g_betas.ravel()

        if s.family.has_dispersion and d_logphi is not None:
            grad[self.sl_disp] = np.sum(eff_w * d_logphi, axis=0)

        # Block 4: Informative exit omegas
        if (
            self.sl_drop.stop > self.sl_drop.start
            and p_drop_hat is not None
            and flat.U_drop is not None
            and flat.dropout is not None
            and params.omegas is not None
        ):
            diff_d = gamma_all * (flat.dropout[:, None] - p_drop_hat)
            g_omega = diff_d.T @ flat.U_drop
            if s.dropout_l2_reg > 0.0:
                start_c = 0 if s.penalize_intercept else 1
                if start_c < s.p_drop:
                    g_omega[:, start_c:] -= s.dropout_l2_reg * params.omegas[:, start_c:]
            grad[self.sl_drop] = g_omega.ravel()

        return pen_ll, grad

    def neg_obj_and_grad(
        self, v: np.ndarray, flat: FlatPanelData
    ) -> Tuple[float, np.ndarray]:
        try:
            pen_ll, grad = self.evaluate_penalized_loglik_and_grad(v, flat)
            if not np.isfinite(pen_ll) or not np.all(np.isfinite(grad)):
                return 1e30, np.zeros_like(v)
            return -pen_ll, -grad
        except FloatingPointError:
            return 1e30, np.zeros_like(v)

    def e_step(
        self, params: ModelParams, flat: FlatPanelData
    ) -> Tuple[float, float, np.ndarray, np.ndarray]:
        s = self.spec
        log_pi_all = self.compute_log_pi_all(params, flat)
        log_trans_all, is_homog_single = self.compute_log_trans_all(params, flat)
        log_emit_all, _, _, _ = self.compute_log_emit_all(
            params, flat, include_dropout=True, need_grads=False
        )
        ll, gamma_all, xi_all = batch_forward_backward_log(
            log_pi_all=log_pi_all,
            log_emit_all=log_emit_all,
            log_trans_all=log_trans_all,
            obs_offsets=flat.obs_offsets,
            trans_offsets=flat.trans_offsets,
            homogeneous_trans=is_homog_single,
            use_numba=s.use_numba,
        )
        pen_ll = ll - self.compute_penalty(params)
        return ll, pen_ll, gamma_all, xi_all

    def m_step(
        self,
        params: ModelParams,
        flat: FlatPanelData,
        gamma_all: np.ndarray,
        xi_all: np.ndarray,
    ) -> ModelParams:
        s = self.spec
        K = s.n_states
        new_p = params.copy()

        # 1. Initial state M-step
        if K > 1:
            gamma_init = gamma_all[flat.obs_offsets[:-1]]
            if not s.covariate_initial:
                pi_hat = np.maximum(np.mean(gamma_init, axis=0), s.min_prob)
                pi_hat /= np.sum(pi_hat)
                new_p.init_params = homogeneous_logits_from_pi(pi_hat, s.logit_bound)
            else:
                row_tot = np.sum(gamma_init, axis=1)
                reg_mask = np.ones(s.p_init, dtype=np.float64)
                if not s.penalize_intercept and s.p_init > 0:
                    reg_mask[0] = 0.0

                def _init_obj(vec: np.ndarray):
                    zeta = vec.reshape(K - 1, s.p_init)
                    eta = np.zeros((flat.M, K), dtype=np.float64)
                    eta[:, :-1] = np.clip(flat.W_init @ zeta.T, -30.0, 30.0)
                    log_p = eta - logsumexp(eta, axis=1, keepdims=True)
                    probs = np.exp(log_p)
                    nll = -float(np.sum(gamma_init * log_p))
                    pen = 0.5 * s.initial_l2_reg * float(np.sum((zeta ** 2) * reg_mask[None, :]))
                    diff = row_tot[:, None] * probs[:, :-1] - gamma_init[:, :-1]
                    g = diff.T @ flat.W_init + s.initial_l2_reg * (zeta * reg_mask[None, :])
                    return nll + pen, g.ravel()

                res = minimize(
                    _init_obj, new_p.init_params.ravel(), method="L-BFGS-B", jac=True,
                    options={"maxiter": 100},
                )
                if np.all(np.isfinite(res.x)):
                    new_p.init_params = res.x.reshape(K - 1, s.p_init).copy()

        # 2. Transition M-step
        if K > 1 and flat.N_tr > 0:
            if s.transition_type == "homogeneous":
                C = np.sum(xi_all, axis=0)
                row_s = np.sum(C, axis=1, keepdims=True)
                Q_curr = homogeneous_Q_from_intercepts(new_p.trans_intercepts, K)
                Q_new = Q_curr.copy()
                valid = row_s[:, 0] > 1e-12
                Q_new[valid] = C[valid] / row_s[valid]
                Q_new = np.maximum(Q_new, s.min_prob)
                Q_new /= np.sum(Q_new, axis=1, keepdims=True)
                new_p.trans_intercepts = homogeneous_intercepts_from_Q(Q_new, s.logit_bound)
            else:
                Z = flat.Z_trans
                for l in range(K):
                    xi_l = xi_all[:, l, :]
                    if float(np.sum(xi_l)) < 1e-12:
                        continue
                    row_tot = np.sum(xi_l, axis=1)
                    if s.parameterization == "diagonal_reference":
                        off = self._off_diag[l]
                        init_vec = np.concatenate([new_p.trans_intercepts[l], new_p.trans_slopes[l]])

                        def _tr_obj(vec: np.ndarray):
                            a = vec[: K - 1]
                            delta = vec[K - 1 :]
                            lin = Z @ delta if s.p_z > 0 else np.zeros(flat.N_tr)
                            eta = np.zeros((flat.N_tr, K), dtype=np.float64)
                            eta[:, off] = np.clip(a[None, :] + lin[:, None], -30.0, 30.0)
                            log_q = eta - logsumexp(eta, axis=1, keepdims=True)
                            q = np.exp(log_q)
                            nll = -float(np.sum(xi_l * log_q))
                            pen = 0.5 * s.transition_l2_reg * float(np.sum(delta ** 2))
                            r_off = row_tot[:, None] * q[:, off] - xi_l[:, off]
                            ga = np.sum(r_off, axis=0)
                            gd = (
                                Z.T @ np.sum(r_off, axis=1) + s.transition_l2_reg * delta
                                if s.p_z > 0
                                else np.empty(0, dtype=np.float64)
                            )
                            return nll + pen, np.concatenate([ga, gd])

                        res = minimize(_tr_obj, init_vec, method="L-BFGS-B", jac=True, options={"maxiter": 100})
                        if np.all(np.isfinite(res.x)):
                            new_p.trans_intercepts[l] = res.x[: K - 1].copy()
                            new_p.trans_slopes[l] = res.x[K - 1 :].copy()

                    elif s.parameterization == "source_shared":
                        init_vec = np.concatenate([new_p.trans_intercepts[l], new_p.trans_slopes[l]])

                        def _tr_obj(vec: np.ndarray):
                            a = vec[: K - 1]
                            delta = vec[K - 1 :]
                            lin = Z @ delta if s.p_z > 0 else np.zeros(flat.N_tr)
                            eta = np.zeros((flat.N_tr, K), dtype=np.float64)
                            eta[:, :-1] = np.clip(a[None, :] + lin[:, None], -30.0, 30.0)
                            log_q = eta - logsumexp(eta, axis=1, keepdims=True)
                            q = np.exp(log_q)
                            nll = -float(np.sum(xi_l * log_q))
                            pen = 0.5 * s.transition_l2_reg * float(np.sum(delta ** 2))
                            r = row_tot[:, None] * q[:, :-1] - xi_l[:, :-1]
                            ga = np.sum(r, axis=0)
                            gd = (
                                Z.T @ np.sum(r, axis=1) + s.transition_l2_reg * delta
                                if s.p_z > 0
                                else np.empty(0, dtype=np.float64)
                            )
                            return nll + pen, np.concatenate([ga, gd])

                        res = minimize(_tr_obj, init_vec, method="L-BFGS-B", jac=True, options={"maxiter": 100})
                        if np.all(np.isfinite(res.x)):
                            new_p.trans_intercepts[l] = res.x[: K - 1].copy()
                            new_p.trans_slopes[l] = res.x[K - 1 :].copy()

                    else:
                        Z_aug = (
                            np.column_stack([np.ones(flat.N_tr, dtype=np.float64), Z])
                            if s.p_z > 0
                            else np.ones((flat.N_tr, 1), dtype=np.float64)
                        )
                        th0 = np.column_stack([new_p.trans_intercepts[l][:, None], new_p.trans_slopes[l]])
                        rmask = np.ones(1 + s.p_z, dtype=np.float64)
                        rmask[0] = 0.0

                        def _tr_obj(vec: np.ndarray):
                            th = vec.reshape(K - 1, 1 + s.p_z)
                            eta = np.zeros((flat.N_tr, K), dtype=np.float64)
                            eta[:, :-1] = np.clip(Z_aug @ th.T, -30.0, 30.0)
                            log_q = eta - logsumexp(eta, axis=1, keepdims=True)
                            q = np.exp(log_q)
                            nll = -float(np.sum(xi_l * log_q))
                            pen = 0.5 * s.transition_l2_reg * float(np.sum((th ** 2) * rmask[None, :]))
                            r = row_tot[:, None] * q[:, :-1] - xi_l[:, :-1]
                            g = r.T @ Z_aug + s.transition_l2_reg * (th * rmask[None, :])
                            return nll + pen, g.ravel()

                        res = minimize(_tr_obj, th0.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 100})
                        if np.all(np.isfinite(res.x)):
                            th_hat = res.x.reshape(K - 1, 1 + s.p_z)
                            new_p.trans_intercepts[l] = th_hat[:, 0].copy()
                            new_p.trans_slopes[l] = th_hat[:, 1:].copy()

        # 3. Emission M-step
        for k in range(K):
            eff_w = gamma_all[:, k] * flat.weights
            b_k, d_k = s.family.fit_weighted(
                y=flat.y,
                X=flat.X,
                weights=eff_w,
                offset=flat.offset,
                trials=flat.trials,
                initial_beta=new_p.betas[k],
                dispersion=float(new_p.dispersions[k]),
                l2_reg=s.emission_l2_reg,
                penalize_intercept=s.penalize_intercept,
            )
            new_p.betas[k] = b_k
            new_p.dispersions[k] = d_k

        # 4. Informative exit M-step
        if (
            s.informative_dropout
            and new_p.omegas is not None
            and flat.U_drop is not None
            and flat.dropout is not None
        ):
            rmask = np.ones(s.p_drop, dtype=np.float64)
            if not s.penalize_intercept and s.p_drop > 0:
                rmask[0] = 0.0
            for k in range(K):
                wk = gamma_all[:, k]
                if float(np.sum(wk)) < 1e-12:
                    continue

                def _drop_obj(w_vec: np.ndarray):
                    eta = np.clip(flat.U_drop @ w_vec, -30.0, 30.0)
                    nll = -float(np.sum(wk * (flat.dropout * eta - np.logaddexp(0.0, eta))))
                    pen = 0.5 * s.dropout_l2_reg * float(np.sum((w_vec ** 2) * rmask))
                    p_hat = expit(eta)
                    g = flat.U_drop.T @ (wk * (p_hat - flat.dropout)) + s.dropout_l2_reg * (w_vec * rmask)
                    return nll + pen, g

                res = minimize(
                    _drop_obj, new_p.omegas[k].copy(), method="L-BFGS-B", jac=True,
                    options={"maxiter": 100},
                )
                if np.all(np.isfinite(res.x)):
                    new_p.omegas[k] = res.x.copy()

        return new_p


    def param_names(self, flat: FlatPanelData) -> List[str]:
        """Return human-readable names matching each index of packed vector v."""
        s = self.spec
        K = s.n_states
        names: List[str] = []

        # 1. Initial
        if K > 1:
            if not s.covariate_initial:
                for k in range(K - 1):
                    names.append(f"init[state_{k}]:logit")
            else:
                for k in range(K - 1):
                    for fn in flat.feature_names_init:
                        names.append(f"init[state_{k}]:{fn}")

        # 2. Transitions
        if K > 1:
            if s.transition_type == "homogeneous" or s.parameterization == "diagonal_reference":
                for l in range(K):
                    for k in self._off_diag[l]:
                        names.append(f"trans[{l}->{k}]:intercept")
            else:
                for l in range(K):
                    for k in range(K - 1):
                        names.append(f"trans[{l}->{k}]:intercept")

            if s.transition_type != "homogeneous":
                if s.parameterization in ("diagonal_reference", "source_shared"):
                    for l in range(K):
                        for fn in flat.feature_names_trans:
                            names.append(f"trans[state_{l}]:{fn}")
                else:
                    for l in range(K):
                        for k in range(K - 1):
                            for fn in flat.feature_names_trans:
                                names.append(f"trans[{l}->{k}]:{fn}")

        # 3. Emissions & dispersions
        for k in range(K):
            for fn in flat.feature_names_emit:
                names.append(f"emit[state_{k}]:{fn}")
        if s.family.has_dispersion:
            for k in range(K):
                names.append(f"disp[state_{k}]:log_phi")

        # 4. Informative dropout
        if self.sl_drop.stop > self.sl_drop.start:
            for k in range(K):
                for fn in flat.feature_names_dropout:
                    names.append(f"exit[state_{k}]:{fn}")

        assert len(names) == self.n_packed
        return names

    def penalty_gradient(self, params: ModelParams) -> np.ndarray:
        """Return exact gradient grad_v P_lambda(v) of the L2 ridge penalty."""
        s = self.spec
        K = s.n_states
        g_pen = np.zeros(self.n_packed, dtype=np.float64)

        if s.covariate_initial and K > 1 and s.initial_l2_reg > 0.0 and s.p_init > 0:
            gp = np.zeros_like(params.init_params)
            start_c = 0 if s.penalize_intercept else 1
            if start_c < s.p_init:
                gp[:, start_c:] = s.initial_l2_reg * params.init_params[:, start_c:]
            g_pen[self.sl_init] = gp.ravel()

        if (
            s.transition_type != "homogeneous"
            and K > 1
            and s.transition_l2_reg > 0.0
            and params.trans_slopes.size > 0
        ):
            g_pen[self.sl_ts] = (s.transition_l2_reg * params.trans_slopes).ravel()

        if s.emission_l2_reg > 0.0 and s.p_emit > 0:
            gp = np.zeros_like(params.betas)
            start_c = 0 if s.penalize_intercept else 1
            if start_c < s.p_emit:
                gp[:, start_c:] = s.emission_l2_reg * params.betas[:, start_c:]
            g_pen[self.sl_beta] = gp.ravel()

        if (
            self.sl_drop.stop > self.sl_drop.start
            and params.omegas is not None
            and s.dropout_l2_reg > 0.0
            and s.p_drop > 0
        ):
            gp = np.zeros_like(params.omegas)
            start_c = 0 if s.penalize_intercept else 1
            if start_c < s.p_drop:
                gp[:, start_c:] = s.dropout_l2_reg * params.omegas[:, start_c:]
            g_pen[self.sl_drop] = gp.ravel()

        return g_pen

    @staticmethod
    def _sum_by_entity(entity_ids: np.ndarray, values_2d: np.ndarray, M: int) -> np.ndarray:
        """Fast C-speed aggregation of (N, C) contributions into (M, C) entity sums."""
        C = values_2d.shape[1]
        out = np.zeros((M, C), dtype=np.float64)
        if values_2d.shape[0] == 0:
            return out
        for c in range(C):
            out[:, c] = np.bincount(entity_ids, weights=values_2d[:, c], minlength=M)
        return out

    def entity_scores(
        self,
        v: np.ndarray,
        flat: FlatPanelData,
        include_penalty: bool = False,
    ) -> np.ndarray:
        """
        Compute exact entity-level marginal log-likelihood score matrix
        S of shape (M, D) where S[i, :] = grad_v log L_i(v) via Fisher's
        identity on a single batched Forward-Backward pass.

        If include_penalty=True, subtracts (1/M) * grad_v P_lambda(v)
        from every row so sum_i S[i, :] == grad_v ell_pen(v).
        """
        s = self.spec
        K = s.n_states
        M = flat.M
        params = self.unpack(v)

        log_pi_all = self.compute_log_pi_all(params, flat)
        log_trans_all, is_homog_single = self.compute_log_trans_all(params, flat)
        log_emit_all, d_eta, d_logphi, p_drop_hat = self.compute_log_emit_all(
            params, flat, include_dropout=True, need_grads=True
        )

        _, gamma_all, xi_all = batch_forward_backward_log(
            log_pi_all=log_pi_all,
            log_emit_all=log_emit_all,
            log_trans_all=log_trans_all,
            obs_offsets=flat.obs_offsets,
            trans_offsets=flat.trans_offsets,
            homogeneous_trans=is_homog_single,
            use_numba=s.use_numba,
        )

        obs_lengths = np.diff(flat.obs_offsets)
        tr_lengths = np.diff(flat.trans_offsets)
        obs_ent = np.repeat(np.arange(M, dtype=np.int64), obs_lengths)
        tr_ent = np.repeat(np.arange(M, dtype=np.int64), tr_lengths)

        S = np.zeros((M, self.n_packed), dtype=np.float64)

        # Block 1: Initial state scores
        if K > 1:
            gamma_init = gamma_all[flat.obs_offsets[:-1]]
            pi_all = np.exp(log_pi_all)
            diff_init = gamma_init[:, :-1] - pi_all[:, :-1]  # (M, K-1)
            if not s.covariate_initial:
                S[:, self.sl_init] = diff_init
            else:
                # (M, K-1, p_init) -> (M, (K-1)*p_init)
                S[:, self.sl_init] = (diff_init[:, :, None] * flat.W_init[:, None, :]).reshape(M, -1)

        # Block 2: Transition scores
        if K > 1 and flat.N_tr > 0:
            if s.transition_type == "homogeneous":
                if is_homog_single:
                    Q = np.exp(log_trans_all[0])
                    xi_row = np.sum(xi_all, axis=2)  # (N_tr, K)
                    ti_contrib = np.empty((flat.N_tr, K * (K - 1)), dtype=np.float64)
                    col = 0
                    for l in range(K):
                        off = self._off_diag[l]
                        block = xi_all[:, l, off] - xi_row[:, l : l + 1] * Q[None, l, off]
                        ti_contrib[:, col : col + (K - 1)] = block
                        col += K - 1
                    S[:, self.sl_ti] = self._sum_by_entity(tr_ent, ti_contrib, M)
                else:
                    # Exact per-transition Fréchet derivative for discrete_gap_power
                    Q = homogeneous_Q_from_intercepts(params.trans_intercepts, K)
                    steps = np.maximum(1, np.rint(flat.delta_t).astype(np.int64))
                    ti_contrib = np.zeros((flat.N_tr, K * (K - 1)), dtype=np.float64)
                    for m in np.unique(steps):
                        m_int = int(m)
                        mask = steps == m
                        idx_m = np.where(mask)[0]
                        powers = [np.eye(K, dtype=np.float64)]
                        for _ in range(m_int):
                            powers.append(powers[-1] @ Q)
                        Q_m = np.clip(powers[m_int], 1e-15, 1.0)
                        D_all = xi_all[idx_m] / Q_m[None, :, :]  # (Nm, K, K)
                        G_Q_all = np.zeros_like(D_all)
                        for r in range(m_int):
                            G_Q_all += np.einsum("ij,njk,lk->nil", powers[r].T, D_all, powers[m_int - 1 - r])
                        row_dot = np.sum(Q[None, :, :] * G_Q_all, axis=2)  # (Nm, K)
                        col = 0
                        for l in range(K):
                            off = self._off_diag[l]
                            ti_contrib[idx_m, col : col + (K - 1)] = Q[None, l, off] * (
                                G_Q_all[:, l, off] - row_dot[:, l : l + 1]
                            )
                            col += K - 1
                    S[:, self.sl_ti] = self._sum_by_entity(tr_ent, ti_contrib, M)
            else:
                Q_all = np.exp(log_trans_all)
                xi_row = np.sum(xi_all, axis=2, keepdims=True)
                R_all = xi_all - xi_row * Q_all  # (N_tr, K, K)

                if s.parameterization == "diagonal_reference":
                    ti_contrib = np.empty((flat.N_tr, K * (K - 1)), dtype=np.float64)
                    r_sum_mat = np.empty((flat.N_tr, K), dtype=np.float64)
                    col = 0
                    for l in range(K):
                        off = self._off_diag[l]
                        R_off = R_all[:, l, off]
                        ti_contrib[:, col : col + (K - 1)] = R_off
                        r_sum_mat[:, l] = np.sum(R_off, axis=1)
                        col += K - 1
                    S[:, self.sl_ti] = self._sum_by_entity(tr_ent, ti_contrib, M)
                    if s.p_z > 0:
                        ts_contrib = (r_sum_mat[:, :, None] * flat.Z_trans[:, None, :]).reshape(flat.N_tr, -1)
                        S[:, self.sl_ts] = self._sum_by_entity(tr_ent, ts_contrib, M)

                elif s.parameterization == "source_shared":
                    R_nonref = R_all[:, :, :-1]
                    S[:, self.sl_ti] = self._sum_by_entity(tr_ent, R_nonref.reshape(flat.N_tr, -1), M)
                    if s.p_z > 0:
                        r_sum = np.sum(R_nonref, axis=2)
                        ts_contrib = (r_sum[:, :, None] * flat.Z_trans[:, None, :]).reshape(flat.N_tr, -1)
                        S[:, self.sl_ts] = self._sum_by_entity(tr_ent, ts_contrib, M)

                else:  # source_target
                    R_nonref = R_all[:, :, :-1]
                    S[:, self.sl_ti] = self._sum_by_entity(tr_ent, R_nonref.reshape(flat.N_tr, -1), M)
                    if s.p_z > 0:
                        ts_contrib = (R_nonref[:, :, :, None] * flat.Z_trans[:, None, None, :]).reshape(
                            flat.N_tr, -1
                        )
                        S[:, self.sl_ts] = self._sum_by_entity(tr_ent, ts_contrib, M)

        # Block 3: Emission betas & log-dispersions
        assert d_eta is not None
        eff_w = gamma_all * flat.weights[:, None]  # (N, K)
        beta_contrib = ((eff_w * d_eta)[:, :, None] * flat.X[:, None, :]).reshape(flat.N, -1)
        S[:, self.sl_beta] = self._sum_by_entity(obs_ent, beta_contrib, M)

        if s.family.has_dispersion and d_logphi is not None:
            S[:, self.sl_disp] = self._sum_by_entity(obs_ent, eff_w * d_logphi, M)

        # Block 4: Informative exit omegas
        if (
            self.sl_drop.stop > self.sl_drop.start
            and p_drop_hat is not None
            and flat.U_drop is not None
            and flat.dropout is not None
        ):
            diff_d = gamma_all * (flat.dropout[:, None] - p_drop_hat)
            drop_contrib = (diff_d[:, :, None] * flat.U_drop[:, None, :]).reshape(flat.N, -1)
            S[:, self.sl_drop] = self._sum_by_entity(obs_ent, drop_contrib, M)

        if include_penalty and M > 0:
            S -= (self.penalty_gradient(params) / float(M))[None, :]

        return S

    def observed_hessian_neg(
        self,
        v: np.ndarray,
        flat: FlatPanelData,
        eps: float = 1e-5,
    ) -> np.ndarray:
        """
        Compute symmetric negative observed Hessian H = -nabla^2 ell_pen(v)
        via central finite differences of the exact analytical gradient
        (automatically switching to one-sided differences near box bounds).
        """
        D = self.n_packed
        H = np.zeros((D, D), dtype=np.float64)
        bnds = self.bounds()
        _, g0 = self.evaluate_penalized_loglik_and_grad(v, flat)

        for j in range(D):
            lo, hi = bnds[j]
            step = eps * max(1.0, abs(float(v[j])))
            can_plus = (hi is None) or (v[j] + step <= hi)
            can_minus = (lo is None) or (v[j] - step >= lo)

            if can_plus and can_minus:
                vp = v.copy()
                vm = v.copy()
                vp[j] += step
                vm[j] -= step
                _, gp = self.evaluate_penalized_loglik_and_grad(vp, flat)
                _, gm = self.evaluate_penalized_loglik_and_grad(vm, flat)
                H[:, j] = -(gp - gm) / (2.0 * step)
            elif can_plus:
                vp = v.copy()
                vp[j] += step
                _, gp = self.evaluate_penalized_loglik_and_grad(vp, flat)
                H[:, j] = -(gp - g0) / step
            elif can_minus:
                vm = v.copy()
                vm[j] -= step
                _, gm = self.evaluate_penalized_loglik_and_grad(vm, flat)
                H[:, j] = -(g0 - gm) / step

        return 0.5 * (H + H.T)
