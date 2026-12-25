"""
High-performance log-space HMM inference kernels and Dunn-Smyth Tweedie
series evaluation with Numba (@njit parallel=True) JIT compilation and
exact NumPy/SciPy fallback when Numba is unavailable.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.special import gammaln, logsumexp

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(*args):
        return range(*args)


def backend_info() -> Dict[str, object]:
    """Return information about active numerical acceleration backend."""
    info: Dict[str, object] = {"numba_enabled": HAS_NUMBA}
    if HAS_NUMBA:
        import numba
        info["numba_version"] = numba.__version__
    return info


@njit(cache=True)
def _lse_1d(arr: np.ndarray, n: int) -> float:
    m = -1e308
    for i in range(n):
        v = arr[i]
        if v > m:
            m = v
    if m < -1e300:
        return -np.inf
    s = 0.0
    for i in range(n):
        s += math.exp(arr[i] - m)
    return m + math.log(s)


@njit(parallel=True, cache=True)
def _fb_numba(
    log_pi_all: np.ndarray,
    log_emit_all: np.ndarray,
    log_trans_all: np.ndarray,
    obs_offsets: np.ndarray,
    trans_offsets: np.ndarray,
    homogeneous_trans: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    M = obs_offsets.shape[0] - 1
    N = log_emit_all.shape[0]
    K = log_emit_all.shape[1]
    N_tr = trans_offsets[M]

    ll_entity = np.empty(M, dtype=np.float64)
    gamma_all = np.empty((N, K), dtype=np.float64)
    xi_all = np.empty((N_tr, K, K), dtype=np.float64)

    for i in prange(M):
        start = obs_offsets[i]
        end = obs_offsets[i + 1]
        T_i = end - start
        t_start = trans_offsets[i]

        log_alpha = np.empty((T_i, K), dtype=np.float64)
        tmp = np.empty(K, dtype=np.float64)

        for k in range(K):
            log_alpha[0, k] = log_pi_all[i, k] + log_emit_all[start, k]

        for t in range(1, T_i):
            tr_idx = 0 if homogeneous_trans else (t_start + t - 1)
            obs_idx = start + t
            for k in range(K):
                for l in range(K):
                    tmp[l] = log_alpha[t - 1, l] + log_trans_all[tr_idx, l, k]
                log_alpha[t, k] = log_emit_all[obs_idx, k] + _lse_1d(tmp, K)

        for k in range(K):
            tmp[k] = log_alpha[T_i - 1, k]
        ll_i = _lse_1d(tmp, K)
        ll_entity[i] = ll_i

        if T_i == 1:
            row_s = 0.0
            for k in range(K):
                v = math.exp(log_alpha[0, k] - ll_i)
                gamma_all[start, k] = v
                row_s += v
            if row_s > 0.0:
                for k in range(K):
                    gamma_all[start, k] /= row_s
            continue

        log_beta = np.zeros((T_i, K), dtype=np.float64)
        for t in range(T_i - 2, -1, -1):
            tr_idx = 0 if homogeneous_trans else (t_start + t)
            next_obs = start + t + 1
            for l in range(K):
                for k in range(K):
                    tmp[k] = (
                        log_trans_all[tr_idx, l, k]
                        + log_emit_all[next_obs, k]
                        + log_beta[t + 1, k]
                    )
                log_beta[t, l] = _lse_1d(tmp, K)

        for t in range(T_i):
            obs_idx = start + t
            for k in range(K):
                tmp[k] = log_alpha[t, k] + log_beta[t, k] - ll_i
            norm_g = _lse_1d(tmp, K)
            for k in range(K):
                gamma_all[obs_idx, k] = math.exp(tmp[k] - norm_g)

        for t in range(T_i - 1):
            tr_idx = 0 if homogeneous_trans else (t_start + t)
            xi_idx = t_start + t
            next_obs = start + t + 1
            max_val = -1e308
            for l in range(K):
                la = log_alpha[t, l]
                for k in range(K):
                    v = (
                        la
                        + log_trans_all[tr_idx, l, k]
                        + log_emit_all[next_obs, k]
                        + log_beta[t + 1, k]
                        - ll_i
                    )
                    xi_all[xi_idx, l, k] = v
                    if v > max_val:
                        max_val = v
            sum_exp = 0.0
            for l in range(K):
                for k in range(K):
                    e = math.exp(xi_all[xi_idx, l, k] - max_val)
                    xi_all[xi_idx, l, k] = e
                    sum_exp += e
            if sum_exp > 0.0:
                inv_s = 1.0 / sum_exp
                for l in range(K):
                    for k in range(K):
                        xi_all[xi_idx, l, k] *= inv_s

    return ll_entity, gamma_all, xi_all


@njit(parallel=True, cache=True)
def _viterbi_numba(
    log_pi_all: np.ndarray,
    log_emit_all: np.ndarray,
    log_trans_all: np.ndarray,
    obs_offsets: np.ndarray,
    trans_offsets: np.ndarray,
    homogeneous_trans: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    M = obs_offsets.shape[0] - 1
    N = log_emit_all.shape[0]
    K = log_emit_all.shape[1]

    states_all = np.empty(N, dtype=np.int64)
    best_ll = np.empty(M, dtype=np.float64)

    for i in prange(M):
        start = obs_offsets[i]
        end = obs_offsets[i + 1]
        T_i = end - start
        t_start = trans_offsets[i]

        delta = np.empty((T_i, K), dtype=np.float64)
        psi = np.zeros((T_i, K), dtype=np.int64)

        for k in range(K):
            delta[0, k] = log_pi_all[i, k] + log_emit_all[start, k]

        for t in range(1, T_i):
            tr_idx = 0 if homogeneous_trans else (t_start + t - 1)
            obs_idx = start + t
            for k in range(K):
                best_l = 0
                best_v = delta[t - 1, 0] + log_trans_all[tr_idx, 0, k]
                for l in range(1, K):
                    v = delta[t - 1, l] + log_trans_all[tr_idx, l, k]
                    if v > best_v:
                        best_v = v
                        best_l = l
                psi[t, k] = best_l
                delta[t, k] = log_emit_all[obs_idx, k] + best_v

        best_last = 0
        best_score = delta[T_i - 1, 0]
        for k in range(1, K):
            if delta[T_i - 1, k] > best_score:
                best_score = delta[T_i - 1, k]
                best_last = k

        states_all[end - 1] = best_last
        best_ll[i] = best_score
        for t in range(T_i - 2, -1, -1):
            states_all[start + t] = psi[t + 1, states_all[start + t + 1]]

    return states_all, best_ll


@njit(parallel=True, cache=True)
def _filter_predict_numba(
    log_pi_all: np.ndarray,
    log_emit_all: np.ndarray,
    log_trans_all: np.ndarray,
    obs_offsets: np.ndarray,
    trans_offsets: np.ndarray,
    homogeneous_trans: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    M = obs_offsets.shape[0] - 1
    N = log_emit_all.shape[0]
    K = log_emit_all.shape[1]

    filtered_all = np.empty((N, K), dtype=np.float64)
    predicted_all = np.empty((N, K), dtype=np.float64)

    for i in prange(M):
        start = obs_offsets[i]
        end = obs_offsets[i + 1]
        T_i = end - start
        t_start = trans_offsets[i]

        log_pred = np.empty(K, dtype=np.float64)
        log_filt = np.empty(K, dtype=np.float64)
        tmp = np.empty(K, dtype=np.float64)

        for k in range(K):
            tmp[k] = log_pi_all[i, k]
        norm0 = _lse_1d(tmp, K)
        for k in range(K):
            log_pred[k] = tmp[k] - norm0
            predicted_all[start, k] = math.exp(log_pred[k])
            tmp[k] = log_pred[k] + log_emit_all[start, k]

        norm_f = _lse_1d(tmp, K)
        for k in range(K):
            log_filt[k] = tmp[k] - norm_f
            filtered_all[start, k] = math.exp(log_filt[k])

        for t in range(1, T_i):
            tr_idx = 0 if homogeneous_trans else (t_start + t - 1)
            obs_idx = start + t
            for k in range(K):
                for l in range(K):
                    tmp[l] = log_filt[l] + log_trans_all[tr_idx, l, k]
                log_pred[k] = _lse_1d(tmp, K)
            norm_p = _lse_1d(log_pred, K)
            for k in range(K):
                log_pred[k] -= norm_p
                predicted_all[obs_idx, k] = math.exp(log_pred[k])
                tmp[k] = log_pred[k] + log_emit_all[obs_idx, k]

            norm_f = _lse_1d(tmp, K)
            for k in range(K):
                log_filt[k] = tmp[k] - norm_f
                filtered_all[obs_idx, k] = math.exp(log_filt[k])

    return filtered_all, predicted_all


@njit(parallel=True, cache=True)
def _tweedie_dunn_smyth_numba(
    y_pos: np.ndarray,
    phi: float,
    power: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n = y_pos.shape[0]
    gamma_shape = (2.0 - power) / (power - 1.0)
    inv_pm1 = 1.0 / (power - 1.0)
    c_const = (
        -inv_pm1 * math.log(phi)
        - math.log(2.0 - power)
        - gamma_shape * math.log(power - 1.0)
    )
    two_minus_p = 2.0 - power

    log_a_out = np.empty(n, dtype=np.float64)
    dlog_a_dlogphi_out = np.empty(n, dtype=np.float64)

    for idx in prange(n):
        yv = y_pos[idx]
        log_y = math.log(yv)
        lz = gamma_shape * log_y + c_const

        jm_f = (yv ** two_minus_p) / (phi * two_minus_p)
        jm = int(math.floor(jm_f + 0.5))
        if jm < 1:
            jm = 1

        lw_max = jm * lz - math.lgamma(jm + 1.0) - math.lgamma(jm * gamma_shape)

        step = int(math.sqrt(float(jm))) + 2
        if step < 5:
            step = 5
        j_low = jm - step
        if j_low < 1:
            j_low = 1
        while j_low > 1:
            lw_l = j_low * lz - math.lgamma(j_low + 1.0) - math.lgamma(j_low * gamma_shape)
            if lw_l <= lw_max - 37.0:
                break
            step *= 2
            j_low = j_low - step
            if j_low < 1:
                j_low = 1

        step = int(math.sqrt(float(jm))) + 2
        if step < 5:
            step = 5
        j_high = jm + step
        while True:
            lw_h = j_high * lz - math.lgamma(j_high + 1.0) - math.lgamma(j_high * gamma_shape)
            if lw_h <= lw_max - 37.0:
                break
            step *= 2
            j_high = j_high + step
            if j_high - jm > 50000:
                break

        m_val = lw_max
        for j in range(j_low, j_high + 1):
            lw = j * lz - math.lgamma(j + 1.0) - math.lgamma(j * gamma_shape)
            if lw > m_val:
                m_val = lw

        sum_w = 0.0
        sum_jw = 0.0
        for j in range(j_low, j_high + 1):
            lw = j * lz - math.lgamma(j + 1.0) - math.lgamma(j * gamma_shape)
            w = math.exp(lw - m_val)
            sum_w += w
            sum_jw += j * w

        log_a_out[idx] = m_val + math.log(sum_w) - log_y
        dlog_a_dlogphi_out[idx] = -(sum_jw / sum_w) * inv_pm1

    return log_a_out, dlog_a_dlogphi_out


def _fb_numpy(
    log_pi_all: np.ndarray,
    log_emit_all: np.ndarray,
    log_trans_all: np.ndarray,
    obs_offsets: np.ndarray,
    trans_offsets: np.ndarray,
    homogeneous_trans: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    M = obs_offsets.shape[0] - 1
    N, K = log_emit_all.shape
    N_tr = int(trans_offsets[M])

    ll_entity = np.empty(M, dtype=np.float64)
    gamma_all = np.empty((N, K), dtype=np.float64)
    xi_all = np.empty((N_tr, K, K), dtype=np.float64)

    if homogeneous_trans:
        log_Q = log_trans_all[0]

    for i in range(M):
        start = int(obs_offsets[i])
        end = int(obs_offsets[i + 1])
        T_i = end - start
        t_start = int(trans_offsets[i])

        le = log_emit_all[start:end]
        log_alpha = np.empty((T_i, K), dtype=np.float64)
        log_alpha[0] = log_pi_all[i] + le[0]

        if T_i == 1:
            ll_i = float(logsumexp(log_alpha[0]))
            ll_entity[i] = ll_i
            g = np.exp(log_alpha[0] - ll_i)
            gamma_all[start] = g / np.sum(g)
            continue

        if homogeneous_trans:
            for t in range(1, T_i):
                log_alpha[t] = le[t] + logsumexp(log_alpha[t - 1][:, None] + log_Q, axis=0)
        else:
            lt = log_trans_all[t_start : t_start + T_i - 1]
            for t in range(1, T_i):
                log_alpha[t] = le[t] + logsumexp(log_alpha[t - 1][:, None] + lt[t - 1], axis=0)

        ll_i = float(logsumexp(log_alpha[-1]))
        ll_entity[i] = ll_i

        log_beta = np.zeros((T_i, K), dtype=np.float64)
        if homogeneous_trans:
            for t in range(T_i - 2, -1, -1):
                log_beta[t] = logsumexp(log_Q + (le[t + 1] + log_beta[t + 1])[None, :], axis=1)
        else:
            for t in range(T_i - 2, -1, -1):
                log_beta[t] = logsumexp(lt[t] + (le[t + 1] + log_beta[t + 1])[None, :], axis=1)

        lg = log_alpha + log_beta - ll_i
        lg -= logsumexp(lg, axis=1, keepdims=True)
        gamma_all[start:end] = np.exp(lg)

        if homogeneous_trans:
            log_xi = (
                log_alpha[:-1, :, None]
                + log_Q[None, :, :]
                + (le[1:] + log_beta[1:])[:, None, :]
                - ll_i
            )
        else:
            log_xi = (
                log_alpha[:-1, :, None]
                + lt
                + (le[1:] + log_beta[1:])[:, None, :]
                - ll_i
            )
        log_xi -= logsumexp(log_xi, axis=(1, 2), keepdims=True)
        xi_all[t_start : t_start + T_i - 1] = np.exp(log_xi)

    return ll_entity, gamma_all, xi_all


def _viterbi_numpy(
    log_pi_all: np.ndarray,
    log_emit_all: np.ndarray,
    log_trans_all: np.ndarray,
    obs_offsets: np.ndarray,
    trans_offsets: np.ndarray,
    homogeneous_trans: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    M = obs_offsets.shape[0] - 1
    N, K = log_emit_all.shape
    states_all = np.empty(N, dtype=np.int64)
    best_ll = np.empty(M, dtype=np.float64)
    arange_K = np.arange(K)
    if homogeneous_trans:
        log_Q = log_trans_all[0]

    for i in range(M):
        start = int(obs_offsets[i])
        end = int(obs_offsets[i + 1])
        T_i = end - start
        t_start = int(trans_offsets[i])

        le = log_emit_all[start:end]
        delta = np.empty((T_i, K), dtype=np.float64)
        psi = np.zeros((T_i, K), dtype=np.int64)
        delta[0] = log_pi_all[i] + le[0]

        for t in range(1, T_i):
            A = log_Q if homogeneous_trans else log_trans_all[t_start + t - 1]
            scores = delta[t - 1][:, None] + A
            psi[t] = np.argmax(scores, axis=0)
            delta[t] = le[t] + scores[psi[t], arange_K]

        st = np.empty(T_i, dtype=np.int64)
        st[-1] = int(np.argmax(delta[-1]))
        best_ll[i] = float(delta[-1, st[-1]])
        for t in range(T_i - 2, -1, -1):
            st[t] = psi[t + 1, st[t + 1]]
        states_all[start:end] = st

    return states_all, best_ll


def _filter_predict_numpy(
    log_pi_all: np.ndarray,
    log_emit_all: np.ndarray,
    log_trans_all: np.ndarray,
    obs_offsets: np.ndarray,
    trans_offsets: np.ndarray,
    homogeneous_trans: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    M = obs_offsets.shape[0] - 1
    N, K = log_emit_all.shape
    filtered_all = np.empty((N, K), dtype=np.float64)
    predicted_all = np.empty((N, K), dtype=np.float64)
    if homogeneous_trans:
        log_Q = log_trans_all[0]

    for i in range(M):
        start = int(obs_offsets[i])
        end = int(obs_offsets[i + 1])
        T_i = end - start
        t_start = int(trans_offsets[i])
        le = log_emit_all[start:end]

        log_pred = log_pi_all[i] - float(logsumexp(log_pi_all[i]))
        predicted_all[start] = np.exp(log_pred)

        log_filt = log_pred + le[0]
        log_filt -= float(logsumexp(log_filt))
        filtered_all[start] = np.exp(log_filt)

        for t in range(1, T_i):
            A = log_Q if homogeneous_trans else log_trans_all[t_start + t - 1]
            log_pred = logsumexp(log_filt[:, None] + A, axis=0)
            log_pred -= float(logsumexp(log_pred))
            predicted_all[start + t] = np.exp(log_pred)

            log_filt = log_pred + le[t]
            log_filt -= float(logsumexp(log_filt))
            filtered_all[start + t] = np.exp(log_filt)

    return filtered_all, predicted_all


def _tweedie_dunn_smyth_numpy(
    y_pos: np.ndarray,
    phi: float,
    power: float,
) -> Tuple[np.ndarray, np.ndarray]:
    gamma_shape = (2.0 - power) / (power - 1.0)
    inv_pm1 = 1.0 / (power - 1.0)
    c_const = (
        -inv_pm1 * np.log(phi)
        - np.log(2.0 - power)
        - gamma_shape * np.log(power - 1.0)
    )
    log_y = np.log(y_pos)
    log_z = gamma_shape * log_y + c_const
    j_max_arr = np.maximum(
        1, np.rint((y_pos ** (2.0 - power)) / (phi * (2.0 - power))).astype(np.int64)
    )

    log_a_out = np.empty_like(y_pos, dtype=np.float64)
    dlog_a_out = np.empty_like(y_pos, dtype=np.float64)

    for idx in range(y_pos.shape[0]):
        jm = int(j_max_arr[idx])
        lz = float(log_z[idx])

        def _lw(j_val):
            return j_val * lz - gammaln(j_val + 1.0) - gammaln(j_val * gamma_shape)

        lw_max = float(_lw(float(jm)))

        step = max(5, int(np.sqrt(jm)) + 2)
        j_low = max(1, jm - step)
        while j_low > 1 and float(_lw(float(j_low))) > lw_max - 37.0:
            step *= 2
            j_low = max(1, j_low - step)

        step = max(5, int(np.sqrt(jm)) + 2)
        j_high = jm + step
        while float(_lw(float(j_high))) > lw_max - 37.0:
            step *= 2
            j_high = j_high + step
            if j_high - jm > 50000:
                break

        js = np.arange(j_low, j_high + 1, dtype=np.float64)
        lws = _lw(js)
        m_val = float(np.max(lws))
        ws = np.exp(lws - m_val)
        sum_w = float(np.sum(ws))
        log_a_out[idx] = m_val + np.log(sum_w) - log_y[idx]
        dlog_a_out[idx] = -(float(np.sum(js * ws)) / sum_w) * inv_pm1

    return log_a_out, dlog_a_out


def batch_forward_backward_log(
    log_pi_all: np.ndarray,
    log_emit_all: np.ndarray,
    log_trans_all: np.ndarray,
    obs_offsets: np.ndarray,
    trans_offsets: np.ndarray,
    homogeneous_trans: bool = False,
    use_numba: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    fn = _fb_numba if (HAS_NUMBA and use_numba) else _fb_numpy
    ll_entity, gamma_all, xi_all = fn(
        np.ascontiguousarray(log_pi_all, dtype=np.float64),
        np.ascontiguousarray(log_emit_all, dtype=np.float64),
        np.ascontiguousarray(log_trans_all, dtype=np.float64),
        np.ascontiguousarray(obs_offsets, dtype=np.int64),
        np.ascontiguousarray(trans_offsets, dtype=np.int64),
        bool(homogeneous_trans),
    )
    total_ll = float(np.sum(ll_entity))
    if not np.isfinite(total_ll):
        raise FloatingPointError("Non-finite marginal log-likelihood in Forward-Backward.")
    return total_ll, gamma_all, xi_all


def batch_viterbi_log(
    log_pi_all: np.ndarray,
    log_emit_all: np.ndarray,
    log_trans_all: np.ndarray,
    obs_offsets: np.ndarray,
    trans_offsets: np.ndarray,
    homogeneous_trans: bool = False,
    use_numba: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    fn = _viterbi_numba if (HAS_NUMBA and use_numba) else _viterbi_numpy
    return fn(
        np.ascontiguousarray(log_pi_all, dtype=np.float64),
        np.ascontiguousarray(log_emit_all, dtype=np.float64),
        np.ascontiguousarray(log_trans_all, dtype=np.float64),
        np.ascontiguousarray(obs_offsets, dtype=np.int64),
        np.ascontiguousarray(trans_offsets, dtype=np.int64),
        bool(homogeneous_trans),
    )


def batch_filter_predict_log(
    log_pi_all: np.ndarray,
    log_emit_all: np.ndarray,
    log_trans_all: np.ndarray,
    obs_offsets: np.ndarray,
    trans_offsets: np.ndarray,
    homogeneous_trans: bool = False,
    use_numba: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    fn = _filter_predict_numba if (HAS_NUMBA and use_numba) else _filter_predict_numpy
    return fn(
        np.ascontiguousarray(log_pi_all, dtype=np.float64),
        np.ascontiguousarray(log_emit_all, dtype=np.float64),
        np.ascontiguousarray(log_trans_all, dtype=np.float64),
        np.ascontiguousarray(obs_offsets, dtype=np.int64),
        np.ascontiguousarray(trans_offsets, dtype=np.int64),
        bool(homogeneous_trans),
    )


def tweedie_dunn_smyth_log_and_dlogphi(
    y_pos: np.ndarray,
    phi: float,
    power: float,
    use_numba: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    fn = _tweedie_dunn_smyth_numba if (HAS_NUMBA and use_numba) else _tweedie_dunn_smyth_numpy
    return fn(
        np.ascontiguousarray(y_pos, dtype=np.float64),
        float(phi),
        float(power),
    )
