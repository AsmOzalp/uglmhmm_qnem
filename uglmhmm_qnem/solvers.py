"""
Monotone optimization solvers for U-GLM-HMM built on ParameterEngine:
  - solve_uem     : Compiled / vectorized penalized log-space U-EM
  - solve_squarem : Monotone SQUAREM (Varadhan & Roland, 2008)
  - solve_qnem    : Safeguarded Quasi-Newton EM with 1/N-scaled L-BFGS-B,
                    exact analytical Fisher-score gradients, and monotone
                    U-EM fallback.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List

import numpy as np
from scipy.optimize import minimize

from .data import FlatPanelData
from .parameterization import ModelParams, ParameterEngine


@dataclass
class SolverResult:
    """Complete trace and diagnostics from a single optimization restart."""

    params: ModelParams
    loglik: float
    penalized_loglik: float
    converged: bool
    n_iter: int
    n_em_steps: int
    n_lbfgs_evals: int
    n_fallbacks: int
    grad_inf_norm: float
    scaled_grad_inf_norm: float
    elapsed_sec: float
    loglik_history: List[float] = field(default_factory=list)
    pen_loglik_history: List[float] = field(default_factory=list)
    solver_name: str = "qnem"


def _projected_grad_inf_norm(
    v: np.ndarray, grad_ascent: np.ndarray, bounds: list
) -> float:
    proj = grad_ascent.copy()
    for j, (lo, hi) in enumerate(bounds):
        if lo is not None and v[j] <= lo + 1e-12 and proj[j] < 0.0:
            proj[j] = 0.0
        if hi is not None and v[j] >= hi - 1e-12 and proj[j] > 0.0:
            proj[j] = 0.0
    return float(np.max(np.abs(proj))) if proj.size > 0 else 0.0


def solve_uem(
    engine: ParameterEngine,
    init_params: ModelParams,
    flat: FlatPanelData,
    max_iter: int = 300,
    tol: float = 1e-6,
    verbose: bool = False,
    restart_idx: int = 0,
) -> SolverResult:
    t0 = time.perf_counter()
    params = init_params.copy()
    scale = max(float(flat.N), 1.0)
    ll_hist: List[float] = []
    pen_hist: List[float] = []
    converged = False
    prev_pen_ll = -np.inf
    n_em = 0

    for it in range(1, max_iter + 1):
        ll, pen_ll, gamma_all, xi_all = engine.e_step(params, flat)
        ll_hist.append(ll)
        pen_hist.append(pen_ll)

        if verbose and (it == 1 or it % 20 == 0):
            print(
                f"[U-EM | r={restart_idx + 1} | iter={it:3d}] "
                f"pen_ll={pen_ll:.6f} (ll={ll:.6f})"
            )

        if it > 1 and abs(pen_ll - prev_pen_ll) <= tol * (1.0 + abs(prev_pen_ll)):
            converged = True
            break
        prev_pen_ll = pen_ll

        params = engine.m_step(params, flat, gamma_all, xi_all)
        n_em += 1

    v_final = engine.pack(params)
    final_pen_ll, final_grad = engine.evaluate_penalized_loglik_and_grad(v_final, flat)
    final_ll = final_pen_ll + engine.compute_penalty(params)
    if not pen_hist or abs(final_pen_ll - pen_hist[-1]) > 1e-12:
        ll_hist.append(final_ll)
        pen_hist.append(final_pen_ll)

    gnorm = _projected_grad_inf_norm(v_final, final_grad, engine.bounds())
    return SolverResult(
        params=params,
        loglik=final_ll,
        penalized_loglik=final_pen_ll,
        converged=converged,
        n_iter=len(pen_hist),
        n_em_steps=n_em,
        n_lbfgs_evals=1,
        n_fallbacks=0,
        grad_inf_norm=gnorm,
        scaled_grad_inf_norm=gnorm / scale,
        elapsed_sec=time.perf_counter() - t0,
        loglik_history=ll_hist,
        pen_loglik_history=pen_hist,
        solver_name="uem",
    )


def solve_squarem(
    engine: ParameterEngine,
    init_params: ModelParams,
    flat: FlatPanelData,
    max_iter: int = 300,
    tol: float = 1e-6,
    step_min: float = -10.0,
    verbose: bool = False,
    restart_idx: int = 0,
) -> SolverResult:
    t0 = time.perf_counter()
    params = init_params.copy()
    scale = max(float(flat.N), 1.0)
    ll_hist: List[float] = []
    pen_hist: List[float] = []
    converged = False
    n_em = 0
    n_fallbacks = 0

    ll0, pen_ll0, g0, x0 = engine.e_step(params, flat)
    ll_hist.append(ll0)
    pen_hist.append(pen_ll0)

    for it in range(1, max_iter + 1):
        v0 = engine.pack(params)

        p1 = engine.m_step(params, flat, g0, x0)
        n_em += 1
        v1 = engine.pack(p1)
        ll1, pen_ll1, g1, x1 = engine.e_step(p1, flat)

        if abs(pen_ll1 - pen_ll0) <= tol * (1.0 + abs(pen_ll0)):
            params, ll0, pen_ll0 = p1, ll1, pen_ll1
            ll_hist.append(ll0)
            pen_hist.append(pen_ll0)
            converged = True
            break

        p2 = engine.m_step(p1, flat, g1, x1)
        n_em += 1
        v2 = engine.pack(p2)
        ll2, pen_ll2, g2, x2 = engine.e_step(p2, flat)

        r = v1 - v0
        v_diff = (v2 - v1) - r
        r_norm = float(np.linalg.norm(r))
        v_norm = float(np.linalg.norm(v_diff))

        accepted_extrap = False
        if v_norm > 1e-12 and r_norm > 1e-12:
            alpha = -r_norm / v_norm
            alpha = max(step_min, min(-1.0, alpha))
            v_extrap = engine.clip_to_bounds(v0 - 2.0 * alpha * r + (alpha ** 2) * v_diff)
            try:
                p_extrap = engine.unpack(v_extrap)
                _, _, ge, xe = engine.e_step(p_extrap, flat)
                p_cand = engine.m_step(p_extrap, flat, ge, xe)
                n_em += 1
                ll_c, pen_ll_c, g_c, x_c = engine.e_step(p_cand, flat)
                if np.isfinite(pen_ll_c) and pen_ll_c >= pen_ll2 - 1e-12:
                    params, ll_next, pen_next, g0, x0 = p_cand, ll_c, pen_ll_c, g_c, x_c
                    accepted_extrap = True
            except FloatingPointError:
                accepted_extrap = False

        if not accepted_extrap:
            n_fallbacks += 1
            params, ll_next, pen_next, g0, x0 = p2, ll2, pen_ll2, g2, x2

        ll_hist.append(ll_next)
        pen_hist.append(pen_next)

        if verbose and (it == 1 or it % 10 == 0):
            tag = "extrap" if accepted_extrap else "EM-fb"
            print(
                f"[SQUAREM | r={restart_idx + 1} | iter={it:3d} | {tag}] "
                f"pen_ll={pen_next:.6f}"
            )

        if abs(pen_next - pen_ll0) <= tol * (1.0 + abs(pen_ll0)):
            ll0, pen_ll0 = ll_next, pen_next
            converged = True
            break
        ll0, pen_ll0 = ll_next, pen_next

    v_final = engine.pack(params)
    final_pen_ll, final_grad = engine.evaluate_penalized_loglik_and_grad(v_final, flat)
    final_ll = final_pen_ll + engine.compute_penalty(params)
    gnorm = _projected_grad_inf_norm(v_final, final_grad, engine.bounds())

    return SolverResult(
        params=params,
        loglik=final_ll,
        penalized_loglik=final_pen_ll,
        converged=converged,
        n_iter=len(pen_hist),
        n_em_steps=n_em,
        n_lbfgs_evals=1,
        n_fallbacks=n_fallbacks,
        grad_inf_norm=gnorm,
        scaled_grad_inf_norm=gnorm / scale,
        elapsed_sec=time.perf_counter() - t0,
        loglik_history=ll_hist,
        pen_loglik_history=pen_hist,
        solver_name="squarem",
    )


def solve_qnem(
    engine: ParameterEngine,
    init_params: ModelParams,
    flat: FlatPanelData,
    max_iter: int = 300,
    tol: float = 1e-6,
    gtol: float = 1e-5,
    qnem_warmup_iters: int = 5,
    qnem_lbfgs_block: int = 60,
    qnem_fallback_em_iters: int = 3,
    max_outer_cycles: int = 12,
    verbose: bool = False,
    restart_idx: int = 0,
) -> SolverResult:
    """
    Safeguarded Quasi-Newton EM (U-QNEM) with 1/N-scaled L-BFGS-B,
    exact analytical Fisher-score gradients, and strict ell_pen
    monotonicity guarantee.

    Note on scaling
    ---------------
    L-BFGS-B minimizes (-ell_pen(v) / N) with gradient (-grad ell_pen(v) / N)
    so the initial inverse-Hessian approximation H_0 = I and stopping threshold
    `gtol` (per-observation projected gradient infinity norm) remain well-scaled
    independently of panel size N.
    """
    t0 = time.perf_counter()
    params = init_params.copy()
    bounds = engine.bounds()
    scale = max(float(flat.N), 1.0)
    inv_scale = 1.0 / scale

    ll_hist: List[float] = []
    pen_hist: List[float] = []
    converged = False
    n_em = 0
    n_lbfgs_evals = 0
    n_fallbacks = 0

    # Phase 1: Monotone U-EM warm-start
    prev_pen_ll = -np.inf
    warmup = min(max(int(qnem_warmup_iters), 1), max_iter)
    for it in range(1, warmup + 1):
        ll, pen_ll, gamma_all, xi_all = engine.e_step(params, flat)
        ll_hist.append(ll)
        pen_hist.append(pen_ll)
        if verbose and it == 1:
            print(f"[U-QNEM | r={restart_idx + 1} | warm {it}] pen_ll={pen_ll:.6f}")
        if it > 1 and abs(pen_ll - prev_pen_ll) <= tol * (1.0 + abs(prev_pen_ll)):
            converged = True
            break
        prev_pen_ll = pen_ll
        params = engine.m_step(params, flat, gamma_all, xi_all)
        n_em += 1

    v_curr = engine.clip_to_bounds(engine.pack(params))
    pen_curr, grad_curr = engine.evaluate_penalized_loglik_and_grad(v_curr, flat)
    n_lbfgs_evals += 1
    ll_curr = pen_curr + engine.compute_penalty(engine.unpack(v_curr))
    if not pen_hist or pen_curr > pen_hist[-1] + 1e-12:
        ll_hist.append(ll_curr)
        pen_hist.append(pen_curr)
    gnorm = _projected_grad_inf_norm(v_curr, grad_curr, bounds)
    scaled_gnorm = gnorm * inv_scale

    if scaled_gnorm <= gtol:
        converged = True

    # Phase 2: 1/N-Scaled L-BFGS-B + Monotone U-EM Fallback Cycles
    remaining_budget = max(max_iter - n_em, 1)
    cycle = 0
    while not converged and cycle < max_outer_cycles and remaining_budget > 0:
        cycle += 1
        block_iters = min(qnem_lbfgs_block, remaining_budget)

        best_v = v_curr.copy()
        best_pen = pen_curr
        eval_counter = [0]

        def _scaled_neg_obj_grad(v_try: np.ndarray):
            nonlocal best_pen, best_v
            eval_counter[0] += 1
            nll, ngrad = engine.neg_obj_and_grad(v_try, flat)
            val_pen = -nll
            if np.isfinite(val_pen) and val_pen > best_pen:
                best_pen = val_pen
                best_v = v_try.copy()
            return nll * inv_scale, ngrad * inv_scale

        res = minimize(
            _scaled_neg_obj_grad,
            v_curr,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": block_iters,
                "ftol": max(tol * 0.05, 1e-13),
                "gtol": gtol,
                "maxcor": 20,
            },
        )
        n_lbfgs_evals += eval_counter[0]
        remaining_budget -= max(int(res.nit), 1)

        cand_v = best_v
        res_pen = -float(res.fun) * scale
        if np.all(np.isfinite(res.x)) and res_pen > best_pen:
            cand_v = engine.clip_to_bounds(res.x)
            best_pen = res_pen

        rel_gain = (best_pen - pen_curr) / (1.0 + abs(pen_curr))
        improved = best_pen > pen_curr + tol * (1.0 + abs(pen_curr))
        non_decreasing = best_pen >= pen_curr - 1e-12

        if non_decreasing and best_pen > pen_curr:
            v_curr = cand_v
            params = engine.unpack(v_curr)
            pen_curr, grad_curr = engine.evaluate_penalized_loglik_and_grad(v_curr, flat)
            n_lbfgs_evals += 1
            ll_curr = pen_curr + engine.compute_penalty(params)
            ll_hist.append(ll_curr)
            pen_hist.append(pen_curr)
            gnorm = _projected_grad_inf_norm(v_curr, grad_curr, bounds)
            scaled_gnorm = gnorm * inv_scale

        if verbose:
            print(
                f"[U-QNEM | r={restart_idx + 1} | cycle={cycle} | L-BFGS nit={res.nit}] "
                f"pen_ll={pen_curr:.6f} | ||g||_inf/N={scaled_gnorm:.2e} (raw={gnorm:.2e}) | success={res.success}"
            )

        # Scale-invariant stationarity & objective convergence check
        if scaled_gnorm <= gtol:
            converged = True
            break
        if res.success and (rel_gain <= tol) and scaled_gnorm <= max(gtol * 15.0, 1e-4):
            converged = True
            break

        # Safeguarded monotone U-EM fallback if L-BFGS-B stalled away from optimum
        if (not res.success) or (not improved):
            n_fallbacks += 1
            fb_steps = min(qnem_fallback_em_iters, max(remaining_budget, 1))
            fb_prev = pen_curr
            for _fb in range(fb_steps):
                _, _, g_fb, x_fb = engine.e_step(params, flat)
                params = engine.m_step(params, flat, g_fb, x_fb)
                n_em += 1
                remaining_budget -= 1
            v_fb = engine.clip_to_bounds(engine.pack(params))
            pen_fb, grad_fb = engine.evaluate_penalized_loglik_and_grad(v_fb, flat)
            n_lbfgs_evals += 1
            if pen_fb >= pen_curr - 1e-12:
                v_curr = v_fb
                pen_curr = pen_fb
                grad_curr = grad_fb
                ll_curr = pen_curr + engine.compute_penalty(params)
                ll_hist.append(ll_curr)
                pen_hist.append(pen_curr)
                gnorm = _projected_grad_inf_norm(v_curr, grad_curr, bounds)
                scaled_gnorm = gnorm * inv_scale
            if abs(pen_curr - fb_prev) <= tol * (1.0 + abs(fb_prev)) and scaled_gnorm <= max(gtol * 25.0, 2e-4):
                converged = True
                break

    params = engine.unpack(v_curr)
    return SolverResult(
        params=params,
        loglik=ll_curr,
        penalized_loglik=pen_curr,
        converged=converged,
        n_iter=len(pen_hist),
        n_em_steps=n_em,
        n_lbfgs_evals=n_lbfgs_evals,
        n_fallbacks=n_fallbacks,
        grad_inf_norm=gnorm,
        scaled_grad_inf_norm=scaled_gnorm,
        elapsed_sec=time.perf_counter() - t0,
        loglik_history=ll_hist,
        pen_loglik_history=pen_hist,
        solver_name="qnem",
    )
