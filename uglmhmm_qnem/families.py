"""
Univariate exponential dispersion families (and NB2) with exact analytical
derivatives w.r.t. linear predictor (eta) and log-dispersion (log phi),
exact CDFs (for causal quantile pseudo-residuals), and backtracking-damped
posterior-weighted IRLS for U-EM steps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Type, Union

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import (
    digamma,
    expit,
    gammainc,
    gammaln,
    log_ndtr,
    ndtr,
)
from scipy.stats import binom, nbinom, poisson

from .kernels import tweedie_dunn_smyth_log_and_dlogphi


class ExponentialFamily(ABC):
    """Base class for univariate emission families with exact score derivatives & CDFs."""

    name: str = "base"
    has_dispersion: bool = False
    is_discrete: bool = False
    eta_clip: Tuple[float, float] = (-20.0, 20.0)

    def _clip_eta(self, eta: np.ndarray) -> np.ndarray:
        return np.clip(eta, self.eta_clip[0], self.eta_clip[1])

    def default_dispersion(self) -> float:
        return 1.0

    def dispersion_bounds(self) -> Tuple[float, float]:
        return (1e-6, 1e4)

    def validate_response(
        self, y: np.ndarray, trials: Optional[np.ndarray] = None
    ) -> None:
        if np.any(~np.isfinite(y)):
            raise ValueError(f"{self.name}: response y contains NaN or Inf.")

    @abstractmethod
    def log_prob(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 1.0,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def log_prob_and_grad(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 1.0,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        raise NotImplementedError

    @abstractmethod
    def cdf(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 1.0,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return right-continuous CDF F(y | eta, dispersion)."""
        raise NotImplementedError

    def cdf_minus(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        dispersion: float = 1.0,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return left-limit CDF F(y^- | eta, dispersion) for randomized quantile residuals."""
        return self.cdf(y, eta, dispersion=dispersion, offset=offset, trials=trials)

    @abstractmethod
    def mean(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def dmu_deta(
        self,
        eta: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def variance_function(
        self,
        mu: np.ndarray,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def deviance(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: Optional[np.ndarray] = None,
        dispersion: float = 1.0,
        trials: Optional[np.ndarray] = None,
    ) -> float:
        raise NotImplementedError

    def update_dispersion(
        self,
        y: np.ndarray,
        eta: np.ndarray,
        weights: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
        current_dispersion: float = 1.0,
    ) -> float:
        return float(current_dispersion)

    def fit_weighted(
        self,
        y: np.ndarray,
        X: np.ndarray,
        weights: np.ndarray,
        offset: Optional[np.ndarray] = None,
        trials: Optional[np.ndarray] = None,
        initial_beta: Optional[np.ndarray] = None,
        dispersion: float = 1.0,
        l2_reg: float = 1e-6,
        penalize_intercept: bool = False,
        max_iter: int = 50,
        tol: float = 1e-7,
    ) -> Tuple[np.ndarray, float]:
        """Backtracking-damped posterior-weighted IRLS + dispersion MLE."""
        N, p = X.shape
        if offset is None:
            offset = np.zeros(N, dtype=np.float64)
        if trials is None:
            trials = np.ones(N, dtype=np.float64)

        w_sum = float(np.sum(weights))
        if w_sum < 1e-12:
            beta_out = (
                np.zeros(p, dtype=np.float64)
                if initial_beta is None
                else np.asarray(initial_beta, dtype=np.float64).copy()
            )
            return beta_out, float(dispersion)

        beta = (
            np.zeros(p, dtype=np.float64)
            if initial_beta is None
            else np.asarray(initial_beta, dtype=np.float64).copy()
        )
        reg_diag = np.full(p, l2_reg, dtype=np.float64)
        if not penalize_intercept and p > 0:
            reg_diag[0] = 0.0
        reg_mat = np.diag(reg_diag)

        def penalized_obj(b: np.ndarray, disp: float) -> float:
            ll = self.log_prob(y, X @ b, dispersion=disp, offset=offset, trials=trials)
            pen = 0.5 * float(np.sum(reg_diag * (b ** 2)))
            return float(np.dot(weights, ll)) - pen

        disp = float(dispersion)
        obj_curr = penalized_obj(beta, disp)

        for _ in range(max_iter):
            eta_lin = X @ beta
            eta_tot = self._clip_eta(eta_lin + offset)
            mu = self.mean(eta_lin, offset=offset, trials=trials)
            dmu = np.maximum(self.dmu_deta(eta_lin, offset=offset, trials=trials), 1e-12)
            v_mu = np.maximum(
                self.variance_function(mu, dispersion=disp, trials=trials), 1e-12
            )

            w_star = weights * (dmu ** 2) / (v_mu * max(disp, 1e-12))
            z_minus_offset = (eta_tot - offset) + (y - mu) / dmu

            XtW = X.T * w_star[None, :]
            hess = XtW @ X + reg_mat
            rhs = XtW @ z_minus_offset

            try:
                beta_cand = np.linalg.solve(hess, rhs)
            except np.linalg.LinAlgError:
                beta_cand, *_ = np.linalg.lstsq(hess, rhs, rcond=None)

            direction = beta_cand - beta
            if not np.all(np.isfinite(direction)):
                break

            step = 1.0
            accepted = False
            obj_try = obj_curr
            for _ls in range(15):
                beta_try = beta + step * direction
                obj_try = penalized_obj(beta_try, disp)
                if np.isfinite(obj_try) and obj_try >= obj_curr - 1e-10:
                    beta = beta_try
                    accepted = True
                    break
                step *= 0.5

            if not accepted:
                break

            rel_change = float(np.linalg.norm(step * direction)) / (
                float(np.linalg.norm(beta)) + 1e-8
            )
            obj_diff = abs(obj_try - obj_curr)
            obj_curr = obj_try
            if rel_change < tol or obj_diff < tol * (abs(obj_curr) + 1.0):
                break

        if self.has_dispersion:
            disp = self.update_dispersion(
                y=y,
                eta=X @ beta,
                weights=weights,
                offset=offset,
                trials=trials,
                current_dispersion=disp,
            )
        return beta, disp


class PoissonFamily(ExponentialFamily):
    name = "poisson"
    has_dispersion = False
    is_discrete = True
    eta_clip = (-20.0, 20.0)

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y < 0):
            raise ValueError("PoissonFamily requires y >= 0.")

    def mean(self, eta, offset=None, trials=None) -> np.ndarray:
        total = eta if offset is None else eta + offset
        return np.exp(self._clip_eta(total))

    def dmu_deta(self, eta, offset=None, trials=None) -> np.ndarray:
        return self.mean(eta, offset=offset, trials=trials)

    def variance_function(self, mu, dispersion=1.0, trials=None) -> np.ndarray:
        return np.maximum(mu, 1e-12)

    def log_prob(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        return y * total - np.exp(total) - gammaln(y + 1.0)

    def log_prob_and_grad(self, y, eta, dispersion=1.0, offset=None, trials=None):
        raw = eta if offset is None else eta + offset
        total = self._clip_eta(raw)
        mu = np.exp(total)
        ll = y * total - mu - gammaln(y + 1.0)
        d_eta = np.where((raw > self.eta_clip[0]) & (raw < self.eta_clip[1]), y - mu, 0.0)
        return ll, d_eta, None

    def cdf(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        mu = self.mean(eta, offset=offset, trials=trials)
        return np.clip(poisson.cdf(np.floor(y), mu), 0.0, 1.0)

    def cdf_minus(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        mu = self.mean(eta, offset=offset, trials=trials)
        y_prev = np.floor(y) - 1.0
        return np.where(y_prev < 0.0, 0.0, np.clip(poisson.cdf(y_prev, mu), 0.0, 1.0))

    def deviance(self, y, mu, weights=None, dispersion=1.0, trials=None) -> float:
        w = np.ones_like(y) if weights is None else weights
        mu_safe = np.maximum(mu, 1e-15)
        term = np.where(y > 0, y * np.log(np.maximum(y, 1e-15) / mu_safe), 0.0)
        return float(np.sum(w * np.maximum(2.0 * (term - (y - mu_safe)), 0.0)))


class BinomialFamily(ExponentialFamily):
    name = "binomial"
    has_dispersion = False
    is_discrete = True
    eta_clip = (-30.0, 30.0)

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        n = np.ones_like(y) if trials is None else trials
        if np.any(y < 0) or np.any(y > n + 1e-9):
            raise ValueError("BinomialFamily requires 0 <= y <= trials.")

    def mean(self, eta, offset=None, trials=None) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        n = 1.0 if trials is None else trials
        return n * expit(total)

    def dmu_deta(self, eta, offset=None, trials=None) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        p = expit(total)
        n = 1.0 if trials is None else trials
        return n * p * (1.0 - p)

    def variance_function(self, mu, dispersion=1.0, trials=None) -> np.ndarray:
        n = np.ones_like(mu) if trials is None else trials
        p = np.clip(mu / n, 1e-12, 1.0 - 1e-12)
        return n * p * (1.0 - p)

    def log_prob(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        n = np.ones_like(y) if trials is None else trials
        log_p = -np.logaddexp(0.0, -total)
        log_1mp = -np.logaddexp(0.0, total)
        log_comb = gammaln(n + 1.0) - gammaln(y + 1.0) - gammaln(n - y + 1.0)
        return log_comb + y * log_p + (n - y) * log_1mp

    def log_prob_and_grad(self, y, eta, dispersion=1.0, offset=None, trials=None):
        raw = eta if offset is None else eta + offset
        total = self._clip_eta(raw)
        n = np.ones_like(y) if trials is None else trials
        p = expit(total)
        log_p = -np.logaddexp(0.0, -total)
        log_1mp = -np.logaddexp(0.0, total)
        log_comb = gammaln(n + 1.0) - gammaln(y + 1.0) - gammaln(n - y + 1.0)
        ll = log_comb + y * log_p + (n - y) * log_1mp
        d_eta = np.where((raw > self.eta_clip[0]) & (raw < self.eta_clip[1]), y - n * p, 0.0)
        return ll, d_eta, None

    def cdf(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        p = expit(total)
        n = np.ones_like(y) if trials is None else np.rint(trials)
        return np.clip(binom.cdf(np.floor(y), n, p), 0.0, 1.0)

    def cdf_minus(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        total = self._clip_eta(eta if offset is None else eta + offset)
        p = expit(total)
        n = np.ones_like(y) if trials is None else np.rint(trials)
        y_prev = np.floor(y) - 1.0
        return np.where(y_prev < 0.0, 0.0, np.clip(binom.cdf(y_prev, n, p), 0.0, 1.0))

    def deviance(self, y, mu, weights=None, dispersion=1.0, trials=None) -> float:
        w = np.ones_like(y) if weights is None else weights
        n = np.ones_like(y) if trials is None else trials
        mu_safe = np.clip(mu, 1e-15, n - 1e-15)
        t1 = np.where(y > 0, y * np.log(np.maximum(y, 1e-15) / mu_safe), 0.0)
        t2 = np.where(
            n - y > 0,
            (n - y) * np.log(np.maximum(n - y, 1e-15) / np.maximum(n - mu_safe, 1e-15)),
            0.0,
        )
        return float(np.sum(w * np.maximum(2.0 * (t1 + t2), 0.0)))


class GaussianFamily(ExponentialFamily):
    name = "gaussian"
    has_dispersion = True
    is_discrete = False
    eta_clip = (-1e6, 1e6)

    def __init__(self, min_variance: float = 1e-6, max_variance: float = 1e6) -> None:
        self.min_variance = float(min_variance)
        self.max_variance = float(max_variance)

    def default_dispersion(self) -> float:
        return 1.0

    def dispersion_bounds(self) -> Tuple[float, float]:
        return (self.min_variance, self.max_variance)

    def mean(self, eta, offset=None, trials=None) -> np.ndarray:
        return eta if offset is None else eta + offset

    def dmu_deta(self, eta, offset=None, trials=None) -> np.ndarray:
        return np.ones_like(eta, dtype=np.float64)

    def variance_function(self, mu, dispersion=1.0, trials=None) -> np.ndarray:
        return np.ones_like(mu, dtype=np.float64)

    def log_prob(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        sigma2 = float(np.clip(dispersion, self.min_variance, self.max_variance))
        mu = self.mean(eta, offset=offset, trials=trials)
        return -0.5 * (np.log(2.0 * np.pi * sigma2) + ((y - mu) ** 2) / sigma2)

    def log_prob_and_grad(self, y, eta, dispersion=1.0, offset=None, trials=None):
        sigma2 = float(np.clip(dispersion, self.min_variance, self.max_variance))
        mu = self.mean(eta, offset=offset, trials=trials)
        resid = y - mu
        resid2 = resid ** 2
        ll = -0.5 * (np.log(2.0 * np.pi * sigma2) + resid2 / sigma2)
        d_eta = resid / sigma2
        d_logphi = 0.5 * (resid2 / sigma2 - 1.0)
        return ll, d_eta, d_logphi

    def cdf(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        sigma = np.sqrt(float(np.clip(dispersion, self.min_variance, self.max_variance)))
        mu = self.mean(eta, offset=offset, trials=trials)
        return np.clip(ndtr((y - mu) / sigma), 0.0, 1.0)

    def update_dispersion(
        self, y, eta, weights, offset=None, trials=None, current_dispersion=1.0
    ) -> float:
        w_sum = float(np.sum(weights))
        if w_sum < 1e-12:
            return float(np.clip(current_dispersion, self.min_variance, self.max_variance))
        mu = self.mean(eta, offset=offset, trials=trials)
        sigma2 = float(np.dot(weights, (y - mu) ** 2)) / w_sum
        return float(np.clip(sigma2, self.min_variance, self.max_variance))

    def deviance(self, y, mu, weights=None, dispersion=1.0, trials=None) -> float:
        w = np.ones_like(y) if weights is None else weights
        return float(np.sum(w * ((y - mu) ** 2)))


class GammaFamily(ExponentialFamily):
    name = "gamma"
    has_dispersion = True
    is_discrete = False
    eta_clip = (-20.0, 20.0)

    def __init__(self, min_dispersion: float = 1e-4, max_dispersion: float = 100.0) -> None:
        self.min_dispersion = float(min_dispersion)
        self.max_dispersion = float(max_dispersion)

    def default_dispersion(self) -> float:
        return 0.5

    def dispersion_bounds(self) -> Tuple[float, float]:
        return (self.min_dispersion, self.max_dispersion)

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y <= 0):
            raise ValueError("GammaFamily requires strictly positive y > 0.")

    def mean(self, eta, offset=None, trials=None) -> np.ndarray:
        total = eta if offset is None else eta + offset
        return np.exp(self._clip_eta(total))

    def dmu_deta(self, eta, offset=None, trials=None) -> np.ndarray:
        return self.mean(eta, offset=offset, trials=trials)

    def variance_function(self, mu, dispersion=0.5, trials=None) -> np.ndarray:
        return np.maximum(mu ** 2, 1e-12)

    def log_prob(self, y, eta, dispersion=0.5, offset=None, trials=None) -> np.ndarray:
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        nu = 1.0 / phi
        total = self._clip_eta(eta if offset is None else eta + offset)
        mu = np.exp(total)
        return (
            nu * np.log(nu)
            - gammaln(nu)
            + (nu - 1.0) * np.log(y)
            - nu * total
            - nu * (y / mu)
        )

    def log_prob_and_grad(self, y, eta, dispersion=0.5, offset=None, trials=None):
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        nu = 1.0 / phi
        raw = eta if offset is None else eta + offset
        total = self._clip_eta(raw)
        mu = np.exp(total)
        y_over_mu = y / mu
        log_y = np.log(y)
        ll = (
            nu * np.log(nu)
            - gammaln(nu)
            + (nu - 1.0) * log_y
            - nu * total
            - nu * y_over_mu
        )
        d_eta = np.where(
            (raw > self.eta_clip[0]) & (raw < self.eta_clip[1]),
            nu * (y_over_mu - 1.0),
            0.0,
        )
        d_logphi = -nu * (np.log(nu) + 1.0 - float(digamma(nu)) + log_y - total - y_over_mu)
        return ll, d_eta, d_logphi

    def cdf(self, y, eta, dispersion=0.5, offset=None, trials=None) -> np.ndarray:
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        nu = 1.0 / phi
        mu = self.mean(eta, offset=offset, trials=trials)
        return np.clip(gammainc(nu, np.maximum(nu * y / mu, 0.0)), 0.0, 1.0)

    def update_dispersion(
        self, y, eta, weights, offset=None, trials=None, current_dispersion=0.5
    ) -> float:
        w_sum = float(np.sum(weights))
        if w_sum < 1e-12:
            return float(current_dispersion)
        total = self._clip_eta(eta if offset is None else eta + offset)
        mu = np.exp(total)
        s_bar = float(np.dot(weights, (y / mu) - np.log(y) + total)) / w_sum

        def neg_profile_ll(log_nu: float) -> float:
            nu = float(np.exp(log_nu))
            return -(nu * np.log(nu) - float(gammaln(nu)) - nu * s_bar)

        res = minimize_scalar(
            neg_profile_ll,
            bounds=(np.log(1.0 / self.max_dispersion), np.log(1.0 / self.min_dispersion)),
            method="bounded",
        )
        if res.success and np.isfinite(res.x):
            return float(1.0 / np.exp(res.x))
        return float(current_dispersion)

    def deviance(self, y, mu, weights=None, dispersion=0.5, trials=None) -> float:
        w = np.ones_like(y) if weights is None else weights
        mu_safe = np.maximum(mu, 1e-15)
        unit_dev = 2.0 * (-np.log(y / mu_safe) + (y - mu_safe) / mu_safe)
        return float(np.sum(w * np.maximum(unit_dev, 0.0)))


class InverseGaussianFamily(ExponentialFamily):
    name = "inverse_gaussian"
    has_dispersion = True
    is_discrete = False
    eta_clip = (-20.0, 20.0)

    def __init__(self, min_dispersion: float = 1e-6, max_dispersion: float = 1e4) -> None:
        self.min_dispersion = float(min_dispersion)
        self.max_dispersion = float(max_dispersion)

    def default_dispersion(self) -> float:
        return 0.5

    def dispersion_bounds(self) -> Tuple[float, float]:
        return (self.min_dispersion, self.max_dispersion)

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y <= 0):
            raise ValueError("InverseGaussianFamily requires strictly positive y > 0.")

    def mean(self, eta, offset=None, trials=None) -> np.ndarray:
        total = eta if offset is None else eta + offset
        return np.exp(self._clip_eta(total))

    def dmu_deta(self, eta, offset=None, trials=None) -> np.ndarray:
        return self.mean(eta, offset=offset, trials=trials)

    def variance_function(self, mu, dispersion=0.5, trials=None) -> np.ndarray:
        return np.maximum(mu ** 3, 1e-12)

    def log_prob(self, y, eta, dispersion=0.5, offset=None, trials=None) -> np.ndarray:
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        mu = self.mean(eta, offset=offset, trials=trials)
        return -0.5 * np.log(2.0 * np.pi * phi * (y ** 3)) - ((y - mu) ** 2) / (
            2.0 * phi * (mu ** 2) * y
        )

    def log_prob_and_grad(self, y, eta, dispersion=0.5, offset=None, trials=None):
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        raw = eta if offset is None else eta + offset
        total = self._clip_eta(raw)
        mu = np.exp(total)
        quad = ((y - mu) ** 2) / (2.0 * phi * (mu ** 2) * y)
        ll = -0.5 * np.log(2.0 * np.pi * phi * (y ** 3)) - quad
        d_eta = np.where(
            (raw > self.eta_clip[0]) & (raw < self.eta_clip[1]),
            (y - mu) / (phi * (mu ** 2)),
            0.0,
        )
        d_logphi = -0.5 + quad
        return ll, d_eta, d_logphi

    def cdf(self, y, eta, dispersion=0.5, offset=None, trials=None) -> np.ndarray:
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        lam = 1.0 / phi
        mu = self.mean(eta, offset=offset, trials=trials)
        y_s = np.maximum(y, 1e-15)
        sq = np.sqrt(lam / y_s)
        z1 = sq * (y_s / mu - 1.0)
        z2 = -sq * (y_s / mu + 1.0)
        t1 = ndtr(z1)
        log_t2 = (2.0 * lam / mu) + log_ndtr(z2)
        t2 = np.exp(np.clip(log_t2, -700.0, 0.0))
        return np.clip(t1 + t2, 0.0, 1.0)

    def update_dispersion(
        self, y, eta, weights, offset=None, trials=None, current_dispersion=0.5
    ) -> float:
        w_sum = float(np.sum(weights))
        if w_sum < 1e-12:
            return float(np.clip(current_dispersion, self.min_dispersion, self.max_dispersion))
        mu = self.mean(eta, offset=offset, trials=trials)
        phi_hat = float(np.dot(weights, ((y - mu) ** 2) / ((mu ** 2) * y))) / w_sum
        return float(np.clip(phi_hat, self.min_dispersion, self.max_dispersion))

    def deviance(self, y, mu, weights=None, dispersion=0.5, trials=None) -> float:
        w = np.ones_like(y) if weights is None else weights
        mu_safe = np.maximum(mu, 1e-15)
        unit_dev = ((y - mu_safe) ** 2) / ((mu_safe ** 2) * y)
        return float(np.sum(w * np.maximum(unit_dev, 0.0)))


class NegativeBinomialFamily(ExponentialFamily):
    name = "negative_binomial"
    has_dispersion = True
    is_discrete = True
    eta_clip = (-20.0, 20.0)

    def __init__(
        self,
        min_alpha: float = 1e-5,
        max_alpha: float = 100.0,
        fixed_alpha: Optional[float] = None,
    ) -> None:
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.fixed_alpha = None if fixed_alpha is None else float(fixed_alpha)
        if self.fixed_alpha is not None:
            self.has_dispersion = False

    def default_dispersion(self) -> float:
        return self.fixed_alpha if self.fixed_alpha is not None else 0.5

    def dispersion_bounds(self) -> Tuple[float, float]:
        return (self.min_alpha, self.max_alpha)

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y < 0):
            raise ValueError("NegativeBinomialFamily requires y >= 0.")

    def mean(self, eta, offset=None, trials=None) -> np.ndarray:
        total = eta if offset is None else eta + offset
        return np.exp(self._clip_eta(total))

    def dmu_deta(self, eta, offset=None, trials=None) -> np.ndarray:
        return self.mean(eta, offset=offset, trials=trials)

    def variance_function(self, mu, dispersion=0.5, trials=None) -> np.ndarray:
        alpha = max(float(dispersion), self.min_alpha)
        return np.maximum((mu + alpha * (mu ** 2)) / alpha, 1e-12)

    def log_prob(self, y, eta, dispersion=0.5, offset=None, trials=None) -> np.ndarray:
        alpha = (
            self.fixed_alpha
            if self.fixed_alpha is not None
            else float(np.clip(dispersion, self.min_alpha, self.max_alpha))
        )
        r = 1.0 / alpha
        total = self._clip_eta(eta if offset is None else eta + offset)
        mu = np.exp(total)
        log_r_plus_mu = np.log(r + mu)
        return (
            gammaln(y + r)
            - gammaln(r)
            - gammaln(y + 1.0)
            + r * (np.log(r) - log_r_plus_mu)
            + y * (total - log_r_plus_mu)
        )

    def log_prob_and_grad(self, y, eta, dispersion=0.5, offset=None, trials=None):
        alpha = (
            self.fixed_alpha
            if self.fixed_alpha is not None
            else float(np.clip(dispersion, self.min_alpha, self.max_alpha))
        )
        r = 1.0 / alpha
        raw = eta if offset is None else eta + offset
        total = self._clip_eta(raw)
        mu = np.exp(total)
        r_plus_mu = r + mu
        log_r_plus_mu = np.log(r_plus_mu)
        log_r = np.log(r)
        ll = (
            gammaln(y + r)
            - gammaln(r)
            - gammaln(y + 1.0)
            + r * (log_r - log_r_plus_mu)
            + y * (total - log_r_plus_mu)
        )
        d_eta = np.where(
            (raw > self.eta_clip[0]) & (raw < self.eta_clip[1]),
            r * (y - mu) / r_plus_mu,
            0.0,
        )
        if not self.has_dispersion:
            return ll, d_eta, None
        d_logalpha = -r * (
            digamma(y + r) - float(digamma(r)) + (log_r - log_r_plus_mu) + (mu - y) / r_plus_mu
        )
        return ll, d_eta, d_logalpha

    def cdf(self, y, eta, dispersion=0.5, offset=None, trials=None) -> np.ndarray:
        alpha = (
            self.fixed_alpha
            if self.fixed_alpha is not None
            else float(np.clip(dispersion, self.min_alpha, self.max_alpha))
        )
        r = 1.0 / alpha
        mu = self.mean(eta, offset=offset, trials=trials)
        p = np.clip(r / (r + mu), 1e-15, 1.0 - 1e-15)
        return np.clip(nbinom.cdf(np.floor(y), r, p), 0.0, 1.0)

    def cdf_minus(self, y, eta, dispersion=0.5, offset=None, trials=None) -> np.ndarray:
        alpha = (
            self.fixed_alpha
            if self.fixed_alpha is not None
            else float(np.clip(dispersion, self.min_alpha, self.max_alpha))
        )
        r = 1.0 / alpha
        mu = self.mean(eta, offset=offset, trials=trials)
        p = np.clip(r / (r + mu), 1e-15, 1.0 - 1e-15)
        y_prev = np.floor(y) - 1.0
        return np.where(y_prev < 0.0, 0.0, np.clip(nbinom.cdf(y_prev, r, p), 0.0, 1.0))

    def update_dispersion(
        self, y, eta, weights, offset=None, trials=None, current_dispersion=0.5
    ) -> float:
        if self.fixed_alpha is not None:
            return self.fixed_alpha
        total = self._clip_eta(eta if offset is None else eta + offset)
        mu = np.exp(total)
        gammaln_y1 = gammaln(y + 1.0)

        def neg_weighted_ll(log_alpha: float) -> float:
            alpha = float(np.exp(log_alpha))
            r = 1.0 / alpha
            log_r_mu = np.log(r + mu)
            ll = (
                gammaln(y + r)
                - gammaln(r)
                - gammaln_y1
                + r * (np.log(r) - log_r_mu)
                + y * (total - log_r_mu)
            )
            return -float(np.dot(weights, ll))

        res = minimize_scalar(
            neg_weighted_ll,
            bounds=(np.log(self.min_alpha), np.log(self.max_alpha)),
            method="bounded",
        )
        if res.success and np.isfinite(res.x):
            return float(np.exp(res.x))
        return float(current_dispersion)

    def deviance(self, y, mu, weights=None, dispersion=0.5, trials=None) -> float:
        w = np.ones_like(y) if weights is None else weights
        alpha = max(float(dispersion), self.min_alpha)
        mu_safe = np.maximum(mu, 1e-15)
        t1 = np.where(y > 0, y * np.log(np.maximum(y, 1e-15) / mu_safe), 0.0)
        t2 = (y + 1.0 / alpha) * np.log((1.0 + alpha * y) / (1.0 + alpha * mu_safe))
        return float(np.sum(w * np.maximum(2.0 * (t1 - t2), 0.0)))


class TweedieFamily(ExponentialFamily):
    name = "tweedie"
    has_dispersion = True
    is_discrete = False
    eta_clip = (-18.0, 18.0)

    def __init__(
        self,
        power: float = 1.5,
        min_dispersion: float = 1e-4,
        max_dispersion: float = 100.0,
        use_numba: bool = True,
    ) -> None:
        if not (1.0 < power < 2.0):
            raise ValueError("TweedieFamily requires 1 < power < 2.")
        self.power = float(power)
        self.min_dispersion = float(min_dispersion)
        self.max_dispersion = float(max_dispersion)
        self.use_numba = bool(use_numba)

    def default_dispersion(self) -> float:
        return 1.0

    def dispersion_bounds(self) -> Tuple[float, float]:
        return (self.min_dispersion, self.max_dispersion)

    def validate_response(self, y: np.ndarray, trials: Optional[np.ndarray] = None) -> None:
        super().validate_response(y, trials)
        if np.any(y < 0):
            raise ValueError("TweedieFamily requires y >= 0.")

    def mean(self, eta, offset=None, trials=None) -> np.ndarray:
        total = eta if offset is None else eta + offset
        return np.exp(self._clip_eta(total))

    def dmu_deta(self, eta, offset=None, trials=None) -> np.ndarray:
        return self.mean(eta, offset=offset, trials=trials)

    def variance_function(self, mu, dispersion=1.0, trials=None) -> np.ndarray:
        return np.maximum(mu ** self.power, 1e-12)

    def log_prob(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        ll, _, _ = self.log_prob_and_grad(
            y, eta, dispersion=dispersion, offset=offset, trials=trials
        )
        return ll

    def log_prob_and_grad(self, y, eta, dispersion=1.0, offset=None, trials=None):
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        p = self.power
        raw = eta if offset is None else eta + offset
        total = self._clip_eta(raw)
        mu = np.exp(total)

        ll = np.empty_like(y, dtype=np.float64)
        d_logphi = np.empty_like(y, dtype=np.float64)

        d_eta = np.where(
            (raw > self.eta_clip[0]) & (raw < self.eta_clip[1]),
            (y * (mu ** (1.0 - p)) - (mu ** (2.0 - p))) / phi,
            0.0,
        )

        zero_mask = y == 0.0
        pos_mask = ~zero_mask

        if np.any(zero_mask):
            term0 = -(mu[zero_mask] ** (2.0 - p)) / (phi * (2.0 - p))
            ll[zero_mask] = term0
            d_logphi[zero_mask] = -term0

        if np.any(pos_mask):
            y_pos = y[pos_mask]
            mu_pos = mu[pos_mask]
            theta_part = (
                (y_pos * (mu_pos ** (1.0 - p))) / (1.0 - p)
                - (mu_pos ** (2.0 - p)) / (2.0 - p)
            ) / phi
            log_a, dlog_a_dlogphi = tweedie_dunn_smyth_log_and_dlogphi(
                y_pos, phi, p, use_numba=self.use_numba
            )
            ll[pos_mask] = theta_part + log_a
            d_logphi[pos_mask] = -theta_part + dlog_a_dlogphi

        return ll, d_eta, d_logphi

    def cdf(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        """Exact compound Poisson-Gamma Tweedie CDF F(y | mu, phi, p)."""
        phi = float(np.clip(dispersion, self.min_dispersion, self.max_dispersion))
        p = self.power
        mu = self.mean(eta, offset=offset, trials=trials)
        lam = (mu ** (2.0 - p)) / (phi * (2.0 - p))
        alpha_g = (2.0 - p) / (p - 1.0)
        theta_g = phi * (p - 1.0) * (mu ** (p - 1.0))

        out = np.exp(-np.minimum(lam, 700.0))
        pos_idx = np.where(y > 0.0)[0]
        for idx in pos_idx:
            yv = float(y[idx])
            lv = float(lam[idx])
            th = float(theta_g[idx])
            if lv < 1e-15:
                out[idx] = 1.0
                continue
            # Sum Poisson(j; lv) * gammainc(j * alpha_g, yv / th) over active j range
            spread = max(25, int(9.0 * np.sqrt(lv)) + 20)
            j_lo = max(1, int(np.floor(lv)) - spread)
            j_hi = max(1, int(np.ceil(lv)) + spread)
            js = np.arange(j_lo, j_hi + 1, dtype=np.float64)
            log_pmf = -lv + js * np.log(lv) - gammaln(js + 1.0)
            pmf = np.exp(np.maximum(log_pmf, -700.0))
            g_cdf = gammainc(js * alpha_g, yv / max(th, 1e-15))
            out[idx] = float(np.clip(out[idx] + np.dot(pmf, g_cdf), 0.0, 1.0))
        return np.clip(out, 0.0, 1.0)

    def cdf_minus(self, y, eta, dispersion=1.0, offset=None, trials=None) -> np.ndarray:
        """Left-limit CDF: 0 at point mass y=0, equals cdf(y) for y>0."""
        c = self.cdf(y, eta, dispersion=dispersion, offset=offset, trials=trials)
        return np.where(y <= 0.0, 0.0, c)

    def update_dispersion(
        self, y, eta, weights, offset=None, trials=None, current_dispersion=1.0
    ) -> float:
        w_sum = float(np.sum(weights))
        if w_sum < 1e-12:
            return float(current_dispersion)

        def neg_weighted_ll(log_phi: float) -> float:
            phi = float(np.exp(log_phi))
            ll = self.log_prob(y, eta, dispersion=phi, offset=offset, trials=trials)
            return -float(np.dot(weights, ll))

        res = minimize_scalar(
            neg_weighted_ll,
            bounds=(np.log(self.min_dispersion), np.log(self.max_dispersion)),
            method="bounded",
        )
        if res.success and np.isfinite(res.x):
            return float(np.exp(res.x))
        return float(current_dispersion)

    def deviance(self, y, mu, weights=None, dispersion=1.0, trials=None) -> float:
        w = np.ones_like(y) if weights is None else weights
        p = self.power
        mu_safe = np.maximum(mu, 1e-15)
        t1 = np.where(
            y > 0, (np.maximum(y, 1e-15) ** (2.0 - p)) / ((1.0 - p) * (2.0 - p)), 0.0
        )
        t2 = -y * (mu_safe ** (1.0 - p)) / (1.0 - p)
        t3 = (mu_safe ** (2.0 - p)) / (2.0 - p)
        return float(np.sum(w * np.maximum(2.0 * (t1 + t2 + t3), 0.0)))


_FAMILY_REGISTRY: Dict[str, Type[ExponentialFamily]] = {
    "poisson": PoissonFamily,
    "nb": NegativeBinomialFamily,
    "nb2": NegativeBinomialFamily,
    "negative_binomial": NegativeBinomialFamily,
    "binomial": BinomialFamily,
    "bernoulli": BinomialFamily,
    "gaussian": GaussianFamily,
    "normal": GaussianFamily,
    "gamma": GammaFamily,
    "inverse_gaussian": InverseGaussianFamily,
    "inv_gaussian": InverseGaussianFamily,
    "ig": InverseGaussianFamily,
    "tweedie": TweedieFamily,
}


def get_family(
    family: Union[str, ExponentialFamily], **kwargs: Any
) -> ExponentialFamily:
    if isinstance(family, ExponentialFamily):
        return family
    key = family.strip().lower()
    if key not in _FAMILY_REGISTRY:
        raise ValueError(
            f"Unknown family '{family}'. Choose from {sorted(_FAMILY_REGISTRY.keys())}."
        )
    return _FAMILY_REGISTRY[key](**kwargs)
