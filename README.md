# uglmhmm-qnem (v0.2.0)

Numba-accelerated **Unbalanced Generalized Linear Model–Hidden Markov Model (U-GLM-HMM)** with exact analytical Fisher-score marginal gradients, **$1/N$-scaled Safeguarded Quasi-Newton EM (`qnem`)**, **Monotone SQUAREM (`squarem`)**, **Entity-Clustered Sandwich Standard Errors**, and **Causal Quantile Pseudo-Residuals**.

## What's New in v0.2.0
- **$1/N$-Scaled L-BFGS-B in `solve_qnem`**: Optimizes $-\ell_{\mathrm{pen}}(\mathbf{v})/N$ with scale-invariant stopping criterion `gtol` on $\|\nabla \ell_{\mathrm{pen}}\|_\infty / N$, resolving premature stalls on large panels ($N > 10{,}000$).
- **Entity-Clustered Sandwich (Robust) SEs (`model.sandwich_se(dataset)`)**: Exact entity-level Fisher scores $\mathbf{s}_i(\hat{\boldsymbol{\theta}})$ combined with central finite-difference Hessian of the analytical gradient, active box-boundary detection, condition-number diagnostics, and delta-method SEs for dispersion parameters.
- **Causal Quantile Pseudo-Residuals (`model.quantile_residuals(dataset)`)**: Strictly one-step-ahead predictive mixture CDFs across all 7 families (including Dunn–Smyth randomized residuals for discrete counts and exact compound Poisson–Gamma CDF for Tweedie) with KS normality test and within-entity lag-1 autocorrelation.

## Installation

```bash
pip install -e ".[numba]"
```

For running the complete test suite:

```bash
pip install -e ".[dev]"
pytest -v
```

## Quick Example

```python
from uglmhmm_qnem import FastHeterogeneousUGLMHMM, generate_scenario

dataset, truth = generate_scenario(scenario_id=2, family="gamma", n_entities=300, T_max=8)
model = FastHeterogeneousUGLMHMM(
    n_states=2,
    family="gamma",
    parameterization="diagonal_reference",
    solver="qnem",
    n_init=3,
).fit(dataset)

print(model.solver_summary())

# Entity-clustered Huber-White sandwich standard errors
sw = model.sandwich_se(dataset)
print(sw["summary"])

# Causal one-step-ahead quantile pseudo-residuals
qr = model.quantile_residuals(dataset)
print(qr["summary"])
```
