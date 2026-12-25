"""
Publication benchmark comparing U-EM, Monotone SQUAREM, and Safeguarded U-QNEM
across Mayo Clinic pbcseq, UK EmplUK, and (optionally) full Spanish Motor data_ex.csv.

Usage:
    python benchmarks/benchmark_solvers.py --data-dir path/to/data
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from uglmhmm_qnem import (
    PanelDataset,
    backend_info,
    benchmark_solvers,
    bspline_basis,
)


def _std(s: pd.Series) -> pd.Series:
    sd = float(s.std())
    return (s - float(s.mean())) / (sd if sd > 1e-12 else 1.0)


def load_pbcseq(csv_path: str) -> PanelDataset:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["id", "day", "bili", "age", "sex", "albumin", "protime", "status"]).copy()
    df["time_years"] = df["day"].astype(float) / 365.25
    df = df.sort_values(["id", "time_years"]).drop_duplicates(subset=["id", "time_years"], keep="last")
    df = df[df["bili"] > 0].copy()
    is_last = df.groupby("id").cumcount(ascending=False) == 0
    df["clinical_exit"] = (is_last & (df["status"].isin([1, 2]))).astype(float)
    df["female"] = (df["sex"].astype(str).str.lower().str.startswith("f")).astype(float)
    df["trt_drug"] = (pd.to_numeric(df["trt"], errors="coerce").fillna(0) == 1).astype(float)
    df["age_z"] = _std(df["age"].astype(float))
    df["albumin_z"] = _std(df["albumin"].astype(float))
    df["protime_z"] = _std(df["protime"].astype(float))
    return PanelDataset.from_dataframe(
        df=df, id_col="id", time_col="time_years", y_col="bili",
        emit_cols=["age_z", "female", "trt_drug", "albumin_z", "protime_z"],
        trans_cols=["age_z", "trt_drug", "albumin_z"],
        dropout_col="clinical_exit", dropout_cov_cols=["age_z", "albumin_z"],
    )


def load_empluk(csv_path: str) -> PanelDataset:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["firm", "year", "emp", "wage", "capital", "output"]).copy()
    df = df[(df["emp"] > 0) & (df["wage"] > 0) & (df["capital"] > 0) & (df["output"] > 0)].copy()
    df = df.sort_values(["firm", "year"]).drop_duplicates(subset=["firm", "year"], keep="last")
    df["log_emp"] = np.log(df["emp"].astype(float))
    df["log_wage_z"] = _std(np.log(df["wage"].astype(float)))
    df["log_capital_z"] = _std(np.log(df["capital"].astype(float)))
    df["log_output_z"] = _std(np.log(df["output"].astype(float)))
    sp_mat, sp_names = bspline_basis(df["log_capital_z"].to_numpy(), df=4, degree=3)
    for j, name in enumerate(sp_names):
        df[f"cap_{name}"] = sp_mat[:, j]
    return PanelDataset.from_dataframe(
        df=df, id_col="firm", time_col="year", y_col="log_emp",
        emit_cols=[f"cap_{name}" for name in sp_names] + ["log_wage_z", "log_output_z"],
        trans_cols=["log_wage_z", "log_output_z"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with pbcseq.csv / EmplUK.csv")
    args = parser.parse_args()
    print("Backend info:", backend_info())

    pbc_path = os.path.join(args.data_dir, "pbcseq.csv")
    if os.path.exists(pbc_path):
        print("\n=== Benchmark 1: Mayo Clinic pbcseq (Gamma K=3 Diag-Ref + logGap + Exit) ===")
        ds = load_pbcseq(pbc_path)
        tr, _ = ds.train_test_split_by_entity(test_size=0.25, random_state=2026)
        df_b = benchmark_solvers(
            tr,
            model_kwargs=dict(
                n_states=3, family="gamma", transition_type="heterogeneous",
                parameterization="diagonal_reference", include_log_delta_t=True,
                informative_dropout=True, transition_l2_reg=0.2,
                n_init=3, max_iter=200, tol=1e-6, random_state=42,
            ),
        )
        print(df_b[["solver", "penalized_loglik", "n_em_steps", "n_lbfgs_evals", "grad_inf_norm", "elapsed_sec", "speedup_vs_uem"]].to_string(index=False))

    empl_path = os.path.join(args.data_dir, "EmplUK.csv")
    if os.path.exists(empl_path):
        print("\n=== Benchmark 2: UK EmplUK (Gaussian B-spline K=3 Homogeneous) ===")
        ds = load_empluk(empl_path)
        tr, _ = ds.temporal_holdout_split(cutoff_time=1982.0)
        df_b = benchmark_solvers(
            tr,
            model_kwargs=dict(
                n_states=3, family="gaussian", transition_type="homogeneous",
                n_init=3, max_iter=200, tol=1e-6, random_state=42,
            ),
        )
        print(df_b[["solver", "penalized_loglik", "n_em_steps", "n_lbfgs_evals", "grad_inf_norm", "elapsed_sec", "speedup_vs_uem"]].to_string(index=False))


if __name__ == "__main__":
    main()
