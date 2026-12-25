"""
Data structures for unbalanced longitudinal panel datasets and contiguous
flat-memory packing (FlatPanelData) for Numba / BLAS vectorized inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class PanelSequence:
    """Single longitudinal entity sequence observed over T_i >= 1 periods."""

    entity_id: Any
    y: np.ndarray
    X: np.ndarray
    X_trans: Optional[np.ndarray] = None
    W_init: Optional[np.ndarray] = None
    Z_dropout: Optional[np.ndarray] = None
    dropout: Optional[np.ndarray] = None
    exposure: Optional[np.ndarray] = None
    offset: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None
    trials: Optional[np.ndarray] = None
    time: Optional[np.ndarray] = None
    states: Optional[np.ndarray] = None
    delta_t: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.y = np.asarray(self.y, dtype=np.float64).reshape(-1)
        self.X = np.asarray(self.X, dtype=np.float64)
        if self.X.ndim == 1:
            self.X = self.X[:, None]

        T_i = self.y.shape[0]
        if T_i == 0:
            raise ValueError(f"Entity {self.entity_id}: T_i must be >= 1.")
        if self.X.shape[0] != T_i:
            raise ValueError(f"Entity {self.entity_id}: X rows != len(y).")
        if np.any(~np.isfinite(self.y)) or np.any(~np.isfinite(self.X)):
            raise ValueError(f"Entity {self.entity_id}: NaN or Inf in y or X.")

        if self.X_trans is not None:
            self.X_trans = np.asarray(self.X_trans, dtype=np.float64)
            if self.X_trans.ndim == 1:
                self.X_trans = self.X_trans[:, None]
            if self.X_trans.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: X_trans length mismatch.")

        if self.W_init is not None:
            self.W_init = np.asarray(self.W_init, dtype=np.float64).reshape(-1)

        if self.Z_dropout is not None:
            self.Z_dropout = np.asarray(self.Z_dropout, dtype=np.float64)
            if self.Z_dropout.ndim == 1:
                self.Z_dropout = self.Z_dropout[:, None]
            if self.Z_dropout.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: Z_dropout length mismatch.")

        if self.dropout is not None:
            self.dropout = np.asarray(self.dropout, dtype=np.float64).reshape(-1)
            if self.dropout.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: dropout length mismatch.")

        if self.exposure is not None:
            self.exposure = np.asarray(self.exposure, dtype=np.float64).reshape(-1)
            if self.exposure.shape[0] != T_i or np.any(self.exposure <= 0):
                raise ValueError(f"Entity {self.entity_id}: exposure must be positive.")

        if self.offset is not None:
            self.offset = np.asarray(self.offset, dtype=np.float64).reshape(-1)
            if self.offset.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: offset length mismatch.")
        elif self.exposure is not None:
            self.offset = np.log(self.exposure)
        else:
            self.offset = np.zeros(T_i, dtype=np.float64)

        if self.weights is not None:
            self.weights = np.asarray(self.weights, dtype=np.float64).reshape(-1)
            if self.weights.shape[0] != T_i or np.any(self.weights < 0):
                raise ValueError(f"Entity {self.entity_id}: weights must be >= 0.")
        else:
            self.weights = np.ones(T_i, dtype=np.float64)

        if self.trials is not None:
            self.trials = np.asarray(self.trials, dtype=np.float64).reshape(-1)
            if self.trials.shape[0] != T_i or np.any(self.trials <= 0):
                raise ValueError(f"Entity {self.entity_id}: trials must be > 0.")
        else:
            self.trials = np.ones(T_i, dtype=np.float64)

        if self.time is not None:
            self.time = np.asarray(self.time, dtype=np.float64).reshape(-1)
            if self.time.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: time length mismatch.")
            if T_i > 1 and np.any(np.diff(self.time) <= 0):
                raise ValueError(f"Entity {self.entity_id}: time must be strictly increasing.")
            self.delta_t = np.diff(self.time) if T_i > 1 else np.empty(0, dtype=np.float64)
        else:
            self.time = np.arange(T_i, dtype=np.float64)
            self.delta_t = np.ones(max(T_i - 1, 0), dtype=np.float64)

        if self.states is not None:
            self.states = np.asarray(self.states, dtype=np.int64).reshape(-1)
            if self.states.shape[0] != T_i:
                raise ValueError(f"Entity {self.entity_id}: states length mismatch.")

    @property
    def length(self) -> int:
        return int(self.y.shape[0])

    def slice_by_time(self, mask: np.ndarray) -> Optional["PanelSequence"]:
        if not np.any(mask):
            return None
        return PanelSequence(
            entity_id=self.entity_id,
            y=self.y[mask],
            X=self.X[mask],
            X_trans=None if self.X_trans is None else self.X_trans[mask],
            W_init=None if self.W_init is None else self.W_init.copy(),
            Z_dropout=None if self.Z_dropout is None else self.Z_dropout[mask],
            dropout=None if self.dropout is None else self.dropout[mask],
            exposure=None if self.exposure is None else self.exposure[mask],
            offset=self.offset[mask],
            weights=self.weights[mask],
            trials=self.trials[mask],
            time=self.time[mask],
            states=None if self.states is None else self.states[mask],
        )


class PanelDataset:
    """Collection of variable-length PanelSequence objects."""

    def __init__(
        self,
        sequences: Sequence[PanelSequence],
        feature_names_emit: Optional[List[str]] = None,
        feature_names_trans: Optional[List[str]] = None,
        feature_names_init: Optional[List[str]] = None,
        feature_names_dropout: Optional[List[str]] = None,
    ) -> None:
        if len(sequences) == 0:
            raise ValueError("PanelDataset requires at least one PanelSequence.")
        self.sequences: List[PanelSequence] = list(sequences)
        self._validate_dimensions()

        p_emit = self.sequences[0].X.shape[1]
        self.feature_names_emit = feature_names_emit or [f"x_{j}" for j in range(p_emit)]
        self.feature_names_trans = feature_names_trans
        self.feature_names_init = feature_names_init
        self.feature_names_dropout = feature_names_dropout

    def _validate_dimensions(self) -> None:
        p_emit = self.sequences[0].X.shape[1]
        has_trans = self.sequences[0].X_trans is not None
        p_trans = self.sequences[0].X_trans.shape[1] if has_trans else None
        has_init = self.sequences[0].W_init is not None
        p_init = self.sequences[0].W_init.shape[0] if has_init else None
        has_drop = self.sequences[0].dropout is not None

        for seq in self.sequences:
            if seq.X.shape[1] != p_emit:
                raise ValueError("Inconsistent X column count across sequences.")
            if (seq.X_trans is not None) != has_trans:
                raise ValueError("Inconsistent presence of X_trans across sequences.")
            if has_trans and seq.X_trans.shape[1] != p_trans:
                raise ValueError("Inconsistent X_trans column count across sequences.")
            if (seq.W_init is not None) != has_init:
                raise ValueError("Inconsistent presence of W_init across sequences.")
            if has_init and seq.W_init.shape[0] != p_init:
                raise ValueError("Inconsistent W_init dimension across sequences.")
            if (seq.dropout is not None) != has_drop:
                raise ValueError("Inconsistent presence of dropout across sequences.")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> PanelSequence:
        return self.sequences[idx]

    def __iter__(self) -> Iterator[PanelSequence]:
        return iter(self.sequences)

    @property
    def n_entities(self) -> int:
        return len(self.sequences)

    @property
    def n_obs(self) -> int:
        return int(sum(seq.length for seq in self.sequences))

    @property
    def n_transitions(self) -> int:
        return int(sum(max(seq.length - 1, 0) for seq in self.sequences))

    @property
    def lengths(self) -> np.ndarray:
        return np.array([seq.length for seq in self.sequences], dtype=np.int64)

    def stacked_emission_arrays(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y = np.concatenate([s.y for s in self.sequences])
        X = np.vstack([s.X for s in self.sequences])
        offset = np.concatenate([s.offset for s in self.sequences])
        weights = np.concatenate([s.weights for s in self.sequences])
        trials = np.concatenate([s.trials for s in self.sequences])
        return y, X, offset, weights, trials

    def summary(self) -> Dict[str, Any]:
        lens = self.lengths
        return {
            "n_entities": self.n_entities,
            "n_obs": self.n_obs,
            "n_transitions": self.n_transitions,
            "T_min": int(lens.min()),
            "T_median": float(np.median(lens)),
            "T_mean": float(lens.mean()),
            "T_max": int(lens.max()),
            "n_single_obs_entities": int(np.sum(lens == 1)),
            "is_balanced": bool(np.all(lens == lens[0])),
        }

    def train_test_split_by_entity(
        self, test_size: float = 0.2, random_state: Optional[int] = 42
    ) -> Tuple["PanelDataset", "PanelDataset"]:
        if not (0.0 < test_size < 1.0):
            raise ValueError("test_size must be strictly between 0 and 1.")
        rng = np.random.default_rng(random_state)
        indices = np.arange(self.n_entities)
        rng.shuffle(indices)
        n_test = max(1, int(round(self.n_entities * test_size)))
        test_idx = set(indices[:n_test].tolist())

        train_seqs = [s for i, s in enumerate(self.sequences) if i not in test_idx]
        test_seqs = [s for i, s in enumerate(self.sequences) if i in test_idx]
        return (
            PanelDataset(
                train_seqs,
                self.feature_names_emit,
                self.feature_names_trans,
                self.feature_names_init,
                self.feature_names_dropout,
            ),
            PanelDataset(
                test_seqs,
                self.feature_names_emit,
                self.feature_names_trans,
                self.feature_names_init,
                self.feature_names_dropout,
            ),
        )

    def temporal_holdout_split(
        self, cutoff_time: float
    ) -> Tuple["PanelDataset", "PanelDataset"]:
        train_seqs: List[PanelSequence] = []
        test_seqs: List[PanelSequence] = []
        for seq in self.sequences:
            tr = seq.slice_by_time(seq.time <= cutoff_time)
            te = seq.slice_by_time(seq.time > cutoff_time)
            if tr is not None:
                train_seqs.append(tr)
            if te is not None:
                test_seqs.append(te)
        return (
            PanelDataset(
                train_seqs,
                self.feature_names_emit,
                self.feature_names_trans,
                self.feature_names_init,
                self.feature_names_dropout,
            ),
            PanelDataset(
                test_seqs,
                self.feature_names_emit,
                self.feature_names_trans,
                self.feature_names_init,
                self.feature_names_dropout,
            ),
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        id_col: str,
        time_col: str,
        y_col: str,
        emit_cols: List[str],
        trans_cols: Optional[List[str]] = None,
        init_cols: Optional[List[str]] = None,
        dropout_col: Optional[str] = None,
        dropout_cov_cols: Optional[List[str]] = None,
        exposure_col: Optional[str] = None,
        offset_col: Optional[str] = None,
        weight_col: Optional[str] = None,
        trials_col: Optional[str] = None,
        state_col: Optional[str] = None,
        add_intercept_emit: bool = True,
        add_intercept_init: bool = True,
        add_intercept_dropout: bool = True,
    ) -> "PanelDataset":
        df_sorted = df.sort_values([id_col, time_col], kind="mergesort")
        sequences: List[PanelSequence] = []

        emit_names = (["intercept"] if add_intercept_emit else []) + list(emit_cols)
        trans_names = list(trans_cols) if trans_cols is not None else None
        init_names = (
            (["intercept"] if add_intercept_init else []) + list(init_cols)
            if init_cols is not None
            else None
        )
        drop_names = (
            (["intercept"] if add_intercept_dropout else []) + list(dropout_cov_cols)
            if dropout_cov_cols is not None
            else None
        )

        for entity_id, grp in df_sorted.groupby(id_col, sort=False):
            T_i = len(grp)
            y = grp[y_col].to_numpy(dtype=np.float64)
            X_emit = (
                grp[emit_cols].to_numpy(dtype=np.float64)
                if emit_cols
                else np.empty((T_i, 0), dtype=np.float64)
            )
            if add_intercept_emit:
                X_emit = np.column_stack([np.ones(T_i, dtype=np.float64), X_emit])

            X_trans = (
                grp[trans_cols].to_numpy(dtype=np.float64)
                if trans_cols is not None
                else None
            )
            W_init = None
            if init_cols is not None:
                w_vals = grp[init_cols].iloc[0].to_numpy(dtype=np.float64)
                W_init = np.concatenate([[1.0], w_vals]) if add_intercept_init else w_vals

            Z_dropout = None
            if dropout_cov_cols is not None:
                z_vals = grp[dropout_cov_cols].to_numpy(dtype=np.float64)
                Z_dropout = (
                    np.column_stack([np.ones(T_i, dtype=np.float64), z_vals])
                    if add_intercept_dropout
                    else z_vals
                )

            dropout = (
                grp[dropout_col].to_numpy(dtype=np.float64)
                if dropout_col is not None
                else None
            )
            exposure = (
                grp[exposure_col].to_numpy(dtype=np.float64)
                if exposure_col is not None
                else None
            )
            offset = (
                grp[offset_col].to_numpy(dtype=np.float64)
                if offset_col is not None
                else None
            )
            weights = (
                grp[weight_col].to_numpy(dtype=np.float64)
                if weight_col is not None
                else None
            )
            trials = (
                grp[trials_col].to_numpy(dtype=np.float64)
                if trials_col is not None
                else None
            )
            time = grp[time_col].to_numpy(dtype=np.float64)
            states = (
                grp[state_col].to_numpy(dtype=np.int64)
                if state_col is not None
                else None
            )

            sequences.append(
                PanelSequence(
                    entity_id=entity_id,
                    y=y,
                    X=X_emit,
                    X_trans=X_trans,
                    W_init=W_init,
                    Z_dropout=Z_dropout,
                    dropout=dropout,
                    exposure=exposure,
                    offset=offset,
                    weights=weights,
                    trials=trials,
                    time=time,
                    states=states,
                )
            )

        return cls(
            sequences=sequences,
            feature_names_emit=emit_names,
            feature_names_trans=trans_names,
            feature_names_init=init_names,
            feature_names_dropout=drop_names,
        )


def resolve_ar_transform(
    transform: Union[str, Callable[[np.ndarray], np.ndarray]]
) -> Callable[[np.ndarray], np.ndarray]:
    if callable(transform):
        return transform
    key = transform.strip().lower()
    if key == "identity":
        return lambda y_prev: y_prev
    if key == "log1p":
        return lambda y_prev: np.log1p(np.maximum(y_prev, 0.0))
    if key == "indicator":
        return lambda y_prev: (y_prev > 0.0).astype(np.float64)
    raise ValueError("ar_transform must be 'identity', 'log1p', 'indicator', or callable.")


@dataclass
class FlatPanelData:
    """
    Contiguous CSR-like flat representation of an unbalanced PanelDataset.
    Eliminates per-entity Python loops during E-step, M-step, and L-BFGS-B
    gradient evaluations.
    """

    M: int
    N: int
    N_tr: int
    obs_offsets: np.ndarray      # int64 (M + 1,)
    trans_offsets: np.ndarray    # int64 (M + 1,)
    y: np.ndarray                # float64 (N,)
    X: np.ndarray                # float64 (N, p_emit)
    offset: np.ndarray           # float64 (N,)
    weights: np.ndarray          # float64 (N,)
    trials: np.ndarray           # float64 (N,)
    W_init: np.ndarray           # float64 (M, p_init)
    Z_trans: np.ndarray          # float64 (N_tr, p_z)
    delta_t: np.ndarray          # float64 (N_tr,)
    U_drop: Optional[np.ndarray] # float64 (N, p_drop) or None
    dropout: Optional[np.ndarray]# float64 (N,) or None
    feature_names_emit: List[str]
    feature_names_trans: List[str]
    feature_names_init: List[str]
    feature_names_dropout: List[str]

    @classmethod
    def from_panel_dataset(
        cls,
        dataset: PanelDataset,
        transition_type: str = "homogeneous",
        include_covariates_trans: bool = True,
        include_log_delta_t: bool = False,
        ar_transform: Union[str, Callable[[np.ndarray], np.ndarray]] = "identity",
        informative_dropout: bool = False,
    ) -> "FlatPanelData":
        seqs = dataset.sequences
        M = len(seqs)
        lengths = np.array([s.length for s in seqs], dtype=np.int64)
        trans_lengths = np.maximum(lengths - 1, 0)

        obs_offsets = np.zeros(M + 1, dtype=np.int64)
        np.cumsum(lengths, out=obs_offsets[1:])
        N = int(obs_offsets[-1])

        trans_offsets = np.zeros(M + 1, dtype=np.int64)
        np.cumsum(trans_lengths, out=trans_offsets[1:])
        N_tr = int(trans_offsets[-1])

        y = np.ascontiguousarray(np.concatenate([s.y for s in seqs]), dtype=np.float64)
        X = np.ascontiguousarray(np.vstack([s.X for s in seqs]), dtype=np.float64)
        offset = np.ascontiguousarray(
            np.concatenate([s.offset for s in seqs]), dtype=np.float64
        )
        weights = np.ascontiguousarray(
            np.concatenate([s.weights for s in seqs]), dtype=np.float64
        )
        trials = np.ascontiguousarray(
            np.concatenate([s.trials for s in seqs]), dtype=np.float64
        )

        if seqs[0].W_init is not None:
            W_init = np.ascontiguousarray(
                np.vstack([s.W_init for s in seqs]), dtype=np.float64
            )
            init_names = (
                list(dataset.feature_names_init)
                if dataset.feature_names_init is not None
                else [f"w_{j}" for j in range(W_init.shape[1])]
            )
        else:
            W_init = np.ascontiguousarray(
                np.vstack([s.X[0] for s in seqs]), dtype=np.float64
            )
            init_names = list(dataset.feature_names_emit)

        delta_t = (
            np.ascontiguousarray(
                np.concatenate([s.delta_t for s in seqs if s.length > 1]),
                dtype=np.float64,
            )
            if N_tr > 0
            else np.empty(0, dtype=np.float64)
        )

        trans_names: List[str] = []
        if transition_type == "homogeneous":
            Z_trans = np.empty((N_tr, 0), dtype=np.float64)
        else:
            is_ar = transition_type == "autoregressive"
            ar_fn = resolve_ar_transform(ar_transform) if is_ar else None

            z_parts_all: List[np.ndarray] = []
            if include_covariates_trans:
                if seqs[0].X_trans is not None:
                    if N_tr > 0:
                        z_parts_all.append(
                            np.vstack([s.X_trans[1:] for s in seqs if s.length > 1])
                        )
                    if dataset.feature_names_trans is not None:
                        trans_names.extend(dataset.feature_names_trans)
                    else:
                        trans_names.extend(
                            [f"z_{j}" for j in range(seqs[0].X_trans.shape[1])]
                        )
                elif seqs[0].X.shape[1] > 1:
                    if N_tr > 0:
                        z_parts_all.append(
                            np.vstack([s.X[1:, 1:] for s in seqs if s.length > 1])
                        )
                    trans_names.extend(dataset.feature_names_emit[1:])

            if is_ar and ar_fn is not None:
                if N_tr > 0:
                    ar_col = np.vstack(
                        [
                            np.asarray(ar_fn(s.y[:-1]), dtype=np.float64).reshape(
                                s.length - 1, -1
                            )
                            for s in seqs
                            if s.length > 1
                        ]
                    )
                    z_parts_all.append(ar_col)
                ar_name = (
                    ar_transform if isinstance(ar_transform, str) else "custom_ar"
                )
                trans_names.append(f"h_y_lag1({ar_name})")

            if include_log_delta_t:
                if N_tr > 0:
                    z_parts_all.append(np.log(np.maximum(delta_t, 1e-12))[:, None])
                trans_names.append("log_delta_t")

            if z_parts_all and N_tr > 0:
                Z_trans = np.ascontiguousarray(
                    np.hstack(z_parts_all), dtype=np.float64
                )
            else:
                Z_trans = np.empty((N_tr, len(trans_names)), dtype=np.float64)

        U_drop: Optional[np.ndarray] = None
        dropout_arr: Optional[np.ndarray] = None
        drop_names: List[str] = []

        if informative_dropout:
            if seqs[0].dropout is not None:
                dropout_arr = np.ascontiguousarray(
                    np.concatenate([s.dropout for s in seqs]), dtype=np.float64
                )
            raw_u0 = seqs[0].Z_dropout
            if raw_u0 is None:
                U_drop = np.ones((N, 1), dtype=np.float64)
                drop_names = ["intercept"]
            else:
                U_raw = np.vstack([s.Z_dropout for s in seqs]).astype(np.float64)
                has_const = U_raw.shape[1] > 0 and bool(np.allclose(U_raw[:, 0], 1.0))
                if not has_const:
                    U_drop = np.ascontiguousarray(
                        np.column_stack([np.ones(N, dtype=np.float64), U_raw])
                    )
                    raw_names = (
                        list(dataset.feature_names_dropout)
                        if dataset.feature_names_dropout is not None
                        else [f"u_{j}" for j in range(U_raw.shape[1])]
                    )
                    drop_names = (
                        raw_names
                        if len(raw_names) == U_drop.shape[1]
                        else ["intercept"] + raw_names
                    )
                else:
                    U_drop = np.ascontiguousarray(U_raw)
                    drop_names = (
                        list(dataset.feature_names_dropout)
                        if dataset.feature_names_dropout is not None
                        and len(dataset.feature_names_dropout) == U_drop.shape[1]
                        else ["intercept"]
                        + [f"u_{j}" for j in range(1, U_drop.shape[1])]
                    )

        return cls(
            M=M,
            N=N,
            N_tr=N_tr,
            obs_offsets=obs_offsets,
            trans_offsets=trans_offsets,
            y=y,
            X=X,
            offset=offset,
            weights=weights,
            trials=trials,
            W_init=W_init,
            Z_trans=Z_trans,
            delta_t=delta_t,
            U_drop=U_drop,
            dropout=dropout_arr,
            feature_names_emit=list(dataset.feature_names_emit),
            feature_names_trans=trans_names,
            feature_names_init=init_names,
            feature_names_dropout=drop_names,
        )
