"""Frozen (non-adaptive) attackers for obfuscation evaluation (decision D33).

Loads the saved baseline models WITHOUT retraining or refitting anything:

* RF  — ``<rf_ckpt>/<mode>__<kind>.joblib``; input = the 39 summary features (no scaling).
* CNN — ``<cnn_ckpt>/<mode>__<kind>__seed<k>.pt`` (state_dict) with the normalisation statistics
  saved in the matching result JSON (within_session: ``normalisation``; remote_holdout:
  ``normalisation.final_stage``, i.e. the statistics of the model that produced the test
  result). Normalisation is never refitted on transformed data.

Each checkpoint's SHA-256 must equal the value recorded in its result JSON, and the class order
must match. Test rows are selected on the ORIGINAL processed data with the original protocol
(``attackers.random_forest.select_rows``), so every condition is evaluated on the same windows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch

from attackers.cnn1d import build_model
from attackers.random_forest import feature_matrix, select_rows
from attackers.sequence_data import NormStats, apply_norm, sequence_inputs
from traffic.preprocessing import sha256_file


@dataclass
class FrozenRF:
    model: object
    labels: list
    record: dict

    def predict(self, data: dict, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(feature_matrix(data)[rows]))


@dataclass
class FrozenCNN:
    model: torch.nn.Module
    labels: list
    stats: NormStats
    seed: int
    record: dict

    def predict(self, data: dict, rows: np.ndarray, batch_size: int = 256) -> np.ndarray:
        x_raw, mask = sequence_inputs({"sequence_X": data["sequence_X"][rows],
                                       "sequence_mask": data["sequence_mask"][rows]})
        xn = torch.as_tensor(apply_norm(x_raw, mask, self.stats))
        mt = torch.as_tensor(mask)
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(xn), batch_size):
                out.append(self.model(xn[i:i + batch_size], mt[i:i + batch_size]).argmax(dim=1))
        idx = torch.cat(out).numpy() if out else np.zeros(0, dtype="i8")
        return np.asarray(self.labels)[idx]


def _verify_checkpoint(path: Path, record: dict) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != record["model_sha256"]:
        raise RuntimeError(f"checkpoint {path} does not match the SHA-256 in its result record")


def load_rf(results_dir: Path, ckpt_dir: Path, mode: str, kind: str) -> FrozenRF:
    rec = json.loads((Path(results_dir) / f"{mode}__{kind}.json").read_text(encoding="utf-8"))
    path = Path(ckpt_dir) / f"{mode}__{kind}.joblib"
    _verify_checkpoint(path, rec)
    model = joblib.load(path)
    if list(model.classes_) != rec["labels"]:
        raise RuntimeError("RF class order differs from its result record")
    return FrozenRF(model, rec["labels"], rec)


def load_cnn(results_dir: Path, ckpt_dir: Path, mode: str, kind: str, seed: int,
             model_cfg: dict) -> FrozenCNN:
    stem = f"{mode}__{kind}__seed{seed}"
    rec = json.loads((Path(results_dir) / f"{stem}.json").read_text(encoding="utf-8"))
    path = Path(ckpt_dir) / f"{stem}.pt"
    _verify_checkpoint(path, rec)
    ns = rec["normalisation"] if mode == "within_session" else rec["normalisation"]["final_stage"]
    stats = NormStats(tuple(ns["mean"]), tuple(ns["std"]), int(ns["n_real_positions"]))
    model = build_model(len(rec["labels"]), model_cfg)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return FrozenCNN(model, rec["labels"], stats, int(seed), rec)


def original_test_rows(original_data: dict, mode: str, kind: str,
                       exclude_empty: bool = True) -> tuple[np.ndarray, list]:
    """Test-row mask and class list of the original protocol (computed on the ORIGINAL data)."""
    sel = select_rows(original_data, mode, kind, exclude_empty)
    return sel["masks"]["test"], sel["labels"]
