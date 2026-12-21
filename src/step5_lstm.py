"""Step 5 - Multi-Output LSTM (M1-M4 primary targets), CPU / lazy windows.

Design (CPU + RAM constrained)
  * Lazy window Dataset: slices 24-hour sequences on the fly from the float32
    feature cache (.npy, memory-mapped); no window tensor is ever materialised.
  * Input at each step: 71 standardised numeric features + 8-dim district
    embedding. Output: 4 targets (p_pv, cloud_cover, et0_h, cdh_hour) at t+1.
  * Training windows: systematic endpoint subsample 1-in-101 over the train
    split (80,724 of 8,151,171 windows), stride coprime with 24 h so every
    hour/season/year is covered. Early stopping on a 1-in-101 val subset.
  * Final predictions are produced for ALL val and test rows (cross-split
    history is prepended for the first 23 rows of val/test) so LSTM rows align
    exactly with MLR/LightGBM/XGBoost in tables 05/06/07.

Writes
  artifacts/models/step5/lstm_multioutput.pt
  artifacts/predictions/step5/{val,test}_lstm.parquet
  artifacts/predictions/step4_metrics.json   (models.lstm merged in)
  results/tables/05,06,07 (rebuilt including LSTM)
  results/tables/05b_lstm_training_history.csv

Run: venv/Scripts/python.exe -u -m src.step5_lstm
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    SEASON_ORDER,
    ensure_dir,
    load_config,
    output_path,
    resolve_path,
    season_id_lookup,
    set_seed,
)
from src.step4_regression import (
    BOUNDS,
    MODEL_NOTES,
    PRIMARY_TARGETS,
    TARGET_MODULE,
    TARGET_SHORT,
    clip_pred,
    eval_block,
    get_feature_cache,
    load_meta,
    load_targets,
    log,
    refresh_tables,
    save_metrics,
    write_prediction_file,
)

N_NUMERIC = 71
DID_COL = 71  # last column of the 72-feature cache is district_id
N_DISTRICTS = 93


class LazyWindowDataset(Dataset):
    """Returns a (L, 71) standardised sequence ending at endpoint g, district id, 4 scaled targets."""

    def __init__(self, X_cur, X_prev, R, R_prev, windows, y_scaled,
                 mean=None, scale=None, L=24):
        self.X_cur = X_cur
        self.X_prev = X_prev
        self.R = int(R)
        self.R_prev = int(R_prev) if R_prev is not None else None
        self.windows = np.asarray(windows, dtype=np.int64)
        self.y = y_scaled  # (n_rows, 4) float32 or None
        self.mean = mean.astype(np.float32)
        self.scale = scale.astype(np.float32)
        self.L = int(L)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        g = int(self.windows[i])
        d = g // self.R
        r = g - d * self.R
        if r >= self.L - 1:
            seq = self.X_cur[g - (self.L - 1): g + 1, :N_NUMERIC]
        else:
            need = self.L - 1 - r
            p0 = d * self.R_prev + (self.R_prev - need)
            prev = self.X_prev[p0:p0 + need, :N_NUMERIC]
            cur = self.X_cur[d * self.R: g + 1, :N_NUMERIC]
            seq = np.concatenate([np.asarray(prev, dtype=np.float32), np.asarray(cur, dtype=np.float32)], axis=0)
        x = (np.ascontiguousarray(seq, dtype=np.float32) - self.mean) / self.scale
        did = int(self.X_cur[g, DID_COL])
        if self.y is None:
            yv = np.zeros(4, dtype=np.float32)
        else:
            yv = np.asarray(self.y[g], dtype=np.float32)
        return torch.from_numpy(x), did, torch.from_numpy(yv)


class LSTMNet(nn.Module):
    def __init__(self, n_numeric: int, emb_dim: int, hidden: int, layers: int, dropout: float, n_out: int):
        super().__init__()
        self.emb = nn.Embedding(N_DISTRICTS, emb_dim)
        self.lstm = nn.LSTM(
            n_numeric + emb_dim, hidden, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, n_out)
        )

    def forward(self, x, did):
        e = self.emb(did).unsqueeze(1).expand(-1, x.size(1), -1)
        z, _ = self.lstm(torch.cat([x, e], dim=-1))
        return self.head(z[:, -1, :])


def verify_split_order(path: Path, n_districts: int = N_DISTRICTS) -> int:
    tbl = pq.read_table(path, columns=["district_id"])
    did = tbl["district_id"].to_numpy(zero_copy_only=False)
    n = len(did)
    if n % n_districts != 0:
        raise ValueError(f"{path}: rows {n} not divisible by {n_districts}")
    R = n // n_districts
    expected = np.repeat(np.arange(n_districts, dtype=np.uint16), R)
    if not np.array_equal(did, expected):
        raise ValueError(f"{path}: rows are not contiguous district-major blocks")
    return R


def predict_all(model, ds: LazyWindowDataset, batch: int, device=None):
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    outs = []
    model.eval()
    with torch.inference_mode():
        for xb, db, _ in loader:
            outs.append(model(xb, db.long()).cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    torch.manual_seed(int(cfg["modeling"]["seed"]))
    n_threads = min(int(cfg["modeling"]["n_jobs"]), 11)
    torch.set_num_threads(n_threads)
    t_start = time.time()

    mcfg = cfg["modeling"]
    L = int(mcfg["lstm_sequence_length"])
    hidden = int(mcfg["lstm_hidden"])
    layers = int(mcfg["lstm_layers"])
    emb_dim = int(mcfg.get("lstm_embedding_dim", 8))
    dropout = float(mcfg.get("lstm_dropout", 0.15))
    batch_train = int(mcfg["lstm_batch_size"])
    batch_infer = int(mcfg.get("lstm_inference_batch_size", 4096))
    max_epochs = int(mcfg.get("lstm_max_epochs", 8))
    patience = int(mcfg.get("lstm_patience", 3))
    stride = int(mcfg.get("lstm_train_stride", 101))
    val_stride = int(mcfg.get("lstm_val_stride", 101))
    lr = float(mcfg.get("lstm_learning_rate", 1e-3))
    wd = float(mcfg.get("lstm_weight_decay", 1e-5))

    manifest = json.load(open(output_path(cfg, "features_manifest"), encoding="utf-8"))
    FEATURES = list(manifest["hourly"]["features"])
    assert len(FEATURES) == 72 and FEATURES[-1] == "district_id"
    scaler = __import__("joblib").load(output_path(cfg, "scaler"))
    mean = np.asarray(scaler.mean_, dtype=np.float32)
    scale = np.asarray(scaler.scale_, dtype=np.float32)

    log(f"[step5] LSTM seq={L} hidden={hidden} layers={layers} emb={emb_dim} batch={batch_train} "
        f"threads={n_threads} max_epochs={max_epochs} train_stride={stride} val_stride={val_stride}")

    hourly_dir = output_path(cfg, "model_matrix_hourly")
    R_train = verify_split_order(hourly_dir / "train.parquet")
    R_val = verify_split_order(hourly_dir / "val.parquet")
    R_test = verify_split_order(hourly_dir / "test.parquet")
    log(f"[step5] rows per district: train={R_train} val={R_val} test={R_test}")

    X_train = get_feature_cache(cfg, "train", FEATURES)
    X_val = get_feature_cache(cfg, "val", FEATURES)
    X_test = get_feature_cache(cfg, "test", FEATURES)
    if X_train.shape != (N_DISTRICTS * R_train, 72):
        raise ValueError("train cache shape mismatch")
    # sanity: district_id column equals block id
    for g in (0, R_train, N_DISTRICTS * R_train - 1):
        if int(X_train[g, DID_COL]) != g // R_train:
            raise ValueError("district_id column does not match district-major blocks")

    # ------------------------------------------------------------ targets
    tgt_raw_train = load_targets(cfg, "train", PRIMARY_TARGETS)
    y_train_raw = np.stack([tgt_raw_train[t] for t in PRIMARY_TARGETS], axis=1).astype(np.float32)  # (n,4)
    t_mean = y_train_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    t_std = y_train_raw.std(axis=0, dtype=np.float64).astype(np.float32)
    t_std = np.maximum(t_std, 1e-6)
    y_train_scaled = ((y_train_raw - t_mean) / t_std).astype(np.float32)
    del tgt_raw_train, y_train_raw
    gc.collect()
    log(f"[step5] target mean={np.round(t_mean, 4).tolist()} std={np.round(t_std, 4).tolist()}")

    y_val_raw_d = load_targets(cfg, "val", PRIMARY_TARGETS)
    y_val_raw = np.stack([y_val_raw_d[t] for t in PRIMARY_TARGETS], axis=1).astype(np.float32)
    y_val_scaled = ((y_val_raw - t_mean) / t_std).astype(np.float32)
    del y_val_raw_d
    y_test_raw_d = load_targets(cfg, "test", PRIMARY_TARGETS)
    y_test_raw = np.stack([y_test_raw_d[t] for t in PRIMARY_TARGETS], axis=1).astype(np.float32)
    y_test_scaled = ((y_test_raw - t_mean) / t_std).astype(np.float32)
    del y_test_raw_d
    gc.collect()

    # ------------------------------------------------------------ windows
    r_train_idx = np.arange(L - 1, R_train, stride, dtype=np.int64)
    g_train = (np.arange(N_DISTRICTS, dtype=np.int64)[:, None] * R_train + r_train_idx[None, :]).ravel()
    r_val_idx = np.arange(0, R_val, val_stride, dtype=np.int64)
    g_val_sub = (np.arange(N_DISTRICTS, dtype=np.int64)[:, None] * R_val + r_val_idx[None, :]).ravel()
    g_val_all = np.arange(N_DISTRICTS * R_val, dtype=np.int64)
    g_test_all = np.arange(N_DISTRICTS * R_test, dtype=np.int64)
    log(f"[step5] windows: train_sub={len(g_train):,} (of {N_DISTRICTS*R_train:,}); "
        f"val_sub={len(g_val_sub):,}; val_all={len(g_val_all):,}; test_all={len(g_test_all):,}")

    train_ds = LazyWindowDataset(X_train, None, R_train, None, g_train, y_train_scaled, mean, scale, L)
    val_sub_ds = LazyWindowDataset(X_val, X_train, R_val, R_train, g_val_sub, y_val_scaled, mean, scale, L)
    val_all_ds = LazyWindowDataset(X_val, X_train, R_val, R_train, g_val_all, y_val_scaled, mean, scale, L)
    test_all_ds = LazyWindowDataset(X_test, X_val, R_test, R_val, g_test_all, y_test_scaled, mean, scale, L)

    train_loader = DataLoader(train_ds, batch_size=batch_train, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_sub_ds, batch_size=batch_infer, shuffle=False, num_workers=0)

    model = LSTMNet(N_NUMERIC, emb_dim, hidden, layers, dropout, len(PRIMARY_TARGETS))
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[step5] LSTM params={n_params:,}")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.MSELoss()

    ckpt_dir = ensure_dir(resolve_path(cfg, cfg["paths"]["models_dir"]) / "step5")
    ckpt_path = ckpt_dir / "lstm_multioutput.pt"

    history = []
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    train_start = time.time()
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        tot, cnt = 0.0, 0
        for xb, db, yb in train_loader:
            opt.zero_grad(set_to_none=True)
            out = model(xb, db.long())
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(yb)
            cnt += len(yb)
        train_loss = tot / max(cnt, 1)
        model.eval()
        vtot, vcnt = 0.0, 0
        with torch.inference_mode():
            for xb, db, yb in val_loader:
                out = model(xb, db.long())
                vtot += float(loss_fn(out, yb).item()) * len(yb)
                vcnt += len(yb)
        val_loss = vtot / max(vcnt, 1)
        ep_sec = time.time() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss_std": round(train_loss, 6),
                "val_loss_std": round(val_loss, 6),
                "val_rmse_std": round(float(np.sqrt(val_loss)), 6),
                "epoch_seconds": round(ep_sec, 1),
            }
        )
        log(f"[step5] epoch {epoch}/{max_epochs}: train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
            f"({ep_sec:.1f}s)")
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"[step5] early stopping at epoch {epoch} (best epoch {best_epoch})")
                break
    training_seconds = time.time() - train_start
    if best_state is not None:
        model.load_state_dict(best_state)
    log(f"[step5] training done in {training_seconds:.1f}s; best epoch={best_epoch} val_loss={best_val:.6f}")

    # ------------------------------------------------------------ persist model
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {
                "n_numeric": N_NUMERIC, "emb_dim": emb_dim, "hidden": hidden, "layers": layers,
                "dropout": dropout, "n_out": len(PRIMARY_TARGETS), "n_districts": N_DISTRICTS,
                "sequence_length": L,
            },
            "target_names": PRIMARY_TARGETS,
            "numeric_features": list(manifest["hourly"]["numeric_features"]),
            "target_mean": t_mean,
            "target_std": t_std,
            "scaler_mean": mean,
            "scaler_scale": scale,
            "best_epoch": best_epoch,
            "history": history,
            "train_stride": stride,
            "val_stride": val_stride,
            "train_windows": int(len(g_train)),
            "val_windows_for_early_stopping": int(len(g_val_sub)),
            "torch_version": torch.__version__,
        },
        ckpt_path,
    )

    # ------------------------------------------------------------ predictions (full val & test)
    t1 = time.time()
    out_val = predict_all(model, val_all_ds, batch_infer)
    log(f"[step5] val predictions done in {time.time() - t1:.1f}s")
    t2 = time.time()
    out_test = predict_all(model, test_all_ds, batch_infer)
    log(f"[step5] test predictions done in {time.time() - t2:.1f}s")
    predict_seconds = time.time() - t1

    pred_val_scaled = out_val.astype(np.float32)
    pred_test_scaled = out_test.astype(np.float32)
    pred_val_raw = pred_val_scaled * t_std[None, :] + t_mean[None, :]
    pred_test_raw = pred_test_scaled * t_std[None, :] + t_mean[None, :]
    for k, target in enumerate(PRIMARY_TARGETS):
        pred_val_raw[:, k] = clip_pred(pred_val_raw[:, k], target)
        pred_test_raw[:, k] = clip_pred(pred_test_raw[:, k], target)

    # ------------------------------------------------------------ metrics + tables merge
    metrics_path = resolve_path(cfg, cfg["paths"]["predictions_dir"]) / "step4_metrics.json"
    metrics = json.load(open(metrics_path, encoding="utf-8"))
    season_lut = season_id_lookup(cfg)
    meta_val = load_meta(cfg, "val", season_lut)
    meta_test = load_meta(cfg, "test", season_lut)
    y_val_true = load_targets(cfg, "val", PRIMARY_TARGETS)
    y_test_true = load_targets(cfg, "test", PRIMARY_TARGETS)

    preds_val = {}
    preds_test = {}
    entry_targets = {}
    for k, target in enumerate(PRIMARY_TARGETS):
        pv = pred_val_raw[:, k].astype(np.float32)
        pt = pred_test_raw[:, k].astype(np.float32)
        preds_val[target] = pv
        preds_test[target] = pt
        entry_targets[target] = {
            "val": eval_block(y_val_true[target], pv, meta_val["season_codes"], target),
            "test": eval_block(y_test_true[target], pt, meta_test["season_codes"], target),
            "train_seconds": round(training_seconds, 2),
            "predict_seconds": round(predict_seconds, 2),
            "best_iteration": None,
            "best_epoch": best_epoch,
            "n_features": 72 + emb_dim,
            "train_rows_used": int(len(g_train)),
            "train_rows_total": int(manifest["hourly"]["rows"]["train"]),
            "train_stride": stride,
            "model_path": str(ckpt_path.relative_to(Path(cfg["_root"]))),
            "params": {
                "sequence_length": L, "hidden": hidden, "layers": layers, "emb_dim": emb_dim,
                "dropout": dropout, "batch_size": batch_train, "lr": lr, "weight_decay": wd,
                "max_epochs": max_epochs, "patience": patience, "windows_per_epoch": int(len(g_train)),
                "threads": n_threads,
            },
            "history": history,
            "notes": (
                f"Multi-output LSTM ({layers}x{hidden}, seq {L}h, district embedding {emb_dim}d); trained on "
                f"1-in-{stride} systematic sequence endpoints ({len(g_train):,} of {manifest['hourly']['rows']['train']:,} "
                f"train rows); early stopping on 1-in-{val_stride} val subset; full val/test inference"
            ),
        }
        log(f"[step5] LSTM {target}: val RMSE={entry_targets[target]['val']['overall']['RMSE']:.4f} "
            f"test RMSE={entry_targets[target]['test']['overall']['RMSE']:.4f} "
            f"R2={entry_targets[target]['test']['overall']['R2']:.4f}")

    models = metrics.setdefault("models", {})
    models["lstm"] = {"targets": entry_targets}
    metrics["updated_at"] = datetime.now().isoformat(timespec="seconds")
    save_metrics(metrics, metrics_path)

    pred_dir = ensure_dir(resolve_path(cfg, cfg["paths"]["predictions_dir"]) / "step5")
    write_prediction_file(pred_dir / "val_lstm.parquet", meta_val, y_val_true, preds_val, PRIMARY_TARGETS)
    write_prediction_file(pred_dir / "test_lstm.parquet", meta_test, y_test_true, preds_test, PRIMARY_TARGETS)
    refresh_tables(metrics, cfg)

    # training history table
    tables_dir = resolve_path(cfg, cfg["paths"]["results_tables_dir"])
    hist_path = tables_dir / "05b_lstm_training_history.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False, encoding="utf-8-sig")

    log(f"[step5] saved model -> {ckpt_path}")
    log(f"[step5] predictions -> {pred_dir}")
    log(f"[step5] history -> {hist_path}")
    log(f"[step5] all done in {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
