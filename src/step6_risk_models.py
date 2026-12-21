"""Step 6 - Module 5 risk models: XGBoost 3-class clearness classifier + Isolation Forest.

Daily day-ahead matrices (features from day d, target of day d+1):
  target_kt_class : 0=Cloudy (<0.35), 1=Partly (0.35-0.65), 2=Clear (>=0.65)
  features        : 20 daily features from manifest['daily']['features']

Models (trained on train split 2015-2024 only, early stopping on val 2025):
  * XGBoost multi:softprob, balanced class sample weights, early stopping mlogloss
  * IsolationForest on standardised daily features, contamination 0.01 (fit on train)

Writes
  artifacts/models/step6/{xgb_kt_classifier.json, daily_scaler.joblib, iforest.joblib}
  artifacts/predictions/step6_metrics.json
  artifacts/predictions/step6_daily_predictions.parquet   (val + test rows with probs/anomaly)
  results/tables/08_classification_metrics.csv
  results/tables/09_confusion_matrix.csv
  results/tables/10_confusion_matrix_normalized.csv
  results/tables/11_anomaly_summary.csv
  results/tables/12_top_anomalies.csv

Run: venv/Scripts/python.exe -u -m src.step6_risk_models
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    SEASON_ORDER,
    SPLIT_ORDER,
    ensure_dir,
    ensure_parent,
    load_config,
    output_path,
    resolve_path,
    season_id_lookup,
    set_seed,
)
from src.common.io_parquet import write_table_atomic
from src.step4_regression import log

CLASS_NAMES = ["Cloudy", "Partly", "Clear"]
SPLIT_INDEX = {s: i for i, s in enumerate(SPLIT_ORDER)}


def classification_block(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = probs.argmax(axis=1)
    labels = [0, 1, 2]
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    try:
        ll = float(log_loss(y_true, np.clip(probs, 1e-9, 1.0), labels=labels))
    except Exception:
        ll = float("nan")
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])
        }
    return {
        "n": int(len(y_true)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "log_loss": ll,
        "per_class": per_class,
        "confusion_counts": cm.tolist(),
        "confusion_normalized": cm_norm.tolist(),
        "class_counts": {CLASS_NAMES[i]: int((y_true == i).sum()) for i in range(3)},
    }


def main() -> int:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    t0 = time.time()
    manifest = json.load(open(output_path(cfg, "features_manifest"), encoding="utf-8"))
    daily_features = list(manifest["daily"]["features"])
    if len(daily_features) != 20:
        raise ValueError(f"expected 20 daily features, got {len(daily_features)}")
    n_jobs = min(int(cfg["modeling"]["n_jobs"]), 11)
    seed = int(cfg["modeling"]["seed"])

    tables_dir = resolve_path(cfg, cfg["paths"]["results_tables_dir"])
    ensure_dir(tables_dir)
    model_dir = ensure_dir(resolve_path(cfg, cfg["paths"]["models_dir"]) / "step6")
    pred_dir = ensure_dir(resolve_path(cfg, cfg["paths"]["predictions_dir"]))

    daily = pq.read_table(output_path(cfg, "model_matrix_daily")).to_pandas()
    log(f"[step6] daily matrix rows={len(daily)} features={len(daily_features)}")
    loc = pq.read_table(output_path(cfg, "location_master")).to_pandas().set_index("district_id")

    split = daily["split"].astype(str).to_numpy()
    X = daily[daily_features].to_numpy(dtype=np.float32)
    y = daily["target_kt_class"].to_numpy(dtype=np.int64)
    districts = daily["district_id"].to_numpy(dtype=np.int64)
    split_code = np.array([SPLIT_INDEX[s] for s in split], dtype=np.int8)
    month = pd.DatetimeIndex(daily["target_date"].to_numpy()).month.to_numpy(np.int8)
    season_lut = season_id_lookup(cfg)
    season_codes = season_lut[month].astype(np.int8)
    year = pd.DatetimeIndex(daily["target_date"].to_numpy()).year.to_numpy(np.int16)

    m_tr = split == "train"
    m_va = split == "val"
    m_te = split == "test"
    X_tr, y_tr = X[m_tr], y[m_tr]
    X_va, y_va = X[m_va], y[m_va]
    X_te, y_te = X[m_te], y[m_te]
    log(f"[step6] split rows: train={m_tr.sum()} val={m_va.sum()} test={m_te.sum()}")
    log(f"[step6] class counts train={np.bincount(y_tr, minlength=3).tolist()} "
        f"val={np.bincount(y_va, minlength=3).tolist()} test={np.bincount(y_te, minlength=3).tolist()}")

    # ------------------------------------------------------------ XGBoost classifier
    import xgboost as xgb

    counts = np.bincount(y_tr, minlength=3).astype(np.float64)
    class_w = len(y_tr) / (3.0 * np.maximum(counts, 1.0))
    w_tr = class_w[y_tr].astype(np.float32)
    log(f"[step6] balanced class weights: {np.round(class_w, 4).tolist()}")
    dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr, feature_names=daily_features, nthread=n_jobs)
    dva = xgb.DMatrix(X_va, label=y_va, feature_names=daily_features, nthread=n_jobs)
    dte = xgb.DMatrix(X_te, label=y_te, feature_names=daily_features, nthread=n_jobs)
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "max_depth": 6,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.9,
        "min_child_weight": 10,
        "reg_lambda": 1.0,
        "nthread": n_jobs,
        "seed": seed,
    }
    log(f"[step6] XGBoost classifier params={params} rounds=600 early=40")
    t1 = time.time()
    evals_result = {}
    booster = xgb.train(
        params, dtr, num_boost_round=600, evals=[(dva, "val")], early_stopping_rounds=40,
        verbose_eval=50, evals_result=evals_result,
    )
    best_iter = int(booster.best_iteration)
    train_seconds = time.time() - t1
    prob_va = booster.predict(dva, iteration_range=(0, best_iter + 1)).astype(np.float64)
    prob_te = booster.predict(dte, iteration_range=(0, best_iter + 1)).astype(np.float64)
    prob_va = prob_va / prob_va.sum(axis=1, keepdims=True)
    prob_te = prob_te / prob_te.sum(axis=1, keepdims=True)
    model_path = model_dir / "xgb_kt_classifier.json"
    booster.save_model(str(model_path))
    clf_va = classification_block(y_va, prob_va)
    clf_te = classification_block(y_te, prob_te)
    log(f"[step6] classifier best_iter={best_iter} train={train_seconds:.1f}s "
        f"val acc={clf_va['accuracy']:.4f} macroF1={clf_va['macro_f1']:.4f} | "
        f"test acc={clf_te['accuracy']:.4f} macroF1={clf_te['macro_f1']:.4f}")

    rows08 = []
    rows09 = []
    rows10 = []
    for split_name, blk in (("val", clf_va), ("test", clf_te)):
        row = {
            "model": "xgb_classifier",
            "split": split_name,
            "n": blk["n"],
            "accuracy": round(blk["accuracy"], 6),
            "macro_f1": round(blk["macro_f1"], 6),
            "weighted_f1": round(blk["weighted_f1"], 6),
            "log_loss": round(blk["log_loss"], 6),
        }
        for name in CLASS_NAMES:
            pc = blk["per_class"][name]
            row[f"precision_{name.lower()}"] = round(pc["precision"], 6)
            row[f"recall_{name.lower()}"] = round(pc["recall"], 6)
            row[f"f1_{name.lower()}"] = round(pc["f1"], 6)
            row[f"support_{name.lower()}"] = pc["support"]
        row["best_iteration"] = best_iter
        row["notes"] = ("XGBoost multi:softprob; balanced class sample weights; day-ahead daily features "
                        "(features of day d -> class of day d+1); early stopping on val mlogloss")
        rows08.append(row)
        for i, name in enumerate(CLASS_NAMES):
            rows09.append({"model": "xgb_classifier", "split": split_name, "true_class": name,
                           "pred_Cloudy": int(blk["confusion_counts"][i][0]),
                           "pred_Partly": int(blk["confusion_counts"][i][1]),
                           "pred_Clear": int(blk["confusion_counts"][i][2])})
            rows10.append({"model": "xgb_classifier", "split": split_name, "true_class": name,
                           "pred_Cloudy": round(blk["confusion_normalized"][i][0], 6),
                           "pred_Partly": round(blk["confusion_normalized"][i][1], 6),
                           "pred_Clear": round(blk["confusion_normalized"][i][2], 6)})
    pd.DataFrame(rows08).to_csv(tables_dir / "08_classification_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows09).to_csv(tables_dir / "09_confusion_matrix.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows10).to_csv(tables_dir / "10_confusion_matrix_normalized.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ Isolation Forest
    contamination = float(cfg["risk"]["anomaly_contamination"])
    dsc = StandardScaler()
    Xs_tr = dsc.fit_transform(X_tr.astype(np.float64)).astype(np.float32)
    Xs_va = dsc.transform(X_va.astype(np.float64)).astype(np.float32)
    Xs_te = dsc.transform(X_te.astype(np.float64)).astype(np.float32)
    iso = IsolationForest(
        n_estimators=200, max_samples=0.5, contamination=contamination,
        random_state=int(cfg["risk"].get("anomaly_random_state", 42)), n_jobs=n_jobs,
    )
    t2 = time.time()
    iso.fit(Xs_tr)
    iso_seconds = time.time() - t2
    log(f"[step6] IsolationForest fit in {iso_seconds:.1f}s")

    def iso_out(Xs):
        raw = -iso.score_samples(Xs)          # higher = more anomalous
        flag = iso.predict(Xs) == -1
        return raw.astype(np.float32), flag.astype(np.int8)

    score_tr, flag_tr = iso_out(Xs_tr)
    score_va, flag_va = iso_out(Xs_va)
    score_te, flag_te = iso_out(Xs_te)
    joblib.dump({"scaler": dsc, "model": iso, "features": daily_features, "contamination": contamination},
                model_dir / "iforest.joblib")

    log(f"[step6] flag rate: train={flag_tr.mean():.4f} val={flag_va.mean():.4f} test={flag_te.mean():.4f}")

    def anomaly_summary_rows(split_name, scores, flags, dates, dist_ids, yr):
        rows = []
        n = len(flags)
        rows.append({"model": "IsolationForest", "split": split_name, "group_type": "overall",
                     "group_value": "all", "n_rows": int(n), "n_flagged": int(flags.sum()),
                     "flagged_pct": round(100.0 * float(flags.mean()), 4),
                     "mean_anomaly_score": round(float(scores.mean()), 6)})
        mon = pd.DatetimeIndex(dates).month.to_numpy()
        for m in range(1, 13):
            mm = mon == m
            if mm.any():
                rows.append({"model": "IsolationForest", "split": split_name, "group_type": "month",
                             "group_value": f"{m:02d}", "n_rows": int(mm.sum()),
                             "n_flagged": int(flags[mm].sum()),
                             "flagged_pct": round(100.0 * float(flags[mm].mean()), 4),
                             "mean_anomaly_score": round(float(scores[mm].mean()), 6)})
        for d in np.unique(dist_ids):
            dm = dist_ids == d
            name = f"{loc.loc[d, 'province']}: {loc.loc[d, 'district']}"
            rows.append({"model": "IsolationForest", "split": split_name, "group_type": "district",
                         "group_value": name, "n_rows": int(dm.sum()), "n_flagged": int(flags[dm].sum()),
                         "flagged_pct": round(100.0 * float(flags[dm].mean()), 4),
                         "mean_anomaly_score": round(float(scores[dm].mean()), 6)})
        for yv in np.unique(yr):
            ym = yr == yv
            rows.append({"model": "IsolationForest", "split": split_name, "group_type": "year",
                         "group_value": str(int(yv)), "n_rows": int(ym.sum()),
                         "n_flagged": int(flags[ym].sum()),
                         "flagged_pct": round(100.0 * float(flags[ym].mean()), 4),
                         "mean_anomaly_score": round(float(scores[ym].mean()), 6)})
        return rows

    dates_all = daily["target_date"].to_numpy()
    rows11 = []
    rows11 += anomaly_summary_rows("train", score_tr, flag_tr, dates_all[m_tr], districts[m_tr], year[m_tr])
    rows11 += anomaly_summary_rows("val", score_va, flag_va, dates_all[m_va], districts[m_va], year[m_va])
    rows11 += anomaly_summary_rows("test", score_te, flag_te, dates_all[m_te], districts[m_te], year[m_te])
    pd.DataFrame(rows11).to_csv(tables_dir / "11_anomaly_summary.csv", index=False, encoding="utf-8-sig")

    # top anomalies (test top 25 + val top 10)
    top_rows = []
    for split_name, mask, scores, flags in (("val", m_va, score_va, flag_va), ("test", m_te, score_te, flag_te)):
        sub_idx = np.where(mask)[0]
        k_top = 25 if split_name == "test" else 10
        local_order = np.argsort(-scores)[:k_top]
        for rank, j in enumerate(local_order, start=1):
            i = sub_idx[j]
            d = int(daily.at[i, "district_id"])
            top_rows.append(
                {
                    "rank": rank,
                    "split": split_name,
                    "target_date": str(pd.Timestamp(daily.at[i, "target_date"]).date()),
                    "feature_date": str(pd.Timestamp(daily.at[i, "feature_date"]).date()),
                    "district_id": d,
                    "province": loc.loc[d, "province"],
                    "district": loc.loc[d, "district"],
                    "anomaly_score": round(float(scores[j]), 6),
                    "anomaly_flag": int(flags[j]),
                    "kt_day": round(float(daily.at[i, "kt_day"]), 4),
                    "target_kt_class": int(daily.at[i, "target_kt_class"]),
                    "drought_30d": round(float(daily.at[i, "drought_30d"]), 4),
                    "t_max": round(float(daily.at[i, "t_max"]), 2),
                    "cloud_mean": round(float(daily.at[i, "cloud_mean"]), 2),
                    "wind_mean": round(float(daily.at[i, "wind_mean"]), 2),
                }
            )
    pd.DataFrame(top_rows).to_csv(tables_dir / "12_top_anomalies.csv", index=False, encoding="utf-8-sig")

    # anomaly enrichment diagnostics
    kt_te = daily["kt_day"].to_numpy(dtype=np.float64)[m_te]
    low_kt = kt_te <= np.quantile(kt_te, 0.05)
    diag = {
        "flagged_mean_kt_day": float(kt_te[flag_te == 1].mean()) if (flag_te == 1).any() else None,
        "normal_mean_kt_day": float(kt_te[flag_te == 0].mean()),
        "flagged_share_in_lowest5pct_kt": float((flag_te[low_kt] == 1).mean()) if low_kt.any() else None,
    }

    # ------------------------------------------------------------ predictions parquet (val + test)
    pred_rows = {"target_date": [], "feature_date": [], "district_id": [], "split": [],
                 "season": [], "year": [], "target_kt_class": [], "pred_kt_class": [],
                 "prob_cloudy": [], "prob_partly": [], "prob_clear": [],
                 "kt_day": [], "drought_30d": [], "t_max": [], "cloud_mean": [],
                 "wind_mean": [], "anomaly_score": [], "anomaly_flag": []}
    for split_name, mask, probs, scores, flags in (
        ("val", m_va, prob_va, score_va, flag_va),
        ("test", m_te, prob_te, score_te, flag_te),
    ):
        idx = np.where(mask)[0]
        pred_rows["target_date"].append(daily["target_date"].to_numpy()[idx])
        pred_rows["feature_date"].append(daily["feature_date"].to_numpy()[idx])
        pred_rows["district_id"].append(daily["district_id"].to_numpy()[idx])
        pred_rows["split"].append(np.full(len(idx), split_name, dtype=object))
        pred_rows["season"].append(daily["season"].astype(str).to_numpy()[idx])
        pred_rows["year"].append(daily["year"].to_numpy()[idx])
        pred_rows["target_kt_class"].append(y[idx])
        pred_rows["pred_kt_class"].append(probs.argmax(axis=1))
        pred_rows["prob_cloudy"].append(probs[:, 0].astype(np.float32))
        pred_rows["prob_partly"].append(probs[:, 1].astype(np.float32))
        pred_rows["prob_clear"].append(probs[:, 2].astype(np.float32))
        for col in ("kt_day", "drought_30d", "t_max", "cloud_mean", "wind_mean"):
            pred_rows[col].append(daily[col].to_numpy()[idx])
        pred_rows["anomaly_score"].append(scores)
        pred_rows["anomaly_flag"].append(flags)
    cat = {k: np.concatenate(v) for k, v in pred_rows.items()}
    out_schema = pa.schema(
        [
            ("target_date", pa.timestamp("s")), ("feature_date", pa.timestamp("s")),
            ("district_id", pa.uint16()),
            ("split", pa.dictionary(pa.int8(), pa.string())),
            ("season", pa.dictionary(pa.int8(), pa.string())),
            ("year", pa.int16()),
            ("target_kt_class", pa.int8()), ("pred_kt_class", pa.int8()),
            ("prob_cloudy", pa.float32()), ("prob_partly", pa.float32()), ("prob_clear", pa.float32()),
            ("kt_day", pa.float32()), ("drought_30d", pa.float32()), ("t_max", pa.float32()),
            ("cloud_mean", pa.float32()), ("wind_mean", pa.float32()),
            ("anomaly_score", pa.float32()), ("anomaly_flag", pa.int8()),
        ]
    )
    arrs = {
        "target_date": pa.array(pd.DatetimeIndex(cat["target_date"]).to_numpy().astype("datetime64[s]"), type=pa.timestamp("s")),
        "feature_date": pa.array(pd.DatetimeIndex(cat["feature_date"]).to_numpy().astype("datetime64[s]"), type=pa.timestamp("s")),
        "district_id": pa.array(cat["district_id"].astype(np.uint16), type=pa.uint16()),
        "split": pa.DictionaryArray.from_arrays(
            pa.array(np.array([SPLIT_INDEX[s] for s in cat["split"]], dtype=np.int8)),
            pa.array(SPLIT_ORDER, type=pa.string())),
        "season": pa.DictionaryArray.from_arrays(
            pa.array(np.array([SEASON_ORDER.index(s) for s in cat["season"]], dtype=np.int8)),
            pa.array(SEASON_ORDER, type=pa.string())),
        "year": pa.array(cat["year"].astype(np.int16), type=pa.int16()),
        "target_kt_class": pa.array(cat["target_kt_class"].astype(np.int8), type=pa.int8()),
        "pred_kt_class": pa.array(cat["pred_kt_class"].astype(np.int8), type=pa.int8()),
        "prob_cloudy": pa.array(cat["prob_cloudy"].astype(np.float32), type=pa.float32()),
        "prob_partly": pa.array(cat["prob_partly"].astype(np.float32), type=pa.float32()),
        "prob_clear": pa.array(cat["prob_clear"].astype(np.float32), type=pa.float32()),
        "kt_day": pa.array(cat["kt_day"].astype(np.float32), type=pa.float32()),
        "drought_30d": pa.array(cat["drought_30d"].astype(np.float32), type=pa.float32()),
        "t_max": pa.array(cat["t_max"].astype(np.float32), type=pa.float32()),
        "cloud_mean": pa.array(cat["cloud_mean"].astype(np.float32), type=pa.float32()),
        "wind_mean": pa.array(cat["wind_mean"].astype(np.float32), type=pa.float32()),
        "anomaly_score": pa.array(cat["anomaly_score"].astype(np.float32), type=pa.float32()),
        "anomaly_flag": pa.array(cat["anomaly_flag"].astype(np.int8), type=pa.int8()),
    }
    table = pa.Table.from_arrays([arrs[f.name] for f in out_schema], schema=out_schema)
    write_table_atomic(table, pred_dir / "step6_daily_predictions.parquet",
                       metadata={"step": "step6_risk_models"})

    # ------------------------------------------------------------ metrics json
    metrics = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "class_names": CLASS_NAMES,
        "features": daily_features,
        "classifier": {
            "model": "xgboost multi:softprob",
            "params": params,
            "best_iteration": best_iter,
            "train_seconds": round(train_seconds, 2),
            "balanced_class_weights": class_w.tolist(),
            "model_path": str(model_path.relative_to(Path(cfg["_root"]))),
            "val": clf_va,
            "test": clf_te,
            "notes": "day-ahead: features of day d (known at end of day d) predict kt_class of day d+1; balanced sample weights",
        },
        "anomaly": {
            "model": "IsolationForest",
            "params": {
                "n_estimators": 200, "max_samples": 0.5, "contamination": contamination,
                "random_state": int(cfg["risk"].get("anomaly_random_state", 42)),
            },
            "fit_seconds": round(iso_seconds, 2),
            "flag_rate": {"train": float(flag_tr.mean()), "val": float(flag_va.mean()), "test": float(flag_te.mean())},
            "flagged_counts": {"train": int(flag_tr.sum()), "val": int(flag_va.sum()), "test": int(flag_te.sum())},
            "diagnostics_test": diag,
            "model_path": str((model_dir / "iforest.joblib").relative_to(Path(cfg["_root"]))),
        },
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    ensure_parent(pred_dir / "step6_metrics.json")
    with open(pred_dir / "step6_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    log(f"[step6] test accuracy={clf_te['accuracy']:.4f} macroF1={clf_te['macro_f1']:.4f} "
        f"weightedF1={clf_te['weighted_f1']:.4f} logloss={clf_te['log_loss']:.4f}")
    log(f"[step6] confusion test counts={clf_te['confusion_counts']}")
    log(f"[step6] anomaly diagnostics test={diag}")
    log(f"[step6] done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
