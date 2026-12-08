#!/usr/bin/env python3
"""
段階4: 網走 + 周辺5官署の特徴量を日付で結合
出力 : data/dataset_multi.csv, data/norm_stats_multi.csv
周辺地点は主要10要素（網走22 + 5地点×10 = 72特徴量）。補完・標準化は学習期間の統計のみ。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from prep_baseline import DIR_COLS, RENAME, dir_to_sincos

DATA = Path("data")
STATIONS = ["monbetsu", "asahikawa", "obihiro", "kushiro", "nemuro"]
KEEP = ["p_sea", "t_mean", "t_max", "t_min", "rh_mean", "ws_mean",
        "wd_max_sin", "wd_max_cos", "rain", "sun"]


def station_frame(key):
    num = pd.read_csv(DATA / f"{key}_daily.csv", parse_dates=["date"])
    raw = pd.read_csv(DATA / f"{key}_daily_raw.csv", parse_dates=["date"]).set_index("date")
    df = num[["date", *[c for c in RENAME if c in num.columns]]] \
        .rename(columns=RENAME).set_index("date")
    for jp, en in DIR_COLS.items():
        if jp in raw.columns:
            df[f"{en}_sin"], df[f"{en}_cos"] = dir_to_sincos(raw[jp])
    missing = [c for c in KEEP if c not in df.columns]
    if missing:
        print(f"  注意: {key} に列がない {missing}")
    return df[[c for c in KEEP if c in df.columns]].add_prefix(f"{key}_")


def main():
    base = pd.read_csv(DATA / "dataset.csv", parse_dates=["date"], index_col="date")
    df = base.copy()
    for key in STATIONS:
        df = df.join(station_frame(key), how="left")

    feats = [c for c in df.columns if c not in ("y", "split")]
    tr = df.split == "train"
    miss = df[feats].isna().mean()
    print("欠測率 上位5:", miss.sort_values(ascending=False).head(5).round(3).to_dict())
    df[feats] = df[feats].fillna(df.loc[tr, feats].median())
    mu, sd = df.loc[tr, feats].mean(), df.loc[tr, feats].std().replace(0, 1)
    pd.DataFrame({"mean": mu, "std": sd}).to_csv(DATA / "norm_stats_multi.csv")
    df[[*feats, "y", "split"]].to_csv(DATA / "dataset_multi.csv")

    X = ((df[feats] - mu) / sd).to_numpy()
    X = np.hstack([X, np.ones((len(X), 1))])
    w, *_ = np.linalg.lstsq(X[tr.to_numpy()], df.loc[tr, "y"].to_numpy(), rcond=None)
    p = X @ w
    print(f"特徴量 {len(feats)} 個（網走 {base.shape[1] - 2} + 周辺 {len(feats) - base.shape[1] + 2}）")
    for s in ("val", "test"):
        m = (df.split == s).to_numpy()
        e = p[m] - df.y.to_numpy()[m]
        print(f"当日のみ線形回帰（6地点） {s}: MAE {np.abs(e).mean():.2f}  RMSE {np.sqrt((e**2).mean()):.2f}")
    print("（比較: 網走のみ 線形回帰 test 2.64/3.47、GRU L=14 2.55/3.38）")


if __name__ == "__main__":
    main()
