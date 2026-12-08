#!/usr/bin/env python3
"""
段階1: 前処理 + ベースライン評価（翌日の最高気温予測）
入力 : data/abashiri_daily.csv, data/abashiri_daily_raw.csv
出力 : data/dataset.csv / data/norm_stats.csv
分割 : train 1991-2016 / val 2017-2021 / test 2022-
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
TRAIN_END, VAL_END = "2016-12-31", "2021-12-31"

DIRS16 = ["北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
          "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西"]
DIR_DEG = {d: i * 22.5 for i, d in enumerate(DIRS16)}

RENAME = {
    "気圧(hPa)_現地_平均": "p_stn",
    "気圧(hPa)_海面_平均": "p_sea",
    "降水量(mm)_合計": "rain",
    "降水量(mm)_最大_1時間": "rain_1h",
    "降水量(mm)_最大_10分間": "rain_10m",
    "気温(℃)_平均": "t_mean",
    "気温(℃)_最高": "t_max",
    "気温(℃)_最低": "t_min",
    "湿度(％)_平均": "rh_mean",
    "湿度(％)_最小": "rh_min",
    "風向・風速(m/s)_平均 風速": "ws_mean",
    "風向・風速(m/s)_最大風速_風速": "ws_max",
    "風向・風速(m/s)_最大瞬間風速_風速": "gust",
    "日照 時間 (h)": "sun",
    "雪(cm)_降雪_合計": "snow",
    "雪(cm)_最深積雪_値": "snow_depth",
}
DIR_COLS = {
    "風向・風速(m/s)_最大風速_風向": "wd_max",
    "風向・風速(m/s)_最大瞬間風速_風向": "wd_gust",
}


def dir_to_sincos(s):
    clean = s.astype(str).str.replace(r"[)\]#\s]", "", regex=True)
    deg = clean.map(DIR_DEG)
    calm = clean.eq("静穏")
    rad = np.deg2rad(deg)
    sin, cos = np.sin(rad), np.cos(rad)
    sin[calm], cos[calm] = 0.0, 0.0
    return sin, cos


def build():
    num = pd.read_csv(DATA / "abashiri_daily.csv", parse_dates=["date"])
    raw = pd.read_csv(DATA / "abashiri_daily_raw.csv", parse_dates=["date"])
    df = num[["date", *RENAME]].rename(columns=RENAME).set_index("date")
    raw = raw.set_index("date")
    for jp, en in DIR_COLS.items():
        df[f"{en}_sin"], df[f"{en}_cos"] = dir_to_sincos(raw[jp])
    df = df.asfreq("D")
    doy = df.index.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["y"] = df["t_max"].shift(-1)  # 翌日の最高気温
    df["split"] = np.where(df.index <= TRAIN_END, "train",
                           np.where(df.index <= VAL_END, "val", "test"))
    return df.dropna(subset=["y"])


def climatology(df):
    tr = df[df.split == "train"]
    tgt_doy = np.minimum((tr.index + pd.Timedelta(days=1)).dayofyear, 365)
    clim = tr["y"].groupby(tgt_doy).mean().reindex(range(1, 366)).interpolate()
    ext = pd.concat([clim.iloc[-7:], clim, clim.iloc[:7]])
    smooth = ext.rolling(15, center=True).mean().iloc[7:-7]
    smooth.index = range(1, 366)
    all_doy = np.minimum((df.index + pd.Timedelta(days=1)).dayofyear, 365)
    return pd.Series(smooth.loc[all_doy].values, index=df.index)


def metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    return np.abs(e).mean(), np.sqrt((e ** 2).mean())


def main():
    df = build()
    feats = [c for c in df.columns if c not in ("y", "split")]
    tr = df.split == "train"
    df[feats] = df[feats].fillna(df.loc[tr, feats].median())
    mu, sd = df.loc[tr, feats].mean(), df.loc[tr, feats].std().replace(0, 1)
    pd.DataFrame({"mean": mu, "std": sd}).to_csv(DATA / "norm_stats.csv")
    df.to_csv(DATA / "dataset.csv")

    df["pred_persist"] = df["t_max"]
    df["pred_clim"] = climatology(df)
    X = ((df[feats] - mu) / sd).to_numpy()
    X = np.hstack([X, np.ones((len(X), 1))])
    w, *_ = np.linalg.lstsq(X[tr.to_numpy()], df.loc[tr, "y"].to_numpy(), rcond=None)
    df["pred_linear"] = X @ w

    print(f"特徴量 {len(feats)} 個: {', '.join(feats)}")
    print("件数:", df.split.value_counts().reindex(["train", "val", "test"]).to_dict())
    print("\n翌日最高気温の予測誤差 [℃]")
    print(f"{'手法':<12}{'val MAE':>9}{'val RMSE':>10}{'test MAE':>10}{'test RMSE':>11}")
    for name, col in [("持続予報", "pred_persist"), ("平年値", "pred_clim"),
                      ("線形回帰", "pred_linear")]:
        v, t = df[df.split == "val"], df[df.split == "test"]
        vm, vr = metrics(v.y, v[col])
        tm, trr = metrics(t.y, t[col])
        print(f"{name:<10}{vm:>10.2f}{vr:>10.2f}{tm:>10.2f}{trr:>11.2f}")

    t = df[df.split == "test"].copy()
    t["season"] = t.index.month.map({12: "冬", 1: "冬", 2: "冬", 3: "春", 4: "春", 5: "春",
                                     6: "夏", 7: "夏", 8: "夏", 9: "秋", 10: "秋", 11: "秋"})
    print("\n季節別 test MAE [℃]")
    print(t.groupby("season")[["pred_persist", "pred_clim", "pred_linear"]]
          .apply(lambda g: g.sub(t.loc[g.index, "y"], axis=0).abs().mean())
          .reindex(["春", "夏", "秋", "冬"])
          .rename(columns={"pred_persist": "持続", "pred_clim": "平年",
                           "pred_linear": "線形"}).round(2).to_string())


if __name__ == "__main__":
    main()
