#!/usr/bin/env python3
"""
段階7: 追加特徴量（D1: 気圧配置・内陸との気温差 / D3: 時期のずれ対策）
出力 : dataset_multi2(.csv) = D1+D3 / multi2_d1 = D1のみ / multi2_d3 = D3のみ
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")


def d1(df):
    f = pd.DataFrame(index=df.index)
    f["dp_ns"] = df["kushiro_p_sea"] - df["monbetsu_p_sea"]       # 南−北
    f["dp_ew"] = df["nemuro_p_sea"] - df["asahikawa_p_sea"]       # 東−西
    f["dp_sw_ne"] = df["obihiro_p_sea"] - df["p_sea"]             # 南西−網走
    f["dp_coast"] = df["p_sea"] - df["monbetsu_p_sea"]            # 網走−紋別
    for k, c in [("abs", "p_sea"), ("asa", "asahikawa_p_sea"), ("kus", "kushiro_p_sea")]:
        f[f"dp1_{k}"] = df[c].diff()                              # 前日からの気圧変化
    f["dt_asa"] = df["asahikawa_t_max"] - df["t_max"]             # 内陸との気温差
    f["dt_obi"] = df["obihiro_t_max"] - df["t_max"]
    return f


def d3(df):
    f = pd.DataFrame(index=df.index)
    tr = df.split == "train"
    doy = np.minimum(df.index.day_of_year, 365)
    clim = df.loc[tr, "t_mean"].groupby(doy[tr.to_numpy()]).mean()
    ext = pd.concat([clim.iloc[-15:], clim, clim.iloc[:15]])
    clim = ext.rolling(31, center=True).mean().iloc[15:-15]
    anom = df["t_mean"] - clim.reindex(doy).to_numpy()
    f["anom30"] = anom.rolling(30, min_periods=10).mean()        # 直近30日の平年差
    f["year"] = df.index.year + df.index.day_of_year / 365.25     # 長期トレンド
    return f


def save(df, extra, name):
    out = pd.concat([df.drop(columns=["y", "split"]), *extra, df[["y", "split"]]], axis=1)
    feats = [c for c in out.columns if c not in ("y", "split")]
    tr = out.split == "train"
    out[feats] = out[feats].fillna(out.loc[tr, feats].median())
    mu, sd = out.loc[tr, feats].mean(), out.loc[tr, feats].std().replace(0, 1)
    pd.DataFrame({"mean": mu, "std": sd}).to_csv(DATA / f"norm_stats_{name}.csv")
    out.to_csv(DATA / f"dataset_{name}.csv")
    print(f"{name:<10} 特徴量 {len(feats)}")


def main():
    df = pd.read_csv(DATA / "dataset_multi.csv", parse_dates=["date"], index_col="date")
    a, b = d1(df), d3(df)
    save(df, [a, b], "multi2")
    save(df, [a], "multi2_d1")
    save(df, [b], "multi2_d3")
    v = df.split == "val"
    print(f"参考: 直近30日平年差の平均 val {b.loc[v, 'anom30'].mean():+.2f}℃ / "
          f"train {b.loc[df.split == 'train', 'anom30'].mean():+.2f}℃")


if __name__ == "__main__":
    main()
