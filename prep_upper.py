#!/usr/bin/env python3
"""
高層データ（複数気圧面）を multi2_d1 に追加する汎用版
  python3 prep_upper.py --levels 850 925 --out multi4
派生量: 札幌−稚内 高度差、札幌の 9→21時 気温変化、850−925hPa 気温差（正 = 下層が冷たく安定）
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
UPPER = ["sapporo", "wakkanai"]
HOURS = (9, 21)


def upper_frame(key, lev):
    d = pd.read_csv(DATA / f"upper_{key}_{lev}.csv", parse_dates=["date"])
    rad = np.deg2rad(d["wd"])
    d["u"] = -d["ws"] * np.sin(rad)
    d["v"] = -d["ws"] * np.cos(rad)
    cols = [c for c in ["hgt", "t", "rh", "u", "v"] if c in d.columns]
    w = d.pivot_table(index="date", columns="hour", values=cols)
    w.columns = [f"{key}_{lev}_{v}_{h:02d}" for v, h in w.columns]
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="+", type=int, default=[850, 925])
    ap.add_argument("--out", default="multi4")
    a = ap.parse_args()

    df = pd.read_csv(DATA / "dataset_multi2_d1.csv", parse_dates=["date"], index_col="date")
    up = pd.concat([upper_frame(k, lev) for lev in a.levels for k in UPPER], axis=1)
    for lev in a.levels:
        for h in HOURS:
            x, y = f"sapporo_{lev}_hgt_{h:02d}", f"wakkanai_{lev}_hgt_{h:02d}"
            if x in up and y in up:
                up[f"dhgt_sap_wak_{lev}_{h:02d}"] = up[x] - up[y]
        x, y = f"sapporo_{lev}_t_21", f"sapporo_{lev}_t_09"
        if x in up and y in up:
            up[f"sap_{lev}_dt"] = up[x] - up[y]
    if 850 in a.levels and 925 in a.levels:
        for k in UPPER:
            for h in HOURS:
                x, y = f"{k}_850_t_{h:02d}", f"{k}_925_t_{h:02d}"
                if x in up and y in up:
                    up[f"{k}_stab_{h:02d}"] = up[x] - up[y]

    out = pd.concat([df.drop(columns=["y", "split"]), up.reindex(df.index),
                     df[["y", "split"]]], axis=1)
    feats = [c for c in out.columns if c not in ("y", "split")]
    tr = out.split == "train"
    print(f"{a.out}: 追加 {up.shape[1]} 特徴量（合計 {len(feats)}）  "
          f"欠測率 最大 {out[up.columns].isna().mean().max():.3f}")
    out[feats] = out[feats].fillna(out.loc[tr, feats].median())
    mu, sd = out.loc[tr, feats].mean(), out.loc[tr, feats].std().replace(0, 1)
    pd.DataFrame({"mean": mu, "std": sd}).to_csv(DATA / f"norm_stats_{a.out}.csv")
    out.to_csv(DATA / f"dataset_{a.out}.csv")


if __name__ == "__main__":
    main()
