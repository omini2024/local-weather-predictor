#!/usr/bin/env python3
"""
運用用の特徴量（学習と毎日の予報で共通に使う）
予報を出す時刻 = 対象日 D の前日（D-1）17時。使う情報:
  - GSM の予報（学習: previous_day1 / 運用: 当日9時の計算）… 日別値と気象庁定義の時間帯の値
  - D-1 の17時までの10分値（学習: 過去の気象データ検索 / 運用: アメダスの最新値）
  - D-2 の日別値（網走と周辺5官署の気圧差など）
  - D-2 の 9時・21時の高層観測（upper="d2"）または使わない（upper="none"）
値の範囲の確認（QC）: 物理的にありえない値は欠測として扱う
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
DIRS16 = ["北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
          "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西"]
UPPER_ST = ["sapporo", "wakkanai"]
LEVELS = (850, 925)
QC = {"hgt": {850: (1000, 1800), 925: (300, 1100)}, "t": (-50, 35), "rh": (0, 100),
      "ws": (0, 100), "wd": (0, 360)}
SURF_QC = {"T": (-40, 40), "RH": (0, 100), "P": (900, 1070), "ws": (0, 70)}   # 地上観測の値の範囲
LOG_PREFIX = "nwp_rain"                                                    # 対数に変換する入力
D2_COLS = ["t_max", "t_min", "p_sea", "dp_ns", "dp_ew", "dp_sw_ne", "dp_coast", "dp1_abs"]


def qc_upper(u, lev):
    u = u.copy()
    for c in ["hgt", "t", "rh", "ws", "wd"]:
        if c in u:
            lo, hi = QC[c][lev] if c == "hgt" else QC[c]
            u.loc[(u[c] < lo) | (u[c] > hi), c] = np.nan
    return u


def upper_wide():
    frames = []
    for lev in LEVELS:
        for k in UPPER_ST:
            f = DATA / f"upper_{k}_{lev}.csv"
            if not f.exists():
                continue
            u = qc_upper(pd.read_csv(f, parse_dates=["date"]), lev)
            rad = np.deg2rad(u["wd"])
            u["u"], u["v"] = -u["ws"] * np.sin(rad), -u["ws"] * np.cos(rad)
            w = u.pivot_table(index="date", columns="hour", values=["hgt", "t", "rh", "u", "v"])
            w.columns = [f"{k}_{lev}_{v}_{h:02d}" for v, h in w.columns]
            frames.append(w)
    up = pd.concat(frames, axis=1)
    for lev in LEVELS:
        for h in (9, 21):
            a, b = f"sapporo_{lev}_hgt_{h:02d}", f"wakkanai_{lev}_hgt_{h:02d}"
            if a in up and b in up:
                up[f"dhgt_{lev}_{h:02d}"] = up[a] - up[b]
    for k in UPPER_ST:
        for h in (9, 21):
            a, b = f"{k}_850_t_{h:02d}", f"{k}_925_t_{h:02d}"
            if a in up and b in up:
                up[f"{k}_stab_{h:02d}"] = up[a] - up[b]
    return up


def upper_feats(D, up, lag=2):
    return up.reindex(D - pd.Timedelta(days=lag)).set_axis(D).add_prefix(f"up{lag}_")


def station_feats(D, m4, lag=2):
    cols = [c for c in D2_COLS if c in m4.columns]
    return m4[cols].reindex(D - pd.Timedelta(days=lag)).set_axis(D).add_prefix(f"d{lag}_")


def tenmin_from_etrn():
    o = pd.read_csv(DATA / "abashiri_10min.csv", parse_dates=["time"]).set_index("time")
    col = lambda key: next(c for c in o.columns if key in c)
    wd = o["風向・風速(m/s)_風向"].astype(str).str.replace(r"[)\]#\s]", "", regex=True)
    return pd.DataFrame({"T": o[col("気温")], "RH": o[col("相対湿度")], "P": o["気圧(hPa)_海面"],
                         "ws": o[col("平均")], "deg": wd.map({d: i * 22.5 for i, d in enumerate(DIRS16)}),
                         "calm": wd.eq("静穏"), "sun": o[col("日照")]})


def latest_feats(D, tm):
    tm = tm.copy()
    for c, (lo, hi) in SURF_QC.items():
        if c in tm:
            tm.loc[(tm[c] < lo) | (tm[c] > hi), c] = np.nan
    u = (-tm["ws"] * np.sin(np.deg2rad(tm["deg"]))).where(~tm["calm"], 0.0)
    v = (-tm["ws"] * np.cos(np.deg2rad(tm["deg"]))).where(~tm["calm"], 0.0)
    prev = D - pd.Timedelta(days=1)
    at = lambda s, hh: s.reindex(prev + pd.Timedelta(hours=hh)).to_numpy(dtype=float)

    def between(s, h0, h1, fn):
        out = []
        for p in prev:
            seg = s[p + pd.Timedelta(hours=h0): p + pd.Timedelta(hours=h1)]
            out.append(getattr(seg, fn)() if len(seg) and seg.notna().sum() >= 0.8 * len(seg) else np.nan)
        return np.array(out, dtype=float)

    f = pd.DataFrame(index=D)
    f["d1_T17"] = at(tm["T"], 17)
    f["d1_RH17"] = at(tm["RH"], 17)
    f["d1_P17"] = at(tm["P"], 17)
    f["d1_dP_9_17"] = f["d1_P17"] - at(tm["P"], 9)
    f["d1_tmax_9_17"] = between(tm["T"], 9, 17, "max")
    f["d1_tmin_0_9"] = between(tm["T"], 0, 9, "min")
    f["d1_ws_16_17"] = between(tm["ws"], 16 + 1 / 6, 17, "mean")
    f["d1_u_16_17"] = between(u, 16 + 1 / 6, 17, "mean")
    f["d1_v_16_17"] = between(v, 16 + 1 / 6, 17, "mean")
    f["d1_sun_12_17"] = between(tm["sun"].fillna(0), 12 + 1 / 6, 17, "sum")
    f["d1_dT_15_17"] = f["d1_T17"] - at(tm["T"], 15)
    return f


def nwp_feats(D, nd, nj):
    extra = [c for c in nj.columns if c not in nd.columns]
    return pd.concat([nd.reindex(D), nj.reindex(D)[extra]], axis=1)


def calendar(D):
    doy = D.day_of_year
    return pd.DataFrame({"doy_sin": np.sin(2 * np.pi * doy / 365.25),
                         "doy_cos": np.cos(2 * np.pi * doy / 365.25)}, index=D)


def assemble(D, nwp, latest, station, upper=None):
    parts = [nwp, calendar(D), latest, station] + ([upper] if upper is not None else [])
    X = pd.concat(parts, axis=1)
    for c in X.columns:
        if c.startswith(LOG_PREFIX):
            X[c] = np.log1p(X[c].clip(lower=0))
    return X
