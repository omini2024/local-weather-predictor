#!/usr/bin/env python3
"""
気象庁の予報用語に準拠した目的変数を作る（観測: 10分値 / 数値予報: GSM 1時間値）
出力 : data/targets_jma.csv（観測）, data/nwp_jma_gsm_jma.csv（数値予報）
  tmax_9_18 日中の最高気温 / tmin_0_9 朝の最低気温
  rain_0_24, rain_flag(1mm以上) / rain6_1〜4, rain6f_1〜4（0-6,6-12,12-18,18-24時）
  ws_max 日最大風速（10分間平均の最大）/ ws_class 0:<10 1:10-15 2:15-20 3:20以上
  wd8_6_18 6〜18時の平均風向（風ベクトル平均）を8方位に
欠測: 区間内の値が8割未満なら NaN
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
DIRS16 = ["北", "北北東", "北東", "東北東", "東", "東南東", "南東", "南南東",
          "南", "南南西", "南西", "西南西", "西", "西北西", "北西", "北北西"]
DIR8 = ["北", "北東", "東", "南東", "南", "南西", "西", "北西"]
CALM = "静穏"


def to8(deg):
    return pd.Series(deg).map(lambda d: np.nan if pd.isna(d) else DIR8[int(((d + 22.5) % 360) // 45)])


def ws_class(v):
    return pd.cut(v, [-1, 10, 15, 20, 999], right=False, labels=[0, 1, 2, 3]).astype(float)


def window(s, start_h, end_h, n_full):
    t = s.index
    day = (t - pd.Timedelta(minutes=1)).normalize()
    hours = (t - day) / pd.Timedelta(hours=1)
    m = (hours >= start_h) & (hours <= end_h)
    g = s[m].groupby(day[m])
    ok = g.count() >= 0.8 * n_full
    return g, ok


def from_obs():
    o = pd.read_csv(DATA / "abashiri_10min.csv", parse_dates=["time"]).set_index("time")
    col = lambda key: next(c for c in o.columns if key in c)
    T, P = o[col("気温")], o[col("降水量")]
    ws = o[col("平均")]
    wd = o["風向・風速(m/s)_風向"]
    wd = wd.astype(str).str.replace(r"[)\]#\s]", "", regex=True)
    deg = wd.map({d: i * 22.5 for i, d in enumerate(DIRS16)})
    calm = wd.eq(CALM)
    u = -ws * np.sin(np.deg2rad(deg))
    v = -ws * np.cos(np.deg2rad(deg))
    u[calm], v[calm] = 0.0, 0.0

    out = {}
    g, ok = window(T, 9, 18, 55)
    out["tmax_9_18"] = g.max().where(ok)
    g, ok = window(T, 0, 9, 55)
    out["tmin_0_9"] = g.min().where(ok)
    g, ok = window(P, 0.01, 24, 144)
    out["rain_0_24"] = g.sum().where(ok)
    for k, (a, b) in enumerate([(0.01, 6), (6.01, 12), (12.01, 18), (18.01, 24)], 1):
        g, ok = window(P, a, b, 36)
        out[f"rain6_{k}"] = g.sum().where(ok)
    g, ok = window(ws, 0.01, 24, 144)
    out["ws_max"] = g.max().where(ok)
    gu, ok = window(u, 6.01, 18, 72)
    gv, _ = window(v, 6.01, 18, 72)
    um, vm = gu.mean().where(ok), gv.mean().reindex(gu.mean().index)
    out["wd_deg_6_18"] = (np.rad2deg(np.arctan2(-um, -vm)) % 360)
    out["wspd_vec_6_18"] = np.hypot(um, vm)

    df = pd.DataFrame(out)
    df.index.name = "date"
    df["rain_flag"] = (df["rain_0_24"] >= 1.0).astype(float).where(df["rain_0_24"].notna())
    for k in range(1, 5):
        df[f"rain6f_{k}"] = (df[f"rain6_{k}"] >= 1.0).astype(float).where(df[f"rain6_{k}"].notna())
    df["ws_class"] = ws_class(df["ws_max"])
    df["wd8_6_18"] = to8(df["wd_deg_6_18"]).to_numpy()
    return df


def from_nwp():
    h = pd.read_csv(DATA / "nwp_jma_gsm_hourly.csv", parse_dates=["time"]).set_index("time")
    rad = np.deg2rad(h["wind_direction_10m"])
    u = -h["wind_speed_10m"] * np.sin(rad)
    v = -h["wind_speed_10m"] * np.cos(rad)
    out = {}
    g, ok = window(h["temperature_2m"], 9, 18, 9)
    out["nwp_tmax_9_18"] = g.max().where(ok)
    g, ok = window(h["temperature_2m"], 0, 9, 9)
    out["nwp_tmin_0_9"] = g.min().where(ok)
    g, ok = window(h["precipitation"], 0.01, 24, 24)
    out["nwp_rain_0_24"] = g.sum().where(ok)
    for k, (a, b) in enumerate([(0.01, 6), (6.01, 12), (12.01, 18), (18.01, 24)], 1):
        g, ok = window(h["precipitation"], a, b, 6)
        out[f"nwp_rain6_{k}"] = g.sum().where(ok)
    g, ok = window(h["wind_speed_10m"], 0.01, 24, 24)
    out["nwp_ws_max"] = g.max().where(ok)
    gu, ok = window(u, 6.01, 18, 12)
    gv, _ = window(v, 6.01, 18, 12)
    um, vm = gu.mean().where(ok), gv.mean().reindex(gu.mean().index)
    out["nwp_wd_deg_6_18"] = np.rad2deg(np.arctan2(-um, -vm)) % 360
    out["nwp_u_6_18"], out["nwp_v_6_18"] = um, vm
    g, ok = window(h["cloud_cover"], 6.01, 18, 12)
    out["nwp_cloud_6_18"] = g.mean().where(ok)
    g, ok = window(h["relative_humidity_2m"], 0.01, 24, 24)
    out["nwp_rh_0_24"] = g.mean().where(ok)
    df = pd.DataFrame(out)
    df.index.name = "date"
    return df


def main():
    t = from_obs()
    t.to_csv(DATA / "targets_jma.csv")
    print(f"観測の目的変数: {len(t)} 日  {t.index.min().date()}〜{t.index.max().date()}")
    print("欠測率:", t.drop(columns=["wd8_6_18"]).isna().mean().round(3).to_dict())

    d = pd.read_csv(DATA / "abashiri_daily.csv", parse_dates=["date"], index_col="date")
    tmax24 = d["気温(℃)_最高"].reindex(t.index)
    diff = (tmax24 - t["tmax_9_18"]).dropna()
    print(f"\n日最高(0〜24時) − 日中の最高(9〜18時): 平均 {diff.mean():+.2f}℃  "
          f"0.5℃以上違う日 {(diff >= 0.5).mean():.1%}")
    print(f"降水1mm以上の日の割合 {t.rain_flag.mean():.1%}  "
          f"風の強さの区分 {t.ws_class.value_counts().sort_index().to_dict()}")
    print("6〜18時の平均風向（8方位）:", t.wd8_6_18.value_counts().to_dict())

    n = from_nwp()
    n.to_csv(DATA / "nwp_jma_gsm_jma.csv")
    j = t.join(n, how="inner")
    j = j[j.index <= "2024-12-31"]
    for a, b in [("tmax_9_18", "nwp_tmax_9_18"), ("tmin_0_9", "nwp_tmin_0_9"), ("ws_max", "nwp_ws_max")]:
        e = (j[b] - j[a]).dropna()
        print(f"GSM そのまま {a:<10} 平均誤差 {e.mean():+.2f}  MAE {e.abs().mean():.2f}  （2018〜2024・参考）")


if __name__ == "__main__":
    main()
