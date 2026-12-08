#!/usr/bin/env python3
"""
西〜北西の風の注意（試行）— 翌日予報の注意書き

analyze_bias.py の G-5① の検証結果による規則（前日夕方に判断）:
  規則A: GSM の翌日の最低気圧 ≤ 1003 hPa かつ GSM の翌日の風向（1日平均）が 南西〜北
         → 寒候期 9 シーズンで 急な吹き始め 14/25、空振り 約 20 日/季
  規則B: GSM の翌日の最低気圧 ≤ 1003 hPa かつ 発表日の気圧変化 ≤ −4 hPa
         → 急な吹き始め 12/25、空振り 約 14 日/季
メールには規則A の注意を「（試行）」として 1 行出す。公式の予報値・件名・forecast_*.json には影響させない。
判定は A・B とも logs/west_note_log.csv に記録し、実績と突き合わせて比べる。

実績の判定：対象日に 網走で南西〜北西の風（10分平均）が 10m/s 以上（G の定義と同じ）
"""
from pathlib import Path

import numpy as np
import pandas as pd

LOGS = Path("logs")
LOG = LOGS / "west_note_log.csv"
P_MIN = 1003.0
DP_MIN = -4.0
WEST_OBS = (225.0, 315.0)                 # 実績：南西〜北西


def _west_sector(deg):
    """南西〜北（SW, W, NW, N）= 202.5〜360°、0〜22.5°"""
    return bool(deg >= 202.5 or deg < 22.5)


def _dir8(deg):
    return ["北", "北東", "東", "南東", "南", "南西", "西", "北西"][int(((deg + 22.5) % 360) // 45)]


def evaluate(h_fc: pd.DataFrame, target, today, tm: pd.DataFrame) -> dict:
    """h_fc: GSM 毎時予報（pressure_msl, wind_speed_10m, wind_direction_10m）、tm: 網走 10 分値（今日 17 時まで含む）"""
    d0 = pd.Timestamp(target)
    h = h_fc[(h_fc.index > d0) & (h_fc.index <= d0 + pd.Timedelta(hours=24))]      # 1〜24時
    p_min = float(h["pressure_msl"].min())
    rad = np.deg2rad(h["wind_direction_10m"])
    u, v = (-h["wind_speed_10m"] * np.sin(rad)).mean(), (-h["wind_speed_10m"] * np.cos(rad)).mean()
    wd = float((np.rad2deg(np.arctan2(-u, -v)) + 360) % 360)
    # 発表日の気圧変化：今日 0〜17 時の平均 − 昨日 1 日の平均（日平均差の近似）
    t0, y0 = pd.Timestamp(today), pd.Timestamp(today) - pd.Timedelta(days=1)
    P = pd.to_numeric(tm["P"], errors="coerce")
    p_today = P[(P.index > t0) & (P.index <= t0 + pd.Timedelta(hours=17))].mean()
    p_yday = P[(P.index > y0) & (P.index <= t0)].mean()
    dp24 = float(p_today - p_yday) if pd.notna(p_today) and pd.notna(p_yday) else np.nan
    rule_a = p_min <= P_MIN and _west_sector(wd)
    rule_b = p_min <= P_MIN and pd.notna(dp24) and dp24 <= DP_MIN
    return {"p_min": p_min, "wd_deg": wd, "dp24": dp24, "rule_a": int(rule_a), "rule_b": int(rule_b)}


def note_lines(w: dict) -> list:
    if w["rule_a"]:
        return [f"  ※（試行）低気圧の通過と{_dir8(w['wd_deg'])}寄りの風が予想されます（GSM 最低気圧 {w['p_min']:.0f}hPa）。"
                f"西〜北西の風が急に強まるおそれがあります"]
    return []


def log(issued: str, target, w: dict):
    row = pd.DataFrame([{"issued": issued, "target": str(target), **{k: round(v, 2) if isinstance(v, float) else v
                                                                     for k, v in w.items()}}])
    row.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def report_lines(tm: pd.DataFrame) -> list:
    """tm: 網走 10 分値（確定分）。注意を出した日・出さなかった日の実績。"""
    if not LOG.exists():
        return []
    lg = pd.read_csv(LOG, parse_dates=["target"]).drop_duplicates("target", keep="last")
    ws = pd.to_numeric(tm["ws"], errors="coerce").where(pd.to_numeric(tm["deg"], errors="coerce").between(*WEST_OBS))
    day = (ws.index - pd.Timedelta(minutes=1)).normalize()
    last = tm.index.max().normalize()
    wmax = ws.groupby(day).max()
    lg = lg[lg.target < last]                                   # 1 日分が確定した日だけ
    if lg.empty:
        return ["■ 西風注意（試行）の成績  答え合わせできる日はまだありません"]
    lg["obs"] = lg.target.map(wmax).fillna(0) >= 10
    L = [f"■ 西風注意（試行）の成績（{len(lg)} 日）  実際に南西〜北西の 10m/s 以上：{int(lg.obs.sum())} 日"]
    for r, name in (("rule_a", "規則A（メールに表示）"), ("rule_b", "規則B（記録のみ）")):
        f = lg[r] == 1
        L.append(f"  {name}  注意 {int(f.sum())} 日 / 的中 {int((f & lg.obs).sum())} / "
                 f"空振り {int((f & ~lg.obs).sum())} / 見逃し {int((~f & lg.obs).sum())}")
    return L
