#!/usr/bin/env python3
"""
逐次補正（カルマンフィルタ）— 影の運用

運用予報の誤差（予報 − 実測）の履歴から「現在の偏り b」を推定し、
参考値 = 運用予報 − b を出す。公式の予報・件名・forecast_log.csv・verify.csv には触れない。

・状態ファイルは持たない。毎回、誤差の履歴全体から計算し直す
・発表日（今日）の誤差は、17時までのアメダス（logs/amedas_YYYYMMDD.csv）による暫定値を使う
    最低（0〜9時）は確定、最高（9〜18時）は 9:10〜17:00 の最大で近似
・欠測日は予測のみ（不確かさ P を増やす）で通過
・設定は analyze_bias.py の検証結果（Q/R=0.1、最高・最低共通、大外れ抑制なし）
・記録は logs/shadow_log.csv（別ファイル）

  python3 seq_kalman.py --backfill   # 既存の運用記録（11/20〜）について、当時の情報だけで参考値を再現して記録
  python3 seq_kalman.py --report     # 参考値の成績を表示
"""

import argparse
import datetime as dt
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

DATA, LOGS = Path("data"), Path("logs")
SHADOW_LOG = LOGS / "shadow_log.csv"
COLS = {"tmin": "tmin_0_9", "tmax": "tmax_9_18"}

Q_R = 0.1            # 学習の速さ（大きいほど速い）
P0_R = 4.0           # 開始時の不確かさ（R の倍数）
DAMP_K = None        # 大外れ抑制のしきい値（σ の倍数）。検証で効果なし → 無効
DAMP_GAIN = 0.25
SIGMA = 1.0          # 抑制を使わない限り結果に影響しない


# ---------------------------------------------------------------- フィルタ本体
def estimate_bias(history: Iterable[Tuple[dt.date, Optional[float]]], until: dt.date,
                  q_r: float = Q_R, sigma: float = SIGMA,
                  damp_k: Optional[float] = DAMP_K) -> Tuple[float, int]:
    """(日付, 誤差) の並びから、until 日までの誤差で偏り b を推定。戻り値 (b, 使用日数)"""
    R, Q = sigma ** 2, q_r * sigma ** 2
    errs = {d: e for d, e in history if d <= until and e is not None and np.isfinite(e)}
    if not errs:
        return 0.0, 0
    b, P, n = 0.0, P0_R * R, 0
    day = min(errs)
    while day <= until:
        P += Q
        e = errs.get(day)
        if e is not None:
            K = P / (P + R)
            innov = e - b
            if damp_k is not None and abs(innov) > damp_k * sigma:
                K *= DAMP_GAIN
            b += K * innov
            P *= (1 - K)
            n += 1
        day += dt.timedelta(days=1)
    return b, n


# ---------------------------------------------------------------- 誤差の履歴
def provisional_obs(day: dt.date) -> dict:
    """その日 17時までのアメダス（毎日の運用で保存済み）から暫定の最低・最高を作る。"""
    f = LOGS / f"amedas_{day:%Y%m%d}.csv"
    if not f.exists():
        return {}
    T = pd.read_csv(f, parse_dates=["time"]).set_index("time")["T"].dropna()
    d0 = pd.Timestamp(day)
    out = {}
    w = T[(T.index > d0) & (T.index <= d0 + pd.Timedelta(hours=9))]
    if len(w) >= 45:                                   # 10分値 54 個中
        out["tmin"] = float(w.min())
    w = T[(T.index > d0 + pd.Timedelta(hours=9)) & (T.index <= d0 + pd.Timedelta(hours=18))]
    if len(w) >= 40:                                   # 17時までで 48 個
        out["tmax"] = float(w.max())
    return out


def _load():
    lg = (pd.read_csv(LOGS / "forecast_log.csv", parse_dates=["target"])
          .drop_duplicates("target", keep="last").set_index("target"))
    ob = pd.read_csv(DATA / "targets_jma.csv", parse_dates=["date"], index_col="date")
    return lg, ob


def error_history(issue_day: dt.date, lg=None, ob=None) -> dict:
    """issue_day の夕方（17時台）に手に入る誤差の履歴。
       issue_day より前：確定値（無ければ保存済みアメダスの暫定値）、issue_day：暫定値。"""
    if lg is None:
        lg, ob = _load()
    hist = {"tmin": [], "tmax": []}
    for t, r in lg.iterrows():
        d = t.date()
        if d > issue_day:
            continue
        prov = provisional_obs(d)
        for k, col in COLS.items():
            o = np.nan
            if d < issue_day and t in ob.index:
                o = ob.at[t, col]
            if pd.isna(o):
                o = prov.get(k, np.nan)
            if pd.notna(o) and pd.notna(r[col]):
                hist[k].append((d, float(r[col] - o)))
    return hist


def shadow(issue_day: dt.date, tmin_op: float, tmax_op: float, lg=None, ob=None) -> dict:
    """翌日の参考値。issue_day は発表日（今日）。"""
    hist = error_history(issue_day, lg, ob)
    out = {}
    for k, op in (("tmin", tmin_op), ("tmax", tmax_op)):
        b, n = estimate_bias(hist[k], issue_day)
        out[k], out[f"b_{k}"], out[f"n_{k}"] = op - b, b, n
    return out


def shadow_line(sh: dict) -> str:
    return (f"  参考（逐次補正） 最低 {sh['tmin']:>5.1f} ℃ / 最高 {sh['tmax']:.1f} ℃"
            f"（運用の最近の偏り 最低 {sh['b_tmin']:+.1f} / 最高 {sh['b_tmax']:+.1f}、{sh['n_tmin']} 日分）")


# ---------------------------------------------------------------- 記録と成績
def log_shadow(issued: str, target: dt.date, tmin_op, tmax_op, sh: dict):
    row = pd.DataFrame([{"issued": issued, "target": str(target),
                         "tmin_op": tmin_op, "tmax_op": tmax_op,
                         "tmin_sh": sh["tmin"], "tmax_sh": sh["tmax"],
                         "b_tmin": sh["b_tmin"], "b_tmax": sh["b_tmax"],
                         "n_tmin": sh["n_tmin"], "n_tmax": sh["n_tmax"]}])
    row.to_csv(SHADOW_LOG, mode="a", header=not SHADOW_LOG.exists(), index=False)


def report_lines(last=7) -> list:
    if not SHADOW_LOG.exists():
        return []
    s = (pd.read_csv(SHADOW_LOG, parse_dates=["target"])
         .drop_duplicates("target", keep="last").set_index("target"))
    ob = pd.read_csv(DATA / "targets_jma.csv", parse_dates=["date"], index_col="date")
    v = s.join(ob[list(COLS.values())], how="inner").dropna(subset=["tmin_0_9", "tmax_9_18"])
    if v.empty:
        return ["■ 参考（逐次補正）の成績  答え合わせできる日はまだありません"]
    e = pd.DataFrame({
        "最低 運用": v.tmin_op - v.tmin_0_9, "最低 参考": v.tmin_sh - v.tmin_0_9,
        "最高 運用": v.tmax_op - v.tmax_9_18, "最高 参考": v.tmax_sh - v.tmax_9_18})
    m = e.abs().mean()
    L = [f"■ 参考（逐次補正）の成績（{len(e)} 日）  MAE 最低 {m['最低 参考']:.2f}℃（運用 {m['最低 運用']:.2f}）"
         f"  最高 {m['最高 参考']:.2f}℃（運用 {m['最高 運用']:.2f}）"]
    t = e.tail(last).round(1)
    t.index = t.index.date
    t.index.name = "target"
    L += t.reset_index().to_string(index=False).splitlines()
    return L


def backfill():
    """運用記録の各日について、前日夕方に手に入った情報だけで参考値を再現して記録する。"""
    lg, ob = _load()
    done = set()
    if SHADOW_LOG.exists():
        done = set(pd.read_csv(SHADOW_LOG)["target"].astype(str))
    n = 0
    for t, r in lg.iterrows():
        target = t.date()
        if str(target) in done:
            continue
        issue = target - dt.timedelta(days=1)
        sh = shadow(issue, float(r["tmin_0_9"]), float(r["tmax_9_18"]), lg, ob)
        log_shadow("backfill", target, float(r["tmin_0_9"]), float(r["tmax_9_18"]), sh)
        print(f"{target}: 運用 最低 {r['tmin_0_9']:.1f} / 最高 {r['tmax_9_18']:.1f}"
              f" → 参考 {sh['tmin']:.1f} / {sh['tmax']:.1f}"
              f"（偏り {sh['b_tmin']:+.2f} / {sh['b_tmax']:+.2f}、{sh['n_tmin']}日分）")
        n += 1
    print(f"{n} 日分を {SHADOW_LOG} に記録しました")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.backfill:
        backfill()
    if a.report or a.backfill:
        print("\n".join(report_lines(last=30)))
