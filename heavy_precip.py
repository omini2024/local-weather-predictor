#!/usr/bin/env python3
"""
多い降水のおそれ（試行）— 翌日予報の注意書き

降水確率（1mm以上）に加えて、量の多い側だけを2段階目として示す。前日夕方の GSM 毎時予報で判断する。
  降水: GSM の翌日の降水量（1〜24時の合計）≥ 15mm → 「1日 20mm 以上のおそれ」
  降雪: GSM の翌日の降水量のうち気温 1℃ 以下の時間の分 ≥ 10mm → 「1日 20cm 以上のおそれ」
過去の検証（2018年以降、網走アメダスの日合計と比較）:
  降水 20mm 以上 75 日のうち 71% を捉えた（予報して実際に 20mm 以上は 42%）
  降雪 20cm 以上 11 日のうち 82% を捉えた（予報して実際に 20cm 以上は 24%）
メールに「（試行）」として出す。公式の予報値・件名・forecast_*.json には影響させない。
判定は logs/heavy_precip_log.csv に記録し、気象庁の日別値（data/abashiri_daily.csv の降水量・降雪の合計）と突き合わせる。
10mm/時のような短時間の強い雨は GSM では捉えられないため対象外（気象庁の注意報・警報を参照）。
"""
from pathlib import Path

import pandas as pd

DATA, LOGS = Path("data"), Path("logs")
LOG = LOGS / "heavy_precip_log.csv"
RAIN_GSM, RAIN_OBS = 15.0, 20.0          # GSM の降水量（mm）の目安 / 実績の基準（mm）
SNOW_GSM, SNOW_OBS = 10.0, 20.0          # GSM の気温 1℃ 以下の降水量（mm）の目安 / 実績の基準（cm）
SNOW_T = 1.0                             # この気温（℃）以下の時間の降水を雪とみなす
OBS_RAIN, OBS_SNOW = "降水量(mm)_合計", "雪(cm)_降雪_合計"
KINDS = (("rain", "降水 20mm以上"), ("snow", "降雪 20cm以上"))


def evaluate(h_fc: pd.DataFrame, target) -> dict:
    """h_fc: GSM 毎時予報（precipitation, temperature_2m）。対象日の 1〜24 時で判定する。"""
    d0 = pd.Timestamp(target)
    h = h_fc[(h_fc.index > d0) & (h_fc.index <= d0 + pd.Timedelta(hours=24))]
    pr = pd.to_numeric(h["precipitation"], errors="coerce").fillna(0.0)
    cold = pd.to_numeric(h["temperature_2m"], errors="coerce") <= SNOW_T
    rain, snow = float(pr.sum()), float(pr[cold].sum())
    return {"gsm_rain": rain, "gsm_snow": snow,
            "rain": int(rain >= RAIN_GSM), "snow": int(snow >= SNOW_GSM)}


def note_lines(w: dict) -> list:
    parts = []
    if w["snow"]:
        parts.append(f"雪が多く、1日 20cm 以上のおそれがあります（GSM の雪の降水量 {w['gsm_snow']:.0f}mm）")
    if w["rain"]:
        parts.append(f"降水が多く、1日 20mm 以上のおそれがあります（GSM の降水量 {w['gsm_rain']:.0f}mm）")
    return [f"  ※（試行）{p}" for p in parts]


def log(issued: str, target, w: dict):
    row = pd.DataFrame([{"issued": issued, "target": str(target),
                         **{k: round(v, 1) if isinstance(v, float) else v for k, v in w.items()}}])
    row.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def table(start=None, end=None):
    """記録と実績（日別値）を突き合わせた表。実績の出ていない日は除く。"""
    if not LOG.exists():
        return pd.DataFrame()
    lg = pd.read_csv(LOG, parse_dates=["target"]).drop_duplicates("target", keep="last").sort_values("target")
    ob = pd.read_csv(DATA / "abashiri_daily.csv", parse_dates=["date"], index_col="date")
    lg["rain_mm"] = lg["target"].map(pd.to_numeric(ob[OBS_RAIN], errors="coerce"))
    lg["snow_cm"] = lg["target"].map(pd.to_numeric(ob[OBS_SNOW], errors="coerce"))
    lg = lg.dropna(subset=["rain_mm"])
    lg["snow_cm"] = lg["snow_cm"].fillna(0.0)          # 降雪の欄が空の日（夏など）は 0cm
    if start is not None:
        lg = lg[lg["target"] >= pd.Timestamp(start)]
    if end is not None:
        lg = lg[lg["target"] <= pd.Timestamp(end)]
    lg["rain_obs"] = (lg["rain_mm"] >= RAIN_OBS).astype(int)
    lg["snow_obs"] = (lg["snow_cm"] >= SNOW_OBS).astype(int)
    return lg.reset_index(drop=True)


def score_lines(t: pd.DataFrame) -> list:
    L = []
    for k, name in KINDS:
        f, o = t[k] == 1, t[f"{k}_obs"] == 1
        L.append(f"  {name}  注意 {int(f.sum())} 日 / 的中 {int((f & o).sum())} / "
                 f"空振り {int((f & ~o).sum())} / 見逃し {int((~f & o).sum())}（実際にあった日 {int(o.sum())}）")
    return L


def report_lines() -> list:
    """毎日のメール用：試行を始めてからの成績。"""
    if not LOG.exists():
        return []
    t = table()
    if t.empty:
        return ["■ 多い降水のおそれ（試行）の成績  答え合わせできる日はまだありません"]
    return [f"■ 多い降水のおそれ（試行）の成績（{len(t)} 日）"] + score_lines(t)


def _kinds(r, suffix=""):
    s = [name.split()[0] for k, name in KINDS if r[k + suffix]]
    return "・".join(s) if s else "なし"


def weekly_lines(first, last) -> list:
    """週間の成績用：この1週間と試行開始からの成績、注意を出した日・実際に多かった日の一覧。"""
    if not LOG.exists():
        return []
    ta = table()
    L = ["\n■ 多い降水のおそれ（試行）の成績（降水 20mm以上・降雪 20cm以上、気象庁の日別値で判定）"]
    if ta.empty:
        L.append("  答え合わせできる日はまだありません。")
        return L
    tw = table(first, last)
    for title, t in [("この1週間", tw), (f"試行開始（{ta['target'].min():%-m/%-d}）から", ta)]:
        L.append(f"  {title}（{len(t)} 日）")
        L += ["  " + s for s in score_lines(t)] if len(t) else ["    答え合わせできる日なし"]
    ev = ta[(ta["rain"] + ta["snow"] + ta["rain_obs"] + ta["snow_obs"]) > 0]
    if len(ev):
        L.append("  注意を出した日・実際に多かった日（試行開始から）")
        for _, r in ev.iterrows():
            L.append(f"    {r['target']:%-m/%-d}  GSM 降水 {r['gsm_rain']:.0f}mm（うち雪 {r['gsm_snow']:.0f}mm）"
                     f" → 実際 {r['rain_mm']:.1f}mm / 降雪 {r['snow_cm']:.0f}cm"
                     f"  注意 {_kinds(r)} / 実際 {_kinds(r, '_obs')}")
    return L
