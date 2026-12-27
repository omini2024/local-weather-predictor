#!/usr/bin/env python3
"""
予報の記録（logs/forecast_log.csv）と観測（data/targets_jma.csv）を突き合わせ、
毎日のメールと週間の成績で使う表と文章を作る。
  build()           … 1日1行の突き合わせ表（logs/verify.csv にも保存）
  day_report(r)     … 1日分の答え合わせ（予報・実際・誤差）
  summary(v, title) … 期間の成績（平均誤差・降水・やや強い風・風向）
  watch(v)          … 注視している3点の判定
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA, LOGS = Path("data"), Path("logs")
DIR8 = ["北", "北東", "東", "南東", "南", "南西", "西", "北西"]
TEST = {"tmin": 0.95, "tmax": 1.34, "ws": 1.11, "rain_acc": 0.84}   # 試験期間（2025-01〜2026-10）の成績
STRONG_CUT = 0.3                                                       # この確率以上で「強風あり」
STRONG_GSM = 10.0                                                      # または GSM そのままの最大風速がこれ以上で「強風あり」（2026-12-21 から）


def strong_flag(prob, gsm_ws):
    """強風あり：10m/s以上の確率が STRONG_CUT 以上、または GSM そのままの最大風速が STRONG_GSM 以上。"""
    g = pd.to_numeric(gsm_ws, errors="coerce")
    return (pd.to_numeric(prob, errors="coerce") >= STRONG_CUT) | (pd.Series(g) >= STRONG_GSM).to_numpy()


def to8(u, v):
    if pd.isna(u) or pd.isna(v):
        return ""
    deg = np.rad2deg(np.arctan2(-u, -v)) % 360
    return DIR8[int(((deg + 22.5) % 360) // 45)]


def r10(p):
    """確率を10%刻みに（メールの予報と同じ丸め方）。"""
    return int(round(float(p) * 10) * 10)


def build(save=True):
    lg = pd.read_csv(LOGS / "forecast_log.csv", parse_dates=["target"]).drop_duplicates("target", keep="last")
    ob = pd.read_csv(DATA / "targets_jma.csv", parse_dates=["date"], index_col="date")
    cols = ["tmin_0_9", "tmax_9_18", "ws_max", "rain_0_24", "rain_flag", "wd8_6_18"] + \
           [f"rain6_{k}" for k in range(1, 5)] + [f"rain6f_{k}" for k in range(1, 5)]
    v = lg.merge(ob[cols].add_suffix("_obs"), left_on="target", right_index=True, how="inner")
    v = v.dropna(subset=["tmax_9_18_obs"]).sort_values("target")
    o = pd.DataFrame({
        "target": v["target"].dt.date,
        "tmin_fc": v["tmin_0_9"], "tmin_obs": v["tmin_0_9_obs"],
        "tmax_fc": v["tmax_9_18"], "tmax_obs": v["tmax_9_18_obs"],
        "ws_fc": v["ws_max"], "ws_obs": v["ws_max_obs"],
        "strong_fc": v["strong"], "strong_obs": (v["ws_max_obs"] >= 10).astype(float).where(v["ws_max_obs"].notna()),
        "rain_fc": v["rain_flag"], "rain_obs": v["rain_flag_obs"], "rain_mm": v["rain_0_24_obs"],
        "wd_fc": [to8(a, b) for a, b in zip(v["u_obs"], v["v_obs"])],
        "wd_obs": v["wd8_6_18_obs"].fillna(""),
        "gsm_tmin": v["gsm_tmin"], "gsm_tmax": v["gsm_tmax"], "gsm_ws": v["gsm_ws"]})
    for k in range(1, 5):
        o[f"rain6_fc_{k}"] = v[f"rain6f_{k}"].to_numpy()
        o[f"rain6_obs_{k}"] = v[f"rain6f_{k}_obs"].to_numpy()
        o[f"rain6_mm_{k}"] = v[f"rain6_{k}_obs"].to_numpy()
    o["tmin_err"] = o["tmin_fc"] - o["tmin_obs"]
    o["tmax_err"] = o["tmax_fc"] - o["tmax_obs"]
    o["ws_err"] = o["ws_fc"] - o["ws_obs"]
    o = o.reset_index(drop=True)
    if save:
        o.round(3).to_csv(LOGS / "verify.csv", index=False)
    return o


def yn(x):
    return "" if pd.isna(x) else ("あり" if x == 1 else "なし")


def day_report(r):
    six_fc = " / ".join(f"{r10(r[f'rain6_fc_{k}'])}" for k in range(1, 5))
    six_mm = " / ".join("—" if pd.isna(r[f"rain6_mm_{k}"]) else f"{r[f'rain6_mm_{k}']:.1f}" for k in range(1, 5))
    wd_ok = "" if not r["wd_obs"] else ("（一致）" if r["wd_fc"] == r["wd_obs"] else "（不一致）")
    return [
        f"■ {r['target']:%-m月%-d日} の答え合わせ（誤差 = 予報 − 実際）",
        f"  最低気温  予報 {r['tmin_fc']:.1f}℃ / 実際 {r['tmin_obs']:.1f}℃ / 誤差 {r['tmin_err']:+.1f}",
        f"  最高気温  予報 {r['tmax_fc']:.1f}℃ / 実際 {r['tmax_obs']:.1f}℃ / 誤差 {r['tmax_err']:+.1f}",
        f"  降水      予報 {r10(r['rain_fc'])}% / 実際 {r['rain_mm']:.1f}mm → {yn(r['rain_obs'])}（1mm以上で「あり」）",
        f"    6時間ごと（0-6 / 6-12 / 12-18 / 18-24時）",
        f"      予報 {six_fc} %",
        f"      実際 {six_mm} mm",
        f"  最大風速  予報 {r['ws_fc']:.1f}m/s / 実際 {r['ws_obs']:.1f}m/s / 誤差 {r['ws_err']:+.1f}",
        f"    10m/s以上 予報 {r10(r['strong_fc'])}%（{'あり' if bool(strong_flag(r['strong_fc'], r['gsm_ws'])) else 'なし'}）"
        f" / 実際 {yn(r['strong_obs'])}",
        f"  風向（6〜18時） 予報 {r['wd_fc']} / 実際 {r['wd_obs'] or '—'}{wd_ok}",
    ]


def six_stack(v):
    return pd.concat([pd.DataFrame({"fc": v[f"rain6_fc_{k}"], "obs": v[f"rain6_obs_{k}"]})
                      for k in range(1, 5)]).dropna()


def summary(v, title, gsm=False):
    L = [f"■ {title}（{len(v)} 日）"]
    if len(v) == 0:
        return L
    for key, name, unit in [("tmin", "最低気温", "℃"), ("tmax", "最高気温", "℃"), ("ws", "最大風速", "m/s")]:
        e = v[f"{key}_err"].dropna()
        line = (f"  {name}  平均誤差 {e.abs().mean():.2f}{unit}（試験期間 {TEST[key]:.2f}）"
                f" / 偏り {e.mean():+.2f}")
        if gsm:
            g = (v[f"gsm_{key}"] - v[f"{key}_obs"]).dropna()
            line += f" / GSM そのまま {g.abs().mean():.2f}"
        L.append(line)
    rv = v.dropna(subset=["rain_obs"])
    if len(rv):
        acc = ((rv["rain_fc"] >= 0.5) == (rv["rain_obs"] == 1)).mean()
        L.append(f"  降水（1日）  一致率 {acc:.0%}（試験期間 {TEST['rain_acc']:.0%}） / 降った日 {int(rv['rain_obs'].sum())} 日")
    s = six_stack(v)
    if len(s):
        wet, dry = s[s["obs"] == 1], s[s["obs"] == 0]
        line = f"  降水（6時間ごと）  降った区間 {len(wet)}"
        if len(wet):
            line += f"（予報の平均 {wet['fc'].mean():.0%}）"
        line += f" / 降らなかった区間 {len(dry)}"
        if len(dry):
            line += f"（予報の平均 {dry['fc'].mean():.0%}）"
        L.append(line)
    sv = v.dropna(subset=["strong_obs"])
    if len(sv):
        f, o = pd.Series(strong_flag(sv["strong_fc"], sv["gsm_ws"]), index=sv.index), sv["strong_obs"] == 1
        L.append(f"  10m/s以上の風  実際にあった日 {int(o.sum())} / 的中 {int((f & o).sum())}"
                 f" / 見逃し {int((~f & o).sum())} / 空振り {int((f & ~o).sum())}")
    wv = v[v["wd_obs"] != ""]
    if len(wv):
        L.append(f"  風向（8方位）  一致 {int((wv['wd_fc'] == wv['wd_obs']).sum())} / {len(wv)} 日")
    return L


TOL = {"tmin": 2.0, "tmax": 2.0, "ws": 2.0}        # 許容できる誤差（2026-12-21 決定：気温 ±2℃、風速 ±2m/s）
TOL_GOAL = 0.9                                     # 目標：範囲内に収まる日の割合
TOL_NAME = {"tmin": ("最低気温", "℃"), "tmax": ("最高気温", "℃"), "ws": ("最大風速", "m/s")}


def tolerance_lines(v, title):
    """許容範囲内に収まった日の割合（目標 TOL_GOAL）。"""
    L = [f"  {title}"]
    for key, (name, unit) in TOL_NAME.items():
        e = v[f"{key}_err"].dropna()
        if len(e) == 0:
            continue
        ok = int((e.abs() <= TOL[key]).sum())
        rate = ok / len(e)
        L.append(f"    {name}（±{TOL[key]:.0f}{unit}）  {ok} / {len(e)} 日（{rate:.0%}）"
                 f" → {'目標達成' if rate >= TOL_GOAL else '目標未達'}")
    return L


def big_misses(v):
    """許容範囲を外れた日（大外れ）。原因の手がかりとして、GSM そのままの誤差・降水・前日からの変化を付ける。"""
    v = v.sort_values("target").reset_index(drop=True)
    t = pd.to_datetime(v["target"])
    prev_ok = (t - t.shift(1)).dt.days == 1
    rows = []
    for i, r in v.iterrows():
        for key, (name, unit) in TOL_NAME.items():
            e = r[f"{key}_err"]
            if pd.isna(e) or abs(e) <= TOL[key]:
                continue
            g = r[f"gsm_{key}"] - r[f"{key}_obs"]
            d = r[f"{key}_obs"] - v.loc[i - 1, f"{key}_obs"] if i > 0 and prev_ok[i] else np.nan
            rows.append({"target": r["target"], "name": name, "unit": unit, "err": e, "gsm_err": g,
                         "rain": r["rain_obs"], "change": d})
    return pd.DataFrame(rows)


def big_miss_lines(v, start=None):
    """start 以降の大外れ（前日からの変化は start より前の日も使って求める）。"""
    b = big_misses(v)
    if start is not None and not b.empty:
        b = b[pd.to_datetime(b["target"]) >= pd.Timestamp(start)]
    if b.empty:
        return ["    なし"]
    L = []
    for _, r in b.iterrows():
        hint = []
        if pd.notna(r["change"]):
            hint.append(f"前日から {r['change']:+.1f}{r['unit']}")
        if pd.notna(r["gsm_err"]):
            hint.append(f"GSM そのまま {r['gsm_err']:+.1f}")
        if pd.notna(r["rain"]):
            hint.append("降水あり" if r["rain"] == 1 else "降水なし")
        L.append(f"    {pd.Timestamp(r['target']):%-m/%-d}  {r['name']} {r['err']:+.1f}{r['unit']}"
                 + (f"（{' / '.join(hint)}）" if hint else ""))
    return L


def watch(v):
    """注視している3点。目安に達したものに「要検討」を付ける。"""
    L = ["■ 注視している点"]
    wet = v[v["rain_obs"] == 1]
    e = wet["ws_err"].dropna()
    under = int((e <= -1.5).sum())
    flag = "要検討" if under >= 3 else "様子見"
    L.append(f"  1. 降水の日の風速  {len(e)} 日中 {under} 日で 1.5m/s 以上弱く予報"
             + (f"（偏り {e.mean():+.2f}）" if len(e) else "") + f" → {flag}（目安: 3回以上）")
    sv = v.dropna(subset=["strong_obs"])
    flag = pd.Series(strong_flag(sv["strong_fc"], sv["gsm_ws"]), index=sv.index)
    miss = int((~flag & (sv["strong_obs"] == 1)).sum())
    L.append(f"  2. 10m/s以上の見逃し  {miss} 回 → {'要検討' if miss >= 3 else '様子見'}"
             f"（目安: 3回以上で基準を見直し。基準は確率 30% 以上または GSM {STRONG_GSM:.0f}m/s 以上）")
    s = six_stack(v)
    wet6 = s[s["obs"] == 1]
    if len(wet6):
        low = wet6["fc"].mean() < 0.3
        L.append(f"  3. 6時間ごとの降水  降った {len(wet6)} 区間の予報の平均 {wet6['fc'].mean():.0%}"
                 f" → {'要検討' if low and len(wet6) >= 4 else '様子見'}（目安: 4区間以上で平均 30% 未満）")
    else:
        L.append("  3. 6時間ごとの降水  降った区間はまだありません")
    return L
