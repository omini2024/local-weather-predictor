#!/usr/bin/env python3
"""
毎日の予報（翌日・網走）
  python3 predict_daily.py                    # 本番: データを更新し、明日の予報を出して記録する（17時半以降に実行）
  python3 predict_daily.py --asof 2025-07-10  # 試験: 通信せず、保存済みデータでその日の夕方に出したはずの予報を作る
"""
import argparse
import io
import json
import os
import smtplib
import sys
import traceback
from contextlib import redirect_stdout
from email.mime.text import MIMEText
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

import ops_features as F
try:
    import seq_kalman as SK                 # 影の運用（無くても予報は出る）
except Exception:
    SK = None
try:
    import west_alert as WA                 # 西風注意（試行）（無くても予報は出る）
except Exception:
    WA = None
try:
    import heavy_precip as HP               # 多い降水のおそれ（試行）（無くても予報は出る）
except Exception:
    HP = None
from verify_ops import STRONG_GSM
from train_ops import NWP_OF, bias_feats, debias, net_pred, ridge_pred

DATA, LOGS = Path("data"), Path("logs")
JST = timezone(timedelta(hours=9))
UA = {"User-Agent": "Mozilla/5.0 (personal research script)"}
LAT, LON = 44.017, 144.278
AMEDAS_NO = "17341"
HIST_DAYS = 100
DIR8 = ["北", "北東", "東", "南東", "南", "南西", "西", "北西"]
GSM_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "pressure_msl",
            "wind_speed_10m", "wind_direction_10m", "precipitation", "cloud_cover"]
STATIONS = {"abashiri": (17, 47409), "monbetsu": (17, 47435), "asahikawa": (12, 47407),
            "obihiro": (20, 47417), "kushiro": (19, 47418), "nemuro": (18, 47420)}


def get(url, **params):
    r = requests.get(url, params=params, headers=UA, timeout=60)
    r.raise_for_status()
    r.encoding = "utf-8"
    return r


def update_daily(today):
    from fetch_jma_daily import parse_month, to_number
    months = sorted({(d.year, d.month) for d in [today.replace(day=1) - timedelta(days=1), today]})
    for key, (prec, block) in STATIONS.items():
        base = "abashiri_daily" if key == "abashiri" else f"{key}_daily"
        raw_f, num_f = DATA / f"{base}_raw.csv", DATA / f"{base}.csv"
        raw = pd.read_csv(raw_f, parse_dates=["date"])
        new = []
        for y, m in months:
            html = get("https://www.data.jma.go.jp/stats/etrn/view/daily_s1.php", prec_no=prec,
                       block_no=block, year=y, month=m, day="", view="").text
            try:
                new.append(parse_month(html, y, m))
            except Exception:
                pass
        if not new:
            continue
        raw = pd.concat([raw, *new]).drop_duplicates("date", keep="last").sort_values("date")
        raw = raw[raw.date.dt.date < today]
        raw.to_csv(raw_f, index=False)
        num = raw.copy()
        for c in num.columns:
            if c != "date" and "天気概況" not in c:
                num[c] = num[c].map(to_number)
        num.to_csv(num_f, index=False)


def update_10min(today):
    from fetch_10min import fetch, parse
    f = DATA / "abashiri_10min.csv"
    old = pd.read_csv(f, parse_dates=["time"])
    last = (old.time.max() - pd.Timedelta(minutes=1)).date()
    days = pd.date_range(last + timedelta(days=1), today - timedelta(days=1), freq="D")
    if len(days) == 0:
        return
    with requests.Session() as s:
        new = [parse(fetch(d.date(), s), d.date()) for d in days]
    out = pd.concat([old, *new]).drop_duplicates("time", keep="last").sort_values("time")
    out.to_csv(f, index=False)


def update_nwp_prev(today):
    from fetch_nwp import request, to_daily
    hf = DATA / "nwp_jma_gsm_hourly.csv"
    old = pd.read_csv(hf, parse_dates=["time"]).set_index("time")
    start = (old.index.max() - pd.Timedelta(days=2)).date().isoformat()
    names = [f"{v}_previous_day1" for v in GSM_VARS]
    j = request("jma_gsm", names, start, today.isoformat())
    h = pd.DataFrame(j["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h = h.set_index("time")
    h.columns = [c.replace("_previous_day1", "").replace("_jma_gsm", "") for c in h.columns]
    h = h.dropna(subset=["temperature_2m"])
    hourly = pd.concat([old[~old.index.isin(h.index)], h]).sort_index()
    hourly.to_csv(hf)
    daily = to_daily(hourly)
    daily = daily[daily["nwp_count"] >= 20].drop(columns="nwp_count")
    daily.index.name = "date"
    daily.to_csv(DATA / "nwp_jma_gsm_daily.csv")


def rebuild_targets():
    import make_targets as M
    M.from_obs().to_csv(DATA / "targets_jma.csv")
    M.from_nwp().to_csv(DATA / "nwp_jma_gsm_jma.csv")


def gsm_forecast_hourly():
    j = get("https://api.open-meteo.com/v1/forecast", latitude=LAT, longitude=LON,
            hourly=",".join(GSM_VARS), models="jma_gsm", timezone="Asia/Tokyo",
            wind_speed_unit="ms", forecast_days=3).json()
    h = pd.DataFrame(j["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h = h.set_index("time")
    h.columns = [c.replace("_jma_gsm", "") for c in h.columns]
    return h


def nwp_rows_from_hourly(h, day):
    from fetch_nwp import to_daily
    import make_targets as M
    nd = to_daily(h).drop(columns="nwp_count")
    rad = np.deg2rad(h["wind_direction_10m"])
    u, v = -h["wind_speed_10m"] * np.sin(rad), -h["wind_speed_10m"] * np.cos(rad)
    nj = {}
    g, ok = M.window(h["temperature_2m"], 9, 18, 9); nj["nwp_tmax_9_18"] = g.max().where(ok)
    g, ok = M.window(h["temperature_2m"], 0, 9, 9); nj["nwp_tmin_0_9"] = g.min().where(ok)
    g, ok = M.window(h["precipitation"], 0.01, 24, 24); nj["nwp_rain_0_24"] = g.sum().where(ok)
    for k, (a, b) in enumerate([(0.01, 6), (6.01, 12), (12.01, 18), (18.01, 24)], 1):
        g, ok = M.window(h["precipitation"], a, b, 6); nj[f"nwp_rain6_{k}"] = g.sum().where(ok)
    g, ok = M.window(h["wind_speed_10m"], 0.01, 24, 24); nj["nwp_ws_max"] = g.max().where(ok)
    gu, ok = M.window(u, 6.01, 18, 12); gv, _ = M.window(v, 6.01, 18, 12)
    um, vm = gu.mean().where(ok), gv.mean().reindex(gu.mean().index)
    nj["nwp_wd_deg_6_18"] = np.rad2deg(np.arctan2(-um, -vm)) % 360
    nj["nwp_u_6_18"], nj["nwp_v_6_18"] = um, vm
    g, ok = M.window(h["cloud_cover"], 6.01, 18, 12); nj["nwp_cloud_6_18"] = g.mean().where(ok)
    g, ok = M.window(h["relative_humidity_2m"], 0.01, 24, 24); nj["nwp_rh_0_24"] = g.mean().where(ok)
    nj = pd.DataFrame(nj)
    d = pd.Timestamp(day)
    return nd.reindex([d]), nj.reindex([d])


def amedas_today(today, until_hour=17):
    rows = {}
    for h3 in range(0, until_hour + 1, 3):
        url = f"https://www.jma.go.jp/bosai/amedas/data/point/{AMEDAS_NO}/{today:%Y%m%d}_{h3:02d}.json"
        try:
            rows.update(get(url).json())
        except Exception:
            pass
    rec = []
    for k, v in rows.items():
        t = pd.Timestamp(datetime.strptime(k, "%Y%m%d%H%M%S"))
        val = lambda name: (v.get(name) or [np.nan])[0]
        code = val("windDirection")
        rec.append({"time": t, "T": val("temp"), "RH": val("humidity"), "P": val("normalPressure"),
                    "ws": val("wind"), "calm": code == 0,
                    "deg": np.nan if pd.isna(code) or code == 0 else (int(code) % 16) * 22.5,
                    "sun": val("sun10m")})
    tm = pd.DataFrame(rec).set_index("time").sort_index()
    tm = tm[tm.index <= pd.Timestamp(today) + pd.Timedelta(hours=until_hour)]
    for c in ["T", "RH", "P", "ws", "deg", "sun"]:
        tm[c] = pd.to_numeric(tm[c], errors="coerce")
    return tm


def station_daily():
    def p(key):
        f = DATA / ("abashiri_daily.csv" if key == "abashiri" else f"{key}_daily.csv")
        return pd.read_csv(f, parse_dates=["date"], index_col="date")
    a = p("abashiri")
    ps = {k: p(k)["気圧(hPa)_海面_平均"] for k in STATIONS}
    s = pd.DataFrame({"t_max": a["気温(℃)_最高"], "t_min": a["気温(℃)_最低"], "p_sea": ps["abashiri"]})
    s["dp_ns"] = ps["kushiro"] - ps["monbetsu"]
    s["dp_ew"] = ps["nemuro"] - ps["asahikawa"]
    s["dp_sw_ne"] = ps["obihiro"] - ps["abashiri"]
    s["dp_coast"] = ps["abashiri"] - ps["monbetsu"]
    s["dp1_abs"] = ps["abashiri"].asfreq("D").diff()
    return s


def predict(bundle, X, Y):
    out = pd.DataFrame(index=X.index)
    clipped = pd.Series(0, index=X.index)
    for name, m in bundle["models"].items():
        sc = m["scaler"]
        Xe = pd.concat([X, bias_feats(X, Y, name)], axis=1).reindex(columns=sc["cols"])
        z = (Xe.fillna(pd.Series(sc["med"])) - pd.Series(sc["mu"])) / pd.Series(sc["sd"])
        clipped = np.maximum(clipped, (z.abs() > bundle["z_limit"]).sum(axis=1))
        Z = z.clip(-bundle["z_limit"], bundle["z_limit"]).to_numpy(np.float32)
        preds = []
        if "ridge" in m:
            preds.append(ridge_pred(Z, np.array(m["ridge"]["w"])))
        if "logistic" in m:
            preds.append(net_pred(Z, m["logistic"], "prob"))
        if "mlp" in m:
            preds.append(np.mean([net_pred(Z, n, m["kind"]) for n in m["mlp"]], axis=0))
        p = np.mean(preds, axis=0)
        if m["debias"]:
            y = Y[name].reindex(X.index).to_numpy(dtype=float) if name in Y else np.full(len(X), np.nan)
            p = debias(p, y, m["debias"])
        out[name] = p
    out["clipped"] = clipped
    return out


def to8(u, v):
    deg = np.rad2deg(np.arctan2(-u, -v)) % 360
    return DIR8[int(((deg + 22.5) % 360) // 45)]


# 警戒の段階：気象庁の警報・注意報発表基準（網走市・陸上、平均風速）に照らした自作の目安。
# 公式の注意報・警報ではない（気象業務法上、気象庁以外は警報を出せないため「〜級」と表記する）。
ALERT_WS = {"警報級": (20.0, 18.0), "注意報級": (12.0, 10.0)}   # (通常, 雪による視程障害を伴う)
SNOW_RAIN_P, SNOW_TMAX = 0.5, 2.0   # 雪を伴うとみなす目安：降水確率 50% 以上かつ最高気温 2℃ 以下


def alert_level(ws, snow):
    """最大風速 ws と雪の有無から (段階, 理由) を返す。該当なしは (None, "")。"""
    for lv, (th_n, th_s) in ALERT_WS.items():          # 警報級から順に判定
        th = th_s if snow else th_n
        if ws >= th:
            kind = {"警報級": "暴風雪" if snow else "暴風", "注意報級": "風雪" if snow else "強風"}[lv]
            return lv, f"{kind}：最大 {ws:.1f}m/s ≥ {th:.0f}m/s"
    return None, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", help="試験用: この日の17時に予報を出したものとして、保存済みデータだけで計算")
    ap.add_argument("--mail", action="store_true", help="結果をメールで送る（設定は環境変数）")
    a = ap.parse_args()
    live = a.asof is None
    today = datetime.now(JST).date() if live else date.fromisoformat(a.asof)
    target = today + timedelta(days=1)
    D_hist = pd.date_range(today - timedelta(days=HIST_DAYS), today, freq="D")
    D_all = D_hist.append(pd.DatetimeIndex([pd.Timestamp(target)]))

    if live:
        print("データを更新しています…", flush=True)
        update_daily(today)
        update_10min(today)
        update_nwp_prev(today)
        rebuild_targets()

    bundle = torch.load("models/ops/bundle.pt", weights_only=False)
    tg = pd.read_csv(DATA / "targets_jma.csv", parse_dates=["date"], index_col="date")
    nd = pd.read_csv(DATA / "nwp_jma_gsm_daily.csv", parse_dates=["date"], index_col="date")
    nj = pd.read_csv(DATA / "nwp_jma_gsm_jma.csv", parse_dates=["date"], index_col="date")
    tm = F.tenmin_from_etrn()

    if live:
        h_fc = gsm_forecast_hourly()
        nd_t, nj_t = nwp_rows_from_hourly(h_fc, target)
        gsm_today_tmax = nwp_rows_from_hourly(h_fc, today)[1]["nwp_tmax_9_18"].iloc[0]
        tm_today = amedas_today(today)
        tm = pd.concat([tm[tm.index < pd.Timestamp(today) + pd.Timedelta(minutes=1)], tm_today])
        tm = tm[~tm.index.duplicated(keep="last")].sort_index()
        LOGS.mkdir(exist_ok=True)
        tm_today.to_csv(LOGS / f"amedas_{today:%Y%m%d}.csv")
        src = "GSM 最新の計算（Open-Meteo 予報 API）"
    else:
        nd_t, nj_t = nd.reindex([pd.Timestamp(target)]), nj.reindex([pd.Timestamp(target)])
        gsm_today_tmax = nj["nwp_tmax_9_18"].get(pd.Timestamp(today), np.nan)
        tm = tm[tm.index <= pd.Timestamp(today) + pd.Timedelta(hours=17)]
        src = "GSM 1日前の予報（保存済み）"
    tg = tg[tg.index <= pd.Timestamp(today) - pd.Timedelta(days=1)]

    nd_all = pd.concat([nd.reindex(D_hist), nd_t])
    nj_all = pd.concat([nj.reindex(D_hist), nj_t])
    X = F.assemble(D_all, F.nwp_feats(D_all, nd_all, nj_all), F.latest_feats(D_all, tm),
                   F.station_feats(D_all, station_daily()))
    Y = tg.reindex(D_all)
    rad = np.deg2rad(Y["wd_deg_6_18"])
    Y["u_obs"], Y["v_obs"] = -Y["wspd_vec_6_18"] * np.sin(rad), -Y["wspd_vec_6_18"] * np.cos(rad)
    Y["strong"] = (Y["ws_max"] >= 10).astype(float).where(Y["ws_max"].notna())
    P = predict(bundle, X, Y)
    p, x = P.loc[pd.Timestamp(target)], X.loc[pd.Timestamp(target)]

    notes = []
    if p["clipped"] > 0:
        notes.append("入力が学習の範囲を超えています（極端な気象の可能性）。気象庁の情報を確認してください")
    if pd.notna(gsm_today_tmax) and abs(x["nwp_tmax_9_18"] - gsm_today_tmax) >= 6:
        notes.append(f"GSM が日中の最高気温の大きな変化を予報しています（今日 {gsm_today_tmax:.1f}℃ → 明日 {x['nwp_tmax_9_18']:.1f}℃）。いつもより外れやすい日です")
    if x["nwp_ws_max"] >= 8:
        notes.append(f"（参考）GSM が強めの風（最大 {x['nwp_ws_max']:.1f}m/s）を予報しています")

    cut = bundle["strong_cut"]
    r10 = lambda v: int(round(float(v) * 10) * 10)
    fc = {"発表": f"{today} 17時（{src}）", "対象日": str(target),
          "朝の最低気温(0-9時)": round(float(p["tmin_0_9"]), 1),
          "日中の最高気温(9-18時)": round(float(p["tmax_9_18"]), 1),
          "降水確率 0-24時": r10(p["rain_flag"]),
          "降水確率 0-6/6-12/12-18/18-24時": [r10(p[f"rain6f_{k}"]) for k in range(1, 5)],
          "日最大風速": round(float(p["ws_max"]), 1),
          "やや強い風以上(10m/s)の確率": r10(p["strong"]),
          "強風の判定": "あり" if p["strong"] >= cut or x["nwp_ws_max"] >= STRONG_GSM else "なし",
          "日中の風向": to8(p["u_obs"], p["v_obs"]),
          "GSM そのまま 最低/最高/最大風速": [round(float(x["nwp_tmin_0_9"]), 1), round(float(x["nwp_tmax_9_18"]), 1),
                                    round(float(x["nwp_ws_max"]), 1)],
          "注意": notes}

    print(f"\n■ 網走 {target:%m月%d日} の予報（{fc['発表']}）")
    print(f"  朝の最低気温   {fc['朝の最低気温(0-9時)']:>5.1f} ℃      （GSM そのまま {fc['GSM そのまま 最低/最高/最大風速'][0]:.1f}）")
    print(f"  日中の最高気温 {fc['日中の最高気温(9-18時)']:>5.1f} ℃      （GSM そのまま {fc['GSM そのまま 最低/最高/最大風速'][1]:.1f}）")
    print(f"  降水確率       {fc['降水確率 0-24時']:>3d} %   6時間ごと {' / '.join(f'{v}%' for v in fc['降水確率 0-6/6-12/12-18/18-24時'])}")
    print(f"  日最大風速     {fc['日最大風速']:>5.1f} m/s    やや強い風以上の確率 {fc['やや強い風以上(10m/s)の確率']}%"
          f"（{int(cut * 100)}%以上または GSM {STRONG_GSM:.0f}m/s以上で強風あり → {fc['強風の判定']}）")
    print(f"  日中の風向     {fc['日中の風向']}")
    sh = None
    if live:                                    # 影の運用：参考値（公式の予報には影響させない）
        try:
            sh = SK.shadow(today, float(p["tmin_0_9"]), float(p["tmax_9_18"]))
            print(SK.shadow_line(sh))
        except Exception as ex:
            print(f"  参考（逐次補正）は計算できませんでした: {ex}")
    wn = None
    if live:                                    # 西風注意（試行）：公式の予報には影響させない（件名には【西風注意】と表示）
        try:
            wn = WA.evaluate(h_fc, target, today, tm)
            for line in WA.note_lines(wn):
                print(line)
        except Exception as ex:
            print(f"  西風注意（試行）は判定できませんでした: {ex}")
    hp = None
    if live:                                    # 多い降水のおそれ（試行）：公式の予報・件名には影響させない
        try:
            hp = HP.evaluate(h_fc, target)
            for line in HP.note_lines(hp):
                print(line)
        except Exception as ex:
            print(f"  多い降水のおそれ（試行）は判定できませんでした: {ex}")
    for n in notes:
        print(f"  ※ {n}")

    # 警戒の段階（補正後と GSM そのままの大きい方で判定し、見逃しを避ける）
    ws_chk = max(float(p["ws_max"]), float(x["nwp_ws_max"]))
    snow = float(p["rain_flag"]) >= SNOW_RAIN_P and float(p["tmax_9_18"]) <= SNOW_TMAX
    lv, why = alert_level(ws_chk, snow)
    tags = [lv] if lv else (["西風注意"] if wn is not None and wn.get("rule_a") else [])
    if p["clipped"] > 0:
        tags.append("要確認")
    fc["段階"] = lv or ("西風注意" if "西風注意" in tags else "なし")
    fc["件名タグ"] = tags
    if lv:
        print(f"  警戒の段階     {lv}（{why}）")
        print("  ※ 段階は気象庁の発表基準（網走市・陸上）に照らした自作の目安です。公式の注意報・警報ではありません")

    if not live:
        full = pd.read_csv(DATA / "targets_jma.csv", parse_dates=["date"], index_col="date")
        if pd.Timestamp(target) in full.index:
            o = full.loc[pd.Timestamp(target)]
            print(f"\n  （試験）実際の観測: 最低 {o['tmin_0_9']:.1f}℃  最高 {o['tmax_9_18']:.1f}℃  "
                  f"降水 {o['rain_0_24']:.1f}mm  最大風速 {o['ws_max']:.1f}m/s  風向 {o['wd8_6_18']}")
        return

    log = LOGS / "forecast_log.csv"
    row = pd.DataFrame([{"issued": datetime.now(JST).isoformat(timespec="minutes"), "target": str(target),
                         **{k: p[k] for k in bundle["models"]}, "clipped": int(p["clipped"]),
                         "gsm_tmin": x["nwp_tmin_0_9"], "gsm_tmax": x["nwp_tmax_9_18"], "gsm_ws": x["nwp_ws_max"],
                         "notes": " / ".join(notes)}])
    row.to_csv(log, mode="a", header=not log.exists(), index=False)
    (LOGS / f"forecast_{target:%Y%m%d}.json").write_text(json.dumps(fc, ensure_ascii=False, indent=1))
    if sh is not None:
        try:
            SK.log_shadow(row["issued"].iloc[0], target, float(p["tmin_0_9"]), float(p["tmax_9_18"]), sh)
        except Exception as ex:
            print(f"  参考値の記録に失敗しました: {ex}")
    if wn is not None:
        try:
            WA.log(row["issued"].iloc[0], target, wn)
        except Exception as ex:
            print(f"  西風注意の記録に失敗しました: {ex}")
    if hp is not None:
        try:
            HP.log(row["issued"].iloc[0], target, hp)
        except Exception as ex:
            print(f"  多い降水のおそれの記録に失敗しました: {ex}")

    lg = pd.read_csv(log, parse_dates=["target"]).drop_duplicates("target", keep="last")
    full = pd.read_csv(DATA / "targets_jma.csv", parse_dates=["date"], index_col="date")
    obs = full[["tmin_0_9", "tmax_9_18", "ws_max", "rain_flag"]].add_suffix("_obs")
    v = lg.merge(obs, left_on="target", right_index=True, how="inner").dropna(subset=["tmax_9_18_obs"])
    if len(v):
        ver = pd.DataFrame({"target": v["target"].dt.date,
                            "最低 誤差": v["tmin_0_9"] - v["tmin_0_9_obs"],
                            "最高 誤差": v["tmax_9_18"] - v["tmax_9_18_obs"],
                            "風速 誤差": v["ws_max"] - v["ws_max_obs"],
                            "降水確率": (v["rain_flag"] * 100).round(), "降水 実際": v["rain_flag_obs"]})
        ver.to_csv(LOGS / "verify.csv", index=False)
        print(f"\n■ これまでの成績（{len(ver)} 日）  MAE 最低 {ver['最低 誤差'].abs().mean():.2f}℃  "
              f"最高 {ver['最高 誤差'].abs().mean():.2f}℃  風速 {ver['風速 誤差'].abs().mean():.2f}m/s")
        print(ver.tail(7).round(1).to_string(index=False))
    et_all = F.tenmin_from_etrn()          # 確定値（10分値）は 1 回だけ読む
    try:
        for line in SK.report_lines():
            print(line)
    except Exception as ex:
        print(f"  参考値の成績は表示できませんでした: {ex}")
    try:
        for line in WA.report_lines(et_all):
            print(line)
    except Exception as ex:
        print(f"  西風注意の成績は表示できませんでした: {ex}")
    try:
        for line in HP.report_lines():
            print(line)
    except Exception as ex:
        print(f"  多い降水のおそれの成績は表示できませんでした: {ex}")

    chk, bad = [], []
    for f in sorted(LOGS.glob("amedas_*.csv"))[-7:]:
        d = datetime.strptime(f.stem.split("_")[1], "%Y%m%d").date()
        if d >= today:
            continue
        am = pd.read_csv(f, parse_dates=["time"]).set_index("time")
        et = et_all.reindex(am.index)
        if et["T"].notna().sum() == 0:
            continue
        dT = np.nanmax(np.abs(am["T"] - et["T"]))
        dP = np.nanmax(np.abs(am["P"] - et["P"]))
        dW = np.nanmax(np.abs(am["ws"] - et["ws"]))
        dir_ng = int(((am["deg"].fillna(-1) != et["deg"].fillna(-1)) & ~(am["calm"] & et["calm"])).sum())
        chk.append(d)
        if dT > 0.05 or dP > 0.05 or dW > 0.05 or dir_ng > 0:
            bad.append(f"  {d}: 気温の差 最大 {dT:.1f}℃  気圧 {dP:.1f}hPa  風速 {dW:.1f}m/s  風向の不一致 {dir_ng}/{len(am)}")
    if chk:
        res = "差なし" if not bad else f"差あり {len(bad)} 日"
        print(f"■ データ照合（直近 {len(chk)} 日・0〜17時、アメダス速報値と確定値）：{res}")
        for line in bad:
            print(line)


def send_mail(subject, body):
    """環境変数 SMTP_SERVER, SMTP_PORT, EMAIL_ADDRESS, EMAIL_PASSWORD, TO_EMAIL で送る。"""
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"], msg["From"], msg["To"] = subject, os.environ["EMAIL_ADDRESS"], os.environ["TO_EMAIL"]
    with smtplib.SMTP(os.environ.get("SMTP_SERVER", "smtp.gmail.com"), int(os.environ.get("SMTP_PORT", 587)),
                      timeout=60) as s:
        s.starttls()
        s.login(os.environ["EMAIL_ADDRESS"], os.environ["EMAIL_PASSWORD"])
        s.send_message(msg)


def run_and_mail():
    """予報を出し、表示した内容をそのままメールで送る。失敗したときはエラーの内容を送る。"""
    target = datetime.now(JST).date() + timedelta(days=1)
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            main()
        fc = json.loads((LOGS / f"forecast_{target:%Y%m%d}.json").read_text())
        subject = ("".join(f"【{t}】" for t in fc.get("件名タグ", [])) + f"網走 {target:%-m/%-d} の予報：最低 {fc['朝の最低気温(0-9時)']}℃ / 最高 {fc['日中の最高気温(9-18時)']}℃ / "
                   f"降水 {fc['降水確率 0-24時']}% / 風 {fc['日中の風向']} {fc['日最大風速']}m/s")
    except Exception:
        buf.write("\n\n予報の作成でエラーが起きました。\n" + traceback.format_exc())
        subject = f"網走 {target:%-m/%-d} の予報：エラー"
    body = buf.getvalue().replace("データを更新しています…\n", "")
    print(body)
    send_mail(subject, body)


if __name__ == "__main__":
    if "--mail" in sys.argv:
        run_and_mail()
    else:
        main()
