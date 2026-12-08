#!/usr/bin/env python3
"""
数値予報（Open-Meteo Previous Runs API）の取得 — 網走地点
「1日前に出された予報」(previous_day1) を取得し、日ごとの値に集計する。
  python3 fetch_nwp.py --check   # 変数が取れるか / MSM がいつから取れるかを確認
  python3 fetch_nwp.py           # GSM 2018-01-01〜先月末を年ごとに取得
"""
import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LAT, LON = 44.017, 144.278
DATA = Path("data")
BASE_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "pressure_msl",
             "wind_speed_10m", "wind_direction_10m", "precipitation", "cloud_cover",
             "temperature_850hPa", "wind_speed_850hPa", "wind_direction_850hPa",
             "temperature_925hPa"]
LEAD = "previous_day1"


def request(model, var_names, start, end):
    params = dict(latitude=LAT, longitude=LON, hourly=",".join(var_names), models=model,
                  start_date=start, end_date=end, timezone="Asia/Tokyo", wind_speed_unit="ms")
    r = requests.get(URL, params=params, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def valid_vars(model, day="2018-06-01", verbose=True):
    """変数を1つずつ試し、値が取れるものだけ返す。"""
    ok = []
    for v in BASE_VARS:
        name = f"{v}_{LEAD}"
        try:
            h = request(model, [name], day, day)["hourly"]
            vals = next(x for k, x in h.items() if k != "time")
            n = sum(x is not None for x in vals)
            if n > 0:
                ok.append(name)
            msg = f"値あり {n}/24"
        except RuntimeError:
            msg = "使えない変数"
        if verbose:
            print(f"  {name:<40} {msg}")
        time.sleep(0.3)
    return ok


def check():
    print("■ GSM 2018-06-01 の各変数")
    valid_vars("jma_gsm")
    print("\n■ MSM の previous_day1 がいつから取れるか（気温のみ）")
    for d in ["2023-01-01", "2023-07-01", "2024-01-01", "2024-03-01", "2024-07-01"]:
        try:
            v = request("jma_msm", [f"temperature_2m_{LEAD}"], d, d)["hourly"]
            v = next(x for k, x in v.items() if k != "time")
            print(f"  {d}: 値あり {sum(x is not None for x in v)}/24")
        except RuntimeError as e:
            print(f"  {d}: 失敗 {e}")


def to_daily(h):
    h = h.copy()
    h["date"] = h.index.normalize()
    rad = np.deg2rad(h["wind_direction_10m"])
    h["u10"] = -h["wind_speed_10m"] * np.sin(rad)
    h["v10"] = -h["wind_speed_10m"] * np.cos(rad)
    if "wind_direction_850hPa" in h:
        r8 = np.deg2rad(h["wind_direction_850hPa"])
        h["u850"] = -h["wind_speed_850hPa"] * np.sin(r8)
        h["v850"] = -h["wind_speed_850hPa"] * np.cos(r8)
    g = h.groupby("date")
    d = pd.DataFrame({
        "nwp_tmax": g["temperature_2m"].max(),
        "nwp_tmin": g["temperature_2m"].min(),
        "nwp_tmean": g["temperature_2m"].mean(),
        "nwp_rh": g["relative_humidity_2m"].mean(),
        "nwp_td": g["dew_point_2m"].mean(),
        "nwp_msl": g["pressure_msl"].mean(),
        "nwp_ws_mean": g["wind_speed_10m"].mean(),
        "nwp_ws_max": g["wind_speed_10m"].max(),
        "nwp_u10": g["u10"].mean(),
        "nwp_v10": g["v10"].mean(),
        "nwp_rain": g["precipitation"].sum(min_count=1),
        "nwp_cloud": g["cloud_cover"].mean(),
        "nwp_count": g["temperature_2m"].count(),
    })
    day = h[(h.index.hour >= 9) & (h.index.hour <= 15)].groupby("date")
    d["nwp_u10_day"] = day["u10"].mean()
    d["nwp_v10_day"] = day["v10"].mean()
    d["nwp_cloud_day"] = day["cloud_cover"].mean()
    for c, src in [("nwp_t850", "temperature_850hPa"), ("nwp_t925", "temperature_925hPa"),
                   ("nwp_u850", "u850"), ("nwp_v850", "v850")]:
        if src in h:
            d[c] = g[src].mean()
    return d


def main():
    t = date.today()
    first = date(t.year, t.month, 1)
    last_month_end = (pd.Timestamp(first) - pd.Timedelta(days=1)).date().isoformat()
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", default="jma_gsm")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=last_month_end)
    a = ap.parse_args()
    if a.check:
        check()
        return

    names = valid_vars(a.model, day=a.start, verbose=False)
    print("取得する変数:", [n.replace(f"_{LEAD}", "") for n in names])
    frames = []
    y0, y1 = int(a.start[:4]), int(a.end[:4])
    for y in range(y0, y1 + 1):
        s = a.start if y == y0 else f"{y}-01-01"
        e = a.end if y == y1 else f"{y}-12-31"
        try:
            j = request(a.model, names, s, e)
        except RuntimeError as err:
            sys.exit(f"{y} 年の取得に失敗: {err}")
        h = pd.DataFrame(j["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        h = h.set_index("time")
        h.columns = [c.replace(f"_{LEAD}", "").replace(f"_{a.model}", "") for c in h.columns]
        frames.append(h)
        print(f"{y}: {s}〜{e}  {len(h)} 時刻  気温の欠測 {h['temperature_2m'].isna().mean():.3f}",
              flush=True)
        time.sleep(1)

    hourly = pd.concat(frames).sort_index()
    hourly.to_csv(DATA / f"nwp_{a.model}_hourly.csv")
    daily = to_daily(hourly)
    daily = daily[daily["nwp_count"] >= 20].drop(columns="nwp_count")
    daily.index.name = "date"
    daily.to_csv(DATA / f"nwp_{a.model}_daily.csv")
    print(f"\n日別 {len(daily)} 日  {daily.index.min().date()}〜{daily.index.max().date()}")
    print("列:", list(daily.columns))


if __name__ == "__main__":
    main()
