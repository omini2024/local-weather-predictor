#!/usr/bin/env python3
"""
段階8(D2): 高層気象（指定気圧面・日ごと）の取得
  python3 fetch_upper.py --check   # 各地点 2024年1月 9時 850hPa を確認
  python3 fetch_upper.py           # 1991-01〜先月、全地点・9時/21時・850hPa（約45分）
出力: data/upper_<key>_<hPa>.csv（列: date, hour, p, hgt, t, rh, ws, wd）
"""
import argparse
import re
import sys
import time
from datetime import date
from io import StringIO

import pandas as pd
import requests

from fetch_jma_daily import DATA, RAW, UA, WAIT_SEC, months, to_number

URL = "https://www.data.jma.go.jp/stats/etrn/upper/view/daily_usp.php"
STATIONS = {"sapporo": ("札幌", 47412), "wakkanai": ("稚内", 47401)}
HOURS = (9, 21)
COLS = {"気圧": "p", "高度": "hgt", "気温": "t", "相対湿度": "rh", "風速": "ws", "風向": "wd"}


def fetch(key, point, atm, hour, y, m, s):
    cache = RAW / "upper" / f"{key}_{atm}_{hour:02d}" / f"{y:04d}-{m:02d}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    r = s.get(URL, params=dict(year=y, month=m, day="", hour=hour, atm=atm,
                               point=point, view=""), headers=UA, timeout=30)
    r.raise_for_status()
    r.encoding = "utf-8"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(r.text, encoding="utf-8")
    time.sleep(WAIT_SEC)
    return r.text


def parse(html, y, m):
    tables = pd.read_html(StringIO(html), match="気温")
    df = next(t for t in tables if any("日" == str(c if not isinstance(c, tuple) else c[0]).strip()
                                       for c in t.columns))
    df.columns = [str(c[-1] if isinstance(c, tuple) else c) for c in df.columns]
    ren = {}
    for c in df.columns:
        for jp, en in COLS.items():
            if jp in c:
                ren[c] = en
    day = df.columns[0]
    df = df[pd.to_numeric(df[day], errors="coerce").notna()].copy()
    out = pd.DataFrame({"date": pd.to_datetime({"year": y, "month": m,
                                                "day": df[day].astype(int)})})
    for c, en in ren.items():
        out[en] = df[c].map(to_number).to_numpy()
    return out


def heading(html):
    mt = re.search(r">([^<>]{0,30}\d{4}年\d{1,2}月\d{1,2}時[^<>]{0,30})<", html)
    return re.sub(r"\s+", " ", mt.group(1)).strip() if mt else "(見出しが見つからない)"


def main():
    t = date.today()
    prev = f"{t.year - 1}-12" if t.month == 1 else f"{t.year}-{t.month - 1:02d}"
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="1991-01")
    ap.add_argument("--end", default=prev)
    ap.add_argument("--levels", nargs="+", type=int, default=[850])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    with requests.Session() as s:
        if a.check:
            ok = True
            for key, (name, point) in STATIONS.items():
                html = fetch(key, point, a.levels[0], 9, 2024, 1, s)
                h = heading(html)
                try:
                    df = parse(html, 2024, 1)
                    info = f"行数={len(df)} 列={list(df.columns)} 1日目={df.iloc[0].drop('date').to_dict()}"
                except Exception as e:
                    df, info = [], f"表の読み取り失敗: {e}"
                good = name in h and f"{a.levels[0]}" in h and len(df) == 31
                ok &= good
                print(f"{'OK ' if good else 'NG '} {key:<9} 見出し={h}\n     {info}")
            sys.exit(0 if ok else 1)

        for atm in a.levels:
            for key, (name, point) in STATIONS.items():
                frames, errors = [], []
                for hour in HOURS:
                    for y, m in months(a.start, a.end):
                        try:
                            d = parse(fetch(key, point, atm, hour, y, m, s), y, m)
                            d.insert(1, "hour", hour)
                            frames.append(d)
                            print(f"\r{name} {atm}hPa {hour}時 {y}-{m:02d}", end="", flush=True)
                        except Exception as e:
                            errors.append(f"{hour}時 {y}-{m:02d}")
                            print(f"\n{name} {atm}hPa {hour}時 {y}-{m:02d} 失敗: {e}", file=sys.stderr)
                df = pd.concat(frames, ignore_index=True).sort_values(["date", "hour"])
                df.to_csv(DATA / f"upper_{key}_{atm}.csv", index=False)
                miss = df.drop(columns=["date", "hour"]).isna().mean().max()
                print(f"\r{name} {atm}hPa: {df.date.min().date()}〜{df.date.max().date()} "
                      f"{len(df)}件  欠測率 最大 {miss:.3f}" + (f"  失敗 {len(errors)}件" if errors else ""))


if __name__ == "__main__":
    main()
