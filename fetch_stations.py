#!/usr/bin/env python3
"""
周辺の気象官署の日別値を取得（fetch_jma_daily.py と同じフォルダに置く）
  python3 fetch_stations.py --check    # 各地点1か月だけ取得し、地点名を確認
  python3 fetch_stations.py            # 1991-01〜先月を全地点取得（約30〜40分）
"""
import argparse
import re
import sys
import time
from datetime import date

import pandas as pd
import requests

from fetch_jma_daily import DATA, RAW, UA, URL, WAIT_SEC, months, parse_month, to_number

STATIONS = {
    "monbetsu": ("紋別", 17, 47435),
    "asahikawa": ("旭川", 12, 47407),
    "obihiro": ("帯広", 20, 47417),
    "kushiro": ("釧路", 19, 47418),
    "nemuro": ("根室", 18, 47420),
}


def fetch(key, prec, block, y, m, session):
    cache = RAW / key / f"{y:04d}-{m:02d}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    r = session.get(URL, params=dict(prec_no=prec, block_no=block, year=y, month=m,
                                     day="", view=""), headers=UA, timeout=30)
    r.raise_for_status()
    r.encoding = "utf-8"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(r.text, encoding="utf-8")
    time.sleep(WAIT_SEC)
    return r.text


def heading(html):
    mt = re.search(r">([^<>]{0,40}\d{4}年\d{1,2}月（日ごとの値）[^<>]{0,20})<", html)
    return re.sub(r"\s+", " ", mt.group(1)).strip() if mt else "(見出しが見つからない)"


def main():
    t = date.today()
    prev = f"{t.year - 1}-12" if t.month == 1 else f"{t.year}-{t.month - 1:02d}"
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="1991-01")
    ap.add_argument("--end", default=prev)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    with requests.Session() as s:
        if a.check:
            ok = True
            for key, (name, prec, block) in STATIONS.items():
                html = fetch(key, prec, block, 2024, 1, s)
                h = heading(html)
                try:
                    n = len(parse_month(html, 2024, 1))
                except Exception as e:
                    n, h = 0, f"{h} / 表の読み取り失敗: {e}"
                good = name in h and n == 31
                ok &= good
                print(f"{'OK ' if good else 'NG '} {key:<10} 期待={name:<4} 見出し={h}  行数={n}")
            sys.exit(0 if ok else 1)

        for key, (name, prec, block) in STATIONS.items():
            frames, errors = [], []
            for y, m in months(a.start, a.end):
                try:
                    frames.append(parse_month(fetch(key, prec, block, y, m, s), y, m))
                    print(f"\r{name} {y}-{m:02d}", end="", flush=True)
                except Exception as e:
                    errors.append(f"{y}-{m:02d}")
                    print(f"\n{name} {y}-{m:02d} 失敗: {e}", file=sys.stderr)
            raw = pd.concat(frames, ignore_index=True).sort_values("date")
            raw.to_csv(DATA / f"{key}_daily_raw.csv", index=False)
            num = raw.copy()
            for c in num.columns:
                if c != "date" and "天気概況" not in c:
                    num[c] = num[c].map(to_number)
            num.to_csv(DATA / f"{key}_daily.csv", index=False)
            miss = num.drop(columns=["date"]).select_dtypes("number").isna().mean()
            print(f"\r{name}: {num.date.min().date()}〜{num.date.max().date()} {len(num)}日  "
                  f"列{num.shape[1] - 1}  欠測率 最大 {miss.drop(miss.filter(like='風向').index).max():.3f}"
                  + (f"  失敗 {errors}" if errors else ""))


if __name__ == "__main__":
    main()
