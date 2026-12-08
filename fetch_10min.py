#!/usr/bin/env python3
"""
網走（気象官署）の10分ごとの観測値を取得
  python3 fetch_10min.py --check   # 2024-07-01 の1日分だけ取得して列を確認
  python3 fetch_10min.py           # 2018-01-01〜先月末（約3,200ページ・約1時間）
出力: data/raw/10min/YYYY-MM-DD.html（キャッシュ）, data/abashiri_10min.csv
      時刻は JST、各値はその10分間の終わりの時刻
"""
import argparse
import sys
import time
from datetime import date
from io import StringIO

import pandas as pd
import requests

from fetch_jma_daily import DATA, RAW, UA, WAIT_SEC, flatten, to_number

URL = "https://www.data.jma.go.jp/stats/etrn/view/10min_s1.php"
PREC_NO, BLOCK_NO = 17, 47409


def fetch(d, s):
    cache = RAW / "10min" / f"{d:%Y-%m-%d}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    r = s.get(URL, params=dict(prec_no=PREC_NO, block_no=BLOCK_NO, year=d.year, month=d.month,
                               day=d.day, view=""), headers=UA, timeout=30)
    r.raise_for_status()
    r.encoding = "utf-8"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(r.text, encoding="utf-8")
    time.sleep(WAIT_SEC)
    return r.text


def parse(html, d):
    df = pd.read_html(StringIO(html), attrs={"id": "tablefix1"})[0]
    df.columns = flatten(df.columns)
    tcol = df.columns[0]
    hm = df[tcol].astype(str).str.extract(r"(\d{1,2}):(\d{2})").astype(float)
    ok = hm.notna().all(axis=1)
    df, hm = df[ok].copy(), hm[ok]
    ts = pd.Timestamp(d) + pd.to_timedelta(hm[0], unit="h") + pd.to_timedelta(hm[1], unit="m")
    out = pd.DataFrame({"time": ts.to_numpy()})
    for c in df.columns[1:]:
        raw = df[c].astype(str).to_numpy()
        is_dir = c.rsplit("_", 1)[-1].strip().startswith("風向")
        out[c] = raw if is_dir else [to_number(v) for v in raw]
    return out


def main():
    t = date.today()
    end_default = (pd.Timestamp(t.replace(day=1)) - pd.Timedelta(days=1)).date().isoformat()
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default=end_default)
    a = ap.parse_args()

    with requests.Session() as s:
        if a.check:
            d = date(2024, 7, 1)
            df = parse(fetch(d, s), d)
            print(f"行数 {len(df)}（144 なら10分ごとの全時刻）")
            print("列:", list(df.columns))
            print(df.iloc[[0, 1, 53, 54, -1]].to_string())
            sys.exit(0 if len(df) == 144 else 1)

        frames, errors = [], []
        days = pd.date_range(a.start, a.end, freq="D")
        t0 = time.time()
        for i, d in enumerate(days, 1):
            try:
                frames.append(parse(fetch(d, s), d))
            except Exception:
                errors.append(f"{d:%Y-%m-%d}")
            if i % 50 == 0 or i == len(days):
                print(f"\r{d:%Y-%m-%d}  {i}/{len(days)}  経過 {time.time() - t0:.0f}s  失敗 {len(errors)}",
                      end="", flush=True)
        print()
        out = pd.concat(frames, ignore_index=True).sort_values("time")
        out.to_csv(DATA / "abashiri_10min.csv", index=False)
        print(f"{len(out)} 行  {out.time.min()}〜{out.time.max()}  取得失敗 {len(errors)} 日"
              + (f" 例 {errors[:5]}" if errors else ""))
        num = out.drop(columns=["time"]).select_dtypes("number")
        print("欠測率:", num.isna().mean().round(3).to_dict())


if __name__ == "__main__":
    main()
