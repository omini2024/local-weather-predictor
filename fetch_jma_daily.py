#!/usr/bin/env python3
"""
気象庁「過去の気象データ検索」から 網走（気象官署）の日別値を取得し CSV に保存する。
  地点: 網走  prec_no=17（網走・北見・紋別地方） block_no=47409
  出力: data/raw/YYYY-MM.html        … 取得した生HTML（キャッシュ）
        data/abashiri_daily_raw.csv  … 記号付きのまま
        data/abashiri_daily.csv      … 数値化済み（学習用）
使い方:
  python3 fetch_jma_daily.py                      # 1991-01 〜 先月
  python3 fetch_jma_daily.py --start 2000-01 --end 2024-12
"""
import argparse
import re
import sys
import time
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.data.jma.go.jp/stats/etrn/view/daily_s1.php"
PREC_NO, BLOCK_NO = 17, 47409
WAIT_SEC = 1.0  # サーバ負荷への配慮
UA = {"User-Agent": "Mozilla/5.0 (personal research script)"}

DATA = Path("data")
RAW = DATA / "raw"


def months(start, end):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def fetch_month(y, m, session):
    cache = RAW / f"{y:04d}-{m:02d}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    params = dict(prec_no=PREC_NO, block_no=BLOCK_NO, year=y, month=m, day="", view="")
    r = session.get(URL, params=params, headers=UA, timeout=30)
    r.raise_for_status()
    r.encoding = "utf-8"
    cache.write_text(r.text, encoding="utf-8")
    time.sleep(WAIT_SEC)
    return r.text


def flatten(cols):
    """多段ヘッダーを '気温(℃)_最高' のような1段の名前に変換。"""
    out = []
    for c in cols:
        parts = c if isinstance(c, tuple) else (c,)
        uniq = []
        for p in map(str, parts):
            p = p.strip()
            if p and not p.startswith("Unnamed") and p not in uniq:
                uniq.append(p)
        out.append("_".join(uniq))
    return out


def parse_month(html, y, m):
    df = pd.read_html(StringIO(html), attrs={"id": "tablefix1"})[0]
    df.columns = flatten(df.columns)
    day_col = df.columns[0]
    df = df[pd.to_numeric(df[day_col], errors="coerce").notna()].copy()
    df.insert(0, "date", pd.to_datetime(
        {"year": y, "month": m, "day": df[day_col].astype(int)}))
    df = df.drop(columns=[day_col])
    other = [c for c in df.columns if c != "date"]
    df[other] = df[other].astype(str)
    return df


#  ) 準正常値→採用 / ] 資料不足・# 疑問値・× 欠測・/// 観測なし→欠測 / -- 現象なし→0
NUM_RE = re.compile(r"^-?\d+(\.\d+)?")


def to_number(v):
    s = str(v).strip()
    if s in ("--", "-"):
        return 0.0
    if not s or s in ("nan", "×", "///") or "]" in s or "#" in s:
        return float("nan")
    mt = NUM_RE.match(s.replace(")", "").strip())
    return float(mt.group()) if mt else float("nan")


def main():
    t = date.today()
    prev = f"{t.year - 1}-12" if t.month == 1 else f"{t.year}-{t.month - 1:02d}"
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="1991-01")
    ap.add_argument("--end", default=prev)
    a = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    frames, errors = [], []
    with requests.Session() as s:
        for y, m in months(a.start, a.end):
            try:
                frames.append(parse_month(fetch_month(y, m, s), y, m))
                print(f"\r{y}-{m:02d} OK", end="", flush=True)
            except Exception as e:
                errors.append((y, m, repr(e)))
                print(f"\n{y}-{m:02d} 失敗: {e}", file=sys.stderr)
    print()
    if not frames:
        sys.exit("データを取得できませんでした。")

    raw = pd.concat(frames, ignore_index=True).sort_values("date")
    raw.to_csv(DATA / "abashiri_daily_raw.csv", index=False)

    num = raw.copy()
    text_cols = [c for c in num.columns if "天気概況" in c]
    for c in num.columns:
        if c != "date" and c not in text_cols:
            num[c] = num[c].map(to_number)
    num.to_csv(DATA / "abashiri_daily.csv", index=False)

    print(f"期間: {num['date'].min().date()} 〜 {num['date'].max().date()}  {len(num)} 日")
    print("列一覧:")
    for c in num.columns:
        print(f"  {c}")
    print("\n欠測率（上位10列）:")
    print(num.drop(columns=["date", *text_cols]).isna().mean()
          .sort_values(ascending=False).head(10).round(3).to_string())
    if errors:
        print(f"\n取得失敗 {len(errors)} か月: {[f'{y}-{m:02d}' for y, m, _ in errors]}")


if __name__ == "__main__":
    main()
