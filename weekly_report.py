#!/usr/bin/env python3
"""
週間の成績（網走の翌日予報）
  python3 weekly_report.py          # 画面に表示
  python3 weekly_report.py --mail   # メールで送る（設定は毎日の予報と同じ環境変数）
毎日の予報（predict_daily.py）が更新した data/targets_jma.csv と logs/forecast_log.csv を使う。通信はしない。
"""
import io
import sys
import traceback
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone

import pandas as pd

import verify_ops as V
try:
    import heavy_precip as HP               # 多い降水のおそれ（試行）（無くても成績は出る）
except Exception:
    HP = None

JST = timezone(timedelta(hours=9))
SIX = ["0-6時", "6-12時", "12-18時", "18-24時"]
BANDS = [(0, 10, "0-10%"), (20, 30, "20-30%"), (40, 60, "40-60%"), (70, 100, "70-100%")]   # メールと同じ10%刻みの値で分ける
RAIN6_CUT = 50                                                                            # この確率（10%刻み）以上を「あり」


def six_long(v):
    """6時間ごとの予報と実際を1区間1行に並べる（実際が欠測の区間は除く）。"""
    t = pd.to_datetime(pd.Series(v["target"]).reset_index(drop=True))
    rows = [pd.DataFrame({"target": t, "k": k,
                          "fc": pd.Series(v[f"rain6_fc_{k}"]).to_numpy(dtype=float),
                          "obs": pd.Series(v[f"rain6_obs_{k}"]).to_numpy(dtype=float)})
            for k in range(1, 5)]
    return pd.concat(rows, ignore_index=True).dropna(subset=["fc", "obs"])


def rain6_clim(start):
    """運用開始より前の観測から、月・時間帯ごとの降水（1mm以上）の割合を求める。"""
    ob = pd.read_csv(V.DATA / "targets_jma.csv", parse_dates=["date"], index_col="date")
    ob = ob[ob.index < pd.Timestamp(start)]
    rate = {}
    for k in range(1, 5):
        r = ob[f"rain6f_{k}"].dropna()
        for m, val in r.groupby(r.index.month).mean().items():
            rate[(m, k)] = val
    return rate


def brier_line(s, rate):
    bs = ((s["fc"] - s["obs"]) ** 2).mean()
    line = f"{len(s)} 区間（降った {int(s['obs'].sum())}） / Brier {bs:.3f}"
    pc = pd.Series([rate.get((t.month, k)) for t, k in zip(s["target"], s["k"])], index=s.index, dtype=float)
    ok = pc.notna()
    if ok.all():
        bc = ((pc - s["obs"]) ** 2).mean()
        line += f" / 気候値 {bc:.3f}" + (f" / 気候値比 {1 - bs / bc:+.0%}" if bc > 0 else "")
    return line


def rain6_report(wk, v):
    """6時間ごとの降水確率の成績（Brier スコア・確率帯ごとの実際の割合・的中）。"""
    L = ["\n■ 6時間ごとの降水確率の成績（6時間に1mm以上で「あり」）"]
    sa = six_long(v)
    if len(sa) == 0:
        L.append("  答え合わせのできた区間がまだありません。")
        return L
    try:
        rate = rain6_clim(sa["target"].min())
    except Exception:
        rate = {}
    sw = six_long(wk)
    for title, s in [("この1週間", sw), ("運用開始から", sa)]:
        L.append(f"  {title}")
        for k, name in enumerate(SIX, 1):
            sk = s[s["k"] == k]
            L.append(f"    {name:<7} " + (brier_line(sk, rate) if len(sk) else "答え合わせのできた区間なし"))
        if len(s):
            L.append(f"    {'全体':<6} " + brier_line(s, rate))
    p10 = sa["fc"].map(V.r10)
    L.append("  確率帯ごと（運用開始から）")
    for lo, hi, name in BANDS:
        b = sa[(p10 >= lo) & (p10 <= hi)]
        if len(b):
            L.append(f"    {name:<7} {len(b)} 区間 / 予報の平均 {b['fc'].mean():.0%} / 実際に降った割合 {b['obs'].mean():.0%}")
        else:
            L.append(f"    {name:<7} 0 区間")
    f, o = p10 >= RAIN6_CUT, sa["obs"] == 1
    L.append(f"  {RAIN6_CUT}%以上を「あり」とした場合（運用開始から）  的中 {int((f & o).sum())}"
             f" / 見逃し {int((~f & o).sum())} / 空振り {int((f & ~o).sum())} / なしの的中 {int((~f & ~o).sum())}")
    L.append("  Brier は (予報確率 − 実際の0/1)² の平均で、0 が最良。気候値は運用開始前の同じ月・同じ時間帯の降水の割合を"
             "予報とみなした値で、気候値比がプラスなら気候値より良い。")
    return L


def main():
    v = V.build()
    if len(v) == 0:
        print("答え合わせのできた日がまだありません。")
        return None
    last = v["target"].max()
    wk = v[v["target"] > last - timedelta(days=7)]
    first = wk["target"].min()
    print(f"網走の翌日予報 週間の成績（{first:%-m/%-d}〜{last:%-m/%-d}）\n")
    print("\n".join(V.summary(wk, "この1週間", gsm=True)))
    print()
    print("\n".join(V.summary(v, f"運用開始（{v['target'].min():%-m/%-d}）から", gsm=True)))
    print()
    print("\n".join(V.watch(v)))
    print(f"\n■ 許容範囲（気温 ±{V.TOL['tmin']:.0f}℃・風速 ±{V.TOL['ws']:.0f}m/s、目標 {V.TOL_GOAL:.0%} 以上）")
    print("\n".join(V.tolerance_lines(wk, "この1週間")))
    print("\n".join(V.tolerance_lines(v, "運用開始から")))
    print("  大外れの日（この1週間、誤差 = 予報 − 実際）")
    print("\n".join(V.big_miss_lines(v, first)))
    print("\n■ 降水の有無で分けた最大風速の誤差（運用開始から）")
    for name, m in [("降水あり（1mm以上）", v["rain_obs"] == 1), ("降水なし", v["rain_obs"] == 0)]:
        e = v.loc[m, "ws_err"].dropna()
        if len(e):
            print(f"  {name}  {len(e)} 日 / 平均誤差 {e.abs().mean():.2f}m/s / 偏り {e.mean():+.2f}")
    print("\n".join(rain6_report(wk, v)))
    if HP is not None:
        try:
            print("\n".join(HP.weekly_lines(first, last)))
        except Exception as ex:
            print(f"\n  多い降水のおそれ（試行）の成績は表示できませんでした: {ex}")
    print("\n■ 1日ごと（誤差 = 予報 − 実際）")
    for _, r in wk.iterrows():
        print(f"  {r['target']:%-m/%-d}  最低 {r['tmin_err']:+.1f} / 最高 {r['tmax_err']:+.1f} / 風速 {r['ws_err']:+.1f}"
              f" / 降水 {V.r10(r['rain_fc'])}%→{V.yn(r['rain_obs'])} / 10m/s以上 {V.r10(r['strong_fc'])}%{'（GSM %.1f）' % r['gsm_ws'] if r['gsm_ws'] >= V.STRONG_GSM else ''}→{V.yn(r['strong_obs'])}"
              f" / 風向 {r['wd_fc']}→{r['wd_obs'] or '—'}")
    print("\n平均誤差は誤差の絶対値の平均。偏りがマイナスなら低め（弱め）に予報している。")
    return first, last, len(wk)


def run_and_mail():
    from predict_daily import send_mail
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            res = main()
        if res is None:
            subject = "網走 予報の週間成績：データなし"
        else:
            first, last, n = res
            subject = f"網走 予報の週間成績 {first:%-m/%-d}〜{last:%-m/%-d}（{n} 日）"
    except Exception:
        buf.write("\n\n週間の成績の作成でエラーが起きました。\n" + traceback.format_exc())
        subject = f"網走 予報の週間成績：エラー（{datetime.now(JST):%-m/%-d}）"
    print(buf.getvalue())
    send_mail(subject, buf.getvalue())


if __name__ == "__main__":
    if "--mail" in sys.argv:
        run_and_mail()
    else:
        main()
