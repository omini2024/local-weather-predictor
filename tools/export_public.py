#!/usr/bin/env python3
"""
公開用リポジトリに入れるファイルを、運用中の作業コピーから別のフォルダへ書き出す。
  python3 tools/export_public.py --list            # 書き出す対象を表示するだけ（何も書かない）
  python3 tools/export_public.py ~/abashiri-public # 対象を書き出す（フォルダは空か、存在しないこと）

・対象は Git で管理しているファイル（git ls-files）のうち、下の PUBLIC に挙げたものだけ。
  data/・logs/・analysis/・研究用のスクリプトとモデルは書き出さない。
・書き出し先の .gitignore には data/・logs/ などを除外する行を追加する。
・運用中のファイルは読むだけで、変更しない。Git の操作（init・commit）もしない。

公開用リポジトリ（~/local-weather-predictor）を更新する手順（運用側の変更を main に入れてから）:
  cd ~/weather-dl && git pull && rm -rf /tmp/pub && python3 tools/export_public.py /tmp/pub \
  && rsync -a --delete --exclude .git /tmp/pub/ ~/local-weather-predictor/ \
  && cd ~/local-weather-predictor && git status
  → 変更点を確認し、grep -rnE '/home/|@gmail|omni-2026' . --exclude-dir=.git で何も出ないことを
    確かめてから git add -A && git commit && git push（作成者は noreply アドレス）
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PUBLIC = [
    # 説明・設定
    "README.md", "LICENSE", ".gitignore", "requirements.txt",
    "deploy/smtp.env.example",
    "deploy/systemd/weather-forecast.service", "deploy/systemd/weather-forecast.timer",
    "deploy/systemd/weather-weekly.service", "deploy/systemd/weather-weekly.timer",
    # 運用
    "predict_daily.py", "weekly_report.py", "verify_ops.py", "ops_features.py",
    "seq_kalman.py", "west_alert.py", "heavy_precip.py",
    "models/ops/bundle.pt",
    # データの取得
    "fetch_jma_daily.py", "fetch_stations.py", "fetch_10min.py", "fetch_upper.py", "fetch_nwp.py",
    # 学習（train_ops.py が使う dataset_multi4.csv を prep_* で作る）
    "make_targets.py", "prep_baseline.py", "prep_multi.py", "prep_multi2.py", "prep_upper.py",
    "train_ops.py",
    # このスクリプト
    "tools/export_public.py",
]

GITIGNORE_EXTRA = """
# 公開用リポジトリ: データ・運用の記録・分析結果は含めない（取得手順は README を参照）
data/
logs/
analysis/
"""


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return set(out.stdout.splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", nargs="?", help="書き出し先のフォルダ")
    ap.add_argument("--list", action="store_true", help="対象を表示するだけ")
    a = ap.parse_args()

    files = tracked()
    missing = [f for f in PUBLIC if f not in files and f != "tools/export_public.py"]
    if missing:
        sys.exit("Git で管理されていないファイルがあります: " + ", ".join(missing))
    targets = [f for f in PUBLIC if (ROOT / f).exists()]

    if a.list or not a.dest:
        for f in targets:
            print(f)
        print(f"\n{len(targets)} ファイル（Git 管理 {len(files)} ファイル中）")
        return

    dest = Path(a.dest).expanduser().resolve()
    if dest == ROOT or ROOT in dest.parents:
        sys.exit("書き出し先は作業コピーの外にしてください")
    if dest.exists() and any(dest.iterdir()):
        sys.exit(f"書き出し先が空ではありません: {dest}")
    for f in targets:
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dest / f)
    with open(dest / ".gitignore", "a", encoding="utf-8") as g:
        g.write(GITIGNORE_EXTRA)
    print(f"{len(targets)} ファイルを書き出しました: {dest}")


if __name__ == "__main__":
    main()
