# 網走 翌日気象予報システム

アメダス網走（気象官署 網走）の **翌日の天気** を、毎日夕方に予報する Python 3 のシステムです。
数値予報（気象庁 GSM）の値と、網走と周辺の観測値を入力にして、学習済みのモデルで予報値を出し、
結果をメールで送ります。週に一度、予報と実際の観測を突き合わせた成績もメールで送ります。

## 予報する項目

| 項目 | 内容 |
|---|---|
| 朝の最低気温 | 0〜9時の最低気温（℃） |
| 日中の最高気温 | 9〜18時の最高気温（℃） |
| 降水確率 | 0〜24時、および 0-6 / 6-12 / 12-18 / 18-24時（1mm 以上） |
| 日最大風速 | 10分間平均風速の最大（m/s）と、10m/s 以上の確率 |
| 日中の風向 | 6〜18時の平均風向（8方位） |
| 注意の表示 | 強風などの注意（段階表示）、西〜北西の風の注意（試行） |

予報の時間区分は、気象庁の予報用語に合わせています（`make_targets.py`）。

## しくみ

```
17時40分（毎日）
  predict_daily.py
    1. データの更新（通信あり）
       - 気象庁「過去の気象データ検索」… 網走と周辺5官署の日別値、網走の10分値
       - 気象庁アメダス（当日17時までの速報値）
       - Open-Meteo … GSM の予報（前日の計算 / 当日の最新の計算）
    2. 特徴量の作成（ops_features.py）
    3. 学習済みモデル（models/ops/bundle.pt）で翌日の予報
    4. 記録（logs/）とメール送信
       - 参考: 逐次補正（seq_kalman.py、影の運用）、西風注意（west_alert.py、試行）、多い降水のおそれ（heavy_precip.py、試行）

18時（毎週日曜）
  weekly_report.py（通信なし）
    logs/forecast_log.csv と data/targets_jma.csv を突き合わせて、週間と運用開始からの成績を送る
```

## 精度

予報は毎日17時40分に作り、翌日の実際の値（気象庁の観測値）と比べて成績を記録しています。
以下はすべて実運用の成績で、あとから当てはめ直した値ではありません。

### 運用成績（2026-11-20〜2026-12-26、37日）

| 項目 | 平均誤差 | 偏り | GSMそのまま | 試験期間 |
|---|---|---|---|---|
| 最低気温 | 0.97 ℃ | -0.28 | 2.05 ℃ | 0.95 ℃ |
| 最高気温 | 0.94 ℃ | -0.04 | 1.08 ℃ | 1.34 ℃ |
| 最大風速 | 1.42 m/s | -0.33 | 1.88 m/s | 1.11 m/s |

| 項目 | 成績 | 試験期間 |
|---|---|---|
| 降水の有無（1日、1mm以上） | 一致率 81%（降った日 18日） | 84% |
| 10 m/s以上の風 | 実際にあった日 7：的中 4、見逃し 3、空振り 4 | — |
| 風向（8方位） | 37日中 25日一致 | — |
| 6時間ごとの降水確率 | Brier 0.077（気候値 0.155 より 50% 良い） | — |

- 平均誤差：「予報 − 実際」の絶対値の平均。偏り：「予報 − 実際」の平均（マイナスは低め・弱め）。
- GSMそのまま：気象庁GSMの値を補正せずに使った場合の平均誤差。
- 10 m/s以上の風：今の基準（確率30%以上、またはGSMそのままで10 m/s以上）で全期間を数えた値。
- 試験期間：2025年1月〜2026年10月の成績（`verify_ops.py` の値）。

### 2026年12月（12-01〜12-26、26日）

| 項目 | 平均誤差 | 偏り |
|---|---|---|
| 最低気温 | 1.05 ℃ | -0.34 |
| 最高気温 | 0.81 ℃ | +0.07 |
| 最大風速 | 1.59 m/s | -0.35 |

降水の有無の一致率は 77%（26日中20日、降った日 15日）。

### 許容範囲に収まった割合（2026-11-20〜2026-12-26、37日）

許容範囲は気温 ±2℃、最大風速 ±2 m/s。目標は「10日のうち9日（90%）以上をこの範囲に収める」。

| 項目 | 範囲内の日 | 割合 | 目標 90% |
|---|---|---|---|
| 最低気温（±2℃） | 34 / 37日 | 92% | 達成 |
| 最高気温（±2℃） | 33 / 37日 | 89% | 未達 |
| 最大風速（±2 m/s） | 29 / 37日 | 78% | 未達 |

### わかっている弱点

- 最大風速は試験期間より誤差が大きい（1.42 m/s、試験期間 1.11）。特に降水の日に弱めに予報する傾向がある（偏り -0.73 m/s、18日中6日で 1.5 m/s 以上弱い）。
- 気温や風が前日から大きく変わる日に外れやすい。12月の最大の外れは、強い風が吹いた12/26に最大風速を 6.5 m/s 弱く予報した日。
- 6時間ごとの降水確率が40〜60%の区間は、実際には10区間中9区間で降っており、確率が低めに出ている。
- 10 m/s以上の風は実例が少ない（7日）。見逃しが続いたため、2026-12-22 発表の予報から注意の基準を「確率30%以上」から「確率30%以上、またはGSMそのままで10 m/s以上」に変えた。

### 今後の改善予定

- 最大風速の補正を、予報時点の降水予想で2つに分けて行う
- 6時間ごとの降水確率の較正と、1日の「あり」判定の境目の見直し
- 10 m/s以上の風の新しい基準（2026-12-22〜）の効果を、実例がたまった時点で確かめる

成績は毎週集計しています（最終更新：2026-12-26 分まで）。

## ファイル構成

### 運用で使うもの

| ファイル | 役割 |
|---|---|
| `predict_daily.py` | 毎日の予報。データ更新・予報・記録・メール送信 |
| `weekly_report.py` | 週間の成績（通信しない） |
| `verify_ops.py` | 予報と観測の突き合わせ（毎日のメールと週間の成績で共通） |
| `ops_features.py` | 学習と運用で共通の特徴量 |
| `train_ops.py` | 運用モデルの学習（`models/ops/bundle.pt` を作る） |
| `make_targets.py` | 予報対象（目的変数）を観測と数値予報から作る |
| `seq_kalman.py` | 逐次補正（カルマンフィルタ）の参考値。公式の予報には影響しない |
| `west_alert.py` | 西〜北西の風の注意（試行） |
| `heavy_precip.py` | 多い降水のおそれ（試行）：1日 20mm 以上の降水・20cm 以上の降雪。公式の予報には影響しない |
| `fetch_jma_daily.py` `fetch_stations.py` `fetch_10min.py` `fetch_upper.py` `fetch_nwp.py` | 学習用データの一括取得（予報でも一部の関数を使う） |
| `models/ops/bundle.pt` | 運用中の学習済みモデル |
| `deploy/systemd/` | systemd のユニットとタイマーの例 |
| `deploy/smtp.env.example` | メール設定のひな形 |
| `requirements.txt` | 依存パッケージ（版を固定） |

### 学習用データの準備

| ファイル | 役割 |
|---|---|
| `prep_baseline.py` `prep_multi.py` `prep_multi2.py` `prep_upper.py` | 日別値と高層観測から、`train_ops.py` が使う周辺官署の特徴量（`data/dataset_multi4.csv`）を作る |
| `tools/export_public.py` | 公開用のファイルだけを別のフォルダへ書き出す |

研究・評価の段階で使ったスクリプト（`eval_*.py`、`analyze_*.py` など）は、公開版には含めていません。

### データとログ（公開版には含めていません）

| 場所 | 内容 |
|---|---|
| `data/` | 観測・数値予報の CSV（予報の入力）。下の「データの準備」で取得します |
| `data/raw/` | 取得した HTML のキャッシュ |
| `logs/` | 運用の記録（`forecast_log.csv`、`forecast_YYYYMMDD.json`、`verify.csv` など）。`predict_daily.py` が作ります |

## 必要な環境

- Linux（運用は systemd のユーザー単位のタイマーを想定）。macOS でも手動実行はできます
- Python 3.11 以上（`pandas` 3.x の要件）
- PyTorch（CPU 版で十分です）
- 気象庁と Open-Meteo に接続できるネットワーク
- メールを送る場合は SMTP サーバーのアカウント（Gmail ならアプリパスワード）

## セットアップ

以下では、置き場所を `~/weather-dl` とします（`deploy/systemd/` の例もこの場所を前提にしています）。

```bash
git clone https://github.com/omini2024/local-weather-predictor.git ~/weather-dl
cd ~/weather-dl
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt` の `torch==…+cpu` は PyTorch の CPU 版の配布元から入ります。
GPU 版を使う場合は、その行を環境に合わせて書き換えてください。

### メールの設定

メールを送る場合だけ必要です。設定ファイルはリポジトリの外に置きます。

```bash
mkdir -p ~/.config/weather-dl
cp deploy/smtp.env.example ~/.config/weather-dl/smtp.env
chmod 600 ~/.config/weather-dl/smtp.env
# エディタで EMAIL_ADDRESS / EMAIL_PASSWORD / TO_EMAIL などを記入
```

| 変数 | 内容 |
|---|---|
| `EMAIL_ADDRESS` | 送信に使うアカウント（差出人） |
| `EMAIL_PASSWORD` | そのパスワード（Gmail はアプリパスワード） |
| `TO_EMAIL` | 送り先 |
| `SMTP_SERVER` / `SMTP_PORT` | 既定は `smtp.gmail.com` / `587`（STARTTLS） |

### データの準備

`data/` はリポジトリに含めていません。予報の前に、次の順に取得します（合計で数時間かかります）。
気象庁から取得した HTML は `data/raw/` に保存し、取得し直すときはそれを使います（途中で止めても続きから取得できます）。

```bash
.venv/bin/python fetch_jma_daily.py     # 網走の日別値（1991年〜先月）
.venv/bin/python fetch_stations.py      # 周辺5官署（紋別・旭川・帯広・釧路・根室）の日別値
.venv/bin/python fetch_10min.py         # 網走の10分値（2018年〜先月末）
.venv/bin/python fetch_nwp.py           # GSM の前日予報（2018年〜先月末）
.venv/bin/python fetch_upper.py --levels 850 925   # 高層観測（札幌・稚内、学習で使う）
.venv/bin/python make_targets.py        # 予報対象（data/targets_jma.csv など）の作成
```

先月末から昨日までの分は、`predict_daily.py` を本番として実行したときに自動で追加されます。
取得は気象庁と Open-Meteo のサーバーに負荷をかけないよう、間隔を空けて行っています。並列にしないでください。

### モデル

運用中の学習済みモデル `models/ops/bundle.pt` はリポジトリに含めています。そのまま予報に使えます。
作り直す場合は、上のデータの準備のあとに次を実行します。

```bash
.venv/bin/python prep_baseline.py
.venv/bin/python prep_multi.py
.venv/bin/python prep_multi2.py
.venv/bin/python prep_upper.py --levels 850 925 --out multi4
.venv/bin/python train_ops.py           # → models/ops/bundle.pt
```

## 実行方法

```bash
cd ~/weather-dl

# 本番: データを更新し、明日の予報を出して logs/ に記録する（17時半以降に実行）
.venv/bin/python predict_daily.py

# 同じ内容をメールでも送る
.venv/bin/python predict_daily.py --mail

# 試験: 通信せず、保存済みのデータだけで「その日の夕方に出したはずの予報」を作る
.venv/bin/python predict_daily.py --asof 2025-07-10

# 週間の成績を画面に表示（通信しない）
.venv/bin/python weekly_report.py

# メールで送る
.venv/bin/python weekly_report.py --mail
```

`--mail` を付けると、環境変数（上の「メールの設定」）を読んで送ります。
予報の作成に失敗したときは、エラーの内容をメールで送ります。

## systemd での運用例

`deploy/systemd/` に、ユーザー単位で動かすユニットとタイマーがあります。

| ユニット | 実行内容 | 時刻 |
|---|---|---|
| `weather-forecast.service` / `.timer` | `predict_daily.py --mail` | 毎日 17:40 |
| `weather-weekly.service` / `.timer` | `weekly_report.py --mail` | 毎週日曜 18:00 |

```bash
mkdir -p ~/.config/systemd/user
cp deploy/systemd/weather-*.service deploy/systemd/weather-*.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now weather-forecast.timer weather-weekly.timer

# ログインしていないときも動かす
sudo loginctl enable-linger "$USER"

# 確認
systemctl --user list-timers 'weather-*'
journalctl --user -u weather-forecast.service -n 50
```

ユニットは `%h/weather-dl`（ホームの下の `weather-dl`）と `%h/.config/weather-dl/smtp.env` を使います。
置き場所を変える場合は、`WorkingDirectory`・`EnvironmentFile`・`ExecStart` を書き換えてください。
タイマーは `Persistent=true` なので、停止中に時刻を過ぎた分は起動後に1回実行されます。
システムの時刻帯は日本時間（Asia/Tokyo）にしてください。

## 注意

- この予報は個人の研究・試行によるものです。防災や安全に関わる判断には、必ず気象庁の発表する予報・警報・注意報を使ってください。
- 予報の値は学習期間（2018〜2023年）の傾向に基づきます。学習の範囲を超える入力のときは、メールに注意書きを出します。

## ライセンス

このソフトウェアは [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/) で公開しています（全文は [LICENSE](LICENSE)）。

- 個人の利用、研究・教育、趣味、非営利団体などでの利用は、どなたでも自由にできます。改変や再配布もできます。
- 商用の利用はできません。
- 再配布するときは、LICENSE（または上の URL）と、その末尾の `Required Notice:` の行を一緒に渡してください。

商用不可の条件があるため、OSI の定義する「オープンソース」ではなく、ソースを公開した非商用のソフトウェアです。
取得するデータには、それぞれの提供元の利用条件が別に適用されます（下の「データの出典」）。

## データの出典

- 気象庁ホームページ（過去の気象データ検索、アメダス）の観測データを取得・加工して使っています。
- 数値予報（気象庁 GSM）は [Open-Meteo](https://open-meteo.com/) の API（予報 API、Previous Runs API）から取得しています。Open-Meteo のデータは CC BY 4.0 で提供されています。無料の API は非商用の利用に限られます。
