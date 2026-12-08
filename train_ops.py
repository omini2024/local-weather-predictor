#!/usr/bin/env python3
"""
運用用モデルの作り直し
  python3 train_ops.py            # 高層の使い方を比べて選び、全要素を学習・評価・保存
  python3 train_ops.py --upper d2 # 高層の使い方を指定（none / d2）
期間: 学習 2018-2023 / 検証 2024（手法の選択・学習の打ち切り）/ テスト 2025-（確認のみ）
安全装置: 値の範囲の確認（ops_features.QC, SURF_QC）、予報降水量は log(1+x)、標準化した入力を ±8 に制限
保存: models/ops/bundle.pt, data/pred_ops.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import ops_features as F

DATA, OUT = Path("data"), Path("models/ops")
TRAIN_END, VAL_END = "2023-12-31", "2024-12-31"
Z_LIMIT = 8.0
SEEDS = 5
NWP_OF = {"tmax_9_18": "nwp_tmax_9_18", "tmin_0_9": "nwp_tmin_0_9", "ws_max": "nwp_ws_max"}
SPEC = {"tmax_9_18": ("reg", "ridge", 60), "tmin_0_9": ("reg", "avg", 60), "ws_max": ("reg", "mlp", 0),
        "u_obs": ("reg", "avg", 0), "v_obs": ("reg", "avg", 0), "strong": ("prob", "avg", 0),
        "rain_flag": ("prob", "avg", 0), "rain6f_1": ("prob", "avg", 0), "rain6f_2": ("prob", "avg", 0),
        "rain6f_3": ("prob", "avg", 0), "rain6f_4": ("prob", "avg", 0)}


def load(upper_mode):
    tg = pd.read_csv(DATA / "targets_jma.csv", parse_dates=["date"], index_col="date")
    nd = pd.read_csv(DATA / "nwp_jma_gsm_daily.csv", parse_dates=["date"], index_col="date")
    nj = pd.read_csv(DATA / "nwp_jma_gsm_jma.csv", parse_dates=["date"], index_col="date")
    m4 = pd.read_csv(DATA / "dataset_multi4.csv", parse_dates=["date"], index_col="date")
    D = pd.date_range(max(nd.index.min(), tg.index.min()), min(nd.index.max(), tg.index.max()), freq="D")
    up = F.upper_feats(D, F.upper_wide()) if upper_mode == "d2" else None
    X = F.assemble(D, F.nwp_feats(D, nd, nj), F.latest_feats(D, F.tenmin_from_etrn()),
                   F.station_feats(D, m4), up)
    Y = tg.reindex(D).copy()
    rad = np.deg2rad(Y["wd_deg_6_18"])
    Y["u_obs"], Y["v_obs"] = -Y["wspd_vec_6_18"] * np.sin(rad), -Y["wspd_vec_6_18"] * np.cos(rad)
    Y["strong"] = (Y["ws_max"] >= 10).astype(float).where(Y["ws_max"].notna())
    split = pd.Series(np.where(D <= TRAIN_END, "train", np.where(D <= VAL_END, "val", "test")), index=D)
    return X, Y, split


def bias_feats(X, Y, target):
    if target not in NWP_OF:
        return pd.DataFrame(index=X.index)
    err = Y[target] - X[NWP_OF[target]]
    return pd.DataFrame({f"bias{w}": err.rolling(w, min_periods=max(3, w // 3)).mean().shift(2)
                         for w in (7, 30)}, index=X.index)


class Scaler:
    def fit(self, X, tr):
        self.cols = list(X.columns)
        self.med = X[tr].median()
        Xf = X.fillna(self.med)
        self.mu, self.sd = Xf[tr].mean(), Xf[tr].std().replace(0, 1).fillna(1)
        return self

    def transform(self, X):
        z = ((X[self.cols].fillna(self.med) - self.mu) / self.sd)
        clipped = (z.abs() > Z_LIMIT).sum(axis=1)
        return z.clip(-Z_LIMIT, Z_LIMIT).to_numpy(np.float32), clipped

    def state(self):
        return {"cols": self.cols, "med": self.med.to_dict(), "mu": self.mu.to_dict(), "sd": self.sd.to_dict()}


def ridge_fit(X, y, tr, lam):
    Xb = np.hstack([X, np.ones((len(X), 1), np.float32)])
    A = Xb[tr].T @ Xb[tr] + lam * np.eye(Xb.shape[1])
    A[-1, -1] -= lam
    return np.linalg.solve(A, Xb[tr].T @ y[tr])


def ridge_pred(X, w):
    return np.hstack([X, np.ones((len(X), 1), np.float32)]) @ w


def make_net(n_in, hidden):
    if hidden == 0:
        return nn.Linear(n_in, 1)
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, 1))


def train_net(X, y, idx, seed, hidden, kind, wd=1e-2, epochs=300, patience=30):
    torch.manual_seed(seed)
    tr, va = np.where(idx["train"])[0], np.where(idx["val"])[0]
    if kind == "reg":
        mu, sd = float(y[tr].mean()), float(y[tr].std())
        yt = (y - mu) / sd
        lossf = nn.MSELoss()
    else:
        mu, sd, yt = 0.0, 1.0, y
        lossf = nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy(np.nan_to_num(yt).astype(np.float32)).unsqueeze(1)
    net = make_net(X.shape[1], hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = np.random.default_rng(seed + ep).permutation(tr)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            lossf(net(Xt[b]), Yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            out = net(Xt[va])
            v = (torch.abs(out * sd + mu - torch.from_numpy(y[va]).unsqueeze(1))).mean().item() \
                if kind == "reg" else lossf(out, Yt[va]).item()
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return {"hidden": hidden, "state": state, "mu": mu, "sd": sd}


def net_pred(X, m, kind):
    net = make_net(X.shape[1], m["hidden"])
    net.load_state_dict(m["state"])
    net.eval()
    with torch.no_grad():
        out = net(torch.from_numpy(X)).squeeze(1).numpy()
    return out * m["sd"] + m["mu"] if kind == "reg" else 1 / (1 + np.exp(-out))


def debias(p, y, w):
    if not w:
        return p
    return p - pd.Series(p - y).rolling(w, min_periods=w // 2).mean().shift(2).to_numpy()


def fit_element(name, X, Y, split, quick=False):
    kind, method, dbw = SPEC[name]
    Xe = pd.concat([X, bias_feats(X, Y, name)], axis=1)
    y = Y[name].to_numpy(np.float32)
    ok = np.isfinite(y)
    idx = {s: (split == s).to_numpy() & ok for s in ("train", "val", "test")}
    sc = Scaler().fit(Xe, idx["train"])
    Z, clipped = sc.transform(Xe)
    model = {"kind": kind, "method": method, "debias": dbw, "scaler": sc.state()}
    preds = []
    if kind == "reg":
        if method in ("ridge", "avg") or quick:
            best = None
            for lam in [0.1, 1, 10, 100, 1000, 3000]:
                w = ridge_fit(Z, np.nan_to_num(y), idx["train"], lam)
                v = np.nanmean(np.abs(ridge_pred(Z, w)[idx["val"]] - y[idx["val"]]))
                if best is None or v < best[0]:
                    best = (v, lam, w)
            model["ridge"] = {"lam": best[1], "w": best[2].tolist()}
            preds.append(ridge_pred(Z, best[2]))
        if method in ("mlp", "avg") and not quick:
            nets = [train_net(Z, y, idx, s, 64, "reg") for s in range(SEEDS)]
            model["mlp"] = nets
            preds.append(np.mean([net_pred(Z, m, "reg") for m in nets], axis=0))
    else:
        logi = train_net(Z, y, idx, 0, 0, "prob", wd=1e-3)
        model["logistic"] = logi
        preds.append(net_pred(Z, logi, "prob"))
        if not quick:
            nets = [train_net(Z, y, idx, s, 64, "prob") for s in range(SEEDS)]
            model["mlp"] = nets
            preds.append(np.mean([net_pred(Z, m, "prob") for m in nets], axis=0))
    p = np.mean(preds, axis=0)
    p = debias(p, np.where(ok, y, np.nan), dbw)
    return model, p, y, idx, clipped


def score(kind, y, p, base=None):
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    if kind == "reg":
        r = {"MAE": np.mean(np.abs(p - y)), "RMSE": np.sqrt(np.mean((p - y) ** 2)), "平均誤差": np.mean(p - y)}
    else:
        r = {"ブライア": np.mean((p - y) ** 2), "適中率%": 100 * np.mean((p >= 0.5) == (y >= 0.5))}
    if base is not None:
        r.update({f"GSM {k}": v for k, v in base.items()})
    return r


def compare_upper(args):
    rows = []
    for mode in ("none", "d2"):
        X, Y, split = load(mode)
        for name in ["tmax_9_18", "tmin_0_9", "ws_max", "rain_flag"]:
            _, p, y, idx, _ = fit_element(name, X, Y, split, quick=True)
            r = score(SPEC[name][0], y[idx["val"]], p[idx["val"]])
            rows.append({"高層": mode, "要素": name, "指標": list(r)[0], "値": list(r.values())[0]})
    t = pd.DataFrame(rows).pivot_table(index=["要素", "指標"], columns="高層", values="値")
    print("■ 高層観測の使い方の比較（val 2024、線形・ロジスティックのみの簡易版。値が小さいほど良い）")
    print(t.round(3).to_string())
    better = (t["d2"] < t["none"] - 1e-3).sum()
    choice = "d2" if better >= 3 else "none"
    print(f"  → 2日前の高層観測で良くなった要素 {better}/4 → 採用: {choice}"
          f"（3つ以上で良くなれば d2、そうでなければ単純な none）\n")
    return choice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upper", choices=["none", "d2"])
    a = ap.parse_args()
    upper = a.upper or compare_upper(a)

    X, Y, split = load(upper)
    nX = X.copy()
    bundle = {"upper": upper, "z_limit": Z_LIMIT, "train_end": TRAIN_END, "val_end": VAL_END, "models": {}}
    out = pd.DataFrame(index=X.index)
    out["split"] = split
    rows = []
    for name in SPEC:
        model, p, y, idx, clipped = fit_element(name, X, Y, split)
        bundle["models"][name] = model
        out[f"{name}_obs"], out[f"{name}_pred"] = y, p
        out["clipped_inputs"] = np.maximum(out.get("clipped_inputs", 0), clipped.to_numpy())
        kind = SPEC[name][0]
        for s in ("val", "test"):
            m = idx[s]
            base = None
            if name in NWP_OF:
                base = {"MAE": np.nanmean(np.abs(nX[NWP_OF[name]].to_numpy()[m] - y[m]))}
            rows.append({"要素": name, "期間": s, "日数": int(m.sum()), **score(kind, y[m], p[m], base)})
        if name == "strong":
            m = idx["val"]
            best = max([0.1, 0.2, 0.3, 0.4, 0.5], key=lambda c: (
                ((p[m] >= c) & (y[m] == 1)).sum() / max(((p[m] >= c) | (y[m] == 1)).sum(), 1)))
            bundle["strong_cut"] = best
        print(f"  {name} 学習済み", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, OUT / "bundle.pt")
    out.to_csv(DATA / "pred_ops.csv")
    t = pd.DataFrame(rows).set_index(["要素", "期間"])
    print(f"\n■ 運用用モデル（高層: {upper}）  val = 2024年 / test = 2025年1月〜")
    print(t.round(3).to_string())
    print(f"\n強風の確率の判断基準（val で決定）: {int(bundle['strong_cut'] * 100)}%以上")
    print(f"入力の制限（±{Z_LIMIT:g}）が働いた日: {int((out['clipped_inputs'] > 0).sum())} 日"
          f"（うち test {int(((out['clipped_inputs'] > 0) & (split == 'test')).sum())} 日）")
    print(f"保存: {OUT / 'bundle.pt'}, {DATA / 'pred_ops.csv'}")


if __name__ == "__main__":
    main()
