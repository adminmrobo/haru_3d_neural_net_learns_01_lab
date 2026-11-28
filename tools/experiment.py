"""EP.11 신경망은 틀리면서 배운다 — 실험 재현 (numpy만 씀, 무작위는 시드 0 하나)

데이터: data/mails.csv — 원작 「신경망은 틀리면서 배운다」(안상선, CC BY-NC 4.0)의 가상 메일 660통(seed 0).
나누기는 CSV의 split 열을 그대로 쓴다(원작 브라우저 실습·Colab 코드와 같은 나누기).

하는 일
 1) 쉬운 세트(업무 메일 vs 광고 스팸) · 퍼셉트론: 틀린 메일에서만 선을 고친 기록
 2) 어려운 세트(뉴스레터 vs 피싱) · 바닥 두 축(링크·느낌표)만: 퍼셉트론과 경사하강법
 3) 활성화 함수: 시그모이드 곡선, 손으로 정한 가중치로 XOR (ReLU vs 꺾임 없음)
 4) 비용 그릇: 쉬운 세트 교차엔트로피 J(w1, w2) (b = 0으로 묶음) 위를 굴러가는 공, 학습률 세 가지
 5) 세 번째 축 글자 수 + 표준화: 원래 숫자 vs 표준화, 학습률 1과 0.000001
실행 (저장소 맨 위에서): python3 tools/experiment.py → data/nn_run.json
"""
import json
import numpy as np
import pandas as pd

SEED = 0
df = pd.read_csv("data/mails.csv")
r3 = lambda v: round(float(v), 3)
r4 = lambda v: round(float(v), 4)


def pick(which, feats):
    d = df[df["set"] == which]
    tr, te = d[d["split"] == "train"], d[d["split"] == "test"]
    return tr[feats].to_numpy(float), te[feats].to_numpy(float), tr["spam"].to_numpy(int), te["spam"].to_numpy(int)


def standardize(A, B):
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1
    return (A - mu) / sd, (B - mu) / sd, mu, sd


def baseline(ytr, yte):
    return float(np.mean(yte == int(np.mean(ytr) >= 0.5)))


sig = lambda z: 1 / (1 + np.exp(-z))


def bce(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def gd(X, y, eta, steps, fix_b=False, w0=None):
    """전체 배치 경사하강법 (시그모이드 + 교차엔트로피). 비용 기록과 (w, b) 경로를 돌려준다."""
    w = np.zeros(X.shape[1]) if w0 is None else np.array(w0, float)
    b, hist, path = 0.0, [], []
    with np.errstate(all="ignore"):
        for _ in range(steps):
            path.append([*w, b])
            p = sig(X @ w + b)
            hist.append(bce(p, y))
            w = w - eta * X.T @ (p - y) / len(y)
            if not fix_b:
                b = b - eta * np.mean(p - y)
        path.append([*w, b])
        hist.append(bce(sig(X @ w + b), y))
    return w, b, hist, path


acc = lambda w, b, X, y: float(np.mean(((X @ w + b) >= 0) == y))
out = {"seed": SEED}

# ---- 메일 660통 (그림용): [링크, 느낌표, 글자 수, 스팸, 어려운 세트?, 시험?, 종류]
KIND = {"business": 0, "ad_spam": 1, "newsletter": 2, "phishing": 3}
out["rows"] = [[int(r.links), int(r.exclaims), int(r.chars), int(r.spam), int(r.set == "hard"), int(r.split == "test"), KIND[r.kind]]
               for r in df.itertuples()]
out["counts"] = {k: int((df["kind"] == k).sum()) for k in KIND}

# ---- 1) 쉬운 세트 · 퍼셉트론 (곱하고, 더하고, 0과 비교 · 틀린 메일에서만 고침)
F2 = ["links", "exclaims"]
Xtr, Xte, ytr, yte = pick("easy", F2)
Ztr, Zte, mu, sd = standardize(Xtr, Xte)
rng = np.random.default_rng(SEED)
W_START, B_START = [-1.0, 0.5], 0.5               # 주판봇의 첫 선: 일부러 거꾸로 (링크가 적을수록 스팸이라고 봄)
w, b, eta = np.array(W_START), B_START, 0.1
fixes, epoch_err = [], []
for ep in range(100):
    wrong = 0
    for i in rng.permutation(len(Ztr)):
        pred = int(Ztr[i] @ w + b >= 0)
        if pred != ytr[i]:
            t = 1 if ytr[i] == 1 else -1                 # 스팸인데 놓쳤으면 +, 정상인데 잡았으면 −
            w = w + eta * t * Ztr[i]; b = b + eta * t; wrong += 1
            fixes.append({"ep": ep, "mail": [int(Xtr[i, 0]), int(Xtr[i, 1])], "spam": int(ytr[i]), "w": [r4(w[0]), r4(w[1])], "b": r4(b)})
    epoch_err.append(wrong)
    if wrong == 0:
        break
out["easy"] = {"start": {"w": W_START, "b": B_START}, "eta": eta, "mu": [r4(v) for v in mu], "sd": [r4(v) for v in sd], "w": [r4(v) for v in w], "b": r4(b),
               "fixes": fixes, "epoch_err": epoch_err, "n_fix": len(fixes), "epochs": len(epoch_err),
               "train": r3(acc(w, b, Ztr, ytr)), "test": r3(acc(w, b, Zte, yte)), "base": r3(baseline(ytr, yte)),
               "n_train": int(len(ytr)), "n_test": int(len(yte))}

# ---- 2) 어려운 세트 · 바닥 두 축만
Xtr, Xte, ytr, yte = pick("hard", F2)
Ztr, Zte, mu, sd = standardize(Xtr, Xte)
rng = np.random.default_rng(SEED)
w, b = np.zeros(2), 0.0
err_h = []
for ep in range(100):
    wrong = 0
    for i in rng.permutation(len(Ztr)):
        if int(Ztr[i] @ w + b >= 0) != ytr[i]:
            t = 1 if ytr[i] == 1 else -1
            w = w + 0.3 * t * Ztr[i]; b = b + 0.3 * t; wrong += 1
    err_h.append(wrong)
wg, bg, hg, _ = gd(Ztr, ytr, 1.0, 200)
out["hard2"] = {"perc_err": err_h, "perc_train": r3(acc(w, b, Ztr, ytr)), "perc_test": r3(acc(w, b, Zte, yte)),
                "gd_test": r3(acc(wg, bg, Zte, yte)), "gd_cost": r3(hg[-1]), "base": r3(baseline(ytr, yte)),
                "n_train": int(len(ytr)), "n_test": int(len(yte))}

# ---- 3) 활성화 함수
relu = lambda z: np.maximum(0, z)
XO = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
xor = {}
for name, f in [("relu", relu), ("none", lambda z: z)]:
    h1, h2 = f(XO.sum(1)), f(XO.sum(1) - 1)
    o = h1 - 2 * h2
    xor[name] = {"out": [float(v) for v in o], "pred": [int(v >= 0.5) for v in o]}
out["xor"] = xor
out["sigmoid_pts"] = [[z, r3(sig(z))] for z in (-4, -2, 0, 2, 4)]

# ---- 4) 비용 그릇: 쉬운 세트, b = 0으로 묶은 J(w1, w2)
Xtr, Xte, ytr, yte = pick("easy", F2)
Ztr, Zte, *_ = standardize(Xtr, Xte)
G = np.linspace(-2, 6, 33)
bowl = [[r3(bce(sig(Ztr @ np.array([a, c])), ytr)) for a in G] for c in G]   # bowl[j][i] = J(w1=G[i], w2=G[j])
W0 = [-1.5, -1.0]                                    # 일부러 틀린 쪽에서 출발
balls = {}
for eta in (0.05, 0.5, 3.0):
    w, b, h, p = gd(Ztr, ytr, eta, 60, fix_b=True, w0=W0)
    balls[str(eta)] = {"path": [[r3(q[0]), r3(q[1])] for q in p], "cost": [r3(v) for v in h], "test": r3(acc(w, 0, Zte, yte))}
curves = {}
for eta in (0.05, 0.5, 3.0):
    w, b, h, _ = gd(Ztr, ytr, eta, 100)
    curves[str(eta)] = {"cost": [r4(v) for v in h[:101]], "test": r3(acc(w, b, Zte, yte))}
out["bowl"] = {"grid": [r3(v) for v in G], "J": bowl, "w0": W0, "balls": balls, "curves": curves}

# ---- 5) 세 번째 축 글자 수 + 표준화 (어려운 세트)
F3 = ["chars", "links", "exclaims"]
Xtr, Xte, ytr, yte = pick("hard", F3)
Ztr, Zte, mu, sd = standardize(Xtr, Xte)
norm = {}
for name, A, B in [("raw", Xtr, Xte), ("std", Ztr, Zte)]:
    for eta in (1.0, 1e-6):
        w, b, h, _ = gd(A, ytr, eta, 200)
        fin = np.isfinite(h[-1])
        norm[f"{name}_{eta:g}"] = {"cost": [r3(v) if np.isfinite(v) else None for v in h[::5]], "final": r3(h[-1]) if fin else None,
                                   "test": r3(acc(w, b, B, yte)) if fin else None}
w3, b3, h3, _ = gd(Ztr, ytr, 1.0, 200)
out["hard3"] = {"mu": [r4(v) for v in mu], "sd": [r4(v) for v in sd], "w": [r4(v) for v in w3], "b": r4(b3),
                "train": r3(acc(w3, b3, Ztr, ytr)), "test": r3(acc(w3, b3, Zte, yte)), "base": r3(baseline(ytr, yte)),
                "norm": norm, "scale": {"chars": [int(Xtr[:, 0].min()), int(Xtr[:, 0].max())], "links": [int(Xtr[:, 1].min()), int(Xtr[:, 1].max())]}}

json.dump(out, open("data/nn_run.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
E, H2, H3 = out["easy"], out["hard2"], out["hard3"]
print(f"쉬운 세트 퍼셉트론: 고친 횟수 {E['n_fix']} · 바퀴 {E['epochs']} · 시험 {E['test']:.3f} (기준선 {E['base']:.3f})")
print(f"어려운 세트 두 축: 퍼셉트론 시험 {H2['perc_test']:.3f} · 경사하강 시험 {H2['gd_test']:.3f} (기준선 {H2['base']:.3f}) · 마지막 바퀴 틀린 수 {H2['perc_err'][-1]}")
print(f"어려운 세트 세 축 + 표준화: 시험 {H3['test']:.3f} · 학습 {H3['train']:.3f}")
for k, v in H3["norm"].items():
    print(f"  {k:9s} 200걸음 뒤 비용 {v['final']} · 시험 {v['test']}")
for k, v in out["bowl"]["balls"].items():
    print(f"  공 η={k}: 비용 {v['cost'][0]} → {v['cost'][-1]}")
for k, v in out["bowl"]["curves"].items():
    print(f"  곡선 η={k}: 비용 {v['cost'][0]} → {v['cost'][-1]} · 시험 {v['test']}")
print("XOR", out["xor"])
