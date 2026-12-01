"""실험 2 조건 ②(body_acc만)에서 눕기 정확도가 74.5%로 예상보다 높은 원인 확인.

예상: body_acc는 0.3Hz 필터로 중력을 뺀 신호라 정지 상태에서는 ≈ 0 → 앉기·서기·눕기를 못 가름.
결과: 앉기·서기는 49%로 예상대로지만 눕기는 74.5%.

확인 1 (데이터): 정지 상태 body_acc의 작은 흔들림(구간 안 표준편차)을 축별로, 그 축에 중력이 실렸는지(total_acc 평균)에 따라 비교
확인 2 (모델): 조건 ② 모델(시드 0~2)에 테스트 입력을 조작해 넣고 눕기 정확도가 어떻게 바뀌는지
  - 시간 순서 섞기       : 시간 패턴을 지우고 값의 분포(크기)만 남김
  - 구간 평균 빼기       : 남은 중력(직류 성분)을 지움
  - 흔들림 크기 맞추기   : 구간마다 축별 표준편차를 정적 평균으로 맞춤 (크기 정보 지움)
  - x축 / z축 크기 ×0.5, ×2

모델 가중치: data/results/weights_c2_s{0,1,2}.npz
  = python model/train.py --cond 2 --seed s --test --save-weights ... 로 다시 학습한 것.
    test_pred가 data/results/E2_c2_s{s}.npz와 완전히 같음을 확인 (이 스크립트에서도 assert)
출력: data/figures/body_acc_lay_check.png, 콘솔 표
실행 (레포 루트에서): python data/check_body_acc_lay.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "data"), str(ROOT / "model"), str(ROOT / "model" / "plots")]
import plot_style  # noqa: E402,F401  (모델 담당 그림 스타일, 읽기만 함)
import matplotlib.pyplot as plt  # noqa: E402

from data import CHANNELS, SENSORS, VAL_SUBJECTS, flatten, load_signals, normalize  # noqa: E402
from model import load_model  # noqa: E402

RES = ROOT / "data" / "results"
FIG = ROOT / "data" / "figures"
BODY = SENSORS["body_acc"]
STATIC = (3, 4, 5)
STATIC_NAME = ["Sit", "Stand", "Lay"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # 범주 색 1~3번 (고정 순서)


def data_check():
    """학습 16명의 정적 구간: 축별 body_acc 흔들림 vs 그 축의 중력."""
    raw, y, subj = load_signals("train", CHANNELS, flat=False, norm=False)
    m = np.isin(y, STATIC) & ~np.isin(subj, VAL_SUBJECTS)
    g = raw[m][:, :, 0:3].mean(axis=1)        # total_acc 구간 평균 = 중력 방향 [g]
    wob = raw[m][:, :, 3:6].std(axis=1)       # body_acc 구간 안 표준편차 [g]
    yy = y[m]

    print("확인 1. 정지 상태 body_acc 흔들림 (학습 16명, 구간 안 표준편차의 중앙값, g)")
    print(f"{'':<8}{'x':>9}{'y':>9}{'z':>9}{'x/z':>8}   total_acc 평균 (x, y, z)")
    for k, name in zip(STATIC, STATIC_NAME):
        w = wob[yy == k]
        print(f"{name:<8}" + "".join(f"{v:>9.4f}" for v in np.median(w, 0))
              + f"{np.median(w[:, 0] / w[:, 2]):>8.2f}   {np.array2string(g[yy == k].mean(0), precision=2)}")
    print("축에 중력이 실렸는지(|중력| ≥ 0.5g)에 따른 그 축 흔들림 중앙값")
    perp = {}
    for a, ax in enumerate("xyz"):
        on = np.abs(g[:, a]) >= 0.5
        perp[ax] = (np.median(wob[~on, a]), np.median(wob[on, a]))
        print(f"  {ax}: 중력과 수직 {perp[ax][0]:.4f} (n={np.sum(~on)}) / 중력 방향 {perp[ax][1]:.4f} (n={np.sum(on)})")
    return wob, yy, perp


def model_check():
    raw, y, _ = load_signals("test", BODY, flat=False, norm=False)
    nets = []
    for s in range(3):
        net, cfg = load_model(RES / f"weights_c2_s{s}.npz")
        assert list(cfg["channels"]) == BODY and int(cfg["seed"]) == s
        ref = np.load(RES / f"E2_c2_s{s}.npz")["test_pred"]
        assert np.array_equal(np.argmax(net.predict(flatten(normalize(raw, BODY))), 1), ref), "가중치가 E2 결과와 다름"
        nets.append(net)

    def recall(r):
        x = flatten(normalize(r, BODY))
        out = []
        for net in nets:
            p = np.argmax(net.predict(x), 1)
            out.append([np.mean(p[y == k] == k) for k in STATIC])
        return np.mean(out, axis=0)  # 시드 3개 평균

    rng = np.random.default_rng(0)
    mu = raw.mean(axis=1, keepdims=True)
    sd = raw.std(axis=1, keepdims=True)
    target = raw[np.isin(y, STATIC)].std(axis=1).mean(axis=0)
    perm = np.stack([rng.permutation(raw.shape[1]) for _ in range(len(raw))])

    def scaled(axis, f):
        r = raw.copy()
        r[:, :, axis] *= f
        return r

    cases = [
        ("original", raw),
        ("time order shuffled", np.take_along_axis(raw, perm[:, :, None], axis=1)),
        ("window mean removed", raw - mu),
        ("wobble size equalized", mu + (raw - mu) / np.maximum(sd, 1e-6) * target),
        ("x amplitude x0.5", scaled(0, 0.5)),
        ("x amplitude x2", scaled(0, 2.0)),
        ("z amplitude x0.5", scaled(2, 0.5)),
        ("z amplitude x2", scaled(2, 2.0)),
    ]
    print("\n확인 2. 조건 ② 모델에 조작한 테스트 입력 (정확도 %, 시드 3개 평균)")
    print(f"{'':<24}{'Sit':>7}{'Stand':>7}{'Lay':>7}")
    res = []
    for name, r in cases:
        rc = recall(r)
        res.append((name, rc))
        print(f"{name:<24}" + "".join(f"{100 * v:>7.1f}" for v in rc))
    return res


def figure(wob, yy, perp, res):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    x = np.arange(3)
    w = 0.26
    for j, (k, name) in enumerate(zip(STATIC, STATIC_NAME)):
        a1.bar(x + (j - 1) * w, np.median(wob[yy == k], 0), w * 0.9, color=COLORS[j], label=name)
    a1.set_xticks(x, ["body_acc x", "body_acc y", "body_acc z"])
    a1.set(ylabel="median within-window std [g]",
           title="(a) Static wobble per axis (train 16 subjects)\nupright: gravity on x  /  lying: gravity on y, z")
    a1.yaxis.grid(True, color="#e5e5e5", lw=0.6)
    a1.set_axisbelow(True)
    a1.legend(frameon=False)

    names = [n for n, _ in res][::-1]
    lay = np.array([r[2] for _, r in res])[::-1]
    a2.barh(np.arange(len(names)), lay, 0.6, color="#1baf7a")
    a2.axvline(res[0][1][2], color="#555555", lw=1, ls="--")
    for i, v in enumerate(lay):
        a2.text(v + 0.012, i, f"{100 * v:.1f}%", va="center", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    a2.set_yticks(np.arange(len(names)), names)
    a2.set(xlim=(0, 1), xlabel="Lay recall of condition (2) model (test, 3 seeds)",
           title="(b) What the body_acc model uses to find Lay")
    a2.xaxis.grid(True, color="#e5e5e5", lw=0.6)
    a2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "body_acc_lay_check.png")
    plt.close(fig)
    print("saved", FIG / "body_acc_lay_check.png")


if __name__ == "__main__":
    wob, yy, perp = data_check()
    res = model_check()
    figure(wob, yy, perp, res)
