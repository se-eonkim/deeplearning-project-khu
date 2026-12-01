"""실험 4 분석: 은닉층 없음(선형) / 너비 / 깊이 비교 + 은닉층이 하는 일.

입력 (먼저 학습이 끝나 있어야 함, 명령은 model/REPORT_hidden_layers.md 부록 D):
  model/results/E4/E4_h{arch}_e23_s{s}.npz    확정 설정(23 epoch) 결과
  model/results/E4/E4_h{arch}_e100_s{s}.npz   100 epoch 곡선 (epoch 선택용, 테스트 없음)
  model/results/E4/E4_h{arch}_best_s{s}.npz   구성마다 3단계 규칙으로 고른 epoch 결과 (보조 비교)
  model/results/E4/weights_h{arch}_s{s}.npz   23 epoch 가중치 (은닉층 분석용)

출력:
  model/results/E4_tables.md
  model/figures/e4_*.png (6장)

실행 (레포 루트에서): python model/analyze_e4.py
"""
import sys
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parent
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(MODEL_DIR / "plots"))
sys.path.insert(0, str(ROOT / "data"))
import plot_style  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
from data import CONDITIONS, load_signals, load_train_val  # noqa: E402
from model import load_model  # noqa: E402
from plot_settings import moving_average  # noqa: E402
from plot_style import ACTIVITY_SHORT  # noqa: E402

RES = MODEL_DIR / "results" / "E4"
FIG = MODEL_DIR / "figures"
OUT_MD = MODEL_DIR / "results" / "E4_tables.md"

ARCHS = ["0", "50", "100", "113", "50x50", "100x100"]
LABEL = {"0": "linear (no hidden)", "50": "[50]", "100": "[100] (baseline)", "113": "[113] (params = [100,100])",
         "50x50": "[50, 50]", "100x100": "[100, 100]"}
SEEDS = (0, 1, 2)
SIT, STAND, LAY = 3, 4, 5


def n_params(arch, d_in=768, d_out=6):
    sizes = [d_in] + ([] if arch == "0" else [int(v) for v in arch.split("x")]) + [d_out]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def confusion(true, pred):
    c = np.zeros((6, 6))
    np.add.at(c, (true, pred), 1)
    return c / c.sum(1, keepdims=True)


def run_metrics(d):
    t, p, subj = d["test_true"], d["test_pred"], d["test_subject"]
    c = confusion(t, p)
    lay10 = (subj == 10) & (t == LAY)
    per_subj = [np.mean(p[subj == s] == t[subj == s]) for s in np.unique(subj)]
    walk = c[:3, :3]
    return dict(
        train=d["train_acc"][-1], val=d["val_acc"][-1], test=float(d["test_acc"]),
        per_class=np.diag(c), conf=c,
        sit2stand=c[SIT, STAND], stand2sit=c[STAND, SIT],
        walk_mix=(walk.sum() - np.trace(walk)) / 3,  # 걷기 3종 안에서 서로 헷갈린 비율 (행 평균)
        static2move=c[3:, :3].sum() / 3,             # 정적 3종을 움직임 3종으로 본 비율 (행 평균)
        lay10_wrong=int(np.sum(p[lay10] != LAY)), lay10_n=int(lay10.sum()),
        subj_min=min(per_subj), subj_max=max(per_subj),
    )


def collect(tag):
    out = {}
    for a in ARCHS:
        runs = [run_metrics(np.load(RES / f"E4_h{a}_{tag}_s{s}.npz")) for s in SEEDS]
        epochs = int(np.load(RES / f"E4_h{a}_{tag}_s0.npz")["epochs"])
        out[a] = dict(runs=runs, epochs=epochs)
    return out


def ms(runs, key, pct=True):
    v = np.array([r[key] for r in runs]) * (100 if pct else 1)
    return v.mean(), v.std()


# ---------- 은닉층이 하는 일: 선형으로 읽어 낼 수 있는 정보 ----------

def summary_features(raw):
    """원신호 (N, 128, 6), 단위 g / rad/s -> 채널별 평균 (N, 6), 채널별 표준편차 (N, 6)."""
    return raw.mean(1), raw.std(1)


def ridge_r2(Ztr, Ytr, Zte, Yte, lam=1e-3):
    """Z로 Y를 선형으로 맞추고(학습 데이터) 테스트 R^2 (열마다)."""
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-8
    A = np.c_[(Ztr - mu) / sd, np.ones(len(Ztr))]
    B = np.c_[(Zte - mu) / sd, np.ones(len(Zte))]
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ Ytr)
    pred = B @ W
    return 1 - ((Yte - pred) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)


def probe_acc(Ztr, ytr, Zte, yte, a=SIT, b=STAND, lam=1e-3):
    """앉기 vs 서기만 골라 선형(최소제곱) 분류기 -> 테스트 정확도."""
    mtr, mte = np.isin(ytr, [a, b]), np.isin(yte, [a, b])
    target = (ytr[mtr] == b).astype(float)[:, None] * 2 - 1
    mu, sd = Ztr[mtr].mean(0), Ztr[mtr].std(0) + 1e-8
    A = np.c_[(Ztr[mtr] - mu) / sd, np.ones(mtr.sum())]
    B = np.c_[(Zte[mte] - mu) / sd, np.ones(mte.sum())]
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ target)
    return float(np.mean(((B @ W)[:, 0] > 0) == (yte[mte] == b)))


def hidden_role():
    ch = CONDITIONS[5]
    (Xtr, ytr, _), _ = load_train_val(ch)
    Xte, yte, _ = load_signals("test", ch)
    (Rtr, _, _), _ = load_train_val(ch, flat=False, norm=False)
    Rte, _, _ = load_signals("test", ch, flat=False, norm=False)
    Mtr, Str = summary_features(Rtr)
    Mte, Ste = summary_features(Rte)
    Ytr, Yte = np.c_[Mtr, Str], np.c_[Mte, Ste]

    rows = {}  # 표현 이름 -> (seed별 R^2 배열 (12,), seed별 앉기/서기 probe)
    rows["X (input 768)"] = ([ridge_r2(Xtr, Ytr, Xte, Yte)], [probe_acc(Xtr, ytr, Xte, yte)])
    for a in ("100", "100x100"):
        per_layer = {}
        for s in SEEDS:
            net, _ = load_model(RES / f"weights_h{a}_s{s}.npz")
            Htr = net.hiddens(Xtr) if hasattr(net, "hiddens") else [net.hidden(Xtr)]
            Hte = net.hiddens(Xte) if hasattr(net, "hiddens") else [net.hidden(Xte)]
            for k, (htr, hte) in enumerate(zip(Htr, Hte), 1):
                r = per_layer.setdefault(f"H{k} of [{a.replace('x', ', ')}]", ([], []))
                r[0].append(ridge_r2(htr, Ytr, hte, Yte))
                r[1].append(probe_acc(htr, ytr, hte, yte))
        rows.update(per_layer)

    # 은닉 뉴런 하나하나: 어느 요약값과 가장 닮았나 ([100], 시드 0)
    net, _ = load_model(RES / "weights_h100_s0.npz")
    H = net.hidden(Xte)
    alive = H.std(0) > 0
    corr = np.zeros((H.shape[1], 12))
    for j in np.where(alive)[0]:
        for k in range(12):
            corr[j, k] = np.corrcoef(H[:, j], Yte[:, k])[0, 1]
    best_k = np.abs(corr).argmax(1)
    neuron = dict(dead=int((~alive).sum()), alive=int(alive.sum()),
                  best_is_std=int(np.sum(alive & (best_k >= 6))), best_is_mean=int(np.sum(alive & (best_k < 6))),
                  median_best_abs=float(np.median(np.abs(corr[alive]).max(1))))
    j_std = int(np.argmax(np.where(alive, np.abs(corr[:, 6:]).max(1), -1)))
    k_std = 6 + int(np.abs(corr[j_std, 6:]).argmax())
    example = dict(j=j_std, k=k_std, r=corr[j_std, k_std], h=H[:, j_std], f=Yte[:, k_std], y=yte)
    return rows, neuron, example, ch


# ---------- 표·그림 ----------

def fmt(m, s, d=1):
    return f"{m:.{d}f} ± {s:.{d}f}"


def write_tables(main, best, rows, neuron, ch):
    L = ["# 실험 4 결과표: 은닉층 없음 / 너비 / 깊이", "",
         "`python model/analyze_e4.py`가 만든다. 조건 ⑤(768), lr 0.1, He, 배치 100, 시드 0·1·2. 숫자는 시드 평균 ± 표준편차(%).", ""]
    for title, res in (("1. 확정 설정(23 epoch) 비교 (주 비교)", main),
                       ("2. 구성마다 epoch을 따로 고른 비교 (보조)", best)):
        L += [f"## {title}", ""]
        if res is best:
            L += ["3단계와 같은 규칙: 100 epoch 검증 곡선(시드 평균)의 5-epoch 이동평균 정점. 테스트는 보지 않고 골랐다.", ""]
        L += ["| 구성 | 파라미터 | epoch | 학습 | 검증 | 학습−검증 | 테스트 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for a in ARCHS:
            r = res[a]["runs"]
            gap = np.array([x["train"] - x["val"] for x in r]) * 100
            L.append(f"| {LABEL[a]} | {n_params(a):,} | {res[a]['epochs']} | {fmt(*ms(r, 'train'))} | {fmt(*ms(r, 'val'))} "
                     f"| {fmt(gap.mean(), gap.std())} | **{fmt(*ms(r, 'test'))}** |")
        L += ["", "행동별 정확도(재현율, 시드 평균)와 오류 칸:", "",
              "| 구성 | " + " | ".join(ACTIVITY_SHORT) + " | 앉기→서기 | 서기→앉기 | 걷기 3종 사이 | 정적→움직임 | 대상자 10 눕기 오답 | 대상자별 범위 |",
              "|---|" + "---:|" * 12]
        for a in ARCHS:
            r = res[a]["runs"]
            pc = np.mean([x["per_class"] for x in r], 0) * 100
            l10 = [x["lay10_wrong"] for x in r]
            L.append(f"| {LABEL[a]} | " + " | ".join(f"{v:.1f}" for v in pc)
                     + f" | {ms(r, 'sit2stand')[0]:.1f} | {ms(r, 'stand2sit')[0]:.1f} | {ms(r, 'walk_mix')[0]:.1f}"
                     + f" | {ms(r, 'static2move')[0]:.1f} | {'/'.join(map(str, l10))} (of {r[0]['lay10_n']})"
                     + f" | {ms(r, 'subj_min')[0]:.1f}~{ms(r, 'subj_max')[0]:.1f} |")
        L.append("")
    L += ["- 걷기 3종 사이: 걷기·계단↑·계단↓ 행에서 다른 걷기류로 간 비율의 행 평균. 정적→움직임: 앉기·서기·눕기 행에서 움직임 3종으로 간 비율의 행 평균.",
          "- 대상자 10 눕기 오답: 시드 0/1/2 각각 (대상자 10번 눕기 샘플 수 중).", ""]

    names = [f"{c}_{s}" for s in ("mean", "std") for c in ch]
    L += ["## 3. 은닉층이 하는 일: 각 표현에서 선형으로 읽어 낼 수 있는 것", "",
          "각 표현(입력 X, 은닉층 출력 H)에서 원신호 요약값을 **선형 회귀**로 맞춘 테스트 R² (학습 데이터로 맞춤, ridge 1e-3, 시드 평균).",
          "- 채널 평균(mean): 정지 상태에서는 중력 방향 = 자세. X의 선형 함수이다(128시점 평균).",
          "- 채널 표준편차(std): 2.56초 동안 얼마나 출렁였나 = 움직임 세기. X의 선형 함수가 아니다(제곱이 들어감).",
          "- 앉기/서기 probe: 앉기·서기 샘플만으로 선형 분류기를 맞춘 테스트 정확도.", "",
          "| 표현 | 평균 6개 R² (평균) | 표준편차 6개 R² (평균) | " + " | ".join(names) + " | 앉기/서기 probe |",
          "|---|---:|---:|" + "---:|" * 12 + "---:|"]
    for name, (r2s, probes) in rows.items():
        r2 = np.mean(r2s, 0)
        L.append(f"| {name} | {r2[:6].mean():.3f} | {r2[6:].mean():.3f} | " + " | ".join(f"{v:.2f}" for v in r2)
                 + f" | {np.mean(probes) * 100:.1f} |")
    L += ["", f"은닉 뉴런 100개 ([100], 시드 0, 테스트): 한 번도 켜지지 않는 뉴런 {neuron['dead']}개. 나머지 {neuron['alive']}개 중 "
          f"가장 닮은 요약값(|상관| 최대)이 표준편차인 뉴런 {neuron['best_is_std']}개, 평균인 뉴런 {neuron['best_is_mean']}개, "
          f"|상관| 최대값의 중앙값 {neuron['median_best_abs']:.2f}.", ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"saved {OUT_MD}")


SHORT_ARCH = {"0": "linear", "50": "[50]", "100": "[100]", "113": "[113]", "50x50": "[50, 50]", "100x100": "[100, 100]"}


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"saved {FIG / name}")


def fig_confusions(main):
    """선형 / [100] / [100, 100] 혼동행렬 (23 epoch, 시드 3개 합, 행별 비율)."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for k, a in enumerate(("0", "100", "100x100")):
        runs = [np.load(RES / f"E4_h{a}_e23_s{s}.npz") for s in SEEDS]
        c = confusion(np.concatenate([d["test_true"] for d in runs]), np.concatenate([d["test_pred"] for d in runs])) * 100
        im = ax[k].imshow(c, cmap="Blues", vmin=0, vmax=100)
        for i in range(6):
            for j in range(6):
                ax[k].text(j, i, f"{c[i, j]:.0f}", ha="center", va="center", fontsize=9,
                           color="white" if c[i, j] > 60 else "black")
        ax[k].set_xticks(range(6), ACTIVITY_SHORT)
        ax[k].set_yticks(range(6), ACTIVITY_SHORT)
        ax[k].set(xlabel="predicted", ylabel="true" if k == 0 else "",
                  title=f"{SHORT_ARCH[a]}  (test {np.mean([float(d['test_acc']) for d in runs]) * 100:.1f}%)")
    fig.colorbar(im, ax=ax, fraction=0.015, label="% of true class (row)")
    save(fig, "e4_confusion.png")


def fig_readout(rows):
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    names = list(rows)
    r2 = np.array([np.mean(rows[n][0], 0) for n in names])
    x = np.arange(len(names))
    b1 = ax.bar(x - 0.2, r2[:, :6].mean(1), 0.4, label="channel mean (posture)")
    b2 = ax.bar(x + 0.2, r2[:, 6:].mean(1), 0.4, label="channel std (movement strength)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, ["input X\n(768)", "H1 of\n[100]", "H1 of\n[100, 100]", "H2 of\n[100, 100]"])
    ax.set(ylim=(0, 1.12), ylabel="test $R^2$ of linear regression")
    ax.legend(loc="upper right", fontsize=9)
    save(fig, "e4_readout_r2.png")


def fig_unit(example, ch):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.scatter(example["f"], example["h"], c=example["y"], cmap="tab10", vmin=0, vmax=9, s=5, alpha=0.6)
    ax.set(xlabel=f"std of {ch[example['k'] - 6]} over 2.56 s (g)", ylabel=f"output of hidden unit {example['j']}",
           title=f"[100], seed 0, test data (r = {example['r']:.2f})")
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(k)) for k in range(6)]
    ax.legend(handles, ACTIVITY_SHORT, fontsize=8, loc="upper right")
    save(fig, "e4_hidden_unit.png")


def fig_test_acc(main, best):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(ARCHS))
    for off, res, col, lab in ((-0.18, main, "C0", "23 epochs (fixed)"), (0.18, best, "C1", "own epoch (val peak)")):
        acc = np.array([[r["test"] for r in res[a]["runs"]] for a in ARCHS]) * 100
        ax.bar(x + off, acc.mean(1), 0.36, color=col, alpha=0.6, label=lab)
        for i in range(len(ARCHS)):
            ax.plot([x[i] + off] * 3, acc[i], "k.", ms=4)
            ax.text(x[i] + off, acc[i].max() + 0.6, f"{acc[i].mean():.1f}", ha="center", fontsize=8)
    ax.set_xticks(x, [SHORT_ARCH[a] for a in ARCHS])
    ax.set(ylim=(40, 92), ylabel="test accuracy (%)")
    ax.legend(loc="upper left", fontsize=9)
    save(fig, "e4_test_accuracy.png")


def fig_curves():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, a in enumerate(ARCHS):
        va = np.mean([np.load(RES / f"E4_h{a}_e100_s{s}.npz")["val_acc"] for s in SEEDS], 0)
        tr = np.mean([np.load(RES / f"E4_h{a}_e100_s{s}.npz")["train_acc"] for s in SEEDS], 0)
        ax.plot(moving_average(va) * 100, color=f"C{i}", label=SHORT_ARCH[a])
        ax.plot(tr * 100, color=f"C{i}", lw=0.8, ls=":")
    ax.axvline(23, color="gray", lw=0.8, ls="--")
    ax.text(23.5, 42, "epoch 23", color="gray", fontsize=9)
    ax.set(ylim=(40, 101), xlabel="epoch", ylabel="accuracy (%)")
    ax.legend(fontsize=9, ncol=2, loc="lower right")
    save(fig, "e4_curves.png")


def fig_per_activity(main):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    pc = np.array([np.mean([r["per_class"] for r in main[a]["runs"]], 0) for a in ARCHS]) * 100
    im = ax.imshow(pc, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(pc.shape[0]):
        for j in range(6):
            ax.text(j, i, f"{pc[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if pc[i, j] > 60 else "black")
    ax.set_xticks(range(6), ACTIVITY_SHORT)
    ax.set_yticks(range(len(ARCHS)), [SHORT_ARCH[a] for a in ARCHS])
    fig.colorbar(im, ax=ax, fraction=0.04, label="accuracy (%)")
    save(fig, "e4_per_activity.png")


if __name__ == "__main__":
    main, best = collect("e23"), collect("best")
    rows, neuron, example, ch = hidden_role()
    write_tables(main, best, rows, neuron, ch)
    fig_confusions(main)
    fig_readout(rows)
    fig_unit(example, ch)
    fig_test_acc(main, best)
    fig_curves()
    fig_per_activity(main)
