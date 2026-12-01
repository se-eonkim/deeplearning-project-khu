"""실험 2 (센서 비교) 결과 정리: 표 + 그림. 다시 돌려도 같은 결과가 나온다.

입력: data/results/E2_c{1..5}_s{0,1,2}.npz  (model/train.py --test --out 으로 만든 파일)
출력:
  data/results/E2_runs.csv           실행 15회: 조건, 시드, 검증·테스트 정확도, 학습 곡선 점검
  data/results/E2_tables.md          자동 생성 표 (조건별 정확도, 행동별 정확도, 대상자별, 눕기 오분류, 차이 판정)
  data/figures/E2_confusion_c{k}.png 조건별 혼동행렬 (시드 3개 예측 합침, 행별 비율)
  data/figures/E2_confusion_all.png  5장 한 그림
  data/figures/sensor_comparison.png 조건별 전체·행동별 정확도 (평균 ± 표준편차, README 4단계 산출 이름)
  data/figures/E2_subjects.png       테스트 대상자 9명 × 조건 정확도
  data/figures/E2_curves.png         조건별 학습·검증 정확도 곡선 (점검용)

실행 (레포 루트에서): python data/analyze_e2.py
대상자 번호는 load_signals("test")의 세 번째 반환값 (테스트 순서 고정, train.py 결과에는 없음).
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "model" / "plots"))
import plot_style  # noqa: E402,F401  (모델 담당 그림 스타일, 읽기만 함)
import matplotlib.pyplot as plt  # noqa: E402

from data import ACTIVITIES, CONDITIONS, load_signals  # noqa: E402

RES = ROOT / "data" / "results"
FIG = ROOT / "data" / "figures"
SEEDS = (0, 1, 2)
CONDS = (1, 2, 3, 4, 5)
SHORT = plot_style.ACTIVITY_SHORT  # Walk Up Down Sit Stand Lay (0~5)
COND_NAME = {1: "(1) gyro", 2: "(2) body_acc", 3: "(3) total_acc", 4: "(4) body_acc+gyro", 5: "(5) total_acc+gyro"}
COND_KO = {1: "① body_gyro", 2: "② body_acc", 3: "③ total_acc", 4: "④ body_acc+gyro", 5: "⑤ total_acc+gyro"}
KO = ["걷기", "계단↑", "계단↓", "앉기", "서기", "눕기"]
# 범주 색 (dataviz 기본 팔레트 1~5번, 고정 순서. 검증 스크립트 통과, 대비 경고 -> 범례와 표를 같이 둔다)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
LAY = 5


def load_runs():
    runs = {}
    for c in CONDS:
        for s in SEEDS:
            p = RES / f"E2_c{c}_s{s}.npz"
            if not p.exists():
                raise FileNotFoundError(f"{p} 없음. model/train.py --cond {c} --seed {s} --test --out {p}")
            d = np.load(p)
            assert int(d["cond"]) == c and int(d["seed"]) == s, p
            assert list(d["channels"]) == CONDITIONS[c], f"{p}: 채널이 CONDITIONS[{c}]와 다름"
            runs[c, s] = d
    return runs


def confusion(true, pred):
    cm = np.zeros((6, 6), dtype=np.int64)
    np.add.at(cm, (true, pred), 1)
    return cm


def row_rate(cm):
    return cm / cm.sum(axis=1, keepdims=True)


def pct(x):
    return f"{100 * x:.1f}"


def mean_std(xs):
    xs = np.asarray(xs, dtype=float)
    return xs.mean(), xs.std(ddof=1)  # 시드 3개 표본 표준편차 (model/REPORT.md와 같은 방식)


def check_curves(runs):
    """loss가 내려갔는지, NaN이 없는지. 이상하면 결과를 쓰지 않는다."""
    bad = []
    for (c, s), d in runs.items():
        tl = d["train_loss"]
        ok = np.all(np.isfinite(tl)) and np.all(np.isfinite(d["val_loss"])) and tl[-1] < 0.5 * tl[0] \
            and len(tl) == int(d["epochs"]) + 1
        if not ok:
            bad.append((c, s))
    return bad


def draw_confusion(ax, rate, title):
    im = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for k in range(6):
            ax.text(k, i, f"{rate[i, k]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if rate[i, k] > 0.5 else "black")
    ax.set_xticks(range(6), SHORT)
    ax.set_yticks(range(6), SHORT)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    ax.spines[:].set_visible(True)
    return im


def main():
    FIG.mkdir(exist_ok=True)
    runs = load_runs()
    _, y_te, subj = load_signals("test", CONDITIONS[1])
    subjects = np.unique(subj)
    for d in runs.values():
        assert np.array_equal(d["test_true"], y_te), "test_true 순서가 load_signals('test')와 다름"

    bad = check_curves(runs)
    if bad:
        raise SystemExit(f"학습 곡선 이상 (NaN 또는 loss 안 내려감): {bad} -> 결과를 쓰지 말고 모델 담당과 공유")

    # ---------- 실행별 ----------
    rows = []
    for (c, s), d in sorted(runs.items()):
        rows.append(dict(cond=c, seed=s, dim=128 * len(CONDITIONS[c]), test_acc=float(d["test_acc"]),
                         final_val_acc=float(d["val_acc"][-1]), final_train_acc=float(d["train_acc"][-1]),
                         train_loss_start=float(d["train_loss"][0]), train_loss_end=float(d["train_loss"][-1])))
    with open(RES / "E2_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---------- 조건별 집계 ----------
    acc = {c: mean_std([runs[c, s]["test_acc"] for s in SEEDS]) for c in CONDS}
    val = {c: mean_std([runs[c, s]["val_acc"][-1] for s in SEEDS]) for c in CONDS}
    recall = {}   # (c) -> (6, 3)  시드별 행동별 정확도
    cm_pool = {}  # 시드 3개 합친 혼동행렬
    subj_acc = {}  # (c) -> (n_subj,) 시드 평균
    for c in CONDS:
        recall[c] = np.stack([np.diag(row_rate(confusion(y_te, runs[c, s]["test_pred"]))) for s in SEEDS], axis=1)
        cm_pool[c] = sum(confusion(y_te, runs[c, s]["test_pred"]) for s in SEEDS)
        subj_acc[c] = np.array([np.mean([np.mean(runs[c, s]["test_pred"][subj == p] == y_te[subj == p]) for s in SEEDS])
                                for p in subjects])

    # ---------- 표 (마크다운) ----------
    L = ["# 실험 2 자동 생성 표", "", "`python data/analyze_e2.py`가 만든다. 손으로 고치지 않는다. 해석은 `E2_summary.md`.", "",
         "테스트 9명 2,947개, 시드 0·1·2, 학습 설정은 `train.py` 기본값 (lr 0.1, He, 은닉 100, 23 epoch, 배치 100).", ""]
    # 0. 재현 확인과 테스트 구성
    L += ["## 0. 재현 확인 · 테스트 구성", "",
          "조건 ⑤는 3단계(모델 담당)와 같은 설정이라 `model/results/c5_h100_lr0.1_he_e23_s{s}.npz`와 같아야 한다.", "",
          "| 시드 | 실험 2 test acc | 3단계 test acc | test_pred 같음 | 검증 곡선 같음 |", "|---|---|---|---|---|"]
    for s in SEEDS:
        ref_p = ROOT / "model" / "results" / f"c5_h100_lr0.1_he_e23_s{s}.npz"
        if not ref_p.exists():
            L.append(f"| {s} | {pct(runs[5, s]['test_acc'])} | (파일 없음) | - | - |")
            continue
        ref = np.load(ref_p)
        L.append(f"| {s} | {pct(runs[5, s]['test_acc'])} | {pct(ref['test_acc'])} "
                 f"| {np.array_equal(runs[5, s]['test_pred'], ref['test_pred'])} "
                 f"| {np.allclose(runs[5, s]['val_acc'], ref['val_acc'])} |")
    cnt = np.bincount(y_te, minlength=6)
    L += ["", "| 테스트 | " + " | ".join(KO) + " | 정적 3종 비율 |", "|---" * 8 + "|",
          "| 샘플 수 | " + " | ".join(str(n) for n in cnt) + f" | {cnt[3:].sum()}/{cnt.sum()} = {pct(cnt[3:].sum() / cnt.sum())}% |", ""]
    bad_static = {c: np.mean([np.mean(np.isin(runs[c, s]["test_pred"][np.isin(y_te, [3, 4, 5])], [0, 1, 2]))
                              for s in SEEDS]) for c in CONDS}
    L += ["정적 3종이 움직임 3종으로 예측된 비율 (%, 시드 평균): "
          + ", ".join(f"{COND_KO[c]} {pct(bad_static[c])}" for c in CONDS), ""]
    L += ["## 1. 조건별 정확도 (%, 평균 ± 표준편차, 시드 3개)", "",
          "| 조건 | 차원 | 테스트 | 검증 (마지막 epoch) | 시드 0 / 1 / 2 (테스트) |", "|---|---|---|---|---|"]
    for c in CONDS:
        seeds = " / ".join(pct(runs[c, s]["test_acc"]) for s in SEEDS)
        L.append(f"| {COND_KO[c]} | {128 * len(CONDITIONS[c])} | **{pct(acc[c][0])} ± {pct(acc[c][1])}** "
                 f"| {pct(val[c][0])} ± {pct(val[c][1])} | {seeds} |")
    L += ["", "## 2. 행동별 정확도 (행별 재현율 %, 시드 3개 평균 ± 표준편차)", "",
          "| 조건 | " + " | ".join(KO) + " | 정적 3종 평균 | 움직임 3종 평균 |", "|---" * 9 + "|"]
    for c in CONDS:
        m, sd = recall[c].mean(1), recall[c].std(1, ddof=1)
        cells = [f"{pct(a)} ± {pct(b)}" for a, b in zip(m, sd)]
        L.append(f"| {COND_KO[c]} | " + " | ".join(cells) + f" | {pct(m[3:].mean())} | {pct(m[:3].mean())} |")

    L += ["", "## 3. 주요 혼동 (시드 3개 합친 혼동행렬, 행별 비율 %, 대각 제외 상위 4개)", "",
          "| 조건 | 1위 | 2위 | 3위 | 4위 |", "|---|---|---|---|---|"]
    for c in CONDS:
        r = row_rate(cm_pool[c]).copy()
        np.fill_diagonal(r, 0)
        top = np.dstack(np.unravel_index(np.argsort(r, axis=None)[::-1][:4], r.shape))[0]
        L.append(f"| {COND_KO[c]} | " + " | ".join(f"{KO[i]}→{KO[k]} {pct(r[i, k])}" for i, k in top) + " |")

    L += ["", "## 4. 차이 판정 (정확도 순, 이웃한 조건끼리)", "",
          "기준: 평균 차이가 두 조건의 시드 표준편차 중 큰 값보다 작으면 \"차이 없음\".", "",
          "| 비교 | 평균 차이 (%p) | 큰 표준편차 (%p) | 판정 |", "|---|---|---|---|"]
    order = sorted(CONDS, key=lambda c: -acc[c][0])
    pairs = list(zip(order, order[1:])) + [(4, 1), (4, 2), (1, 2), (5, 3)]
    seen = set()
    for a, b in pairs:
        if (a, b) in seen or (b, a) in seen:
            continue
        seen.add((a, b))
        hi, lo = (a, b) if acc[a][0] >= acc[b][0] else (b, a)
        diff = acc[hi][0] - acc[lo][0]
        sd = max(acc[hi][1], acc[lo][1])
        L.append(f"| {COND_KO[hi]} > {COND_KO[lo]} | {100 * diff:.1f} | {100 * sd:.1f} | "
                 f"{'차이 있음' if diff > sd else '**차이 없음**'} |")

    L += ["", "## 5. 대상자별 테스트 정확도 (%, 시드 3개 평균)", "",
          "| 대상자 | 샘플 수 | " + " | ".join(COND_KO[c] for c in CONDS) + " |", "|---" * 7 + "|"]
    for j, p in enumerate(subjects):
        L.append(f"| {p} | {np.sum(subj == p)} | " + " | ".join(pct(subj_acc[c][j]) for c in CONDS) + " |")

    L += ["", "## 6. 눕기 오분류: 대상자 10번", "",
          "시드 3개 합계. 눕기 정답 샘플 중 틀린 개수(시드 3개 × 샘플 수 기준)와, 틀린 것의 예측 행동.", "",
          "| 조건 | 눕기 정확도 | 눕기 오분류 (전체) | 그중 대상자 10번 | 10번 눕기 정확도 | 10번 눕기 오분류의 예측 |", "|---|---|---|---|---|---|"]
    lay = y_te == LAY
    lay10 = lay & (subj == 10)
    for c in CONDS:
        preds = np.stack([runs[c, s]["test_pred"] for s in SEEDS])
        wrong = (preds != LAY) & lay
        w10 = wrong[:, lay10]
        where = np.bincount(preds[:, lay10][w10], minlength=6)
        where_s = ", ".join(f"{KO[k]} {n}" for k, n in enumerate(where) if n) or "-"
        L.append(f"| {COND_KO[c]} | {pct(1 - wrong.sum() / (3 * lay.sum()))} | {wrong.sum()} | {w10.sum()} "
                 f"| {pct(1 - w10.sum() / (3 * lay10.sum()))} | {where_s} |")
    L += ["", f"대상자 10번 눕기 샘플: {lay10.sum()}개 (테스트 눕기 {lay.sum()}개 중)."]
    # 세 시드가 같은 샘플을 틀리는지
    L += ["", "| 조건 | 시드 3개 모두 틀린 눕기 샘플 | 그중 10번 |", "|---|---|---|"]
    for c in CONDS:
        preds = np.stack([runs[c, s]["test_pred"] for s in SEEDS])
        allw = np.all(preds != LAY, axis=0) & lay
        L.append(f"| {COND_KO[c]} | {allw.sum()} | {(allw & (subj == 10)).sum()} |")
    L += ["", "원인(중력 방향) 분석은 `python data/check_subject10.py`."]

    L += ["", "## 7. 대상자 × 행동 정확도 (%, 시드 3개 평균, 조건 ③·⑤)", "",
          "| 조건 | 대상자 | " + " | ".join(KO) + " |", "|---" * 8 + "|"]
    for c in (3, 5):
        preds = np.stack([runs[c, s]["test_pred"] for s in SEEDS])
        for p in subjects:
            cells = []
            for k in range(6):
                m = (subj == p) & (y_te == k)
                cells.append(pct(np.mean(preds[:, m] == k)) if m.any() else "-")
            L.append(f"| {COND_KO[c]} | {p} | " + " | ".join(cells) + " |")
    (RES / "E2_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- 그림 ----------
    for c in CONDS:
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        im = draw_confusion(ax, row_rate(cm_pool[c]), f"{COND_NAME[c]}: acc {acc[c][0]:.3f} (3 seeds pooled)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.savefig(FIG / f"E2_confusion_c{c}.png")
        plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(24, 5))
    for ax, c in zip(axes, CONDS):
        im = draw_confusion(ax, row_rate(cm_pool[c]), f"{COND_NAME[c]}\nacc {100 * acc[c][0]:.1f} ± {100 * acc[c][1]:.1f}%")
        if c != 1:
            ax.set_ylabel("")
    fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="row-normalized rate")
    fig.suptitle("Experiment 2: test confusion by sensor condition (rows = true, 3 seeds pooled)", y=1.03)
    fig.savefig(FIG / "E2_confusion_all.png")
    plt.close(fig)

    # 전체 + 행동별 정확도 (묶은 막대)
    groups = ["Overall"] + SHORT
    x = np.arange(len(groups))
    wd = 0.16
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for j, c in enumerate(CONDS):
        m = np.r_[acc[c][0], recall[c].mean(1)]
        sd = np.r_[acc[c][1], recall[c].std(1, ddof=1)]
        ax.bar(x + (j - 2) * wd, m, wd * 0.9, yerr=sd, capsize=2, color=COLORS[j], label=COND_NAME[c],
               error_kw=dict(lw=0.8, ecolor="#555555"))
    ax.axvline(0.5, color="#bbbbbb", lw=0.8)
    ax.set_xticks(x, groups)
    ax.set(ylim=(0, 1.05), ylabel="test accuracy (recall)", title="Experiment 2: accuracy by condition (mean ± std, 3 seeds)")
    ax.yaxis.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.savefig(FIG / "sensor_comparison.png")
    plt.close(fig)

    # 대상자 × 조건
    M = np.stack([subj_acc[c] for c in CONDS], axis=1)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for k in range(M.shape[1]):
            ax.text(k, i, f"{M[i, k]:.2f}", ha="center", va="center", fontsize=9, color="white" if M[i, k] > 0.5 else "black")
    ax.set_xticks(range(5), [COND_NAME[c].replace(" ", "\n", 1) for c in CONDS], fontsize=9)
    ax.set_yticks(range(len(subjects)), [f"subject {p}" for p in subjects])
    ax.set(title="Test accuracy by subject (mean of 3 seeds)")
    ax.spines[:].set_visible(True)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(FIG / "E2_subjects.png")
    plt.close(fig)

    # 학습 곡선 (점검용)
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.6), sharey=True)
    for ax, c in zip(axes, CONDS):
        for s in SEEDS:
            d = runs[c, s]
            ax.plot(d["train_acc"], color=COLORS[0], lw=1.2, alpha=0.8, label="train" if s == 0 else None)
            ax.plot(d["val_acc"], color=COLORS[1], lw=1.2, alpha=0.8, label="validation" if s == 0 else None)
        ax.set(title=COND_NAME[c], xlabel="epoch", ylim=(0, 1))
        ax.yaxis.grid(True, color="#e5e5e5", lw=0.6)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(loc="lower right", frameon=False)
    fig.suptitle("Experiment 2: learning curves (3 seeds each)", y=1.03)
    fig.savefig(FIG / "E2_curves.png")
    plt.close(fig)

    print((RES / "E2_tables.md").read_text(encoding="utf-8"))
    print("saved:", ", ".join(p.name for p in sorted(FIG.glob("E2_*.png"))))


if __name__ == "__main__":
    main()
