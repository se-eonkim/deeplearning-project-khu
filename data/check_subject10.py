"""대상자 10번 눕기 오분류 원인 확인 (실험 2 조건 ③·⑤).

3단계와 실험 2에서 눕기 오분류가 대상자 10번에 몰렸다 (⑤: 시드 3개 모두 같은 27개 → 계단↑).
여기서는 눕기 구간의 중력 방향(total_acc 구간 평균)을 학습 데이터와 비교한다.

입력: data/results/E2_c{3,5}_s{0,1,2}.npz (python data/run_e2.py), UCI 원신호
출력: data/figures/subject10_lay_gravity.png, 콘솔 표
실행 (레포 루트에서): python data/check_subject10.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "data"), str(ROOT / "model" / "plots")]
import plot_style  # noqa: E402,F401  (모델 담당 그림 스타일, 읽기만 함)
import matplotlib.pyplot as plt  # noqa: E402

from data import SENSORS, VAL_SUBJECTS, load_signals  # noqa: E402

RES = ROOT / "data" / "results"
FIG = ROOT / "data" / "figures"
LAY = 5
SUBJ = 10


def main():
    FIG.mkdir(exist_ok=True)
    raw_tr, y_tr, s_tr = load_signals("train", SENSORS["total_acc"], flat=False, norm=False)
    raw_te, y_te, s_te = load_signals("test", SENSORS["total_acc"], flat=False, norm=False)
    g_tr = raw_tr.mean(axis=1)  # 구간 평균 = 중력 방향 [g]
    g_te = raw_te.mean(axis=1)

    fit16 = (y_tr == LAY) & ~np.isin(s_tr, VAL_SUBJECTS)  # 모델이 학습한 눕기 (16명)
    all21 = y_tr == LAY                                   # 검증 5명 포함
    lay10 = (y_te == LAY) & (s_te == SUBJ)
    lay_other = (y_te == LAY) & (s_te != SUBJ)

    wrong = {}
    for c in (3, 5):
        preds = np.stack([np.load(RES / f"E2_c{c}_s{s}.npz")["test_pred"] for s in range(3)])
        wrong[c] = np.all(preds != LAY, axis=0) & lay10  # 시드 3개 모두 틀림
        sometimes = np.any(preds != LAY, axis=0) & lay10
        print(f"조건 {c}: 10번 눕기 {lay10.sum()}개 중 시드 3개 모두 틀림 {wrong[c].sum()}개, "
              f"하나라도 틀림 {sometimes.sum()}개, 틀린 예측 = {np.unique(preds[:, wrong[c]])}")
    same = np.array_equal(wrong[3], wrong[5])
    print(f"조건 ③과 ⑤에서 틀린 샘플이 같은가: {same}")
    w = wrong[5]

    print("\n눕기 구간의 중력 방향 (total_acc 구간 평균, g)")
    print(f"{'':<34}{'n':>6}{'x':>8}{'y':>8}{'z':>8}")
    for name, g in [("학습 16명 눕기 (모델이 본 것)", g_tr[fit16]), ("학습+검증 21명 눕기", g_tr[all21]),
                    ("테스트 다른 8명 눕기", g_te[lay_other]), ("10번 눕기 - 맞힘", g_te[lay10][~w[lay10]]),
                    ("10번 눕기 - 틀림 (③⑤ 공통)", g_te[w])]:
        print(f"{name:<34}{len(g):>6}" + "".join(f"{v:>8.2f}" for v in g.mean(0)))
    print(f"\n틀린 구간 y 범위: {g_te[w, 1].min():.2f} ~ {g_te[w, 1].max():.2f} g")
    for name, g in [("학습 16명", g_tr[fit16]), ("학습+검증 21명", g_tr[all21]), ("테스트 다른 8명", g_te[lay_other])]:
        print(f"{name} 눕기 중 y < -0.5g 구간: {np.sum(g[:, 1] < -0.5)}개 / {len(g)}개")

    # 10번 눕기 구간을 중력 방향으로 묶기 (가장 큰 축과 부호)
    ax = np.argmax(np.abs(g_te[lay10]), axis=1)
    sign = np.sign(g_te[lay10][np.arange(lay10.sum()), ax])
    print("\n10번 눕기 구간 묶음 (중력이 가장 크게 실린 축) -> 개수, 그중 틀림")
    for a in range(3):
        for sg in (1, -1):
            m = (ax == a) & (sign == sg)
            if m.any():
                print(f"  {'+' if sg > 0 else '-'}{'xyz'[a]}: {m.sum()}개, 틀림 {w[lay10][m].sum()}개")

    # 그림: 눕기 구간의 중력 y-z 평면
    fig, axp = plt.subplots(figsize=(6.4, 5.6))
    axp.scatter(g_tr[fit16, 1], g_tr[fit16, 2], s=10, color="#bbbbbb", label=f"train lay (16 subjects, n={fit16.sum()})",
                linewidths=0)
    axp.scatter(g_te[lay_other, 1], g_te[lay_other, 2], s=10, color="#2a78d6", alpha=0.5,
                label=f"test lay, other 8 subjects (n={lay_other.sum()})", linewidths=0)
    ok10 = lay10 & ~w
    axp.scatter(g_te[ok10, 1], g_te[ok10, 2], s=28, color="#1baf7a", marker="o", edgecolors="white", linewidths=0.6,
                label=f"subject 10 lay, correct (n={ok10.sum()})")
    axp.scatter(g_te[w, 1], g_te[w, 2], s=40, color="#eb6834", marker="X", edgecolors="white", linewidths=0.6,
                label=f"subject 10 lay, wrong in (3)(5) (n={w.sum()})")
    axp.axvline(0, color="#dddddd", lw=0.8, zorder=0)
    axp.axhline(0, color="#dddddd", lw=0.8, zorder=0)
    axp.set(xlabel="gravity on phone y [g] (window mean of total_acc_y)",
            ylabel="gravity on phone z [g] (window mean of total_acc_z)",
            title="Lay windows: gravity direction (y-z plane)\nwrong ones point to -y, never seen in training",
            xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), aspect="equal")
    axp.legend(loc="lower left", frameon=False, fontsize=8.5)
    fig.savefig(FIG / "subject10_lay_gravity.png")
    plt.close(fig)
    print("saved", FIG / "subject10_lay_gravity.png")


if __name__ == "__main__":
    main()
