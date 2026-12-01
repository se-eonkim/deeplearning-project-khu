"""데이터 확인: 행동마다 원신호 샘플 하나 (정규화 전, 원래 단위).

가이드 1단계 "걷기는 출렁이고 눕기는 평평한지 눈으로 확인".
같은 사람(학습 대상자 1번)의 행동별 첫 구간을 그린다. 행 = 행동, 열 = 센서 (total_acc / body_acc / body_gyro).
축 범위는 열마다 행동 6개가 같게 맞춰서 크기를 바로 비교할 수 있게 한다.

출력: data/figures/sample_signals.png, 콘솔에 행동별 채널 표준편차 요약
실행 (레포 루트에서): python data/plot_samples.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "model" / "plots"))
import plot_style  # noqa: E402,F401  (모델 담당 그림 스타일, 읽기만 함)
import matplotlib.pyplot as plt  # noqa: E402

from data import ACTIVITIES, CHANNELS, SENSORS, T, load_signals  # noqa: E402

FIG = ROOT / "data" / "figures"
SUBJECT = 1
AXIS_COLORS = {"x": "#2a78d6", "y": "#eb6834", "z": "#1baf7a"}  # 범주 색 1~3번 (고정 순서)
UNITS = {"total_acc": "g", "body_acc": "g", "body_gyro": "rad/s"}


def main():
    FIG.mkdir(exist_ok=True)
    raw, y, subj = load_signals("train", CHANNELS, flat=False, norm=False)  # (7352, 128, 9)
    t = np.arange(T) / 50.0  # 초

    picks = []
    for k in range(6):
        idx = np.flatnonzero((y == k) & (subj == SUBJECT))
        assert len(idx), f"대상자 {SUBJECT}에 {ACTIVITIES[k]} 샘플 없음"
        picks.append(idx[0])

    sensors = list(SENSORS)
    lims = {}
    for s in sensors:
        cols = [CHANNELS.index(c) for c in SENSORS[s]]
        v = raw[picks][:, :, cols]
        pad = 0.05 * (v.max() - v.min())
        lims[s] = (v.min() - pad, v.max() + pad)

    fig, axes = plt.subplots(6, 3, figsize=(12, 13), sharex=True)
    for r, (k, i) in enumerate(zip(range(6), picks)):
        for c, s in enumerate(sensors):
            ax = axes[r, c]
            for ch in SENSORS[s]:
                ax.plot(t, raw[i, :, CHANNELS.index(ch)], lw=1.2, color=AXIS_COLORS[ch[-1]], label=ch[-1])
            ax.set_ylim(lims[s])
            ax.yaxis.grid(True, color="#e5e5e5", lw=0.6)
            if r == 0:
                ax.set_title(f"{s} [{UNITS[s]}]")
            if c == 0:
                ax.set_ylabel(ACTIVITIES[k].replace("_", "\n", 1), fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    axes[0, 0].legend(ncol=3, loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(f"One raw window per activity (train subject {SUBJECT}, before normalization, 2.56 s = 128 samples)",
                 y=0.995)
    fig.tight_layout()
    fig.savefig(FIG / "sample_signals.png")
    plt.close(fig)

    # 숫자로도 확인: 행동별 채널 표준편차 (학습 데이터 전체, 구간 안의 흔들림 크기)
    print(f"행동별 구간 안 표준편차 평균 (학습 7,352개, 원래 단위)")
    print(f"{'':<20}" + "".join(f"{s:>12}" for s in sensors) + f"{'total_acc 평균 (x,y,z)':>28}")
    for k in range(6):
        m = y == k
        stds = [raw[m][:, :, [CHANNELS.index(ch) for ch in SENSORS[s]]].std(axis=1).mean() for s in sensors]
        g = raw[m][:, :, :3].mean(axis=(0, 1))
        print(f"{ACTIVITIES[k]:<20}" + "".join(f"{v:>12.3f}" for v in stds) + f"{np.array2string(g, precision=2):>28}")
    print("saved", FIG / "sample_signals.png")


if __name__ == "__main__":
    main()
