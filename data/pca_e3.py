"""실험 3: 입력 공간 vs 은닉 공간 (PCA 2D). 추가 학습 없음, 저장된 가중치만 쓴다.

모델:
  조건 ⑤  shared/weights.npz              (모델 담당, total_acc + body_gyro, 768 -> 100 -> 6)
  조건 ①  data/results/weights_c1_s0.npz  (실험 2 c1 s0 실행 때 --save-weights로 저장, body_gyro, 384 -> 100 -> 6)
데이터: UCI 테스트 2,947개. 각 공간마다 그 공간의 테스트 데이터로 PCA를 fit한다 (data/pca.py).
출력: data/figures/pca_input_vs_hidden.png, 콘솔에 행동 중심 사이 거리 요약

실행 (레포 루트에서): python data/pca_e3.py
두 그림은 축(단위·스케일)이 달라서 군집 모양만 비교한다.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "model" / "plots"))
import plot_style  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402

from data import load_signals  # noqa: E402
from model import load_model  # noqa: E402
from pca import explained_ratio, fit, transform  # noqa: E402

FIG = ROOT / "data" / "figures"
SHORT = plot_style.ACTIVITY_SHORT
# 행동 6개 범주 색 (dataviz 기본 팔레트 1~6번, 고정 순서)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MODELS = [("(5) total_acc+gyro", ROOT / "shared" / "weights.npz"),
          ("(1) gyro", ROOT / "data" / "results" / "weights_c1_s0.npz")]


def static_overlap(Z, y):
    """정적 3종(앉기·서기·눕기) 2D 중심 사이 최소 거리 / 정적 샘플들의 평균 퍼짐. 작을수록 겹침."""
    cents = np.array([Z[y == k].mean(0) for k in (3, 4, 5)])
    spread = np.mean([np.linalg.norm(Z[y == k] - c, axis=1).mean() for k, c in zip((3, 4, 5), cents)])
    d = [np.linalg.norm(cents[i] - cents[j]) for i in range(3) for j in range(i + 1, 3)]
    return dict(sit_stand=d[0] / spread, sit_lay=d[1] / spread, stand_lay=d[2] / spread)


def scatter(ax, Z, y, title, ratio):
    for k in range(6):
        m = y == k
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.55, color=COLORS[k], label=SHORT[k], linewidths=0)
    ax.set(title=title, xlabel=f"PC1 ({100 * ratio[0]:.0f}% var)", ylabel=f"PC2 ({100 * ratio[1]:.0f}% var)")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    FIG.mkdir(exist_ok=True)
    panels = []
    for name, path in MODELS:
        if not path.exists():
            print(f"건너뜀: {path} 없음")
            continue
        net, cfg = load_model(path)
        X, y, _ = load_signals("test", list(cfg["channels"]))
        acc = np.mean(np.argmax(net.predict(X), 1) == y)
        H = net.hidden(X)
        dead = np.mean(H.max(0) == 0)
        for space, A in (("input X", X), ("hidden H", H)):
            mean, comps = fit(A)
            Z = transform(A, mean, comps)
            r = explained_ratio(A, mean, comps)
            ov = static_overlap(Z, y)
            panels.append((f"{name}: {space} ({A.shape[1]}-d)", Z, y, r))
            print(f"{name:<20} {space:<9} dim {A.shape[1]:>3}  PC1+2 {100 * r.sum():5.1f}% var  "
                  f"정적 중심거리/퍼짐: 앉기-서기 {ov['sit_stand']:.2f}, 앉기-눕기 {ov['sit_lay']:.2f}, "
                  f"서기-눕기 {ov['stand_lay']:.2f}")
        print(f"{name:<20} test acc {acc:.4f}, 죽은 은닉 노드(테스트에서 항상 0) {100 * dead:.0f}%")

    n = len(panels) // 2
    fig, axes = plt.subplots(n, 2, figsize=(10, 4.6 * n), squeeze=False)
    for ax, (title, Z, y, r) in zip(axes.ravel(), panels):
        scatter(ax, Z, y, title, r)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=False,
               markerscale=3)
    fig.suptitle("Experiment 3: PCA of UCI test data, input space vs hidden space (axes differ: compare shapes only)",
                 y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(FIG / "pca_input_vs_hidden.png")
    plt.close(fig)
    print("saved", FIG / "pca_input_vs_hidden.png")


if __name__ == "__main__":
    main()
