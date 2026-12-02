"""가공 특징 561개의 중요도와 선택 (12/2). 모델 없이 데이터만으로 계산한다 (NumPy).

1) 중요도: ANOVA F 점수 (특징마다 하나)
     F = [행동 간 분산] / [행동 안 분산]
       = (Σ_k n_k (μ_k − μ)² / (K−1)) / (Σ_k Σ_i∈k (x_i − μ_k)² / (N−K))
   행동 6개의 평균이 서로 멀고, 같은 행동 안에서는 덜 흔들릴수록 크다.
   학습 16명(VAL_SUBJECTS 제외)으로만 계산한다. 검증·테스트를 보면 선택이 점수를 부풀린다.
2) 중복 제거: F 점수 순으로 하나씩 고르되, 이미 고른 특징과 |상관| ≥ 0.95이면 건너뛴다.
   (예: 같은 축의 mean과 그 축의 energy처럼 거의 같은 정보를 두 번 넣지 않기 위해)

한계: 특징 하나씩 따로 본다. 혼자는 약하지만 다른 특징과 합치면 강한 특징은 놓친다.
      모델이 실제로 무엇을 쓰는지는 학습된 가중치로 따로 확인해야 한다 (예: 순열 중요도, 모델 담당).

사용 (모델 담당):
    import sys; sys.path.insert(0, "data")
    from feature_importance import select_features
    from data import load_features_train_val, load_features
    idx = select_features(50)                                  # 중복 제거한 상위 50개 번호 (0부터)
    (X_tr, y_tr, _), (X_val, y_val, _) = load_features_train_val(idx=idx)

실행 (레포 루트에서, 수 초):
    python data/feature_importance.py
만드는 것:
    data/results/feature_ranking.csv       561개 전부: 순위, 번호, 이름, 센서 그룹, F 점수, 중복 제거 후 선택 순서
    data/results/feature_importance.md     상위 30개, 센서 그룹별 요약, k별 선택 결과
    data/figures/feature_importance.png    상위 30개 F 점수 + 센서 그룹별 분포
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "model" / "plots"))
from data import VAL_SUBJECTS, feature_group, feature_names, load_features  # noqa: E402

RES = ROOT / "data" / "results"
FIG = ROOT / "data" / "figures"
CORR_MAX = 0.95
KO = ["걷기", "계단↑", "계단↓", "앉기", "서기", "눕기"]

# 센서 그룹은 data.feature_group 하나로만 정한다 (실험 2 조건용 feature_condition_idx와 같은 기준). 표에 쓸 이름만 여기서 붙인다.
GROUP_LABEL = {"body_acc": "body_acc (움직임)", "body_gyro": "body_gyro (회전)",
               "gravity": "gravity (중력)", "angle": "angle (중력과의 각도)"}


def group_of(name):
    """'123 tBodyGyro-mean()-X' -> 'body_gyro (회전)' (표·그림용 이름)."""
    return GROUP_LABEL[feature_group(name)]


def _train16():
    """학습 16명 (정규화된 561 특징). 검증 5명은 쓰지 않는다."""
    X, y, subject = load_features("train")
    tr = ~np.isin(subject, VAL_SUBJECTS)
    return X[tr].astype(np.float64), y[tr]


def f_scores(X, y):
    """특징별 ANOVA F 점수 (561,)."""
    K, N = 6, len(y)
    mu = X.mean(axis=0)
    between = np.zeros(X.shape[1])
    within = np.zeros(X.shape[1])
    for k in range(K):
        Xk = X[y == k]
        mk = Xk.mean(axis=0)
        between += len(Xk) * (mk - mu) ** 2
        within += ((Xk - mk) ** 2).sum(axis=0)
    return (between / (K - 1)) / (within / (N - K))


def ranking():
    """F 점수 내림차순 특징 번호 (561,)와 점수."""
    X, y = _train16()
    F = f_scores(X, y)
    return np.argsort(-F, kind="stable"), F


def select_features(k=None, corr_max=CORR_MAX):
    """중복 제거한 중요도 순 특징 번호 (0부터). k=None이면 중복 제거 후 남는 전부.

    F 점수 순으로 보면서, 이미 고른 특징과 |상관| >= corr_max이면 건너뛴다.
    """
    X, _ = _train16()
    order, _ = ranking()
    C = np.abs(np.corrcoef(X, rowvar=False))
    chosen = []
    for j in order:
        if all(C[j, i] < corr_max for i in chosen):
            chosen.append(int(j))
            if k is not None and len(chosen) == k:
                break
    return np.array(chosen, dtype=np.int64)


def main():
    import plot_style  # noqa: F401  (모델 담당 그림 스타일)
    import matplotlib.pyplot as plt

    names = feature_names()
    order, F = ranking()
    sel = select_features()
    sel_pos = {int(j): p + 1 for p, j in enumerate(sel)}
    groups = [group_of(n) for n in names]

    # 1) 전체 순위 csv
    with open(RES / "feature_ranking.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "index0", "name", "group", "f_score", "selected_order"])
        for r, j in enumerate(order, 1):
            w.writerow([r, int(j), names[j], groups[j], f"{F[j]:.2f}", sel_pos.get(int(j), "")])

    # 2) 상위 특징이 어느 행동을 가르는지: 행동별 평균 (정규화 단위)
    X, y = _train16()
    means = np.stack([X[y == k].mean(axis=0) for k in range(6)])  # (6, 561)

    L = ["# 가공 특징 561개 중요도 (ANOVA F 점수)", "",
         "> `python data/feature_importance.py`로 생성. 학습 16명(검증 5명 제외)만 사용. 모델 없이 데이터만으로 계산.",
         f"> F = 행동 간 분산 / 행동 안 분산. 중복 제거: 이미 고른 특징과 |상관| ≥ {CORR_MAX}이면 건너뜀.", "",
         f"중복 제거 후 남는 특징: **{len(sel)}개** / 561", "",
         "## 1. 상위 30개 (F 점수 순)", "",
         "| 순위 | 번호 | 이름 | 그룹 | F | 중복 제거 후 순서 | 가장 높은 행동 | 가장 낮은 행동 |",
         "|---|---|---|---|---|---|---|---|"]
    for r, j in enumerate(order[:30], 1):
        nm = names[j].split(" ", 1)[1]
        L.append(f"| {r} | {j + 1} | `{nm}` | {groups[j]} | {F[j]:.0f} | {sel_pos.get(int(j), '빠짐 (중복)')} | "
                 f"{KO[int(np.argmax(means[:, j]))]} | {KO[int(np.argmin(means[:, j]))]} |")
    L += ["", "번호는 `features.txt`의 번호(1부터). 코드에서 쓰는 `idx`는 번호 − 1.", ""]

    # 3) 센서 그룹별 요약
    gnames = sorted(set(groups), key=lambda g: -np.median(F[[i for i, x in enumerate(groups) if x == g]]))
    L += ["## 2. 센서 그룹별", "",
          "| 그룹 | 특징 수 | F 중앙값 | 상위 50개 중 | 중복 제거 상위 50개 중 |", "|---|---|---|---|---|"]
    top50, sel50 = set(order[:50].tolist()), set(sel[:50].tolist())
    for g in gnames:
        ids = [i for i, x in enumerate(groups) if x == g]
        L.append(f"| {g} | {len(ids)} | {np.median(F[ids]):.0f} | {len(top50 & set(ids))} | {len(sel50 & set(ids))} |")

    # 4) k별 선택 결과
    L += ["", "## 3. k별 선택 (중복 제거 후 상위 k개)", "", "| k | 그룹 구성 |", "|---|---|"]
    for k in (10, 20, 50, 100, len(sel)):
        cnt = {}
        for j in sel[:k]:
            cnt[groups[j]] = cnt.get(groups[j], 0) + 1
        L.append(f"| {k} | " + ", ".join(f"{g} {n}" for g, n in sorted(cnt.items(), key=lambda p: -p[1])) + " |")
    L += ["", "## 한계", "",
          "- 특징 하나씩 본 점수다. 다른 특징과 합쳐야 쓸모 있는 특징은 낮게 나올 수 있다.",
          "- F가 크다 = 6개 행동 평균이 전체적으로 벌어져 있다. 앉기↔서기처럼 **한 쌍**만 가르는 특징은 F가 작아도 중요할 수 있다.",
          "- 몇 개(k)를 쓸지는 검증 정확도로 정한다 (테스트로 정하지 않는다)."]
    (RES / "feature_importance.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # 그림: 상위 30 막대 + 그룹별 F 분포
    palette = {g: c for g, c in zip(gnames, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"])}
    en = {g: g.split(" ")[0] for g in gnames}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.5), constrained_layout=True,
                                 gridspec_kw=dict(width_ratios=[1.6, 1]))
    top = order[:30][::-1]
    a1.barh(range(30), F[top], color=[palette[groups[j]] for j in top])
    a1.set_yticks(range(30), [names[j].split(" ", 1)[1] for j in top], fontsize=8)
    a1.set(xlabel="ANOVA F (train 16 subjects)", title="top 30 features")
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=palette[g], label=en[g]) for g in gnames], loc="lower right")
    data_g = [F[[i for i, x in enumerate(groups) if x == g]] for g in gnames]
    a2.boxplot(data_g, vert=False, tick_labels=[f"{en[g]} ({len(d)})" for g, d in zip(gnames, data_g)])
    a2.set_xscale("log")
    a2.set(xlabel="ANOVA F (log)", title="F by sensor group")
    fig.savefig(FIG / "feature_importance.png", dpi=150)
    plt.close(fig)

    print("\n".join(L[:20]))
    print(f"saved {RES / 'feature_ranking.csv'}, {RES / 'feature_importance.md'}, {FIG / 'feature_importance.png'}")


if __name__ == "__main__":
    main()
