"""직접 만든 간단한 특징 (12/2, 가공 특징 실험 4번용). 원신호 6채널 -> 채널마다 요약값 7개 = 42개.

목적: 원신호 ⑤(테스트 87%)와 UCI 가공 특징 561개(92%)의 차이가 어디서 오는지 가른다.
  - 같은 6채널(CONDITIONS[5]: total_acc x·y·z, body_gyro x·y·z)만 쓴다 -> 센서 수 차이를 없앤다
  - 요약값은 구간 안에서 동작이 언제 시작했는지와 상관없다 (시간 위치를 지움)
  - UCI의 특징 계산(필터, jerk, 0.3Hz 중력 분리 등)을 따라 하지 않는다 -> 폰 원신호에도 똑같이 계산된다

특징 (채널마다, 원래 단위 g / rad/s 기준으로 계산)
  시간 영역 5개: mean(평균, 중력·기울기), std(흔들림 크기), min, max, iqr(75%−25% 백분위, 튀는 값에 덜 민감)
  주파수 영역 2개 (구간 평균을 뺀 뒤 rfft, 0Hz 제외, 해상도 50/128 = 0.39Hz):
    dom_freq: 파워가 가장 큰 주파수 [Hz] (걷기면 걸음 주기 근처)
    spec_entropy: 파워가 여러 주파수에 퍼진 정도 0~1 (규칙적 주기면 작고, 잡음처럼 퍼지면 큼)
  시간 영역 값은 구간 안에서 순서를 바꿔도 같고, 주파수 값은 구간을 원형으로 밀어도 같다 (verify에서 확인).

정규화: 특징별 (x − mean) / std. 통계는 UCI 학습 16명(VAL_SUBJECTS 제외)으로만 구해
        data/results/simple_feature_stats.npz에 저장한다 -> 폰은 UCI 원본 없이 이 파일만 있으면 된다.

사용 (레포 루트에서)
    import sys; sys.path.insert(0, "data")
    from simple_features import load_simple_features_train_val, load_simple_features
    (X_tr, y_tr, _), (X_val, y_val, _) = load_simple_features_train_val()   # (5657, 42), (1695, 42)
    X_te, y_te, s_te = load_simple_features("test")                         # (2947, 42)

  폰 (windows: (N, 128, 6), 50Hz, 원래 단위, CONDITIONS[5] 순서. phone/predict_phone.py의 windows와 같음):
    from simple_features import simple_features, normalize_simple
    X_phone = normalize_simple(simple_features(windows))

실행: python data/simple_features.py   (통계 파일 저장 + 확인)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from data import CONDITIONS, T, VAL_SUBJECTS, load_signals  # noqa: E402

CHANNELS = CONDITIONS[5]  # total_acc_x, y, z, body_gyro_x, y, z
FS = 50.0                 # UCI·폰 모두 50Hz
STATS = ["mean", "std", "min", "max", "iqr", "dom_freq", "spec_entropy"]
STATS_PATH = ROOT / "data" / "results" / "simple_feature_stats.npz"
FREQS = np.fft.rfftfreq(T, d=1 / FS)[1:]  # 0Hz 제외, 64개 (0.39 ~ 25Hz)


def simple_feature_names():
    """42개 이름, 채널 우선 순서: total_acc_x_mean, total_acc_x_std, ..., body_gyro_z_spec_entropy."""
    return [f"{ch}_{st}" for ch in CHANNELS for st in STATS]


def simple_features(raw):
    """(N, 128, 6) 원신호(원래 단위) -> (N, 42) 특징. 한 구간 (128, 6)도 받는다 -> (42,)."""
    raw = np.asarray(raw, dtype=np.float64)
    single = raw.ndim == 2
    if single:
        raw = raw[None]
    if raw.shape[1:] != (T, len(CHANNELS)):
        raise ValueError(f"(N, {T}, {len(CHANNELS)}) 이어야 함 (채널 순서 {CHANNELS}): shape={raw.shape}")

    q25, q75 = np.percentile(raw, [25, 75], axis=1)
    centered = raw - raw.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered, axis=1))[:, 1:, :] ** 2          # (N, 64, 6)
    dom = FREQS[np.argmax(power, axis=1)]                                 # (N, 6)
    p = power / (power.sum(axis=1, keepdims=True) + 1e-12)
    entropy = -(p * np.log(p + 1e-12)).sum(axis=1) / np.log(len(FREQS))   # 0~1

    feats = np.stack([raw.mean(axis=1), raw.std(axis=1), raw.min(axis=1), raw.max(axis=1),
                      q75 - q25, dom, entropy], axis=-1)                   # (N, 6채널, 7)
    out = feats.reshape(len(raw), -1).astype(np.float32)                  # 채널 우선: x[c*7 + s]
    return out[0] if single else out


def _uci_simple(split):
    raw, y, subject = load_signals(split, CHANNELS, flat=False, norm=False)
    return simple_features(raw), y, subject


def make_simple_stats():
    """UCI 학습 16명으로 특징별 평균·표준편차를 구해 저장한다."""
    X, _, subject = _uci_simple("train")
    tr = X[~np.isin(subject, VAL_SUBJECTS)].astype(np.float64)
    mean, std = tr.mean(axis=0), tr.std(axis=0)
    std[std == 0] = 1.0
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(STATS_PATH, mean=mean, std=std, names=np.array(simple_feature_names()),
             channels=np.array(CHANNELS), val_subjects=np.array(VAL_SUBJECTS), n_samples=len(tr))
    return mean, std


_stats = None


def normalize_simple(X):
    """simple_features 결과를 UCI 학습 16명 통계로 정규화. UCI든 폰이든 이 함수만 쓴다."""
    global _stats
    if _stats is None:
        if not STATS_PATH.exists():
            raise FileNotFoundError(f"{STATS_PATH.name} 없음. 먼저 `python data/simple_features.py` 실행")
        d = np.load(STATS_PATH)
        if list(d["names"]) != simple_feature_names():
            raise ValueError(f"{STATS_PATH.name}의 특징 순서가 다름. 다시 만들 것")
        _stats = (d["mean"], d["std"])
    mean, std = _stats
    return ((np.asarray(X) - mean) / std).astype(np.float32)


def load_simple_features(split, norm=True):
    """UCI 원신호 6채널 -> 간단한 특징 42개. 반환: X, y (0~5), subject (1~30)."""
    X, y, subject = _uci_simple(split)
    return (normalize_simple(X) if norm else X), y, subject


def load_simple_features_train_val(norm=True):
    """load_train_val과 같은 사람 단위 분할 (VAL_SUBJECTS 고정)."""
    X, y, subject = load_simple_features("train", norm)
    val = np.isin(subject, VAL_SUBJECTS)
    return (X[~val], y[~val], subject[~val]), (X[val], y[val], subject[val])


def verify():
    """특징이 생각한 대로 계산되는지 확인."""
    raw, y, subject = load_signals("train", CHANNELS, flat=False, norm=False)
    X = simple_features(raw)
    names = simple_feature_names()
    assert X.shape == (len(raw), 42) and np.all(np.isfinite(X))

    # 1) 시간 위치와 무관: 구간을 원형으로 밀어도 42개 전부 같다
    rolled = simple_features(np.roll(raw[:200], 37, axis=1))
    print(f"원형 이동 후 최대 차이: {np.abs(rolled - X[:200]).max():.2e}")
    assert np.allclose(rolled, X[:200], atol=1e-4)

    # 2) 하나 직접 계산과 비교
    s = raw[0, :, 0]
    assert np.isclose(X[0, names.index("total_acc_x_mean")], s.mean(), atol=1e-5)
    assert np.isclose(X[0, names.index("total_acc_x_iqr")], np.subtract(*np.percentile(s, [75, 25])), atol=1e-5)

    # 3) 값이 상식과 맞는지: 행동별 평균 (학습 21명)
    ko = ["걷기", "계단↑", "계단↓", "앉기", "서기", "눕기"]
    rows = [("total_acc_x_mean", "중력 x [g], 서기 ≈ +1, 눕기는 작아야"),
            ("total_acc_x_std", "흔들림 [g], 움직임 3종 > 정지 3종"),
            ("total_acc_x_dom_freq", "주된 주파수 [Hz], 걷기류 ≈ 1~2Hz (걸음)"),
            ("body_gyro_x_spec_entropy", "주파수 퍼짐 0~1 (12/2 확인: 정지·움직임 차이 작음, 0.49~0.60)")]
    print(f"{'특징':<26}" + "".join(f"{k:>8}" for k in ko))
    for nm, note in rows:
        j = names.index(nm)
        print(f"{nm:<26}" + "".join(f"{X[y == k, j].mean():>8.3f}" for k in range(6)) + f"   # {note}")

    # 4) 정규화: 학습 16명 열 평균 0, 표준편차 1
    (X_tr, _, _), (X_val, _, _) = load_simple_features_train_val()
    X_te, _, _ = load_simple_features("test")
    print(f"정규화 후 학습 16명: 열 평균 |max| {np.abs(X_tr.mean(0)).max():.1e}, 표준편차 {X_tr.std(0).min():.3f}~{X_tr.std(0).max():.3f}")
    print(f"학습 {X_tr.shape} / 검증 {X_val.shape} / 테스트 {X_te.shape}")


if __name__ == "__main__":
    make_simple_stats()
    print(f"saved {STATS_PATH}")
    verify()
