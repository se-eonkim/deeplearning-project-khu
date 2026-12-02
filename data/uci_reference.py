"""폰 비교용 UCI 기준값과 비교 함수 (12/2, docs/남은일_1201.md 데이터 1번).

대상: UCI 30명 전체(학습 21 + 테스트 9, 구간 10,299개), 정규화 전 원래 단위(g, rad/s),
      폰과 같은 6채널 CONDITIONS[5] = total_acc x·y·z, body_gyro x·y·z
값:   구간(128시점 = 2.56초)마다 채널별 평균(mean)과 표준편차(std, 흔들림 크기)를 구하고,
      행동 6개 × 채널 6개 × 값 2개마다
        - 전체 평균      : 그 행동 구간들의 평균
        - 사람별 범위    : 사람마다 평균을 낸 뒤 30명 중 최소 ~ 최대   (폰이 "UCI 사람 범위 안인가" 판정 기준)
        - 구간 5~95%     : 구간 하나하나의 분포에서 5%, 95% 백분위
      total_acc 평균은 중력 방향(폰이 어떤 방향으로 차여 있나), 표준편차는 움직임 세기.
      body_gyro 평균은 거의 0이고(정지·직진에서 회전이 상쇄), 표준편차가 회전 세기.

비교 함수: compare(windows, activity)
  windows: 폰 구간 (N, 128, 6), 50Hz, 원래 단위(g, rad/s), CONDITIONS[5] 순서 (phone/predict_phone.py의 windows)
  activity: 그 기록의 실제 행동 (0~5, "STANDING", "standing", "서기" 등)
  채널 × 값마다: 폰 값(구간 값들의 평균 = UCI 사람별 값과 같은 정의), UCI 사람별 범위 안/밖, UCI 같은 행동 구간 중 백분위,
                폰 구간 중 UCI 5~95% 안에 든 비율
  참고로 중력 방향(total_acc 평균 3축)이 UCI 어느 행동과 가장 가까운지도 돌려준다.

폰 담당은 UCI 원본 없이 data/results/uci_reference.npz만 있으면 된다.

사용 (레포 루트에서):
    import sys; sys.path.insert(0, "data")
    from uci_reference import compare, print_compare
    print_compare(compare(windows, "standing"))

실행: python data/uci_reference.py   (기준값 npz·md 저장 + 확인)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
from data import ACTIVITIES, CONDITIONS, T  # noqa: E402

CHANNELS = CONDITIONS[5]
STATS = ("mean", "std")
REF_PATH = ROOT / "data" / "results" / "uci_reference.npz"
MD_PATH = ROOT / "data" / "results" / "uci_reference.md"
KO = ["걷기", "계단↑", "계단↓", "앉기", "서기", "눕기"]
UNIT = {ch: ("g" if ch.startswith("total_acc") else "rad/s") for ch in CHANNELS}

# 행동 이름 -> 번호. 폰 파일 이름(sitting, standing ...)과 한글도 받는다.
_ALIASES = {
    0: ["walking", "walk", "걷기"],
    1: ["walking_upstairs", "upstairs", "up", "계단↑", "계단오르기", "계단 오르기"],
    2: ["walking_downstairs", "downstairs", "down", "계단↓", "계단내려가기", "계단 내려가기"],
    3: ["sitting", "sit", "앉기"],
    4: ["standing", "stand", "서기"],
    5: ["laying", "lying", "lay", "lie", "눕기"],
}


def activity_index(activity):
    """0~5, 'STANDING', 'standing', '서기' 등 -> 0~5."""
    if isinstance(activity, (int, np.integer)):
        if 0 <= int(activity) <= 5:
            return int(activity)
    else:
        key = str(activity).strip().lower()
        for k, names in _ALIASES.items():
            if key in names:
                return k
    raise ValueError(f"모르는 행동: {activity!r}. 0~5 또는 {ACTIVITIES} (소문자·한글도 가능)")


def window_stats(raw):
    """(N, 128, 6) 원래 단위 -> 구간별 평균 (N, 6), 표준편차 (N, 6). simple_features의 mean·std와 같은 정의."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim == 2:
        raw = raw[None]
    if raw.shape[1:] != (T, len(CHANNELS)):
        raise ValueError(f"(N, {T}, {len(CHANNELS)}) 이어야 함 (채널 순서 {CHANNELS}): shape={raw.shape}")
    return raw.mean(axis=1), raw.std(axis=1)


# ---------------------------------------------------------------------------
# 기준값 만들기 (UCI 원본 필요) / 불러오기 (npz만 필요)
# ---------------------------------------------------------------------------
def build_reference():
    """UCI 30명 전체의 구간별 평균·표준편차를 npz로 저장한다."""
    from data import load_signals
    parts = [load_signals(split, CHANNELS, flat=False, norm=False) for split in ("train", "test")]
    raw = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    subject = np.concatenate([p[2] for p in parts])
    m, s = window_stats(raw)
    REF_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(REF_PATH, win_mean=m, win_std=s, y=y, subject=subject,  # float64 (float32면 범위 끝 사람이 반올림으로 밖이 됨)
             channels=np.array(CHANNELS), activities=np.array(ACTIVITIES))
    global _ref
    _ref = None
    return load_reference()


_ref = None


def load_reference():
    """npz -> dict(win={"mean": (N, 6), "std": (N, 6)}, y, subject)."""
    global _ref
    if _ref is None:
        if not REF_PATH.exists():
            raise FileNotFoundError(f"{REF_PATH.name} 없음. UCI 원본이 있는 곳에서 `python data/uci_reference.py` 실행")
        d = np.load(REF_PATH)
        if list(d["channels"]) != CHANNELS:
            raise ValueError(f"{REF_PATH.name}의 채널 순서가 CONDITIONS[5]와 다름")
        _ref = dict(win={"mean": d["win_mean"].astype(np.float64), "std": d["win_std"].astype(np.float64)},
                    y=d["y"], subject=d["subject"])
    return _ref


def reference_table():
    """행동 × 채널 × 값마다 기준값 dict 목록."""
    ref = load_reference()
    rows = []
    for k in range(6):
        act = ref["y"] == k
        subjects = np.unique(ref["subject"][act])
        for stat in STATS:
            W = ref["win"][stat][act]                                   # (구간 수, 6)
            per_subj = np.stack([ref["win"][stat][act & (ref["subject"] == s)].mean(axis=0) for s in subjects])
            p5, p95 = np.percentile(W, [5, 95], axis=0)
            for c, ch in enumerate(CHANNELS):
                rows.append(dict(activity=k, channel=ch, stat=stat, mean=W[:, c].mean(),
                                 subj_min=per_subj[:, c].min(), subj_max=per_subj[:, c].max(),
                                 p5=p5[c], p95=p95[c], n_windows=len(W), n_subjects=len(subjects)))
    return rows


def reference_value(activity, channel, stat):
    """기준값 하나. 예: reference_value("standing", "total_acc_x", "mean")."""
    k = activity_index(activity)
    for r in reference_table():
        if r["activity"] == k and r["channel"] == channel and r["stat"] == stat:
            return r
    raise ValueError(f"채널 {channel!r} 또는 값 {stat!r}가 잘못됨. 채널 {CHANNELS}, 값 {STATS}")


# ---------------------------------------------------------------------------
# 비교 함수
# ---------------------------------------------------------------------------
def compare(windows, activity):
    """폰 구간과 UCI 같은 행동의 기준값을 채널 × 값마다 비교한다.

    반환: dict(activity, n_windows, rows=[...], gravity_closest=[(행동 번호, 거리 g), ...])
      rows 하나: channel, stat, phone(폰 구간 값들의 평균. 사람별 범위도 사람마다 구간 평균이라 같은 기준), uci_mean, subj_min, subj_max,
                 in_subj_range(bool), percentile(UCI 같은 행동 구간 중 폰 값 이하 비율, 0~100),
                 frac_in_p5_95(폰 구간 중 UCI 5~95% 안 비율, 0~1)
    """
    k = activity_index(activity)
    pm, ps = window_stats(windows)
    g = np.median(np.linalg.norm(pm[:, :3], axis=1))
    if not 0.5 < g < 1.5:
        raise ValueError(f"total_acc 평균 크기가 {g:.2f}로 1g와 멀다. 단위가 g인지(m/s²면 9.80665로 나누기), "
                         f"채널 순서가 {CHANNELS}인지 확인")
    phone = {"mean": pm, "std": ps}
    ref = load_reference()
    act = ref["y"] == k
    table = {(r["channel"], r["stat"]): r for r in reference_table() if r["activity"] == k}

    rows = []
    for stat in STATS:
        W = ref["win"][stat][act]
        for c, ch in enumerate(CHANNELS):
            r = table[ch, stat]
            v = float(np.mean(phone[stat][:, c]))  # 사람별 범위와 같은 정의 (중앙값으로 하면 UCI 사람도 범위 밖이 나옴)
            inside = (phone[stat][:, c] >= r["p5"]) & (phone[stat][:, c] <= r["p95"])
            rows.append(dict(channel=ch, stat=stat, phone=v, uci_mean=r["mean"], subj_min=r["subj_min"],
                             subj_max=r["subj_max"], in_subj_range=bool(r["subj_min"] <= v <= r["subj_max"]),
                             percentile=float(100 * np.mean(W[:, c] <= v)), frac_in_p5_95=float(inside.mean())))

    # 참고: 중력 방향(total_acc 평균 x·y·z)이 UCI 어느 행동의 평균과 가장 가까운가
    g_phone = pm[:, :3].mean(axis=0)
    dist = [(j, float(np.linalg.norm(g_phone - ref["win"]["mean"][ref["y"] == j][:, :3].mean(axis=0))))
            for j in range(6)]
    return dict(activity=k, n_windows=len(pm), rows=rows, gravity_closest=sorted(dist, key=lambda p: p[1]))


def format_compare(result):
    """compare 결과 -> 마크다운 표 문자열 (폰 REPORT에 붙이기 좋게)."""
    k = result["activity"]
    L = [f"폰 기록: {ACTIVITIES[k]} ({KO[k]}), 구간 {result['n_windows']}개 · UCI 같은 행동과 비교", "",
         "| 채널 | 값 | 폰 (구간 평균) | UCI 전체 평균 | UCI 사람별 범위 | 사람 범위 | UCI 백분위 | 폰 구간 중 UCI 5~95% 안 |",
         "|---|---|---|---|---|---|---|---|"]
    for r in result["rows"]:
        u = UNIT[r["channel"]]
        L.append(f"| {r['channel']} | {r['stat']} [{u}] | {r['phone']:+.3f} | {r['uci_mean']:+.3f} | "
                 f"{r['subj_min']:+.3f} ~ {r['subj_max']:+.3f} | {'안' if r['in_subj_range'] else '**밖**'} | "
                 f"{r['percentile']:.0f}% | {100 * r['frac_in_p5_95']:.0f}% |")
    close = ", ".join(f"{KO[j]} {d:.2f}g" for j, d in result["gravity_closest"][:3])
    L += ["", f"중력 방향(total_acc 평균 x·y·z)이 가까운 UCI 행동: {close}"]
    return "\n".join(L)


def print_compare(result):
    print(format_compare(result))


# ---------------------------------------------------------------------------
# 실행: 기준값 저장, md 표, 확인
# ---------------------------------------------------------------------------
def write_markdown():
    rows = reference_table()
    L = ["# 폰 비교용 UCI 기준값", "",
         "> `python data/uci_reference.py`로 생성. UCI 30명 전체(구간 10,299개), 정규화 전 원래 단위, "
         "폰과 같은 6채널(`total_acc` x·y·z [g], `body_gyro` x·y·z [rad/s]).",
         "> 구간(2.56초)마다 평균(mean)·표준편차(std)를 구한 뒤 행동별로 정리. "
         "**사람별 범위** = 사람마다 평균 낸 값의 30명 중 최소~최대, **구간 5~95%** = 구간 하나하나의 분포.",
         "> 비교 함수: `compare(windows, activity)` (사용법은 파일 맨 위 설명). 폰은 `data/results/uci_reference.npz`만 있으면 된다.", ""]
    for stat, title, note in (("mean", "1. 구간 평균 (total_acc = 중력 방향, body_gyro ≈ 0)", ""),
                              ("std", "2. 구간 표준편차 (흔들림 크기)", "")):
        L += [f"## {title}", "", "| 행동 | 채널 | 전체 평균 | 사람별 범위 (최소 ~ 최대) | 구간 5~95% |", "|---|---|---|---|---|"]
        for r in rows:
            if r["stat"] != stat:
                continue
            L.append(f"| {KO[r['activity']]} | {r['channel']} [{UNIT[r['channel']]}] | {r['mean']:+.3f} | "
                     f"{r['subj_min']:+.3f} ~ {r['subj_max']:+.3f} | {r['p5']:+.3f} ~ {r['p95']:+.3f} |")
        L.append("")
    n = {k: (rows[k * 12]["n_windows"], rows[k * 12]["n_subjects"]) for k in range(6)}
    L += ["## 3. 구간 수", "", "| 행동 | 구간 수 | 사람 수 |", "|---|---|---|"]
    L += [f"| {KO[k]} | {n[k][0]} | {n[k][1]} |" for k in range(6)]
    MD_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")


def verify():
    ref = load_reference()
    assert ref["win"]["mean"].shape == (10299, 6) and len(np.unique(ref["subject"])) == 30

    # 1) simple_features의 mean·std와 같은 정의인지
    from data import load_signals
    from simple_features import simple_features, simple_feature_names
    raw, _, _ = load_signals("train", CHANNELS, flat=False, norm=False)
    sf, names = simple_features(raw[:300]), simple_feature_names()
    for c, ch in enumerate(CHANNELS):
        assert np.allclose(sf[:, names.index(f"{ch}_mean")], ref["win"]["mean"][:300, c], atol=1e-5)
        assert np.allclose(sf[:, names.index(f"{ch}_std")], ref["win"]["std"][:300, c], atol=1e-5)
    print("simple_features의 mean·std와 같음")

    # 2) 서기 중력: standing_gravity.py(학습 21명) 결과 x +1.00, y −0.16, z −0.03 g와 같은지
    st = ref["y"] == 4
    train21 = st & np.isin(ref["subject"], np.unique(load_signals("train", CHANNELS)[2]))
    g21 = ref["win"]["mean"][train21][:, :3].mean(axis=0)
    g30 = ref["win"]["mean"][st][:, :3].mean(axis=0)
    print(f"서기 중력 평균 학습 21명: x {g21[0]:+.2f}, y {g21[1]:+.2f}, z {g21[2]:+.2f} g  "
          f"(standing_gravity.py: +1.00, −0.16, −0.03)")
    print(f"서기 중력 평균 30명 전체: x {g30[0]:+.2f}, y {g30[1]:+.2f}, z {g30[2]:+.2f} g")
    assert np.allclose(np.round(g21, 2), [1.00, -0.16, -0.03])

    # 3) 비교 함수: UCI 한 사람(테스트 대상자 2번)의 서기를 폰처럼 넣으면 '안'이 나와야 한다
    raw_te, y_te, s_te = load_signals("test", CHANNELS, flat=False, norm=False)
    res = compare(raw_te[(y_te == 4) & (s_te == 2)], "standing")
    n_in = sum(r["in_subj_range"] for r in res["rows"])
    print(f"UCI 대상자 2번 서기를 넣으면: 12개 중 {n_in}개 사람 범위 안 (모두 안이어야 함), "
          f"가장 가까운 중력 = {KO[res['gravity_closest'][0][0]]}")
    assert n_in == 12 and res["gravity_closest"][0][0] in (3, 4)

    # 4) 단위가 틀리면(m/s²) 막는지
    try:
        compare(raw_te[:5] * 9.80665, 4)
        raise AssertionError("m/s² 입력을 못 막음")
    except ValueError:
        print("m/s² 입력은 에러로 막음")


if __name__ == "__main__":
    build_reference()
    write_markdown()
    print(f"saved {REF_PATH}, {MD_PATH}")
    verify()
