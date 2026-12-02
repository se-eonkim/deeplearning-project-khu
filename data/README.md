# 🟦 데이터·실험 담당: 데이터 파이프라인 + 핵심 실험 + 결과 정리

**역할:** 모든 실험이 같은 데이터 위에서 돌게 만들고, 핵심 질문인 "어떤 센서가 어떤 행동을 가르는가"(실험 2)에 답한다. 마지막에 팀 결과를 정리한다.

**원칙:** 이 파트의 실수는 에러 없이 점수만 이상하게 만든다. 코드가 돌아가는 것과 맞는 것은 다르다.

> 시작 전에 [레포 README](../README.md)의 협업 규칙과 [`shared/README.md`](../shared/README.md)의 약속(채널 순서, 정답 형식)을 먼저 읽는다.

---

## 1단계. 데이터 파이프라인

**자료:** [UCI HAR 페이지](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [zip 다운로드](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) · [README 원문](https://huggingface.co/datasets/udayl/UCI_HAR/blob/main/README.txt) (처음에 끝까지 읽기) · [로딩 참고: Chevalier `load_X`](https://github.com/guillaume-chevalier/LSTM-Human-Activity-Recognition)

| 파일 | 내용 |
|---|---|
| `Inertial Signals/{total_acc, body_acc, body_gyro}_{x,y,z}_train.txt` | 원신호 9개, 각 `(7352, 128)` |
| `y_train.txt` / `subject_train.txt` / `activity_labels.txt` | 행동 1~6 / 사람 번호 / 번호↔이름 |
| `X_train.txt` / `features.txt` | 가공 특징 561개 (12/2부터 비교 조건으로 사용, 아래 "가공 특징 561개 넘기기") |

| 할 일 | 신경 쓸 것 |
|---|---|
| **로더** `load_signals(split, channels)` → `(N,128,C)` ([`np.loadtxt`](https://numpy.org/doc/stable/reference/generated/numpy.loadtxt.html), [`np.stack`](https://numpy.org/doc/stable/reference/generated/numpy.stack.html)), 정답은 `y-1` | 채널은 이름으로 고르고 **[`shared/README.md`](../shared/README.md)의 순서**를 따른다. 펼치기(`reshape(N,-1)`)는 **이 함수 하나로만** (폰 담당도 같은 함수 사용) |
| **확인** shape, NaN, 행동별 샘플 수, 샘플 하나 그래프 | 걷기는 출렁이고 눕기는 평평한지 눈으로 확인 |
| **검증 분할** 학습 21명 중 5명을 통째로 | **무작위 샘플 분할 금지** (구간이 50% 겹쳐서 점수가 부풂). 뺀 사람 번호를 `shared/README.md`에 기록하고 고정. 6행동이 다 있는지 확인 |
| **정규화** 학습 데이터로 **채널별** 평균·표준편차 → 전부 변환 → `shared/norm_stats.npz` (mean, std, channels) | **학습 데이터로만** 통계를 구한다. **샘플별 정규화 금지** (중력·기울기 정보가 지워져 눕기·서기를 못 가름). 채널 일부만 쓸 때는 전체 통계에서 잘라 쓰기 |

- 테스트 데이터는 **마지막 평가에만** 쓴다. 설정 고르기는 검증 데이터로 한다.
- UCI 원본은 레포에 올리지 않는다 (`.gitignore` 처리됨).

## 2단계. 넘기기 (가장 먼저)
- 로더, 펼치기 함수, 검증 분할, `norm_stats.npz`를 **`shared/`와 `data/`에 올린다** → 모델 담당이 UCI 학습을 시작할 수 있다.

> ⚠️ **나를 기다리는 사람:** 모델 담당은 이게 와야 UCI 학습을 시작한다. 폰 담당은 다음 단계(정규화·펼치기)에서 필요하다. 채널 순서를 바꾸면 둘 다 다시 작업해야 한다.

### 가공 특징 561개 넘기기 (12/2 추가)

팀 결정: 원신호 모델에 더해, UCI 가공 특징 561개를 넣은 모델도 비교용으로 돌린다. 데이터 담당은 전처리까지, 학습은 모델 담당.

```python
import sys; sys.path.insert(0, "data")   # 레포 루트에서
from data import load_features, load_features_train_val, feature_names
(X_tr, y_tr, s_tr), (X_val, y_val, s_val) = load_features_train_val()  # (5657, 561), (1695, 561)
X_te, y_te, s_te = load_features("test")                                # (2947, 561)
```

| 항목 | 원신호 (`load_signals`) | 가공 특징 (`load_features`) |
|---|---|---|
| 입력 크기 | 128 × 채널 수 (⑤ 768) | 561 (펼치기 없음) |
| 정답·대상자 | `y-1` (0~5), 1~30 | 같음. 샘플 순서도 원신호와 같다 (로더가 assert로 확인) |
| 검증 분할 | `VAL_SUBJECTS` 5명 | 같음 |
| 정규화 | 채널별, 학습 16명 통계 (`shared/norm_stats.npz`) | **특징별**, 학습 16명 통계 (561개 평균·표준편차). 실행할 때마다 같은 값으로 계산하므로 파일로 저장하지 않음 |

- UCI가 특징을 이미 [-1, 1]로 맞춰 두었지만, 원신호와 같은 원칙(학습 데이터로만 통계)으로 다시 표준화했다. 결과: 학습 16명 기준 열 평균 0(|max| 1e-6), 표준편차 1.000
- 폰 데이터에는 쓸 수 없다. 561개 특징은 UCI가 만든 계산(필터·FFT 등)을 그대로 재현해야 해서 폰 비교는 원신호 모델로만 한다
- `features.txt`에는 같은 이름이 여러 번 나오는 특징이 있다. `feature_names()`는 "번호 이름" 형식으로 돌려준다
- 준비: `UCI HAR Dataset/train/X_train.txt`, `test/X_test.txt`, `features.txt`가 있어야 한다 (원본 zip에 들어 있음). 처음 한 번 `python data/data.py` → `data/cache/uci_features_{train,test}.npz`

**특징 중요도와 선택** (`data/feature_importance.py`, 결과 [`results/feature_importance.md`](results/feature_importance.md), 그림 `figures/feature_importance.png`)

561개를 다 넣지 않고 중요한 것만 골라 넣는 조건도 만들 수 있게, 모델 없이 데이터만으로 중요도를 계산했다.
- 중요도 = **ANOVA F 점수** (행동 간 분산 / 행동 안 분산). 학습 16명으로만 계산 (검증·테스트를 보면 선택이 점수를 부풀림)
- 중복 제거: F 순으로 고르되 이미 고른 특징과 |상관| ≥ 0.95면 건너뜀 → 561개 중 290개가 남음
- 사용: `idx = select_features(k)` → `load_features_train_val(idx=idx)`, `load_features("test", idx=idx)`
- k(몇 개 쓸지)는 **검증 정확도로** 정한다 (예: 10 / 50 / 100 / 290 / 561 비교). 테스트로 정하지 않는다
- 1위는 `tGravityAcc-mean()-X` (중력 x축 평균, 서기 ↔ 눕기). 상위권은 body_acc(움직임 세기·불규칙성)와 중력이 차지하고, gyro는 단독 F는 낮지만 중복 제거 후에는 상위 50개 중 21개로 늘어남 (다른 특징과 겹치지 않는 정보)
- 한계: 특징을 하나씩 본 점수라 앉기 ↔ 서기처럼 한 쌍만 가르는 특징은 낮게 나올 수 있다. 모델이 실제로 쓰는 특징은 학습된 가중치로 따로 확인해야 함 (모델 담당)

### 🟩 모델 담당 요청: 가공 특징 실험 (12/2, 데이터 담당 → 모델 담당)

**질문을 이렇게 잡는다:** "몇 개 골라 넣으면 더 좋아지나"보다 **① 입력 형태(원신호 / 가공 특징)가 바뀌어도 센서 결론(실험 2)이 유지되나, ② 가공 특징이 원신호보다 왜 좋은가**에 답한다. 프로젝트 핵심 질문(어떤 센서가 어떤 행동을 가르나, 모델은 그 정보를 어떻게 쓰나)과 바로 이어지기 때문.

**공통 규칙**
- 학습 설정은 기존 그대로: 은닉 100, lr 0.1, He, 23 epoch, 배치 100, 시드 0·1·2. 바꾸는 건 **입력뿐**
- 조건 비교는 **검증 정확도로**. 테스트는 조건마다 마지막에 한 번 (실험 2와 같은 방식)
- 원신호 조건 ⑤(테스트 87.0 ± 0.5%)와 나란히 둔다
- **작은 차이 주의:** 검증 5명 × 시드 3개라 1~2%p 차이는 사람이 바뀌면 뒤집힐 수 있다. 두 조건 비교는 평균 ± 표준편차와 함께 **테스트 대상자 9명별로 짝지어** (같은 사람에서 어느 쪽이 높았나, 9명 중 몇 명) 본다

| 순위 | 실험 | 데이터 담당이 줄 것 | 모델 담당이 할 것 | 답하는 질문 |
|---|---|---|---|---|
| 1 | 561개 전체 (기준선) | `load_features` ✅ | 학습 3회 | 가공 특징은 원신호보다 얼마나 나은가 |
| 2 | 가공 특징으로 실험 2 다시 (센서 그룹별 5조건) | `feature_condition_idx` ✅ | 학습 15회 | 센서 결론이 입력 형태와 상관없이 유지되나 |
| 3 | 그룹 순열 중요도 | `feature_group_idx` ✅ | 1번 모델로 계산 (재학습 없음) | 모델은 어떤 센서에 기대나 |
| 4 | 직접 만든 간단한 특징 (폰에도 적용 가능) | `simple_features.py` ✅ | 학습 3회 | 가공 특징이 왜 좋은가, 폰까지 연결 |
| 5 | 상위 k개 선택 비교 (여유 있을 때) | `select_features` ✅ | 학습 (k 2개) | 데이터로만 고른 순위가 쓸모 있나 |

**1. 561개 전체 넣기** (기준선)
- 입력: `load_features_train_val()`, `load_features("test")`
- 받을 것: 검증·테스트 정확도, 혼동행렬, 행동별 정확도. 원신호 ⑤와 어느 행동에서 차이가 나는지
- 이 모델(시드 3개)의 가중치를 저장해 둔다 → 3번에서 씀

**2. 가공 특징으로 실험 2 다시** ★
- 561개 특징을 이름으로 센서 그룹에 나누고(`data.feature_group`), 실험 2의 조건 ①~⑤와 같은 센서 조합을 만들었다 (`data.FEATURE_CONDITIONS`)

```python
from data import feature_condition_idx, load_features_train_val, load_features
idx = feature_condition_idx(c)                     # c = 1~5, 원신호 CONDITIONS와 같은 번호
(X_tr, y_tr, _), (X_val, y_val, _) = load_features_train_val(idx=idx)
X_te, y_te, s_te = load_features("test", idx=idx)
```

| 조건 | 원신호 (실험 2) | 가공 특징 그룹 | 특징 수 |
|---|---|---|---|
| ① | body_gyro | gyro 특징 (`tBodyGyro*`, `fBodyGyro*`, `fBodyBodyGyro*`) | 211 |
| ② | body_acc | body_acc 특징 (`tBodyAcc*`, `fBodyAcc*`, `fBodyBodyAcc*`) | 290 |
| ③ | total_acc | body_acc + gravity 특징 (`tGravityAcc*`). total_acc = 움직임 + 중력이므로 | 343 |
| ④ | body_acc + gyro | body_acc + gyro 특징 | 501 |
| ⑤ | total_acc + gyro | 561개 전부 (angle 7개 포함) | 561 |

- angle 특징 7개는 중력과 다른 센서(가속도·gyro)의 각도라 센서 하나로 나눌 수 없어서 ⑤에만 넣는다
- 그룹은 이름의 앞부분이 정확히 일치하는지로 정한다 (`data.FEATURE_GROUP_PREFIX`). 확인: 네 그룹이 서로 겹치지 않고 561개를 다 덮음, gyro 그룹 이름엔 전부 `Gyro`, body_acc 그룹엔 `Gravity`·`Gyro` 없음, ⑤ = 561개 전부
- **주의:** 조건마다 특징 수가 다르다 (211~561). 원신호도 조건마다 384/768로 달랐으니 같은 성격이지만, ③ vs ⑤처럼 비교할 때 "특징이 많아서"인지 "센서가 달라서"인지 구분이 필요하면 5번의 무작위 k개 결과를 참고한다
- 받을 것: 실험 2와 같은 형식의 결과표와 혼동행렬 5장 → 데이터 담당이 원신호 실험 2와 나란히 정리 (예상표와도 대조)
- 판정: "중력은 정지 3종(앉기·서기·눕기), gyro는 움직임 3종을 가른다"가 가공 특징에서도 같으면 결론이 강해짐. 다르면 어디가 다른지가 발표 거리

**3. 그룹 순열 중요도** (모델이 실제로 어떤 센서에 기대나)
- 1번의 561개 모델로, **한 그룹의 특징 전체**(body_acc / gyro / gravity / angle)를 한꺼번에 샘플끼리 섞고 정확도가 얼마나 떨어지는지 잰다. 시드 3개 평균, 섞는 난수도 몇 번 반복
- 특징 하나씩 섞지 않는 이유: 561개는 서로 많이 겹쳐서(|상관| 0.95 기준으로 290개만 남음) 하나를 섞어도 겹치는 짝이 대신해 정확도가 거의 안 떨어진다 → 중요한 정보도 "안 중요"로 나옴
- **검증 데이터로 계산**한다 (특징을 고르는 데 쓰지 않고 설명용이라 점수가 부풀 걱정이 없음)
- 받을 것: 그룹별 정확도 하락 (전체 + **행동별**). 실험 2 혼동행렬, 데이터로 구한 F 순위([`results/feature_importance.md`](results/feature_importance.md) 2절 그룹별 요약)와 비교

**4. 직접 만든 간단한 특징** (가공 특징이 왜 좋은가)
- 원신호 ⑤와 **같은 6채널**(원래 단위 g, rad/s)에서 채널마다 요약값 7개 = **42개** (`data/simple_features.py`)
  - 시간 영역 5개: 평균(중력·기울기), 표준편차(흔들림), 최소, 최대, IQR(75%−25% 백분위)
  - 주파수 영역 2개 (구간 평균을 뺀 뒤 FFT, 0Hz 제외): 주된 주파수 [Hz], 주파수 퍼짐(spectral entropy, 0~1)
  - 정규화: UCI 학습 16명으로 구한 특징별 평균·표준편차 (`data/results/simple_feature_stats.npz`). 폰은 UCI 원본 없이 이 파일로 정규화

```python
from simple_features import load_simple_features_train_val, load_simple_features
(X_tr, y_tr, _), (X_val, y_val, _) = load_simple_features_train_val()   # (5657, 42), (1695, 42)
X_te, y_te, s_te = load_simple_features("test")                         # (2947, 42)
# 폰: windows (N, 128, 6), 50Hz, 원래 단위, CONDITIONS[5] 순서 (phone/predict_phone.py의 windows)
from simple_features import simple_features, normalize_simple
X_phone = normalize_simple(simple_features(windows))
```

  - 확인 (`python data/simple_features.py`): 구간을 원형으로 밀어도 42개 전부 같음(최대 차이 0), 서기 중력 x 평균 1.001g(`standing_gravity.py`의 +1.00과 같음), 걷기 주된 주파수 1.77Hz(걸음 주기), 정규화 후 학습 16명 열 평균 0·표준편차 1
  - 데이터만으로 본 F 점수 1위 `total_acc_x_max` 28229 (UCI 561개 1위 `tGravityAcc-mean()-X` 26833과 비슷한 수준)
  - 예상과 다른 점: gyro 주파수 퍼짐은 정지·움직임 차이가 작다 (0.49~0.60)
- 원신호 ⑤(87%)와 561개(92%) 사이의 차이에는 원인 후보가 섞여 있다: 센서 수(561개는 9채널 전부에서 만듦), 시간 위치(MLP는 늦게 시작한 같은 동작을 다른 입력으로 봄, 요약값은 시작 시점과 무관), 주파수 정보, 필터
- 판정: 간단한 특징이 92% 가까이 나오면 → 주된 원인은 시간 위치(요약). ⑤ 수준이면 → 9채널·주파수 등 561개만의 정보가 원인
- 같은 함수를 폰 원신호에도 쓸 수 있다 (561개는 폰에 못 씀) → 폰 담당과 연결 가능

**5. 상위 k개 선택 비교** (여유 있을 때)
- k = 20, 50만. F 상위 k개(`select_features(k)`) vs 무작위 k개(`np.random.default_rng(r).choice(561, k, replace=False)`, r = 0·1·2)
- 특징끼리 겹침이 많아 "비슷하다"로 끝날 가능성이 높다. 그래도 결과는 그대로 보고

**받고 싶은 결과 (모아서 데이터 담당이 실험 2 결과와 함께 정리)**
1. 1번: 정확도·혼동행렬, 가중치 3개
2. 2번: 5조건 × 시드 3개 결과 파일 (`test_pred` 포함, 실험 2 `.npz`와 같은 형식)
3. 3번: 그룹 × 행동별 정확도 하락 표
4. 4번: 정확도·혼동행렬 (원신호 ⑤, 561개와 나란히)

### 폰 비교용 UCI 기준값 (12/2 추가, `data/uci_reference.py`)

폰 담당의 틀린 이유 표와 모델 담당의 원인 확인(입력 조작)이 쓰는 기준값. 결과 표 [`results/uci_reference.md`](results/uci_reference.md)

- 대상: UCI 30명 전체(구간 10,299개), **정규화 전 원래 단위**, 폰과 같은 6채널(`total_acc` x·y·z [g], `body_gyro` x·y·z [rad/s])
- 값: 구간(2.56초)마다 평균·표준편차 → 행동 6 × 채널 6마다 **전체 평균, 사람별 범위(사람마다 평균 낸 값의 30명 중 최소~최대), 구간 5~95%**
  - `total_acc` 평균 = 중력 방향(착용 방향), 표준편차 = 움직임 세기. `body_gyro` 평균 ≈ 0, 표준편차 = 회전 세기
- 폰은 UCI 원본 없이 `results/uci_reference.npz`만 있으면 된다

```python
import sys; sys.path.insert(0, "data")
from uci_reference import compare, print_compare, reference_value
# windows: (N, 128, 6), 50Hz, g·rad/s, CONDITIONS[5] 순서 (phone/predict_phone.py의 windows 그대로)
print_compare(compare(windows, "standing"))      # 행동은 0~5, "STANDING", "standing", "서기" 다 됨
reference_value("standing", "total_acc_y", "mean")   # 기준값 하나 (dict)
```

- `compare` 결과 (채널 × 값 12줄): 폰 값(구간 평균), UCI 전체 평균, UCI 사람별 범위와 **안/밖**, UCI 같은 행동 구간 중 **백분위**, 폰 구간 중 UCI 5~95% 안 비율. 참고로 중력 방향이 가장 가까운 UCI 행동도 돌려준다
- 단위가 m/s²이거나 채널 순서가 틀려 중력 크기가 1g에서 멀면 에러로 막는다
- 확인 (`python data/uci_reference.py`): 서기 중력 평균 학습 21명 x +1.00, y −0.16, z −0.03 g(`standing_gravity.py`와 같음), 30명 전체 +1.00, −0.17, −0.02 g / `simple_features`의 mean·std와 같은 값 / UCI 대상자 2번 서기를 폰처럼 넣으면 12개 모두 사람 범위 안, 가장 가까운 중력 = 서기 / m/s² 입력은 에러
- 폰 기록으로 돌려 봄 (12/2, `phone/`의 ZIP 3개를 `predict_phone.py`와 같은 방식으로 구간화): 서기 기록(`HAR 2026-11-30 16-55-02.zip`)의 값이 `docs/남은일_1201.md` 참고값(중력 y +0.02, z +0.07 g, gyro x 흔들림 0.008)과 같음. 이 기록은 **중력 y가 UCI 서기 사람 범위(−0.35 ~ +0.01) 밖이고 중력 방향이 UCI 서기(0.21g)보다 앉기(0.14g)에 더 가깝다** → 서기가 앉기로 예측되는 이유 후보. 흔들림(std)은 total_acc x·y, gyro x·z가 UCI 사람 범위보다 작다(폰 구간 중 UCI 5~95% 안 0~75%) → 필터·기종 차이 후보 (데이터 3번 필터 점검에서 확인). 해석·표는 폰 담당 이유 표에서 정리

## 3단계. 실험 2: 센서 비교 ★ 핵심

**설계:** 결과를 보기 전에 [레포 README 6절](../README.md#6-실험)의 예상표를 팀과 확정한다. 배경 자료는 [Shoaib 2014](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4118351/)(센서 단독·조합 비교)와 [Chevalier 결과](https://github.com/guillaume-chevalier/LSTM-Human-Activity-Recognition)(앉기↔서기, 걷기 3종 사이에서 혼동).

| ① gyro | ② body_acc | ③ total_acc | ④ body_acc+gyro | ⑤ total_acc+gyro |
|---|---|---|---|---|

| 할 일 | 신경 쓸 것 |
|---|---|
| **실행** 5조건 × 시드 3개 = 15회 (모델 담당의 `train.py`에 채널·시드만 바꿔서) | 바꾸는 건 **채널뿐**. 시드는 조건 간에 **같은 값**(0,1,2). 실행마다 설정·곡선·**테스트 예측값**을 저장 (`data/results/E2_c5_s1.npz`). 곡선이 이상하면 모델 담당에게 먼저 공유 |
| **결과표** 정확도 평균±표준편차, 행동별 정확도 | 조건 간 차이가 시드 간 편차보다 작으면 "차이 없음" |
| **혼동행렬 5장** 행=정답, 열=예측 ([`np.add.at`](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html), [`plt.imshow`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imshow.html)) | **행별 비율**로 그린다 (샘플 수 차이 보정). 행동 순서는 5장 모두 동일 |
| **예상 vs 결과** 조건별 맞음/틀림/이유 | 숫자보다 **"어떤 혼동이 생기고, 어떤 센서를 넣으면 사라지나"**를 본다 |

> ⚠️ **내가 기다리는 것:** 모델 담당의 `train.py`와 확정된 학습 설정.

## 4단계. 실험 3: 입력 공간 vs 은닉 공간
- 조건 ⑤ 모델로 테스트 데이터의 `X`와 `H = ReLU(XW₁+b₁)`를 각각 PCA 2D로 그려 나란히 둔다 (행동별 색). 여유가 있으면 조건 ①도 그린다.
- PCA 직접 구현: 평균 빼고 [`np.linalg.svd`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) → 앞의 두 성분에 투영
- 참고 그림: [COCOA 2022](https://arxiv.org/abs/2208.00467) (원 입력 vs 학습 표현), [Saeed 2019](https://arxiv.org/abs/1907.11879) (은닉층 군집)

**신경 쓸 것:** PCA 함수는 **`fit`과 `transform`을 분리**한다 (모델 담당이 폰 샘플 투영에 재사용). 두 그림은 축이 달라서 **군집 모양만 비교**한다. 3단계 혼동행렬과 그림이 일치하는지 대조한다.

## 5단계. 결과 정리
- [`docs/trial_log.md`](../docs/trial_log.md)(팀 시행착오)와 [`docs/weekly.md`](../docs/weekly.md)를 바탕으로 발표에 넣을 시행착오를 고른다.
- 결과표, 혼동행렬, PCA 그림, 예상 vs 결과 표를 모으고 발표 자료를 구성한다: 질문 → 데이터 → 모델 → 예상 → 결과 → 은닉공간 → 폰 데모 → 한계

**신경 쓸 것:** 그림마다 **"여기서 볼 것" 한 줄**을 붙인다. 예상이 틀린 결과와 실패도 넣는다 (시행착오가 평가 대상).

---

## 협업 인터페이스

| 순서 | 주는 것 | 받는 사람 |
|---|---|---|
| 1 | 로더, 펼치기 함수, 검증 분할, `shared/norm_stats.npz` | 모델, 폰 |
| 1-1 | 가공 특징 561개 로더 `load_features` (특징별 정규화, 같은 검증 분할), 중요도 `select_features` | 모델 |
| 1-2 | 센서 그룹별 특징 번호 `feature_condition_idx`·`feature_group_idx` | 모델 |
| 1-3 | 직접 만든 간단한 특징 `simple_features`·`normalize_simple`, 통계 `results/simple_feature_stats.npz` | 모델, 폰 |
| 1-4 | 폰 비교용 UCI 기준값 `results/uci_reference.npz`·`.md`, 비교 함수 `uci_reference.compare` | 폰, 모델 |
| 2 | PCA 함수 (`fit`/`transform`) | 모델 |
| 3 | 결과표, 그림, 발표 자료 | 팀 |

**받는 것:** `train.py`, `shared/weights.npz` (모델) · 폰 혼동행렬, 영상 (폰)

## 발표 담당 파트
1. 데이터와 전처리: 왜 사람 단위 분할, 왜 채널별 정규화인가
2. **센서 비교 결과 (핵심 질문):** 예상 vs 결과, 혼동행렬
3. 입력 공간 vs 은닉 공간

---

## 재현 방법 (데이터 담당 결과 전체)

이 폴더의 표·그림·숫자는 모두 아래 스크립트로 다시 만들 수 있다. 결과 해석 문서는 [`results/E2_summary.md`](results/E2_summary.md).

**준비 (처음 한 번)**
1. 레포 받기: `git clone https://github.com/se-eonkim/deeplearning-project-khu.git` 후 레포 루트로 이동
2. UCI 원본: [zip 다운로드](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip) → 풀면 안에 `UCI HAR Dataset.zip`이 또 있음 → 그것도 풀어 **레포 루트에 `UCI HAR Dataset/`** 가 오게 둔다 (`UCI HAR Dataset/train/Inertial Signals/...`). `__MACOSX`는 지운다
3. 패키지: Python 3, `numpy`, `matplotlib` (확인한 버전: Python 3.11.9, numpy 2.4.6, matplotlib 3.10.3)

**전부 한 번에** (레포 루트에서)
```bash
python data/reproduce.py              # 학습 15회 포함, 약 5~10분
python data/reproduce.py --skip-train # 레포에 있는 실험 2 결과(npz)로 표·그림만 다시 만들기, 약 1분
```
- 학습: 레포에 실험 2 결과가 이미 있으면 임시 폴더에 다시 학습해 **같은지 비교만** 한다 (npz에 학습 시간이 들어 있어 덮어쓰면 값이 같아도 git에 바뀐 파일로 보이므로). 덮어쓰려면 `--overwrite`
- 끝나고 `git status`에 바뀐 파일이 없으면 레포의 표·그림이 그대로 재현된 것
Windows에서 한글이 깨지면 `PYTHONIOENCODING=utf-8`을 붙여 실행한다 (`reproduce.py`는 알아서 붙임).

**하나씩**

| 순서 | 명령 | 만드는 것 | 쓰는 곳 |
|---|---|---|---|
| 1 | `python data/data.py` | `data/cache/`, `shared/norm_stats.npz` | 모든 실험의 입력 |
| 2 | `python data/standing_gravity.py` | 서 있을 때 중력 평균 (콘솔) | 폰 착용 방향 기준값 |
| 3 | `python data/pca.py` | PCA 함수 확인 (콘솔) | 실험 3, 모델 5단계 |
| 4 | `python data/plot_samples.py` | `figures/sample_signals.png` | 데이터 확인 |
| 5 | `python data/run_e2.py` | `results/E2_c{1..5}_s{0,1,2}.npz`, `results/weights_c1_s0.npz`, `results/weights_c2_s{0,1,2}.npz` | 실험 2 학습 15회 (`model/train.py`에 `--cond`·`--seed`만 바꿔 넘김) |
| 6 | `python data/analyze_e2.py` | `results/E2_runs.csv`, `results/E2_tables.md`, `figures/E2_confusion_*.png`, `figures/sensor_comparison.png`, `figures/E2_subjects.png`, `figures/E2_curves.png` | 실험 2 결과표·혼동행렬 |
| 7 | `python data/check_subject10.py` | `figures/subject10_lay_gravity.png` | 대상자 10번 눕기 오분류 원인 |
| 8 | `python data/check_body_acc_lay.py` | `figures/body_acc_lay_check.png` | 조건 ② 눕기 74.5% 원인 |
| 9 | `python data/pca_e3.py` | `figures/pca_input_vs_hidden.png` | 실험 3 (입력 vs 은닉 공간) |
| 10 | `python data/feature_importance.py` | `results/feature_ranking.csv`, `results/feature_importance.md`, `figures/feature_importance.png` | 가공 특징 중요도·선택 (모델 없이) |
| 11 | `python data/simple_features.py` | `results/simple_feature_stats.npz` (+ 확인 출력) | 직접 만든 간단한 특징 42개 (가공 특징 실험 4번, 폰에도 적용) |
| 12 | `python data/uci_reference.py` | `results/uci_reference.npz`, `results/uci_reference.md` (+ 확인 출력) | 폰 비교용 UCI 기준값·비교 함수 |

**결과가 같은지 확인**
- 학습 결과: `python data/run_e2.py --out <임시 폴더> --compare` → 15회 모두 `test_pred`, 곡선, 가중치가 `data/results/`와 같은지 출력
- 조건 ⑤와 3단계(모델 담당) 결과가 같은지: `results/E2_tables.md` 0절
- 같은 numpy 버전·같은 데이터면 시드가 같아 결과가 완전히 같게 나온다. 다르면 `norm_stats.npz`, UCI 폴더 위치, numpy 버전을 먼저 확인
