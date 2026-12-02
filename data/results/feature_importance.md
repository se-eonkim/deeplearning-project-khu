# 가공 특징 561개 중요도 (ANOVA F 점수)

> `python data/feature_importance.py`로 생성. 학습 16명(검증 5명 제외)만 사용. 모델 없이 데이터만으로 계산.
> F = 행동 간 분산 / 행동 안 분산. 중복 제거: 이미 고른 특징과 |상관| ≥ 0.95이면 건너뜀.

중복 제거 후 남는 특징: **290개** / 561

## 1. 상위 30개 (F 점수 순)

| 순위 | 번호 | 이름 | 그룹 | F | 중복 제거 후 순서 | 가장 높은 행동 | 가장 낮은 행동 |
|---|---|---|---|---|---|---|---|
| 1 | 41 | `tGravityAcc-mean()-X` | gravity (중력) | 26833 | 1 | 서기 | 눕기 |
| 2 | 367 | `fBodyAccJerk-entropy()-X` | body_acc (움직임) | 26117 | 2 | 계단↓ | 앉기 |
| 3 | 53 | `tGravityAcc-min()-X` | gravity (중력) | 25608 | 빠짐 (중복) | 서기 | 눕기 |
| 4 | 57 | `tGravityAcc-energy()-X` | gravity (중력) | 23560 | 빠짐 (중복) | 서기 | 눕기 |
| 5 | 50 | `tGravityAcc-max()-X` | gravity (중력) | 23502 | 빠짐 (중복) | 계단↓ | 눕기 |
| 6 | 368 | `fBodyAccJerk-entropy()-Y` | body_acc (움직임) | 19543 | 빠짐 (중복) | 계단↓ | 앉기 |
| 7 | 524 | `fBodyBodyAccJerkMag-entropy()` | body_acc (움직임) | 16874 | 빠짐 (중복) | 계단↓ | 앉기 |
| 8 | 288 | `fBodyAcc-entropy()-X` | body_acc (움직임) | 16518 | 빠짐 (중복) | 계단↓ | 앉기 |
| 9 | 10 | `tBodyAcc-max()-X` | body_acc (움직임) | 16394 | 빠짐 (중복) | 계단↓ | 앉기 |
| 10 | 235 | `tBodyAccJerkMag-entropy()` | body_acc (움직임) | 16296 | 빠짐 (중복) | 계단↓ | 앉기 |
| 11 | 103 | `tBodyAccJerk-entropy()-X` | body_acc (움직임) | 15551 | 빠짐 (중복) | 걷기 | 앉기 |
| 12 | 369 | `fBodyAccJerk-entropy()-Z` | body_acc (움직임) | 15112 | 빠짐 (중복) | 계단↓ | 앉기 |
| 13 | 559 | `angle(X,gravityMean)` | angle (중력과의 각도) | 14834 | 빠짐 (중복) | 눕기 | 계단↓ |
| 14 | 281 | `fBodyAcc-sma()` | body_acc (움직임) | 14786 | 빠짐 (중복) | 계단↓ | 앉기 |
| 15 | 4 | `tBodyAcc-std()-X` | body_acc (움직임) | 13964 | 3 | 계단↓ | 서기 |
| 16 | 105 | `tBodyAccJerk-entropy()-Z` | body_acc (움직임) | 13906 | 빠짐 (중복) | 걷기 | 앉기 |
| 17 | 272 | `fBodyAcc-mad()-X` | body_acc (움직임) | 13533 | 빠짐 (중복) | 계단↓ | 앉기 |
| 18 | 269 | `fBodyAcc-std()-X` | body_acc (움직임) | 13114 | 빠짐 (중복) | 계단↓ | 서기 |
| 19 | 104 | `tBodyAccJerk-entropy()-Y` | body_acc (움직임) | 12713 | 빠짐 (중복) | 걷기 | 앉기 |
| 20 | 16 | `tBodyAcc-sma()` | body_acc (움직임) | 12397 | 빠짐 (중복) | 계단↓ | 서기 |
| 21 | 266 | `fBodyAcc-mean()-X` | body_acc (움직임) | 12392 | 빠짐 (중복) | 계단↓ | 앉기 |
| 22 | 227 | `tBodyAccJerkMag-mean()` | body_acc (움직임) | 12075 | 빠짐 (중복) | 계단↓ | 앉기 |
| 23 | 232 | `tBodyAccJerkMag-sma()` | body_acc (움직임) | 12075 | 빠짐 (중복) | 계단↓ | 앉기 |
| 24 | 7 | `tBodyAcc-mad()-X` | body_acc (움직임) | 12071 | 빠짐 (중복) | 계단↓ | 서기 |
| 25 | 96 | `tBodyAccJerk-sma()` | body_acc (움직임) | 12018 | 빠짐 (중복) | 계단↓ | 앉기 |
| 26 | 201 | `tBodyAccMag-mean()` | body_acc (움직임) | 12015 | 빠짐 (중복) | 계단↓ | 앉기 |
| 27 | 206 | `tBodyAccMag-sma()` | body_acc (움직임) | 12015 | 빠짐 (중복) | 계단↓ | 앉기 |
| 28 | 214 | `tGravityAccMag-mean()` | gravity (중력) | 12015 | 빠짐 (중복) | 계단↓ | 앉기 |
| 29 | 219 | `tGravityAccMag-sma()` | gravity (중력) | 12015 | 빠짐 (중복) | 계단↓ | 앉기 |
| 30 | 360 | `fBodyAccJerk-sma()` | body_acc (움직임) | 11416 | 빠짐 (중복) | 계단↓ | 앉기 |

번호는 `features.txt`의 번호(1부터). 코드에서 쓰는 `idx`는 번호 − 1.

## 2. 센서 그룹별

| 그룹 | 특징 수 | F 중앙값 | 상위 50개 중 | 중복 제거 상위 50개 중 |
|---|---|---|---|---|
| body_acc (움직임) | 290 | 1627 | 41 | 26 |
| body_gyro (회전) | 211 | 890 | 1 | 21 |
| gravity (중력) | 53 | 437 | 7 | 3 |
| angle (중력과의 각도) | 7 | 20 | 1 | 0 |

## 3. k별 선택 (중복 제거 후 상위 k개)

| k | 그룹 구성 |
|---|---|
| 10 | body_acc (움직임) 7, body_gyro (회전) 2, gravity (중력) 1 |
| 20 | body_acc (움직임) 14, body_gyro (회전) 4, gravity (중력) 2 |
| 50 | body_acc (움직임) 26, body_gyro (회전) 21, gravity (중력) 3 |
| 100 | body_acc (움직임) 55, body_gyro (회전) 40, gravity (중력) 5 |
| 290 | body_acc (움직임) 142, body_gyro (회전) 124, gravity (중력) 20, angle (중력과의 각도) 4 |

## 한계

- 특징 하나씩 본 점수다. 다른 특징과 합쳐야 쓸모 있는 특징은 낮게 나올 수 있다.
- F가 크다 = 6개 행동 평균이 전체적으로 벌어져 있다. 앉기↔서기처럼 **한 쌍**만 가르는 특징은 F가 작아도 중요할 수 있다.
- 몇 개(k)를 쓸지는 검증 정확도로 정한다 (테스트로 정하지 않는다).
