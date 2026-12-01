# 진행 기록

커밋·푸시할 때마다 맨 아래에 한 줄 추가한다. (규칙: [레포 README](../README.md#협업-규칙-사람ai-에이전트-공통))

| 날짜 | 담당 | 가이드 단계 | 한 일 | 막힌 곳 / 다음 할 일 |
|---|---|---|---|---|
| 2026-11-19 | 🟩 모델 | - | 레포 구조, 협업 규칙, 담당별 가이드(`data/` `model/` `phone/` README), `shared/` 약속 세팅 | 다음: 각자 자기 폴더 README 1단계부터 시작 |
| 2026-11-19 | 🟩 모델 | - | README 7-1절(예상 성능·과적합 주의) 추가, 모델 가이드 3단계에 은닉 노드 항목 추가 | 다음: 모델 1~2단계 |
| 2026-11-23 | 🟦 데이터 | 1~2단계 | `data/data.py`(로더 `load_signals`·펼치기 `flatten`·사람 단위 검증 분할 `load_train_val`·정규화 `normalize`), `shared/norm_stats.npz` 업로드, 검증용 사람 번호 `shared/README.md`에 기록. `data/standing_gravity.py`: UCI 서 있을 때 total_acc 평균 x=+1.00g, y=−0.16g, z=−0.03g (폰 담당 방향 확인용) | 다음: 샘플 그래프 확인, 실험 2 예상표 확정, 모델 담당 `train.py` 기다림 |
| 2026-11-23 | 🟩 모델 | 1~3단계 | `model/layers.py`·`model.py`(교재 ch05 기반 2층 신경망), 기울기 확인(최대 상대오차 5.8e-8)·100개 과적합 확인 통과, `model/train.py`로 학습 설정 확정(lr 0.1, He, 은닉 100, 23 epoch, 배치 100 → `train.py` 기본값), 테스트 87.0% ± 0.5%p(시드 3개), `shared/weights.npz`(조건 ⑤) 업로드, 결과 정리 `model/REPORT.md` | 다음: 데이터 담당과 결과 파일 형식 확인 후 실험 2 실행(`python model/train.py --cond k --seed s --test --out ...`). 눕기 오분류 27개가 모두 테스트 대상자 10번 → 실험 2·5단계에서 확인. 5단계는 폰 데이터·PCA 함수 대기 |
| 2026-11-23 | 🟩 모델 | - | `model/` 정리: 검증 스크립트를 `model/checks/`, 그림 스크립트를 `model/plots/`로 이동. `layers.py`·`model.py`·`train.py`는 그대로(실행 명령 변경 없음). 이동 후 다시 실행해 결과·그림이 같음을 확인 | - |
| 2026-12-01 | 🟧 폰 | 4단계 | 스마트폰 가속도·자이로 시험 기록 ZIP 3개를 `phone/`에 업로드 (`bb1d37b`) | 다음: 나머지 행동 데이터 수집 |
| 2026-12-01 | 🟧 폰 | 5~6단계 | `phone/predict_phone.py` 추가 (`d5f802c`). 센서 기록을 50 Hz로 맞추고 128시점씩 잘라 팀 모델로 행동별 예측 개수를 출력 | 다음: 서기 기록이 앉기로 예측된 원인 확인, 6가지 행동 수집 후 혼동행렬 작성 |
| 2026-12-01 | 🟦 데이터 | 3단계 | README 6절 실험 2 예상표를 조건마다 "잘 구분될 행동 / 혼동될 쌍 / 이유"로 늘림 (데이터 담당 초안, 팀 확정 전). 실험 2 실행 전에 커밋 | 다음: 팀 확인, `data/pca.py`, 실험 2 15회 실행 |
| 2026-12-01 | 🟦 데이터 | 4단계 | `data/pca.py`: `fit(H)`(평균 빼고 SVD, 앞 2성분, 부호 고정)·`transform(H, mean, components)`·`explained_ratio`. `python data/pca.py` 확인 통과 (열 평균 7.9e-15, PC1 분산 ≥ PC2, 공분산 고유벡터와 \|cos\|=1) | 모델 담당: 폰 샘플 투영은 UCI로 fit한 mean·components를 그대로 transform에 사용 |
| 2026-12-01 | 🟦 데이터 | 3단계 | 실험 2: 5조건 × 시드 3개 = 15회 실행 (`data/results/E2_c{k}_s{s}.npz`, ⑤는 모델 담당 결과와 완전히 같음 확인). `data/analyze_e2.py` → 결과표·혼동행렬 5장·행동별·대상자별 정확도 (`E2_tables.md`, `data/figures/E2_*.png`), 해석 `E2_summary.md`. 테스트 ①68.0 ②69.6 ③83.5 ④75.5 ⑤87.0% (± 0.1~0.8). 중력이 정적 3종, gyro가 움직임 3종을 가름. 대상자 10번 눕기 오분류 27개는 ③⑤에서 같은 샘플 | 다음: 팀이 예상표·해석 확인, ② 눕기 74.5% 원인 확인 |
| 2026-12-01 | 🟦 데이터 | 4단계 | 실험 3: `data/pca_e3.py` → `data/figures/pca_input_vs_hidden.png` (조건 ⑤ `shared/weights.npz`, 조건 ① `data/results/weights_c1_s0.npz`의 입력 X·은닉 H를 PCA 2D). ⑤ 은닉에서 눕기 간격이 더 벌어지고 앉기·서기는 붙어 있음, ① 은닉은 움직임 ↔ 정적만 가름 (혼동행렬과 일치) | 다음: 대상자 10번 눕기 샘플 표시, 폰 샘플 투영(모델 담당) |
| 2026-12-01 | 🟦 데이터 | 1단계 확인 · 3단계 | 샘플 그래프 확인 `data/plot_samples.py` → `data/figures/sample_signals.png` (행동별 원신호 1구간, 학습 대상자 1번): 걷기류는 출렁이고 정적 3종은 평평, 눕기만 중력이 y·z축. 실험 2 정확도 그림 이름을 README 4단계 산출 이름에 맞춰 `E2_accuracy.png` → `sensor_comparison.png` (내용 같음, `analyze_e2.py` 재실행 시 다른 결과 변화 없음) | 다음: 팀이 예상표·해석 확인 |
| 2026-12-01 | 🟦 데이터 | 3단계 | 조건 ② 눕기 74.5% 원인 확인 `data/check_body_acc_lay.py` → `data/figures/body_acc_lay_check.png`: 정지 상태 body_acc 흔들림이 중력과 수직인 축에 커서(누우면 x/z 비율 0.92, 앉기·서기 0.46~0.48) 흔들림 축이 자세를 간접적으로 알려 줌. 모델 입력 조작: 흔들림 크기를 맞추면 눕기 74.5→58.8%, 시간 순서 섞기·평균 빼기는 −5%p 이하. 조건 ② 가중치 `data/results/weights_c2_s{0,1,2}.npz` (E2 결과와 예측 같음) | 다음: 대상자 10번 원신호 그림 |
| 2026-12-01 | 🟦 데이터 | 3~4단계 · 재현 | 데이터 담당 결과 전체를 레포만으로 재현 가능하게 함: `data/run_e2.py`(실험 2 학습 15회 + 가중치 저장, `model/train.py`에 옵션만 넘김, `--compare`로 레포 결과와 비교), `data/check_subject10.py`(대상자 10번 눕기 중력 방향, `figures/subject10_lay_gravity.png`), `data/reproduce.py`(전체 순서대로 실행), `analyze_e2.py`에 0절(⑤ 재현 확인·테스트 구성)·7절(대상자 × 행동) 추가, `data/README.md`에 "재현 방법". 임시 폴더에 15회 다시 학습 → `test_pred`·곡선·가중치 전부 같음 | 다음: 팀 확인 |
| 2026-12-01 | 🟦 데이터 | 3~4단계 · 정리 | `data/REPORT.md`: 오늘 데이터 담당 결과를 한 문서로 정리 (실험 설계·예상 선커밋, 실험 2 결과·혼동행렬·예상 대비, ② body_acc 눕기 74.5% 원인, 대상자 10번 눕기 27개 원인, 실험 3 PCA, 한계, 시행착오, 실행 방법). 숫자는 `E2_summary.md`·`E2_tables.md`와 같음 | 다음: 팀 확인, 폰 결과 나오면 추가 |
