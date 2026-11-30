import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "model"))

from data import ACTIVITIES, CONDITIONS, flatten, normalize
from model import load_model

# 1. ZIP에서 두 CSV를 읽는다. 열 순서는 시간, X, Y, Z다.
with ZipFile(sys.argv[1]) as archive:
    with archive.open("Accelerometer.csv") as file:
        acc = np.loadtxt(file, delimiter=",", skiprows=1)
    with archive.open("Gyroscope.csv") as file:
        gyro = np.loadtxt(file, delimiter=",", skiprows=1)

# 2. 공통 기록 구간의 앞 10초와 뒤 5초를 빼고 50 Hz로 맞춘다.
start = max(acc[0, 0], gyro[0, 0]) + 10
stop = min(acc[-1, 0], gyro[-1, 0]) - 5
time = np.arange(start, stop, 1 / 50)

acc_xyz = np.column_stack([
    np.interp(time, acc[:, 0], axis) for axis in acc[:, 1:4].T
]) / 9.80665  # m/s² → g
gyro_xyz = np.column_stack([
    np.interp(time, gyro[:, 0], axis) for axis in gyro[:, 1:4].T
])
signal = np.column_stack([acc_xyz, gyro_xyz])

# 3. 128시점씩 자르고 다음 창은 64시점 뒤에서 시작한다.
windows = np.stack([
    signal[i:i + 128] for i in range(0, len(signal) - 127, 64)
])

# 4. 팀 전처리 함수와 저장된 가중치를 사용해 행동을 예측한다.
X = flatten(normalize(windows, CONDITIONS[5]))
net, _ = load_model(ROOT / "shared" / "weights.npz")
pred = net.predict(X).argmax(axis=1)

print(f"전체 {len(pred)}개 창")
for label, count in zip(ACTIVITIES, np.bincount(pred, minlength=len(ACTIVITIES))):
    if count:
        print(f"{label}: {count}개")
