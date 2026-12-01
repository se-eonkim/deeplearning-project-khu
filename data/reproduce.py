"""데이터 담당 결과 전체를 처음부터 다시 만든다 (레포 + UCI 원본만 있으면 됨).

준비: UCI zip을 풀어 레포 루트에 `UCI HAR Dataset/`를 둔다 (data/README.md "재현 방법").
실행 (레포 루트에서):
  python data/reproduce.py              # 전부 (학습 15회 포함, 약 5~10분)
  python data/reproduce.py --skip-train # 학습은 건너뛰고 data/results/의 npz로 표·그림만 다시 만들기 (약 1분)
  python data/reproduce.py --overwrite  # 학습 결과를 data/results/에 덮어쓰기

학습(5번): data/results/에 결과가 이미 있으면 임시 폴더에 다시 학습하고 레포 결과와 같은지 비교만 한다
  (npz에는 학습 시간 `elapsed`가 들어 있어서 덮어쓰면 값이 같아도 git에 바뀐 파일로 보이기 때문).
  결과가 없거나 --overwrite면 data/results/에 저장한다.

순서와 만드는 것:
  1. data/data.py            data/cache/, shared/norm_stats.npz (값이 기존과 같은지 확인, 다르면 중단)
  2. data/standing_gravity.py UCI 서 있을 때 중력 (폰 방향 기준값, 콘솔)
  3. data/pca.py             PCA 함수 자체 확인 (콘솔)
  4. data/plot_samples.py    figures/sample_signals.png
  5. data/run_e2.py          results/E2_c{1..5}_s{0,1,2}.npz, weights_c1_s0.npz, weights_c2_s{0,1,2}.npz
  6. data/analyze_e2.py      results/E2_runs.csv, E2_tables.md, figures/E2_*.png, sensor_comparison.png
  7. data/check_subject10.py figures/subject10_lay_gravity.png
  8. data/check_body_acc_lay.py figures/body_acc_lay_check.png
  9. data/pca_e3.py          figures/pca_input_vs_hidden.png (실험 3, shared/weights.npz 사용)
해석은 data/results/E2_summary.md (손으로 쓴 문서, 이 스크립트가 만들지 않음).
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NORM = ROOT / "shared" / "norm_stats.npz"


def run(script, *args):
    print(f"\n===== python data/{script} {' '.join(args)}", flush=True)
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")  # Windows 콘솔(cp949)에서 한글 출력
    subprocess.run([sys.executable, str(ROOT / "data" / script), *args], check=True, cwd=ROOT, env=env)
    print(f"----- {script}: {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--skip-train", action="store_true", help="run_e2.py(학습 15회)를 건너뜀")
    p.add_argument("--overwrite", action="store_true", help="학습 결과를 data/results/에 덮어씀")
    a = p.parse_args()
    if not (ROOT / "UCI HAR Dataset").exists():
        sys.exit("레포 루트에 `UCI HAR Dataset/`가 없음. data/README.md '재현 방법' 참고")

    # 1. norm_stats.npz는 팀 공유 파일이라 값이 바뀌면 안 된다
    before = {k: v.copy() for k, v in np.load(NORM).items()} if NORM.exists() else None
    run("data.py")
    after = np.load(NORM)
    if before is not None:
        same = all(np.array_equal(before[k], after[k]) for k in before)
        print(f"shared/norm_stats.npz 값이 기존과 같음: {same}")
        if not same:
            sys.exit("norm_stats.npz가 달라짐 -> 데이터·검증 분할 확인 (git checkout shared/norm_stats.npz로 되돌릴 수 있음)")

    run("standing_gravity.py")
    run("pca.py")
    run("plot_samples.py")
    if not a.skip_train:
        res = ROOT / "data" / "results"
        have = all((res / f"E2_c{c}_s{s}.npz").exists() for c in range(1, 6) for s in range(3))
        if have and not a.overwrite:
            with tempfile.TemporaryDirectory() as tmp:
                run("run_e2.py", "--out", tmp, "--compare")  # 다르면 여기서 중단
        else:
            run("run_e2.py")
    run("analyze_e2.py")
    run("check_subject10.py")
    run("check_body_acc_lay.py")
    run("pca_e3.py")
    print("\n완료. `git status`로 바뀐 파일이 없으면 레포의 결과가 그대로 재현된 것.")


if __name__ == "__main__":
    main()
