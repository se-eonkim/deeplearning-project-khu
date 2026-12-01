"""실험 2 실행: 5조건 × 시드 3개 = 15회 학습. model/train.py는 고치지 않고 옵션만 바꿔 부른다.

각 실행 = python model/train.py --cond c --seed s --test --quiet --out <out>/E2_c{c}_s{s}.npz
  - 학습 설정은 train.py 기본값 그대로 (lr 0.1, He, 은닉 100, 23 epoch, 배치 100)
  - 조건마다 새 모델을 처음부터 학습 (입력 크기 = 128 × 채널 수: ①②③ 384, ④⑤ 768)
가중치도 저장하는 실행 (다른 분석에서 쓰는 것):
  - 조건 ① 시드 0       -> weights_c1_s0.npz   (data/pca_e3.py, 실험 3)
  - 조건 ② 시드 0, 1, 2 -> weights_c2_s{s}.npz (data/check_body_acc_lay.py)

실행 (레포 루트에서, 약 5분):
  python data/run_e2.py                         # data/results/에 저장 (기존 파일 덮어씀)
  python data/run_e2.py --out <폴더>            # 다른 폴더에 만들기
  python data/run_e2.py --out <폴더> --compare  # 만든 뒤 data/results/의 결과와 같은지 비교
  python data/run_e2.py --cond 5 --seed 0       # 일부만
다음 단계: python data/analyze_e2.py (표·그림)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "results"
TRAIN = ROOT / "model" / "train.py"
CONDS = (1, 2, 3, 4, 5)
SEEDS = (0, 1, 2)
SAVE_WEIGHTS = {(1, 0), (2, 0), (2, 1), (2, 2)}  # (조건, 시드)


def run_one(c, s, out):
    cmd = [sys.executable, str(TRAIN), "--cond", str(c), "--seed", str(s), "--test", "--quiet",
           "--out", str(out / f"E2_c{c}_s{s}.npz")]
    if (c, s) in SAVE_WEIGHTS:
        cmd += ["--save-weights", str(out / f"weights_c{c}_s{s}.npz")]
    print("$", " ".join(Path(a).name if a in (sys.executable, str(TRAIN)) else a for a in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def compare(out, runs):
    """다시 만든 결과가 data/results/와 같은지: test_pred, test_acc, 학습 곡선, 가중치."""
    ok = True
    for c, s in runs:
        a, b = np.load(out / f"E2_c{c}_s{s}.npz"), np.load(RES / f"E2_c{c}_s{s}.npz")
        same = (np.array_equal(a["test_pred"], b["test_pred"]) and float(a["test_acc"]) == float(b["test_acc"])
                and all(np.allclose(a[k], b[k]) for k in ("train_loss", "train_acc", "val_loss", "val_acc")))
        msg = f"E2_c{c}_s{s}: {'같음' if same else '다름'} (test acc {float(a['test_acc']):.4f})"
        if (c, s) in SAVE_WEIGHTS:
            wa, wb = np.load(out / f"weights_c{c}_s{s}.npz"), np.load(RES / f"weights_c{c}_s{s}.npz")
            wsame = all(np.allclose(wa[k], wb[k]) for k in ("W1", "b1", "W2", "b2"))
            same &= wsame
            msg += f", 가중치 {'같음' if wsame else '다름'}"
        print(msg)
        ok &= same
    print("전부 같음" if ok else "다른 결과가 있음 -> 환경(numpy 버전, norm_stats.npz, 데이터) 확인")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=str(RES), help="결과 폴더 (기본: data/results)")
    p.add_argument("--cond", type=int, nargs="*", default=list(CONDS))
    p.add_argument("--seed", type=int, nargs="*", default=list(SEEDS))
    p.add_argument("--compare", action="store_true", help="실행 후 data/results/와 비교")
    a = p.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    runs = [(c, s) for c in a.cond for s in a.seed]
    t0 = time.time()
    for c, s in runs:
        run_one(c, s, out)
    print(f"{len(runs)}회 완료, {time.time() - t0:.0f}s, 저장: {out}")
    if a.compare:
        if out == RES.resolve():
            print("--compare는 --out을 data/results가 아닌 곳으로 줄 때만 의미가 있음")
        elif not compare(out, runs):
            sys.exit(1)


if __name__ == "__main__":
    main()
