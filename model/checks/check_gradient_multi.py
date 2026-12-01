"""실험 4용 기울기 확인: MultiLayerNet (은닉층 0개 / 2개).

check_gradient.py와 같은 방법·같은 기준(파라미터별 최대 상대오차 < 1e-5)을 쓴다.
- [A] 은닉층 2개: 입력 20 -> 10 -> 10 -> 6, 샘플 3개
- [B] 은닉층 0개(선형): 입력 20 -> 6, 샘플 3개
- [C] MultiLayerNet([100])이 TwoLayerNet(100)과 같은 시드에서 같은 가중치·같은 기울기인지
- [D] 대조: 은닉층 2개에서 db를 일부러 2배 -> b1, b2, b3만 기준을 넘어야 한다

실행 (레포 루트에서): python model/checks/check_gradient_multi.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # model/
sys.path.insert(0, str(Path(__file__).resolve().parent))         # model/checks/
import layers  # noqa: E402
from check_gradient import TOL, cross_entropy_exact, numerical_gradient, relative_error  # noqa: E402
from model import MultiLayerNet, TwoLayerNet  # noqa: E402


def compare(net, x, t):
    grad_bp = net.gradient(x, t)
    rows = {}
    for key in net.param_keys:
        grad_num = numerical_gradient(lambda: net.loss(x, t), net.params[key])
        err = relative_error(grad_bp[key], grad_num)
        rows[key] = (err.max(), err.mean(), int((err > TOL).sum()), err.size, net.params[key].shape)
    return rows


def print_table(title, rows):
    print(f"\n{title}")
    print(f"{'param':<6}{'shape':>10}{'max rel err':>14}{'mean rel err':>14}{'> tol':>8}")
    for key, (mx, mean, n_bad, size, shape) in rows.items():
        print(f"{key:<6}{str(shape):>10}{mx:>14.2e}{mean:>14.2e}{n_bad:>5}/{size}")
    ok = all(r[0] < TOL for r in rows.values())
    print(f"=> {'PASS' if ok else 'FAIL'} (max rel err < {TOL:g} for all params)")
    return ok


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 20))
    t = rng.integers(0, 6, size=3)

    textbook_ce = layers.cross_entropy_error
    layers.cross_entropy_error = cross_entropy_exact  # check_gradient.py [1]과 같은 이유

    ok_a = print_table("[A] hidden [10, 10]: backprop vs numerical grad of -log(y)",
                       compare(MultiLayerNet(20, [10, 10], 6, init="he", seed=0), x, t))
    ok_b = print_table("[B] hidden [] (linear): backprop vs numerical grad of -log(y)",
                       compare(MultiLayerNet(20, [], 6, init="he", seed=0), x, t))

    # [C] MultiLayerNet([100]) == TwoLayerNet(100)
    xb = rng.standard_normal((50, 768))
    tb = rng.integers(0, 6, size=50)
    two = TwoLayerNet(768, 100, 6, init="he", seed=0)
    multi = MultiLayerNet(768, [100], 6, init="he", seed=0)
    same_w = all(np.array_equal(two.params[k], multi.params[k]) for k in ("W1", "b1", "W2", "b2"))
    g2, gm = two.gradient(xb, tb), multi.gradient(xb, tb)
    same_g = all(np.array_equal(g2[k], gm[k]) for k in ("W1", "b1", "W2", "b2"))
    print(f"\n[C] MultiLayerNet([100]) vs TwoLayerNet(100), seed 0: same init {same_w}, same grads {same_g}")

    # [D] 대조: db 2배
    original_backward = layers.Affine.backward

    def wrong_backward(self, dout):
        dx = original_backward(self, dout)
        self.db = self.db * 2
        return dx

    layers.Affine.backward = wrong_backward
    rows_bug = compare(MultiLayerNet(20, [10, 10], 6, init="he", seed=0), x, t)
    layers.Affine.backward = original_backward
    layers.cross_entropy_error = textbook_ce
    print_table("[D] control: db deliberately doubled (bug injected), hidden [10, 10]", rows_bug)
    caught = all(rows_bug[f"b{i}"][0] > TOL for i in (1, 2, 3)) and all(rows_bug[f"W{i}"][0] < TOL for i in (1, 2, 3))
    print(f"=> bug {'caught' if caught else 'NOT caught'}: only b1, b2, b3 should exceed tol")
