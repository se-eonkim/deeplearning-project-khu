"""2층 신경망: Affine -> ReLU -> Affine -> SoftmaxWithLoss.

출처: 『밑바닥부터 시작하는 딥러닝』 공식 코드 ch05/two_layer_net.py
교재와 다른 점
  - 난수: np.random.randn -> np.random.default_rng(seed). 같은 시드면 같은 초기 가중치
  - 초기화 선택: init="he" (std = sqrt(2/n_in)) 또는 "std" (weight_std 고정)
  - hidden(x): 은닉층 H = ReLU(XW1+b1)를 꺼낸다 (5단계 은닉 표현 분석용)
  - numerical_gradient 메서드는 model/checks/check_gradient.py로 뺐다 (학습에는 쓰지 않음)
  - save_model / load_model 추가 (shared/weights.npz)
  - MultiLayerNet 추가 (12/1, 실험 4): 은닉층 0개(선형)·1개·2개를 같은 코드로 비교

사용 예 (model/ 폴더의 다른 스크립트에서):
    from model import TwoLayerNet, save_model, load_model
    net = TwoLayerNet(input_size=768, hidden_size=100, output_size=6, init="he", seed=0)
    grads = net.gradient(x_batch, t_batch)        # t: 인덱스 0~5
    for key in ("W1", "b1", "W2", "b2"):
        net.params[key] -= lr * grads[key]        # 반드시 -= (제자리 갱신)
"""
from collections import OrderedDict

import numpy as np

from layers import Affine, Relu, SoftmaxWithLoss

PARAM_KEYS = ("W1", "b1", "W2", "b2")


class TwoLayerNet:
    def __init__(self, input_size, hidden_size=100, output_size=6, init="he", weight_std=0.01, seed=0):
        rng = np.random.default_rng(seed)
        std1, std2 = self._init_std(init, weight_std, input_size, hidden_size)

        self.params = {
            "W1": std1 * rng.standard_normal((input_size, hidden_size)),
            "b1": np.zeros(hidden_size),
            "W2": std2 * rng.standard_normal((hidden_size, output_size)),
            "b2": np.zeros(output_size),
        }
        self._build_layers()

    @staticmethod
    def _init_std(init, weight_std, input_size, hidden_size):
        if init == "he":    # ReLU 앞 계층에 맞는 초기화 (교재 6.2.3)
            return np.sqrt(2.0 / input_size), np.sqrt(2.0 / hidden_size)
        if init == "std":   # 교재 기본값: 모든 층 같은 표준편차
            return weight_std, weight_std
        raise ValueError(f"init은 'he' 또는 'std': {init!r}")

    def _build_layers(self):
        """계층을 만든다. Affine은 params의 배열을 복사하지 않고 그대로 가리킨다.

        그래서 params[key] -= ... (제자리 갱신)는 계층에 바로 반영되지만,
        params[key] = 새 배열 로 바꾸면 계층은 옛 배열을 계속 쓴다 -> 그때는 이 함수를 다시 호출한다.
        """
        self.layers = OrderedDict()
        self.layers["Affine1"] = Affine(self.params["W1"], self.params["b1"])
        self.layers["Relu1"] = Relu()
        self.layers["Affine2"] = Affine(self.params["W2"], self.params["b2"])
        self.lastLayer = SoftmaxWithLoss()

    def predict(self, x):
        """점수 (N, 6). softmax 전 값이다 (argmax만 하면 되므로 softmax는 생략)."""
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def hidden(self, x):
        """은닉층 출력 H = ReLU(XW1+b1), (N, hidden_size)."""
        h = self.layers["Affine1"].forward(x)
        return self.layers["Relu1"].forward(h)

    def loss(self, x, t):
        return self.lastLayer.forward(self.predict(x), t)

    def accuracy(self, x, t):
        y = np.argmax(self.predict(x), axis=1)
        if t.ndim != 1:  # one-hot이 들어오면 인덱스로 (교재 호환)
            t = np.argmax(t, axis=1)
        return np.sum(y == t) / float(x.shape[0])

    def gradient(self, x, t):
        """역전파로 W1, b1, W2, b2의 기울기를 구한다. 갱신은 하지 않는다."""
        self.loss(x, t)  # forward: 각 계층이 backward에 필요한 값을 저장

        dout = self.lastLayer.backward(1)
        for layer in reversed(list(self.layers.values())):
            dout = layer.backward(dout)

        return {
            "W1": self.layers["Affine1"].dW, "b1": self.layers["Affine1"].db,
            "W2": self.layers["Affine2"].dW, "b2": self.layers["Affine2"].db,
        }


class MultiLayerNet:
    """은닉층 개수를 바꿀 수 있는 신경망 (실험 4: 선형 / 너비 / 깊이 비교).

    hidden_sizes=[]        -> Affine -> SoftmaxWithLoss              (은닉층 없음 = 선형 softmax 회귀)
    hidden_sizes=[100]     -> TwoLayerNet과 같은 구조 (같은 시드면 초기 가중치까지 같다)
    hidden_sizes=[100,100] -> Affine -> ReLU -> Affine -> ReLU -> Affine -> SoftmaxWithLoss

    참고: 교재 common/multi_layer_net.py (계층을 반복문으로 쌓는 방식).
    교재와 다른 점: 난수는 default_rng(seed)로, W1, W2, ... 순서로 뽑는다 (TwoLayerNet과 같은 순서).
    He 초기화는 모든 층에 std = sqrt(2/n_in). 선형 모델의 W1도 같은 규칙을 쓴다.
    """

    def __init__(self, input_size, hidden_sizes=(100,), output_size=6, init="he", weight_std=0.01, seed=0):
        rng = np.random.default_rng(seed)
        self.hidden_sizes = list(hidden_sizes)
        sizes = [input_size] + self.hidden_sizes + [output_size]
        self.n_affine = len(sizes) - 1
        self.params = {}
        for i in range(1, self.n_affine + 1):
            n_in, n_out = sizes[i - 1], sizes[i]
            if init == "he":
                std = np.sqrt(2.0 / n_in)
            elif init == "std":
                std = weight_std
            else:
                raise ValueError(f"init은 'he' 또는 'std': {init!r}")
            self.params[f"W{i}"] = std * rng.standard_normal((n_in, n_out))
            self.params[f"b{i}"] = np.zeros(n_out)
        self._build_layers()

    @property
    def param_keys(self):
        return tuple(k for i in range(1, self.n_affine + 1) for k in (f"W{i}", f"b{i}"))

    def _build_layers(self):
        """TwoLayerNet._build_layers와 같은 이유로, params를 새 배열로 바꾸면 다시 호출한다."""
        self.layers = OrderedDict()
        for i in range(1, self.n_affine + 1):
            self.layers[f"Affine{i}"] = Affine(self.params[f"W{i}"], self.params[f"b{i}"])
            if i < self.n_affine:
                self.layers[f"Relu{i}"] = Relu()
        self.lastLayer = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def hiddens(self, x):
        """은닉층 출력 목록 [H1, H2, ...]. Hk = ReLU(H(k-1) Wk + bk). 선형 모델이면 빈 목록."""
        out = []
        for i in range(1, self.n_affine):
            x = self.layers[f"Relu{i}"].forward(self.layers[f"Affine{i}"].forward(x))
            out.append(x)
        return out

    def hidden(self, x):
        """첫 은닉층 H1 (TwoLayerNet.hidden과 같은 뜻)."""
        return self.hiddens(x)[0]

    def loss(self, x, t):
        return self.lastLayer.forward(self.predict(x), t)

    def accuracy(self, x, t):
        y = np.argmax(self.predict(x), axis=1)
        if t.ndim != 1:
            t = np.argmax(t, axis=1)
        return np.sum(y == t) / float(x.shape[0])

    def gradient(self, x, t):
        self.loss(x, t)
        dout = self.lastLayer.backward(1)
        for layer in reversed(list(self.layers.values())):
            dout = layer.backward(dout)
        grads = {}
        for i in range(1, self.n_affine + 1):
            grads[f"W{i}"] = self.layers[f"Affine{i}"].dW
            grads[f"b{i}"] = self.layers[f"Affine{i}"].db
        return grads


def param_keys(net):
    """TwoLayerNet이면 PARAM_KEYS, MultiLayerNet이면 W1, b1, ..., Wk, bk."""
    return net.param_keys if hasattr(net, "param_keys") else PARAM_KEYS


def save_model(path, net, config):
    """가중치 + 설정을 한 파일에 저장한다.

    config: 최소한 channels(채널 이름 목록), hidden_size, lr. 그 밖의 설정(init, epochs, seed 등)도 같이 넣는다.
    MultiLayerNet은 W1, b1, ..., Wk, bk를 모두 저장한다.
    """
    for key in ("channels", "hidden_size", "lr"):
        if key not in config:
            raise ValueError(f"config에 {key!r}가 없음 (shared/README.md 약속)")
    keys = param_keys(net)
    np.savez(path, **{k: net.params[k] for k in keys}, **{k: np.asarray(v) for k, v in config.items()})


def load_model(path):
    """save_model로 저장한 파일 -> (net, config).

    W1, W2만 있으면 TwoLayerNet (기존 shared/weights.npz 등 그대로 동작).
    W가 1개(선형) 또는 3개 이상이면 MultiLayerNet.
    """
    d = np.load(path)
    n_affine = sum(1 for k in d.files if k.startswith("W") and k[1:].isdigit())
    keys = tuple(k for i in range(1, n_affine + 1) for k in (f"W{i}", f"b{i}"))
    if n_affine == 2:
        W1, W2 = d["W1"], d["W2"]
        net = TwoLayerNet(input_size=W1.shape[0], hidden_size=W1.shape[1], output_size=W2.shape[1])
    else:
        Ws = [d[f"W{i}"] for i in range(1, n_affine + 1)]
        net = MultiLayerNet(input_size=Ws[0].shape[0], hidden_sizes=[W.shape[1] for W in Ws[:-1]],
                            output_size=Ws[-1].shape[1])
    for key in keys:
        net.params[key] = d[key].astype(np.float64)
    net._build_layers()  # params를 새 배열로 바꿨으므로 계층을 다시 연결
    config = {k: (d[k].tolist() if d[k].ndim else d[k].item()) for k in d.files if k not in keys}
    return net, config
