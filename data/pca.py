"""PCA 2D 투영 (NumPy 직접 구현, 실험 3용). fit과 transform을 나눠 둔다.

- fit(H)       : 평균을 빼고 SVD -> 앞의 두 주성분 방향
- transform(H) : fit에서 구한 평균·방향으로 투영 -> (N, 2)

fit한 데이터와 다른 데이터(예: 폰 샘플)를 같은 축에 올릴 때는
UCI로 fit한 (mean, components)를 그대로 transform에 넘긴다. 폰 데이터로 다시 fit하지 않는다.

사용 예 (레포 루트에서):
    import sys; sys.path.insert(0, "data")
    from pca import fit, transform
    mean, comps = fit(H_uci)               # H_uci: (N, D), 예: 은닉 출력 (N, 100)
    Z_uci = transform(H_uci, mean, comps)  # (N, 2)
    Z_phone = transform(H_phone, mean, comps)

확인: python data/pca.py
"""
import numpy as np

N_COMPONENTS = 2


def fit(H, n_components=N_COMPONENTS):
    """H: (N, D) -> (mean (D,), components (n_components, D)).

    components의 각 행은 단위벡터이고, 분산이 큰 방향부터 놓인다.
    SVD 부호는 임의라서, 각 성분에서 절댓값이 가장 큰 원소가 양수가 되게 맞춘다 (실행마다 그림이 뒤집히지 않게).
    """
    H = np.asarray(H, dtype=np.float64)
    if H.ndim != 2:
        raise ValueError(f"H는 (N, D)여야 함: shape={H.shape}")
    mean = H.mean(axis=0)
    _, _, Vt = np.linalg.svd(H - mean, full_matrices=False)
    comps = Vt[:n_components]
    sign = np.sign(comps[np.arange(len(comps)), np.argmax(np.abs(comps), axis=1)])
    return mean, comps * sign[:, None]


def transform(H, mean, components):
    """(N, D) -> (N, n_components): (H - mean) @ components.T"""
    H = np.asarray(H, dtype=np.float64)
    if H.shape[-1] != mean.shape[0]:
        raise ValueError(f"H 차원 {H.shape[-1]} != fit 차원 {mean.shape[0]}")
    return (H - mean) @ components.T


def explained_ratio(H, mean, components):
    """각 성분이 설명하는 분산 비율 (그림 축 이름에 쓴다)."""
    Hc = np.asarray(H, dtype=np.float64) - mean
    return transform(H, mean, components).var(axis=0) / Hc.var(axis=0).sum()


def _self_check():
    rng = np.random.default_rng(0)
    # 방향마다 분산이 다른 난수 데이터 (D=5)
    H = rng.standard_normal((500, 5)) @ np.diag([5.0, 3.0, 1.0, 0.5, 0.1]) @ np.linalg.qr(rng.standard_normal((5, 5)))[0]
    H += 10.0  # 평균이 0이 아니어도 되는지
    mean, comps = fit(H)
    Z = transform(H, mean, comps)

    assert comps.shape == (2, 5) and Z.shape == (500, 2)
    col_mean = np.abs(Z.mean(axis=0)).max()
    v1, v2 = Z.var(axis=0)
    # 공분산 행렬의 고유벡터(큰 값 순)와 방향 비교 (부호 제외)
    w, V = np.linalg.eigh(np.cov(H, rowvar=False))
    eig = V[:, np.argsort(w)[::-1][:2]].T
    cos = np.abs(np.sum(eig * comps, axis=1))
    print(f"열 평균 최대 |값| {col_mean:.2e} (~0)")
    print(f"분산 PC1 {v1:.3f} >= PC2 {v2:.3f}")
    print(f"공분산 고유벡터와 |cos| = {cos.round(8)} (~1)")
    print(f"설명 분산 비율 {explained_ratio(H, mean, comps).round(3)}")
    assert col_mean < 1e-10 and v1 >= v2 and np.allclose(cos, 1.0, atol=1e-8)
    # 새 데이터 투영: 한 샘플 (1, D)도 된다
    assert transform(H[:1], mean, comps).shape == (1, 2)
    print("PCA 확인 통과")


if __name__ == "__main__":
    _self_check()
