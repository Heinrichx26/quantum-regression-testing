import numpy as np


def haar_unitary(n, rng=None):
    """
    使用 Mezzadri 算法生成 Haar 随机酉矩阵（n x n）。
    rng: 如果提供则使用 numpy.random.Generator 实例。
    """
    if rng is None:
        Z = (np.random.randn(n, n) + 1j * np.random.randn(n, n)) / np.sqrt(2.0)
    else:
        Z = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(
            2.0
        )
    # QR 分解
    Q, R = np.linalg.qr(Z)
    # 调整相位，使 R 的对角元素模为 1
    d = np.diag(R)
    ph = d / np.abs(d)
    Q = Q * ph.conj()
    return Q
