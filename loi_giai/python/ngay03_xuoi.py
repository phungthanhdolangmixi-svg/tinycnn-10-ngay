"""NGÀY 3 - LƯỢT XUÔI CỦA CNN: conv, ReLU, maxpool, GAP, FC."""
import numpy as np
from ngay01_du_lieu import LOP, nap
from ngay02_hoc import fc_xuoi


def conv_lap(X, W, b):
    """Conv1D viết bằng vòng lặp, giống hệt cách phần cứng sẽ làm.
    X (N, Cin, L), W (Cout, Cin, K), b (Cout,)  ->  O (N, Cout, L-K+1)"""
    N, Cin, L = X.shape
    Cout, _, K = W.shape
    Lout = L - K + 1
    O = np.zeros((N, Cout, Lout))
    for n in range(N):
        for o in range(Cout):
            for i in range(Lout):
                acc = b[o]
                for c in range(Cin):
                    for k in range(K):
                        acc += W[o, c, k] * X[n, c, i + k]
                O[n, o, i] = acc
    return O


def cua_so(X, K):
    """Cắt X (N, C, L) thành mọi cửa sổ dài K  ->  (N, C, L-K+1, K)."""
    Lout = X.shape[2] - K + 1
    idx = np.arange(Lout)[:, None] + np.arange(K)[None, :]
    return X[:, :, idx]


def conv(X, W, b):
    """Conv1D nhanh: cùng kết quả với conv_lap, không vòng lặp Python."""
    S = cua_so(X, W.shape[2])
    return np.einsum("ncik,ock->noi", S, W) + b[None, :, None]


def relu(X):
    return np.maximum(0.0, X)


def maxpool(X):
    """MaxPool cửa sổ 2, bước 2: (N, C, L) -> (N, C, L/2)."""
    N, C, L = X.shape
    return X.reshape(N, C, L // 2, 2).max(axis=3)


def gap(X):
    """Global Average Pooling: (N, C, L) -> (N, C)."""
    return X.mean(axis=2)


def khoi_tao(seed):
    """29 tham số ban đầu: W ngẫu nhiên N(0, 2/fan_in), bias bằng 0."""
    rng = np.random.default_rng(seed)
    P = {}
    P["W1"] = rng.normal(0, np.sqrt(2 / 3), size=(1, 1, 3))     # Conv1: 1 kênh ra, 1 kênh vào, K=3
    P["b1"] = np.zeros(1)
    P["W2"] = rng.normal(0, np.sqrt(2 / 2), size=(3, 1, 2))     # Conv2: 3 kênh ra, 1 kênh vào, K=2
    P["b2"] = np.zeros(3)
    P["W3"] = rng.normal(0, np.sqrt(2 / 3), size=(4, 3))        # FC: 4 lớp, 3 đặc trưng
    P["b3"] = np.zeros(4)
    return P


def xuoi(P, X):
    """Lượt xuôi cả mạng. X (N, 8) -> điểm Z (N, 4) và mọi giá trị trung gian M."""
    M = {}
    M["x"] = X[:, None, :]
    M["p1"] = conv(M["x"], P["W1"], P["b1"])
    M["r1"] = relu(M["p1"])
    M["a1"] = maxpool(M["r1"])
    M["p2"] = conv(M["a1"], P["W2"], P["b2"])
    M["a2"] = relu(M["p2"])
    M["g"] = gap(M["a2"])
    Z = fc_xuoi(M["g"], P["W3"], P["b3"])
    return Z, M


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, floatmode="fixed", sign="+")
    D = nap()
    Xtr, ytr = D["train"]
    print("--- 1. Kernel [-1, 0, +1] đo độ dốc tại từng vị trí")
    W, b = np.array([[[-1.0, 0.0, 1.0]]]), np.zeros(1)
    for k in range(4):
        x = Xtr[ytr == k][0]
        print(f"{LOP[k]:<11} {conv_lap(x[None, None], W, b)[0, 0]}")
    print("--- 2. conv_lap và conv cho cùng kết quả?")
    rng = np.random.default_rng(0)
    A, WA, bA = rng.normal(size=(5, 2, 9)), rng.normal(size=(3, 2, 4)), rng.normal(size=3)
    print(f"lệch lớn nhất: {np.abs(conv_lap(A, WA, bA) - conv(A, WA, bA)).max():.1e}  (chỉ là sai số làm tròn của float64)")
    print("--- 3. Dịch đầu vào thì sao?  (đỉnh ở vị trí 2, 3, 4)")
    for p in (2, 3, 4):
        x = np.maximum(0, 1 - np.abs(np.arange(8) - p) / 2)[None, None]
        r = relu(conv(x, np.array([[[-1.0, 2.0, -1.0]]]), b))
        print(f"đỉnh {p}: sau conv+ReLU {r[0, 0]}   maxpool {maxpool(r)[0, 0]}   GAP {gap(r)[0, 0]:.3f}")
    print("--- 4. Lượt xuôi một mẫu qua cả mạng (trọng số ngẫu nhiên, seed 6)")
    P = khoi_tao(6)
    Z, M = xuoi(P, Xtr[:1])
    for ten in ("x", "p1", "r1", "a1", "p2", "a2", "g"):
        print(f"{ten:<3}{str(M[ten].shape):<11}", " | ".join(str(h) for h in M[ten][0].reshape(-1, M[ten].shape[-1])))
    print(f"{'Z':<3}{str(Z.shape):<11}", Z[0], " nhãn thật", ytr[0])
    print("--- 5. Số tham số và số phép nhân-cộng (MAC)")
    print("tham số:", {k: v.size for k, v in P.items()}, " tổng", sum(v.size for v in P.values()))
    print("MAC: Conv1 1*6*1*3 =", 18, "  Conv2 3*2*1*2 =", 12, "  FC 4*3 =", 12, "  tổng", 18 + 12 + 12)
