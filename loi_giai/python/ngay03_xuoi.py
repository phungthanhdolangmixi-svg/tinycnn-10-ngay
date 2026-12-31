"""NGÀY 3 - LƯỢT XUÔI CỦA CNN: conv nhiều kênh, ReLU, maxpool, GAP, FC."""
import numpy as np
from ngay01_du_lieu import L, LOP, nap
from ngay02_hoc import fc_xuoi

C0 = 2                                                 # 2 kênh vào: nhịp, và nhịp trừ nhịp nền
C1, K1 = 4, 5                                          # Conv1: 4 kênh ra, kernel dài 5
C2, K2 = 8, 5                                          # Conv2: 8 kênh ra, kernel dài 5


def conv_lap(X, W, b):
    """Conv1D viết bằng vòng lặp, giống hệt cách phần cứng sẽ làm.
    X (N, Cin, L), W (Cout, Cin, K), b (Cout,)  ->  O (N, Cout, L-K+1)"""
    N, Cin, Lv = X.shape
    Cout, _, K = W.shape
    Lout = Lv - K + 1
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
    S = cua_so(X, W.shape[2])                          # (N, Cin, Lout, K)
    O = np.tensordot(S, W, axes=([1, 3], [1, 2]))      # cộng dồn theo c và k -> (N, Lout, Cout)
    return O.transpose(0, 2, 1) + b[None, :, None]


def relu(X):
    return np.maximum(0, X)


def maxpool(X):
    """MaxPool cửa sổ 2, bước 2: (N, C, L) -> (N, C, L/2)."""
    N, C, Lv = X.shape
    return X.reshape(N, C, Lv // 2, 2).max(axis=3)


def gap(X):
    """Global Average Pooling: (N, C, L) -> (N, C)."""
    return X.mean(axis=2)


def khoi_tao(seed):
    """234 tham số ban đầu: W ngẫu nhiên N(0, 2/fan_in), bias bằng 0."""
    rng = np.random.default_rng(seed)
    P = {}
    P["W1"] = rng.normal(0, np.sqrt(2 / (C0 * K1)), size=(C1, C0, K1))
    P["b1"] = np.zeros(C1)
    P["W2"] = rng.normal(0, np.sqrt(2 / (C1 * K2)), size=(C2, C1, K2))
    P["b2"] = np.zeros(C2)
    P["W3"] = rng.normal(0, np.sqrt(2 / (C2 + 2)), size=(2, C2 + 2))    # 8 đặc trưng GAP + 2 đặc trưng RR
    P["b3"] = np.zeros(2)
    return {k: v.astype(np.float32) for k, v in P.items()}


def xuoi(P, X):
    """Lượt xuôi cả mạng. X (N, 66) -> điểm Z (N, 2) và mọi giá trị trung gian M."""
    M = {}
    M["x"] = X[:, :C0 * L].reshape(len(X), C0, L)      # (N, 2, 32)
    M["p1"] = conv(M["x"], P["W1"], P["b1"])           # (N, 4, 28)
    M["r1"] = relu(M["p1"])
    M["a1"] = maxpool(M["r1"])                         # (N, 4, 14)
    M["p2"] = conv(M["a1"], P["W2"], P["b2"])          # (N, 8, 10)
    M["a2"] = relu(M["p2"])
    M["g"] = np.concatenate([gap(M["a2"]), X[:, C0 * L:]], axis=1)    # (N, 8 + 2)
    Z = fc_xuoi(M["g"], P["W3"], P["b3"])              # (N, 2)
    return Z, M


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True, floatmode="fixed", sign="+", linewidth=120)
    D = nap()
    X, y, bn = D["train"]
    print("--- 1. Kernel [-1, -1, 0, +1, +1] đo độ dốc, trên một nhịp thường và một nhịp V của bản ghi 208")
    W, b = np.array([[[-1.0, -1.0, 0.0, 1.0, 1.0]]]), np.zeros(1)
    for k in (0, 1):
        x = X[(bn == 208) & (y == k)][2][:L]
        print(f"{LOP[k]:<8} dốc tại điểm 6..17: {conv_lap(x[None, None], W, b)[0, 0, 6:18]}")
    print("--- 2. conv_lap và conv cho cùng kết quả?")
    rng = np.random.default_rng(0)
    A, WA, bA = rng.normal(size=(5, 4, 14)), rng.normal(size=(8, 4, 5)), rng.normal(size=8)
    print(f"lệch lớn nhất: {np.abs(conv_lap(A, WA, bA) - conv(A, WA, bA)).max():.1e}  (chỉ là sai số làm tròn)")
    print("--- 3. Dịch đầu vào thì sao?  (xung ở vị trí 10, 12, 14)")
    for p in (10, 12, 14):
        x = np.maximum(0, 1 - np.abs(np.arange(L) - p) / 2)[None, None]
        r = relu(conv(x, np.array([[[-1.0, 0.0, 2.0, 0.0, -1.0]]]), b))
        print(f"xung {p}: ô lớn nhất sau maxpool ở vị trí {maxpool(r)[0, 0].argmax():>2},  GAP {gap(r)[0, 0]:.4f}")
    print("--- 4. Kích thước từng tầng")
    P = khoi_tao(0)
    Z, M = xuoi(P, X[:1])
    for ten in ("x", "p1", "a1", "p2", "a2", "g"):
        print(f"{ten:<3}{M[ten].shape}")
    print("Z ", Z.shape, Z[0])
    print("--- 5. Số tham số và số phép nhân-cộng (MAC)")
    print("tham số:", {k: v.size for k, v in P.items()}, " tổng", sum(v.size for v in P.values()))
    mac = [C1 * 28 * C0 * K1, C2 * 10 * C1 * K2, 2 * (C2 + 2)]
    print(f"MAC: Conv1 4*28*2*5 = {mac[0]}   Conv2 8*10*4*5 = {mac[1]}   FC 2*10 = {mac[2]}   tổng {sum(mac)}")
