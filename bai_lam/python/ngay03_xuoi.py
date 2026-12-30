"""NGÀY 3 - LƯỢT XUÔI CỦA CNN: conv, ReLU, maxpool, GAP, FC."""
import numpy as np
from ngay01_du_lieu import LOP, nap
from ngay02_hoc import fc_xuoi


def conv_lap(X, W, b):
    """Conv1D viết bằng vòng lặp, giống hệt cách phần cứng sẽ làm.
    X (N, Cin, L), W (Cout, Cin, K), b (Cout,)  ->  O (N, Cout, L-K+1)"""
    # TODO: 5 vòng lặp: mẫu n, kênh ra o, vị trí i, kênh vào c, điểm k; acc bắt đầu bằng b[o]
    raise NotImplementedError


def cua_so(X, K):
    """Cắt X (N, C, L) thành mọi cửa sổ dài K  ->  (N, C, L-K+1, K)."""
    # TODO: bảng chỉ số idx[i, k] = i + k, rồi lấy X[:, :, idx]
    raise NotImplementedError


def conv(X, W, b):
    """Conv1D nhanh: cùng kết quả với conv_lap, không vòng lặp Python."""
    # TODO: einsum trên cửa sổ: cộng theo c và k, giữ lại n, o, i; rồi cộng bias theo kênh
    raise NotImplementedError


def relu(X):
    # TODO: giữ số dương, số âm thành 0
    raise NotImplementedError


def maxpool(X):
    """MaxPool cửa sổ 2, bước 2: (N, C, L) -> (N, C, L/2)."""
    # TODO: gập L thành (L/2, 2) rồi lấy max theo trục cuối
    raise NotImplementedError


def gap(X):
    """Global Average Pooling: (N, C, L) -> (N, C)."""
    # TODO: trung bình theo trục vị trí
    raise NotImplementedError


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
    # TODO: x -> p1 = conv -> r1 = relu -> a1 = maxpool -> p2 = conv -> a2 = relu -> g = gap -> Z = fc
    raise NotImplementedError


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
