"""NGÀY 2 - MÁY HỌC NHƯ THẾ NÀO: neuron, softmax, cross-entropy, gradient descent.
Kết quả: bộ phân loại tuyến tính FC 66 -> 2 tự học trên nhịp tim thật."""
import numpy as np
from ngay01_du_lieu import LOP, nap, bang_diem


def fc_xuoi(X, W, b):
    """X (N, D), W (C, D), b (C,)  ->  Z (N, C). Mỗi hàng của W là một neuron."""
    return X @ W.T + b


def softmax(Z):
    """Điểm số (N, C) -> xác suất (N, C), mỗi hàng cộng lại bằng 1."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def mat_mat(Z, y):
    """Cross-entropy trung bình và đạo hàm dL/dZ = (P - onehot) / N."""
    N = len(y)
    P = softmax(Z)
    loss = -np.log(P[np.arange(N), y] + 1e-12).mean()
    dZ = P.copy()
    dZ[np.arange(N), y] -= 1
    return loss, dZ / N


def fc_nguoc(dZ, X, W):
    """Từ dL/dZ suy ra dL/dX, dL/dW, dL/db."""
    dX = dZ @ W
    dW = dZ.T @ X
    db = dZ.sum(axis=0)
    return dX, dW, db


def dao_ham_so(f, W, eps=1e-6):
    """Đạo hàm bằng sai phân: nhích từng phần tử của W lên/xuống eps rồi đo f."""
    G = np.zeros_like(W)
    for i in np.ndindex(W.shape):
        cu = W[i]
        W[i] = cu + eps
        tren = f()
        W[i] = cu - eps
        duoi = f()
        W[i] = cu
        G[i] = (tren - duoi) / (2 * eps)
    return G


def lay_lo(y, rng, n0=116, n1=12):
    """Chọn chỉ số của một lô: n0 nhịp không V và n1 nhịp V, bốc ngẫu nhiên."""
    j0 = rng.choice(np.flatnonzero(y == 0), n0)
    j1 = rng.choice(np.flatnonzero(y == 1), n1)
    return np.concatenate([j0, j1])


def hoc_tuyen_tinh(D, eta=0.05, buoc=3000, in_ra=True):
    """Gradient descent theo lô cho FC 66 -> 2."""
    rng = np.random.default_rng(0)
    X, y, _ = D["train"]
    W = rng.normal(0.0, np.sqrt(1 / X.shape[1]), size=(2, X.shape[1])).astype(X.dtype)
    b = np.zeros(2, X.dtype)
    for t in range(buoc + 1):
        if in_ra and t in (0, 100, 500, 1000, 3000):
            Zv = fc_xuoi(D["val"][0], W, b)
            _, se, pp, f1 = bang_diem(D["val"][1], Zv.argmax(axis=1))
            print(f"bước {t:>4}: loss val {mat_mat(Zv, D['val'][1])[0]:.4f}   Se {se:5.2f}%   +P {pp:5.2f}%   F1 {f1:5.2f}%")
        j = lay_lo(y, rng)
        _, dZ = mat_mat(fc_xuoi(X[j], W, b), y[j])
        _, dW, db = fc_nguoc(dZ, X[j], W)
        W -= eta * dW
        b -= eta * db
    return W, b


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, floatmode="fixed", sign="+", linewidth=110)
    D = nap()
    X, y, bn = D["train"]
    print("--- 1. Một neuron, cộng dồn quanh đỉnh R của một nhịp V (bản ghi 208)")
    x = X[(bn == 208) & (y == 1)][2]
    w = np.array([-0.5, -0.5, 0.5, 1.0, 0.5, -0.5, -0.5])
    acc = 0.1
    for k in range(7):
        acc += w[k] * x[9 + k]
        print(f"điểm {9 + k:>2}: acc += {w[k]:+.1f} * {x[9 + k]:+.4f}  ->  {acc:+.4f}")
    print("--- 2. Softmax và cross-entropy với một nhịp, lớp đúng là V")
    Z = np.array([[1.5, 0.3]])
    loss, dZ = mat_mat(Z, np.array([1]))
    print("điểm z     ", Z[0])
    print("xác suất p ", softmax(Z)[0])
    print(f"L = -log p[1] = {loss:.4f}   (đoán bừa 2 lớp: ln 2 = {np.log(2):.4f})")
    print("dL/dz      ", dZ[0], " = p - [0 1]")
    print("--- 3. Kiểm gradient trên 200 nhịp")
    rng = np.random.default_rng(0)
    W, b = rng.normal(0, 0.2, size=(2, 66)), np.zeros(2)
    j = lay_lo(y, rng, 150, 50)
    X2, y2 = X[j].astype(np.float64), y[j]
    _, dZ = mat_mat(fc_xuoi(X2, W, b), y2)
    dW = fc_nguoc(dZ, X2, W)[1]
    so = dao_ham_so(lambda: mat_mat(fc_xuoi(X2, W, b), y2)[0], W)
    print(f"lệch tương đối giữa công thức và sai phân: {np.abs(dW - so).max() / np.abs(so).max():.1e}")
    print("--- 4. Huấn luyện FC 66 -> 2 (134 tham số)")
    W, b = hoc_tuyen_tinh(D)
    print("--- 5. Trọng số ứng với RR trước, RR sau")
    for k in range(2):
        print(f"{LOP[k]:<8} {W[k, 64:]}   b {b[k]:+.3f}")
