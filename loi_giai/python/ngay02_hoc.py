"""NGÀY 2 - MÁY HỌC NHƯ THẾ NÀO: neuron, softmax, cross-entropy, gradient descent.
Kết quả: bộ phân loại tuyến tính FC 8 -> 4 tự học."""
import numpy as np
from ngay01_du_lieu import LOP, nap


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
    loss = -np.log(P[np.arange(N), y]).mean()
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


def do_dung(Z, y):
    """Phần trăm mẫu mà điểm cao nhất rơi đúng lớp."""
    return 100 * (Z.argmax(axis=1) == y).mean()


def hoc_tuyen_tinh(D, eta=0.5, batch=64, epochs=60, in_ra=True):
    """Gradient descent theo mini-batch cho FC 8 -> 4."""
    rng = np.random.default_rng(0)
    rng.normal(size=(4, 8))                             # bỏ 32 số đầu để khớp Ngày 5 bản cũ
    W = rng.normal(0.0, np.sqrt(1 / 8), size=(4, 8))
    b = np.zeros(4)
    xao = np.random.default_rng(1)
    Xtr, ytr = D["train"]
    Xva, yva = D["val"]
    for ep in range(epochs + 1):
        if ep > 0:
            thu_tu = xao.permutation(len(ytr))
            for s in range(0, len(ytr), batch):
                j = thu_tu[s:s + batch]
                Z = fc_xuoi(Xtr[j], W, b)
                loss, dZ = mat_mat(Z, ytr[j])
                _, dW, db = fc_nguoc(dZ, Xtr[j], W)
                W -= eta * dW
                b -= eta * db
        if in_ra and ep in (0, 1, 2, 5, 20, 60):
            Zt, Zv = fc_xuoi(Xtr, W, b), fc_xuoi(Xva, W, b)
            print(f"epoch {ep:>2}: loss train {mat_mat(Zt, ytr)[0]:.4f}  val {mat_mat(Zv, yva)[0]:.4f}"
                  f"   đúng train {do_dung(Zt, ytr):.2f}%  val {do_dung(Zv, yva):.2f}%")
    return W, b


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, floatmode="fixed", sign="+")
    D = nap()
    Xtr, ytr = D["train"]
    print("--- Một neuron, tính từng nhịp cộng dồn")
    x = Xtr[ytr == 0][0]
    w = np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])
    acc = 0.1
    for t in range(8):
        acc += w[t] * x[t]
        print(f"t={t}: acc += {w[t]:+.1f} * {x[t]:+.4f}  ->  {acc:+.4f}")
    print("--- Softmax và cross-entropy với một mẫu, lớp đúng là 2")
    Z = np.array([[2.0, 1.0, 0.1, -1.0]])
    loss, dZ = mat_mat(Z, np.array([2]))
    print("điểm z     ", Z[0])
    print("xác suất p ", softmax(Z)[0])
    print(f"L = -log p[2] = {loss:.4f}   (đoán bừa 4 lớp: ln 4 = {np.log(4):.4f})")
    print("dL/dz      ", dZ[0], " = p - [0 0 1 0]")
    print("--- Kiểm gradient trên 200 mẫu")
    rng = np.random.default_rng(0)
    W, b = rng.normal(0, 0.35, size=(4, 8)), np.zeros(4)
    X2, y2 = Xtr[:200], ytr[:200]
    _, dZ = mat_mat(fc_xuoi(X2, W, b), y2)
    dW = fc_nguoc(dZ, X2, W)[1]
    so = dao_ham_so(lambda: mat_mat(fc_xuoi(X2, W, b), y2)[0], W)
    print(f"lệch tương đối giữa công thức và sai phân: {np.abs(dW - so).max() / np.abs(so).max():.1e}")
    print("--- Huấn luyện")
    W, b = hoc_tuyen_tinh(D)
    print("--- Trọng số học được (mỗi hàng là khuôn của một lớp)")
    for k in range(4):
        print(f"{LOP[k]:<11} {W[k]}  b {b[k]:+.3f}")
