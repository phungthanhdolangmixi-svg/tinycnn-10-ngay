"""NGÀY 4 - LAN TRUYỀN NGƯỢC: tính dL/dW cho cả 234 tham số, kiểm bằng sai phân."""
import numpy as np
from ngay01_du_lieu import nap
from ngay02_hoc import mat_mat, fc_nguoc, dao_ham_so, lay_lo
from ngay03_xuoi import C2, conv, cua_so, khoi_tao, xuoi


def relu_nguoc(dO, X):
    """X là đầu vào của ReLU ở lượt xuôi."""
    return dO * (X > 0)


def maxpool_nguoc(dO, X):
    """X là đầu vào của maxpool. Gradient chỉ về phần tử thắng trong mỗi cặp."""
    N, C, Lv = X.shape
    cap = X.reshape(N, C, Lv // 2, 2)
    thang = cap.argmax(axis=3)
    d = np.zeros_like(cap)
    np.put_along_axis(d, thang[..., None], dO[..., None], axis=3)
    return d.reshape(N, C, Lv)


def gap_nguoc(dO, X):
    """GAP là trung bình của L số nên mỗi số nhận 1/L gradient."""
    Lv = X.shape[2]
    return np.repeat(dO[:, :, None] / Lv, Lv, axis=2)


def conv_nguoc(dO, X, W):
    """Từ dL/dO (N, Cout, Lout) suy ra dL/dX, dL/dW, dL/db."""
    K = W.shape[2]
    Lout = dO.shape[2]
    S = cua_so(X, K)
    dW = np.tensordot(dO, S, axes=([0, 2], [0, 2]))    # cộng dồn theo mẫu n và vị trí i
    db = dO.sum(axis=(0, 2))
    dX = np.zeros_like(X)
    for k in range(K):
        dX[:, :, k:k + Lout] += np.einsum("noi,oc->nci", dO, W[:, :, k], optimize=True)
    return dX, dW, db


def nguoc(P, M, dZ):
    """Đi ngược lại đúng thứ tự của hàm xuoi(). Trả về G cùng tên khóa với P."""
    G = {}
    d, G["W3"], G["b3"] = fc_nguoc(dZ, M["g"], P["W3"])
    d = d[:, :C2]                                      # 2 cột RR là đầu vào, không cần gradient
    d = gap_nguoc(d, M["a2"])
    d = relu_nguoc(d, M["p2"])
    d, G["W2"], G["b2"] = conv_nguoc(d, M["a1"], P["W2"])
    d = maxpool_nguoc(d, M["r1"])
    d = relu_nguoc(d, M["p1"])
    _, G["W1"], G["b1"] = conv_nguoc(d, M["x"], P["W1"])
    return G


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, floatmode="fixed", sign="+", linewidth=110)
    print("--- 1. Conv ngược tính tay: x = [1,2,3,4], w = [1,-1], L = tổng(o * [1,0,2])")
    X = np.array([[[1.0, 2.0, 3.0, 4.0]]])
    W = np.array([[[1.0, -1.0]]])
    he_so = np.array([[[1.0, 0.0, 2.0]]])
    print("o    =", conv(X, W, np.zeros(1))[0, 0])
    dX, dW, db = conv_nguoc(he_so, X, W)
    print("dW   =", dW[0, 0], " (1*1+0*2+2*3 = 7 ; 1*2+0*3+2*4 = 10)")
    print("db   =", db, " dX =", dX[0, 0])
    print("--- 2. Kiểm gradient cả 234 tham số trên 64 nhịp")
    Xtr, ytr, _ = nap()["train"]
    j = lay_lo(ytr, np.random.default_rng(0), 48, 16)
    X, y = Xtr[j].astype(np.float64), ytr[j]
    P = {k: v.astype(np.float64) for k, v in khoi_tao(0).items()}
    for ten in ("b1", "b2", "b3"):                      # bias khác 0 để không ô nào nằm đúng mép 0 của ReLU
        P[ten] += 0.1
    Z, M = xuoi(P, X)
    loss, dZ = mat_mat(Z, y)
    G = nguoc(P, M, dZ)
    print(f"loss = {loss:.4f}")
    for ten in P:
        so = dao_ham_so(lambda: mat_mat(xuoi(P, X)[0], y)[0], P[ten])
        lech = np.abs(G[ten] - so).max() / (np.abs(so).max() + 1e-12)
        print(f"{ten}: {P[ten].size:>3} tham số, lệch tương đối {lech:.1e}  {'ĐÚNG' if lech < 1e-5 else 'SAI'}")
    print("--- 3. Cố tình làm sai: quên cổng ReLU ở Conv1")
    d = relu_nguoc(gap_nguoc(fc_nguoc(dZ, M["g"], P["W3"])[0][:, :C2], M["a2"]), M["p2"])
    d = maxpool_nguoc(conv_nguoc(d, M["a1"], P["W2"])[0], M["r1"])
    sai = conv_nguoc(d, M["x"], P["W1"])[1]
    print("dW1[0, 0] đúng       =", G["W1"][0, 0])
    print("dW1[0, 0] quên cổng  =", sai[0, 0], " <- không báo lỗi, chỉ gradient check phát hiện")
