"""NGÀY 5 (thí nghiệm) - VÌ SAO CẦN CONV: cùng 4 hình 8 điểm đó, đặt ở chỗ ngẫu nhiên trong tín hiệu 32 điểm."""
import numpy as np
from ngay01_du_lieu import hinh_goc, chuan_hoa
from ngay02_hoc import mat_mat, fc_xuoi, fc_nguoc, do_dung
from ngay05_huan_luyen import huan_luyen, danh_gia

DAI = 32


def tap_dai(n, seed):
    """Đặt hình (đã trừ trung bình) vào vị trí ngẫu nhiên của nền nhiễu dài 32 điểm."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(4), n // 4)
    s = np.concatenate([hinh_goc(k, rng, n // 4) for k in range(4)])
    s = s - s.mean(axis=1, keepdims=True)
    vi_tri = rng.integers(0, DAI - 8 + 1, size=n)
    A = rng.uniform(0.5, 1.5, size=n)
    X = np.zeros((n, DAI))
    for i in range(n):
        X[i, vi_tri[i]:vi_tri[i] + 8] = A[i] * s[i]
    X += rng.normal(0, 0.15, size=X.shape)
    tt = rng.permutation(n)
    return chuan_hoa(X[tt]), y[tt]


if __name__ == "__main__":
    D = {"train": tap_dai(4000, 1), "val": tap_dai(1000, 2), "test": tap_dai(2000, 3)}
    X, y = D["train"]
    W, b = np.zeros((4, DAI)), np.zeros(4)
    xao = np.random.default_rng(0)
    for ep in range(60):
        tt = xao.permutation(len(y))
        for s in range(0, len(y), 64):
            j = tt[s:s + 64]
            _, dZ = mat_mat(fc_xuoi(X[j], W, b), y[j])
            _, dW, db = fc_nguoc(dZ, X[j], W)
            W -= 0.1 * dW
            b -= 0.1 * db
    print(f"FC 32->4 ({W.size + 4} tham số): test {do_dung(fc_xuoi(D['test'][0], W, b), D['test'][1]):.2f}%")
    ds = [huan_luyen(D, s) for s in range(8)]
    P = max(ds, key=lambda p: danh_gia(p, D["val"]))
    print(f"CNN      ( 29 tham số): test {danh_gia(P, D['test']):.2f}%   (tốt nhất theo val trong 8 seed)")
