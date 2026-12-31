"""NGÀY 5 - HUẤN LUYỆN CẢ MẠNG: Adam, thử 20 seed, chọn theo val, rồi mới đo test.
Ghi ra: data/mo_hinh.npz"""
import os
import numpy as np
from ngay01_du_lieu import LOP, DATA, nap, bang_diem
from ngay02_hoc import mat_mat, lay_lo, hoc_tuyen_tinh, fc_xuoi
from ngay03_xuoi import khoi_tao, xuoi
from ngay04_nguoc import nguoc


def adam_buoc(P, G, m, v, t, eta, co=0.1):
    """Một bước Adam: sửa P tại chỗ. m, v là trung bình trượt của g và g bình phương.
    co: suy giảm trọng số, mỗi bước kéo W (không kéo bias) về 0 thêm một tỉ lệ eta * co."""
    for k in P:
        m[k] = 0.9 * m[k] + 0.1 * G[k]
        v[k] = 0.999 * v[k] + 0.001 * G[k] ** 2
        m_sua = m[k] / (1 - 0.9 ** t)
        v_sua = v[k] / (1 - 0.999 ** t)
        P[k] -= (eta * m_sua / (np.sqrt(v_sua) + 1e-8)).astype(P[k].dtype)
        if k[0] == "W":
            P[k] *= P[k].dtype.type(1 - eta * co)


def toc_do(t, buoc, eta0=0.01):
    """Tốc độ học giảm dần theo nửa chu kỳ cos, từ eta0 xuống eta0/20."""
    return eta0 * (0.525 + 0.475 * np.cos(np.pi * t / buoc))


def huan_luyen(D, seed, buoc=2500, nhat_ky=None):
    """Huấn luyện 234 tham số từ một seed, mỗi bước một lô 116 nhịp không V + 12 nhịp V."""
    P = khoi_tao(seed)
    m = {k: np.zeros_like(P[k]) for k in P}
    v = {k: np.zeros_like(P[k]) for k in P}
    rng = np.random.default_rng(1000 + seed)
    X, y = D["train"][:2]
    for t in range(1, buoc + 1):
        j = lay_lo(y, rng)
        Z, M = xuoi(P, X[j])
        loss, dZ = mat_mat(Z, y[j])
        G = nguoc(P, M, dZ)
        adam_buoc(P, G, m, v, t, toc_do(t, buoc))
        if nhat_ky is not None and t in (50, 200, 500, 1000, 2500):
            nhat_ky.append((t, loss, danh_gia(P, D["train"])[3], danh_gia(P, D["val"])[3]))
    return P


def du_doan(P, X):
    """Lớp dự đoán của mọi nhịp, tính theo khối 4096 nhịp cho đỡ tốn RAM."""
    return np.concatenate([xuoi(P, X[i:i + 4096])[0].argmax(axis=1) for i in range(0, len(X), 4096)])


def danh_gia(P, tap):
    """(ma trận nhầm lẫn, Se, +P, F1) của mạng trên một tập."""
    return bang_diem(tap[1], du_doan(P, tap[0]))


def khoang_tin_cay(y, du, bn, lan=1000):
    """Khoảng 95% của (Se, +P, F1) bằng bootstrap theo BỆNH NHÂN: bốc lại cả người, không bốc lại từng nhịp."""
    rng = np.random.default_rng(0)
    ds = np.unique(bn)
    cm = np.stack([bang_diem(y[bn == r], du[bn == r])[0] for r in ds])       # mỗi bệnh nhân một bảng 2x2
    ket = []
    for _ in range(lan):
        c = cm[rng.integers(0, len(ds), len(ds))].sum(axis=0)
        se, pp = 100 * c[1, 1] / max(c[1].sum(), 1), 100 * c[1, 1] / max(c[:, 1].sum(), 1)
        ket.append((se, pp, 2 * se * pp / max(se + pp, 1e-9)))
    return np.percentile(ket, [2.5, 97.5], axis=0)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, floatmode="fixed", sign="+", linewidth=110)
    D = nap()
    print("--- 1. Hai mươi seed, chọn theo F1 trên val")
    ket_qua = []
    for seed in range(20):
        P = huan_luyen(D, seed)
        ket_qua.append((danh_gia(P, D["val"])[3], seed, P))
    print(" ".join(f"{s}:{a:.1f}" for a, s, _ in ket_qua))
    f1 = np.array([a for a, _, _ in ket_qua])
    print(f"trung vị {np.median(f1):.2f}%   thấp nhất {f1.min():.2f}%   cao nhất {f1.max():.2f}%")
    tot, seed, P = max(ket_qua, key=lambda r: r[0])
    print(f"chọn seed {seed}: F1 val {tot:.2f}%")
    print("--- 2. Đường học của seed đã chọn")
    nk = []
    huan_luyen(D, seed, nhat_ky=nk)
    for t, loss, tr, va in nk:
        print(f"bước {t:>4}: loss của lô {loss:.4f}   F1 train {tr:.2f}%   F1 val {va:.2f}%")
    print("--- 3. Đo trên test: 22 bản ghi DS2")
    Xte, yte, bte = D["test"]
    W, b = hoc_tuyen_tinh(D, in_ra=False)
    for ten, du in (("đoán toàn 'không V'", np.zeros_like(yte)), ("FC 134 tham số", fc_xuoi(Xte, W, b).argmax(axis=1)),
                    ("CNN 234 tham số", du_doan(P, Xte))):
        cm, se, pp, f = bang_diem(yte, du)
        print(f"{ten:<20} đúng {100 * np.trace(cm) / cm.sum():.2f}%   Se {se:.2f}%   +P {pp:.2f}%   F1 {f:.2f}%")
    lo, hi = khoang_tin_cay(yte, du, bte)
    print(f"khoảng 95% của CNN   Se {lo[0]:.1f}-{hi[0]:.1f}%   +P {lo[1]:.1f}-{hi[1]:.1f}%   F1 {lo[2]:.1f}-{hi[2]:.1f}%")
    k = bte != 202                                     # 202 là cùng người với 201 ở train
    print(f"CNN, bỏ bản ghi 202  F1 {bang_diem(yte[k], du[k])[3]:.2f}%")
    print("ma trận nhầm lẫn của CNN (hàng = thật, cột = đoán):")
    for k in range(2):
        print(f"  {LOP[k]:<8}", " ".join(f"{c:6d}" for c in cm[k]))
    print("--- 4. Lỗi nằm ở bệnh nhân nào (6 người nhiều lỗi nhất)")
    bang = [(int(((du != yte) & (bte == r)).sum()), int(r)) for r in np.unique(bte)]
    for loi, r in sorted(bang, reverse=True)[:6]:
        c = bang_diem(yte[bte == r], du[bte == r])[0]
        print(f"  bản ghi {r}: báo V nhầm {c[0, 1]:>4} / {c[0].sum():>4} nhịp không V   bỏ sót {c[1, 0]:>3} / {c[1].sum():>3} nhịp V")
    np.savez(os.path.join(DATA, "mo_hinh.npz"), **P)
    print("đã lưu data/mo_hinh.npz")
