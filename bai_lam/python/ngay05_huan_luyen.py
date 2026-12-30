"""NGÀY 5 - HUẤN LUYỆN CẢ MẠNG: Adam, thử 20 seed, chọn theo val, đo test một lần.
Ghi ra: data/mo_hinh.npz"""
import os
import numpy as np
from ngay01_du_lieu import LOP, DATA, nap
from ngay02_hoc import mat_mat, do_dung, hoc_tuyen_tinh, fc_xuoi
from ngay03_xuoi import khoi_tao, xuoi
from ngay04_nguoc import nguoc


def adam_buoc(P, G, m, v, t, eta):
    """Một bước Adam: sửa P tại chỗ. m, v là trung bình trượt của g và g bình phương."""
    # TODO: m = .9m + .1g;  v = .999v + .001g^2;  hiệu chỉnh chia (1 - .9^t), (1 - .999^t);  P -= eta*m/(căn v + 1e-8)
    raise NotImplementedError


def huan_luyen(D, seed, eta=0.03, batch=64, epochs=40, bo_bias=False, nhat_ky=None):
    """Huấn luyện 29 tham số từ một seed. Trả về bộ tham số cuối cùng."""
    # TODO: khởi tạo P, m, v; mỗi epoch xáo trộn; mỗi batch: xuôi -> loss -> ngược -> adam
    raise NotImplementedError


def danh_gia(P, tap):
    """Accuracy (%) của mạng trên một tập (X, y)."""
    return do_dung(xuoi(P, tap[0])[0], tap[1])


def khoang_tin_cay(p, n):
    """Khoảng tin cậy 95% (xấp xỉ chuẩn) của accuracy p% đo trên n mẫu."""
    # TODO: sai số chuẩn = căn(p(1-p)/n) với p dạng tỉ lệ; khoảng = p ± 1.96 * sai số chuẩn
    raise NotImplementedError


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, floatmode="fixed", sign="+")
    D = nap()
    print("--- 1. Hai mươi seed, chọn theo val")
    ket_qua = []
    for seed in range(20):
        P = huan_luyen(D, seed)
        ket_qua.append((danh_gia(P, D["val"]), seed, P))
    print(" ".join(f"{s}:{a:.1f}" for a, s, _ in ket_qua))
    acc = np.array([a for a, _, _ in ket_qua])
    print(f"trung vị {np.median(acc):.2f}%   thấp nhất {acc.min():.2f}%   cao nhất {acc.max():.2f}%")
    tot, seed, P = max(ket_qua, key=lambda r: r[0])
    print(f"chọn seed {seed}: val {tot:.2f}%")
    print("--- 2. Đường học của seed đã chọn")
    nk = []
    huan_luyen(D, seed, nhat_ky=nk)
    for ep, tr, va in nk:
        if ep in (1, 2, 5, 10, 20, 40):
            print(f"epoch {ep:>2}: train {tr:.2f}%  val {va:.2f}%")
    print("--- 3. Đo test MỘT lần")
    a = danh_gia(P, D["test"])
    lo, hi = khoang_tin_cay(a, 2000)
    print(f"CNN 29 tham số : test {a:.2f}%   khoảng tin cậy 95%: {lo:.1f} - {hi:.1f}%")
    W, b = hoc_tuyen_tinh(D, in_ra=False)
    a2 = do_dung(fc_xuoi(D["test"][0], W, b), D["test"][1])
    lo, hi = khoang_tin_cay(a2, 2000)
    print(f"FC 36 tham số  : test {a2:.2f}%   khoảng tin cậy 95%: {lo:.1f} - {hi:.1f}%")
    du = xuoi(P, D["test"][0])[0].argmax(1)
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (D["test"][1], du), 1)
    print("ma trận nhầm lẫn của CNN (hàng = thật, cột = đoán):")
    for k in range(4):
        print(f"  {LOP[k]:<11}", " ".join(f"{c:4d}" for c in cm[k]))
    print("--- 4. Bỏ bias của hai tầng conv (10 seed)")
    co = [r[0] for r in ket_qua[:10]]
    khong = [danh_gia(huan_luyen(D, s, bo_bias=True), D["val"]) for s in range(10)]
    print(f"có bias   : trung vị {np.median(co):.2f}%  cao nhất {max(co):.2f}%")
    print(f"không bias: trung vị {np.median(khong):.2f}%  cao nhất {max(khong):.2f}%")
    print("--- 5. Trọng số cuối cùng, và mỗi kênh Conv2 'bật' ở lớp nào")
    for k in P:
        print(k, "=", " | ".join(str(h) for h in P[k].reshape(-1, P[k].shape[-1])))
    g = xuoi(P, D["train"][0])[1]["g"]
    for k in range(4):
        print(f"đặc trưng g trung bình của lớp {LOP[k]:<11}", g[D["train"][1] == k].mean(axis=0))
    np.savez(os.path.join(DATA, "mo_hinh.npz"), **P)
    print("đã lưu data/mo_hinh.npz")
