"""NGÀY 10 - BÁO CÁO: đọc kết quả phần cứng (hw_out.txt), so với golden và nhãn thật."""
import os
import numpy as np
from ngay01_du_lieu import GOC, DATA, nap
from ngay05_huan_luyen import danh_gia, khoang_tin_cay
from ngay06_so_nguyen import chuyen_nguyen, xuoi_nguyen, luong_tu

if __name__ == "__main__":
    D = nap()
    Xte, yte = D["test"]
    P = dict(np.load(os.path.join(DATA, "mo_hinh.npz")))
    Q = chuyen_nguyen(P, D["train"][0])
    V = xuoi_nguyen(Q, luong_tu(Xte, Q["s_x"]))
    hw = np.loadtxt(os.path.join(GOC, "verilog", "hw_out.txt"), dtype=int)     # mỗi dòng: lớp, số chu kỳ
    acc_hw = 100 * (hw[:, 0] == yte).mean()
    lo, hi = khoang_tin_cay(acc_hw, len(yte))
    print(f"số mẫu phần cứng đã chạy     : {len(hw)}")
    print(f"lệch lớp so với golden       : {(hw[:, 0] != V['lop']).sum()}")
    print(f"test float / INT8 / phần cứng: {danh_gia(P, D['test']):.2f}% / {100 * (V['lop'] == yte).mean():.2f}% / {acc_hw:.2f}%")
    print(f"khoảng tin cậy 95%           : {lo:.1f} - {hi:.1f}%")
    ck = hw[:, 1]
    print(f"số chu kỳ mỗi mẫu            : {ck.min()} - {ck.max()}")
    print(f"mức dùng bộ nhân             : 42 MAC / {ck.max()} chu kỳ = {100 * 42 / ck.max():.1f}%")
    byte_w = sum(Q[k].size for k in ("W1", "W2", "W3"))
    byte_b = 4 * sum(Q[k].size for k in ("b1", "b2", "b3"))
    print(f"bộ nhớ tham số               : {byte_w} byte trọng số + {byte_b} byte bias = {byte_w + byte_b} byte")
