"""NGÀY 10 - BÁO CÁO: đọc kết quả phần cứng (hw_out.txt), so với golden và nhãn của bác sĩ."""
import os
import numpy as np
from ngay01_du_lieu import GOC, DATA, nap, bang_diem
from ngay05_huan_luyen import du_doan
from ngay06_so_nguyen import chuyen_nguyen, xuoi_nguyen, dau_vao_nguyen, chon_mau

if __name__ == "__main__":
    D = nap()
    Xte, yte, _ = D["test"]
    P = dict(np.load(os.path.join(DATA, "mo_hinh.npz")))
    Q = chuyen_nguyen(P, D["train"][0])
    hw = np.loadtxt(os.path.join(GOC, "verilog", "hw_out.txt"), dtype=int)     # mỗi dòng: lớp, số chu kỳ
    j = chon_mau(len(yte), len(hw) == len(yte))
    X, y = Xte[j], yte[j]
    lop = xuoi_nguyen(Q, dau_vao_nguyen(Q, X))["lop"]
    print(f"số nhịp phần cứng đã chạy : {len(hw)}  (trong đó {y.sum()} nhịp V)")
    print(f"lệch lớp so với golden    : {(hw[:, 0] != lop).sum()}")
    for ten, du in (("float", du_doan(P, X)), ("INT8", lop), ("phần cứng", hw[:, 0])):
        cm, se, pp, f1 = bang_diem(y, du)
        print(f"{ten:<10} đúng {100 * np.trace(cm) / cm.sum():.2f}%   Se {se:.2f}%   +P {pp:.2f}%   F1 {f1:.2f}%")
    ck = hw[:, 1]
    print(f"số chu kỳ mỗi nhịp        : {ck.min()} - {ck.max()}")
    print(f"mức dùng bộ nhân          : 2740 MAC / {ck.max()} chu kỳ = {100 * 2740 / ck.max():.1f}%")
    print(f"thời gian ở 50 MHz        : {ck.max() / 50:.1f} us, trong khi một nhịp tim dài khoảng 800 000 us")
    byte_w = sum(Q[k].size for k in ("W1", "W2", "W3"))
    byte_b = 4 * sum(Q[k].size for k in ("b1", "b2", "b3"))
    print(f"bộ nhớ tham số            : {byte_w} byte trọng số + {byte_b} byte bias = {byte_w + byte_b} byte")
