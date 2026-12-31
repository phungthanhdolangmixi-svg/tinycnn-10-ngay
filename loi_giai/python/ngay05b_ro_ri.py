"""NGÀY 5 (thí nghiệm) - RÒ RỈ DỮ LIỆU: cùng mạng, cùng số nhịp, chỉ khác cách chia tập."""
import numpy as np
from ngay01_du_lieu import nap
from ngay05_huan_luyen import huan_luyen, danh_gia

if __name__ == "__main__":
    D = nap()
    X, y, bn = (np.concatenate([D[t][i] for t in ("train", "val", "test")]) for i in range(3))
    n = [len(D[t][1]) for t in ("train", "val")]
    tt = np.random.default_rng(0).permutation(len(y))              # trộn mọi nhịp của 44 bản ghi rồi mới chia
    a, c = tt[:n[0]], tt[n[0] + n[1]:]
    T = {"train": (X[a], y[a], bn[a]), "test": (X[c], y[c], bn[c])}
    for che_do, cot in (("đủ 2 kênh + RR", slice(None)), ("chỉ hình nhịp (kênh 0)", slice(0, 32))):
        for ten, tap in (("chia theo bệnh nhân", D), ("trộn nhịp rồi chia", T)):
            Dk = {}
            for t in ("train", "test"):
                Xk = np.zeros_like(tap[t][0])
                Xk[:, cot] = tap[t][0][:, cot]                       # cột không dùng thì để 0
                Dk[t] = (Xk, tap[t][1], tap[t][2])
            f = [danh_gia(huan_luyen(Dk, s), Dk["test"])[3] for s in range(5)]
            print(f"{che_do:<23} {ten:<20} F1 test trung vị {np.median(f):5.2f}%   (5 seed: {min(f):.1f} - {max(f):.1f})")
