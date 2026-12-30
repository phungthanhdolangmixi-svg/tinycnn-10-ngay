"""NGÀY 6 - TỪ SỐ THỰC SANG SỐ NGUYÊN: lượng tử hóa, mô hình nguyên (golden), xuất HEX cho Verilog.
Ghi ra: verilog/hex/*.hex và verilog/hex/tham_so.vh"""
import os
import numpy as np
from ngay01_du_lieu import GOC, DATA, nap
from ngay03_xuoi import xuoi, cua_so
from ngay05_huan_luyen import danh_gia

HEX = os.path.join(GOC, "verilog", "hex")


def luong_tu(r, s, qmax=127):
    """Số thực r -> số nguyên q = làm tròn(r / s), kẹp trong [-qmax, qmax]."""
    # TODO: np.rint để làm tròn, np.clip để kẹp, đổi sang int64
    raise NotImplementedError


def tach_M(M):
    """Viết số thực M thành M0 / 2^sh với M0 nguyên 15 bit (16384 <= M0 < 32768)."""
    # TODO: bắt đầu từ M, nhân 2 (tăng sh) hoặc chia 2 (giảm sh) đến khi rơi vào [2^14, 2^15), rồi làm tròn
    raise NotImplementedError


def requant(acc, M0, sh, qmax=127):
    """Đưa tổng 32 bit về 8 bit chỉ bằng nhân, cộng, dịch bit, kẹp."""
    # TODO: (acc*M0 + 2^(sh-1)) dịch phải sh, rồi kẹp vào [-qmax, qmax]
    raise NotImplementedError


def chuyen_nguyen(P, Xtr, qmax=127):
    """Từ mô hình số thực tạo ra mọi hằng số nguyên mà chip cần."""
    # TODO: chọn scale: s_x theo cận căn 7; s_w = max|W|/qmax; s_a = max activation trên train/qmax; bias dùng scale s_vào*s_w
    raise NotImplementedError


def xuoi_nguyen(Q, qx):
    """Lượt xuôi chỉ dùng số nguyên. Đây là GOLDEN: Verilog phải khớp từng bit."""
    # TODO: conv nguyên -> relu -> max theo cặp -> requant -> conv nguyên -> relu -> requant -> CỘNG 2 vị trí -> fc nguyên
    raise NotImplementedError


def ghi_hex(ten, mang, bit):
    """Ghi mảng số nguyên thành file HEX bù 2, mỗi dòng một số (cho $readmemh)."""
    # TODO: v & (2^bit - 1) cho ra mẫu bit bù 2; in bằng bit/4 chữ số hex
    raise NotImplementedError


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    D = nap()
    P = dict(np.load(os.path.join(DATA, "mo_hinh.npz")))
    Q = chuyen_nguyen(P, D["train"][0])
    print("--- 1. Hằng số nguyên của chip")
    for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
        print(f"{k} =", Q[k].reshape(-1).tolist())
    print(f"Req1: M0 = {Q['M1']}, sh = {Q['sh1']}  (M = {Q['M1'] / 2 ** Q['sh1']:.6f})")
    print(f"Req2: M0 = {Q['M2']}, sh = {Q['sh2']}  (M = {Q['M2'] / 2 ** Q['sh2']:.6f})")
    print("--- 2. Một mẫu test đi qua mô hình nguyên")
    Xte, yte = D["test"]
    qx = luong_tu(Xte, Q["s_x"])
    V = xuoi_nguyen(Q, qx)
    for k in ("x", "r1", "a1", "r2", "a2", "g", "z", "lop"):
        print(f"{k:<4}", np.asarray(V[k][0]).tolist())
    print("nhãn thật", yte[0])
    print("--- 3. Số thực so với số nguyên trên test")
    thuc = xuoi(P, Xte)[0].argmax(1)
    print(f"float {100 * (thuc == yte).mean():.2f}%   INT8 {100 * (V['lop'] == yte).mean():.2f}%"
          f"   dự đoán khác nhau {(thuc != V['lop']).sum()}/2000")
    print("--- 4. Ít bit hơn thì sao (đo trên val)")
    print(f"float: {danh_gia(P, D['val']):.2f}%")
    for bit in (8, 7, 6, 5, 4, 3):
        qm = 2 ** (bit - 1) - 1
        Qb = chuyen_nguyen(P, D["train"][0], qm)
        dv = xuoi_nguyen(Qb, luong_tu(D["val"][0], Qb["s_x"], qm))["lop"]
        print(f"INT{bit}: {100 * (dv == D['val'][1]).mean():.2f}%")
    print("--- 5. Thanh ghi tổng cần bao nhiêu bit (trường hợp xấu nhất)")
    for ten, W, b, xm in (("Conv1", "W1", "b1", 127), ("Conv2", "W2", "b2", 127), ("FC", "W3", "b3", 254)):
        xau = int((np.abs(Q[W]).reshape(len(Q[b]), -1).sum(1) * xm + np.abs(Q[b])).max())
        print(f"{ten:<6} |acc| <= {xau:>6}  ->  {xau.bit_length() + 1} bit có dấu")
    print("--- 6. Xuất file")
    for k in ("W1", "W2", "W3"):
        ghi_hex(k.lower(), Q[k], 8)
    for k in ("b1", "b2", "b3"):
        ghi_hex(k, Q[k], 32)
    ghi_hex("x_test", qx, 8)
    ghi_hex("y_test", yte, 8)
    ghi_hex("g_r1", V["r1"], 32)
    ghi_hex("g_a1", V["a1"], 8)
    ghi_hex("g_a2", V["a2"], 8)
    ghi_hex("g_z", V["z"], 32)
    ghi_hex("g_lop", V["lop"], 8)
    thu = np.random.default_rng(6).integers(-60000, 60000, size=1000)       # số thử riêng cho khối requant, có cả số âm
    ghi_hex("u_acc", thu, 32)
    ghi_hex("u_q", requant(thu, Q["M1"], Q["sh1"]), 8)
    with open(os.path.join(HEX, "tham_so.vh"), "w") as f:
        for i in (1, 2):
            f.write(f"`define REQ{i}_M0 16'd{Q[f'M{i}']}\n`define REQ{i}_SH {Q[f'sh{i}']}\n")
    for ten in sorted(os.listdir(HEX)):
        print(f"  {ten:<12} {sum(1 for _ in open(os.path.join(HEX, ten))):>6} dòng")
