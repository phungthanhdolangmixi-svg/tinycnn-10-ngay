"""NGÀY 6 - TỪ SỐ THỰC SANG SỐ NGUYÊN: lượng tử hóa, mô hình nguyên (golden), xuất HEX cho Verilog.
Ghi ra: verilog/hex/*.hex và verilog/hex/tham_so.vh
Chạy "python ngay06_so_nguyen.py tat_ca" để xuất cả 49 296 nhịp test thay vì 2000."""
import os
import sys
import numpy as np
from ngay01_du_lieu import GOC, DATA, L, nap, bang_diem
from ngay03_xuoi import C0, C1, C2, K1, K2, xuoi, cua_so
from ngay05_huan_luyen import danh_gia, du_doan

HEX = os.path.join(GOC, "verilog", "hex")
LG = 10                                                # GAP cộng 10 vị trí


def luong_tu(r, s, qmax=127):
    """Số thực r -> số nguyên q = làm tròn(r / s), kẹp trong [-qmax, qmax]."""
    # TODO: r / s, làm tròn bằng np.rint, kẹp [-qmax, qmax], đổi sang int64
    raise NotImplementedError


def tach_M(M):
    """Viết số thực M thành M0 / 2^sh với M0 nguyên 15 bit (16384 <= M0 < 32768)."""
    # TODO: nhân/chia 2 đến khi 2^14 <= M < 2^15, đếm số lần vào sh, rồi làm tròn
    raise NotImplementedError


def requant(acc, M0, sh, qmax=127):
    """Đưa tổng 32 bit về 8 bit chỉ bằng nhân, cộng, dịch bit, kẹp."""
    # TODO: (acc * M0 + 2^(sh-1)) >> sh rồi kẹp
    raise NotImplementedError


def chuyen_nguyen(P, Xtr, qmax=127):
    """Từ mô hình số thực tạo ra mọi hằng số nguyên mà chip cần."""
    # TODO: tính s_x, s_w1..3, s_a1, s_a2, s_g; bias dùng scale = s_vào * s_w; M = s_vào * s_w / s_ra
    raise NotImplementedError


def dau_vao_nguyen(Q, X):
    """Việc của host: X (N, 66) thực -> (N, 66) nguyên. 64 điểm đầu 8 bit theo s_x, 2 số RR 12 bit theo s_g."""
    # TODO: 64 cột đầu lượng tử theo s_x; 2 cột RR theo s_g và kẹp 2047
    raise NotImplementedError


def conv_nguyen(x, W, b, K):
    """Conv1D bằng số nguyên, giữ nguyên tổng 32 bit."""
    # TODO: giống conv của Ngày 3 nhưng W, b là số nguyên
    raise NotImplementedError


def xuoi_nguyen(Q, qx):
    """Lượt xuôi chỉ dùng số nguyên. Đây là GOLDEN: Verilog phải khớp từng bit."""
    # TODO: conv -> max(0) -> maxpool -> requant -> conv -> max(0) -> requant -> cộng 10 vị trí, ghép RR -> FC -> argmax
    raise NotImplementedError


def ghi_hex(ten, mang, bit):
    """Ghi mảng số nguyên thành file HEX bù 2, mỗi dòng một số (cho $readmemh)."""
    # TODO: mỗi số một dòng: lấy bù 2 bằng & ((1 << bit) - 1), viết hex đủ bit/4 chữ số
    raise NotImplementedError


def chon_mau(n_test, tat_ca=False):
    """Chỉ số các nhịp test đưa xuống phần cứng: 2000 nhịp ngẫu nhiên cố định, hoặc tất cả."""
    if tat_ca:
        return np.arange(n_test)
    return np.sort(np.random.default_rng(6).choice(n_test, 2000, replace=False))


def nhip_xau_nhat(W1):
    """8 nhịp nhân tạo làm tổng của Conv1 lớn nhất và nhỏ nhất: mọi điểm là +-127, dấu theo dấu của trọng số."""
    dau = np.where(W1 >= 0, 127, -127)                 # (4, 2, 5)
    x = np.tile(dau, (1, 1, 7))[:, :, :L].reshape(len(W1), -1)
    return np.concatenate([x, -x])


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=110)
    D = nap()
    P = dict(np.load(os.path.join(DATA, "mo_hinh.npz")))
    Q = chuyen_nguyen(P, D["train"][0])
    print("--- 1. Hằng số nguyên của chip")
    print("W1 kênh ra 0 =", Q["W1"][0].tolist())
    for k in ("b1", "b2", "W3", "b3"):
        print(f"{k} =", Q[k].tolist())
    print(f"Req1: M0 = {Q['M1']}, sh = {Q['sh1']}  (M = {Q['M1'] / 2 ** Q['sh1']:.6f})")
    print(f"Req2: M0 = {Q['M2']}, sh = {Q['sh2']}  (M = {Q['M2'] / 2 ** Q['sh2']:.6f})")
    print("--- 2. Một nhịp V của test đi qua mô hình nguyên")
    Xte, yte, bte = D["test"]
    qx = dau_vao_nguyen(Q, Xte)
    V = xuoi_nguyen(Q, qx)
    i = int(np.flatnonzero((yte == 1) & (V["lop"] == 1))[0])
    print(f"nhịp test số {i}, bản ghi {bte[i]}")
    print("x kênh 0, điểm 8..17 :", qx[i, 8:18].tolist())
    print("x kênh 1, điểm 8..17 :", qx[i, 40:50].tolist())
    print("a1 kênh 0            :", V["a1"][i, 0].tolist())
    print("a2 kênh 0            :", V["a2"][i, 0].tolist())
    print("g (8 kênh + 2 RR)    :", V["g"][i].tolist())
    print("z                    :", V["z"][i].tolist(), " -> lớp", int(V["lop"][i]))
    print("số điểm bị kẹp ở đầu vào:", int((np.abs(Xte[:, :C0 * L]) > np.sqrt(L - 1)).sum()), "/", Xte[:, :C0 * L].size)
    print("--- 3. Số thực so với số nguyên trên cả tập test")
    thuc = du_doan(P, Xte)
    for ten, du in (("float", thuc), ("INT8", V["lop"])):
        cm, se, pp, f1 = bang_diem(yte, du)
        print(f"{ten:<6} đúng {100 * np.trace(cm) / cm.sum():.2f}%   Se {se:.2f}%   +P {pp:.2f}%   F1 {f1:.2f}%")
    print(f"dự đoán khác nhau: {(thuc != V['lop']).sum()} / {len(yte)} nhịp")
    print("--- 4. Ít bit hơn thì sao (F1 trên val)")
    print(f"float: {danh_gia(P, D['val'])[3]:.2f}%")
    for bit in (8, 7, 6, 5, 4, 3):
        Qb = chuyen_nguyen(P, D["train"][0], 2 ** (bit - 1) - 1)
        dv = xuoi_nguyen(Qb, dau_vao_nguyen(Qb, D["val"][0]))["lop"]
        print(f"INT{bit}: {bang_diem(D['val'][1], dv)[3]:.2f}%")
    print("--- 5. Thanh ghi tổng cần bao nhiêu bit (trường hợp xấu nhất)")
    xm3 = np.array([127 * LG] * C2 + [2047, 2047])
    for ten, W, b, xm in (("Conv1", "W1", "b1", 127), ("Conv2", "W2", "b2", 127), ("FC", "W3", "b3", xm3)):
        xau = int(((np.abs(Q[W]).reshape(len(Q[b]), -1) * xm).sum(axis=1) + np.abs(Q[b])).max())
        print(f"{ten:<6} |acc| <= {xau:>7}  ->  {xau.bit_length() + 1} bit có dấu")
    print("--- 6. Xuất file")
    j = chon_mau(len(yte), "tat_ca" in sys.argv)
    for k in ("W1", "W2", "W3"):
        ghi_hex(k.lower(), Q[k], 8)
    for k in ("b1", "b2", "b3"):
        ghi_hex(k, Q[k], 32)
    ghi_hex("x_test", qx[j, :C0 * L], 8)
    ghi_hex("rr_test", qx[j, C0 * L:], 12)
    ghi_hex("y_test", yte[j], 8)
    xk = np.concatenate([qx[j[:200], :C0 * L], nhip_xau_nhat(Q["W1"])])      # cho tb_khoi: 200 nhịp thật + 8 nhịp xấu nhất
    r1 = np.maximum(conv_nguyen(xk.reshape(-1, C0, L), Q["W1"], Q["b1"], K1), 0)
    ghi_hex("u_x", xk, 8)
    ghi_hex("u_r1", r1, 32)
    ghi_hex("g_a1", V["a1"][j], 8)
    ghi_hex("g_a2", V["a2"][j], 8)
    ghi_hex("g_z", V["z"][j], 32)
    ghi_hex("g_lop", V["lop"][j], 8)
    thu = np.random.default_rng(6).integers(-150000, 150000, size=1000)     # số thử riêng cho requant, có cả số âm
    ghi_hex("u_acc", thu, 32)
    ghi_hex("u_q", requant(thu, Q["M1"], Q["sh1"]), 8)
    with open(os.path.join(HEX, "tham_so.vh"), "w") as f:
        f.write(f"`define N_MAU {len(j)}\n")
        for i in (1, 2):
            f.write(f"`define REQ{i}_M0 16'd{Q[f'M{i}']}\n`define REQ{i}_SH {Q[f'sh{i}']}\n")
    for ten in sorted(os.listdir(HEX)):
        print(f"  {ten:<12} {sum(1 for _ in open(os.path.join(HEX, ten))):>7} dòng")
