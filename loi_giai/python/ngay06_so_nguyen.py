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
    return np.clip(np.rint(r / s), -qmax, qmax).astype(np.int64)


def tach_M(M):
    """Viết số thực M thành M0 / 2^sh với M0 nguyên 15 bit (16384 <= M0 < 32768)."""
    sh = 0
    while M < 2 ** 14:
        M = M * 2
        sh += 1
    while M >= 2 ** 15:
        M = M / 2
        sh -= 1
    M0 = int(np.rint(M))
    if M0 == 2 ** 15:
        M0 = 2 ** 14
        sh -= 1
    return M0, sh


def requant(acc, M0, sh, qmax=127):
    """Đưa tổng 32 bit về 8 bit chỉ bằng nhân, cộng, dịch bit, kẹp."""
    q = (acc * M0 + (1 << (sh - 1))) >> sh
    return np.clip(q, -qmax, qmax)


def chuyen_nguyen(P, Xtr, qmax=127):
    """Từ mô hình số thực tạo ra mọi hằng số nguyên mà chip cần."""
    M = xuoi(P, Xtr)[1]
    s_x = np.sqrt(L - 1) / qmax
    s_w1, s_w2, s_w3 = (float(np.abs(P[k]).max()) / qmax for k in ("W1", "W2", "W3"))
    s_a1 = float(M["a1"].max()) / qmax
    s_a2 = float(M["a2"].max()) / qmax
    s_g = s_a2 / LG                                    # GAP chỉ cộng, phép chia 10 nằm ở đây
    Q = {"s_x": s_x, "s_g": s_g, "qmax": qmax}
    Q["W1"] = luong_tu(P["W1"], s_w1, qmax)
    Q["b1"] = np.rint(P["b1"] / (s_x * s_w1)).astype(np.int64)
    Q["M1"], Q["sh1"] = tach_M(s_x * s_w1 / s_a1)
    Q["W2"] = luong_tu(P["W2"], s_w2, qmax)
    Q["b2"] = np.rint(P["b2"] / (s_a1 * s_w2)).astype(np.int64)
    Q["M2"], Q["sh2"] = tach_M(s_a1 * s_w2 / s_a2)
    Q["W3"] = luong_tu(P["W3"], s_w3, qmax)
    Q["b3"] = np.rint(P["b3"] / (s_g * s_w3)).astype(np.int64)
    return Q


def dau_vao_nguyen(Q, X):
    """Việc của host: X (N, 66) thực -> (N, 66) nguyên. 64 điểm đầu 8 bit theo s_x, 2 số RR 12 bit theo s_g."""
    return np.concatenate([luong_tu(X[:, :C0 * L], Q["s_x"], Q["qmax"]),
                           luong_tu(X[:, C0 * L:], Q["s_g"], 2047)], axis=1)


def conv_nguyen(x, W, b, K):
    """Conv1D bằng số nguyên, giữ nguyên tổng 32 bit."""
    return np.tensordot(cua_so(x, K), W, axes=([1, 3], [1, 2])).transpose(0, 2, 1) + b[None, :, None]


def xuoi_nguyen(Q, qx):
    """Lượt xuôi chỉ dùng số nguyên. Đây là GOLDEN: Verilog phải khớp từng bit."""
    N = len(qx)
    V = {"x": qx}
    V["r1"] = np.maximum(conv_nguyen(qx[:, :C0 * L].reshape(N, C0, L), Q["W1"], Q["b1"], K1), 0)
    lon = V["r1"].reshape(N, C1, 14, 2).max(axis=3)
    V["a1"] = requant(lon, Q["M1"], Q["sh1"], Q["qmax"])
    V["r2"] = np.maximum(conv_nguyen(V["a1"], Q["W2"], Q["b2"], K2), 0)
    V["a2"] = requant(V["r2"], Q["M2"], Q["sh2"], Q["qmax"])
    V["g"] = np.concatenate([V["a2"].sum(axis=2), qx[:, C0 * L:]], axis=1)
    V["z"] = V["g"] @ Q["W3"].T + Q["b3"]
    V["lop"] = V["z"].argmax(axis=1)
    return V


def ghi_hex(ten, mang, bit):
    """Ghi mảng số nguyên thành file HEX bù 2, mỗi dòng một số (cho $readmemh)."""
    os.makedirs(HEX, exist_ok=True)
    with open(os.path.join(HEX, ten + ".hex"), "w") as f:
        for v in np.asarray(mang).reshape(-1):
            f.write(format(int(v) & ((1 << bit) - 1), f"0{bit // 4}X") + "\n")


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
