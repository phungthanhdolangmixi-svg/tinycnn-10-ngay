"""NGÀY 1 - DỮ LIỆU THẬT: đọc MIT-BIH, cắt nhịp tim, chia theo bệnh nhân, chuẩn hóa.
Cần: thư mục mitdb/ (giải nén từ PhysioNet) nằm cạnh kiem_tra.py. Không có thì dùng sẵn data/nhip.npz.
Ghi ra: data/nhip.npz"""
import os
import numpy as np

L = 32                                                 # mỗi nhịp có 32 điểm
GOP = 8                                                # mỗi điểm là trung bình 8 mẫu gốc (360 Hz -> 45 Hz)
TRUOC = 96                                             # cửa sổ bắt đầu 96 mẫu trước đỉnh R
FS = 360                                               # tần số lấy mẫu của MIT-BIH
EPS = 1e-6
LOP = ["khong_V", "V"]
MA = {1: "N", 2: "L", 3: "R", 4: "a", 5: "V", 6: "F", 7: "J", 8: "A", 9: "S", 10: "E",
      11: "j", 12: "/", 13: "Q", 34: "e", 38: "f"}     # mã nhịp tim trong file .atr
GAN = {**dict.fromkeys("NLRejAaJS", 0), "V": 1, "E": 1}   # F, Q: nhãn 2, không dùng để học hay chấm
BENH_NHAN = {
    "train": [101, 106, 108, 112, 115, 116, 118, 119, 122, 124, 201, 205, 207, 208, 209, 220, 223],
    "val": [109, 114, 203, 215, 230],
    "test": [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
             212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]}
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(GOC, "data")
MITDB = os.path.join(os.path.dirname(GOC), "mitdb")


def doc_dat(duong):
    """Đọc file .dat định dạng 212: cứ 3 byte chứa 2 mẫu 12 bit có dấu. Trả về (số mẫu, 2 kênh)."""
    b = np.fromfile(duong, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    k0 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    k1 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
    s = np.stack([k0, k1], axis=1)
    s[s > 2047] -= 4096                                # bù 2 của 12 bit
    return s


def doc_atr(duong):
    """Đọc file nhãn .atr. Trả về (vị trí đỉnh R, ký hiệu nhịp) của mọi nhịp tim."""
    w = np.fromfile(duong, dtype="<u2").astype(np.int64)
    t, i, vi_tri, ky_hieu = 0, 0, [], []
    while i < len(w):
        ma, d = w[i] >> 10, w[i] & 1023                # 6 bit loại, 10 bit khoảng cách
        i += 1
        if ma == 0 and d == 0:                         # hết file
            break
        if ma == 59:                                   # SKIP: khoảng cách dài, nằm ở 4 byte sau
            v = (w[i] << 16) | w[i + 1]
            t += v - (1 << 32) if v >> 31 else v
            i += 2
        elif ma == 63:                                 # AUX: ghi chú dạng chữ, bỏ qua
            i += (d + 1) // 2
        elif ma in (60, 61, 62):                       # NUM, SUB, CHN: không phải nhịp
            continue
        else:
            t += d
            if ma in MA:
                vi_tri.append(t)
                ky_hieu.append(MA[ma])
    return np.array(vi_tri), np.array(ky_hieu)


def dac_trung_rr(R):
    """Với mỗi nhịp: RR trước và RR sau so với trung bình 8 khoảng RR trước đó. Trả về (n, 2)."""
    d = np.diff(R)                                     # d[i] = R[i+1] - R[i]
    F = np.zeros((len(R), 2))
    for i in range(2, len(R)):
        tb = d[max(0, i - 9):i - 1].mean()             # 8 khoảng trước, không gồm khoảng đang xét
        F[i, 0] = d[i - 1] / tb - 1
        if i < len(d):
            F[i, 1] = d[i] / tb - 1
    return np.clip(F, -1, 1)


def cat_nhip(tin_hieu, R, ky_hieu):
    """Cắt 256 mẫu quanh mỗi đỉnh R rồi gộp 8 mẫu thành 1. Trả về X (n, 32), RR (n, 2), y (n,).
    y: 0 không V, 1 là V, 2 là nhịp không dùng (F, Q)."""
    F = dac_trung_rr(R)
    X, rr, y = [], [], []
    for i in range(len(R)):
        a = R[i] - TRUOC
        if a < 0 or a + L * GOP > len(tin_hieu):
            continue
        X.append(tin_hieu[a:a + L * GOP].reshape(L, GOP).mean(axis=1))
        rr.append(F[i])
        y.append(GAN.get(ky_hieu[i], 2))
    return np.array(X), np.array(rr), np.array(y)


def chuan_hoa(X):
    """Chuẩn hóa TỪNG NHỊP: trừ trung bình rồi chia độ lệch chuẩn của chính nó."""
    tb = X.mean(axis=1, keepdims=True)
    dl = X.std(axis=1, keepdims=True)
    return (X - tb) / (dl + EPS)


def nhip_nen(Z, he_so=1 / 32):
    """Nhịp nền của MỘT bệnh nhân: trung bình trượt của các nhịp ĐÃ QUA (không cần nhãn).
    T[i] chỉ dùng nhịp 0..i-1. Trả về mảng cùng shape với Z."""
    T = np.zeros_like(Z)
    nen = Z[0].copy()
    for i in range(len(Z)):
        T[i] = nen
        nen = nen + (Z[i] - nen) * he_so               # chia 32 = dịch phải 5 bit nếu làm bằng phần cứng
    return T


def bang_diem(y, du):
    """Ma trận nhầm lẫn 2x2, độ nhạy Se, độ chính xác dương +P và F1 của lớp V (đơn vị %)."""
    cm = np.zeros((2, 2), int)
    np.add.at(cm, (y, du), 1)
    se = 100 * cm[1, 1] / max(cm[1].sum(), 1)
    pp = 100 * cm[1, 1] / max(cm[:, 1].sum(), 1)
    return cm, se, pp, 2 * se * pp / max(se + pp, 1e-9)


def tam_lop(Xtr, ytr, X):
    """Mốc so sánh: gán mỗi nhịp vào lớp có tâm (nhịp trung bình) gần nhất."""
    mu = np.stack([Xtr[ytr == k].mean(axis=0) for k in range(2)])
    kc = ((X[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)
    return kc.argmin(axis=1)


def tao_nhip():
    """Đọc 44 bản ghi thô rồi lưu data/nhip.npz: x là TỔNG 8 mẫu (số nguyên), rr, y, bn (số bản ghi)."""
    X, rr, y, bn = [], [], [], []
    for r in sorted(sum(BENH_NHAN.values(), [])):
        kenh = 1 if r == 114 else 0                    # bản ghi 114 để chuyển đạo MLII ở kênh 1
        s = doc_dat(os.path.join(MITDB, f"{r}.dat"))[:, kenh]
        a, b, c = cat_nhip(s, *doc_atr(os.path.join(MITDB, f"{r}.atr")))
        X.append(a), rr.append(b), y.append(c), bn.append(np.full(len(c), r))
    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(os.path.join(DATA, "nhip.npz"), x=np.rint(np.concatenate(X) * GOP).astype(np.int16),
                        rr=np.concatenate(rr).astype(np.float32), y=np.concatenate(y).astype(np.uint8),
                        bn=np.concatenate(bn).astype(np.int16))


def nap():
    """Trả về {tập: (X, y, bệnh nhân)}. Mỗi hàng của X có 66 số:
    0..31 nhịp đã chuẩn hóa | 32..63 nhịp đó trừ nhịp nền của chính bệnh nhân | 64, 65 hai đặc trưng RR."""
    d = np.load(os.path.join(DATA, "nhip.npz"))
    Z = chuan_hoa(d["x"] / GOP)
    H = np.zeros_like(Z)
    for r in np.unique(d["bn"]):                       # làm riêng từng bản ghi, theo đúng thứ tự thời gian
        j = d["bn"] == r
        H[j] = Z[j] - nhip_nen(Z[j])
    X = np.concatenate([Z, H, d["rr"]], axis=1).astype(np.float32)
    D = {}
    for ten, ds in BENH_NHAN.items():
        j = np.isin(d["bn"], ds) & (d["y"] < 2)
        D[ten] = (X[j], d["y"][j].astype(np.int64), d["bn"][j])
    return D


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True, floatmode="fixed", linewidth=110)
    if os.path.isdir(MITDB):
        print("--- 1. Bản ghi 208: vài mẫu đầu và vài nhịp đầu")
        s = doc_dat(os.path.join(MITDB, "208.dat"))
        R, kh = doc_atr(os.path.join(MITDB, "208.atr"))
        print("kích thước", s.shape, "=", round(len(s) / FS / 60, 1), "phút;  6 mẫu đầu của kênh 0:", s[:6, 0])
        print("đỉnh R:", R[:8], " nhãn:", " ".join(kh[:8]))
        print("--- 2. Cắt nhịp cho cả 44 bản ghi")
        tao_nhip()
    else:
        print("Không thấy thư mục mitdb/, dùng data/nhip.npz có sẵn.")
    D = nap()
    for ten, (X, y, bn) in D.items():
        print(f"{ten:<6}{len(np.unique(bn)):>3} bản ghi {len(y):>6} nhịp   không V {(y == 0).sum():>6}   V {(y == 1).sum():>5}"
              f"  ({100 * (y == 1).mean():.1f}%)")
    print("bản ghi nằm ở hai tập:", len(set(BENH_NHAN["train"] + BENH_NHAN["val"]) & set(BENH_NHAN["test"])),
          "  (lưu ý: 201 ở train và 202 ở test là cùng một người)")
    print("--- 3. Một nhịp bình thường và một nhịp V của bản ghi 208 (32 điểm sau chuẩn hóa)")
    X, y, bn = D["train"]
    for k in (0, 1):
        x = X[(bn == 208) & (y == k)][2]
        print(f"{LOP[k]:<8}{x[:16]}\n{'':<8}{x[16:32]}   RR {x[64:]}")
    print("--- 4. Hai kênh của nhịp nhánh trái (L, bản ghi 109) và nhịp V của cùng người, quanh đỉnh R (điểm 8..17)")
    Xv, yv, bv = D["val"]
    for k in (0, 1):
        x = Xv[(bv == 109) & (yv == k)][30]
        print(f"{LOP[k]:<8}nhịp      {x[8:18]}\n{'':<8}trừ nền   {x[40:50]}")
    print("--- 5. Mốc so sánh trên val")
    for ten, du in (("đoán toàn 'không V'", np.zeros_like(yv)),
                    ("tâm lớp, chỉ hình nhịp", tam_lop(X[:, :L], y, Xv[:, :L])),
                    ("tâm lớp, trừ nhịp nền", tam_lop(X[:, L:2 * L], y, Xv[:, L:2 * L]))):
        _, se, pp, f1 = bang_diem(yv, du)
        print(f"{ten:<23} đúng {100 * (du == yv).mean():5.2f}%   Se {se:5.2f}%   +P {pp:5.2f}%   F1 {f1:5.2f}%")
    print(f"|z| lớn nhất trên train = {np.abs(X[:, :L]).max():.3f}  (cận lý thuyết căn 31 = {np.sqrt(L - 1):.3f})")
