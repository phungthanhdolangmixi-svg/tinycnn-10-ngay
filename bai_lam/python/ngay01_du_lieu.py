"""NGÀY 1 - DỮ LIỆU: sinh tín hiệu, chia tập, chuẩn hóa, đo mốc so sánh.
Ghi ra: data/du_lieu.npz"""
import os
import numpy as np

L = 8                                                  # mỗi tín hiệu có 8 điểm
LOP = ["doc_len", "doc_xuong", "mot_dinh", "song_vuong"]
SO_MAU = {"train": 4000, "val": 1000, "test": 2000}
SEED = 2026
EPS = 1e-6
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(GOC, "data")


def hinh_goc(lop, rng, n):
    """Trả về mảng (n, 8): hình dạng gốc của lớp, giá trị trong [0, 1]."""
    # TODO: 4 lớp: t/7 | 1 - t/7 | đỉnh tam giác tại p thuộc 2..5 | sóng vuông chu kỳ 4, pha 0..3
    raise NotImplementedError


def tao_tap(n, rng):
    """Sinh n mẫu cân bằng 4 lớp theo x[t] = A*s[t] + c + nhiễu."""
    # TODO: với mỗi lớp: s -> A ~ U(0.5,1.5) -> c ~ U(-0.5,0.5) -> nhiễu N(0,0.15); ghép 4 lớp rồi xáo trộn
    raise NotImplementedError


def tao_du_lieu():
    """Mỗi tập có luồng ngẫu nhiên riêng, sinh từ cùng một seed gốc."""
    con = np.random.SeedSequence(SEED).spawn(len(SO_MAU))
    D = {}
    for (ten, n), ss in zip(SO_MAU.items(), con):
        D[ten] = tao_tap(n, np.random.default_rng(ss))
    return D


def chuan_hoa(X):
    """Chuẩn hóa TỪNG MẪU: trừ trung bình rồi chia độ lệch chuẩn của chính nó."""
    # TODO: z = (x - mean) / (std + EPS), tính theo trục 1, nhớ keepdims=True
    raise NotImplementedError


def tam_lop(Xtr, ytr, X):
    """Mốc so sánh: gán mỗi mẫu vào lớp có tâm (mẫu trung bình) gần nhất."""
    # TODO: mu[k] = trung bình các mẫu train lớp k; dự đoán = lớp có bình phương khoảng cách nhỏ nhất
    raise NotImplementedError


def nap():
    """Các ngày sau gọi hàm này để lấy dữ liệu đã chuẩn hóa (float64)."""
    d = np.load(os.path.join(DATA, "du_lieu.npz"))
    return {t: (d["X_" + t].astype(np.float64), d["y_" + t]) for t in SO_MAU}


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, floatmode="fixed", sign="+")
    D = tao_du_lieu()
    print("--- Kích thước và số mẫu mỗi lớp")
    for ten, (X, y) in D.items():
        print(f"{ten:<6} X {X.shape}  mẫu/lớp {np.bincount(y).tolist()}  min {X.min():+.3f}  max {X.max():+.3f}")
    Xtr, ytr = D["train"]
    da_co = {x.tobytes() for x in Xtr}
    print("mẫu val/test trùng với train:", sum(x.tobytes() in da_co for t in ("val", "test") for x in D[t][0]))
    print("--- Một mẫu thô của mỗi lớp, và chính nó sau chuẩn hóa")
    for k in range(4):
        x = Xtr[ytr == k][0]
        print(f"{LOP[k]:<11} x = {x}\n{'':<11} z = {chuan_hoa(x[None])[0]}")
    print("--- Mốc so sánh trên val")
    Z = {t: (chuan_hoa(X), y) for t, (X, y) in D.items()}
    for ten, B in (("dữ liệu thô", D), ("đã chuẩn hóa", Z)):
        dung = tam_lop(B["train"][0], ytr, B["val"][0]) == B["val"][1]
        print(f"tâm lớp gần nhất, {ten:<13}: {100 * dung.mean():.2f}%")
    print(f"|z| lớn nhất trên train = {np.abs(Z['train'][0]).max():.3f}  (cận lý thuyết căn 7 = {np.sqrt(7):.3f})")
    os.makedirs(DATA, exist_ok=True)
    np.savez(os.path.join(DATA, "du_lieu.npz"),
             **{"X_" + t: X.astype(np.float32) for t, (X, y) in Z.items()},
             **{"y_" + t: y for t, (X, y) in Z.items()})
    print("đã lưu data/du_lieu.npz")
