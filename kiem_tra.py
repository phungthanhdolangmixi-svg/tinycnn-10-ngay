"""TỰ CHẤM BÀI: so từng hàm trong bai_lam/python với loi_giai/python.
Dùng:  python kiem_tra.py 3        (chấm Ngày 3)
       python kiem_tra.py          (chấm Ngày 1 đến Ngày 6)"""
import copy
import importlib
import os
import sys
import tempfile
import traceback
import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TEP = {1: "ngay01_du_lieu", 2: "ngay02_hoc", 3: "ngay03_xuoi", 4: "ngay04_nguoc",
       5: "ngay05_huan_luyen", 6: "ngay06_so_nguyen"}


def nap_cay(cay, ngay):
    """Nạp file của ngày `ngay` (và các file nó import) từ thư mục loi_giai hoặc bai_lam."""
    for ten in [t for t in sys.modules if t.startswith("ngay0")]:
        del sys.modules[ten]
    duong = os.path.join(HERE, cay, "python")
    sys.path.insert(0, duong)
    importlib.invalidate_caches()
    try:
        return importlib.import_module(TEP[ngay])
    finally:
        sys.path.remove(duong)


def de_bai(ngay, lg):
    """Danh sách (nhãn, tên hàm, hàm tạo đầu vào). Đầu vào ngẫu nhiên nhưng cố định theo seed."""
    r = np.random.default_rng(99)
    g = lambda *s: r.normal(size=s)
    rng = lambda: np.random.default_rng(7)
    if ngay == 1:
        X, y = g(200, 32), r.integers(0, 2, 200)
        du = r.integers(0, 2, 200)
        R = np.cumsum(r.integers(150, 400, 30))
        kh = r.choice(list("NNNNLRAVFQ"), 30)
        th = r.integers(-900, 900, int(R[-1]) + 100)
        tep = os.path.join(tempfile.gettempdir(), "kiem_tra_212.dat")
        r.integers(0, 256, 300).astype(np.uint8).tofile(tep)
        return [("doc_dat", "doc_dat", lambda: (tep,)), ("dac_trung_rr", "dac_trung_rr", lambda: (R,)),
                ("cat_nhip", "cat_nhip", lambda: (th, R, kh)), ("chuan_hoa", "chuan_hoa", lambda: (X * 3 + 5,)),
                ("nhip_nen", "nhip_nen", lambda: (X,)), ("bang_diem", "bang_diem", lambda: (y, du)),
                ("tam_lop", "tam_lop", lambda: (X, y, X[:50]))]
    if ngay == 2:
        X, W, b, Z, y = g(5, 66), g(2, 66), g(2), g(5, 2), np.array([0, 1, 1, 0, 1])
        he, A = g(4, 3), g(4, 3)
        nh = (r.random(300) < 0.2).astype(int)
        return [("fc_xuoi", "fc_xuoi", lambda: (X, W, b)), ("softmax", "softmax", lambda: (Z,)),
                ("softmax với số lớn", "softmax", lambda: (Z * 1000,)), ("mat_mat", "mat_mat", lambda: (Z, y)),
                ("fc_nguoc", "fc_nguoc", lambda: (Z, X, W)),
                ("dao_ham_so", "dao_ham_so", lambda: (lambda: float((he * A ** 2).sum()), A)),
                ("lay_lo", "lay_lo", lambda: (nh, rng()))]
    if ngay == 3:
        X, W, b, P = g(3, 2, 8), g(3, 2, 3), g(3), lg.khoi_tao(6)
        return [("conv_lap", "conv_lap", lambda: (X, W, b)), ("cua_so", "cua_so", lambda: (X, 3)),
                ("conv", "conv", lambda: (X, W, b)), ("relu", "relu", lambda: (X,)),
                ("maxpool", "maxpool", lambda: (X,)), ("gap", "gap", lambda: (X,)),
                ("xuoi", "xuoi", lambda: (P, g(4, 66)))]
    if ngay == 4:
        X, W, dO, P = g(3, 2, 8), g(3, 2, 3), g(3, 3, 6), lg.khoi_tao(6)
        _, M = lg.xuoi(P, g(4, 66))
        dZ = g(4, 2)
        return [("relu_nguoc", "relu_nguoc", lambda: (X * 0 + 1.5, X)),
                ("maxpool_nguoc", "maxpool_nguoc", lambda: (dO[:, :2, :4], X)),
                ("gap_nguoc", "gap_nguoc", lambda: (dO[:, :2, 0], X)),
                ("conv_nguoc", "conv_nguoc", lambda: (dO, X, W)), ("nguoc", "nguoc", lambda: (P, M, dZ))]
    if ngay == 5:
        P = lg.khoi_tao(6)
        G = {k: g(*v.shape) for k, v in P.items()}
        m, v = ({k: np.abs(g(*a.shape)) for k, a in P.items()} for _ in range(2))
        X, y = g(300, 66).astype(np.float32), (r.random(300) < 0.3).astype(int)
        bn, du = np.repeat(np.arange(10), 30), r.integers(0, 2, 300)
        D = {"train": (X, y, bn), "val": (X, y, bn)}
        return [("adam_buoc", "adam_buoc", lambda: (P, G, m, v, 3, 0.03)),
                ("huan_luyen (20 bước)", "huan_luyen", lambda: (D, 6, 20)),
                ("khoang_tin_cay", "khoang_tin_cay", lambda: (y, du, bn, 200))]
    P = {"W1": g(4, 2, 5) * 0.4, "b1": g(4) * 0.2, "W2": g(8, 4, 5) * 0.3, "b2": g(8) * 0.2,
         "W3": g(2, 10) * 0.4, "b3": g(2) * 0.2}
    X = np.clip(g(300, 66), -5.5, 5.5)
    X[:, 64:] = np.clip(X[:, 64:], -1, 1)
    Q = lg.chuyen_nguyen(P, X)
    qx = lg.dau_vao_nguyen(Q, X[:50])
    acc = r.integers(-150000, 150000, size=200)
    return [("luong_tu", "luong_tu", lambda: (X, 0.02)), ("tach_M (M nhỏ)", "tach_M", lambda: (0.003090,)),
            ("tach_M (M lớn)", "tach_M", lambda: (70000.0,)), ("requant", "requant", lambda: (acc, 25919, 23)),
            ("chuyen_nguyen", "chuyen_nguyen", lambda: (P, X)), ("dau_vao_nguyen", "dau_vao_nguyen", lambda: (Q, X)),
            ("conv_nguyen", "conv_nguyen", lambda: (qx[:, :64].reshape(-1, 2, 32), Q["W1"], Q["b1"], 5)),
            ("xuoi_nguyen", "xuoi_nguyen", lambda: (Q, qx)),
            ("ghi_hex 8 bit", "ghi_hex", lambda: ("thu", [5, -1, -91, 127], 8)),
            ("ghi_hex 12 bit", "ghi_hex", lambda: ("thu", [5, -23, 2047], 12)),
            ("ghi_hex 32 bit", "ghi_hex", lambda: ("thu", [5, -1141], 32))]


def so(cua_ban, dap_an, duong=""):
    """Trả về None nếu khớp, ngược lại trả về câu mô tả chỗ lệch."""
    if isinstance(dap_an, dict):
        if not isinstance(cua_ban, dict):
            return f"cần trả về dict, bạn trả về {type(cua_ban).__name__}"
        for k in dap_an:
            if k not in cua_ban:
                return f"thiếu khóa '{k}'"
            loi = so(cua_ban[k], dap_an[k], f"['{k}'] ")
            if loi:
                return loi
        return None
    if isinstance(dap_an, tuple):
        if not isinstance(cua_ban, tuple) or len(cua_ban) != len(dap_an):
            return f"cần trả về {len(dap_an)} giá trị"
        for i, (a, b) in enumerate(zip(cua_ban, dap_an)):
            loi = so(a, b, f"giá trị thứ {i + 1}: ")
            if loi:
                return loi
        return None
    if dap_an is None:
        return None
    if cua_ban is None:
        return duong + "hàm trả về None (quên return?)"
    a, b = np.asarray(cua_ban), np.asarray(dap_an)
    if a.shape != b.shape:
        return f"{duong}shape của bạn {a.shape}, cần {b.shape}"
    lech = np.abs(a.astype(float) - b.astype(float))
    if np.isnan(lech).any():
        return duong + "có NaN"
    if lech.size and lech.max() > 1e-6 * (1 + np.abs(b).max()):
        i = np.unravel_index(lech.argmax(), lech.shape)
        vt = f" tại vị trí {tuple(int(v) for v in i)}" if i else ""
        return f"{duong}sai giá trị{vt}: của bạn {a[i]:.6g}, cần {b[i]:.6g}"
    return None


def dong_loi(e):
    """Dòng cuối cùng trong file bai_lam gây ra lỗi."""
    for f in reversed(traceback.extract_tb(e.__traceback__)):
        if "bai_lam" in f.filename:
            return f"{os.path.basename(f.filename)} dòng {f.lineno}: {f.line}"
    return ""


def goi_ghi_hex(mod, vao):
    """Cho ghi_hex ghi vào thư mục tạm rồi đọc lại nội dung file dưới dạng số."""
    with tempfile.TemporaryDirectory() as tam:
        mod.HEX = tam
        mod.ghi_hex(*vao)
        with open(os.path.join(tam, vao[0] + ".hex")) as f:
            return [int(d, 16) for d in f.read().split()]


def cham(ngay):
    print(f"\n=== NGÀY {ngay}: bai_lam/python/{TEP[ngay]}.py")
    lg = nap_cay("loi_giai", ngay)
    try:
        bl = nap_cay("bai_lam", ngay)
    except SyntaxError as e:
        print(f"  LỖI CÚ PHÁP {os.path.basename(e.filename)} dòng {e.lineno}: {e.msg}\n      {(e.text or '').rstrip()}")
        return False
    except Exception as e:
        print(f"  LỖI KHI NẠP FILE  {type(e).__name__}: {e}\n      {dong_loi(e)}")
        return False
    dat = 0
    ds = de_bai(ngay, lg)
    for nhan, ten, tao in ds:
        vao = tao()
        if ten == "dao_ham_so":                      # f đọc trực tiếp mảng nên không được sao chép
            v1 = v2 = vao
        else:
            v1, v2 = copy.deepcopy(vao), copy.deepcopy(vao)
        goi = goi_ghi_hex if ten == "ghi_hex" else (lambda mod, v: getattr(mod, ten)(*v))
        dung = goi(lg, v1)
        try:
            with np.errstate(all="ignore"):
                ban = goi(bl, v2)
            if ten == "adam_buoc":                   # hàm này sửa P, m, v tại chỗ
                dung, ban = (v1[0], v1[2], v1[3]), (v2[0], v2[2], v2[3])
            loi = so(ban, dung)
        except NotImplementedError as e:
            loi = "chưa viết  (" + dong_loi(e).split(":")[0] + ")"
        except Exception as e:
            loi = f"{type(e).__name__}: {e}\n{'':<14}{dong_loi(e)}"
        dat += loi is None
        print(f"  {'ĐẠT ' if loi is None else 'CHƯA'}  {nhan}" + ("" if loi is None else f"  ->  {loi}"))
    print(f"  {dat}/{len(ds)} đạt")
    return dat == len(ds)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    chon = [int(a) for a in sys.argv[1:]] or list(TEP)
    if any(n not in TEP for n in chon):
        print("Ngày 7 đến Ngày 10 là Verilog: chạy testbench tương ứng, nó tự in PASS hoặc FAIL.")
        chon = [n for n in chon if n in TEP]
    ket = [cham(n) for n in chon]
    if ket and all(ket):
        print("\nTẤT CẢ ĐẠT. Chạy file của ngày đó để xem output rồi sang ngày kế tiếp.")
