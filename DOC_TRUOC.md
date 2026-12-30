# TinyCNN trong 10 ngày: bộ code đi kèm giáo trình

- `bai_lam/`  : khung có TODO, bạn tự viết vào đây.
- `loi_giai/` : lời giải đầy đủ, đã chạy. Chỉ mở khi đã thử.
- `kiem_tra.py`: tự chấm phần Python (Ngày 1 đến 6).

## Mỗi ngày làm gì
1. Đọc chương của ngày đó trong PDF.
2. Mở file trong `bai_lam/python` (hoặc `bai_lam/verilog`), viết vào chỗ TODO.
3. Chấm: `python kiem_tra.py 3` (đổi số theo ngày). Sai thì nó chỉ ra dòng hoặc giá trị lệch.
4. Đạt rồi thì chạy file: `python bai_lam/python/ngay03_xuoi.py`, so output với PDF.

Phải làm theo thứ tự: file ngày sau import hàm của ngày trước. Ngày 1 tạo `data/du_lieu.npz`,
Ngày 5 tạo `data/mo_hinh.npz`, Ngày 6 tạo `verilog/hex/`.

## Verilog (Ngày 7 đến 10) trên ModelSim
Trong cửa sổ Transcript:

    cd C:/duong_dan/tinycnn_10_ngay/bai_lam/verilog
    do chay.do tb_mac          (Ngày 7)
    do chay.do tb_mo_hinh      (Ngày 7)
    do chay.do tb_khoi         (Ngày 8)
    do chay.do tb_gap_argmax   (Ngày 9)
    do chay.do tb_tinycnn      (Ngày 9 và 10)

Sau `tb_tinycnn`, chạy `python bai_lam/python/ngay10_bao_cao.py`.

Các testbench đã chạy PASS trên Icarus Verilog 12.0. Script `chay.do` CHƯA chạy thử trên ModelSim.

Cần: Python 3.9 trở lên và NumPy (`pip install numpy`).
