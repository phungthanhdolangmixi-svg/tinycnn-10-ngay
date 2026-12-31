# TinyCNN: tự dựng lại trong 10 ngày

Giáo trình tự dựng một CNN 1D rất nhỏ (29 tham số, 42 MAC) từ đầu đến cuối: sinh dữ liệu, huấn luyện bằng NumPy, lượng tử hóa INT8, rồi viết RTL Verilog và so khớp với Python.

## Giáo án đủ 10 ngày

Bấm vào tên bài để đọc PDF của riêng ngày đó. Đọc trước: [Cách dùng cuốn này](docs/tung-ngay/00-cach-dung.pdf). Đọc liền một mạch: [bản PDF gộp 54 trang](docs/TinyCNN_10_ngay_giao_trinh.pdf).

| Ngày | Bài học (PDF) | Bài làm (có `TODO`) | Lời giải | Mốc để biết là xong |
|---|---|---|---|---|
| **1** | [Dữ liệu: mạng học từ cái gì?](docs/tung-ngay/ngay-01.pdf) | [`ngay01_du_lieu.py`](bai_lam/python/ngay01_du_lieu.py) | [`ngay01_du_lieu.py`](loi_giai/python/ngay01_du_lieu.py) | 67,40% → 89,30% (val) |
| **2** | [Máy "học" nghĩa là gì?](docs/tung-ngay/ngay-02.pdf) | [`ngay02_hoc.py`](bai_lam/python/ngay02_hoc.py) | [`ngay02_hoc.py`](loi_giai/python/ngay02_hoc.py) | FC đạt 95,80% (val) |
| **3** | [Lượt xuôi của CNN: conv khác FC ở đâu?](docs/tung-ngay/ngay-03.pdf) | [`ngay03_xuoi.py`](bai_lam/python/ngay03_xuoi.py) | [`ngay03_xuoi.py`](loi_giai/python/ngay03_xuoi.py) | 29 tham số, 42 MAC |
| **4** | [Lượt ngược: gradient về từng trọng số](docs/tung-ngay/ngay-04.pdf) | [`ngay04_nguoc.py`](bai_lam/python/ngay04_nguoc.py) | [`ngay04_nguoc.py`](loi_giai/python/ngay04_nguoc.py) | 29 gradient đều đúng |
| **5** | [Huấn luyện cho ra kết quả tin được](docs/tung-ngay/ngay-05.pdf) | [`ngay05_huan_luyen.py`](bai_lam/python/ngay05_huan_luyen.py)<br>[`ngay05b_vi_sao_conv.py`](bai_lam/python/ngay05b_vi_sao_conv.py) | [`ngay05_huan_luyen.py`](loi_giai/python/ngay05_huan_luyen.py)<br>[`ngay05b_vi_sao_conv.py`](loi_giai/python/ngay05b_vi_sao_conv.py) | 95,80% (test) |
| **6** | [Từ số thực sang số nguyên](docs/tung-ngay/ngay-06.pdf) | [`ngay06_so_nguyen.py`](bai_lam/python/ngay06_so_nguyen.py) | [`ngay06_so_nguyen.py`](loi_giai/python/ngay06_so_nguyen.py) | INT8 vẫn 95,80% (test) |
| **7** | [Verilog tính có giống Python không?](docs/tung-ngay/ngay-07.pdf) | [`mac.v`](bai_lam/verilog/mac.v)<br>[`tb_mac.v`](bai_lam/verilog/tb_mac.v)<br>[`tb_mo_hinh.v`](bai_lam/verilog/tb_mo_hinh.v) | [`mac.v`](loi_giai/verilog/mac.v)<br>[`tb_mac.v`](loi_giai/verilog/tb_mac.v)<br>[`tb_mo_hinh.v`](loi_giai/verilog/tb_mo_hinh.v) | 0 lệch so với golden |
| **8** | [Vòng lặp thành phần cứng](docs/tung-ngay/ngay-08.pdf) | [`conv1d.v`](bai_lam/verilog/conv1d.v)<br>[`requant.v`](bai_lam/verilog/requant.v)<br>[`maxpool.v`](bai_lam/verilog/maxpool.v)<br>[`tb_khoi.v`](bai_lam/verilog/tb_khoi.v) | [`conv1d.v`](loi_giai/verilog/conv1d.v)<br>[`requant.v`](loi_giai/verilog/requant.v)<br>[`maxpool.v`](loi_giai/verilog/maxpool.v)<br>[`tb_khoi.v`](loi_giai/verilog/tb_khoi.v) | `tb_khoi` PASS |
| **9** | [Ghép thành chip](docs/tung-ngay/ngay-09.pdf) | [`gap.v`](bai_lam/verilog/gap.v)<br>[`argmax.v`](bai_lam/verilog/argmax.v)<br>[`tinycnn.v`](bai_lam/verilog/tinycnn.v)<br>[`tb_gap_argmax.v`](bai_lam/verilog/tb_gap_argmax.v)<br>[`tb_tinycnn.v`](bai_lam/verilog/tb_tinycnn.v) | [`gap.v`](loi_giai/verilog/gap.v)<br>[`argmax.v`](loi_giai/verilog/argmax.v)<br>[`tinycnn.v`](loi_giai/verilog/tinycnn.v)<br>[`tb_gap_argmax.v`](loi_giai/verilog/tb_gap_argmax.v)<br>[`tb_tinycnn.v`](loi_giai/verilog/tb_tinycnn.v) | 50 chu kỳ mỗi mẫu |
| **10** | [Chứng minh là đúng, viết lại từ trang trắng](docs/tung-ngay/ngay-10.pdf) | [`tb_tinycnn.v`](bai_lam/verilog/tb_tinycnn.v)<br>[`ngay10_bao_cao.py`](bai_lam/python/ngay10_bao_cao.py) | [`tb_tinycnn.v`](loi_giai/verilog/tb_tinycnn.v)<br>[`ngay10_bao_cao.py`](loi_giai/python/ngay10_bao_cao.py) | 2000 mẫu, 0 lệch |

[Đáp án bài tập cả 10 ngày](docs/tung-ngay/dap-an-bai-tap.pdf)

Ngày 1–6 viết bằng Python, Ngày 7–9 viết bằng Verilog, Ngày 10 dùng cả hai.

## Trong repo có gì

| Đường dẫn | Nội dung |
|---|---|
| [`docs/TinyCNN_10_ngay_giao_trinh.pdf`](docs/TinyCNN_10_ngay_giao_trinh.pdf) | Giáo trình gộp, 54 trang |
| [`docs/tung-ngay/`](docs/tung-ngay) | Giáo trình tách riêng từng ngày |
| [`docs/lo-trinh-10-ngay-rebuild.md`](docs/lo-trinh-10-ngay-rebuild.md) | Lộ trình, quyết định thiết kế, kết quả đã chạy |
| [`DOC_TRUOC.md`](DOC_TRUOC.md) | Hướng dẫn dùng bộ code, lệnh chạy ModelSim |
| `bai_lam/` | Khung code có `TODO`, tự viết vào đây |
| `loi_giai/` | Lời giải đầy đủ, chỉ mở khi đã thử |
| `kiem_tra.py` | Tự chấm phần Python (Ngày 1–6) |

## Cách học mỗi ngày

```bash
pip install numpy
python kiem_tra.py 1                        # chấm bài Ngày 1, đổi số theo ngày
python bai_lam/python/ngay01_du_lieu.py     # đạt rồi thì chạy file, so output với PDF
```

Làm đúng thứ tự, vì file ngày sau dùng hàm và dữ liệu của ngày trước. Từ Ngày 7, testbench tự in PASS hoặc FAIL.

## Tình trạng kiểm tra

- Python: đã chạy trên Python 3.13, NumPy 2.5.3.
- Verilog: đã mô phỏng trên Icarus Verilog 12.0.
- **Chưa kiểm:** script `chay.do` trên ModelSim; tổng hợp Quartus (LE, DSP, Fmax).
