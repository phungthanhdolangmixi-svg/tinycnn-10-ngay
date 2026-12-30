# TinyCNN: tự dựng lại trong 10 ngày

Giáo trình tự dựng một CNN 1D rất nhỏ (29 tham số, 42 MAC) từ đầu đến cuối: sinh dữ liệu, huấn luyện bằng NumPy, lượng tử hóa INT8, rồi viết RTL Verilog và so khớp với Python.

## Trong repo có gì

| Đường dẫn | Nội dung |
|---|---|
| [`docs/TinyCNN_10_ngay_giao_trinh.pdf`](docs/TinyCNN_10_ngay_giao_trinh.pdf) | Giáo trình 54 trang |
| [`docs/lo-trinh-10-ngay-rebuild.md`](docs/lo-trinh-10-ngay-rebuild.md) | Lộ trình, quyết định thiết kế, kết quả đã chạy |
| [`DOC_TRUOC.md`](DOC_TRUOC.md) | Hướng dẫn dùng bộ code, lệnh chạy ModelSim |
| `bai_lam/` | Khung code có `TODO`, tự viết vào đây |
| `loi_giai/` | Lời giải đầy đủ, chỉ mở khi đã thử |
| `kiem_tra.py` | Tự chấm phần Python (Ngày 1–6) |

## Lộ trình

| Ngày | Dựng | Mốc để biết là xong |
|---|---|---|
| 1 | Dữ liệu, chuẩn hóa | 67,40% → 89,30% (val) |
| 2 | Neuron, softmax, gradient | FC đạt 95,80% (val) |
| 3 | Lượt xuôi của CNN | 29 tham số, 42 MAC |
| 4 | Lượt ngược | 29 gradient đều đúng |
| 5 | Huấn luyện, 20 seed | 95,80% (test) |
| 6 | INT8, xuất HEX | vẫn 95,80% (test) |
| 7 | MAC, mô hình Verilog | 0 lệch so với golden |
| 8–9 | RTL từng khối, ghép thành `tinycnn` | 50 chu kỳ mỗi mẫu |
| 10 | Chạy 2000 mẫu, viết lại từ trang trắng | 0 lệch so với Python |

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
