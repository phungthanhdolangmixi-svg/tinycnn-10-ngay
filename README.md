# TinyCNN trong 10 ngày: từ điện tim MIT-BIH đến mạch Verilog

Mười bài ngắn, trình bày như paper, tự dựng một CNN 1D nhỏ (234 tham số, 2740 MAC) nhận ra **nhịp ngoại tâm thu thất** trong điện tim. Đi từ đầu đến cuối: đọc dữ liệu thật của PhysioNet, huấn luyện bằng NumPy, lượng tử hóa INT8, viết RTL Verilog và so khớp từng bit với Python. Mỗi bài đi từ ý tưởng, qua chứng minh toán học và phép tính bằng số thật, rồi mới đến code.

**Dữ liệu:** [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), 44 bản ghi, 99 875 nhịp do bác sĩ gán nhãn. Nguồn và giấy phép: [`DU_LIEU.md`](DU_LIEU.md).

## Kết quả trên 22 bản ghi test (DS2)

| | Đúng | Độ nhạy (Se) | +P | F1 |
|---|---|---|---|---|
| Đoán toàn "không V" | 93,47% | 0% | 0% | 0% |
| Bộ tuyến tính, 134 tham số | 95,17% | 79,07% | 59,89% | 68,16% |
| **CNN, số thực** | **98,05%** | **83,07%** | **86,49%** | **84,75%** |
| **CNN INT8 = mạch Verilog** | **98,02%** | **82,95%** | **86,22%** | **84,55%** |

Chia theo bản ghi (DS1/DS2 của de Chazal), không trộn nhịp. Ngoại lệ có sẵn của cách chia này: 201 (train) và 202 (test) là cùng một người; bỏ 202 thì F1 vẫn là 84,76%. Khoảng 95% của F1 (bốc lại theo bệnh nhân) là 73,1–92,7%, vì test chỉ có 22 người. Khi soạn, tập test đã được đo 3 lần; chi tiết ở Ngày 5.

## Giáo án đủ 10 ngày

Bấm vào tên bài để đọc PDF của riêng ngày đó. Đọc trước: [Mở đầu](docs/tung-ngay/00-cach-dung.pdf). Quên công cụ toán nào thì tra [Phụ lục A](docs/tung-ngay/phu-luc-cong-cu-toan.pdf). Đọc liền một mạch: [bản PDF gộp 72 trang](docs/TinyCNN_10_ngay_giao_trinh.pdf).

| Ngày | Bài học (PDF) | Bài làm (có `TODO`) | Lời giải | Mốc để biết là xong |
|---|---|---|---|---|
| **1** | [Dữ liệu: mạng học từ cái gì?](docs/tung-ngay/ngay-01.pdf) | [`ngay01_du_lieu.py`](bai_lam/python/ngay01_du_lieu.py) | [`ngay01_du_lieu.py`](loi_giai/python/ngay01_du_lieu.py) | 99 875 nhịp, 44 bản ghi |
| **2** | [Máy "học" nghĩa là gì?](docs/tung-ngay/ngay-02.pdf) | [`ngay02_hoc.py`](bai_lam/python/ngay02_hoc.py) | [`ngay02_hoc.py`](loi_giai/python/ngay02_hoc.py) | gradient lệch cỡ 1e-10 |
| **3** | [Lượt xuôi của CNN: conv khác FC ở đâu?](docs/tung-ngay/ngay-03.pdf) | [`ngay03_xuoi.py`](bai_lam/python/ngay03_xuoi.py) | [`ngay03_xuoi.py`](loi_giai/python/ngay03_xuoi.py) | 234 tham số, 2740 MAC |
| **4** | [Lượt ngược: gradient đi về từng trọng số](docs/tung-ngay/ngay-04.pdf) | [`ngay04_nguoc.py`](bai_lam/python/ngay04_nguoc.py) | [`ngay04_nguoc.py`](loi_giai/python/ngay04_nguoc.py) | 234 gradient đều đúng |
| **5** | [Huấn luyện cho ra kết quả tin được](docs/tung-ngay/ngay-05.pdf) | [`ngay05_huan_luyen.py`](bai_lam/python/ngay05_huan_luyen.py)<br>[`ngay05b_ro_ri.py`](bai_lam/python/ngay05b_ro_ri.py) | [`ngay05_huan_luyen.py`](loi_giai/python/ngay05_huan_luyen.py)<br>[`ngay05b_ro_ri.py`](loi_giai/python/ngay05b_ro_ri.py) | F1 test 84,75% |
| **6** | [Từ số thực sang số nguyên](docs/tung-ngay/ngay-06.pdf) | [`ngay06_so_nguyen.py`](bai_lam/python/ngay06_so_nguyen.py) | [`ngay06_so_nguyen.py`](loi_giai/python/ngay06_so_nguyen.py) | INT8: F1 test 84,55% |
| **7** | [Verilog tính có giống Python không?](docs/tung-ngay/ngay-07.pdf) | [`mac.v`](bai_lam/verilog/mac.v)<br>[`tb_mac.v`](bai_lam/verilog/tb_mac.v)<br>[`tb_mo_hinh.v`](bai_lam/verilog/tb_mo_hinh.v) | [`mac.v`](loi_giai/verilog/mac.v)<br>[`tb_mac.v`](loi_giai/verilog/tb_mac.v)<br>[`tb_mo_hinh.v`](loi_giai/verilog/tb_mo_hinh.v) | 0 lệch so với golden |
| **8** | [Vòng lặp thành phần cứng](docs/tung-ngay/ngay-08.pdf) | [`conv1d.v`](bai_lam/verilog/conv1d.v)<br>[`requant.v`](bai_lam/verilog/requant.v)<br>[`maxpool.v`](bai_lam/verilog/maxpool.v)<br>[`tb_khoi.v`](bai_lam/verilog/tb_khoi.v) | [`conv1d.v`](loi_giai/verilog/conv1d.v)<br>[`requant.v`](loi_giai/verilog/requant.v)<br>[`maxpool.v`](loi_giai/verilog/maxpool.v)<br>[`tb_khoi.v`](loi_giai/verilog/tb_khoi.v) | `tb_khoi` PASS |
| **9** | [Ghép thành chip](docs/tung-ngay/ngay-09.pdf) | [`gap.v`](bai_lam/verilog/gap.v)<br>[`argmax.v`](bai_lam/verilog/argmax.v)<br>[`tinycnn.v`](bai_lam/verilog/tinycnn.v)<br>[`tb_gap_argmax.v`](bai_lam/verilog/tb_gap_argmax.v)<br>[`tb_tinycnn.v`](bai_lam/verilog/tb_tinycnn.v) | [`gap.v`](loi_giai/verilog/gap.v)<br>[`argmax.v`](loi_giai/verilog/argmax.v)<br>[`tinycnn.v`](loi_giai/verilog/tinycnn.v)<br>[`tb_gap_argmax.v`](loi_giai/verilog/tb_gap_argmax.v)<br>[`tb_tinycnn.v`](loi_giai/verilog/tb_tinycnn.v) | 2748 chu kỳ mỗi nhịp |
| **10** | [Chứng minh là đúng, viết lại từ trang trắng](docs/tung-ngay/ngay-10.pdf) | [`tb_tinycnn.v`](bai_lam/verilog/tb_tinycnn.v)<br>[`ngay10_bao_cao.py`](bai_lam/python/ngay10_bao_cao.py) | [`tb_tinycnn.v`](loi_giai/verilog/tb_tinycnn.v)<br>[`ngay10_bao_cao.py`](loi_giai/python/ngay10_bao_cao.py) | 0 lệch trên 49 296 nhịp |

[Đáp án bài tập](docs/tung-ngay/dap-an-bai-tap.pdf) · [Tài liệu tham khảo](docs/tung-ngay/tai-lieu-tham-khao.pdf) (các số [n] trong bài trỏ tới đây)

## Cách học mỗi ngày

```bash
pip install numpy
python kiem_tra.py 1                        # chấm bài Ngày 1, đổi số theo ngày
python bai_lam/python/ngay01_du_lieu.py     # đạt rồi thì chạy file, so output với PDF
```

Làm đúng thứ tự, vì file ngày sau dùng hàm của ngày trước. Từ Ngày 7, testbench tự in PASS hoặc FAIL. Cách chạy ModelSim: [`DOC_TRUOC.md`](DOC_TRUOC.md).

## Trong repo có gì

| Đường dẫn | Nội dung |
|---|---|
| [`docs/`](docs) | Giáo trình PDF (gộp và từng ngày), [lộ trình và kết quả](docs/lo-trinh-10-ngay-rebuild.md) |
| [`bai_lam/`](bai_lam) | Khung code có `TODO`, tự viết vào đây |
| [`loi_giai/`](loi_giai) | Lời giải đầy đủ, chỉ mở khi đã thử |
| [`kiem_tra.py`](kiem_tra.py) | Tự chấm phần Python (Ngày 1–6) |
| [`DU_LIEU.md`](DU_LIEU.md) | Nguồn, giấy phép và cách trích dữ liệu |

## Tình trạng kiểm tra

- Python 3.13, NumPy 2.5.3; mô phỏng trên Icarus Verilog 12.0, chạy đủ 49 296 nhịp test, 0 lệch so với Python.
- **Chưa kiểm:** script `chay.do` trên ModelSim; tổng hợp Quartus (LUT, DSP, Fmax); chạy trên bo thật.

Tài liệu để học CNN và phần cứng, không dùng để chẩn đoán y tế.
