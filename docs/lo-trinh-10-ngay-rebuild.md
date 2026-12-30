# TinyCNN: lộ trình 10 ngày tự dựng lại (soạn 2026-12-23)

Thay cho lộ trình 20 ngày khi cần dựng lại nhanh. Mục tiêu: đến Ngày 10 tự viết lại được mạng mà không nhìn lời giải.
Tài liệu đi kèm (gửi trong cuộc trò chuyện ngày 23/12/2026): `TinyCNN_10_ngay_giao_trinh.pdf` (54 trang, giải thích từng dòng code) và `TinyCNN_10_ngay_code.zip` (`bai_lam/` có TODO, `loi_giai/`, `kiem_tra.py` tự chấm Ngày 1–6).

## Lộ trình
1. Dữ liệu, chia tập, chuẩn hóa từng mẫu, mốc tâm lớp
2. Neuron, softmax, cross-entropy, gradient descent, FC 8→4
3. Lượt xuôi: conv (vòng lặp → einsum), ReLU, MaxPool, GAP, ghép mạng
4. Lượt ngược cả mạng, gradient check 29 tham số
5. Adam, 20 seed, chọn theo val, đo test một lần, khoảng tin cậy
6. Lượng tử hóa INT8, M0/shift, golden, xuất HEX
7. MAC và mô hình hành vi Verilog, so golden
8. RTL: conv1d (1 MAC/chu kỳ), requant, maxpool
9. RTL: gap, argmax, top (FC dùng lại conv1d với K = L)
10. Chạy 2000 mẫu, cài lỗi để thử testbench, báo cáo, viết lại từ trang trắng

## Quyết định thiết kế khác bản cũ
- GAP chỉ cộng (9 bit), phép chia 2 gộp vào scale của FC.
- Một module conv1d dùng cho Conv1 (8,3,1), Conv2 (3,2,3), FC (3,3,4, X_W=9, RELU=0).
- Tham số nạp bằng $readmemh trong RTL; bộ nhớ đọc tổ hợp (chưa phải block RAM đồng bộ).

## Kết quả đã chạy (Python 3.13, NumPy 2.5.3, Icarus 12.0)
- Dữ liệu trùng bản cũ (seed 2026). Tâm lớp 67,40% → 89,30% val; FC 95,80% val, 94,85% test.
- CNN: Adam η = 0,03, batch 64, 40 epoch. 20 seed: trung vị 90,20%, tốt nhất seed 6 val 96,00%; test 95,80% (KTC 95%: 94,9–96,7). McNemar so với FC: 75 và 56 mẫu, p ≈ 0,10, chưa đủ kết luận CNN hơn FC ở L = 8.
- Seed chỉ còn 1 kênh Conv2 sống đều dừng ở 70–77%; seed 3 chết cả 3 kênh (25%).
- Cùng hình đặt ngẫu nhiên trong tín hiệu 32 điểm: FC 132 tham số 42,20%, CNN 29 tham số 66,65%.
- INT8 test 95,80% (6/2000 dự đoán khác float). Req1 M0 = 17039, sh = 21; Req2 M0 = 19454, sh = 21. acc cần 16 / 16 / 17 bit.
- RTL: 0 lệch golden ở mọi tầng trên 2000 mẫu, 95,80%, 50 chu kỳ/mẫu; chạy gối đầu tầng còn 43 chu kỳ (đã kiểm). Không so thẳng với 164/121 của bản cũ vì cách đọc bộ nhớ khác.
- Cài 8 lỗi vào RTL: test hệ thống 2000 mẫu bỏ sót 4 (requant quên kẹp, argmax dùng >=, GAP quên signed, GAP 8 bit); unit test bắt được 4 lỗi đó.

## Chưa làm
- Chưa chạy `chay.do` trên ModelSim. Chưa tổng hợp Quartus (LE, DSP, Fmax). Yosys tổng hợp được, không sinh latch.
