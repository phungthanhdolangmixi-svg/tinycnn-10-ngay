# TinyCNN: lộ trình 10 ngày, bản dữ liệu MIT-BIH thật (2026-12-31)

Thay cho bản 23/12/2026 dùng dữ liệu tổng hợp. Bài toán: nhận ra nhịp ngoại tâm thu thất (V) trong điện tim.

## Lộ trình
1. Đọc MIT-BIH (định dạng 212, file .atr), cắt nhịp, RR, nhịp nền, chia theo bệnh nhân
2. Neuron, softmax, cross-entropy, gradient descent, FC 66→2
3. Lượt xuôi: conv nhiều kênh, ReLU, MaxPool, GAP, ghép mạng
4. Lượt ngược cả mạng, gradient check 234 tham số
5. Adam, suy giảm trọng số, 20 seed, chọn theo val, khoảng tin cậy theo bệnh nhân, thí nghiệm rò rỉ dữ liệu
6. Lượng tử hóa INT8, M0/shift, golden, xuất HEX
7. MAC và mô hình hành vi Verilog, so golden
8. RTL: conv1d nhiều kênh (1 MAC/chu kỳ), requant, maxpool
9. RTL: gap, argmax, top (FC dùng lại conv1d với K = L)
10. Chạy đủ tập test, cài lỗi để thử testbench, báo cáo, viết lại từ trang trắng

## Thiết kế
- Đầu vào 66 số: nhịp 32 điểm (45 Hz) đã chuẩn hóa | nhịp đó trừ nhịp nền của bệnh nhân (trung bình trượt 1/32, không cần nhãn) | RR trước, RR sau.
- Conv1 (2→4 kênh, K=5) → ReLU → MaxPool 2 → Conv2 (4→8, K=5) → ReLU → GAP → ghép 2 RR → FC 10→2. 234 tham số, 2740 MAC.
- Chia tập: test = DS2 của de Chazal (22 bản ghi); DS1 tách 17 train, 5 val (109, 114, 203, 215, 230). Bản ghi 201 (train) và 202 (test) là cùng một người; bỏ 202 thì F1 test 84,76%.

## Kết quả đã chạy (Python 3.13, NumPy 2.5.3, Icarus 12.0)
- 99 875 nhịp: train 37 584, val 12 995, test 49 296 (3220 nhịp V).
- Test: đoán toàn "không V" đúng 93,47% nhưng F1 = 0; FC 134 tham số F1 68,16%; CNN đúng 98,05%, Se 83,07%, +P 86,49%, F1 84,75% (khoảng 95% bốc lại theo bệnh nhân: 73,1–92,7).
- 20 seed trên val: trung vị F1 77,56%, chọn seed 11 (80,16%).
- INT8: F1 84,55%, 69/49 296 nhịp đổi kết quả. Req1 M0 = 25919, sh = 23; Req2 M0 = 22435, sh = 21. Tổng cần 18/18/21 bit.
- RTL: chạy đủ 49 296 nhịp test, 0 lệch golden ở mọi tầng, 2748 chu kỳ/nhịp, bộ nhân bận 99,7%.
- Rò rỉ dữ liệu (trung vị 5 seed): chỉ dùng hình nhịp, chia theo bệnh nhân F1 48,21%, trộn nhịp rồi chia 86,39%.
- Cài 8 lỗi: test hệ thống 2000 nhịp để lọt 5; test khối bắt được 7, lỗi thanh ghi 17 bit chỉ lộ khi thêm 8 nhịp xấu nhất.

## Ghi chú trung thực
- Tập test đã được đo 3 lần khi soạn. Hai bản đầu (chưa trừ nhịp nền) F1 57,10% và 56,45%. Mọi lựa chọn thiết kế dựa trên kiểm chứng chéo trong DS1.
- Bài 4 lớp (N, L, R, V) và lớp S đã thử, thất bại khi chia theo bệnh nhân vì quá ít người mang mỗi loại.

## Chưa làm
- Chưa chạy `chay.do` trên ModelSim. Chưa tổng hợp Quartus (LUT, DSP, Fmax). Chưa chạy trên bo thật.
- Đỉnh R lấy từ nhãn của bác sĩ, chưa tự dò. RR sau làm kết quả trễ một nhịp.
