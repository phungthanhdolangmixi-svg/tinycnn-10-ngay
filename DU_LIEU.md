# Nguồn và giấy phép dữ liệu

`bai_lam/data/nhip.npz`, `loi_giai/data/nhip.npz` và các file `loi_giai/verilog/hex/` chứa nhịp tim được trích và biến đổi từ **MIT-BIH Arrhythmia Database v1.0.0** (PhysioNet), phát hành theo **Open Data Commons Attribution License v1.0**.

- Trang gốc: https://physionet.org/content/mitdb/1.0.0/ (DOI: https://doi.org/10.13026/C2F305)
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng in Med and Biol 20(3):45-50, 2001.
- Pollard T, et al. PhysioNet as a global platform for biomedical research. Nature Health, 2026. https://doi.org/10.1038/s44360-026-00096-z

## Đã biến đổi những gì
- Bỏ 4 bản ghi có máy tạo nhịp (102, 104, 107, 217), còn 44 bản ghi. Dùng chuyển đạo MLII.
- Cắt 256 mẫu quanh mỗi đỉnh R, cộng từng nhóm 8 mẫu thành 32 điểm (`x`).
- Tính 2 đặc trưng RR (`rr`), nhãn (`y`: 0 không V, 1 là V hoặc E, 2 là F hoặc Q, không dùng), số bản ghi (`bn`).

Tài liệu dùng để học CNN và phần cứng, không dùng để chẩn đoán.
