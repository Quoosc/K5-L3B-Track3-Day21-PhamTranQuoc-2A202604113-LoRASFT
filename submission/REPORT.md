# Lab 21 · LoRA SFT trên LogiX

**Người thực hiện** · Phạm Trấn Quốc · L3B · 2A202604113 · [Hồ sơ bài cá nhân](../TEAM.md)

**Môi trường** · Windows, RTX 3060 Laptop 6 GB · Qwen/Qwen3-0.6B (`c1899de`) · Adapter tự train, đánh giá live

**Công cụ AI đã dùng** · Codex hỗ trợ mã nguồn và biên tập văn bản. Tôi chịu trách nhiệm về việc kiểm tra số liệu, nhận xét và báo cáo.

## 1 · Mask audit

Ở bước 3/4 của `A-0002`, chỉ 37/1.194 token mang loss, gồm lệnh gán xe và token kết thúc. Kết quả tìm xe là dữ kiện đầu vào. Prompt inference khớp tiền tố của dòng train ngay trước quyết định này. [Trích đoạn và nhận xét](mask_audit.md)

## 2 · Dữ liệu và huấn luyện

Trong 1.058 trajectory có 782 lượt PASS, còn 727 sau khử trùng. Tách theo `task_id` cho giao train–dev bằng 0. Tôi dùng 1.040 dòng tool, LoRA all-linear (r=16, α=32), LR 2e-4, một epoch, batch 4 × tích lũy 2, seed 21. Train mất 25,2 phút. Loss giảm từ 0,6836 ở bước 5 xuống 0,0049 ở bước 130. Tôi dùng điểm dev để đánh giá khả năng hoàn thành task. [Kiểm dữ liệu](../results/data_audit.json) · [Metadata train](../results/train_meta.json)

## 3 · Base và adapter trên cùng dev IDs

Mỗi contract có 20 task, mỗi task chạy ba lượt ở nhiệt độ 0,7. Một task đạt pass³ khi cả ba lượt đều PASS. Token/lượt PASS bao gồm cả token đã tiêu ở những lượt hỏng.

| Contract | Base → adapter | pass³ | Token/lượt PASS |
|---|---|---:|---:|
| Tool | Few-shot → zero-shot | 0.35 → 0.95 | 10.776 → 3.025 |
| SQL | Few-shot → few-shot | 0.15 → 0.45 | 1.785 → 1.134 |

Trên tool, few-shot là prompt mạnh nhất của base (zero-shot đạt 0.20). Adapter đạt cả ba lượt trên 19/20 task, so với 7/20 của base. Điểm tăng 60 điểm phần trăm và token/lượt PASS giảm khoảng 72%. Trên SQL chưa train, cùng prompt few-shot, adapter tăng 30 điểm phần trăm. [So sánh](../results/compare.json) · [Các run](../results/summary.md)

## 4 · Chạy lại sau export

| Trên cùng 20 task tool | HF trước export | GGUF F16 | GGUF Q8_0 | GGUF Q4_K_M |
|---|---:|---:|---:|---:|
| Dung lượng (MB) | — | 1.198,2 | 639,4 | 396,7 |
| pass³ | 0.95 | 1.00 | 1.00 | 1.00 |

Cả ba GGUF có chat template và đạt 60/60 lượt PASS qua llama-server `b12977`. Mỗi bản tăng 5 điểm phần trăm so với HF trên cùng tập con. [Kết quả export](../results/export.json) · [Thư mục nộp mô hình trên Google Drive](https://drive.google.com/drive/folders/1u5B23Ar9ybwgMZeABUKwL3Wsf-hmr8Qc?usp=sharing) · [SHA-256 của adapter và GGUF](../results/artifacts.json)

[Adapter ZIP](https://drive.google.com/file/d/1pDub11XEczMpPIpHtbCqwZ0VnQQ8PHz8/view) · [F16](https://drive.google.com/file/d/12w9r-0ELAyJ9EZePTkJZuskj9dIDwaS_/view) · [Q8_0](https://drive.google.com/file/d/1TAqeOa3aNjrKcTs6Irw5yysOtZaBl9aC/view) · [Q4_K_M](https://drive.google.com/file/d/1dyPaRWaAVQPHezJ28F9vInlVzGOvwcYt/view)

**Thí nghiệm bổ sung.** Khi train cả tool và SQL, pass³ trên trích đơn hàng giữ ở 0.05 nhưng số lượt PASS giảm từ 12/60 xuống 7/60. Với ngân sách tham số gần bằng nhau, LoRA chỉ gắn vào `q_proj,v_proj` đạt 1.00 trên tool so với 0.95 của all-linear. Trên cùng tệp Q4_K_M, bỏ `enable_thinking=false` làm pass³ giảm từ 1.00 xuống 0.20. [Bảng B2–B4 và trial](../results/bonus/summary.md) · [Đối soát số liệu](../results/trial_audit.json)

## 5 · Giới hạn của phép đo

Tôi chọn prompt base và so sánh trên cùng 20 task dev mỗi contract, với một seed train. Chênh lệch HF–GGUF chỉ tương ứng một task đạt thêm cả ba lượt. Hai backend có thể lấy mẫu khác nhau nên mức tăng này chưa đủ để kết luận lượng tử hoá cải thiện chất lượng.
