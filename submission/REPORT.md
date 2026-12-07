# LAB 21 · LoRA SFT trên LogiX

**Nhóm** · Chờ xác nhận trong [TEAM.md](../TEAM.md) · **AI đã dùng** · Codex

**Máy và model** · Windows, RTX 3060 Laptop 6 GB, Qwen/Qwen3-0.6B, BF16 trên CUDA

**Repo** · `K5-L3B-Track3-Day21-PhamTranQuoc-2A202604113-LoRASFT`

**Adapter live** · Train trong lần chạy này từ Qwen `c1899de` · **Link tải** · Chờ đích lưu trữ [Checksum](../results/artifacts.json)

## 1 · Mask audit

Mẫu `A-0002`, bước 3/4, có 37/1.194 token mang loss ở mode `decision`. Prompt inference là tiền tố của dòng train. Chờ nhận xét của nhóm về đoạn quyết định và tool result. [Mask audit](mask_audit.md)

## 2 · Train

Lọc verdict giữ 782/1.058 trajectory, còn 727 sau khử trùng. Split theo `task_id` có giao train–dev bằng 0 và cả 113 nhóm SQL cùng đáp án đều nằm trọn trong một split. Run chính dùng 1.040 dòng tool, r=16, α=32, all-linear, LR 2e-4, một epoch, batch 4 × tích lũy 2, seed 21. Train 25,2 phút và cập nhật 10.092.544 tham số. Loss ở bước 5 và 130 là 0,6836 và 0,0049, đo mức độ khớp dữ liệu train. [Kiểm dữ liệu](../results/data_audit.json) · [Metadata train](../results/train_meta.json)

## 3 · So sánh trên cùng dev ID

20 dev ID mỗi contract, k=3, nhiệt độ 0,7. Các run chấm live.

| Contract | Run | Prompt | pass^k | Token/lượt PASS |
|---|---|---|---:|---:|
| Tool | Base | zero | 0.20 | 7.953 |
| Tool | Base tốt nhất | few | 0.35 | 10.776 |
| Tool | Adapter | zero | 0.95 | 3.025 |
| SQL | Base → adapter tool | few → few | 0.15 → 0.45 | 1.785 → 1.134 |

Chênh lệch SQL là +30 điểm phần trăm. Ở task `A-0036`, hai lượt adapter trượt vì chưa đổi trạng thái xe theo yêu cầu. Kết luận chờ nhóm diễn giải. [Bảng trial và so sánh](../results/summary.md)

## 4 · Export

| File | MB | pass^k |
|---|---:|---:|
| Adapter HF | — | 0.95 |
| `n21-f16.gguf` | 1.198,2 | 1.00 |
| `n21-Q8_0.gguf` | 639,4 | 1.00 |
| `n21-Q4_K_M.gguf` | 396,7 | 1.00 |

Cả ba GGUF có chat template và chạy qua llama-server `b12977` trên cùng 20 ID tool, mỗi ID ba lượt. Trên lát cắt này, cả ba đạt thêm 5 điểm phần trăm so với HF. [Round-trip và checksum](../results/export.json)

## 5 · Điều chúng tôi chưa chắc

Mỗi contract có 20 dev ID trong phép đo và mỗi cấu hình chỉ chạy một seed train. Prompt base được chọn theo điểm trên tập dev dùng để so sánh. HF và llama-server có thể lấy mẫu khác nhau với cùng nhiệt độ.
