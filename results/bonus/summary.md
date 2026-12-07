# Bonus Lab 21

HF, k=3, T=0.7, batch=8. B1 và B2 dùng lại 20 ID tool và 20 ID SQL của CP3.
Các biến thể dùng seed train 21. B1 giữ α=32 nên α/r thay đổi theo rank.

## B1 · Rank × learning rate

Ô trung tâm dùng lại run chính. Tám cấu hình còn lại chưa chạy vì thời gian train dự kiến vượt khung buổi lab. Hồ sơ bonus dùng B2, B3 và B4.

| r / LR | 5e-5 | 2e-4 | 5e-4 |
|---|---:|---:|---:|
| 4 | chờ | chờ | chờ |
| 16 | chờ | 0.95 | chờ |
| 64 | chờ | chờ | chờ |

| r | LR | α/r | Params | Phút train | Token/PASS | Trial |
|---:|---:|---:|---:|---:|---:|---|
| 16 | 0.0002 | 2 | 10,092,544 | 25.20 | 3025 | [JSON](../adapted-tool-zero.json) |

- Phép đo dùng một seed train. Chênh lệch quan sát được có thể thay đổi theo seed.

## B2 · Train tool và SQL

| Run | pass^k | pass1 | Token/PASS | Trial |
|---|---:|---:|---:|---|
| tool | 1.00 | 1.0000 | 3052 | [JSON](b2/dual-tool.json) |
| sql | 0.80 | 0.8333 | 610 | [JSON](b2/dual-sql.json) |
| base-orders | 0.05 | 0.2000 | 637 | [JSON](b2/base-orders.json) |
| dual-orders | 0.05 | 0.1167 | 1065 | [JSON](b2/dual-orders.json) |

Độ thay đổi pass^k của C là +0.00 điểm phần trăm.
Adapter dual học 1,040 dòng tool và 367 dòng SQL từ LogiX. C đo trích bốn trường từ đơn hàng tiếng Việt.
Scorer JSON đối chiếu các trường tham chiếu và có thể chấp nhận trường dư.
[Benchmark và overlap](b2/benchmark.json) · [Cấu hình train dual](b2/train_meta.json)

Trên C, số lượt PASS giảm từ 12/60 còn 7/60 và token/lượt PASS tăng từ 637 lên 1.065. Ở lượt `ord-0042/0`, đơn yêu cầu hai tai nghe gửi Huế theo hình thức thường. Base ghi tỉnh `thuế` và giao nhanh. Dual ghi sản phẩm `tiếng trống` và tỉnh `thuế`.

Đối chứng A và B cùng prompt với dual: [base tool zero](../base-tool-zero.json) và [base SQL few](../base-sql-few.json).

## B3 · Attention-only cùng ngân sách

All-linear r=16 dùng 10,092,544 tham số. Chỉ q_proj và v_proj tại r=70, α=140 dùng 10,035,200 tham số (-0.57%). pass^k là 0.95 với all-linear và 1.00 với attention-only.
Token/lượt PASS lần lượt là 3025 và 3052.
Phép đo giữ α/r=2 và số tham số gần nhau. Attention-only tập trung tham số vào q_proj, v_proj. Cấu hình all-linear phân bổ cả vào MLP và các phép chiếu attention khác. Phép đo có một seed.
[Shape và chi phí](b3/budget.json) · [Trial](b3/tool.json) · [Cấu hình train](b3/train_meta.json)

## B4 · Template kwargs

Cùng Q4_K_M, pass^k đổi từ 1.00 thành 0.20 (-80.00 điểm phần trăm) khi bỏ enable_thinking=false. Tỷ lệ định dạng là 1.00 → 0.89, tổng token là 183,154 → 159,149.
Bỏ kwargs để template dùng mặc định của model cho phần thinking. Cả hai lượt đo dùng cùng server, file GGUF và tham số lấy mẫu.
Khi bỏ kwargs, 36 lượt hỏng có lý do `không có câu trả lời cuối`. Chẳng hạn `A-0021/0` dùng hết 160 token sinh trong một lượt và bị checker ghi nhận lỗi đó.
[Đối chiếu](b4/comparison.json) · [Có kwargs](../export-n21-Q4_K_M.json) · [Bỏ kwargs](b4/without-template-kwargs.json)
