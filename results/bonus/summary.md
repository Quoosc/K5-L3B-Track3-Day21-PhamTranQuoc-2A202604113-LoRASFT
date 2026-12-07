# Lab 21 · Kết quả ba thí nghiệm bổ sung

Bài nộp dùng ba thí nghiệm B2, B3 và B4, tương ứng các mục +5, +3 và +2 trong rubric. Mỗi phép đo có 20 ID, mỗi ID chạy ba lượt ở nhiệt độ 0,7. Một ID đạt pass³ khi cả ba lượt đều PASS. Token/lượt PASS tính cả token tiêu ở lượt hỏng. [Giao thức và danh sách ID](protocol.json) · [Kết quả tính lại từ trial](../trial_audit.json) · [Rubric](../../RUBRIC.md)

B1 chỉ có cấu hình trung tâm từ run chính (r=16, LR 2e-4). Tám cấu hình còn lại chưa chạy và B1 không được tính vào hồ sơ bonus.

## B2 · Train cả tool và SQL

Adapter dual học 1.040 dòng tool và 367 dòng SQL. Vì cả hai contract đều đã được train, tôi đo regression trên tác vụ thứ ba là trích bốn trường đơn hàng từ tin nhắn tiếng Việt. Base và dual dùng cùng 20 đơn hàng, prompt zero và scorer JSON. Số trùng exact, near và cùng group đều bằng 0. Scorer chấp nhận trường dư nếu các trường tham chiếu đều đúng. [Dữ liệu benchmark](b2/benchmark.json) · [Metadata train](b2/train_meta.json)

| Tác vụ và model | Prompt | Task đạt cả 3 lượt | Lượt PASS | Token/lượt PASS |
|---|---|---:|---:|---:|
| Tool · dual | zero | 20/20 | 60/60 | 3.052 |
| SQL · dual | few | 16/20 | 50/60 | 610 |
| Đơn hàng · base | zero | 1/20 | 12/60 | 637 |
| Đơn hàng · dual | zero | 1/20 | 7/60 | 1.065 |

Trên đơn hàng, pass³ cùng bằng 0.05. Xét từng lượt, dual giải đúng ít hơn base 5 lượt và tốn thêm 428 token cho mỗi lượt PASS. Chỉ nhìn pass³ sẽ bỏ qua hai thay đổi này. [Trial tool](b2/dual-tool.json) · [Trial SQL](b2/dual-sql.json) · [Trial đơn hàng của base](b2/base-orders.json) · [Trial đơn hàng của dual](b2/dual-orders.json)

Ở lượt đầu của đơn `ord-0042`, người mua đặt hai tai nghe gửi Huế bằng giao thường. Base ghi tỉnh “thuế” và chọn giao nhanh. Dual cũng ghi “thuế” và đổi sản phẩm thành “tiếng trống”. [Đối chứng tool](../base-tool-zero.json) · [Đối chứng SQL](../base-sql-few.json)

## B3 · So sánh các layer đích ở cùng ngân sách tham số

| Layer đích | Rank | α | Tham số trainable | Task đạt cả 3 lượt | Token/lượt PASS |
|---|---:|---:|---:|---:|---:|
| All-linear | 16 | 32 | 10.092.544 | 19/20 | 3.025 |
| Chỉ `q_proj,v_proj` | 70 | 140 | 10.035.200 | 20/20 | 3.052 |

Hai cấu hình có cùng α/r = 2, cùng dữ liệu tool, seed train 21 và cùng 20 dev ID. Cấu hình chỉ gắn LoRA vào hai phép chiếu attention có ít hơn 0,57% tham số, giải ổn định thêm một task và dùng thêm 27 token cho mỗi lượt PASS. Một seed và một task chênh lệch chưa đủ để kết luận cấu hình này luôn tốt hơn all-linear. [Ngân sách và shape](b3/budget.json) · [Train attention-only](b3/train_meta.json) · [Trial attention-only](b3/tool.json) · [Trial all-linear](../adapted-tool-zero.json)

## B4 · Tác động của chat template trên cùng tệp Q4_K_M

| Thiết lập gửi đến llama-server | Task đạt cả 3 lượt | Lượt PASS | Tỷ lệ đúng định dạng | Token/lượt PASS |
|---|---:|---:|---:|---:|
| `enable_thinking=false` | 20/20 | 60/60 | 100% | 3.053 |
| Để template dùng mặc định | 4/20 | 16/60 | 89,29% | 9.947 |

Hai lượt đo dùng đúng một tệp GGUF (cùng SHA-256), server `b12977`, cùng ID và tham số lấy mẫu. Bỏ thiết lập tắt thinking làm pass³ giảm 80 điểm phần trăm. Checker ghi nhận 36 lượt thiếu câu trả lời cuối ở điều kiện mặc định. Ở lượt đầu của `A-0021`, model dùng 160 token đầu ra và kết thúc mà thiếu câu trả lời cuối. Với bài gọi tool này, tôi sẽ giữ `enable_thinking=false` khi triển khai bản Q4_K_M. [So sánh và SHA-256](b4/comparison.json) · [Trial tắt thinking](../export-n21-Q4_K_M.json) · [Trial dùng mặc định](b4/without-template-kwargs.json)
