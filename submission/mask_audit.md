# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở bước 3/4 của task `A-0002`, chỉ 37 trong 1.194 token (3,1%) mang loss, từ thẻ `<tool_call>` của lệnh `assign_vehicle` gán xe `XL-89` cho lô `LX-0260` đến token kết thúc `<|im_end|>`. Danh sách xe do `find_vehicles` trả về là dữ kiện để chọn xe, nên tôi loại các token đó khỏi loss để mô hình học cách ra quyết định từ kết quả truy vấn. Với mode `everything`, cả 1.194 token đều mang loss, khiến mô hình còn phải học cách sinh lại câu hỏi và kết quả của tool. Khi tách mỗi quyết định thành một dòng, prompt inference là tiền tố của dòng train nên mô hình bắt đầu sinh lệnh từ đúng ngữ cảnh mà nó đã học. Nếu render cả trajectory thành một dòng, chỉ 1 trong 4 lượt của mẫu này có tiền tố khớp.
