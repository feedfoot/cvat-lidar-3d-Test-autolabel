# GĐ1: đo VLM trên hộp GT

Đo VLM đoán hướng nhìn (đầu/đuôi) và kích thước của vật nuScenes đúng bao nhiêu, trên hộp GT, trước khi đưa VLM
vào pipeline. Chạy ngày 06/12/2026 bằng `scripts/vlm_probe_gt.py`, prompt `v2`. Số liệu chi tiết trong
`workspaces/vlm_probe/report.json` (không commit), tạo bằng `--stage report` từ cache
`workspaces/vlm_cache/probe.jsonl`.

## Cách đo

- Mẫu: 254 vật trên nuScenes-mini (10 cảnh), seed 0, mỗi vật một hộp, tối đa 20 vật mỗi ô (5 nhóm × 3 khoảng
  cách). Chỉ lấy hộp có visibility ≥ 40% và ít nhất 1 điểm LiDAR.

  | Nhóm | <20 m | 20–40 m | >40 m | Ban đêm |
  | --- | --- | --- | --- | --- |
  | Xe con đỗ | 20 | 20 | 20 | 5 |
  | Xe con chạy | 20 | 20 | 20 | 27 |
  | Người đi bộ | 20 | 20 | 20 | 17 |
  | Xe 2 bánh | 14 | 14 | 6 | 9 |
  | Xe tải/buýt | 9 | 15 | 16 | 5 |

- Ảnh: camera thấy vật to nhất, khung xanh quanh hình chiếu 8 góc hộp GT. Hai biến thể: ảnh nguyên và ảnh cắt
  (crop, gấp 3 khung, tối thiểu 512 px).
- Nhãn thật: từ yaw GT và tia camera → tâm vật (rear / front / left_side / right_side, mỗi loại 90°).
- **Đúng đầu/đuôi:** hướng suy từ câu trả lời lệch yaw GT dưới 90°. "unknown" và câu trả lời lỗi tính là sai.
- Model: Gemini API (`google-genai` 3.7.0, Interactions API, structured output, `store=False`), mỗi model ở mức
  thinking thấp nhất. Thêm `gemini-3.8-flash` ở thinking `high` cho người đi bộ và xe 2 bánh.
- Ngưỡng G1: ≥ 85% với xe con và xe tải/buýt, ≥ 88% với người đi bộ và xe 2 bánh.

## Đúng đầu/đuôi theo nhóm

Ảnh crop (ảnh nguyên trong ngoặc). 1.712 câu trả lời, tất cả là JSON hợp lệ.

| Nhóm (ngưỡng) | `gemini-4-hydrogen` low | `gemini-3.8-flash` low | `gemini-3.1-flash-lite` minimal | `gemini-3.8-flash` high |
| --- | --- | --- | --- | --- |
| Xe con, 120 (85%) | **91,7%** (90,8%) | **95,0%** (90,0%) | 80,8% (80,0%) | |
| — đỗ, 60 | 91,7% | 93,3% | 75,0% | |
| — chạy, 60 | 91,7% | 96,7% | 86,7% | |
| Xe tải/buýt, 40 (85%) | **95,0%** (92,5%) | **95,0%** (85,0%) | 72,5% (65,0%) | |
| Người đi bộ, 60 (88%) | 53,3% (40,0%) | 66,7% (68,3%) | 73,3% (68,3%) | 70,0% (65,0%) |
| Xe 2 bánh, 34 (88%) | 76,5% (61,8%) | 76,5% (73,5%) | 58,8% (61,8%) | 70,6% (67,7%) |

- Ảnh crop tốt hơn hoặc bằng ảnh nguyên ở gần như mọi ô.
- `gemini-4-hydrogen` trả "unknown" rất nhiều với người đi bộ: 24/60 (crop), 27/60 (ảnh nguyên). Các model khác
  hiếm khi trả "unknown".
- Thinking `high` không giúp: người đi bộ +3,3 điểm, xe 2 bánh −5,9 điểm, trong khi chi phí gấp 4.
- Tham chiếu: tool hiện tại đúng khoảng 57% với xe đỗ và 83% với người đi bộ (suy từ tỷ lệ lật). VLM tốt hơn hẳn
  với xe đỗ, nhưng kém hơn với người đi bộ.
- Mẫu nhỏ: khoảng tin cậy 95% (Wilson) của 95,0% trên 120 xe con là 89,5–97,7%, trên 40 xe tải/buýt là 83,5–98,6%.
  Xe tải/buýt đạt ngưỡng nhưng chưa chắc chắn.

## Theo khoảng cách

Ảnh crop, mức thinking thấp nhất (số vật trong ngoặc).

| Nhóm | Model | <20 m | 20–40 m | >40 m |
| --- | --- | --- | --- | --- |
| Xe con | `gemini-3.8-flash` | 98% (40) | 98% (40) | 90% (40) |
| Xe con | `gemini-4-hydrogen` | 95% | 90% | 90% |
| Xe tải/buýt | `gemini-3.8-flash` | 100% (9) | 100% (15) | 88% (16) |
| Người đi bộ | `gemini-3.8-flash` | 90% (20) | 50% (20) | 60% (20) |
| Người đi bộ | `gemini-4-hydrogen` | 85% | 60% | 15% |
| Xe 2 bánh | `gemini-3.8-flash` | 86% (14) | 64% (14) | 83% (6) |
| Tất cả | `gemini-3.8-flash` | 94% (83) | 82% (89) | 82% (82) |
| Tất cả | `gemini-3.1-flash-lite` | 76% | 78% | 71% |

Người đi bộ dưới 20 m đạt 85–90%, gần ngưỡng; từ 20 m trở ra thì sụt mạnh, vì người xa chỉ còn vài chục pixel.

## Ngày và đêm

Ảnh crop, `gemini-3.8-flash` low.

| Nhóm | Ngày | Đêm |
| --- | --- | --- |
| Xe con | 93% (88) | 100% (32) |
| Xe tải/buýt | 97% (35) | 80% (5) |
| Người đi bộ | 77% (43) | 41% (17) |
| Xe 2 bánh | 80% (25) | 67% (9) |
| Tất cả | 88% (191) | 78% (63) |

Ban đêm xe con vẫn tốt (đèn trước/sau cho biết hướng), người đi bộ thì kém hẳn.

## Kích thước

Sai số tương đối trung bình của dài/rộng/cao, và ASE (1 − IoU khi đã căn tâm và hướng, như nuScenes), ảnh crop.
"Prior" là kích thước trung bình của class trong `qc_rules._PRIORS`.

| Nhóm | Model | Sai số VLM | Sai số prior | ASE VLM | ASE prior |
| --- | --- | --- | --- | --- | --- |
| Xe con | `gemini-3.8-flash` | 6,9% | 6,6% | 0,186 | 0,172 |
| Xe con | `gemini-4-hydrogen` | 6,3% | 6,6% | 0,169 | 0,172 |
| Xe tải/buýt | `gemini-3.8-flash` | **9,2%** | 15,7% | **0,224** | 0,351 |
| Xe tải/buýt | `gemini-4-hydrogen` | 11,3% | 15,7% | 0,269 | 0,351 |
| Người đi bộ | `gemini-3.8-flash` | 13,1% | 14,3% | 0,304 | 0,312 |
| Người đi bộ | `gemini-3.1-flash-lite` | 20,1% | 14,3% | 0,467 | 0,312 |
| Xe 2 bánh | `gemini-3.8-flash` | 15,6% | 16,1% | 0,342 | 0,351 |

VLM chỉ thực sự tốt hơn prior với xe tải/buýt, nhóm có kích thước khác nhau nhiều nhất (xe tải nhỏ, xe buýt dài).
Với xe con, kích thước của VLM ngang hoặc kém prior một chút.

## Thời gian, token và chi phí

Giá Gemini API ngày 06/12/2026 (`gemini-3.8-flash` gấp đôi từ 01/01/2027). Một vật = một lần gọi với ảnh crop.

| Model, thinking | Lần gọi | Giây/lần | Token vào / ra / thinking | $ mỗi vật | $ đã dùng |
| --- | --- | --- | --- | --- | --- |
| `gemini-4-hydrogen` low | 508 | 4,2 | 1.799 / 57 / 275 | 0,0052 | 2,64 |
| `gemini-3.8-flash` low | 508 | 4,5 | 1.485 / 38 / 161 | 0,0019 | 0,95 |
| `gemini-3.1-flash-lite` minimal | 508 | 1,7 | 1.485 / 50 / 0 | 0,0005 | 0,23 |
| `gemini-3.8-flash` high | 188 | 14,7 | 1.485 / 39 / 1.609 | 0,0073 | 1,37 |

Tổng đã dùng ở GĐ1: **$5,18** trên ngân sách VLM $20. Với Batch API (rẻ 50%), `gemini-3.8-flash` low tốn khoảng
$0,0009 mỗi track nếu hỏi một lần ở frame neo.

## Cổng G1

- **Nhóm dùng VLM:** xe con (đỗ và chạy) và xe tải/buýt, với `gemini-3.8-flash`, thinking `low`, ảnh crop. Đây là
  model rẻ nhất đạt G1 ở cả hai nhóm.
- **Không dùng VLM:** người đi bộ và xe 2 bánh. Cả 3 model đều trượt, kể cả khi tăng thinking lên `high`, nên user
  quyết định bỏ (06/12/2026); không thử `gemini-4-neon`. Hai nhóm này giữ cách chọn hướng hiện tại (pose, vận tốc).
- **Kích thước của VLM:** chỉ dùng cho xe tải/buýt; xe con dùng kích thước như hiện nay.
- Lưu ý khi sang GĐ2: mẫu lấy từ nuScenes-mini (10 cảnh), các ô nhỏ (xe tải/buýt chỉ 40 vật, ban đêm 5 vật). Kết
  quả trên tập cổng ở GĐ2 mới là số quyết định.
