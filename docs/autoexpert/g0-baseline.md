# GĐ0: mốc so sánh

Tài liệu này ghi mốc của GĐ0: kết quả 3D của tác giả AutoExpert và engine cũ, chấm trên `val4` và `val`.
Bảng mốc (GĐ0-15) ở mục đầu tiên.

## Bảng mốc (GĐ0-15)

Chạy ngày 06/12/2026 bằng `scripts/nuscenes_tune_eval.py --stage eval --author-dir D:/autoexpert` (engine chạy
từng cảnh một). Log: `D:/autoexpert/g0-baseline.log`, số chi tiết trong `D:/autoexpert/eval/`.

- mAP: tác giả không lọc điểm; engine dùng ngưỡng mặc định của adapter (0).
- Hộp dùng được ngay ("ready"): tác giả lọc điểm ≥ 0,26. Không kiểm ID vì file của tác giả không có track ID,
  nên engine cũng được chấm không kiểm ID để so cho công bằng.
- Lật 180°: "VRU" là người đi bộ và xe hai bánh; "xe đỗ" là xe đứng yên đã khớp với GT.
- "18 class (bài báo)" là min precision/recall = 0,1, xem mục kiểm chéo.

### `val` (150 cảnh, 6.019 mẫu, 123.157 hộp GT ở 10 class)

| Hàng | mAP | mAOE | mASE | Lật VRU | Lật xe đỗ | Ready | Cần sửa | Thiếu | Hộp thừa/mẫu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine cũ, 10 class | 0,195 | 1,074 | 0,430 | 16,7% | 27,9% | 6,2% | 41,8% | 52,0% | 4,8 |
| Tác giả, 18 class (LT3D) | 0,249 | 1,173 | 0,554 | 18,5% | 15,9% | 4,6% | 50,0% | 45,3% | 13,3 |
| Tác giả, 18 class (bài báo) | 0,191 | | | | | | | | |
| Tác giả gộp về 10 class | 0,269 | 1,052 | 0,488 | 18,4% | 15,9% | 4,7% | 50,8% | 44,5% | 10,2 |

Engine có kiểm ID: ready 6,1%, 2.155 hộp hỏng vì ID.

### `val4` (4 cảnh, 162 mẫu, 4.849 hộp GT ở 10 class)

| Hàng | mAP | mAOE | mASE | Lật VRU | Lật xe đỗ | Ready | Cần sửa | Thiếu | Hộp thừa/mẫu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine cũ, 10 class | 0,289 | 1,269 | 0,416 | 18,0% | 48,3% | 6,2% | 52,1% | 41,7% | 5,1 |
| Tác giả, 18 class (LT3D) | 0,356 | 1,221 | 0,534 | 9,4% | 21,4% | 5,7% | 54,9% | 39,3% | 15,1 |
| Tác giả, 18 class (bài báo) | 0,303 | | | | | | | | |
| Tác giả gộp về 10 class | 0,344 | 1,299 | 0,512 | 9,1% | 21,4% | 5,8% | 56,1% | 38,0% | 11,2 |

Kết luận:

- So cùng 10 class trên `val`, tác giả hơn engine cũ 7,4 điểm mAP (0,269 so với 0,195), và lật hướng ở xe đỗ
  ít hơn hẳn (15,9% so với 27,9%).
- Lật hướng ở VRU thì không hơn: trên `val`, tác giả 18,4%, engine 16,7%. Kết quả 9% trên `val4` chỉ đúng với
  4 cảnh đó, không đại diện cho cả `val`.
- Tỉ lệ hộp dùng được ngay đều thấp: tác giả 4,7%, engine 6,2%. Tác giả thiếu ít hộp hơn (44,5% so với 52,0%)
  nhưng nhiều hộp phải sửa hơn và gấp đôi hộp thừa. Lỗi kích thước là nhiều nhất ở cả hai bên, vì file này là
  bản MHT, mỗi class chỉ có một kích thước. Đây chính là phần v-MHT (GĐ1) nhắm tới.
- Kiểm tra cách chạy từng cảnh: `mini_val` (mAP 0,4396) và `val4` (0,2887) ra đúng số của lần chạy cũ.

## Kết quả 3D của tác giả

- File: `3D_results.json`, 415 MB, Google Drive id `1aqK5FFMZhofyxYRVvQ1TfTUuz2YhHOAq`. Trên máy này để ở
  `D:\autoexpert\raw\` (ngoài repo). Bản đã lọc: `D:\autoexpert\3D_results_{val4,val}.json`, tạo bằng
  `scripts/autoexpert_filter_results.py`.
- Định dạng nộp nuScenes: `{meta, results: {sample_token: [box]}}`. Mỗi hộp có `translation` (hệ global),
  `size` theo thứ tự [w, l, h], `rotation` (quaternion wxyz, chỉ có yaw), `velocity` (luôn bằng 0),
  `detection_name` (18 class LT3D), `detection_score` (0,06–0,82), `attribute_name`. Không có track ID.
- Phủ đủ 150 cảnh val: 6.019 mẫu, 1.256.312 hộp, trung bình 209 hộp mỗi mẫu.
- Đổi sang LIDAR_TOP bằng `app/modules/lidar_3d/autoexpert_results.py` (`author_preds`). Hàm này dùng chung
  `global_box_to_lidar` với `load_gt`, nên GT và kết quả tác giả đi qua cùng một phép đổi.

## Kiểm chéo với bài báo (GĐ0-16)

Chấm toàn bộ file của tác giả (không lọc điểm) trên đủ 150 cảnh val, 18 class, nội suy như devkit. Chạy
ngày 05/12/2026.

| Cấu hình chấm | mAP | mATE | mASE | mAOE |
| --- | --- | --- | --- | --- |
| `detection_lt3d.json` (min precision/recall = 0) | 0,249 | 0,629 | 0,554 | 1,173 |
| min precision/recall = 0,1 (như config nuScenes chuẩn) | **0,191** | 0,629 | 0,554 | 1,173 |
| Bài báo, MHT | 0,192 | | | 1,130 |
| Bài báo, v-MHT | 0,219 | | ≈ 0,535 | 0,994 |

Kết luận:

- Với min precision/recall = 0,1, mAP ra 19,1, khớp số MHT của bài báo (19,2). Như vậy bài báo chấm với ngưỡng
  0,1; cấu hình 0/0 lấy từ `detection_lt3d.json` cho mAP cao hơn khoảng 6 điểm.
- File này là bản MHT, không phải v-MHT: mỗi class chỉ có đúng một bộ kích thước (kích thước trung bình của
  class, không chỉnh theo từng vật như v-MHT). mAOE 1,173 cũng gần số MHT (1,130) hơn số v-MHT (0,994).
- Hệ quả: khi báo mAP 18 class để so với bài báo, dùng min precision/recall = 0,1. Bảng mốc GĐ0-15 sẽ ghi cả
  hai cấu hình.

AP từng class (cấu hình `detection_lt3d.json`): car 0,438; truck 0,236; trailer 0,020; bus 0,314;
construction_vehicle 0,159; bicycle 0,279; motorcycle 0,510; emergency_vehicle 0,129; adult 0,632;
child 0,053; police_officer 0,036; construction_worker 0,312; stroller 0,445; personal_mobility 0,129;
pushable_pullable 0,053; debris 0,001; traffic_cone 0,573; barrier 0,167. Mọi class đều có GT trên val.

## Ngưỡng điểm: 0,26

Phần lớn hộp có điểm thấp và trùng nhau, nên trước khi chấm cần bỏ hộp dưới một ngưỡng điểm. Ngưỡng được chọn
một lần trên `val4` (4 cảnh, 162 mẫu), là ngưỡng cho F1@2m cao nhất, rồi giữ cố định
(`AUTHOR_SCORE_THRESHOLD`). Chấm ngày 05/12/2026:

- 18 class: theo config LT3D (`class_range`, min precision/recall = 0, nội suy như devkit).
- 10 class: gộp bằng `LT3D_TO_DET`, cấu hình chấm 10 class mặc định.

| Ngưỡng | Hộp/mẫu | mAP 18 | mAP 18 (tính cả class không có GT) | P@2m | R@2m | F1 18 | mAP 10 | F1 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0,06 | 230,2 | 0,356 | 0,238 | 0,125 | 0,747 | 0,215 | 0,344 | 0,272 |
| 0,15 | 124,3 | 0,353 | 0,235 | 0,206 | 0,722 | 0,320 | 0,341 | 0,387 |
| 0,20 | 64,7 | 0,346 | 0,231 | 0,366 | 0,683 | 0,477 | 0,333 | 0,539 |
| 0,24 | 43,7 | 0,323 | 0,216 | 0,502 | 0,636 | 0,561 | 0,316 | 0,609 |
| 0,25 | 40,5 | 0,321 | 0,214 | 0,527 | 0,626 | 0,572 | 0,312 | 0,618 |
| **0,26** | **37,4** | **0,315** | **0,210** | **0,549** | **0,607** | **0,577** | **0,305** | **0,621** |
| 0,27 | 34,9 | 0,309 | 0,206 | 0,566 | 0,585 | 0,575 | 0,298 | 0,621 |
| 0,28 | 32,7 | 0,301 | 0,201 | 0,585 | 0,567 | 0,576 | 0,286 | 0,618 |
| 0,30 | 28,2 | 0,288 | 0,192 | 0,620 | 0,522 | 0,567 | 0,272 | 0,600 |
| 0,40 | 12,8 | 0,199 | 0,133 | 0,804 | 0,325 | 0,463 | 0,146 | 0,467 |
| 0,50 | 4,6 | 0,116 | 0,078 | 0,824 | 0,125 | 0,217 | 0,063 | 0,210 |

Ghi chú:

- F1 gần như không đổi trong khoảng 0,26–0,28. Ngưỡng 0,26 cao nhất cho cả 18 lẫn 10 class.
- mAP giảm khi ngưỡng tăng vì mất recall. Khi so mAP với bài báo, dùng ngưỡng thấp nhất (0,06); ngưỡng 0,26
  dùng cho thước đo "hộp dùng được ngay", vốn chỉ tính hộp thực sự được đưa cho người gán nhãn.
- Sơ bộ trên `val4`, cùng cấu hình 10 class: tác giả mAP 0,344 ở ngưỡng 0,06; engine cũ mAP 0,289.
  Số đầy đủ ở bảng mốc phía trên.
