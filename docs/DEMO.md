# Kịch bản demo và cách đo

Tài liệu cho buổi trình bày: một vòng **dựng → duyệt → soát → nộp** trong CVAT, và cách lấy các
số mentor yêu cầu (giây mỗi cuboid, tỷ lệ chấp nhận không sửa, tỷ lệ lật 180°, độ chính xác của QC).

## Chuẩn bị

- CVAT đã deploy bằng `./cvat-ui-integration/build-and-deploy.sh` (giao diện có Auto Label, review
  tools, theme). Kiểm tra: `curl -s http://localhost:8080/autolabel/api/health`.
- Một task nuScenes có calib camera trong file PCD (tạo bằng `scripts/nuscenes_prepare_cvat_task.py`).
  Camera tự nổi và hộp chiếu lên ảnh **chỉ chạy khi PCD có calib**.
- Label có thuộc tính `lqs_flag`, `lqs_score`, `size_clamped` (script tạo task đã thêm sẵn) để QC
  đọc được độ tin cậy của prelabel.

## Kịch bản demo (khoảng 6 phút)

1. **Vấn đề (1 phút).** Mở một frame trống, vẽ tay một cuboid cho một chiếc xe: kéo hộp, chỉnh ở 3
   view Top/Side/Front, mở từng ảnh camera để xác nhận class. Bấm giờ để người xem thấy vì sao chậm.
2. **Dựng tự động (1 phút).** Bấm **Auto Label** trên header → chọn task → *Start Auto-Labeling* →
   *Upload to Original CVAT Task* → *Reload CVAT*. Prelabel xuất hiện cho cả chuỗi frame, có track.
3. **Duyệt (2 phút).** Bấm vào một chiếc truck: các camera thấy nó tự dồn lên đầu ("best view",
   "sees it #2"…), hộp được chiếu lên ảnh để đối chiếu. Chỉnh nhanh một hộp sai, chấp nhận các hộp
   đúng. Thời gian duyệt được ghi tự động.
4. **Soát (1 phút).** Mở lại Auto Label → mục **5. Auto QC** → *Run Auto QC*. Danh sách lỗi xếp
   POOR trước; mục "Check first" là prelabel chưa ai sửa mà pipeline kém tin cậy. Bấm một lỗi: CVAT
   nhảy tới đúng frame, chọn sẵn hộp.
5. **Kết quả (1 phút).** Mục **6. Review timing**: giây mỗi hộp và tỷ lệ chấp nhận không sửa, tách
   prelabel (`auto`) với hộp vẽ tay (`manual`). Đặt cạnh số vẽ tay ở bước 1 và bảng số bên dưới.

## Đo baseline vẽ tay so với duyệt prelabel

- 3–5 người, cùng 2 scene (khoảng 10 frame mỗi scene), mỗi người làm một scene bằng vẽ tay và scene
  còn lại bằng duyệt prelabel, đổi chéo giữa các người để triệt tiêu chênh lệch giữa hai scene.
- Mỗi người đăng nhập bằng tài khoản riêng: log thời gian tách theo người (`by_user`).
- Sau phiên đo: dashboard mục 6 → *Download CSV*, hoặc
  `curl http://localhost:8080/autolabel/api/review-log/<job_id>/summary`.
- **Giới hạn cần nói rõ khi trình bày:** log tính thời gian từ lúc hộp đã tồn tại và được chọn. Với
  hộp vẽ tay, thời gian kéo vẽ trước khi hộp xuất hiện không được tính, nên nên bấm giờ thêm cho toàn
  phiên (tổng thời gian / số hộp) để so công bằng. Hộp chỉ lướt qua (dưới 2 giây, không sửa) được
  tách riêng, không tính là "đã duyệt".

## Số đo chất lượng

| Câu hỏi | Lệnh | Kết quả lưu ở |
| --- | --- | --- |
| Hộp máy dựng dùng được không? (mAP, ATE/ASE/AOE theo khoảng cách) | `python scripts/nuscenes_tune_eval.py --stage eval` | `datasets/nuscenes_cvat/eval/tuned_*.json` |
| Pose có giúp hướng người không? (tỷ lệ lật 180°, riêng người đứng yên) | chạy thêm `--stage eval --vru-heading-mode simplified` | in bảng so `full` và `simplified` |
| QC có bắt đúng lỗi không? | `python scripts/qc_tune.py --job-id <id>` | in bảng recall theo loại lỗi và tỷ lệ báo nhầm |

Cần bộ nuScenes v1.0-mini tại `datasets/nuscenes` (`https://www.nuscenes.org/data/v1.0-mini.tgz`,
4,2 GB, giấy phép CC BY-NC-SA 4.0, chỉ dùng phi thương mại). Báo cáo số theo khoảng cách và theo
class, nói rõ pipeline yếu ở đâu.

### Kết quả eval trên nuScenes v1.0-mini (02/12/2026)

`mini_val` = 2 scene không dùng để tinh chỉnh (scene-0103, scene-0916), 81 frame, 3394 hộp GT.
scene-0061 nằm trong phần dùng để tinh chỉnh nên chỉ để tham khảo.

| Tập | mAP | NDS_proxy | P@2m | R@2m | F1@2m |
| --- | --- | --- | --- | --- | --- |
| mini_val | 0,443 | 0,453 | 0,829 | 0,634 | 0,718 |
| scene-0061, 39 frame | 0,295 | 0,332 | 0,719 | 0,458 | 0,559 |

Bảng trên được cập nhật ngày 04/12/2026, sau khi thêm dọn cuối chuỗi và tracking "đứng yên trước"
(`docs/TRACKING.md`). Các bảng dưới vẫn là số ngày 02/12/2026.

Tỷ lệ lật 180° (hộp đúng vị trí nhưng hướng lệch hơn 150°), người + xe 2 bánh:

| Tập | Pose đầy đủ | Pose rút gọn | Rút gọn, chỉ 2D |
| --- | --- | --- | --- |
| mini_val, tất cả | **17,3%** (155/896) | 21,7% (192/885) | 22,0% (195/886) |
| mini_val, dưới 20 m | 19,7% | 25,9% | 26,4% |
| mini_val, 20–30 m | 13,4% | 15,5% | 15,5% |
| mini_val, trên 30 m | 11,8% | 10,5% | 10,5% |
| mini_val, vật đứng yên | 21,7% (70/322) | 29,7% (93/313) | 31,6% (99/313) |
| scene-0061, 39 frame | 17,0% | 11,3% | — |

**Kết luận:** trên tập không dùng để tinh chỉnh, bản rút gọn (pose chỉ quyết định hướng, chia 8
hướng theo tia nhìn camera) **không** giảm được tỷ lệ lật so với bản pose đầy đủ, chỉ ngang ở xa
hơn 30 m. Bỏ hẳn bước dựng vai/hông lên 3D cũng cho kết quả tương tự, nên nguyên nhân không nằm ở
bước dựng 3D mà ở việc thay hướng liên tục và các lớp chống lật của bản đầy đủ bằng hướng làm tròn.
Pipeline giữ `vru_heading_mode="full"` làm mặc định; bản rút gọn vẫn để chọn được để so tiếp.

Chạy lại: `python scripts/nuscenes_tune_eval.py --stage eval` rồi thêm
`--vru-heading-mode simplified` (cần `PYTHONPATH` trỏ tới thư mục `pose-frustum-3d`).

### Kết quả chỉnh ngưỡng QC đã có (02/12/2026)

Chạy `scripts/qc_tune.py` trên 2 job trong CVAT, coi nhãn hiện có là đúng, cố tình gây khoảng 8%
lỗi mỗi loại, lấy trung bình 3 lần gây lỗi. Ngưỡng mặc định: lơ lửng/chìm 0,30 m, trùng IoU 0,30.

| Job | Số hộp | Kích thước | Lơ lửng/chìm | Trùng | Lật 180° | Báo nhầm thêm |
| --- | --- | --- | --- | --- | --- | --- |
| 49 (nuScenes, 104 track) | 277 | 92% | 100% | 91% | 96% | 0,4% |
| 55 (task 62, không track) | 142 | 94% | 91% | 97% | — | 0% |

Lỗi kích thước còn sót là các hộp bị kéo nhưng vẫn nằm trong khoảng hợp lệ của class và không thuộc
track (luật nhất quán kích thước trong track không áp dụng được).
