# Kế hoạch: đưa AutoExpert + VLM vào tool auto-label (nuScenes, CVAT local)

05/12/2026, do phiên ý tưởng viết. Đây là kế hoạch, chưa sửa code. Dữ kiện nền nằm ở
`autoexpert-findings-2026-12-04.md` trong cùng thư mục.

Sửa cùng ngày theo ý user: quyết cổng trên nuScenes val thay vì 4 cảnh mini; thêm thước đo "hộp dùng được ngay"; qua cổng nào thì đưa phần đó vào CVAT ngay; đo GroundingDINO bằng kết quả 2D tác giả đã lưu trước khi dựng GPU.

**Đã chốt (05/12/2026):**
- Chỉ nuScenes; dùng lại `PROMPT_MAPS` và trọng số ft-GD của tác giả.
- Engine cũ được thay từng phần, sau khi phần mới qua cổng; nhánh thua xoá ở GĐ6.
- Task CVAT dùng 18 label, làm ở GĐ6 nếu GĐ3 qua cổng.
- VLM là Gemini API qua Google AI Studio (đổi ngày 06/12/2026, thay Ollama cloud; trước đó là Claude API), ngân sách VLM $20 cho cả dự án. Key `GEMINI_API_KEY` để trong `.env`, chỉ dùng key có bật thanh toán (free tier cho Google dùng dữ liệu gửi lên). GĐ1 đo 3 model: `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.1-flash-lite`, mỗi model ở mức thinking thấp nhất; GĐ2 dùng model rẻ nhất đạt G1. Có structured outputs với JSON schema. Mọi model đều trượt G1 thì dừng và hỏi user.
- GĐ5 làm cuối và tuỳ chọn.
- Ngưỡng các cổng giữ như dưới đây, chỉnh lại sau GĐ7 khi có số đo với người.


## Nguyên tắc

- **Mỗi giai đoạn kết thúc bằng một cổng đo.** Phần nào làm số tốt lên thì giữ, làm số kém đi thì gỡ. Không để lại code chết.
- **Hai tập đo:**
  - **Tập cổng: nuScenes val** (150 cảnh, khoảng 6.000 keyframe). Mọi quyết định giữ hay gỡ đều dựa trên tập này. Kết quả 2D và 3D tác giả đã lưu là trên val, nên so thẳng được với AutoExpert. Khi chưa tải đủ thì dùng tạm các cảnh val đã có (vài chục cảnh đã tốt hơn nhiều so với 4 cảnh), ghi rõ số cảnh.
  - **Tập nhanh: 4 cảnh mini thuộc val** (scene-0103, 0553, 0796, 0916, khoảng 160 frame), để chạy hằng ngày khi đang làm; không dùng để quyết cổng. Riêng mini_val (0103, 0916) dùng để so với mốc mAP 0,443 của engine hiện tại. 0553 và 0796 thuộc mini_train mà engine hiện tại đã dùng để tune (`stage_tune`), nên số của engine cũ trên hai cảnh này lạc quan; luôn báo tách theo cảnh.
- **Thước đo chính từ GĐ2: tỷ lệ hộp dùng được ngay**, tức hộp người duyệt nhận luôn, không phải sửa.
  - Khớp hộp máy với hộp GT hợp lệ (qua `_is_valid_gt`) theo khoảng cách tâm 2 m, cùng cách khớp của mAP (`_accumulate_matches`).
  - Một cặp khớp là "dùng được ngay" khi đạt đủ 4 điều: tâm lệch < 0,5 m; yaw lệch < 15° (tính như `_orientation_error_aoe`: barrier theo mod π, traffic_cone bỏ điều này); kích thước khớp ≥ 80% (1 − ASE ≥ 0,8); cùng ID track với hộp đã khớp vật đó ở frame trước (frame đầu của vật thì bỏ qua). Cặp khớp không đạt là "phải sửa".
  - Báo bốn số: dùng được ngay, phải sửa, thiếu (GT không khớp), tính trên tổng hộp GT hợp lệ; và thừa (hộp máy không khớp) mỗi frame, vì hộp thừa cũng tốn công xoá.
  - Tính trên đúng các hộp Auto Label sẽ ghi vào CVAT. mAP vẫn báo để so với bài báo.
  - Các ngưỡng là đề xuất; chỉnh lại sau GĐ7 khi có số giây/cuboid thật.
- **Qua cổng nào thì đưa phần đó vào CVAT ngay.** Phần qua cổng được bật mặc định trong Auto Label và chạy thử trên CVAT local ngay trong giai đoạn đó, nên xong GĐ2 là dùng được. Engine cũ được thay dần từng phần. Nhánh cũ vẫn giữ sau công tắc để đo trước/sau và quay lại khi cần; GĐ6 mới xoá các nhánh đã thua.
- **Số đo ghi vào `docs/autoexpert/`**, mỗi cổng một file, để các nhánh chạy song song không sửa chung một file.
- **Giữ các invariant trong CLAUDE.md:**
  - Tool không ghi vào CVAT; merger ghi mà không xoá việc người đã làm.
  - Thiếu dữ liệu thì báo lỗi rõ, không im lặng chạy tiếp.
  - Chỉ có một bảng kích thước: `tools/limits.py` cùng `qc_rules._PRIORS`.
  - Mọi đổi hình học đi qua `tools/boxes.py`.
  - Không đưa secret hay dữ liệu vào git.
- **API key và GPU:** user thuê hoặc mua khi cần, nên không tính là rủi ro của kế hoạch. Key để trong `.env`, không commit.

## Tổng quan

| GĐ | Tên | Mục tiêu | Công (người·ngày) | Cần xong trước | Cổng |
| --- | --- | --- | --- | --- | --- |
| 0 | Dữ liệu, thước đo, mốc | Tải nuScenes val (tập cổng), evaluator 18 class, thước đo hộp dùng được ngay, bảng mốc, kiểm CVAT | 4 | — | G0 |
| 1 | Đo VLM trên GT | Biết VLM đoán hướng nhìn và kích thước đúng bao nhiêu trước khi viết code vào pipeline | 3 | 0.1 | **G1** |
| 2 | VLM vào pipeline hiện tại | Hướng nhìn và kích thước từ VLM: giảm lật 180° (mini_val: xe đỗ 43%, người 17,3%), bù chiều bị khuất. Qua G2 thì bật trong Auto Label | 5 | G1, 0.7 | G2 |
| 3 | GroundingDINO + 18 class | Detector theo guideline, từ 10 lên 18 class (dùng tên gọi và trọng số tác giả đã làm bằng VLM + few-shot). Đo trước bằng kết quả 2D tác giả đã lưu, chưa cần GPU; số tốt mới dựng worker GPU | 5 | GĐ0 | G3 |
| 4 | SAM + v-MHT | Mask sắc hơn (cần worker GPU của GĐ3); MHT dò vị trí và góc quanh hướng và kích thước VLM đưa; (tuỳ chọn) VLM kiểm class | 5 | GĐ2, GĐ3 | G4 |
| 5 | Phần còn lại của auto3D (tuỳ chọn) | Gộp sweep, điểm S3D, điểm theo track, hướng theo làn | 4 | GĐ4 | G5 |
| 6 | Dọn engine cũ, task 18 label | Các phần mới đã vào CVAT dần từ GĐ2. Ở đây tạo task 18 label, chạy thử, xoá các nhánh cũ đã thua | 2 | GĐ4 | G6 |
| 7 | Đo với người, báo cáo | Giây/cuboid, tỷ lệ nhận nguyên, bảng ablation | 4 | GĐ6 | — |

Tổng khoảng 32 người·ngày, chưa tính thời gian chờ tải val (chạy nền). Có 3 luồng chạy song song: với 3 người mất khoảng 3–4 tuần, với 1 người khoảng 6–7 tuần.

| Luồng | Việc |
| --- | --- |
| A — VLM | GĐ1 → GĐ2 (gồm 2.8 đưa vào CVAT) → 4.2–4.3 |
| B — 2D/GPU | 3.1 replay → (qua G3) 3.5 worker GPU → 4.1 |
| C — dữ liệu/CVAT | GĐ0 (gồm kiểm CVAT, tuần 1) → 3.2–3.3 → GĐ6 → GĐ7 |

## VLM làm gì trong kế hoạch

Sáu vai trò hay được kể cho VLM thật ra là ba việc trong AutoExpert. Mình đề xuất thêm việc thứ tư. Chỉ làm nuScenes (chốt 05/12/2026), nên hai vai trò đầu dùng lại kết quả của tác giả. Nếu sau này có guideline khác: prompt đọc guideline ở Phụ lục A bài báo, config fine-tune có trong repo tác giả, và cần một tập ảnh có nhãn 2D để chọn tên.

| Vai trò | Trong AutoExpert | Chạy khi nào | Bài báo đo được | Trong kế hoạch |
| --- | --- | --- | --- | --- |
| Hiểu guideline chuyên gia, tinh chỉnh prompt lớp | GPT-4o đọc mô tả và ảnh mẫu của từng class, trả 5 tên gọi và kích thước trung bình. Sau đó thử từng tên với GroundingDINO trên tập val có nhãn, giữ tên tốt nhất. Repo chỉ có kết quả (`src/cfg/prompt_cfg.py`), không có script | Một lần cho mỗi guideline | Riêng đổi tên: mAP3D 16,1 → 15,7, NDS 21,3 → 22,1 | GĐ3 dùng kết quả có sẵn, không chạy lại |
| Few-shot adaptation | Fine-tune GroundingDINO bằng 4–8 ảnh mỗi class, dùng tên đã chọn. Đây là huấn luyện detector, không gọi VLM. Repo có config và trọng số | Một lần cho mỗi guideline, cần GPU | Đổi tên + fine-tune: mAP3D 16,1 → 18,2 | GĐ3 dùng trọng số ft-GD, không fine-tune lại |
| Suy luận hình học, giảm lật 180°, hỗ trợ v-MHT | Cùng một lần hỏi VLM cho mỗi vật: hướng nhìn và kích thước riêng (sedan khác SUV), lấy kích thước trung bình class làm mốc, kiểm theo làn đường. Kết quả làm điểm xuất phát cho MHT nên MHT dò hẹp và nhanh hơn. Repo không có phần này | Mỗi vật có điểm 2D > 0,3, lúc chạy. Bài báo chạy batch trên 4 A100, khoảng 0,40 s mỗi sweep | MHT → v-MHT: mAP 19,2 → 21,9, mAOE 1,130 → 0,994, mASE gần như không đổi | GĐ1 đo trên GT, GĐ2 đưa hướng và kích thước vào pipeline hiện tại, GĐ4 v-MHT |
| Kiểm class theo guideline (đề xuất thêm) | VLM đọc định nghĩa class và ảnh, chọn giữa các class dễ nhầm | Mỗi track, chỉ nhóm dễ nhầm | Chưa có | 4.5, tuỳ chọn |

## GĐ0 — Dữ liệu, thước đo và mốc (4 ngày)

| # | Việc | Chi tiết | File / khu vực | Xong khi |
| --- | --- | --- | --- | --- |
| 0.1 | Dữ liệu cho repo Test | Repo này chưa có `datasets/` và `weights/`. Tạo junction `datasets\nuscenes` và `weights` sang repo `cvat-lidar-3d-autolabel` | `resolve_nuscenes_dataroot`, `.gitignore` | `nuscenes_tune_eval.py --stage eval` chạy được ở repo Test |
| 0.2 | Tải tập cổng | Metadata v1.0-trainval và các phần blob có cảnh val; bạn đăng nhập nuscenes.org để tải. Rất nặng (mỗi phần blob vài chục GB): xem dung lượng thật trên trang tải và chỗ trống trên ổ đĩa trước; bắt đầu ngày 1 và cho chạy nền, tải xong phần nào thì đếm cảnh val đủ file đến đó. Loader đã nhận tham số `version`; thêm danh sách 150 cảnh val chính thức (chép từ `splits.py` của nuscenes-devkit) và split `val` | dataroot ngoài git, `nuscenes_dataset.py` | Biết số cảnh val và số keyframe đã đủ file |
| 0.3 | Tải kết quả 3D của tác giả | Chỉ tải thứ GĐ0 cần: kết quả 3D (396,1 MB, link Google Drive trong README tác giả). Thứ khác tải ở giai đoạn dùng nó: kết quả 2D ở 3.1, trọng số ft-GD ở 3.5, SAM ViT-H ở 4.1, map expansion ở 5.3 | `datasets/autoexpert/`; thêm dòng này vào `.gitignore` (hiện chỉ ignore `datasets/nuscenes/` và `datasets/nuscenes_cvat/`) | Ghi kích thước và nguồn file; `git status` không thấy dữ liệu |
| 0.4 | Lọc theo tập đo | Giữ phần kết quả 3D thuộc các cảnh val đã tải (gồm 4 cảnh nhanh), tra theo sample_token (kết quả 2D lọc ở 3.1). Liệt kê cảnh val nào không có kết quả | `scripts/autoexpert_filter_results.py` | Số sample = số keyframe của các cảnh có kết quả |
| 0.5 | Evaluator 18 class | Map category nuScenes sang 18 class (adult, child, police_officer, construction_worker, stroller, personal_mobility, pushable_pullable, debris, emergency_vehicle, …); vẫn giữ view 10 class | `nuscenes_eval.py`, `nuscenes_profile.py` | Test: lấy các hộp GT qua `_is_valid_gt` làm prediction thì mAP = 1 trên các class có GT |
| 0.6 | Thước đo hộp dùng được ngay | Như định nghĩa ở phần Nguyên tắc. Điều kiện ID phải viết mới: `evaluate_temporal_and_overlap` hiện chỉ đếm hộp chồng nhau và yaw nhảy, chưa so ID với GT. Kết quả tác giả không có ID track, nên hàng của tác giả bỏ điều kiện ID và ghi rõ; kết quả này cũng có nhiều hộp điểm thấp, nên chọn một ngưỡng điểm trên tập nhanh (F1 cao nhất) rồi giữ cố định | `nuscenes_eval.py`, test | Test với hộp lệch biết trước: tâm lệch 0,6 m, yaw lệch 20°, đổi ID đều thành "phải sửa"; hộp không khớp thành "thừa" |
| 0.7 | Bảng mốc | Chạy `--stage cache` của engine cũ cho tập cổng trước (YOLO trên mọi ảnh của các cảnh val; GPU RTX 3050 4 GB của máy này đủ, đo thời gian 1 cảnh trước). Chấm engine hiện tại (view 10 class) và kết quả 3D tác giả (18 và 10 class) trên tập cổng và tập nhanh: bốn số của thước đo mới, mAP, tỷ lệ lật (xe đỗ, VRU) đo lại. Ghi thêm: kích thước trong kết quả 3D có đổi trong cùng một class không (để biết đó là bản v-MHT hay bản code công bố) | `scripts/nuscenes_tune_eval.py`, `docs/autoexpert/` | Bảng có 3 hàng: engine cũ (10 class), tác giả (18), tác giả gộp về 10 |
| 0.8 | Kiểm CVAT (tuần 1) | Container đang chạy là `cvat/server:v2.81.0` và `cvat/ui:v2.81.0`, trong khi CLAUDE.md ghi 2.74.1 và UI vá là `sual/cvat-ui:v2.74.1-autolabel`. Phải xong trước 2.8 | CVAT local | Thấy nút Auto Label và Drawer |

**G0:** có bảng mốc trên tập cổng (hoặc phần val đã tải, ghi số cảnh); test của evaluator và thước đo chạy xanh; CVAT local thấy nút Auto Label.

## GĐ1 — Đo VLM trên GT (3 ngày, cổng quan trọng nhất)

| # | Việc | Chi tiết | File / khu vực | Xong khi |
| --- | --- | --- | --- | --- |
| 1.1 | Chọn mẫu | Khoảng 300 vật GT, lấy từ tập cổng nếu đã tải xong (nhiều vật khác nhau hơn), không thì từ 10 cảnh mini. Chia đều theo: xe đỗ, xe chạy, người, xe 2 bánh, truck/bus; theo khoảng cách < 20 m, 20–40 m, > 40 m. Với mỗi vật chọn camera thấy rõ nhất, chiếu cuboid GT ra hộp 2D, vẽ khung xanh | `scripts/vlm_probe_gt.py` | File mẫu cố định (seed) |
| 1.2 | Gọi VLM | Prompt đúng Hình 9 (trang 20 bài báo), đưa kèm kích thước trung bình của class lấy từ `qc_rules._PRIORS` (bảng mà `limits.py` dùng) như bài báo. Đầu ra JSON gồm `view_direction` và `dimensions`. Gọi Gemini API bằng SDK chính thức `google-genai`, structured outputs với JSON schema, `thinking_level` thấp nhất model cho phép; code vẫn kiểm câu trả lời (đủ khoá, `view_direction` hợp lệ, kích thước > 0). Ghi tên model, mức thinking và ngày chạy vào báo cáo. Gọi lần lượt từng vật | như trên | Toàn bộ câu trả lời parse được hoặc được ghi lỗi rõ |
| 1.3 | Nhãn đúng từ GT | α = yaw_GT − φ, với φ là góc tia camera → tâm vật nhìn từ trên. rear khi \|α\| < 45°, front khi \|α − π\| < 45°, left_side khi α ≈ +90°, right_side khi α ≈ −90°. **left_side nghĩa là đầu vật quay về bên trái ảnh** | như trên, kèm unit test | Test vòng yaw → nhãn → yaw lệch ≤ 45° |
| 1.4 | Biến thể | Ảnh nguyên so với ảnh cắt có ngữ cảnh; 3 model `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.1-flash-lite`. Cache dạng jsonl theo khoá (sample, camera, hộp, phiên bản prompt, model, mức thinking), mỗi bản ghi kèm ngày chạy; lỗi mạng hay HTTP không vào cache | `workspaces/vlm_cache/` | Chạy lại không tốn thêm tiền |
| 1.5 | Báo cáo | Ma trận nhầm lẫn theo class và khoảng cách; % đúng đầu/đuôi; sai số kích thước so với GT và so với prior; token (cả token thinking), số giây và $ cho mỗi vật, theo từng model; ước tính $ cho tập cổng | `docs/autoexpert/` | Có bảng số |

**G1:** đúng đầu/đuôi ≥ 85% với car và truck/bus, ≥ 88% với người và xe 2 bánh. Kích thước của VLM chỉ được dùng ở GĐ2 nếu sai số nhỏ hơn khi lấy kích thước trung bình của class. Tham chiếu: tool hiện đúng khoảng 57% với xe đỗ và 83% với người (số xấp xỉ, suy từ tỷ lệ lật).
- Class nào không đạt thì không dùng VLM cho class đó.
- Không class nào đạt với cả 3 model: hỏi user có thử `gemini-4-neon` hoặc mức thinking cao hơn không.
- Vẫn không đạt thì dừng nhánh VLM.
- Lưu ý: hộp GT là điều kiện thuận lợi, nên GĐ2 phải đo lại trên hộp do máy tạo.

## GĐ2 — VLM vào pipeline hiện tại (5 ngày)

| # | Việc | Chi tiết | File / khu vực | Xong khi |
| --- | --- | --- | --- | --- |
| 2.1 | Module chuyên gia ảo | Dựng prompt, vẽ khung, gọi API, kiểm JSON theo schema, cache. Lỗi API hoặc JSON sau 1 lần thử lại → trả `None` kèm lý do | `app/modules/lidar_3d/virtual_expert.py` | Unit test với client giả |
| 2.2 | Đổi hướng nhìn → yaw | Tính φ từ `T_lidar_to_cam` và tâm vật, ra yaw trong hệ LiDAR | cùng module | Test vòng như 1.3 |
| 2.3 | Gắn ở frame neo | Mỗi track hỏi 1 lần, chỉ cho các class qua G1; bỏ qua khi điểm 2D < 0,3 (ngưỡng của bài báo; dò lại cho YOLO). Trục hướng (mod π) lấy từ L-Shape với xe, từ pose với người. Chiều đầu/đuôi chọn theo thứ tự: vận tốc (vật đang chạy) > VLM > pose > cách cũ. Các nguồn mâu thuẫn → `lqs_flag=REVIEW`. Ghi lại `yaw_source` | `track_anchor_refiner.py`, `vru_heading.py` | Test trên track tổng hợp |
| 2.4 | Kích thước | Chiều nào LiDAR thấy đủ thì giữ; chiều bị khuất lấy từ VLM; kẹp theo `limits.py` | `track_anchor_refiner.py` | Test: vật chỉ thấy đuôi thì chiều dài lấy từ VLM |
| 2.5 | Bật/tắt để đo | Một trường `vlm_mode: off\|direction\|direction_size` trong `NuScenesPipelineConfig`. Bật mà thiếu `GEMINI_API_KEY` hoặc không gọi được Gemini API → `ConfigurationError` ở preflight | `nuscenes_pipeline.py`, `adapter.py` | `nuscenes_tune_eval.py` chạy được cả hai chế độ |
| 2.6 | Thuộc tính CVAT | Thêm `vlm_view` và `yaw_source` | `scripts/nuscenes_prepare_cvat_task.py`, `adapter._prelabel_attributes` | Thấy thuộc tính trên hộp trong CVAT |
| 2.7 | Đo | Trên tập cổng: bốn số của thước đo mới, tỷ lệ lật (xe đỗ, VRU), mAOE, mASE (tách riêng vật bị che), BEV IoU ≥ 0,7, mAP 10 class; số lần gọi VLM, $ và thời gian mỗi cảnh. Dùng model rẻ nhất đạt G1, chạy tập cổng bằng Batch API (rẻ 50%). Ước tính $ trên tập nhanh, báo user, rồi mới chạy; ngân sách VLM tổng $20. Giá `gemini-3.8-flash` gấp đôi từ 01/01/2027 | skill `measure-on-gt` | Bảng trước/sau |
| 2.8 | Đưa vào CVAT (sau khi qua G2) | Sidecar gọi Gemini API bằng `google-genai`; đọc `GEMINI_API_KEY` và tên model từ `.env`; mount thư mục cache VLM; preflight gọi thử một lần, báo lỗi rõ khi thiếu key hoặc không gọi được, không in key ra log. Chạy Auto Label trên job 62 (job rỗng dành để thử ghi): xem hộp, `yaw_source`, `vlm_view` và cờ REVIEW trong Auto QC; rồi dùng undo receipt trả job 62 về rỗng | compose của sidecar, `.env`, `adapter.py` | Hộp và thuộc tính trong CVAT khớp lần chạy offline cùng cảnh; job 62 rỗng lại |

**G2:** trên tập cổng, so với mốc ở 0.7: tỷ lệ lật của xe đỗ còn ≤ một nửa mốc; tỷ lệ lật VRU không cao hơn mốc (val: 16,7%). VLM không dùng cho người đi bộ và xe 2 bánh vì trượt G1, nên tiêu chí VRU đổi từ "≤ 80% mốc" thành "không kém hơn mốc" (user quyết 06/12/2026); tỷ lệ hộp dùng được ngay tăng; mAP ≥ mốc − 0,005. `direction_size` (áp cho xe con và xe tải/buýt, user quyết 06/12/2026) chỉ bật nếu mASE thấp hơn `direction` (bài báo: VLM giúp kích thước rất ít, mASE 0,538 → 0,535). Đạt thì `vlm_mode` mặc định bật và làm 2.8; không đạt thì để tắt và ghi lý do.

Kết quả G2 (07/12/2026, val 150 cảnh, `direction`, trả lời VLM lấy từ cache): **đạt**. Lật xe đỗ 27,9% → 7,1%; lật VRU 16,7% → 16,7%; hộp dùng được ngay 6,1% → 7,0%; mAP 0,1945 → 0,1945; mAOE 1,074 → 0,910. `direction_size` để tắt: câu trả lời kích thước của lần chạy Batch trên val sai định dạng, nên chưa so được mASE trên val.

Kết quả 2.8 (07/12/2026): Auto Label mặc định `vlm_mode=direction`. Server CVAT 2.81 không có job 62, nên thử trên job 41 (task 42, scene-0916, 41 frame, giữ rỗng để thử ghi). 126 xe được hỏi (121 câu lấy từ cache). CVAT lưu đúng 179 track, 1.293 hộp, kể cả `yaw_source` và `vlm_view`; undo xong job rỗng lại. So với lần chạy offline: 1.243/1.320 hộp khớp trong 0,5 m, 761 hộp giống hẳn, 131 hộp khớp nhưng ngược hướng; không giống hoàn toàn, chưa tìm nguyên nhân. Ngược hướng so với GT (car, truck, bus): sidecar 11,0%, offline 11,5%. Task tạo trước khi có dòng `NUSCENES_POSE` phải ước lượng vị trí xe nên kém hơn (job 38: 19,2%); nên tạo lại task. Câu hỏi được gửi lần lượt, khoảng 4–7 giây mỗi câu.

Sửa kích thước ô tô (07/12/2026, ngoài kế hoạch gốc): LiDAR thường chỉ thấy một phía xe nên hộp nhỏ hơn GT khoảng 10%. Cỡ tối thiểu của ô tô nâng lên 97% dài, 95% rộng, 97% cao của cỡ trung bình (`CAR_SIZE_FLOOR`), chọn trên 6 cảnh mini ngoài val. Val 150 cảnh, tắt VLM, trước → sau: hộp dùng được ngay 6,1% → 11,3% (ô tô 11,3% → 23,4%); ô tô sai kích thước 21.449 → 10.278; mASE 0,430 → 0,420; hộp thừa mỗi frame 4,80 → 4,79; lật xe đỗ 27,9% → 27,4%. Kém đi một chút: mAP 0,1945 → 0,1940, AP ô tô 0,427 → 0,423, ô tô bị sót 43,3% → 44,0%, sai tâm ô tô 0,351 → 0,369 m. Chưa đo lại với `direction`: khung 2D gửi VLM đổi theo kích thước nên phải hỏi lại (tốn tiền).

## GĐ3 — GroundingDINO tinh chỉnh + 18 class (5 ngày)

| # | Việc | Chi tiết | File / khu vực | Xong khi |
| --- | --- | --- | --- | --- |
| 3.1 | Replay kết quả 2D tác giả | Tải kết quả 2D (694,6 MB, link trong README tác giả). Viết detector đọc file này ra `Det2D` (dataclass đã có): 24 prompt → 18 class theo `PROMPT_MAPS`, lọc theo tập cổng (số ảnh = số frame × 6). YOLO-pose vẫn chạy trên hộp người để lấy khớp | cạnh `nuscenes_detector2d.py` | Pipeline chạy hết tập cổng bằng detector replay, không cần GPU |
| 3.2 | 18 class, một bảng | Danh sách class và map category: pedestrian tách thành adult, child, police_officer, construction_worker; thêm stroller, personal_mobility, pushable_pullable, debris, emergency_vehicle. Đưa 9 tên mới vào `_PRIORS`, `_PRIOR_BOUNDS`, `_CLASS_ALIASES` (mặc định lấy kích thước trung bình từ GT nuScenes); `--label-set lt18` khi tạo task; ghép tên label | `nuscenes_profile.py`, `qc_rules.py`, `tools/limits.py`, `nuscenes_prepare_cvat_task.py`, `adapter._resolve_3d_label` | Test limits và QC cho 18 class |
| 3.3 | Nhánh hình học | Xếp 18 class vào 4 nhánh có sẵn (xe / xe 2 bánh / người / vật tĩnh) để ngưỡng theo class vẫn chạy | `nuscenes_pipeline.py` | Không class nào rơi vào nhánh mặc định một cách im lặng |
| 3.4 | Đo | Trên tập cổng: bốn số của thước đo mới, mAP 18 class và view 10 class, AP từng class; so với kết quả GĐ2 | | Bảng |
| 3.5 | Worker GPU (chỉ khi qua G3) | Cần để chạy trên cảnh ngoài val, như job 61 (scene-0655 thuộc train) và dữ liệu mới. Docker dùng MMDetection đi kèm AutoExpert, pin commit `feabcb7`. Tải trọng số ft-GD (`GD.pth`) ở bước này; thêm `weights/*.pth` vào `.gitignore` (hiện chỉ ignore `*.pt`). `POST /detect2d`: ảnh → hộp, class, điểm, cùng dạng với replay. Sidecar thêm biến môi trường URL worker, preflight báo lỗi khi không gọi được. Rồi bật trong Auto Label như 2.8 | `cvat-ui-integration/` (compose mới), thư mục worker | Worker khớp replay trên ~20 ảnh; Auto Label chạy được như 2.8 |

**G3:** đo bằng replay, chưa cần GPU. mAP view 10 class ≥ kết quả GĐ2 − 0,01, tỷ lệ hộp dùng được ngay không giảm, và các class hiếm có AP > 0. Nếu class thường kém hơn YOLO thì dùng YOLO cho class thường, GroundingDINO cho class hiếm. Qua G3, kể cả chỉ nhờ class hiếm, mới làm 3.5; GroundingDINO không giúp class nào thì dừng GĐ3, gỡ phần đã thêm và không dựng worker.

## GĐ4 — SAM + v-MHT (5 ngày)

| # | Việc | Chi tiết | File / khu vực | Xong khi |
| --- | --- | --- | --- | --- |
| 4.1 | SAM (cần worker 3.5) | Worker thêm `POST /segment` (SAM ViT-H, nhắc bằng hộp). Tải checkpoint SAM ViT-H ở bước này. Sidecar đưa polygon vào `Det2D.mask_poly` (trường đã có) và bật qua `use_mask_classes` (hiện đang rỗng) | worker, `nuscenes_detector2d.py` | Mask hiện đúng trên vài ảnh mẫu |
| 4.2 | Port MHT | Lấy từ `masks_to_3D_results.py` (L38–178, L192–318), chạy numba trên CPU (`njit(parallel=True)`; thêm `numba` vào `requirements.txt`), không cần GPU. Mục tiêu R(Θ) + IoU (cộng hai số, theo bài báo). Quạt yaw quanh hướng đã bỏ phiếu, độ rộng dò trên mini_train; bước π/10 và 0,5 m; kích thước lấy từ GĐ2; W/H ảnh đọc từ calib | `app/modules/lidar_3d/mht.py` | Test trên đám điểm tổng hợp biết trước đáp án |
| 4.3 | Định tuyến | Điểm 2D < 0,3 thì dùng kích thước trung bình và dò đủ 360° | cùng module | Test |
| 4.4 | Đo | Trên tập cổng, đo riêng từng phần (SAM bật/tắt, MHT bật/tắt): bốn số của thước đo mới, ATE, BEV IoU ≥ 0,7, mAP | | Bảng |
| 4.5 | VLM kiểm class (tuỳ chọn, bài báo không có) | Nhóm dễ nhầm: adult / child / police_officer / construction_worker; truck / bus / construction_vehicle / emergency_vehicle. Hỏi VLM một lần mỗi track: ảnh + định nghĩa class trong guideline → class; gộp được vào lần hỏi ở GĐ2. Đo hai cách: đổi class theo VLM, hoặc chỉ gắn REVIEW khi VLM khác detector | `virtual_expert.py`, `track_anchor_refiner.py` | Bảng AP theo class |

**G4:** phần nào làm tỷ lệ hộp dùng được ngay tăng mà mAP không giảm và số hộp thừa không tăng thì giữ, và bật trong Auto Label ngay. 4.5 giữ nếu AP các class hiếm tăng mà không class nào giảm.

## GĐ5 — Phần còn lại của auto3D (4 ngày, tuỳ chọn)

Chỉ làm nếu cần số gần với bài báo. Các phần này chủ yếu đổi thứ hạng điểm, ít đổi cái hộp mà người duyệt phải sửa.

| # | Việc | Chi tiết | Xong khi |
| --- | --- | --- | --- |
| 5.1 | Gộp sweep theo class | Theo Bảng 3 của bài báo. Mount `datasets/nuscenes` read-only vào sidecar, đọc sweep theo sample token, bù chuyển động bằng ego pose | Đo được |
| 5.2 | Điểm | Điểm S3D (lưới 7×7) trộn α với điểm 2D; lấy trung bình theo track → `lqs_score` | Đo được |
| 5.3 | Hướng theo làn | Thêm một phiếu hướng từ bản đồ HD (chỉ có ở nuScenes). Cần map expansion v1.3, bạn tự đăng nhập nuscenes.org để tải | Đo được |

**G5:** phần nào làm mAP tăng ≥ 0,005 mà tỷ lệ hộp dùng được ngay không giảm thì giữ.

## GĐ6 — Dọn engine cũ, task 18 label (2 ngày)

Các phần mới đã vào CVAT dần khi qua cổng (2.8, 3.5, sau G4). Kiểm CVAT đã chuyển lên 0.8.

| # | Việc | Chi tiết | Xong khi |
| --- | --- | --- | --- |
| 6.1 | Task | Tạo task 18 label cho scene-0103 và 0916 (thêm 0553, 0796) | Task có đủ ảnh và calib |
| 6.2 | Chạy | Auto Label trên task 18 label → merger ghi track; kiểm undo receipt; reload; Auto QC đọc cờ REVIEW | Số trong CVAT khớp đo offline |
| 6.3 | Dọn | Xoá các nhánh của engine cũ đã thua trong bảng đo (phần mới đã là mặc định từ lúc qua cổng), rồi chạy lại toàn bộ test | Test xanh; review bằng agent `annotation-tool-reviewer` |

**G6:** Auto Label chạy hết một cảnh trên task 18 label không lỗi; không còn nhánh cũ đã thua.

## GĐ7 — Đo với người và báo cáo (4 ngày)

| # | Việc | Chi tiết |
| --- | --- | --- |
| 7.1 | Phiên đo chéo | Cùng một cảnh, so engine cũ với engine mới: giây/cuboid và tỷ lệ nhận nguyên (lấy từ review log có sẵn) |
| 7.2 | Bảng cuối | Ablation theo class và khoảng cách; chi phí mỗi cảnh ($ VLM, giờ GPU) |
| 7.3 | Tài liệu | Cập nhật `docs/DEMO.md` và plan doc |

## Rủi ro

| Rủi ro | Phát hiện ở | Xử lý |
| --- | --- | --- |
| VLM đoán hướng kém | G1 | Thử `gemini-4-neon` hoặc mức thinking cao hơn (hỏi user); vẫn kém thì bỏ nhánh VLM |
| GroundingDINO làm class thường kém đi | G3 | Ghép YOLO (class thường) với GroundingDINO (class hiếm) |
| Bản port MHT lệch code gốc | 4.2 | Test tổng hợp và so từng hộp với kết quả 3D của tác giả |
| CVAT 2.81 không khớp bản vá 2.74.1 | 0.8 | Kiểm ngay tuần 1 |
| Chi phí VLM cao, nhất là khi chạy cả tập cổng | 1.5, 2.7 | Hỏi theo track, cache; đếm token ở G1, ước tính trên tập nhanh và báo user trước khi chạy cả tập |
| Google đổi model hoặc giá (model bị chuyển sang model khác, giá `gemini-3.8-flash` gấp đôi từ 01/01/2027) | G1 trở đi | Ghi tên model và ngày chạy; trước mỗi lần đo cổng xem trang giá và trang deprecations, chạy lại 10 vật pilot nếu model đổi |
| Ảnh gửi lên Google; Auto Label cần mạng và key | 2.8 | Chỉ dùng gói trả phí: trang giá ghi dữ liệu gói trả phí không dùng để cải thiện sản phẩm, còn free tier thì có. Hợp với nuScenes, dữ liệu khác phải xem lại. Preflight báo lỗi rõ khi không gọi được |
| Tải nuScenes val nặng và lâu | 0.2 | Bắt đầu ngày 1, chạy nền; trong lúc chờ làm trên tập nhanh; thiếu thì dùng tạm các cảnh val đã có |
| Kết quả tác giả không phủ đủ val | 0.4, 3.1 | Kiểm ngay khi tải; chỉ so với tác giả trên các cảnh có kết quả |
| Tập nhanh nhỏ (~160 frame), số dao động | Hằng ngày | Không dùng để quyết cổng; báo kèm số vật của từng class |
