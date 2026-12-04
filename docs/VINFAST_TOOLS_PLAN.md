# Kế hoạch đưa các tool kiểu VinFast vào bản CVAT local

Tài liệu này là kế hoạch triển khai các tool trong [Tong_hop_tool_CVAT_VinFast.docx](Tong_hop_tool_CVAT_VinFast.docx)
lên bản CVAT đang chạy ở máy local. Mục 2 của file Word liệt kê 21 tool; ở đây mỗi tool được gắn vào một giai đoạn,
có danh sách file cần sửa, cách kiểm thử và điều kiện xong.

## 1. Hiện trạng local (kiểm tra ngày 2026-12-04)

| Thành phần | Hiện trạng |
| --- | --- |
| CVAT | v2.74.1, mã nguồn ở `~/cvat-day2`, chạy bằng docker compose |
| Giao diện | Image `sual/cvat-ui:v2.74.1-autolabel`, build bằng `cvat-ui-integration/build-and-deploy.sh` |
| Sidecar | Container `cvat_autolabel` (FastAPI, cổng 8766), đi qua traefik ở `/autolabel` |
| Dữ liệu | nuScenes-mini trong `datasets/nuscenes`, GT để đánh giá trong `datasets/nuscenes_cvat` |
| Pose | Header PCD có dòng `# NUSCENES_POSE:` (do `nuscenes_profile.py` ghi), nên đổi được sang toạ độ global |

**Cách build giao diện.** Script chép `cvat-ui`, `cvat-core`, `cvat-canvas3d`... từ `~/cvat-day2` sang một thư mục
tạm, rồi áp các patch theo thứ tự:

1. `autolabel-ui.patch`
2. `point-cloud-appearance.patch`
3. `liquid-glass.patch`
4. `review-tools.patch`
5. `ui-rebuild.patch`
6. `global-map.patch`

Sau đó script build image và `docker compose up`.

**Sidecar.** Sidecar đã có sẵn những gì các tool cần:

- Client CVAT: `download_job_frame`, `get_job_annotations`.
- Mẫu endpoint đọc point cloud của job rồi chạy thuật toán: `/api/qc/run` → `run_job_qc`, có cache theo frame.
- Image không mount code, nên mỗi lần sửa Python phải build lại.

**Chưa commit.** Các thay đổi sau đang nằm ngoài git:

- `global-map.patch` (untracked), và phần sửa `build-and-deploy.sh` để áp patch này.
- Phần bỏ chế độ KITTI và LiDAR-only.
- File Word tổng hợp.

## 2. Kiến trúc: chia việc giữa trình duyệt và sidecar

### Nguyên tắc

1. **Thuật toán cần point cloud viết bằng Python trong sidecar.** Gồm Snap, Fit ground, Snap the sequence và chấm
   điểm CheckID. Code đặt trong package mới `app/modules/lidar_3d/tools/`. Lý do:
   - Dùng lại được tracker, refiner, L-Shape và các hàm mặt đất đã có.
   - Test được bằng `unittest`.
   - Đo được trên GT nuScenes bằng chính code đó, giống cách VinFast đo “90%”.
2. **Sidecar không ghi vào CVAT.**
   - Giao diện gửi lên các box hiện tại (kể cả thay đổi chưa lưu) cùng `job_id` và frame.
   - Sidecar tải point cloud (có cache) rồi trả về box đề xuất và báo cáo.
   - Giao diện hiện bản xem trước, người dùng bấm Apply thì mới ghi.
   - Người dùng vẫn quyết định khi nào Save.
3. **Tool không cần point cloud chạy thẳng trong trình duyệt**: tô màu timeline, Sync size to all, đặt anchor,
   Multi-frame mode, Global map. Các tool này phản hồi ngay, không cần gọi mạng.
4. **Bảng giới hạn kích thước chỉ có một nguồn**: sidecar trả về qua `GET /api/tools/size-limits`. Số liệu lấy từ
   `_PRIOR_BOUNDS` trong `qc_rules.py`, có thể ghi đè bằng file `app/config/size_limits.json` khi có guideline thật.
5. **Thiếu dữ liệu thì báo lỗi**, không đoán. Ví dụ PCD không có pose, hoặc frame không tải được. Quy ước này giống
   pipeline auto label hiện tại.

### Ghi kết quả về CVAT: một lần Ctrl+Z cho cả lô

Đã kiểm tra trong `~/cvat-day2/cvat-core`:

| Cách | Ưu | Nhược |
| --- | --- | --- |
| `ObjectState.save()` từng frame | Giữ nguyên ID của track (#5 vẫn là #5) | Mỗi frame là một bước Undo |
| `job.annotations.commit(created, deleted, frame)` | Cả lô là một bước Undo (`COMMIT_ANNOTATIONS`) | Xoá rồi tạo lại nên track đổi ID |
| Transaction của history (`beginTransaction` / `endTransaction` trong `annotations-history.ts`) | Giữ ID **và** một bước Undo | Chỉ dùng nội bộ trong cvat-core, cần patch nhỏ để mở ra ngoài |

**Đề xuất:** dùng cách thứ ba.

- Thêm patch `cvat-core` mở hàm `job.annotations.transaction(name, fn)`. Hàm này gọi `beginTransaction`, chạy các
  `save()`, rồi gọi `endTransaction`; nếu lỗi thì gọi `abortTransaction`.
- Giai đoạn 0 làm một spike để chắc chắn cách này chạy với track cuboid 3D. Nếu không được thì dùng
  `ObjectState.save()` từng frame.

Riêng việc gộp track cho CheckID thì dùng `job.annotations.merge(states)` có sẵn. CVAT 3D đã có Merge control, và
gộp xong là một bước Undo (`MERGED_OBJECTS`).

### Bố cục code mới

```
cvat-ui-integration/
  src/vf-tools/                 # chép vào cvat-ui/src/vf-tools khi build (giống liquid-glass, review-log)
    api.ts                      # gọi sidecar: `${getAutoLabelDashboardUrl()}/api/tools/...`
    cuboid.ts                   # ObjectState.points <-> box (x, y, z, l, w, h, yaw, pitch, roll); đổi H giữ đáy
    apply.ts                    # ghi kết quả trong một transaction
    pcd.ts                      # tải PCD của frame + pose từ header, cache LRU (tách ra từ map-builder.ts)
    limits.ts, timeline/        # giai đoạn 2
    anchors/                    # giai đoạn 3
    preview-dialog.tsx          # bảng xem trước dùng chung (giống hộp thoại Snap sequence)
    multi-frame/                # giai đoạn 5
    check-id/                   # giai đoạn 7
  vf-tools.patch                # chỉ nối dây: menu object, nút top bar, phím tắt, transaction trong cvat-core
app/modules/lidar_3d/tools/
  boxes.py                      # điểm CVAT <-> box9; mở rộng cvat_cuboid_to_box7 thêm pitch/roll
  pointcloud_cache.py           # LRU theo (job_id, frame), dùng client.download_job_frame + pose header
  limits.py, ground.py, snap.py, track.py, check_id.py
app/tools_api.py                # router /api/tools/*, gắn vào app/server.py
tests/test_tools_*.py
scripts/eval_tools.py           # đo trên nuScenes-mini, GT bị làm nhiễu
```

`vf-tools.patch` áp **sau** `global-map.patch`. Thêm cờ `--no-vf-tools` vào `build-and-deploy.sh`, giống
`--no-review-tools`.

## 3. Các giai đoạn

Thứ tự ưu tiên theo mục 5 của file Word:

| Giai đoạn | Nội dung | Ưu tiên | Ước lượng (1 người) |
| --- | --- | --- | --- |
| 0 | Chuẩn bị: commit hiện trạng, vòng lặp phát triển nhanh, spike Undo, dữ liệu thử | — | 2 ngày |
| 1 | Nền chung: `vf-tools`, `/api/tools`, cache point cloud, menu Auto ▸ | — | 3–4 ngày |
| 2 | Timeline tô màu theo giới hạn kích thước, chip Size / Warning | 1 | 2–3 ngày |
| 3 | Fit ground (chuỗi fallback) + Ground anchor | 1 | 1–1,5 tuần |
| 4 | Snap this frame / Snap + measure size / Snap every box / heading | 2 | 1,5 tuần |
| 5 | Multi-frame mode | 2 | 1–1,5 tuần |
| 6 | Tool cho cả track: Snap the sequence, Fix 180°, Sync size, Analyze track | 3 | 2 tuần |
| 7 | Hoàn thiện Global map + CheckID | 3 | 2 tuần |
| 8 | Dashboard QC | 4 | 1 tuần |

Tổng cộng khoảng 10–12 tuần nếu một người làm. Nếu nhóm có ba người, có thể chia như sau:

- Một bạn làm giao diện: giai đoạn 2, 5 và phần UI của 7.
- Một bạn làm thuật toán: giai đoạn 3, 4, 6 và phần chấm điểm của 7.
- Một bạn làm tích hợp và đo đạc: giai đoạn 0, 1, 8 và `scripts/eval_tools.py`.

Từ giai đoạn 2 trở đi, các giai đoạn chỉ phụ thuộc vào giai đoạn 1, trừ ba chỗ: giai đoạn 4 dùng `ground.py` của
giai đoạn 3; giai đoạn 6 dùng `snap.py` và `ground.py`; giai đoạn 7 dùng `pcd.ts`.

---

### Giai đoạn 0. Chuẩn bị

**Commit hiện trạng.** Commit trước khi làm, mỗi phần một commit:

1. `global-map.patch` + phần sửa `build-and-deploy.sh`.
2. Phần bỏ KITTI / LiDAR-only.
3. Các file tài liệu.

Mục đích là để diff của từng giai đoạn sau sạch.

**Vòng lặp phát triển giao diện** (không phải build image mỗi lần sửa):

```bash
./cvat-ui-integration/build-and-deploy.sh --stage-only ~/cvat-ui-dev
cd ~/cvat-ui-dev && git add -A && git commit -qm "existing patches" && yarn install
yarn workspace cvat-ui run webpack serve --env API_URL=http://localhost:8080 --config ./webpack.config.js --mode=development
```

- Mở `http://localhost:3000`.
- Proxy của webpack chuyển mọi đường dẫn chứa `/api/` sang `localhost:8080`, kể cả `/autolabel/api/...`, nên sidecar
  vẫn gọi được. Cần thử lại việc đăng nhập qua cổng 3000 (cookie, CSRF).
- Viết script `cvat-ui-integration/export-dev.sh` để đưa thay đổi về repo:
  - Chép `~/cvat-ui-dev/cvat-ui/src/vf-tools` về `cvat-ui-integration/src/vf-tools`.
  - Xuất `git diff HEAD` của các file CVAT gốc thành `vf-tools.patch`.

**Vòng lặp phát triển sidecar.**

- Thêm `cvat-ui-integration/docker-compose.autolabel.dev.yml`, mount `app/` và `pose_frustum/` vào `/app`.
- Sửa Python xong thì chạy `docker restart cvat_autolabel`, không cần build lại image.
- Thêm cờ `--dev` vào `build-and-deploy.sh` để nạp file compose này.

**Spike Undo.** Làm patch nhỏ cho `cvat-core` như mục 2, thử sửa 30 frame của một track cuboid:

- Một lần Ctrl+Z hoàn tác hết.
- ID không đổi.
- Save lên server đúng.

Ghi kết quả vào cuối tài liệu này.

**Dữ liệu thử.**

- Chọn 2 scene nuScenes-mini đã có task trong CVAT local (các run `task_56`, `task_58`... trong `workspaces/`).
- Một scene có xe đỗ thành hàng, một scene có đường dốc hoặc vỉa hè.
- Giữ GT trong `datasets/nuscenes_cvat` để đo.

**Xong khi:** UI dev chạy ở cổng 3000 và thấy được sidecar; sửa Python có hiệu lực sau khi restart; spike Undo có kết luận.

### Giai đoạn 1. Nền chung

**Giao diện (`vf-tools`):**

- `api.ts`, `cuboid.ts`, `apply.ts`, `pcd.ts` như mục 2.
  - `pcd.ts` lấy phần tải PCD và đọc pose từ `map-builder.ts`, để Global map và Multi-frame dùng chung cache.
- Thêm vào menu ⋮ của object (`objects-side-bar/object-item-menu.tsx`):
  - **Open in Multi-frame mode**
  - **Set as ground anchor (Alt+B)**
  - **Sync size to all**
  - **Auto ▸**, chia ba nhóm: This frame / Track / Ground anchors.
- Kiểm tra menu chuột phải trên canvas 3D có dùng lại menu này không; nếu không thì gắn thêm.
- Phím tắt Alt+B và Alt+F đăng ký qua `registerComponentShortcuts`.
  - Đã kiểm tra: CVAT v2.74.1 chỉ dùng alt+m/j/u/o/l/k/i/del, nên hai phím này còn trống.
- `preview-dialog.tsx`: bảng xem trước có ô chọn từng dòng và nút **Apply N frame(s)**, dùng chung cho mọi tool.

**Sidecar:**

- `tools/boxes.py`: chuyển giữa điểm cuboid CVAT `[x, y, z, rx, ry, rz, sx, sy, sz, …]` và box9.
- `tools/pointcloud_cache.py`: LRU theo `(job_id, frame)`, khoảng 200 frame; đọc pose từ header, thiếu pose thì báo lỗi.
- `tools/limits.py`, `GET /api/tools/size-limits`.
- `app/tools_api.py`: router chung.
  - Request: `job_id`, `frame` hoặc `frames`, `boxes: [{client_id, label, frame, points}]`, `options`.
  - Response: `proposals: [{client_id, frame, points}]`, `report: [...]`, `summary`.

**Xong khi:**

- Menu Auto ▸ hiện đủ mục; các tool chưa làm thì mục bị mờ, giống video.
- Một tool thử “nâng box 10 cm” chạy hết đường đi: UI → sidecar → xem trước → Apply → một Ctrl+Z.
- `build-and-deploy.sh --stage-only` áp đủ 7 patch không lỗi.

### Giai đoạn 2. Timeline tô màu theo giới hạn kích thước

- **Đọc dữ liệu**: dùng `job.annotations.export()` để đọc keyframe của mọi track và mọi shape.
  - Kích thước giữa hai keyframe là nội suy tuyến tính, nên chỉ cần kiểm tra tại keyframe.
  - Tính lại khi annotation thay đổi, debounce khoảng 300 ms.
- **Luật**:
  - Đỏ: kích thước nằm ngoài [min, max] của class.
  - Cam: chỉ vượt trong vùng đệm (`SIZE_SLACK` 10%), hoặc lệch hơn 3% so với kích thước chung của track.
  - Luật lấy giống `check_size` và `check_track_sizes` để kết quả khớp với Auto QC.
- **Vẽ**:
  - Dải màu mỏng dưới thanh trượt của player. CVAT có sẵn chỗ cắm `annotationPage.player.slider` trong
    `player-navigation.tsx`; nếu chỗ cắm không đủ thì patch thẳng vào file.
  - Chip **Size:N** và **Warning over size:N** cạnh ô số frame; bấm chip để nhảy tới frame lỗi tiếp theo.
  - Khi rê chuột: dãy ô số frame tô màu.
- **Xong khi:** số frame lỗi trên timeline khớp với kết quả `/api/qc/run` (phần size) trên cùng job, và sửa một box
  thì màu đổi trong dưới 1 giây.

### Giai đoạn 3. Fit ground + Ground anchor

**Sidecar, `tools/ground.py`.** Hàm `fit_ground(box, frame, anchors, neighbours)` trả về box mới và báo cáo
`{source, dz, pitch, roll, n_points, rms}`. Các bước thử lần lượt:

| Bước | Nguồn | Dựa trên code có sẵn |
| --- | --- | --- |
| L1 | Vành khuyên quanh đáy box, frame hiện tại, RANSAC | `local_ground_z`, `fit_ground_plane` (qc_rules) |
| L2 | Như L1 nhưng gộp ±k frame lân cận đã đổi sang global | `pointcloud_cache` + pose header |
| L3 | Ground anchor: trung vị, hoặc nội suy theo đoạn nối hai anchor | mới |
| L4 | Mặt phẳng từ gốc LiDAR / ego | `_LocalGroundEstimator.plane_z` |
| L5 | Mặt nghiêng của cả map (điểm thấp nhất từng ô lưới) | lưới 4 m của `_LocalGroundEstimator` |

- Mỗi bước có điều kiện nhận: số điểm tối thiểu, phủ ít nhất 3 phía box, dốc dưới 15°, RMS dưới 5 cm.
- Sau khi fit thì kiểm tra lại: điểm của object chìm dưới đáy box dưới 2%.
- Nhánh vỉa hè (histogram hai đỉnh, roll theo hai bên bánh xe) để làm **sau**, thành 3b, khi L1–L5 đã đo xong.
- Endpoint `POST /api/tools/fit-ground` nhận `{boxes, anchors, track: bool}`.
  - Khi `track` bật thì làm mượt z, pitch, roll theo thời gian bằng `rts_smooth` hoặc median trượt.

**Giao diện:**

- **Fit ground** và **Fit ground on the track** trong menu Auto ▸.
- Sau khi chạy hiện thông báo giống VinFast: “Ground fitted on N frame(s). Road under the box. Δz …, pitch / roll …”.
- **Anchor**:
  - Lưu theo job trong `localStorage`, dạng `{client_id, frame, plane}` trong toạ độ global.
  - Alt+B bật hoặc tắt anchor; box anchor có nhãn ⚓#id.
  - Alt+F vào chế độ Follow: bấm box để thêm hoặc bớt follower, Alt+F lần nữa để chạy, Esc để thoát; có thanh hướng
    dẫn ở trên cùng.
  - Khi chạy Follow, sidecar gọi `fit_ground` với nguồn ép về L3. Nhờ vậy toán của anchor chỉ có một nơi.

**Ghi pitch/roll.** Điểm cuboid CVAT có `rx` và `ry`. Cần kiểm tra canvas 3D vẽ box nghiêng đúng. Pipeline auto
label vẫn chỉ xuất yaw, không đổi.

**Đo** (`scripts/eval_tools.py ground`):

- Lấy box GT của nuScenes-mini, dịch z ngẫu nhiên ±0,3–1,5 m, chạy `fit_ground`.
- Tính tỉ lệ |Δz đáy| < 10 cm, tách theo nguồn L1–L5.

**Xong khi:**

- Đạt ≥ 90% với |Δz| < 10 cm, ngang mức VinFast nói.
- Mỗi kết quả ghi rõ nguồn mặt đất.
- Một Ctrl+Z hoàn tác cả track.
- Có test cho từng bước fallback bằng point cloud tổng hợp: mặt phẳng nghiêng, vùng trống, nhiễu.

### Giai đoạn 4. Snap / Autofit cho một frame

**Sidecar, `tools/snap.py`:**

1. Lấy điểm trong hình trụ quanh tâm box, bỏ điểm mặt đất (dùng `ground.py`) và điểm quá cao so với class.
2. Phồng dần từ tâm theo voxel 0,1–0,2 m.
   - Dừng khi hết voxel lân cận, khi box vượt kích thước tối đa của class, khi gặp khe trống dọc trục dài (xe đỗ
     sát nhau), hoặc khi gặp điểm đã thuộc box khác.
3. Fit hướng bằng L-Shape (`pose_frustum/box_fitting/l_shape_fitter.py`).
   - Giữ kích thước (**Snap this frame**) hoặc đo lại rồi kẹp trong [min, max] (**Snap + measure size**).
4. Căn box theo mặt nhìn thấy (logic của `_reanchor_xy` trong `track_anchor_refiner.py`), rồi gọi `fit_ground`.
5. Báo cáo từng box: “Points in box” trước → sau, Quality, và ghi chú `guessed (no cluster)` / `cut` / `class`.
   - Không tìm được cụm điểm thì không sửa box.

Hai tool hướng (cần vị trí box ở các frame lân cận, UI gửi kèm trong request):

- **Align heading to motion**: dùng hiệu vị trí trong toạ độ global; bỏ qua khi tốc độ dưới khoảng 1 m/s.
- **Check heading**: báo khi yaw lệch hướng chuyển động quá 30° hoặc gần 180°.

**Snap every box of this frame**: chạy lần lượt từ box nhiều điểm nhất, điểm đã có chủ thì loại ra.

**Đo** (`scripts/eval_tools.py snap`):

- Làm nhiễu GT: tâm ±0,5 m, yaw ±15°, kích thước ±20%.
- Dùng các hàm có sẵn trong `nuscenes_eval.py` để so trước và sau Snap: IoU 3D, ASE, AOE, sai số tâm.

**Xong khi:** ≥ 90% box có sai số tâm < 0,3 m sau Snap, và không box nào bị nuốt sang xe bên cạnh trên scene có xe đỗ
thành hàng.

### Giai đoạn 5. Multi-frame mode

Toàn bộ chạy trong trình duyệt, trong `vf-tools/multi-frame/`. Đây là một lớp phủ toàn màn hình giống Global map
(dùng `createPortal`), mở bằng nút trên top bar hoặc mục **Open in Multi-frame mode**.

**Thanh công cụ:**

- Exit multi-frame mode.
- Chọn object, hiện dạng “#id label (N f)”.
- Grid · 10 / Grid · 30, Row, Pin.
- Phân trang “P x/y · F#a-b”.
- Menu Auto Tools, gọi đúng các action của giai đoạn 3, 4 và 6.

**Mỗi ô:**

- Ba view Top / Side / Front, vẽ bằng Canvas 2D. Trình duyệt chỉ cho khoảng 16 WebGL context cùng lúc, nên không dùng
  WebGL cho 30 ô.
- Point cloud được cắt quanh box và xoay theo yaw.
- Frame không có object thì ô màu xám; frame có lỗi kích thước (giai đoạn 2) thì viền đỏ.
- Bấm vào ô thì CVAT chuyển tới frame đó (`changeFrameAsync`).

**Sửa trực tiếp trong ô** (kéo góc ở Top, kéo cạnh ở Side/Front) để làm **5b**, sau khi bản chỉ xem đã dùng ổn.

**Xong khi:** Grid · 30 của một track 40 frame vẽ xong trong dưới 2 giây khi đã có cache, và các tool Auto chạy được từ
thanh công cụ.

### Giai đoạn 6. Tool cho cả track

**Sidecar, `tools/track.py`.** Hàm `snap_sequence(track_boxes, ...)` trả về đề xuất cho từng frame và một dòng tóm
tắt giống hộp thoại của VinFast (points in box, size, ground, seed, số vòng lặp). Thứ tự xử lý:

1. Đổi các box sang toạ độ global.
2. Chạy Snap từng frame.
3. Chọn frame seed.
4. Khoá kích thước cho cả track.
5. Frame không có cụm điểm thì nội suy bằng Kalman + RTS.
6. Đồng thuận yaw theo trục.
7. Fit ground cho cả track.
8. Lặp lại tới khi ổn định.

Dùng lại code có sẵn:

- `rts_smooth`, `_axis_yaw`, `_weighted_quantile` (khoá kích thước) trong `nuscenes_tracker.py`.
- `_obs_quality` (chọn frame seed) và `_reanchor_xy` trong `track_anchor_refiner.py`.
- `ego_motion.py`.

Các hàm này hiện nhận `FrameCandidate3D` / `CuboidPrediction3D`. Cần tách phần tính toán thuần thành hàm nhận mảng
numpy, để dùng chung cho pipeline auto label và cho tool. Test hiện có phải vẫn qua.

**Các tool còn lại:**

- **Fix 180° flips** và **Align heading to motion (track)**: chạy ở sidecar, dùng cùng phần heading.
- **Sync size to all**: chạy trong trình duyệt. Lấy kích thước của box đang chọn áp cho mọi frame, giữ cố định mặt
  nhìn thấy và đáy box.
- **Analyze track**: chạy `check_track_flips`, `check_track_sizes`, kiểm tra vận tốc nhảy bất thường, liệt kê frame
  thiếu. Hiện kết quả trong `preview-dialog`, chỉ đọc.

**Giao diện:** dùng `preview-dialog.tsx`, với các cột Object / Frame / Points in box / Quality / Keyframe /
Pitch / roll / Note. Thời gian chạy:

- Track 91 frame lần đầu phải tải point cloud, có thể mất 10–30 giây.
- Bản đầu gọi đồng bộ, có thanh tiến độ, timeout 120 giây.
- Nếu chậm quá thì chuyển sang chạy nền, rồi giao diện hỏi lại kết quả theo id.

**Đo:**

- Làm nhiễu GT theo từng frame của track, so ADE / ASE / AOE trước và sau.
- Trên task thật: chip Size của track về 0 sau Snap the sequence.

**Xong khi:** cả hai điều trên đạt, Apply là một bước Ctrl+Z, và các track đứng yên không bị kéo lệch.

### Giai đoạn 7. Global map + CheckID

**Global map:**

- Đưa `global-map.patch` vào `vf-tools`, dùng `pcd.ts` chung.
- Thêm lọc theo **#ID** và quỹ đạo của object đang chọn.
- Thêm nút **CheckID (N)**.

**Sidecar, `tools/check_id.py`:**

- **Tìm cặp ứng viên**: track A kết thúc, track B bắt đầu trong khoảng G_max frame sau; cùng nhóm class; không có frame
  nào hai track cùng xuất hiện.
- **Δ**: khoảng cách giữa vị trí dự đoán (vận tốc không đổi, toạ độ global) và vị trí thật của B.
- **Vật che**: bắn tia từ LiDAR tới vị trí dự đoán, cắt box nào thì box đó là vật che (“Hidden behind #id”).
- **Điểm**: kết hợp Δ, độ dài khoảng mất, độ giống kích thước, độ giống yaw, vận tốc trước và sau.
- **Chuỗi**: A → B → C gom thành “Chain”.
- Endpoint `POST /api/tools/check-id`. Giao diện gửi toàn bộ track của job (kể cả thay đổi chưa lưu).
- Danh sách đã duyệt (Reviewed / Reject) lưu ở `workspaces/check_id/{job_id}.json` để không đề xuất lại.

**Giao diện (panel trong Global map):**

- Hai tab To review / Reviewed.
- Mỗi thẻ cặp có Check / Merge / Reject; mỗi chuỗi có Dismiss.
- **Check**: phóng tới cặp, hiện box frame cuối của A và frame đầu của B, có Play the link.
- **Merge**: `job.annotations.merge([A, B])`.
- **Xem camera**: bản đầu chỉ chuyển CVAT tới frame và mở ảnh camera đang có (review-tools). Hộp thoại 8 camera riêng
  để làm sau.

**Đo:**

- Trên nuScenes-mini, cắt các track GT (bỏ 5–20 frame giữa chừng, đổi ID đoạn sau).
- Tính precision và recall của các đề xuất Merge.
- Đo thêm trên output thật của tracker, so với `instance_token`.

**Xong khi:** precision ≥ 0,9 ở top đề xuất, và Merge / Reject được lưu lại.

### Giai đoạn 8. Dashboard QC

- Thêm tab QC vào dashboard Auto Label ở `/autolabel`.
- Theo từng job: số lỗi theo loại (kích thước, nổi/chìm, trùng, lật heading, nghi đổi ID); thời gian duyệt từ review
  log; tỉ lệ box phải sửa sau auto label.
- Dữ liệu lấy từ `run_job_qc`, `check_id` và `/api/review-log/{job_id}/summary`.

## 4. Kiểm thử chung

| Mức | Cách làm |
| --- | --- |
| Unit | `tests/test_tools_*.py`, point cloud tổng hợp; chạy `.venv/bin/python -m unittest discover -s tests -t .` |
| Đo trên GT | `scripts/eval_tools.py {ground,snap,track,checkid}` trên nuScenes-mini; ghi kết quả vào cuối tài liệu này |
| Patch | `build-and-deploy.sh --stage-only <dir>` sau mỗi thay đổi patch; build ở chế độ production phải sạch |
| Thủ công | Checklist trên CVAT local cho từng tool: chạy, xem trước, Apply, Ctrl+Z, Save, reload trang thấy đúng |

## 5. Rủi ro

| Rủi ro | Cách giảm |
| --- | --- |
| Patch xung đột với 6 patch hiện có | Code mới để trong file riêng (`vf-tools/`); patch chỉ nối dây; kiểm tra bằng `--stage-only` |
| Track đổi ID khi ghi cả lô | Spike Undo ở giai đoạn 0; ưu tiên transaction để giữ ID |
| Trình duyệt chậm khi tải nhiều PCD | Một cache `pcd.ts` cho Global map và Multi-frame; giảm mẫu điểm theo voxel |
| Sidecar dùng tài khoản dịch vụ để tải frame | Chấp nhận ở local; khi nhiều người dùng thì chuyển token của người dùng sang sidecar |
| Chưa có số liệu guideline của VinFast | `size_limits.json` sửa được, không cần build lại |
| Tách hàm tracker làm hỏng pipeline auto label | Tách thành hàm thuần, giữ nguyên test cũ; chạy `nuscenes_tune_eval.py` trước và sau |

## 6. Kết quả spike và số đo

(Điền khi làm: kết luận spike Undo ở giai đoạn 0; bảng số đo của các giai đoạn 3, 4, 6, 7.)
