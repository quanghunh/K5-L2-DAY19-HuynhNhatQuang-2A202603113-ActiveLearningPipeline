# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26 nano, trọng số COCO). Dùng cùng weight và cùng cấu hình cho mọi vòng: 50 epoch, `imgsz=640`, `freeze=23`, seed 19. Repo để public theo xác nhận của Key Coach.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh từ ba đoạn ghi R04, R05, R06 (10 ảnh mỗi đoạn). Tổng 101 box gồm `car` 82, `truck` 8, `pedestrian` 11. Bộ test được chốt bằng `labels/test.sha256` trước khi chạy baseline và giữ nguyên ở mọi vòng (`test_sha256` trong mọi `metrics.json` đều là `4f015b78904d320b797a75b1d354fc159c3c47f7205bbf1664c598e08c89eeaf`).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `python3 tools/al.py init --seed 42`. Danh sách trải trên cả 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh và R10 2 ảnh. Hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Lý do: khi chưa có model, rải đều theo đoạn ghi cho tập train đầu nhiều bối cảnh nhất (đường phố, ngã tư, đường có cây che bóng, ánh sáng khác nhau) và tránh 20 ảnh gần giống nhau từ cùng một đoạn.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước ngoài guideline. Các trường hợp khó đều xử lý theo bảng trong guideline: xe buýt và xe shuttle không gán (ví dụ hai xe buýt trong `d19_084`), người đang đạp xe không gán, van thân kín chở hàng gán `truck`.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.620 | 0.806 | 0.782 | 0.794 | 0.861 | 0.256 | 0.744 |
| round0 | 20 | 0.670 | 0.840 | 0.832 | 0.836 | 0.902 | 0.470 | 0.637 |
| round1 | 35 | 0.756 | 0.827 | 0.851 | 0.839 | 0.906 | 0.558 | 0.803 |
| round2 | 50 | 0.788 | 0.818 | 0.891 | 0.853 | 0.899 | 0.629 | 0.835 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 50 / 8 / 3 / 16 / 9 | `d19_288` (điểm 0,94, 12 box): ngược sáng mạnh, lóa trên kính, dãy xe đỗ trong bóng râm bên trái và xe ở xa nên nhiều box có độ tin cậy quanh 0,5. `d19_167` (0,91): tương phản nắng và bóng rất gắt, xe phía trước tối màu khó phân biệt `car` hay `truck`, nhiều xe nhỏ ở cuối đường. |
| round2 | 15 / 15 | 28 / 13 / 2 / 5 / 7 | `d19_230` (0,89): bóng cây đậm phủ cả mặt đường, pickup tối màu phía trước và pickup đỏ đỗ bên phải nằm sát ranh giới `car`/`truck`, có người nhỏ ở xa. `d19_121` (0,85): ngã tư có người đi bộ và xe ở xa, box nhỏ nên độ tin cậy thấp. `d19_057` nhận điểm 0,50 vì model không dự đoán box nào. |

Nhận xét chỉnh sửa: ở vòng 1, tôi phải **thêm 16 box** và **xóa 9 box**. Model vòng 0 bỏ sót nhiều vật, nhất là vật nhỏ và người, đồng thời tạo box thừa. Ở vòng 2, số box thêm giảm còn 5 và xóa còn 7, chủ yếu là **chỉnh** box (13) cho sát mép vật. Model đã tìm đủ vật hơn nhưng box chưa thật sát.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 tăng từ 0,620 (baseline) lên 0,670 (round0), 0,756 (round1) và 0,788 (round2), tức tăng 0,168. Recall tăng từ 0,782 lên 0,891 trong khi precision gần như giữ nguyên (0,806 → 0,818). Như vậy cải thiện chủ yếu đến từ việc tìm được thêm vật, và model vẫn có một số dự đoán thừa. Theo lớp: `car` 0,861 → 0,899, `truck` 0,256 → 0,629, `pedestrian` 0,744 → 0,835.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất (+0,373 AP50). Baseline COCO có khái niệm "truck" rộng, gồm cả pickup và van, nên nhận nhầm rất nhiều (FP = 10, precision 0,33). Sau khi học guideline của lớp (pickup thùng thấp là `car`, xe buýt bỏ), số FP giảm còn 7. Dù vậy `truck` vẫn là lớp kém nhất (AP50 0,629, precision 0,42) vì ranh giới van/pickup/truck mỏng, ít mẫu train, và bộ test chỉ có 8 box nên một box đúng hoặc sai làm recall đổi 12,5%. `pedestrian` giảm ở round0 (0,744 → 0,637) vì 20 ảnh đầu có ít người, rồi tăng mạnh ở round1 và round2 (recall 0,545 → 0,909) khi model chọn thêm các ảnh có người nhỏ ở xa. `car` gần như bão hòa từ round0 (khoảng 0,90).
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Số liệu round2 lấy từ `results/round2/metrics.json` và `test_predictions.csv`.
  - **Bỏ sót (FN = 11):** `d19_084`, `pedestrian` tại khoảng (399,139)–(405,157), cao 18 px, đứng sát xe buýt. Cùng ảnh còn sót một `truck` trắng nhỏ (cao 28 px) bị xe buýt che một phần. Giả thuyết: vật chỉ vừa qua ngưỡng 16 px, bị che và nằm cạnh vật lớn sáng màu. Ảnh 480×300 phóng lên 640 có quá ít chi tiết. `d19_035` (xe cao 16 px ở cuối đường) bị sót cùng lý do.
  - **Nhận nhầm (FP = 20):** cũng trong `d19_084`, model dự đoán `truck` 0,31 cho box lớn (249,70)–(420,190) trùng với **xe buýt**, trong khi guideline không gán xe buýt. Giả thuyết: COCO học xe buýt và xe tải đều là xe lớn hình hộp, và tập train của tôi có ít ảnh xe buýt được để trống để model học bỏ qua. Ví dụ khác: `d19_253`, `pedestrian` 0,52 cho **người đang đạp xe** ở mép phải. Người đạp xe và người đi bộ trông giống nhau từ phía sau, và tập train có ít mẫu người đạp xe không gán. `d19_024` là lỗi đổi lớp: van trắng chở hàng (nhãn `truck`) bị đoán `car` 0,53.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 rải đều 7 đoạn ghi (2–3 ảnh mỗi đoạn). Ảnh model chọn tập trung hơn: vòng 1 lấy 5/15 ảnh từ R07, vòng 2 lấy 4 ảnh từ R08 và 4 từ R01, và không chọn ảnh từ R02 ở cả hai vòng. Đây là những ảnh "khó": đông xe (vòng 1 có ảnh tới 12 box có độ tin cậy ≥ 0,05), ngược sáng, bóng cây đậm, xe nhỏ ở xa, pickup hoặc van dễ nhầm lớp. Điểm bất định của ảnh được chọn giảm từ 0,76–0,94 (vòng 1) xuống 0,50–0,89 (vòng 2), cho thấy model chắc chắn hơn sau mỗi vòng. Hiệu quả thể hiện qua số liệu: chỉ thêm 15 ảnh ở vòng 1 mà mAP50 tăng 0,086, nhiều hơn mức tăng 0,050 của 20 ảnh chọn đều ở vòng 0 so với baseline.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test nhỏ và lệch lớp: `truck` có 8 box và `pedestrian` có 11 box, nên AP50 của hai lớp này dao động mạnh khi chỉ một hai box thay đổi. Ví dụ, recall `truck` đi từ 0,625 xuống 0,5 rồi lên lại 0,625 chỉ vì một box. Ba đoạn ghi R04–R06 không có trong pool, nên bộ test đo khả năng tổng quát sang đoạn ghi mới, nhưng chỉ đại diện cho ba bối cảnh đường phố ban ngày và không có đêm hay mưa. Mỗi vòng chỉ train một lần với một seed, không có khoảng tin cậy, nên chênh lệch nhỏ (như AP50 `car` 0,906 → 0,899) nên coi là nhiễu. Ngoài ra, các vòng sau có nhiều ảnh train hơn, nên không tách được bao nhiêu phần cải thiện đến từ cách chọn ảnh bất định và bao nhiêu từ việc có thêm dữ liệu.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round2 vì đã đủ các vòng theo rubric. Vòng 2 đã sinh `selections/round3.txt` và `prelabels/round3.xml`, tôi giữ lại trong repo. Nếu có thêm hai giờ, tôi sẽ: (1) làm vòng 3 để xem mAP còn tăng hay đã bão hòa; (2) chạy một nhánh đối chứng chọn 15 ảnh ngẫu nhiên mỗi vòng với cùng số ảnh, để tách hiệu quả của active learning khỏi hiệu quả của việc thêm dữ liệu; (3) chủ động thêm ảnh có xe buýt và người đạp xe (gán đúng là không có box) để giảm nhận nhầm sang `truck` và `pedestrian`; (4) train lại với vài seed để ước lượng độ dao động của mAP.
