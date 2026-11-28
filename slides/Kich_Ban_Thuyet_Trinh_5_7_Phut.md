# KỊCH BẢN THUYẾT TRÌNH & BẢO VỆ BÀI TẬP LỚN (5 – 7 PHÚT)
**Đề tài:** Tối ưu hóa đa mục tiêu có ràng buộc cho mạng nơ-ron gọn nhẹ (Compact PyTorch MLP) trên thiết bị biên  
**Repository:** `https://github.com/huudong2204-source/mlp-constrained-multiobjective-optimization`

---

## Phần A: Phân bổ thời gian 6 phút (Kèm Live Demo)

| Thời gian | Slide | Trọng tâm trình bày (Nói ngắn gọn, nhấn mạnh Tối ưu hóa) |
|---|---|---|
| **0:00 – 0:40** | Slide 1–2 | Giới thiệu bối cảnh triển khai Edge AI (giới hạn SRAM $\le 32.0$ KiB = 8.192 tham số FP32) trên bộ benchmark công khai **UCI Digits** (1.797 mẫu, DOI `10.24432/C50P49`). Nhấn mạnh quy trình **không rò rỉ dữ liệu** (tập Test 360 mẫu bị khóa hoàn toàn). |
| **0:40 – 1:45** | Slide 3 | Trình bày **Mô hình hóa Toán học**: 7 biến quyết định $x = (h_1, h_2, p_{\text{drop}}, \eta, \lambda_{\text{wd}}, B, \text{opt})$, công thức đóng $P(h_1, h_2)$ và đẳng thức cộng tuyến $P - C_{\text{MAC}} \equiv h_1+h_2+10$, 2 hàm mục tiêu $(f_1, f_2)$ và 3 ràng buộc $g_1$ (bộ nhớ white-box), $g_2$ (độ trễ CPU đo thực tế), $g_3$ (quá khớp $\le 3.0\%$). |
| **1:45 – 2:35** | Slide 4 | Giải thích nguyên lý **GP-CEI** (mã hóa GP 8 chiều tách biến chỉ báo độ sâu $z_\delta$, ARD Matérn-5/2 + WhiteKernel, Two-Phase Log-CEI, khai thác mặt nạ cứng $g_1$) và **NSGA-II** (Deb's constraint-domination chuẩn hóa, SBX, ordinal creep, hash-cache) đặt cạnh **RandomSearch** và 2 Baseline ở cùng ngân sách 32 đánh giá × 10 seed. |
| **2:35 – 3:45** | Slide 5–6 | Đọc nhanh số liệu hội tụ & kiểm định thống kê 10 seed (Friedman $p=0.001662$, Wilcoxon GP-CEI vs. RandomSearch) và chỉ vào **Biên Pareto** với 3 kịch bản triển khai (Ultra-Tiny, Knee Point, GP-CEI Winner). |
| **3:45 – 4:30** | Slide 7–8 | Nhấn mạnh phát hiện **Giá bóng KKT** (vượt 32 KiB lợi suất tiệm cận 0) & **Kết quả tập Test khóa**: Winner `96-0` đạt **`98.25% ± 0.42%`** Test Macro-F1, **giảm `58.1%` bộ nhớ** so với Baseline-Default và thỏa 100% ràng buộc. |
| **4:30 – 6:00** | **Live Demo** | Mở terminal tại thư mục repo, chạy `pytest -v` (3/3 PASS kiểm chứng công thức & zero-leakage) và `python -m src.run_experiments --demo` (~20 giây) cho giảng viên thấy trực tiếp vòng lặp tối ưu, kiểm tra $g_1, g_2, g_3$, và log CSV/JSON sinh ra tại chỗ! |

---

## Phần B: 8 Câu hỏi Phản biện Thường gặp của Giảng viên & Cách trả lời Ghi điểm 10/10

1. **Hỏi: Tại sao lại chọn 10 seed thay vì 3 hoặc 5 seed?**
   - *Đáp:* Với kiểm định phi tham số Wilcoxon signed-rank 2 phía, giá trị $p$ nhỏ nhất có thể là $2 / 2^S$. Khi $S=5$, $p_{\min} = 0.0625 > 0.05$ nên về mặt toán học không bao giờ đạt ý nghĩa thống kê ở mức $\alpha=0.05$. Chạy đúng $S=10$ seed cho $p_{\min} = 0.00195 < 0.01$, đảm bảo độ tin cậy thống kê thực sự.
2. **Hỏi: Tại sao không đưa cả Params và MACs làm 2 mục tiêu riêng biệt?**
   - *Đáp:* Với MLP dày đặc không chia sẻ trọng số, ta chứng minh được đẳng thức $P(h_1, h_2) - C_{\text{MAC}}(h_1, h_2) \equiv h_1 + h_2 + 10$, khiến hệ số tương quan $> 0.999$. Đưa cả hai vào hàm mục tiêu sẽ tạo bài toán suy biến hạng và làm sai lệch crowding distance trong NSGA-II. Thay vào đó, nhóm giữ 2 mục tiêu trực giao (Error vs. Size KiB) và dùng $g_2$ (độ trễ CPU thực tế) để bắt chi phí phân phối lớp sâu.
3. **Hỏi: GP-CEI có gian lận không khi dùng mặt nạ cứng $P(x) \le 8{,}192$?**
   - *Đáp:* Không ạ — đây là kỹ thuật chuẩn trong tối ưu hóa gọi là **Grey-Box Optimization (Khai thác ràng buộc giải tích đã biết)**. Vì $P(h_1, h_2)$ có công thức đóng $\mathcal{O}(1)$ tính trước khi huấn luyện, dùng GP để xấp xỉ $g_1$ là thừa thãi và kém hiệu quả. Trong khi đó, hai ràng buộc hộp đen $g_2$ (độ trễ) và $g_3$ (quá khớp) vẫn được mô hình hóa hoàn toàn bằng GP độc lập.
4. **Hỏi: Nếu ở các vòng đầu GP-CEI chưa tìm được điểm khả thi nào thì công thức EI tính thế nào?**
   - *Đáp:* Em áp dụng **Two-Phase Log-CEI**: khi tập khả thi $\mathcal{F}_t = \emptyset$ (Phase I), thuật toán không đưa điểm bất khả thi vào EI mà chuyển sang cực đại hóa $\sum \log \Phi(-\mu_{g_i}/\sigma_{g_i})$ (tối đa xác suất khả thi). Ngay khi có điểm khả thi đầu tiên, thuật toán chuyển sang Phase II tính $\log\text{EI} + \sum \log\text{PoF}_i$ bằng thang log để chống tràn số float64.
5. **Hỏi: Tại sao phải tách biến chỉ báo độ sâu $z_\delta = \mathbb{I}[h_2 > 0]$ khi mã hóa vào GP?**
   - *Đáp:* Vì $h_2 = 0$ đại diện cho mạng 1 lớp ẩn (thay đổi tô-pô kiến trúc), khác hoàn toàn với $h_2 = 16$ (mạng 2 lớp ẩn). Nếu ghép chung vào một trục số thực, khoảng cách Euclid trong nhân Matérn-5/2 bị sai lệch tại biên 0. Tách $z_\delta \in \{0, 1\}$ khỏi $\log_2(h_2)$ bảo toàn tính trơn cục bộ của hàm thay thế.
6. **Hỏi: Làm sao đảm bảo không có data leakage từ tập Test?**
   - *Đáp:* Trong `src/data_utils.py`, tập Test 360 mẫu được tách 1 lần duy nhất ngay đầu (`stratify=y, random_state=42`). Toàn bộ `StandardScaler` chỉ `fit` trên từng tập train fold của 5-Fold CV. Mọi quá trình tối ưu (`RandomSearch`, `GP-CEI`, `NSGA-II`), chọn nghiệm Pareto và Knee Point chỉ nhìn thấy CV trên tập Dev. Tập Test chỉ được gọi duy nhất ở Bước 6 cuối cùng.
7. **Hỏi: Đo `gen_gap` bằng accuracy chạy trong vòng lặp train có đúng không?**
   - *Đáp:* Sai nếu đo ở `model.train()`, vì khi Dropout cao (0.4–0.5) độ chính xác trên tập train bị kéo tụt giả tạo, làm `gen_gap` âm giả. Trong `src/models.py`, cả `train_acc` và `val_acc` đều được đo nhất quán ở chế độ `model.eval()` với `torch.inference_mode()`.
8. **Hỏi: Kết luận cuối cùng chọn nghiệm nào và trong điều kiện nào cần đổi nghiệm?**
   - *Đáp:* Với thiết bị biên chuẩn 32 KiB SRAM, em chọn **GP-CEI Optimal** (`96-0`, `28.2` KiB, Test F1 `98.25%`, thỏa 100% ràng buộc). Nếu triển khai lên vi điều khiển siêu nhỏ dưới 14 KiB SRAM, có thể chuyển ngay sang điểm Pareto **Ultra-Tiny** (`32-0`, `9.4` KiB) mà không phải chạy lại tối ưu!
