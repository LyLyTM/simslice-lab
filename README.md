# simslice-lab — Lát cắt và tiết diện của đơn hình

Mô phỏng chính xác bài báo **Jean-Luc Marichal, "Slices and sections of
simplices: formulas, history, and the state of the art"**
(arXiv:2612.27755, nộp 17/12/2026).

Cho đơn hình `n` chiều `S`, dạng tuyến tính `w`, và `c_k = w·v_k` là giá
trị tại các đỉnh. Với `λ` đều trên đơn hình xác suất và `Y = Σ c_k λ_k`:

- **Lát cắt (slice)** `Vol_n({w·x ≤ z} ∩ S)/Vol_n(S) = P(Y ≤ z)
  = Δ[(·−z)_−^n : c_0,…,c_n]` (Theorem 3.1), dạng tường minh (3.2) khi
  các nút phân biệt; slab là hiệu hai lát cắt.
- **Tiết diện (section)** `Vol_{n−1}({w·x = z} ∩ S)/Vol_n(S)
  = ‖w‖·M(z|c)` với `M(z|c) = n·Δ[(·−z)_+^{n−1} : c_0,…,c_n]`
  (Theorem 4.1) — chính là B-spline Curry–Schoenberg, mật độ của `Y`.
- **Tiết diện trung tuyến (medial)**: Proposition 4.3, dạng vectơ
  Corollary 4.6 `Vol(H_R∩S) = C(n−1,r−1)/2^{n−1} ‖Σ_{k∈R} n_k‖`, hệ quả
  Yetter (4.7) về tổng bình phương thể tích, và hằng số sắc `μ_n`
  (Corollary 4.7): tiết diện trung tuyến vượt mọi facet iff `n = 5`
  hoặc `n ≥ 7`.
- **Tiết diện cực đại theo hướng cho trước**: duy nhất (Proposition 4.8),
  tứ diện có công thức đóng `z* = (c_2c_3 − c_0c_1)/σ`,
  `σ = c_2+c_3−c_0−c_1`, diện tích cực đại `3·Vol_3(S)‖w‖/σ`
  (Theorem 4.9); vật thể tiết diện của tứ diện đều là hình lập phương
  (Remark 4.10).
- **Ứng dụng**: phân phối tổ hợp tuyến tính thống kê thứ tự đều
  (Mục 6.1), ổn định số của B-spline qua truy hồi de Boor–Cox (Mục 6.2).

## Cài đặt và chạy

Chỉ dùng thư viện chuẩn Python ≥ 3.10.

```bash
python3 -m unittest discover -s tests -v   # 31 test
python3 benchmarks/bench_simslice.py        # 15 bảng benchmark (~11 giây)
```

## Nội dung

`simslice_lab/core.py` cài đặt, với số học `Fraction` chính xác ở mọi đối
tượng hữu tỉ:

- công thức sai phân chia (3.2)/(4.2) cho nút phân biệt, và sai phân chia
  hợp lưu (confluent) qua nội suy Hermite cho nút lặp — kể cả `z` trùng
  nút — đối chiếu dạng đóng beta/Bernstein cho nút hai giá trị
  (`Y = a + (b−a)·Beta(s,r)`, CDF là đuôi nhị thức);
- truy hồi de Boor–Cox cho `M(z|c)` (ổn định số), phân rã đơn hình có dấu
  Lemma 3.5/3.6, mật độ đa thức từng đoạn chính xác và mô-men `E[Y^p]`
  bằng tích phân từng đoạn;
- oracle hình học độc lập: cắt đơn hình bởi nửa không gian/siêu phẳng rồi
  phân rã đa diện thành quạt (fan triangulation) đệ quy qua các facet,
  thể tích bằng định thức Gram;
- vectơ diện tích facet (tích chéo suy rộng), thể tích tiết diện trung
  tuyến bình phương chính xác, tổng Yetter, `μ_n` và họ đơn hình sắc nét
  trong chứng minh Corollary 4.7 (`S = {x : u_k·x ≤ 1}`);
- tiết diện cực đại tứ diện, phương trình tới hạn Proposition 4.8, quét
  khoảng nút chứa `z*`, kiểm lõm Brunn `φ^{1/(n−1)}`;
- nút thống kê thứ tự `c_k = Σ_{i>k} a_i`, thể tích từ bất đẳng thức
  Proposition 2.1, tìm kiếm tiết diện lớn nhất so facet lớn nhất.

## Phát hiện chính (benchmark 15 bảng)

- **Công thức khớp oracle hình học tới máy**: cắt + phân rã quạt cho sai
  lệch tối đa `7,8e−16` (tỉ lệ lát cắt) và `1,8e−15` (thể tích tiết diện)
  trên đơn hình ngẫu nhiên `n = 2..5`; sai phân chia hợp lưu khớp tuyệt
  đối dạng beta hai giá trị mọi `(r,s)` kiểm được, de Boor khớp `Fraction`
  chính xác trên lưới nút lặp ngẫu nhiên.
- **Phân rã có dấu triệt tiêu mạnh dần**: nút cách đều `0..n`, `z = n/2`:
  tổng luôn `1/2` nhưng `Σ|hạng tử|` tăng `0,62 → 6,35 → 40,7 → 276`
  tại `n = 3, 10, 15, 20` (triệt tiêu ×553 tại `n = 20`) — bằng chứng số
  cho Remark 3.3(b).
- **Ổn định số là vấn đề thật ở n vừa**: nút cách đều trên `[0,1]`,
  `M(1/2)`: công thức trực tiếp sai `1,2e−14` tại `n = 10`, `1,6e−10`
  tại `n = 30`, `7,9e−7` tại `n = 50`; de Boor–Cox giữ sai số `≤ 3,6e−15`
  mọi `n ≤ 60`. Ngưỡng "khoảng hai chục tài sản" trong Mục 6.1 là đúng
  bậc độ lớn: tại `n = 20` đã mất ~3 chữ số thập phân.
- **Yetter tuyệt đối**: `Σ_{|R|=r} Vol(H_R)^2 = C(n−1,r−1)^3/4^{n−1}
  Σ_k Vol(F_k)^2` khớp `Fraction` trên đơn hình ngẫu nhiên `n = 2..7`;
  tỉ lệ theo `r` đạt đỉnh ở `r` giữa (n=7: `0,000/0,053/0,824/1,953/…`).
- **`μ_n` dao động chẵn/lẻ và họ sắc nét hội tụ chậm**: `μ = 1/2, 1, 3/4,
  9/8, 15/16, 5/4, 35/32, …`, `μ_n/√(n/2π) = 0,988/0,995/0,998/0,999`
  tại `n = 20/50/100/200`. Họ `ε → 0` trong chứng minh chỉ đạt ~99% của
  `μ_n` tại `ε = 1/1000` (n=5: `0,224 → 0,648 → 1,063 → 1,119` so
  `μ_5 = 1,125`) và tại `ε = 1/2` tỉ lệ sụp còn `0,22–0,75` — tính sắc
  nét là hiện tượng giới hạn thật sự, không thấy ở đơn hình "thường".
- **Tiết diện cực đại tứ diện**: `z*` luôn nằm trong khoảng nút giữa,
  `M(z*) = 3/σ` chính xác, tích khoảng cách hai phía bằng nhau
  `(z*−c_0)(z*−c_1) = (c_2−z*)(c_3−z*)`; vật thể tiết diện tứ diện đều
  khớp `2/‖w‖_∞` sai lệch `6,8e−14` trên 2.000 hướng.
- **`z*` tập trung ở khoảng nút giữa** (câu hỏi Mục 5): histogram 300
  bộ nút ngẫu nhiên — n=3: 300/300 ở khoảng giữa duy nhất; n=4:
  `141/159` hai khoảng giữa; n=5: `52/203/45`; n=8: đỉnh đôi
  `127/128` ở hai khoảng trung tâm, chỉ `2/300` lệch quá một khoảng;
  n=12 không mẫu nào ngoài 6 khoảng giữa. Ví dụ bài báo
  `c = (0,1,2,3,5,11)` cho `z* ≈ 3,027 ∈ (3,5)` tái lập đúng.
- **Lõm Brunn không vi phạm**: `0/17.700` kiểm tra lõm rời rạc của
  `φ^{1/(n−1)}` trên 300 bộ nút ngẫu nhiên `n = 2..7` (dùng de Boor;
  công thức trực tiếp cho vi phạm giả do triệt tiêu gần đầu mút).
- **Tiết diện lớn nhất so facet**: đơn hình ngẫu nhiên, tìm kiếm 250
  hướng — n=3: max `0,971`, n=4: `0,880`, n=5: `0,682` (trung bình
  `0,64/0,50/0,44`): hiện tượng Walkup (n=5 vượt facet) không xuất hiện
  ngẫu nhiên, cần họ suy biến kiểu `μ_n` ở trên.
- **Độ trơn tại nút**: nút bội `m` cho `M ∈ C^{n−1−m}` và bước nhảy đạo
  hàm cấp `n−m` khác 0 tường minh (kiểm chính xác bằng đa thức từng
  đoạn); mô-men khớp dạng đóng `E[Y] = mean(c)`,
  `Var = ((n+1)Σc² − (Σc)²)/((n+1)²(n+2))`.

## English summary

Exact `Fraction` simulation of Marichal's survey on slices and sections
of simplices (arXiv:2612.27755): divided-difference formulas (Thm 3.1/4.1)
with confluent Hermite evaluation for repeated knots, de Boor–Cox
B-spline recurrence, an independent geometric oracle (halfspace clipping
+ fan triangulation, agreement ~1e-15), medial sections and Yetter's
identity (exact), the sharp constant `μ_n` and its extremal family,
maximal tetrahedron sections and the cube cross-section body, the knot
interval containing the maximizer `z*`, Brunn concavity, order-statistics
distributions, and numerical cancellation/stability measurements.
31 unit tests, 15 benchmark tables, standard library only.
