# Mini-RAG Buổi 1 — pipeline RAG tối thiểu chạy được

Bộ khung xương của dự án "Trợ lý hỏi đáp quy chế và tài liệu môn học", viết bằng NumPy thuần theo đúng kiến trúc trong Lộ trình học RAG. Không cần cài thêm gì ngoài `numpy`.

## Chạy thử

```bash
cd mini-rag-buoi1
python3 mini_rag.py
```

## Sơ đồ pipeline ↔ code

```
Tài liệu ──► cắt đoạn ──► vector hoá ──► KHO VECTOR        (Bước 1: làm một lần)
                                              │
Câu hỏi ──► vector hoá ──► cosine top-k ──► đoạn thắng ──► trả lời + nguồn / từ chối
                              (Bước 2)                       (Bước 3: mỗi câu hỏi)
```

| Khối trong `mini_rag.py` | Thuộc bước | Ghi chú |
|---|---|---|
| `cat_doan` / `nap_tai_lieu` | 1 — Lập chỉ mục | Cắt theo đoạn văn; đoạn dài cắt tiếp theo ký tự + chồng lấn 80 ký tự. Mỗi đoạn giữ metadata (file, số đoạn) để dẫn nguồn. |
| `KhoVectorTFIDF` | 1 — Lập chỉ mục | Từ điển + IDF xây một lần; mọi đoạn thành vector. Đây là chỗ sẽ thay bằng embedding thật. |
| `tim_top_k` | 2 — Truy xuất | Cosine với mọi đoạn → argsort giảm dần → top-k (đúng buổi 3). |
| `MiniRAG.hoi` | 3 — Trả lời | Điểm cao nhất < ngưỡng → từ chối. Ngược lại trả đoạn thắng kèm nguồn. Đây là chỗ sẽ thay bằng LLM + prompt ràng buộc (buổi 5). |

## Kết quả chạy thật (30/11/2026)

Kho: 8 đoạn, từ điển 172 từ (từ `tai_lieu_mau.txt` — quy chế mẫu 8 mục).

| Câu hỏi | Đoạn thắng | Điểm cosine | Kết quả |
|---|---|---|---|
| Đăng ký tối đa bao nhiêu tín chỉ? | Đoạn 1 (đăng ký học) | 0.753 | ✓ |
| Chưa đóng học phí thì bị sao? | Đoạn 3 (học phí) | 0.590 | ✓ hỏi bằng lời khác hẳn văn bản vẫn tìm đúng |
| Trả sách quá hạn bị phạt thế nào? | Đoạn 5 (thư viện) | 0.446 | ✓ |
| Phúc khảo nộp đơn trong bao lâu? | Đoạn 8 (phúc khảo) | 0.518 | ✓ |
| Thủ tục cấp bằng tốt nghiệp? (câu bẫy) | Đoạn 6 (học bổng) | 0.150 | ✓ Từ chối — tài liệu không có |

## Bài học về ngưỡng từ chối (đã vấp thật khi chạy)

- Lần chạy đầu đặt ngưỡng 0.15: câu bẫy đạt đúng 0.150 nên hệ thống **trả lời sai** bằng đoạn học bổng.
- Điểm của các câu hỏi thật đều ≥ 0.446, câu bẫy chỉ 0.150 → đặt ngưỡng **0.20** là khoảng giữa an toàn, cả 5 câu đều đúng hành vi.
- Nguyên tắc: ngưỡng không đoán mò — chạy một bộ câu hỏi kiểm tra (có cả câu bẫy), nhìn phân bố điểm rồi mới chốt ngưỡng. Đây chính là hạt giống của phần đánh giá precision/recall ở buổi 5.

## Giới hạn đã biết (đúng như lộ trình dự báo)

- TF-IDF khớp theo **từ**, không hiểu nghĩa: câu hỏi dùng từ đồng nghĩa hoàn toàn khác văn bản sẽ tìm kém. Khắc phục ở buổi 2/tuần 2 bằng embedding thật hỗ trợ tiếng Việt.
- "Trả lời" hiện trích nguyên đoạn thắng, chưa phải câu trả lời diễn đạt lại — việc của LLM ở tuần 3.
- Tài liệu đang là file .txt mẫu; tài liệu thật (PDF/Word quy chế) cần bộ nạp riêng ở tuần 2.

## Việc tiếp theo

1. **Buổi 2:** thay `KhoVectorTFIDF` bằng mô hình embedding tiếng Việt, giữ nguyên khung — so sánh điểm/độ chính xác trước và sau.
2. Thử thách tự kiểm: thêm 1 đoạn quy chế mới vào `tai_lieu_mau.txt` và 1 câu bẫy mới, chạy lại — hệ thống còn đúng hành vi không?
