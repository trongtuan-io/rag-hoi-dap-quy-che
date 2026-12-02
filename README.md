# Mini-RAG Buổi 1 — pipeline RAG tối thiểu chạy được

Bộ khung xương của dự án "Trợ lý hỏi đáp quy chế và tài liệu môn học", viết bằng NumPy thuần theo đúng kiến trúc trong Lộ trình học RAG. Không cần cài thêm gì ngoài `numpy`.

## Chạy thử

Bản console:

```bash
python3 mini_rag.py
```

## App web (Streamlit)

`app.py` là giao diện web bọc quanh đúng pipeline của `mini_rag.py` (import thẳng `cat_doan` + `KhoVectorTFIDF`, không viết lại thuật toán):

- Chọn nguồn tài liệu: file mẫu / tải file `.txt` lên / dán văn bản.
- Trượt chỉnh **ngưỡng từ chối** và **top-k** ngay trên giao diện để thí nghiệm bài học về ngưỡng.
- Trả lời kèm nguồn (số đoạn + điểm cosine), dưới ngưỡng thì từ chối; xem được chi tiết các đoạn gần nhất và toàn bộ đoạn đã cắt.

```bash
pip install -r requirements.txt
streamlit run app.py
```

App mở ở `http://localhost:8501`.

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

## Buổi 2 — thay TF-IDF bằng embedding (30/11/2026)

`KhoVectorEmbedding` dùng model `paraphrase-multilingual-MiniLM-L12-v2` (hỗ trợ tiếng Việt, chạy CPU, vector 384 chiều) và **cùng interface** với `KhoVectorTFIDF` nên khung truy xuất/trả lời không đổi. `danh_gia.py` chạy bộ kiểm tra 7 câu (4 câu gốc buổi 1 + 2 câu diễn đạt lại bằng lời khác hẳn + 1 câu bẫy) qua cả hai cách:

| Câu hỏi | Đoạn đúng | TF-IDF | Embedding |
|---|---|---|---|
| Đăng ký tối đa bao nhiêu tín chỉ? | 1 | ✓ 0.753 | ✓ 0.814 |
| Chưa đóng học phí thì bị sao? | 3 | ✓ 0.590 | ✓ 0.575 |
| Trả sách quá hạn bị phạt thế nào? | 5 | ✓ 0.446 | ✓ 0.689 |
| Phúc khảo nộp đơn trong bao lâu? | 8 | ✓ 0.518 | ✓ 0.788 |
| Em nộp tiền học trễ hạn thì có sao không? (diễn đạt lại) | 3 | ✗ ra đoạn 6, 0.213 | ✓ 0.618 |
| Muốn xin xem lại điểm thi thì phải làm đơn trong mấy ngày? (diễn đạt lại) | 8 | ✗ ra đoạn 4, 0.371 | ✓ 0.716 |
| Thủ tục cấp bằng tốt nghiệp? (câu bẫy) | — | ✓ từ chối (0.150) | ✓ từ chối (0.412) |
| **Tổng** | | **5/7** | **7/7** |

Hai câu diễn đạt lại là chỗ khác biệt rõ nhất: TF-IDF khớp theo từ nên "nộp tiền học trễ hạn" bị kéo sang đoạn học bổng (chung chữ "học"), còn embedding hiểu nghĩa nên về đúng đoạn học phí.

Ngưỡng cũng phải chốt lại theo loại vector: điểm embedding của câu thật nằm ở 0.575–0.814, câu bẫy 0.412 → ngưỡng **0.49** (giữa khoảng an toàn), khác hẳn 0.20 của TF-IDF. App Streamlit đã có nút chọn TF-IDF / Embedding, ngưỡng mặc định tự đổi theo cách chọn.

## Tuần 2 — nạp tài liệu thật PDF/Word (30/11/2026)

`doc_van_ban()` trong `mini_rag.py` đọc tài liệu theo đuôi file: `.txt` đọc thẳng, `.pdf` qua `pypdf`, `.docx` qua `python-docx` — phần cắt đoạn và mọi bước sau không đổi. Repo có sẵn 3 file mẫu cùng một nội dung quy chế ở 3 định dạng để đối chiếu. Kết quả chạy thật:

| Định dạng | Số đoạn | Ghi chú |
|---|---|---|
| .txt | 8 | Chuẩn gốc |
| .docx | 8 | Khớp hệt bản .txt (Word giữ cấu trúc đoạn văn), điểm số từng câu không đổi |
| .pdf | 4 | PDF trích chữ theo trang, mất dấu ngắt đoạn nên các đoạn gộp lại rồi bị cắt theo ký tự (600, chồng lấn 80) |

Hỏi đáp trên PDF vẫn đúng: câu tín chỉ → Đoạn 1 (0.588), câu bẫy → từ chối (0.088). App Streamlit đã nhận tải cả 3 định dạng. Giới hạn thật của PDF: chỉ lấy được lớp chữ có sẵn — PDF scan dạng ảnh phải qua OCR, chưa làm.

## Tuần 3 — LLM sinh câu trả lời có dẫn nguồn (30/11/2026)

`MiniRAG.hoi_llm()` thay bước trích nguyên đoạn bằng LLM (Gemini, gói `google-genai`, key đọc từ biến môi trường `GEMINI_API_KEY`). Hai hàng rào chống bịa:

1. **Từ chối trước khi gọi LLM** — điểm truy xuất dưới ngưỡng thì trả về `None` ngay, câu ngoài tài liệu không bao giờ tới được model.
2. **Prompt ràng buộc** (`tao_prompt`) — chỉ được dùng các đoạn được cấp, cấm kiến thức bên ngoài, bắt ghi nguồn `[Đoạn N]`, và nếu đoạn không đủ thông tin thì phải nói "Tài liệu không có thông tin này."

Đã kiểm chứng phần logic bằng LLM giả (không cần key): câu thật → LLM được gọi với prompt chứa đúng đoạn thắng + luật dẫn nguồn; câu bẫy → LLM không hề được gọi; thiếu key → báo lỗi rõ ràng kèm hướng dẫn. App Streamlit có tuỳ chọn bật LLM + ô nhập key (chỉ giữ trong phiên); gọi LLM lỗi thì tự quay về hiển thị đoạn trích gốc. Chạy live cần key Gemini mới tạo ở Google AI Studio:

```bash
export GEMINI_API_KEY="key_cua_ban"
streamlit run app.py   # rồi tích "Dùng LLM diễn đạt lại câu trả lời"
```

Lưu ý đã rút từ bài PhoBot: nếu gọi `gemini-2.5-flash` bị 404 với key mới thì mở ListModels bằng chính key đó và sửa hằng `TEN_MODEL_LLM` theo đúng tên model trả về.

## Buổi 5 — đánh giá bài bản (30/11/2026)

`danh_gia.py` mở rộng bộ kiểm tra lên **19 câu** (mỗi đoạn 2 câu: 1 thẳng + 1 diễn đạt lại, cộng 3 câu bẫy) và đo Top-1, Recall@3, MRR, tỉ lệ từ chối đúng, độ chính xác toàn trình; phần LLM kiểm thêm dẫn nguồn đúng đoạn + có mặt số liệu chính (chạy bằng LLM giả khi chưa có key, tự chuyển Gemini thật khi có `GEMINI_API_KEY`).

Phát hiện quan trọng nhất: **ngưỡng chốt trên bộ 7 câu đã không đứng vững trên bộ 19 câu.** Hai câu bẫy mới của TF-IDF đạt 0.223 và 0.243 — lọt qua ngưỡng 0.20 cũ và bị trả lời sai; câu bẫy "nghỉ hè" của Embedding đạt 0.473, sát ngưỡng 0.49 cũ. Chốt lại ngưỡng theo khoảng an toàn của bộ 19 câu (TF-IDF **0.30**, Embedding **0.51**), kết quả sau khi chốt lại:

| Chỉ số | TF-IDF (0.30) | Embedding (0.51) |
|---|---|---|
| Top-1 | 14/16 | 16/16 |
| Recall@3 | 15/16 | 16/16 |
| MRR | 0.91 | 1.00 |
| Từ chối đúng | 3/3 | 3/3 |
| Toàn trình | 17/19 | 19/19 |
| Kiểm tra LLM (nguồn + số liệu) | 17/19 | 19/19 |

Hai câu TF-IDF còn sai đều là câu diễn đạt lại — lỗi nằm ở khâu truy xuất (đoạn đúng hạng 2 hoặc ngoài top-3), không phải lỗi ngưỡng, và cũng không phải lỗi của LLM: model chỉ thấy những đoạn truy xuất đưa cho. Đây là lý do phải đo truy xuất riêng trước khi đánh giá câu trả lời.

## Giới hạn đã biết (đúng như lộ trình dự báo)

- Bản TF-IDF khớp theo **từ**, không hiểu nghĩa — đã có bản embedding ở buổi 2 để thay thế khi cần hiểu nghĩa (đổi lại: phải tải model ~470 MB và điểm số không dùng chung ngưỡng với TF-IDF).
- Chế độ LLM cần API key và mạng; chất lượng diễn đạt phụ thuộc model, còn đúng/sai vẫn do khâu truy xuất + ngưỡng quyết định.
- PDF scan (ảnh chụp) chưa đọc được vì chưa có OCR.

## Việc tiếp theo

1. Nạp thử tài liệu môn học thật thay cho file quy chế mẫu (đề cương, slide, quy định thi).
2. Chạy lại phần kiểm tra LLM bằng Gemini thật khi có key, so với kết quả LLM giả.
3. Thử thách tự kiểm: thêm 1 đoạn quy chế mới vào `tai_lieu_mau.txt` và 1 câu bẫy mới, chạy lại `danh_gia.py` — hệ thống còn đúng hành vi không?
