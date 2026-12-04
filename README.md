# Trợ lý hỏi đáp tài liệu bằng RAG

Hệ thống hỏi đáp trên tài liệu riêng (quy chế, tài liệu học tập, văn bản nội bộ...) theo kiến trúc **RAG (Retrieval-Augmented Generation)**: câu trả lời được xây từ chính các đoạn tài liệu truy xuất được, luôn kèm nguồn, và **từ chối trả lời khi tài liệu không có thông tin** thay vì suy đoán.

Viết bằng Python + NumPy thuần cho phần lõi — không dùng framework RAG (LangChain/LlamaIndex) để nắm rõ từng bước của pipeline.

## Tính năng

- Nạp tài liệu **.txt / .pdf / .docx** (PDF scan dạng ảnh chưa hỗ trợ vì chưa có OCR)
- Hai cách vector hoá hoán đổi được: **TF-IDF viết tay** (nhẹ, không cần model) và **Embedding** (`paraphrase-multilingual-MiniLM-L12-v2`, hiểu ngữ nghĩa tiếng Việt, vector 384 chiều)
- Truy xuất bằng **cosine similarity**, lấy top-k đoạn liên quan nhất
- **Cổng từ chối theo ngưỡng điểm**: đoạn tốt nhất dưới ngưỡng thì hệ thống từ chối — ngưỡng được tune bằng bộ đánh giá riêng cho từng loại vector, không đặt cảm tính
- Tuỳ chọn **LLM (Gemini) diễn đạt lại** câu trả lời từ các đoạn truy xuất, có prompt ràng buộc chỉ dùng tài liệu được cấp + bắt buộc dẫn nguồn `[Đoạn N]`. Việc từ chối xảy ra **trước** khi gọi LLM
- Giao diện web **Streamlit**: tải tài liệu, chuyển TF-IDF/Embedding, chỉnh ngưỡng + top-k, xem chi tiết truy xuất
- Bộ **đánh giá định lượng** (`danh_gia.py`): Top-1, Recall@3, MRR, tỉ lệ từ chối đúng, kiểm tra dẫn nguồn của LLM

## Kiến trúc

```
Tài liệu ──► đọc text ──► cắt đoạn (600 ký tự, overlap 80) ──► vector hoá ──► KHO VECTOR   (lập chỉ mục, 1 lần)
                                                                                    │
Câu hỏi ──► vector hoá ──► cosine với mọi đoạn ──► top-k ──► điểm < ngưỡng ──► TỪ CHỐI
                                                              │
                                                              └─► điểm ≥ ngưỡng ──► trích đoạn kèm nguồn
                                                                                   hoặc LLM diễn đạt lại
```

| File | Vai trò |
|---|---|
| `rag.py` | Lõi pipeline: đọc tài liệu, cắt đoạn, hai kho vector (TF-IDF/Embedding), truy xuất top-k, trả lời/từ chối, gọi Gemini |
| `app.py` | Giao diện Streamlit — import thẳng lõi từ `rag.py`, không viết lại thuật toán |
| `danh_gia.py` | Bộ eval 19 câu (16 câu thật + 3 câu bẫy) đo chất lượng truy xuất và độ trung thực |
| `tai_lieu_mau.*` | Tài liệu mẫu (quy chế 8 mục) ở 3 định dạng để thử nhanh |

## Cài đặt

```bash
pip install -r requirements.txt
```

Chỉ chạy bản TF-IDF thì cần duy nhất `numpy`. Bản Embedding sẽ tự tải model (~470 MB) ở lần chạy đầu.

## Chạy

Bản console:

```bash
python rag.py
```

Giao diện web:

```bash
streamlit run app.py   # mở ở http://localhost:8501
```

Dùng LLM: đặt key rồi bật tuỳ chọn trong app (hoặc gọi `RAG.hoi_llm()`):

```bash
export GEMINI_API_KEY="key_cua_ban"
```

Đánh giá:

```bash
python danh_gia.py
```

## Kết quả đánh giá

Bộ eval 19 câu trên tài liệu mẫu, sau khi tune ngưỡng (TF-IDF **0.30**, Embedding **0.51**):

| Chỉ số | TF-IDF | Embedding |
|---|---|---|
| Top-1 | 14/16 | 16/16 |
| Recall@3 | 15/16 | 16/16 |
| MRR | 0.91 | 1.00 |
| Từ chối đúng | 3/3 | 3/3 |
| Toàn trình | 17/19 | 19/19 |

Hai câu TF-IDF còn sai đều là câu diễn đạt lại bằng lời khác hẳn văn bản — TF-IDF khớp theo từ nên trượt, Embedding hiểu nghĩa nên đúng. Đây cũng là lý do ngưỡng của hai loại vector không dùng chung: phân bố điểm cosine của chúng khác hẳn nhau.

## Quyết định kỹ thuật đáng chú ý

- **Từ chối trước khi gọi LLM** — câu hỏi ngoài tài liệu không bao giờ tới được model, chặn bịa ở đầu vào thay vì kiểm tra đầu ra.
- **Prompt ràng buộc** — LLM chỉ được dùng các đoạn được cấp, cấm kiến thức bên ngoài, bắt ghi nguồn cuối câu trả lời.
- **Ngưỡng tune bằng dữ liệu** — chốt ngưỡng từ khoảng an toàn giữa "câu bẫy điểm cao nhất" và "câu thật điểm yếu nhất" trên bộ eval, không đoán mò.
- **Chunking có overlap** — đoạn dài cắt theo ký tự nhưng lùi lại 80 ký tự, tránh mất ý nằm đúng ranh giới cắt.

## Giới hạn

- Tìm kiếm là brute-force trên toàn kho (O(N) theo số đoạn) — phù hợp tài liệu nhỏ/vừa; kho lớn cần vector database (FAISS/Chroma) và tìm kiếm gần đúng ANN.
- Chưa có reranking sau truy xuất.
- PDF scan chưa đọc được (chưa có OCR).
- Chế độ LLM cần API key và kết nối mạng; độ đúng/sai vẫn do khâu truy xuất + ngưỡng quyết định, LLM chỉ diễn đạt lại.

## Roadmap

- [ ] Hybrid search: kết hợp BM25/TF-IDF với Embedding
- [ ] Reranking top-k bằng cross-encoder
- [ ] Lưu kho vector xuống đĩa (FAISS) để nạp tài liệu lớn, khởi động không phải lập chỉ mục lại
- [ ] OCR cho PDF scan
- [ ] Nạp cả thư mục tài liệu thay vì từng file
