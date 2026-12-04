# -*- coding: utf-8 -*-
"""
RAG hỏi đáp tài liệu — lõi pipeline (NumPy, không phụ thuộc framework RAG).

  Bước 1 (làm một lần) — LẬP CHỈ MỤC: tài liệu -> cắt đoạn -> mỗi đoạn thành vector -> lưu kho.
  Bước 2 (mỗi câu hỏi) — TRUY XUẤT:  câu hỏi -> vector -> tính cosine -> lấy top-k đoạn gần nhất.
  Bước 3 (mỗi câu hỏi) — TRẢ LỜI:    đoạn tốt nhất KÈM NGUỒN, hoặc LLM diễn đạt lại từ top-k;
                                      điểm thấp hơn ngưỡng -> TỪ CHỐI, không gọi LLM.

Hai cách vector hoá (TF-IDF viết tay / embedding) dùng chung một interface
(nhung / tim_top_k) nên hoán đổi được mà không sửa bước 2 và 3.
"""

import json
import os
import re
import numpy as np
from collections import Counter

# ============================================================
# BƯỚC 1a — NẠP TÀI LIỆU + CẮT ĐOẠN (chunking)
# ============================================================
# Cắt theo đoạn văn (ngăn nhau bởi dòng trống). Đoạn văn quá dài thì cắt tiếp
# theo ký tự với chồng lấn (overlap) để ý nằm ở ranh giới hai đoạn không bị đứt.
# Mỗi đoạn giữ kèm metadata (tên file + số thứ tự) để dẫn nguồn.

def cat_doan(text, kich_thuoc_toi_da=600, chong_lan=80):
    """Trả về danh sách các đoạn (chuỗi) từ toàn văn."""
    cac_doan = []
    for doan_van in text.split("\n\n"):
        doan_van = doan_van.strip()
        if not doan_van:
            continue
        if len(doan_van) <= kich_thuoc_toi_da:
            cac_doan.append(doan_van)
        else:
            bat_dau = 0
            while bat_dau < len(doan_van):
                cac_doan.append(doan_van[bat_dau:bat_dau + kich_thuoc_toi_da])
                bat_dau += kich_thuoc_toi_da - chong_lan
    return cac_doan


def doc_van_ban(duong_dan):
    """Đọc file tài liệu thành văn bản thô, hỗ trợ .txt / .pdf / .docx.

    PDF chỉ lấy được lớp chữ có sẵn trong file — PDF dạng scan (ảnh chụp) thì
    phải qua OCR, hiện chưa hỗ trợ. Word đọc theo từng đoạn văn.
    """
    duoi = duong_dan.rsplit(".", 1)[-1].lower()
    if duoi == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(duong_dan)
        return "\n\n".join((trang.extract_text() or "") for trang in reader.pages)
    if duoi == "docx":
        from docx import Document
        return "\n\n".join(p.text for p in Document(duong_dan).paragraphs)
    with open(duong_dan, encoding="utf-8") as f:
        return f.read()


def nap_tai_lieu(duong_dan):
    """Đọc tài liệu, cắt đoạn, gắn metadata cho từng đoạn."""
    text = doc_van_ban(duong_dan)
    return [
        {"van_ban": doan, "nguon": duong_dan, "so_doan": i + 1}
        for i, doan in enumerate(cat_doan(text))
    ]


# ============================================================
# BƯỚC 1b — BIẾN MỖI ĐOẠN THÀNH VECTOR (TF-IDF viết tay)
# ============================================================
# Ý tưởng: từ càng đặc trưng cho một đoạn (xuất hiện nhiều trong đoạn đó,
# ít trong đoạn khác) thì trọng số càng cao. Đây là "embedding đếm từ có trọng số" —
# thô hơn embedding học sâu nhưng đủ để thấy toàn bộ cơ chế RAG.

def tach_tu(text):
    return re.findall(r"\w+", text.lower())


class KhoVectorTFIDF:
    """Kho vector tối giản: xây từ điển + IDF một lần, nhúng mọi đoạn, tìm top-k bằng cosine."""

    def __init__(self, cac_doan_van_ban):
        self.cac_tu = [tach_tu(d) for d in cac_doan_van_ban]
        self.tu_dien = sorted({tu for cau in self.cac_tu for tu in cau})
        n = len(cac_doan_van_ban)
        # IDF: từ xuất hiện ở càng ít đoạn thì càng "đặc trưng" -> trọng số càng cao.
        self.idf = {
            tu: np.log(n / sum(1 for cau in self.cac_tu if tu in cau)) + 1.0
            for tu in self.tu_dien
        }
        # Ma trận vector của toàn kho: mỗi hàng là một đoạn.
        self.V = np.array([self._vec(c) for c in self.cac_tu])

    def _vec(self, cac_tu_cua_doan):
        dem = Counter(cac_tu_cua_doan)
        v = np.zeros(len(self.tu_dien))
        for i, tu in enumerate(self.tu_dien):
            if tu in dem:
                v[i] = dem[tu] * self.idf[tu]
        return v

    def nhung(self, text):
        """Nhúng một văn bản BẤT KỲ (đoạn tài liệu hay câu hỏi) — cùng một hàm, cùng một 'hệ toạ độ'."""
        return self._vec(tach_tu(text))

    @staticmethod
    def cosine(a, b):
        mau = np.linalg.norm(a) * np.linalg.norm(b)
        return float(a @ b / mau) if mau > 0 else 0.0

    def tim_top_k(self, cau_hoi, k=3):
        """Bước 2: tính cosine với mọi đoạn, sắp xếp giảm dần, lấy top-k."""
        q = self.nhung(cau_hoi)
        diem = np.array([self.cosine(q, self.V[i]) for i in range(len(self.V))])
        thu_tu = np.argsort(-diem)
        return [(int(i), float(diem[i])) for i in thu_tu[:k]]


# ============================================================
# BƯỚC 1b — VECTOR HOÁ BẰNG EMBEDDING
# ============================================================
# Cùng interface với KhoVectorTFIDF (nhung / tim_top_k) nên bước 2 và 3 không
# phải sửa gì. Khác biệt: vector do mô hình học sâu sinh ra — hai câu khác chữ
# nhưng cùng nghĩa vẫn nằm gần nhau, TF-IDF đếm từ thì không làm được việc này.

# Model này hỗ trợ tiếng Việt, nhẹ đủ chạy bằng CPU, vector 384 chiều.
TEN_MODEL_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class KhoVectorEmbedding:
    def __init__(self, cac_doan_van_ban, ten_model=TEN_MODEL_EMBEDDING):
        # Import ở đây để ai chỉ chạy bản TF-IDF thì không cần cài sentence-transformers.
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(ten_model)
        self.V = self.model.encode(cac_doan_van_ban, normalize_embeddings=True)

    def nhung(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0]

    def tim_top_k(self, cau_hoi, k=3):
        # Vector đã chuẩn hoá về độ dài 1 nên cosine rút gọn thành tích vô hướng.
        diem = self.V @ self.nhung(cau_hoi)
        thu_tu = np.argsort(-diem)
        return [(int(i), float(diem[i])) for i in thu_tu[:k]]


class KhoVectorFAISS:
    """Giống KhoVectorEmbedding nhưng vector nằm trong index FAISS, lưu được xuống đĩa.

    IndexFlatIP tính tích vô hướng; vector đã chuẩn hoá độ dài 1 nên tích vô
    hướng bằng đúng cosine — điểm số dùng chung ngưỡng với bản embedding thường.
    """

    def __init__(self, cac_doan_van_ban, ten_model=TEN_MODEL_EMBEDDING):
        from sentence_transformers import SentenceTransformer
        import faiss
        self.model = SentenceTransformer(ten_model)
        self.V = self.model.encode(cac_doan_van_ban, normalize_embeddings=True).astype("float32")
        self.index = faiss.IndexFlatIP(self.V.shape[1])
        self.index.add(self.V)

    def nhung(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0].astype("float32")

    def tim_top_k(self, cau_hoi, k=3):
        diem, idx = self.index.search(self.nhung(cau_hoi).reshape(1, -1), k)
        return [(int(i), float(d)) for d, i in zip(diem[0], idx[0]) if i != -1]

    def luu_index(self, duong_dan):
        import faiss
        faiss.write_index(self.index, duong_dan)

    @classmethod
    def tai_index(cls, duong_dan, ten_model=TEN_MODEL_EMBEDDING):
        from sentence_transformers import SentenceTransformer
        import faiss
        kho = cls.__new__(cls)
        kho.model = SentenceTransformer(ten_model)
        kho.index = faiss.read_index(duong_dan)
        kho.V = kho.index.reconstruct_n(0, kho.index.ntotal)
        return kho


# ============================================================
# BƯỚC 3 — TRẢ LỜI KÈM NGUỒN / TỪ CHỐI
# ============================================================

class RAG:
    def __init__(self, duong_dan_tai_lieu, nguong_tu_choi=0.30, dung_embedding=False, dung_faiss=False):
        self.doan = nap_tai_lieu(duong_dan_tai_lieu)
        van_ban = [d["van_ban"] for d in self.doan]
        if dung_faiss:
            self.kho = KhoVectorFAISS(van_ban)
        elif dung_embedding:
            self.kho = KhoVectorEmbedding(van_ban)
        else:
            self.kho = KhoVectorTFIDF(van_ban)
        self.nguong = nguong_tu_choi

    def luu_index(self, thu_muc):
        """Lưu index FAISS + metadata các đoạn xuống đĩa để lần sau nạp lại."""
        if not isinstance(self.kho, KhoVectorFAISS):
            raise RuntimeError("Chỉ kho FAISS mới lưu index được — tạo RAG với dung_faiss=True.")
        os.makedirs(thu_muc, exist_ok=True)
        self.kho.luu_index(os.path.join(thu_muc, "index.faiss"))
        with open(os.path.join(thu_muc, "doan.json"), "w", encoding="utf-8") as f:
            json.dump(self.doan, f, ensure_ascii=False)

    @classmethod
    def tai_index(cls, thu_muc, nguong_tu_choi=0.51):
        """Nạp lại RAG từ thư mục index đã lưu bằng luu_index — không lập chỉ mục lại."""
        rag = cls.__new__(cls)
        with open(os.path.join(thu_muc, "doan.json"), encoding="utf-8") as f:
            rag.doan = json.load(f)
        rag.kho = KhoVectorFAISS.tai_index(os.path.join(thu_muc, "index.faiss"))
        rag.nguong = nguong_tu_choi
        return rag

    def hoi(self, cau_hoi, k=3):
        ket_qua = self.kho.tim_top_k(cau_hoi, k=k)
        print(f"\nCâu hỏi: {cau_hoi}")
        for i, diem in ket_qua:
            print(f"  điểm {diem:.3f} <- Đoạn {self.doan[i]['so_doan']}: {self.doan[i]['van_ban'][:70]}...")
        i_tot_nhat, diem_tot_nhat = ket_qua[0]
        if diem_tot_nhat < self.nguong:
            print("  => Tài liệu không có thông tin này (từ chối trả lời, không suy đoán).")
        else:
            d = self.doan[i_tot_nhat]
            print(f"  => Trả lời (nguồn: {d['nguon']}, Đoạn {d['so_doan']}):")
            print(f"     {d['van_ban']}")
        return ket_qua

    def hoi_llm(self, cau_hoi, k=3, ham_llm=None):
        """Câu trả lời do LLM diễn đạt lại từ top-k đoạn.

        Trả về None nếu bị từ chối — và khi đó LLM KHÔNG hề được gọi (xem
        tao_prompt/goi_gemini ở dưới). ham_llm cho phép thay hàm gọi model,
        mặc định là goi_gemini.
        """
        ket_qua = self.kho.tim_top_k(cau_hoi, k=k)
        _, diem_tot_nhat = ket_qua[0]
        if diem_tot_nhat < self.nguong:
            return None
        cac_doan_top = [(self.doan[i]["so_doan"], self.doan[i]["van_ban"]) for i, _ in ket_qua]
        prompt = tao_prompt(cau_hoi, cac_doan_top)
        return (ham_llm or goi_gemini)(prompt)


# ============================================================
# BƯỚC 3 — LLM SINH CÂU TRẢ LỜI TỪ CÁC ĐOẠN TRUY XUẤT
# ============================================================
# Câu trả lời được diễn đạt lại bằng lời văn tự nhiên thay vì trích nguyên
# đoạn thắng. Hai hàng rào chống model "bịa":
#   1. Dưới ngưỡng thì từ chối TRƯỚC khi gọi LLM (trong hoi_llm) — câu ngoài
#      tài liệu không bao giờ tới được model.
#   2. Prompt chỉ cho dùng các đoạn được cấp, cấm kiến thức bên ngoài và bắt
#      ghi nguồn [Đoạn N] ở cuối câu trả lời.

# Nếu gọi model này bị lỗi 404 thì gần như chắc chắn key chưa từng dùng model
# 2.5 (Google giới hạn key mới) — mở ListModels bằng chính key đó, lấy đúng
# tên model nó trả về rồi sửa một dòng này.
TEN_MODEL_LLM = "gemini-2.5-flash"


def tao_prompt(cau_hoi, cac_doan_top):
    """Ghép prompt từ câu hỏi + các đoạn truy xuất được (mỗi đoạn kèm số để dẫn nguồn)."""
    nguon = "\n\n".join(f"[Đoạn {so}]\n{van_ban}" for so, van_ban in cac_doan_top)
    return (
        "Bạn là trợ lý hỏi đáp. Chỉ được dùng các đoạn tài liệu dưới đây để trả lời, "
        "không dùng kiến thức bên ngoài, không suy đoán thêm. Trả lời ngắn gọn bằng "
        "tiếng Việt và ghi nguồn ở cuối dạng [Đoạn N]. Nếu các đoạn không chứa thông "
        f"tin để trả lời thì nói đúng một câu: \"Tài liệu không có thông tin này.\"\n\n"
        f"TÀI LIỆU:\n{nguon}\n\nCÂU HỎI: {cau_hoi}\n\nTRẢ LỜI:"
    )


def goi_gemini(prompt, ten_model=TEN_MODEL_LLM):
    """Gọi Gemini bằng key trong biến môi trường GEMINI_API_KEY (hoặc GOOGLE_API_KEY)."""
    import os
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "Chưa có API key: đặt biến môi trường GEMINI_API_KEY rồi chạy lại "
            "(tạo key miễn phí ở Google AI Studio)."
        )
    try:
        from google import genai
    except ImportError:
        raise RuntimeError("Chưa cài gói google-genai: pip install google-genai")
    client = genai.Client(api_key=key)
    return client.models.generate_content(model=ten_model, contents=prompt).text


# ============================================================
# CHẠY THỬ
# ============================================================

if __name__ == "__main__":
    rag = RAG("tai_lieu_mau.txt")
    print(f"Số đoạn trong kho: {len(rag.doan)} | Số từ trong từ điển: {len(rag.kho.tu_dien)}")

    rag.hoi("Sinh viên được đăng ký tối đa bao nhiêu tín chỉ mỗi học kỳ?")
    rag.hoi("Chưa đóng học phí thì bị sao?")                       # hỏi bằng lời khác hẳn văn bản
    rag.hoi("Trả sách thư viện quá hạn bị phạt thế nào?")
    rag.hoi("Muốn phúc khảo bài thi thì nộp đơn trong bao lâu?")
    rag.hoi("Thủ tục xin cấp bằng tốt nghiệp gồm những gì?")       # câu bẫy: tài liệu không có -> phải từ chối
