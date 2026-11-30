# -*- coding: utf-8 -*-
"""
MINI-RAG BUỔI 1 — pipeline RAG tối thiểu chạy được (NumPy thuần, không cần cài thêm gì).

Pipeline đúng 3 bước của buổi 1:
  Bước 1 (làm một lần) — LẬP CHỈ MỤC: tài liệu -> cắt đoạn -> mỗi đoạn thành vector -> lưu kho.
  Bước 2 (mỗi câu hỏi) — TRUY XUẤT:  câu hỏi -> vector -> tính cosine -> lấy top-k đoạn gần nhất.
  Bước 3 (mỗi câu hỏi) — TRẢ LỜI:    trả về đoạn tốt nhất KÈM NGUỒN; điểm thấp hơn ngưỡng -> TỪ CHỐI.

Hai chỗ đang là "bản giữ chỗ" và sẽ thay ở các tuần sau của đề cương:
  - Vector hoá đang dùng TF-IDF viết tay  -> thay bằng mô hình embedding thật (buổi 2, tuần 2).
  - "Trả lời" đang trích nguyên đoạn thắng -> thay bằng LLM sinh câu trả lời có dẫn nguồn (tuần 3).
Khung code giữ nguyên khi thay hai chỗ đó — đây chính là bộ xương của dự án.
"""

import re
import numpy as np
from collections import Counter

# ============================================================
# BƯỚC 1a — NẠP TÀI LIỆU + CẮT ĐOẠN (chunking)
# ============================================================
# Cắt theo đoạn văn (ngăn nhau bởi dòng trống). Đoạn văn quá dài thì cắt tiếp
# theo ký tự với chồng lấn (overlap) — nguyên tắc của buổi 4: ý nằm ở ranh giới
# hai đoạn không bị đứt. Mỗi đoạn GIỮ KÈM METADATA (tên file + số thứ tự) để dẫn nguồn.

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
    phải qua OCR, ngoài phạm vi buổi này. Word đọc theo từng đoạn văn.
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
# Ý tưởng (buổi 5): từ càng đặc trưng cho một đoạn (xuất hiện nhiều trong đoạn đó,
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
        """Nhúng một văn bản BẤT KỲ (đoạn tài liệu hay câu hỏi) — cùng một hàm, cùng một 'hệ toạ độ' (buổi 2)."""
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
# BƯỚC 1b (BUỔI 2) — VECTOR HOÁ BẰNG EMBEDDING THẬT
# ============================================================
# Cùng interface với KhoVectorTFIDF (nhung / tim_top_k) nên bước 2 và 3 không
# phải sửa gì — đây là lý do buổi 1 giữ khung thật sạch. Khác biệt nằm ở chỗ
# vector do mô hình học sâu sinh ra: hai câu khác chữ nhưng cùng nghĩa vẫn nằm
# gần nhau, TF-IDF đếm từ thì không làm được việc này.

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


# ============================================================
# BƯỚC 3 — TRẢ LỜI KÈM NGUỒN / TỪ CHỐI
# ============================================================

class MiniRAG:
    def __init__(self, duong_dan_tai_lieu, nguong_tu_choi=0.20, dung_embedding=False):
        self.doan = nap_tai_lieu(duong_dan_tai_lieu)
        van_ban = [d["van_ban"] for d in self.doan]
        self.kho = KhoVectorEmbedding(van_ban) if dung_embedding else KhoVectorTFIDF(van_ban)
        self.nguong = nguong_tu_choi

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


# ============================================================
# CHẠY THỬ
# ============================================================

if __name__ == "__main__":
    rag = MiniRAG("tai_lieu_mau.txt")
    print(f"Số đoạn trong kho: {len(rag.doan)} | Số từ trong từ điển: {len(rag.kho.tu_dien)}")

    rag.hoi("Sinh viên được đăng ký tối đa bao nhiêu tín chỉ mỗi học kỳ?")
    rag.hoi("Chưa đóng học phí thì bị sao?")                       # hỏi bằng lời khác hẳn văn bản
    rag.hoi("Trả sách thư viện quá hạn bị phạt thế nào?")
    rag.hoi("Muốn phúc khảo bài thi thì nộp đơn trong bao lâu?")
    rag.hoi("Thủ tục xin cấp bằng tốt nghiệp gồm những gì?")       # câu bẫy: tài liệu không có -> phải từ chối
