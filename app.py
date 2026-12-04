# -*- coding: utf-8 -*-
"""
Giao diện web (Streamlit) cho pipeline RAG trong rag.py.

Chạy:  streamlit run app.py

App không viết lại thuật toán: import thẳng `cat_doan` và các kho vector từ
rag.py, chỉ thay phần print() của bản console bằng giao diện web:
  - Chọn nguồn tài liệu: file mẫu / tải file lên (.txt/.pdf/.docx) / dán văn bản.
  - Chỉnh ngưỡng từ chối + top-k ngay trên giao diện để thử nghiệm.
  - Trả lời kèm nguồn (số đoạn + điểm cosine), điểm dưới ngưỡng -> từ chối.
"""

import os
import tempfile
from pathlib import Path

import streamlit as st

from rag import (
    cat_doan,
    doc_van_ban,
    tao_prompt,
    goi_gemini,
    KhoVectorTFIDF,
    KhoVectorEmbedding,
    KhoVectorFAISS,
)

THU_MUC = Path(__file__).parent
FILE_MAU = THU_MUC / "tai_lieu_mau.txt"

CAU_HOI_MAU = [
    "Sinh viên được đăng ký tối đa bao nhiêu tín chỉ mỗi học kỳ?",
    "Chưa đóng học phí thì bị sao?",
    "Trả sách thư viện quá hạn bị phạt thế nào?",
    "Muốn phúc khảo bài thi thì nộp đơn trong bao lâu?",
    "Thủ tục xin cấp bằng tốt nghiệp gồm những gì? (câu bẫy — tài liệu không có)",
]

# ============================================================
# LẬP CHỈ MỤC (Bước 1) — cache theo nội dung văn bản + thông số cắt đoạn,
# để mỗi lần gõ câu hỏi app không phải xây lại kho vector.
# ============================================================

THU_MUC_INDEX = THU_MUC / "chi_muc_faiss"


def _kho_faiss(van_ban: str, cac_doan, kich_thuoc_doan: int, chong_lan: int):
    """Có index đã lưu khớp nội dung thì nạp lại, chưa có thì xây mới rồi lưu xuống đĩa."""
    import hashlib
    import json

    khoa = hashlib.sha256(f"{van_ban}|{kich_thuoc_doan}|{chong_lan}".encode()).hexdigest()
    file_index = THU_MUC_INDEX / "index.faiss"
    file_meta = THU_MUC_INDEX / "meta.json"
    if file_index.exists() and file_meta.exists():
        meta = json.loads(file_meta.read_text(encoding="utf-8"))
        if meta.get("khoa") == khoa and meta.get("so_doan") == len(cac_doan):
            return KhoVectorFAISS.tai_index(str(file_index))
    kho = KhoVectorFAISS(cac_doan)
    THU_MUC_INDEX.mkdir(exist_ok=True)
    kho.luu_index(str(file_index))
    file_meta.write_text(json.dumps({"khoa": khoa, "so_doan": len(cac_doan)}), encoding="utf-8")
    return kho


@st.cache_resource(show_spinner="Đang cắt đoạn và xây kho vector...")
def lap_chi_muc(van_ban: str, kich_thuoc_doan: int, chong_lan: int, cach: str):
    cac_doan = cat_doan(van_ban, kich_thuoc_toi_da=kich_thuoc_doan, chong_lan=chong_lan)
    if cach == "embedding":
        kho = KhoVectorEmbedding(cac_doan)
    elif cach == "faiss":
        kho = _kho_faiss(van_ban, cac_doan, kich_thuoc_doan, chong_lan)
    else:
        kho = KhoVectorTFIDF(cac_doan)
    return cac_doan, kho


def tra_loi(cau_hoi: str, cac_doan, kho, top_k: int, nguong: float):
    """Bước 2 + 3: truy xuất top-k, đoạn thắng dưới ngưỡng thì từ chối."""
    ket_qua = kho.tim_top_k(cau_hoi, k=top_k)
    i_tot_nhat, diem_tot_nhat = ket_qua[0]
    return ket_qua, (None if diem_tot_nhat < nguong else i_tot_nhat), diem_tot_nhat


# ============================================================
# GIAO DIỆN
# ============================================================

st.set_page_config(page_title="Hỏi đáp tài liệu bằng RAG", page_icon="📚", layout="wide")
st.title("📚 Trợ lý hỏi đáp tài liệu")
st.caption(
    "Pipeline: cắt đoạn → vector hoá (TF-IDF/Embedding) → cosine top-k → trả lời kèm nguồn / từ chối khi dưới ngưỡng. "
    "Thuật toán nằm trong `rag.py`, app này chỉ là lớp giao diện."
)

# ---------- Thanh bên: nguồn tài liệu + thông số ----------
with st.sidebar:
    st.header("Tài liệu")
    nguon = st.radio(
        "Nguồn văn bản",
        ["File mẫu (tai_lieu_mau.txt)", "Tải file lên", "Dán văn bản"],
    )
    van_ban = ""
    ten_nguon = ""
    if nguon.startswith("File mẫu"):
        van_ban = FILE_MAU.read_text(encoding="utf-8")
        ten_nguon = FILE_MAU.name
    elif nguon.startswith("Tải file"):
        tep = st.file_uploader("Chọn file tài liệu (.txt / .pdf / .docx)", type=["txt", "pdf", "docx"])
        if tep is not None:
            # doc_van_ban đọc theo đường dẫn nên ghi tạm file tải lên ra đĩa rồi đọc.
            with tempfile.NamedTemporaryFile(
                delete=False, suffix="." + tep.name.rsplit(".", 1)[-1].lower()
            ) as f:
                f.write(tep.getvalue())
                duong_dan_tam = f.name
            van_ban = doc_van_ban(duong_dan_tam)
            ten_nguon = tep.name
    else:
        van_ban = st.text_area("Dán nội dung tài liệu vào đây", height=220)
        ten_nguon = "văn bản dán tay"

    st.header("Thông số")
    cach = st.radio(
        "Cách vector hoá",
        ["tfidf", "embedding", "faiss"],
        format_func=lambda c: {"tfidf": "TF-IDF", "embedding": "Embedding", "faiss": "FAISS (embedding, lưu đĩa)"}[c],
        help="Hai cách dùng chung khung truy xuất, chỉ khác cách biến văn bản thành vector. "
             "Đổi cách thì ngưỡng mặc định cũng đổi theo — phân bố điểm của hai loại vector khác hẳn nhau.",
    )
    # Mỗi loại vector một ngưỡng mặc định riêng, tự đặt lại khi người dùng đổi cách.
    if st.session_state.get("cach_truoc") != cach:
        st.session_state["cach_truoc"] = cach
        st.session_state["nguong"] = 0.30 if cach == "tfidf" else 0.51
    nguong = st.slider(
        "Ngưỡng từ chối (cosine)",
        min_value=0.05, max_value=0.90, step=0.01,
        key="nguong",
        help="Đoạn thắng có điểm dưới ngưỡng này thì hệ thống từ chối trả lời thay vì suy đoán. "
             "Số chốt từ bộ đánh giá 19 câu trong danh_gia.py: TF-IDF 0.30 (bẫy cao nhất 0.243, "
             "câu thật yếu nhất 0.367); Embedding 0.51 (bẫy cao nhất 0.473, câu thật yếu nhất 0.547).",
    )
    top_k = st.slider("Số đoạn truy xuất (top-k)", min_value=1, max_value=5, value=3)
    dung_llm = st.checkbox(
        "Dùng LLM diễn đạt lại câu trả lời (Gemini)",
        value=False,
        help="Bật: câu trả lời được model viết lại từ các đoạn truy xuất được, kèm nguồn [Đoạn N]. "
             "Câu dưới ngưỡng vẫn bị từ chối trước, không gọi model. Tắt: trích nguyên đoạn thắng.",
    )
    key_nhap = ""
    if dung_llm:
        key_nhap = st.text_input(
            "GEMINI_API_KEY (để trống nếu đã đặt biến môi trường)",
            type="password",
            help="Key chỉ giữ trong phiên chạy app này, không lưu đi đâu.",
        )
    with st.expander("Thông số cắt đoạn (nâng cao)"):
        kich_thuoc_doan = st.slider("Kích thước đoạn tối đa (ký tự)", 200, 1500, 600, step=50)
        chong_lan = st.slider("Chồng lấn giữa hai đoạn (ký tự)", 0, 300, 80, step=10)

if not van_ban.strip():
    st.info("Chưa có tài liệu. Hãy tải file tài liệu lên hoặc dán văn bản ở thanh bên trái.")
    st.stop()

try:
    cac_doan, kho = lap_chi_muc(van_ban, kich_thuoc_doan, chong_lan, cach)
except ImportError:
    st.error(
        "Cách Embedding/FAISS cần thêm gói (kèm model tải về ở lần chạy đầu). "
        "Cài bằng: `pip install -r requirements.txt` — hoặc chọn lại TF-IDF để dùng ngay."
    )
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Nguồn tài liệu", ten_nguon)
col2.metric("Số đoạn trong kho", len(cac_doan))
if cach == "tfidf":
    col3.metric("Số từ trong từ điển TF-IDF", len(kho.tu_dien))
else:
    col3.metric("Số chiều của vector embedding", kho.V.shape[1])

with st.expander(f"Xem {len(cac_doan)} đoạn đã cắt (kèm số đoạn để đối chiếu nguồn)"):
    for i, doan in enumerate(cac_doan, start=1):
        st.markdown(f"**Đoạn {i}:** {doan}")

# ---------- Khu vực hỏi đáp ----------
st.header("Hỏi đáp")

if "lich_su" not in st.session_state:
    st.session_state.lich_su = []

cau_chon_san = st.selectbox("Câu hỏi mẫu (bấm để điền sẵn)", ["— tự gõ —"] + CAU_HOI_MAU)
with st.form("form_hoi", clear_on_submit=False):
    cau_hoi = st.text_input(
        "Câu hỏi của bạn",
        value="" if cau_chon_san.startswith("—") else cau_chon_san,
    )
    da_gui = st.form_submit_button("Hỏi", type="primary")

if da_gui and cau_hoi.strip():
    ket_qua, i_thang, diem_thang = tra_loi(cau_hoi.strip(), cac_doan, kho, top_k, nguong)
    tra_loi_llm, loi_llm = None, None
    if dung_llm and i_thang is not None:
        if key_nhap:
            os.environ["GEMINI_API_KEY"] = key_nhap
        cac_doan_top = [(i + 1, cac_doan[i]) for i, _ in ket_qua]
        try:
            tra_loi_llm = goi_gemini(tao_prompt(cau_hoi.strip(), cac_doan_top))
        except RuntimeError as e:
            loi_llm = str(e)
    st.session_state.lich_su.insert(0, {
        "cau_hoi": cau_hoi.strip(),
        "ket_qua": ket_qua,
        "i_thang": i_thang,
        "diem_thang": diem_thang,
        "nguong": nguong,
        "tra_loi_llm": tra_loi_llm,
        "loi_llm": loi_llm,
    })

for muc in st.session_state.lich_su:
    with st.container(border=True):
        st.markdown(f"**❓ {muc['cau_hoi']}**")
        if muc["i_thang"] is None:
            st.warning(
                f"🚫 Tài liệu không có thông tin này — từ chối trả lời, không suy đoán. "
                f"(Điểm cao nhất {muc['diem_thang']:.3f} < ngưỡng {muc['nguong']:.2f}.)"
            )
        else:
            i = muc["i_thang"]
            if muc.get("tra_loi_llm"):
                st.markdown(
                    f"**Trả lời** — LLM diễn đạt từ {ten_nguon}, đoạn thắng **Đoạn {i + 1}** "
                    f"(điểm cosine {muc['diem_thang']:.3f}):"
                )
                st.write(muc["tra_loi_llm"])
                with st.expander("Đoạn gốc trong tài liệu (để đối chiếu)"):
                    st.write(cac_doan[i])
            else:
                st.success(f"**Trả lời** — nguồn: {ten_nguon}, **Đoạn {i + 1}** (điểm cosine {muc['diem_thang']:.3f}):")
                st.write(cac_doan[i])
            if muc.get("loi_llm"):
                st.caption(f"Không gọi được LLM: {muc['loi_llm']} — đang hiển thị đoạn trích gốc.")
        with st.expander("Chi tiết truy xuất — các đoạn gần nhất"):
            for i, diem in muc["ket_qua"]:
                st.markdown(f"- **Đoạn {i + 1}** — điểm {diem:.3f}")
                st.progress(min(max(diem, 0.0), 1.0))
                st.caption(cac_doan[i][:200] + ("…" if len(cac_doan[i]) > 200 else ""))
