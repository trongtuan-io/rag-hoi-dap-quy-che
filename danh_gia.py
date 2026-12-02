# -*- coding: utf-8 -*-
"""
ĐÁNH GIÁ (buổi 2 lập, buổi 5 mở rộng) — đo chất lượng truy xuất + độ trung thực.

Bộ kiểm tra 19 câu phủ đủ 8 đoạn của tài liệu mẫu: mỗi đoạn 2 câu (1 câu hỏi
thẳng, 1 câu diễn đạt lại bằng lời khác) và 3 câu bẫy (None = tài liệu không
có, hệ thống phải từ chối). Mỗi câu thật kèm "từ khoá chính" — số liệu cốt lõi
mà một câu trả lời trung thực bắt buộc phải nhắc tới.

Các số đo cho phần truy xuất:
  - Top-1: đoạn thắng có đúng đoạn cần tìm không.
  - Recall@3: đoạn đúng có nằm trong 3 đoạn đầu không (LLM ở tuần 3 được xem
    cả 3 đoạn này nên lọt top-3 là còn cứu được).
  - MRR: trung bình của 1/hạng của đoạn đúng — càng gần 1 càng tốt.
  - Từ chối đúng: tỉ lệ câu bẫy bị chặn lại ở ngưỡng.
  - Toàn trình: câu thật phải trúng đoạn + đủ điểm, câu bẫy phải bị từ chối.

Phần LLM kiểm tra thêm: câu trả lời có dẫn nguồn đúng đoạn không và có chứa
từ khoá chính không. Chưa có GEMINI_API_KEY thì dùng LLM giả (trích đoạn
thắng + gắn nguồn) để chạy khung kiểm tra; có key thì tự chuyển sang Gemini
thật.

Chạy:  python3 danh_gia.py
"""

import os
import re

from mini_rag import nap_tai_lieu, tao_prompt, goi_gemini, KhoVectorTFIDF, KhoVectorEmbedding

BO_KIEM_TRA = [
    # (câu hỏi, đoạn đúng, từ khoá chính) — đoạn đúng None là câu bẫy
    ("Sinh viên được đăng ký tối đa bao nhiêu tín chỉ mỗi học kỳ?", 1, "24"),
    ("Muốn học vượt quá số tín chỉ tối đa thì cần điều kiện gì?", 1, "3.0"),
    ("Điểm trung bình học kỳ bao nhiêu thì bị cảnh báo học vụ?", 2, "1.0"),
    ("Bị cảnh báo học vụ mấy kỳ liên tiếp thì bị xem xét buộc thôi học?", 2, "hai học kỳ liên tiếp"),
    ("Chưa đóng học phí thì bị sao?", 3, "khóa chức năng"),
    ("Em nộp tiền học trễ hạn thì có sao không?", 3, "30 ngày"),
    ("Vắng thi cuối kỳ không có phép thì nhận điểm thế nào?", 4, "điểm 0"),
    ("Muốn hoãn thi thì phải nộp đơn trước ngày thi mấy ngày?", 4, "3 ngày"),
    ("Trả sách thư viện quá hạn bị phạt thế nào?", 5, "2.000 đồng"),
    ("Thư viện cho mượn tối đa mấy cuốn sách, trong bao lâu?", 5, "5 cuốn"),
    ("Điều kiện để được xét học bổng khuyến khích học tập là gì?", 6, "3.2"),
    ("Học bổng cao nhất bằng bao nhiêu phần trăm học phí?", 6, "100%"),
    ("Đăng ký ký túc xá vào thời gian nào của năm học?", 7, "hai tuần đầu"),
    ("Ở xa trường trên bao nhiêu km thì được ưu tiên ký túc xá?", 7, "30 km"),
    ("Muốn phúc khảo bài thi thì nộp đơn trong bao lâu?", 8, "7 ngày"),
    ("Muốn xin xem lại điểm thi thì phải làm đơn trong mấy ngày?", 8, "7 ngày"),
    ("Thủ tục xin cấp bằng tốt nghiệp gồm những gì?", None, None),
    ("Sinh viên muốn chuyển ngành học thì phải làm thế nào?", None, None),
    ("Sinh viên được nghỉ hè bao nhiêu ngày?", None, None),
]

# Ngưỡng chốt riêng cho từng loại vector. Bản đầu (TF-IDF 0.20, Embedding
# 0.49) đo trên bộ 7 câu đã KHÔNG đứng vững khi mở rộng lên 19 câu: hai câu
# bẫy mới của TF-IDF đạt 0.223 và 0.243 (lọt qua 0.20), câu bẫy "nghỉ hè" của
# Embedding đạt 0.473 (sát 0.49). Chốt lại theo khoảng an toàn của bộ 19 câu:
# TF-IDF bẫy cao nhất 0.243, câu thật yếu nhất 0.367 -> 0.30; Embedding bẫy
# cao nhất 0.473, câu thật yếu nhất 0.547 -> 0.51.
NGUONG = {"TF-IDF": 0.30, "Embedding": 0.51}


def chay_mot_kho(ten, kho, cac_doan):
    nguong = NGUONG[ten]
    top1 = recall3 = 0
    tong_dao_hang = 0.0
    so_cau_that = 0
    tu_choi_dung = so_cau_bay = 0
    toan_trinh = 0
    print(f"\n--- Truy xuất: {ten} (ngưỡng {nguong}) ---")
    for cau_hoi, doan_dung, _ in BO_KIEM_TRA:
        ket_qua = kho.tim_top_k(cau_hoi, k=3)
        i_thang, diem_thang = ket_qua[0]
        if doan_dung is None:
            so_cau_bay += 1
            ok = diem_thang < nguong
            tu_choi_dung += ok
            toan_trinh += ok
            print(f"  {diem_thang:.3f} | {'từ chối ✓' if ok else 'TRẢ LỜI SAI ✗':18} | {cau_hoi}")
            continue
        so_cau_that += 1
        hang = next((h + 1 for h, (i, _) in enumerate(ket_qua) if cac_doan[i]["so_doan"] == doan_dung), None)
        top1 += hang == 1
        recall3 += hang is not None
        tong_dao_hang += 1 / hang if hang else 0.0
        ok = hang == 1 and diem_thang >= nguong
        toan_trinh += ok
        print(f"  {diem_thang:.3f} | {'đúng ✓' if ok else f'sai (đoạn đúng hạng {hang}) ✗':18} | {cau_hoi}")
    print(
        f"  => Top-1 {top1}/{so_cau_that} | Recall@3 {recall3}/{so_cau_that} | "
        f"MRR {tong_dao_hang / so_cau_that:.2f} | Từ chối đúng {tu_choi_dung}/{so_cau_bay} | "
        f"Toàn trình {toan_trinh}/{len(BO_KIEM_TRA)}"
    )


def llm_gia(prompt):
    """LLM giả: trích nguyên đoạn đầu tiên trong prompt và gắn nguồn của nó.

    Đứng vai một model trung thực hoàn hảo để kiểm tra khung đánh giá; model
    thật chỉ khác ở cách diễn đạt, các tiêu chí kiểm tra giữ nguyên.
    """
    khoi = re.search(r"\[Đoạn (\d+)\]\n(.*?)(?=\n\n\[Đoạn|\n\nCÂU HỎI)", prompt, re.S)
    return f"{khoi.group(2).strip()} [Đoạn {khoi.group(1)}]"


def kiem_tra_llm(ten, kho, cac_doan, ham_llm, nhan_llm):
    nguong = NGUONG[ten]
    dat = 0
    print(f"\n--- LLM ({nhan_llm}) trên kho {ten} ---")
    for cau_hoi, doan_dung, tu_khoa in BO_KIEM_TRA:
        ket_qua = kho.tim_top_k(cau_hoi, k=3)
        if ket_qua[0][1] < nguong:
            tra_loi = None  # từ chối trước khi gọi LLM, giống hệt hoi_llm()
        else:
            cac_doan_top = [(cac_doan[i]["so_doan"], cac_doan[i]["van_ban"]) for i, _ in ket_qua]
            tra_loi = ham_llm(tao_prompt(cau_hoi, cac_doan_top))
        if doan_dung is None:
            ok = tra_loi is None
            ghi = "từ chối ✓" if ok else "trả lời câu bẫy ✗"
        else:
            ok = (
                tra_loi is not None
                and f"[Đoạn {doan_dung}]" in tra_loi
                and tu_khoa in tra_loi
            )
            ghi = "trung thực ✓" if ok else "sai nguồn/thiếu số liệu ✗"
        dat += ok
        print(f"  {ghi:24} | {cau_hoi}")
    print(f"  => {ten}: {dat}/{len(BO_KIEM_TRA)} câu đạt")


if __name__ == "__main__":
    cac_doan = nap_tai_lieu("tai_lieu_mau.txt")
    van_ban = [d["van_ban"] for d in cac_doan]
    print(f"Kho: {len(cac_doan)} đoạn, bộ kiểm tra {len(BO_KIEM_TRA)} câu")

    cac_kho = {
        "TF-IDF": KhoVectorTFIDF(van_ban),
        "Embedding": KhoVectorEmbedding(van_ban),
    }
    for ten, kho in cac_kho.items():
        chay_mot_kho(ten, kho, cac_doan)

    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        ham_llm, nhan_llm = goi_gemini, "Gemini thật"
    else:
        ham_llm, nhan_llm = llm_gia, "LLM giả — chưa có GEMINI_API_KEY"
    for ten, kho in cac_kho.items():
        kiem_tra_llm(ten, kho, cac_doan, ham_llm, nhan_llm)
