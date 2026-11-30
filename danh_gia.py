# -*- coding: utf-8 -*-
"""
ĐÁNH GIÁ BUỔI 2 — chạy cùng một bộ câu hỏi qua TF-IDF và Embedding rồi đặt cạnh nhau.

Mỗi câu trong bộ kiểm tra đều biết trước đoạn đúng (hoặc None = câu bẫy, tài
liệu không có). Đoạn thắng của mỗi cách vector hoá được so với đáp án đó:
trúng đoạn + điểm đủ cao mới tính là đúng, riêng câu bẫy thì phải TỪ CHỐI
(điểm thắng dưới ngưỡng) mới đúng.

Chạy:  python3 danh_gia.py
"""

from mini_rag import nap_tai_lieu, KhoVectorTFIDF, KhoVectorEmbedding

BO_KIEM_TRA = [
    # 4 câu gốc của buổi 1
    ("Sinh viên được đăng ký tối đa bao nhiêu tín chỉ mỗi học kỳ?", 1),
    ("Chưa đóng học phí thì bị sao?", 3),
    ("Trả sách thư viện quá hạn bị phạt thế nào?", 5),
    ("Muốn phúc khảo bài thi thì nộp đơn trong bao lâu?", 8),
    # 2 câu diễn đạt lại bằng lời khác hẳn văn bản — chỗ TF-IDF yếu nhất
    ("Em nộp tiền học trễ hạn thì có sao không?", 3),
    ("Muốn xin xem lại điểm thi thì phải làm đơn trong mấy ngày?", 8),
    # Câu bẫy: tài liệu không có, hệ thống phải từ chối
    ("Thủ tục xin cấp bằng tốt nghiệp gồm những gì?", None),
]

# Ngưỡng chốt riêng cho từng loại vector — phân bố điểm của embedding khác
# hẳn TF-IDF nên không dùng chung một con số được. Số của Embedding lấy từ lần
# chạy thật 30/11: câu bẫy đạt 0.412, câu thật yếu nhất đạt 0.575, nên 0.49
# nằm giữa khoảng an toàn.
NGUONG = {"TF-IDF": 0.20, "Embedding": 0.49}


def chay_mot_kho(ten, kho, cac_doan):
    dung = 0
    print(f"\n--- {ten} (ngưỡng từ chối {NGUONG[ten]}) ---")
    for cau_hoi, doan_dung in BO_KIEM_TRA:
        i, diem = kho.tim_top_k(cau_hoi, k=1)[0]
        so_doan = cac_doan[i]["so_doan"]
        if doan_dung is None:
            ok = diem < NGUONG[ten]  # câu bẫy: từ chối mới là đúng
            ket_luan = "từ chối ✓" if ok else f"TRẢ LỜI SAI bằng đoạn {so_doan} ✗"
        else:
            ok = so_doan == doan_dung and diem >= NGUONG[ten]
            ket_luan = "đúng ✓" if ok else f"sai (ra đoạn {so_doan}) ✗"
        dung += ok
        print(f"  {diem:.3f} | {ket_luan:26} | {cau_hoi}")
    print(f"  => {ten}: {dung}/{len(BO_KIEM_TRA)} câu đúng")
    return dung


if __name__ == "__main__":
    cac_doan = nap_tai_lieu("tai_lieu_mau.txt")
    van_ban = [d["van_ban"] for d in cac_doan]
    print(f"Kho: {len(cac_doan)} đoạn, bộ kiểm tra {len(BO_KIEM_TRA)} câu")

    chay_mot_kho("TF-IDF", KhoVectorTFIDF(van_ban), cac_doan)
    chay_mot_kho("Embedding", KhoVectorEmbedding(van_ban), cac_doan)
