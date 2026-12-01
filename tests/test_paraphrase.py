"""Kiểm thử mô-đun D2(b): chọn câu đủ điều kiện, lời yêu cầu, làm sạch câu trả lời của mô hình sinh,
kiểm tự động biến thể, và lượt tạo biến thể có lưu dần. Không cần GPU: mô hình sinh là hàm giả.

Chạy:  python -m pytest tests/test_paraphrase.py -q
"""

import itertools
import json
import math
import random
from pathlib import Path

import pytest

from src.eval.mcq import MCQ, load_jsonl, make_permutations, score_question
from src.eval.paraphrase import (ANSWER_PREFIX, MAX_CHARS, PROMPT_V2_EXAMPLES, PROMPT_VERSION, REASONS, REVIEWERS,
                                 build_prompt, check_all, check_paraphrase,
                                 check_summary, clean_output, copied_run, eligibility, fleiss_kappa, form_changed,
                                 has_interrogative,
                                 extract_variant, strip_echoed_options, eligibility_summary, has_negation,
                                 load_paraphrases, make_variant, math_spans, numbers_outside_math, prompt_id,
                                 quoted_spans, review_generator, review_votes, reviewer_agreement, run_paraphrase,
                                 select_generator, shared_notes, similarity, tail_changed, tail_word, words,
                                 SHEET_CONTENT, merge_reviewer_sheets, review_sample, reviewer_order, score_drift,
                                 split_pilot_main, variant_questions)
from src.eval.run import fixed_order, question_fingerprint


def _q(question, options=("phương án một", "phương án hai", "phương án ba", "phương án bốn"), subject="Lịch sử",
       qid="q1", answer=1):
    return MCQ(id=qid, question=question, options=tuple(options), answer=answer, subject=subject, year=2020)


GOC = "Trong chiến lược Chiến tranh đặc biệt (1961 – 1965) ở miền Nam Việt Nam, Mĩ đã sử dụng lực lượng nào là chủ yếu?"
TOT = "Lực lượng chủ yếu nào được Mĩ sử dụng khi tiến hành chiến lược Chiến tranh đặc biệt (1961 – 1965) tại miền Nam Việt Nam?"


# --------------------------------------------------------------------------------------
# 1. Trích công thức, con số, trích dẫn
# --------------------------------------------------------------------------------------

def test_math_spans_and_numbers():
    text = "Cho $x^2 - 3x = 0$ và $$ y = 2 $$. Năm 1945 có 2,5 triệu người; mốc 1.000 km."
    assert math_spans(text) == ["$x^2-3x=0$", "$$y=2$$"]
    assert numbers_outside_math(text) == ["1945", "2,5", "1.000"]            # số trong công thức không tính
    assert math_spans("không có công thức") == []


def test_quoted_spans():
    assert quoted_spans('Câu “Không có gì quý hơn  độc lập” và "tự do" của ai?') == ["Không có gì quý hơn độc lập", "tự do"]


def test_has_negation():
    assert has_negation("Phát biểu nào sau đây không đúng?")
    assert has_negation("Nhận định nào SAI?")
    assert not has_negation("Phát biểu nào sau đây đúng?")
    assert not has_negation("Giá trị của $không$ là")                         # chữ trong công thức không tính
    assert not has_negation("Trong khoảng trừu tượng này")                    # "trừu" không phải "trừ"
    # Từ ghép không mang nghĩa phủ định
    assert not has_negation("Trong không gian với hệ tọa độ, mệnh đề nào dưới đây đúng?")
    assert not has_negation("Sai số của phép đo và phép trừ hai số; không khí; Hàng không; khoảng không")
    assert has_negation("Trong không gian với hệ tọa độ, mệnh đề nào dưới đây sai?")
    assert has_negation("Trong không gian, đường thẳng nào không cắt mặt phẳng đã cho?")


# --------------------------------------------------------------------------------------
# 2. Điều kiện chọn câu
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("question,subject,expected", [
    (GOC, "Lịch sử", ""),
    ("She hopes that after her book comes out, it will be read by many people.", "Tiếng Anh", "môn ngoại ngữ"),
    ("Thực hiện các thí nghiệm sau:\n(a) Cho kim loại vào nước.\n(b) Đun nóng dung dịch.", "Hóa học", "nhiều đoạn"),
    ("Điền vào chỗ trống: Hà Nội là ____ của nước Việt Nam từ năm 1945 đến nay.", "Địa lí", "có chỗ trống"),
    ("Miền Tây Trung Quốc là nơi có", "Địa lí", "quá ngắn"),
    ("Dài " * 200, "Sinh học", "quá dài"),
    ("Tính $\\int_0^1 x^2\\,dx + \\int_1^2 x^3\\,dx - \\int_2^3 x\\,dx$ bằng", "Toán", "quá ít chữ"),
    ("Tập nghiệm của phương trình $\\log_2{(x^2-x+2)}=1$ là", "Toán", ""),
])
def test_eligibility(question, subject, expected):
    assert eligibility(_q(question, subject=subject)) == expected


def test_eligibility_length_boundaries():
    assert eligibility(_q("a" * 10 + " chữ" * 5)) == ""                       # đúng 30 ký tự
    assert eligibility(_q("chữ " * 100)) == ""                                # 399 ký tự sau khi bỏ khoảng trắng cuối
    assert eligibility(_q("chữ " * 100 + "ab")) == "quá dài"                  # 402 ký tự
    assert MAX_CHARS == 400


def test_eligibility_summary():
    qs = [_q(GOC, qid="a"), _q(TOT, qid="b"), _q("Ngắn", qid="c"), _q("x\ny" * 20, qid="d"),
          _q(GOC, subject="Tiếng Anh", qid="e")]
    s = eligibility_summary(qs)
    assert s == {"đủ điều kiện": 2, "môn ngoại ngữ": 1, "nhiều đoạn": 1, "quá ngắn": 1}
    assert list(s)[0] == "đủ điều kiện"                                       # xếp theo số câu giảm dần


# --------------------------------------------------------------------------------------
# 3. Lời yêu cầu và làm sạch
# --------------------------------------------------------------------------------------

def test_prompt_v1_shows_options_but_not_the_answer():
    q = _q(GOC, options=("Quân đội Sài Gòn", "Quân viễn chinh Mĩ", "Quân đồng minh", "Lính đánh thuê"), answer=0)
    p = build_prompt(q, "v1")
    assert GOC in p
    for letter, opt in zip("ABCD", q.options):
        assert f"{letter}. {opt}" in p
    assert build_prompt(_q(GOC, options=q.options, answer=3), "v1") == p      # đáp án đúng không lọt vào lời yêu cầu
    assert "đáp án đúng là" not in p.lower()


def test_prompt_v2_hides_the_options():
    q = _q(GOC, options=("Quân đội Sài Gòn", "Quân viễn chinh Mĩ", "Quân đồng minh", "Lính đánh thuê"), answer=0)
    p = build_prompt(q)
    assert PROMPT_VERSION == "v2" and p == build_prompt(q, "v2")
    assert p.endswith("Đề bài cũ: " + GOC)                                    # câu cần viết lại nằm sau nhãn cuối cùng
    assert p.rsplit("Đề bài cũ: ", 1)[1] == GOC
    for opt in q.options:
        assert opt not in p                                                   # mô hình sinh không được xem phương án
    other = _q(GOC, options=("một", "hai", "ba", "bốn"), answer=2)
    assert build_prompt(other) == p                                           # lời yêu cầu không phụ thuộc phương án, đáp án
    for old, new in PROMPT_V2_EXAMPLES:
        assert f"Đề bài cũ: {old}\nĐề bài mới: {new}" in p
    with pytest.raises(ValueError):
        build_prompt(q, "v3")


def test_prompt_ids():
    assert prompt_id("v1") == "9f3e4acb6b65"          # mã của lượt thử đầu (tên tệp trên Drive): không được đổi
    assert prompt_id() == prompt_id("v2") != prompt_id("v1") and len(prompt_id()) == 12
    assert ANSWER_PREFIX.endswith(":")


def test_prompt_examples_obey_the_rules_they_illustrate():
    """Ví dụ mẫu phải tự qua được bước kiểm (giữ công thức, con số, phủ định, dạng câu; khác đủ nhiều)."""
    for old, new in PROMPT_V2_EXAMPLES:
        c = check_paraphrase(_q(old), new)
        assert c["ok"], (old, c)
    assert sum(old.endswith("?") for old, _ in PROMPT_V2_EXAMPLES) == 2       # hai câu hỏi, hai câu bỏ lửng
    assert any(has_negation(old) for old, _ in PROMPT_V2_EXAMPLES)
    assert any(math_spans(old) for old, _ in PROMPT_V2_EXAMPLES)


def test_prompt_examples_are_not_taken_from_the_evaluation_set():
    """Ví dụ mẫu là câu tự đặt: không được trùng hay gần trùng câu nào của bộ đề đánh giá."""
    from pathlib import Path
    from src.eval.mcq import load_jsonl
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "eval_main.jsonl"
    if not path.exists():
        pytest.skip("không có data/processed/eval_main.jsonl")
    questions = [q.question for q in load_jsonl(path)]
    for pair in PROMPT_V2_EXAMPLES:
        for text in pair:
            assert max(similarity(text, other) for other in questions) < 0.85, text


@pytest.mark.parametrize("raw,expected", [
    ("  Câu mới ở đây?  ", "Câu mới ở đây?"),
    ("Đề bài mới: Câu mới ở đây?", "Câu mới ở đây?"),
    ("**Đề bài mới:** Câu mới ở đây?", "Câu mới ở đây?"),
    ("Câu hỏi viết lại : Câu mới ở đây?", "Câu mới ở đây?"),
    ("“Câu mới ở đây?”", "Câu mới ở đây?"),
    ('"Câu mới ở đây?"', "Câu mới ở đây?"),
    ("**Câu mới ở đây?**", "Câu mới ở đây?"),
    ("```\nCâu mới ở đây?\n```", "Câu mới ở đây?"),
    ("<think>nghĩ một lúc\nnhiều dòng</think>\nCâu mới   ở \t đây?", "Câu mới ở đây?"),
    ("Câu mới ở đây?\n\nGiải thích: tôi đã đổi trật tự.", "Câu mới ở đây?\nGiải thích: tôi đã đổi trật tự."),
    ("", ""),
    ("   \n  ", ""),
])
def test_clean_output(raw, expected):
    assert clean_output(raw) == expected


def test_clean_output_keeps_inner_quotes_and_bold():
    assert clean_output('"Độc lập" đi liền với "tự do" như thế nào?') == '"Độc lập" đi liền với "tự do" như thế nào?'
    assert clean_output("Chất **X** phản ứng với chất **Y** tạo ra gì?") == "Chất **X** phản ứng với chất **Y** tạo ra gì?"
    assert clean_output("Giá trị của $x$ là") == "Giá trị của $x$ là"


OPTS = ("Quân đội Sài Gòn", "Quân viễn chinh Mĩ", "$\\frac{8}{3}$", "Lính đánh thuê")


def _echo(marks=("A. ", "B. ", "C. ", "D. "), options=OPTS):
    return TOT + "\n" + "\n".join(m + o for m, o in zip(marks, options))


def test_strip_echoed_options_removes_a_verbatim_echo():
    q = _q(GOC, options=OPTS)
    assert strip_echoed_options(q, _echo()) == TOT
    assert strip_echoed_options(q, _echo(marks=("A) ", "B) ", "C) ", "D) "))) == TOT
    assert strip_echoed_options(q, _echo(marks=("A.", "B.   ", "(C) ", "D: "))) == TOT          # khác khoảng trắng, kiểu đánh dấu
    assert strip_echoed_options(q, TOT) == TOT                                                  # không có gì để bỏ
    assert check_paraphrase(q, strip_echoed_options(q, _echo()))["ok"]


@pytest.mark.parametrize("text", [
    _echo(options=("Quân đội Sài Gòn", "Quân viễn chinh Mỹ", OPTS[2], OPTS[3])),      # mô hình sửa một phương án
    _echo(options=(OPTS[1], OPTS[0], OPTS[2], OPTS[3])),                              # đổi chỗ hai phương án
    _echo(marks=("A. ", "C. ", "B. ", "D. ")),                                        # đổi chữ cái
    _echo() + "\nGiải thích: đã đổi trật tự câu.",                                    # thêm một dòng
    TOT + "\nA. " + OPTS[0] + "\nB. " + OPTS[1] + "\nC. " + OPTS[2],                 # thiếu phương án D
    TOT + "\nvì\nthế\nnày\nđây",                                                    # bốn dòng không phải phương án
])
def test_strip_echoed_options_keeps_anything_else(text):
    q = _q(GOC, options=OPTS)
    assert strip_echoed_options(q, text) == text
    assert "nhiều dòng" in check_paraphrase(q, text)["reasons"]                       # và bước kiểm vẫn loại


def test_extract_variant_cleans_then_strips():
    q = _q(GOC, options=OPTS)
    assert extract_variant(q, " " + _echo() + "\n") == TOT
    assert extract_variant(q, "**Đề bài mới:** " + _echo()) == TOT
    assert extract_variant(q, "  “" + TOT + "”  ") == TOT


# --------------------------------------------------------------------------------------
# 4. Kiểm tự động
# --------------------------------------------------------------------------------------

def test_similarity():
    assert similarity(GOC, GOC) == 1.0
    assert similarity(GOC, GOC.upper()) == 1.0                                # không phân biệt hoa thường
    assert 0.2 < similarity(GOC, TOT) < 0.9
    assert similarity("một hai ba", "bốn năm sáu") == 0.0
    assert similarity("", "") == 1.0
    assert words("Cho $x + 1$, tính!") == ["cho", "$x+1$", ",", "tính", "!"]  # công thức là một đơn vị


def test_copied_run():
    assert copied_run(GOC, GOC) == 1.0
    assert copied_run(GOC, "Lời dẫn thêm vào trước. " + GOC) == 1.0            # cả câu cũ nằm nguyên trong câu mới
    assert copied_run(GOC, TOT) < 0.5                                          # đoạn chung dài nhất: tên chiến lược và mốc năm
    assert copied_run("một hai ba", "bốn năm sáu") == 0.0 and copied_run(GOC, "") == 0.0
    # Lời dẫn dài làm độ giống tổng thể tụt dưới ngưỡng 0,9: chỉ phép đo đoạn chép liền mới bắt được
    dai = "Hãy cho biết, dựa vào kiến thức lịch sử đã học ở phổ thông và hiểu biết của bản thân: " + GOC
    assert similarity(GOC, dai) < 0.9


def test_good_paraphrase_passes():
    c = check_paraphrase(_q(GOC), TOT)
    assert c["ok"] and c["reasons"] == []
    assert 0 < c["similarity"] < 0.9 and 0.5 < c["length_ratio"] < 2.0 and not c["ending_changed"]


@pytest.mark.parametrize("text,reason", [
    ("", "rỗng"),
    (GOC, "không đổi"),
    ("  " + GOC.upper() + " ", "không đổi"),
    (GOC.replace("Mĩ đã", "Mỹ đã"), "gần như không đổi"),
    ("Hãy cho biết, dựa vào kiến thức lịch sử đã học ở phổ thông và hiểu biết của bản thân: " + GOC, "gần như không đổi"),
    (GOC[:-1] + ", xét theo những gì đã được trình bày trong sách giáo khoa lịch sử phổ thông hiện hành?", "gần như không đổi"),
    (TOT + "\nGiải thích: đổi trật tự câu.", "nhiều dòng"),
    ("Mĩ dùng lực lượng nào (1961 – 1965)?", "độ dài bất thường"),
    (TOT.replace("1965", "1968"), "sai con số"),
    (TOT.replace("(1961 – 1965) ", ""), "sai con số"),
    (TOT.replace("nào được", "nào không được"), "đổi phủ định"),
    (TOT[:-1] + ", có phải là phương án hai?", "chép phương án"),
    (TOT + " A. Quân đội B. Cố vấn", "chép phương án"),
])
def test_bad_paraphrase_is_rejected(text, reason):
    c = check_paraphrase(_q(GOC), text)
    assert not c["ok"] and reason in c["reasons"], c


def test_math_must_be_kept_verbatim():
    q = _q("Tập nghiệm của phương trình $\\log_2{(x^2-x+2)}=1$ trên tập số thực là tập nào sau đây?", subject="Toán")
    tot = "Trên tập số thực, phương trình $\\log_2{(x^2-x+2)}=1$ có tập nghiệm là tập nào dưới đây?"
    assert check_paraphrase(q, tot)["ok"]
    assert check_paraphrase(q, tot.replace("$\\log_2{(x^2-x+2)}=1$", "$\\log_2{ (x^2 - x + 2) } = 1$"))["ok"]   # chỉ khác khoảng trắng
    assert "sai công thức" in check_paraphrase(q, tot.replace("x+2", "x-2"))["reasons"]
    assert "sai công thức" in check_paraphrase(q, tot.replace("$\\log_2{(x^2-x+2)}=1$", "log2(x^2-x+2)=1"))["reasons"]
    assert "sai công thức" in check_paraphrase(q, tot + " Biết $x > 0$.")["reasons"]         # thêm dữ kiện


def test_quotes_negation_and_truncation():
    q = _q("Câu nói “Không có gì quý hơn độc lập, tự do” được Chủ tịch Hồ Chí Minh nêu ra trong hoàn cảnh nào sau đây?")
    tot = "Chủ tịch Hồ Chí Minh đã nêu câu “Không có gì quý hơn độc lập, tự do” trong bối cảnh nào dưới đây?"
    assert check_paraphrase(q, tot)["ok"]
    assert "sai trích dẫn" in check_paraphrase(q, tot.replace("độc lập, tự do", "tự do, độc lập"))["reasons"]
    assert check_paraphrase(q, tot, hit_limit=True)["reasons"] == ["bị cắt cụt"]
    # Đổi "không đúng" thành "sai" vẫn là phủ định: không bị bắt
    q2 = _q("Phát biểu nào sau đây không đúng khi nói về quá trình hình thành loài mới bằng con đường địa lí?")
    assert check_paraphrase(q2, "Khi nói về sự hình thành loài mới bằng con đường địa lí, nhận định nào dưới đây là sai?")["ok"]


def test_true_false_flip_is_caught_even_with_khong_gian():
    """Lỗi gặp ở lượt thử: đề hỏi mệnh đề ĐÚNG, biến thể hỏi phát biểu SAI; chữ "không gian" không được che lỗi này."""
    q = _q("Trong không gian với hệ tọa độ $Oxyz$, cho đường thẳng $d$ và mặt phẳng $(P)$. Mệnh đề nào dưới đây đúng?",
           subject="Toán")
    flipped = "Cho đường thẳng $d$ và mặt phẳng $(P)$ trong không gian $Oxyz$. Phát biểu nào sau đây là sai?"
    kept = "Cho đường thẳng $d$ và mặt phẳng $(P)$ trong không gian $Oxyz$. Phát biểu nào sau đây là đúng?"
    assert "đổi phủ định" in check_paraphrase(q, flipped)["reasons"]
    assert check_paraphrase(q, kept)["ok"]


def test_sentence_form_must_be_kept():
    lung = _q("Khai thác hải sản ở Duyên hải Nam Trung Bộ phát triển dựa trên cơ sở chủ yếu là")
    thanh_cau_hoi = "Cơ sở chủ yếu nào giúp Duyên hải Nam Trung Bộ phát triển ngành khai thác hải sản?"
    van_lung = "Ở Duyên hải Nam Trung Bộ, ngành khai thác hải sản phát triển chủ yếu dựa trên cơ sở là"
    c = check_paraphrase(lung, thanh_cau_hoi)
    assert not c["ok"] and c["reasons"] == ["đổi dạng câu", "đổi đuôi câu"] and c["ending_changed"]
    assert check_paraphrase(lung, van_lung)["ok"]
    # Chiều ngược lại: câu hỏi bị viết thành câu bỏ lửng
    assert "đổi dạng câu" in check_paraphrase(_q(GOC), TOT.rstrip("?") + " là")["reasons"]
    # Tắt được, để đọc lại lượt thử đầu (khi đó việc đổi dạng câu chỉ được ghi nhận)
    c = check_paraphrase(lung, thanh_cau_hoi, keep_ending=False, keep_tail=False)
    assert c["ok"] and c["ending_changed"] and c["tail_changed"]


def test_question_without_question_mark_is_still_a_change_of_form():
    """Kẽ hở gặp ở lượt thử thứ hai: câu bỏ lửng bị viết thành câu hỏi nhưng không có dấu "?"."""
    q = _q("Quang điện trở có nguyên tắc hoạt động dựa trên hiện tượng", subject="Vật lí")
    assert "đổi dạng câu" in check_paraphrase(q, "Nguyên tắc hoạt động của quang điện trở dựa trên hiện tượng nào")["reasons"]
    assert "đổi dạng câu" in check_paraphrase(q, "Hiện tượng làm cơ sở cho hoạt động của quang điện trở là gì")["reasons"]
    assert check_paraphrase(q, "Nguyên tắc hoạt động của quang điện trở dựa trên hiện tượng")["ok"]
    assert form_changed("Số chất tham gia phản ứng là", "Có bao nhiêu chất tham gia phản ứng")
    # Bản gốc bỏ lửng nhưng vốn có chữ "nào" (không phải để hỏi): giữ chữ đó không bị coi là đổi dạng
    q2 = _q("Một trong những nội dung của quyền học tập là bất kì công dân nào cũng được")
    assert check_paraphrase(q2, "Theo nội dung của quyền học tập, bất kì công dân nào cũng đều được")["ok"]
    assert has_interrogative("Chất nào sau đây") and has_interrogative("là gì") and has_interrogative("Có bao nhiêu số")
    assert not has_interrogative("Giá trị của $nào$ là") and not has_interrogative("Thể tích của khối đã cho bằng")
    assert not form_changed("Câu hỏi nào đúng?", "Đâu là câu hỏi đúng?") and form_changed("Câu nào đúng?", "Câu đúng là")


def test_completion_stem_must_keep_its_last_word():
    """Siết sau lượt soát mù (28/11): ở câu bỏ lửng, phương án nối vào cuối đề bài, nên đổi từ cuối là
    phương án không còn khớp. Các câu dưới đây là câu tự đặt (hai câu đầu lấy từ ví dụ mẫu của lời yêu cầu)."""
    q = _q("Theo quy định của pháp luật, người từ đủ 18 tuổi trở lên có quyền", subject="Giáo dục công dân")
    giu = "Pháp luật quy định rằng người từ đủ 18 tuổi trở lên có quyền"
    doi = "Quyền của người từ đủ 18 tuổi trở lên theo quy định của pháp luật là"
    c = check_paraphrase(q, giu)
    assert c["ok"] and not c["tail_changed"]
    c = check_paraphrase(q, doi)
    assert not c["ok"] and c["reasons"] == ["đổi đuôi câu"] and c["tail_changed"]
    c = check_paraphrase(q, doi, keep_tail=False)                  # tính lại theo phép kiểm trước ngày siết
    assert c["ok"] and c["tail_changed"]
    # Không có danh sách từ đồng nghĩa: đổi "bằng" thành "là" cũng bị loại
    q2 = _q("Trong mặt phẳng tọa độ, khoảng cách từ điểm $M(3;4)$ đến gốc tọa độ bằng", subject="Toán")
    c = check_paraphrase(q2, "Khoảng cách từ gốc tọa độ đến điểm $M(3;4)$ trong mặt phẳng tọa độ là")
    assert c["reasons"] == ["đổi đuôi câu"]
    assert check_paraphrase(q2, "Xét điểm $M(3;4)$ trong mặt phẳng tọa độ, khoảng cách từ gốc tọa độ đến điểm này bằng")["ok"]
    # Câu hỏi (kết thúc bằng "?") không bị áp phép kiểm này, dù từ cuối khác nhau
    c = check_paraphrase(_q(GOC), TOT)
    assert c["ok"] and not c["tail_changed"] and tail_word(GOC) != tail_word(TOT)
    # Mọi ví dụ mẫu của lời yêu cầu v2 đều giữ đuôi câu: phép kiểm chỉ đòi điều lời yêu cầu đã đòi
    assert not any(tail_changed(old, new) for old, new in PROMPT_V2_EXAMPLES)
    assert "đổi đuôi câu" in REASONS


def test_tail_word_ignores_punctuation_case_and_spacing_inside_math():
    assert tail_word("Giá trị của biểu thức là:") == "là" and tail_word("Giá trị của biểu thức LÀ") == "là"
    assert tail_word("Tập nghiệm chứa $x + 1$.") == tail_word("… chứa $x+1$") == "$x+1$"
    assert tail_word("") == "" and tail_word("?!") == ""
    assert not tail_changed("Công dân có quyền:", "Mọi công dân đều có quyền")
    assert tail_changed("Công dân có quyền", "Quyền của công dân là")
    assert not tail_changed("Công dân có quyền gì?", "Quyền của công dân là gì?")       # câu hỏi: không xét
    assert tail_changed("Công dân có quyền", "")                                          # biến thể rỗng (đã có lý do "rỗng")


def test_short_options_do_not_trigger_copy_check():
    q = _q("Số nghiệm thực của phương trình $x^2 = 4$ trong khoảng đang xét bằng bao nhiêu nghiệm?",
           options=("1", "2", "3", "4"), subject="Toán")
    assert check_paraphrase(q, "Trong khoảng đang xét, phương trình $x^2 = 4$ có tất cả bao nhiêu nghiệm thực?")["ok"]


def test_thresholds_are_arguments():
    near = GOC.replace("Mĩ đã", "Mỹ đã")
    assert not check_paraphrase(_q(GOC), near)["ok"]
    assert check_paraphrase(_q(GOC), near, max_similarity=0.99)["ok"]
    dan = "Hãy cho biết, dựa vào kiến thức lịch sử đã học ở phổ thông và hiểu biết của bản thân: " + GOC
    assert not check_paraphrase(_q(GOC), dan, length_ratio=(0.5, 3.0))["ok"]
    assert check_paraphrase(_q(GOC), dan, length_ratio=(0.5, 3.0), max_copied_run=1.0)["ok"]
    assert not check_paraphrase(_q(GOC), TOT, length_ratio=(1.5, 2.0))["ok"]


def test_reasons_follow_canonical_order():
    c = check_paraphrase(_q(GOC), GOC.replace("1965", "1968") + "\nthêm", hit_limit=True)
    assert c["reasons"] == [r for r in REASONS if r in c["reasons"]] and len(c["reasons"]) >= 3


def test_make_variant():
    q = _q(GOC, qid="ls-01", answer=2)
    v = make_variant(q, "  " + TOT + " ")
    assert (v.id, v.options, v.answer, v.subject, v.year) == (q.id, q.options, q.answer, q.subject, q.year)
    assert v.question == TOT and question_fingerprint(v) != question_fingerprint(q)


# --------------------------------------------------------------------------------------
# 5. Lượt tạo biến thể
# --------------------------------------------------------------------------------------

class FakeGenerator:
    """Mô hình sinh giả: đảo hai vế của đề bài quanh dấu phẩy đầu tiên; đếm số lần được gọi."""

    def __init__(self):
        self.calls = []

    def __call__(self, prompt):
        self.calls.append(prompt)
        question = prompt.rsplit("Đề bài cũ: ", 1)[1].split("\n", 1)[0]      # nhãn CUỐI: v2 có ví dụ mẫu ở trên
        head, _, tail = question.partition(", ")
        return {"text": f"Đề bài mới: {tail.rstrip('?')}, {head[0].lower() + head[1:]}?", "n_new_tokens": 40,
                "hit_limit": False}


def _questions(n):
    return [_q(f"Trong giai đoạn {1900 + i} của lịch sử thế giới hiện đại, sự kiện nào sau đây đã diễn ra đầu tiên?",
               qid=f"q{i:02d}") for i in range(n)]


def test_run_generates_cleans_and_orders(tmp_path):
    qs, gen = _questions(5), FakeGenerator()
    records, state = run_paraphrase("thu", qs, gen, tmp_path, protocol={"model": "giả"}, log=lambda *_: None)
    assert [r["id"] for r in records] == [q.id for q in qs] and len(gen.calls) == 5
    assert state["complete"] and state["n_records"] == 5 and state["sessions"][-1]["n_new_records"] == 5
    r = records[0]
    assert r["raw"].startswith("Đề bài mới: ") and not r["text"].startswith("Đề bài mới")
    assert r["fingerprint"] == question_fingerprint(qs[0]) and r["n_new_tokens"] == 40 and r["hit_limit"] is False
    assert (tmp_path / "thu.jsonl").read_text(encoding="utf-8").count("\n") == 5
    checks = check_all(qs, {r["id"]: r for r in records})
    assert all(c["ok"] for c in checks.values()), checks


def test_run_resumes_without_regenerating(tmp_path):
    qs, gen = _questions(6), FakeGenerator()
    run_paraphrase("thu", qs[:2], gen, tmp_path, log=lambda *_: None)
    records, state = run_paraphrase("thu", qs, gen, tmp_path, log=lambda *_: None)      # thêm 4 câu
    assert len(gen.calls) == 6 and len(records) == 6 and state["complete"]
    assert [s["n_new_records"] for s in state["sessions"]] == [2, 4]
    run_paraphrase("thu", qs, gen, tmp_path, log=lambda *_: None)                       # chạy lại: không gọi mô hình
    assert len(gen.calls) == 6
    assert set(load_paraphrases("thu", qs, tmp_path)) == {q.id for q in qs}


def test_run_stops_at_time_limit_and_continues(tmp_path):
    qs, gen = _questions(4), FakeGenerator()
    records, state = run_paraphrase("thu", qs, gen, tmp_path, max_seconds=0.0, log=lambda *_: None)
    assert records == [] and not state["complete"] and gen.calls == []
    records, state = run_paraphrase("thu", qs, gen, tmp_path, log=lambda *_: None)
    assert len(records) == 4 and state["complete"]


def test_run_regenerates_when_the_original_question_changes(tmp_path):
    qs, gen = _questions(3), FakeGenerator()
    run_paraphrase("thu", qs, gen, tmp_path, log=lambda *_: None)
    qs[1] = _q("Trong giai đoạn 1950 của lịch sử Việt Nam hiện đại, sự kiện nào sau đây đã diễn ra đầu tiên?", qid="q01")
    assert set(load_paraphrases("thu", qs, tmp_path)) == {"q00", "q02"}                 # biến thể cũ của q01 không còn dùng được
    logs = []
    records, _ = run_paraphrase("thu", qs, gen, tmp_path, log=logs.append)
    assert len(gen.calls) == 4 and any("thay đổi" in m for m in logs)
    assert "1950" in records[1]["text"] and len(records) == 3
    lines = (tmp_path / "thu.jsonl").read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 3 and sorted(json.loads(x)["id"] for x in lines) == ["q00", "q01", "q02"]


def test_run_recovers_from_a_half_written_last_line(tmp_path):
    qs, gen = _questions(3), FakeGenerator()
    run_paraphrase("thu", qs[:2], gen, tmp_path, log=lambda *_: None)
    with open(tmp_path / "thu.jsonl", "a", encoding="utf-8") as f:
        f.write('{"id": "q02", "fingerprint": "abc", "raw": "dở da')                     # phiên bị ngắt giữa dòng
    records, state = run_paraphrase("thu", qs, gen, tmp_path, log=lambda *_: None)
    assert len(records) == 3 and state["complete"] and len(gen.calls) == 3
    for line in (tmp_path / "thu.jsonl").read_text(encoding="utf-8").strip().split("\n"):
        json.loads(line)                                                                # mọi dòng đều đọc được


def test_run_refuses_a_different_protocol_and_duplicate_ids(tmp_path):
    qs, gen = _questions(2), FakeGenerator()
    run_paraphrase("thu", qs, gen, tmp_path, protocol={"model": "một", "prompt": prompt_id()}, log=lambda *_: None)
    with pytest.raises(ValueError, match="cách chấm khác"):
        run_paraphrase("thu", qs, gen, tmp_path, protocol={"model": "hai", "prompt": prompt_id()}, log=lambda *_: None)
    with pytest.raises(ValueError, match="trùng"):
        run_paraphrase("khac", qs + qs[:1], gen, tmp_path, log=lambda *_: None)


def test_text_is_recomputed_from_raw_when_reading_old_files(tmp_path):
    """Tệp tạo bằng bản làm sạch cũ (text còn nguyên bốn dòng phương án): đọc lại vẫn ra đề bài mới."""
    q = _q(GOC, options=OPTS, qid="q00")
    raw = " " + _echo() + "\n"
    old = {"id": "q00", "fingerprint": question_fingerprint(q), "raw": raw, "text": _echo(), "n_new_tokens": 50,
           "hit_limit": False, "seconds": 1.0}
    (tmp_path / "cu.jsonl").write_text(json.dumps(old, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_paraphrases("cu", [q], tmp_path)["q00"]["text"] == TOT
    gen = FakeGenerator()
    records, state = run_paraphrase("cu", [q], gen, tmp_path, log=lambda *_: None)      # không sinh lại
    assert gen.calls == [] and state["complete"] and records[0]["text"] == TOT and records[0]["raw"] == raw
    assert check_all([q], {"q00": records[0]})["q00"]["ok"]


def test_run_strips_echoed_options_for_new_records(tmp_path):
    q = _q(GOC, options=OPTS, qid="q00")
    records, _ = run_paraphrase("moi", [q], lambda prompt: " " + _echo() + "\n", tmp_path, log=lambda *_: None)
    assert records[0]["text"] == TOT and records[0]["raw"].count("\n") == 5
    assert json.loads((tmp_path / "moi.jsonl").read_text(encoding="utf-8"))["text"] == TOT


def test_run_uses_the_requested_prompt_version(tmp_path):
    q = _q(GOC, options=OPTS, qid="q00")
    seen = []

    def gen(prompt):
        seen.append(prompt)
        return TOT

    run_paraphrase("moi", [q], gen, tmp_path, log=lambda *_: None)                      # mặc định: v2
    run_paraphrase("cu", [q], gen, tmp_path, log=lambda *_: None, prompt_version="v1")
    assert seen == [build_prompt(q, "v2"), build_prompt(q, "v1")]
    assert OPTS[0] not in seen[0] and OPTS[0] in seen[1]


def test_run_accepts_plain_string_output(tmp_path):
    records, _ = run_paraphrase("thu", _questions(1), lambda prompt: "  Câu mới hoàn toàn khác?  ", tmp_path,
                                log=lambda *_: None)
    assert records[0]["text"] == "Câu mới hoàn toàn khác?" and records[0]["n_new_tokens"] is None


# Bản sao an toàn: Colab chỉ đẩy một tệp lên Drive khi tệp được đóng và để yên, mà tệp bản ghi thì được
# mở ghi tiếp ngay ở đợt sau. Phiên bị ngắt thì trên Drive có thể chỉ còn bản sao.

def test_run_keeps_a_backup_identical_to_the_records_file(tmp_path):
    qs, gen = _questions(6), FakeGenerator()
    for k in (2, 4, 6):                                                                 # ba đợt như trong notebook 15
        run_paraphrase("thu", qs[:k], gen, tmp_path, log=lambda *_: None)
        assert (tmp_path / "thu__ban_sao.jsonl").read_bytes() == (tmp_path / "thu.jsonl").read_bytes()
        assert (tmp_path / "thu.jsonl").read_text(encoding="utf-8").count("\n") == k
    assert sorted(p.name for p in tmp_path.iterdir()) == ["thu.jsonl", "thu__ban_sao.jsonl", "thu__trang_thai.json"]


@pytest.mark.parametrize("con_lai", [None, 0, 1, 3])
def test_run_restores_the_records_file_from_the_backup(tmp_path, con_lai):
    """Phiên bị ngắt: tệp bản ghi trên Drive không có (None) hoặc chỉ có `con_lai` dòng đầu, bản sao có đủ 4 câu."""
    qs, gen = _questions(6), FakeGenerator()
    run_paraphrase("thu", qs[:4], gen, tmp_path, log=lambda *_: None)
    main, backup = tmp_path / "thu.jsonl", tmp_path / "thu__ban_sao.jsonl"
    full = main.read_text(encoding="utf-8")
    if con_lai is None:
        main.unlink()
    else:
        main.write_text("".join(full.splitlines(keepends=True)[:con_lai]), encoding="utf-8")
    assert set(load_paraphrases("thu", qs, tmp_path)) == {q.id for q in qs[:4]}         # đọc được ngay từ bản sao
    logs = []
    records, state = run_paraphrase("thu", qs, gen, tmp_path, log=logs.append)
    assert len(gen.calls) == 6 and len(records) == 6 and state["complete"]              # chỉ tạo thêm 2 câu còn thiếu
    assert any("bản sao" in m and str(4 - (con_lai or 0)) in m for m in logs)
    assert main.read_text(encoding="utf-8").startswith(full) and backup.read_bytes() == main.read_bytes()


def test_backup_is_not_used_when_the_records_file_is_ahead(tmp_path):
    """Bấm dừng giữa đợt trong cùng một máy: tệp bản ghi có nhiều hơn bản sao cũ thì giữ tệp bản ghi."""
    qs, gen = _questions(5), FakeGenerator()
    run_paraphrase("thu", qs[:2], gen, tmp_path, log=lambda *_: None)
    old_backup = (tmp_path / "thu__ban_sao.jsonl").read_bytes()
    run_paraphrase("thu", qs[:4], gen, tmp_path, log=lambda *_: None)
    (tmp_path / "thu__ban_sao.jsonl").write_bytes(old_backup)                           # bản sao của hai đợt trước
    assert set(load_paraphrases("thu", qs, tmp_path)) == {q.id for q in qs[:4]}
    logs = []
    records, _ = run_paraphrase("thu", qs, gen, tmp_path, log=logs.append)
    assert len(gen.calls) == 5 and len(records) == 5 and not any("bản sao" in m for m in logs)
    assert (tmp_path / "thu__ban_sao.jsonl").read_bytes() == (tmp_path / "thu.jsonl").read_bytes()


def test_backup_is_written_when_generation_is_interrupted(tmp_path):
    qs, gen = _questions(5), FakeGenerator()

    def stops_at_third(prompt):
        if len(gen.calls) == 2:
            raise KeyboardInterrupt                                                     # người dùng bấm dừng ô đang chạy
        return gen(prompt)

    with pytest.raises(KeyboardInterrupt):
        run_paraphrase("thu", qs, stops_at_third, tmp_path, log=lambda *_: None)
    main, backup = tmp_path / "thu.jsonl", tmp_path / "thu__ban_sao.jsonl"
    assert main.read_text(encoding="utf-8").count("\n") == 2 and backup.read_bytes() == main.read_bytes()
    main.unlink()                                                                       # máy ảo mất trước khi tệp chính lên Drive
    records, state = run_paraphrase("thu", qs, gen, tmp_path, log=lambda *_: None)
    assert len(gen.calls) == 5 and len(records) == 5 and state["complete"]              # hai câu đã làm không phải làm lại


def test_backup_follows_when_stale_records_are_dropped(tmp_path):
    """Hai câu gốc đổi nội dung, lượt làm lại bị ngắt sau câu đầu: bản sao phải đi theo tệp bản ghi, để lần
    sau không lấy lại biến thể cũ rồi làm lại cả câu vừa làm."""
    qs, gen = _questions(4), FakeGenerator()
    run_paraphrase("thu", qs, gen, tmp_path, log=lambda *_: None)
    for i in (1, 3):
        qs[i] = _q(f"Trong giai đoạn {1950 + i} của lịch sử Việt Nam hiện đại, sự kiện nào sau đây đã diễn ra đầu tiên?",
                   qid=f"q{i:02d}")

    def stops_at_sixth(prompt):
        if len(gen.calls) == 5:
            raise KeyboardInterrupt
        return gen(prompt)

    with pytest.raises(KeyboardInterrupt):
        run_paraphrase("thu", qs, stops_at_sixth, tmp_path, log=lambda *_: None)
    main, backup = tmp_path / "thu.jsonl", tmp_path / "thu__ban_sao.jsonl"
    assert backup.read_bytes() == main.read_bytes()
    assert [json.loads(x)["id"] for x in main.read_text(encoding="utf-8").splitlines()] == ["q00", "q02", "q01"]
    logs = []
    records, state = run_paraphrase("thu", qs, gen, tmp_path, log=logs.append)
    assert len(gen.calls) == 6 and state["complete"] and not any("bản sao" in m for m in logs)
    assert "1951" in records[1]["text"] and "1953" in records[3]["text"]


def test_check_summary():
    qs = _questions(4)
    recs = {"q00": {"text": qs[0].question, "hit_limit": False},                        # không đổi
            "q01": {"text": "Sự kiện nào dưới đây diễn ra đầu tiên trong giai đoạn 1901 của lịch sử thế giới hiện đại?",
                    "hit_limit": False},
            "q02": {"text": "", "hit_limit": False},                                    # rỗng
            "q03": {"text": "Sự kiện nào dưới đây diễn ra đầu tiên trong giai đoạn 1903 của lịch sử thế giới hiện đại?",
                    "hit_limit": True}}                                                 # bị cắt cụt
    s = check_summary(check_all(qs, recs))
    assert (s["n"], s["n_ok"], s["ok_rate"]) == (4, 1, 0.25)
    assert s["reasons"] == {"rỗng": 1, "không đổi": 1, "bị cắt cụt": 1}
    assert 0 < s["median_similarity_ok"] < 0.9 and s["ending_changed_ok"] == 0
    assert check_summary({}) == {"n": 0, "n_ok": 0, "ok_rate": None, "reasons": {}, "median_similarity_ok": None,
                                 "ending_changed_ok": 0}


# --------------------------------------------------------------------------------------
# 6. Phiếu soát mù và quy tắc chọn mô hình sinh
# --------------------------------------------------------------------------------------

def _row(stt, votes, notes=("", "", "")):
    row = {"stt": str(stt)}
    for sv, v, g in zip(REVIEWERS, votes, notes):
        row[f"hop_le_{sv}"], row[f"ghi_chu_{sv}"] = v, g
    return row


def test_review_votes_reads_and_rejects_unfinished_sheets():
    rows = [_row(1, ("1", "1", "0")), _row(2, (" 0 ", 1, "1"))]
    assert review_votes(rows) == [(1, 1, 0), (0, 1, 1)]
    for bad in ("", "x", "2", "1.0"):                                   # ô trống, chữ, số khác 0/1, số thực
        with pytest.raises(ValueError, match=r"1 dòng \(stt\): 7"):
            review_votes(rows + [_row(7, ("1", bad, "1"))])


def test_fleiss_kappa_on_a_worked_example():
    # Bảng ví dụ tính tay quen thuộc cho kappa của Fleiss: 10 đối tượng, 14 người chấm, 5 nhãn; mỗi dòng là
    # số người chọn từng nhãn. Kết quả tính tay: P̄ = 0,378, P_e = 0,213, kappa = 0,210.
    table = [(0, 0, 0, 0, 14), (0, 2, 6, 4, 2), (0, 0, 3, 5, 6), (0, 3, 9, 2, 0), (2, 2, 8, 1, 1),
             (7, 7, 0, 0, 0), (3, 2, 6, 3, 0), (2, 5, 3, 2, 2), (6, 5, 2, 1, 0), (0, 2, 2, 3, 7)]
    votes = [[label for label, count in enumerate(row) for _ in range(count)] for row in table]
    r = fleiss_kappa(votes)
    assert (r["n"], r["k"]) == (10, 14)
    assert r["observed"] == pytest.approx(0.378, abs=5e-4) and r["expected"] == pytest.approx(0.213, abs=5e-4)
    assert r["kappa"] == pytest.approx(0.210, abs=5e-4)


def test_fleiss_kappa_observed_is_the_share_of_agreeing_pairs():
    rng = random.Random(12)
    votes = [tuple(rng.choice("ab") for _ in range(3)) for _ in range(40)]
    pairs = [x == y for v in votes for x, y in itertools.combinations(v, 2)]
    r = fleiss_kappa(votes)
    assert r["observed"] == pytest.approx(sum(pairs) / len(pairs))
    share = sum(x == "a" for v in votes for x in v) / 120
    assert r["expected"] == pytest.approx(share ** 2 + (1 - share) ** 2)
    assert fleiss_kappa([v[::-1] for v in votes])["kappa"] == pytest.approx(r["kappa"])     # không phụ thuộc thứ tự người chấm


def test_fleiss_kappa_edge_cases():
    assert fleiss_kappa([(1, 1, 1), (0, 0, 0)])["kappa"] == pytest.approx(1.0)
    assert fleiss_kappa([(0, 1), (1, 0)])["kappa"] == pytest.approx(-1.0)                  # luôn trái nhau
    assert math.isnan(fleiss_kappa([(1, 1, 1), (1, 1, 1)])["kappa"])                        # chỉ có một nhãn
    for bad in ([], [(1, 1), (1,)], [(1,)]):
        with pytest.raises(ValueError):
            fleiss_kappa(bad)


def test_reviewer_agreement_and_shared_notes():
    rows = [_row(1, "111"), _row(2, "000", ("mất dữ kiện", "Đổi  đại lượng.", "đổi đại lượng.")),
            _row(3, "101", ("", "lệch nghĩa", "")), _row(4, "011", ("khác", "", ""))]
    a = reviewer_agreement(review_votes(rows))
    assert a["n"] == 4 and a["unanimous"] == 0.5
    assert a["pairs"] == {"SV1-SV2": 0.5, "SV1-SV3": 0.75, "SV2-SV3": 0.75}
    assert a["valid_rate"] == {"SV1": 0.5, "SV2": 0.5, "SV3": 0.75}
    assert a["fleiss"]["n"] == 4 and a["fleiss"]["k"] == 3
    s = shared_notes(rows)
    assert s["SV2-SV3"] == {"both": 1, "identical": 1, "rows": ["2"]}       # trùng sau khi bỏ khoảng trắng thừa, hoa thường
    assert s["SV1-SV2"] == {"both": 1, "identical": 0, "rows": []}
    assert s["SV1-SV3"] == {"both": 1, "identical": 0, "rows": []}


def _checks(ok_sims, bad=0):
    """{id: kết quả kiểm giả}: các biến thể đạt với độ giống cho trước, cộng `bad` biến thể không đạt."""
    out = {f"ok{n:02d}": {"ok": True, "reasons": [], "similarity": s, "ending_changed": False}
           for n, s in enumerate(ok_sims)}
    out.update({f"bad{n:02d}": {"ok": False, "reasons": ["không đổi"], "similarity": 1.0, "ending_changed": False}
                for n in range(bad)})
    return out


def test_review_generator_counts():
    checks = _checks([0.5, 0.7, 0.6, 0.8], bad=3)
    votes = {"ok00": (1, 1, 1), "ok01": (1, 1, 0), "ok02": (0, 0, 1), "ok03": (0, 0, 0), "bad00": (1, 1, 1)}
    r = review_generator(checks, votes, n_pilot=10)
    assert (r["n_pilot"], r["n_sheet"], r["n_auto"], r["n_valid"]) == (10, 5, 4, 2)
    assert r["usable_rate"] == 0.2 and r["valid_rate"] == 0.5
    assert r["median_similarity"] == pytest.approx(0.65)
    assert r["invalid_ids"] == ["ok02", "ok03"]
    assert r["dropped_ids"] == ["bad00"]                    # có trong phiếu, được chấm hợp lệ, nhưng không còn đạt kiểm: không tính
    assert review_generator(checks, votes, 10, min_votes=3)["n_valid"] == 1


def test_review_generator_refuses_unreviewed_or_foreign_rows():
    checks = _checks([0.5, 0.6])
    with pytest.raises(ValueError, match="không có trong phiếu"):
        review_generator(checks, {"ok00": (1, 1, 1)}, 10)                # ok01 đạt kiểm mà chưa ai soát
    with pytest.raises(ValueError, match="không thuộc lượt"):
        review_generator(checks, {"ok00": (1, 1, 1), "ok01": (1, 1, 1), "la": (1, 1, 1)}, 10)
    with pytest.raises(ValueError):
        review_generator(checks, {"ok00": (1, 1, 1), "ok01": (1, 1, 1)}, 0)
    r = review_generator(_checks([], bad=2), {}, 10)
    assert r["n_auto"] == 0 and r["usable_rate"] == 0 and r["valid_rate"] is None and r["median_similarity"] is None


def _stat(n_valid, n_auto, sim, n_pilot=100):
    return {"n_pilot": n_pilot, "n_auto": n_auto, "n_valid": n_valid, "median_similarity": sim}


def test_select_generator_original_rule():
    r = select_generator({"X": _stat(45, 50, 0.8), "Y": _stat(36, 40, 0.6)})           # X hơn hẳn và đạt ngưỡng
    assert r["chosen"] == "X" and r["tied"] == ["X"] and r["passes"] == {"X": True, "Y": True}
    r = select_generator({"X": _stat(45, 50, 0.8), "Y": _stat(41, 45, 0.6)})           # chênh 4 điểm: chọn bên đổi câu chữ nhiều hơn
    assert r["tied"] == ["X", "Y"] and r["chosen"] == "Y"
    r = select_generator({"X": _stat(45, 50, 0.8), "Y": _stat(40, 44, 0.6)})           # chênh ĐÚNG 5 điểm: không coi là ngang
    assert r["tied"] == ["X"] and r["chosen"] == "X"
    assert select_generator({"X": _stat(27, 30, 0.8)})["chosen"] == "X"                 # đúng 90% là đạt
    r = select_generator({"X": _stat(26, 30, 0.8)})
    assert r["chosen"] is None and r["candidate"] == "X" and r["passes"] == {"X": False}
    with pytest.raises(ValueError):
        select_generator({})


def test_select_generator_threshold_first_differs_only_when_the_candidate_fails():
    stats = {"X": _stat(44, 55, 0.8), "Y": _stat(36, 38, 0.6)}          # X dùng được nhiều hơn nhưng chỉ 80% hợp lệ
    goc, bo_sung = select_generator(stats), select_generator(stats, threshold_first=True)
    assert goc["candidate"] == "X" and goc["chosen"] is None
    assert bo_sung["candidate"] == "Y" and bo_sung["chosen"] == "Y"
    assert goc["passes"] == bo_sung["passes"] == {"X": False, "Y": True}
    stats = {"X": _stat(40, 50, 0.8), "Y": _stat(30, 40, 0.6)}          # không mô hình nào đạt: cả hai bản đều không chọn
    assert select_generator(stats)["chosen"] is None
    r = select_generator(stats, threshold_first=True)
    assert r["chosen"] is None and r["candidate"] is None and r["tied"] == []
    stats = {"X": _stat(45, 50, 0.8), "Y": _stat(36, 40, 0.6)}          # cả hai đạt: hai bản cho cùng kết quả
    assert select_generator(stats)["chosen"] == select_generator(stats, threshold_first=True)["chosen"] == "X"
    assert select_generator({"X": _stat(0, 0, None)})["chosen"] is None  # không biến thể nào qua kiểm tự động


# --------------------------------------------------------------------------------------
# 7. Bước 2: tập chính, câu biến thể để chấm, mẫu soát mới, đối chứng chấm lại
# --------------------------------------------------------------------------------------

def _bo_cau(n=60):
    # Câu số chia hết cho 5 là Tiếng Anh (không đủ điều kiện), còn lại đủ điều kiện
    return [_q(f"Câu hỏi số {i} của bộ thử nghiệm hỏi về sự kiện lịch sử nào sau đây?", qid=f"q{i:03d}",
               subject="Tiếng Anh" if i % 5 == 0 else "Lịch sử") for i in range(n)]


def test_split_pilot_main_follows_the_fixed_order_and_keeps_only_eligible_questions():
    qs = _bo_cau()
    pilot, main = split_pilot_main(qs, n_pilot=20, seed=12)
    order = fixed_order(qs, seed=12)
    assert [q.id for q in pilot] == [q.id for q in order[:20] if not eligibility(q)]
    assert [q.id for q in main] == [q.id for q in order[20:] if not eligibility(q)]
    assert not {q.id for q in pilot} & {q.id for q in main}
    assert len(pilot) + len(main) == sum(not eligibility(q) for q in qs) == 48
    # Không phụ thuộc thứ tự đưa vào
    xao = list(qs)
    random.Random(3).shuffle(xao)
    assert [[q.id for q in part] for part in split_pilot_main(xao, 20, 12)] == [[q.id for q in pilot], [q.id for q in main]]
    assert split_pilot_main(qs, n_pilot=0)[0] == [] and len(split_pilot_main(qs, n_pilot=0)[1]) == 48


def test_split_pilot_main_on_the_real_data_matches_the_pilot_of_notebook_13():
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "eval_main.jsonl"
    if not path.exists():
        pytest.skip("không có data/processed/eval_main.jsonl")
    qs = load_jsonl(path)
    pilot, main = split_pilot_main(qs)
    assert len(pilot) + len(main) == sum(not eligibility(q) for q in qs)
    assert [q.id for q in pilot] == [q.id for q in fixed_order(qs, seed=12)[:100] if not eligibility(q)]
    if len(qs) == 5713:                                      # bộ 2017–2023 hiện hành
        assert (len(pilot), len(main)) == (75, 4474)


def test_variant_questions_keeps_order_and_only_checked_variants():
    qs = [_q(GOC, qid="a"), _q(GOC, qid="b"), _q(GOC, qid="c"), _q(GOC, qid="d")]
    records = {"a": {"text": TOT, "hit_limit": False}, "c": {"text": " " + GOC, "hit_limit": False},
               "d": {"text": TOT + " ", "hit_limit": False}}                     # b chưa có biến thể
    checks = check_all(qs, records)
    assert [checks[i]["ok"] for i in ("a", "c", "d")] == [True, False, True]
    out = variant_questions(qs, records, checks)
    assert [v.id for v in out] == ["a", "d"] and all(v.question == TOT for v in out)
    assert all(v.options == q.options and v.answer == q.answer and v.subject == q.subject for v, q in zip(out, (qs[0], qs[3])))
    assert question_fingerprint(out[0]) != question_fingerprint(qs[0])              # lượt chấm biến thể không trùng dấu vân tay câu gốc
    assert [v.id for v in variant_questions(qs, records)] == ["a", "c", "d"]       # không đưa checks: mọi biến thể đã có
    assert variant_questions(qs, {}, {}) == []
    with pytest.raises(ValueError, match="chưa có kết quả kiểm"):
        variant_questions(qs, records, {"a": checks["a"]})


def test_review_sample_is_reproducible_nested_and_order_free():
    ids = [f"q{i:03d}" for i in range(50)]
    a = review_sample(ids, 10, seed=12)
    assert len(a) == len(set(a)) == 10 and set(a) <= set(ids)
    assert a == review_sample(list(reversed(ids)) + ids[:5], 10, seed=12)      # chỉ phụ thuộc tập id
    assert review_sample(ids, 20, seed=12)[:10] == a                            # mẫu lớn chứa mẫu nhỏ ở đầu
    assert review_sample(ids, 10, seed=13) != a
    assert sorted(review_sample(ids, 500)) == ids and review_sample(ids, 0) == [] and review_sample([], 5) == []
    with pytest.raises(ValueError):
        review_sample(ids, -1)
    # Mỗi id được rút với tần suất gần bằng nhau qua nhiều seed (kiểm thô rằng mẫu không thiên về đầu danh sách)
    dem = {i: 0 for i in ids}
    for seed in range(400):
        for i in review_sample(ids, 10, seed=seed):
            dem[i] += 1
    assert 40 <= min(dem.values()) and max(dem.values()) <= 125                 # kỳ vọng 80 lần mỗi id


def test_reviewer_order_is_a_permutation_that_differs_between_reviewers():
    orders = {r: reviewer_order(100, r) for r in REVIEWERS}
    assert all(sorted(o) == list(range(100)) for o in orders.values())
    assert orders["SV1"] != orders["SV2"] != orders["SV3"] != orders["SV1"]
    assert reviewer_order(100, "SV1") == orders["SV1"] and reviewer_order(100, "SV1", seed=13) != orders["SV1"]
    assert reviewer_order(0, "SV1") == [] and reviewer_order(1, "SV2") == [0]


def _phieu_rieng(n=6):
    goc = [{"stt": str(i + 1), "id": f"q{i}", "mon": "Lịch sử", "de_bai_goc": f"gốc {i}", "de_bai_moi": f"mới {i}",
            "A": "a", "B": "b", "C": "c", "D": "d", "dap_an": "B", "hop_le": "", "ghi_chu": ""} for i in range(n)]
    sheets = {}
    for j, r in enumerate(REVIEWERS):
        rows = [dict(goc[k]) for k in reviewer_order(n, r)]
        for row in rows:
            row["hop_le"] = "0" if (int(row["stt"]) + j) % 4 == 0 else "1"
            row["ghi_chu"] = f"{r} chê dòng {row['stt']}" if row["hop_le"] == "0" else ""
        sheets[r] = rows
    return sheets


def test_merge_reviewer_sheets_rebuilds_the_common_sheet():
    sheets = _phieu_rieng()
    merged = merge_reviewer_sheets(sheets)
    assert [row["stt"] for row in merged] == ["1", "2", "3", "4", "5", "6"]
    assert all(row[c] == {"id": f"q{int(row['stt']) - 1}", "dap_an": "B"}.get(c, row[c]) for row in merged for c in SHEET_CONTENT)
    assert [row["id"] for row in merged] == [f"q{i}" for i in range(6)]
    votes = review_votes(merged)                                  # đúng dạng mà các hàm của phần 5 đọc
    assert votes == [tuple(0 if (stt + j) % 4 == 0 else 1 for j in range(3)) for stt in range(1, 7)]
    assert merged[3]["ghi_chu_SV1"] == "SV1 chê dòng 4" and merged[3]["ghi_chu_SV2"] == ""
    assert shared_notes(merged)["SV1-SV2"]["identical"] == 0
    # stt được xếp theo số, không theo chữ ("10" đứng sau "9")
    assert [row["stt"] for row in merge_reviewer_sheets(_phieu_rieng(12))] == [str(i) for i in range(1, 13)]


def test_merge_reviewer_sheets_refuses_inconsistent_sheets():
    sheets = _phieu_rieng()
    with pytest.raises(ValueError, match="Thiếu phiếu"):
        merge_reviewer_sheets({r: sheets[r] for r in REVIEWERS[:2]})
    thieu = dict(sheets, SV2=sheets["SV2"][:-1])
    with pytest.raises(ValueError, match="không cùng tập stt"):
        merge_reviewer_sheets(thieu)
    trung = dict(sheets, SV3=sheets["SV3"] + [dict(sheets["SV3"][0])])
    with pytest.raises(ValueError, match="stt bị trùng"):
        merge_reviewer_sheets(trung)
    sua = dict(sheets, SV2=[dict(row, de_bai_moi=row["de_bai_moi"] + " (đã sửa)") if row["stt"] == "3" else row
                            for row in sheets["SV2"]])
    with pytest.raises(ValueError, match="stt 3.*de_bai_moi"):
        merge_reviewer_sheets(sua)
    # Ô chấm còn trống thì gộp được, nhưng review_votes từ chối
    do = dict(sheets, SV1=[dict(row, hop_le="") if row["stt"] == "2" else row for row in sheets["SV1"]])
    with pytest.raises(ValueError, match="stt.*2"):
        review_votes(merge_reviewer_sheets(do))


class _BoChamCoDinh:
    """Bộ chấm giả: log-xác suất tất định theo prompt; `lech` cộng thêm vào chữ cái A của các prompt được chọn."""

    def __init__(self, lech=0.0, chon=lambda prompt: True):
        self.lech, self.chon = lech, chon

    def score(self, prompt):
        rng = random.Random(prompt)
        logp = [math.log(0.05 + 0.2 * rng.random()) for _ in range(4)]
        if self.chon(prompt):
            logp[0] += self.lech
        return logp


def test_score_drift_is_zero_for_an_identical_rescore_and_counts_changes():
    qs = _bo_cau(12)
    perms = make_permutations("cyclic")
    cu = [score_question(q, perm, _BoChamCoDinh()) for q in qs for perm in perms]
    moi = [score_question(q, perm, _BoChamCoDinh()) for q in qs[:5] for perm in perms]
    d = score_drift(cu, moi)
    assert (d["n"], d["n_missing"], d["n_pred_changed"], d["n_correct_changed"]) == (20, 0, 0, 0)
    assert d["max_abs_p"] == 0 and d["mean_abs_p"] == 0 and d["max_abs_mass"] == 0 and d["ids_pred_changed"] == []
    # Lệch rất nhỏ ở mọi lượt: xác suất đổi, lựa chọn không đổi
    nhe = [score_question(q, perm, _BoChamCoDinh(lech=1e-6)) for q in qs[:5] for perm in perms]
    d = score_drift(cu, nhe)
    assert 0 < d["max_abs_p"] < 1e-5 and 0 < d["mean_abs_p"] <= d["max_abs_p"] and d["n_pred_changed"] == 0
    # Đẩy mạnh chữ cái A ở riêng câu q003: mọi lượt của câu đó chọn A
    manh = [score_question(q, perm, _BoChamCoDinh(lech=20.0, chon=lambda p: "số 3 của" in p)) for q in qs[:5] for perm in perms]
    d = score_drift(cu, manh)
    doi = sum(r["pred_pos"] != 0 for r in cu if r["id"] == "q003")            # số lượt của q003 vốn không chọn A
    assert d["n_pred_changed"] == doi > 0 and d["ids_pred_changed"] == ["q003"] and d["max_abs_p"] > 0.5
    assert d["n_correct_changed"] >= 1
    # Lượt không có trong lượt chấm cũ được đếm riêng, không so
    la = [score_question(_q(GOC, qid="la"), perms[0], _BoChamCoDinh())]
    d = score_drift(cu, moi + la)
    assert (d["n"], d["n_missing"]) == (20, 1)
    assert score_drift(cu, [])["mean_abs_p"] is None


def test_score_drift_refuses_a_different_answer_key():
    q = _q(GOC, qid="a", answer=1)
    perm = make_permutations("cyclic")[0]
    cu = [score_question(q, perm, _BoChamCoDinh())]
    moi = [score_question(_q(GOC, qid="a", answer=2), perm, _BoChamCoDinh())]
    with pytest.raises(ValueError, match="đáp án đúng khác nhau"):
        score_drift(cu, moi)
