"""D2(b) – Biến thể DIỄN ĐẠT LẠI của đề bài, để phát hiện ghi nhớ gắn với câu chữ.

Ý tưởng. Mô hình đã thuộc một câu hỏi theo câu chữ (gặp nguyên văn trong dữ liệu huấn luyện) sẽ làm
kém đi khi đề bài được nói lại bằng lời khác mà nghĩa không đổi; mô hình hiểu nội dung thì không. Vậy
chấm cùng một câu ở hai dạng (nguyên văn và diễn đạt lại) rồi so ghép cặp theo câu.

Khó khăn. Độ chính xác cũng tụt nếu bản diễn đạt lại bị SAI: đổi nghĩa, mất dữ kiện, lộ đáp án, hoặc
không còn khớp với bốn phương án. Vì vậy tệp này lo ba việc, đều không cần GPU:

  1. Chọn câu ĐỦ ĐIỀU KIỆN để diễn đạt lại (`eligibility`): bỏ câu ngoại ngữ, câu nhiều đoạn, câu có
     chỗ trống, câu quá ngắn/quá dài, câu gần như chỉ có công thức.
  2. Dựng lời yêu cầu cho mô hình sinh (`build_prompt`) và rút đề bài mới ra khỏi câu trả lời
     (`extract_variant`: làm sạch, rồi bỏ phần mô hình chép lại nguyên văn bốn phương án).
  3. KIỂM TỰ ĐỘNG từng biến thể (`check_paraphrase`): mọi công thức giữa hai dấu $ và mọi con số phải
     còn nguyên; từ phủ định không được thêm hay mất; không chép phương án; giữ dạng câu, và câu bỏ lửng
     phải giữ nguyên từ cuối cùng; phải khác bản gốc đủ nhiều nhưng không dài/ngắn bất thường.

Kiểm tự động chỉ bắt được lỗi hình thức. Việc "nghĩa có giữ nguyên không" vẫn cần người soát một mẫu;
tỉ lệ biến thể hỏng ước lượng từ mẫu đó phải được báo cùng kết quả. Phần 5 của tệp đọc phiếu soát mù
đã chấm (`review_votes`), đo mức đồng thuận giữa những người chấm (`fleiss_kappa`,
`reviewer_agreement`, `shared_notes`) và áp quy tắc chọn mô hình sinh đã chốt trước
(`review_generator`, `select_generator`). Phần 6 phục vụ bước 2 (tạo và chấm cả bộ biến thể): tách tập thử
với tập chính (`split_pilot_main`), dựng các câu biến thể để chấm (`variant_questions`), lấy mẫu soát mới và
chia phiếu riêng cho từng người chấm (`review_sample`, `reviewer_order`, `merge_reviewer_sheets`), và so một
lượt chấm lại với lượt chấm đã lưu (`score_drift`).

Chỉ PHẦN ĐỀ BÀI được viết lại. Bốn phương án giữ nguyên (thứ tự phương án đã được xử lý ở D2a).

Việc gọi mô hình thật nằm ở src/eval/hf_generate.py. Tệp sinh ra chứa nội dung đề nên đặt trong
data/processed/ (không đưa lên Git), không đặt trong results/.
"""

from __future__ import annotations

import dataclasses
import difflib
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional, Sequence

from src.eval.mcq import LETTERS, MCQ, read_records
from src.eval.run import _check_protocol, _now, _read_json, _write_json_atomic, fixed_order, question_fingerprint

# --------------------------------------------------------------------------------------
# 1. Câu nào đủ điều kiện để diễn đạt lại
# --------------------------------------------------------------------------------------

EXCLUDED_SUBJECTS = ("Tiếng Anh",)      # đề ngoại ngữ kiểm tra chính câu chữ: viết lại là đổi câu hỏi
MIN_CHARS = 30
MAX_CHARS = 400
MIN_PROSE_CHARS = 20                    # phần chữ nằm ngoài công thức phải dài ít nhất chừng này

_MATH = re.compile(r"\$\$.+?\$\$|\$[^$]+\$", re.S)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_BLANK = re.compile(r"_{2,}|\.{4,}|…")
_QUOTED = re.compile(r"“([^”]+)”|\"([^\"]+)\"")
_SPACE = re.compile(r"\s+")


def math_spans(text: str) -> list:
    """Các đoạn công thức đặt giữa hai dấu $ (kể cả $$…$$), bỏ mọi khoảng trắng bên trong để so."""
    return [_SPACE.sub("", m.group(0)) for m in _MATH.finditer(text)]


def prose(text: str) -> str:
    """Phần chữ của đề bài: thay mỗi công thức bằng một dấu cách."""
    return _MATH.sub(" ", text)


def numbers_outside_math(text: str) -> list:
    """Các con số viết bằng chữ số nằm NGOÀI công thức (năm, số liệu), giữ nguyên dạng viết."""
    return _NUMBER.findall(prose(text))


def quoted_spans(text: str) -> list:
    """Các đoạn trích đặt trong ngoặc kép (kiểu “…” hoặc "…"), chuẩn hóa khoảng trắng."""
    return [_SPACE.sub(" ", (a or b)).strip() for a, b in _QUOTED.findall(prose(text))]


def eligibility(q: MCQ) -> str:
    """Trả về "" nếu câu đủ điều kiện để diễn đạt lại; nếu không, trả về lý do loại.

    Các điều kiện được chốt TRƯỚC khi xem kết quả, và chỉ dựa vào hình thức của đề bài:
      - không phải môn ngoại ngữ;
      - đề bài là một đoạn liền (không xuống dòng): câu có danh sách phát biểu (a), (b), (c) hay bài
        đọc dễ bị mô hình sinh làm rơi mất ý;
      - không có chỗ trống cần điền;
      - dài từ MIN_CHARS đến MAX_CHARS ký tự;
      - phần chữ ngoài công thức dài ít nhất MIN_PROSE_CHARS ký tự (câu gần như chỉ có công thức thì
        không còn gì để diễn đạt lại).
    """
    text = q.question.strip()
    if q.subject in EXCLUDED_SUBJECTS:
        return "môn ngoại ngữ"
    if "\n" in text:
        return "nhiều đoạn"
    if _BLANK.search(text):
        return "có chỗ trống"
    if len(text) < MIN_CHARS:
        return "quá ngắn"
    if len(text) > MAX_CHARS:
        return "quá dài"
    if len(_SPACE.sub(" ", prose(text)).strip()) < MIN_PROSE_CHARS:
        return "quá ít chữ"
    return ""


def eligibility_summary(questions: Sequence[MCQ]) -> dict:
    """Đếm số câu đủ điều kiện và số câu bị loại theo từng lý do: {"đủ điều kiện": n, lý do: n, ...}."""
    counts = Counter(eligibility(q) or "đủ điều kiện" for q in questions)
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


# --------------------------------------------------------------------------------------
# 2. Lời yêu cầu và làm sạch câu trả lời
# --------------------------------------------------------------------------------------

ANSWER_PREFIX = "Đề bài mới:"           # viết sẵn ở đầu lượt trả lời để mô hình vào thẳng nội dung

PROMPT_VERSION = "v2"                   # phiên bản lời yêu cầu mặc định; "v1" được giữ để đọc lại lượt thử đầu

# v1 (lượt thử ngày 28/11, mã 9f3e4acb6b65): mô hình sinh được xem bốn phương án. Kết quả: mô hình hay
# chép lại phương án sau đề bài mới, có lúc dựa vào phương án để gợi ý đáp án, và đổi cả đại lượng được hỏi.
_PROMPT_V1 = """Hãy viết lại PHẦN ĐỀ BÀI của câu hỏi trắc nghiệm dưới đây bằng cách diễn đạt khác: đổi cấu trúc câu và đổi từ ngữ thông thường. Yêu cầu:
1. Giữ nguyên hoàn toàn ý nghĩa và mọi dữ kiện: đề bài mới phải có đúng đáp án như đề bài cũ.
2. Chép lại đúng từng ký tự mọi con số, mọi công thức đặt giữa hai dấu $, tên riêng và thuật ngữ chuyên môn. Nếu đề bài cũ hỏi điều KHÔNG đúng hoặc SAI thì đề bài mới cũng phải hỏi như vậy.
3. Bốn phương án bên dưới được giữ nguyên và phải vẫn khớp với đề bài mới. Nếu đề bài cũ là một câu bỏ lửng để phương án điền nốt thì đề bài mới cũng phải đọc liền được với từng phương án.
4. Không giải bài, không gợi ý đáp án, không chép lại các phương án.
Chỉ trả lời bằng MỘT dòng là đề bài mới, không thêm lời dẫn hay giải thích.

Đề bài cũ: {question}
{options}"""

# v2: mô hình sinh KHÔNG được xem phương án (nên không chép lại và không dựa vào chúng được); cấm đổi đại
# lượng, thuật ngữ, chiều hỏi; bắt giữ dạng câu để đề bài mới vẫn khớp với các phương án cũ; có bốn ví dụ
# mẫu. Các ví dụ là câu TỰ ĐẶT, không lấy từ bộ đề đánh giá (tests/test_paraphrase.py kiểm điều này khi có
# tệp dữ liệu).
PROMPT_V2_EXAMPLES = (
    ("Ở thực vật, quá trình nào sau đây tạo ra khí oxi?",
     "Khí oxi được tạo ra từ quá trình nào sau đây ở thực vật?"),
    ("Trong mặt phẳng tọa độ, khoảng cách từ điểm $M(3;4)$ đến gốc tọa độ bằng",
     "Xét điểm $M(3;4)$ trong mặt phẳng tọa độ, khoảng cách từ gốc tọa độ đến điểm này bằng"),
    ("Phát biểu nào sau đây không đúng khi nói về vai trò của rừng đối với môi trường?",
     "Khi nói về vai trò của rừng đối với môi trường, phát biểu nào sau đây không đúng?"),
    ("Theo quy định của pháp luật, người từ đủ 18 tuổi trở lên có quyền",
     "Pháp luật quy định rằng người từ đủ 18 tuổi trở lên có quyền"),
)

_PROMPT_V2 = """Nhiệm vụ: viết lại ĐỀ BÀI của một câu hỏi trắc nghiệm bằng lời khác mà giữ nguyên hoàn toàn ý nghĩa. Người làm bài sẽ đọc đề bài mới cùng với bốn phương án cũ (bạn không được xem các phương án đó), nên đề bài mới phải hỏi ĐÚNG điều mà đề bài cũ hỏi.

Quy tắc:
1. Đổi cấu trúc câu và từ ngữ thông thường, nhưng KHÔNG đổi đại lượng hay đối tượng được hỏi, KHÔNG đổi thuật ngữ chuyên môn và tên riêng, KHÔNG thêm hay bớt dữ kiện. Ví dụ: "giá trị cực đại" không được đổi thành "giá trị hiệu dụng"; "tích" không được đổi thành "tổng"; "bản chất" không được đổi thành "tính chất".
2. Chép lại đúng từng ký tự mọi con số và mọi đoạn nằm giữa hai dấu $; không tách, không gộp, không thêm đoạn $...$ mới.
3. Giữ nguyên chiều hỏi: đề bài cũ hỏi điều ĐÚNG thì đề bài mới hỏi điều đúng; đề bài cũ hỏi điều SAI hoặc KHÔNG đúng thì đề bài mới cũng hỏi như vậy.
4. Giữ nguyên dạng câu: đề bài cũ kết thúc bằng dấu "?" thì đề bài mới kết thúc bằng dấu "?"; đề bài cũ là câu bỏ lửng (để phương án điền nốt vào cuối câu) thì đề bài mới cũng là câu bỏ lửng, dừng ở đúng chỗ phương án sẽ điền vào và không có dấu "?".
5. Không trả lời câu hỏi, không giải thích, không viết phương án.
Chỉ viết MỘT dòng duy nhất là đề bài mới.

{examples}

Bây giờ đến lượt bạn.
Đề bài cũ: {question}"""


def build_prompt(q: MCQ, version: str = PROMPT_VERSION) -> str:
    """Lời yêu cầu gửi cho mô hình sinh, theo phiên bản `version`.

    "v1": mô hình được xem bốn phương án (không được cho biết đáp án đúng).
    "v2": mô hình chỉ được xem đề bài, kèm bốn ví dụ mẫu tự đặt.
    Ở cả hai phiên bản, đề bài cần viết lại nằm sau nhãn "Đề bài cũ: " CUỐI CÙNG của lời yêu cầu.
    """
    question = q.question.strip()
    if version == "v1":
        options = "\n".join(f"{letter}. {opt}" for letter, opt in zip(LETTERS, q.options))
        return _PROMPT_V1.format(question=question, options=options)
    if version == "v2":
        examples = "\n\n".join(f"Ví dụ {i}\nĐề bài cũ: {old}\nĐề bài mới: {new}"
                               for i, (old, new) in enumerate(PROMPT_V2_EXAMPLES, 1))
        return _PROMPT_V2.format(question=question, examples=examples)
    raise ValueError(f"Không biết phiên bản lời yêu cầu: {version}")


def prompt_id(version: str = PROMPT_VERSION) -> str:
    """Dấu vân tay của lời yêu cầu (kể cả tiền tố trả lời), lấy trên một câu cố định. Sửa lời yêu
    cầu thì giá trị này đổi, và một lượt tạo biến thể cũ không được phép chạy tiếp bằng lời mới.
    Phiên bản "v1" có mã 9f3e4acb6b65 (tên các tệp của lượt thử đầu)."""
    sample = MCQ(id="mau", question="Câu hỏi mẫu là gì?", options=("một", "hai", "ba", "bốn"), answer=0)
    payload = build_prompt(sample, version) + "\n" + ANSWER_PREFIX
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_LABEL = re.compile(
    r"^\s*(?:\*\*)?\s*(?:đề bài(?: mới| viết lại| đã viết lại)?|câu hỏi(?: mới| viết lại| đã viết lại)?|"
    r"viết lại|diễn đạt lại|phần đề bài(?: mới)?)\s*(?:\*\*)?\s*[:：]\s*(?:\*\*)?\s*", re.I)
_QUOTE_PAIRS = (("“", "”"), ('"', '"'), ("'", "'"), ("«", "»"), ("`", "`"))


def clean_output(raw: str) -> str:
    """Làm sạch câu trả lời của mô hình sinh, KHÔNG sửa nội dung:
    bỏ khối suy nghĩ <think>…</think>, hàng rào ```, nhãn mở đầu kiểu "Đề bài mới:", dấu ** in đậm
    bao ngoài và cặp ngoặc kép bao trọn cả câu; gộp khoảng trắng thừa trong từng dòng; bỏ dòng trống.
    Nếu còn nhiều hơn một dòng thì giữ nguyên các dòng (ngăn bằng \\n) để bước kiểm bắt lỗi "nhiều dòng".
    """
    text = _THINK.sub("", raw).replace("```", "").strip()
    lines = [re.sub(r"[ \t ]+", " ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    if not lines:
        return ""
    lines[0] = _LABEL.sub("", lines[0]).strip()
    lines = [ln for ln in lines if ln]
    text = "\n".join(lines)
    changed = True
    while changed and text:
        changed = False
        if len(text) >= 4 and text.startswith("**") and text.endswith("**") and "**" not in text[2:-2]:
            text, changed = text[2:-2].strip(), True
        for left, right in _QUOTE_PAIRS:
            inner = text[len(left):-len(right)]
            if len(text) >= 2 and text.startswith(left) and text.endswith(right) and left not in inner \
                    and right not in inner:
                text, changed = inner.strip(), True
    return text


POSTPROCESS_VERSION = 2                 # 1: chỉ clean_output; 2: thêm strip_echoed_options (sau lượt thử ngày 28/11)
_OPTION_LINE = re.compile(r"^\(?([ABCD])[.):]\s*(.*)$")


def strip_echoed_options(q: MCQ, text: str) -> str:
    """Bỏ phần mô hình CHÉP LẠI NGUYÊN VĂN bốn phương án sau đề bài mới.

    Lượt thử trên các câu thử cho thấy mô hình sinh hay viết đề bài mới ở dòng đầu rồi chép lại
    "A. … B. … C. … D. …" ở bốn dòng sau, dù lời yêu cầu dặn không chép. Phần chép này không mang
    nội dung mới (phương án vốn được giữ nguyên), nên bỏ đi và giữ dòng đầu làm đề bài mới.

    Chỉ bỏ khi phần sau dòng đầu gồm ĐÚNG bốn dòng, theo đúng thứ tự A, B, C, D, và nội dung từng dòng
    trùng nguyên văn với phương án gốc (chỉ bỏ qua khác biệt về khoảng trắng). Nếu mô hình sửa dù chỉ
    một phương án, thêm dòng giải thích, hay đổi thứ tự thì văn bản được giữ nguyên, và bước kiểm sẽ
    loại nó vì "nhiều dòng".
    """
    lines = text.split("\n")
    if len(lines) != 1 + len(LETTERS):
        return text
    for letter, option, line in zip(LETTERS, q.options, lines[1:]):
        m = _OPTION_LINE.match(line.strip())
        if not m or m.group(1) != letter or _SPACE.sub(" ", m.group(2)).strip() != _SPACE.sub(" ", option).strip():
            return text
    return lines[0].strip()


def extract_variant(q: MCQ, raw: str) -> str:
    """Từ câu trả lời thô của mô hình sinh đến đề bài mới: `clean_output` rồi `strip_echoed_options`.
    Đây là hàm tất định của (câu gốc, câu trả lời thô); mọi nơi dùng biến thể đều đi qua hàm này."""
    return strip_echoed_options(q, clean_output(raw))


# --------------------------------------------------------------------------------------
# 3. Kiểm tự động một biến thể
# --------------------------------------------------------------------------------------

MAX_SIMILARITY = 0.9                    # giống bản gốc hơn mức này thì coi như chưa diễn đạt lại
MAX_COPIED_RUN = 0.8                    # một đoạn liền chép nguyên từ bản gốc dài quá chừng này (so với bản gốc) cũng vậy
LENGTH_RATIO = (0.5, 2.0)               # độ dài biến thể / độ dài bản gốc phải nằm trong khoảng này
MIN_OPTION_CHARS = 6                    # phương án ngắn hơn chừng này không dùng để dò "chép phương án"
_NEGATION = re.compile(r"(?<!\w)(?:không|chẳng|chưa|sai|trừ)(?!\w)", re.I)
# Từ ghép chứa "không", "sai", "trừ" nhưng KHÔNG mang nghĩa phủ định: bỏ ra trước khi dò. Thiếu bước này
# thì "Trong không gian Oxyz, mệnh đề nào đúng?" bị coi là đã có phủ định, và một biến thể đổi "đúng"
# thành "sai" lọt qua (đã gặp ở lượt thử ngày 28/11).
_NOT_NEGATION = re.compile(r"(?<!\w)(?:không gian|không khí|không trung|hàng không|không quân|không phận|"
                           r"khoảng không|sai số|phép trừ)(?!\w)", re.I)
# Từ để hỏi: dùng để nhận ra câu bỏ lửng bị viết thành câu hỏi mà không có dấu "?" ("… là gì", "… hiện tượng nào").
_INTERROGATIVE = re.compile(r"(?<!\w)(?:nào|gì|bao nhiêu|mấy)(?!\w)", re.I)
_OPTION_LIST = re.compile(r"(?:^|\s)[ABCD][.)]\s+\S+.*\s[BCD][.)]\s+\S")
_WORD = re.compile(r"\$[^$]+\$|\w+|[^\w\s]", re.S)
_PUNCT = re.compile(r"[^\w\s]")

REASONS = ("rỗng", "nhiều dòng", "không đổi", "gần như không đổi", "độ dài bất thường", "sai công thức",
           "sai con số", "sai trích dẫn", "đổi phủ định", "đổi dạng câu", "đổi đuôi câu", "chép phương án",
           "bị cắt cụt")


def _norm(text: str) -> str:
    return _SPACE.sub(" ", text).strip().lower()


def words(text: str) -> list:
    """Tách đề bài thành dãy đơn vị để so: mỗi công thức là một đơn vị, mỗi từ một đơn vị, mỗi dấu
    câu một đơn vị; chữ thường hóa."""
    return [_SPACE.sub("", w) if w.startswith("$") else w.lower() for w in _WORD.findall(text)]


def similarity(a: str, b: str) -> float:
    """Độ giống nhau theo dãy đơn vị, trong [0, 1]: 2·(số đơn vị khớp theo đúng thứ tự)/(tổng số đơn
    vị của hai câu), tính bằng difflib.SequenceMatcher. 1 là trùng hẳn. Đổi trật tự các vế làm giảm
    giá trị này dù từ ngữ còn nguyên, đúng với mục đích: đo mức câu chữ đã bị thay đổi."""
    wa, wb = words(a), words(b)
    if not wa and not wb:
        return 1.0
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()


def copied_run(original: str, text: str) -> float:
    """Độ dài của đoạn LIỀN dài nhất mà biến thể chép nguyên từ bản gốc, chia cho độ dài bản gốc (theo
    số đơn vị của `words`). Bắt kiểu "viết lại" chỉ thêm lời dẫn vào trước hoặc sau câu cũ: độ giống
    tổng thể có thể tụt xuống dưới ngưỡng nhưng gần như cả câu cũ vẫn nằm nguyên trong câu mới."""
    wa, wb = words(original), words(text)
    if not wa or not wb:
        return 0.0
    m = difflib.SequenceMatcher(None, wa, wb, autojunk=False).find_longest_match(0, len(wa), 0, len(wb))
    return m.size / len(wa)


def has_negation(text: str) -> bool:
    """Phần chữ của đề bài có từ phủ định (không, chẳng, chưa, sai, trừ) hay không. Các từ ghép như
    "không gian", "không khí", "sai số", "phép trừ" không tính."""
    return bool(_NEGATION.search(_NOT_NEGATION.sub(" ", prose(text))))


def has_interrogative(text: str) -> bool:
    """Phần chữ của đề bài có từ để hỏi (nào, gì, bao nhiêu, mấy) hay không."""
    return bool(_INTERROGATIVE.search(prose(text)))


def form_changed(original: str, text: str) -> bool:
    """Biến thể có ĐỔI DẠNG CÂU so với bản gốc hay không. Đổi dạng khi:
      - một bên kết thúc bằng dấu "?" còn bên kia thì không; hoặc
      - bản gốc là câu bỏ lửng không có từ để hỏi, còn biến thể có từ để hỏi (câu bỏ lửng bị viết thành
        câu hỏi nhưng thiếu dấu "?", ví dụ "… dựa trên hiện tượng" thành "… dựa trên hiện tượng nào").
    Trường hợp sau được thêm sau lượt thử thứ hai (28/11), khi một mô hình sinh lách phép so dấu "?" theo
    đúng cách này."""
    original, text = original.strip(), text.strip()
    if original.endswith("?") != text.endswith("?"):
        return True
    return not original.endswith("?") and not has_interrogative(original) and has_interrogative(text)


def tail_word(text: str) -> str:
    """Từ cuối cùng của đề bài: đơn vị cuối của `words`, bỏ qua dấu câu. Một công thức giữa hai dấu $ tính
    là một từ. Trả về chuỗi rỗng nếu đề bài không có từ nào."""
    for unit in reversed(words(text)):
        if not _PUNCT.fullmatch(unit):
            return unit
    return ""


def tail_changed(original: str, text: str) -> bool:
    """Bản gốc là câu BỎ LỬNG (không kết thúc bằng dấu "?") mà biến thể không kết thúc bằng CÙNG một từ.

    Ở câu bỏ lửng, mỗi phương án là phần nối tiếp của đề bài ("… là nội dung quyền được" + "phát triển").
    Mô hình sinh (lời yêu cầu v2) không được xem phương án, nên điều duy nhất bảo đảm phương án còn nối
    được là chỗ nối không bị đổi; lời yêu cầu v2 cũng đã đòi đề bài mới "dừng ở đúng chỗ phương án sẽ
    điền vào". Phép kiểm này chỉ so từ cuối cùng, đúng từng chữ (không phân biệt hoa thường, không có
    danh sách từ đồng nghĩa), nên nó loại cả biến thể đổi "bằng" thành "là": thà loại nhầm còn hơn giữ nhầm.

    Được thêm ngày 28/11, SAU lượt soát mù trên các câu thử: ba biến thể bị cả ba người chấm không hợp lệ
    đều thuộc kiểu này. Vì phép kiểm ra đời sau khi xem phiếu, tỉ lệ hợp lệ tính lại trên chính các câu
    thử đó là số lạc quan; tỉ lệ hỏng phải được đo lại trên một mẫu mới của bộ biến thể chính."""
    original, text = original.strip(), text.strip()
    return not original.endswith("?") and tail_word(original) != tail_word(text)


def check_paraphrase(q: MCQ, text: str, hit_limit: bool = False, max_similarity: float = MAX_SIMILARITY,
                     length_ratio: Sequence[float] = LENGTH_RATIO, max_copied_run: float = MAX_COPIED_RUN,
                     keep_ending: bool = True, keep_tail: bool = True) -> dict:
    """Kiểm tự động một biến thể `text` (đã làm sạch) của câu `q`.

    Trả về dict:
      ok              không có lý do loại nào
      reasons         danh sách lý do loại, theo thứ tự của REASONS
      similarity      độ giống bản gốc
      copied_run      phần của bản gốc bị chép nguyên thành một đoạn liền (xem `copied_run`)
      length_ratio    số ký tự biến thể / số ký tự bản gốc
      ending_changed  biến thể đổi dạng câu so với bản gốc (xem `form_changed`): câu hỏi thành câu bỏ
                      lửng hoặc ngược lại. Là lý do loại "đổi dạng câu" khi keep_ending = True (mặc định).
      tail_changed    bản gốc là câu bỏ lửng mà biến thể kết thúc bằng một từ khác (xem `tail_changed`).
                      Là lý do loại "đổi đuôi câu" khi keep_tail = True (mặc định).

    Lý do loại:
      rỗng                không còn gì sau khi làm sạch
      nhiều dòng          mô hình viết thêm lời giải thích hoặc danh sách
      không đổi           trùng bản gốc (sau khi chuẩn hóa khoảng trắng và hoa thường)
      gần như không đổi   độ giống > max_similarity, hoặc một đoạn liền chép nguyên dài hơn
                          max_copied_run lần bản gốc (chỉ thêm lời dẫn vào câu cũ)
      độ dài bất thường   tỉ lệ độ dài nằm ngoài `length_ratio`
      sai công thức       tập (có lặp) các công thức giữa hai dấu $ khác bản gốc
      sai con số          tập (có lặp) các con số ngoài công thức khác bản gốc
      sai trích dẫn       mất một đoạn trích trong ngoặc kép của bản gốc
      đổi phủ định        bản gốc có từ phủ định mà biến thể không có, hoặc ngược lại
      đổi dạng câu        (khi keep_ending) câu hỏi bị viết thành câu bỏ lửng hoặc ngược lại, kể cả khi
                          biến thể là câu hỏi thiếu dấu "?" (xem `form_changed`). Mô hình sinh (lời yêu cầu v2) không được xem phương án, nên chỉ khi dạng
                          câu được giữ thì mới chắc đề bài mới còn đọc khớp với các phương án cũ; giữ
                          dạng câu cũng tránh lẫn hiệu ứng "đổi dạng câu hỏi" vào phép so gốc với biến thể
      đổi đuôi câu        (khi keep_tail) bản gốc là câu bỏ lửng mà biến thể không kết thúc bằng cùng một
                          từ: chỗ nối giữa đề bài và phương án đã bị đổi (xem `tail_changed`). Đặt
                          keep_tail = False để tính lại theo phép kiểm trước ngày siết (28/11)
      chép phương án      biến thể chứa nguyên văn một phương án (dài từ MIN_OPTION_CHARS ký tự) mà đề
                          bài gốc không chứa, hoặc liệt kê lại "A. … B. …"
      bị cắt cụt          mô hình sinh chạm giới hạn số token (`hit_limit`)
    """
    original = q.question.strip()
    text = text.strip()
    found = set()
    sim = similarity(original, text) if text else 0.0
    run = copied_run(original, text) if text else 0.0
    ratio = len(text) / len(original) if original else 0.0
    if not text:
        found.add("rỗng")
    else:
        if "\n" in text:
            found.add("nhiều dòng")
        if _norm(text) == _norm(original):
            found.add("không đổi")
        elif sim > max_similarity or run > max_copied_run:
            found.add("gần như không đổi")
        if not length_ratio[0] <= ratio <= length_ratio[1]:
            found.add("độ dài bất thường")
        if Counter(math_spans(text)) != Counter(math_spans(original)):
            found.add("sai công thức")
        if Counter(numbers_outside_math(text)) != Counter(numbers_outside_math(original)):
            found.add("sai con số")
        kept = _norm(text)
        if any(_norm(s) not in kept for s in quoted_spans(original)):
            found.add("sai trích dẫn")
        if has_negation(text) != has_negation(original):
            found.add("đổi phủ định")
        base = _norm(original)
        copied = any(len(_norm(o)) >= MIN_OPTION_CHARS and _norm(o) in kept and _norm(o) not in base
                     for o in q.options)
        if copied or _OPTION_LIST.search(text):
            found.add("chép phương án")
    if hit_limit:
        found.add("bị cắt cụt")
    ending_changed = bool(text) and form_changed(original, text)
    if keep_ending and ending_changed:
        found.add("đổi dạng câu")
    tail = bool(text) and tail_changed(original, text)
    if keep_tail and tail:
        found.add("đổi đuôi câu")
    return {"ok": not found, "reasons": [r for r in REASONS if r in found], "similarity": sim,
            "copied_run": run, "length_ratio": ratio, "ending_changed": ending_changed, "tail_changed": tail}


def make_variant(q: MCQ, text: str) -> MCQ:
    """Câu hỏi biến thể: cùng id, cùng phương án và đáp án, chỉ thay đề bài. Giữ id để ghép cặp với
    bản gốc; lượt chấm biến thể phải đặt TÊN LƯỢT KHÁC với lượt chấm bản gốc."""
    return dataclasses.replace(q, question=text.strip())


# --------------------------------------------------------------------------------------
# 4. Lượt tạo biến thể: lưu dần, chạy tiếp được sau khi Colab ngắt phiên
# --------------------------------------------------------------------------------------

def run_paraphrase(name: str, questions: Sequence[MCQ], generate: Callable, out_dir,
                   max_seconds: Optional[float] = None, protocol: Optional[dict] = None,
                   meta: Optional[dict] = None, log_every: int = 20, log: Callable = print,
                   prompt_version: str = PROMPT_VERSION) -> tuple:
    """Tạo biến thể cho `questions` (đúng thứ tự đưa vào) bằng hàm `generate`, trả về (bản ghi, trạng thái).

    `generate(prompt)` trả về chuỗi, hoặc dict có khóa "text" (và tùy ý "n_new_tokens", "hit_limit").
    `prompt_version` chọn lời yêu cầu (xem `build_prompt`); đưa `prompt_id(prompt_version)` vào `protocol`
    và vào tên lượt để hai lời yêu cầu không bao giờ trộn vào một tệp.

    Sinh ba tệp trong `out_dir` (đặt trong data/processed/, vì bản ghi chứa nội dung đề):
        <name>.jsonl              mỗi dòng một câu: id, dấu vân tay của câu gốc, câu trả lời thô `raw`,
                                  đề bài mới `text` (chỉ để tiện xem: khi đọc lại, `text` luôn được
                                  tính lại từ `raw`), số token, có chạm giới hạn không, số giây
        <name>__trang_thai.json   tiến độ và điều kiện chạy của từng phiên
        <name>__ban_sao.jsonl     bản sao an toàn của <name>.jsonl, ghi lại mỗi khi hàm này kết thúc
                                  (kể cả khi bị ngắt giữa chừng). Lý do: Colab chỉ đẩy một tệp lên Drive
                                  sau khi tệp được đóng và để yên; tệp chính lại được mở ghi tiếp ngay ở
                                  lần gọi sau, nên có thể nằm mãi trên máy ảo (lượt chạy ngày 29/11/2026:
                                  sau 5 lần đóng tệp vẫn chưa lên Drive, còn tệp trạng thái thì lên sau
                                  vài giây). Bản sao được ghi một lần qua tệp tạm rồi để yên tới lần gọi
                                  sau. Khi gọi lại, nếu tệp chính thiếu hoặc có ít bản ghi hơn bản sao
                                  (phiên trước bị ngắt trước khi tệp chính kịp lên Drive) thì tệp chính
                                  được lấy lại từ bản sao. Muốn tạo lại từ đầu thì xóa cả hai tệp.
    - Gọi lại với cùng `name` thì chỉ làm phần còn thiếu; đưa vào nhiều câu hơn lần trước thì phần
      đã có được dùng lại.
    - Câu đã có biến thể nhưng nội dung câu GỐC đã đổi (dấu vân tay khác) thì bị làm lại.
    - `max_seconds`: dừng êm sau chừng đó giây; trạng thái trả về có complete = False.
    - `protocol`: những thứ quyết định văn bản sinh ra (mô hình, chế độ số học, lời yêu cầu, số token
      tối đa). Phiên sau phải đưa vào đúng như phiên đầu, nếu khác thì báo lỗi.
    Kết quả KIỂM TỰ ĐỘNG không được lưu ở đây: nó là hàm tất định của (câu gốc, biến thể), tính lại
    bằng `check_all` mỗi khi cần, nên đổi ngưỡng kiểm không phải sinh lại.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / f"{name}.jsonl"
    state_path = out_dir / f"{name}__trang_thai.json"
    backup_path = _backup_path(records_path)
    questions = list(questions)
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("Có id câu hỏi bị trùng trong danh sách đưa vào")

    state = _read_json(state_path, {"name": name, "sessions": []})
    if protocol is not None:
        _check_protocol(name, state.get("protocol"), protocol)
        state["protocol"] = protocol

    current = {q.id: question_fingerprint(q) for q in questions}
    n_restored = _restore_from_backup(records_path, backup_path)
    if n_restored:
        log(f"  tệp biến thể thiếu so với bản sao an toàn: đã lấy lại {n_restored} bản ghi từ bản sao")
    existing = read_records(records_path)
    valid = [r for r in existing if current.get(r["id"], r["fingerprint"]) == r["fingerprint"]]
    if len(valid) != len(existing) or not _ends_clean(records_path, len(existing)):
        # Có bản ghi của câu đã đổi nội dung, hoặc dòng cuối bị ghi dở: ghi lại phần hợp lệ qua tệp tạm
        tmp = records_path.with_name(records_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in valid:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, records_path)
        if len(valid) != len(existing):
            log(f"  {len(existing) - len(valid)} câu có nội dung gốc thay đổi: đã bỏ biến thể cũ, sẽ tạo lại")
    done = {r["id"] for r in valid}
    todo = [q for q in questions if q.id not in done]

    started_at, t0, n_new = _now(), time.monotonic(), 0
    try:
        with open(records_path, "a", encoding="utf-8") as f:
            for q in todo:
                if max_seconds is not None and time.monotonic() - t0 >= max_seconds:
                    log(f"  hết thời gian cho phép ({max_seconds:.0f} giây): dừng, còn {len(todo) - n_new} câu")
                    break
                t1 = time.monotonic()
                out = generate(build_prompt(q, prompt_version))
                if isinstance(out, str):
                    out = {"text": out}
                rec = {"id": q.id, "fingerprint": current[q.id], "raw": out["text"], "text": extract_variant(q, out["text"]),
                       "n_new_tokens": out.get("n_new_tokens"), "hit_limit": bool(out.get("hit_limit", False)),
                       "seconds": round(time.monotonic() - t1, 3)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                valid.append(rec)
                n_new += 1
                if log_every and n_new % log_every == 0:
                    per = (time.monotonic() - t0) / n_new
                    left = len(todo) - n_new
                    log(f"  đã tạo thêm {n_new} biến thể, còn {left}; {per:.2f} giây/câu, còn khoảng {left * per / 60:.0f} phút")
    finally:
        # Tệp chính vừa đóng: chép sang bản sao an toàn, cả khi vòng lặp bị ngắt (bấm dừng, lỗi của mô hình)
        _write_backup(records_path, backup_path)
    seconds = time.monotonic() - t0

    records = [r for r in valid if r["id"] in current]
    state["sessions"].append({"started_at": started_at, "ended_at": _now(), "n_questions_requested": len(questions),
                              "n_new_records": n_new, "seconds": round(seconds, 2),
                              "seconds_per_record": round(seconds / n_new, 4) if n_new else None,
                              "meta": meta or {}})
    state.update({"n_questions": len(questions), "n_records": len(records),
                  "complete": len(records) == len(questions), "updated_at": _now()})
    _write_json_atomic(state_path, state)
    order = {q.id: i for i, q in enumerate(questions)}
    by_id = {q.id: q for q in questions}
    records = [_refresh(by_id[r["id"]], r) for r in sorted(records, key=lambda r: order[r["id"]])]
    return records, state


def _refresh(q: MCQ, record: dict) -> dict:
    """Bản ghi với `text` được tính lại từ `raw` bằng `extract_variant` hiện hành. Nhờ vậy tệp biến thể
    tạo bằng phiên bản làm sạch cũ vẫn dùng được mà không phải sinh lại: thứ được lưu bền là `raw`."""
    return {**record, "text": extract_variant(q, record["raw"])}


def _backup_path(records_path: Path) -> Path:
    return records_path.with_name(records_path.stem + "__ban_sao.jsonl")


def _copy_atomic(src: Path, dst: Path) -> None:
    # Chép qua tệp tạm rồi đổi tên (như tệp trạng thái): tệp đích không bao giờ ở dạng ghi dở
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _write_backup(records_path: Path, backup_path: Path) -> None:
    """Chép tệp bản ghi sang bản sao an toàn. Không làm gì nếu chưa có tệp bản ghi hoặc bản sao đã y hệt.
    Chỉ gọi sau `_restore_from_backup` trong cùng lần chạy: khi đó tệp bản ghi là bản đầy đủ nhất."""
    if not records_path.exists():
        return
    if backup_path.exists() and backup_path.read_bytes() == records_path.read_bytes():
        return
    _copy_atomic(records_path, backup_path)


def _restore_from_backup(records_path: Path, backup_path: Path) -> int:
    """Nếu bản sao an toàn có nhiều bản ghi đọc được hơn tệp bản ghi (kể cả khi tệp bản ghi không có)
    thì chép bản sao đè lên tệp bản ghi. Trả về số bản ghi lấy lại được (0 nếu không phải làm gì)."""
    if not backup_path.exists():
        return 0
    n_backup, n_main = len(read_records(backup_path)), len(read_records(records_path))
    if n_backup <= n_main:
        return 0
    _copy_atomic(backup_path, records_path)
    return n_backup - n_main


def _best_records(records_path: Path) -> list:
    # Bản ghi của tệp chính, hoặc của bản sao an toàn nếu bản sao có nhiều hơn (chỉ đọc, không ghi gì)
    main, backup = read_records(records_path), read_records(_backup_path(records_path))
    return backup if len(backup) > len(main) else main


def _ends_clean(path: Path, n_valid: int) -> bool:
    if not path.exists():
        return True
    data = path.read_bytes()
    if not data:
        return True
    return data.endswith(b"\n") and sum(1 for line in data.split(b"\n") if line.strip()) == n_valid


def load_paraphrases(name: str, questions: Sequence[MCQ], out_dir) -> dict:
    """Đọc lại biến thể đã lưu của lượt `name`: {id: bản ghi}, chỉ gồm các câu trong `questions` mà
    nội dung gốc chưa đổi so với lúc tạo biến thể. `text` của mỗi bản ghi được tính lại từ `raw`.
    Nếu bản sao an toàn có nhiều bản ghi hơn tệp chính thì đọc từ bản sao (xem `run_paraphrase`)."""
    by_id = {q.id: q for q in questions}
    current = {q.id: question_fingerprint(q) for q in questions}
    return {r["id"]: _refresh(by_id[r["id"]], r) for r in _best_records(Path(out_dir) / f"{name}.jsonl")
            if current.get(r["id"]) == r["fingerprint"]}


def check_all(questions: Sequence[MCQ], records: dict, **kw) -> dict:
    """Kiểm tự động mọi biến thể có trong `records` ({id: bản ghi}): {id: kết quả check_paraphrase}."""
    return {q.id: check_paraphrase(q, records[q.id]["text"], hit_limit=records[q.id].get("hit_limit", False), **kw)
            for q in questions if q.id in records}


def check_summary(checks: dict) -> dict:
    """Tổng hợp kết quả kiểm: số biến thể, số đạt, tỉ lệ đạt, số lần gặp từng lý do loại, và trung vị
    của độ giống bản gốc trong các biến thể đạt."""
    n = len(checks)
    ok = [c for c in checks.values() if c["ok"]]
    sims = sorted(c["similarity"] for c in ok)
    median = (sims[(len(sims) - 1) // 2] + sims[len(sims) // 2]) / 2 if sims else None
    reasons = Counter(r for c in checks.values() for r in c["reasons"])
    return {"n": n, "n_ok": len(ok), "ok_rate": len(ok) / n if n else None,
            "reasons": {r: reasons[r] for r in REASONS if reasons[r]},
            "median_similarity_ok": median,
            "ending_changed_ok": sum(c["ending_changed"] for c in ok)}


# --------------------------------------------------------------------------------------
# 5. Phiếu soát mù và quy tắc chọn mô hình sinh
# --------------------------------------------------------------------------------------

REVIEWERS = ("SV1", "SV2", "SV3")       # người chấm: cột hop_le_<tên> và ghi_chu_<tên> trong phiếu soát
MIN_VALID_VOTES = 2                     # biến thể được coi là hợp lệ khi có ít nhất chừng này phiếu 1
MIN_VALID_RATE = 0.9                    # điều kiện chạy cả bộ: tỉ lệ hợp lệ trong các biến thể đã qua kiểm tự động
TIE_MARGIN = 0.05                       # hai tỉ lệ dùng được chênh nhau dưới mức này thì coi là ngang nhau


def review_votes(rows: Sequence[dict], reviewers: Sequence[str] = REVIEWERS) -> list:
    """Phiếu của từng dòng trong phiếu soát: list các tuple 0/1 theo thứ tự `reviewers` (1 là hợp lệ).
    `rows` là các dòng của phiếu, mỗi dòng là dict có khóa hop_le_<người chấm>. Báo lỗi và nêu số thứ tự
    dòng nếu còn ô trống hoặc ô có giá trị khác 0 và 1: phiếu chấm dở không được dùng để chọn mô hình sinh."""
    votes, bad = [], []
    for n, row in enumerate(rows, 1):
        cells = [str(row.get(f"hop_le_{r}", "")).strip() for r in reviewers]
        if any(c not in ("0", "1") for c in cells):
            bad.append(str(row.get("stt", n)))
        else:
            votes.append(tuple(int(c) for c in cells))
    if bad:
        raise ValueError(f"Phiếu soát còn ô hop_le trống hoặc khác 0/1 ở {len(bad)} dòng (stt): {', '.join(bad[:20])}")
    return votes


def fleiss_kappa(votes: Sequence[Sequence]) -> dict:
    """Hệ số kappa của Fleiss cho n dòng, mỗi dòng được k người chấm gán một nhãn (k như nhau ở mọi dòng).

        P_i = (Σ_c n_ic² − k) / (k(k − 1))     tỉ lệ cặp người chấm trùng nhau ở dòng i
        P̄   = trung bình của P_i qua các dòng
        p_c = tỉ lệ nhãn c trong toàn bộ n·k lần chấm;   P_e = Σ_c p_c²
        kappa = (P̄ − P_e) / (1 − P_e)

    n_ic là số người gán nhãn c cho dòng i. P_e là mức trùng kỳ vọng nếu mọi người chấm bừa theo cùng
    tần suất nhãn chung. Cần kappa chứ không chỉ P̄ vì khi một nhãn chiếm đa số (ở đây: phần lớn biến thể
    hợp lệ), chấm bừa vẫn trùng nhau nhiều. Trả về dict(kappa, observed = P̄, expected = P_e, n, k);
    kappa là NaN khi P_e = 1 (mọi lần chấm đều cùng một nhãn)."""
    votes = [tuple(v) for v in votes]
    if not votes:
        raise ValueError("cần ít nhất một dòng")
    k = len(votes[0])
    if k < 2 or any(len(v) != k for v in votes):
        raise ValueError("mỗi dòng phải có cùng số người chấm, ít nhất 2")
    n = len(votes)
    counts = [Counter(v) for v in votes]
    observed = sum((sum(c * c for c in row.values()) - k) / (k * (k - 1)) for row in counts) / n
    total = Counter(label for v in votes for label in v)
    expected = sum((c / (n * k)) ** 2 for c in total.values())
    kappa = float("nan") if len(total) == 1 else (observed - expected) / (1 - expected)
    return {"kappa": kappa, "observed": observed, "expected": expected, "n": n, "k": k}


def reviewer_agreement(votes: Sequence[Sequence], reviewers: Sequence[str] = REVIEWERS) -> dict:
    """Mức đồng thuận giữa những người chấm trên các dòng `votes` (kết quả của `review_votes`):
      n            số dòng
      unanimous    tỉ lệ dòng mà mọi người chấm giống nhau
      fleiss       kết quả `fleiss_kappa`
      valid_rate   {người chấm: tỉ lệ dòng người đó chấm hợp lệ}
      pairs        {"SV1-SV2": tỉ lệ dòng hai người chấm giống nhau, …}"""
    votes = [tuple(v) for v in votes]
    n = len(votes)
    if not n:
        raise ValueError("cần ít nhất một dòng")
    pairs = {f"{reviewers[a]}-{reviewers[b]}": sum(v[a] == v[b] for v in votes) / n
             for a, b in itertools.combinations(range(len(reviewers)), 2)}
    return {"n": n, "unanimous": sum(len(set(v)) == 1 for v in votes) / n, "fleiss": fleiss_kappa(votes),
            "valid_rate": {r: sum(v[j] for v in votes) / n for j, r in enumerate(reviewers)}, "pairs": pairs}


def shared_notes(rows: Sequence[dict], reviewers: Sequence[str] = REVIEWERS) -> dict:
    """Với mỗi cặp người chấm: số dòng cả hai cùng viết ghi chú (`both`) và số dòng hai ghi chú TRÙNG
    NGUYÊN VĂN (`identical`, sau khi bỏ khoảng trắng thừa và hoa thường), kèm số thứ tự các dòng đó.
    Ghi chú là chữ tự do; hai người chấm độc lập hầu như không thể viết trùng từng chữ. `identical` lớn
    là dấu hiệu hai cột không được điền độc lập, khi đó mức đồng thuận tính được bị thổi phồng và "hai
    trong ba người" thực chất không còn là ba ý kiến riêng."""
    out = {}
    for a, b in itertools.combinations(reviewers, 2):
        both, same = 0, []
        for n, row in enumerate(rows, 1):
            x, y = _norm(str(row.get(f"ghi_chu_{a}", ""))), _norm(str(row.get(f"ghi_chu_{b}", "")))
            if x and y:
                both += 1
                if x == y:
                    same.append(str(row.get("stt", n)))
        out[f"{a}-{b}"] = {"both": both, "identical": len(same), "rows": same}
    return out


def review_generator(checks: dict, votes: dict, n_pilot: int, min_votes: int = MIN_VALID_VOTES) -> dict:
    """Tổng hợp lượt soát cho MỘT mô hình sinh.

      checks    {id: kết quả check_paraphrase} của mọi biến thể thử của mô hình này, theo phép kiểm hiện hành
      votes     {id: tuple phiếu 0/1} của các biến thể của mô hình này có trong phiếu soát
      n_pilot   số câu thử đủ điều kiện (mẫu số của tỉ lệ dùng được)

    Trả về dict:
      n_pilot, n_sheet     số câu thử; số dòng phiếu của mô hình này
      n_auto               số biến thể đạt kiểm tự động (hiện hành)
      n_valid              số biến thể đạt kiểm tự động VÀ có ít nhất `min_votes` phiếu hợp lệ
      usable_rate          n_valid / n_pilot: tỉ lệ dùng được
      valid_rate           n_valid / n_auto: tỉ lệ hợp lệ trong các biến thể đã qua kiểm tự động (None nếu n_auto = 0)
      median_similarity    trung vị độ giống bản gốc của các biến thể đạt kiểm tự động
      invalid_ids          id đạt kiểm tự động nhưng không đủ phiếu hợp lệ
      dropped_ids          id có trong phiếu nhưng KHÔNG còn đạt kiểm tự động (phép kiểm được siết sau khi
                           xuất phiếu): không tính vào tử số lẫn mẫu số của valid_rate

    Báo lỗi nếu có biến thể đạt kiểm tự động mà không có trong phiếu: biến thể chưa được người soát thì
    không thể tính tỉ lệ hợp lệ."""
    if n_pilot <= 0:
        raise ValueError("Cần n_pilot > 0")
    unknown = sorted(set(votes) - set(checks))
    if unknown:
        raise ValueError(f"Phiếu có {len(unknown)} id không thuộc lượt tạo biến thể này: {unknown[:5]}")
    auto = sorted(i for i, c in checks.items() if c["ok"])
    missing = [i for i in auto if i not in votes]
    if missing:
        raise ValueError(f"{len(missing)} biến thể đạt kiểm tự động nhưng không có trong phiếu soát: {missing[:5]}")
    valid = [i for i in auto if sum(votes[i]) >= min_votes]
    return {"n_pilot": n_pilot, "n_sheet": len(votes), "n_auto": len(auto), "n_valid": len(valid),
            "usable_rate": len(valid) / n_pilot, "valid_rate": len(valid) / len(auto) if auto else None,
            "median_similarity": check_summary({i: checks[i] for i in auto})["median_similarity_ok"],
            "invalid_ids": [i for i in auto if i not in set(valid)],
            "dropped_ids": sorted(i for i in votes if not checks[i]["ok"])}


def select_generator(stats: dict, min_valid_rate: float = MIN_VALID_RATE, tie_margin: float = TIE_MARGIN,
                     threshold_first: bool = False) -> dict:
    """Áp quy tắc chọn mô hình sinh. `stats` là {tên mô hình sinh: kết quả `review_generator`}.

    Quy tắc gốc (chốt ở Mục 8 notebook 13, trước khi có phiếu đã chấm; threshold_first = False):
      1. Ứng viên là mô hình có tỉ lệ dùng được cao nhất. Mô hình nào kém mức cao nhất dưới `tie_margin`
         thì coi là ngang; trong nhóm ngang nhau, lấy mô hình có trung vị độ giống bản gốc THẤP nhất
         (câu chữ đổi nhiều hơn).
      2. Ứng viên chỉ được chọn khi tỉ lệ hợp lệ của nó đạt `min_valid_rate`. Không đạt thì KHÔNG chọn
         mô hình nào: phải sửa lời yêu cầu hoặc siết bước kiểm.

    Bản bổ sung (threshold_first = True): loại trước mọi mô hình dưới `min_valid_rate`, rồi mới làm bước 1
    trên các mô hình còn lại. Khác quy tắc gốc đúng một trường hợp: ứng viên của bước 1 trượt ngưỡng trong
    khi một mô hình khác đạt.

    So sánh làm bằng phân số (không dùng số thực) để 27/30 đúng bằng 0,9 và hiệu 5/100 đúng bằng 0,05.

    Trả về dict(chosen: tên hoặc None, candidate: ứng viên của bước 1 hoặc None, tied: các mô hình ngang
    nhau ở bước 1, passes: {tên: đạt ngưỡng hợp lệ hay không}, threshold_first)."""
    if not stats:
        raise ValueError("cần ít nhất một mô hình sinh")
    need, margin = Fraction(str(min_valid_rate)), Fraction(str(tie_margin))
    passes = {name: bool(s["n_auto"]) and Fraction(s["n_valid"], s["n_auto"]) >= need for name, s in stats.items()}
    pool = [name for name in stats if passes[name]] if threshold_first else list(stats)
    candidate, tied = None, []
    if pool:
        usable = {name: Fraction(stats[name]["n_valid"], stats[name]["n_pilot"]) for name in pool}
        best = max(usable.values())
        tied = sorted(name for name in pool if best - usable[name] < margin)

        def changed_most(name):
            sim = stats[name]["median_similarity"]
            return (float("inf") if sim is None else sim, -usable[name], name)

        candidate = min(tied, key=changed_most)
    return {"chosen": candidate if candidate is not None and passes[candidate] else None, "candidate": candidate,
            "tied": tied, "passes": passes, "threshold_first": threshold_first}


# --------------------------------------------------------------------------------------
# 6. Bước 2: tập chính, câu biến thể để chấm, mẫu soát mới, đối chứng chấm lại
# --------------------------------------------------------------------------------------

N_PILOT = 100                           # số câu đầu của thứ tự xáo cố định dùng làm tập thử (notebook 04, 13, 14)
SHEET_CONTENT = ("id", "mon", "de_bai_goc", "de_bai_moi", "A", "B", "C", "D", "dap_an")   # các cột nội dung của phiếu soát


def split_pilot_main(questions: Sequence[MCQ], n_pilot: int = N_PILOT, seed: int = 12) -> tuple:
    """Chia các câu ĐỦ ĐIỀU KIỆN thành (câu thử, câu chính), cả hai theo thứ tự xáo cố định `fixed_order`.

    Câu thử là các câu đủ điều kiện trong `n_pilot` câu đầu của thứ tự xáo: lời yêu cầu và phép kiểm đã được
    chỉnh trên chính các câu này, nên chúng KHÔNG được dùng trong phép so gốc với biến thể. Câu chính là mọi
    câu đủ điều kiện còn lại. Vì thứ tự xáo chỉ phụ thuộc seed và tập id, một lượt tạo biến thể dừng giữa
    chừng vẫn là mẫu ngẫu nhiên của tập chính chứ không dồn vào một môn."""
    ordered = fixed_order(questions, seed=seed)
    return ([q for q in ordered[:n_pilot] if not eligibility(q)],
            [q for q in ordered[n_pilot:] if not eligibility(q)])


def variant_questions(questions: Sequence[MCQ], records: dict, checks: Optional[dict] = None) -> list:
    """Các câu biến thể để đem chấm, theo đúng thứ tự `questions`.

    Chỉ lấy câu có biến thể trong `records` ({id: bản ghi}); nếu đưa `checks` ({id: kết quả
    check_paraphrase}) thì chỉ lấy biến thể ĐẠT kiểm tự động. Mỗi phần tử là `make_variant(q, text)`: cùng
    id, cùng phương án và đáp án với câu gốc, nên bản ghi chấm của biến thể ghép cặp được với bản ghi chấm
    của câu gốc theo (id, hoán vị). Báo lỗi nếu một câu có biến thể mà thiếu kết quả kiểm."""
    out = []
    for q in questions:
        if q.id not in records:
            continue
        if checks is not None:
            if q.id not in checks:
                raise ValueError(f"Câu {q.id} có biến thể nhưng chưa có kết quả kiểm tự động")
            if not checks[q.id]["ok"]:
                continue
        out.append(make_variant(q, records[q.id]["text"]))
    return out


def review_sample(ids: Sequence[str], n: int, seed: int = 12) -> list:
    """Mẫu ngẫu nhiên đơn giản, không lặp, gồm n id để người soát; trả về theo thứ tự rút.

    Chỉ phụ thuộc TẬP id, n và seed (không phụ thuộc thứ tự đưa vào). Mẫu cỡ n là phần đầu của mẫu cỡ lớn
    hơn với cùng seed, nên muốn soát thêm thì chỉ việc rút tiếp, các dòng đã soát vẫn dùng được. n lớn hơn
    số id thì trả về mọi id."""
    if n < 0:
        raise ValueError("Cần n >= 0")
    ordered = sorted(set(ids))
    random.Random(seed).shuffle(ordered)
    return ordered[:n]


def reviewer_order(n_rows: int, reviewer: str, seed: int = 12) -> list:
    """Thứ tự dòng RIÊNG của một người chấm: một hoán vị của range(n_rows), chỉ phụ thuộc (seed, tên người
    chấm). Mỗi người nhận một tệp phiếu riêng với thứ tự dòng khác nhau: ba lượt chấm không nằm cạnh nhau
    trên cùng một trang tính, và hiệu ứng thứ tự (chấm lỏng tay dần về cuối phiếu) không dồn vào cùng các dòng."""
    order = list(range(n_rows))
    random.Random(f"{seed}:{reviewer}").shuffle(order)
    return order


def merge_reviewer_sheets(sheets: dict, reviewers: Sequence[str] = REVIEWERS,
                          content: Sequence[str] = SHEET_CONTENT) -> list:
    """Gộp các phiếu riêng của từng người chấm thành một bảng như phiếu chung của bước 1.

    `sheets` là {tên người chấm: các dòng của phiếu người đó}; mỗi dòng là dict có `stt`, các cột nội dung
    `content`, và hai cột `hop_le`, `ghi_chu`. Trả về các dòng xếp theo `stt`, mỗi dòng gồm `stt`, các cột
    nội dung và hop_le_<tên>, ghi_chu_<tên> cho từng người: đúng dạng mà `review_votes` và `shared_notes` đọc.

    Báo lỗi nếu thiếu phiếu của ai đó, nếu một phiếu có `stt` trùng, nếu các phiếu không cùng tập `stt`, hoặc
    nếu nội dung của một dòng khác nhau giữa các phiếu (có người sửa đề bài trong phiếu của mình)."""
    missing = [r for r in reviewers if r not in sheets]
    if missing:
        raise ValueError(f"Thiếu phiếu của: {', '.join(missing)}")
    by_reviewer = {}
    for r in reviewers:
        rows = {}
        for row in sheets[r]:
            key = str(row["stt"]).strip()
            if key in rows:
                raise ValueError(f"Phiếu của {r} có stt bị trùng: {key}")
            rows[key] = row
        by_reviewer[r] = rows
    first = by_reviewer[reviewers[0]]
    for r in reviewers[1:]:
        if set(by_reviewer[r]) != set(first):
            lech = sorted(set(by_reviewer[r]) ^ set(first), key=lambda k: (len(k), k))
            raise ValueError(f"Phiếu của {r} và {reviewers[0]} không cùng tập stt (lệch: {', '.join(lech[:10])})")
    merged = []
    for key in sorted(first, key=lambda k: (len(k), k)):
        row = {"stt": key, **{c: first[key][c] for c in content}}
        for r in reviewers:
            other = by_reviewer[r][key]
            changed = [c for c in content if str(other[c]) != str(first[key][c])]
            if changed:
                raise ValueError(f"Dòng stt {key}: phiếu của {r} khác phiếu của {reviewers[0]} ở cột {', '.join(changed)}")
            row[f"hop_le_{r}"] = str(other.get("hop_le", "")).strip()
            row[f"ghi_chu_{r}"] = str(other.get("ghi_chu", "")).strip()
        merged.append(row)
    return merged


def score_drift(reference: Sequence[dict], records: Sequence[dict]) -> dict:
    """So một lượt chấm LẠI (`records`) với lượt chấm đã lưu (`reference`) trên cùng các (câu, hoán vị).

    Dùng làm đối chứng trước khi so gốc với biến thể: bản ghi của câu gốc được chấm ở một phiên Colab khác
    (có thể khác phiên bản thư viện), còn biến thể được chấm hôm nay. Nếu chấm lại chính các câu gốc mà con
    số đã lệch thì một phần chênh lệch "gốc so với biến thể" là do môi trường chứ không do câu chữ.

    Trả về dict:
      n                  số lượt của `records` có trong `reference` (so được)
      n_missing          số lượt của `records` không có trong `reference`
      max_abs_p          lệch tuyệt đối lớn nhất của xác suất trên một vị trí (p_pos)
      mean_abs_p         lệch tuyệt đối trung bình của p_pos (trên mọi lượt và mọi vị trí)
      max_abs_mass       lệch tuyệt đối lớn nhất của khối xác suất trên bốn chữ cái
      n_pred_changed     số lượt mà vị trí được chọn (pred_pos) khác đi
      n_correct_changed  số lượt mà đúng/sai khác đi
      ids_pred_changed   id các câu có ít nhất một lượt đổi lựa chọn
    Báo lỗi nếu một lượt có đáp án đúng (gold_orig) khác nhau giữa hai bên: hai lượt chấm khi đó không
    cùng một bộ dữ liệu."""
    ref = {(r["id"], tuple(r["perm"])): r for r in reference}
    n = n_missing = n_pred = n_correct = 0
    max_p = sum_p = max_mass = 0.0
    changed = set()
    for r in records:
        old = ref.get((r["id"], tuple(r["perm"])))
        if old is None:
            n_missing += 1
            continue
        if old["gold_orig"] != r["gold_orig"]:
            raise ValueError(f"Câu {r['id']}: đáp án đúng khác nhau giữa hai lượt chấm")
        n += 1
        diffs = [abs(a - b) for a, b in zip(old["p_pos"], r["p_pos"])]
        max_p = max(max_p, max(diffs))
        sum_p += sum(diffs)
        max_mass = max(max_mass, abs(old["mass"] - r["mass"]))
        if old["pred_pos"] != r["pred_pos"]:
            n_pred += 1
            changed.add(r["id"])
        n_correct += bool(old["correct"]) != bool(r["correct"])
    return {"n": n, "n_missing": n_missing, "max_abs_p": max_p,
            "mean_abs_p": sum_p / (n * len(LETTERS)) if n else None, "max_abs_mass": max_mass,
            "n_pred_changed": n_pred, "n_correct_changed": n_correct, "ids_pred_changed": sorted(changed)}
