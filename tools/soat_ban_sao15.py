# Soát tệp biến thể và bản sao tải từ Drive (dữ liệu không tin cậy: chỉ đọc như JSON), so với thứ tự cố định của tập chính
import json, sys
d, repo = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
from src.eval.mcq import load_jsonl
from src.eval.paraphrase import split_pilot_main
from src.eval.run import question_fingerprint

tt = json.load(open(f"{d}/trang_thai.json", encoding="utf-8"))
print("trạng thái: n_records =", tt["n_records"], "| n_questions =", tt["n_questions"], "| complete =", tt["complete"], "| updated_at =", tt["updated_at"])
for s in tt["sessions"]:
    print("  ", s["started_at"][11:19], "->", s["ended_at"][11:19], "| yêu cầu", s["n_questions_requested"], "| mới", s["n_new_records"], "|", s["seconds_per_record"], "giây/câu")
print("protocol:", tt["protocol"])

def doc(p):
    raw = open(p, "rb").read()
    lines = raw.split(b"\n")
    assert lines[-1] == b"", "tệp không kết thúc bằng dấu xuống dòng"
    return raw, [json.loads(l) for l in lines[:-1]]

raw_b, b = doc(f"{d}/ban_sao.jsonl")
raw_m, m = doc(f"{d}/chinh.jsonl")
print(f"bản sao : {len(b)} dòng, {len(raw_b)} byte | tệp chính trên Drive: {len(m)} dòng, {len(raw_m)} byte")
print("tệp chính trên Drive là phần đầu của bản sao (từng byte):", raw_b.startswith(raw_m))
_, chinh = split_pilot_main(load_jsonl(f"{repo}/data/processed/eval_main.jsonl"))
assert len(chinh) == 4474
ids = [r["id"] for r in b]
print("id không trùng:", len(set(ids)) == len(ids), "| đúng thứ tự cố định của tập chính:", ids == [q.id for q in chinh[:len(b)]])
print("dấu vân tay khớp câu gốc:", all(r["fingerprint"] == question_fingerprint(q) for r, q in zip(b, chinh)))
print("đủ khóa:", all(set(r) == {"id", "fingerprint", "raw", "text", "n_new_tokens", "hit_limit", "seconds"} for r in b))
print("chạm giới hạn 256 token:", sum(r["hit_limit"] for r in b), "| text rỗng:", sum(not r["text"].strip() for r in b))
cho = len(m)
print(f"quanh chỗ dừng (dòng {cho}): giây của 3 câu trước và 3 câu sau:", [r["seconds"] for r in b[cho - 3:cho + 3]])
