# Chạy thử notebook 18 trên máy không có GPU. torch, numpy, pandas, src/ và eval_main.jsonl là THẬT; mô hình là GIẢ:
# một mạng nhỏ khởi tạo ngẫu nhiên (tất định theo tên mô hình) với tokenizer mỗi ký tự một token, nạp qua một hàm
# load_model thay thế. Chế độ "int8"/"int4" của bitsandbytes được giả bằng cách thêm nhiễu nhỏ vào trọng số.
# Mục đích: kiểm MÃ của notebook (đo đầu ra từng lớp, chuẩn tham chiếu, từng cấu hình, tổng hợp, chạy lại sau khi
# ngắt). MỌI CON SỐ Ở ĐÂY LÀ SỐ GIẢ, không dùng ở đâu.
# Cách dùng: <python có torch> tools/thu_nb18.py <notebook> <thư mục gốc giả lập> <repo> <kịch bản> [thư mục bản ghi lượt chấm chính]
# Kịch bản: "ca_bo" (lượt thật 500 câu, rồi Run all lại: không tải mô hình nào)
#           | "thu_roi_ca_bo" (N_CAU = 20 rồi None: tệp chạy thử mang hậu tố, không lẫn với lượt thật)
#           | "ngat" (xóa một tệp cấu hình và chuẩn tham chiếu ở đĩa tạm rồi chạy lại: tính lại và cho đúng tệp cũ)
import contextlib, io, json, os, shutil, sys, types, zlib

nb_path, base, repo = (os.path.abspath(p) for p in sys.argv[1:4])
kich_ban = sys.argv[4]
dir_cham = os.path.abspath(sys.argv[5]) if len(sys.argv) > 5 else None
sys.dont_write_bytecode = True
os.makedirs(f"{base}/data/processed", exist_ok=True)
os.makedirs(f"{base}/results", exist_ok=True)
links = [(f"{base}/src", f"{repo}/src"), (f"{base}/tests", f"{repo}/tests"),
         (f"{base}/data/processed/eval_main.jsonl", f"{repo}/data/processed/eval_main.jsonl")]
if dir_cham:
    links.append((f"{base}/results/04_cham_chinh", dir_cham))
for dich, nguon in links:
    if not os.path.lexists(dich):
        os.symlink(nguon, dich)
sys.path.insert(0, base)
sys.path.insert(0, repo)                         # để lấy tai_lap.ma_cua_o
sys.modules["google.colab"] = None

import torch
import torch.nn as nn
import transformers
import tai_lap

VOCAB, D = 2000, 48
CHU = {" A": 1001, " B": 1002, " C": 1003, " D": 1004}
DEM = {"tai": [], "giai_phong": 0}


class Tok:
    def encode(self, text, add_special_tokens=False):
        return [CHU[text]] if text in CHU else [ord(c) % VOCAB for c in text]

    def convert_ids_to_tokens(self, ids):
        return ids

    def decode(self, ids, skip_special_tokens=True):
        return ""


class Proc:
    tokenizer = Tok()

    def apply_chat_template(self, messages, enable_thinking=False, add_generation_prompt=True, tokenize=True,
                            return_dict=True, return_tensors="pt"):
        c = messages[0]["content"]
        text = c if isinstance(c, str) else c[0]["text"]
        ids = torch.tensor([self.tokenizer.encode("<u>" + text[-400:] + "<m>")])      # cắt bớt cho nhanh
        return transformers.BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})


class Ra:
    def __init__(self, logits):
        self.logits = logits


class MoHinhGia(nn.Module):
    """Tên lớp có 'language_model.layers.<k>' để tower_of và block_index nhận ra như mô hình thật."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D)
        lm = nn.Module()
        lm.layers = nn.ModuleList([nn.ModuleDict({"fc1": nn.Linear(D, 4 * D), "fc2": nn.Linear(4 * D, D), "norm": nn.LayerNorm(D)})
                                   for _ in range(3)])
        self.language_model = lm
        self.lm_head = nn.Linear(D, VOCAB, bias=False)

    @property
    def device(self):
        return self.embed.weight.device

    def forward(self, input_ids=None, attention_mask=None, **kw):
        h = self.embed(input_ids)
        h = h + h.cumsum(dim=1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1)      # trộn ngữ cảnh: token cuối phụ thuộc cả câu
        for blk in self.language_model.layers:
            h = blk["norm"](h + blk["fc2"](torch.relu(blk["fc1"](h))))
        return Ra(self.lm_head(h) * 4.0)


def load_model(model_id, mode="fp16"):
    DEM["tai"].append((model_id, mode))
    torch.manual_seed(zlib.crc32(model_id.encode()))
    model = MoHinhGia().eval()
    if mode in ("int8", "int4"):                 # "bitsandbytes" giả: nhiễu nhỏ (int8) hoặc lớn hơn (int4) trên trọng số
        g = torch.Generator().manual_seed(zlib.crc32((model_id + mode).encode()))
        with torch.no_grad():
            for blk in model.language_model.layers:
                for k in ("fc1", "fc2"):
                    w = blk[k].weight
                    w.add_(torch.randn(w.shape, generator=g) * w.std() * (0.003 if mode == "int8" else 0.05))
    return model, Proc()


def free_model(model=None):
    DEM["giai_phong"] += 1


import src.utils.models as M
M.load_model, M.free_model = load_model, free_model

nb = json.load(open(nb_path, encoding="utf-8"))
MA = [tai_lap.ma_cua_o("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
assert sum("N_CAU = None " in s for s in MA) == 1
OUT = f"{base}/results/18_A3_dau_ra_cau_that"
TAM = f"{base}/_tam_nb18"


def chay(n_cau=None):
    DEM["tai"].clear()
    os.chdir(base)
    ns, buf = {"__name__": "__main__"}, io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        for n, src in enumerate(MA):
            if n_cau is not None:
                src = src.replace("N_CAU = None ", f"N_CAU = {n_cau} ")
            exec(compile(src, f"<ô mã {n}>", "exec"), ns)
    van_ban = buf.getvalue()
    assert "LỖI" not in van_ban and "Traceback" not in van_ban, van_ban[-3000:]
    assert str(ns["BASE_DIR"]) == os.path.realpath(base), ns["BASE_DIR"]
    return ns, van_ban


def tep(duoi=""):
    return sorted(f for f in os.listdir(OUT) if f.endswith(duoi)) if os.path.isdir(OUT) else []


if kich_ban == "ca_bo":
    ns, vb = chay()
    assert "XONG A3 câu thật" in vb and "CẬN B4: đúng ở mọi lớp" in vb, vb[-2500:]
    assert len(DEM["tai"]) == 3 * 7, DEM["tai"]                       # mỗi mô hình: 1 lần FP16 + 4 cấu hình + 2 bitsandbytes
    assert len(ns["IDS"]) == 500 and ns["HAU_TO"] == ""
    truoc = {f: open(f"{OUT}/{f}", "rb").read() for f in tep()}
    assert sum(f.startswith("e2e_") for f in truoc) == 18 and sum(f.startswith("ref_") for f in truoc) == 3
    ns2, vb2 = chay()                                                  # Run all lại: mọi phần đã có
    assert DEM["tai"] == [] and vb2.count("bỏ qua") == 3 + 18, (DEM["tai"], vb2.count("bỏ qua"))
    sau = {f: open(f"{OUT}/{f}", "rb").read() for f in tep()}
    khac = [f for f in truoc if truoc[f] != sau[f]]
    assert khac == [], khac
    print("ca_bo: 21 lượt tải mô hình, 500 câu; Run all lại không tải mô hình nào và không tệp nào đổi.")
    print("\n".join(l for l in vb.splitlines() if "kiểm môi trường" in l or "CẬN B4" in l or "XONG" in l))
elif kich_ban == "thu_roi_ca_bo":
    ns, vb = chay(20)
    assert ns["HAU_TO"] == "_thu_20" and "LƯỢT CHẠY THỬ" in vb and "XONG A3 câu thật" in vb
    assert all("_thu_20" in f for f in tep()), tep()
    thu = {f: open(f"{OUT}/{f}", "rb").read() for f in tep()}
    ns, vb = chay()
    assert len(DEM["tai"]) == 21 and "XONG A3 câu thật" in vb          # lượt thật không dùng lại gì của lượt thử
    assert all(open(f"{OUT}/{f}", "rb").read() == b for f, b in thu.items())
    assert json.load(open(f"{OUT}/config.json", encoding="utf-8"))["ids"][:20] == json.load(open(f"{OUT}/config_thu_20.json", encoding="utf-8"))["ids"]
    print("thu_roi_ca_bo: tệp chạy thử mang hậu tố _thu_20, lượt thật không đụng tới chúng; 20 câu thử là 20 câu đầu của lượt thật.")
elif kich_ban == "ngat":
    chay()
    cu_e2e = open(f"{OUT}/e2e_dich_int4-sym-g64.json", "rb").read()
    cu_ref = open(f"{OUT}/ref_dich.json", "rb").read()
    os.remove(f"{OUT}/e2e_dich_int4-sym-g64.json")
    shutil.rmtree(TAM)                                                 # phiên mới: đĩa của máy ảo trống
    ns, vb = chay()
    assert sorted(DEM["tai"]) == sorted([(M.MODELS[r], "fp16") for r in ("nhap", "dich", "thu_ba")] + [(M.MODELS["dich"], "fp16")]), DEM["tai"]
    assert vb.count("chuẩn tham chiếu tính lại lệch bản đã ghi nhiều nhất 0.00e+00") == 3, vb[-2500:]
    assert open(f"{OUT}/ref_dich.json", "rb").read() == cu_ref         # bản đã ghi được giữ
    moi = json.loads(open(f"{OUT}/e2e_dich_int4-sym-g64.json", encoding="utf-8").read()); cu = json.loads(cu_e2e)
    assert all(moi[k] == cu[k] for k in ("kl", "logp_letters", "top1", "pred", "ids")), "cấu hình làm lại khác lần đầu"
    print("ngat: mất đĩa tạm và một tệp cấu hình -> tính lại ba chuẩn tham chiếu (lệch 0), làm lại đúng một cấu hình, kết quả trùng lần đầu.")
else:
    raise SystemExit(f"kịch bản lạ: {kich_ban}")
print("Tệp kết quả:", len(tep()), "tệp;", [f for f in tep() if f.startswith("bang_") or f.startswith("a3_")])
