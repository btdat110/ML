# Kiểm cú pháp một tệp LaTeX của báo cáo khi máy không có trình biên dịch: ngoặc nhọn, môi trường begin/end,
# số dấu $ trong từng đoạn, nhãn và tham chiếu (tìm nhãn ở mọi tệp cùng thư mục), số cột của từng bảng,
# ký tự _ % # chưa thoát ngoài công thức, và ước lượng độ dài. KHÔNG thay được việc biên dịch thật.
# Cách dùng: python3 tools/kiem_tex.py report/sections/<tệp>.tex
import re, sys, glob
nhan_khac = set()
for q in glob.glob(sys.argv[1].rsplit("/", 1)[0] + "/*.tex"):
    nhan_khac |= set(re.findall(r"\\label\{([^}]+)\}", open(q, encoding="utf-8").read()))
raw = open(sys.argv[1], encoding="utf-8").read()
than = "\n".join(l for l in raw.splitlines() if not l.lstrip().startswith("%"))
sau = 0; thua = 0
for ch in than.replace("\\{", "").replace("\\}", ""):
    if ch == "{": sau += 1
    elif ch == "}":
        sau -= 1
        if sau < 0: thua += 1; sau = 0
print("ngoac nhon: du", sau, "| dong thua:", thua)
ngan = []
for m in re.finditer(r"\\(begin|end)\{([a-z*]+)\}", than):
    if m.group(1) == "begin": ngan.append(m.group(2))
    else:
        assert ngan and ngan[-1] == m.group(2), (m.group(2), ngan[-3:], than[:m.start()].count("\n") + 1)
        ngan.pop()
print("moi truong con mo:", ngan)
for k, doan in enumerate(re.split(r"\n\s*\n", than)):
    d = doan.replace("\\$", "")
    if d.count("$") % 2: print("LE $ o doan", k, d[:80].replace("\n", " "))
print("so \\[ :", than.count("\\["), "so \\] :", than.count("\\]"))
nhan = set(re.findall(r"\\label\{([^}]+)\}", than)); tro = set(re.findall(r"\\ref\{([^}]+)\}", than))
print("tham chieu khong co nhan trong tep:", sorted(tro - nhan), "| trong so do khong co o tep nao:", sorted(tro - nhan_khac), "| nhan trung:", [x for x in nhan if than.count("\\label{%s}" % x) > 1])
for khoi in than.split("\\begin{tabular}")[1:]:
    cot = re.match(r"\{((?:[^{}]|\{[^}]*\})*)\}", khoi).group(1); n = len(re.findall(r"[lcrp]", re.sub(r"\{[^}]*\}", "", cot)))
    dong = [l for l in khoi.split("\\end{tabular}")[0].splitlines() if l.rstrip().endswith("\\\\")]
    sai = [l[:50] for l in dong if l.count("&") != n - 1 and "\\multicolumn" not in l]
    print("bang", cot[:40], "|", n, "cot;", len(dong), "dong; dong sai so cot:", sai)
# ký tự đặc biệt chưa thoát ngoài công thức: _ và & và # và %
ngoai = re.sub(r"\$[^$]*\$", "", re.sub(r"\\\[.*?\\\]", "", than, flags=re.S))
print("dau _ chua thoat ngoai cong thuc:", len(re.findall(r"(?<!\\)_", re.sub(r"\\(?:label|ref|texttt)\{[^}]*\}", "", ngoai))),
      "| dau % chua thoat:", len(re.findall(r"(?<!\\)%", ngoai)), "| dau # chua thoat:", len(re.findall(r"(?<!\\)#", ngoai)))
print("dong dai nhat:", max(len(l) for l in raw.splitlines()), "| so dong:", raw.count("\n"), "| so tu than bai (uoc):", len(than.split()))
