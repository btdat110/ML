"""Lấy thông tin thư mục từ Crossref (theo DOI), arXiv (theo mã), DBLP (theo tên bài), PyPI và Hugging Face.
Chỉ gửi DOI, mã arXiv, tên bài, tên gói; không gửi thông tin nào về người dùng. Kết quả thô lưu ở raw/ (JSON/XML)."""
import json, re, subprocess, sys, time, urllib.parse
from pathlib import Path
RAW = Path(__file__).parent / "raw"

def lay(url, ten):
    f = RAW / ten
    if not f.exists() or f.stat().st_size < 50:
        r = subprocess.run(["curl", "-sL", "--max-time", "40", url], capture_output=True)
        f.write_bytes(r.stdout); time.sleep(1.0)
    return f.read_bytes().decode("utf-8", "replace")

DOI = {
 "vovk2005algorithmic": "10.1007/b106715", "lei2018distribution": "10.1080/01621459.2017.1307116",
 "angelopoulos2023conformal": "10.1561/2200000101", "sadinle2019least": "10.1080/01621459.2017.1395341",
 "levin2017markov": "10.1090/mbk/107", "widrow2008quantization": "10.1017/CBO9780511754661",
 "bennett1948spectra": "10.1002/j.1538-7305.1948.tb01340.x", "ainslie2023gqa": "10.18653/v1/2023.emnlp-main.232",
 "mcnemar1947note": "10.1007/BF02295996", "dietterich1998approximate": "10.1162/089976698300017197",
 "wilson1927probable": "10.1080/01621459.1927.10502953", "cochran1954some": "10.2307/3001616",
 "mantel1959statistical": "10.1093/jnci/22.4.719", "fleiss1971measuring": "10.1037/h0031619",
 "cohen1960coefficient": "10.1177/001316446002000104", "nguyen2023evaluating": "10.1145/3628797.3628837",
 "efron1979bootstrap": "10.1214/aos/1176344552",
}
ARXIV = {"chen2023accelerating": "2302.01318", "shazeer2019fast": "1911.02150", "dao2023vnhsge": "2305.12199",
         "dettmers2022llmint8": "2208.07339", "dettmers2023qlora": "2305.14314", "dettmers2023spqr": "2306.03078",
         "zheng2024large": "2309.03882", "oren2024proving": "2310.17623", "angelopoulos2023conformal": "2107.07511",
         "leviathan2023fast": "2211.17192", "ainslie2023gqa": "2305.13245"}
DBLP = {"leviathan2023fast": "Fast Inference from Transformers via Speculative Decoding",
        "vovk2012conditional": "Conditional validity of inductive conformal predictors",
        "romano2020classification": "Classification with Valid and Adaptive Coverage",
        "dettmers2022llmint8": "LLM.int8() 8-bit Matrix Multiplication for Transformers at Scale",
        "dettmers2023qlora": "QLoRA Efficient Finetuning of Quantized LLMs",
        "dettmers2023spqr": "SpQR A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression",
        "vaswani2017attention": "Attention is All you Need",
        "zheng2024large": "Large Language Models Are Not Robust Multiple Choice Selectors",
        "oren2024proving": "Proving Test Set Contamination in Black-Box Language Models",
        "guo2017calibration": "On Calibration of Modern Neural Networks",
        "geifman2017selective": "Selective Classification for Deep Neural Networks",
        "elyaniv2010foundations": "On the Foundations of Noise-free Selective Classification"}

print("===== CROSSREF")
for k, doi in DOI.items():
    t = lay("https://api.crossref.org/works/" + urllib.parse.quote(doi), f"cr_{k}.json")
    try: m = json.loads(t)["message"]
    except Exception: print(k, "| KHÔNG ĐỌC ĐƯỢC:", t[:80].replace("\n", " ")); continue
    au = "; ".join(f"{a.get('family','')}, {a.get('given','')}" for a in m.get("author", [])) or "ed: " + "; ".join(f"{a.get('family','')}, {a.get('given','')}" for a in m.get("editor", []))
    y = (m.get("published-print") or m.get("issued") or {}).get("date-parts", [[None]])[0][0]
    print(k, "|", m.get("type"), "|", au[:150], "|", (m.get("title") or [""])[0][:110], "|", (m.get("container-title") or [""])[0][:60], "|", y, "| v", m.get("volume"), "n", m.get("issue"), "p", m.get("page"), "|", m.get("publisher", "")[:40], "| DOI", m.get("DOI"))
print("===== ARXIV")
t = lay("http://export.arxiv.org/api/query?max_results=30&id_list=" + ",".join(ARXIV.values()), "arxiv.xml")
for e in re.findall(r"<entry>(.*?)</entry>", t, re.S):
    i = re.search(r"<id>http://arxiv.org/abs/([^<v]+)", e).group(1)
    ti = re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", e, re.S).group(1))
    au = "; ".join(re.findall(r"<name>(.*?)</name>", e))
    pub = re.search(r"<published>(\d{4})", e).group(1)
    jr = re.search(r"<arxiv:journal_ref[^>]*>(.*?)</arxiv:journal_ref>", e, re.S)
    cm = re.search(r"<arxiv:comment[^>]*>(.*?)</arxiv:comment>", e, re.S)
    print(i, "|", au[:170], "|", ti[:100], "|", pub, "| jr:", (jr.group(1)[:70] if jr else None), "| cm:", (re.sub(r"\s+", " ", cm.group(1))[:90] if cm else None))
print("===== DBLP")
for k, q in DBLP.items():
    t = lay("https://dblp.org/search/publ/api?format=json&h=6&q=" + urllib.parse.quote(q), f"dblp_{k}.json")
    try: hits = json.loads(t)["result"]["hits"].get("hit", [])
    except Exception: print(k, "| KHÔNG ĐỌC ĐƯỢC:", t[:80].replace("\n", " ")); continue
    for h in hits:
        x = h["info"]; a = x.get("authors", {}).get("author", []); a = a if isinstance(a, list) else [a]
        if x.get("venue") == "CoRR" and len(hits) > 1: continue
        print(k, "|", "; ".join(re.sub(r" \d{4}$", "", p["text"]) for p in a)[:170], "|", x.get("title", "")[:95], "|", x.get("venue"), x.get("year"), "v", x.get("volume"), "p", x.get("pages"), "|", x.get("type"), "|", x.get("doi"), x.get("ee", "")[:70])
print("===== PYPI / HF")
for pkg, ver in (("mapie", "1.6.0"), ("bitsandbytes", "0.50.2")):
    t = lay(f"https://pypi.org/pypi/{pkg}/{ver}/json", f"pypi_{pkg}.json")
    try:
        m = json.loads(t); info = m["info"]; up = sorted(u["upload_time"] for u in m.get("urls", []))
        print(pkg, info["version"], "| tải lên", up[:1], "|", info.get("home_page") or info.get("project_urls"), "|", (info.get("author") or "")[:60], "|", info.get("license", "")[:40] if info.get("license") else None)
    except Exception: print(pkg, ver, "| KHÔNG CÓ:", t[:100].replace("\n", " "))
for mid in ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B", "google/gemma-4-E2B-it"):
    t = lay("https://huggingface.co/api/models/" + mid, "hf_" + mid.replace("/", "__") + ".json")
    try:
        m = json.loads(t); print(mid, "| createdAt", m.get("createdAt"), "| lastModified", m.get("lastModified"), "| license:", [x for x in m.get("tags", []) if x.startswith("license")], "| gated:", m.get("gated"))
    except Exception: print(mid, "| KHÔNG ĐỌC ĐƯỢC:", t[:120].replace("\n", " "))
