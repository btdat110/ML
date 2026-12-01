"""Vòng 2: bài hội nghị và các mục Crossref thiếu trường. Nguồn: trang PMLR/JMLR/NeurIPS (thẻ meta citation_*),
OpenReview (API tìm theo tên), Crossref (tìm theo tên), OpenAlex (theo DOI)."""
import html, json, re, subprocess, time, urllib.parse
from pathlib import Path
RAW = Path(__file__).parent / "raw"
def lay(url, ten):
    f = RAW / ten
    if not f.exists() or f.stat().st_size < 50:
        r = subprocess.run(["curl", "-sL", "--max-time", "60", url], capture_output=True); f.write_bytes(r.stdout); time.sleep(1.0)
    return f.read_bytes().decode("utf-8", "replace")
def meta(t):
    d = {}
    for n, c in re.findall(r'<meta\s+name="(citation_[a-z_]+)"\s+content="([^"]*)"', t):
        d.setdefault(n, []).append(html.unescape(c))
    return d
def in_meta(k, t):
    m = meta(t)
    if not m: print(k, "| KHÔNG CÓ THẺ META:", re.sub(r"\s+", " ", t[:90])); return
    g = lambda n: "; ".join(m.get(n, []))
    print(k, "|", g("citation_author")[:200], "|", g("citation_title")[:100], "|", (g("citation_conference_title") or g("citation_journal_title") or g("citation_inbook_title"))[:70], "|", g("citation_publication_date") or g("citation_date"), "| v", g("citation_volume"), "p", g("citation_firstpage"), "-", g("citation_lastpage"), "|", g("citation_publisher")[:30], "|", g("citation_pdf_url")[:80])
print("===== PMLR / JMLR")
for k, u in {"leviathan2023fast": "https://proceedings.mlr.press/v202/leviathan23a.html", "guo2017calibration": "https://proceedings.mlr.press/v70/guo17a.html",
             "vovk2012conditional": "https://proceedings.mlr.press/v25/vovk12.html", "elyaniv2010foundations": "https://www.jmlr.org/papers/v11/el-yaniv10a.html"}.items():
    in_meta(k, lay(u, f"pg_{k}.html"))
print("===== NEURIPS (tìm trong trang danh sách của từng năm)")
for k, (year, pat) in {"vaswani2017attention": (2017, "Attention is All you Need"), "geifman2017selective": (2017, "Selective Classification for Deep Neural Networks"),
                       "romano2020classification": (2020, "Classification with Valid and Adaptive Coverage"), "dettmers2022llmint8": (2022, "8-bit Matrix Multiplication"),
                       "dettmers2023qlora": (2023, "QLoRA")}.items():
    ds = lay(f"https://proceedings.neurips.cc/paper_files/paper/{year}", f"nips_{year}.html")
    hits = [(h, re.sub(r"<[^>]+>", "", t)) for h, t in re.findall(r'<a[^>]+href="(/paper_files/paper/\d+/hash/[^"]+)"[^>]*>(.*?)</a>', ds, re.S) if pat.lower() in t.lower()]
    if not hits: print(k, "| KHÔNG THẤY trong danh sách", year, "(độ dài trang", len(ds), ")"); continue
    in_meta(k, lay("https://proceedings.neurips.cc" + hits[0][0], f"pg_{k}.html"))
print("===== OPENREVIEW")
for k, q in {"zheng2024large": "Large Language Models Are Not Robust Multiple Choice Selectors", "oren2024proving": "Proving Test Set Contamination in Black-Box Language Models",
             "dettmers2023spqr": "SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression"}.items():
    t = lay("https://api2.openreview.net/notes/search?limit=5&type=terms&content=title&term=" + urllib.parse.quote(q), f"or_{k}.json")
    try: notes = json.loads(t).get("notes", [])
    except Exception: print(k, "| KHÔNG ĐỌC ĐƯỢC:", t[:100]); continue
    for n in notes[:4]:
        c = n.get("content", {}); v = lambda x: (c.get(x) or {}).get("value") if isinstance(c.get(x), dict) else c.get(x)
        print(k, "|", "; ".join((x if isinstance(x, str) else str(x.get("fullname") or x.get("name") or x)) for x in (v("authors") or []))[:170], "|", str(v("title"))[:95], "|", v("venue"), "|", v("venueid"), "| forum", n.get("forum"))
print("===== CROSSREF theo tên (GQA) và OPENALEX theo DOI")
t = lay("https://api.crossref.org/works?rows=4&query.title=" + urllib.parse.quote("GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"), "cr_gqa_tim.json")
for m in json.loads(t)["message"]["items"]:
    print("gqa? |", "; ".join(a.get("family", "") for a in m.get("author", []))[:90], "|", (m.get("title") or [""])[0][:90], "|", (m.get("container-title") or [""])[0][:60], "| p", m.get("page"), "| DOI", m.get("DOI"))
for k, doi in {"mantel1959statistical": "10.1093/jnci/22.4.719", "cochran1954some": "10.2307/3001616", "vovk2005algorithmic": "10.1007/b106715",
               "levin2017markov": "10.1090/mbk/107", "widrow2008quantization": "10.1017/cbo9780511754661"}.items():
    t = lay("https://api.openalex.org/works/doi:" + doi, f"oa_{k}.json")
    try: m = json.loads(t)
    except Exception: print(k, "| KHÔNG ĐỌC ĐƯỢC:", t[:100]); continue
    b = m.get("biblio") or {}
    print(k, "|", "; ".join(a["author"]["display_name"] for a in m.get("authorships", []))[:120], "|", (m.get("title") or "")[:90], "|", ((m.get("primary_location") or {}).get("source") or {}).get("display_name"), "|", m.get("publication_year"), "| v", b.get("volume"), "n", b.get("issue"), "p", b.get("first_page"), "-", b.get("last_page"))
