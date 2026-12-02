"""Dựng report/refs.bib TỪ CÁC TỆP ĐÃ LẤY VỀ ở raw/ (Crossref, arXiv, OpenAlex, trang PMLR/NeurIPS/JMLR, OpenReview, PyPI,
Hugging Face). Không trường nào gõ theo trí nhớ, trừ tên hội nghị ICLR và các chú thích tiếng Việt."""
import html, json, re, sys
from pathlib import Path
RAW = Path(__file__).parent / "raw"
OUT = Path(sys.argv[1])
def J(n): return json.loads((RAW / n).read_text(encoding="utf-8"))
def cr(k): return J(f"cr_{k}.json")["message"]
def meta(k):
    t = (RAW / f"pg_{k}.html").read_text(encoding="utf-8", errors="replace"); d = {}
    for n, c in re.findall(r'<meta\s+name="(citation_[a-z_]+)"\s+content="([^"]*)"', t): d.setdefault(n, []).append(html.unescape(c))
    return d
ARX = {}
for e in re.findall(r"<entry>(.*?)</entry>", (RAW / "arxiv.xml").read_text(encoding="utf-8"), re.S):
    i = re.search(r"<id>http://arxiv.org/abs/([^<v]+)", e).group(1)
    ARX[i] = dict(title=re.sub(r"\s+", " ", html.unescape(re.search(r"<title>(.*?)</title>", e, re.S).group(1))).strip(),
                  authors=[html.unescape(a) for a in re.findall(r"<name>(.*?)</name>", e)], year=re.search(r"<published>(\d{4})", e).group(1))
def tex(s):
    s = s.replace("’", "'").replace("®", "").replace("&", "\\&").replace("χ 2", "$\\chi^2$").replace("_", "\\_")
    return re.sub(r"\s+", " ", s).strip()
def giu_hoa(t):      # giữ chữ hoa của từ viết tắt và tên riêng trong tên bài
    return re.sub(r"\b([A-Z][A-Za-z0-9.()]*[A-Z0-9()][A-Za-z0-9.()]*|[A-Z]{2,})(?=[\s:,-]|$)", r"{\1}", t)
def cr_auth(m): return " and ".join(f"{a['family']}, {a['given']}" for a in m["author"])
def meta_auth(m):
    out = []
    for a in m["citation_author"]:
        out.append(a if "," in a else a)
    return " and ".join(out)
E = []
def them(loai, khoa, **f): E.append((loai, khoa, {k: v for k, v in f.items() if v}))
def trang(p): return p.replace("-", "--") if p and "--" not in p else p

for k in ("lei2018distribution", "angelopoulos2023conformal", "sadinle2019least", "bennett1948spectra", "mcnemar1947note",
          "dietterich1998approximate", "wilson1927probable", "cochran1954some", "fleiss1971measuring", "cohen1960coefficient", "efron1979bootstrap"):
    m = cr(k); y = (m.get("published-print") or m.get("issued"))["date-parts"][0][0]
    them("article", k, author=cr_auth(m), title=giu_hoa(tex(m["title"][0]).rstrip(".")), journal=tex(m["container-title"][0]), year=str(y),
         volume=m.get("volume"), number=m.get("issue"), pages=trang(m.get("page")), doi=m["DOI"],
         note="Crossref chỉ ghi trang đầu" if k == "cochran1954some" else None)
m = cr("mantel1959statistical"); oa = J("oa_mantel1959statistical.json"); b = oa["biblio"]
them("article", "mantel1959statistical", author=" and ".join(a["author"]["display_name"] for a in oa["authorships"]), title=tex(m["title"][0]),
     journal="Journal of the National Cancer Institute", year=str(oa["publication_year"]), volume=b["volume"], number=b["issue"], pages=f"{b['first_page']}--{b['last_page']}", doi=m["DOI"])
m = cr("nguyen2023evaluating")
them("inproceedings", "nguyen2023evaluating", author=cr_auth(m), title=giu_hoa(tex(m["title"][0])), booktitle=tex(m["container-title"][0]), year="2023", pages=trang(m["page"]), publisher=m["publisher"], doi=m["DOI"])
oa = J("oa_vovk2005algorithmic.json")
them("book", "vovk2005algorithmic", author=" and ".join(a["author"]["display_name"] for a in oa["authorships"]), title=tex(cr("vovk2005algorithmic")["title"][0]), publisher="Springer", year="2005", doi="10.1007/b106715")
m = cr("levin2017markov")
them("book", "levin2017markov", author=cr_auth(m), title=tex(m["title"][0]), publisher=m["publisher"], year="2017", edition="2", doi=m["DOI"])
m = cr("widrow2008quantization"); oa = J("oa_widrow2008quantization.json")
them("book", "widrow2008quantization", author=cr_auth(m), title=tex(oa["title"]), publisher=m["publisher"], year="2008", doi=m["DOI"])
for k, vol in (("leviathan2023fast", "202"), ("guo2017calibration", "70"), ("vovk2012conditional", "25")):
    m = meta(k)
    them("inproceedings", k, author=" and ".join(m["citation_author"]), title=giu_hoa(tex(m["citation_title"][0])), booktitle=m["citation_conference_title"][0],
         series="Proceedings of Machine Learning Research", volume=vol, pages=f"{m['citation_firstpage'][0]}--{m['citation_lastpage'][0]}", year=m["citation_publication_date"][0][:4], publisher="PMLR")
m = meta("elyaniv2010foundations")
them("article", "elyaniv2010foundations", author=" and ".join(m["citation_author"]), title=tex(m["citation_title"][0]), journal=m["citation_journal_title"][0], volume=m["citation_volume"][0],
     pages=f"{m['citation_firstpage'][0]}--{m['citation_lastpage'][0]}", year=m["citation_publication_date"][0][:4])
for k, ax in (("vaswani2017attention", None), ("geifman2017selective", None), ("romano2020classification", None), ("dettmers2022llmint8", "2208.07339"), ("dettmers2023qlora", "2305.14314")):
    m = meta(k); fp = m.get("citation_firstpage", [""])[0]; lp = m.get("citation_lastpage", [""])[0]
    title = ARX[ax]["title"] if ax else m["citation_title"][0]
    them("inproceedings", k, author=" and ".join(m["citation_author"]), title=giu_hoa(tex(title)), booktitle=m["citation_journal_title"][0], volume=m["citation_volume"][0],
         pages=f"{fp}--{lp}" if fp and lp else None, year=m["citation_publication_date"][0][:4], eprint=ax, archiveprefix="arXiv" if ax else None,
         note=("Kỷ yếu ghi tên bài là ``" + tex(m["citation_title"][0]) + "''") if ax and tex(m["citation_title"][0]) != tex(title) else None)
for k, forum, ax in (("zheng2024large", "shr9PXz7T0", "2309.03882"), ("oren2024proving", "KS8mIvetg2", "2310.17623"), ("dettmers2023spqr", "Q1u25ahSuy", "2306.03078")):
    n = next(x for x in J(f"or_{k}.json")["notes"] if x["forum"] == forum); c = n["content"]
    v = lambda x: c[x]["value"] if isinstance(c[x], dict) else c[x]
    assert "ICLR 2024" in v("venue"), v("venue")
    au = [(a if isinstance(a, str) else a.get("fullname") or a.get("name")) for a in v("authors")]
    them("inproceedings", k, author=" and ".join(au), title=giu_hoa(tex(v("title"))), booktitle="International Conference on Learning Representations (ICLR)", year="2024",
         url=f"https://openreview.net/forum?id={forum}", eprint=ax, archiveprefix="arXiv")
for k, ax in (("chen2023accelerating", "2302.01318"), ("shazeer2019fast", "1911.02150"), ("dao2023vnhsge", "2305.12199")):
    a = ARX[ax]
    them("misc", k, author=" and ".join(a["authors"]), title=giu_hoa(tex(a["title"])), year=a["year"], howpublished=f"arXiv:{ax}", eprint=ax, archiveprefix="arXiv")
g = next(x for x in J("cr_gqa_tim.json")["message"]["items"] if x["DOI"].endswith("emnlp-main.298")); a = ARX["2305.13245"]
assert g["title"][0].startswith("GQA")
them("inproceedings", "ainslie2023gqa", author=" and ".join(a["authors"]), title=giu_hoa(tex(a["title"])), booktitle=tex(g["container-title"][0]), year="2023", pages=trang(g["page"]), doi=g["DOI"], eprint="2305.13245", archiveprefix="arXiv")
for khoa, pkg in (("mapie", "mapie"), ("bitsandbytes", "bitsandbytes")):
    m = J(f"pypi_{pkg}.json"); info = m["info"]; up = sorted(u["upload_time"] for u in m["urls"])[0][:10]; y, mo, d = up.split("-")
    urls = {k.lower(): v for k, v in (info.get("project_urls") or {}).items()}
    them("misc", khoa, title="{" + ("MAPIE" if pkg == "mapie" else "bitsandbytes") + "} (thư viện Python), phiên bản " + info["version"], year=y, howpublished="\\url{" + urls["homepage"] + "}",
         note=f"Phát hành trên PyPI ngày {int(d)}/{int(mo)}/{y}; truy cập ngày 30/11/2026")
for khoa, mid in (("gemma4card", "google/gemma-4-E2B-it"), ("qwen35card", "Qwen/Qwen3.5-4B")):
    m = J("hf_" + mid.replace("/", "__") + ".json"); y, mo, d = m["createdAt"][:10].split("-")
    them("misc", khoa, title="Model card của " + mid.replace("_", "\\_"), year=y, howpublished="\\url{https://huggingface.co/" + mid + "}",
         note=f"Kho mô hình tạo ngày {int(d)}/{int(mo)}/{y}; truy cập ngày 30/11/2026")
dau = """% Danh mục tài liệu tham khảo của báo cáo Đề tài 12. DỰNG TỰ ĐỘNG ngày 30/11/2026 từ thông tin lấy ở nguồn gốc:
% Crossref (theo DOI), arXiv, OpenAlex, trang kỷ yếu PMLR / NeurIPS / JMLR (thẻ meta), OpenReview (ICLR 2024), PyPI,
% Hugging Face. Không trường nào ghi theo trí nhớ. Những điều cần biết:
%   - cochran1954some: Crossref và OpenAlex chỉ ghi trang đầu (417), nên không ghi trang cuối;
%   - dettmers2022llmint8: kỷ yếu NeurIPS ghi tên bài "GPT3.int8(): ...", bản arXiv (camera-ready) ghi "LLM.int8(): ...";
%   - levin2017markov: Crossref ghi hai tác giả Levin, Peres; trang nhan đề bản 2 còn ghi đóng góp của E. L. Wilmer;
%   - tên hội nghị ICML/ACML lấy theo thẻ meta của PMLR (không có số thứ tự kỳ hội nghị);
%   - số định lý trong tài liệu gốc CHƯA được đối chiếu, trừ Mệnh đề 4.7 của levin2017markov (bất đẳng thức ghép cặp).
% Dựng lại (cần mạng): python3 tools/tltk_tra.py; python3 tools/tltk_tra2.py; python3 tools/tltk_dung_bib.py report/refs.bib

"""
THU_TU = ["author", "title", "journal", "booktitle", "series", "volume", "number", "pages", "edition", "publisher", "year", "howpublished", "doi", "url", "eprint", "archiveprefix", "note"]
with OUT.open("w", encoding="utf-8") as f:
    f.write(dau)
    for loai, khoa, d in sorted(E, key=lambda x: x[1]):
        if "author" in d:
            d["author"] = d["author"].replace("Ł", "{\\L}").replace("’", "'")    # BibTeX 8 bit cắt nhầm ký tự nhiều byte khi viết tắt tên
        else:
            d["title"] = "{" + d["title"] + "}"; d["key"] = khoa                      # mục không có tác giả: giữ nguyên chữ hoa, có khóa để sắp xếp
        f.write(f"@{loai}{{{khoa},\n" + "".join(f"  {k} = {{{d[k]}}},\n" for k in ["key"] + THU_TU if k in d) + "}\n\n")
print("đã ghi", len(E), "mục vào", OUT)
