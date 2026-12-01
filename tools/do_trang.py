"""Đo số trang THẬT của từng mục báo cáo và của cả báo cáo bằng Tectonic.

CÁCH DÙNG (chạy từ thư mục gốc của repo; cần lệnh tectonic)
  python3 tools/do_trang.py                  # mọi mục + cả báo cáo (có và không có phụ lục)
  python3 tools/do_trang.py B1_conformal D2_ghi_nho      # chỉ các mục nêu tên (không đuôi .tex)
  python3 tools/do_trang.py --tong           # chỉ cả báo cáo

Mỗi mục được biên dịch RIÊNG với đúng phần khai báo của report/main.tex (mọi thứ trước \\begin{document}); số trang
= số trang đầy + phần đã dùng của trang cuối (\\pagetotal / \\pagegoal), nên có phần lẻ (script tự kết thúc đoạn cuối bằng \\par trước khi đo). Tham chiếu chéo sang mục
khác hiện "??" trong bản biên dịch riêng: không ảnh hưởng đáng kể tới độ dài. Với cả báo cáo, script in số trang
của thân bài (đọc dòng THANBAI mà main.tex ghi ra), tổng số trang, số tham chiếu chưa định nghĩa và số chỗ tràn lề.
Tệp trung gian nằm ở một thư mục tạm, không ghi gì vào repo.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REPORT = REPO / "report"


def bien_dich(tep: Path, thu_muc: Path) -> str:
    r = subprocess.run(["tectonic", "--keep-logs", "--outdir", str(thu_muc), str(tep)], capture_output=True, text=True)
    log = thu_muc / (tep.stem + ".log")
    return (log.read_text(encoding="utf-8", errors="replace") if log.exists() else "") + "\n" + r.stderr


def do_muc(ten: str, khai_bao: str, tam: Path, thu_muc: str = "sections") -> float:
    nguon = REPORT / thu_muc / f"{ten}.tex"
    than = (khai_bao + "\n\\begin{document}\n\\setcounter{section}{1}\n"
            f"\\input{{{nguon}}}\n"
            "\\par\\typeout{DOTRANG \\thepage\\space\\the\\pagetotal\\space\\the\\pagegoal}\n\\end{document}\n")
    tep = tam / f"do_{thu_muc}_{ten}.tex"
    tep.write_text(than, encoding="utf-8")
    log = bien_dich(tep, tam)
    m = re.search(r"DOTRANG (\d+) ([\d.]+)pt ([\d.]+)pt", log)
    if not m:
        loi = [l for l in log.splitlines() if l.startswith("!") or "error" in l.lower()][:5]
        raise SystemExit(f"{ten}: không biên dịch được: {loi}")
    trang, da_dung, cao = int(m.group(1)), float(m.group(2)), float(m.group(3))
    return trang - 1 + (da_dung / cao if cao else 0.0)


def do_ca_bao_cao(tam: Path, co_phu_luc: bool) -> dict:
    s = (REPORT / "main.tex").read_text(encoding="utf-8")
    s, n = re.subn(r"(?m)^\\phulucfalse|^\\phuluctrue", lambda m: "\\phuluctrue" if co_phu_luc else "\\phulucfalse", s)
    assert n == 1, "main.tex phải có đúng một dòng bắt đầu bằng \\phuluctrue hoặc \\phulucfalse"
    s = s.replace("\\input{sections/", f"\\input{{{REPORT}/sections/").replace("\\input{appendix/", f"\\input{{{REPORT}/appendix/")
    s = re.sub(r"\\IfFileExists\{(sections|appendix)/", lambda m: f"\\IfFileExists{{{REPORT}/{m.group(1)}/", s)
    s = s.replace("\\IfFileExists{refs.bib}", f"\\IfFileExists{{{REPORT}/refs.bib}}").replace("\\bibliography{refs}", f"\\bibliography{{{REPORT}/refs}}")
    s = s.replace("{hinh/", f"{{{REPORT}/hinh/")                       # ảnh của trang bìa (logo): bản sao biên dịch ở thư mục tạm
    tep = tam / ("ca_co_pl.tex" if co_phu_luc else "ca_khong_pl.tex")
    tep.write_text(s, encoding="utf-8")
    log = bien_dich(tep, tam)
    than_bai = re.findall(r"THANBAI (\d+)", log)
    lap = re.findall(r"THANBAI \d+ ([\d.]+)pt ([\d.]+)pt", log)
    tong = re.search(r"Output written on .*?\((\d+) pages", log)
    so_bia = re.findall(r"SOBIA (\d+)", log)                             # số trang bìa không đánh số (bìa chính, bìa phụ nếu bật)
    return {"than_bai": int(than_bai[-1]) + (int(so_bia[-1]) if so_bia else 1) if than_bai else None,
            "tong": int(tong.group(1)) if tong else None,
            "so_bia": int(so_bia[-1]) if so_bia else 1,
            "trang_cuoi": round(float(lap[-1][0]) / float(lap[-1][1]), 2) if lap else None,
            "chua_dinh_nghia": sorted(set(re.findall(r"Reference `([^']+)' on page", log))),
            "tran_le": len(re.findall(r"Overfull \\hbox", log))}


def main() -> None:
    doi_so = [a for a in sys.argv[1:] if not a.startswith("--")]
    chi_tong = "--tong" in sys.argv
    khai_bao = (REPORT / "main.tex").read_text(encoding="utf-8").split("\\begin{document}")[0]
    with tempfile.TemporaryDirectory() as d:
        tam = Path(d)
        if not chi_tong:
            ten_muc = doi_so or sorted(p.stem for p in (REPORT / "sections").glob("*.tex"))
            tong = 0.0
            for ten in ten_muc:
                x = do_muc(ten, khai_bao, tam)
                tong += x
                pl = REPORT / "appendix" / f"{ten}.tex"
                them = f"   (phụ lục: {do_muc(ten, khai_bao, tam, 'appendix'):.2f})" if pl.exists() else ""
                print(f"{ten:28s} {x:5.2f} trang{them}")
            print(f"{'TỔNG các mục đã đo':28s} {tong:5.2f} trang")
        if chi_tong or not doi_so:
            for co in (False, True):
                r = do_ca_bao_cao(tam, co)
                print(f"cả báo cáo, {'CÓ' if co else 'KHÔNG'} phụ lục: thân bài (bìa, mục lục, các phần, tài liệu) {r['than_bai']} trang, trong đó {r['so_bia']} trang bìa; "
                      f"trang cuối của thân bài đã dùng {r['trang_cuoi']}; tổng {r['tong']} trang; tràn lề {r['tran_le']} chỗ; tham chiếu chưa định nghĩa: {r['chua_dinh_nghia'] or 'không'}")


if __name__ == "__main__":
    main()
