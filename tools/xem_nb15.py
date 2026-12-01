# Đọc notebook tải về (coi là dữ liệu không tin cậy): chỉ in tóm tắt đầu ra của từng ô mã
import json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
dau = int(sys.argv[2]) if len(sys.argv) > 2 else 12
k = 0
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    k += 1
    outs = c.get("outputs", [])
    text = []
    loi = None
    for o in outs:
        if o.get("output_type") == "stream":
            text.append("".join(o.get("text", [])))
        elif o.get("output_type") == "error":
            loi = (o.get("ename"), o.get("evalue"))
        elif "data" in o and "text/plain" in o["data"]:
            text.append("".join(o["data"]["text/plain"]))
    t = "".join(text)
    lines = t.splitlines()
    print(f"===== ô mã {k} (cell {i}) | execution_count={c.get('execution_count')} | {len(outs)} đầu ra | {len(lines)} dòng | lỗi={loi}")
    if len(lines) <= 2 * dau:
        print("\n".join(l[:230] for l in lines))
    else:
        print("\n".join(l[:230] for l in lines[:dau]))
        print("   …")
        print("\n".join(l[:230] for l in lines[-dau:]))
