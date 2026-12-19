"""Put the results into the report: docs/report_template.docx -> BD532_Report_filled.docx.

    python tools/fill_report.py --numbers results/report_numbers.json --out BD532_Report_filled.docx

* Every {{KEY}} in the template is replaced by the value of KEY in report_numbers.json
  (made by tools/report_numbers.py). A key without a value stays visible as [รอผล KEY].
* A paragraph that holds only {{FIG_NAME}} becomes the picture in FIGURES[NAME] (if that file exists),
  otherwise a visible note saying which picture to add.
Open the result in Word, check it, then File > Save As > PDF.
"""
import argparse
import html
import json
import os
import re
import shutil
import tempfile
import zipfile

FIGURES = {   # token -> (file, description shown when the file is missing)
    "FIG_EDA": ("eda.png", "กราฟ EDA จาก Cell 4"),
    "FIG_MLFLOW": ("results/mlflow_ui.png", "ภาพหน้าจอ MLflow UI ที่เปิดจาก Cell 6"),
    "FIG_EXPLAIN": ("explain_global.png", "กราฟ Integrated Gradients จาก Cell 9"),
    "FIG_CASE1": ("results/explain_case1.png", "ภาพกรณีที่ 1 จาก Cell 9"),
    "FIG_CASE2": ("results/explain_case2.png", "ภาพกรณีที่ 2 จาก Cell 9"),
    "FIG_CASE3": ("results/explain_case3.png", "ภาพกรณีที่ 3 จาก Cell 9"),
    "FIG_WEBAPP": ("results/webapp.png", "ภาพหน้าจอเว็บแอปที่เปิดจาก Cell 10"),
    "FIG_NEWMAN": ("results/newman.png", "ภาพหน้าจอผล newman / Postman จาก Cell 10"),
}
MAX_W_EMU = 5_760_000          # 16 cm
REL_IMG = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"


def drawing(rid, n, w_px, h_px, name):
    cx = MAX_W_EMU
    cy = int(cx * h_px / max(w_px, 1))
    return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{9000 + n}" name="{name}"/>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{9000 + n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            f'</wp:inline></w:drawing></w:r>')


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def fill(template, numbers, out, root="."):
    N = json.load(open(numbers, encoding="utf-8"))
    tmp = tempfile.mkdtemp()
    with zipfile.ZipFile(template) as z:
        z.extractall(tmp)
    doc_p = os.path.join(tmp, "word", "document.xml")
    rel_p = os.path.join(tmp, "word", "_rels", "document.xml.rels")
    ct_p = os.path.join(tmp, "[Content_Types].xml")
    doc, rels, ct = (open(p, encoding="utf-8").read() for p in (doc_p, rel_p, ct_p))
    if 'Extension="png"' not in ct:
        ct = ct.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)
    added, todo = 0, []

    def fig_para(m):
        nonlocal rels, added
        para, key = m.group(0), m.group(1)
        path, desc = FIGURES.get(key, (None, key))
        full = os.path.join(root, path) if path else None
        if full and os.path.exists(full):
            added += 1
            rid, target = f"rIdFill{added}", f"media/fill_{added}.png"
            shutil.copy(full, os.path.join(tmp, "word", target))
            rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="{REL_IMG}" Target="{target}"/>'
                                "</Relationships>")
            w, h = png_size(full)
            ppr = re.search(r"<w:pPr>.*?</w:pPr>", para, re.S)
            return f"<w:p>{ppr.group(0) if ppr else ''}{drawing(rid, added, w, h, key)}</w:p>"
        todo.append(f"{key}: {path}")
        return para.replace("{{" + key + "}}", html.escape(f"[ใส่ภาพ: {desc} → บันทึกเป็น {path}]"))

    doc = re.sub(r"<w:p[ >](?:(?!</w:p>).)*?\{\{(FIG_[A-Z0-9_]+)\}\}.*?</w:p>", fig_para, doc, flags=re.S)

    def tok(m):
        key = m.group(1)
        v = N.get(key)
        if v is None:
            todo.append(key)
            return html.escape(f"[รอผล {key}]")
        return html.escape(str(v))

    doc = re.sub(r"\{\{([A-Za-z0-9_\-]+)\}\}", tok, doc)
    for p, s in ((doc_p, doc), (rel_p, rels), (ct_p, ct)):
        open(p, "w", encoding="utf-8").write(s)
    if os.path.exists(out):
        os.remove(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(tmp):
            for fn in files:
                full = os.path.join(base, fn)
                z.write(full, os.path.relpath(full, tmp))
    shutil.rmtree(tmp)
    print(f"wrote {out}: {added} figures added")
    if todo:
        print("still to add:", *todo, sep="\n  ")
    return todo


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=os.path.join("docs", "report_template.docx"))
    ap.add_argument("--numbers", default=os.path.join("results", "report_numbers.json"))
    ap.add_argument("--out", default="BD532_Report_filled.docx")
    a = ap.parse_args(argv)
    fill(a.template, a.numbers, a.out)


if __name__ == "__main__":
    main()
