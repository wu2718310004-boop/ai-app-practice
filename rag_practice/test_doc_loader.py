# -*- coding: utf-8 -*-
"""文档导入测试：txt/md/docx/pdf + 目录批量 + 错误处理。"""
import pytest

from doc_loader import (DocLoadError, load_document, load_documents_from_dir)
import rag


def _make_pdf(path, text_lines):
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path))
    y = 720
    for line in text_lines:
        c.setFont("Helvetica", 12)
        c.drawString(72, y, line)
        y -= 20
    c.showPage()
    c.save()


def test_markdown_and_txt(tmp_path):
    md = tmp_path / "展厅介绍.md"
    md.write_text("# 展厅参观\n展厅开放时间为上午9点至下午5点。\n访客需要登记。\n", encoding="utf-8")
    d = load_document(md, "D001")
    assert d["title"] == "展厅参观"
    assert "9点至下午5点" in d["text"]
    assert d["source_type"] == "md"

    txt = tmp_path / "机器人说明.txt"
    txt.write_text("机器人支持站立和挥手等动作。", encoding="utf-8")
    d2 = load_document(txt, "D002")
    assert d2["title"] == "机器人说明"
    assert "挥手" in d2["text"]


def test_docx_paragraph_and_table(tmp_path):
    from docx import Document
    p = tmp_path / "参观须知.docx"
    doc = Document()
    doc.add_paragraph("展厅参观须知")
    doc.add_paragraph("团队参观请提前一天预约。")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "开放时间"
    table.rows[0].cells[1].text = "上午9点至下午5点"
    doc.save(str(p))
    d = load_document(p, "D001")
    assert "团队参观请提前一天预约" in d["text"]
    assert "开放时间 | 上午9点至下午5点" in d["text"]
    assert d["source_type"] == "docx"


def test_pdf_extract_and_empty_pdf_error(tmp_path):
    pdf = tmp_path / "policy.pdf"
    _make_pdf(pdf, ["Exhibition opens at 9 AM and closes at 5 PM.",
                    "Visitors should register at the front desk."])
    d = load_document(pdf, "D001")
    assert "9 AM" in d["text"] and "front desk" in d["text"]
    assert d["source_type"] == "pdf"

    empty = tmp_path / "scan_blank.pdf"
    _make_pdf(empty, [])
    with pytest.raises(DocLoadError):
        load_document(empty, "D002")


def test_load_dir_and_build_index(tmp_path):
    (tmp_path / "a.md").write_text("# 展厅\n展厅旅游预约需要提前办理。", encoding="utf-8")
    (tmp_path / "b.txt").write_text("服务热线电话是12345。", encoding="utf-8")
    (tmp_path / "ignore.bin").write_bytes(b"xx")
    docs = load_documents_from_dir(tmp_path)
    assert len(docs) == 2
    assert {d["id"] for d in docs} == {"D001", "D002"}
    idx = rag.build_index(docs)
    assert len(idx) >= 2
    assert any("预约" in c.text for c in idx)


def test_unsupported_extension_raises(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"xx")
    with pytest.raises(DocLoadError):
        load_document(p)
