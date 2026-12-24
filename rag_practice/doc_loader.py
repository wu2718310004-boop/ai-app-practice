# -*- coding: utf-8 -*-
"""文档导入：把 txt / md / docx / pdf 读成 rag.DOCUMENTS 兼容的文档列表。

支持：
- .txt / .md：UTF-8 文本；Markdown 取第一个 `# 标题` 作为 title，其余作为正文
- .docx：python-docx 提取段落 + 表格（每行转成 `单元格 | 单元格`）
- .pdf：pypdf 逐页 extract_text()；空文本（扫描件/图片）会明确报错，不做 OCR
输出：[{"id": "D001", "title": "...", "text": "...", "source_path": "...", "source_type": "pdf"}]

边界：只做纯文本提取；不保留 PDF 版式/复杂表格结构；扫描件需 OCR（未做）；加密/损坏文件会报错。
这是个人练习项目文档导入，不是企业级解析系统。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

SUPPORTED_EXTS = {".txt", ".md", ".docx", ".pdf"}


class DocLoadError(Exception):
    """可预期的文档读取错误。"""


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def _load_txt(path: Path) -> Dict[str, str]:
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="gbk", errors="ignore")
    return {"title": path.stem, "text": _clean_text(raw)}


def _load_md(path: Path) -> Dict[str, str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    title = path.stem
    body_lines = []
    title_taken = False
    for line in raw.splitlines():
        if not title_taken and re.match(r"^\s*#\s+\S", line):
            title = re.sub(r"^\s*#\s+", "", line).strip()
            title_taken = True
            continue
        body_lines.append(line)
    text = _clean_text("\n".join(body_lines))
    return {"title": title, "text": text or _clean_text(raw)}


def _load_docx(path: Path) -> Dict[str, str]:
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover
        raise DocLoadError("未安装 python-docx，无法读取 docx") from exc
    try:
        doc = Document(str(path))
    except Exception as exc:  # noqa: BLE001
        raise DocLoadError(f"docx 解析失败: {exc}") from None
    parts: List[str] = []
    for p in doc.paragraphs:
        if p.text and p.text.strip():
            parts.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    text = _clean_text("\n".join(parts))
    if not text:
        raise DocLoadError("docx 未提取到文本")
    return {"title": path.stem, "text": text}


def _load_pdf(path: Path) -> Dict[str, str]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise DocLoadError("未安装 pypdf，无法读取 pdf") from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001
                raise DocLoadError("PDF 已加密，无法读取") from exc
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
    except DocLoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DocLoadError(f"pdf 解析失败: {exc}") from None
    text = _clean_text("\n".join(pages))
    if not text:
        raise DocLoadError("PDF 未提取到文本（可能是扫描件/图片，需要 OCR，未支持）")
    return {"title": path.stem, "text": text}


def load_document(path: str | Path, doc_id: str = "D001") -> Dict[str, str]:
    """读取单个文件，返回 rag.DOCUMENTS 兼容 dict（多出 source_path/source_type）。"""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise DocLoadError(f"文件不存在: {p}")
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise DocLoadError(f"不支持的扩展名 {ext}（支持 {sorted(SUPPORTED_EXTS)}）")
    if ext == ".txt":
        data = _load_txt(p)
    elif ext == ".md":
        data = _load_md(p)
    elif ext == ".docx":
        data = _load_docx(p)
    else:
        data = _load_pdf(p)
    return {"id": doc_id, "title": data["title"], "text": data["text"],
            "source_path": str(p), "source_type": ext.lstrip(".")}


def load_documents(paths: Iterable[str | Path], start_id: int = 1) -> List[Dict[str, str]]:
    """按给定顺序读取多个文件，自动编号 D001、D002..."""
    docs: List[Dict[str, str]] = []
    for i, path in enumerate(paths, start=start_id):
        docs.append(load_document(path, doc_id=f"D{i:03d}"))
    return docs


def load_documents_from_dir(directory: str | Path) -> List[Dict[str, str]]:
    """读取目录下全部支持的文档（按文件名排序，跳过隐藏文件）。"""
    d = Path(directory)
    if not d.is_dir():
        raise DocLoadError(f"目录不存在: {d}")
    files = sorted(p for p in d.iterdir()
                   if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
                   and not p.name.startswith("."))
    return load_documents(files)


def main(argv: Optional[List[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("用法: python doc_loader.py <文件或目录> [...]")
        return 2
    out = []
    for arg in args:
        p = Path(arg)
        try:
            if p.is_dir():
                docs = load_documents_from_dir(p)
            else:
                docs = [load_document(p, doc_id="D001")]
        except DocLoadError as exc:
            print(f"[错误] {arg}: {exc}", file=sys.stderr)
            return 1
        for d in docs:
            out.append({k: (len(v) if k == "text" else v) for k, v in d.items()})
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
