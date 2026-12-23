from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf", ".docx"}

def load_document(path: str | Path) -> list[dict]:
    """Return page/section records with text and source metadata."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix}")
    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        return [{"text": text, "page": None}]
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install pypdf to read PDF files.") from exc
        reader = PdfReader(str(path))
        return [{"text": page.extract_text() or "", "page": i + 1}
                for i, page in enumerate(reader.pages)]
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("Install python-docx to read DOCX files.") from exc
        doc = Document(str(path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [{"text": text, "page": None}]
    raise ValueError(f"Unsupported file type: {suffix}")
