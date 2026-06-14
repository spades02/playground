import re
from pathlib import Path
from typing import Tuple


def extract_pdf(file_bytes: bytes) -> str:
    try:
        import pdfplumber
        import io
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
        return "\n\n".join(pages)
    except ImportError:
        raise RuntimeError("pdfplumber not installed — run: pip install pdfplumber")


def extract_html(html_content: str) -> str:
    # Try readability first, fall back to BeautifulSoup, then regex
    try:
        from readability import Document
        doc = Document(html_content)
        content = doc.summary()
        text = re.sub(r'<[^>]+>', ' ', content)
        text = re.sub(r'\s+', ' ', text).strip()
        if len(text) > 100:
            return text
    except Exception:
        pass
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html_content, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)
    except Exception:
        pass
    text = re.sub(r'<[^>]+>', ' ', html_content)
    return re.sub(r'\s+', ' ', text).strip()


def fetch_url(url: str) -> Tuple[str, str]:
    """Returns (content_text, content_type)"""
    try:
        import httpx
    except ImportError:
        raise RuntimeError("httpx not installed — run: pip install httpx")

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()

    content_type = resp.headers.get("content-type", "")

    if "pdf" in content_type or url.lower().endswith(".pdf"):
        text = extract_pdf(resp.content)
        return text, "pdf"
    else:
        text = extract_html(resp.text)
        return text, "html"


def process_upload(filename: str, file_bytes: bytes) -> Tuple[str, str]:
    """Returns (content_text, content_type)"""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_pdf(file_bytes), "pdf"
    elif ext in (".html", ".htm"):
        return extract_html(file_bytes.decode("utf-8", errors="replace")), "html"
    else:
        return file_bytes.decode("utf-8", errors="replace"), "text"
