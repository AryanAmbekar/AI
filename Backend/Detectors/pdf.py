import fitz  # PyMuPDF
from Detectors.text import score_text

def analyze_pdf(data: bytes) -> dict:
    doc = fitz.open(stream=data, filetype="pdf")
    segments = []
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        segments.append({
            "label": f"Page {i + 1}",
            "score": score_text(text) if text else None,
        })
    return {"type": "pdf", "segments": segments}