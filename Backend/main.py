import hashlib
from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from Detectors.text import score_text
from Detectors.pdf import analyze_pdf
from Detectors.image import score_image

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

cache: dict[str, dict] = {}

@app.post("/analyze")
async def analyze(file: UploadFile):
    data = await file.read()
    key = hashlib.sha256(data).hexdigest()
    if key in cache:
        return cache[key]

    ctype = file.content_type or ""
    if ctype == "application/pdf":
        result = analyze_pdf(data)
    elif ctype.startswith("image/"):
        s = score_image(data)
        result = {"type": "image", "segments": [
            {"label": "Image", "score": s}
        ]}
    elif ctype.startswith("text/"):
        s = score_text(data.decode("utf-8", errors="ignore"))
        result = {"type": "text", "segments": [{"label": "Text", "score": s}]}
    else:
        return {"error": f"Unsupported type: {ctype}"}

    # Overall percentage: average of segments that have a score
    scores = [seg["score"] for seg in result["segments"] if seg["score"] is not None]
    result["ai_percent"] = round(100 * sum(scores) / len(scores), 1) if scores else None
    result["note"] = "Estimate only. Not proof of AI use."
    cache[key] = result
    return result