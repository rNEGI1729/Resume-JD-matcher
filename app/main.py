from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

from .pdf_utils import extract_text_from_pdf
from .matcher import match_resume_jd

app = FastAPI(title="Resume–JD Matcher")

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
def home():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/match")
async def match_resume(
    resume: UploadFile = File(...),
    job_description: UploadFile = File(...)
):
    resume_text = extract_text_from_pdf(resume.file)
    jd_text = extract_text_from_pdf(job_description.file)

    score, matched, missing, explanation = match_resume_jd(
        resume_text, jd_text
    )

    return {
        "match_score": score,
        "matched_skills": matched,
        "missing_skills": missing,
        "explanation": explanation
    }
