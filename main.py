import os
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import our custom educational modules
import qna
import explanation_module
import quiz_module
import summary_module
import learning_path

app = FastAPI(
    title="EduGenie - AI Educational Hub",
    description="FastAPI application powered by Gemini 1.5 Pro and LaMini-Flan-T5 for interactive student learning.",
    version="1.0.0"
)

# Start loading the local LaMini model in a background thread at startup
@app.on_event("startup")
def startup_event():
    explanation_module.start_loading_in_background()

# Create templates and static dirs paths relative to project root
current_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(current_dir, "static")
templates_dir = os.path.join(current_dir, "templates")

# Ensure static and templates folders exist
os.makedirs(static_dir, exist_ok=True)
os.makedirs(templates_dir, exist_ok=True)

# Mount static files and setup templates
app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=templates_dir)

# --- Pydantic Schemas for API Requests ---

class QARequest(BaseModel):
    question: str
    context: Optional[str] = ""

class ExplainRequest(BaseModel):
    concept: str
    depth: Optional[str] = "medium"

class QuizRequest(BaseModel):
    topic: str
    difficulty: Optional[str] = "medium"

class SummarizeRequest(BaseModel):
    text: str
    length: Optional[str] = "medium"

class RecommendRequest(BaseModel):
    topic: str
    skill_level: Optional[str] = "beginner"
    time_commitment: Optional[str] = "30 mins/day"
    goals: Optional[str] = ""

# --- Routes ---

@app.get("/", response_class=HTMLResponse)
def read_root(request: Request):
    """Renders the main EduGenie educational page."""
    # Check if Gemini key is set so we can display a warning banner in UI if missing
    gemini_key_configured = os.getenv("GEMINI_API_KEY") is not None
    return templates.TemplateResponse(
        "index.html", 
        {
            "request": request, 
            "gemini_configured": gemini_key_configured,
            "lamini_status": explanation_module.get_loading_status()
        }
    )

@app.get("/model-status")
def model_status():
    """Endpoint for frontend to check local LaMini model download status."""
    return explanation_module.get_loading_status()

@app.post("/qa")
def post_qa(request: QARequest):
    """Endpoint for Question Answering using Gemini 1.5 Pro."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    answer = qna.get_answer(request.question, request.context)
    return {"success": True, "answer": answer}

@app.post("/explain")
def post_explain(request: ExplainRequest):
    """Endpoint for Concept Explanation using LaMini-Flan-T5 (with Gemini fallback)."""
    if not request.concept.strip():
        raise HTTPException(status_code=400, detail="Concept name cannot be empty.")
    result = explanation_module.get_explanation(request.concept, request.depth)
    return result

@app.post("/quiz")
def post_quiz(request: QuizRequest):
    """Endpoint for generating a 3-MCQ quiz using Gemini 1.5 Pro."""
    if not request.topic.strip():
        raise HTTPException(status_code=400, detail="Topic cannot be empty.")
    result = quiz_module.generate_quiz(request.topic, request.difficulty)
    return result

@app.post("/summarize")
def post_summarize(request: SummarizeRequest):
    """Endpoint for text summarization using Gemini 1.5 Pro."""
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text to summarize cannot be empty.")
    result = summary_module.generate_summary(request.text, request.length)
    return result

@app.post("/learn/recommendations")
def post_recommendations(request: RecommendRequest):
    """Endpoint for personalized learning recommendations using Gemini 1.5 Pro."""
    if not request.topic.strip():
        raise HTTPException(status_code=400, detail="Topic of interest cannot be empty.")
    result = learning_path.get_recommendations(
        topic=request.topic,
        skill_level=request.skill_level,
        time_commitment=request.time_commitment,
        goals=request.goals
    )
    return result
