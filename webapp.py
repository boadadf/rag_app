import logging
from typing import List, Optional

from fastapi import FastAPI, Request, Form, HTTPException
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse, HTMLResponse
from starlette.middleware.sessions import SessionMiddleware

from main import (
    ask_with_debug,
    get_embedder,
    load_single_index
)

from llama_cpp import Llama

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("project_ai_web")

app = FastAPI()

app.add_middleware(
    SessionMiddleware,
    secret_key="change-this-to-a-long-random-string"
)

app.mount("/static", StaticFiles(directory="static"), name="static")

USERNAME = "admin"
PASSWORD = "project123123"

embedder = None
code_index = None
code_meta = None
code_bm25 = None
docs_index = None
docs_meta = None
docs_bm25 = None
llm = None

class Question(BaseModel):
    question: str

class RetrievedChunk(BaseModel):
    source_type: str
    file: str
    chunk_id: int
    score: float
    text: str
    match_type: Optional[str] = None

class AskResponse(BaseModel):
    answer: str
    code_results: List[RetrievedChunk]
    docs_results: List[RetrievedChunk]
    context_results: List[RetrievedChunk]

def is_logged_in(request: Request) -> bool:
    return request.session.get("logged_in", False)

@app.on_event("startup")
def startup_event():
    global embedder, code_index, code_meta, code_bm25
    global docs_index, docs_meta, docs_bm25, llm

    logger.info("Starting application initialization...")
    logger.info("Loading embedding model...")
    embedder = get_embedder()

    logger.info("Loading code index...")
    code_index, code_meta, code_bm25 = load_single_index("/opt/sng_ai_project_assistant/dataset/code")

    logger.info("Loading docs index...")
    docs_index, docs_meta, docs_bm25 = load_single_index("/opt/sng_ai_project_assistant/dataset/docs")

    logger.info("Loading GGUF model...")
    llm = Llama(
        model_path="/opt/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        n_gpu_layers=20,
        n_ctx=4096,
        verbose=True
    )

    logger.info("Startup complete. Models and indexes are ready.")

@app.get("/login")
def login_page():
    return FileResponse("static/login.html")

@app.post("/login")
async def do_login(request: Request, username: str = Form(...), password: str = Form(...)):
    if username == USERNAME and password == PASSWORD:
        request.session["logged_in"] = True
        request.session["username"] = username
        return RedirectResponse(url="/", status_code=303)

    return HTMLResponse(
        """
        <html>
        <body style="font-family: Arial, sans-serif; margin:40px;">
            <h3>Login failed</h3>
            <p>Invalid username or password.</p>
            <a href="/login">Try again</a>
        </body>
        </html>
        """,
        status_code=401
    )

@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=303)

@app.get("/")
def homepage(request: Request):
    if not is_logged_in(request):
        return RedirectResponse(url="/login", status_code=303)
    return FileResponse("static/index.html")

@app.post("/ask", response_model=AskResponse)
def ask_question(q: Question, request: Request):
    if not is_logged_in(request):
        raise HTTPException(status_code=401, detail="Not authenticated")

    return ask_with_debug(
        llm, embedder,
        code_index, code_meta, code_bm25,
        docs_index, docs_meta, docs_bm25,
        q.question
    )
