import os
from collections import defaultdict, deque
from time import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import OpenAI

APP_NAME = "Perry's Orbit API"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6.3-astra")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

app = FastAPI(title=APP_NAME, version="0.1.0")

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "https://emmaperry312-lang.github.io"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Prototype-only in-memory rate limit. A production app needs shared rate
# limiting, authentication, monitoring, and abuse protection.
requests_by_ip = defaultdict(deque)
RATE_LIMIT = 20
WINDOW_SECONDS = 60

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=12)

@app.middleware("http")
async def basic_rate_limit(request: Request, call_next):
    if request.url.path == "/chat" and request.method == "POST":
        ip = request.client.host if request.client else "unknown"
        now = time()
        recent = requests_by_ip[ip]
        while recent and now - recent[0] > WINDOW_SECONDS:
            recent.popleft()
        if len(recent) >= RATE_LIMIT:
            raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute.")
        recent.append(now)
    return await call_next(request)

@app.get("/")
def root():
    return {"name": APP_NAME, "status": "online", "message": "Perry's Orbit backend is running."}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "ai_configured": bool(OPENAI_API_KEY),
        "model": OPENAI_MODEL
    }

@app.post("/chat")
def chat(payload: ChatRequest):
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="AI is not configured yet. Add OPENAI_API_KEY to the backend environment."
        )

    client = OpenAI(api_key=OPENAI_API_KEY)

    conversation = [
        {"role": item.role, "content": item.content}
        for item in payload.messages
    ]

    try:
        response = client.responses.create(
            model=OPENAI_MODEL,
            instructions=(
                "You are Perry's Orbit, a helpful, clear, friendly personal AI. "
                "Help people think, learn, plan, create, and accomplish tasks. "
                "Be honest about uncertainty. Do not claim to have completed actions "
                "that you have not actually performed. Ask for confirmation before "
                "any consequential real-world action. Keep responses age-appropriate."
            ),
            input=conversation,
        )
        answer = response.output_text
        if not answer:
            raise HTTPException(status_code=502, detail="The AI returned an empty response.")
        return {"reply": answer}
    except HTTPException:
        raise
    except Exception:
        # Do not expose API keys, provider responses, or server internals.
        raise HTTPException(status_code=502, detail="Perry's Orbit could not get an AI reply. Please try again.")
