import asyncio
import os
import uuid
from collections import defaultdict
from typing import Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

APP_VERSION = "0.2.0"
API_KEY = os.getenv("AI_API_KEY", "").strip()
API_BASE_URL = os.getenv("AI_API_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
AI_MODEL = os.getenv("AI_MODEL", "gpt-6.2-sol").strip()
MAX_HISTORY_MESSAGES = int(os.getenv("AI_MAX_HISTORY_MESSAGES", "20"))
REQUEST_TIMEOUT = float(os.getenv("AI_REQUEST_TIMEOUT_SECONDS", "60"))

SYSTEM_INSTRUCTIONS = """تو Ai هستی، یک دستیار هوشمند فارسی‌زبان، دقیق، محترمانه و کاربردی.
پاسخ را به زبان پیام کاربر بده؛ اگر کاربر فارسی نوشت، فارسی روان و روشن پاسخ بده.
اگر پاسخ را نمی‌دانی، صادقانه بگو. اطلاعات، منبع یا نتیجه‌ای را که بررسی نکرده‌ای جعل نکن.
درخواست را مرحله‌به‌مرحله حل کن و از توضیحات اضافه و تکراری پرهیز کن.
"""

app = FastAPI(title="Ai Assistant API", version=APP_VERSION)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    conversation_id: str | None = Field(default=None, max_length=128)
    language: str = Field(default="fa", max_length=12)

class ChatResponse(BaseModel):
    reply: str
    conversation_id: str

# Temporary session memory: it survives requests while this server process is running.
# Persistent database-backed memory will be added in a later milestone.
sessions: dict[str, list[dict[str, str]]] = defaultdict(list)
session_lock = asyncio.Lock()

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "Ai",
        "version": APP_VERSION,
        "model_configured": bool(AI_MODEL),
        "api_key_configured": bool(API_KEY),
    }

def extract_output_text(data: dict) -> str:
    # The Responses REST API returns generated text in output message content items.
    chunks: list[str] = []
    for item in data.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text" and isinstance(content.get("text"), str):
                chunks.append(content["text"])
    return "\n".join(chunks).strip()

@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail="AI_API_KEY is not configured on the server.",
        )

    conversation_id = (payload.conversation_id or str(uuid.uuid4())).strip()
    if not conversation_id:
        conversation_id = str(uuid.uuid4())

    async with session_lock:
        history = sessions[conversation_id]
        request_input = history[-MAX_HISTORY_MESSAGES:] + [
            {"role": "user", "content": message}
        ]
        body = {
            "model": AI_MODEL,
            "instructions": SYSTEM_INSTRUCTIONS,
            "input": request_input,
        }

        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
                response = await client.post(
                    f"{API_BASE_URL}/responses",
                    headers={
                        "Authorization": f"Bearer {API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                )
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="AI provider timed out.")
        except httpx.RequestError:
            raise HTTPException(status_code=502, detail="Could not reach AI provider.")

        if response.status_code >= 400:
            # Do not return provider response bodies because they may contain sensitive details.
            if response.status_code in (401, 403):
                raise HTTPException(status_code=502, detail="AI provider rejected the server credentials or permissions.")
            if response.status_code == 429:
                raise HTTPException(status_code=429, detail="AI provider rate limit or quota reached.")
            raise HTTPException(status_code=502, detail=f"AI provider returned HTTP {response.status_code}.")

        try:
            data = response.json()
        except ValueError:
            raise HTTPException(status_code=502, detail="AI provider returned invalid JSON.")

        reply = extract_output_text(data)
        if not reply:
            raise HTTPException(status_code=502, detail="AI provider returned no text response.")

        sessions[conversation_id] = request_input + [{"role": "assistant", "content": reply}]
        # Bound memory per session.
        sessions[conversation_id] = sessions[conversation_id][-MAX_HISTORY_MESSAGES:]

    return ChatResponse(reply=reply, conversation_id=conversation_id)
