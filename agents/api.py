"""

Two endpoints in front of SupportSystem (supportState.py):

  POST /chat               send one customer message, get the reply
  GET  /chat/{thread_id}   read back a conversation (to restore a chat after a page refresh)

Run it from this folder (the files import each other by name):

    uvicorn api:app --reload

Use ONE worker for now: conversations are kept in memory (InMemorySaver)

Environment:
    OPENAI_API_KEY   read by the agents (keep it on the server only)
    CORS_ORIGINS     comma-separated frontend addresses allowed to call this API
                     (default: common local dev servers)
"""
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from SupportState import SupportSystem

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 2000
THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5500,http://localhost:5500"
SERVER_ERROR = "Something went wrong. Please try again."


# --------------------------------------------------------------------------
# Request / response shapes
# --------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(description="The customer's message")
    thread_id: str | None = Field(
        default=None,
        pattern=THREAD_ID_PATTERN,
        description="Conversation id. Leave out to start a new conversation; the reply returns the new id.",
    )

    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be empty")
        if len(value) > MAX_MESSAGE_CHARS:
            raise ValueError(f"message must be at most {MAX_MESSAGE_CHARS} characters")
        return value


class ChatResponse(BaseModel):
    reply: str = Field(description="What to show the customer")
    thread_id: str = Field(description="Send this back with the next message")
    ticket_id: str | None = Field(default=None, description="Set when the case was passed to a human agent")
    route: str | None = Field(default=None, description="Which agent handled the message (useful for debugging)")


class HistoryMessage(BaseModel):
    role: Literal["customer", "agent"]
    text: str


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage]


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
def create_app(system: SupportSystem | None = None) -> FastAPI:
    """Build the app. Pass a ready `system` (used by tests); otherwise one is
    created once, when the server starts, and shared by every request."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.system is None:
            app.state.system = SupportSystem()
        yield

    app = FastAPI(title="Customer Support Agent API", lifespan=lifespan)
    app.state.system = system

    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, request: Request):
        thread_id = body.thread_id or uuid.uuid4().hex
        try:
            state = request.app.state.system.run(body.message, thread_id)
        except Exception:
            logger.exception("chat failed for thread %s", thread_id)
            raise HTTPException(status_code=500, detail=SERVER_ERROR)
        return ChatResponse(
            reply=state["reply"],
            thread_id=thread_id,
            ticket_id=state.get("ticket_id"),
            route=state.get("route"),
        )

    @app.get("/chat/{thread_id}", response_model=HistoryResponse)
    def history(thread_id: str, request: Request):
        if not re.fullmatch(THREAD_ID_PATTERN, thread_id):
            raise HTTPException(status_code=422, detail="Invalid thread_id")
        try:
            messages = request.app.state.system.history(thread_id)
        except Exception:
            logger.exception("history failed for thread %s", thread_id)
            raise HTTPException(status_code=500, detail=SERVER_ERROR)
        if not messages:
            raise HTTPException(status_code=404, detail="No conversation found for this thread_id")
        return HistoryResponse(
            thread_id=thread_id,
            messages=[
                HistoryMessage(
                    role="customer" if m.type == "human" else "agent",
                    text=str(m.content),
                )
                for m in messages
            ],
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000)
