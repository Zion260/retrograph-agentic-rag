from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    customer_id: str = Field(default="u_1001", max_length=40)


class SessionCreateRequest(BaseModel):
    customer_id: str = Field(default="u_1001", max_length=40)
    title: str = Field(default="新的对话", max_length=80)


class FeedbackRequest(BaseModel):
    session_id: str
    message_id: str | None = None
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=500)
