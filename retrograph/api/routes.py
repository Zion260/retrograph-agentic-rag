"""FastAPI routes: JSON chat, SSE streaming, sessions and knowledge."""

from __future__ import annotations

import html
import json
from datetime import datetime
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from ..config import get_settings
from ..database import now_local
from ..services import commerce, sessions as session_service
from ..services.chat import ChatService
from .schemas import ChatRequest, FeedbackRequest, SessionCreateRequest

router = APIRouter(prefix="/api")


def service(request: Request) -> ChatService:
    return request.app.state.chat_service


def _customer(customer_id: str) -> dict[str, Any]:
    customer = commerce.get_customer(customer_id)
    if not customer:
        raise HTTPException(status_code=404, detail="客户不存在")
    return customer


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    svc = service(request)
    settings = get_settings()
    return {
        "status": "ok",
        "app": settings.app_name,
        "mode": settings.mode,
        "model": settings.llm_model if settings.llm_enabled else "deterministic-demo",
        "started_at": svc.started_at.isoformat(),
        "now": now_local().isoformat(),
        "rag": svc.retriever.stats(),
        "tools": 9,
    }


@router.get("/bootstrap")
async def bootstrap(
    request: Request,
    customer_id: str = Query(default="u_1001", max_length=40),
) -> dict[str, Any]:
    if not commerce.get_customer(customer_id):
        customer_id = get_settings().demo_customer_id
    return service(request).bootstrap(customer_id)


@router.post("/chat")
async def chat(request: Request, payload: ChatRequest) -> dict[str, Any]:
    _customer(payload.customer_id)
    result = await service(request).chat(
        payload.message,
        session_id=payload.session_id,
        customer_id=payload.customer_id,
    )
    return result.to_dict()


@router.post("/chat/stream")
async def chat_stream(request: Request, payload: ChatRequest) -> StreamingResponse:
    _customer(payload.customer_id)
    svc = service(request)

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for event, data in svc.stream_chat(
                payload.message,
                session_id=payload.session_id,
                customer_id=payload.customer_id,
            ):
                yield f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"
        except Exception as exc:
            payload_data = {
                "message": "服务暂时不可用，请稍后重试。",
                "detail": f"{exc.__class__.__name__}",
            }
            yield f"event: error\ndata: {json.dumps(payload_data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/sessions")
async def list_sessions(
    request: Request,
    customer_id: str = Query(default="u_1001", max_length=40),
) -> dict[str, Any]:
    _customer(customer_id)
    return {"sessions": session_service.list_sessions(customer_id, limit=20)}


@router.post("/sessions")
async def create_session(request: Request, payload: SessionCreateRequest) -> dict[str, Any]:
    _customer(payload.customer_id)
    return session_service.create_session(payload.customer_id, payload.title)


@router.get("/sessions/{session_id}")
async def get_session(
    request: Request,
    session_id: str,
    customer_id: str = Query(default="u_1001", max_length=40),
) -> dict[str, Any]:
    payload = service(request).get_session_payload(session_id, customer_id)
    if not payload:
        raise HTTPException(status_code=404, detail="会话不存在")
    return payload


@router.delete("/sessions/{session_id}")
async def delete_session(
    request: Request,
    session_id: str,
    customer_id: str = Query(default="u_1001", max_length=40),
) -> dict[str, Any]:
    if not session_service.delete_session(session_id, customer_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True}


@router.post("/feedback")
async def feedback(payload: FeedbackRequest) -> dict[str, Any]:
    session_service.add_feedback(
        payload.session_id, payload.message_id, payload.rating, payload.comment
    )
    return {"ok": True}


@router.get("/knowledge/{doc_id}")
async def knowledge_document(request: Request, doc_id: str) -> dict[str, Any]:
    kb = service(request).kb
    doc = kb.doc(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    return {
        "id": doc.id,
        "title": doc.title,
        "category": doc.category,
        "tags": doc.tags,
        "product_ids": doc.product_ids,
        "updated_at": doc.updated_at,
        "sections": [
            {"id": section.id, "title": section.title, "content": section.content}
            for section in doc.sections
        ],
    }


@router.get("/catalog")
async def catalog(
    request: Request,
    query: str = Query(default="", max_length=80),
    limit: int = Query(default=8, ge=1, le=20),
) -> dict[str, Any]:
    products = commerce.list_products(query, limit=limit)
    return {"products": products, "count": len(products)}


@router.get("/orders/{order_id}")
async def order_detail(
    request: Request,
    order_id: str,
    customer_id: str = Query(default="u_1001", max_length=40),
) -> dict[str, Any]:
    _customer(customer_id)
    result = commerce.get_order(customer_id, order_id)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("message", "订单不存在"))
    return result


@router.get("/invoices/{order_id}")
async def invoice_download(
    request: Request,
    order_id: str,
    customer_id: str = Query(default="u_1001", max_length=40),
) -> HTMLResponse:
    _customer(customer_id)
    result = commerce.get_order(customer_id, order_id)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail="订单不存在")
    order = result["order"]
    if order.get("invoice_status") != "已开票":
        raise HTTPException(status_code=409, detail="该订单尚未开具发票")
    rows = "".join(
        f"<tr><td>{html.escape(item['name'])}</td><td>{item['qty']}</td><td>¥{item['price']:.2f}</td></tr>"
        for item in order.get("items", [])
    )
    issued = datetime.now().strftime("%Y-%m-%d")
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>电子发票 {order_id}</title>
<style>
body{{font-family:-apple-system,"Microsoft YaHei",sans-serif;background:#f5f3ee;padding:40px;color:#20231f}}
.invoice{{max-width:720px;margin:auto;background:#fff;padding:40px;border-radius:18px;box-shadow:0 10px 40px rgba(0,0,0,.06)}}
h1{{font-size:22px;margin:0 0 8px}} .muted{{color:#7a7f76;font-size:13px}}
table{{width:100%;border-collapse:collapse;margin:28px 0}} th,td{{text-align:left;padding:12px 8px;border-bottom:1px solid #e9e5dc}}
.total{{text-align:right;font-size:20px;font-weight:700;margin-top:18px}} .badge{{display:inline-block;background:#e8f2e5;color:#2f6b3a;padding:4px 10px;border-radius:99px;font-size:12px}}
</style></head><body><div class="invoice">
<h1>澄屿严选 · 电子普通发票</h1><div class="muted">发票编号：INV-{order_id[-6:]}-{issued.replace('-', '')}</div>
<p><span class="badge">已开票</span></p>
<p>购买方：{html.escape(order.get('receiver', ''))}<br>开票日期：{issued}<br>订单号：{order_id}</p>
<table><thead><tr><th>商品</th><th>数量</th><th>金额</th></tr></thead><tbody>{rows}</tbody></table>
<div class="total">价税合计：¥{order['payable']:.2f}</div>
<p class="muted">本文件为演示环境生成的电子发票样式，仅用于产品演示，不作为真实报销凭证。</p>
</div></body></html>"""
    return HTMLResponse(
        content=document,
        headers={
            "Content-Disposition": f'attachment; filename="invoice-{order_id}.html"'
        },
    )
