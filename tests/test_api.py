from __future__ import annotations

import json

from fastapi.testclient import TestClient

from retrograph.app import app


def test_health_and_bootstrap():
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["rag"]["documents"] >= 10
        boot = client.get("/api/bootstrap?customer_id=u_1001").json()
        assert boot["customer"]["name"] == "林小满"
        assert len(boot["orders"]) >= 4
        assert boot["app"]["mode"] == "demo"


def test_chat_endpoint():
    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            json={"message": "我的耳机到哪了？", "customer_id": "u_1001"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["answer"]
        assert payload["route"] == "tool"
        assert payload["suggestions"]


def test_sse_stream():
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"message": "电子发票怎么开？", "customer_id": "u_1001"},
        ) as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers["content-type"]
            events = []
            done = None
            for line in response.iter_lines():
                if line.startswith("event:"):
                    events.append(line.split(":", 1)[1].strip())
                if line.startswith("data:"):
                    try:
                        data = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if "answer" in data and "message_id" in data:
                        done = data
        assert "session" in events
        assert "citations" in events
        assert "token" in events
        assert "done" in events
        assert done and done["answer"]


def test_session_lifecycle():
    with TestClient(app) as client:
        created = client.post(
            "/api/sessions", json={"customer_id": "u_1001", "title": "测试会话"}
        ).json()
        session_id = created["id"]
        listed = client.get("/api/sessions?customer_id=u_1001").json()["sessions"]
        assert any(item["id"] == session_id for item in listed)
        detail = client.get(f"/api/sessions/{session_id}?customer_id=u_1001").json()
        assert detail["title"] == "测试会话"
        deleted = client.delete(f"/api/sessions/{session_id}?customer_id=u_1001")
        assert deleted.status_code == 200


def test_knowledge_and_catalog():
    with TestClient(app) as client:
        doc = client.get("/api/knowledge/kb-return-001").json()
        assert doc["title"] == "退换货与退款政策"
        assert any(section["title"] == "七天无理由退货" for section in doc["sections"])
        catalog = client.get("/api/catalog").json()
        assert catalog["count"] >= 8


def test_invoice_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/invoices/ORD20261118001?customer_id=u_1001")
        assert response.status_code == 200
        assert "电子普通发票" in response.text
        unavailable = client.get("/api/invoices/ORD20261121002?customer_id=u_1001")
        assert unavailable.status_code == 409


def test_other_users_order_is_404():
    with TestClient(app) as client:
        response = client.get("/api/orders/ORD20261101007?customer_id=u_1001")
        assert response.status_code == 404
