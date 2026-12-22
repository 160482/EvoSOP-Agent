"""FastAPI 应用可启动且 /health 返回 200 OK。"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_200_ok():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "evosop-agent"


def test_root_returns_service_info():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["health"] == "/health"
