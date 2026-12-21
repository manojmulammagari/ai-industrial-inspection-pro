# Test FastAPI API endpoints
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    """GET /health should return 200 with status and model_loaded."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_model_info():
    """GET /model-info should return model architecture and class count."""
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "architecture" in data
    assert "num_classes" in data
    assert "class_names" in data
    assert data["num_classes"] == 10
    assert len(data["class_names"]) == 10


def test_root():
    """GET / should return welcome message."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "status" in data
