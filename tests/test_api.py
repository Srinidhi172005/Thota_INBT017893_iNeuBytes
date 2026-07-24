from backend.app import create_app


def test_health_endpoint():
    client = create_app().test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_predict_endpoint_rejects_empty_input():
    client = create_app().test_client()
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 400


def test_predict_endpoint_returns_sentiment():
    client = create_app().test_client()
    response = client.post("/predict", json={"text": "This product is excellent and useful"})
    payload = response.get_json()
    assert response.status_code == 200
    assert payload["sentiment"] in {"positive", "negative"}
    assert "cleaned_text" in payload
