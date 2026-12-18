import json
import pickle
from fastapi.testclient import TestClient
from src.api import app, state


def test_predict_endpoint(sample_data, tmp_path, monkeypatch):
    from src.features import normalize_frame, select_features
    from src.pipeline import build_pipeline

    numeric, categorical, dropped = select_features(sample_data, "price")
    X = normalize_frame(sample_data, numeric, categorical)
    pipe = build_pipeline("regression", numeric, categorical, max_iter=20)
    pipe.fit(X, sample_data["price"])

    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as f:
        pickle.dump(pipe, f)
    meta = {
        "task": "regression", "target": "price",
        "numeric_features": numeric, "categorical_features": categorical,
        "dropped_columns": dropped, "metrics": {}, "example": X.iloc[0].to_dict()
    }
    (tmp_path / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr("src.api.MODEL_DIR", tmp_path)

    with TestClient(app) as client:
        response = client.post("/predict", json={"features": {"area": 40, "rooms": 2, "district": "A"}})
        assert response.status_code == 200
        body = response.json()
        assert "prediction" in body
        assert body["task"] == "regression"
