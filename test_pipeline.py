import pickle
from src.features import normalize_frame, select_features
from src.pipeline import build_pipeline


def _fit(sample_data):
    numeric, categorical, _ = select_features(sample_data, "price")
    X = normalize_frame(sample_data, numeric, categorical)
    y = sample_data["price"]
    pipe = build_pipeline("regression", numeric, categorical, max_iter=30, random_state=7)
    pipe.fit(X, y)
    return pipe, X


def test_pipeline_predict_count(sample_data):
    pipe, X = _fit(sample_data)
    predictions = pipe.predict(X)
    assert len(predictions) == len(sample_data)


def test_pipeline_pickle_roundtrip(sample_data, tmp_path):
    pipe, X = _fit(sample_data)
    expected = pipe.predict(X)
    path = tmp_path / "model.pkl"
    with path.open("wb") as f:
        pickle.dump(pipe, f)
    with path.open("rb") as f:
        loaded = pickle.load(f)
    actual = loaded.predict(X)
    assert (expected == actual).all()
