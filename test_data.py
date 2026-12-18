import pandas as pd
from src.features import clean_target, detect_task, normalize_frame, select_features


def test_feature_preparation_small_dataframe(sample_data):
    df = sample_data.copy()
    df["price"] = df["price"].astype(str)
    df["constant"] = 1
    df["listing_id"] = range(len(df))
    df["description"] = [f"text_{i}" for i in range(len(df))]
    y = clean_target(df["price"])
    assert pd.api.types.is_numeric_dtype(y)
    assert detect_task(y) == "regression"
    numeric, categorical, dropped = select_features(df, "price")
    assert "area" in numeric
    assert "district" in categorical
    assert "constant" in dropped
    assert "listing_id" in dropped
    X = normalize_frame(df, numeric, categorical)
    assert list(X.columns) == numeric + categorical
    assert len(X) == len(df)
