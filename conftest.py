import pytest
import pandas as pd


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "area": [35, 42, 51, 60, 33, 48, 55, 39, 62, 45, 50, 58],
        "rooms": [1, 2, 2, 3, 1, 2, 3, 1, 3, 2, 2, 3],
        "district": ["A", "B", "A", "C", "B", "A", "C", "B", "C", "A", "B", "C"],
        "price": [4.1, 5.2, 6.0, 7.8, 3.9, 5.8, 8.0, 4.5, 8.4, 5.5, 6.2, 7.5],
    })
