import pandas as pd

from src.data_processing import clean_data, prepare_model_data


def test_clean_data_normalizes_target_and_duplicates():
    raw = pd.DataFrame({
        "CGPA": [8.0, 8.0, None],
        "placement status": ["Placed", "Placed", "No"],
    })
    clean, report = clean_data(raw)
    assert len(clean) == 2
    assert report["duplicates_removed"] == 1
    assert "cgpa" in clean.columns
    assert set(clean["placement_status"]) == {"Placed", "Not Placed"}


def test_prepare_model_data_requires_two_classes():
    df = pd.DataFrame({
        "cgpa": [7.0, 8.0],
        "placement_status": ["Placed", "Not Placed"],
    })
    X, y = prepare_model_data(df)
    assert list(X.columns) == ["cgpa"]
    assert set(y) == {"Placed", "Not Placed"}


def test_clean_data_recognizes_common_placed_or_not_target():
    raw = pd.DataFrame({
        "CGPA": [8.0, 6.0],
        "PlacedOrNot": ["Yes", "No"],
    })
    clean, report = clean_data(raw)
    assert report["target"] == "placedornot"
    assert set(clean["placedornot"]) == {"Placed", "Not Placed"}
    X, y = prepare_model_data(clean)
    assert list(X.columns) == ["cgpa"]
    assert set(y) == {"Placed", "Not Placed"}


def test_clean_data_accepts_selected_target_with_unfamiliar_name():
    raw = pd.DataFrame({
        "CGPA": [8.0, 6.0],
        "Final Outcome": ["Placed", "Not Placed"],
    })
    clean, report = clean_data(raw, target_column="final_outcome")
    assert report["target"] == "final_outcome"
    assert set(clean["final_outcome"]) == {"Placed", "Not Placed"}
