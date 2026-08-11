import os
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(_BASE_DIR, "dataset.csv")
NEW_FEATURE_CSV_PATH = os.path.join(_BASE_DIR, "new_feature.csv")


def append_new_feature_using_pca():
    """
    Reads new_feature.csv configuration and appends
    a PCA-derived feature column to dataset.csv (all rows, e.g. 70 values).
    """
    if not os.path.exists(NEW_FEATURE_CSV_PATH):
        raise ValueError("new_feature.csv not found; add a derived feature first.")
    if not os.path.exists(DATASET_PATH):
        raise ValueError("dataset.csv not found.")

    # Load dataset and configuration
    dataset = pd.read_csv(DATASET_PATH)
    config = pd.read_csv(NEW_FEATURE_CSV_PATH)

    # Validate config structure
    required_columns = [
        "feature_name",
        "selected_feature_1",
        "selected_feature_2",
        "selected_feature_3",
    ]
    for col in required_columns:
        if col not in config.columns:
            raise ValueError(f"{col} missing in new_feature.csv")

    if len(config) < 1:
        raise ValueError("new_feature.csv must contain at least one row.")

    # Use first config row
    new_feature_name = str(config.loc[0, "feature_name"]).strip()
    total_marks = 100
    if "total_marks" in config.columns:
        try:
            total_marks = int(config.loc[0, "total_marks"])
            total_marks = max(1, total_marks)
        except (ValueError, TypeError):
            pass
    selected_features = [
        str(config.loc[0, "selected_feature_1"]).strip(),
        str(config.loc[0, "selected_feature_2"]).strip(),
        str(config.loc[0, "selected_feature_3"]).strip(),
    ]

    # Validate selected features exist in dataset
    for feature in selected_features:
        if feature not in dataset.columns:
            raise ValueError(f"{feature} not found in dataset.csv")

    if new_feature_name in dataset.columns:
        raise ValueError("Feature already exists in dataset.")

    # Apply PCA on selected features
    X = dataset[selected_features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=1)
    principal_component = pca.fit_transform(X_scaled)

    # Min-max scale to [0, total_marks] so no negative values; store as integers
    values = principal_component.flatten()
    if len(values) != len(dataset):
        raise ValueError(f"PCA produced {len(values)} values but dataset has {len(dataset)} rows.")
    v_min, v_max = float(values.min()), float(values.max())
    if v_max > v_min:
        scaled = (values - v_min) / (v_max - v_min) * total_marks
    else:
        scaled = pd.Series([0] * len(values))  # all same value -> 0
    dataset[new_feature_name] = scaled.round().astype(int).clip(0, total_marks)

    # Save updated dataset
    dataset.to_csv(DATASET_PATH, index=False)

    return {
        "status": "success",
        "new_feature_added": new_feature_name,
        "features_used": selected_features,
        "variance_explained": float(pca.explained_variance_ratio_[0]),
        "rows_updated": len(dataset),
    }