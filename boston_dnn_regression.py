"""Boston housing price prediction using a deep neural network."""

# pathlib is used to search for the dataset file near this script.
from pathlib import Path

# numpy is used for numerical array operations.
import numpy as np
# pandas is used to read CSV data.
import pandas as pd
# tensorflow provides the model and training API.
import tensorflow as tf

# Common Kaggle/local filenames for the Boston housing dataset.
CANDIDATE_FILES = [
    "Boston.csv",
    "housing.csv",
    "HousingData.csv",
    "boston.csv",
]


def build_model(input_dim: int) -> tf.keras.Model:
    """Create a simple feed-forward neural network for regression."""
    # A Sequential model is enough for this tabular regression task.
    model = tf.keras.Sequential(
        [
            # input_shape tells the network how many features each sample has.
            tf.keras.layers.Dense(64, activation="relu", input_shape=(input_dim,)),
            # A second hidden layer helps the model learn more complex patterns.
            tf.keras.layers.Dense(64, activation="relu"),
            # Output layer has one neuron because we predict one house price.
            tf.keras.layers.Dense(1),
        ]
    )

    # For regression, mean squared error is a standard loss function.
    # Mean absolute error is also added as a human-readable metric.
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def find_dataset_file() -> Path:
    """Find a Boston housing CSV file placed beside this script."""
    script_dir = Path(__file__).resolve().parent
    for filename in CANDIDATE_FILES:
        path = script_dir / filename
        if path.exists():
            return path
    raise FileNotFoundError(
        "Boston housing CSV file not found.\n"
        f"Place one of these files beside the script: {', '.join(CANDIDATE_FILES)}"
    )


def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Load Boston housing features and target from CSV."""
    dataset_path = find_dataset_file()
    dataframe = pd.read_csv(dataset_path)

    # Drop index-like unnamed columns if present.
    unnamed_columns = [column for column in dataframe.columns if str(column).startswith("Unnamed")]
    if unnamed_columns:
        dataframe = dataframe.drop(columns=unnamed_columns)

    # Identify the target column.
    candidate_target_columns = ["MEDV", "medv", "Price", "price", "Target", "target"]
    target_column = next(
        (column for column in candidate_target_columns if column in dataframe.columns),
        dataframe.columns[-1],
    )

    # Convert all columns to numeric values where possible.
    dataframe = dataframe.apply(pd.to_numeric, errors="coerce").dropna()

    target = dataframe[target_column].astype("float32").values
    features = dataframe.drop(columns=[target_column]).astype("float32").values
    return features, target


def train_test_split(
    features: np.ndarray, target: np.ndarray, train_ratio: float = 0.8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle the data and split it into train and test sets."""
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(features))

    features = features[indices]
    target = target[indices]

    split_index = int(len(features) * train_ratio)
    x_train = features[:split_index]
    y_train = target[:split_index]
    x_test = features[split_index:]
    y_test = target[split_index:]
    return x_train, x_test, y_train, y_test


def main() -> None:
    # Load features and target from local Kaggle-style CSV file.
    features, target = load_dataset()
    train_features, test_features, train_targets, test_targets = train_test_split(
        features, target
    )

    # Compute training-set mean and standard deviation for feature normalization.
    feature_mean = train_features.mean(axis=0)
    feature_std = train_features.std(axis=0)
    feature_std[feature_std == 0] = 1.0

    # Normalize training and test features using training statistics only.
    train_features = (train_features - feature_mean) / feature_std
    test_features = (test_features - feature_mean) / feature_std

    # Build the neural network.
    model = build_model(train_features.shape[1])

    # Train the model.
    # validation_split keeps part of the training data aside for validation.
    history = model.fit(
        train_features,
        train_targets,
        epochs=150,
        batch_size=16,
        validation_split=0.2,
        verbose=0,
    )

    # Evaluate the model on test data to measure generalization performance.
    test_loss, test_mae = model.evaluate(test_features, test_targets, verbose=0)

    # Predict prices for a few test samples.
    sample_predictions = model.predict(test_features[:5], verbose=0).flatten()

    print("Boston Housing Price Prediction using Deep Neural Network")
    print(f"Training samples: {len(train_features)}")
    print(f"Test samples    : {len(test_features)}")
    print(f"Final validation MAE: {history.history['val_mae'][-1]:.4f}")
    print(f"Test MSE            : {test_loss:.4f}")
    print(f"Test MAE            : {test_mae:.4f}")

    print("\nSample predictions:")
    for index, predicted_price in enumerate(sample_predictions):
        actual_price = test_targets[index]
        print(
            f"Sample {index + 1}: predicted = {predicted_price:.2f}, actual = {actual_price:.2f}"
        )


if __name__ == "__main__":
    # This block ensures main() runs only when the file is executed directly.
    main()
