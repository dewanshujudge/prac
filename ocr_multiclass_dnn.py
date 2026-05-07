"""Multiclass OCR letter recognition using a deep neural network."""

# pathlib helps build dataset paths safely.
from pathlib import Path

# numpy is used for array manipulation and random shuffling.
import numpy as np
# pandas is used to read the UCI OCR CSV-style dataset easily.
import pandas as pd
# tensorflow provides the deep learning layers and training utilities.
import tensorflow as tf

# The dataset file should be kept in the same folder as this script.
DATA_PATH = Path(__file__).resolve().parent / "letter-recognition.data"


def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Load OCR letter dataset and return features and integer labels."""
    # Read the data file.
    # Column 0 contains the class label (A-Z).
    # Remaining 16 columns contain numeric features.
    dataframe = pd.read_csv(DATA_PATH, header=None)

    # First column is the target letter label.
    raw_labels = dataframe.iloc[:, 0].astype(str).values
    # Remaining columns are the input features.
    features = dataframe.iloc[:, 1:].astype("float32").values

    # Convert letters A-Z into numeric class ids 0-25.
    labels = np.array([ord(label) - ord("A") for label in raw_labels], dtype=np.int32)
    return features, labels


def train_test_split(
    features: np.ndarray, labels: np.ndarray, train_ratio: float = 0.8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle the dataset and split it into train and test parts."""
    # Fix the random seed so results stay reproducible.
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(features))

    shuffled_features = features[indices]
    shuffled_labels = labels[indices]

    split_index = int(len(features) * train_ratio)
    x_train = shuffled_features[:split_index]
    y_train = shuffled_labels[:split_index]
    x_test = shuffled_features[split_index:]
    y_test = shuffled_labels[split_index:]
    return x_train, x_test, y_train, y_test


def normalize_features(
    x_train: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize features using training-set statistics."""
    train_mean = x_train.mean(axis=0)
    train_std = x_train.std(axis=0)

    # Avoid division by zero for constant columns.
    train_std[train_std == 0] = 1.0

    x_train = (x_train - train_mean) / train_std
    x_test = (x_test - train_mean) / train_std
    return x_train, x_test


def build_model(input_dim: int, output_dim: int) -> tf.keras.Model:
    """Build a dense neural network for multiclass classification."""
    model = tf.keras.Sequential(
        [
            # Input layer receives the 16 numeric OCR features.
            tf.keras.layers.Dense(128, activation="relu", input_shape=(input_dim,)),
            # Hidden layer helps learn deeper feature combinations.
            tf.keras.layers.Dense(64, activation="relu"),
            # Softmax output gives probability for each of the 26 letter classes.
            tf.keras.layers.Dense(output_dim, activation="softmax"),
        ]
    )

    # categorical_crossentropy is appropriate for one-hot multiclass targets.
    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def main() -> None:
    # Check whether the dataset file is present.
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATA_PATH}\n"
            "Download letter-recognition.data from the UCI Letter Recognition dataset "
            "and place it beside this script."
        )

    features, labels = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(features, labels)
    x_train, x_test = normalize_features(x_train, x_test)

    # Convert integer class labels into one-hot encoded vectors.
    y_train_encoded = tf.keras.utils.to_categorical(y_train, num_classes=26)
    y_test_encoded = tf.keras.utils.to_categorical(y_test, num_classes=26)

    model = build_model(x_train.shape[1], 26)

    # Train the DNN classifier.
    history = model.fit(
        x_train,
        y_train_encoded,
        epochs=30,
        batch_size=64,
        validation_split=0.2,
        verbose=0,
    )

    # Evaluate the model on the test split.
    test_loss, test_accuracy = model.evaluate(x_test, y_test_encoded, verbose=0)

    # Predict classes for a few samples.
    sample_probabilities = model.predict(x_test[:5], verbose=0)
    sample_predictions = np.argmax(sample_probabilities, axis=1)

    print("OCR Letter Recognition using Deep Neural Network")
    print(f"Training samples      : {len(x_train)}")
    print(f"Test samples          : {len(x_test)}")
    print(f"Final validation acc  : {history.history['val_accuracy'][-1]:.4f}")
    print(f"Test loss             : {test_loss:.4f}")
    print(f"Test accuracy         : {test_accuracy:.4f}")

    print("\nSample predictions:")
    for index, predicted_class in enumerate(sample_predictions):
        actual_class = y_test[index]
        predicted_letter = chr(predicted_class + ord("A"))
        actual_letter = chr(actual_class + ord("A"))
        print(
            f"Sample {index + 1}: predicted = {predicted_letter}, actual = {actual_letter}"
        )


if __name__ == "__main__":
    main()
