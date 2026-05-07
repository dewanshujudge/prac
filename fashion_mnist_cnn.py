"""Fashion MNIST image classification using a convolutional neural network."""

# pathlib is used to locate the CSV dataset files.
from pathlib import Path

# numpy is used for reshaping image arrays and class prediction.
import numpy as np
# pandas is used to read Fashion MNIST CSV files.
import pandas as pd
# tensorflow provides CNN layers and model training.
import tensorflow as tf

# Human-readable names for Fashion MNIST classes.
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Common Kaggle filenames for the Fashion MNIST CSV dataset.
TRAIN_FILE = "fashion-mnist_train.csv"
TEST_FILE = "fashion-mnist_test.csv"


def build_model() -> tf.keras.Model:
    """Build a CNN for Fashion MNIST classification."""
    model = tf.keras.Sequential(
        [
            # First convolution layer extracts local visual patterns.
            tf.keras.layers.Conv2D(
                32, (3, 3), activation="relu", input_shape=(28, 28, 1)
            ),
            # Pooling reduces spatial size and computation.
            tf.keras.layers.MaxPooling2D((2, 2)),
            # Second convolution learns higher-level visual features.
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            # Flatten converts feature maps into a 1D vector for dense layers.
            tf.keras.layers.Flatten(),
            # Dense hidden layer learns the final classification logic.
            tf.keras.layers.Dense(128, activation="relu"),
            # Softmax output predicts one of the 10 clothing classes.
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def find_dataset_files() -> tuple[Path, Path]:
    """Find train and test CSV files beside this script."""
    script_dir = Path(__file__).resolve().parent
    train_path = script_dir / TRAIN_FILE
    test_path = script_dir / TEST_FILE

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Fashion MNIST CSV files not found.\n"
            f"Place '{TRAIN_FILE}' and '{TEST_FILE}' beside this script."
        )

    return train_path, test_path


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Fashion MNIST train/test images and labels from CSV files."""
    train_path, test_path = find_dataset_files()

    train_dataframe = pd.read_csv(train_path)
    test_dataframe = pd.read_csv(test_path)

    # The first column is the class label.
    train_labels = train_dataframe.iloc[:, 0].astype("int32").values
    test_labels = test_dataframe.iloc[:, 0].astype("int32").values

    # Remaining 784 columns are pixel values.
    train_images = train_dataframe.iloc[:, 1:].astype("float32").values
    test_images = test_dataframe.iloc[:, 1:].astype("float32").values
    return train_images, train_labels, test_images, test_labels


def main() -> None:
    # Load train and test image CSV data.
    train_images, train_labels, test_images, test_labels = load_dataset()

    # Normalize grayscale pixel values from [0, 255] to [0, 1].
    train_images = train_images.astype("float32") / 255.0
    test_images = test_images.astype("float32") / 255.0

    # The CSV rows contain 784 flattened pixels, so reshape them into 28x28 images.
    train_images = train_images.reshape((-1, 28, 28, 1))
    test_images = test_images.reshape((-1, 28, 28, 1))

    model = build_model()

    # Train the CNN.
    history = model.fit(
        train_images,
        train_labels,
        epochs=10,
        batch_size=128,
        validation_split=0.2,
        verbose=0,
    )

    # Measure test performance.
    test_loss, test_accuracy = model.evaluate(test_images, test_labels, verbose=0)

    # Predict a few test samples.
    sample_probabilities = model.predict(test_images[:5], verbose=0)
    sample_predictions = np.argmax(sample_probabilities, axis=1)

    print("Fashion MNIST Classification using CNN")
    print(f"Training images       : {len(train_images)}")
    print(f"Test images           : {len(test_images)}")
    print(f"Final validation acc  : {history.history['val_accuracy'][-1]:.4f}")
    print(f"Test loss             : {test_loss:.4f}")
    print(f"Test accuracy         : {test_accuracy:.4f}")

    print("\nSample predictions:")
    for index, predicted_class in enumerate(sample_predictions):
        actual_class = test_labels[index]
        print(
            f"Image {index + 1}: predicted = {CLASS_NAMES[predicted_class]}, "
            f"actual = {CLASS_NAMES[actual_class]}"
        )


if __name__ == "__main__":
    main()
