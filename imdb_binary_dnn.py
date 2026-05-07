"""Binary sentiment classification on IMDB reviews using a deep neural network."""

# pathlib is used to locate the IMDB CSV file.
from pathlib import Path

# numpy is used for labels and shuffled index handling.
import numpy as np
# pandas is used to read the IMDB CSV dataset.
import pandas as pd
# tensorflow provides text tokenization, padding, and neural network components.
import tensorflow as tf

# Common IMDB dataset filename from Kaggle.
DATA_FILE = "IMDB Dataset.csv"
# Only the 10,000 most frequent words are kept.
VOCAB_SIZE = 10000
# Reviews are padded or truncated to a fixed length.
MAX_LENGTH = 200


def build_model() -> tf.keras.Model:
    """Build a dense network for binary sentiment classification."""
    model = tf.keras.Sequential(
        [
            # Embedding converts integer word ids into dense vectors.
            tf.keras.layers.Embedding(VOCAB_SIZE, 32, input_length=MAX_LENGTH),
            # Flatten turns the sequence embedding into one vector.
            tf.keras.layers.Flatten(),
            # Second hidden layer helps learn richer sentiment patterns.
            tf.keras.layers.Dense(32, activation="relu"),
            # One sigmoid output neuron predicts positive vs negative.
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )

    # binary_crossentropy is the standard loss for binary classification.
    model.compile(
        optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
    )
    return model


def find_dataset_file() -> Path:
    """Find the IMDB Kaggle CSV file beside this script."""
    path = Path(__file__).resolve().parent / DATA_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            "Place 'IMDB Dataset.csv' beside this script."
        )
    return path


def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Load review texts and labels from CSV."""
    dataset_path = find_dataset_file()
    dataframe = pd.read_csv(dataset_path)

    if "review" not in dataframe.columns or "sentiment" not in dataframe.columns:
        raise ValueError("CSV file must contain 'review' and 'sentiment' columns.")

    reviews = dataframe["review"].astype(str).values
    labels = dataframe["sentiment"].str.lower().map({"positive": 1, "negative": 0}).values
    return reviews, labels.astype("float32")


def train_test_split(
    reviews: np.ndarray, labels: np.ndarray, train_ratio: float = 0.8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle the reviews and split them into train and test sets."""
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(reviews))

    reviews = reviews[indices]
    labels = labels[indices]

    split_index = int(len(reviews) * train_ratio)
    x_train = reviews[:split_index]
    y_train = labels[:split_index]
    x_test = reviews[split_index:]
    y_test = labels[split_index:]
    return x_train, x_test, y_train, y_test


def main() -> None:
    # Load text reviews and binary labels from local CSV.
    reviews, labels = load_dataset()
    train_reviews, test_reviews, y_train, y_test = train_test_split(reviews, labels)

    # Tokenizer builds a word index from training reviews.
    tokenizer = tf.keras.preprocessing.text.Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_reviews)

    # Convert text reviews into integer sequences.
    train_sequences = tokenizer.texts_to_sequences(train_reviews)
    test_sequences = tokenizer.texts_to_sequences(test_reviews)

    # Pad all sequences to a fixed length for dense batch training.
    x_train = tf.keras.preprocessing.sequence.pad_sequences(
        train_sequences, maxlen=MAX_LENGTH, padding="post", truncating="post"
    )
    x_test = tf.keras.preprocessing.sequence.pad_sequences(
        test_sequences, maxlen=MAX_LENGTH, padding="post", truncating="post"
    )

    model = build_model()

    # Train the model and hold out 20% of the training data for validation.
    history = model.fit(
        x_train,
        y_train,
        epochs=10,
        batch_size=512,
        validation_split=0.2,
        verbose=0,
    )

    # Evaluate final test performance.
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    # Predict probabilities for a few test reviews.
    sample_scores = model.predict(x_test[:5], verbose=0).flatten()

    print("IMDB Sentiment Classification using Deep Neural Network")
    print(f"Training reviews      : {len(train_reviews)}")
    print(f"Test reviews          : {len(test_reviews)}")
    print(f"Final validation acc  : {history.history['val_accuracy'][-1]:.4f}")
    print(f"Test loss             : {test_loss:.4f}")
    print(f"Test accuracy         : {test_accuracy:.4f}")

    print("\nSample predictions:")
    for index, score in enumerate(sample_scores):
        predicted_label = "positive" if score >= 0.5 else "negative"
        actual_label = "positive" if y_test[index] == 1 else "negative"
        print(
            f"Review {index + 1}: predicted = {predicted_label} ({score:.4f}), "
            f"actual = {actual_label}"
        )


if __name__ == "__main__":
    main()
