"""Google stock price prediction using a recurrent neural network."""

# pathlib helps define dataset paths relative to this script.
from pathlib import Path

# numpy is used for sequence preparation and numeric processing.
import numpy as np
# pandas reads the stock CSV file.
import pandas as pd
# tensorflow provides RNN layers and training tools.
import tensorflow as tf

# Common Kaggle/local filenames for Google stock data.
CANDIDATE_SINGLE_FILES = [
    "GOOG.csv",
    "google_stock_prices.csv",
    "Google_Stock_Price.csv",
]
CANDIDATE_TRAIN_TEST_PAIRS = [
    ("Google_Stock_Price_Train.csv", "Google_Stock_Price_Test.csv"),
    ("google_stock_price_train.csv", "google_stock_price_test.csv"),
]
# WINDOW_SIZE decides how many previous days are used to predict the next day.
WINDOW_SIZE = 60


def normalize(values: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    """Scale values to the range [0, 1]."""
    denominator = max_value - min_value
    if denominator == 0:
        denominator = 1.0
    return (values - min_value) / denominator


def denormalize(values: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    """Bring scaled values back to the original price range."""
    return values * (max_value - min_value) + min_value


def create_sequences(series: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Create rolling input windows and next-step targets for RNN training."""
    x_data = []
    y_data = []

    # For each position, collect the previous window_size values as input
    # and the next value as the prediction target.
    for index in range(window_size, len(series)):
        x_data.append(series[index - window_size : index, 0])
        y_data.append(series[index, 0])

    x_array = np.array(x_data, dtype="float32")
    y_array = np.array(y_data, dtype="float32")

    # RNN expects shape: (samples, timesteps, features).
    x_array = np.reshape(x_array, (x_array.shape[0], x_array.shape[1], 1))
    return x_array, y_array


def build_model() -> tf.keras.Model:
    """Build a SimpleRNN model for stock price prediction."""
    model = tf.keras.Sequential(
        [
            # First recurrent layer reads a window of previous stock prices.
            tf.keras.layers.SimpleRNN(
                50, return_sequences=True, input_shape=(WINDOW_SIZE, 1)
            ),
            # Dropout reduces overfitting by randomly disabling some units.
            tf.keras.layers.Dropout(0.2),
            # Second recurrent layer summarizes the learned sequence pattern.
            tf.keras.layers.SimpleRNN(50),
            tf.keras.layers.Dropout(0.2),
            # Final dense neuron predicts one next-day stock price value.
            tf.keras.layers.Dense(1),
        ]
    )

    # For regression, mean squared error is a common loss.
    model.compile(optimizer="adam", loss="mse")
    return model


def load_stock_dataframe() -> pd.DataFrame:
    """Load a Google stock dataframe from one CSV or from train/test CSV files."""
    script_dir = Path(__file__).resolve().parent

    # First, check for one combined CSV file.
    for filename in CANDIDATE_SINGLE_FILES:
        path = script_dir / filename
        if path.exists():
            return pd.read_csv(path)

    # Next, check for train/test pairs and concatenate them.
    for train_name, test_name in CANDIDATE_TRAIN_TEST_PAIRS:
        train_path = script_dir / train_name
        test_path = script_dir / test_name
        if train_path.exists() and test_path.exists():
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            return pd.concat([train_df, test_df], ignore_index=True)

    raise FileNotFoundError(
        "Google stock CSV file not found.\n"
        "Place one of these files beside the script:\n"
        f"- {', '.join(CANDIDATE_SINGLE_FILES)}\n"
        "or both train/test files:\n"
        + "\n".join([f"- {pair[0]} and {pair[1]}" for pair in CANDIDATE_TRAIN_TEST_PAIRS])
    )


def main() -> None:
    # Read stock data from local CSV file(s).
    dataframe = load_stock_dataframe()

    # Find the Open price column in a case-insensitive way.
    open_column = next(
        (column for column in dataframe.columns if column.strip().lower() == "open"),
        None,
    )
    if open_column is None:
        raise ValueError("CSV file must contain an 'Open' column.")

    # If a Date column exists, sort by date to preserve time order.
    date_column = next(
        (column for column in dataframe.columns if column.strip().lower() == "date"),
        None,
    )
    if date_column is not None:
        dataframe[date_column] = pd.to_datetime(dataframe[date_column], errors="coerce")
        dataframe = dataframe.sort_values(by=date_column).reset_index(drop=True)

    # Convert Open prices to a 2D float array.
    open_prices = dataframe[[open_column]].astype("float32").values

    # Use 80% for training and 20% for testing.
    split_index = int(len(open_prices) * 0.8)
    train_prices = open_prices[:split_index]
    test_prices = open_prices[split_index:]

    # Compute normalization values from training data only.
    train_min = float(train_prices.min())
    train_max = float(train_prices.max())

    # Normalize training prices.
    train_scaled = normalize(train_prices, train_min, train_max)

    # For testing, include the previous WINDOW_SIZE days before the split
    # so the first test sequence has enough historical context.
    test_input = open_prices[split_index - WINDOW_SIZE :]
    test_scaled = normalize(test_input, train_min, train_max)

    # Create training and test sequences.
    x_train, y_train = create_sequences(train_scaled, WINDOW_SIZE)
    x_test, y_test = create_sequences(test_scaled, WINDOW_SIZE)

    model = build_model()

    # Train the recurrent neural network.
    model.fit(x_train, y_train, epochs=20, batch_size=32, verbose=0)

    # Predict normalized stock prices and convert them back to real prices.
    predicted_scaled = model.predict(x_test, verbose=0)
    predicted_prices = denormalize(predicted_scaled, train_min, train_max).flatten()
    actual_prices = denormalize(y_test, train_min, train_max)

    # Compute root mean squared error as a simple prediction metric.
    rmse = float(np.sqrt(np.mean((predicted_prices - actual_prices) ** 2)))

    print("Google Stock Price Prediction using RNN")
    print(f"Training sequences : {len(x_train)}")
    print(f"Test sequences     : {len(x_test)}")
    print(f"RMSE               : {rmse:.4f}")

    print("\nSample predictions:")
    for index in range(min(5, len(predicted_prices))):
        print(
            f"Day {index + 1}: predicted = {predicted_prices[index]:.2f}, "
            f"actual = {actual_prices[index]:.2f}"
        )


if __name__ == "__main__":
    main()
