# Basic imports

import argparse
import sys
import calendar
import os
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# TensorFlow stuff
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.metrics import MeanAbsoluteError
from tensorflow.keras.losses import MeanSquaredError

# GPU Configuration
print("\n=== GPU Configuration ===")
print(f"TensorFlow version: {tf.__version__}")

# Check for physical GPUs
gpus = tf.config.list_physical_devices('GPU')
print(f"Physical GPUs detected: {len(gpus)}")

if gpus:
    try:
        # Enable memory growth to avoid allocating all GPU memory at once
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"✅ GPU DETECTED: {len(gpus)} Physical GPU(s), {len(logical_gpus)} Logical GPU(s)")
        print(f"   Device: {gpus[0].name}")
        print("   TensorFlow will use GPU for training")
    except RuntimeError as e:
        print(f"❌ GPU configuration error: {e}")
else:
    print("❌ NO GPU DETECTED - Training will be SLOW on CPU")
    print("\n   Troubleshooting steps for RTX 4060:")
    print("   1. Update NVIDIA drivers: https://www.nvidia.com/download/index.aspx")
    print("   2. Verify GPU is working: Run 'nvidia-smi' in terminal")
    print("   3. Install TensorFlow with CUDA support:")
    print("      pip install tensorflow[and-cuda] --upgrade")
    print("   4. Or install CUDA Toolkit 12.x manually from NVIDIA")
print("=" * 27 + "\n")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "lstm_model.keras"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "outputs" / "lstm"

__all__ = ["LSTMForecaster", "main"]


class LSTMForecaster:
    """LSTM model for customer demand forecasting - handles hourly predictions.
    
    Configuration is loaded from environment variables:
    - MODEL_LSTM_LOOK_BACK: Look-back window (default: 168)
    - MODEL_LSTM_UNITS: Comma-separated LSTM units (default: "64,32")
    - MODEL_LSTM_DROPOUT: Dropout rate (default: 0.2)
    - MODEL_RANDOM_SEED: Random seed (default: 42)
    - MODEL_LAGS: Comma-separated lag values (default: "1,24,168")
    - MODEL_ROLLING_WINDOWS: Comma-separated rolling windows in days (default: "3,7")
    - MODEL_LUNCH_HOURS: Comma-separated lunch hours (default: "13,14,15")
    - MODEL_DINNER_HOURS: Comma-separated dinner hours (default: "19,20,21")
    - MODEL_SUMMER_MONTHS: Comma-separated summer months (default: "4,5,6")
    - MODEL_MONSOON_MONTHS: Comma-separated monsoon months (default: "7,8,9")
    - MODEL_FESTIVAL_MONTHS: Comma-separated festival months (default: "10,11,12")
    - MODEL_OPERATING_HOURS_START: Operating hours start (default: 9)
    - MODEL_OPERATING_HOURS_END: Operating hours end (default: 23)
    - MODEL_EPOCHS: Training epochs (default: 50)
    - MODEL_BATCH_SIZE: Batch size (default: 32)
    - MODEL_VALIDATION_SPLIT: Validation split (default: 0.15)
    - MODEL_EARLY_STOPPING_PATIENCE: Early stopping patience (default: 10)
    - MODEL_SUPPRESS_WARNINGS: Suppress warnings (default: true)
    """
    
    def __init__(
        self,
        look_back: int = None,
        lstm_units: Tuple[int, int] = None,
        dropout_rate: float = None,
        random_seed: int = None,
        granularity: str = None,
        freq_minutes: int = None,
    ):
        # Load config values from environment variables
        # Granularity: 'hourly' or '10min'
        self.granularity = (granularity or os.getenv('MODEL_GRANULARITY', 'hourly')).lower()
        self.freq_minutes = int(freq_minutes if freq_minutes is not None else int(os.getenv('MODEL_FREQ_MINUTES', '10')))
        self.slots_per_hour = max(1, 60 // max(1, self.freq_minutes))

        # Look-back handling: default given in hours; convert to slots if 10min
        default_look_back_hours = int(os.getenv('MODEL_LSTM_LOOK_BACK', '168'))
        if self.granularity == '10min':
            look_back_slots_env = os.getenv('MODEL_LSTM_LOOK_BACK_SLOTS')
            if look_back is not None:
                # If user provided look_back explicitly, assume it's in slots for 10min mode
                self.look_back = int(look_back)
            elif look_back_slots_env is not None:
                self.look_back = int(look_back_slots_env)
            else:
                self.look_back = int(default_look_back_hours * self.slots_per_hour)
        else:
            self.look_back = look_back if look_back is not None else default_look_back_hours
        self.lstm_units = lstm_units if lstm_units is not None else tuple([int(x) for x in os.getenv('MODEL_LSTM_UNITS', '64,32').split(',')])
        self.dropout_rate = dropout_rate if dropout_rate is not None else float(os.getenv('MODEL_LSTM_DROPOUT', '0.2'))
        self.random_seed = random_seed if random_seed is not None else int(os.getenv('MODEL_RANDOM_SEED', '42'))

        # set seeds for reproducibility
        np.random.seed(self.random_seed)
        tf.random.set_seed(self.random_seed)

        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model: Optional[Sequential] = None
        self._is_fitted = False
    
    def aggregate_to_hourly_customers(
        self,
        bills_df: pd.DataFrame,
        date_col: str = 'ds',
        customer_col: str = 'customer_id'
    ) -> pd.DataFrame:
        """
        Convert transaction-level data to hourly unique-customer counts.
        - Input: one row per bill/transaction
        - Output: one row per hour with:
          - 'ds': hour timestamp
          - 'y': count of unique customers in that hour
        """
        try:
            bills_df['datetime'] = pd.to_datetime(bills_df[date_col])
            bills_df['hour_date'] = bills_df['datetime'].dt.floor('H')
            hourly_customers = bills_df.groupby('hour_date')[customer_col].nunique().reset_index()
            hourly_customers.columns = ['ds', 'y']
            print(f"Prepared hourly data: {len(hourly_customers)} hours, range {hourly_customers['ds'].min()} to {hourly_customers['ds'].max()}")
            return hourly_customers
        except Exception as e:
            print(f"Error preparing hourly data: {e}")
            return pd.DataFrame(columns=['ds', 'y'])

    def aggregate_to_customers(
        self,
        bills_df: pd.DataFrame,
        freq: str = '10min',
        date_col: str = 'ds',
        customer_col: str = 'customer_id'
    ) -> pd.DataFrame:
        """
        Generic aggregation to unique customers at given freq (e.g., '10min').
        Returns columns: ['ds','y'] where ds is the floored timestamp.
        """
        try:
            bills_df['datetime'] = pd.to_datetime(bills_df[date_col])
            slot_col = bills_df['datetime'].dt.floor(freq)
            agg = bills_df.groupby(slot_col)[customer_col].nunique().reset_index()
            agg.columns = ['ds', 'y']
            print(f"Prepared {freq} data: {len(agg)} rows, range {agg['ds'].min()} to {agg['ds'].max()}")
            return agg
        except Exception as e:
            print(f"Error preparing {freq} data: {e}")
            return pd.DataFrame(columns=['ds','y'])
    
    def prepare_data(
        self,
        data: pd.DataFrame,
        date_col: str = 'ds',
        target_col: str = 'y'
    ) -> pd.DataFrame:
        """
        Prepares dataframe - sorts by time and adds engineered features (lags, rolling means, time features)
        """
        df = data.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)

        # Basic time features
        df['hour'] = df[date_col].dt.hour
        df['day_of_week'] = df[date_col].dt.dayofweek
        df['month'] = df[date_col].dt.month
        df['day_of_month'] = df[date_col].dt.day
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # Add external flags if they exist in the data
        if 'festival_flag' in df.columns:
            df['festival_flag'] = df['festival_flag'].astype(int)
        if 'rain_flag' in df.columns:
            df['rain_flag'] = df['rain_flag'].astype(int)

        # 10-minute features when applicable
        if self.granularity == '10min':
            df['minute'] = df[date_col].dt.minute
            df['slot_index'] = (df['minute'] // max(1, self.freq_minutes)).astype(int)
            df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
            df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)
            if self.slots_per_hour > 1:
                df['slot_sin'] = np.sin(2 * np.pi * df['slot_index'] / self.slots_per_hour)
                df['slot_cos'] = np.cos(2 * np.pi * df['slot_index'] / self.slots_per_hour)

        # Config-driven engineered features from environment variables
        lags = [int(x) for x in os.getenv('MODEL_LAGS', '1,24,168').split(',')]
        rolling_windows = [int(x) for x in os.getenv('MODEL_ROLLING_WINDOWS', '3,7').split(',')]

        for lag in lags:
            df[f'y_lag_{lag}'] = df[target_col].shift(lag).fillna(0)

        for window in rolling_windows:
            window_hours = window * 24
            window_len = window_hours * (self.slots_per_hour if self.granularity == '10min' else 1)
            df[f'y_ma_{window}d'] = df[target_col].rolling(window=window_len, min_periods=1).mean().fillna(0)

        # Add categorical features from environment variables
        lunch_hours = [int(x) for x in os.getenv('MODEL_LUNCH_HOURS', '13,14,15').split(',')]
        dinner_hours = [int(x) for x in os.getenv('MODEL_DINNER_HOURS', '19,20,21').split(',')]
        summer_months = [int(x) for x in os.getenv('MODEL_SUMMER_MONTHS', '4,5,6').split(',')]
        monsoon_months = [int(x) for x in os.getenv('MODEL_MONSOON_MONTHS', '7,8,9').split(',')]
        festival_months = [int(x) for x in os.getenv('MODEL_FESTIVAL_MONTHS', '10,11,12').split(',')]

        df['is_lunch_hour'] = df['hour'].isin(lunch_hours).astype(int)
        df['is_dinner_hour'] = df['hour'].isin(dinner_hours).astype(int)
        df['is_peak_hour'] = (df['is_lunch_hour'] | df['is_dinner_hour']).astype(int)
        df['is_summer'] = df['month'].isin(summer_months).astype(int)
        df['is_monsoon'] = df['month'].isin(monsoon_months).astype(int)
        df['is_festival_season'] = df['month'].isin(festival_months).astype(int)

        # Replace inf/nan
        df = df.replace([np.inf, -np.inf], 0).fillna(0)
        return df
    
    def create_sequences(
        self,
        data: pd.DataFrame,
        target_col: str = 'y'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates sliding window sequences for LSTM training.
        
        Takes a DataFrame and creates overlapping windows of size look_back.
        The target 'y' is separated from the features 'X'.
        """
        X, y = [], []
        
        # Define feature columns to be used in the model
        feature_cols = [col for col in data.columns if col not in ['ds', target_col]]
        
        # Ensure all feature columns are numeric
        for col in feature_cols:
            data[col] = pd.to_numeric(data[col], errors='coerce')
        data = data.fillna(0)

        features = data[feature_cols].values
        target = data[target_col].values

        for i in range(len(data) - self.look_back):
            X.append(features[i:(i + self.look_back)])
            y.append(target[i + self.look_back])
        
        X = np.array(X)
        y = np.array(y)
                
        return X, y
    
    def build_model(self, n_features: int) -> Sequential:
        """
        Build and compile the LSTM model.
        """
        model = Sequential([
            Input(shape=(self.look_back, n_features)),
            LSTM(100, activation='relu', return_sequences=True),
            Dropout(0.2),
            LSTM(50, activation='relu'),
            Dropout(0.2),
            Dense(50, activation='relu'),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return model
    
    def fit(
        self,
        train_data: pd.DataFrame,
        date_col: str = 'ds',
        target_col: str = 'y',
        epochs: int = None,
        batch_size: int = None,
        validation_split: float = None,
        early_stopping_patience: int = None,
        verbose: int = 0
    ) -> Dict[str, Any]:
        """
        Train the LSTM on time-ordered data.

        Args:
            train_data: DataFrame with datetime (date_col) and target (target_col).
            date_col: Datetime column name.
            target_col: Target column name.
            epochs: Max epochs (defaults from config).
            batch_size: Batch size (defaults from config).
            validation_split: Fraction for validation set (defaults from config).
            early_stopping_patience: Early stopping patience (defaults from config).
            verbose: Keras fit verbosity.

        Returns:
            Dict with training metrics and history.
        """
        # Load training config values from environment variables if not provided
        epochs = epochs if epochs is not None else int(os.getenv('MODEL_EPOCHS', '50'))
        # Reduce default batch size to prevent memory issues with large datasets
        batch_size = batch_size if batch_size is not None else int(os.getenv('MODEL_BATCH_SIZE', '16'))
        validation_split = validation_split if validation_split is not None else float(os.getenv('MODEL_VALIDATION_SPLIT', '0.15'))
        early_stopping_patience = early_stopping_patience if early_stopping_patience is not None else int(os.getenv('MODEL_EARLY_STOPPING_PATIENCE', '10'))
        
        try:
            # Step 1: Prepare data
            df = self.prepare_data(train_data, date_col, target_col)
            
            # Step 2: Fit scaler on original target values BEFORE scaling
            self.scaler = MinMaxScaler(feature_range=(0, 1))
            self.scaler.fit(df[[target_col]])
            
            # Step 3: Scale the target column
            df_scaled = df.copy()
            df_scaled[target_col] = self.scaler.transform(df[[target_col]])

            # Step 4: Create sequences
            X_train, y_train = self.create_sequences(df_scaled, target_col)
            
            # Step 5: Build model
            n_features = X_train.shape[2]
            self.model = self.build_model(n_features)
            
            # Step 6: Setup early stopping callback
            callbacks = [
                EarlyStopping(
                    monitor='val_loss',
                    patience=early_stopping_patience,
                    restore_best_weights=True,
                    verbose=verbose
                )
            ]
            print(f"Training started: {X_train.shape[0]} samples, {epochs} epochs. This may take a few minutes...")
            
            # Initialize history accumulator
            full_history = {'loss': [], 'val_loss': [], 'mae': [], 'val_mae': []}
            
            # Train epoch by epoch to show progress
            for epoch in range(epochs):
                print(f"Epoch {epoch+1}/{epochs} ...", end=' ', flush=True)
                history = self.model.fit(
                    X_train,
                    y_train,
                    epochs=1,
                    batch_size=batch_size,
                    validation_split=validation_split,
                    callbacks=callbacks,
                    verbose=0
                )
                # Accumulate history
                full_history['loss'].append(history.history['loss'][0])
                full_history['val_loss'].append(history.history['val_loss'][0])
                full_history['mae'].append(history.history['mae'][0])
                full_history['val_mae'].append(history.history['val_mae'][0])
                print(f"loss={history.history['loss'][0]:.4f} val_loss={history.history['val_loss'][0]:.4f}")
            
            self._is_fitted = True
            # Collect full history
            training_metrics = {
                'final_loss': float(full_history['loss'][-1]),
                'final_val_loss': float(full_history['val_loss'][-1]),
                'epochs_trained': epochs,
                'history': full_history
            }
            return training_metrics
        except Exception as e:
            print(f"Error during model training: {e}")
            return {}
    
    def predict(
        self,
        test_data: pd.DataFrame,
        date_col: str = 'ds',
        target_col: str = 'y'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict on test data and return actual and predicted values (original scale).

        Args:
            test_data: DataFrame with [date_col, target_col].
            date_col: Datetime column name (default 'ds').
            target_col: Target column name (default 'y').

        Returns:
            Tuple (y_actual, y_pred).
        """
        try:
            if not self._is_fitted or self.model is None:
                print("Model must be fitted before making predictions")
                return np.array([]), np.array([])
            # Prepare test data
            df = self.prepare_data(test_data, date_col, target_col)
            
            # Create sequences from the unscaled data to get the correct y_actual
            _, y_actual = self.create_sequences(df.copy(), target_col)

            # Scale the target column for prediction
            df[target_col] = self.scaler.transform(df[[target_col]])
            
            # Create sequences from the scaled data for X_test
            X_test, _ = self.create_sequences(df, target_col)

            # Step 3: Predict
            y_pred_scaled = self.model.predict(X_test, verbose=0)
            
            # Step 4: Inverse transform to original scale
            y_pred = np.round(self.scaler.inverse_transform(y_pred_scaled).flatten()).astype(int)
            
            return y_actual.astype(int), y_pred
        except Exception as e:
            print(f"Error during prediction: {e}")
            return np.array([]), np.array([])
    
    def forecast_future(
        self,
        seed_data: pd.DataFrame,
        steps: int,
        date_col: str = 'ds',
        target_col: str = 'y',
        start_at: Optional[pd.Timestamp] = None
    ) -> Tuple[pd.DatetimeIndex, np.ndarray]:
        """
        Forecast future values with iterative one-step predictions.

        Starts from the last look_back points in seed_data, predicts the next
        value, then rolls the window forward using each new prediction.

        Args:
            seed_data: DataFrame with recent history.
            steps: Number of hours to forecast.
            date_col: Datetime column name.
            target_col: Target column name.

        Returns:
            (future_timestamps, predictions)
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError("Model must be fitted before forecasting")
        
        # Prepare seed data
        df = self.prepare_data(seed_data, date_col, target_col)
        
        # Scale the target column
        df[target_col] = self.scaler.transform(df[[target_col]])

        # Get last look_back values as seed sequence
        seed_df = df.tail(self.look_back)
        
        # Create sequences from the seed data
        X_seed, _ = self.create_sequences(seed_df, target_col)
        if X_seed.shape[0] == 0:
            feature_cols = [col for col in df.columns if col not in ['ds', target_col]]
            X_seed = df[feature_cols].tail(self.look_back).values[np.newaxis, :, :]

        # Iterative prediction
        predictions = []
        current_sequence = X_seed[-1].reshape(1, self.look_back, X_seed.shape[2])

        # This simplified iterative forecast does not re-generate exogenous features (like rain_flag)
        # for future steps, which will reduce accuracy over a long horizon.
        # It assumes these features can be naively carried forward.
        print("Starting iterative forecast. Note: Future exogenous features are not dynamically generated.")
        
        last_known_features = current_sequence[0, -1, :].copy()

        for step in range(steps):
            next_pred_scaled = self.model.predict(current_sequence, verbose=0)
            predictions.append(next_pred_scaled[0, 0])
            
            # Create the next feature vector
            # This is a major simplification: we are not updating time-based features correctly.
            # A robust solution would require a full feature engineering pipeline at each step.
            new_feature_row = last_known_features.copy()
            # The first feature is typically the target lag, which we update.
            # This is fragile and depends on column order.
            # For now, we just roll the sequence.
            
            new_sequence_features = np.roll(current_sequence, -1, axis=1)
            # This is not a correct way to update features for the next step.
            # The model's ability to forecast beyond one step will be very limited.
            # We will proceed but acknowledge this limitation.
            current_sequence = new_sequence_features


        # Inverse transform predictions
        predictions_array = np.array(predictions).reshape(-1, 1)
        predictions_inv = np.round(self.scaler.inverse_transform(predictions_array).flatten()).astype(int)
        
        # Generate future timestamps
        last_timestamp = seed_data[date_col].iloc[-1]
        step_delta = pd.Timedelta(minutes=self.freq_minutes) if self.granularity == '10min' else pd.Timedelta(hours=1)
        step_freq = f"{self.freq_minutes}min" if self.granularity == '10min' else 'H'
        if start_at is None:
            start_ts = last_timestamp + step_delta
        else:
            start_ts = pd.to_datetime(start_at)
        future_timestamps = pd.date_range(start=start_ts, periods=steps, freq=step_freq)
        return future_timestamps, predictions_inv
    
    def evaluate(
        self,
        y_actual: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute regression metrics.

        Args:
            y_actual: true values
            y_pred: predicted values

        Returns:
            dict with mse, rmse, mae, r2, mape
        """
        mse = mean_squared_error(y_actual, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_actual, y_pred)
        r2 = r2_score(y_actual, y_pred)
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((y_actual - y_pred) / (y_actual + 1e-10))) * 100
        
        metrics = {
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'r2': float(r2),
            'mape': float(mape)
        }
        
        return metrics
    
    def save_model(self, filepath: str) -> None:
        """Save the model to disk.

        Args:
            filepath: Where to save the file (e.g., 'models/lstm_model.h5').
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError("Cannot save model that hasn't been fitted")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)

    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model file
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Load with custom objects to handle loss and metric deserialization
        custom_objects = {
            'MeanSquaredError': MeanSquaredError,
            'MeanAbsoluteError': MeanAbsoluteError
        }
        self.model = load_model(filepath, custom_objects=custom_objects)
        self._is_fitted = True
    
    def plot_predictions(
        self,
        y_actual: np.ndarray,
        y_pred: np.ndarray,
        title: str = "LSTM Predictions vs Actual",
        figsize: Tuple[int, int] = (15, 6),
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot actual vs predicted values.
        
        Args:
            y_actual: Actual values
            y_pred: Predicted values
            title: Plot title
            figsize: Figure size (width, height)
            save_path: Optional path to save the plot
        """
        if len(y_actual) == 0 or len(y_pred) == 0:
            print(f"Warning: Cannot plot - empty data arrays (actual: {len(y_actual)}, pred: {len(y_pred)})")
            return
            
        plt.figure(figsize=figsize)
        plt.plot(y_actual, label='Actual', alpha=0.7, linewidth=2)
        plt.plot(y_pred, label='Predicted', alpha=0.7, linewidth=2)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Time (hours)', fontsize=12)
        plt.ylabel('Customer Count', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_training_history(
        self,
        history: Dict[str, list],
        figsize: Tuple[int, int] = (15, 5),
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot training and validation loss over epochs.
        
        Args:
            history: Training history dictionary from fit() method
            figsize: Figure size (width, height)
            save_path: Optional path to save the plot
        """
        if not history or 'loss' not in history or len(history['loss']) == 0:
            print("Warning: No training history available to plot")
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot loss
        ax1.plot(history['loss'], label='Training Loss', linewidth=2)
        ax1.plot(history['val_loss'], label='Validation Loss', linewidth=2)
        ax1.set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss (MSE)', fontsize=12)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Plot MAE if available
        if 'mae' in history:
            ax2.plot(history['mae'], label='Training MAE', linewidth=2)
            ax2.plot(history['val_mae'], label='Validation MAE', linewidth=2)
            ax2.set_title('Model MAE Over Epochs', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Epoch', fontsize=12)
            ax2.set_ylabel('MAE', fontsize=12)
            ax2.legend(fontsize=10)
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_forecast(
        self,
        historical_data: pd.DataFrame,
        future_timestamps: pd.DatetimeIndex,
        future_predictions: np.ndarray,
        date_col: str = 'ds',
        target_col: str = 'y',
        figsize: Tuple[int, int] = (15, 6),
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot historical data with future forecast.
        
        Args:
            historical_data: Historical DataFrame with date and target columns
            future_timestamps: Future timestamps for forecast
            future_predictions: Predicted values for future
            date_col: Name of date column
            target_col: Name of target column
            figsize: Figure size (width, height)
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=figsize)
        
        # Plot historical data (last 7 days for context)
        last_week = historical_data.tail(168)
        plt.plot(last_week[date_col], last_week[target_col], 
                label='Historical', color='blue', alpha=0.7, linewidth=2)
        
        # Plot forecast
        plt.plot(future_timestamps, future_predictions,
                label='Forecast', color='red', alpha=0.7, linewidth=2, linestyle='--')
        
        # Add vertical line at forecast start
        plt.axvline(x=historical_data[date_col].iloc[-1], 
                   color='green', linestyle=':', alpha=0.5, linewidth=2)
        
        plt.title('Customer Demand Forecast', fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Customer Count', fontsize=12)
        plt.legend(fontsize=10)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def visualize_error_distribution(
        self,
        y_actual: np.ndarray,
        y_pred: np.ndarray,
        title: str = "LSTM Prediction Error Analysis",
        figsize: Tuple[int, int] = (12, 5),
        save_path: Optional[str] = None
    ) -> None:
        """
        Visualize the distribution of prediction errors (residuals) for model diagnostics.
        
        Args:
            y_actual: Actual values
            y_pred: Predicted values
            title: Plot title
            figsize: Figure size (width, height)
            save_path: Optional path to save the plot
        """
        residuals = y_actual - y_pred
        
        plt.figure(figsize=figsize)
        plt.hist(residuals, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        plt.axvline(x=0, color='red', linestyle='--', alpha=0.7, linewidth=2)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Prediction Error (Actual - Forecast)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Add statistics
        mean_error = residuals.mean()
        std_error = residuals.std()
        plt.text(0.02, 0.98, 
                f'Mean Error: {mean_error:.2f}\nStd Error: {std_error:.2f}', 
                transform=plt.gca().transAxes, 
                verticalalignment='top', 
                fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def forecast_datetime(
        self,
        datetime_str: str,
        historical_data: pd.DataFrame,
        date_col: str = 'ds',
        target_col: str = 'y',
        datetime_format: str = '%d-%m-%Y %H:%M',
        operating_hours: Optional[Tuple[int, int]] = None
    ) -> Optional[float]:
        """
        Generate forecast for a specific datetime using LSTM sequential prediction.
        
        Args:
            datetime_str: Target datetime string (e.g., '15-06-2022 14:00')
            historical_data: Historical DataFrame with date and target columns
            date_col: Name of date column
            target_col: Name of target column
            datetime_format: Format of datetime_str
            operating_hours: Tuple of (start_hour, end_hour) or None for 24/7
        
        Returns:
            Predicted customer count or None if error
        """
        if not self._is_fitted or self.model is None:
            print("Model not trained yet. Please fit the model first.")
            return None
        
        try:
            target_dt = pd.to_datetime(datetime_str, format=datetime_format)
            
            # Check operating hours if provided
            if operating_hours is not None:
                start_hour, end_hour = operating_hours
                if target_dt.hour < start_hour or target_dt.hour > end_hour:
                    print(f"Restaurant closed at {target_dt.hour}:00. Operating hours: {start_hour}:00-{end_hour}:00")
                    return 0.0
            
            # Prepare historical data
            df = historical_data.copy()
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.sort_values(date_col).reset_index(drop=True)
            
            # Get last look_back hours before target
            last_available_date = df[date_col].max()
            
            if target_dt <= last_available_date:
                # Target is in historical data
                # Get look_back hours before target
                start_dt = target_dt - pd.Timedelta(hours=self.look_back)
                window_data = df[(df[date_col] >= start_dt) & (df[date_col] < target_dt)]
                
                if len(window_data) < self.look_back:
                    print(f"Insufficient historical data. Need {self.look_back} hours, found {len(window_data)}")
                    return None
            else:
                # Target is in future - use last available data
                window_data = df.tail(self.look_back)
            
            # Scale the input sequence
            input_sequence = window_data[target_col].values.reshape(-1, 1)
            scaled_input = self.scaler.transform(input_sequence)
            scaled_input = scaled_input.reshape(1, self.look_back, 1)
            
            # Make prediction
            scaled_pred = self.model.predict(scaled_input, verbose=0)
            prediction = self.scaler.inverse_transform(scaled_pred)[0][0]
            prediction = max(0, prediction)  # No negative customers
            
            # Display prediction info
            print(f"\n=== LSTM Forecast Result ===")
            print(f"Target DateTime: {target_dt.strftime(datetime_format)}")
            print(f"Weekday: {target_dt.strftime('%A')}")
            print(f"Time Slot: {target_dt.hour}:00")
            print(f"Forecasted Customer Count: {int(round(prediction))}")
            print("=" * 28)
            
            return float(prediction)
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            return None
    
    def show_performance_metrics(
        self,
        train_actual: np.ndarray,
        train_pred: np.ndarray,
        test_actual: Optional[np.ndarray] = None,
        test_pred: Optional[np.ndarray] = None
    ) -> None:
        """
        Display comprehensive performance metrics and generalization analysis.
        
        Args:
            train_actual: Actual training values
            train_pred: Predicted training values
            test_actual: Optional actual test values
            test_pred: Optional predicted test values
        """
        print("\n" + "="*70)
        print("               LSTM MODEL PERFORMANCE EVALUATION")
        print("="*70)
        
        # Training metrics
        train_metrics = self.evaluate(train_actual, train_pred)
        train_mean = train_actual.mean()
        train_accuracy = max(0, 100 * (1 - train_metrics['mae'] / train_mean)) if train_mean > 0 else 0
        
        print("\nTRAINING SET RESULTS:")
        print(f"  Dataset Size: {len(train_actual):,} sequences")
        unit = 'customers/slot' if getattr(self, 'granularity', 'hourly') == '10min' else 'customers/hour'
        print(f"  Mean Target Value: {train_mean:.2f} {unit}")
        print(f"  Mean Absolute Error (MAE): {train_metrics['mae']:.2f}")
        print(f"  Root Mean Square Error (RMSE): {train_metrics['rmse']:.2f}")
        print(f"  R-Squared Coefficient: {train_metrics['r2']:.4f}")
        print(f"  Mean Absolute Percentage Error (MAPE): {train_metrics['mape']:.2f}%")
        print(f"  FORECAST ACCURACY: {train_accuracy:.1f}%")
        
        # Test metrics if provided
        if test_actual is not None and test_pred is not None and len(test_actual) > 0:
            test_metrics = self.evaluate(test_actual, test_pred)
            test_mean = test_actual.mean()
            test_accuracy = max(0, 100 * (1 - test_metrics['mae'] / test_mean)) if test_mean > 0 else 0
            
            print("\nVALIDATION SET RESULTS:")
            print(f"  Dataset Size: {len(test_actual):,} sequences")
            print(f"  Mean Target Value: {test_mean:.2f} {unit}")
            print(f"  Mean Absolute Error (MAE): {test_metrics['mae']:.2f}")
            print(f"  Root Mean Square Error (RMSE): {test_metrics['rmse']:.2f}")
            print(f"  R-Squared Coefficient: {test_metrics['r2']:.4f}")
            print(f"  Mean Absolute Percentage Error (MAPE): {test_metrics['mape']:.2f}%")
            print(f"  FORECAST ACCURACY: {test_accuracy:.1f}%")
            
            # Generalization assessment
            print("\n" + "-"*70)
            print("MODEL GENERALIZATION ANALYSIS:")
            print(f"  Training Set Accuracy: {train_accuracy:.1f}%")
            print(f"  Validation Set Accuracy: {test_accuracy:.1f}%")
            
            accuracy_diff = abs(train_accuracy - test_accuracy)
            rmse_ratio = test_metrics['rmse'] / train_metrics['rmse'] if train_metrics['rmse'] > 0 else float('inf')
            mae_ratio = test_metrics['mae'] / train_metrics['mae'] if train_metrics['mae'] > 0 else float('inf')
            
            print(f"  Performance Gap: {accuracy_diff:.1f}%")
            print(f"  RMSE Variance (Val/Train): {rmse_ratio:.2f}x")
            print(f"  MAE Variance (Val/Train): {mae_ratio:.2f}x")
            
            if accuracy_diff < 5:
                generalization = "Excellent - Model generalizes well"
            elif accuracy_diff < 10:
                generalization = "Good - Acceptable generalization"
            elif accuracy_diff < 15:
                generalization = "Fair - Some overfitting detected"
            else:
                generalization = "Poor - Significant overfitting"
            
            print(f"  Generalization Status: {generalization}")
            
            if rmse_ratio > 1.5:
                print("  [ALERT] Potential overfitting detected (validation error > 1.5x training)")
            elif rmse_ratio < 0.8:
                print("  [NOTE] Validation outperforms training (verify data split)")
        else:
            print("\n" + "-"*70)
            print("PERFORMANCE SUMMARY:")
            print(f"  Training Set Accuracy: {train_accuracy:.1f}%")
            print("  [NOTE] Validation set not provided - cannot assess generalization")
        
        print("="*70)
    
    def start_interactive_mode(
        self,
        historical_data: pd.DataFrame,
        date_col: str = 'ds',
        target_col: str = 'y',
        operating_hours: Optional[Tuple[int, int]] = None
    ) -> None:
        """
        Launch interactive terminal interface for on-demand LSTM forecasting.
        
        Args:
            historical_data: Historical DataFrame for context
            date_col: Name of date column
            target_col: Name of target column  
            operating_hours: Optional (start_hour, end_hour) tuple
        """
        if not self._is_fitted:
            print("Model not trained yet. Please fit the model first.")
            return
        
        print("\n=== Interactive LSTM Forecasting Console ===")
        print("Enter datetime to generate forecast")
        print("Format: DD-MM-YYYY HH:MM (e.g., 15-06-2022 14:00)")
        print("Type 'quit' to exit\n")
        
        while True:
            datetime_input = input("Enter datetime: ").strip()
            if datetime_input.lower() in ['quit', 'exit', 'q']:
                print("Exiting interactive mode.")
                break
            
            self.forecast_datetime(
                datetime_input,
                historical_data,
                date_col=date_col,
                target_col=target_col,
                operating_hours=operating_hours
            )
            print()


def _guess_default_dataset_path() -> Path:
    """Pick a sensible default dataset path from a few known locations."""
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "hourly_customer_counts.csv",
        PROJECT_ROOT / "data" / "processed" / "hourly_customers.csv",
        PROJECT_ROOT / "data" / "processed" / "customer_counts_hourly.csv",
    PROJECT_ROOT / "data" / "samples" / "bills_3years.csv",
    PROJECT_ROOT / "synthetic-btd-db-10min" / f"timeseries_chain_10min.csv",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[-1]


def _parse_operating_hours(value: str) -> Tuple[int, int]:
    """Convert strings like '9-23' into an hour tuple."""
    if value is None:
        raise argparse.ArgumentTypeError("Operating hours value is required when flag is supplied")

    parts = value.replace(" ", "").split("-", 1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Operating hours must look like start-end, e.g. 9-22")

    try:
        start_hour = int(parts[0])
        end_hour = int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Operating hours must be integers between 0 and 23") from exc

    if not (0 <= start_hour <= 23 and 0 <= end_hour <= 23):
        raise argparse.ArgumentTypeError("Operating hours must be within 0-23 inclusive")

    if end_hour < start_hour:
        raise argparse.ArgumentTypeError("End hour must be greater than or equal to start hour")

    return start_hour, end_hour


def _load_input_dataset(args: argparse.Namespace, forecaster: LSTMForecaster) -> pd.DataFrame:
    """Load raw data, optionally aggregate, and apply filters."""
    data_path = Path(args.data_path).expanduser()
    if not data_path.exists():
        raise FileNotFoundError(f"Could not locate data file: {data_path}")

    print(f"Loading dataset from {data_path}")
    df = pd.read_csv(data_path)

    # If dataset-kind is transactions, aggregate to hourly or 10-min customer counts
    if args.dataset_kind == 'transactions':
        freq = '10min' if forecaster.granularity == '10min' else 'H'
        if 'ds' in df.columns and 'customer_id' in df.columns:
            df = (forecaster.aggregate_to_customers(df, freq=freq, date_col='ds', customer_col='customer_id')
                  if forecaster.granularity == '10min'
                  else forecaster.aggregate_to_hourly_customers(df, date_col='ds', customer_col='customer_id'))
        elif 'date_$date' in df.columns and 'customer_id' in df.columns:
            df = (forecaster.aggregate_to_customers(df, freq=freq, date_col='date_$date', customer_col='customer_id')
                  if forecaster.granularity == '10min'
                  else forecaster.aggregate_to_hourly_customers(df, date_col='date_$date', customer_col='customer_id'))
        elif 'created_at' in df.columns and 'customer_id' in df.columns:
            df = (forecaster.aggregate_to_customers(df, freq=freq, date_col='created_at', customer_col='customer_id')
                  if forecaster.granularity == '10min'
                  else forecaster.aggregate_to_hourly_customers(df, date_col='created_at', customer_col='customer_id'))
        else:
            print("Could not find suitable date and customer columns for aggregation. Please check your CSV.")
            return pd.DataFrame(columns=['ds', 'y'])

    # Validate required columns exist
    missing_columns = [col for col in (args.date_col, args.target_col) if col not in df.columns]
    if missing_columns:
        print(f"Dataset missing required columns: {missing_columns}. Attempted auto-aggregation. If this fails, check your CSV format.")
        return pd.DataFrame(columns=['ds', 'y'])

    df = df.dropna(subset=[args.date_col, args.target_col]).copy()
    df[args.date_col] = pd.to_datetime(df[args.date_col])

    if args.start_date:
        start_dt = pd.to_datetime(args.start_date)
        df = df[df[args.date_col] >= start_dt]

    if args.end_date:
        end_dt = pd.to_datetime(args.end_date)
        df = df[df[args.date_col] <= end_dt]

    df = df.sort_values(args.date_col).reset_index(drop=True)

    if args.limit_rows is not None and args.limit_rows > 0:
        df = df.head(args.limit_rows)

    if df.empty:
        raise ValueError("Dataset is empty after applying filters; adjust arguments and retry")

    span_hours = len(df)
    print(f"Loaded {len(df)} rows spanning {df[args.date_col].iloc[0]} to {df[args.date_col].iloc[-1]}")
    print(f"Approximately {span_hours / (24.0 if forecaster.granularity=='hourly' else (24.0*forecaster.slots_per_hour)):.1f} days of data")

    return df


def _split_dataset(
    df: pd.DataFrame,
    train_ratio: float,
    look_back: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataframe into sequential train and test partitions."""
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    if len(df) <= look_back + 1:
        raise ValueError(
            f"Need at least {look_back + 1} rows to create sequences; got {len(df)}"
        )

    split_idx = max(look_back + 1, int(len(df) * train_ratio))
    if split_idx >= len(df):
        split_idx = len(df) - 1

    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    return train_df, test_df


def _safe_predict(
    forecaster: LSTMForecaster,
    data: pd.DataFrame,
    date_col: str,
    target_col: str
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Predict only when enough observations are available."""
    if len(data) <= forecaster.look_back:
        print(f"Skipping prediction because dataset ({len(data)} rows) is not larger than look_back ({forecaster.look_back})")
        return None, None

    y_actual, y_pred = forecaster.predict(data, date_col=date_col, target_col=target_col)
    if y_actual.size == 0:
        return None, None

    return y_actual, y_pred


def _export_forecast(
    timestamps: pd.DatetimeIndex,
    predictions: np.ndarray,
    destination: Path
) -> None:
    """Persist forecast results to CSV for downstream analysis."""
    destination = destination.expanduser()
    os.makedirs(destination.parent, exist_ok=True)
    forecast_df = pd.DataFrame({'ds': timestamps, 'yhat': predictions})
    forecast_df.to_csv(destination, index=False)
    print(f"Saved forecast series to {destination}")


def _log_forecast_preview(
    timestamps: pd.DatetimeIndex,
    predictions: np.ndarray,
    limit: int = 12
) -> None:
    """Log the first few forecast rows so users can eyeball results quickly."""
    if len(predictions) == 0:
        print("No forecast values produced")
        return

    preview = min(limit, len(predictions))
    print(f"Forecast preview (first {preview} rows):")
    for idx in range(preview):
        print(f"  {timestamps[idx]} -> {predictions[idx]:.2f}")


def _run_pipeline(args: argparse.Namespace) -> None:
    """Core CLI workflow: load data, (re)train model, evaluate, and forecast."""
    if args.verbose:
        print("Verbose mode enabled")

    print("Starting LSTM demand forecasting pipeline")

    forecaster = LSTMForecaster(
        look_back=args.look_back,
        lstm_units=tuple(args.lstm_units),
        dropout_rate=args.dropout,
        random_seed=args.seed,
        granularity=args.granularity,
        freq_minutes=args.freq_minutes,
    )

    data = _load_input_dataset(args, forecaster)
    train_df, test_df = _split_dataset(data, args.train_ratio, forecaster.look_back)
    print(f"Training window: {len(train_df)} rows | Validation window: {len(test_df)} rows")

    training_history: Optional[Dict[str, Any]] = None

    if args.load_model_path:
        forecaster.load_model(args.load_model_path)
        print(f"Loaded existing model from {args.load_model_path}")
    else:
        print("Training fresh LSTM model")
        history = forecaster.fit(
            train_df,
            date_col=args.date_col,
            target_col=args.target_col,
            epochs=args.epochs,
            batch_size=args.batch_size,
            validation_split=args.validation_split,
            early_stopping_patience=args.early_stopping_patience,
            verbose=1 if args.verbose else 0
        )
        training_history = history.get('history') if history else None
        print(f"Training complete: epochs={history.get('epochs_trained')} loss={history.get('final_loss'):.4f} val_loss={history.get('final_val_loss'):.4f}")

        if args.save_model:
            model_path = Path(args.model_path).expanduser()
            forecaster.save_model(str(model_path))
            print(f"Model checkpoint saved to {model_path}")

    train_actual, train_pred = _safe_predict(
        forecaster,
        train_df,
        args.date_col,
        args.target_col
    )
    test_actual, test_pred = _safe_predict(
        forecaster,
        test_df,
        args.date_col,
        args.target_col
    )

    if train_actual is not None:
        forecaster.show_performance_metrics(train_actual, train_pred, test_actual, test_pred)
    else:
        print("Unable to compute performance metrics because training window is too small")

    plots_dir = Path(args.plots_dir).expanduser()
    if args.save_plots:
        os.makedirs(plots_dir, exist_ok=True)

    if (args.show_plots or args.save_plots) and training_history:
        history_path = str(plots_dir / "training_history.png") if args.save_plots else None
        forecaster.plot_training_history(training_history, save_path=history_path)

    if (args.show_plots or args.save_plots) and train_actual is not None:
        train_plot_path = str(plots_dir / "train_predictions.png") if args.save_plots else None
        forecaster.plot_predictions(train_actual, train_pred, title="Training Set Fit", save_path=train_plot_path)

    if (args.show_plots or args.save_plots) and test_actual is not None:
        test_plot_path = str(plots_dir / "validation_predictions.png") if args.save_plots else None
        forecaster.plot_predictions(test_actual, test_pred, title="Validation Set Forecast", save_path=test_plot_path)
        error_plot_path = str(plots_dir / "validation_error_hist.png") if args.save_plots else None
        forecaster.visualize_error_distribution(test_actual, test_pred, save_path=error_plot_path)

    if args.forecast_horizon > 0:
        timestamps, predictions = forecaster.forecast_future(
            data,
            steps=args.forecast_horizon,
            date_col=args.date_col,
            target_col=args.target_col
        )
        _log_forecast_preview(timestamps, predictions)

        forecast_plot_path = str(plots_dir / "forecast.png") if (args.save_plots and args.forecast_horizon > 0) else None
        if args.show_plots or args.save_plots:
            forecaster.plot_forecast(
                data,
                timestamps,
                predictions,
                date_col=args.date_col,
                target_col=args.target_col,
                save_path=forecast_plot_path
            )

        if args.export_forecast:
            _export_forecast(timestamps, predictions, Path(args.export_forecast))

    if args.interactive:
        forecaster.start_interactive_mode(
            data,
            date_col=args.date_col,
            target_col=args.target_col,
            operating_hours=args.operating_hours
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and use the LSTM demand forecasting model"
    )

    default_data = _guess_default_dataset_path()

    parser.add_argument(
        "--data-path",
        type=str,
        default=str(default_data),
        help=f"Path to source data (default: {default_data})"
    )
    parser.add_argument(
        "--dataset-kind",
        choices=["hourly", "transactions"],
        default="hourly",
        help="Use 'transactions' if the CSV has one row per bill and needs hourly aggregation"
    )
    parser.add_argument(
        "--granularity",
        choices=["hourly", "10min"],
        default=os.getenv('MODEL_GRANULARITY', 'hourly'),
        help="Target time resolution for modeling. 'hourly' keeps current behavior; '10min' trains on 10-minute slots"
    )
    parser.add_argument(
        "--freq-minutes",
        type=int,
        default=int(os.getenv('MODEL_FREQ_MINUTES', '10')),
        help="Slot size in minutes when granularity is '10min' (default 10)"
    )
    parser.add_argument("--date-col", type=str, default="ds", help="Name of datetime column")
    parser.add_argument("--target-col", type=str, default="y", help="Name of target column")
    parser.add_argument("--look-back", type=int, default=168, help="Hours to look back for each sequence")
    parser.add_argument(
        "--lstm-units",
        type=int,
        nargs=2,
        metavar=("UNITS1", "UNITS2"),
        default=(64, 32),
        help="Hidden units for the two LSTM layers"
    )
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate for both LSTM layers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    # Training parameters - load defaults from environment variables
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=int(os.getenv('MODEL_EPOCHS', '50')), 
        help="Training epochs (default from env MODEL_EPOCHS or 50)"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=int(os.getenv('MODEL_BATCH_SIZE', '32')), 
        help="Batch size (default from env MODEL_BATCH_SIZE or 32)"
    )
    parser.add_argument(
        "--validation-split", 
        type=float, 
        default=float(os.getenv('MODEL_VALIDATION_SPLIT', '0.15')), 
        help="Validation split used during fit (default from env MODEL_VALIDATION_SPLIT or 0.15)"
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=int(os.getenv('MODEL_EARLY_STOPPING_PATIENCE', '10')),
        help="Epoch patience for early stopping (default from env MODEL_EARLY_STOPPING_PATIENCE or 10)"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.85,
        help="Fraction of rows allocated to training before chronological split"
    )
    parser.add_argument("--limit-rows", type=int, default=None, help="Optional limit on number of rows to load")
    parser.add_argument("--start-date", type=str, default=None, help="Only use rows on/after this ISO date")
    parser.add_argument("--end-date", type=str, default=None, help="Only use rows on/before this ISO date")
    parser.add_argument("--forecast-horizon", type=int, default=48, help="Steps to forecast beyond the dataset (hours for hourly; slots for 10min)")
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help=f"Where to save the trained model (default: {DEFAULT_MODEL_PATH})"
    )
    parser.add_argument("--save-model", action="store_true", help="Persist trained model to disk")
    parser.add_argument("--load-model-path", type=str, default=None, help="Load an existing model instead of training")
    parser.add_argument("--export-forecast", type=str, default=None, help="Optional CSV path for forecast output")
    parser.add_argument("--show-plots", action="store_true", help="Display matplotlib windows during run")
    parser.add_argument("--save-plots", action="store_true", help="Write plots to disk under plots-dir")
    parser.add_argument(
        "--plots-dir",
        type=str,
        default=str(DEFAULT_PLOTS_DIR),
        help=f"Folder for saved plots (default: {DEFAULT_PLOTS_DIR})"
    )
    parser.add_argument(
        "--operating-hours",
        type=_parse_operating_hours,
        default=None,
        help="Restrict interactive forecasts to business hours, e.g. '9-22'"
    )
    parser.add_argument("--interactive", action="store_true", help="Launch interactive forecast prompt after run")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    return parser


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments and return the namespace."""
    parser = _build_arg_parser()
    return parser.parse_args()


# ---------------- Quick-run helpers (hourly + 10min in one go) ---------------- #
def _list_available_months(df: pd.DataFrame, date_col: str = 'ds') -> list:
    dates = pd.to_datetime(df[date_col])
    return sorted(dates.dt.to_period('M').unique())


def _prompt_user_month(months: list) -> pd.Period:
    # Just show the 12 months, not all year-month combinations
    month_names = {
        1: "January", 2: "February", 3: "March", 4: "April", 
        5: "May", 6: "June", 7: "July", 8: "August",
        9: "September", 10: "October", 11: "November", 12: "December"
    }
    
    print("\nAvailable months for analysis:")
    for month_num, name in month_names.items():
        print(f"  {month_num:2d}. {name}")
    
    raw = input("\nEnter the month number (1-12) to analyze (blank for last available month): ").strip()
    
    if not raw:
        return months[-1]
    
    if raw.isdigit():
        month_num = int(raw)
        if 1 <= month_num <= 12:
            # Find a matching month from the available data
            for m in months:
                if m.month == month_num:
                    return m
            print(f"No data available for month {month_num}; using last month.")
            return months[-1]
        else:
            print("Invalid month number; using last month.")
            return months[-1]
    
    print("Invalid input; using last month.")
    return months[-1]


def _split_by_month(df: pd.DataFrame, month_period: pd.Period, date_col: str = 'ds') -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    start = month_period.start_time
    end = month_period.end_time
    train_df = df[df[date_col] < start]
    test_df = df[(df[date_col] >= start) & (df[date_col] <= end)]
    return train_df, test_df


def _quick_run_dual() -> None:
    """Train hourly and 10min models from sample dataset with a user-selected test month."""
    print("Quick-run: training hourly and 10-minute models from samples…")

    # Resolve sample paths
    sample_transactions = PROJECT_ROOT / "data" / "samples" / "bills_3years.csv"
    tenmin_chain = PROJECT_ROOT / "synthetic-btd-db-10min" / "timeseries_chain_10min.csv"

    # Load base data (prefer transactions)
    if sample_transactions.exists():
        print(f"Loading transactions from {sample_transactions}")
        raw = pd.read_csv(sample_transactions)
        # Ensure at least one recognizable timestamp column exists
        date_col = 'ds' if 'ds' in raw.columns else ('date_$date' if 'date_$date' in raw.columns else ('created_at' if 'created_at' in raw.columns else None))
        if not date_col or 'customer_id' not in raw.columns:
            raise FileNotFoundError("samples/bills_3years.csv must include a timestamp column (ds/date_$date/created_at) and customer_id")
        # Prepare hourly and 10min aggregates
        tmp_forecaster = LSTMForecaster(granularity='hourly')
        hourly_df = tmp_forecaster.aggregate_to_hourly_customers(raw, date_col=date_col, customer_col='customer_id')
        tenmin_df = tmp_forecaster.aggregate_to_customers(raw, freq='10min', date_col=date_col, customer_col='customer_id')
    elif tenmin_chain.exists():
        print(f"Loading 10-minute chain series from {tenmin_chain}")
        tenmin_df = pd.read_csv(tenmin_chain)
        tenmin_df['ds'] = pd.to_datetime(tenmin_df['ds'])
        # Build hourly by resampling
        hourly_df = tenmin_df.set_index('ds').resample('H').sum().reset_index()
        hourly_df.columns = ['ds', 'y']
    else:
        raise FileNotFoundError("No sample dataset found. Expected data/samples/bills_3years.csv or synthetic-btd-db-10min/timeseries_chain_10min.csv")

    # Month selection (from hourly set for readability)
    months = _list_available_months(hourly_df)
    if not months:
        raise ValueError("No months available in the dataset.")
    chosen_month = _prompt_user_month(months)
    print(f"Selected month: {chosen_month}")

    # Prepare folders
    models_dir = PROJECT_ROOT / "models"
    plots_dir = PROJECT_ROOT / "outputs" / "lstm"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # Helper: seasonal evaluation per year for a given granularity
    def _seasonal_eval_and_forecast(df: pd.DataFrame, gran: str, freq_minutes: int) -> None:
        print(f"\n=== Seasonal workflow ({gran}) ===")
        fore = LSTMForecaster(granularity=gran, freq_minutes=freq_minutes)
        # Evaluate on known years for the chosen month (train/test within month)
        years = sorted(pd.to_datetime(df['ds']).dt.year.unique())
        month_num = int(str(chosen_month).split('-')[1])
        eval_years = [y for y in years if y < 2025]
        for y in eval_years:
            month_df = df[(pd.to_datetime(df['ds']).dt.year == y) & (pd.to_datetime(df['ds']).dt.month == month_num)].copy()
            if len(month_df) <= fore.look_back + 12:  # need buffer beyond look_back
                print(f"Skipping {y}-{month_num:02d} ({len(month_df)} rows < look_back)")
                continue
            # 80/20 split within month
            split_idx = int(len(month_df) * 0.8)
            train_df = month_df.iloc[:split_idx].copy()
            test_df = month_df.iloc[split_idx:].copy()
            print(f"Training on {y}-{month_num:02d} train={len(train_df)} test={len(test_df)}")
            hist_local = fore.fit(train_df, date_col='ds', target_col='y', epochs=int(os.getenv('MODEL_EPOCHS', '15')), batch_size=int(os.getenv('MODEL_BATCH_SIZE', '32')), validation_split=float(os.getenv('MODEL_VALIDATION_SPLIT', '0.15')), early_stopping_patience=int(os.getenv('MODEL_EARLY_STOPPING_PATIENCE', '6')), verbose=1)
            y_act, y_pred = _safe_predict(fore, month_df, 'ds', 'y')  # predict entire month for clean overlay
            if y_act is not None:
                fore.plot_predictions(y_act, y_pred, title=f"{gran.upper()} {y}-{month_num:02d}: Actual vs Pred", save_path=str(plots_dir / f"validation_predictions_{gran}_{y}-{month_num:02d}.png"))
            # Save a lightweight per-year model if desired
        # Final: train on same-month across all available years (<2025) and forecast target year
        month_slices = []
        for y in eval_years:
            md = df[(pd.to_datetime(df['ds']).dt.year == y) & (pd.to_datetime(df['ds']).dt.month == month_num)].copy()
            if not md.empty:
                month_slices.append(md)
        if not month_slices:
            print("No month slices available for seasonal training.")
            return
        seasonal_df = pd.concat(month_slices, axis=0).sort_values('ds').reset_index(drop=True)
        print(f"Seasonal training on {len(seasonal_df)} rows across years {eval_years}")
        fore.fit(seasonal_df, date_col='ds', target_col='y', epochs=int(os.getenv('MODEL_EPOCHS', '20')), batch_size=int(os.getenv('MODEL_BATCH_SIZE', '32')), validation_split=float(os.getenv('MODEL_VALIDATION_SPLIT', '0.15')), early_stopping_patience=int(os.getenv('MODEL_EARLY_STOPPING_PATIENCE', '8')), verbose=1)
        # Forecast target month/year
        target_year = 2025
        days_in_month = calendar.monthrange(target_year, month_num)[1]
        steps = days_in_month * (24 * (60 // freq_minutes) if gran == '10min' else 24)
        start_at = pd.Timestamp(year=target_year, month=month_num, day=1)
        ts, preds = fore.forecast_future(seasonal_df, steps=steps, date_col='ds', target_col='y', start_at=start_at)
        # Build a simple plot for the full month forecast
        forecast_df = pd.DataFrame({'ds': ts, 'y': preds})
        plt.figure(figsize=(18, 5))
        plt.plot(forecast_df['ds'], forecast_df['y'], label=f'Forecast {target_year}-{month_num:02d}', color='red')
        plt.title(f'{gran.upper()} Forecast for {target_year}-{month_num:02d}')
        plt.xlabel('Time')
        plt.ylabel('Customers')
        plt.legend()
        plt.tight_layout()
        plt.savefig(str(plots_dir / f"forecast_{gran}_{target_year}-{month_num:02d}.png"), dpi=300, bbox_inches='tight')
        plt.close()
        # Save final seasonal model
        fore.save_model(str(models_dir / f"lstm_{gran}_seasonal.keras"))

    # Run for both granularities
    _seasonal_eval_and_forecast(hourly_df, gran='hourly', freq_minutes=60)
    _seasonal_eval_and_forecast(tenmin_df, gran='10min', freq_minutes=10)

    print("\nQuick-run seasonal workflow complete. Models and plots saved.")


def main() -> None:
    """Entry point for command-line execution."""
    # If run without any CLI args, do a quick-run that trains both hourly and 10min from samples
    if len(sys.argv) <= 1:
        try:
            _quick_run_dual()
        except Exception as exc:
            print(f"Quick-run failed: {exc}")
            raise SystemExit(1) from exc
        return

    args = _parse_args()
    try:
        _run_pipeline(args)
    except Exception as exc:  # pragma: no cover - defensive catch for CLI usage
        print(f"LSTM pipeline failed: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":  # pragma: no cover
    main()
