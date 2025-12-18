# LSTM Customer Demand Forecasting

A comprehensive LSTM-based forecasting system for predicting customer demand at both hourly and 10-minute granularities, with GPU support for accelerated training.

## 📊 Overview

This project implements a Long Short-Term Memory (LSTM) neural network to forecast customer demand using historical transaction data. The system supports dual-granularity forecasting (hourly and 10-minute intervals) and includes seasonal evaluation capabilities for robust predictions.

## ✨ Key Features

- **Dual Granularity Support**: Forecast at both hourly and 10-minute intervals
- **GPU Acceleration**: Optimized for NVIDIA GPUs with TensorFlow CUDA support
- **Seasonal Forecasting**: Train on historical seasonal patterns for improved accuracy
- **Rich Feature Engineering**: 
  - Lag features (1, 24, 168 hours)
  - Rolling averages (3, 7 days)
  - Cyclical time features (hour, day, month with sin/cos encoding)
  - Peak hours identification (lunch/dinner times)
  - Seasonal indicators (summer, monsoon, festival seasons)
- **Automated Workflow**: Single-command execution for training and forecasting
- **Visualization**: Comprehensive plots for training, validation, and forecasts

## 🏗️ Architecture

### Model Components

1. **LSTM Layers**:
   - Layer 1: 100 units with ReLU activation (return sequences)
   - Layer 2: 50 units with ReLU activation
   - Dropout: 0.2 rate for regularization
   - Dense layers: 50 units → 1 output

2. **Feature Engineering**:
   - Time-based features (hour, day of week, month)
   - Cyclical encodings (sin/cos transformations)
   - Lag features for temporal dependencies
   - Rolling averages for trend capture
   - Business-specific flags (peak hours, seasons)

3. **Data Preprocessing**:
   - MinMax scaling (0-1 range)
   - Sliding window sequences
   - Train/validation splitting

## 📁 Project Structure

```
For STEP/
├── lstm_model.py         # Latest version with GPU configuration
├── lstm_model 1.py       # Version 1
├── lstm_model 2.py       # Version 2
├── Test Result Images/   # Training and validation results
│   ├── Training_10Min.png
│   ├── Training_Hourly.png
│   └── Validation_Hourly.png
└── README.md            # This file
```

## 🚀 Getting Started

### Prerequisites

```bash
# Python 3.8+
# TensorFlow 2.x with CUDA support (for GPU)
# NVIDIA GPU drivers (for GPU acceleration)

pip install tensorflow[and-cuda]
pip install numpy pandas scikit-learn matplotlib
```

### GPU Setup

For optimal performance with NVIDIA RTX 4060 or similar GPUs:

1. **Update NVIDIA Drivers**: [Download here](https://www.nvidia.com/download/index.aspx)
2. **Verify GPU**: Run `nvidia-smi` in terminal
3. **Install CUDA-enabled TensorFlow**:
   ```bash
   pip install tensorflow[and-cuda] --upgrade
   ```

The system will automatically detect and configure GPU usage.

### Quick Start

Simply run the model without any arguments for automated training:

```bash
python lstm_model.py
```

This will:
1. Load sample data from `data/samples/bills_3years.csv`
2. Prompt you to select a month for forecasting
3. Train both hourly and 10-minute models
4. Generate validation plots
5. Create forecasts for the selected month in 2025
6. Save models to `models/` directory
7. Save plots to `outputs/lstm/` directory

## 📊 Results

### Training Performance

#### Hourly Model Training
![Hourly Training Results](Test%20Result%20Images/Training_Hourly.png)

The hourly model shows excellent convergence with minimal overfitting, achieving low MSE and MAE on both training and validation sets.

#### 10-Minute Model Training
![10-Minute Training Results](Test%20Result%20Images/Training_10Min.png)

The 10-minute granularity model captures finer temporal patterns while maintaining robust performance across validation data.

#### Validation Results
![Validation Results](Test%20Result%20Images/Validation_Hourly.png)

The model demonstrates strong predictive accuracy on held-out validation data, with predictions closely tracking actual customer counts across different time periods.

## ⚙️ Configuration

The model can be configured via environment variables:

```python
# Model Architecture
MODEL_LSTM_LOOK_BACK=168          # Look-back window (hours)
MODEL_LSTM_UNITS=64,32            # LSTM layer units
MODEL_LSTM_DROPOUT=0.2            # Dropout rate

# Feature Engineering
MODEL_LAGS=1,24,168              # Lag values (hours)
MODEL_ROLLING_WINDOWS=3,7         # Rolling windows (days)
MODEL_LUNCH_HOURS=13,14,15       # Lunch peak hours
MODEL_DINNER_HOURS=19,20,21      # Dinner peak hours
MODEL_SUMMER_MONTHS=4,5,6        # Summer months
MODEL_MONSOON_MONTHS=7,8,9       # Monsoon months
MODEL_FESTIVAL_MONTHS=10,11,12   # Festival season

# Training Parameters
MODEL_EPOCHS=50                   # Training epochs
MODEL_BATCH_SIZE=32              # Batch size
MODEL_VALIDATION_SPLIT=0.15      # Validation split ratio
MODEL_EARLY_STOPPING_PATIENCE=10 # Early stopping patience
MODEL_RANDOM_SEED=42             # Random seed for reproducibility
```

## 🔧 Advanced Usage

### Command-Line Arguments

```bash
# Custom training with specific parameters
python lstm_model.py --data path/to/data.csv --epochs 100 --batch-size 64

# Forecast specific months
python lstm_model.py --forecast-month 2025-12

# Use specific granularity
python lstm_model.py --granularity 10min
```

### API Usage

```python
from lstm_model import LSTMForecaster

# Initialize forecaster
forecaster = LSTMForecaster(
    look_back=168,
    lstm_units=(64, 32),
    dropout_rate=0.2,
    granularity='hourly'
)

# Prepare data
hourly_data = forecaster.aggregate_to_hourly_customers(
    bills_df,
    date_col='ds',
    customer_col='customer_id'
)

# Train model
forecaster.fit(
    hourly_data,
    epochs=50,
    batch_size=32,
    validation_split=0.15
)

# Make predictions
timestamps, predictions = forecaster.forecast_future(
    hourly_data,
    steps=30*24,  # 30 days
    start_at='2025-01-01'
)

# Save model
forecaster.save_model('models/my_model.keras')
```

## 📈 Model Performance Metrics

The model tracks multiple metrics during training:

- **MSE (Mean Squared Error)**: Primary loss function
- **MAE (Mean Absolute Error)**: Average prediction error
- **R² Score**: Coefficient of determination
- **RMSE (Root Mean Squared Error)**: Square root of MSE

## 🔬 Methodology

### Data Processing Pipeline

1. **Aggregation**: Transaction data → Time-series counts
2. **Feature Engineering**: Create lag, rolling, and cyclical features
3. **Normalization**: MinMax scaling to [0,1]
4. **Sequence Creation**: Sliding windows of specified look-back
5. **Train/Validation Split**: 85/15 or custom ratio
6. **Model Training**: LSTM with early stopping
7. **Forecasting**: Future period predictions with inverse scaling

### Seasonal Approach

The system implements a sophisticated seasonal training strategy:

1. Identify target month for forecasting
2. Extract same-month data across all historical years
3. Train separate models per year for validation
4. Combine all historical same-month data for final training
5. Generate forecast for target year

This approach captures month-specific patterns and seasonal variations effectively.

## 📝 File Versions

- **`lstm_model.py`**: Latest version with GPU configuration and enhanced error handling
- **`lstm_model 1.py`**: Version 1 - Base implementation
- **`lstm_model 2.py`**: Version 2 - Intermediate enhancements

## 🤝 Contributing

Contributions are welcome! Areas for enhancement:

- Additional LSTM architectures (stacked, bidirectional)
- Hyperparameter tuning automation
- Multi-location support
- Real-time prediction API
- Additional visualization options

## 📄 License

This project is part of the BTD (Business Transaction Data) forecasting system.

## 🐛 Troubleshooting

### GPU Not Detected

If you see "NO GPU DETECTED":

1. Check GPU status: `nvidia-smi`
2. Update NVIDIA drivers
3. Reinstall TensorFlow with CUDA: `pip install tensorflow[and-cuda] --upgrade`
4. Verify CUDA toolkit installation

### Memory Issues

If encountering OOM (Out of Memory) errors:

1. Reduce `batch_size` (e.g., from 32 to 16)
2. Reduce `look_back` window
3. Enable memory growth (already configured in code)
4. Process data in smaller chunks

### Poor Predictions

If model predictions are inaccurate:

1. Increase `epochs` for more training
2. Adjust `look_back` window
3. Add more feature engineering
4. Check for data quality issues
5. Consider seasonal training approach

## 📞 Support

For issues or questions, please check the documentation or review the training plots in `Test Result Images/` to verify model performance.

---

**Last Updated**: December 2025  
**TensorFlow Version**: 2.x  
**Python Version**: 3.8+
