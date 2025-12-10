"""
Project Configuration Module
Centralized configuration for the Nonlinear Pattern Prediction Deep Learning project
"""

import os
from pathlib import Path
from datetime import datetime

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "datasets"
RAW_DATA_DIR = DATASET_DIR / "raw"
PROCESSED_DATA_DIR = DATASET_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"

# Create directories if they don't exist
for directory in [DATA_DIR, DATASET_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, 
                  MODELS_DIR, RESULTS_DIR, LOGS_DIR, CHECKPOINTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================
DATASET_CONFIG = {
    "name": "eeg_nonlinear_patterns",
    "version": "1.0.0",
    "description": "EEG dataset for nonlinear pattern prediction",
    "train_split": 0.7,
    "val_split": 0.15,
    "test_split": 0.15,
    "random_seed": 42,
    "normalize": True,
    "normalization_method": "zscore",  # Options: "zscore", "minmax", "robust"
    "remove_outliers": True,
    "outlier_threshold": 3.0,  # Standard deviations
}

# ============================================================================
# EEG CONFIGURATION
# ============================================================================
EEG_CONFIG = {
    "sampling_rate": 256,  # Hz
    "n_channels": 19,  # Number of EEG channels
    "channel_names": [
        "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
        "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"
    ],
    "segment_duration": 5,  # seconds
    "segment_length": 256 * 5,  # samples (sampling_rate * duration)
    "preprocessing": {
        "apply_bandpass_filter": True,
        "lowcut": 0.5,  # Hz
        "highcut": 50,  # Hz
        "filter_order": 5,
        "apply_notch_filter": True,
        "notch_frequency": 50,  # Hz (or 60 for USA)
        "remove_artifacts": True,
        "artifact_threshold": 200,  # microvolts
    },
    "augmentation": {
        "enabled": True,
        "noise_std": 0.01,
        "time_shift": 0.1,
        "amplitude_scale": [0.95, 1.05],
    },
}

# ============================================================================
# MODEL HYPERPARAMETERS
# ============================================================================
MODEL_CONFIG = {
    "model_type": "transformer",  # Options: "cnn", "lstm", "transformer", "hybrid"
    "input_shape": (EEG_CONFIG["n_channels"], EEG_CONFIG["segment_length"]),
    "output_shape": EEG_CONFIG["segment_length"],  # Predict next segment
    
    # Transformer specific
    "transformer": {
        "num_layers": 4,
        "d_model": 128,
        "nhead": 8,
        "dim_feedforward": 512,
        "dropout": 0.1,
        "activation": "relu",
        "batch_first": True,
    },
    
    # CNN specific
    "cnn": {
        "n_conv_layers": 4,
        "filters": [32, 64, 128, 256],
        "kernel_sizes": [3, 3, 3, 3],
        "strides": [1, 1, 1, 1],
        "pool_sizes": [2, 2, 2, 2],
        "dropout": 0.2,
    },
    
    # LSTM specific
    "lstm": {
        "n_layers": 3,
        "hidden_size": 256,
        "dropout": 0.2,
        "bidirectional": True,
    },
    
    # General model settings
    "activation_function": "relu",
    "loss_function": "mse",  # Options: "mse", "mae", "huber"
    "use_batch_normalization": True,
    "use_layer_normalization": False,
}

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================
TRAINING_CONFIG = {
    "batch_size": 32,
    "num_epochs": 100,
    "learning_rate": 0.001,
    "optimizer": "adam",  # Options: "adam", "sgd", "rmsprop", "adagrad"
    "scheduler": "cosine",  # Options: "cosine", "step", "exponential", "linear"
    "scheduler_params": {
        "step_size": 10,
        "gamma": 0.9,
        "T_max": 100,  # For cosine annealing
    },
    "weight_decay": 1e-5,
    "gradient_clip": 1.0,
    "early_stopping": {
        "enabled": True,
        "patience": 15,
        "min_delta": 0.0001,
        "restore_best_weights": True,
    },
    "validation_interval": 1,  # Validate every n epochs
    "checkpoint": {
        "enabled": True,
        "save_interval": 5,
        "save_best_only": True,
        "monitor": "val_loss",
        "mode": "min",
    },
}

# ============================================================================
# METRICS CONFIGURATION
# ============================================================================
METRICS_CONFIG = {
    "regression": {
        "mse": {"enabled": True, "name": "Mean Squared Error"},
        "rmse": {"enabled": True, "name": "Root Mean Squared Error"},
        "mae": {"enabled": True, "name": "Mean Absolute Error"},
        "mape": {"enabled": True, "name": "Mean Absolute Percentage Error"},
        "r2": {"enabled": True, "name": "R-squared Score"},
        "pearson_correlation": {"enabled": True, "name": "Pearson Correlation"},
    },
    "prediction_quality": {
        "temporal_stability": {"enabled": True},
        "frequency_domain_correlation": {"enabled": True},
        "signal_to_noise_ratio": {"enabled": True},
    },
    "computation": {
        "inference_time": {"enabled": True},
        "memory_usage": {"enabled": True},
    },
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
        "detailed": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "INFO",
            "formatter": "standard",
            "stream": "ext://sys.stdout",
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "DEBUG",
            "formatter": "detailed",
            "filename": str(LOGS_DIR / f"project_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
            "maxBytes": 10485760,  # 10MB
            "backupCount": 5,
        },
        "error_file": {
            "class": "logging.FileHandler",
            "level": "ERROR",
            "formatter": "detailed",
            "filename": str(LOGS_DIR / f"errors_{datetime.now().strftime('%Y%m%d')}.log"),
        },
    },
    "loggers": {
        "": {  # Root logger
            "level": "DEBUG",
            "handlers": ["console", "file", "error_file"],
        },
        "data": {
            "level": "DEBUG",
            "handlers": ["console", "file"],
        },
        "model": {
            "level": "DEBUG",
            "handlers": ["console", "file"],
        },
        "training": {
            "level": "DEBUG",
            "handlers": ["console", "file"],
        },
    },
}

# ============================================================================
# INFERENCE CONFIGURATION
# ============================================================================
INFERENCE_CONFIG = {
    "batch_size": 64,
    "use_gpu": True,
    "precision": "float32",  # Options: "float32", "float64", "float16"
    "confidence_estimation": True,
    "ensemble": {
        "enabled": False,
        "n_models": 5,
        "aggregation": "mean",  # Options: "mean", "median", "weighted_mean"
    },
}

# ============================================================================
# DATA AUGMENTATION CONFIGURATION
# ============================================================================
AUGMENTATION_CONFIG = {
    "training": {
        "noise_addition": {"enabled": True, "std": 0.01},
        "time_shift": {"enabled": True, "max_shift": 0.1},
        "amplitude_scaling": {"enabled": True, "range": [0.95, 1.05]},
        "mixup": {"enabled": False, "alpha": 0.2},
        "cutmix": {"enabled": False, "alpha": 1.0},
    },
    "validation": {
        "noise_addition": {"enabled": False},
        "time_shift": {"enabled": False},
        "amplitude_scaling": {"enabled": False},
    },
}

# ============================================================================
# EXPERIMENT TRACKING
# ============================================================================
EXPERIMENT_CONFIG = {
    "tracking_enabled": True,
    "tracker_type": "tensorboard",  # Options: "tensorboard", "wandb", "mlflow"
    "project_name": "eeg-nonlinear-prediction",
    "experiment_name": f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    "save_hparams": True,
    "save_metrics": True,
    "save_predictions": True,
}

# ============================================================================
# DEVICE CONFIGURATION
# ============================================================================
DEVICE_CONFIG = {
    "device": "cuda",  # Options: "cuda", "cpu"
    "multi_gpu": False,
    "num_workers": 4,  # For data loading
    "pin_memory": True,
}

# ============================================================================
# INFERENCE MODES
# ============================================================================
INFERENCE_MODE = {
    "single_step": False,  # Predict only the next timestep
    "multi_step": True,  # Predict multiple timesteps ahead
    "recursive": False,  # Use previous predictions as input
    "n_steps_ahead": 1,  # Number of steps to predict ahead
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def get_config_summary():
    """Generate a summary of the current configuration."""
    summary = f"""
    ============================================================================
    PROJECT CONFIGURATION SUMMARY
    ============================================================================
    Project Root: {PROJECT_ROOT}
    Data Directory: {DATA_DIR}
    Models Directory: {MODELS_DIR}
    Results Directory: {RESULTS_DIR}
    Logs Directory: {LOGS_DIR}
    
    EEG Configuration:
    - Sampling Rate: {EEG_CONFIG['sampling_rate']} Hz
    - Number of Channels: {EEG_CONFIG['n_channels']}
    - Segment Duration: {EEG_CONFIG['segment_duration']} seconds
    
    Model Configuration:
    - Model Type: {MODEL_CONFIG['model_type']}
    - Input Shape: {MODEL_CONFIG['input_shape']}
    
    Training Configuration:
    - Batch Size: {TRAINING_CONFIG['batch_size']}
    - Number of Epochs: {TRAINING_CONFIG['num_epochs']}
    - Learning Rate: {TRAINING_CONFIG['learning_rate']}
    - Optimizer: {TRAINING_CONFIG['optimizer']}
    ============================================================================
    """
    return summary


if __name__ == "__main__":
    print(get_config_summary())
