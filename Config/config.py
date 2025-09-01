import logging
import os
import torch
from pathlib import Path

RAW_DIR = "../data/raw"
PROCESSED_DIR = "../data/processed"
BASE_DIR = Path(__file__).resolve().parent.parent
preprocessingConfig = {
    "DATASET":"arbml/alpaca_arabic",
    "SHEET_NAME":"train",
    "ENCODING":"utf-8",
    "RAW_DIR" : "../data/raw",
    "PROCESSED_DIR" : "../data/processed",
    "RAW_FILE" : os.path.join(RAW_DIR, "alpaca_arabic.csv"),
    "TRAIN_FILE" : os.path.join(PROCESSED_DIR, "training.csv"),
    "VAL_FILE" : os.path.join(PROCESSED_DIR, "validation.csv"),
    "TEST_FILE" : os.path.join(PROCESSED_DIR, "testing.csv"),
    "REQUIRED_COLUMNS": ["instruction", "input", "output"],
    "RANDOM_STATE":42,
    "TEST_SIZE":0.2,
    "VALIDATION_SIZE":0.5,
    "INDEX"  : False



}

LoggerConfig = {
    # Log directory settings
    "LOG_DIR": "../../logger/logs",
    "LOG_RETENTION_DAYS": 6,

    # Logging levels
    "DEFAULT_LOG_LEVEL": logging.DEBUG,
    "CONSOLE_LOG_LEVEL": logging.INFO,

    # Log format
    "LOG_FORMAT": '%(asctime)s - %(name)s - %(levelname)s - %(message)s',

    # File handling
    "LOG_FILE_MODE": 'a',
    "LOG_FILE_ENCODING": 'utf-8',

    # Date format for log files
    "DATE_FORMAT": "%Y-%m-%d",
    "LOG_FILE_EXTENSION": ".log"
}


ModelConfig = {
    "DEVICE":"cuda",
    "TEACHER_MODEL_NAME":"meta-llama/Llama-3.2-3B-Instruct",
    "STUDENT_MODEL_NAME": "meta-llama/Llama-3.2-1B",
    "TORCH_DTYPE":torch.float16 if torch.cuda.is_available() else torch.float32,
    "DEVICE_MAP":"auto",
    "USE_FAST":True,
    "TEMPERATURE":1.0,  # Reduced from 2.0 for more stable training
    "ALPHA":0.5,
    "REDUCTION":"batchmean",
    "IGNORE_INDEX":-100,

    "SAVED_MODEL_PATH": BASE_DIR / "src" / "src/distillation_pipeline" /"src" /"checkpoints"/"final_student",

}

DatasetConfig={
    "MAX_LENGTH":1024,
    "PADDING":"max_length",
    "TRUNCATION":True,
    "RETURN_TENSORS":"pt",
    "PAD_TOKEN_ID":-100

}

TrainingArgumentsConfig={
    "OUTPUT_DIR":"checkpoints",
    "OVERWRITE_OUTPUT_DIR":True,
    "SAVE_STRATEGY":"epoch",
    "LEARNING_RATE": 5e-6,  # Reduced from 2e-5 to prevent gradient explosion
    "PER_DEVICE_TRAIN_BATCH_SIZE":2,
    "PER_DEVICE_EVAL_BATCH_SIZE":2,
    "NUM_TRAIN_EPOCHS":3,
    "WEIGHT_DECAY":0.01,
    "LOGGING_DIR":"./logs",
    "LOGGING_STRATEGY":"steps",
    "LOGGING_STEP":50,
    "FP16":torch.cuda.is_available(),
    "SAVE_TOTAL_LIMIT":2,
    "GRADIENT_ACCUMULATION_STEPS":1,
    "REPORT_TO":"none",
    "MAX_GRAD_NORM": 1.0,  # Add gradient clipping
    "WARMUP_STEPS": 100,   # Add warmup to stabilize training
}


