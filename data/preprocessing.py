import os

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from logger.logger import get_logger
from Config.config import preprocessingConfig


logger = get_logger("preprocessing")



def download_dataset():
    """Download arbml/alpaca_arabic from Hugging Face and save raw CSV."""
    try:
        logger.info("Downloading dataset from Hugging Face...")
        dataset = load_dataset(preprocessingConfig["DATASET"])
        logger.info("The data Downloaded successfully...")
    except Exception as e:
        logger.error("Failed to Download dataset from Hugging Face...")
        logger.error(f"preprocessing failed: {e}")
        raise

    try :
        # Convert to Pandas DataFrame (train split only — dataset has no test/val by default)
        logger.info(f"save the dataset as csv file...")
        df = pd.DataFrame(dataset[preprocessingConfig["SHEET_NAME"]])
        os.makedirs(preprocessingConfig["RAW_DIR"], exist_ok=True)
        df.to_csv(preprocessingConfig["RAW_FILE"], index=preprocessingConfig["INDEX"], encoding=preprocessingConfig["ENCODING"])
        file_name = preprocessingConfig["RAW_FILE"]
        logger.info(f"Raw dataset saved to {file_name}")
    except Exception as e:
        logger.error("Failed to save dataset ...")
        logger.error(f"preprocessing failed: {e}")
        raise

    return df

def preprocess_and_split_dataset(df: pd.DataFrame):
    try:
        logger.info("Starting dataset preprocessing...")

        # Keep only the required columns
        required_cols = preprocessingConfig["REQUIRED_COLUMNS"]
        df = df[required_cols]

        # Generate and log enhanced dataset report
        num_rows, num_cols = df.shape
        col_names = list(df.columns)
        null_counts = df.isnull().sum()

        logger.info("===== Dataset Report =====")
        logger.info(f"Number of rows: {num_rows}")
        logger.info(f"Number of columns: {num_cols}")
        logger.info(f"Column names: {col_names}")
        logger.info("Null values per column:")
        for col, count in null_counts.items():
            logger.info(f"  {col}: {count}")
        logger.info("#####################")


        logger.info(f"Splitting dataset...")
        train_df, temp_df = train_test_split(df, test_size=preprocessingConfig["TEST_SIZE"], random_state=preprocessingConfig["RANDOM_STATE"])
        val_df, test_df = train_test_split(temp_df, test_size=preprocessingConfig["VALIDATION_SIZE"], random_state=preprocessingConfig["RANDOM_STATE"])

    except Exception as e:
        logger.error("Failed to preprocessing dataset ...")
        logger.error(f"preprocessing failed: {e}")
        raise
    try:
        logger.info("Save the  preprocessing dataset ...")

        os.makedirs(preprocessingConfig["PROCESSED_DIR"], exist_ok=True)
        train_df.to_csv(preprocessingConfig["TRAIN_FILE"], index=preprocessingConfig["INDEX"], encoding=preprocessingConfig["ENCODING"])
        val_df.to_csv(preprocessingConfig["VAL_FILE"], index=preprocessingConfig["INDEX"], encoding=preprocessingConfig["ENCODING"])
        test_df.to_csv(preprocessingConfig["TEST_FILE"], index=preprocessingConfig["INDEX"], encoding=preprocessingConfig["ENCODING"])

        logger.info(f" Training set: {len(train_df)} samples")
        logger.info(f" Validation set: {len(val_df)} samples")
        logger.info(f" Testing set: {len(test_df)} samples")

    except Exception as e:
        logger.error("Failed to Save the preprocessing dataset ...")
        logger.error(f"preprocessing failed: {e}")
        raise






    return df



def dataset_pipeline(preprocessingConfig):
    
    try:
        logger.info("Start dataset pipeline...")
        df = download_dataset()  # load and download Hugging face dataset
        preprocess_and_split_dataset(df)
        logger.info("Dataset pipeline work successfully ...")
    except Exception as e:
        logger.error(f"preprocessing failed: {e}")
        raise
    


