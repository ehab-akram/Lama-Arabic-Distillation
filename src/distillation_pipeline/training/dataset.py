from torch.utils.data import Dataset
import pandas as pd
from logger.logger import get_logger

logger = get_logger("dataset preparation")

class ArabicInstructionDataset(Dataset):
    def __init__(self, DatasetConfig, csv_path, tokenizer):
        self.data = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = DatasetConfig["MAX_LENGTH"]
        self.padding = DatasetConfig["PADDING"]
        self.truncation = DatasetConfig["TRUNCATION"]
        self.return_tensors = DatasetConfig["RETURN_TENSORS"]
        self.pad_token_id = DatasetConfig["PAD_TOKEN_ID"]

        # Debug the first few samples
        logger.info(f"Dataset initialized with {len(self.data)} samples")
        logger.info(f"Config - MAX_LENGTH: {self.max_length}, PADDING: {self.padding}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        instruction = str(row["instruction"])
        input_text = str(row["input"]) if pd.notna(row["input"]) else ""
        output_text = str(row["output"])

        # Combine instruction and input if input exists
        if input_text.strip():
            prompt = instruction + "\n" + input_text
        else:
            prompt = instruction

        # Create the full sequence: prompt + output
        full_sequence = prompt + "\n" + output_text

        # Tokenize the full sequence
        encodings = self.tokenizer(
            full_sequence,
            max_length=self.max_length,
            padding=self.padding,
            truncation=self.truncation,
            return_tensors=self.return_tensors
        )

        input_ids = encodings.input_ids.squeeze()
        attention_mask = encodings.attention_mask.squeeze()

        # Handle single token case properly
        if input_ids.dim() == 0:
            input_ids = input_ids.unsqueeze(0)
            attention_mask = attention_mask.unsqueeze(0)

        # For causal LM, labels are the same as input_ids
        labels = input_ids.clone()

        # Calculate prompt length to mask it in labels
        prompt_encodings = self.tokenizer(
            prompt + "\n",  # Include the newline separator
            padding=False,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False
        )
        
        prompt_tokens = prompt_encodings.input_ids.squeeze()
        if prompt_tokens.dim() == 0:  # Single token
            prompt_length = 1
        else:
            prompt_length = prompt_tokens.size(0)
        
        # SAFETY CHECK: Ensure prompt_length is reasonable
        total_length = input_ids.size(0)
        if prompt_length >= total_length:
            # If prompt is too long, only mask half the sequence
            prompt_length = total_length // 2
            logger.warning(f"Sample {idx}: Prompt too long ({prompt_length}), using half length")
        
        # Mask prompt tokens in labels (model only learns from output)
        if 0 < prompt_length < total_length:
            labels[:prompt_length] = self.pad_token_id

        # Mask padding tokens in labels
        if hasattr(self.tokenizer, 'pad_token_id') and self.tokenizer.pad_token_id is not None:
            padding_mask = (input_ids == self.tokenizer.pad_token_id)
            labels[padding_mask] = self.pad_token_id

        # DEBUG: Log first few samples
        if idx < 5:
            non_masked_labels = (labels != self.pad_token_id).sum().item()
            logger.info(f"Sample {idx}: prompt_len={prompt_length}, total_len={total_length}, learning_tokens={non_masked_labels}")
            if non_masked_labels == 0:
                logger.error(f"Sample {idx}: ALL LABELS MASKED! This will cause loss=0")

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }




