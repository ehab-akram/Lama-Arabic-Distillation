import torch
from transformers import TrainingArguments, Trainer
from logger.logger import get_logger


logger = get_logger("Trainer-Distillation")

class DistillationTrainer(Trainer):
    def __init__(self, teacher_model, distill_loss_fn, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.distill_loss_fn = distill_loss_fn
        self.teacher_model.eval()  # Freeze teacher
        
        # DEBUG: Log model info
        logger.info(f"Teacher model parameters: {sum(p.numel() for p in self.teacher_model.parameters()):,}")
        logger.info(f"Student model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        
        # DEBUG: Check input shapes
        batch_size, seq_len = inputs["input_ids"].shape
        logger.info(f"Batch shape: {batch_size}x{seq_len}")
        
        # DEBUG: Check if labels have valid tokens
        valid_labels = (labels != -100).sum().item()
        logger.info(f"Valid labels in batch: {valid_labels}/{batch_size * seq_len}")

        with torch.no_grad():
            teacher_outputs = self.teacher_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )

        student_outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        loss = self.distill_loss_fn(
            student_outputs.logits,
            teacher_outputs.logits,
            labels
        )
        
        # DEBUG: Log loss value
        logger.info(f"Computed loss: {loss.item():.4f}")

        if return_outputs:
            return loss, student_outputs
        return loss


def training_argument(TrainingArgumentsConfig):

    training_args = TrainingArguments(
        output_dir=TrainingArgumentsConfig["OUTPUT_DIR"],
        overwrite_output_dir=TrainingArgumentsConfig["OVERWRITE_OUTPUT_DIR"],
        save_strategy=TrainingArgumentsConfig["SAVE_STRATEGY"],
        learning_rate=TrainingArgumentsConfig["LEARNING_RATE"],
        per_device_train_batch_size=TrainingArgumentsConfig["PER_DEVICE_TRAIN_BATCH_SIZE"],
        per_device_eval_batch_size=TrainingArgumentsConfig["PER_DEVICE_EVAL_BATCH_SIZE"],
        num_train_epochs=TrainingArgumentsConfig["NUM_TRAIN_EPOCHS"],
        weight_decay=TrainingArgumentsConfig["WEIGHT_DECAY"],
        logging_dir=TrainingArgumentsConfig["LOGGING_DIR"],
        logging_strategy=TrainingArgumentsConfig["LOGGING_STRATEGY"],
        logging_steps=TrainingArgumentsConfig["LOGGING_STEP"],
        fp16=TrainingArgumentsConfig["FP16"],
        save_total_limit=TrainingArgumentsConfig["SAVE_TOTAL_LIMIT"],
        gradient_accumulation_steps=TrainingArgumentsConfig["GRADIENT_ACCUMULATION_STEPS"],
        report_to=TrainingArgumentsConfig["REPORT_TO"],
        disable_tqdm=False,
        # Add these for better debugging
        dataloader_pin_memory=False,  # Can help with memory issues
        remove_unused_columns=False,  # Keep all columns for debugging
        # Add gradient clipping and warmup
        max_grad_norm=TrainingArgumentsConfig.get("MAX_GRAD_NORM", 1.0),
        warmup_steps=TrainingArgumentsConfig.get("WARMUP_STEPS", 100),
    )

    return training_args