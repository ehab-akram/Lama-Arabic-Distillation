import torch
from transformers import AutoModelForCausalLM
from logger.logger import get_logger
from transformers.utils import logging as tf_logging
tf_logging.set_verbosity_info()

logger = get_logger("Student Model")

def load_student(ModelConfig):
    """
    Loads student model for training.
    """
    try:

        logger.info("Loading Student model ...")
        device = ModelConfig["DEVICE"]
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device used : {device}")
        model = AutoModelForCausalLM.from_pretrained(
            ModelConfig["STUDENT_MODEL_NAME"],
            torch_dtype=ModelConfig["TORCH_DTYPE"],
            device_map=ModelConfig["DEVICE_MAP"],
            force_download=True,  # Force re-download
            resume_download=True,  # Resume if partially downloaded
        )
        # Initialize model weights properly to prevent NaN
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
        model.to(device)
        model.train()  # Student will be trained
        # Verify model is working properly
        with torch.no_grad():
            test_input = torch.randint(0, 1000, (1, 10)).to(device)
            test_output = model(test_input)
            if torch.isnan(test_output.logits).any():
                logger.warning("Student model produces NaN outputs during initialization!")
            else:
                logger.info("Student model initialization verified successfully")

        logger.info("Successfully Student model loaded")

    except Exception as e:
        logger.error("Failed to load student model ...")
        logger.error(f"student model failed: {e}")
        raise

    return model
