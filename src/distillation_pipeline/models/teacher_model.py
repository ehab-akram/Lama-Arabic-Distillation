import torch
from transformers import AutoModelForCausalLM
from logger.logger import get_logger
from transformers.utils import logging as tf_logging
tf_logging.set_verbosity_info()

logger = get_logger("Teacher Model")

def load_teacher(ModelConfig):
    """
    Loads a teacher model in evaluation mode (no gradient updates).
    """
    try:

        logger.info("Loading Teacher model ...")
        device = ModelConfig["DEVICE"]
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device used : {device}")

        model = AutoModelForCausalLM.from_pretrained(
            ModelConfig["TEACHER_MODEL_NAME"],
            torch_dtype=ModelConfig["TORCH_DTYPE"],
            device_map=ModelConfig["DEVICE_MAP"] , # Automatically places model on available devices
            force_download=True,  # Force re-download
            resume_download=True,  # Resume if partially downloaded
        )

        model.eval()  # Teacher is inference-only during distillation

        logger.info("Successfully Teacher model loaded")

    except Exception as e:
        logger.error("Failed to load teacher model ...")
        logger.error(f"teacher model failed: {e}")
        raise

    return model
