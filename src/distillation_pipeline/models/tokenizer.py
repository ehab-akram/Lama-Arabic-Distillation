from transformers import AutoTokenizer
from logger.logger import get_logger

logger = get_logger("Tokenizer Model")

def load_tokenizer(ModelConfig):
    """
    Loads and returns a tokenizer for the given model name.
    """
    try:
        logger.info("Loading model tokenizer ...")
        tokenizer = AutoTokenizer.from_pretrained(ModelConfig["TEACHER_MODEL_NAME"], use_fast=ModelConfig["USE_FAST"])

        # Ensure tokenizer has padding & EOS token
        if tokenizer.pad_token is None:
            logger.warning("model does not have padding & EOS token")
            tokenizer.pad_token = tokenizer.eos_token

        logger.info("model tokenizer loaded successfully ...")

    except Exception as e:
        logger.error("Failed to load  model tokenizer...")
        logger.error(f"model tokenizer failed: {e}")
        raise

    return tokenizer
