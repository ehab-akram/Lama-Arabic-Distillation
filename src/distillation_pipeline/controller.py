import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # .../occasion_tuning
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import dataset_pipeline
from logger.logger import get_logger
from Config.config import preprocessingConfig,ModelConfig,DatasetConfig,TrainingArgumentsConfig
from src.distillation_pipeline.models.student_model import load_student
from src.distillation_pipeline.models.teacher_model import load_teacher
from src.distillation_pipeline.models.tokenizer import load_tokenizer
from src.distillation_pipeline.training.dataset import ArabicInstructionDataset
from src.distillation_pipeline.training.losses import DistillationLoss
from src.distillation_pipeline.training.train import training_argument, DistillationTrainer
from huggingface_hub.utils import logging as hub_logging
from transformers.utils import logging as tf_logging
hub_logging.set_verbosity_info()
tf_logging.set_verbosity_info()


class distillationController:
    """Main controller for the fine-tuning process"""

    def __init__(self):
        # Initialize logger
        self.logger = get_logger("Controller")

        self.logger.info("setup configration ...")
        # config passing to the function
        self.preprocessingConfig = preprocessingConfig.copy()
        self.ModelConfig = ModelConfig.copy()
        self.DatasetConfig = DatasetConfig.copy()
        self.TrainingArgumentsConfig = TrainingArgumentsConfig.copy()
        self.logger.info("configration setup successfully")



    def load_component(self):

        # Load tokenizer, teacher & student models
        tokenizer = load_tokenizer(self.ModelConfig)
        teacher_model = load_teacher(self.ModelConfig)
        student_model = load_student(self.ModelConfig)

        training_args = training_argument(self.TrainingArgumentsConfig)

        distill_loss = DistillationLoss(self.ModelConfig)




        return tokenizer,teacher_model,student_model, training_args,distill_loss


    def data_processing(self,tokenizer):

        # load and preprocess the dataset
        dataset_pipeline(self.preprocessingConfig)

        # tokenize train,val dataset
        train_dataset = ArabicInstructionDataset(self.DatasetConfig,self.preprocessingConfig["TRAIN_FILE"], tokenizer)
        val_dataset = ArabicInstructionDataset(self.DatasetConfig,self.preprocessingConfig["VAL_FILE"], tokenizer)


        return train_dataset,val_dataset





def main():
    controller = distillationController()
    tokenizer, teacher_model, student_model , training_args,distill_loss = controller.load_component()
    train_dataset,val_dataset = controller.data_processing(tokenizer)


    trainer = DistillationTrainer(
        model=student_model,
        teacher_model=teacher_model,
        distill_loss_fn=distill_loss,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer
    )

    trainer.train()

    # Save final student model
    trainer.save_model(ModelConfig["SAVED_MODEL_PATH"])
    tokenizer.save_pretrained(ModelConfig["SAVED_MODEL_PATH"])






if __name__ == "__main__":
    main()
