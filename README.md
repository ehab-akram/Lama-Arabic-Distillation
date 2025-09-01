# LLM Distillation Pipeline

A comprehensive pipeline for knowledge distillation from large language models (LLMs) to smaller, more efficient models, specifically designed for Arabic instruction-following tasks.

## 🎯 Project Overview

This project implements a knowledge distillation pipeline that transfers knowledge from a large teacher model (Llama-3.2-3B-Instruct) to a smaller student model (Llama-3.2-1B) using Arabic instruction-following datasets. The pipeline includes data preprocessing, model training, and evaluation components.

## 🏗️ Architecture

The project follows a modular architecture with clear separation of concerns:

```
LLM_distillation/
├── Config/                 # Configuration files
├── data/                   # Data processing and storage
├── logger/                 # Logging system
├── models/                 # Model storage (checkpoints)
├── src/                    # Source code
│   ├── distillation_pipeline/  # Main distillation pipeline
│   └── infrance_pipeline/      # Inference pipeline
└── requirements.txt        # Dependencies
```

## 🔧 Key Components

### 1. Configuration (`Config/config.py`)
- **Model Configuration**: Teacher/student model names, device settings, training parameters
- **Dataset Configuration**: Data preprocessing settings, split ratios
- **Training Configuration**: Learning rates, batch sizes, epochs, optimization settings
- **Logging Configuration**: Log retention, formatting, directory structure

### 2. Data Pipeline (`data/`)
- **Raw Data**: Arabic instruction dataset from Hugging Face (`arbml/alpaca_arabic`)
- **Preprocessing**: Data cleaning, validation, train/validation/test splitting
- **Processed Data**: Tokenized and formatted datasets ready for training

### 3. Model Management (`src/distillation_pipeline/models/`)
- **Teacher Model**: Large model (Llama-3.2-3B-Instruct) used for knowledge transfer
- **Student Model**: Smaller model (Llama-3.2-1B) that learns from the teacher
- **Tokenizer**: Shared tokenizer for consistent text processing

### 4. Training Pipeline (`src/distillation_pipeline/training/`)
- **Custom Dataset**: `ArabicInstructionDataset` for instruction-following tasks
- **Distillation Loss**: Combined KL divergence and cross-entropy loss
- **Custom Trainer**: `DistillationTrainer` extending Hugging Face's Trainer
- **Training Arguments**: Optimized hyperparameters for stable training

### 5. Evaluation Pipeline (`src/distillation_pipeline/evaluation/`)
- **Comprehensive Metrics**: BLEU, ROUGE, and BERTScore evaluation
- **Model Comparison**: Evaluate teacher, student before/after distillation
- **Results Storage**: CSV-based results tracking and comparison
- **Arabic Language Support**: Specialized BERTScore for Arabic text

### 6. Logging System (`logger/`)
- **Component-specific Logs**: Separate log files for each pipeline component
- **Date-based Rotation**: Automatic log file rotation and cleanup
- **Master Logs**: Centralized logging for monitoring and debugging

## 🚀 Features

- **Knowledge Distillation**: Transfer knowledge from large to small models
- **Arabic Language Support**: Specialized for Arabic instruction-following tasks
- **Robust Training**: NaN handling, gradient clipping, warmup steps
- **Comprehensive Logging**: Detailed logging for debugging and monitoring
- **Modular Design**: Easy to extend and modify components
- **GPU Optimization**: CUDA support with automatic device mapping

## 📊 Dataset

The pipeline uses the `arbml/alpaca_arabic` dataset, which contains:
- **Instruction**: Task description in Arabic
- **Input**: Context or additional information (optional)
- **Output**: Expected response or completion

The dataset is automatically:
1. Downloaded from Hugging Face
2. Preprocessed and cleaned
3. Split into training (80%), validation (10%), and testing (10%) sets
4. Tokenized and formatted for training

## 🎓 Training Process

### Knowledge Distillation
The training uses a combined loss function:
- **KL Divergence Loss**: Measures the difference between teacher and student output distributions
- **Cross-Entropy Loss**: Ensures the student learns from ground truth labels
- **Temperature Scaling**: Softens probability distributions for better knowledge transfer

### Training Configuration
- **Learning Rate**: 5e-6 (reduced for stability)
- **Batch Size**: 2 per device
- **Epochs**: 3
- **Gradient Clipping**: Max norm of 1.0
- **Warmup Steps**: 100
- **Mixed Precision**: FP16 when available

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd LLM_distillation
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify CUDA installation** (for GPU training):
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 🚀 Usage

### 1. Run the Complete Pipeline
```bash
python src/distillation_pipeline/controller.py
```

This will:
- Download and preprocess the Arabic dataset
- Load teacher and student models
- Train the student model using knowledge distillation
- Save the final distilled model

### 2. Custom Training
```python
from src.distillation_pipeline.controller import distillationController

controller = distillationController()
tokenizer, teacher, student, args, loss_fn = controller.load_component()
train_dataset, val_dataset = controller.data_processing(tokenizer)

# Custom training loop or use the built-in trainer
```

### 3. Data Preprocessing Only
```python
from data.preprocessing import dataset_pipeline
from Config.config import preprocessingConfig

dataset_pipeline(preprocessingConfig)
```

### 4. Model Evaluation
```python
from src.distillation_pipeline.evaluation.evaluate import evaluate_model

# Evaluate teacher model
teacher_results = evaluate_model("teacher")

# Evaluate student before distillation
student_before = evaluate_model("student_before")

# Evaluate student after distillation
student_after = evaluate_model("student_after", after_distillation_path="path/to/checkpoint")
```

## 📁 Output Structure

After training, the pipeline generates:
- **Checkpoints**: Model checkpoints in `checkpoints/` directory
- **Final Model**: Distilled student model in the configured save path
- **Logs**: Comprehensive training logs in `logger/logs/`
- **Processed Data**: Tokenized datasets in `data/processed/`

## 🔍 Monitoring and Debugging

### Log Files
- **Component Logs**: `logger/logs/[Component]/[Component]_YYYY-MM-DD.log`
- **Master Logs**: `logger/logs/all/all_YYYY-MM-DD.log`
- **Console Output**: Real-time training progress

### Key Metrics
- Loss values (CE, KL, Total)
- Batch shapes and valid label counts
- Model parameter counts
- Training progress and checkpoints

## ⚙️ Configuration

### Model Configuration
```python
ModelConfig = {
    "TEACHER_MODEL_NAME": "meta-llama/Llama-3.2-3B-Instruct",
    "STUDENT_MODEL_NAME": "meta-llama/Llama-3.2-1B",
    "DEVICE": "cuda",
    "TEMPERATURE": 1.0,
    "ALPHA": 0.5,  # Weight for KL loss
}
```

### Training Configuration
```python
TrainingArgumentsConfig = {
    "LEARNING_RATE": 5e-6,
    "PER_DEVICE_TRAIN_BATCH_SIZE": 2,
    "NUM_TRAIN_EPOCHS": 3,
    "MAX_GRAD_NORM": 1.0,
    "WARMUP_STEPS": 100,
}
```

## 🐛 Troubleshooting

### Common Issues
1. **CUDA Out of Memory**: Reduce batch size or use gradient accumulation
2. **NaN Losses**: Check input data quality and model initialization
3. **Slow Training**: Verify GPU usage and mixed precision settings

### Debug Features
- Extensive logging at DEBUG level
- NaN/inf value detection and handling
- Input validation and shape checking
- Loss component monitoring

## 🔮 Future Enhancements

- **Multi-language Support**: Extend beyond Arabic
- **Advanced Distillation**: Techniques like attention transfer
- **Model Compression**: Additional compression methods
- **Evaluation Metrics**: Comprehensive model evaluation
- **Web Interface**: Training monitoring dashboard

## 📚 Dependencies

- **PyTorch**: Deep learning framework with CUDA support
- **Transformers**: Hugging Face model library
- **Datasets**: Data loading and processing
- **Pandas**: Data manipulation
- **Scikit-learn**: Data splitting and preprocessing
- **Accelerate**: Distributed training support
- **Evaluate**: Hugging Face evaluation metrics (BLEU, ROUGE, BERTScore)
- **TQDM**: Progress bars for evaluation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

[Add your license information here]

## 🙏 Acknowledgments

- Hugging Face for the transformers library
- Meta for the Llama models
- The Arabic NLP community for datasets and resources

---

**Note**: This project requires significant computational resources, especially for the teacher model. Ensure you have adequate GPU memory and consider using smaller models for development and testing.
