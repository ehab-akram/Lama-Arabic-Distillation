import os
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

from Config.config import ModelConfig, preprocessingConfig
from src.distillation_pipeline.evaluation.metrics import compute_bleu, compute_rouge, compute_bertscore

RESULTS_CSV = os.path.join("src", "distillation_pipeline", "evaluation", "evaluation_results.csv")


def generate_responses(model, tokenizer, inputs, max_length=128, device="cuda"):
    predictions = []
    for prompt in tqdm(inputs, desc="Generating"):
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        output_ids = model.generate(
            input_ids=input_ids,
            max_length=max_length,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
        output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        predictions.append(output_text)
    return predictions


def evaluate_model(model_type="teacher", after_distillation_path=None):
    """
    model_type: "teacher", "student_before", "student_after"
    after_distillation_path: path to the saved student checkpoint (for model_type="student_after")
    """
    if model_type == "teacher":
        model_name = ModelConfig["TEACHER_MODEL_NAME"]
    elif model_type == "student_before":
        model_name = ModelConfig["STUDENT_MODEL_NAME"]
    elif model_type == "student_after":
        if not after_distillation_path:
            raise ValueError("Please provide after_distillation_path for student_after evaluation")
        model_name = after_distillation_path
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    print(f"\n=== Evaluating: {model_type.upper()} ===")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(ModelConfig["DEVICE"])
    model.eval()

    # Load test dataset
    test_df = pd.read_csv(preprocessingConfig["TEST_FILE"])
    prompts = []
    for _, row in test_df.iterrows():
        if pd.notna(row["input"]) and row["input"].strip():
            prompts.append(row["instruction"] + "\n" + row["input"])
        else:
            prompts.append(row["instruction"])
    references = list(test_df["output"])

    # Generate predictions
    predictions = generate_responses(model, tokenizer, prompts)

    # Compute metrics
    bleu = compute_bleu(predictions, references)
    rouge = compute_rouge(predictions, references)
    bertscore = compute_bertscore(predictions, references, lang="ar")

    results = {
        "model_type": model_type,
        "BLEU": bleu,
        "ROUGE-1": rouge["rouge1"],
        "ROUGE-2": rouge["rouge2"],
        "ROUGE-L": rouge["rougeL"],
        "BERTScore_Precision": bertscore["precision"],
        "BERTScore_Recall": bertscore["recall"],
        "BERTScore_F1": bertscore["f1"]
    }

    # Save results to CSV (append mode)
    if os.path.exists(RESULTS_CSV):
        df_existing = pd.read_csv(RESULTS_CSV)
        df_existing = df_existing[df_existing["model_type"] != model_type]  # remove old row for this model_type
        df_existing = pd.concat([df_existing, pd.DataFrame([results])], ignore_index=True)
        df_existing.to_csv(RESULTS_CSV, index=False)
    else:
        pd.DataFrame([results]).to_csv(RESULTS_CSV, index=False)

    print("\n=== Evaluation Results ===")
    for k, v in results.items():
        if k != "model_type":
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

    return results


if __name__ == "__main__":
    results_all = []

    # 1) Teacher
    results_all.append(evaluate_model("teacher"))

    # 2) Student before distillation
    results_all.append(evaluate_model("student_before"))

    # 3) Student after distillation
    results_all.append(evaluate_model("student_after", after_distillation_path=ModelConfig["SAVED_MODEL_PATH"]))

    print(f"\nAll results saved to: {RESULTS_CSV}")
    print(pd.read_csv(RESULTS_CSV))
