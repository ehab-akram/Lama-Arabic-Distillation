import evaluate

# Load metric objects once (Hugging Face `evaluate` library)
_bleu = evaluate.load("bleu")
_rouge = evaluate.load("rouge")
_bertscore = evaluate.load("bertscore")

def compute_bleu(predictions, references):
    """
    Compute BLEU score.
    predictions: list of strings (model outputs)
    references: list of strings (gold outputs)
    """
    results = _bleu.compute(predictions=predictions, references=[[ref] for ref in references])
    return results["bleu"]

def compute_rouge(predictions, references):
    """
    Compute ROUGE-L and other ROUGE variants.
    """
    results = _rouge.compute(predictions=predictions, references=references)
    return {
        "rouge1": results["rouge1"],
        "rouge2": results["rouge2"],
        "rougeL": results["rougeL"]
    }

def compute_bertscore(predictions, references, lang="ar"):
    """
    Compute BERTScore.
    lang: language code for BERTScore model (Arabic = 'ar')
    """
    results = _bertscore.compute(predictions=predictions, references=references, lang=lang)
    return {
        "precision": sum(results["precision"]) / len(results["precision"]),
        "recall": sum(results["recall"]) / len(results["recall"]),
        "f1": sum(results["f1"]) / len(results["f1"])
    }
