from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from typing import Dict, List

def calculate_f1(generated: Dict[str, List[str]], golden: Dict[str, List[str]]) -> Dict[str, Dict[str, float]]:
    """
    Calculates F1, precision, recall, and accuracy scores for the 'dreaddit' dataset.

    This function assumes that the labels are strings that can be directly compared.
    It uses scikit-learn for robust metric calculation.

    Args:
        generated: A dictionary where keys are dataset names (e.g., 'dreaddit')
                   and values are lists of predicted labels.
        golden: A dictionary structured like 'generated' but with the true labels.

    Returns:
        A nested dictionary containing the scores for each dataset.
        Example: {'dreaddit': {'f1_macro': 0.85, 'precision_macro': 0.86, ...}}
    """
    scores = {}
    for dataset, preds in generated.items():
        if dataset not in golden:
            continue

        labels = golden[dataset]
        if not labels or not preds or len(labels) != len(preds):
            print(f"Warning: Mismatch in length or empty labels/predictions for dataset '{dataset}'. Skipping.")
            continue
            
        # Get the unique labels to handle multi-class scenarios correctly
        unique_labels = sorted(list(set(labels)))

        # Using 'macro' average calculates metrics for each label and finds their unweighted mean.
        # This is generally a good approach for classification tasks.
        scores[dataset] = {
            'f1_macro': f1_score(labels, preds, average='macro', labels=unique_labels, zero_division=0),
            'precision_macro': precision_score(labels, preds, average='macro', labels=unique_labels, zero_division=0),
            'recall_macro': recall_score(labels, preds, average='macro', labels=unique_labels, zero_division=0),
            'accuracy': accuracy_score(labels, preds)
        }
    return scores
