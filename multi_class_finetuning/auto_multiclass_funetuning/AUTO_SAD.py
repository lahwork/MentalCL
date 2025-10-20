import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
import os
import torch
import wandb
import math
import sys
import datetime
import json
import matplotlib.pyplot as plt
import seaborn as sns

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from functions import build_dataloader, train_val_epoch, get_dataset


# --- Configuration ---
BASE_MODEL_PATH = "Qwen/Qwen1.5-0.5B-Chat"

MODELS_TO_TEST = {
    "base_model_only": None,
    "baseline": "/workspace/MentalCL/LLaMA-Factory/curriculum_models/251012_0911/baseline/final_model",
    "linear": "/workspace/MentalCL/LLaMA-Factory/curriculum_models/251012_0911/curriculum_linear/final_model",
    "root": "/workspace/MentalCL/LLaMA-Factory/curriculum_models/251012_0911/curriculum_root/final_model"
}

print("Will test the following 4 model configurations for the SAD dataset:")
for name in MODELS_TO_TEST.keys():
    print(f"- {name}")

# --- Create Timestamped Output Directory ---
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join("sad_multiclass_finetuning_outputs", TIMESTAMP)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Outputs will be saved to: {OUTPUT_DIR}")

# --- Hyperparameters ---
MAX_LEN = 32
TRAIN_BATCH_SIZE = 32
TEST_BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 2e-5
MANUAL_SEED = 0

# --- Seed for reproducibility ---
torch.manual_seed(MANUAL_SEED)
torch.cuda.manual_seed_all(MANUAL_SEED)
np.random.seed(MANUAL_SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
loss_fn = nn.CrossEntropyLoss()


class MergedModelForClassification(nn.Module):
    def __init__(self, model):
        super(MergedModelForClassification, self).__init__()
        self.model = model
        hidden_size = self.model.config.hidden_size
        num_labels = 9
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids):
        outputs = self.model(
            input_ids=input_ids,
            output_hidden_states=True
        )
        hidden_states = outputs.hidden_states[-1]
        pooled_output = hidden_states.mean(dim=1)
        logits = self.classifier(pooled_output.to(self.classifier.weight.dtype))
        return logits


def save_plots(history, model_name, output_dir):
    df = pd.DataFrame(history)
    plt.style.use('ggplot')
    
    # Plot Loss
    plt.figure(figsize=(12, 8))
    plt.plot(df.index, df['train/Train_Loss'], label='Train Loss', marker='o', linestyle='--')
    plt.plot(df.index, df['val/Val_Loss'], label='Validation Loss', marker='o', linestyle='-')
    plt.plot(df.index, df['test/test_Loss'], label='Test Loss', marker='o', linestyle='-')
    plt.title(f'Loss over Batches - {model_name}')
    plt.xlabel('Logged Batch Step (x50)')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'loss_plot.png'))
    plt.close()
    
    # Plot F1-Score
    plt.figure(figsize=(12, 8))
    plt.plot(df.index, df['train/Train_f1'], label='Train F1', marker='x', linestyle='--')
    plt.plot(df.index, df['val/Val_f1'], label='Validation F1', marker='x', linestyle='-')
    plt.plot(df.index, df['test/test_f1'], label='Test F1', marker='x', linestyle='-')
    plt.title(f'Weighted F1-Score over Batches - {model_name}')
    plt.xlabel('Logged Batch Step (x50)')
    plt.ylabel('F1-Score')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'f1_score_plot.png'))
    plt.close()

print("Loading and preprocessing SAD data...")
dataset_name = 'SAD'
path_train = f'mental_dataset/mental_istct_train_{dataset_name}.json'
path_val = f'mental_dataset/mental_istct_val_{dataset_name}.json'
path_test = f'mental_dataset/mental_istct_test_{dataset_name}.json'

train_x, train_y = get_dataset(path_train, dataset_name=dataset_name, exclude_list=None)
val_x, val_y = get_dataset(path_val, dataset_name=dataset_name)
test_x, test_y = get_dataset(path_test, dataset_name=dataset_name)

ros = RandomOverSampler(random_state=42)
x_train_indices = np.arange(len(train_x)).reshape(-1, 1)
resampled_indices, y_train_balanced = ros.fit_resample(x_train_indices, train_y)
x_train_balanced = [train_x[i[0]] for i in resampled_indices]
y_train_balanced = y_train_balanced

label_map = {
    0: 'school', 1: 'financial problem', 2: 'family issues', 3: 'social relationships',
    4: 'work', 5: 'health issues', 6: 'emotion turmoil', 7: 'everyday decision making',
    8: 'other stress causes'
}
print("Data preparation complete.")

for model_name, adapter_path in MODELS_TO_TEST.items():
    print(f"\n{'='*30}\nStarting evaluation for: {model_name}\n{'='*30}")

    model_output_dir = os.path.join(OUTPUT_DIR, model_name)
    os.makedirs(model_output_dir, exist_ok=True)

    wandb.init(
        project="Qwen-SAD-finetune-comparison",
        name=f"{model_name}-{TIMESTAMP}",
        config={
            "learning_rate": LEARNING_RATE, "epochs": EPOCHS,
            "train_batch_size": TRAIN_BATCH_SIZE, "test_batch_size": TEST_BATCH_SIZE,
            "max_len": MAX_LEN, "base_model": BASE_MODEL_PATH, "adapter": model_name,
        }
    )

    print(f"Loading base model: {BASE_MODEL_PATH}")
    base_model_instance = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH, device_map="auto", dtype=torch.bfloat16
    )

    if adapter_path:
        print(f"Loading and merging adapter: {adapter_path}")
        peft_model = PeftModel.from_pretrained(base_model_instance, adapter_path)
        model_to_classify = peft_model.merge_and_unload()
    else:
        model_to_classify = base_model_instance

    classification_model = MergedModelForClassification(model_to_classify).to(device)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_loader = build_dataloader(x_train_balanced, y_train_balanced, max_len=MAX_LEN, batch_size=TRAIN_BATCH_SIZE, tokenizer=tokenizer)
    val_loader = build_dataloader(val_x, val_y, max_len=MAX_LEN, batch_size=TEST_BATCH_SIZE, tokenizer=tokenizer)
    test_loader = build_dataloader(test_x, test_y, max_len=MAX_LEN, batch_size=TEST_BATCH_SIZE, tokenizer=tokenizer)
    
    optimizer = AdamW(params=classification_model.parameters(), lr=LEARNING_RATE, weight_decay=1e-6)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=6)

    print("Starting training and validation...")
    model_history = []
    
    predictions, true_labels = train_val_epoch(
        EPOCHS, classification_model, train_loader, val_loader,
        test_loader, optimizer, loss_fn, 0, device, scheduler, model_history
    )

    print("Saving results and generating plots...")

    # FIX: Changed label_map.keys() to label_map.values() to pass string names.
    target_names = list(label_map.values())
    report_str = classification_report(true_labels, predictions, target_names=target_names, digits=4, zero_division=0)
    report_dict = classification_report(true_labels, predictions, target_names=target_names, digits=4, output_dict=True, zero_division=0)
    
    with open(os.path.join(model_output_dir, 'classification_report.txt'), 'w') as f:
        f.write(f"Classification Report for {model_name}\n\n{report_str}")
    with open(os.path.join(model_output_dir, 'classification_report.json'), 'w') as f:
        json.dump(report_dict, f, indent=4)

    cm = confusion_matrix(true_labels, predictions)
    plt.figure(figsize=(12, 9))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.xlabel('Predicted Label'); plt.ylabel('True Label')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(model_output_dir, 'confusion_matrix.png'))
    plt.close()
    
    if model_history:
        save_plots(model_history, model_name, model_output_dir)

    results_df = pd.DataFrame({'text': test_x, 'true_label': true_labels, 'predicted_label': predictions})
    results_df.to_csv(os.path.join(model_output_dir, 'predictions.csv'), index=False)
    
    print(f"Results for {model_name} saved to {model_output_dir}")

    wandb.finish()

    del base_model_instance, model_to_classify, classification_model, optimizer, scheduler
    torch.cuda.empty_cache()

print(f"\n{'='*30}\nAll evaluations complete. Check the '{OUTPUT_DIR}' directory.\n{'='*30}")

