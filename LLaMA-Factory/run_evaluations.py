"""
Automated Model Evaluation and F1 Score Comparison Pipeline
This script evaluates multiple fine-tuned models and generates comprehensive comparisons.
"""

import os
import sys
import yaml
import json
import subprocess
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================
DATASET_SPLITS = {
    'DR': (0, 303),
    'dreaddit': (303, 613),
    'Irf': (613, 2197),
    'SAD': (2197, 2710),
}

# ============================================================================
# STEP 1: EVALUATION FUNCTIONS
# ============================================================================

def run_evaluation():
    """
    Automates the evaluation process for the baseline and all curriculum-trained models.
    Returns the base output directory containing all evaluation results.
    """
    print("\n" + "="*80)
    print("STEP 1: RUNNING MODEL EVALUATIONS")
    print("="*80)
    
    # --- Configuration ---
    base_model_path = "Qwen/Qwen1.5-0.5B-Chat"
    dataset_dir = "data"
    eval_dataset_name = "final_selected_test_data_2710"

    # --- Models to Evaluate ---
    models_to_evaluate = {
        "baseline": "curriculum_models/251012_0911/baseline/final_model",
        # "curriculum_geometric": "curriculum_models/251011_1841/curriculum_geometric/final_model",
        "curriculum_linear": "curriculum_models/251018_1052/curriculum_linear/final_model",
        "curriculum_square": "curriculum_models/251018_1052/curriculum_square/final_model",
        "curriculum_root": "curriculum_models/251018_1052/curriculum_root/final_model",
        "curriculum_dynamic": "curriculum_models/251012_2002/dynamic_pacer/best_model"
        
    }

    # --- Setup Output Directory ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    base_output_dir = Path("evaluation_results") / timestamp
    base_output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n✓ Evaluation results will be saved in: {base_output_dir.resolve()}\n")

    # --- Main Evaluation Loop ---
    successful_models = {}
    
    for model_name, adapter_path in models_to_evaluate.items():
        print("\n" + "="*60)
        print(f"EVALUATING: {model_name}")
        print("="*60)

        adapter_full_path = Path(adapter_path)
        if not adapter_full_path.exists():
            print(f"⚠ SKIPPING: Adapter path not found for {model_name} at '{adapter_full_path.resolve()}'")
            continue

        eval_output_dir = base_output_dir / model_name
        eval_output_dir.mkdir(parents=True, exist_ok=True)

        eval_config = {
            'stage': 'sft', 'do_predict': True, 'model_name_or_path': base_model_path,
            'adapter_name_or_path': str(adapter_full_path), 'finetuning_type': 'lora',
            'template': 'qwen', 'dataset_dir': dataset_dir, 'eval_dataset': [eval_dataset_name],
            'cutoff_len': 512, 'per_device_eval_batch_size': 8, 'output_dir': str(eval_output_dir),
            'predict_with_generate': True, 'fp16': True,
        }
        
        temp_yaml_path = Path(f"temp_evaluate_{model_name}.yaml")
        with open(temp_yaml_path, 'w') as f:
            yaml.dump(eval_config, f, sort_keys=False, default_flow_style=False)
        print(f"✓ Generated temporary config: {temp_yaml_path}")

        command = ['llamafactory-cli', 'train', str(temp_yaml_path)]
        print(f"Executing: {' '.join(command)}")
        try:
            process = subprocess.run(
                command, capture_output=True, text=True, check=True, encoding='utf-8', errors='replace'
            )
            print("\n--- Evaluation Output (last 20 lines) ---")
            print('\n'.join(process.stdout.split('\n')[-20:]))
            print("--- End of Output ---")
            
            log_file_path = eval_output_dir / "evaluation_log.txt"
            with open(log_file_path, 'w', encoding='utf-8') as log_file:
                log_file.write(f"Command: {' '.join(command)}\n\n")
                log_file.write(process.stdout); log_file.write(process.stderr)
            
            print(f"✓ Evaluation successful. Full log saved to {log_file_path}")
            successful_models[model_name] = eval_output_dir

        except subprocess.CalledProcessError as e:
            print(f"\n✗ ERROR: Evaluation failed for {model_name}.")
            print(f"Return Code: {e.returncode}")
            print("\n--- STDERR (last 20 lines) ---")
            print('\n'.join(e.stderr.split('\n')[-20:]))
            
            log_file_path = eval_output_dir / "evaluation_error_log.txt"
            with open(log_file_path, 'w', encoding='utf-8') as log_file:
                log_file.write(f"Command: {' '.join(command)}\n\n")
                log_file.write(e.stdout); log_file.write(e.stderr)
        finally:
            if temp_yaml_path.exists():
                os.remove(temp_yaml_path)

    print("\n" + "="*60)
    print(f"Evaluation complete. {len(successful_models)}/{len(models_to_evaluate)} models evaluated successfully.")
    print("="*60)
    return base_output_dir, successful_models

# ============================================================================
# STEP 2: F1 SCORE CALCULATION AND COMPARISON
# ============================================================================

def calculate_f1(generated: Dict, golden: Dict) -> Dict:
    """
    Calculate F1 scores for the predictions for each dataset.
    """
    try:
        from functions import calculate_f1 as calc_f1
        return calc_f1(generated, golden)
    except ImportError:
        print("⚠ Using built-in F1 calculation (functions.py not found)")
        results = {}
        for dataset_name, preds in generated.items():
            if not preds: continue
            labels = golden[dataset_name]
            y_true = [1 if str(l).lower() in ['1', 'true', 'yes', 'stressed'] else 0 for l in labels]
            y_pred = [1 if str(p).lower() in ['1', 'true', 'yes', 'stressed'] else 0 for p in preds]
            
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
            fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
            fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
            tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0
            
            results[dataset_name] = {
                'f1_score': f1, 'precision': precision, 'recall': recall, 'accuracy': accuracy
            }
        return results

def load_and_process_jsonl(path: Path) -> Tuple[Dict, Dict]:
    """Load JSONL file and process predictions, splitting by dataset."""
    generated_full, golden_full = [], []
    if path.exists():
        with open(path, 'r', encoding='utf-8') as file:
            for line_num, line in enumerate(file, 1):
                try:
                    data = json.loads(line.strip())
                    if 'predict' in data and 'label' in data and data['predict'] is not None and data['label'] is not None:
                        generated_full.append(data['predict'])
                        golden_full.append(data['label'])
                    else:
                        print(f"   ⚠ SKIPPING line {line_num} in {path.name} due to missing 'predict' or 'label'.")
                except json.JSONDecodeError:
                    print(f"   ⚠ SKIPPING line {line_num} in {path.name} due to invalid JSON.")

    generated, golden = {}, {}
    for name, (start, end) in DATASET_SPLITS.items():
        generated[name] = generated_full[start:end]
        golden[name] = golden_full[start:end]
        
    print(f"   ✓ Loaded and split {len(generated_full)} total valid entries from {path.name}")
    return generated, golden

def print_final_summary_table(all_scores: Dict):
    """Prints a single, comprehensive summary table in the specified format."""
    print("\n" + "="*150)
    print("COMPREHENSIVE MODEL PERFORMANCE SUMMARY")
    print("="*150)

    if not all_scores:
        print("⚠ No scores available to display.")
        return

    model_names = sorted(all_scores.keys())
    datasets = list(DATASET_SPLITS.keys())
    
    metrics = []
    # Find the first model that has some scores to determine the metric keys
    for model_name in model_names:
        if all_scores.get(model_name):
            first_dataset_name = next(iter(all_scores[model_name]), None)
            if first_dataset_name and all_scores[model_name][first_dataset_name]:
                metrics = sorted(all_scores[model_name][first_dataset_name].keys())
                break
    
    if not metrics:
        print("⚠ Could not determine metrics from the available data. No scores found.")
        return

    col_width = 12
    # Determine column width for model names dynamically
    model_col_width = max([len(name) for name in model_names] + [5]) + 2 # 'Model' is 5 chars.
    
    # --- Header ---
    # Top header line (Metric names)
    header1 = f"{'Model':<{model_col_width}}"
    for metric in metrics:
        metric_title = metric.replace('_', ' ').title()
        section_width = len(datasets) * col_width
        header1 += f"|{metric_title:^{section_width - 1}}"
    print(header1)

    # Sub-header line (Dataset names)
    header2 = f"{'':<{model_col_width}}"
    for _ in metrics:
        for dataset in datasets:
            header2 += f"|{dataset:^{col_width - 1}}"
    print(header2)

    total_width = len(header2)
    print("-" * total_width)

    # --- Data Rows ---
    for model in model_names:
        row_str = f"{model:<{model_col_width}}"
        for metric in metrics:
            for dataset in datasets:
                # Get score, multiply by 100 for percentage, default to 0
                score = all_scores.get(model, {}).get(dataset, {}).get(metric, 0) * 100
                row_str += f"|{score:^{col_width - 1}.2f}"
        print(row_str)

    print("=" * total_width)


def run_comparisons(eval_output_dir: Path, successful_models: Dict):
    """Run all F1 score comparisons and print a single summary table."""
    print("\n" + "="*80)
    print("STEP 2: CALCULATING AND DISPLAYING METRICS")
    print("="*80)
    
    comparison_dir = eval_output_dir / "comparisons"
    comparison_dir.mkdir(exist_ok=True)
    
    model_predictions = {
        name: md / "generated_predictions.jsonl" 
        for name, md in successful_models.items() 
        if (md / "generated_predictions.jsonl").exists()
    }
    
    if not model_predictions:
        print("⚠ No models with predictions found to compare.")
        return
    
    all_scores = {}
    for model_name, pred_path in model_predictions.items():
        print(f"\nCalculating scores for {model_name}...")
        generated, golden = load_and_process_jsonl(pred_path)
        all_scores[model_name] = calculate_f1(generated, golden)
    
    if all_scores:
        print_final_summary_table(all_scores)
    
    # Still useful to save the raw scores in a machine-readable format
    summary_path = comparison_dir / 'comparison_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(all_scores, f, indent=2)
    print(f"\n   ✓ Raw scores summary saved to: {summary_path}")
    
    print("\n" + "="*80)
    print("Metrics calculation complete!")
    print("="*80)


# ============================================================================
# MAIN PIPELINE
# ============================================================================
def main():
    """Main pipeline orchestrator."""
    print("\n" + "="*80); print("AUTOMATED MODEL EVALUATION AND COMPARISON PIPELINE"); print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\nChoose an option:\n1. Run full pipeline (Evaluation + Metrics)\n2. Run metrics calculation only (use existing results)")
    choice = input("Enter your choice (1 or 2): ").strip()

    eval_output_dir, successful_models = None, {}
    try:
        if choice == '1':
            eval_output_dir, successful_models = run_evaluation()
            if not successful_models: print("\n✗ No models evaluated successfully. Exiting."); return
        elif choice == '2':
            base_eval_dir = Path("evaluation_results")
            if not base_eval_dir.exists() or not any(base_eval_dir.iterdir()):
                print(f"\n✗ No existing results found in '{base_eval_dir}'. Run option 1 first."); return
            timestamp_dirs = sorted([d for d in base_eval_dir.iterdir() if d.is_dir()], reverse=True)
            if not timestamp_dirs: print(f"\n✗ No timestamped directories found in '{base_eval_dir}'."); return
            
            print("\nSelect an existing evaluation folder:")
            for i, d in enumerate(timestamp_dirs): print(f"{i + 1}: {d.name}")
            while True:
                try:
                    dir_choice_idx = int(input(f"Enter number (1-{len(timestamp_dirs)}): ")) - 1
                    if 0 <= dir_choice_idx < len(timestamp_dirs): break
                    else: print("Invalid number.")
                except ValueError: print("Invalid input.")
            eval_output_dir = timestamp_dirs[dir_choice_idx]
            print(f"\nUsing results from: {eval_output_dir}")
            for model_dir in eval_output_dir.iterdir():
                if model_dir.is_dir() and (model_dir / "generated_predictions.jsonl").exists():
                    successful_models[model_dir.name] = model_dir
            if not successful_models: print("\n✗ No valid model results found in the selected folder. Exiting."); return
        else:
            print("\n✗ Invalid choice. Exiting."); return

        run_comparisons(eval_output_dir, successful_models)
        print("\n" + "="*80); print("✓ PIPELINE COMPLETE!")
        print(f"Results located in: {eval_output_dir.resolve()}")
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"); print("="*80)
    except KeyboardInterrupt: print("\n\n✗ Pipeline interrupted by user. Exiting."); sys.exit(1)
    except Exception as e:
        print(f"\n✗ ERROR: Pipeline failed: {type(e).__name__}: {e}")
        import traceback; traceback.print_exc(); sys.exit(1)

if __name__ == "__main__":
    main()

