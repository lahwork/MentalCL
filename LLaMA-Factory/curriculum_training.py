import os
import json
import torch
import time
import numpy as np
import pandas as pd
import transformers
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset, Dataset, concatenate_datasets, load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from plot_utils import plot_loss_curves

class PacingFunction:
    @staticmethod
    def linear(t, T):
        if T == 0: return 1.0
        return min(1.0, t / T)

    @staticmethod
    def root(t, T, n=2):
        if T == 0: return 1.0
        return min(1.0, (t / T) ** (1/n))

    @staticmethod
    def geometric(t, T, lambda_0=0.01):
        if T == 0: return 1.0
        if lambda_0 <= 0: lambda_0 = 0.01
        if t == 0: return min(1.0, lambda_0)
        exponent = (np.log2(1) - np.log2(lambda_0)) * t / T + np.log2(lambda_0)
        return min(1.0, 2 ** exponent)

    @staticmethod
    def square(t, T):
        if T == 0: return 1.0
        return min(1.0, (t / T) ** 2)

class CurriculumLearningTrainer:
    def __init__(self, config):
        self.config = config
        self.pacing_functions = {
            'linear': PacingFunction.linear, 'geometric': PacingFunction.geometric,
            'square': PacingFunction.square, 'root': PacingFunction.root,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(
            config['model_name_or_path'], trust_remote_code=True, padding_side="right"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.base_output_dir = Path(f"curriculum_models/{datetime.now().strftime('%y%m%d_%H%M')}")
        self.curriculum_data_dir = Path("./curriculum_datasets")
        print(f"Base output directory: {self.base_output_dir}")

    def _get_model(self):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config['model_name_or_path'], quantization_config=quantization_config,
            torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        lora_config = LoraConfig(
            r=self.config['lora_rank'], lora_alpha=self.config['lora_alpha'],
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', "gate_proj", "down_proj", "up_proj"],
            lora_dropout=self.config['lora_dropout'], bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        return model

    def _tokenize_function(self, examples, max_len=None):
        max_len = max_len or self.config['cutoff_len']
        prompt = [f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{i}<|im_end|>\n<|im_start|>assistant\n{o}<|im_end|>" for i, o in zip(examples["instruct"], examples["output"])]
        tokenized = self.tokenizer(prompt, truncation=True, max_length=max_len, padding="max_length")
        tokenized["labels"] = tokenized["input_ids"]
        return tokenized

    def _prepare_curriculum_datasets(self):
        self.curriculum_data_dir.mkdir(exist_ok=True)
        num_stages = self.config['num_stages']
        stage_datasets = []
        
        expected_files = [self.curriculum_data_dir / f"stage_{i}" for i in range(num_stages)]
        if all(f.exists() for f in expected_files):
            print(f"Loading existing curriculum datasets from {self.curriculum_data_dir}...")
            for i in range(num_stages):
                stage_datasets.append(load_from_disk(str(expected_files[i])))
            return stage_datasets

        print("Creating and saving new curriculum datasets...")
        train_path = os.path.join(self.config['dataset_dir'], f"{self.config['dataset']}.json")
        train_dataset = load_dataset("json", data_files=train_path)['train']
        data_with_lengths = sorted(
            [{**item, 'length': len(self.tokenizer.encode(item.get('instruct', '') + ' ' + item.get('output', '')))}
             for item in tqdm(train_dataset, desc="Calculating lengths")],
            key=lambda x: x['length']
        )
        
        stage_size = len(data_with_lengths) // num_stages
        for i in range(num_stages):
            start_idx = i * stage_size
            end_idx = (i + 1) * stage_size if i < num_stages - 1 else len(data_with_lengths)
            stage_data = data_with_lengths[start_idx:end_idx]
            dataset = Dataset.from_list(stage_data)
            dataset.save_to_disk(str(expected_files[i]))
            stage_datasets.append(dataset)
            print(f"  Saved Stage {i+1} dataset with {len(dataset)} samples.")
            
        return stage_datasets

    def _run_baseline_experiment(self, train_data, val_data, total_training_steps):
        print("\n" + "="*80 + "\n  STARTING BASELINE TRAINING\n" + "="*80 + "\n")
        output_dir = self.base_output_dir / "baseline"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        train_dataset = Dataset.from_list(train_data)
        tokenized_train = train_dataset.map(self._tokenize_function, batched=True, remove_columns=train_dataset.column_names)
        tokenized_val = val_data.map(self._tokenize_function, batched=True, remove_columns=val_data.column_names)
        
        model = self._get_model()
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=self.config['per_device_train_batch_size'],
            gradient_accumulation_steps=self.config['gradient_accumulation_steps'],
            learning_rate=self.config['learning_rate'], lr_scheduler_type=self.config['lr_scheduler_type'],
            max_steps=total_training_steps, logging_steps=self.config['logging_steps'],
            save_strategy="steps", save_steps=self.config['save_steps'], save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            eval_strategy="steps", eval_steps=self.config['eval_steps'],
            bf16=self.config['bf16'], report_to="none", warmup_steps=self.config['warmup_steps'],
            max_grad_norm=self.config['max_grad_norm'],
        )
        trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_train, eval_dataset=tokenized_val, tokenizer=self.tokenizer)
        trainer.train()

        train_losses = [{'step': log['step'], 'loss': log['loss']} for log in trainer.state.log_history if 'loss' in log]
        val_losses = [{'step': log['step'], 'loss': log['eval_loss']} for log in trainer.state.log_history if 'eval_loss' in log]
        
        train_df = pd.DataFrame(train_losses).rename(columns={'loss': 'train_loss'})
        val_df = pd.DataFrame(val_losses).rename(columns={'loss': 'eval_loss'})
        metrics_df = pd.merge(train_df, val_df, on='step', how='outer').sort_values('step')
        csv_path = output_dir / "training_metrics.csv"
        metrics_df.to_csv(csv_path, index=False)
        print(f"Training metrics saved to {csv_path}")

        model.save_pretrained(str(output_dir / "final_model"))
        self.tokenizer.save_pretrained(str(output_dir / "final_model"))
        return train_losses, val_losses, [], []

    def _run_curriculum_experiment(self, stage_datasets, tokenized_val_dataset, total_training_steps, pacing_name):
        print(f"\n" + "="*80 + f"\n  STARTING CURRICULUM TRAINING: {pacing_name.upper()} PACING\n" + "="*80 + "\n")
        num_stages = self.config['num_stages']
        pacing_fn = self.pacing_functions[pacing_name]
        pacing_output_dir = self.base_output_dir / f"curriculum_{pacing_name}"
        pacing_output_dir.mkdir(parents=True, exist_ok=True)
        
        thresholds = [(i + 1) / num_stages for i in range(num_stages)]
        stage_steps, last_step = [], 0
        for thresh in thresholds:
            found = False
            for step in range(last_step, int(total_training_steps * 1.5)):
                if pacing_fn(step, total_training_steps) >= thresh:
                    stage_steps.append(step - last_step); last_step = step; found = True; break
            if not found: stage_steps.append(total_training_steps // num_stages)
        
        current_total = sum(stage_steps)
        if current_total < total_training_steps and stage_steps:
             stage_steps[-1] += (total_training_steps - current_total)
        print(f"Steps per stage for '{pacing_name}': {stage_steps} (Total: {sum(stage_steps)})")

        model = self._get_model()
        all_train, all_val, boundaries, best_steps = [], [], [], []
        offset = 0

        for i in range(num_stages):
            print(f"\n--- Stage {i+1}/{num_stages} ---")
            stage_dir = pacing_output_dir / f"stage_{i+1}"
            train_data = stage_datasets[i]
            if i > 0 and self.config.get('data_overlap_percentage', 0) > 0:
                overlap = self.config['data_overlap_percentage']
                prev_data = stage_datasets[i-1]
                num_overlap = int(len(prev_data) * overlap)
                overlap_samples = prev_data.shuffle(seed=42).select(range(num_overlap))
                train_data = concatenate_datasets([train_data, overlap_samples]).shuffle(seed=42)

            batch_size, max_len = self.config['stage_batch_sizes'][i], self.config['stage_cutoff_lengths'][i]
            steps_per_epoch = len(train_data) // (batch_size * self.config['gradient_accumulation_steps'])
            if stage_steps[i] < steps_per_epoch:
                print(f"Warning: Stage steps ({stage_steps[i]}) is less than one epoch ({steps_per_epoch}).")

            training_args = TrainingArguments(
                output_dir=str(stage_dir), per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=self.config['gradient_accumulation_steps'],
                learning_rate=self.config['learning_rate'], lr_scheduler_type=self.config['lr_scheduler_type'],
                max_steps=stage_steps[i], logging_steps=self.config['logging_steps'],
                save_strategy="steps", save_steps=self.config['eval_steps'], save_total_limit=2,
                load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
                eval_strategy="steps", eval_steps=self.config['eval_steps'],
                bf16=self.config['bf16'], report_to="none", warmup_steps=self.config['warmup_steps'],
                max_grad_norm=self.config['max_grad_norm'],
            )
            tokenized_train = train_data.map(
                lambda x: self._tokenize_function(x, max_len=max_len), batched=True, remove_columns=train_data.column_names
            )
            trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_train, eval_dataset=tokenized_val_dataset, tokenizer=self.tokenizer)
            trainer.train()

            stage_eval_logs = [log for log in trainer.state.log_history if 'eval_loss' in log]
            if stage_eval_logs:
                best_log = min(stage_eval_logs, key=lambda x: x['eval_loss'])
                best_steps.append(best_log['step'] + offset)

            for log in trainer.state.log_history:
                step = log['step'] + offset
                if 'loss' in log: all_train.append({'step': step, 'loss': log['loss']})
                if 'eval_loss' in log: all_val.append({'step': step, 'loss': log['eval_loss']})
            offset += trainer.state.max_steps
            boundaries.append(offset)

        train_df = pd.DataFrame(all_train).rename(columns={'loss': 'train_loss'})
        val_df = pd.DataFrame(all_val).rename(columns={'loss': 'eval_loss'})
        metrics_df = pd.merge(train_df, val_df, on='step', how='outer').sort_values('step')
        csv_path = pacing_output_dir / "training_metrics.csv"
        metrics_df.to_csv(csv_path, index=False)
        print(f"Training metrics saved to {csv_path}")
        
        model.save_pretrained(str(pacing_output_dir / "final_model"))
        self.tokenizer.save_pretrained(str(pacing_output_dir / "final_model"))
        return all_train, all_val, boundaries, best_steps
    
    def run_all_experiments(self):
        val_path = os.path.join(self.config['dataset_dir'], f"{self.config['val_dataset']}.json")
        val_dataset = load_dataset("json", data_files=val_path)['train']
        stage_datasets = self._prepare_curriculum_datasets()
        tokenized_val = val_dataset.map(self._tokenize_function, batched=True, remove_columns=val_dataset.column_names)

        training_order = ['baseline', 'linear', 'root']
        results = {}
        
        for model_type in training_order:
            if model_type == 'baseline':
                train_losses, val_losses, boundaries, best_steps = self._run_baseline_experiment(
                    train_data=concatenate_datasets(stage_datasets), 
                    val_data=val_dataset, total_training_steps=total_training_steps
                )
            else:
                train_losses, val_losses, boundaries, best_steps = self._run_curriculum_experiment(
                    stage_datasets=stage_datasets, tokenized_val_dataset=tokenized_val,
                    total_training_steps=total_training_steps, pacing_name=model_type
                )
            results[model_type] = {
                'train': train_losses, 'val': val_losses, 'boundaries': boundaries, 'best_steps': best_steps
            }

        max_x, max_y = 0, 0
        for res in results.values():
            all_losses = res['train'] + res['val']
            if not all_losses: continue
            max_x = max(max_x, max(d['step'] for d in all_losses))
            max_y = max(max_y, max(d['loss'] for d in all_losses if d['loss'] is not None))

        x_lim, y_lim = (0, max_x * 1.05), (0, max_y * 1.05)
        baseline = results.get('baseline', {})

        for model_type, res in results.items():
            is_curriculum = model_type in ['linear', 'root']
            plot_loss_curves(
                train_losses=res['train'], val_losses=res['val'],
                stage_boundaries=res['boundaries'], best_model_steps=res['best_steps'],
                title=f"Training & Validation Loss ({model_type.capitalize()})",
                save_path=str(self.base_output_dir / model_type / "loss_curve.png"),
                baseline_train_losses=baseline.get('train') if is_curriculum else None,
                baseline_val_losses=baseline.get('val') if is_curriculum else None,
                x_lim=x_lim, y_lim=y_lim
            )

if __name__ == "__main__":
    TRAINING_DATASET_SIZE = 9996
    NUM_EPOCHS = 15
    config = {
        'model_name_or_path': 'Qwen/Qwen1.5-0.5B-Chat', 'dataset_dir': './data',
        'dataset': 'final_selected_train_data_9996', 'val_dataset': 'final_selected_val_data_1747',
        'cutoff_len': 512, 'learning_rate': 5e-5, 'per_device_train_batch_size': 16,
        'gradient_accumulation_steps': 1, 'lr_scheduler_type': 'cosine', 'max_grad_norm': 1.0,
        'logging_steps': 100, 'eval_steps': 100, 'save_steps': 100,
        'warmup_steps': 100, 'bf16': True, 'lora_rank': 8, 'lora_alpha': 16, 'lora_dropout': 0.0,
        'num_stages': 3, 'stage_batch_sizes': [64, 32, 16], 'stage_cutoff_lengths': [128, 256, 512],
        'data_overlap_percentage': 0.2,
    }
    steps_per_epoch = TRAINING_DATASET_SIZE // (config['per_device_train_batch_size'] * config['gradient_accumulation_steps'])
    total_training_steps = steps_per_epoch * NUM_EPOCHS
    print(f"Total training steps: {total_training_steps}\n")
    CurriculumLearningTrainer(config).run_all_experiments()

