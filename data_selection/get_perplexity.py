# This script is used to compute the perplexity of the reasoning sentence
import os
import sys
import json
import torch
import argparse
from tqdm import tqdm
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import time
# --- Start of Additions ---
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
# --- End of Additions ---

# --- Dynamic Path Setup ---
# Get the directory of the current script to make path handling robust.
current_script_dir = os.path.dirname(os.path.abspath(__file__))
# The project root is one level up from the script's directory.
PROJECT_ROOT = os.path.dirname(current_script_dir)

log_softmax = nn.LogSoftmax(dim=-1)
nll_loss = nn.NLLLoss(reduction='none')

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

def parse_args():
    """Defines command-line arguments for the script."""
    parser = argparse.ArgumentParser(description="Compute perplexity for multiple text datasets automatically.")
    
    parser.add_argument(
        "--model_name_or_path", 
        type=str, 
        default='Qwen/Qwen1.5-0.5B-Chat',
        help="Hugging Face model name or local path to the model."
    )
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length for the tokenizer.")
    parser.add_argument("--start_idx", type=int, default=0, help="Starting index for processing data within each file.")
    parser.add_argument("--end_idx", type=int, default=-1, help="Ending index for processing data. -1 for all.")
    args = parser.parse_args()
    return args

def get_perplexity_part_text(tokenizer, model, whole_text, label_text, max_length):
    """Calculates perplexity for a specific part of the text."""
    input_ids = tokenizer.encode(whole_text, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    
    start_index = whole_text.rfind(label_text)
    if start_index == -1:
        return torch.tensor(float('nan')), []
        
    start_id = len(tokenizer.encode(whole_text[:start_index]))
    
    labels = input_ids.clone()
    labels[0, :start_id] = -100 # Ignore tokens before the label part in loss calculation

    with torch.no_grad():
        outputs = model(input_ids, labels=labels)

    loss = outputs.loss
    perplexity = torch.exp(loss) if loss is not None else torch.tensor(float('nan'))
        
    return perplexity.to('cpu'), []

def process_data(data, tokenizer, model, args):
    """Helper function to process a list of data items and return perplexity scores."""
    start_idx = args.start_idx
    end_idx = args.end_idx if args.end_idx != -1 else len(data)
    sampled_data = data[start_idx:end_idx]
    
    new_data = []
    for item in tqdm(sampled_data, desc="Calculating Perplexity"):
        instruct_i = item.get('instruct', '')
        output_i = item.get('output', '')
        
        if not instruct_i or not output_i:
            continue
            
        output_label = output_i.split("Reasoning:")[0]
        whole_text = instruct_i + output_i

        perplexity, _ = get_perplexity_part_text(
            tokenizer, model, whole_text, output_label, args.max_length
        )
        
        new_data.append({'perplexity': perplexity})
    return new_data

# --- Start of Additions ---
def plot_distributions(all_scores_df, output_dir):
    """
    Generates and saves a comparative box plot of perplexity scores for presentation.
    """
    print("\nGenerating final comparative perplexity distribution plot...")
    
    if all_scores_df.empty:
        print("No scores were generated, skipping plot.")
        return

    # Set plot style
    sns.set_theme(style="whitegrid")
    
    plt.figure(figsize=(16, 9))
    
    # Create the box plot with the updated splits
    ax = sns.boxplot(data=all_scores_df, x='dataset', y='score', hue='split', palette="viridis", hue_order=['Train', 'Val', 'Test'])
    
    # Improve readability for presentation
    plt.title('Comparative Perplexity Distribution Across Datasets', fontsize=20, weight='bold')
    plt.xlabel('Dataset', fontsize=14)
    plt.ylabel('Perplexity Score', fontsize=14)
    plt.xticks(rotation=10, ha='right', fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(title='Data Split', fontsize=12)
    
    # Set a y-axis limit to handle extreme outliers for better visualization of the boxes
    q99 = all_scores_df['score'].quantile(0.99)
    ax.set_ylim(0, q99 * 1.1) # Set limit slightly above the 99th percentile

    plt.tight_layout() # Adjust layout to make room for labels
    
    plot_path = os.path.join(output_dir, 'all_datasets_perplexity_comparison.png')
    plt.savefig(plot_path)
    plt.close()
    
    print(f"Comparative plot saved to {plot_path}")
# --- End of Additions ---

def main():
    args = parse_args()
    print("Running with arguments:", args)

    dataset_names = ['DR', 'dreaddit', 'Irf', 'MultiWD', 'SAD']
    splits = ['train', 'val', 'test'] # Process all three splits
    
    cache_dir = os.path.join(PROJECT_ROOT, 'cache')
    data_dir = os.path.join(PROJECT_ROOT, 'mental_dataset')
    output_dir = os.path.join(PROJECT_ROOT, 'perplexity')
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading model '{args.model_name_or_path}'... (This may take a moment)")
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, device_map='auto', cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, cache_dir=cache_dir)
    model.eval()

    all_perplexity_scores = []

    for name in dataset_names:
        print(f"\n{'='*20} Processing dataset: {name} {'='*20}")
        
        for split in splits:
            print(f"--- Processing split: {split} ---")
            
            # Construct paths for input JSON and output PT file
            input_path = os.path.join(data_dir, f'mental_istct_{split}_{name}.json')
            save_path = os.path.join(output_dir, f'{name}_{split}.pt')
            
            # Check if the output file already exists
            if os.path.exists(save_path):
                print(f"Output file '{save_path}' already exists. Skipping.")
                # Still load data for the plot if it exists
                if os.path.exists(save_path):
                    processed_list = torch.load(save_path)
                    for item in processed_list:
                        score = item['perplexity'].item()
                        if not np.isnan(score):
                            all_perplexity_scores.append({'score': score, 'dataset': name, 'split': split.capitalize()})
                continue
            
            # Check if the source data file exists
            if not os.path.exists(input_path):
                print(f"Source file not found at {input_path}. Skipping this split.")
                continue

            # Read and process the data
            with open(input_path, "r", encoding='utf-8') as f:
                data_to_process = json.load(f)
            
            if data_to_process:
                print(f"Processing {len(data_to_process)} samples for {name}/{split}...")
                start_time = time.time()
                
                processed_list = process_data(data_to_process, tokenizer, model, args)
                
                torch.save(processed_list, save_path)
                print(f"Perplexity scores saved to '{save_path}'")
                print(f"Time Used: {(time.time() - start_time) / 60:.2f} (min)")

                # Add scores to our list for the final plot
                for item in processed_list:
                    score = item['perplexity'].item()
                    if not np.isnan(score):
                        all_perplexity_scores.append({'score': score, 'dataset': name, 'split': split.capitalize()})

    # After all loops, create the final comparative plot
    if all_perplexity_scores:
        scores_df = pd.DataFrame(all_perplexity_scores)
        plot_distributions(scores_df, output_dir)

    print("\nAll datasets processed successfully!")

if __name__ == "__main__":
    main()

