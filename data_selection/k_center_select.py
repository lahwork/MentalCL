import os
import sys
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
# --- Additions for Plotting ---
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# --- Assumed functions from your 'functions.py' ---
# Make sure you have a 'functions.py' file in the parent directory
# with the necessary functions defined (e.g., read_json, write_json, etc.)
try:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.append(parent_dir)
    from functions import *
except ImportError:
    print("Error: Could not import from 'functions.py'.")
    print("Please ensure 'functions.py' is in the parent directory and contains all required functions.")
    # Define dummy functions to allow the script to be parsed, but it will fail on run.
    def read_json(path): return {}
    def write_json(data, path): pass
    def get_dataset(path, name, indices): return [], []
    def get_perplexity_and_embedding_whole_text(tok, mod, data, length, device): return None, torch.randn(1, 512)
    def k_center_cuda(emb, k): return list(range(k))
    def filter_by_perplexity(ppl): return []
    sys.exit(1)


# --- Dynamic Path Setup ---
# Get the directory of the current script to make path handling robust.
current_script_dir = os.path.dirname(os.path.abspath(__file__))
# The project root is one level up from the script's directory.
PROJECT_ROOT = os.path.dirname(current_script_dir)


torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
np.random.seed(0)

# ==============================================================================
# --- Configuration ---
# ==============================================================================
# Model used for generating embeddings.
model_name = 'Qwen/Qwen1.5-0.5B-Chat'
# List of datasets to process.
dataset_names = ['DR', 'dreaddit', 'Irf', 'SAD']
# List of data splits to process.
splits_to_process = ['train', 'val', 'test']
# Proportion of data to select from each dataset/split.
# For example, 0.75 means select the 75% most representative samples.
p = 0.75
# --- End of Configuration ---

def all_elements_unique(lst):
    """Checks if a list has duplicate elements and reports the number of duplicates."""
    if len(lst) == len(set(lst)):
        return True
    else:
        return len(lst) - len(set(lst))

# --- Main Script ---

# Define and create necessary directory paths
cache_dir = os.path.join(PROJECT_ROOT, 'cache')
data_dir = os.path.join(PROJECT_ROOT, 'mental_dataset')
perplexity_dir = os.path.join(PROJECT_ROOT, 'perplexity')
final_datasets_dir = os.path.join(PROJECT_ROOT, 'final_datasets')
os.makedirs(cache_dir, exist_ok=True)
os.makedirs(final_datasets_dir, exist_ok=True)

# Load the model and tokenizer once
print(f"Loading model '{model_name}'...")
tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto', cache_dir=cache_dir, output_hidden_states=True)
model.eval()

# Loop through each data split (train, val, test)
for split in splits_to_process:
    # This list will store the selected data from all datasets for the current split
    final_selected_list_for_split = []
    
    # --- Start of Addition ---
    # Dictionary to store the start and end indices for each dataset in the final combined list
    split_indices = {}
    current_start_index = 0
    # --- End of Addition ---
    
    print(f"\n{'='*20} PROCESSING SPLIT: {split.upper()} {'='*20}")

    # Loop through each dataset name for the current split
    for dataset_name in dataset_names:
        print(f"\n--- Processing dataset: {dataset_name} for split: {split} ---")
        
        # Construct paths to the data and perplexity files
        path_data = os.path.join(data_dir, f'mental_istct_{split}_{dataset_name}.json')
        path_ppl = os.path.join(perplexity_dir, f'{dataset_name}_{split}.pt')
        
        # Check if source files exist before proceeding
        if not os.path.exists(path_data):
            print(f"Data file not found: {path_data}. Skipping.")
            continue
        if not os.path.exists(path_ppl):
            print(f"Perplexity file not found: {path_ppl}. Skipping.")
            continue
            
        # Load the content for the current dataset and split
        content_split = read_json(path_data)
        proportion = int(len(content_split) * p)
        
        # Filter outliers based on pre-calculated perplexity scores
        pt_ppl = torch.load(path_ppl, map_location=torch.device('cpu'))
        if len(pt_ppl) != len(content_split):
            print(f"Warning: Mismatch between data count ({len(content_split)}) and perplexity count ({len(pt_ppl)}).")
        
        perplexity_list = [np.array(item['perplexity']) for item in pt_ppl]
        outlier_indices = [idx for idx, val in enumerate(perplexity_list) if np.isnan(val)]
        outlier_indices.extend(filter_by_perplexity(perplexity_list))
        outlier_indices = sorted(list(set(outlier_indices)))
        
        print(f'Original size: {len(content_split)}, Outliers removed: {len(outlier_indices)}, Remaining: {len(content_split)-len(outlier_indices)}')
        
        # Determine dataset type for 'get_dataset' function
        dataset_type = 'SAD' if dataset_name == 'SAD' else 'binary'
        
        # Get embeddings for the remaining (non-outlier) data
        train_x, _ = get_dataset(path_data, dataset_type, outlier_indices)
        
        if not train_x:
            print("No data left after filtering outliers. Skipping embedding generation.")
            # --- Start of Addition ---
            # Even if we skip, record that this dataset contributed 0 items
            split_indices[dataset_name] = (current_start_index, current_start_index)
            # --- End of Addition ---
            continue
            
        train_embedding = []
        for text_data in tqdm(train_x, desc="Generating Embeddings"):
            _, emb = get_perplexity_and_embedding_whole_text(tokenizer, model, text_data, 512, device='cuda')
            train_embedding.append(emb)
            
        train_embedding = torch.cat(train_embedding, dim=0).cpu().numpy()
        
        # Perform K-Center Greedy selection
        selected_indices = k_center_cuda(train_embedding, proportion)
        print(f'Selected Indices Unique: {all_elements_unique(selected_indices)}')
        
        # Get the actual content based on the selected indices
        selected_content = [content_split[i] for i in selected_indices]
        final_selected_list_for_split.extend(selected_content)
        
        # --- Start of Addition ---
        # Calculate the end index and store the split info
        current_end_index = current_start_index + len(selected_content)
        split_indices[dataset_name] = (current_start_index, current_end_index)
        current_start_index = current_end_index # Update start for the next dataset
        # --- End of Addition ---
        
        # --- Visualization Step ---
        print("Generating PCA visualization...")
        pca = PCA(n_components=2)
        reduced_embeddings = pca.fit_transform(train_embedding)
        
        plt.figure(figsize=(12, 8))
        # Plot all data points in green
        plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], c='green', s=10, label='All Data Points', alpha=0.5)
        # Highlight the selected data points in a contrasting purple
        plt.scatter(reduced_embeddings[selected_indices, 0], reduced_embeddings[selected_indices, 1], c='purple', s=25, label='Selected Centers (K-Center)')
        
        plt.title(f'K-Center Selection Visualization ({dataset_name} - {split.capitalize()})', fontsize=16)
        plt.xlabel('Principal Component 1')
        plt.ylabel('Principal Component 2')
        plt.legend()
        plt.grid(True)
        
        # Save the plot to the final_datasets directory
        plot_filename = f'{dataset_name}_{split}_pca_selection.png'
        plt.savefig(os.path.join(final_datasets_dir, plot_filename))
        plt.close()
        print(f"Plot saved to '{plot_filename}'")
        
    # --- Start of Addition ---
    # After processing all datasets for a split, print the split indices
    print(f"\n--- {split.upper()} DATASET SPLITS ---")
    print(f"{split.upper()}_DATASET_SPLITS = {{")
    for name, (start, end) in split_indices.items():
        print(f"    '{name}': ({start}, {end}),")
    print("}")
    # --- End of Addition ---

    # After processing all datasets for a split, save the combined JSON file
    if final_selected_list_for_split:
        output_filename = f'final_selected_{split}_data_{len(final_selected_list_for_split)}.json'
        output_path = os.path.join(final_datasets_dir, output_filename)
        write_json(final_selected_list_for_split, output_path)
        print(f"\n✅ Successfully created combined '{split}' dataset with {len(final_selected_list_for_split)} samples.")
        print(f"   Saved to: {output_path}")

print("\nAll splits processed successfully!")

