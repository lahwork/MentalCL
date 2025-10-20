# Curriculum Learning for Mental Health LLM Fine-tuning

A novel approach to fine-tuning large language models for mental health applications using curriculum learning strategies with LoRA (Low-Rank Adaptation). This project explores how different pacing functions—baseline, linear, and root-based—affect model performance when learning from mental health conversation data.

## Overview

This project builds upon concepts from mental health language model research, introducing curriculum learning techniques to improve training efficiency and model quality. By strategically ordering training examples from simple to complex, we aim to achieve better convergence and more robust mental health conversation capabilities.

## Key Features

- **Multiple Curriculum Strategies**: Implements baseline, linear, and root-based pacing functions
- **LoRA Fine-tuning**: Efficient parameter updates using Low-Rank Adaptation
- **Data Selection Pipeline**: Perplexity-based and k-center greedy sampling methods
- **Comprehensive Evaluation**: Automated evaluation suite for model comparison
- **Interactive Demo**: Chat interface for testing trained models

## Installation

### Prerequisites

```bash
pip install -r requirements.txt
```

### Setup LLaMA-Factory

1. Clone LLaMA-Factory into your project directory:
   ```bash
   git clone https://github.com/hiyouga/LLaMA-Factory.git
   ```

2. Copy the project files into the appropriate LLaMA-Factory directories

3. Install LLaMA-Factory CLI following the [official instructions](https://github.com/hiyouga/LLaMA-Factory/tree/main)

## Usage

### 1. Dataset Preparation (Optional)

If you want to recreate the datasets from scratch:

```bash
cd data_selection
python perplexity.py
python k_center_greedy.py
```

**Note**: Pre-processed datasets are already available in `LLaMA-Factory/data/`

### 2. Training

Train all three curriculum variants (baseline, linear, root):

```bash
python curriculum_learning.py
```

Models will be saved to:
```
curriculum_models/{timestamp}/{pacing_model_name}/final_model/
```

### 3. Visualization

Generate training and validation plots:

```bash
python plot_generator.py
```

This creates visualizations from the saved training logs.

### 4. Evaluation

Run the evaluation suite:

```bash
python run_evaluations.py
```

**Important**: Update the directory paths in `run_evaluations.py` to point to your timestamped model folders before running. Follow the prompts to complete the evaluation process.

### 5. Interactive Demo

Test your trained models with a chat interface:

```bash
python DEMO.py
```

## Project Structure

```
.
├── curriculum_learning.py      # Main training script
├── plot_generator.py          # Visualization generation
├── run_evaluations.py         # Evaluation suite
├── DEMO.py                    # Interactive chat demo
├── data_selection/            # Dataset creation scripts
│   ├── perplexity.py
│   └── k_center_greedy.py
├── curriculum_models/         # Saved model outputs
│   └── {timestamp}/
│       ├── baseline/
│       ├── linear/
│       └── root/
└── LLaMA-Factory/            # LLaMA-Factory integration
    └── data/                 # Pre-processed datasets
```

## Results

Results from evaluation runs will be generated after completing the evaluation pipeline. Compare performance across different curriculum strategies to understand the impact of pacing functions on model quality.

## Acknowledgments

Inspired by [MentalQLM](https://github.com/tortorish/MentalQLM/tree/main) - adapted with curriculum learning enhancements for improved training dynamics.

---

**Note**: This is a research project. Models trained for mental health applications should be thoroughly evaluated and validated before any real-world deployment.