import os
import torch
import warnings
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_dataset
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.prompt import Prompt
from rouge_score import rouge_scorer


warnings.filterwarnings("ignore", message="The sentencepiece tokenizer that you are converting to a fast tokenizer uses the byte fallback option which is not implemented in the fast tokenizers.")


# ‼ sure this path is added.
BASE_OUTPUT_DIR = "curriculum_models/251012_0911"

CONFIG = {
    "base_model_path": "Qwen/Qwen1.5-0.5B-Chat",
    "model_paths": {
        "baseline": os.path.join(BASE_OUTPUT_DIR, "baseline", "final_model"),
        "linear": os.path.join(BASE_OUTPUT_DIR, "curriculum_linear", "final_model"),
        "root": os.path.join(BASE_OUTPUT_DIR, "curriculum_root", "final_model"),
    },
    "data_path": "./data/final_selected_val_data_1747.json",
    "num_samples": 3,
    "max_new_tokens": 256
}


console = Console()

MODEL_ORDER = ["base_model", "baseline", "linear", "root"]


def load_model_and_tokenizer(base_model_path, adapter_path=None):
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True, padding_side="right")
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    quantization_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base_model_path, quantization_config=quantization_config, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto")
    if adapter_path:
        if not os.path.exists(adapter_path):
            console.print(f"[bold red]Error: Adapter path not found: {adapter_path}[/bold red]"); return None, None
        model = PeftModel.from_pretrained(model, adapter_path)
    return model, tokenizer

def generate_output(model, tokenizer, instruction):
    prompt = f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=CONFIG["max_new_tokens"], pad_token_id=tokenizer.eos_token_id, do_sample=True, temperature=0.7, top_p=0.9)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("<|im_start|>assistant\n")[-1].strip()

def calculate_rouge_l(prediction, reference):
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    return scorer.score(reference, prediction)['rougeL'].fmeasure

def run_automated_demo(models, demo_samples):
    """Runs the demo on the first 3 samples from the dataset."""
    console.rule("[bold cyan] Starting Automated Demo[/bold cyan]", style="cyan")
    for i, sample in enumerate(demo_samples):
        instruction, actual_output = sample['instruct'], sample['output']
        console.print(Panel(Text(instruction, justify="left"), title=f"[bold] Sample #{i+1} - Instruction[/bold]", border_style="magenta"))
        console.print(Panel(Text(actual_output, justify="left"), title="[bold] Actual Output (Ground Truth)[/bold]", border_style="green"))
        
        results_table = Table(title=f"Model Predictions for Sample #{i+1}", show_header=True, header_style="bold magenta")
        results_table.add_column("Model Name", style="dim cyan", width=15)
        results_table.add_column("Predicted Output", width=80)
        results_table.add_column("ROUGE-L Score", justify="right", style="bold yellow")

        for model_name in MODEL_ORDER:
            if model_name not in models: continue
            console.print(f"   -> Generating with [bold]{model_name}[/bold]...", style="italic blue")
            model, tokenizer = models[model_name]
            predicted_output = generate_output(model, tokenizer, instruction)
            score = calculate_rouge_l(predicted_output, actual_output)
            results_table.add_row(model_name.replace("_", " ").capitalize(), predicted_output, f"{score:.4f}")
        
        console.print(results_table)
        console.print("\n" + "─"*120 + "\n")

def run_manual_chat(models):
    """Allows the user to enter instructions manually."""
    console.rule("[bold cyan] Starting Manual Chat[/bold cyan]", style="cyan")
    console.print("Enter your instruction below. Type [bold]'quit'[/bold] or [bold]'exit'[/bold] to end the session.", style="yellow")
    
    while True:
        instruction = Prompt.ask("\n[bold]Your Instruction[/bold]")
        if instruction.lower() in ["quit", "exit"]:
            break
            
        results_table = Table(title="Model Responses", show_header=True, header_style="bold magenta")
        results_table.add_column("Model Name", style="dim cyan", width=15)
        results_table.add_column("Predicted Output", width=100)

        for model_name in MODEL_ORDER:
            if model_name not in models: continue
            console.print(f"   -> Generating with [bold]{model_name}[/bold]...", style="italic blue")
            model, tokenizer = models[model_name]
            predicted_output = generate_output(model, tokenizer, instruction)
            results_table.add_row(model_name.replace("_", " ").capitalize(), predicted_output)
        
        console.print(results_table)


def main():
    """Main function to load models and start the demo."""
    console.rule("[bold cyan] Mental Health LLM Demo[/bold cyan]", style="cyan")
    if "YOUR_DATETIME_FOLDER_HERE" in CONFIG["model_paths"]["baseline"]:
        console.print("[bold red] ERROR: Please update the `BASE_OUTPUT_DIR` variable at the top of the script![/bold red]")
        return

    # --- 1. Load Data ---
    console.print(f"\n[INFO] Loading data from '{CONFIG['data_path']}'...", style="yellow")
    try:
        dataset = load_dataset("json", data_files=CONFIG['data_path'])['train']
        demo_samples = dataset.select(range(CONFIG['num_samples']))
    except Exception as e:
        console.print(f"[bold red]Error loading dataset: {e}[/bold red]"); return
        
    # --- 2. Load Models ---
    console.print("\n[INFO] Loading all required models. This may take a few minutes...", style="yellow")
    models = {}
    for name, path in {"base_model": CONFIG["base_model_path"], **CONFIG["model_paths"]}.items():
        console.print(f"  -> Loading [bold]{name}[/bold]...", style="blue")
        adapter_path = path if name != "base_model" else None
        base_path = CONFIG["base_model_path"]
        model, tokenizer = load_model_and_tokenizer(base_path, adapter_path=adapter_path)
        if model:
            models[name] = (model, tokenizer)
            console.print(f"     Model '{name}' loaded.", style="green")

    if len(models) < len(MODEL_ORDER):
        console.print("[bold red]\nNot all models were loaded. Please check the `BASE_OUTPUT_DIR` path.[/bold red]"); return

    console.print("\n" + "="*60)
    console.print("[bold]Choose a demo mode:[/bold]")
    console.print("  [1] Automated Demo (3 examples)")
    console.print("  [2] Manual Chat")
    
    choice = Prompt.ask(
        "\nEnter your choice",
        choices=["1", "2"],
        default="1"
    )
    console.print("="*60 + "\n")

    if choice == "1":
        run_automated_demo(models, demo_samples)
    elif choice == "2":
        run_manual_chat(models)

    console.rule("[bold green] Demo Complete![/bold green]", style="green")

if __name__ == "__main__":
    main()