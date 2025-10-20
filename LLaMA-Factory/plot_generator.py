import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def create_plot(ax, main_df, title, baseline_df=None, boundaries=None):
    
    colors = {
        'train': '#00BFFF',        
        'val': '#FF4500',           
        'baseline_train': '#D3D3D3', 
        'baseline_val': '#A9A9A9',  
    }
    
    if baseline_df is not None:
        ax.plot(baseline_df['step'], baseline_df['train_loss'], 
                color=colors['baseline_train'], linestyle='-', linewidth=2, 
                alpha=0.8, label='Baseline Train (Ref.)')
        ax.plot(baseline_df['step'], baseline_df['eval_loss'], 
                color=colors['baseline_val'], linestyle=':', linewidth=2, 
                alpha=0.8, label='Baseline Val (Ref.)')

    ax.plot(main_df['step'], main_df['train_loss'], 
            color=colors['train'], linestyle='-', linewidth=2.5, 
            label='Train Loss')
    ax.plot(main_df['step'], main_df['eval_loss'], 
            color=colors['val'], linestyle=':', linewidth=2.5, marker='.', markersize=4,
            label='Validation Loss')

    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Global Training Steps', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax.tick_params(axis='both', which='major', labelsize=10)
    
    if boundaries:
        y_min, y_max = ax.get_ylim()
        for i, boundary in enumerate(boundaries):
            ax.axvline(x=boundary, color='grey', linestyle='--', linewidth=1.5, alpha=0.9)
            ax.text(boundary + 70, y_max * 0.95, f'Stage {i+2}', 
                    rotation=90, verticalalignment='top', fontsize=10, 
                    backgroundcolor='white', alpha=0.7)


def generate_plots(base_dir, experiments, stage_boundaries):
    
    base_path = Path(base_dir)
    plt.style.use('seaborn-v0_8-whitegrid')

    data = {}
    for exp_name in experiments:
        csv_path = base_path / f"{exp_name}" / "training_metrics.csv"
        if csv_path.exists():
            data[exp_name] = pd.read_csv(csv_path).dropna(subset=['train_loss', 'eval_loss'])
            print(f"Successfully loaded data for '{exp_name}'.")
        else:
            print(f"Warning: Could not find '{csv_path}'. Skipping.")
    
    if not data:
        print("No data loaded. Exiting.")
        return

    max_step = max(df['step'].max() for df in data.values()) if data else 0

    all_losses = []
    for df in data.values():
        all_losses.extend(df['train_loss'].dropna().tolist())
        all_losses.extend(df['eval_loss'].dropna().tolist())

    min_loss = min(all_losses) if all_losses else 0
    max_loss = max(all_losses) if all_losses else 1
    
    x_lim = (0, max_step * 1.05)
    
    y_range = max_loss - min_loss
    y_lim = (max(0, min_loss - 0.1 * y_range), max_loss + 0.1 * y_range)
    
    baseline_data = data.get('baseline')

    for name, df in data.items():
        fig, ax = plt.subplots(figsize=(18, 6))
        
        plot_title = f"Training & Validation Loss ({name.replace('_', ' ').title()})"
        
        is_curriculum = name != 'baseline'
        boundaries = stage_boundaries.get(name)
        
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)

        create_plot(ax, main_df=df, title=plot_title, 
                    baseline_df=baseline_data if is_curriculum else None,
                    boundaries=boundaries)
        
        output_path = base_path / name / f"{name}_loss_curve.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved plot to: {output_path}")

if __name__ == "__main__":

    MODEL_OUTPUTS_DIR = "curriculum_models/251020_0657" 
    EXPERIMENT_NAMES = ["baseline", "curriculum_linear", "curriculum_root"]
    

    STAGE_BOUNDARIES = {
        'curriculum_linear': [3120, 6240],
        'curriculum_root': [1040, 4160] 
    }
    
    generate_plots(MODEL_OUTPUTS_DIR, EXPERIMENT_NAMES, STAGE_BOUNDARIES)

