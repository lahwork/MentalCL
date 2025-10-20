import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

def plot_loss_curves(train_losses, val_losses, stage_boundaries, title, save_path):
    """
    Plots training and validation loss curves from trainer history.
    - For curriculum learning, it uses different colors for each stage.
    - For baseline, it plots a single continuous curve.
    """
    if not train_losses and not val_losses:
        print("No loss data to plot.")
        return

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(15, 7))

    # Convert to DataFrame, sort, and remove duplicates
    train_df = pd.DataFrame(train_losses).sort_values(by='step').drop_duplicates(subset='step', keep='first')
    val_df = pd.DataFrame(val_losses).sort_values(by='step').drop_duplicates(subset='step', keep='first')

    # --- Plotting Logic ---
    # Case 1: Baseline training (no stages)
    if not stage_boundaries:
        if not train_df.empty:
            ax.plot(train_df['step'], train_df['loss'], label='Training Loss', color='royalblue', alpha=0.8)
        if not val_df.empty:
            ax.plot(val_df['step'], val_df['loss'], label='Validation Loss', color='darkorange', marker='.', linestyle='--', markersize=4)
        ax.legend(loc='upper right')

    # Case 2: Curriculum training (with stages)
    else:
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        # Add the final step to the boundaries to ensure the last stage is plotted
        max_step = 0
        if not train_df.empty: max_step = max(max_step, train_df['step'].max())
        if not val_df.empty: max_step = max(max_step, val_df['step'].max())
        
        all_plot_boundaries = sorted(list(set(stage_boundaries)))
        if not all_plot_boundaries or max_step > all_plot_boundaries[-1]:
             all_plot_boundaries.append(max_step)


        last_boundary = 0
        for i, boundary in enumerate(all_plot_boundaries):
            if boundary <= last_boundary: continue
            
            color = colors[i % len(colors)]
            
            # Plot training loss for the current stage
            stage_train_df = train_df[(train_df['step'] > last_boundary) & (train_df['step'] <= boundary)]
            if not stage_train_df.empty:
                ax.plot(stage_train_df['step'], stage_train_df['loss'], alpha=0.8, color=color, linestyle='-')

            # Plot validation loss for the current stage
            stage_val_df = val_df[(val_df['step'] > last_boundary) & (val_df['step'] <= boundary)]
            if not stage_val_df.empty:
                ax.plot(stage_val_df['step'], stage_val_df['loss'], alpha=0.8, color=color, linestyle=':')

            # Draw vertical line for actual stage transitions
            if boundary in stage_boundaries and boundary != max_step:
                ax.axvline(x=boundary, color='grey', linestyle='--', linewidth=1.5, alpha=0.7)
                y_pos = ax.get_ylim()[1] * 0.95
                ax.text(boundary * 1.01, y_pos, f' Stage {i+2} ', rotation=90, verticalalignment='top', backgroundcolor='white', fontsize=9)
            
            last_boundary = boundary
            
        # Create custom legend for curriculum plot
        legend_elements = [
            Line2D([0], [0], color='black', lw=2, linestyle='-', label='Train Loss'),
            Line2D([0], [0], color='black', lw=2, linestyle=':', label='Validation Loss')
        ]
        ax.legend(handles=legend_elements, loc='upper right')

    # --- Final Plot Formatting ---
    ax.set_xlabel('Global Training Steps', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=10)
    
    # Safely set y-axis limit
    min_loss_val = float('inf')
    if not train_df.empty: min_loss_val = min(min_loss_val, train_df['loss'].min())
    if not val_df.empty: min_loss_val = min(min_loss_val, val_df['loss'].min())
    if min_loss_val != float('inf'):
        ax.set_ylim(bottom=min_loss_val * 0.9)
    else:
        ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Loss curve saved to {save_path}")
