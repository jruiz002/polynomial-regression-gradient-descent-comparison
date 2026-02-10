
import matplotlib.pyplot as plt
import numpy as np

def plot_convergence(results_dict, filename="convergence_plot.png"):
    plt.figure(figsize=(10, 6))
    
    colors = ['r', 'g', 'b']
    styles = ['-', '--', '-.']
    
    for i, (name, history) in enumerate(results_dict.items()):
        if not history:
            print(f"No history for {name}")
            continue
            
        times, losses = zip(*history)
        
        # Plot
        c = colors[i % len(colors)]
        s = styles[i % len(styles)]
        plt.plot(times, losses, color=c, linestyle=s, label=name, linewidth=2, alpha=0.8)

    plt.xlabel("Time (Seconds)")
    plt.ylabel("Loss (MSE)")
    plt.title("Convergence Comparison: Loss vs Time")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    print(f"Saving plot to {filename}")
    plt.savefig(filename, dpi=300)
    plt.close()
