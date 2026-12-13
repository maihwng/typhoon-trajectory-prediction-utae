import matplotlib.pyplot as plt
import re
import argparse
import os

def parse_log_file(filepath):
    epochs = []
    train_losses = []
    valid_losses = []
    
    with open(filepath, 'r') as f:
        for line in f:
            # Match pattern: Epoch 1:Train Loss: 1.8015, Valid Loss: 1.3533
            match = re.search(r'Epoch (\d+):Train Loss: ([\d.]+), Valid Loss: ([\d.]+)', line)
            if match:
                epochs.append(int(match.group(1)))
                train_losses.append(float(match.group(2)))
                valid_losses.append(float(match.group(3)))
                
    return epochs, train_losses, valid_losses

def plot_losses(filepath, output_path=None):
    epochs, train_losses, valid_losses = parse_log_file(filepath)
    
    if not epochs:
        print(f"No valid data found in {filepath}")
        return
        
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Train Loss', marker='o', markersize=4)
    plt.plot(epochs, valid_losses, label='Valid Loss', marker='s', markersize=4)
    
    plt.title(f'Loss Plot for {os.path.basename(filepath)}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    if output_path is None:
        filename, _ = os.path.splitext(filepath)
        output_path = f"{filename}_loss_plot.png"
        
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize training and validation loss from a log file.')
    parser.add_argument('filepath', type=str, help='Path to the log file (e.g., UTAE.txt)')
    parser.add_argument('--output', '-o', type=str, help='Path to save the output plot (optional)')
    
    args = parser.parse_args()
    plot_losses(args.filepath, args.output)
