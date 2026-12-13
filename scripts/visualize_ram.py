import matplotlib.pyplot as plt
import re
import argparse
import os

def parse_ram_file(filepath):
    epochs = []
    vram_usage = []
    
    with open(filepath, 'r') as f:
        for line in f:
            # Match pattern: Epoch 1: VRAM 3669.93359375 MiB
            match = re.search(r'Epoch (\d+): VRAM ([\d.]+) MiB', line)
            if match:
                epochs.append(int(match.group(1)))
                vram_usage.append(float(match.group(2)))
                
    return epochs, vram_usage

def plot_ram(filepath, output_path=None):
    epochs, vram_usage = parse_ram_file(filepath)
    
    if not epochs:
        print(f"No valid data found in {filepath}")
        return
        
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, vram_usage, label='VRAM Usage (MiB)', marker='o', markersize=4, color='orange')
    
    plt.title(f'VRAM Usage Plot for {os.path.basename(filepath)}')
    plt.xlabel('Epoch')
    plt.ylabel('VRAM (MiB)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    if output_path is None:
        filename, _ = os.path.splitext(filepath)
        output_path = f"{filename}_plot.png"
        
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize VRAM usage from a log file.')
    parser.add_argument('filepath', type=str, help='Path to the RAM log file (e.g., RAM_UTAE.txt)')
    parser.add_argument('--output', '-o', type=str, help='Path to save the output plot (optional)')
    
    args = parser.parse_args()
    plot_ram(args.filepath, args.output)
