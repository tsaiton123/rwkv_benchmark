import pandas as pd
import matplotlib.pyplot as plt
import os

def generate_report():
    if not os.path.exists('results.csv'):
        print("results.csv not found.")
        return
    
    df = pd.read_csv('results.csv')
    
    # Sort just in case
    df = df.sort_values(by=['model_type', 'seq_len'])
    
    print("\n--- Benchmark Overview ---")
    print(df.to_string(index=False))
    
    # Plotting Output Directory
    os.makedirs('plots', exist_ok=True)
    
    models = df['model_type'].unique()
    
    # Plot 1: Peak Memory vs Seq Len
    plt.figure(figsize=(8, 5))
    for m in models:
        sub_df = df[df['model_type'] == m]
        plt.plot(sub_df['seq_len'], sub_df['peak_memory_mb'], marker='o', label=f"{m} (Memory)")
    
    plt.title('Peak Inference Memory vs Sequence Length')
    plt.xlabel('Sequence Length (tokens)')
    plt.ylabel('Peak Memory (MB)')
    plt.grid(True)
    plt.legend()
    plt.savefig('plots/memory_vs_seqlen.png', dpi=150)
    plt.close()
    
    # Plot 2: Time-to-First-Token vs Seq Len
    plt.figure(figsize=(8, 5))
    for m in models:
        sub_df = df[df['model_type'] == m]
        plt.plot(sub_df['seq_len'], sub_df['ttft_sec'], marker='o', label=f"{m} (TTFT)")
        
    plt.title('Time-to-First-Token (TTFT) vs Sequence Length')
    plt.xlabel('Sequence Length (tokens)')
    plt.ylabel('TTFT (seconds)')
    plt.grid(True)
    plt.legend()
    plt.savefig('plots/ttft_vs_seqlen.png', dpi=150)
    plt.close()
    
    # Plot 3: Throughput vs Seq Len
    plt.figure(figsize=(8, 5))
    for m in models:
        sub_df = df[df['model_type'] == m]
        plt.plot(sub_df['seq_len'], sub_df['throughput_tps'], marker='o', label=f"{m} (Throughput)")
        
    plt.title('Inference Throughput vs Sequence Length')
    plt.xlabel('Sequence Length (tokens)')
    plt.ylabel('Throughput (tokens/sec)')
    plt.grid(True)
    plt.legend()
    plt.savefig('plots/throughput_vs_seqlen.png', dpi=150)
    plt.close()

    print("\nPlots saved to plots/ directory:")
    print("- plots/memory_vs_seqlen.png")
    print("- plots/ttft_vs_seqlen.png")
    print("- plots/throughput_vs_seqlen.png")

if __name__ == '__main__':
    generate_report()
