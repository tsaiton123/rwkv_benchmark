# ECE 226 Final Project: RWKV vs. Transformer Benchmarking Report

This report summarizes the experimental benchmarking of the RWKV-7-2.9B model against a traditional Transformer baseline (Qwen2.5-3B) on an Apple Silicon M4 Pro device. The goal was to empirical validate the theoretical claims of the non-Transformer architecture, particularly its linear complexity $O(N)$ and constant memory footprint $O(1)$ compared to the quadratic complexity of traditional attention mechanisms.

## 1. Experimental Setup

- **Hardware:** MacBook Pro (Apple M4 Pro chip, 24GB Unified Memory)
- **Frameworks:**
  - `llama.cpp` (Metal-accelerated backend)
  - [rwkv.cpp](file:///Users/tsaiyuntong/Documents/homeworks/ece226/final_rwkv/rwkv.cpp/rwkv.cpp) (Metal-accelerated backend via `ggml`)
- **Models Evaluated:**
  - `Qwen2.5-3B-Instruct` (Quantized to Q4_K_M)
  - `RWKV-x070-World-2.9B` (Quantized to Q5_1)
- **Evaluation Points:** Sequence lengths of 1,000, 4,000, and 8,000 tokens.
- **Metrics Tracked:** Peak Memory Inference Footprint, Time-to-First-Token (TTFT), and Token Generation Throughput (tokens/sec).

## 2. Benchmark Results & Analysis

### Finding 1: Constant Memory Footprint $O(1)$

![Memory vs Sequence Length](plots/memory_vs_seqlen.png)

> [!NOTE]
> The most striking difference between the two architectures was observed in the memory scaling logic along the sequence dimension.

**Transformer (LLaMA/Qwen2.5):** 
Memory consumption scales strictly linearly with sequence length because of the Key-Value (KV) cache. At 1K context, it uses ~2.4GB, but at an 8K context, memory inflates to ~3.85GB. Even for a small 3B model, generating thousands of tokens causes dynamic memory overhead.

**RWKV:**
RWKV demonstrates an incredibly flat $O(1)$ constant memory utilization. Irrespective of processing 1k, 4k, or 8k tokens, the memory state never expanded past ~3.1GB (it fluctuated mildly between 3.09GB and 3.12GB). This is because RWKV compresses all past context into its recurrent hidden state vector, rather than caching individual tokens. This makes RWKV a vastly superior architecture for infinitely long-context use cases on explicitly constrained edge devices.

### Finding 2: Consistent Sustained Throughput

![Throughput vs Sequence Length](plots/throughput_vs_seqlen.png)

> [!TIP]
> Token throughput directly dictates the UX of a local chatbot application on a device.

**Transformer:**
Inference throughput degrades meaningfully as the context window grows. At a smaller 1k scale it output an impressive 77.7 tokens/sec on the M4. However, as the 8k length was saturated, this halved to ~38.5 tokens/sec due to the increasing compute load involved with querying the massive KV cache per active generation step ($O(N)$ lookup cost per token).

**RWKV:**
The token generation rate for RWKV showed little-to-no reliance on sequence length, churning at ~40 tokens/sec indiscriminately. Processing limits were strictly bound by the model bounds and not the extent of past contextual dependencies. Because computing the next token state incorporates fixed-size arithmetic matrix evaluation over the hidden state, it's immune to context-length throughput degradation.

### Finding 3: Time-to-First-Token (TTFT) and Implementation Bottlenecks

![TTFT vs Sequence Length](plots/ttft_vs_seqlen.png)

> [!WARNING]
> While RWKV shines in sustained generation and memory consistency, we highlighted a significant limitation in its initial prompt ingestion speeds, mostly driven by framework implementation deficits in [rwkv.cpp](file:///Users/tsaiyuntong/Documents/homeworks/ece226/final_rwkv/rwkv.cpp/rwkv.cpp).

**Transformer:**
Prompt ingestion (TTFT) proved significantly faster out of the box. Processing 8k tokens took only ~44 seconds. This is because standard attention mechanisms can process all tokens in parallel using highly-optimized GPU algorithms (like Metal Flash Attention kernels embedded into `llama.cpp`).

**RWKV:**
RWKV exhibited painfully slow TTFT, clocking in at ~152 seconds for the 8k context length. This theoretically scales at a true $O(N)$ linear rate because RNN-like structures must evaluate sequence vectors in strict causal order sequentially—whereas transformers can parallelize prompt ingestion into matrix multiplications.

**The "Metal" Bottleneck:**
Furthermore, the benchmark revealed poor ecosystem optimization for RWKV on Apple Silicon. While the `ggml` library in `llama.cpp` supports offloading almost all Transformer operations directly into the Apple neural engine / Metal pipeline, [rwkv.cpp](file:///Users/tsaiyuntong/Documents/homeworks/ece226/final_rwkv/rwkv.cpp/rwkv.cpp) only possesses custom-written hardware accelerations for basic `ggml_mul_mat` (matrix operations). Therefore, RWKV prompt ingestion bounces heavily between CPU bounds and partial GPU calls natively unoptimized for maximum execution bandwidth, ballooning its TTFT metric drastically beyond conventional limits on this platform.

## 3. Conclusions

The experiment successfully verified the key architectural claims of RWKV. It possesses an empirical constant memory footprint and non-degrading generation throughput, unlocking the potential to support continuous context applications on edge constraints.

However, to truly beat out Transformers like Qwen2.5 on Apple Silicon platforms in practical UX (specifically prompt loading), current frameworks drastically require deeper unified GPU optimizations (such as `wkv_op` custom kernel offloading for Apple's Metal backend to eliminate sequence bottleneck processing delays).

## 4. How to Run

To reproduce this benchmarking suite on an Apple Silicon device, follow these steps:

1. **Set up the environment:**
   Initialize the Python virtual environment, download the GGUF models, and compile `llama.cpp` and `rwkv.cpp`.
   ```bash
   bash setup_env.sh
   ```

2. **Run the experiments:**
   Execute the benchmark script across all models and sequence lengths. The results will be appended to `results.csv`.
   ```bash
   bash run_experiments.sh
   ```

3. **Generate the plots:**
   Visualize the collected metrics by running the report generator, which outputs images to the `plots/` directory.
   ```bash
   python3 generate_report.py
   ```
