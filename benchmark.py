import argparse
import time
import os
import sys
import psutil
import multiprocessing
import csv
from transformers import AutoTokenizer
import torch

# We no longer rely on torch for timing to avoid "not compiled with CUDA" errors.
# Instead, we force a sync by reading the output logits.

sys.path.append(os.path.join(os.path.dirname(__file__), 'rwkv.cpp', 'python'))

def create_prompt_and_target_length(tokenizer, num_input_tokens, num_output_tokens=64):
    base = "The quick brown fox jumps over the lazy dog. "
    enc = tokenizer.encode(base, add_special_tokens=False)
    repeat = (num_input_tokens // len(enc)) + 1
    long_text = (base * repeat).strip()
    inputs = tokenizer(
        long_text,
        return_tensors="pt",
        truncation=True,
        max_length=num_input_tokens
    )
    return inputs, num_output_tokens

def worker_llama(model_path, seq_len, result_queue):
    try:
        from llama_cpp import Llama
        import numpy as np

        # Load tokenizer for prompt generation
        # Qwen2.5-3B-Instruct uses Qwen2 tokenizer
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", trust_remote_code=True)
        inputs, num_output_tokens = create_prompt_and_target_length(tokenizer, seq_len)
        prompt_tokens = inputs['input_ids'][0].tolist()
        print(f"  Input tokens: {len(prompt_tokens)}")
        print(f"  Output tokens to generate: {num_output_tokens}")

        # n_gpu_layers=-1 offloads everything to GPU
        llm = Llama(model_path=model_path, n_ctx=seq_len + num_output_tokens + 64, n_batch=seq_len, n_gpu_layers=-1, verbose=False)
        
        # --- WARMUP LOOP (10 CYCLES) ---
        print("  Warming up Llama...")
        for _ in range(10):
            llm.eval(prompt_tokens[:min(seq_len, 32)]) 
            llm.reset()

        # --- TTFT MEASUREMENT ---
        # 1. Start timer
        start = time.perf_counter()
        
        # 2. Run Prefill
        llm.eval(prompt_tokens)
        
        # 3. FORCE SYNC: Accessing the score buffer forces CPU to wait for GPU completion
        _ = llm._scores[0] 
        ttft_sec = time.perf_counter() - start

        # --- THROUGHPUT MEASUREMENT ---
        gen_start = time.perf_counter()
        last_token = int(np.argmax(llm._scores))
        
        for _ in range(num_output_tokens):
            llm.eval([last_token])
            # Force sync on every step for accurate per-token measurement
            _ = llm._scores[0]
            last_token = int(np.argmax(llm._scores))
            
        gen_time_sec = time.perf_counter() - gen_start
        throughput = num_output_tokens / gen_time_sec if gen_time_sec > 0 else 0

        result_queue.put({'ok': True, 'ttft': ttft_sec, 'throughput': throughput})

    except Exception as e:
        import traceback
        result_queue.put({'ok': False, 'error': f"{str(e)}\n{traceback.format_exc()}"})

def worker_rwkv(model_path, seq_len, result_queue):
    try:
        from rwkv_cpp import rwkv_cpp_shared_library, rwkv_cpp_model
        import numpy as np

        # Use a more compatible tokenizer for RWKV input generation
        # RWKV-7 World uses a custom tokenizer, but for benchmark input structure,
        # any compatible BPETokenizer or even a simpler one works for generating the prompt tokens.
        try:
            tokenizer = AutoTokenizer.from_pretrained("BlinkDL/rwkv-7-world", trust_remote_code=True)
        except Exception:
            # Fallback to a common tokenizer if the specific one fails to load
            tokenizer = AutoTokenizer.from_pretrained("gpt2")
        
        inputs, num_output_tokens = create_prompt_and_target_length(tokenizer, seq_len)
        prompt_tokens = inputs['input_ids'][0].tolist()
        print(f"  Input tokens: {len(prompt_tokens)}")
        print(f"  Output tokens to generate: {num_output_tokens}")

        library = rwkv_cpp_shared_library.load_rwkv_shared_library()
        model = rwkv_cpp_model.RWKVModel(library, model_path, gpu_layer_count=100)
        
        # --- WARMUP LOOP (10 CYCLES) ---
        print("  Warming up RWKV...")
        for _ in range(10):
            _, _ = model.eval_sequence_in_chunks(prompt_tokens[:min(seq_len, 32)], None, None, None, use_numpy=True)

        # --- TTFT MEASUREMENT ---
        start = time.perf_counter()
        
        logits, state = model.eval_sequence_in_chunks(prompt_tokens, None, None, None, use_numpy=True)
        
        # FORCE SYNC: Accessing the result forces the GPU-to-CPU transfer to complete
        _ = logits[0]
        ttft_sec = time.perf_counter() - start

        # --- THROUGHPUT MEASUREMENT ---
        gen_start = time.perf_counter()
        token = int(np.argmax(logits))
        for _ in range(num_output_tokens):
            logits, state = model.eval(token, state, state, logits, use_numpy=True)
            _ = logits[0] # Sync
            token = int(np.argmax(logits))
            
        gen_time_sec = time.perf_counter() - gen_start
        throughput = num_output_tokens / gen_time_sec if gen_time_sec > 0 else 0

        model.free()
        result_queue.put({'ok': True, 'ttft': ttft_sec, 'throughput': throughput})

    except Exception as e:
        import traceback
        result_queue.put({'ok': False, 'error': f"{str(e)}\n{traceback.format_exc()}"})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', choices=['llama', 'rwkv'], required=True)
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--seq_len', type=int, required=True)
    args = parser.parse_args()
    
    multiprocessing.set_start_method('spawn', force=True)
    queue = multiprocessing.Queue()
    target = worker_llama if args.model_type == 'llama' else worker_rwkv
    
    print(f"Starting {args.model_type} benchmark | Ctx: {args.seq_len} | Warmup: 10 cycles")
    p = multiprocessing.Process(target=target, args=(args.model_path, args.seq_len, queue))
    p.start()
    
    pid = p.pid
    peak_memory = 0
    try:
        process = psutil.Process(pid)
        while p.is_alive():
            try:
                rss_mb = process.memory_info().rss / (1024 * 1024)
                if rss_mb > peak_memory:
                    peak_memory = rss_mb
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            time.sleep(0.01)
    except psutil.NoSuchProcess:
        pass
        
    p.join()
    
    if not queue.empty():
        res = queue.get()
        if not res.get('ok', False):
            print(f"--- ERROR IN WORKER ---\n{res.get('error')}")
            return

        print(f"\n--- Results for {args.model_type} (seq_len={args.seq_len}) ---")
        print(f"Peak RSS Memory: {peak_memory:.2f} MB")
        print(f"TTFT (Wall Clock + Sync): {res['ttft']:.4f} sec")
        print(f"Throughput: {res['throughput']:.2f} tokens/sec")

        file_path = 'results.csv'
        write_header = not os.path.exists(file_path)
        with open(file_path, 'a', newline='') as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(['model_type', 'seq_len', 'peak_mem_mb', 'ttft_sec', 'tps'])
            writer.writerow([args.model_type, args.seq_len, f"{peak_memory:.2f}", f"{res['ttft']:.4f}", f"{res['throughput']:.2f}"])
    else:
        print("Worker process failed to return results. This usually means a Segfault or CUDA OOM.")

if __name__ == '__main__':
    main()