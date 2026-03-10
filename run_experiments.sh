#!/bin/bash
source venv/bin/activate
echo "model_type,seq_len,peak_memory_mb,ttft_sec,throughput_tps" > results.csv
for model in llama rwkv; do
    if [ "$model" = "llama" ]; then
        path="models/qwen2.5-3b-instruct-q4_k_m.gguf"
    else
        path="models/rwkv7-2.9b-Q5_1.bin"
    fi
    for seq in 1000 4000 8000; do
        python benchmark.py --model_type $model --model_path $path --seq_len $seq
    done
done
