#!/bin/bash
set -e

echo "=== Environment Setup for ECE 226 Benchmarking ==="

# 1. Set up Python Environment
echo "Setting up Python virtual environment..."
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install "huggingface_hub[cli]" pandas matplotlib

# 2. Setup Models Directory
mkdir -p models
cd models

echo "Downloading Qwen2.5-3B-Instruct GGUF model..."
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='Qwen/Qwen2.5-3B-Instruct-GGUF', filename='qwen2.5-3b-instruct-q4_k_m.gguf', local_dir='.', local_dir_use_symlinks=False)"

echo "Downloading RWKV-7-2.9B GGUF model..."
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='Mungert/rwkv7-2.9B-world-GGUF', filename='rwkv7-2.9b-world-Q4_K_M.gguf', local_dir='.', local_dir_use_symlinks=False)" || \
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='shoumenchougou/RWKV7-G1d-2.9B-GGUF', filename='rwkv7-g1d-2.9b-Q4_K_M.gguf', local_dir='.', local_dir_use_symlinks=False)"

cd ..

# 3. Build llama.cpp
echo "Cloning and building llama.cpp (Metal is default on Mac)..."
if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggerganov/llama.cpp.git
fi
cd llama.cpp
cmake -B build
cmake --build build --config Release -j 10
cd ..

# 4. Build rwkv.cpp
echo "Cloning and building rwkv.cpp..."
if [ ! -d "rwkv.cpp" ]; then
    git clone https://github.com/saharNooby/rwkv.cpp.git
fi
cd rwkv.cpp
cmake -B build
cmake --build build --config Release -j 10
cd ..

echo "=== Setup Complete ==="
