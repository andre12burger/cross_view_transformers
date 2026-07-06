#!/bin/bash

# Script para treinar usando Docker (imagem já deve estar construída)
# Se a imagem não existir, execute primeiro: ./build_docker.sh

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"
INDOOR_SOURCE="/mnt/53cbd82b-cb4d-4d12-af28-db5560fa258d/datasets/indoor"

# Verificar se a imagem existe
if [[ "$(docker images -q cvt-rtx5090:latest 2> /dev/null)" == "" ]]; then
    echo "❌ Imagem cvt-rtx5090:latest não encontrada!"
    echo ""
    echo "Execute primeiro: ./build_docker.sh"
    echo ""
    exit 1
fi

echo "=== Iniciando treinamento CVT ==="
echo ""

docker run --rm \
    --gpus all \
    --shm-size=16g \
    -w /workspace \
    -v "$SCRIPT_DIR:/workspace" \
    -v "$SCRIPT_DIR/logs:/workspace/logs" \
    -v "$SCRIPT_DIR/outputs:/workspace/outputs" \
    -v "$SCRIPT_DIR/.cache:/root/.cache" \
    -v "$INDOOR_SOURCE:$INDOOR_SOURCE:ro" \
    -v "/home/bevlog-2/BEVLOG/BEVLOG_benchmark/models/cross_view_transformers/datasets/indoor_consolidated:/workspace/datasets/indoor_consolidated:ro" \
    -e WANDB_API_KEY="c7ff04049d5cd781e688f17ab60ada654f9323e3" \
    -e PYTHONPATH=/workspace \
    cvt-rtx5090:latest \
    bash -c '
        echo "=== Instalando projeto (modo desenvolvimento) ===" && \
        pip install -e . && \
        echo "" && \
        echo "=== Verificando GPU ===" && \
        python -c "import torch; print(f\"PyTorch: {torch.__version__}\"); print(f\"CUDA: {torch.cuda.is_available()}\"); print(f\"GPU: {torch.cuda.get_device_name(0)}\"); print(f\"Compute: {torch.cuda.get_device_capability(0)}\")" && \
        echo "" && \
        echo "=== Iniciando treinamento ===" && \
        # Dentro do bash -c '...' no seu train_docker.sh
        python scripts/train.py \
            +experiment=cvt_indoor_vehicle \
            data.dataset_dir=/workspace/datasets/indoor_consolidated \
            data.labels_dir=/workspace/datasets/indoor_consolidated \
            loader.num_workers=0
    '

echo ""
echo "=== Treinamento concluído ==="