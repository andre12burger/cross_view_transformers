#!/bin/bash

# Script para rodar a visualização e inferência do CVT dentro do container Docker

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"
INDOOR_SOURCE="/mnt/53cbd82b-cb4d-4d12-af28-db5560fa258d/datasets/BEVLOG/finetunning"

# Verificar se a imagem existe
if [[ "$(docker images -q cvt-rtx5090:latest 2> /dev/null)" == "" ]]; then
    echo "❌ Imagem cvt-rtx5090:latest não encontrada!"
    exit 1
fi

echo "=== Iniciando visualização e inferência no Container Docker ==="
echo ""

docker run --rm \
    --gpus all \
    --shm-size=16g \
    -w /workspace \
    -v "$SCRIPT_DIR:/workspace" \
    -v "$SCRIPT_DIR/logs:/workspace/logs" \
    -v "$SCRIPT_DIR/outputs:/workspace/outputs" \
    -v "$SCRIPT_DIR/.cache:/root/.cache" \
    -v "/mnt:/mnt:ro" \
    -v "$INDOOR_SOURCE:/workspace/datasets/indoor_consolidated:ro" \
    -e WANDB_API_KEY="c7ff04049d5cd781e688f17ab60ada654f9323e3" \
    -e PYTHONPATH=/workspace \
    cvt-rtx5090:latest \
    bash -c '
        echo "=== Configurando ambiente e dependências ===" && \
        pip install -e . -q && \
        pip install easydict -q && \
        echo "" && \
        echo "=== Executando infer_cvt_map.py ===" && \
        python infer_cvt_map.py
    '

echo ""
echo "=== Processo concluído com sucesso! ==="