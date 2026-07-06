#!/bin/bash
set -e

# ONDE OS DADOS ESTÃO NO SEU PC
DATA_ROOT="/mnt/53cbd82b-cb4d-4d12-af28-db5560fa258d/datasets/indoor"
# ONDE O SCRIPT VAI ORGANIZAR OS DADOS (DEVE SER A PASTA MAPEADA PELO DOCKER)
WORK_DIR="/home/bevlog-2/BEVLOG/BEVLOG_benchmark/models/cross_view_transformers/datasets/indoor_consolidated"

echo "🧹 Limpando..."
rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR/splits"

echo "📄 Copiando JSON..."
cp "$DATA_ROOT/matrizes_finais_bev.json" "$WORK_DIR/"

echo "🔗 Criando atalhos para os records atualizados..."
python3 -c "
from pathlib import Path
import os
import shutil

data_root = Path('$DATA_ROOT')
work_dir = Path('$WORK_DIR')

for record_dir in sorted([p for p in data_root.glob('*record_*') if p.is_dir()]):
	target = work_dir / record_dir.name
	if target.is_symlink() or target.exists():
		if target.is_symlink() or target.is_file():
			target.unlink()
		else:
			shutil.rmtree(target)
	os.symlink(record_dir, target)
	print(f'linked {record_dir} -> {target}')
"

# O DOCKER PRECISA DE ARQUIVOS DE SPLIT (train.txt, val.txt)
# Vamos extrair os timestamps do JSON e criar os arquivos de split
python3 -c "
import json
data = json.load(open('$DATA_ROOT/matrizes_finais_bev.json'))
timestamps = [str(item['timestamp']) for item in data]
with open('$WORK_DIR/splits/train.txt', 'w') as f: f.write('\n'.join(timestamps))
with open('$WORK_DIR/splits/val.txt', 'w') as f: f.write('\n'.join(timestamps))
with open('$WORK_DIR/splits/test.txt', 'w') as f: f.write('\n'.join(timestamps))
"
echo "✅ Estrutura criada em $WORK_DIR"