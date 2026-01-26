#!/usr/bin/env python3
"""
Script simples para fazer upload do modelo Cross View Transformer para o Hugging Face.
Este script assume que o repositório já existe.
"""

import os
import getpass
from huggingface_hub import HfApi, upload_file, login

def upload_model_simple(
    model_path: str,
    repo_id: str,
    token: str = None
):
    """
    Faz upload simples do modelo assumindo que o repositório já existe.

    Args:
        model_path: Caminho para o arquivo do modelo (.ckpt)
        repo_id: ID do repositório no formato 'username/repo_name'
        token: Token do Hugging Face
    """

    # Verificar se o arquivo existe
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Arquivo do modelo não encontrado: {model_path}")

    # Obter tamanho do arquivo
    file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
    print(f"Tamanho do arquivo: {file_size:.2f} MB")

    # Pedir token se não fornecido
    if not token:
        print("Por favor, forneça seu token do Hugging Face.")
        print("Você pode obter um token em: https://huggingface.co/settings/tokens")
        token = getpass.getpass("Token do Hugging Face: ")

    # Fazer login com o token
    try:
        login(token=token)
        print("Login realizado com sucesso!")
    except Exception as e:
        print(f"Erro no login: {e}")
        return

    try:
        # Fazer upload do arquivo
        print(f"Fazendo upload do modelo para {repo_id}...")
        upload_file(
            path_or_fileobj=model_path,
            path_in_repo=os.path.basename(model_path),
            repo_id=repo_id,
            token=token
        )
        print("✅ Upload realizado com sucesso!")

        # Gerar README se não existir
        readme_content = f"""---
language: en
tags:
- pytorch
- cross-view-transformer
- computer-vision
- autonomous-driving
- nuscenes
license: mit
---

# Cross View Transformer Model

Este é um modelo Cross View Transformer treinado no dataset NuScenes.

## Arquivos

- `model-v1.ckpt`: Checkpoint do modelo PyTorch Lightning treinado

## Como usar

```python
import torch
from cross_view_transformer.model.cvt import CrossViewTransformer

# Carregar o modelo
model = CrossViewTransformer.load_from_checkpoint("model-v1.ckpt")
model.eval()
```

## Dataset

Treinado no dataset NuScenes com dados de veículos e estradas.

## Treinamento

- Framework: PyTorch Lightning
- Dataset: NuScenes
- Tamanho do modelo: {file_size:.2f} MB
"""

        # Upload do README
        from huggingface_hub import upload_file as upload_text_file
        import io

        readme_file = io.BytesIO(readme_content.encode('utf-8'))
        upload_text_file(
            path_or_fileobj=readme_file,
            path_in_repo="README.md",
            repo_id=repo_id,
            token=token
        )
        print("✅ README.md criado e enviado!")

        print(f"🎉 Modelo disponível em: https://huggingface.co/{repo_id}")

    except Exception as e:
        print(f"❌ Erro durante o upload: {e}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Upload modelo para Hugging Face")
    parser.add_argument("--model_path", required=True, help="Caminho para o arquivo do modelo")
    parser.add_argument("--repo_id", required=True, help="ID do repositório (username/repo_name)")
    parser.add_argument("--token", help="Token do Hugging Face")

    args = parser.parse_args()

    upload_model_simple(
        model_path=args.model_path,
        repo_id=args.repo_id,
        token=args.token
    )