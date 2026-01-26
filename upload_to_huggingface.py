#!/usr/bin/env python3
"""
Script para fazer upload do modelo Cross View Transformer treinado para o Hugging Face.
"""

import os
import getpass
from huggingface_hub import HfApi, upload_file, create_repo, login
import argparse

def upload_model_to_huggingface(
    model_path: str,
    repo_id: str,
    token: str = None,
    private: bool = False
):
    """
    Faz upload do modelo para o Hugging Face Hub.

    Args:
        model_path: Caminho para o arquivo do modelo (.ckpt)
        repo_id: ID do repositório no formato 'username/repo_name'
        token: Token do Hugging Face (opcional se já estiver logado)
        private: Se o repositório deve ser privado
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

    # Inicializar API
    api = HfApi()

    try:
        # Criar o repositório (se não existir)
        try:
            api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
            print(f"Repositório criado/verificado: {repo_id}")
        except Exception as e:
            print(f"Erro ao criar repositório: {e}")
            print("Tentando continuar com upload...")

        # Fazer upload do arquivo
        print(f"Fazendo upload do modelo para {repo_id}...")
        upload_file(
            path_or_fileobj=model_path,
            path_in_repo=os.path.basename(model_path),
            repo_id=repo_id,
            token=token
        )

        print("✅ Upload concluído com sucesso!")
        print(f"📁 Arquivo disponível em: https://huggingface.co/{repo_id}")

        # Criar README básico se não existir
        readme_content = f"""---
language: pt
tags:
- pytorch
- cross-view-transformer
- autonomous-driving
- nuscenes
- bev
- computer-vision
license: mit
---

# Cross View Transformer - Modelo Treinado

Este é um modelo Cross View Transformer treinado no dataset nuScenes para segmentação BEV (Bird's Eye View).

## Modelo

- **Arquivo**: {os.path.basename(model_path)}
- **Framework**: PyTorch Lightning
- **Dataset**: nuScenes
- **Épocas**: 30
- **Tamanho**: {file_size:.2f} MB

## Como usar

```python
import torch
from cross_view_transformer.model.model_module import CrossViewTransformerModule

# Carregar o modelo
model = CrossViewTransformerModule.load_from_checkpoint("{os.path.basename(model_path)}")
model.eval()

# Fazer inferência...
```

## Treinamento

O modelo foi treinado com as seguintes configurações:
- Backbone: EfficientNet-B4
- Otimizações para RTX 5090 (Tensor Core)
- PyTorch Lightning 2.0
- Weights & Biases para tracking

## Referências

- Repositório original: https://github.com/bradyz/cross_view_transformers
- Fork com melhorias: https://github.com/andre12burger/cross_view_transformers
"""

        # Tentar fazer upload do README
        try:
            with open("README_HF.md", "w", encoding="utf-8") as f:
                f.write(readme_content)

            upload_file(
                path_or_fileobj="README_HF.md",
                path_in_repo="README.md",
                repo_id=repo_id,
                token=token
            )
            print("📄 README criado e enviado!")

            # Limpar arquivo temporário
            os.remove("README_HF.md")

        except Exception as e:
            print(f"⚠️  Não foi possível criar o README: {e}")

    except Exception as e:
        print(f"❌ Erro durante o upload: {e}")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload Cross View Transformer model to Hugging Face")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model checkpoint file")
    parser.add_argument("--repo_id", type=str, required=True, help="Hugging Face repository ID (username/repo_name)")
    parser.add_argument("--token", type=str, help="Hugging Face token (optional if already logged in)")
    parser.add_argument("--private", action="store_true", help="Make repository private")

    args = parser.parse_args()

    upload_model_to_huggingface(
        model_path=args.model_path,
        repo_id=args.repo_id,
        token=args.token,
        private=args.private
    )