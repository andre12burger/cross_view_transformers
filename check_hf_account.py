#!/usr/bin/env python3
"""
Script para verificar conta do Hugging Face e listar repositórios.
"""

import getpass
from huggingface_hub import HfApi, login

def check_huggingface_account():
    """Verifica se a conta do Hugging Face está funcionando."""

    print("Verificando conta do Hugging Face...")

    # Pedir token
    token = getpass.getpass("Token do Hugging Face: ")
    print(f"Token fornecido tem {len(token)} caracteres")

    if not token or len(token.strip()) == 0:
        print("❌ Token vazio. Por favor, forneça um token válido.")
        return None

    try:
        # Fazer login
        login(token=token.strip())
        print("✅ Login realizado com sucesso!")

        # Inicializar API
        api = HfApi()

        # Obter informações do usuário
        user_info = api.whoami()
        print(f"👤 Usuário logado: {user_info['name']}")
        print(f"📧 Email: {user_info.get('email', 'Não informado')}")
        print(f"🔗 Perfil: https://huggingface.co/{user_info['name']}")

        # Listar repositórios do usuário
        repos = api.list_models(author=user_info['name'])
        repo_names = [repo.id.split('/')[-1] for repo in repos if repo.id.startswith(f"{user_info['name']}/")]

        print(f"\n📚 Seus repositórios ({len(repo_names)}):")
        if repo_names:
            for repo in repo_names[:10]:  # Mostrar apenas os primeiros 10
                print(f"  - {repo}")
            if len(repo_names) > 10:
                print(f"  ... e mais {len(repo_names) - 10} repositórios")
        else:
            print("  Nenhum repositório encontrado.")

        return user_info['name']

    except Exception as e:
        print(f"❌ Erro: {e}")
        print("💡 Dicas:")
        print("  - Verifique se o token está correto em https://huggingface.co/settings/tokens")
        print("  - Certifique-se de que o token tem permissões 'write'")
        print("  - Tente gerar um novo token se o atual não funcionar")
        return None

if __name__ == "__main__":
    username = check_huggingface_account()
    if username:
        print(f"\n🎯 Use este username para uploads: {username}")
        print("Agora você pode criar um repositório em https://huggingface.co/new")
        print("Ou eu posso tentar criar automaticamente.")