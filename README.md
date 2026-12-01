# Ayan backend

API HTTP do agente Ayan (FastAPI). Este repositório não tem interface. A interface React Native vive no repositório `ayan-agent-frontend` e fala com esta API pelo contrato em `docs/api-contract.md`.

## Correr o backend

1. Cria o ficheiro `.env` a partir de `.env.example`.
2. Gera um token com `python -c "import secrets; print(secrets.token_urlsafe(32))"` e coloca-o em `AYAN_API_TOKEN`. Sem um token de pelo menos 32 caracteres, o servidor não arranca.
3. Corre `install.cmd`. O instalador cria o `.venv`, instala o `requirements.txt` e arranca o servidor em `http://127.0.0.1:8000`.

Para arrancar à mão depois da instalação, corre `.venv\Scripts\python.exe -m uvicorn app_router:app --host 127.0.0.1 --port 8000` na raiz do repositório.

Não uses `--reload` nem `--workers`. A sessão do agente e o buffer de eventos vivem em memória num só processo. No Windows, essas opções também trocam o event loop por um que não lança subprocessos, e os servidores MCP deixam de arrancar.

A chave da OpenAI, o modelo e as chaves opcionais configuram-se pela própria API (`PUT /api/v1/setup`).

## Expor a API na rede

O servidor escuta só em `127.0.0.1`. O agente executa PowerShell e servidores MCP na máquina do backend. Para o telemóvel chegar à API, muda o `--host` de forma deliberada e protege a rede.

## Contrato HTTP

- `docs/api-contract.md` descreve as rotas, os erros e os eventos.
- `docs/openapi.json` é exportado da app. Depois de mudar uma rota ou um modelo, corre `.venv\Scripts\python.exe -m scripts.export_openapi`. O teste `tests/scripts/test_export_openapi.py` falha quando o ficheiro está desatualizado.

## Testes

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
```
