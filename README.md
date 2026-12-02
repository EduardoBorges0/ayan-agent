# Ayan backend

API HTTP do agente Ayan (FastAPI). Este repositório não tem interface. A interface React Native vive no repositório `ayan-agent-frontend` e fala com esta API pelo contrato em `docs/api-contract.md`.

## Correr o backend

1. Cria o ficheiro `.env` a partir de `.env.example`.
2. Gera um token com `python -c "import secrets; print(secrets.token_urlsafe(32))"` e coloca-o em `AYAN_API_TOKEN`. Sem um token de pelo menos 32 caracteres, o servidor não arranca.
3. Corre `install.cmd`. O instalador cria o `.venv`, instala o `requirements.txt` e arranca o servidor em `http://127.0.0.1:8000`.

Para arrancar à mão depois da instalação, corre `.venv\Scripts\python.exe -m uvicorn app_router:app --host 127.0.0.1 --port 8000` na raiz do repositório.

Não uses `--reload` nem `--workers`. A sessão do agente e o buffer de eventos vivem em memória num só processo. No Windows, essas opções também trocam o event loop por um que não lança subprocessos, e os servidores MCP deixam de arrancar.

A chave da OpenAI, o modelo e as chaves opcionais configuram-se pela própria API (`PUT /api/v1/setup`).

## Ativar a base de conhecimento

1. [Cria um índice com embeddings integrados no Pinecone](https://docs.pinecone.io/reference/api/2025-10/control-plane/create_for_model). Usa, por exemplo, o modelo `llama-text-embed-v2` e o mapeamento `"field_map": {"text": "chunk_text"}`.
2. No Ayan, abre **Configuração → Integrações → Pinecone**. Informa a chave de API e o nome ou host do índice. Clica em **Salvar Pinecone**.
3. Na conversa, clica em **Indexar arquivo** e seleciona um PDF com texto, Markdown ou TXT. O Ayan mostra quantos trechos enviou ao Pinecone. O limite por arquivo é 20 MiB. Usa UTF-8 para Markdown e TXT.

O backend guarda a configuração no cofre de credenciais do sistema. Quando definidos, `PINECONE_API_KEY` e `PINECONE_INDEX_HOST` têm prioridade. O namespace padrão é `ayan-knowledge`. Usa `PINECONE_NAMESPACE` para escolher outro.

O Ayan também pode guardar anotações importantes e pesquisar na base quando uma pergunta puder ser respondida por um registo guardado. Para indexar texto vindo de outro extrator, chama `chunk_text(texto, origem)` e passa o resultado a `KnowledgeService.index_chunks` em `service/knowledge_service.py`. Para um PDF digitalizado, prepara primeiro o texto com OCR.

## Usar a GPU com o Ollama local

No Windows e no Linux, o Ayan habilita Vulkan e permite GPUs integradas ao iniciar o Ollama. O Ollama escolhe a GPU e o backend de acordo com os drivers disponíveis. NVIDIA pode usar CUDA, AMD pode usar ROCm ou Vulkan e Intel pode usar Vulkan. [GPUs compatíveis com o Ollama](https://docs.ollama.com/gpu)

O catálogo lê as GPUs pelo DXGI no Windows. No Linux, instala `vulkaninfo` para listar as GPUs Vulkan no catálogo. A memória partilhada das GPUs integradas entra na estimativa de RAM. Para conferir a aceleração real, envia uma mensagem ao modelo e consulta a coluna `PROCESSOR` de `ollama ps`.

Se já tiveres um servidor Ollama a correr, ele usa as variáveis com que foi iniciado. Para ativar Vulkan nesse servidor, define `OLLAMA_VULKAN=1` no ambiente do Ollama e reinicia-o. Para permitir uma GPU integrada, define também `OLLAMA_IGPU_ENABLE=1`. [Configuração do Ollama](https://docs.ollama.com/faq)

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
