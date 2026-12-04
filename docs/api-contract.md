# Contrato HTTP v1 — Ayan backend

Substitui a ponte pywebview (`controller/desktop_controller.py`, `AyanApi`). O frontend React Native (repositório `ayan-agent-frontend`) só conhece este contrato. A fonte executável é `docs/openapi.json`, exportada da app FastAPI.

## Regras gerais

- Prefixo `/api/v1`. JSON UTF-8.
- As rotas exigem `Authorization: Bearer <AYAN_API_TOKEN>`, com exceção de `GET /api/v1/health` e do download, que exige um código temporário de uso único. O servidor exige `AYAN_API_TOKEN` de pelo menos 32 caracteres e faz a comparação em tempo constante.
- Bind por omissão `127.0.0.1:8000`. Expor na rede (para o telemóvel) é decisão explícita de quem faz deploy: o agente executa PowerShell e MCP no host do backend.
- Erro: `{"error": {"code": "<código>", "message": "<texto pt>", "provider"?: "tmdb"|"lastfm"|"serpapi"}}`. `provider` só aparece nos erros de `PUT /setup` causados por uma chave opcional. Os códigos são as strings que os serviços já devolvem (`session_busy`, `setup_required`, `turn_in_progress`, `invalid_attachment`, `approval_expired`, `invalid_workspace`, `invalid_model`, `model_required`, `invalid_input`, `unauthorized`, ...). Nunca devolver o input nem segredos no erro.
- Mapa de estados: 401 `unauthorized`; 404 `memory_not_found`, `conversation_not_found`; 409 `session_busy`, `turn_in_progress`, `approval_expired`; 412 `setup_required`, `ollama_not_installed`; 422 validação (`invalid_input`, `invalid_message`, `invalid_attachment`, `invalid_workspace`, `invalid_model`, `invalid_key`, `invalid_ollama_url`, `model_not_offered`, `model_required`, `empty_personality`, `personality_too_long`, `last_message_not_from_user`); 502 provedor externo (`llm_auth_failed`, `llm_unavailable`, `ollama_unavailable`, `ollama_start_failed`, `empty_reply`, `tmdb_unavailable`, `lastfm_unavailable`, `serpapi_unavailable`); 500 `unexpected_error`, `personality_unreadable`, `personality_not_saved`.
- Validação do corpo, da query e do caminho devolve 422 com o código específico do campo (`invalid_message`, `invalid_attachment`, `invalid_workspace`) ou `invalid_input`. Vale para todas as rotas, `/chat` incluída.
- Uma sessão de agente por processo (utilizador único), como hoje no desktop.

## Rotas

| Método | Caminho | Corpo | Resposta |
| --- | --- | --- | --- |
| GET | /health | — | 200, existente, público |
| POST | /chat | existente | existente (stateless) |
| GET | /setup | — | 200 `SetupStatus {ready, provider: "openai" ou "ollama", model, model_from_env, ollama_url, thinking, openai, openai_from_env, tmdb, lastfm, serpapi, tmdb_from_env, lastfm_from_env, serpapi_from_env}` (= `SetupService.status()`) |
| POST | /setup/models | `{key?: string ≤2048, provider?: "openai" ou "ollama", ollama_url?: string ≤512}` | 200 `{models: string[]}`. POST para a chave não ir no URL. OpenAI (omissão): `key` vazia usa a chave guardada; sem nenhuma, 412 `setup_required`. Ollama: lista os modelos instalados em `ollama_url` (ou o guardado), sem modelos de embeddings; URL inválido dá 422 `invalid_ollama_url`; Ollama parado dá 502 `ollama_unavailable` |
| PUT | /setup | `{provider?, ollama_url?, thinking?: boolean, openai?, model?, tmdb?, lastfm?, serpapi?}` strings ≤2048 (`ollama_url` ≤512), campos desconhecidos dão 422 | 200 `SetupStatus`; erro pode trazer `provider`. Com `provider: "ollama"` a chave da OpenAI é opcional (só a pesquisa de looks por foto a usa); `model` tem de estar instalado no Ollama. Cada provedor guarda o seu modelo, por isso trocar de provedor não apaga a escolha do outro |
| POST | /setup/ollama/catalog | `{ollama_url?: string ≤512}` | 200 `OllamaCatalog {hardware: {gpus: {name, vram_total, vram_free}[], ram_total, ram_available, cpu_name, cpu_threads} ou null, installed: {name, size, parameter_size, quantization, tools, thinking, fit}[], recommended: {name, size, fit, pull}[] (até 5, nunca modelos que não cabem), registry_available}`. Bytes em todos os tamanhos. `fit = {kind: "gpu" ou "hybrid" ou "cpu" ou "too_big", gpu_bytes, ram_bytes, gpu_percent, ram_percent, speed: "fast" ou "medium" ou "slow" ou null, tight}` é uma estimativa; `tight` = cabe na máquina mas falta RAM livre agora. `hardware` e `fit` são `null` quando o Ollama não está em localhost (o hardware daqui não diz nada da outra máquina). `tools` vem das capacidades do próprio modelo. Tamanhos de download lidos do registo do Ollama; sem registo, `registry_available: false` e `recommended: []`. Arranca o Ollama antes, como `/start`. Erros: 422 `invalid_ollama_url`, 412 `ollama_not_installed`, 502 `ollama_unavailable`, `ollama_start_failed` |
| POST | /setup/ollama/status | `{ollama_url?: string ≤512}` | 200 `OllamaStatus {running, version, installed, local, started_by_ayan, platform: "windows" ou "macos" ou "linux"}`. Só lê; não arranca nada. `installed` só é certo com o Ollama local. `platform` é a do computador do backend, para a app mostrar as instruções de instalação certas |
| POST | /setup/ollama/start | `{ollama_url?: string ≤512}` | 200 `OllamaStatus`. Se o Ollama local estiver instalado e parado, o backend arranca `ollama serve` em segundo plano (sem janela, log em `ollama.log` na pasta de configuração) e espera até 25 s que responda. Fica a correr se o backend parar. Nunca arranca nada para um endereço que não seja localhost. Erros: 412 `ollama_not_installed`, 502 `ollama_unavailable` (outra máquina), `ollama_start_failed`. O backend faz o mesmo sozinho no arranque (com o Ollama escolhido), no catálogo, ao listar e guardar modelos e antes de cada turno (que falha com `turn_failed` e um destes códigos) |
| POST | /setup/ollama/pulls | `{model, ollama_url?}`; `model` só aceita `[a-z0-9._-]` (com `:tag`) | 202 `Pull {model, status: "downloading" ou "done" ou "error", completed, total, error}`. Só modelos da lista de recomendações (422 `model_not_offered`). Pedir o mesmo modelo durante o download devolve o progresso atual, não arranca outro |
| GET | /setup/ollama/pulls | — | 200 `{pulls: Pull[]}`, para acompanhar o progresso (a app consulta a cada segundo enquanto há downloads) |
| GET | /setup/pinecone | — | 200 `{configured, key_configured, key_from_env, index, index_from_env}`. O campo `index` contém o nome ou host. A chave nunca aparece na resposta. |
| GET | /setup/azure-document | — | 200 `{configured, endpoint}`. A chave fica no cofre de credenciais do backend. |
| PUT | /setup/azure-document | `{endpoint, api_key?}` | 200 com o status. Endpoint inválido ou ausência de chave ao configurar um recurso devolve 422. Campos vazios desativam a integração. Salvar não executa OCR. |
| PUT | /setup/pinecone | `{api_key?: string ≤1024, index: string ≤512}` | 200 com o mesmo formato de `GET /setup/pinecone`. Uma chave omitida ou vazia conserva a atual. Variáveis de ambiente têm prioridade. Pelo nome, o backend verifica o mapeamento `text → chunk_text`. Pelo host, verifica o acesso ao índice. Erros 422 `invalid_pinecone_key`, `invalid_pinecone_index` e 502 `pinecone_unavailable`. |
| GET | /session | — | 200 `SessionState {workspace: string, servers: {nome: nº ferramentas}, warnings: string[], tools: {name, approved, requires_approval}[]}` |
| POST | /session | `{workspace?: string}`, corpo opcional | 200 `SessionState` (= `start_session`) |
| POST | /session/conversation | — | 204, nova conversa |
| POST | /session/messages | `{text: string ≤8000, attachment_ids?: string[32 hex] ≤5}` | 202 `{accepted: true}`. O turno corre em background; resultado chega por eventos. Erros síncronos antes de começar (409/412/422). `text` vazio só com anexos |
| POST | /session/turn/cancel | — | 204 |
| POST | /session/approvals/{id} | `{approved: bool}` | 204, ou 409 `approval_expired` |
| GET | /events?cursor=N&timeout=S | — | 200 `{events: Event[], next_cursor: int}` long-poll (S 0–25 segundos, aceita decimais, omissão 15) |
| POST | /attachments | `{name: string ≤255, data: base64}` | 201 `{id: string}`. Aceita JPG, JPEG, PNG, WebP, PDF, Markdown e TXT. Markdown e TXT devem estar em UTF-8. Limite de 20 MiB por ficheiro antes da codificação. |
| POST | /documents/download | `{file: string}` | 200 `{ticket}` para um Markdown exportado, com validade de 60 segundos e um único uso. |
| GET | /documents/download/{ticket} | — | 200 com o Markdown e o cabeçalho de download. Código inválido, expirado, já usado ou arquivo ausente devolve 404. |
| POST | /attachments/index | `{name: string ≤255, data: base64}` | 200 `{chunks: integer}` com o número de trechos enviados ao Pinecone. Aceita PDF com texto, Markdown ou TXT em UTF-8 de até 20 MiB. Independe da sessão de conversa. Erros 412 `pinecone_setup_required`, 422 `invalid_attachment` ou `document_text_unavailable`, e 502 `pinecone_unavailable`. |
| POST | /attachments/index-path | `{path: string}` | 201 `{id: string, path: string}`. Cria o pedido de confirmação de leitura para um caminho absoluto no computador do backend. O pedido expira em cinco minutos. Erros 422 `invalid_local_document_path` ou `invalid_attachment`, e 429 `index_approvals_busy`. |
| POST | /attachments/index-path/{approval_id} | `{approved: boolean}` | 200 `{chunks: integer}` após indexar ou `null` na recusa. Consome o pedido uma vez. Com a aprovação, lê o original de PDF, Markdown ou TXT. Erros 404 `local_document_unavailable`, 409 `approval_expired`, 412 `pinecone_setup_required`, 422 `invalid_attachment` ou `document_text_unavailable`, e 502 `pinecone_unavailable`. |
| GET | /memories | — | 200 `{summary: string \| null, memories: Memory[]}`, `Memory {id: int, content, created_at}` |
| DELETE | /memories/{id} | — | 200 `Memory` apagada, 404 |
| GET | /conversations?limit=30&offset=0 | — | 200 `{conversations: {id, title, created_at, updated_at, message_count}[], total}`, mais recente primeiro; `limit` 1..100. Datas ISO 8601 UTC |
| POST | /conversations/{id}/open | — | 204; a sessão passa a esta conversa e emite `conversation_loaded`. 404 `conversation_not_found`, 409 `session_busy` |
| DELETE | /conversations/{id} | — | 204; apaga a conversa e as mensagens. Se for a aberta, a sessão começa uma nova (`conversation_reset`). 404, 409 |
| GET | /personality | — | 200 `{text}` |
| PUT | /personality | `{text}` | 200 `{text}` |

## Eventos

Cada evento: `{seq: int, version: 1, event: <nome>, ...dados}`. O servidor guarda os últimos 2000 num buffer com `seq` crescente. `GET /events?cursor=N` devolve os de `seq > N` e espera até `timeout` se não houver nenhum. Vários clientes leem sem se roubarem eventos. `cursor` antigo demais devolve o que ainda existe e `next_cursor` atual. `cursor` maior que o último `seq` (o servidor reiniciou) conta como `0`. No arranque o cliente usa `cursor=0`.

Nomes existentes (mesmos dados que hoje): `session_state_changed {workspace, servers, warnings, tools}`, `turn_started`, `tool_started {id, name, server}`, `tool_finished {id, name, server, status}`, `approval_requested {id, prompt, arguments}`, `approval_closed {id}`, `display_block {text, kind, ...}`, `assistant_message {text}`, `turn_failed {error}`, `turn_cancelled`, `turn_finished`.

O bloco `display_block {kind: "document_export", text, file, filename}` inclui o identificador relativo para solicitar o download do Markdown.

Progresso do turno, para o estado no topo da conversa acompanhar o modelo:
- `agent_phase {phase}`: `thinking` (a ler a mensagem, a cada turno), `reasoning` (a raciocinar), `writing` (a escrever a resposta), `analyzing` (a ler os resultados das ferramentas). Só sai quando a fase muda. Ferramentas e aprovações continuam a ter os seus eventos.
- `reasoning_delta {text}`: mais um pedaço do raciocínio, juntado em lotes de ~0,3 s (o modelo produz milhares de bocados). Só aparece com `thinking` ligado e num modelo local que raciocine; a OpenAI não devolve o raciocínio. O cliente junta os pedaços do turno e mostra-os junto da resposta seguinte (`assistant_message`).
- `reasoning_finished {seconds}`: o modelo acabou de raciocinar (passou a escrever ou a pedir uma ferramenta) e quanto tempo levou, para o cliente mostrar "Pensou por N s". Medido no servidor porque o cliente relê os eventos ao arrancar e não sabe quando cada um chegou.

O raciocínio (`thinking` em `SetupStatus`) vem ligado por omissão. Com o Ollama, cada pedido pede para manter o modelo carregado 30 min (`OLLAMA_KEEP_ALIVE`) e o backend pré-carrega o modelo ao arrancar e ao guardar a configuração: carregar a frio custava ~9 s na primeira mensagem.

`user_message {text, attachments: string[]}` traz o texto enviado (sem espaços nas pontas, vazio quando só há anexos) e os nomes dos ficheiros. O evento chega antes de `turn_started`. `conversation_reset` é emitido quando o histórico do agente é limpo: `POST /session/conversation` e mudança de pasta em `POST /session`. Assim o cliente reconstrói o chat só com eventos: ao reproduzir desde `cursor=0`, cada `conversation_reset` apaga o que veio antes.

Conversas guardadas (SQLite local, `ayan.db`):
- Cada turno com sucesso é guardado; a conversa nasce na primeira mensagem, com o título tirado dela. `conversation_updated {id, title}` sai depois de `assistant_message` (`title` só na primeira vez; senão `null`).
- `conversation_loaded {id, title, messages}` substitui o chat do cliente por uma conversa guardada: ao abrir (`POST /conversations/{id}/open`) e no primeiro `POST /session` depois de o backend arrancar, que retoma a última conversa. `messages` (até às últimas 200) segue a ordem do ecrã: `{role: "user", text, attachments}`, `{role: "display", text, kind, ...}` (cartões) e `{role: "assistant", text, reasoning?, reasoning_seconds?}`.

Memória automática: depois de 60 s sem mensagens (5 s ao mudar de conversa, 30 s ao arrancar), o backend lê as mensagens ainda não lidas das conversas guardadas, pede ao modelo (sem raciocínio) os factos duradouros sobre o utilizador e guarda-os como memórias (com os filtros de sempre: duplicados, segredos, tamanho). Uma mensagem nova cancela a leitura para não competir pelo modelo; o que ficou por ler fica para a próxima vez. Emite `memories_learned {memories: string[]}` quando guarda alguma.

`turn_started` é emitido antes do 202. Cada turno acaba em `turn_finished`. Um turno que falha emite `turn_failed` antes dele, e um turno cancelado emite `turn_cancelled`.

## Fica só no frontend

`pick_workspace` (seletor de pasta: só Windows; no telemóvel o caminho é texto), `window_action` (janela nativa), `open_link` (`Linking.openURL`). A pasta escolhida é um caminho **no host do backend**.

## Desvios em relação à primeira versão deste contrato

Feitos pelo backend durante a implementação. O frontend deve seguir estas linhas.

- `GET /memories` devolve também `summary`. A interface desktop mostrava o resumo das memórias antigas, e sem este campo essa informação perdia-se.
- `provider` vai dentro de `error`, ao lado de `code` e `message`.
- `cursor` maior que o último `seq` conta como `0`. Sem esta regra, um cliente que sobrevive a um reinício do servidor ficava sem eventos até o `seq` novo passar o antigo.
- `/chat` usa o formato de erro geral. Antes devolvia `{"detail": "<texto>"}`.
- O mapa de estados lista todos os códigos que os serviços devolvem. `invalid_message` (texto vazio ou com mais de 8000 caracteres) e `invalid_key` (chave opcional rejeitada) dão 422. `llm_auth_failed` dá 502, como em `/chat`.
