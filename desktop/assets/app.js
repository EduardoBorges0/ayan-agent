"use strict";

const $ = (id) => document.getElementById(id);
const workspace = document.querySelector(".workspace");
const conversation = document.querySelector(".conversation");
const wideScreen = matchMedia("(min-width: 930px)");
const message = $("message");
const attachments = [];
const tools = new Map();
const errorMessages = {
  unexpected_error: "O Ayan encontrou um problema. Tente novamente.",
  setup_required: "Configure a chave da OpenAI e o modelo para conversar.",
  llm_auth_failed: "A OpenAI rejeitou a chave. Confira a chave na configuração.",
  llm_unavailable: "A OpenAI está indisponível. Tente novamente em instantes.",
  empty_reply: "A OpenAI não respondeu. Experimente reformular a mensagem.",
  invalid_message: "Digite uma mensagem de até 8.000 caracteres.",
  invalid_attachment: "Use uma foto JPG, PNG ou WebP válida de até 20 MB.",
  invalid_workspace: "Não foi possível abrir essa pasta.",
  invalid_key: "O serviço rejeitou a chave informada.",
  invalid_model: "Escolha um modelo disponível nesta conta OpenAI.",
  model_required: "Selecione um modelo.",
  session_busy: "Aguarde o Ayan terminar a operação atual.",
  turn_in_progress: "Já há uma resposta em andamento.",
  approval_expired: "Esse pedido de aprovação já expirou.",
  personality_unreadable: "Não foi possível ler a personalidade.",
  personality_not_saved: "Não foi possível salvar a personalidade.",
  empty_personality: "Escreva como o Ayan deve responder.",
  personality_too_long: "Use até 2.000 caracteres para a personalidade.",
  memory_not_found: "Esta memória já não existe.",
  invalid_link: "O link precisa usar HTTP ou HTTPS.",
  browser_unavailable: "Não foi possível abrir o navegador.",
};
const toolStates = {
  active: "Em uso", completed: "Concluída", error: "Com erro", refused: "Recusada", cancelled: "Interrompida",
};
let api;
let connected = false;
let busy = false;
let preparing = false;
let approvalId = null;
let toastTimer;
let setupStatus = {};
let dragDepth = 0;
let currentWorkspace = "";
let changingWorkspace = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function readPreference(key, fallback) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

function writePreference(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // The current window still keeps the preference.
  }
}

async function call(method, ...args) {
  try {
    const result = await api[method](...args);
    if (result.version === 1) return result;
  } catch {
    // Present bridge failures with the same message as backend failures.
  }
  return { success: false, error: "unexpected_error" };
}

function errorText(result) {
  const provider = { tmdb: "TMDB", lastfm: "Last.fm", serpapi: "SerpApi" }[result.provider];
  if (provider) {
    if (result.error === "invalid_key") return `${provider} rejeitou a chave informada.`;
    return `Não foi possível validar a chave de ${provider}. Tente novamente.`;
  }
  return errorMessages[result.error] ?? errorMessages.unexpected_error;
}

function toast(text, error = false) {
  clearTimeout(toastTimer);
  $("toast").textContent = text;
  $("toast").dataset.error = String(error);
  $("toast").hidden = false;
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 4500);
}

function showError(result) {
  toast(errorText(result), true);
}

function orb(state, text) {
  const icons = { idle: "◈", thinking: "✧", working: "◷", approval: "!", error: "!" };
  $("hero").dataset.state = state;
  $("status").textContent = text;
  $("status-icon").textContent = icons[state];
}

function updateComposer() {
  message.style.height = "40px";
  message.style.height = `${Math.min(message.scrollHeight, 124)}px`;
  const send = $("send");
  send.textContent = busy ? "■" : "↑";
  send.title = busy ? "Parar resposta" : "Enviar mensagem";
  send.setAttribute("aria-label", send.title);
  send.disabled = preparing || Boolean(approvalId) || (!busy && !message.value.trim() && !attachments.length);
  $("attach").disabled = busy || preparing;
}

function link(url, text) {
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return element("span", text);
  }
  if (!["http:", "https:"].includes(parsed.protocol)) return element("span", text);
  const anchor = element("a", text);
  anchor.href = "#";
  anchor.title = parsed.href;
  anchor.addEventListener("click", async (event) => {
    event.preventDefault();
    const result = await call("open_link", parsed.href);
    if (!result.success) showError(result);
  });
  return anchor;
}

function appendText(parent, text) {
  for (const segment of text.split(/(https?:\/\/[^\s<>"']+)/g)) {
    if (!/^https?:\/\//.test(segment)) {
      parent.append(segment);
      continue;
    }
    const url = segment.replace(/[.,;!?]+$/, "");
    const label = url.length > 58 ? `${url.slice(0, 36)}…${url.slice(-18)}` : url;
    parent.append(link(url, label), segment.slice(url.length));
  }
}

function appendMessage(role, bubble) {
  const thread = $("thread");
  const atBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80;
  const wrapper = element("article", undefined, `message ${role}`);
  const speaker = element("small", role === "user" ? "Você" : "Ayan");
  speaker.title = new Intl.DateTimeFormat("pt-BR", { hour: "2-digit", minute: "2-digit" }).format(new Date());
  wrapper.append(speaker, bubble);
  $("messages").append(wrapper);
  $("welcome").hidden = true;
  conversation.classList.add("has-messages");
  if (atBottom || role === "user") thread.scrollTop = thread.scrollHeight;
}

function textMessage(role, text, technical = false) {
  const bubble = element("div", undefined, technical ? "bubble technical" : "bubble");
  appendText(bubble, text);
  appendMessage(role, bubble);
}

function showDisplay(event) {
  const pieces = event.pieces;
  if (event.kind !== "outfit_results" || !Array.isArray(pieces) || !pieces.every((piece) =>
    piece && typeof piece.category === "string" && typeof piece.description === "string" &&
    Array.isArray(piece.matches) && piece.matches.every((product) => product && typeof product.title === "string")
  )) {
    textMessage("assistant", event.text, true);
    return;
  }
  const bubble = element("div", undefined, "bubble result");
  for (const piece of pieces) {
    const card = element("section", undefined, "piece");
    card.append(element("h3", piece.category), element("p", piece.description));
    if (piece.error || !piece.matches.length) {
      card.append(element("p", piece.error ? "⚠ Não foi possível pesquisar esta peça." : "Sem resultados.", piece.error ? "piece-error" : "muted"));
    }
    for (const product of piece.matches) {
      const row = element("div", undefined, "product");
      row.append(element("strong", product.title), element("small", product.source || "Site não informado"));
      if (typeof product.link === "string") row.append(link(product.link, "Abrir produto ↗"));
      card.append(row);
    }
    bubble.append(card);
  }
  appendMessage("assistant", bubble);
}

function renderServers(state) {
  if (!changingWorkspace) currentWorkspace = state.workspace;
  const folder = $("folder");
  folder.textContent = state.workspace.split(/[\\/]/).filter(Boolean).at(-1) ?? state.workspace;
  folder.title = state.workspace;
  const list = $("servers");
  list.replaceChildren();
  for (const [name, count] of Object.entries(state.servers)) {
    const item = element("li", undefined, "server-item");
    const requiresApproval = state.tools.some((tool) => tool.requires_approval && tool.name.startsWith(`${name}__`));
    const label = count === 1 ? "1 ferramenta" : `${count} ferramentas`;
    item.append(element("strong", name), element("small", requiresApproval ? `${label} · Pede aprovação` : label));
    list.append(item);
  }
  if (!list.children.length) list.append(element("li", "Nenhum servidor conectado.", "muted"));
  for (const warning of state.warnings) {
    const server = warning.match(/MCP '([^']+)'/)?.[1];
    list.append(element("li", server ? `⚠ ${server} indisponível` : "⚠ Revise a configuração dos servidores MCP.", "server-warning"));
  }
}

function clearActivity() {
  tools.clear();
  $("activity-list").replaceChildren();
  $("activity-empty").hidden = false;
}

function updateActivity(event, status) {
  let item = tools.get(event.id);
  if (!item) {
    item = element("li", undefined, "tool");
    item.append(element("strong", event.name.replaceAll("_", " ")), element("small", event.server), " · ", element("small", "", "tool-status"));
    tools.set(event.id, item);
    $("activity-list").prepend(item);
  }
  item.dataset.state = status;
  item.querySelector(".tool-status").textContent = toolStates[status];
  $("activity-empty").hidden = true;
}

function handleEvent(event) {
  if (event.version !== 1) return;
  switch (event.event) {
    case "session_state_changed":
      connected = true;
      renderServers(event);
      if (!busy) orb("idle", "Pronto para conversar");
      break;
    case "turn_started":
      busy = true;
      clearActivity();
      orb("thinking", "Pensando");
      break;
    case "tool_started":
      updateActivity(event, "active");
      orb("working", event.name.replaceAll("_", " "));
      break;
    case "tool_finished":
      updateActivity(event, event.status);
      orb("thinking", "Pensando");
      break;
    case "approval_requested":
      approvalId = event.id;
      $("approval-prompt").textContent = event.prompt;
      $("approval-args").textContent = event.arguments;
      $("approval-args").hidden = !event.arguments;
      $("refuse").disabled = $("approve").disabled = false;
      $("approval").showModal();
      orb("approval", "Aguardando aprovação");
      break;
    case "approval_closed":
      approvalId = null;
      $("approval").close();
      orb("working", "Usando ferramenta");
      break;
    case "display_block":
      showDisplay(event);
      break;
    case "assistant_message":
      textMessage("assistant", event.text);
      break;
    case "turn_failed":
      orb("error", errorText(event));
      showError(event);
      break;
    case "turn_cancelled":
      for (const item of tools.values()) {
        if (item.dataset.state !== "active") continue;
        item.dataset.state = "cancelled";
        item.querySelector(".tool-status").textContent = toolStates.cancelled;
      }
      toast("Turno interrompido.");
      break;
    case "turn_finished":
      busy = false;
      if ($("hero").dataset.state !== "error") orb("idle", "Pronto para conversar");
      break;
  }
  updateComposer();
}

async function receiveEvents() {
  while (true) {
    const result = await call("next_events");
    if (!result.success) break;
    for (const event of result.data) handleEvent(event);
  }
}

async function decide(approved) {
  if (!approvalId) return;
  $("refuse").disabled = $("approve").disabled = true;
  const result = await call("answer_approval", approvalId, approved);
  if (!result.success) showError(result);
}

function clearAttachments() {
  for (const item of attachments) URL.revokeObjectURL(item.preview);
  attachments.length = 0;
  renderAttachments();
}

function renderAttachments() {
  const list = $("attachments");
  list.replaceChildren();
  for (const item of attachments) {
    const card = element("div", undefined, "attachment");
    const image = element("img");
    image.src = item.preview;
    image.alt = "";
    const name = element("span", item.file.name);
    name.title = item.file.name;
    const remove = element("button", "×", "icon");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remover ${item.file.name}`);
    remove.addEventListener("click", () => {
      if (preparing || busy) return;
      URL.revokeObjectURL(item.preview);
      attachments.splice(attachments.indexOf(item), 1);
      renderAttachments();
    });
    card.append(image, name, remove);
    list.append(card);
  }
  list.hidden = !attachments.length;
  updateComposer();
}

function addFiles(files) {
  if (busy || preparing) return;
  for (const file of files) {
    if (attachments.length >= 5) {
      toast("Anexe até cinco fotos por mensagem.", true);
      break;
    }
    if (!/\.(jpe?g|png|webp)$/i.test(file.name) || file.size < 1 || file.size > 20 * 1024 * 1024) {
      showError({ error: "invalid_attachment" });
      continue;
    }
    attachments.push({ file, preview: URL.createObjectURL(file) });
  }
  renderAttachments();
}

function encodeFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

async function submit(event) {
  event.preventDefault();
  if (approvalId || preparing) return;
  if (busy) {
    await call("cancel_turn");
    return;
  }
  const text = message.value.trim();
  if (!text && !attachments.length) return;
  if (!connected) {
    await showDialog("setup");
    return;
  }
  preparing = true;
  updateComposer();
  const ids = [];
  try {
    for (const item of attachments) {
      if (!item.id) {
        const result = await call("upload_attachment", item.file.name, await encodeFile(item.file));
        if (!result.success) {
          showError(result);
          return;
        }
        item.id = result.data.id;
      }
      ids.push(item.id);
    }
  } catch {
    showError({ error: "invalid_attachment" });
    return;
  } finally {
    preparing = false;
    updateComposer();
  }
  const names = attachments.map(({ file }) => `▧ ${file.name}`);
  textMessage("user", [text, ...names].filter(Boolean).join("\n"));
  message.value = "";
  busy = true;
  clearAttachments();
  const response = await call("send_message", text, ids);
  if (!response.success && !response.reported) {
    busy = false;
    message.value = text;
    showError(response);
    updateComposer();
  }
}

function clearConversation() {
  $("messages").replaceChildren();
  $("welcome").hidden = false;
  conversation.classList.remove("has-messages");
  clearActivity();
  clearAttachments();
}

async function newConversation() {
  if (busy || preparing) return;
  const result = await call("new_conversation");
  if (!result.success) {
    showError(result);
    return;
  }
  clearConversation();
  message.focus();
}

async function pickWorkspace() {
  if (busy || preparing || changingWorkspace) return;
  const picked = await call("pick_workspace");
  if (!picked.success || !picked.data || picked.data === currentWorkspace) return;
  changingWorkspace = true;
  try {
    orb("thinking", "Conectando servidores");
    const result = await call("start_session", picked.data);
    if (result.success) {
      currentWorkspace = result.data.workspace;
      renderServers(result.data);
      clearConversation();
      orb("idle", "Pronto para conversar");
    } else if (result.error === "setup_required") {
      $("folder").textContent = picked.data;
      orb("idle", "Configuração pendente");
      await showDialog("setup");
    } else {
      orb("error", errorText(result));
      showError(result);
    }
  } finally {
    changingWorkspace = false;
  }
}

async function renderMemories() {
  const list = $("memory-list");
  list.replaceChildren(element("p", "Carregando memórias…", "muted"));
  const result = await call("list_memories");
  list.replaceChildren();
  if (!result.success) {
    list.append(element("p", errorText(result), "muted"));
    return;
  }
  const { summary, memories } = result.data;
  if (summary) list.append(element("p", summary, "muted"));
  if (!summary && !memories.length) list.append(element("p", "Ainda não guardei nada sobre você.", "muted"));
  for (const memory of memories) {
    const row = element("div", undefined, "memory");
    const remove = element("button", "Esquecer");
    remove.addEventListener("click", async () => {
      remove.disabled = true;
      const response = await call("forget_memory", memory.id);
      if (response.success) await renderMemories();
      else {
        remove.disabled = false;
        showError(response);
      }
    });
    row.append(element("p", memory.content), remove);
    list.append(row);
  }
}

function setupFeedback(text, error = false) {
  $("setup-status").textContent = text;
  $("setup-status").dataset.error = String(error);
}

function modelOptions(models) {
  const select = $("model");
  const selected = select.value || setupStatus.model;
  const options = models.map((model) => new Option(model, model));
  select.replaceChildren(new Option("Selecione um modelo", ""), ...options);
  if (models.includes(selected)) select.value = selected;
  select.disabled = Boolean(setupStatus.model_from_env);
}

async function configureForm() {
  setupFeedback("");
  const result = await call("get_setup_status");
  if (!result.success) {
    setupFeedback(errorText(result), true);
    return;
  }
  setupStatus = result.data;
  for (const name of ["openai", "tmdb", "lastfm", "serpapi"]) {
    const field = $(`${name}-key`);
    field.value = "";
    field.disabled = Boolean(setupStatus[`${name}_from_env`]);
    field.placeholder = field.disabled ? "Definida no ambiente" : (setupStatus[name] ? "Chave guardada" : "");
  }
  modelOptions(setupStatus.model ? [setupStatus.model] : []);
}

async function loadModels() {
  $("load-models").disabled = true;
  $("save-setup").disabled = true;
  setupFeedback("Validando a chave da OpenAI…");
  const result = await call("list_models", $("openai-key").value);
  if (result.success) {
    modelOptions(result.data);
    setupFeedback(result.data.length ? "Chave validada." : "Esta conta não tem modelos de conversa disponíveis.");
  } else setupFeedback(errorText(result), true);
  $("load-models").disabled = false;
  $("save-setup").disabled = false;
}

async function saveSetup(event) {
  event.preventDefault();
  $("save-setup").disabled = true;
  $("load-models").disabled = true;
  setupFeedback("Validando e salvando…");
  const values = Object.fromEntries(["openai", "tmdb", "lastfm", "serpapi"].map((name) => [name, $(`${name}-key`).value]));
  values.model = $("model").value;
  const result = await call("save_setup", values);
  if (result.success) {
    connected = true;
    $("setup-cta").hidden = true;
    $("setup").close();
    toast("Configuração salva.");
  } else setupFeedback(errorText(result), true);
  $("save-setup").disabled = false;
  $("load-models").disabled = false;
}

async function showDialog(id) {
  const dialog = $(id);
  if (dialog.open || approvalId) return;
  dialog.showModal();
  if (id === "setup") await configureForm();
  if (id === "memories") await renderMemories();
  if (id === "personality") {
    const field = $("personality-text");
    field.value = "";
    field.disabled = true;
    const response = await call("get_personality");
    if (response.success) {
      field.value = response.data;
      field.disabled = false;
    } else showError(response);
  }
}

function togglePanel(panel) {
  if (wideScreen.matches) {
    workspace.dataset[panel] = String(workspace.dataset[panel] !== "true");
    writePreference(panel, workspace.dataset[panel]);
  } else {
    const open = workspace.dataset[panel] !== "mobile";
    workspace.dataset.navigation = "false";
    workspace.dataset.activity = "false";
    if (open) workspace.dataset[panel] = "mobile";
  }
  const target = workspace.dataset[panel] === "false" ? ".panel-open" : ".panel-close";
  document.querySelector(`${target}[data-panel="${panel}"]`).focus();
}

function restorePanels() {
  for (const panel of ["navigation", "activity"]) {
    workspace.dataset[panel] = wideScreen.matches ? readPreference(panel, "true") : "false";
  }
}

async function initialize() {
  if (api) return;
  api = window.pywebview.api;
  receiveEvents();
  const result = await call("start_session");
  if (result.success) {
    connected = true;
    renderServers(result.data);
    orb("idle", "Pronto para conversar");
  } else if (result.error === "setup_required") {
    $("setup-cta").hidden = false;
    $("servers").replaceChildren(element("li", "Aguardando configuração.", "muted"));
    orb("idle", "Configuração pendente");
  } else {
    $("setup-cta").hidden = false;
    orb("error", errorText(result));
    showError(result);
  }
}

wideScreen.addEventListener("change", restorePanels);
restorePanels();
document.documentElement.dataset.reduceMotion = readPreference("reduce-motion", "false");
$("reduce-motion").checked = document.documentElement.dataset.reduceMotion === "true";
$("reduce-motion").addEventListener("change", (event) => {
  const value = String(event.target.checked);
  document.documentElement.dataset.reduceMotion = value;
  writePreference("reduce-motion", value);
});

document.querySelectorAll("[data-panel]").forEach((button) => button.addEventListener("click", () => togglePanel(button.dataset.panel)));
document.querySelectorAll("[data-dialog]").forEach((button) => button.addEventListener("click", () => showDialog(button.dataset.dialog)));
document.querySelectorAll(".dialog-close").forEach((button) => button.addEventListener("click", () => button.closest("dialog").close()));
document.querySelectorAll("[data-window]").forEach((button) => button.addEventListener("click", async () => {
  const action = button.dataset.window;
  const response = await call("window_action", action);
  if (response.success && (action === "maximize" || action === "restore")) {
    const maximized = action === "maximize";
    button.dataset.window = maximized ? "restore" : "maximize";
    button.textContent = maximized ? "▣" : "▢";
    button.title = maximized ? "Restaurar janela" : "Maximizar";
    button.setAttribute("aria-label", button.title);
  }
}));
document.querySelectorAll("[data-prompt]").forEach((button) => button.addEventListener("click", () => {
  message.value = button.dataset.prompt;
  message.focus();
  updateComposer();
}));

$("composer").addEventListener("submit", submit);
message.addEventListener("input", updateComposer);
message.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!busy && !$("send").disabled) $("composer").requestSubmit();
  }
});
$("attach").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (event) => { addFiles(event.target.files); event.target.value = ""; });
$("new-conversation").addEventListener("click", newConversation);
$("workspace-picker").addEventListener("click", pickWorkspace);
$("approve").addEventListener("click", () => decide(true));
$("refuse").addEventListener("click", () => decide(false));
$("approval").addEventListener("cancel", (event) => { event.preventDefault(); $("refuse").focus(); });
$("setup").addEventListener("close", () => {
  for (const field of $("setup").querySelectorAll("input[type='password']")) field.value = "";
});
$("load-models").addEventListener("click", loadModels);
$("setup-form").addEventListener("submit", saveSetup);
$("personality-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const field = $("personality-text");
  if (field.disabled) return;
  field.disabled = true;
  const result = await call("update_personality", field.value);
  field.disabled = false;
  if (result.success) {
    $("personality").close();
    toast("Personalidade salva.");
  } else showError(result);
});

document.addEventListener("keydown", (event) => {
  if (document.querySelector("dialog[open]")) return;
  if (event.key === "Escape") {
    const panel = ["activity", "navigation"].find((name) => workspace.dataset[name] === "mobile");
    if (panel) togglePanel(panel);
  }
  if (event.ctrlKey && event.key.toLowerCase() === "n") {
    event.preventDefault();
    newConversation();
  }
  if (event.ctrlKey && event.key.toLowerCase() === "l") {
    event.preventDefault();
    message.focus();
  }
  if (event.ctrlKey && event.key === "Escape" && busy) call("cancel_turn");
});
document.addEventListener("dragenter", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  dragDepth++;
  if (!busy && !preparing && !document.querySelector("dialog[open]")) $("drop-zone").hidden = false;
});
document.addEventListener("dragover", (event) => event.preventDefault());
document.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) $("drop-zone").hidden = true;
});
document.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  $("drop-zone").hidden = true;
  if (!document.querySelector("dialog[open]")) addFiles(event.dataTransfer.files);
});
window.addEventListener("pywebviewready", initialize);
if (window.pywebview?.api?.next_events) initialize();
