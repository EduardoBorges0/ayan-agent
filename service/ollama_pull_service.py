import asyncio
import logging

from data.gateway.ollama_model_gateway import OllamaModelGateway, OllamaUnavailableError
from data.model.ollama_model import Pull

logger = logging.getLogger(__name__)


class OllamaPullService:
    """Downloads de modelos em segundo plano. Um por modelo; o progresso fica em memória."""

    _pulls: dict[str, Pull] = {}
    _tasks: dict[str, asyncio.Task] = {}

    @classmethod
    def get(cls, model: str) -> Pull | None:
        return cls._pulls.get(model)

    @classmethod
    def all(cls) -> list[Pull]:
        return list(cls._pulls.values())

    @classmethod
    def start(cls, base_url: str, model: str, expected_size: int | None = None) -> Pull:
        current = cls._pulls.get(model)
        if current is not None and current.status == "downloading":
            return current  # já está a descarregar: não arranca um segundo
        # Cria a tarefa antes de registar o estado: se falhar, não fica um "a descarregar" fantasma.
        task = asyncio.create_task(cls._run(base_url, model, expected_size or 0))
        cls._pulls[model] = Pull(model=model, status="downloading", completed=0, total=expected_size or 0)
        cls._tasks[model] = task
        task.add_done_callback(lambda _: cls._tasks.pop(model, None))
        return cls._pulls[model]

    @classmethod
    async def _run(cls, base_url: str, model: str, expected_size: int) -> None:
        layers: dict[str, tuple[int, int]] = {}
        try:
            async for progress in OllamaModelGateway.pull(base_url, model):
                if "error" in progress:
                    raise OllamaUnavailableError(str(progress["error"]))
                digest = progress.get("digest")
                if digest and progress.get("total"):
                    layers[digest] = (int(progress.get("completed") or 0), int(progress["total"]))
                    completed = sum(done for done, _ in layers.values())
                    total = max(expected_size, sum(size for _, size in layers.values()))
                    cls._pulls[model] = cls._pulls[model].model_copy(update={"completed": completed, "total": total})
                if progress.get("status") == "success":
                    final = cls._pulls[model]
                    cls._pulls[model] = final.model_copy(update={"status": "done", "completed": final.total})
                    return
            raise OllamaUnavailableError("o download terminou sem confirmação")
        except (OllamaUnavailableError, ValueError) as exc:
            logger.warning("Download de %s falhou: %s", model, exc)
            cls._pulls[model] = cls._pulls[model].model_copy(update={"status": "error", "error": "pull_failed"})
