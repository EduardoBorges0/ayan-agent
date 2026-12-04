import asyncio
import re
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from data.model.knowledge_model import TextSection

_API_VERSION = "2024-11-30"
_MODEL_PATH = "/documentintelligence/documentModels/prebuilt-read"
_RESULT_PATH = re.compile(rf"{_MODEL_PATH}/analyzeResults/[\w-]+", re.ASCII)
_AZURE_HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.cognitiveservices\.azure\.com")


class AzureDocumentError(Exception):
    pass


def normalize_endpoint(value: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme != "https" or not _AZURE_HOST.fullmatch(url.netloc)
        or url.path not in ("", "/") or url.query or url.fragment
    ):
        raise ValueError("Indica o endpoint HTTPS do recurso Azure Document Intelligence.")
    return f"https://{url.hostname}"


async def read_pdf(endpoint: str, key: str, path: Path, pages: str) -> list[TextSection]:
    try:
        async with asyncio.timeout(180), httpx.AsyncClient(
            headers={"Ocp-Apim-Subscription-Key": key}, timeout=30, follow_redirects=False
        ) as client:
            response = await client.post(
                f"{endpoint}{_MODEL_PATH}:analyze",
                params={"api-version": _API_VERSION, "pages": pages},
                headers={"Content-Type": "application/pdf"},
                content=await asyncio.to_thread(path.read_bytes),
            )
            response.raise_for_status()
            operation = urlsplit(response.headers.get("Operation-Location", ""))
            origin = f"{operation.scheme}://{operation.netloc}"
            if response.status_code != 202 or origin != endpoint or not _RESULT_PATH.fullmatch(operation.path):
                raise AzureDocumentError("A Azure devolveu uma operação de OCR inválida.")

            while True:
                retry_after = response.headers.get("Retry-After", "")
                await asyncio.sleep(max(1, int(retry_after)) if retry_after.isdecimal() else 2)
                response = await client.get(
                    f"{endpoint}{operation.path}", params={"api-version": _API_VERSION}
                )
                response.raise_for_status()
                body = response.json()
                if body["status"] == "succeeded":
                    return [
                        TextSection("\n".join(line["content"] for line in page.get("lines", [])), page=page["pageNumber"])
                        for page in body["analyzeResult"]["pages"]
                    ]
                if body["status"] not in {"notStarted", "running"}:
                    raise AzureDocumentError("A Azure não conseguiu concluir o OCR deste PDF.")
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in {401, 403}:
            raise AzureDocumentError("A Azure recusou a chave ou o endpoint configurado.") from exc
        if status == 429:
            raise AzureDocumentError("A Azure atingiu o limite de uso do recurso.") from exc
        raise AzureDocumentError(f"A Azure recusou a análise ou a consulta de resultado (HTTP {status}).") from exc
    except (TimeoutError, OSError, httpx.RequestError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise AzureDocumentError("Não consegui obter o resultado de OCR da Azure.") from exc
