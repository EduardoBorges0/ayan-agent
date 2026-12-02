import asyncio
import json
import re
from collections.abc import Sequence
from itertools import batched
from urllib.parse import quote

import httpx

from data.gateway.settings_gateway import get_pinecone_settings
from data.model.knowledge_model import KnowledgeChunk
from load_env import PINECONE_NAMESPACE

_TEXT_FIELD = "chunk_text"
_BATCH_SIZE = 48
_MAX_ATTEMPTS = 3
_API_VERSION = "2025-10"
_INDEX_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?")
_INDEX_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+pinecone\.io")


class KnowledgeGatewayError(RuntimeError):
    pass


class InvalidPineconeIndex(ValueError):
    pass


class InvalidPineconeKey(ValueError):
    pass


def _index_host(value: str) -> str | None:
    host = value.lower().removeprefix("https://").removesuffix("/")
    return host if _INDEX_HOST.fullmatch(host) else None


def _headers(key: str) -> dict[str, str]:
    return {"Api-Key": key, "X-Pinecone-Api-Version": _API_VERSION}


class KnowledgeGateway:
    @staticmethod
    def configured() -> bool:
        key, _, host = get_pinecone_settings()
        return bool(key and _index_host(host))

    @staticmethod
    async def resolve_index(key: str, index: str) -> str:
        host = _index_host(index)
        if not host and not _INDEX_NAME.fullmatch(index):
            raise InvalidPineconeIndex()
        # A host can be used with a key limited to the data plane.
        try:
            async with httpx.AsyncClient(timeout=15, headers=_headers(key)) as client:
                if host:
                    response = await client.post(f"https://{host}/describe_index_stats", json={})
                else:
                    response = await client.get(f"https://api.pinecone.io/indexes/{index}")
        except httpx.RequestError as exc:
            raise KnowledgeGatewayError("Não consegui ligar ao Pinecone.") from exc
        if response.status_code in (401, 403):
            raise InvalidPineconeKey()
        if response.status_code == 404:
            raise InvalidPineconeIndex()
        if not response.is_success:
            raise KnowledgeGatewayError(f"O Pinecone devolveu HTTP {response.status_code}.")
        if host:
            return host
        try:
            description = response.json()
            host = _index_host(description["host"])
            text_field = description["embed"]["field_map"]["text"]
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise InvalidPineconeIndex() from exc
        if not host or text_field != _TEXT_FIELD:
            raise InvalidPineconeIndex()
        return host

    @staticmethod
    def _client() -> httpx.AsyncClient:
        key, _, value = get_pinecone_settings()
        host = _index_host(value)
        if not key or not host:
            raise KnowledgeGatewayError("Configura a chave API e o host do índice Pinecone.")
        namespace = quote(PINECONE_NAMESPACE, safe="")
        return httpx.AsyncClient(
            base_url=f"https://{host}/records/namespaces/{namespace}/",
            timeout=30,
            headers=_headers(key),
        )

    @staticmethod
    async def _post(client: httpx.AsyncClient, endpoint: str, **kwargs) -> httpx.Response:
        for attempt in range(_MAX_ATTEMPTS):
            try:
                response = await client.post(endpoint, **kwargs)
            except httpx.RequestError:
                error = "Não consegui ligar ao Pinecone."
            else:
                if response.is_success:
                    return response
                error = f"O Pinecone devolveu HTTP {response.status_code}."
                if response.status_code != 429 and response.status_code < 500:
                    raise KnowledgeGatewayError(error)
            if attempt + 1 < _MAX_ATTEMPTS:
                await asyncio.sleep(0.5 * 2**attempt)
        raise KnowledgeGatewayError(error)

    @staticmethod
    async def upsert(chunks: Sequence[KnowledgeChunk]) -> int:
        confirmed = 0
        async with KnowledgeGateway._client() as client:
            for batch in batched(chunks, _BATCH_SIZE):
                lines = []
                for chunk in batch:
                    record = {"_id": chunk.id, _TEXT_FIELD: chunk.text, "source": chunk.source}
                    if chunk.page is not None:
                        record["page"] = chunk.page
                    if chunk.section is not None:
                        record["section"] = chunk.section
                    lines.append(json.dumps(record, ensure_ascii=False))
                try:
                    await KnowledgeGateway._post(
                        client,
                        "upsert",
                        content=("\n".join(lines) + "\n").encode(),
                        headers={"Content-Type": "application/x-ndjson"},
                    )
                except KnowledgeGatewayError as exc:
                    raise KnowledgeGatewayError(
                        f"{exc} Confirmei {confirmed} de {len(chunks)} trechos. Podes repetir o pedido."
                    ) from exc
                confirmed += len(batch)
        return confirmed

    @staticmethod
    async def search(query: str) -> list[dict]:
        async with KnowledgeGateway._client() as client:
            response = await KnowledgeGateway._post(
                client,
                "search",
                json={
                    "query": {"inputs": {"text": query}, "top_k": 5},
                    "fields": [_TEXT_FIELD, "source", "page", "section"],
                },
            )
        try:
            return [
                {"score": hit["_score"], **hit["fields"]}
                for hit in response.json()["result"]["hits"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise KnowledgeGatewayError("O Pinecone devolveu um resultado de pesquisa inválido.") from exc
