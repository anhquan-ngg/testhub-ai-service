"""Offline lifecycle checks for OCR's storage independent of RAG."""

import asyncio
import time
import json
from unittest.mock import AsyncMock, Mock

import pytest

from app.config import Settings
from app.main import create_app
from app.services.document_parser_worker import OCR_MANIFEST
from tests.test_ocr import FakeClient, PNG, pdf_result


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("cache_enabled,storage", [(False, "unused"), (True, "ready"),
                                                   (True, "failed"), (True, "missing")])
def test_ocr_cache_lifespan_without_rag(tmp_path, monkeypatch, platform, cache_enabled, storage):
    import app.main as main
    import app.repositories.vector_repository as vector
    import app.repositories.windows_pool as windows
    import app.services.embedding as embedding
    import app.services.ocr as ocr

    repository = Mock()
    repository.open = AsyncMock(side_effect=RuntimeError("offline") if storage == "failed" else None)
    repository.close = AsyncMock()
    repository.ocr_cache_get_many = AsyncMock(return_value={})
    repository.ocr_cache_put_many = AsyncMock()
    vector_factory = Mock(return_value=repository)
    selector_factory = Mock(return_value=repository)
    monkeypatch.setattr(main.sys, "platform", platform)
    monkeypatch.setattr(vector, "VectorRepository", vector_factory)
    monkeypatch.setattr(windows, "SelectorRepository", selector_factory)
    embedding_factory = Mock(side_effect=AssertionError("RAG must remain disabled"))
    monkeypatch.setattr(embedding, "GoogleEmbeddingProvider", embedding_factory)
    client = FakeClient({PNG: "Fresh transcript"})
    client.aclose = AsyncMock()
    monkeypatch.setattr(ocr, "OcrClient", Mock(return_value=client))
    config = Settings(internal_api_token="t" * 32, rag_enabled=False,
                      rag_database_url="postgresql://offline.invalid/test" if storage != "missing" else "",
                      ocr_enabled=True, ocr_model="vision-x", ocr_persistent_cache_enabled=cache_enabled,
                      router_api_key="offline", router_base_url="http://router.test/v1")
    (tmp_path / "image.img").write_bytes(PNG)
    (tmp_path / OCR_MANIFEST).write_text(json.dumps({"pages": [{"position": 1, "images": ["image.img"]}]}),
                                       encoding="utf-8")
    app = create_app(config)

    async def go():
        async with app.router.lifespan_context(app):
            assert app.state.rag is None
            return await app.state.document_parser.ocr.enrich(pdf_result(), tmp_path, deadline=time.monotonic() + 20)

    result = asyncio.run(go())
    if cache_enabled and storage in {"failed", "missing"}:
        assert client.calls == []
        assert result.quality.ocr_pages[0].reason == "CACHE_UNAVAILABLE"
    else:
        assert client.calls == [PNG]
        assert result.spans[0].text == "Fresh transcript"
    if cache_enabled and storage == "ready":
        repository.ocr_cache_get_many.assert_awaited_once()
        repository.ocr_cache_put_many.assert_awaited_once()
    else:
        repository.ocr_cache_get_many.assert_not_awaited()
    if cache_enabled and storage != "missing":
        repository.open.assert_awaited_once()
        repository.close.assert_awaited_once()
    else:
        repository.open.assert_not_awaited()
        vector_factory.assert_not_called()
        selector_factory.assert_not_called()
    client.aclose.assert_awaited_once()
    embedding_factory.assert_not_called()
