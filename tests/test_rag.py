"""Deterministic source handling and the installed Google SDK without paid calls."""
import asyncio
import hashlib
import json
import math
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from google import genai

from app.config import Settings
from app.main import create_app
from app.schemas.document import ExtractionResult
from app.schemas.rag import IndexCommand, PrepareIndexRequest, RetrieveRequest, current_profile
from app.services.chunking import chunk_document
from app.services.embedding import GoogleEmbeddingProvider, normalized_vector
from app.services.rag_errors import RagError
from app.services.retrieval import RagService
from app.repositories.windows_pool import SelectorRepository


def source(text="Stack uses LIFO.", kind="PAGE"):
    return ExtractionResult(contract_version="document-extraction.v1",source_type="PDF" if kind=="PAGE" else "PPTX",source_sha256="a"*64,parser_version="fixture/v1",include_notes=kind=="NOTES",status="EXTRACTED",unit_count=1,spans=[{"kind":kind,"position":1,"text":text}],warnings=[])


def command():
    return IndexCommand(index_id=uuid4(),profile_id=current_profile().profile_id,scope={k:uuid4() for k in ("owner_id","topic_id","chapter_id","document_id","version_id")})


@pytest.mark.parametrize("text",["abc "*4000, "\u1ec7\u1ebf\U0001f600 "*2000, "x"*10000, " x " + " "*1000],ids=["words","unicode","unbroken","whitespace"])
def test_chunks_deterministic_offsets_hash_budget_coverage(text):
    index=uuid4(); extracted=source(text)
    chunks=chunk_document(index,extracted)
    assert chunks==chunk_document(index,extracted)
    covered=set()
    for c in chunks:
        assert c.text==text[c.start_offset:c.end_offset]
        assert len(c.text.encode())<=1800
        assert c.text_sha256==hashlib.sha256(c.text.encode()).hexdigest()
        covered.update(range(c.start_offset,c.end_offset))
    assert all(i in covered for i,char in enumerate(text) if not char.isspace())
    assert len({c.chunk_id for c in chunks})==len(chunks)


def test_chunk_units_and_ocr():
    extracted=source("Slide content", "SLIDE")
    extracted.spans.append(type(extracted.spans[0])(kind="NOTES",position=1,text="Speaker notes"))
    extracted.include_notes=True
    assert [c.kind for c in chunk_document(uuid4(),extracted)]==["SLIDE","NOTES"]
    extracted.status="OCR_REQUIRED"
    with pytest.raises(RagError,match="RAG_OCR_REQUIRED"):chunk_document(uuid4(),extracted)


@pytest.mark.parametrize("vector",[[0.]*768,[1.]*767,[float("nan")]*768,[True]*768])
def test_reject_invalid_vectors(vector):
    with pytest.raises(RagError,match="RAG_EMBEDDING_INVALID"):normalized_vector(vector)


def install(monkeypatch,handler):
    original=genai.Client
    def factory(**kwargs):
        kwargs["http_options"].async_client_args={"transport":httpx.MockTransport(handler)}
        return original(**kwargs)
    monkeypatch.setattr("app.services.embedding.genai.Client",factory)


def test_real_sdk_tasks_dimensions_normalization_and_client_reuse(monkeypatch):
    calls=[]
    def handler(req):
        calls.append((req.url.path,json.loads(req.content)))
        count=len(calls[-1][1]["requests"])
        return httpx.Response(200,json={"embeddings":[{"values":[2.]*768} for _ in range(count)]})
    install(monkeypatch,handler)
    async def run():
        provider=GoogleEmbeddingProvider("fixture-key", max_attempts=1)
        try:
            for task in ("RETRIEVAL_DOCUMENT","RETRIEVAL_QUERY"):
                vectors=await provider.embed(["LIFO","FIFO"],task)
                assert len(vectors)==2 and math.isclose(math.hypot(*vectors[0]),1.)
        finally:await provider.aclose()
    asyncio.run(run())
    assert len(calls)==2
    assert calls[0][0].endswith("/models/gemini-embedding-001:batchEmbedContents")
    assert calls[0][1]["requests"][0]["taskType"]=="RETRIEVAL_DOCUMENT"
    assert calls[1][1]["requests"][0]["taskType"]=="RETRIEVAL_QUERY"
    assert calls[0][1]["requests"][0]["outputDimensionality"]==768


@pytest.mark.parametrize("status,retryable",[(403,False),(429,True),(503,True)])
def test_embedding_failure_no_nested_retries(monkeypatch,caplog,status,retryable):
    calls=[]
    def handler(req):
        calls.append(req)
        return httpx.Response(status,json={"error":{"code":status,"message":"PRIVATE-SOURCE"}})
    install(monkeypatch,handler)
    async def run():
        provider=GoogleEmbeddingProvider("fixture-key", max_attempts=1)
        try:
            with pytest.raises(RagError) as error:await provider.embed(["source"],"RETRIEVAL_DOCUMENT")
            assert error.value.retryable is retryable
        finally:await provider.aclose()
    asyncio.run(run());assert len(calls)==1
    assert "PRIVATE-SOURCE" not in caplog.text


def test_timeout_and_cancellation_release_slots(monkeypatch):
    def handler(req):raise httpx.ReadTimeout("PRIVATE",request=req)
    install(monkeypatch,handler)
    async def run():
        provider=GoogleEmbeddingProvider("fixture-key", max_attempts=1)
        try:
            with pytest.raises(RagError) as error:await provider.embed(["source"],"RETRIEVAL_QUERY")
            assert error.value.status==504
        finally:await provider.aclose()
        repo=AsyncMock();embedding=AsyncMock()
        embedding.embed.side_effect=lambda *args: asyncio.sleep(99)
        # Explicit cancellation during a repository wait releases the service slot.
        async def hold(*args):await asyncio.sleep(99)
        repo.validate_scope.side_effect=hold
        service=RagService(repo,embedding)
        req=RetrieveRequest(owner_id=uuid4(),profile_id=current_profile().profile_id,index_ids=[uuid4()],query="source")
        task=asyncio.create_task(service.run("retrieve",req));await asyncio.sleep(.01);task.cancel()
        with pytest.raises(asyncio.CancelledError):await task
        assert service.slots._value==2
    asyncio.run(run())


def test_retrieval_scope_rechecked_and_context_bounded():
    async def run():
        repo=AsyncMock();embedding=AsyncMock();embedding.embed.return_value=[[1.]+[0.]*767]
        req=RetrieveRequest(owner_id=uuid4(),profile_id=current_profile().profile_id,index_ids=[uuid4()],query="LIFO",top_k=8)
        rows=[]
        for i in range(20):
            chunk=chunk_document(uuid4(),source("x"*1750))[0]
            rows.append({**chunk.model_dump(),"index_id":req.index_ids[0],"document_id":uuid4(),"version_id":req.index_ids[0],"source_sha256":"a"*64,"position":i//3+1,"similarity":.9})
        repo.search.return_value=rows
        service=RagService(repo,embedding)
        result=await service.run("retrieve",req)
        assert result.context_bytes<=12000 and len(result.chunks)<=8
        assert repo.validate_scope.await_count==2
        repo.validate_scope.side_effect=RagError("RAG_SCOPE_UNAVAILABLE",404)
        embedding.reset_mock()
        with pytest.raises(RagError):await service.run("retrieve",req)
        embedding.embed.assert_not_awaited()
    asyncio.run(run())


def test_embedding_checkpoint_saved_and_lease_released():
    async def run():
        repo=AsyncMock();embedding=AsyncMock();req=command()
        row={"id":req.index_id,"profile_id":req.profile_id,"status":"BUILDING","chunk_count":1,"completed_chunks":0}
        repo.claim.return_value=(row,[{"id":uuid4(),"text":"source"}])
        repo.save.return_value={**row,"status":"READY","completed_chunks":1}
        embedding.embed.return_value=[[1.]+[0.]*767]
        service=RagService(repo,embedding)
        assert (await service.run("step",req)).status=="READY"
        repo.save.assert_awaited_once();repo.release.assert_awaited_once()
        repo.reset_mock();embedding.embed.side_effect=RagError("RAG_EMBEDDING_TIMEOUT",504,True)
        with pytest.raises(RagError):await service.run("step",req)
        repo.save.assert_not_awaited();repo.release.assert_awaited_once()
    asyncio.run(run())


def test_http_auth_disabled_safe_validation_and_actual_body_limit():
    with TestClient(create_app(Settings(internal_api_token="fixture-token"))) as client:
        assert client.get("/internal/rag/profile").status_code==401
        headers={"X-Internal-Token":"fixture-token"}
        assert client.get("/internal/rag/profile",headers=headers).status_code==503
        # Install only a fake service to exercise production request validation.
        client.app.state.rag=RagService(AsyncMock(),AsyncMock())
        response=client.post("/internal/rag/retrieve",headers=headers,json={"query":"PRIVATE-SOURCE"})
        assert response.status_code==422 and "PRIVATE-SOURCE" not in response.text
        response=client.post("/internal/rag/prepare",headers=headers,content=b"x"*(8*1024*1024+1))
        assert response.status_code==413
        assert client.get("/ready").json()["rag"]=="disabled"


def test_selector_bridge_owns_db_loop_and_closes():
    import threading
    async def run():
        origin=threading.get_ident()
        class Repo:
            async def open(self):self.thread=threading.get_ident()
            async def identity(self):return threading.get_ident()
            async def close(self):pass
        proxy=SelectorRepository();await proxy.open(Repo)
        assert await proxy.identity()!=origin
        await proxy.close();assert not proxy.thread.is_alive()
    asyncio.run(run())


def test_rag_openapi_contract_does_not_drift():
    from scripts.export_document_contract import document_contract, ROOT
    assert json.loads((ROOT/"contracts/rag-indexing.openapi.json").read_text(encoding="utf-8"))==document_contract("/internal/rag/")


def test_source_unit_filter_pins_index_even_when_pages_match():
    async def run():
        repo, embedding = AsyncMock(), AsyncMock()
        embedding.embed.return_value = [[1.] + [0.] * 767]
        first, second = uuid4(), uuid4()
        req = RetrieveRequest(owner_id=uuid4(), profile_id=current_profile().profile_id,
            index_ids=[first, second], query="LIFO", source_units=[
                {"index_id": str(second), "kind": "PAGE", "position": 1},
            ])
        chunk = chunk_document(first, source())[0]
        common = {**chunk.model_dump(), "document_id": uuid4(), "version_id": uuid4(),
            "source_sha256": "a" * 64, "similarity": .9}
        repo.search.return_value = [{**common, "index_id": first}, {**common, "index_id": second}]
        result = await RagService(repo, embedding).run("retrieve", req)
        assert [item.index_id for item in result.chunks] == [second]
        assert repo.search.call_args.kwargs["source_units"] == [
            {"index_id": str(second), "kind": "PAGE", "position": 1},
        ]
        # Filtering remains optional; omitting identity within a supplied filter is invalid.
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            RetrieveRequest.model_validate({**req.model_dump(), "source_units": [{"kind": "PAGE", "position": 1}]})
    asyncio.run(run())


def test_sql_source_unit_filter_includes_index_identity():
    from app.repositories.vector_repository import VectorRepository
    from unittest.mock import MagicMock
    async def run():
        db = AsyncMock()
        db.execute.return_value.fetchall.return_value = []
        repository = object.__new__(VectorRepository)
        repository.pool = MagicMock()
        repository.pool.connection.return_value.__aenter__.return_value = db
        index = uuid4()
        units = [{"index_id": str(index), "kind": "PAGE", "position": 1}]
        await repository.search(uuid4(), current_profile().profile_id, [index], [1.] + [0.] * 767, units)
        sql, params = db.execute.call_args.args
        assert "u.index_id=c.index_id" in sql and "u(index_id uuid,kind text,position integer)" in sql
        assert json.loads(params[4]) == units and json.loads(params[5]) == units
    asyncio.run(run())

@pytest.mark.parametrize("refund", [False, True])
def test_lease_refund_sql_is_single_decrement_and_token_fenced(refund):
    from unittest.mock import MagicMock
    from app.repositories.vector_repository import VectorRepository
    async def run():
        req, token = command(), uuid4()
        repo = object.__new__(VectorRepository)
        db = AsyncMock()
        connection = MagicMock()
        connection.__aenter__.return_value = db
        repo.pool = MagicMock()
        repo.pool.connection.return_value = connection
        repo._scoped = AsyncMock(return_value={"attempt_count": 3})
        cursor = AsyncMock()
        db.execute.return_value = cursor
        cursor.fetchone.side_effect = [{"lease": 1}, {"n": 1}]
        writer = AsyncMock()
        writer_context = MagicMock()
        writer_context.__aenter__.return_value = writer
        db.cursor = MagicMock(return_value=writer_context)
        await repo.save(req, token, [], refund_attempt=refund)
        save_query, save_args = db.execute.await_args.args
        normalized = " ".join(save_query.split())
        assert "attempt_count=attempt_count-%s" in normalized
        assert "WHERE id=%s AND lease_token=%s" in normalized
        assert save_args == (1, 1, int(refund), req.index_id, token)
        assert "lease_expires_at>clock_timestamp()" in db.execute.await_args_list[0].args[0]
        # All finalizers, including repeated/stale ones, require the exact live token.
        await repo.release(req.index_id, token, refund_attempt=refund)
        await repo.release(req.index_id, uuid4(), refund_attempt=refund)
        for call in db.execute.await_args_list[-2:]:
            query, args = call.args
            assert "attempt_count=attempt_count-%s" in query
            assert "WHERE id=%s AND lease_token=%s" in query
            assert "lease_token=NULL" in query
            assert args[0] == int(refund) and args[1] == req.index_id
        assert db.execute.await_args_list[-2].args[1][2] == token
        assert db.execute.await_args_list[-1].args[1][2] != token
        # Intermediate writes advance counts without releasing the lease or publishing READY.
        cursor.fetchone.side_effect = [{"lease": 1}, {"n": 1}]
        await repo.save(req, token, [(uuid4(), [1.] * 768)], keep_lease=True)
        partial_query, partial_args = db.execute.await_args.args
        assert "completed_chunks=%s" in partial_query and "WHERE id=%s AND lease_token=%s" in partial_query
        assert all(term not in partial_query for term in ("status=", "lease_token=NULL", "attempt_count="))
        assert partial_args == (1, req.index_id, token)
        # A lost/expired lease cannot checkpoint or finalize.
        for keep_lease in (False, True):
            db.execute.reset_mock()
            writer.executemany.reset_mock()
            cursor.fetchone.side_effect = [None]
            with pytest.raises(RagError, match="RAG_LEASE_LOST"):
                await repo.save(req, token, [], keep_lease=keep_lease)
            assert db.execute.await_count == 1
            writer.executemany.assert_not_awaited()
    asyncio.run(run())
