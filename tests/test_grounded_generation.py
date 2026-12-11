"""RAG generation checks against exact source evidence, without external services."""
import asyncio
import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app
from app.schemas.grounded_generation import GroundedGenerateRequest
from app.schemas.rag import PrepareIndexRequest
from app.services.grounded_generation import GroundedGeneration
from app.services.question_generator import QuestionGenerator
from app.providers.base import ProviderTimeoutError
from tests.rag_http_fixture import Repository, Embedding
from app.services.retrieval import RagService
from tests.test_rag import command, source

TOKEN="grounded-fixture-token"
SOURCE="A stack uses the Last In First Out (LIFO) principle."

class Provider:
    def __init__(self):self.calls=0;self.change=lambda q:q;self.callback=None;self.slow=False
    async def generate_grounded(self,prompt):
        self.calls+=1
        if self.slow:await asyncio.sleep(99)
        if self.callback:await self.callback()
        data=json.loads(prompt.split("Reference JSON follows:\n",1)[1]);chunk=data["excerpts"][0]
        question={"question_text":"Which ordering principle does a stack use?","options":[{"text":text,"isCorrect":i==0} for i,text in enumerate(["LIFO","FIFO","Random","Sorted"])],"citations":[{"chunk_id":chunk["chunk_id"],"quote":chunk["text"]}]}
        return json.dumps(self.change({"questions":[question]}))
    async def generate(self,prompt):raise AssertionError("No text fallback")
    async def aclose(self):pass

@pytest.fixture
def context():
    provider=Provider();repo=Repository();rag=RagService(repo,Embedding());generator=QuestionGenerator(provider)
    with TestClient(create_app(Settings(internal_api_token=TOKEN))) as client:
        client.app.state.rag=rag
        client.app.state.grounded_generator=GroundedGeneration(rag,generator)
        req=command()
        prepare=PrepareIndexRequest(**req.model_dump(),extraction=source(SOURCE))
        headers={"X-Internal-Token":TOKEN}
        assert client.post("/internal/rag/prepare",headers=headers,json=prepare.model_dump(mode="json")).status_code==200
        assert client.post("/internal/rag/step",headers=headers,json=req.model_dump(mode="json")).status_code==200
        body={"owner_id":str(req.scope.owner_id),"profile_id":req.profile_id,"index_ids":[str(req.index_id)],"query":"Stack ordering","top_k":8,"count":1,"question_format":"KNOWLEDGE"}
        yield client,provider,repo,req,body,headers,generator


def test_grounded_http_exact_evidence_and_strict_contract(context):
    client,provider,_,req,body,headers,_=context
    response=client.post("/internal/rag/generate",headers=headers,json=body)
    assert response.status_code==200,response.text
    result=response.json();assert result["contract_version"]=="rag-generation.v1" and result["quality_status"]=="UNASSESSED"
    citation=result["questions"][0]["citations"][0]
    assert citation["quote"]==SOURCE and citation["chunk"]["version_id"]==str(req.scope.version_id)
    assert provider.calls==1
    assert client.post("/internal/rag/generate",headers=headers,json={**body,"count":"1"}).status_code==422
    assert client.post("/internal/rag/generate",json=body).status_code==401

@pytest.mark.parametrize("mode",["quote","chunk","duplicate-invalid-quote","count","invalid-answer"])
def test_reject_unsupported_evidence_without_retry(context,mode):
    client,provider,_,_,body,headers,_=context
    def change(value):
        question=value["questions"][0]
        if mode=="quote":question["citations"][0]["quote"]="PRIVATE fabricated evidence"
        if mode=="chunk":question["citations"][0]["chunk_id"]=str(uuid4())
        if mode=="duplicate-invalid-quote":question["citations"].append({**question["citations"][0],"quote":"PRIVATE fabricated evidence"})
        if mode=="count":value["questions"].append({**question,"question_text":"Another distinct question?"})
        if mode=="invalid-answer":question["options"][1]["isCorrect"]=True
        return value
    provider.change=change
    response=client.post("/internal/rag/generate",headers=headers,json=body)
    assert response.status_code==502 and "PRIVATE" not in response.text
    assert response.json()["detail"]["code"]=="RAG_OUTPUT_INVALID"
    assert provider.calls==1


@pytest.mark.parametrize('issues', [None, [{'slot':1,'reason':'INSUFFICIENT_EVIDENCE'}]])
def test_grounded_empty_output_is_evidence_failure_not_invalid_json(context, issues):
    client,provider,_,_,body,headers,_=context
    provider.change=lambda value: {'questions':[], **({'unsupported_slots':issues} if issues is not None else {})}
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==422
    assert response.json()['detail']=={'code':'RAG_INSUFFICIENT_EVIDENCE','retryable':False,
                                      'diagnostics':{'issues':issues or []}}
    assert provider.calls==1


def test_partial_output_cannot_be_accepted_as_evidence_refusal(context):
    client,provider,_,_,body,headers,_=context
    provider.change=lambda value: {**value,'unsupported_slots':[{'slot':1,'reason':'INSUFFICIENT_EVIDENCE'}]}
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==502
    assert response.json()['detail']['code']=='RAG_OUTPUT_INVALID'
    assert provider.calls==1


def test_scope_before_and_after_llm(context):
    client,provider,repo,req,body,headers,_=context
    response=client.post("/internal/rag/generate",headers=headers,json={**body,"owner_id":str(uuid4())})
    assert response.status_code==404 and provider.calls==0
    async def revoke():await repo.revoke(req)
    provider.callback=revoke
    response=client.post("/internal/rag/generate",headers=headers,json=body)
    assert response.status_code==404 and provider.calls==1


def test_grounded_repeated_citation_returns_one_verified_source(context):
    client,provider,_,_,body,headers,_=context
    def change(value):
        value['questions'][0]['citations']*=3
        return value
    provider.change=change
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==200,response.text
    citations=response.json()['questions'][0]['citations']
    assert len(citations)==1 and citations[0]['quote']==SOURCE
    assert provider.calls==1


def test_citation_merge_preserves_distinct_chunks_and_rejects_excessive_span(caplog):
    from app.schemas.grounded_generation import RawCitation
    from app.schemas.rag import RetrievedChunk
    from app.services.chunking import chunk_document
    from app.services.question_generator import checked_citations,InvalidQuestionsError
    text='FIRST '+('x'*610)+' LAST'
    chunk=chunk_document(uuid4(),source(text))[0]
    evidence=RetrievedChunk(**chunk.model_dump(),index_id=uuid4(),document_id=uuid4(),version_id=uuid4(),source_sha256='a'*64,similarity=1.)
    other_chunk=chunk_document(uuid4(),source('OTHER source evidence'))[0]
    other=RetrievedChunk(**other_chunk.model_dump(),index_id=evidence.index_id,document_id=evidence.document_id,version_id=evidence.version_id,source_sha256='a'*64,similarity=1.)
    chunks={c.chunk_id:c for c in [evidence,other]}
    raw=[RawCitation(chunk_id=evidence.chunk_id,quote='FIRST'),RawCitation(chunk_id=other.chunk_id,quote='OTHER')]
    result=checked_citations(raw,chunks,slot=6,mode='planned')
    assert [c.chunk.chunk_id for c in result]==list(chunks)
    assert [c.quote for c in result]==['FIRST','OTHER']
    raw.append(RawCitation(chunk_id=evidence.chunk_id,quote='LAST'))
    with pytest.raises(InvalidQuestionsError):checked_citations(raw,chunks,slot=6,mode='planned')
    assert 'reason=citation_span_too_long mode=planned slot=6' in caplog.text
    assert 'FIRST' not in caplog.text and 'LAST' not in caplog.text


def test_citation_merge_keeps_selected_occurrence_after_combining_cluster():
    """Do not rematch a valid quote inside an earlier partial combining cluster."""
    from app.schemas.grounded_generation import RawCitation
    from app.schemas.rag import RetrievedChunk
    from app.services.chunking import chunk_document
    from app.services.question_generator import checked_citations

    chunk = chunk_document(uuid4(), source("b\na\u0301 / b\na END"))[0]
    evidence = RetrievedChunk(
        **chunk.model_dump(), index_id=uuid4(), document_id=uuid4(),
        version_id=uuid4(), source_sha256="a" * 64, similarity=1.,
    )
    result = checked_citations([
        RawCitation(chunk_id=evidence.chunk_id, quote="b a"),
        RawCitation(chunk_id=evidence.chunk_id, quote="END"),
    ], {evidence.chunk_id: evidence}, slot=1, mode="planned")
    assert result[0].quote == "b\na END"


def test_cancellation_releases_shared_generation_slot(context):
    _,provider,_,_,body,_,_=context
    async def run():
        provider.slow=True
        # Populate context via the same source manifest used by the HTTP fixture.
        from app.services.chunking import chunk_document
        from app.schemas.rag import RetrieveResponse,RetrievedChunk
        req=GroundedGenerateRequest(**body)
        chunk=chunk_document(uuid4(),source(SOURCE))[0]
        evidence=RetrievedChunk(**chunk.model_dump(),index_id=req.index_ids[0],document_id=uuid4(),version_id=uuid4(),source_sha256="a"*64,similarity=1.)
        response=RetrieveResponse(profile_id=req.profile_id,context_bytes=len(SOURCE.encode()),chunks=[evidence])
        generator=QuestionGenerator(provider,timeout_ms=20,max_concurrency=1)
        with pytest.raises(ProviderTimeoutError):await generator.generate_grounded(req,response)
        assert generator._semaphore._value==1
    asyncio.run(run())


def test_post_llm_scope_check_bypasses_rag_admission(context):
    client, provider, _, _, body, headers, _ = context
    rag = client.app.state.rag
    async def occupy_slots():
        await rag.slots.acquire()
        await rag.slots.acquire()
    provider.callback = occupy_slots
    try:
        response = client.post("/internal/rag/generate", headers=headers, json=body)
        assert response.status_code == 200, response.text
        assert provider.calls == 1
    finally:
        rag.slots.release()
        rag.slots.release()


@pytest.mark.parametrize("mode,status,code", [
    ("storage", 503, "RAG_STORAGE_UNAVAILABLE"),
    ("timeout", 504, "RAG_DEADLINE"),
])
def test_post_llm_scope_check_sanitizes_failure_and_has_own_deadline(context, monkeypatch, mode, status, code):
    client, provider, repo, _, body, headers, _ = context
    async def broken_scope(*args):
        if mode == "timeout":
            await asyncio.sleep(10)
        raise RuntimeError("PRIVATE storage details")
    async def after_llm():
        repo.validate_scope = broken_scope
    provider.callback = after_llm
    original = asyncio.wait_for
    async def bounded(awaitable, timeout):
        return await original(awaitable, .01 if timeout == 5 else timeout)
    monkeypatch.setattr(asyncio, "wait_for", bounded)
    response = client.post("/internal/rag/generate", headers=headers, json=body)
    assert response.status_code == status
    assert response.json() == {"detail": {"code": code, "retryable": False}}
    assert "PRIVATE" not in response.text
    assert provider.calls == 1


def test_grounded_question_configs_follow_requested_order(context):
    client,provider,_,_,body,headers,_=context
    def change(value):
        single=value["questions"][0]
        multiple={**single,"question_text":"Which statements describe a stack?",
            "options":[{"text":text,"isCorrect":i<2} for i,text in enumerate(["LIFO","Last in first out","FIFO","Sorted"])]}
        essay={**single,"question_text":"Write the acronym for a stack's ordering principle.",
               "options":[],"correct_answer":" LIFO "}
        value["questions"]=[multiple,essay,single]
        return value
    provider.change=change
    configs=[{"question_type":"MULTIPLE_CHOICE","question_format":"UNDERSTANDING","count":1},
             {"question_type":"ESSAY","question_format":"KNOWLEDGE","count":1},
             {"question_type":"SINGLE_CHOICE","question_format":"KNOWLEDGE","count":1}]
    legacy={k:v for k,v in body.items() if k not in ("count","question_format")}
    response=client.post("/internal/rag/generate",headers=headers,json={**legacy,"question_configs":configs})
    assert response.status_code==200,response.text
    questions=response.json()["questions"]
    assert [(q["question_type"],q["question_format"]) for q in questions]==[
        ("MULTIPLE_CHOICE","UNDERSTANDING"),("ESSAY","KNOWLEDGE"),("SINGLE_CHOICE","KNOWLEDGE")]
    assert questions[1]["options"]==[] and questions[1]["correct_answer"]=="LIFO"
    assert questions[1]["citations"][0]["quote"]==SOURCE
    assert questions[0]["correct_answer"] is questions[2]["correct_answer"] is None
    # A swapped answer pattern violates the requested slot types and is rejected.
    provider.change=lambda value:{"questions":list(reversed(change(value)["questions"]))}
    response=client.post("/internal/rag/generate",headers=headers,json={**legacy,"question_configs":configs})
    assert response.status_code==502 and response.json()["detail"]["code"]=="RAG_OUTPUT_INVALID"
    assert client.post("/internal/rag/generate",headers=headers,json={**body,"question_configs":configs}).status_code==422


def test_quote_drift_maps_to_exact_source_span(context):
    client,provider,_,_,body,headers,_=context
    def change(value):
        citation=value["questions"][0]["citations"][0]
        citation["quote"]="  "+citation["quote"].replace(" ","\n  ")+" "
        return value
    provider.change=change
    response=client.post("/internal/rag/generate",headers=headers,json=body)
    assert response.status_code==200,response.text
    assert response.json()["questions"][0]["citations"][0]["quote"]==SOURCE


@pytest.mark.parametrize("quote,text,expected",[
    ("LIFO","Stack uses LIFO.","LIFO"),
    ("a\u0300\u0315", "__ a\u0315\u0300 __", "a\u0315\u0300"),
    ("b a", "b \u00e1 / b\na", "b\na"),
    ("b a", "b a\u0301 / b\na", "b\na"),
    ("a", "a\u0301", None),
    ("\u0301", "a\u0301", None),
    ("\uac01", "__ \u1100\u1161\u11a8 __", "\u1100\u1161\u11a8"),
    ("Ngăn xếp hoạt động theo nguyên tắc LIFO","Ngăn xếp hoạt động theo\nnguyên tắc  LIFO.","Ngăn xếp hoạt động theo\nnguyên tắc  LIFO"),
    ("Ngăn xếp","__NFD__Ngăn xếp dùng LIFO","__NFD__Ngăn xếp"),
    ("hoat dong","Ngăn xếp hoạt động",None),
    ("Ng","Ngăn","Ng"),
    ("Nga","Ngăn",None),
    ("   ","Ngăn",None),
    ("FIFO","Stack uses LIFO.",None),
])
def test_locate_quote(quote,text,expected):
    import unicodedata
    from app.services.question_generator import locate_quote
    if text.startswith("__NFD__"):
        text=unicodedata.normalize("NFD",text[7:])
        expected=unicodedata.normalize("NFD",expected[7:])
    result=locate_quote(quote,text)
    assert (text[slice(*result)] if result is not None else None)==expected

def test_outer_deadline_is_configurable(context):
    client,provider,_,_,body,_,generator=context
    rag=client.app.state.rag
    async def run():
        slow=GroundedGeneration(rag,generator,timeout_ms=20)
        async def never(request):await asyncio.sleep(99)
        slow._generate=never
        with pytest.raises(ProviderTimeoutError):await slow.generate(GroundedGenerateRequest(**body))
        assert slow._timeout_seconds==0.02 and GroundedGeneration(rag,generator)._timeout_seconds==75
    asyncio.run(run())
