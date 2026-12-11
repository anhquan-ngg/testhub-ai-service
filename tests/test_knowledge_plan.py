"""Full-source planning and per-cell evidence boundaries, without paid providers."""
import asyncio
import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app
from app.schemas.document import ExtractionResult
from app.schemas.rag import PrepareIndexRequest
from app.services.chunking import chunk_document
from app.services.content_map import content_map
from app.services.grounded_generation import GroundedGeneration
from app.services.question_generator import QuestionGenerator
from app.services.retrieval import RagService
from tests.rag_http_fixture import Repository, Embedding
from tests.test_rag import command


def extracted(texts):
    return ExtractionResult(contract_version='document-extraction.v1',source_type='PDF',source_sha256='a'*64,parser_version='fixture',include_notes=False,status='EXTRACTED',unit_count=len(texts),spans=[{'kind':'PAGE','position':i+1,'text':text} for i,text in enumerate(texts)],warnings=[])


def outline(texts):
    req=command()
    chunks=[{**chunk.model_dump(),'document_id':req.scope.document_id,'version_id':req.scope.version_id,'source_sha256':'a'*64} for chunk in chunk_document(req.index_id,extracted(texts))]
    return content_map(req.index_id,'Data structures',chunks)


def test_outline_reads_all_units_and_unbounded_numbered_hierarchy():
    texts=['Chapter 1: Structures\nStack uses LIFO.']+[f"{'.'.join(['1']*depth)} Nested level {depth}\nStack example." for depth in range(2,22)]
    result=outline(texts)
    assert len(result.source_units)==21
    assert len(result.nodes)==21
    assert sum(node.parent_id is None for node in result.nodes)==1
    assert result.nodes[0].parent_id is None
    assert all(node.parent_id==parent.id for parent,node in zip(result.nodes,result.nodes[1:]))
    assert result.nodes[-1].source_units[0].position==21
    assert all(node.origin=='HEADING' for node in result.nodes)


def test_missing_outline_proposes_reviewable_page_topics_including_late_pages():
    result=outline([f'Topic page {i}\nExplain concept {i}.' for i in range(1,13)])
    assert len(result.source_units)==12
    assert 'INFERRED_TOPICS' in result.warnings
    assert any(node.name=='Topic page 12' for node in result.nodes)
    assert all(node.origin=='INFERRED' for node in result.nodes)


def test_same_named_chapter_and_local_section_remain_parent_and_child():
    result=outline(['Part 2: Normalization\nFirst normal form.','3. Normalization\nSecond normal form.'])
    assert len(result.nodes)==2
    parent,child=result.nodes
    assert parent.parent_id is None
    assert child.parent_id==parent.id
    assert parent.name==child.name=='Normalization'
    assert 'DUPLICATE_TOPIC_NAMES_DISAMBIGUATED' not in result.warnings

@pytest.mark.parametrize("title", ['Phần cứng máy tính', 'Partition tables', 'Chapter iv: Topic', 'Chapter IVORY', 'Chapter 12abc'])
def test_non_headings_do_not_match_chapter_prefixes(title):
    result = outline([title + '\nExplanation of the topic.'])
    assert all(node.origin == 'INFERRED' for node in result.nodes)


@pytest.mark.parametrize("title", ['pHầN IV: Chủ đề', 'CHAPTER 12: Topic', 'part M: Topic'])
def test_chapter_keywords_are_case_insensitive_but_codes_are_not(title):
    result = outline([title + '\nExplanation of the topic.'])
    assert any(node.origin == 'HEADING' for node in result.nodes)


def test_multiline_chapter_titles_and_repeated_page_headers():
    result=outline(['CHƯƠNG 1\nCấu trúc dữ liệu\nNội dung chương.'])
    assert result.nodes[0].name=='Cấu trúc dữ liệu'
    result=outline(['University course\nStack ordering','University course\nQueue ordering','University course\nTree traversal'])
    assert {node.name for node in result.nodes if node.parent_id}=={'Stack ordering','Queue ordering','Tree traversal'}


def test_numbered_slide_continuations_merge_sources_and_keep_first_evidence():
    result=outline([
        'Chapter 3: Object creation\n3.2. Constructor method\nInitialize fields.',
        '3.2. Constructor method(2)\nConstructor parameters.',
        '3.2. Constructor method (3)\nAccess control.',
        '3.2. Constructor method (4)\nDefault constructor.',
        '3.3. Object declaration and initialization(2)\nObject references.',
        '3.3. Object declaration and initialization (3)\nArrays of objects.',
    ])
    constructors=[n for n in result.nodes if n.name=='Constructor method']
    assert len(constructors)==1
    assert [u.position for u in constructors[0].source_units]==[1,2,3,4]
    assert constructors[0].evidence=='3.2. Constructor method'
    objects=[n for n in result.nodes if n.name=='Object declaration and initialization']
    assert len(objects)==1 and [u.position for u in objects[0].source_units]==[5,6]
    assert len(result.nodes)==3
    assert {u.position for u in result.nodes[0].source_units}==set(range(1,7))


def test_continuation_can_shorten_same_section_title_without_merging_other_sections():
    result=outline([
        '1.1. Abstraction\nDefinition.',
        '1.2. Abstraction in OOP\nObjects in reality.',
        '1.2. Abstraction (3)\nEssential properties.',
        '1.2. Abstraction (4)\nClasses represent entities.',
        '1.3. Abstraction (2)\nA different section.',
    ])
    oop=[n for n in result.nodes if n.name=='Abstraction in OOP']
    assert len(oop)==1 and [u.position for u in oop[0].source_units]==[2,3,4]
    assert len(result.nodes)==3
    assert len({n.id for n in result.nodes})==3


def test_inferred_continuations_normalize_case_spacing_unicode_and_keep_notes():
    req=command()
    document=extracted(['Constructor method\nInitialize fields.',
                        'Constructor   method(2)\nConstructor parameters.',
                        'CONSTRUCTOR METHOD （ 3 ）\nDefault constructor.'])
    document.include_notes=True
    document.spans.append(type(document.spans[0])(kind='NOTES',position=3,text='Constructor method (4)\nSpeaker explanation.'))
    chunks=[{**c.model_dump(),'document_id':req.scope.document_id,'version_id':req.scope.version_id,'source_sha256':'a'*64} for c in chunk_document(req.index_id,document)]
    first=content_map(req.index_id,'OOP',chunks)
    assert first==content_map(req.index_id,'OOP',list(reversed(chunks)))
    assert len(first.nodes)==2
    child=next(n for n in first.nodes if n.parent_id)
    assert child.name=='Constructor method'
    assert {(u.kind,u.position) for u in child.source_units}=={('PAGE',1),('PAGE',2),('PAGE',3),('NOTES',3)}


def test_same_titles_under_distinct_chapters_and_named_qualifiers_stay_separate():
    result=outline([
        'Chapter 1: Java\n1.1. Constructor method\nJava example.',
        '1.1. Constructor method (2)\nJava continuation.',
        'Chapter 2: C++\n2.1. Constructor method\nC++ example.',
        '2.1. Constructor method (2)\nC++ continuation.',
        '2.2. Constructor method (Java)\nNamed qualifier.',
        '2.3. Complexity O(n)\nComplexity notation.',
    ])
    constructors=[n for n in result.nodes if n.name=='Constructor method']
    assert len(constructors)==2 and constructors[0].parent_id!=constructors[1].parent_id
    assert [u.position for u in constructors[0].source_units]==[1,2]
    assert [u.position for u in constructors[1].source_units]==[3,4]
    assert any(n.name=='Constructor method (Java)' for n in result.nodes)
    assert any(n.name=='Complexity O(n)' for n in result.nodes)


def test_outline_endpoint_returns_merged_topic_with_all_source_units():
    req=command()
    document=extracted(['2.1. Encapsulation\nInternal and external views.',
                        '2.1. Encapsulation (2)\nAttributes and methods.'])
    chunks=[{**c.model_dump(),'document_id':req.scope.document_id,'version_id':req.scope.version_id,'source_sha256':'a'*64} for c in chunk_document(req.index_id,document)]
    repository=AsyncMock()
    repository.outline_chunks.return_value=chunks
    with TestClient(create_app(Settings(internal_api_token='outline-fixture'))) as client:
        client.app.state.rag=RagService(repository,Embedding())
        response=client.post('/internal/rag/outline',headers={'X-Internal-Token':'outline-fixture'},json={
            'owner_id':str(req.scope.owner_id),'index_id':str(req.index_id),
            'profile_id':req.profile_id,'title':'OOP'})
        assert response.status_code==200,response.text
        nodes=response.json()['nodes']
        assert len(nodes)==1 and nodes[0]['name']=='Encapsulation'
        assert nodes[0]['source_units']==[{'kind':'PAGE','position':1},{'kind':'PAGE','position':2}]
        repository.outline_chunks.assert_awaited_once_with(req.scope.owner_id,req.profile_id,req.index_id)


def test_evidence_check_endpoint_flags_toc_only_and_substantive_items():
    req=command()
    document=extracted(['3.2. Web API\n3.2.1. Entity Framework',
                        'RESTful API exposes resources through HTTP verbs and status codes. '
                        'An HTTP GET request returns a representation without changing the stored resource.'])
    chunks=[{**c.model_dump(),'document_id':req.scope.document_id,'version_id':req.scope.version_id,'source_sha256':'a'*64} for c in chunk_document(req.index_id,document)]
    repository=AsyncMock()
    repository.outline_chunks.return_value=chunks
    unit=lambda position:{'kind':'PAGE','position':position}
    with TestClient(create_app(Settings(internal_api_token='outline-fixture'))) as client:
        client.app.state.rag=RagService(repository,Embedding())
        response=client.post('/internal/rag/evidence-check',headers={'X-Internal-Token':'outline-fixture'},json={
            'owner_id':str(req.scope.owner_id),'index_id':str(req.index_id),'profile_id':req.profile_id,
            'items':[{'id':'toc','source_units':[unit(1)]},{'id':'body','source_units':[unit(2)]},
                     {'id':'missing','source_units':[unit(9)]}]})
        assert response.status_code==200,response.text
        result={item['id']:item for item in response.json()['items']}
        assert result['toc']['status']=='NO_TEXT' and result['body']['status']=='OK'
        assert result['missing']['status']=='SOURCE_MISSING' and result['missing']['unit_count']==0

@pytest.mark.parametrize('kind,level,expected', [
    ('SINGLE_CHOICE', 'KNOWLEDGE', 'OK'),
    ('MULTIPLE_CHOICE', 'KNOWLEDGE', 'INSUFFICIENT_DEPTH'),
    ('ESSAY', 'KNOWLEDGE', 'OK'),
    ('ESSAY', 'APPLYING', 'INSUFFICIENT_DEPTH'),
    ('SINGLE_CHOICE', 'APPLYING', 'INSUFFICIENT_DEPTH'),
])
def test_local_evidence_considers_type_level_and_deduplicates_facts(kind, level, expected):
    from app.schemas.knowledge_plan import EvidenceCheckItem
    from app.services.content_map import check_evidence
    req = command()
    text = ('An access token is a credential that allows the client to request a protected '
            'resource until its expiration time. ')
    chunks = [{**c.model_dump(), 'document_id': req.scope.document_id,
               'version_id': req.scope.version_id, 'source_sha256': 'a' * 64}
              for c in chunk_document(req.index_id, extracted([text * 8]))]
    item = EvidenceCheckItem(id='row', source_units=[{'kind': 'PAGE', 'position': 1}],
                             question_type=kind, question_format=level)
    result = check_evidence(chunks, [item])[0]
    assert result['status'] == expected and result['fact_count'] == 1


def test_local_evidence_rejects_many_headings_and_tracks_only_selected_ocr():
    from app.schemas.document import OcrPage
    from app.schemas.knowledge_plan import EvidenceCheckItem
    from app.services.content_map import check_evidence
    req = command()
    body = ('1. A parameterized query prevents user input from changing the SQL command structure.\n'
            '2. The database driver stores the values separately from the executable statement.\n'
            '3. The server must validate the input type and length before executing the database query.\n'
            '4. An allowlist provides safe choices when the application supports dynamic column names.')
    titles = '\n'.join(f'{i}. Unsafe management interfaces and privacy problems' for i in range(1, 30))
    chunks = [{**c.model_dump(), 'document_id': req.scope.document_id,
               'version_id': req.scope.version_id, 'source_sha256': 'a' * 64}
              for c in chunk_document(req.index_id, extracted([titles, body]))]
    items = [EvidenceCheckItem(id=str(p), source_units=[{'kind': 'PAGE', 'position': p}],
                              question_type='MULTIPLE_CHOICE', question_format='APPLYING') for p in (1, 2)]
    result = check_evidence(chunks, items, [1, 2], [OcrPage(position=1, status='PENDING'),
                                                   OcrPage(position=2, status='COMPLETED')])
    assert [item['status'] for item in result] == ['OCR_INCOMPLETE', 'OK']
    assert check_evidence(chunks, items)[0]['status'] in {'TITLE_ONLY', 'NO_TEXT'}
    assert result[1]['fact_count'] == 4


def test_local_evidence_joins_wrapped_prose_without_merging_heading_lists():
    from app.services.content_map import substantive_facts
    prose = ('An access token is a credential that allows\n'
             'the client to request a protected resource until its expiration time.\n'
             'The server must validate the token before\n'
             'returning the protected data to the requesting application.')
    assert len(substantive_facts(prose)) == 2
    assert substantive_facts('Management interfaces\nprivacy problems\nsoftware components') == set()
    assert substantive_facts('Software is a service\n\nexternal components') == set()

class Provider:
    def __init__(self):self.calls=0;self.borrow=False;self.callback=None;self.wrong_answers=False
    async def generate_grounded(self,prompt):
        self.calls+=1
        slots=json.loads(prompt.split('Slots:\n',1)[1]);questions=[]
        for i,slot in enumerate(slots):
            chunk=slots[0 if self.borrow else i]['excerpts'][0]
            essay=slot['question_type']=='ESSAY'
            assert slot['index']==i+1 and slot['option_count']==(0 if essay else 4)
            assert 'cognitive_level' not in slot and slot['cognitive_task'].split(':')[0] in ('Recall','Understand','Apply','Analyze/evaluate')
            assert 'cognitive_task' in prompt and 'unsupported_slots' in prompt
            correct=slot['correct_option_count']
            assert correct=={'ESSAY':0,'SINGLE_CHOICE':1,'MULTIPLE_CHOICE':2}[slot['question_type']]
            assert correct+slot['incorrect_option_count']==slot['option_count']
            questions.append({'question_text':f'Question {i}: {slot["knowledge"]}?','options':[{'text':str(j),'isCorrect':j<(1 if self.wrong_answers else correct)} for j in range(slot['option_count'])],'citations':[{'chunk_id':chunk['chunk_id'],'quote':chunk['text']}],**({'correct_answer':' FIFO '} if essay else {})})
        if self.callback:await self.callback()
        return json.dumps({'questions':questions})
    async def generate(self,prompt):raise AssertionError('No text fallback')
    async def aclose(self):pass


@pytest.fixture
def planned():
    repo=Repository();rag=RagService(repo,Embedding());provider=Provider();req=command();headers={'X-Internal-Token':'knowledge-plan-test'}
    with TestClient(create_app(Settings(internal_api_token='knowledge-plan-test'))) as client:
        client.app.state.rag=rag;client.app.state.grounded_generator=GroundedGeneration(rag,QuestionGenerator(provider))
        source=PrepareIndexRequest(**req.model_dump(),extraction=extracted(['Stack uses LIFO.','Queue uses FIFO.']))
        assert client.post('/internal/rag/prepare',headers=headers,json=source.model_dump(mode='json')).status_code==200
        assert client.post('/internal/rag/step',headers=headers,json=req.model_dump(mode='json')).status_code==200
        configs=[{'question_type':'SINGLE_CHOICE','question_format':'KNOWLEDGE','count':1}]*2
        body={'owner_id':str(req.scope.owner_id),'profile_id':req.profile_id,'index_ids':[str(req.index_id)],'query':'Data structures','top_k':8,'question_configs':configs,'plan_items':[{**config,'id':f'cell-{i}','knowledge_title':title,'objective':f'Explain {title}','source_units':[{'kind':'PAGE','position':i+1}]} for i,(config,title) in enumerate(zip(configs,['Stack','Queue']))]}
        yield client,provider,repo,req,body,headers


def test_planned_essay_is_bound_to_its_slot_citations_and_refusal(planned, monkeypatch):
    client, provider, _, _, body, headers = planned
    body['question_configs'][1] = {**body['question_configs'][1], 'question_type': 'ESSAY'}
    body['plan_items'][1]['question_type'] = 'ESSAY'
    response = client.post('/internal/rag/generate', headers=headers, json=body)
    assert response.status_code == 200, response.text
    choice, essay = response.json()['questions']
    assert choice['correct_answer'] is None and len(choice['options']) == 4
    assert (essay['question_type'], essay['question_format'], essay['plan_item_id']) == ('ESSAY', 'KNOWLEDGE', 'cell-1')
    assert essay['options'] == [] and essay['correct_answer'] == 'FIFO'
    assert essay['citations'][0]['quote'] == 'Queue uses FIFO.'

    provider.borrow = True
    response = client.post('/internal/rag/generate', headers=headers, json=body)
    assert response.status_code == 502
    assert response.json()['detail']['code'] == 'RAG_OUTPUT_INVALID'

    async def refuse(prompt):
        provider.calls += 1
        return json.dumps({'questions': [], 'unsupported_slots': [{'slot': 2, 'reason': 'INSUFFICIENT_EVIDENCE'}]})

    monkeypatch.setattr(provider, 'generate_grounded', refuse)
    response = client.post('/internal/rag/generate', headers=headers, json=body)
    assert response.status_code == 422
    assert response.json()['detail'] == {
        'code': 'RAG_INSUFFICIENT_EVIDENCE', 'retryable': False,
        'diagnostics': {'issues': [{'slot': 2, 'reason': 'INSUFFICIENT_EVIDENCE'}]},
    }
    assert provider.calls == 3


@pytest.mark.parametrize('use_plan', [False, True])
def test_rag_english_options_do_not_conflict_with_default_language(planned, monkeypatch, use_plan):
    client, provider, _, _, body, headers = planned
    prompts = []

    async def refuse(prompt):
        prompts.append(prompt)
        return json.dumps({'questions': [], 'unsupported_slots': []})

    monkeypatch.setattr(provider, 'generate_grounded', refuse)
    if not use_plan:
        body.pop('plan_items')
    body['generation_options'] = {'output_language': 'en'}
    response = client.post('/internal/rag/generate', headers=headers, json=body)
    assert response.status_code == 422
    assert response.json()['detail']['code'] == 'RAG_INSUFFICIENT_EVIDENCE'
    assert len(prompts) == 1
    assert 'Write every question and option in English.' in prompts[0]
    assert 'Create Vietnamese' not in prompts[0]


@pytest.mark.parametrize('unsupported_slots', [None, [], [{'slot': 2, 'reason': 'INSUFFICIENT_EVIDENCE'}]])
def test_evidence_refusal_is_actionable_without_retry_or_source_leaks(planned, monkeypatch, caplog, unsupported_slots):
    client,provider,_,_,body,headers=planned
    async def refuse(prompt):
        provider.calls+=1
        payload={'questions':[]}
        if unsupported_slots is not None:
            payload['unsupported_slots']=unsupported_slots
        return json.dumps(payload)
    monkeypatch.setattr(provider,'generate_grounded',refuse)
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==422
    assert response.json()['detail']=={
        'code':'RAG_INSUFFICIENT_EVIDENCE','retryable':False,
        'diagnostics':{'issues':unsupported_slots or []},
    }
    assert provider.calls==1
    assert 'generation_insufficient_evidence mode=planned' in caplog.text
    for private in ['Stack','Queue',headers['X-Internal-Token']]:
        assert private not in caplog.text and private not in response.text

@pytest.mark.parametrize('issues', [
    [{'slot':3,'reason':'INSUFFICIENT_EVIDENCE'}],
    [{'slot':True,'reason':'INSUFFICIENT_EVIDENCE'}],
    [{'slot':1,'reason':'private-provider-output'}],
    [{'slot':1,'reason':'INSUFFICIENT_EVIDENCE','source':'private-provider-output'}],
    [{'slot':1,'reason':'INSUFFICIENT_EVIDENCE'}]*2,
])
def test_refusal_rejects_untrusted_or_out_of_request_slot_metadata(planned, monkeypatch, caplog, issues):
    client,provider,_,_,body,headers=planned
    async def refuse(prompt):
        provider.calls+=1
        return json.dumps({'questions':[], 'unsupported_slots':issues})
    monkeypatch.setattr(provider,'generate_grounded',refuse)
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==502
    assert response.json()['detail']=={'code':'RAG_OUTPUT_INVALID','retryable':False}
    assert provider.calls==1
    assert 'private-provider-output' not in caplog.text+response.text


@pytest.mark.parametrize("after_model", [False, True])
@pytest.mark.parametrize("typed_error", [False, True])
def test_planned_storage_retry_is_only_safe_before_model(planned, after_model, typed_error):
    """A scope storage failure after generate_planned must not authorize another paid call."""
    from app.services.rag_errors import RagError

    client, provider, repo, _, body, headers = planned

    async def broken_scope(*args):
        if typed_error:
            raise RagError("RAG_STORAGE_UNAVAILABLE", 503, True)
        raise RuntimeError("PRIVATE storage details")

    async def break_scope():
        repo.validate_scope = broken_scope

    if after_model:
        provider.callback = break_scope
    else:
        repo.validate_scope = broken_scope
    response = client.post('/internal/rag/generate', headers=headers, json=body)
    assert response.status_code == 503
    assert response.json() == {"detail": {
        "code": "RAG_STORAGE_UNAVAILABLE", "retryable": not after_model,
    }}
    assert provider.calls == int(after_model)


def test_each_cell_uses_own_sources_and_server_assigns_plan_ids(planned):
    client,provider,_,_,body,headers=planned
    result=client.post('/internal/rag/generate',headers=headers,json=body)
    assert result.status_code==200,result.text
    questions=result.json()['questions']
    assert [q['plan_item_id'] for q in questions]==['cell-0','cell-1']
    assert [q['citations'][0]['chunk']['position'] for q in questions]==[1,2]
    assert all(q['correct_answer'] is None for q in questions)
    assert provider.calls==1


@pytest.mark.parametrize('wrong_answers',[False,True])
def test_planned_mixed_answers_have_explicit_budgets_and_safe_diagnostics(planned,caplog,wrong_answers):
    client,provider,_,_,body,headers=planned
    body['question_configs']=[dict(c) for c in body['question_configs']]
    body['question_configs'][1]['question_type']='MULTIPLE_CHOICE'
    body['plan_items'][1]['question_type']='MULTIPLE_CHOICE'
    provider.wrong_answers=wrong_answers
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert provider.calls==1
    if wrong_answers:
        assert response.status_code==502
        assert response.json()['detail']['code']=='RAG_OUTPUT_INVALID'
        assert 'reason=answers slot=2 question_type=MULTIPLE_CHOICE correct_count=1 option_count=4' in caplog.text
        assert 'Stack' not in caplog.text and 'Queue' not in caplog.text
    else:
        assert response.status_code==200,response.text
        assert [sum(o['isCorrect'] for o in q['options']) for q in response.json()['questions']]==[1,2]


@pytest.mark.parametrize('answer_counts', [(1,1,2),(1,1,3),(2,1,2),(1,1,1)])
def test_expanded_plan_slots_keep_order_types_and_answer_rules(planned,monkeypatch,answer_counts):
    client,provider,_,_,body,headers=planned
    configs=[{'question_type':'SINGLE_CHOICE','question_format':'KNOWLEDGE','count':2},
             {'question_type':'MULTIPLE_CHOICE','question_format':'APPLYING','count':1}]
    body['question_configs']=configs
    for item,config in zip(body['plan_items'],configs):
        item.update(config)
    original=provider.generate_grounded
    async def generate(prompt):
        value=json.loads(await original(prompt))
        for question,correct in zip(value['questions'],answer_counts):
            for index,option in enumerate(question['options']):
                option['isCorrect']=index<correct
        return json.dumps(value)
    monkeypatch.setattr(provider,'generate_grounded',generate)
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert provider.calls==1
    if answer_counts not in [(1,1,2),(1,1,3)]:
        assert response.status_code==502
        assert response.json()['detail']=={'code':'RAG_OUTPUT_INVALID','retryable':False}
        return
    assert response.status_code==200,response.text
    questions=response.json()['questions']
    assert [q['plan_item_id'] for q in questions]==['cell-0','cell-0','cell-1']
    assert [q['citations'][0]['chunk']['position'] for q in questions]==[1,1,2]
    assert [(q['question_type'],q['question_format']) for q in questions]==[
        ('SINGLE_CHOICE','KNOWLEDGE'),('SINGLE_CHOICE','KNOWLEDGE'),('MULTIPLE_CHOICE','APPLYING')]
    assert [sum(o['isCorrect'] for o in q['options']) for q in questions]==list(answer_counts)


def test_planned_questions_mixed_with_refusals_are_invalid(planned,monkeypatch):
    client,provider,_,_,body,headers=planned
    original=provider.generate_grounded
    async def partial(prompt):
        value=json.loads(await original(prompt))
        value['questions']=value['questions'][:1]
        value['unsupported_slots']=[{'slot':2,'reason':'INSUFFICIENT_EVIDENCE'}]
        return json.dumps(value)
    monkeypatch.setattr(provider,'generate_grounded',partial)
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==502
    assert response.json()['detail']=={'code':'RAG_OUTPUT_INVALID','retryable':False}
    assert provider.calls==1


def test_multi_index_plan_is_rejected_before_provider_call(planned):
    client,provider,_,_,body,headers=planned
    body['index_ids'].append(str(uuid4()))
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==422
    assert provider.calls==0


@pytest.mark.parametrize('source,target',[(0,1),(1,0)])
def test_cannot_borrow_another_cells_evidence(planned,monkeypatch,source,target):
    client,provider,_,_,body,headers=planned
    original=provider.generate_grounded
    async def borrow(prompt):
        value=json.loads(await original(prompt))
        value['questions'][target]['citations']=value['questions'][source]['citations']
        return json.dumps(value)
    monkeypatch.setattr(provider,'generate_grounded',borrow)
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==502
    assert response.json()['detail']=={'code':'RAG_OUTPUT_INVALID','retryable':False}
    assert provider.calls==1


@pytest.mark.parametrize('failure,reason', [
    ('json', 'schema'),
    ('schema', 'schema'),
    ('extra', 'schema'),
    ('metadata', 'schema'),
    ('duplicate_invalid_quote', 'quote_mismatch'),
    ('unknown', 'unknown_chunk'),
    ('quote', 'quote_mismatch'),
])
def test_planned_invalid_output_logs_reason_without_source_or_provider_data(planned, monkeypatch, caplog, failure, reason):
    client,provider,_,_,body,headers=planned
    original=provider.generate_grounded
    async def invalid_output(prompt):
        result=json.loads(await original(prompt))
        if failure=='json':
            return 'private-provider-output: invalid JSON'
        question=result['questions'][0]
        if failure=='schema':
            question['question_text']={'private-provider-output':'not a string'}
        elif failure=='extra':
            result['private-provider-output']='not an allowed field'
        elif failure=='metadata':
            question['plan_item_id']='private-provider-output'
        elif failure=='duplicate_invalid_quote':
            question['citations'].append({**question['citations'][0], 'quote':'private-provider-output: unsupported quote'})
        elif failure=='unknown':
            question['citations'][0]['chunk_id']=str(uuid4())
        elif failure=='quote':
            question['citations'][0]['quote']='private-provider-output: unsupported quote'
        return json.dumps(result)
    monkeypatch.setattr(provider,'generate_grounded',invalid_output)
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==502
    assert response.json()['detail']=={'code':'RAG_OUTPUT_INVALID','retryable':False}
    assert provider.calls==1
    assert f'generation_invalid_output reason={reason} mode=planned' in caplog.text
    if failure=='schema':
        assert 'error_count=1 errors=questions.0.question_text:string_type' in caplog.text
    if failure=='extra':
        assert 'error_count=1 errors=field:extra_forbidden' in caplog.text
    if reason!='schema':
        assert 'slot=1' in caplog.text
    for private in ['Stack','Queue','private-provider-output',headers['X-Internal-Token']]:
        assert private not in caplog.text and private not in response.text


@pytest.mark.parametrize('split_quotes',[False,True])
def test_planned_repeated_chunk_references_keep_all_verified_evidence(planned, monkeypatch, split_quotes):
    client,provider,_,_,body,headers=planned
    original=provider.generate_grounded
    async def repeated(prompt):
        value=json.loads(await original(prompt))
        for question in value['questions']:
            citation=question['citations'][0]
            question['citations']=[dict(citation),dict(citation)]
            if split_quotes:
                question['citations'][0]['quote']=citation['quote'].split()[0]
                question['citations'][1]['quote']=citation['quote'].split()[-1]
        return json.dumps(value)
    monkeypatch.setattr(provider,'generate_grounded',repeated)
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==200,response.text
    questions=response.json()['questions']
    assert [q['citations'][0]['quote'] for q in questions]==['Stack uses LIFO.','Queue uses FIFO.']
    assert all(len(q['citations'])==1 for q in questions)
    assert [q['plan_item_id'] for q in questions]==['cell-0','cell-1']
    assert provider.calls==1


@pytest.mark.parametrize('count',[1,2])
def test_missing_cell_never_falls_back_and_foreign_scope_never_calls_model(planned,caplog,count):
    client,provider,_,_,body,headers=planned
    caplog.set_level('INFO',logger='app.services.retrieval')
    body['plan_items'][1]['source_units'][0]['position']=99
    body['plan_items'][1]['count']=count
    body['question_configs']=[dict(config) for config in body['question_configs']]
    body['question_configs'][1]['count']=count
    response=client.post('/internal/rag/generate',headers=headers,json=body)
    assert response.status_code==422,response.text
    assert response.json()['detail']=={'code':'RAG_INSUFFICIENT_EVIDENCE','retryable':False,
        'diagnostics':{'issues':[{'slot':slot,'reason':'NO_RETRIEVED_CONTEXT'} for slot in range(2,2+count)]}}
    assert 'generation_retrieval mode=planned slot_start=1 slot_end=1' in caplog.text
    assert 'chunk_count=0 context_bytes=0' in caplog.text
    assert all(value not in caplog.text for value in ['Stack','Queue','Explain',headers['X-Internal-Token']])
    assert provider.calls==0
    body['owner_id']=str(uuid4())
    assert client.post('/internal/rag/generate',headers=headers,json=body).status_code==404
    assert provider.calls==0


def test_plan_rechecks_revocation_after_paid_call(planned):
    client,provider,repo,req,body,headers=planned
    async def revoke():await repo.revoke(req)
    provider.callback=revoke
    assert client.post('/internal/rag/generate',headers=headers,json=body).status_code==404
    assert provider.calls==1
