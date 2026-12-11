"""Validate the versioned NestJS fixture against the real FastAPI boundary."""

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas.question import GenerateRequest, GenerateResponse


FIXTURE_PATH = Path(__file__).resolve().parents[1] / "contracts" / "text-generation.v1.json"
TEST_TOKEN = "contract-only-internal-token-123456789"


class ContractProvider:
    """Exercise prompt/validation without a paid provider or private config."""

    def __init__(self, fixture: dict) -> None:
        self.fixture = fixture

    @staticmethod
    def slots(prompt: str) -> list[dict]:
        return json.JSONDecoder().raw_decode(prompt.split("(question_format): ", 1)[1])[0]

    @staticmethod
    def lifo_question(question_type: str) -> dict:
        if question_type == "ESSAY":
            return {"question_text": "Give the acronym for the ordering principle used by a stack.",
                    "options": [], "correct_answer": "LIFO"}
        multiple = question_type == "MULTIPLE_CHOICE"
        texts = ["LIFO", "Last In First Out", "FIFO", "Sorted"] if multiple else ["LIFO", "FIFO", "Random", "Sorted"]
        return {"question_text": "Which terms describe stack ordering?" if multiple else "Which principle does a stack use?",
                "options": [{"text": text, "isCorrect": i < (2 if multiple else 1)} for i, text in enumerate(texts)]}

    async def generate(self, prompt: str) -> str:
        slots = self.slots(prompt) if prompt.startswith("Create exam questions") else []
        fixture_questions = [{key: question[key] for key in ("question_text", "options")}
                             for question in self.fixture["internal_response"]["questions"]]
        if any(slot["question_type"] == "ESSAY" for slot in slots):
            questions = [fixture_questions[0] if slot["question_type"] == "SINGLE_CHOICE"
                         else self.lifo_question(slot["question_type"]) for slot in slots]
        else:
            questions = fixture_questions
        return json.dumps({"questions": questions}, ensure_ascii=False)

    async def generate_grounded(self, prompt: str) -> str:
        if "Slots:\n" in prompt:
            slots = json.loads(prompt.split("Slots:\n", 1)[1])
            excerpts = [slot["excerpts"] for slot in slots]
        else:
            slots = self.slots(prompt)
            data = json.loads(prompt.split("Reference JSON follows:\n", 1)[1])
            excerpts = [data["excerpts"]] * len(slots)
        questions = []
        for slot, chunks in zip(slots, excerpts, strict=True):
            chunk = chunks[0]
            questions.append({**self.lifo_question(slot["question_type"]),
                              "citations": [{"chunk_id": chunk["chunk_id"], "quote": chunk["text"]}]})
        return json.dumps({"questions": questions})

    async def aclose(self) -> None:
        pass


def build_contract_app() -> FastAPI:
    """Build the actual production routes with deterministic generation."""
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return create_app(
        Settings(gemini_api_key="fixture-only", internal_api_token=TEST_TOKEN),
        provider_factory=lambda config: ContractProvider(fixture),
    )


def test_revise_uses_shared_provider_without_rag_and_validates_draft() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    draft = fixture["internal_response"]["questions"][0]
    body = {key: draft[key] for key in ("question_text", "options", "question_type")}
    body["action"] = "STANDALONE"
    headers = {"X-Internal-Token": TEST_TOKEN}
    with TestClient(build_contract_app()) as client:
        assert client.app.state.grounded_generator is None
        assert client.post("/internal/rag/revise", json=body).status_code == 401
        response = client.post("/internal/rag/revise", json=body, headers=headers)
        assert response.status_code == 200
        assert response.json() == {key: draft[key] for key in ("question_text", "options")}
        invalid_drafts = [
            {**body, "options": [{**option, "isCorrect": False} for option in draft["options"]]},
            {**body, "question_type": "ESSAY"},
        ]
        for invalid in invalid_drafts:
            response = client.post("/internal/rag/revise", json=invalid, headers=headers)
            assert response.status_code == 422
            assert response.json() == {"detail": {"code": "RAG_INPUT_INVALID", "retryable": False}}


def test_versioned_nestjs_contract() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert fixture["version"] == "text-generation.v1"
    assert len(GenerateRequest.model_validate(fixture["internal_request"]).slots()) == 1
    GenerateResponse.model_validate_json(json.dumps(fixture["internal_response"]))
    with TestClient(build_contract_app()) as client:
        response = client.post(
            "/internal/generate", json=fixture["internal_request"],
            headers={"X-Internal-Token": TEST_TOKEN},
        )
        assert response.status_code == 200
        assert response.json() == fixture["internal_response"]


def test_text_contract_accepts_mixed_essay_and_choice_slots() -> None:
    body = {"text": "Binary search takes O(log n). Stacks use Last In First Out (LIFO).", "question_configs": [
        {"question_type": "ESSAY", "question_format": "KNOWLEDGE", "count": 1},
        {"question_type": "SINGLE_CHOICE", "question_format": "UNDERSTANDING", "count": 1},
    ]}
    with TestClient(build_contract_app()) as client:
        response = client.post("/internal/generate", json=body, headers={"X-Internal-Token": TEST_TOKEN})
    assert response.status_code == 200, response.text
    first, second = response.json()["questions"]
    assert (first["question_type"], first["question_format"], first["options"], first["correct_answer"]) == (
        "ESSAY", "KNOWLEDGE", [], "LIFO",
    )
    assert (second["question_type"], second["question_format"], second["correct_answer"]) == (
        "SINGLE_CHOICE", "UNDERSTANDING", None,
    )
    assert len(second["options"]) == 4


def test_grounded_contract_fixture_returns_essay_with_source_quote() -> None:
    from app.schemas.rag import PrepareIndexRequest
    from tests.rag_http_fixture import enable_rag_fixture
    from tests.test_rag import command, source

    req = command()
    excerpt = "A stack uses the Last In First Out (LIFO) principle."
    prepared = PrepareIndexRequest(**req.model_dump(), extraction=source(excerpt))
    headers = {"X-Internal-Token": TEST_TOKEN}
    with TestClient(enable_rag_fixture(build_contract_app())) as client:
        assert client.post("/internal/rag/prepare", headers=headers, json=prepared.model_dump(mode="json")).status_code == 200
        assert client.post("/internal/rag/step", headers=headers, json=req.model_dump(mode="json")).status_code == 200
        response = client.post("/internal/rag/generate", headers=headers, json={
            "owner_id": str(req.scope.owner_id), "profile_id": req.profile_id,
            "index_ids": [str(req.index_id)], "query": "Stack ordering",
            "question_configs": [{"question_type": "ESSAY", "question_format": "KNOWLEDGE", "count": 1}],
        })
    assert response.status_code == 200, response.text
    draft, = response.json()["questions"]
    assert draft["options"] == [] and draft["correct_answer"] == "LIFO"
    assert draft["citations"][0]["quote"] == excerpt


def test_text_contract_accepts_english_generation_options() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    question = fixture["internal_response"]["questions"][0]
    question["question_text"] = "What is the time complexity of binary search?"

    class EnglishContractProvider(ContractProvider):
        async def generate(self, prompt: str) -> str:
            assert "Write every question and option in English." in prompt
            assert "Vietnamese" not in prompt
            return await super().generate(prompt)

    app = create_app(
        Settings(gemini_api_key="fixture-only", internal_api_token=TEST_TOKEN),
        provider_factory=lambda config: EnglishContractProvider(fixture),
    )
    with TestClient(app) as client:
        response = client.post(
            "/internal/generate",
            json={**fixture["internal_request"], "generation_options": {"output_language": "en"}},
            headers={"X-Internal-Token": TEST_TOKEN},
        )
        assert response.status_code == 200
        assert response.json() == fixture["internal_response"]


def test_nestjs_token_mismatch_is_unauthorized() -> None:
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    with TestClient(build_contract_app()) as client:
        response = client.post(
            "/internal/generate", json=fixture["internal_request"],
            headers={"X-Internal-Token": "wrong-test-token"},
        )
        assert response.status_code == 401
