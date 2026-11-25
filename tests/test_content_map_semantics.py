"""Offline regressions for source roles, wrapped titles and row evidence diagnostics."""
from uuid import uuid4

import pytest

from app.schemas.knowledge_plan import EvidenceCheckItem
from app.services.content_map import check_evidence, content_map, substantive_facts
from tests.test_content_map_regressions import pages_chunks


PROSE = (
    "Normalization removes redundant data and prevents inconsistent updates in stored relations.\n"
    "A dependency is preserved when it can be checked without joining the decomposed relations.\n"
    "A lossless decomposition ensures that joining the relations returns the original tuples.\n"
    "A candidate key contains the minimal attributes that uniquely identify each stored tuple."
)


def test_noncontent_pages_do_not_create_or_extend_topics():
    result = content_map(uuid4(), "lecture.pdf", pages_chunks({
        1: "1",
        2: "Lesson 7\nDatabase design\nPart 2: Normalization\n2",
        3: "Learning objectives\n1. Explain inconsistent updates\n2. Identify normal forms",
        4: "Outline\nIntroduction\nNormal forms",
        5: "1. Normalization\n" + PROSE,
        6: "Summary\n1. Normalization\n" + PROSE,
        7: "References\n1. Database text, 2020 edition",
        8: "Thank you for\nyour attention!\n8",
    }))
    assert {node.name for node in result.nodes} == {"Normalization"}
    assert all("lecture.pdf" not in node.name for node in result.nodes)
    assert all(not {1, 3, 4, 6, 7, 8} & {u.position for u in node.source_units} for node in result.nodes)
    assert {u.position for u in result.source_units} == set(range(1, 9))


@pytest.mark.parametrize("header,rows", [
    ("record_id full_name birth_date course_code grade", [
        "8172 Alex Rivers 01/02/2000 CS101 A", "9183 Morgan Field 03/04/2001 CS204 B"]),
    ("Code  Item  Price  Stock", ["101  Brass washer  2.50  20", "102  Steel screw  1.75  40"]),
    ("| Code | Item | Price |", ["| 101 | Brass washer | 2.50 |", "| 102 | Steel screw | 1.75 |"]),
])
def test_table_rows_are_not_topics_but_remain_in_source_scope(header, rows):
    result = content_map(uuid4(), "Inventory", pages_chunks({
        1: "1. Inventory design\n" + header + "\n" + "\n".join(rows),
        2: "2. Dependencies\n" + PROSE,
    }))
    assert [node.name for node in result.nodes] == ["Inventory design", "Dependencies"]
    assert [u.position for u in result.nodes[0].source_units] == [1]


def test_large_numbered_heading_is_not_excluded_just_because_it_has_numbers():
    result = content_map(uuid4(), "Course", pages_chunks({
        1: "2024. Database design in 3 stages\n" + PROSE,
        2: "2025. Storage in 2 levels\n" + PROSE,
    }))
    assert [node.name for node in result.nodes] == ["Database design in 3 stages", "Storage in 2 levels"]


def test_wrapped_numbered_heading_merges_with_agenda_and_continuations():
    result = content_map(uuid4(), "Course", pages_chunks({
        1: "Part 3: Design\n3.2. An algorithm decomposes a universal relation into 3NF\n3.3. Examples",
        2: "3.2. An algorithm decomposes a universal\nrelation into 3NF\n" + PROSE,
        3: "3.2. An algorithm decomposes a universal\nrelation into 3NF (2)\n" + PROSE,
        4: "3.3. Examples\n" + PROSE,
        5: "Part 4: Other design\n3.2. An algorithm decomposes a universal\nrelation into 3NF\n" + PROSE,
    }))
    algorithms = [n for n in result.nodes if "algorithm" in n.name]
    assert len(algorithms) == 2
    assert algorithms[0].name == algorithms[1].name == "An algorithm decomposes a universal relation into 3NF"
    assert {u.position for u in algorithms[0].source_units} == {1, 2, 3}
    assert {u.position for u in algorithms[1].source_units} == {5}
    assert algorithms[0].parent_id != algorithms[1].parent_id
    assert algorithms[0].evidence == "3.2. An algorithm decomposes a universal relation into 3NF"


def test_thin_topic_never_borrows_objectives_or_references():
    result = content_map(uuid4(), "Course", pages_chunks({
        1: "1. Normalization",
        2: "Objectives\n" + PROSE,
        3: "References\n" + PROSE,
    }))
    assert [u.position for u in result.nodes[0].source_units] == [1]


def evidence(text, **kwargs):
    item = EvidenceCheckItem(id="frozen/row/3", source_units=[{"kind": "PAGE", "position": 1}], **kwargs)
    return check_evidence(pages_chunks({1: text}), [item])[0]


def test_evidence_mismatch_is_local_bounded_and_optional():
    old = evidence("1. Relational normalization\n" + PROSE)
    mismatch = evidence("1. Relational normalization\n" + PROSE,
                        knowledge_title="Network routing", objective="Explain packet forwarding and network routing")
    assert old["status"] == "OK"
    assert mismatch["status"] == "OBJECTIVE_MISMATCH"
    assert mismatch["reason"] == "OBJECTIVE_TOPIC_NOT_FOUND"
    assert mismatch["id"] == "frozen/row/3"
    assert 0 < len(mismatch["excerpt"]) <= 600
    assert mismatch["excerpt"] in "1. Relational normalization\n" + PROSE


@pytest.mark.parametrize("title,objective", [
    ("Normalization", "Explain lossless relational decomposition"),
    ("Chuan hoa quan he", "Giai thich phu thuoc ham"),
    ("Data", "Explain the idea"),
    (None, None),
])
def test_evidence_does_not_guess_mismatch_for_related_generic_or_cross_language_objectives(title, objective):
    assert evidence("1. Relational normalization\n" + PROSE,
                    knowledge_title=title, objective=objective)["status"] == "OK"


def test_ocr_and_missing_sources_take_precedence_over_objective_mismatch():
    item = EvidenceCheckItem(id="row", knowledge_title="Network routing", objective="Explain packet forwarding",
                             source_units=[{"kind": "PAGE", "position": 2}])
    missing = check_evidence(pages_chunks({1: PROSE}), [item])[0]
    incomplete = check_evidence(pages_chunks({1: PROSE}), [item], [2])[0]
    assert missing["status"] == "SOURCE_MISSING" and missing["excerpt"] == ""
    assert incomplete["status"] == "OCR_INCOMPLETE"


STRUCTURED = (
    "3.2. Synthesis algorithm\n"
    "Input: A universal relation R and a set of functional dependencies F on R.\n"
    "1. Find a minimal cover G for the functional dependency set F.\n"
    "2. For each determinant X, create a relation with X and its dependent attributes.\n"
    "3. Add a relation containing a candidate key if none contains a key of R.\n"
    "4. Eliminate redundant relations from the resulting database schema.\n"
    "R(student_id, semester, course, advisor, grade)\n"
    "{student_id, semester, course} -> {advisor, grade}\n"
    "advisor -> department"
)


def test_structured_algorithm_schema_and_functional_dependencies_count_without_prose_verbs():
    facts = substantive_facts(STRUCTURED)
    assert any("advisor -> department" in fact for fact in facts)
    assert any("r(student_id" in fact for fact in facts)
    assert any("find a minimal cover" in fact for fact in facts)
    result = evidence(STRUCTURED, question_format="APPLYING", knowledge_title="Synthesis algorithm")
    assert result["status"] == "OK" and result["fact_count"] >= 5


@pytest.mark.parametrize("table", [
    "| Dependency | Determinant | Dependent |\n|---|---|---|\n"
    "| Full key dependency | student_id, course | grade |\n"
    "| Partial key dependency | student_id | student_name |\n"
    "| Transitive dependency | advisor | department |",
    "record_id full_name birth_date course_code grade\n"
    "8172 Alex Rivers 01/02/2000 CS101 A\n9183 Morgan Field 03/04/2001 CS204 B\n"
    "7240 Jamie Stone 05/06/2002 CS330 C\n8172 Alex Rivers 01/02/2000 CS101 A",
])
def test_structured_table_rows_are_facts_not_headings_or_duplicate_depth(table):
    facts = substantive_facts(table)
    assert len(facts) in {2, 3}
    assert evidence(table)["status"] == "OK"


def test_heading_lists_are_not_algorithm_facts_or_sufficient_evidence():
    text = "1. Find a cover\n2. Create a relation\n3. Add a key\n4. Eliminate relations"
    assert not substantive_facts(text)
    assert evidence(text)["status"] != "OK"


def test_excerpt_is_bounded_original_source_and_deterministic_across_chunk_order():
    text = "1. Normalization\n" + PROSE * 5
    result = evidence(text)
    assert 0 < len(result["excerpt"]) <= 600
    assert result["excerpt"] in text
    assert result["reason"] == "SUFFICIENT_LOCAL_EVIDENCE"
    assert result == evidence(text)
