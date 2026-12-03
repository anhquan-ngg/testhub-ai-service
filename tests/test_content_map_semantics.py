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


@pytest.mark.parametrize("agenda_position", [1, 3], ids=["backward", "forward"])
def test_thin_topic_cannot_borrow_headingless_agenda(agenda_position):
    result = content_map(uuid4(), "Course", pages_chunks({
        2: "1. Normalization",
        agenda_position: "Agenda\n" + PROSE,
    }))
    assert [u.position for u in result.nodes[0].source_units] == [2]
    assert {u.position for u in result.source_units} == {2, agenda_position}
    assert "TOC_SCOPE_EXPANDED" not in result.warnings


@pytest.mark.parametrize("label,title", [
    ("References", "References in databases"),
    ("Summary", "Summary statistics"),
    ("Bibliography", "Bibliography management"),
    ("T\u00f3m t\u1eaft", "T\u00f3m t\u1eaft v\u0103n b\u1ea3n"),
])
def test_standalone_labels_are_excluded_but_prefixed_topics_are_retained(label, title):
    result = content_map(uuid4(), "Course", pages_chunks({
        1: "1. " + title + "\n" + PROSE,
        2: "2. " + label + ":\n" + PROSE,
    }))
    assert [node.name for node in result.nodes] == [title]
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


@pytest.mark.parametrize("body,english_status", [
    (PROSE, "OBJECTIVE_MISMATCH"),
    ("| Dependency | Determinant | Dependent |\n"
     "| Full key dependency | student_id, course | grade |\n"
     "| Partial key dependency | student_id | student_name |\n"
     "| Transitive dependency | advisor | department |", "OK"),
], ids=["english", "unknown"])
def test_accented_author_does_not_match_the_objective_language(body, english_status):
    source = "Nguy\u1ec5n V\u0103n An\n" + body
    unrelated_vietnamese = evidence(source, knowledge_title="\u0110\u1ecbnh tuy\u1ebfn m\u1ea1ng",
                                    objective="Gi\u1ea3i th\u00edch c\u00e1ch chuy\u1ec3n ti\u1ebfp g\u00f3i tin")
    unrelated_english = evidence(source, knowledge_title="Network routing",
                                  objective="Explain packet forwarding and network routing")
    assert unrelated_vietnamese["status"] == "OK"
    assert unrelated_english["status"] == english_status


def test_same_language_vietnamese_can_still_flag_a_clear_mismatch():
    source = ("Chu\u1ea9n h\u00f3a quan h\u1ec7 gi\u00fap lo\u1ea1i b\u1ecf d\u1eef li\u1ec7u d\u01b0 th\u1eeba trong c\u01a1 s\u1edf d\u1eef li\u1ec7u.\n"
              "Kh\u00f3a \u1ee9ng vi\u00ean l\u00e0 t\u1eadp thu\u1ed9c t\u00ednh t\u1ed1i thi\u1ec3u \u0111\u1ec3 x\u00e1c \u0111\u1ecbnh duy nh\u1ea5t m\u1ed7i b\u1ea3n ghi.")
    result = evidence(source, knowledge_title="\u0110\u1ecbnh tuy\u1ebfn m\u1ea1ng",
                      objective="Gi\u1ea3i th\u00edch c\u00e1ch chuy\u1ec3n ti\u1ebfp g\u00f3i tin")
    assert result["status"] == "OBJECTIVE_MISMATCH"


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


@pytest.mark.parametrize("divider", [
    "2. Normal Forms\n2.1. Introduction\n2.2. 1st Normal Form\n2.3. 2nd Normal Form\n13",
    "Summary\nNormal forms",
])
def test_pending_ocr_blocks_even_on_noncontent_pages_with_readable_evidence(divider):
    from app.schemas.document import OcrPage
    chunks = pages_chunks({1: divider, 2: "2.1. Introduction\n" + PROSE})
    item = EvidenceCheckItem(id="row", source_units=[{"kind": "PAGE", "position": 1}, {"kind": "PAGE", "position": 2}])
    waiting = [OcrPage(position=1, status="PENDING")]
    result = check_evidence(chunks, [item], [1], waiting)[0]
    assert (result["status"], result["reason"]) == ("OCR_INCOMPLETE", "OCR_NOT_FINISHED")
    assert check_evidence(chunks, [item], [1], [OcrPage(position=1, status="NO_TEXT")])[0]["status"] == "OK"


def test_pending_ocr_on_a_content_page_still_blocks_when_readable_text_is_not_enough():
    from app.schemas.document import OcrPage
    chunks = pages_chunks({1: "1. Normalization\nShort note.", 2: "2. Next\n" + PROSE})
    item = EvidenceCheckItem(id="row", source_units=[{"kind": "PAGE", "position": 1}])
    result = check_evidence(chunks, [item], [1], [OcrPage(position=1, status="PENDING")])[0]
    assert result["status"] == "OCR_INCOMPLETE"


def test_failed_ocr_on_a_content_page_with_enough_text_does_not_block_but_a_missing_unit_does():
    from app.schemas.document import OcrPage
    chunks = pages_chunks({1: "1. Normalization\n" + PROSE})
    present = EvidenceCheckItem(id="a", source_units=[{"kind": "PAGE", "position": 1}])
    missing = EvidenceCheckItem(id="b", source_units=[{"kind": "PAGE", "position": 1}, {"kind": "PAGE", "position": 9}])
    failed = [OcrPage(position=1, status="FAILED", reason="PROVIDER_ERROR")]
    ok, gone = check_evidence(chunks, [present, missing], [1], failed)
    assert ok["status"] == "OK"
    assert ok["reason"] == "SUFFICIENT_LOCAL_EVIDENCE_PENDING_OCR"
    assert gone["status"] == "OCR_INCOMPLETE"


def test_dividers_are_never_borrowed_as_a_topics_evidence():
    result = content_map(uuid4(), "Course", pages_chunks({
        1: "1. Normalization\n1.1. Motivation\n1.2. Dependencies\n1",
        2: "1.1. Motivation\n" + PROSE,
        3: "1.2. Dependencies\nShort",
    }))
    motivation = next(n for n in result.nodes if n.name == "Motivation")
    assert [u.position for u in motivation.source_units] == [2]
    assert 1 not in {u.position for n in result.nodes if n.name != "Normalization" for u in n.source_units}


def test_divider_detection_requires_outline_only_content():
    from app.services.content_map import divider_page
    assert divider_page("3. Normalization\n3.1. Properties\n3.2. An algorithm\n3.3. Examples\n18")
    assert not divider_page("2.1. Introduction\n" + PROSE)
    assert not divider_page("1. Only one heading")
    assert divider_page("1. TCP\n2. UDP\n3. IP")
    assert not divider_page("1. TCP: reliable byte stream\n2. UDP: best effort delivery\n3. IP: packet routing")


def test_numbered_algorithm_steps_are_not_a_divider():
    from app.services.content_map import divider_page

    text = (
        "1. Find all candidate keys for the relation\n"
        "2. Compute the closure of each attribute set\n"
        "3. Remove redundant dependencies from the cover"
    )
    assert len(substantive_facts(text)) == 3
    assert not divider_page(text)


@pytest.mark.parametrize("anchor, boundary, neighbor", [(1, 2, 3), (3, 2, 1)])
@pytest.mark.parametrize("boundary_kind", ["chapter", "section"])
def test_excluded_page_still_bounds_thin_scope(anchor, boundary, neighbor, boundary_kind):
    from app.services.content_map import expand_thin_scopes

    topic, divider, prose = [("PAGE", position) for position in (anchor, boundary, neighbor)]
    records = {"topic": {"origin": "HEADING", "source_units": {topic}}}
    expanded = expand_thin_scopes(
        records, {"topic": ("1.1", "chapter")},
        {topic: "1.1. Thin topic", divider: "Outline", prose: PROSE},
        sorted([topic, divider, prose]),
        {divider: {"1.2"}} if boundary_kind == "section" else {},
        {divider: {"other-chapter"}} if boundary_kind == "chapter" else {},
        {divider},
    )
    assert not expanded
    assert records["topic"]["source_units"] == {topic}


@pytest.mark.parametrize("label, borrowed", [
    ("Summary", True),
    ("1.2. Summary", False),
    ("Summary\nPart II: Next chapter", False),
])
def test_excluded_pages_bound_expansion_only_when_structured(label, borrowed):
    result = content_map(uuid4(), "Course", pages_chunks({
        1: "Part I: Design\n" + PROSE,
        2: label,
        3: "1.3. Thin topic",
    }))
    topic = next(node for node in result.nodes if node.name == "Thin topic")
    assert {unit.position for unit in topic.source_units} == ({1, 3} if borrowed else {3})
    assert all(unit.position != 2 for node in result.nodes for unit in node.source_units)


def test_exam_quality_rules_are_in_every_generation_prompt():
    from app.services.prompt_builder import EXAM_QUALITY_INSTRUCTIONS
    from app.services import grounded_generation, question_generator
    for module in (grounded_generation, question_generator):
        assert module.EXAM_QUALITY_INSTRUCTIONS is EXAM_QUALITY_INSTRUCTIONS
    for phrase in ("stand alone", "theo tài liệu", "plausible", "all of the above"):
        assert phrase in EXAM_QUALITY_INSTRUCTIONS
