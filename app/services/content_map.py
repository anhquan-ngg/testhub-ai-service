"""Read ALL source units, prefer numbered headings, and mark inferred topics explicitly."""
import re
import unicodedata
from collections import Counter, defaultdict
from uuid import UUID, uuid5
from app.schemas.knowledge_plan import OutlineNode, OutlineResponse, SourceUnit
from app.services.rag_errors import RagError

CHAPTER = re.compile(r"^\s*(?i:chương|chapter|phần|part)\s*(\d+|[IVXLCDM]+)\b\s*[.：:\-–]?\s*(.{0,190})$")
SECTION = re.compile(r"^\s*((?:\d+\.)*\d+)[.)]?\s+([^\d\W].{2,190})$", re.UNICODE)
CONTINUATION = re.compile(r"\s*\(\s*[1-9]\d*\s*\)\s*$")


def topic_name(name: str) -> str:
    """Normalize slide continuation counters, preserving other parenthetical qualifiers."""
    normalized = " ".join(unicodedata.normalize("NFKC", name).split())
    base = CONTINUATION.sub("", normalized).strip()
    return base if base and any(char.isalpha() for char in base) else normalized


def disambiguate_siblings(records: dict[str, dict]) -> bool:
    """Make sibling names unique by qualifying them with their own heading line.

    Distinct headings may share a title (e.g. "Part 2: Normalization" and
    "3. Normalization"); they are different source topics, so they are kept
    apart instead of being merged.
    """
    groups: dict[tuple[str | None, str], list[str]] = defaultdict(list)
    for node_id, record in records.items():
        groups[(record["parent_id"], record["name"].casefold())].append(node_id)
    changed = False
    for members in (ids for ids in groups.values() if len(ids) > 1):
        taken = {records[i]["name"].casefold() for i in records if records[i]["parent_id"] == records[members[0]]["parent_id"]}
        for ordinal, node_id in enumerate(members, 1):
            record = records[node_id]
            label = topic_name(record["evidence"])[:200]
            candidate = label if label.casefold() != record["name"].casefold() and label.casefold() not in taken else ""
            suffix = ordinal
            while not candidate or candidate.casefold() in taken:
                candidate = f"{label[:190]} ({suffix})"
                suffix += 1
            taken.add(candidate.casefold())
            record["name"] = candidate
            changed = True
    return changed

THIN_BODY_CHARS = 150
FORWARD_WINDOW = 4
BACKWARD_WINDOW = 12
MAX_ADDED_UNITS = 12
MAX_TITLE_CONTINUATION_WORDS = 8

BARE_CODE = re.compile(r"^\s*\d+\s+\S")
NUMBER_PREFIX = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]?|[IVXivx]+[.)])\s+")
# Roles are judged from a page's own title line; they never depend on a document's wording elsewhere.
PAGE_ROLES = (
    ("OBJECTIVES", re.compile(r"^(?:learning\s+)?objectives?\b|^mục\s+tiêu\b", re.IGNORECASE)),
    ("AGENDA", re.compile(r"^(?:outline|agenda|contents?|table\s+of\s+contents)\b|^mục\s+lục\b", re.IGNORECASE)),
    ("SUMMARY", re.compile(r"summary|remarks?|conclusions?|recap|key\s+takeaways?|tổng\s+kết|tóm\s+tắt|kết\s+luận",
                           re.IGNORECASE)),
    ("REFERENCES", re.compile(r"references?|bibliography|further\s+reading|tài\s+liệu\s+tham\s+khảo", re.IGNORECASE)),
    ("CLOSING", re.compile(r"^(?:thank\s+you|thanks|q\s*&\s*a|questions\s*\??)(?:\W|$)|^cảm\s+ơn\b", re.IGNORECASE)),
)
# Pages that never own a knowledge topic and are never borrowed as evidence for one.
NONCONTENT_ROLES = frozenset({"OBJECTIVES", "SUMMARY", "REFERENCES", "CLOSING"})

def page_role(text: str) -> str:
    """Classify a page as OBJECTIVES/AGENDA/SUMMARY/REFERENCES/CLOSING by its title line, else CONTENT."""
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    title = NUMBER_PREFIX.sub("", first, count=1).strip()
    if not title or len(title) > 40:
        return "CONTENT"
    label = title.rstrip(".:\uff1a").rstrip()
    for role, pattern in PAGE_ROLES:
        if role in {"SUMMARY", "REFERENCES"}:
            if pattern.fullmatch(label):
                return role
        elif pattern.match(title):
            return role
    return "CONTENT"

def divider_page(text: str) -> bool:
    """True for a page that only lists numbered sub-sections (a chapter divider/agenda), with no prose.

    Such a page carries no knowledge of its own: every line is a numbered heading, a bullet title or a page
    number. It is never borrowed as evidence for a neighbouring topic and never blocks a slot on OCR.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    body = [line for line in lines if not re.fullmatch(r"\d{1,3}", line)]
    # A dotted number followed by a short title; "2.2. 1st Normal Form" counts although SECTION rejects it.
    outline = re.compile(r"^\s*(?:\d+\.)+\d*\s+\S.{0,120}$|^\s*\d+[.)]\s+\S.{0,120}$")
    headings = [line for line in body if outline.match(line) and not table_row(line)]
    # Numbered factual steps can also match the outline pattern.
    return (len(headings) >= 3 and headings == body
            and not any(CHAPTER.match(line) for line in body)
            and not substantive_facts(text))

def table_row(line: str) -> bool:
    """Detect a data row that starts with a bare number (ID/code), never a dotted section number.

    A numbered heading has one separator ("1." / "1)" / "1.2") and at most one more digit-bearing
    word; a record has an unseparated leading value followed by several value-like columns.
    """
    if not BARE_CODE.match(line):
        return False
    tokens = line.split()
    values = sum(1 for token in tokens[1:] if re.search(r"\d", token))
    gaps = len(re.findall(r"\S\s{2,}\S", line))
    return len(tokens) >= 4 and (values >= 2 or gaps >= 2)

def body_chars(text: str) -> int:
    """Count prose characters, ignoring heading lines, page numbers and dot-leader TOC rows."""
    total = 0
    for raw in text.splitlines():
        line = raw.strip()
        if len(line) < 4 or re.search(r"\.{3,}|…{2,}", line) or CHAPTER.match(line):
            continue
        if SECTION.match(line) and not table_row(line):
            continue
        total += len(line)
    return total

def heading_continuation(lines: list[str], index: int) -> str:
    """Return the wrapped second line of a long heading, or an empty string."""
    current = lines[index]
    if len(current) < 30 or re.search(r"[.!?;:,]$", current) or index + 1 >= len(lines):
        return ""
    following = lines[index + 1]
    words = following.split()
    if (not following[0].islower() or len(words) > MAX_TITLE_CONTINUATION_WORDS or "_" in following
            or re.search(r"[.!?;:]$", following.removesuffix(")"))
            or CHAPTER.match(following) or SECTION.match(following) or table_row(following)):
        return ""
    return following

def expand_thin_scopes(records: dict[str, dict], meta: dict[str, tuple[str, str | None]],
                       texts: dict[tuple[str, int], str], units: list[tuple[str, int]],
                       unit_codes: dict[tuple[str, int], set[str]],
                       unit_chapters: dict[tuple[str, int], set[str]],
                       excluded: set[tuple[str, int]] | None = None) -> bool:
    """Widen heading nodes whose own pages are only a TOC/agenda row or a title-only slide.

    Retrieval is scoped to a node's source units, so a node that points only at an
    agenda page can never be supported. Candidates are, in order: a same-numbered
    heading where the real content starts, the contiguous pages that continue it, and
    finally the nearest substantive page before a run of title-only slides.
    """
    excluded = excluded or set()
    body = {unit: body_chars(text) for unit, text in texts.items()}
    pages = [unit for unit in units if unit[0] != "NOTES"]
    index = {unit: position for position, unit in enumerate(pages)}
    original = {key: set(record["source_units"]) for key, record in records.items()}

    def thin(selected: set) -> bool:
        return sum(body.get(unit, 0) for unit in selected) < THIN_BODY_CHARS

    changed = False
    for key, record in records.items():
        own = original[key]
        if record["origin"] != "HEADING" or key not in meta or not thin(own):
            continue
        code, scope = meta[key]
        anchors = [index[unit] for unit in own if unit in index]
        if not anchors:
            continue
        first, last = min(anchors), max(anchors)
        own_chapter = key if scope is None else scope
        # A later chapter heading in the node's last page closes its scope.
        if unit_chapters.get(pages[last], set()) - {own_chapter}:
            continue
        added: set[tuple[str, int]] = set()
        for other_key, other in records.items():
            if other_key != key and meta.get(other_key) == (code, scope) and other["origin"] == "HEADING" \
                    and not thin(original[other_key]) and min(index.get(u, -1) for u in original[other_key]) > last:
                added |= original[other_key] - own - excluded
        if thin(own | added):
            for unit in pages[last + 1:last + 1 + FORWARD_WINDOW]:
                if unit_chapters.get(unit, set()) - {own_chapter}:
                    break
                if any(other.count(".") <= code.count(".") for other in unit_codes.get(unit, ())):
                    break
                if unit not in excluded:
                    added.add(unit)
        if thin(own | added):
            # Include the chapter's overview, but never cross its heading page.
            chapter_start = max((position for position in range(first + 1)
                                 if own_chapter in unit_chapters.get(pages[position], ())), default=0)
            for unit in reversed(pages[max(chapter_start, first - BACKWARD_WINDOW):first]):
                if unit_chapters.get(unit, set()) - {own_chapter}:
                    break
                if unit in excluded:
                    if any(other.count(".") <= code.count(".") for other in unit_codes.get(unit, ())):
                        break
                    continue
                if body[unit] >= THIN_BODY_CHARS:
                    added.add(unit)
                    break
        added = set(sorted(added - own, key=lambda unit: (abs(index.get(unit, 0) - last), unit))[:MAX_ADDED_UNITS])
        if added:
            record["source_units"] |= added
            changed = True
    return changed

def reconstruct_texts(chunks: list[dict]) -> tuple[dict[tuple[str, int], str], dict]:
    """Reconstruct overlapping chunks by Unicode offsets, never by a top-k query sample."""
    if not chunks or len(chunks) > 5000:
        raise RagError("RAG_OUTLINE_UNAVAILABLE", 422)
    by_unit: dict[tuple[str, int], list[dict]] = defaultdict(list)
    identity = chunks[0]
    for chunk in chunks:
        if any(chunk[key] != identity[key] for key in ("document_id", "version_id", "source_sha256")):
            raise RagError("RAG_SOURCE_CHANGED", 409)
        by_unit[(chunk["kind"], chunk["position"])].append(chunk)
    texts: dict[tuple[str, int], str] = {}
    total_length = 0
    for unit, parts in by_unit.items():
        result: list[str] = []
        for part in sorted(parts, key=lambda value: value["start_offset"]):
            start, end, text = part["start_offset"], part["end_offset"], part["text"]
            if end - start != len(text):
                raise RagError("RAG_SOURCE_CHANGED", 409)
            gap = max(0, start - len(result))
            overlap = min(max(0, len(result) - start), len(text))
            growth = gap + len(text) - overlap
            if total_length + growth > 1_000_000:
                raise RagError("RAG_OUTLINE_LIMIT", 422)
            if "".join(result[start:start + overlap]) != text[:overlap]:
                raise RagError("RAG_SOURCE_CHANGED", 409)
            if gap:
                result.extend(" " * gap)
            result.extend(text[overlap:])
            total_length += growth
        texts[unit] = "".join(result)
    return texts, identity

def content_map(index_id: UUID, title: str, chunks: list[dict]) -> OutlineResponse:
    """Build the reviewable topic outline from the reconstructed source units."""
    texts, identity = reconstruct_texts(chunks)
    units = sorted(texts, key=lambda unit: (unit[1], unit[0] == "NOTES", unit[0]))
    # Repeated page furniture is weak evidence for a knowledge topic.
    line_frequency = Counter(line.casefold().strip() for text in texts.values()
                             for line in set(text.splitlines()) if line.strip())
    records: dict[str, dict] = {}
    code_to_id: dict[tuple[str | None, str], str] = {}
    current_part: str | None = None
    active: list[str] = []
    headings = 0
    meta: dict[str, tuple[str, str | None]] = {}
    unit_codes: dict[tuple[str, int], set[str]] = defaultdict(set)
    unit_chapters: dict[tuple[str, int], set[str]] = defaultdict(set)


    def add(name: str, parent: str | None, unit: tuple[str, int], origin: str, evidence: str, key: str) -> str:
        normalized = topic_name(name)[:200]
        node_id = str(uuid5(index_id, key))
        if node_id not in records:
            if len(records) >= 1000:
                raise RagError("RAG_OUTLINE_LIMIT", 422)
            records[node_id] = {"id": node_id, "parent_id": parent, "name": normalized,
                                "source_units": set(), "origin": origin, "evidence": evidence.strip()[:200]}
        records[node_id]["source_units"].add(unit)
        return node_id

    roles = {unit: page_role(texts[unit]) if unit[0] != "NOTES" else "CONTENT" for unit in units}
    excluded = {unit for unit, role in roles.items() if role in NONCONTENT_ROLES}
    for unit in units:
        text = texts[unit]
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        found = False
        if unit[0] != "NOTES":
            for line_index, line in enumerate(lines):
                # Dot leaders/page numbers belong to a TOC, not repeated chapter instances.
                if re.search(r"\.{3,}|…{2,}", line) or len(line) > 200:
                    continue
                chapter = CHAPTER.match(line)
                section = SECTION.match(line)
                if not chapter and not section:
                    continue
                if not chapter and table_row(line):
                    continue
                code, name = (chapter or section).groups()
                unit_codes[unit].add(code)
                if unit in excluded:
                    if chapter:
                        unit_chapters[unit].add(str(uuid5(index_id, f"excluded-chapter:{unit}:{code}")))
                    continue
                found = True
                headings += 1
                continuation = heading_continuation(lines, line_index) if name.strip() else ""
                if continuation:
                    name, line = f"{name} {continuation}", f"{line} {continuation}"
                if chapter and not name.strip():
                    following = lines[line_index + 1] if line_index + 1 < len(lines) else ""
                    name = following if 2 <= len(following) <= 190 and not CHAPTER.match(following) and not SECTION.match(following) else line
                parts = code.split(".")
                scope = None if chapter else current_part
                parent = None if chapter else current_part
                if not chapter:
                    for length in range(len(parts) - 1, 0, -1):
                        candidate = code_to_id.get((scope, ".".join(parts[:length])))
                        if candidate:
                            parent = candidate
                            break
                normalized = topic_name(name)
                previous = code_to_id.get((scope, code))
                # A numbered continuation may shorten the first title (e.g.
                # "Abstraction in OOP" -> "Abstraction (3)"). Keep that first
                # title only when both the section and parent match.
                if previous and CONTINUATION.search(unicodedata.normalize("NFKC", name)):
                    record = records[previous]
                    first = record["name"].casefold()
                    if record["parent_id"] == parent and (first == normalized.casefold() or first.startswith(normalized.casefold() + " ")):
                        normalized = record["name"]
                node = add(normalized, parent, unit, "HEADING", line,
                           "heading:" + (parent or "root") + ":" + code + ":" + normalized.casefold())
                code_to_id[(scope, code)] = node
                meta[node] = (code, scope)
                if chapter:
                    unit_chapters[unit].add(node)
                    current_part = node
                    code_to_id[(current_part, code)] = node
                # Mark every heading's ancestors, even if another heading follows.
                active, cursor = [], node
                while cursor:
                    active.append(cursor)
                    records[cursor]["source_units"].add(unit)
                    cursor = records[cursor]["parent_id"]
        if unit in excluded:
            continue
        # Agenda pages may name headings, but they never extend a topic or create one on their own.
        if roles[unit] == "AGENDA" and not found:
            excluded.add(unit)
            continue
        if not found and not active:
            candidates = [line for line in lines if len(line) >= 4 and any(char.isalpha() for char in line)]
            # A page with no readable text is "unknown", not a topic named after the file.
            if not candidates:
                continue
            evidence = next((line for line in candidates if line_frequency[line.casefold()] <= max(1, len(units) // 2)),
                            candidates[0])
            root = add(title, None, unit, "INFERRED", evidence, "document-root")
            name = topic_name(evidence)[:160]
            node = add(name, root, unit, "INFERRED", evidence,
                       "inferred:" + root + ":" + name.casefold())
            # Inferred slide/page topics do not swallow all subsequent units.
            active = [node, root]
        for node in active:
            records[node]["source_units"].add(unit)
        if records.get(active[0] if active else "", {}).get("origin") == "INFERRED":
            active = []
    if not records:
        raise RagError("RAG_OUTLINE_UNAVAILABLE", 422)
    # Dividers are never borrowed as extra evidence, and a topic that has real content pages drops the
    # outline-only pages that merely listed it. A topic whose only page is a divider keeps it.
    dividers = {unit for unit in units if unit[0] != "NOTES" and divider_page(texts[unit])}
    expanded = expand_thin_scopes(records, meta, texts, units, unit_codes, unit_chapters, excluded | dividers)
    for record in records.values():
        if record["origin"] != "HEADING" or not record["parent_id"]:
            continue
        content = {unit for unit in record["source_units"] if unit not in dividers}
        if content:
            record["source_units"] = content
    disambiguated = disambiguate_siblings(records)
    nodes = [OutlineNode(**{**record, "source_units": [SourceUnit(kind=kind, position=position)
             for kind, position in sorted(record["source_units"], key=lambda unit: (unit[1], unit[0]))]}) for record in records.values()]
    return OutlineResponse(index_id=index_id, document_id=identity["document_id"], version_id=identity["version_id"],
                           source_sha256=identity["source_sha256"], nodes=nodes,
                           source_units=[SourceUnit(kind=kind, position=position) for kind, position in units],
                           warnings=["REVIEW_CONTENT_MAP", "OBJECTIVES_ARE_SUGGESTIONS"] + ([] if headings else ["INFERRED_TOPICS"])
                           + (["DUPLICATE_TOPIC_NAMES_DISAMBIGUATED"] if disambiguated else [])
                           + (["TOC_SCOPE_EXPANDED"] if expanded else []))

NO_TEXT_BODY_CHARS = 30

FACT_RELATION = re.compile(
    r"\b(?:is|are|was|were|uses?|provides?|requires?|allows?|prevents?|contains?|stores?|"
    r"returns?|supports?|exposes?|ensures?|removes?|means?|must|should|because|when|"
    r"là|gồm|chứa|dùng|giúp|cần|phải|khi|nếu|được|bằng|cho phép|sử dụng|bao gồm)\b", re.IGNORECASE)


FUNCTIONAL_DEPENDENCY = re.compile(r"[\w\s,(){}]+(?:->|→|⟶)\s*[\w\s,(){}]+")
RELATION_SCHEMA = re.compile(r"^[A-Za-z]\w*\s*\(\s*\w+(?:\s*,\s*\w+)+\s*\)$")
ALGORITHM_STEP = re.compile(
    r"^(?:\d+[.)]\s+)?(?:find|create|add|eliminate|remove|compute|choose|select|decompose|split|check|"
    r"repeat|let|for each|if|input|output|tìm|tạo|thêm|loại|tính|chọn|tách|kiểm tra|với mỗi|nếu|đầu vào|đầu ra)\b",
    re.IGNORECASE)
MIN_STEP_WORDS = 6
STOPWORDS = frozenset(
    "the a an of and or to in on for with is are be by as at from that this these those into about how what why "
    "explain describe identify define state list compare know understand apply use using given "
    "và của là các những một cho với trong khi được để này đó giải thích mô tả xác định nêu so sánh biết hiểu áp dụng".split())
EXCERPT_CHARS = 600

def normalize_fact(text: str) -> str:
    return " ".join(text.casefold().split())

def substantive_facts(text: str) -> set[str]:
    """Conservative local signals, not a claim of semantic sufficiency for generation.

    Counts factual prose, delimited or aligned table rows, functional dependencies, relation
    schemas and imperative algorithm steps. Bare numbered titles and TOC rows never count.
    """
    facts: set[str] = set()
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        # Join wrapped prose only after a factual clause, never heading/bullet lists.
        if (lines and line and line[0].islower() and "|" not in line
                and FACT_RELATION.search(lines[-1]) and len(lines[-1].split()) >= 4
                and not re.search(r"[.!?;:]$", lines[-1])):
            lines[-1] += " " + line
        else:
            lines.append(line)
    for line in lines:
        if (not line or re.search(r"\.{3,}|…{2,}", line) or CHAPTER.match(line)
                or re.fullmatch(r"[\d\W]+", line) or re.search(r"https?://|www\.", line)):
            continue
        if re.fullmatch(r"\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?", line):
            continue
        stripped = re.sub(r"^\s*(?:[-*•▪]+\s*|\d+(?:\.\d+)*[.)]?\s+)", "", line)
        if FUNCTIONAL_DEPENDENCY.fullmatch(stripped) and len(stripped) >= 7:
            facts.add(normalize_fact(stripped))
            continue
        if RELATION_SCHEMA.match(stripped):
            facts.add(normalize_fact(stripped))
            continue
        if "|" in stripped:
            cells = [cell.strip() for cell in stripped.split("|") if cell.strip()]
            if len(cells) >= 3 and sum(len(cell) >= 5 for cell in cells) >= 2 and len(stripped) >= 45:
                facts.add(normalize_fact(stripped))
            continue
        # Aligned record rows ("8172  Alex Rivers  01/02/2000 ...") carry data, not headings.
        if table_row(line) and len(line) >= 25:
            facts.add(normalize_fact(line))
            continue
        # Header rows of an aligned table (several snake_case columns) are labels, not facts.
        if len(re.findall(r"\b\w+_\w+\b", stripped)) >= 3 and not FACT_RELATION.search(stripped):
            continue
        # Imperative algorithm steps need a numbered/bulleted marker and enough words to be a step.
        if ALGORITHM_STEP.match(stripped) and stripped != line and len(stripped.split()) >= MIN_STEP_WORDS \
                and re.match(r"^\s*(?:[-*•▪]+|\d+[.)])\s+", line):
            facts.add(normalize_fact(stripped))
            continue
        if re.match(r"^(?:input|output|đầu vào|đầu ra)\s*:", stripped, re.IGNORECASE) and len(stripped.split()) >= MIN_STEP_WORDS:
            facts.add(normalize_fact(stripped))
            continue
        for statement in re.split(r"(?<=[.!?;])\s+(?=[A-ZÀ-Ỹ0-9])", stripped):
            words = re.findall(r"\w+", statement)
            if len(statement) >= 45 and len(words) >= 8 and FACT_RELATION.search(statement):
                facts.add(normalize_fact(statement))
    return facts

def topic_terms(*values: str | None) -> set[str]:
    """Distinctive lower-case word stems from a title/objective; accents and stopwords removed."""
    terms: set[str] = set()
    for value in values:
        for word in re.findall(r"[^\W\d_]{4,}", unicodedata.normalize("NFKC", value or "").casefold()):
            if word not in STOPWORDS:
                terms.add(word[:6])
    return terms

ENGLISH_MARKERS = frozenset("the and of to in for with is are explain describe identify define compare when that".split())
VIETNAMESE_MARKERS = frozenset("và của là các những một với trong khi được để này đó không có như từ".split())
VIETNAMESE_OBJECTIVE = re.compile(r"\b(?:giải thích|mô tả|xác định|so sánh|phân tích|áp dụng|trình bày)\b")

def _evidence_language(text: str, *, is_objective: bool) -> str | None:
    # Language-specific words or phrases provide a stronger signal than accents in names.
    words = set(re.findall(r"[^\W\d_]+", text))
    english = len(words & ENGLISH_MARKERS) >= (1 if is_objective else 2)
    vietnamese = len(words & VIETNAMESE_MARKERS) >= 2 or (
        is_objective and VIETNAMESE_OBJECTIVE.search(text) is not None)
    if english == vietnamese:
        return None
    return "en" if english else "vi"

def objective_mismatch(title: str | None, objective: str | None, text: str) -> bool:
    """Flag only a clear mismatch: the objective names distinctive terms and none occur in the source.

    Stems keep related forms together ("normalization"/"normalize"). A title or objective in another
    language than the source is never treated as a mismatch, because no translation is attempted.
    """
    terms = topic_terms(title, objective)
    if len(terms) < 2:
        return False
    lowered = unicodedata.normalize("NFKC", text).casefold()
    source_terms = topic_terms(lowered)
    if not source_terms or terms & source_terms:
        return False
    objective_text = unicodedata.normalize("NFKC", " ".join(filter(None, (title, objective)))).casefold()
    language = _evidence_language(objective_text, is_objective=True)
    if language is None or language != _evidence_language(lowered, is_objective=False):
        return False
    return not any(term in lowered for term in terms)

def select_excerpt(texts: dict[tuple[str, int], str], units: set[tuple[str, int]],
                   terms: set[str]) -> str:
    """Bounded excerpt taken verbatim from the best-matching scoped unit (first unit on a tie)."""
    best, score = "", -1
    for unit in sorted(units, key=lambda value: (value[1], value[0])):
        text = texts[unit].strip()
        if not text:
            continue
        lowered = text.casefold()
        value = sum(1 for term in terms if term in lowered)
        if value > score:
            best, score = text, value
    if len(best) <= EXCERPT_CHARS:
        return best
    cut = best[:EXCERPT_CHARS]
    last = max(cut.rfind("\n"), cut.rfind(". "))
    return cut[:last] if last >= EXCERPT_CHARS // 2 else cut

def check_evidence(chunks: list[dict], items: list, ocr_candidate_units: list[int] | None = None,
                   ocr_pages: list | None = None) -> list[dict]:
    """Check complete scoped sources and type/level-aware factual depth without paid calls."""
    texts, _ = reconstruct_texts(chunks)
    pages = {page.position: page.status for page in ocr_pages or []}
    tracked = set(ocr_candidate_units or []) | set(pages)
    results = []
    thresholds = {"KNOWLEDGE": (1, 100), "UNDERSTANDING": (2, 180),
                  "APPLYING": (3, 260), "ADVANCED": (4, 360)}
    for item in items:
        units = {(unit.kind, unit.position) for unit in item.source_units}
        found = units & texts.keys()
        chars = sum(body_chars(texts[unit]) for unit in found)
        facts = set().union(*(substantive_facts(texts[unit]) for unit in found))
        substantive = sum(len(fact) for fact in facts)
        needed_facts, needed_chars = thresholds[item.question_format]
        if item.question_type == "MULTIPLE_CHOICE":
            needed_facts, needed_chars = max(2, needed_facts), max(200, needed_chars)
        # Dividers, agendas and title/closing pages carry no knowledge, so their pending OCR never blocks a slot.
        waiting = [unit for unit in units
                   if unit[1] in tracked and pages.get(unit[1]) not in {"COMPLETED", "NO_TEXT"}
                   and not (unit in texts and (divider_page(texts[unit]) or page_role(texts[unit]) != "CONTENT"))]
        scoped_text = "\n".join(texts[unit] for unit in sorted(found, key=lambda value: (value[1], value[0])))
        title, objective = getattr(item, "knowledge_title", None), getattr(item, "objective", None)
        sufficient = False
        if waiting:
            # Readable pages that already meet the level's depth are enough; otherwise OCR may still add facts.
            sufficient = (len(found) == len(units) and len(facts) >= needed_facts and substantive >= needed_chars
                          and substantive >= 100)
        incomplete = bool(waiting) and not sufficient
        if incomplete:
            status, reason = "OCR_INCOMPLETE", "OCR_NOT_FINISHED"
        elif len(found) != len(units):
            status, reason = "SOURCE_MISSING", "SELECTED_UNIT_ABSENT"
        elif chars < NO_TEXT_BODY_CHARS and not facts:
            status, reason = "NO_TEXT", "NO_READABLE_TEXT"
        elif not facts:
            status, reason = "TITLE_ONLY", "HEADINGS_OR_AGENDA_ONLY"
        elif substantive < 100:
            status, reason = "THIN_TEXT", "TOO_FEW_FACT_CHARS"
        elif len(facts) < needed_facts or substantive < needed_chars:
            status, reason = "INSUFFICIENT_DEPTH", "FEWER_FACTS_THAN_LEVEL_NEEDS"
        elif objective_mismatch(title, objective, scoped_text):
            status, reason = "OBJECTIVE_MISMATCH", "OBJECTIVE_TOPIC_NOT_FOUND"
        else:
            status, reason = "OK", "SUFFICIENT_LOCAL_EVIDENCE_PENDING_OCR" if waiting else "SUFFICIENT_LOCAL_EVIDENCE"
        results.append({"id": item.id, "status": status, "body_chars": chars, "unit_count": len(found),
                        "substantive_chars": substantive, "fact_count": len(facts), "reason": reason,
                        "excerpt": select_excerpt(texts, found, topic_terms(title, objective)) if found else ""})
    return results
