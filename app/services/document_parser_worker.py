"""Disposable parser process. No network, DB, provider calls or source logging."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import io
import json
import os
import struct
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Any, TYPE_CHECKING

from app.schemas.document import (
    ExtractionQuality, ExtractionResult, MAX_FILE_BYTES, MAX_RESULT_BYTES, MAX_TEXT_CHARS,
    MAX_UNITS, OcrPage, SourceSpan,
)


if TYPE_CHECKING:
    from PIL import Image
    from pptx.opc.package import Part
    from pptx.oxml.xmlchemy import BaseOxmlElement
    from pptx.slide import Slide

# Header/footer-only text is not evidence of a usable source.
MIN_USEFUL_CHARS = 200
MIN_USEFUL_UNITS = 2
MAX_MARGIN_LINE_CHARS = 100
PARSER_RULES = "text/v4"


def _content_without_repeated_margins(spans: list[SourceSpan]) -> list[str]:
    """Discount common short boundary blocks, but retain repeated interior text."""
    units = [[" ".join(line.split()) for line in span.text.splitlines() if line.strip()]
             for span in spans]
    nonempty = [lines for lines in units if lines]
    occurrences = Counter(line for lines in nonempty for line in set(lines)
                          if len(line) <= MAX_MARGIN_LINE_CHARS)
    repeated = {line for line, count in occurrences.items()
                if count >= 2 and count * 2 >= len(nonempty)}
    content: list[str] = []
    for lines in units:
        # Keep source spans untouched so citations retain their original offsets.
        start, end = 0, len(lines)
        while start < end and lines[start] in repeated:
            start += 1
        while end > start and lines[end - 1] in repeated:
            end -= 1
        content.append("\n".join(lines[start:end]))
    return content


# A page with images and fewer non-space characters than this may hide its content in pictures.
OCR_THIN_CHARS = 150
OCR_MIN_IMAGE_SIDE = 96
OCR_MAX_IMAGES_PER_SLIDE = 4
OCR_MAX_SIDE = 2000
OCR_MAX_PIXELS = 40_000_000
OCR_MANIFEST = "ocr-manifest.json"

class DocumentRejected(Exception):
    """Only an allowlisted error code may cross the process boundary."""

@dataclass(frozen=True)
class OcrRender:
    """Where and how candidate page images are written for the network-enabled parent."""
    directory: Path
    max_pages: int
    dpi: int
    max_image_bytes: int
    positions: tuple[int, ...] = ()

def _encode_image(image: "Image.Image", max_bytes: int) -> bytes | None:
    """Downscale and encode as PNG, falling back to JPEG, until the file fits the byte cap."""
    from PIL import Image
    with closing(image.convert("RGB")) as rgb:
        scale = min(1.0, OCR_MAX_SIDE / max(rgb.size))
        for _ in range(4):
            size = (max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale)))
            resized = rgb if size == rgb.size else rgb.resize(size, Image.LANCZOS)
            try:
                for fmt, options in (("PNG", {"optimize": True}), ("JPEG", {"quality": 85})):
                    with io.BytesIO() as buffer:
                        resized.save(buffer, fmt, **options)
                        if buffer.tell() <= max_bytes:
                            return buffer.getvalue()
            finally:
                if resized is not rgb:
                    resized.close()
            scale *= 0.7
    return None

def _write_candidates(render: OcrRender, candidates: dict[int, list[bytes]],
                      dropped_images: dict[int, int] | None = None) -> None:
    """Persist encoded images plus a manifest outside the bounded JSON result."""
    render.directory.mkdir(parents=True, exist_ok=True)
    pages = []
    for position, blobs in sorted(candidates.items()):
        names = []
        for index, blob in enumerate(blobs):
            name = f"ocr-{position}-{index}.img"
            (render.directory / name).write_bytes(blob)
            names.append(name)
        pages.append({"position": position, "images": names,
                      "dropped_image_count": (dropped_images or {}).get(position, 0)})
    (render.directory / OCR_MANIFEST).write_text(json.dumps({"pages": pages}), encoding="utf-8")

def _render_pdf_pages(data: bytes, positions: list[int], render: OcrRender) -> dict[int, list[bytes]]:
    """Rasterize only the selected pages; a page that fails to render is simply skipped."""
    import pypdfium2 as pdfium
    result: dict[int, list[bytes]] = {}
    document = pdfium.PdfDocument(data)
    try:
        for position in positions:
            page = document[position - 1]
            try:
                width, height = page.get_size()
                scale = min(render.dpi / 72, OCR_MAX_SIDE / max(width, height, 1))
                if width * height * scale * scale > OCR_MAX_PIXELS:
                    continue
                encoded = _encode_image(page.render(scale=scale).to_pil(), render.max_image_bytes)
                if encoded:
                    result[position] = [encoded]
            except Exception:
                continue
            finally:
                page.close()
    finally:
        document.close()
    return result

def _slide_background(slide: "Slide") -> tuple["Part", list["BaseOxmlElement"]] | None:
    """Resolve the effective background and the part owning its image relationships."""
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    from pptx.oxml import parse_xml

    for owner in (slide, slide.slide_layout, slide.slide_layout.slide_master):
        background = owner._element.cSld.bg
        if background is None:
            continue
        if background.bgPr is not None:
            return owner.part, background.bgPr.xpath(".//a:blip")
        reference = background.bgRef
        if reference is None:
            return None
        index = int(reference.get("idx", "0"))
        if index in (0, 1000):
            return None
        # Style references are one-based; background styles start at 1001.
        theme = slide.slide_layout.slide_master.part.part_related_by(RT.THEME)
        root = parse_xml(theme.blob)
        styles = root.xpath("./a:themeElements/a:fmtScheme/" + (
            "a:bgFillStyleLst/*" if index >= 1001 else "a:fillStyleLst/*"
        ))
        offset = index - 1001 if index >= 1001 else index - 1
        return (theme, styles[offset].xpath(".//a:blip")) if 0 <= offset < len(styles) else None
    return None


def _slide_images(slide: "Slide", render: OcrRender) -> tuple[list[bytes], int]:
    """Encode effective background and shape pictures, reporting valid images omitted."""
    from PIL import Image
    from pptx.oxml.ns import qn
    from pptx.shapes.picture import Picture
    found: list[tuple[int, bytes]] = []

    def add(blob: bytes) -> None:
        with closing(Image.open(io.BytesIO(blob))) as image:
            width, height = image.size
        if min(width, height) >= OCR_MIN_IMAGE_SIDE and width * height <= OCR_MAX_PIXELS:
            found.append((width * height, blob))

    def visit(items: object) -> None:
        for shape in items:
            if shape.shape_type == 6:
                visit(shape.shapes)
            elif isinstance(shape, Picture):
                try:
                    add(shape.image.blob)
                except Exception:
                    continue

    visit(slide.shapes)
    background = _slide_background(slide)
    if background is not None:
        part, blips = background
        for blip in blips:
            try:
                add(part.related_part(blip.get(qn("r:embed"))).blob)
            except Exception:
                continue
    found.sort(key=lambda item: item[0], reverse=True)
    blobs = []
    for _, blob in found[:OCR_MAX_IMAGES_PER_SLIDE]:
        try:
            with closing(Image.open(io.BytesIO(blob))) as image:
                image.load()
                encoded = _encode_image(image, render.max_image_bytes)
        except Exception:
            continue
        if encoded:
            blobs.append(encoded)
    return blobs, len(found) - len(blobs)


ZIP_EXPANSION_LIMIT = 100 * 1024 * 1024
ZIP_BLOCK_BYTES = 64 * 1024


def _inflate_entry(data: bytes, entry: zipfile.ZipInfo, remaining: int) -> bytes:
    name_size, extra_size = struct.unpack_from("<HH", data, entry.header_offset + 26)
    cursor = entry.header_offset + 30 + name_size + extra_size
    end = cursor + entry.compress_size
    if end > len(data):
        raise DocumentRejected("DOCUMENT_INVALID")
    content = bytearray()

    def append(block: bytes) -> None:
        if len(content) + len(block) > remaining:
            raise DocumentRejected("DOCUMENT_LIMIT_EXCEEDED")
        content.extend(block)

    if entry.compress_type == zipfile.ZIP_STORED:
        while cursor < end:
            boundary = min(end, cursor + ZIP_BLOCK_BYTES)
            append(data[cursor:boundary])
            cursor = boundary
    else:
        inflater = zlib.decompressobj(-zlib.MAX_WBITS)
        pending = b""
        while True:
            if not pending and cursor < end:
                boundary = min(end, cursor + ZIP_BLOCK_BYTES)
                pending = data[cursor:boundary]
                cursor = boundary
            block = inflater.decompress(pending, min(ZIP_BLOCK_BYTES, remaining - len(content) + 1))
            pending = inflater.unconsumed_tail
            append(block)
            if inflater.eof:
                if pending or inflater.unused_data or cursor != end:
                    raise DocumentRejected("DOCUMENT_INVALID")
                break
            if not block and not pending and cursor == end:
                raise DocumentRejected("DOCUMENT_INVALID")
    if len(content) != entry.file_size or zlib.crc32(content) != entry.CRC:
        raise DocumentRejected("DOCUMENT_INVALID")
    return bytes(content)


def checked_pptx(data: bytes) -> io.BytesIO:
    """Repack only bytes actually inflated within a cumulative expansion limit."""
    target = io.BytesIO()
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(target, "w") as dest:
            entries = source.infolist()
            if len(entries) > 5000:
                raise DocumentRejected("DOCUMENT_LIMIT_EXCEEDED")
            names: set[str] = set()
            total = 0
            for entry in entries:
                name = entry.filename
                if (name in names or name.startswith("/") or "\\" in name
                    or any(part in (".", "..") for part in name.split("/"))
                    or entry.flag_bits & 1 or entry.compress_type not in (0, 8)):
                    raise DocumentRejected("DOCUMENT_INVALID")
                names.add(name)
                remaining = ZIP_EXPANSION_LIMIT - total
                if entry.file_size > remaining:
                    raise DocumentRejected("DOCUMENT_LIMIT_EXCEEDED")
                # Validate local headers and overlaps, but do not let ZipExtFile's
                # declared-size clamp hide extra output or a truncated deflate stream.
                with source.open(entry):
                    content = _inflate_entry(data, entry, remaining)
                total += len(content)
                dest.writestr(name, content)
            if not {"[Content_Types].xml", "ppt/presentation.xml"}.issubset(names):
                raise DocumentRejected("DOCUMENT_INVALID")
    except (zipfile.BadZipFile, RuntimeError, OSError, NotImplementedError, struct.error, zlib.error):
        raise DocumentRejected("DOCUMENT_INVALID") from None
    target.seek(0)
    return target


def extract(path: Path, source_type: str, include_notes: bool,
            ocr_render: OcrRender | None = None) -> ExtractionResult:
    """Preserve page/slide identities; render images only for thin pages when asked."""
    data = path.read_bytes()
    if not data or len(data) > MAX_FILE_BYTES:
        raise DocumentRejected("DOCUMENT_LIMIT_EXCEEDED")
    spans: list[SourceSpan] = []
    image_units: set[int] = set()
    slide_map: dict[int, Any] = {}
    chars = 0

    def add(kind: str, position: int, text: str) -> None:
        nonlocal chars
        text = text.replace("\x00", "").strip()
        chars += len(text)
        if chars > MAX_TEXT_CHARS:
            raise DocumentRejected("DOCUMENT_LIMIT_EXCEEDED")
        spans.append(SourceSpan(kind=kind, position=position, text=text))

    if source_type == "PDF":
        from pypdf import PdfReader
        if not data.startswith(b"%PDF-"):
            raise DocumentRejected("DOCUMENT_INVALID")
        # Reject structural violations reported by pypdf's strict mode; do not
        # silently repair malformed PDFs even when strict=False could recover them.
        reader = PdfReader(io.BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise DocumentRejected("DOCUMENT_ENCRYPTED")
        count = len(reader.pages)
        if not 1 <= count <= MAX_UNITS:
            raise DocumentRejected("DOCUMENT_LIMIT_EXCEEDED")
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            add("PAGE", number, text)
            if page.images:
                image_units.add(number)
    elif source_type == "PPTX":
        from pptx import Presentation
        from pptx.shapes.picture import Picture
        from pptx.slide import Slide
        presentation = Presentation(checked_pptx(data))
        count = len(presentation.slides)
        if not 1 <= count <= MAX_UNITS:
            raise DocumentRejected("DOCUMENT_LIMIT_EXCEEDED")

        def shape_text(shapes: object) -> list[str]:
            parts: list[str] = []
            for shape in shapes:
                if shape.shape_type == 6:  # GROUP
                    parts.extend(shape_text(shape.shapes))
                elif shape.has_table:
                    parts.extend("\t".join(cell.text for cell in row.cells) for row in shape.table.rows)
                elif shape.has_text_frame:
                    parts.append(shape.text_frame.text)
            return parts

        def contains_image(shapes: object) -> bool:
            return any(isinstance(shape, Picture) or
                       (shape.shape_type == 6 and contains_image(shape.shapes))
                       for shape in shapes)

        def background_has_image(slide: Slide) -> bool:
            background = _slide_background(slide)
            return background is not None and bool(background[1])

        for number, slide in enumerate(presentation.slides, 1):
            text = "\n".join(shape_text(slide.shapes))
            add("SLIDE", number, text)
            slide_map[number] = slide
            if contains_image(slide.shapes) or background_has_image(slide):
                image_units.add(number)
            if include_notes and slide.has_notes_slide:
                frame = slide.notes_slide.notes_text_frame
                if frame is not None and frame.text.strip():
                    add("NOTES", number, frame.text)
    else:
        raise DocumentRejected("DOCUMENT_INVALID")
    base = [span for span in spans if span.kind != "NOTES"]
    text_units = [span.position for span in base if span.text]
    content = _content_without_repeated_margins(base)
    ocr_suspected = [span.position for span, body in zip(base, content)
                     if span.position in image_units and not body.strip()]
    ranked = sorted(
        ((len("".join(body.split())), span.position) for span, body in zip(base, content)
         if span.position in image_units), key=lambda item: (item[0], item[1]))
    candidate_units = [position for size, position in ranked if size < OCR_THIN_CHARS]
    requested = list(ocr_render.positions) if ocr_render else []
    if any(position < 1 or position > count for position in requested):
        raise DocumentRejected("DOCUMENT_INVALID")
    outcomes = {position: OcrPage(position=position, status="PENDING")
                for position in sorted(set(candidate_units + requested))}
    if ocr_render is not None:
        # An explicit plan request is not displaced by globally thinner, unrelated pages.
        ordered = requested or candidate_units
        wanted = ordered[:ocr_render.max_pages]
        for position in ordered[ocr_render.max_pages:]:
            outcomes[position] = OcrPage(position=position, status="BUDGET_EXHAUSTED", reason="PAGE_LIMIT")
        candidates: dict[int, list[bytes]] = {}
        dropped_images: dict[int, int] = {}
        try:
            if source_type == "PDF" and wanted:
                candidates = _render_pdf_pages(data, wanted, ocr_render)
            elif source_type == "PPTX":
                for position in wanted:
                    blobs, dropped = _slide_images(slide_map[position], ocr_render)
                    if blobs:
                        candidates[position] = blobs
                        dropped_images[position] = dropped
            for position in wanted:
                if position not in candidates:
                    no_images = source_type == "PPTX" and position not in image_units
                    outcomes[position] = OcrPage(position=position,
                        status="NO_TEXT" if no_images else "FAILED",
                        reason="NO_ADDITIONAL_TEXT" if no_images else "RENDER_FAILED")
            if candidates:
                _write_candidates(ocr_render, candidates, dropped_images)
        except Exception:
            for position in wanted:
                outcomes[position] = OcrPage(position=position, status="FAILED", reason="RENDER_FAILED")
    blank = [span.position for span in base if not span.text and span.position not in ocr_suspected]
    useful_chars = sum(len("".join(text.split())) for text in content)
    required_units = min(MIN_USEFUL_UNITS, max(1, count - 1))
    useful = sum(bool(text) for text in content) >= required_units and useful_chars >= MIN_USEFUL_CHARS
    if not ocr_suspected:
        # No unit looks scanned. Text-less sources stay blocked, but are not OCR candidates.
        has_content = any(content) or any(span.text for span in spans if span.kind == "NOTES")
        status = "EXTRACTED" if has_content else "OCR_REQUIRED"
        warnings = ["NO_USABLE_TEXT"] if status == "OCR_REQUIRED" else []
    elif useful:
        status, warnings = "PARTIAL", ["PARTIAL_EXTRACTION"]
    else:
        status, warnings = "OCR_REQUIRED", ["OCR_REQUIRED"]
    if blank or ocr_suspected:
        warnings = ["EMPTY_UNITS"] + warnings
    return ExtractionResult(
        source_type=source_type, source_sha256=hashlib.sha256(data).hexdigest(),
        parser_version=f"{source_type.lower()}/{version('pypdf' if source_type == 'PDF' else 'python-pptx')};{PARSER_RULES}",
        include_notes=include_notes, unit_count=count, spans=spans, status=status, warnings=warnings,
        quality=ExtractionQuality(total_units=count, text_units=len(text_units),
                                  ocr_suspected_units=ocr_suspected, blank_units=blank,
                                  ocr_candidate_units=sorted(candidate_units),
                                  ocr_pages=list(outcomes.values())),
    )

def main() -> None:
    """Apply POSIX memory/CPU caps before importing third-party parsers."""
    if os.name == "posix":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (40, 40))
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_RESULT_BYTES,) * 2)
    output = Path(sys.argv[2])
    try:
        render = None
        if len(sys.argv) > 5:
            max_pages, dpi, max_bytes = (int(value) for value in sys.argv[5].split(","))
            positions = tuple(int(value) for value in sys.argv[6].split(",")) if len(sys.argv) > 6 else ()
            render = OcrRender(output.parent / "ocr", max_pages, dpi, max_bytes, positions)
        result = extract(Path(sys.argv[1]), sys.argv[3], sys.argv[4] == "true", render)
        encoded = result.model_dump_json().encode("utf-8")
        if len(encoded) > MAX_RESULT_BYTES:
            raise DocumentRejected("DOCUMENT_LIMIT_EXCEEDED")
    except DocumentRejected as exc:
        encoded = json.dumps({"error": str(exc)}).encode()
    except MemoryError:
        encoded = b'{"error":"DOCUMENT_LIMIT_EXCEEDED"}'
    except Exception:
        encoded = b'{"error":"DOCUMENT_INVALID"}'
    output.write_bytes(encoded)


if __name__ == "__main__":
    main()
