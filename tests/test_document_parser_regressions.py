"""Offline regressions for parser ownership, manifests and hostile containers."""

import asyncio
import time
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
import struct
import threading
import zipfile

import pytest
from PIL import Image
from pptx import Presentation
from pptx.oxml.xmlchemy import OxmlElement
from pydantic import ValidationError

from app.schemas.document import ExtractionResult
from app.services.document_parser import DocumentParser, ExtractionError
from app.services.document_parser_worker import DocumentRejected, checked_pptx, extract
from tests.test_documents import mixed_pdf, pdf_bytes


def partial_result(quality):
    return ExtractionResult(
        source_type="PDF", source_sha256="a" * 64, parser_version="test/v1",
        include_notes=False, status="PARTIAL", unit_count=3,
        spans=[{"kind": "PAGE", "position": n, "text": "Body" if n == 1 else ""}
               for n in range(1, 4)], warnings=[], quality=quality,
    )


def test_partial_quality_is_optional():
    assert partial_result(None).quality is None

@pytest.mark.parametrize("status", ["EXTRACTED", "PARTIAL"])
@pytest.mark.parametrize("quality", [None, dict(
    total_units=3, text_units=0, ocr_suspected_units=[2], blank_units=[1, 3],
)])
def test_success_requires_nonblank_span_without_relying_on_quality(status, quality):
    payload = partial_result(None).model_dump()
    payload.update(status=status, quality=quality)
    for span in payload["spans"]:
        span["text"] = " \n\t"
    with pytest.raises(ValidationError, match="Empty extraction cannot succeed"):
        ExtractionResult.model_validate(payload)

@pytest.mark.parametrize("source_type,kind", [("PDF", "PAGE"), ("PPTX", "SLIDE")])
@pytest.mark.parametrize("text_units", [0, 2])
def test_quality_text_units_must_match_nonblank_base_spans(source_type, kind, text_units):
    payload = partial_result(None).model_dump()
    payload.update(source_type=source_type, quality=dict(
        total_units=3, text_units=text_units, ocr_suspected_units=[2], blank_units=[3],
    ))
    for span in payload["spans"]:
        span["kind"] = kind
    with pytest.raises(ValidationError, match="Invalid extraction quality"):
        ExtractionResult.model_validate(payload)

@pytest.mark.parametrize("status", ["EXTRACTED", "PARTIAL"])
@pytest.mark.parametrize("text_units", [0, 1])
def test_notes_are_usable_text_but_not_quality_text_units(status, text_units):
    payload = dict(
        source_type="PPTX", source_sha256="a" * 64, parser_version="test/v1",
        include_notes=True, status=status, unit_count=1, warnings=[],
        spans=[dict(kind="SLIDE", position=1, text=" \t"),
               dict(kind="NOTES", position=1, text="Speaker explanation")],
        quality=dict(total_units=1, text_units=text_units,
                     ocr_suspected_units=[1], blank_units=[]),
    )
    if text_units:
        with pytest.raises(ValidationError, match="Invalid extraction quality"):
            ExtractionResult.model_validate(payload)
    else:
        assert ExtractionResult.model_validate(payload).status == status

@pytest.mark.parametrize("source_type,kind", [("PDF", "PAGE"), ("PPTX", "SLIDE")])
def test_text_units_can_overlap_ocr_candidates(source_type, kind):
    payload = partial_result(None).model_dump()
    payload.update(source_type=source_type, quality=dict(
        total_units=3, text_units=1, ocr_suspected_units=[1, 2], blank_units=[3],
    ))
    for span in payload["spans"]:
        span["kind"] = kind
        if span["position"] != 1:
            span["text"] = " \t"
    result = ExtractionResult.model_validate(payload)
    assert result.quality.text_units == 1
    assert result.quality.ocr_suspected_units == [1, 2]


@pytest.mark.parametrize("updates", [
    {"total_units": 2}, {"text_units": 4},
    {"ocr_suspected_units": [0]}, {"ocr_suspected_units": [4]},
    {"ocr_suspected_units": [2, 2]}, {"blank_units": [3, 3]},
    {"blank_units": [0]}, {"blank_units": [4]}, {"blank_units": [2]},
    {"ocr_suspected_units": []},
])
def test_partial_rejects_inconsistent_quality(updates):
    quality = dict(total_units=3, text_units=1, ocr_suspected_units=[2], blank_units=[3])
    quality.update(updates)
    with pytest.raises(ValidationError):
        partial_result(quality)


def test_partial_accepts_valid_disjoint_quality():
    assert partial_result(dict(total_units=3, text_units=1,
                               ocr_suspected_units=[2], blank_units=[3])).unit_count == 3


def pptx_with_background(*, inherited=False, text="", image_size=(2, 2)):
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    image = io.BytesIO()
    Image.new("RGB", image_size, "white").save(image, "PNG")
    image.seek(0)
    owner = (slide.slide_layout.slide_master if inherited == "master"
             else slide.slide_layout if inherited else slide)
    _, relationship = owner.part.get_or_add_image_part(image)
    bg = owner._element.cSld.get_or_add_bg()
    if bg.bgRef is not None:
        bg.remove(bg.bgRef)
    fill = OxmlElement("a:blipFill")
    blip = OxmlElement("a:blip")
    from pptx.oxml.ns import qn
    blip.set(qn("r:embed"), relationship)
    fill.append(blip)
    bg.get_or_add_bgPr().append(fill)
    if text:
        slide.shapes.add_textbox(0, 0, 1000000, 1000000).text = text
    output = io.BytesIO()
    presentation.save(output)
    return output.getvalue()


@pytest.mark.parametrize("inherited", [False, True, "master"])
@pytest.mark.parametrize("text", ["", "A useful short slide"])
def test_pptx_background_images_are_ocr_candidates(tmp_path, inherited, text):
    source = tmp_path / "background.pptx"
    source.write_bytes(pptx_with_background(inherited=inherited, text=text))
    result = extract(source, "PPTX", False)
    assert result.status == ("EXTRACTED" if text else "OCR_REQUIRED")
    assert result.quality.ocr_suspected_units == ([] if text else [1])
    assert result.quality.blank_units == []


def pptx_with_theme_background(*, inherited=False, index=1001, image_size=(2, 2)):
    from lxml import etree
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    from pptx.oxml import parse_xml
    from pptx.oxml.ns import qn

    presentation = Presentation(io.BytesIO(pptx_with_background(inherited=inherited, image_size=image_size)))
    slide = presentation.slides[0]
    owner = (slide.slide_layout.slide_master if inherited == "master"
             else slide.slide_layout if inherited else slide)
    bg = owner._element.cSld.bg
    fill = bg.bgPr[0]
    blip = fill.find(qn("a:blip"))
    image_part = owner.part.related_part(blip.get(qn("r:embed")))
    theme = slide.slide_layout.slide_master.part.part_related_by(RT.THEME)
    blip.set(qn("r:embed"), theme.relate_to(image_part, RT.IMAGE))
    root = parse_xml(theme.blob)
    styles = root.xpath("./a:themeElements/a:fmtScheme/" + (
        "a:bgFillStyleLst" if index >= 1001 else "a:fillStyleLst"
    ))[0]
    styles.replace(styles[index - 1001 if index >= 1001 else index - 1], fill)
    theme._blob = etree.tostring(root)
    bg.remove(bg.bgPr)
    reference = OxmlElement("p:bgRef")
    reference.set("idx", str(index))
    color = OxmlElement("a:schemeClr")
    color.set("val", "accent1")
    reference.append(color)
    bg.append(reference)
    output = io.BytesIO()
    presentation.save(output)
    return output.getvalue()

@pytest.mark.parametrize("inherited", [False, True, "master"])
@pytest.mark.parametrize("index", [1, 1001, 1003])
def test_theme_background_images_are_ocr_candidates(tmp_path, inherited, index):
    source = tmp_path / "theme-background.pptx"
    source.write_bytes(pptx_with_theme_background(inherited=inherited, index=index))
    result = extract(source, "PPTX", False)
    assert result.status == "OCR_REQUIRED"
    assert result.quality.ocr_suspected_units == [1]
    assert result.quality.blank_units == []

@pytest.mark.parametrize("inherited,override", [
    (True, "slide"), ("master", "slide"), ("master", "layout"),
])
def test_local_solid_background_overrides_theme_image(tmp_path, inherited, override):
    presentation = Presentation(io.BytesIO(pptx_with_theme_background(inherited=inherited)))
    slide = presentation.slides[0]
    owner = slide if override == "slide" else slide.slide_layout
    owner.background.fill.solid()
    source = tmp_path / "solid-over-theme.pptx"
    presentation.save(source)
    result = extract(source, "PPTX", False)
    assert result.quality.ocr_suspected_units == []
    assert result.quality.blank_units == [1]

@pytest.mark.parametrize("index", [0, 1000, 1002, 999, 1004])
def test_theme_reference_does_not_scan_other_or_absent_fill_styles(tmp_path, index):
    from pptx.oxml.ns import qn

    presentation = Presentation(io.BytesIO(pptx_with_theme_background()))
    presentation.slides[0]._element.cSld.bg.find(qn("p:bgRef")).set("idx", str(index))
    source = tmp_path / "nonimage-theme-reference.pptx"
    presentation.save(source)
    result = extract(source, "PPTX", False)
    assert result.quality.ocr_suspected_units == []
    assert result.quality.blank_units == [1]

def test_blank_pptx_stays_blank(tmp_path):
    presentation = Presentation()
    presentation.slides.add_slide(presentation.slide_layouts[6])
    source = tmp_path / "blank.pptx"
    presentation.save(source)
    result = extract(source, "PPTX", False)
    assert result.quality.blank_units == [1]
    assert result.quality.ocr_suspected_units == []


def zip_bytes(content, compression=zipfile.ZIP_DEFLATED):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=compression) as archive:
        archive.writestr("[Content_Types].xml", content)
        archive.writestr("ppt/presentation.xml", b"presentation")
    return output.getvalue()


def test_pptx_rejects_forged_uncompressed_size():
    data = bytearray(zip_bytes(b"x" * 200000))
    central = data.index(b"PK\x01\x02")
    # A central size of one makes ZipExtFile truncate output and check this CRC.
    import zlib
    struct.pack_into("I", data, central + 16, zlib.crc32(b"x"))
    struct.pack_into("I", data, central + 24, 1)
    struct.pack_into("I", data, 14, zlib.crc32(b"x"))
    struct.pack_into("I", data, 22, 1)
    with pytest.raises(DocumentRejected, match="DOCUMENT_INVALID"):
        checked_pptx(bytes(data))


def test_pptx_rejects_truncated_deflate_stream():
    data = bytearray(zip_bytes(b"x" * 200000))
    central = data.index(b"PK\x01\x02")
    compressed = struct.unpack_from("I", data, central + 20)[0]
    struct.pack_into("I", data, central + 20, compressed - 1)
    struct.pack_into("I", data, 18, compressed - 1)
    with pytest.raises(DocumentRejected, match="DOCUMENT_INVALID"):
        checked_pptx(bytes(data))


def test_pptx_repack_preserves_multi_block_content():
    content = bytes(range(256)) * 1024
    with zipfile.ZipFile(checked_pptx(zip_bytes(content))) as archive:
        assert archive.read("[Content_Types].xml") == content


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_pptx_cumulative_expansion_boundary(monkeypatch, compression):
    from app.services import document_parser_worker as worker
    data = zip_bytes(b"x" * 150000, compression)
    monkeypatch.setattr(worker, "ZIP_EXPANSION_LIMIT", 150000 + len(b"presentation"))
    checked_pptx(data)
    monkeypatch.setattr(worker, "ZIP_EXPANSION_LIMIT", 150000 + len(b"presentation") - 1)
    with pytest.raises(DocumentRejected, match="DOCUMENT_LIMIT_EXCEEDED"):
        checked_pptx(data)


def test_pptx_forged_size_cannot_bypass_actual_expansion_limit(monkeypatch):
    from app.services import document_parser_worker as worker
    data = bytearray(zip_bytes(b"x" * 200000))
    central = data.index(b"PK\x01\x02")
    struct.pack_into("<I", data, central + 24, 1)
    struct.pack_into("<I", data, 22, 1)
    monkeypatch.setattr(worker, "ZIP_EXPANSION_LIMIT", 100000)
    with pytest.raises(DocumentRejected, match="DOCUMENT_LIMIT_EXCEEDED"):
        checked_pptx(bytes(data))


def test_pptx_decompression_uses_bounded_input_and_output_blocks(monkeypatch):
    import random
    from app.services import document_parser_worker as worker
    content = random.Random(0).randbytes(200000)
    data = zip_bytes(content)
    original = worker.zlib.decompressobj
    calls = []

    class BoundedInflater:
        def __init__(self, *args):
            self.inner = original(*args)

        def decompress(self, block, max_length):
            assert len(block) <= worker.ZIP_BLOCK_BYTES
            assert 0 < max_length <= worker.ZIP_BLOCK_BYTES
            calls.append(max_length)
            return self.inner.decompress(block, max_length)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    monkeypatch.setattr(worker.zlib, "decompressobj", BoundedInflater)
    with zipfile.ZipFile(checked_pptx(data)) as archive:
        assert archive.read("[Content_Types].xml") == content
    assert len(calls) >= 4


def test_solid_slide_background_overrides_inherited_image(tmp_path):
    presentation = Presentation(io.BytesIO(pptx_with_background(inherited=True)))
    presentation.slides[0].background.fill.solid()
    source = tmp_path / "override.pptx"
    presentation.save(source)
    result = extract(source, "PPTX", False)
    assert result.quality.ocr_suspected_units == []
    assert result.quality.blank_units == [1]


@pytest.mark.parametrize("useful_body", [True, False])
def test_image_page_with_repeated_header_needs_ocr(tmp_path, useful_body):
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject
    body = "Normalization removes redundancy in database relations. " * 5 if useful_body else ""
    reader = PdfReader(io.BytesIO(mixed_pdf(["Course header\n" + body] * 2)))
    writer = PdfWriter()
    for number, page in enumerate(reader.pages):
        writer.add_page(page)
        if number == 0:
            stream = DecodedStreamObject()
            stream.set_data(b"q 100 0 0 100 0 0 cm /Im0 Do Q BT /F1 12 Tf 0 0 Td (Course header) Tj ET")
            # Reuse the same font resources as the following textual page.
            page = writer.pages[-1]
            page[NameObject("/Resources")][NameObject("/Font")] = reader.pages[1]["/Resources"]["/Font"]
            page[NameObject("/Contents")] = writer._add_object(stream)
    source = tmp_path / "scan-header.pdf"
    writer.write(source)
    result = extract(source, "PDF", False)
    assert result.status == ("PARTIAL" if useful_body else "OCR_REQUIRED")
    assert result.quality.ocr_suspected_units == [1]
    assert result.quality.blank_units == []
    assert result.spans[0].text == "Course header"
    assert result.spans[1].text.startswith("Course header")


def test_short_document_with_one_substantial_page_can_be_partial(tmp_path):
    source = tmp_path / "short.pdf"
    source.write_bytes(mixed_pdf(["Normalization removes redundancy in relations. " * 6]))
    result = extract(source, "PDF", False)
    assert result.status == "PARTIAL"
    assert result.quality.ocr_suspected_units == [1]


@pytest.mark.parametrize("inherited", [False, True, "master"])
@pytest.mark.parametrize("theme_index", [None, 1, 1001, 1003])
def test_targeted_pptx_renders_effective_background_and_pictures(tmp_path, inherited, theme_index):
    from pptx.oxml.ns import qn
    from app.services.document_parser_worker import OCR_MANIFEST, OcrRender

    data = (pptx_with_background(inherited=inherited, image_size=(128, 128))
            if theme_index is None else pptx_with_theme_background(
                inherited=inherited, index=theme_index, image_size=(128, 128)))
    presentation = Presentation(io.BytesIO(data))
    slide = presentation.slides[0]
    owner = (slide.slide_layout.slide_master if inherited == "master"
             else slide.slide_layout if inherited else slide)
    bg = owner._element.cSld.bg
    assert bg is not None
    if theme_index is None:
        blip = bg.bgPr.xpath("./a:blipFill/a:blip")[0]
        assert owner.part.related_part(blip.get(qn("r:embed"))).content_type == "image/png"
    else:
        assert bg.bgPr is None and int(bg.bgRef.get("idx")) == theme_index
    picture = io.BytesIO()
    Image.new("RGB", (128, 128), "red").save(picture, "PNG")
    picture.seek(0)
    shapes = slide.shapes.add_group_shape().shapes if inherited == "master" else slide.shapes
    shapes.add_picture(picture, 0, 0)
    source = tmp_path / "targeted.pptx"
    presentation.save(source)
    # Round-trip the real package, rather than testing synthetic shape mocks.
    with zipfile.ZipFile(source) as package:
        owner_name = ("ppt/slideMasters/slideMaster1.xml" if inherited == "master"
                      else "ppt/slideLayouts/slideLayout7.xml" if inherited
                      else "ppt/slides/slide1.xml")
        assert b"<p:bg" in package.read(owner_name)
    directory = tmp_path / "rendered"
    result = extract(source, "PPTX", False, OcrRender(directory, 5, 144, 100000, (1,)))
    manifest = json.loads((directory / OCR_MANIFEST).read_text())
    row, = manifest["pages"]
    pixels = {Image.open(directory / name).getpixel((0, 0)) for name in row["images"]}
    assert pixels == {(255, 255, 255), (255, 0, 0)}
    assert row.get("dropped_image_count", 0) == 0
    assert result.quality.ocr_pages[0].status == "PENDING"

@pytest.mark.parametrize("theme", [False, True])
@pytest.mark.parametrize("override", ["solid", "noFill", "zero_ref"])
def test_targeted_pptx_does_not_render_overridden_background(tmp_path, theme, override):
    from app.services.document_parser_worker import OCR_MANIFEST, OcrRender

    data = (pptx_with_theme_background(inherited="master", image_size=(128, 128)) if theme
            else pptx_with_background(inherited="master", image_size=(128, 128)))
    presentation = Presentation(io.BytesIO(data))
    slide = presentation.slides[0]
    if override == "solid":
        slide.background.fill.solid()
    elif override == "noFill":
        slide._element.cSld.get_or_add_bg().get_or_add_bgPr().append(OxmlElement("a:noFill"))
    else:
        reference = OxmlElement("p:bgRef")
        reference.set("idx", "0")
        slide._element.cSld.get_or_add_bg().append(reference)
    source = tmp_path / "overridden.pptx"
    presentation.save(source)
    directory = tmp_path / "rendered"
    result = extract(source, "PPTX", False, OcrRender(directory, 5, 144, 100000, (1,)))
    assert not (directory / OCR_MANIFEST).exists()
    assert result.quality.ocr_pages[0].status == "NO_TEXT"

@pytest.mark.parametrize("background", [False, True])
def test_targeted_pptx_manifest_reports_images_dropped_by_limit(tmp_path, background):
    from app.services.document_parser_worker import OCR_MANIFEST, OCR_MAX_IMAGES_PER_SLIDE, OcrRender

    presentation = Presentation(io.BytesIO(pptx_with_background(image_size=(128, 128)))) if background else Presentation()
    slide = presentation.slides[0] if background else presentation.slides.add_slide(presentation.slide_layouts[6])
    for index in range(OCR_MAX_IMAGES_PER_SLIDE + 2):
        picture = io.BytesIO()
        Image.new("RGB", (128 + index, 128 + index), (index, 0, 0)).save(picture, "PNG")
        picture.seek(0)
        slide.shapes.add_picture(picture, 0, 0)
    icon = io.BytesIO()
    Image.new("RGB", (2, 2), "black").save(icon, "PNG")
    icon.seek(0)
    slide.shapes.add_picture(icon, 0, 0)
    source = tmp_path / "many-pictures.pptx"
    presentation.save(source)
    directory = tmp_path / "rendered"
    extracted = extract(source, "PPTX", False, OcrRender(directory, 5, 144, 100000, (1,)))
    row, = json.loads((directory / OCR_MANIFEST).read_text())["pages"]
    assert len(row["images"]) == OCR_MAX_IMAGES_PER_SLIDE
    assert row["dropped_image_count"] == 2 + int(background)

    from tests.test_ocr import FakeCache, service
    transcribe = AsyncMock(side_effect=AssertionError("No provider calls allowed"))
    cache = FakeCache()
    ocr = service(SimpleNamespace(transcribe=transcribe), cache)
    cache.stored.update({ocr._key((directory / name).read_bytes()): "Recovered image text"
                         for name in row["images"]})
    recovered = asyncio.run(ocr.enrich(extracted, directory, deadline=time.monotonic() + 20))
    transcribe.assert_not_awaited()
    page, = recovered.quality.ocr_pages
    assert (page.status, page.reason) == ("FAILED", "RENDER_FAILED")
    assert recovered.quality.ocr_suspected_units == [1]
    assert any("Recovered image text" in span.text for span in recovered.spans)

@pytest.mark.parametrize("upload,spawn,parse,expected", [
    (0, 0, 0, 30), (20, 0, 0, 22), (10, 5, 5, 22), (40, 0, 0, 2),
    (42, 0, 0, None), (43, 0, 0, None),
])
def test_ocr_budget_covers_upload_spawn_and_parse_without_paid_overrun(
    tmp_path, monkeypatch, upload, spawn, parse, expected,
):
    from app.services import document_parser
    from app.services.document_parser_worker import OCR_MANIFEST

    clock = [100.0]
    monkeypatch.setattr(document_parser, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    source = tmp_path / "scan.pdf"
    source.write_bytes(mixed_pdf(["Body"]))
    original = extract(source, "PDF", False)
    ocr = SimpleNamespace(enrich=AsyncMock(return_value=original))

    class Child:
        returncode = 0

        async def wait(self):
            clock[0] += parse

    async def create(*args, **kwargs):
        clock[0] += spawn
        output = Path(args[4])
        output.write_text(original.model_dump_json(), encoding="utf-8")
        directory = output.parent / "ocr"
        directory.mkdir()
        (directory / OCR_MANIFEST).write_text('{"pages":[{"position":1,"images":["scan.img"]}]}')
        return Child()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)

    async def stream():
        clock[0] += upload
        yield source.read_bytes()

    async def run():
        parser = DocumentParser(timeout_seconds=45, ocr=ocr, ocr_render=(5, 144, 100000), ocr_budget_seconds=30)
        try:
            return await parser.extract(stream(), "PDF", False, ocr_mode="targeted", ocr_positions=(1,))
        finally:
            await parser.aclose()

    result = asyncio.run(run())
    if expected is None:
        ocr.enrich.assert_not_awaited()
        page = next(page for page in result.quality.ocr_pages if page.position == 1)
        assert (page.status, page.reason) == ("BUDGET_EXHAUSTED", "TIME_BUDGET")
    else:
        ocr.enrich.assert_awaited_once()
        assert ocr.enrich.await_args.kwargs["deadline"] == clock[0] + expected

class DelayedChild:
    def __init__(self):
        self.killed = False
        self.exited = threading.Event()
        self.waiting = threading.Event()

    def poll(self):
        return -9 if self.exited.is_set() else None

    def kill(self):
        self.killed = True

    def wait(self):
        self.waiting.set()
        assert self.exited.wait(5)
        return -9


@pytest.mark.parametrize("cancel_close", [False, True])
@pytest.mark.parametrize("kill_error", [False, True])
def test_shutdown_owns_delayed_spawn_and_reap(monkeypatch, cancel_close, kill_error):
    from app.services import document_parser
    spawn_started, spawn_release = threading.Event(), threading.Event()
    child = DelayedChild()
    folders = []
    if kill_error:
        def failed_kill():
            child.killed = True
            raise PermissionError("synthetic kill failure")
        monkeypatch.setattr(child, "kill", failed_kill)

    async def unsupported(*args, **kwargs):
        raise NotImplementedError

    def spawn(args, **kwargs):
        folders.append(Path(args[4]).parent)
        spawn_started.set()
        assert spawn_release.wait(5)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", unsupported)
    monkeypatch.setattr(document_parser.subprocess, "Popen", spawn)

    async def stream():
        yield pdf_bytes()

    async def run():
        parser = DocumentParser(max_concurrency=1)
        active = asyncio.create_task(parser.extract(stream(), "PDF", False))
        closing = None
        try:
            assert await asyncio.to_thread(spawn_started.wait, 2)
            # Shutdown starts BEFORE request cancellation registers a cleanup task.
            closing = asyncio.create_task(parser.aclose())
            await asyncio.sleep(0.02)
            assert not closing.done()
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
            assert parser._cleanup_tasks
            if cancel_close:
                closing.cancel()
                await asyncio.gather(closing, return_exceptions=True)
                assert all(not task.cancelled() for task in parser._cleanup_tasks)
            spawn_release.set()
            assert await asyncio.to_thread(child.waiting.wait, 2)
            assert child.killed and parser._slots._value == 0
            assert folders[0].exists()
            assert all(not task.done() for task in parser._cleanup_tasks)
            if cancel_close:
                for task in parser._cleanup_tasks:
                    task.cancel()
                await asyncio.sleep(0.02)
                assert parser._slots._value == 0 and folders[0].exists()
                assert all(not task.done() for task in parser._cleanup_tasks)
            if not cancel_close:
                assert not closing.done()
            child.exited.set()
            await asyncio.wait_for(parser.aclose(), 2)
            if closing is not None:
                await asyncio.gather(closing, return_exceptions=True)
            assert parser._slots._value == 1 and not parser._cleanup_tasks
            assert not folders[0].exists()
            with pytest.raises(ExtractionError, match="DOCUMENT_CAPACITY_REACHED"):
                await parser.extract(stream(), "PDF", False)
        finally:
            spawn_release.set()
            child.exited.set()
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
            if closing is not None:
                await asyncio.gather(closing, return_exceptions=True)
            await parser.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("threaded", [False, True])
@pytest.mark.parametrize("kill_error", [False, True])
def test_repeated_request_cancellation_retains_wait_ownership(monkeypatch, threaded, kill_error):
    from app.services import document_parser
    child = DelayedChild()
    folders = []
    if kill_error:
        def failed_kill():
            child.killed = True
            raise OSError("synthetic kill failure")
        monkeypatch.setattr(child, "kill", failed_kill)

    class NativeChild:
        @property
        def returncode(self):
            return child.poll()

        def kill(self):
            child.kill()

        async def wait(self):
            return await asyncio.to_thread(child.wait)

    async def create(*args, **kwargs):
        if threaded:
            raise NotImplementedError
        folders.append(Path(args[4]).parent)
        return NativeChild()

    def spawn(args, **kwargs):
        folders.append(Path(args[4]).parent)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(document_parser.subprocess, "Popen", spawn)

    async def stream():
        yield pdf_bytes()

    async def run():
        parser = DocumentParser(max_concurrency=1)
        active = asyncio.create_task(parser.extract(stream(), "PDF", False))
        try:
            assert await asyncio.to_thread(child.waiting.wait, 2)
            active.cancel()
            for _ in range(100):
                if child.killed:
                    break
                await asyncio.sleep(0.005)
            assert child.killed
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
            closing = asyncio.create_task(parser.aclose())
            await asyncio.sleep(0.02)
            assert not closing.done()
            closing.cancel()
            await asyncio.gather(closing, return_exceptions=True)
            assert parser._slots._value == 0 and folders[0].exists()
            assert parser._cleanup_tasks
            assert all(not task.done() for task in parser._cleanup_tasks)
            child.exited.set()
            await asyncio.wait_for(parser.aclose(), 2)
            assert parser._slots._value == 1 and not folders[0].exists()
        finally:
            child.exited.set()
            active.cancel()
            await asyncio.gather(active, return_exceptions=True)
            await parser.aclose()

    asyncio.run(run())
