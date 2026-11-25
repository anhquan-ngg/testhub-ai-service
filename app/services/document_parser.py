"""Bounded document intake and killable child-process orchestration."""

import asyncio
import functools
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING

from app.schemas.document import ExtractionResult, MAX_FILE_BYTES, MAX_RESULT_BYTES, MAX_UNITS, OcrPage
from app.services.document_parser_worker import OCR_MANIFEST

if TYPE_CHECKING:
    from app.services.ocr import OcrService

logger = logging.getLogger(__name__)


class ExtractionError(Exception):
    """Sanitized extraction failure mapped at the API boundary."""

    def __init__(self, code: str, status: int = 422) -> None:
        self.code = code
        self.status = status
        super().__init__(code)


class ThreadedProcess:
    """Child process waited in a thread when the event loop cannot spawn subprocesses."""

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self._process = process

    @property
    def returncode(self) -> int | None:
        return self._process.poll()

    def kill(self) -> None:
        self._process.kill()

    async def wait(self) -> int:
        return await asyncio.to_thread(self._process.wait)


class DocumentParser:
    def __init__(
        self, *, timeout_seconds: float = 45, max_concurrency: int = 2,
        ocr: "OcrService | None" = None, ocr_render: tuple[int, int, int] | None = None,
        ocr_budget_seconds: float = 0,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        # (max_pages, dpi, max_image_bytes) for the child; the parent transcribes what it renders.
        self.ocr = ocr
        self.ocr_render = ocr_render
        self.ocr_budget_seconds = ocr_budget_seconds
        self._slots = asyncio.Semaphore(max_concurrency)
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._closing = False
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()

    async def _cleanup_spawn(
        self, spawn: asyncio.Future[subprocess.Popen[bytes]], folder: tempfile.TemporaryDirectory[str],
    ) -> None:
        """Own a late spawn until its child can be killed/reaped and files removed."""
        try:
            while True:
                try:
                    process = await asyncio.shield(spawn)
                    break
                except asyncio.CancelledError:
                    if spawn.cancelled():
                        raise
        except BaseException:
            folder.cleanup()
            raise
        await self._cleanup_process(ThreadedProcess(process), folder)

    async def _cleanup_process(
        self, process: asyncio.subprocess.Process | ThreadedProcess,
        folder: tempfile.TemporaryDirectory[str],
    ) -> None:
        """Retain child ownership through repeated request cancellation during wait."""
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            except OSError as exc:
                # A failed kill does not transfer ownership or prove the child exited.
                logger.warning("document_kill_failed error_type=%s", type(exc).__name__)
        # Executor futures survive cancellation of every task at loop shutdown.
        if isinstance(process, ThreadedProcess):
            wait = asyncio.get_running_loop().run_in_executor(None, process._process.wait)
        else:
            wait = asyncio.create_task(process.wait())
        try:
            while True:
                try:
                    await asyncio.shield(wait)
                    break
                except asyncio.CancelledError:
                    if wait.cancelled():
                        wait = asyncio.create_task(process.wait())
        finally:
            folder.cleanup()

    async def aclose(self) -> None:
        """Stop intake and drain active requests before waiting for transferred cleanup."""
        self._closing = True
        await self._idle.wait()
        while self._cleanup_tasks:
            await asyncio.shield(asyncio.gather(*self._cleanup_tasks, return_exceptions=True))

    def _cleanup_finished(self, task: asyncio.Task[None]) -> None:
        self._cleanup_tasks.discard(task)
        self._slots.release()
        if not task.cancelled() and task.exception() is not None:
            logger.warning("document_spawn_cleanup_failed error_type=%s", type(task.exception()).__name__)

    async def extract(
        self, stream: AsyncIterator[bytes], source_type: str, include_notes: bool,
        *, ocr_mode: str = "off", ocr_positions: tuple[int, ...] = (),
    ) -> ExtractionResult:
        """Bound request time; retain capacity for any late spawn until cleanup completes."""
        if (ocr_mode not in {"off", "targeted"}
                or (ocr_mode == "targeted" and not ocr_positions)
                or (ocr_mode == "off" and ocr_positions)
                or len(ocr_positions) > 30 or len(set(ocr_positions)) != len(ocr_positions)
                or any(type(position) is not int or not 1 <= position <= MAX_UNITS for position in ocr_positions)):
            raise ExtractionError("DOCUMENT_INVALID")
        if self._closing:
            raise ExtractionError("DOCUMENT_CAPACITY_REACHED", 503)
        self._active += 1
        self._idle.clear()
        acquired = False
        cleanup: list[asyncio.Task[None]] = []
        try:
            try:
                await asyncio.wait_for(self._slots.acquire(), 0.1)
            except TimeoutError:
                raise ExtractionError("DOCUMENT_CAPACITY_REACHED", 503) from None
            acquired = True
            if self._closing:
                raise ExtractionError("DOCUMENT_CAPACITY_REACHED", 503)
            deadline = time.monotonic() + self.timeout_seconds
            return await asyncio.wait_for(
                self._extract(stream, source_type, include_notes, cleanup, ocr_mode, ocr_positions,
                              deadline=deadline), self.timeout_seconds,
            )
        except TimeoutError:
            raise ExtractionError("DOCUMENT_TIMEOUT", 504) from None
        except ExtractionError:
            raise
        except Exception as exc:
            logger.warning("document_processing_failed error_type=%s", type(exc).__name__)
            raise ExtractionError("DOCUMENT_PROCESS_FAILED", 503) from None
        finally:
            if acquired and not cleanup:
                self._slots.release()
            self._active -= 1
            if not self._active:
                self._idle.set()

    async def _extract(
        self, stream: AsyncIterator[bytes], source_type: str, include_notes: bool,
        cleanup: list[asyncio.Task[None]], ocr_mode: str = "off", ocr_positions: tuple[int, ...] = (),
        *, deadline: float,
    ) -> ExtractionResult:
        folder = tempfile.TemporaryDirectory(prefix="testhub-document-")
        try:
            source, output = Path(folder.name) / "source", Path(folder.name) / "result.json"
            size = 0
            with source.open("wb") as handle:
                async for block in stream:
                    size += len(block)
                    if size > MAX_FILE_BYTES:
                        raise ExtractionError("DOCUMENT_LIMIT_EXCEEDED", 413)
                    handle.write(block)
            if not size:
                raise ExtractionError("DOCUMENT_INVALID")
            args = (
                sys.executable, "-m", "app.services.document_parser_worker",
                str(source), str(output), source_type, str(include_notes).lower(),
                *((",".join(map(str, self.ocr_render)), ",".join(map(str, ocr_positions)))
                  if ocr_mode == "targeted" and self.ocr and self.ocr_render else ()),
            )
            options = {
                "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
                "cwd": str(Path(__file__).resolve().parents[2]),
                "env": {"PYTHONUTF8": "1", **{
                    name: os.environ[name]
                    for name in ("SystemRoot", "WINDIR", "TEMP", "TMP")
                    if name in os.environ
                }},
            }
            process: asyncio.subprocess.Process | ThreadedProcess
            try:
                process = await asyncio.create_subprocess_exec(*args, **options)
            except NotImplementedError:
                # e.g. uvicorn --reload on Windows runs a SelectorEventLoop.
                logger.info("document_subprocess_thread_fallback")
                # A bare executor future, unlike a task, is not cancelled by loop shutdown,
                # so the spawned Popen result is never abandoned before it is reaped.
                spawn = asyncio.get_running_loop().run_in_executor(
                    None, functools.partial(subprocess.Popen, args, **options),
                )
                try:
                    process = ThreadedProcess(await asyncio.shield(spawn))
                except asyncio.CancelledError:
                    task = asyncio.create_task(self._cleanup_spawn(spawn, folder))
                    cleanup.append(task)
                    self._cleanup_tasks.add(task)
                    task.add_done_callback(self._cleanup_finished)
                    raise
            try:
                await process.wait()
            finally:
                if process.returncode is None:
                    task = asyncio.create_task(self._cleanup_process(process, folder))
                    cleanup.append(task)
                    self._cleanup_tasks.add(task)
                    task.add_done_callback(self._cleanup_finished)
                    await asyncio.shield(task)
            if not output.exists() or output.stat().st_size > MAX_RESULT_BYTES:
                raise ExtractionError("DOCUMENT_PROCESS_FAILED")
            raw = output.read_bytes()
            try:
                value = json.loads(raw)
                if isinstance(value, dict) and value.get("error") in {
                    "DOCUMENT_INVALID", "DOCUMENT_ENCRYPTED", "DOCUMENT_LIMIT_EXCEEDED",
                }:
                    raise ExtractionError(value["error"])
                result = ExtractionResult.model_validate_json(raw)
            except (ValueError, TypeError):
                raise ExtractionError("DOCUMENT_PROCESS_FAILED") from None
            if any(position > result.unit_count for position in ocr_positions):
                raise ExtractionError("DOCUMENT_INVALID")
            ocr_dir = Path(folder.name) / "ocr"
            if ocr_mode == "targeted":
                if self.ocr is None or self.ocr_render is None:
                    pages = {page.position: page for page in result.quality.ocr_pages}
                    pages.update({position: OcrPage(position=position, status="DISABLED", reason="OCR_DISABLED")
                                  for position in ocr_positions})
                    result.quality.ocr_pages = [pages[position] for position in sorted(pages)]
                elif (ocr_dir / OCR_MANIFEST).is_file():
                    budget = min(self.ocr_budget_seconds, deadline - time.monotonic() - 3)
                    if budget > 0:
                        result = await self.ocr.enrich(result, ocr_dir, budget)
                    else:
                        result.quality.ocr_pages = [
                            OcrPage(position=page.position, status="BUDGET_EXHAUSTED", reason="TIME_BUDGET")
                            if page.status == "PENDING" and page.position in ocr_positions else page
                            for page in result.quality.ocr_pages
                        ]
            return result
        finally:
            if not cleanup:
                folder.cleanup()
