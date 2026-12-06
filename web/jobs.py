"""Local storage and the background process for a recognition job."""

import io
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID
from zipfile import ZipFile

from pipeline.export.markdown_content import make_markdown

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / "pipeline"
DATA = ROOT / "data"
JOBS = DATA / "web_runs"
EXECUTOR = ThreadPoolExecutor(max_workers=1)
LOCK = threading.Lock()
ACTIVE = set()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def directory(job_id):
    return JOBS / str(UUID(job_id))


def runtime():
    for relative in (".venv/bin/python", ".venv/Scripts/python.exe"):
        python = PIPELINE / relative
        if python.is_file():
            return python
    raise RuntimeError("Install the recognition environment using pipeline/bootstrap.py.")


def readiness():
    try:
        result = subprocess.run([str(runtime()), str(PIPELINE / "doctor.py")],
                                capture_output=True, text=True, timeout=60)
        report = json.loads(result.stdout)
        issues = [name for name, ready in report["checks"].items() if not ready]
        if not report.get("vlm", {}).get("verifier") and report["checks"].get("vlm"):
            issues.append("Qwen3-VL verifier")
        return {"ready": report["ready"] and not issues, "missing": issues}
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired):
        return {"ready": False, "missing": ["Recognition runtime. See the setup instructions in README.md."]}


SERVER = {"process": None}


def vlm_server():
    """Start (once) the resident VLM process; returns its socket path, or None.

    Keeping GLM-OCR and the verifier loaded saves their start-up on every job.  When the
    VLM environment is missing, jobs fall back to loading the models themselves.
    """
    address = DATA / "vlm.sock"
    process = SERVER["process"]
    if process is not None and process.poll() is None and address.exists():
        return address
    python = next((PIPELINE / relative for relative in (".venv-vlm/bin/python", ".venv-vlm/Scripts/python.exe")
                   if (PIPELINE / relative).is_file()), None)
    if python is None:
        return None
    DATA.mkdir(parents=True, exist_ok=True)
    log = (DATA / "vlm_server.log").open("a", encoding="utf-8")
    SERVER["process"] = subprocess.Popen([str(python), "-m", "recognition.vlm_server", "--socket", str(address)],
                                         cwd=PIPELINE, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(300):
        if address.exists():
            return address
        if SERVER["process"].poll() is not None:
            return None
        time.sleep(.1)
    return None


def job_environment():
    """Environment of a pipeline job.

    The resident VLM server is opt-in (``SNAP2NOTES_RESIDENT_VLM=1``): on a 16 GB Mac
    keeping both models loaded measured no faster than loading them per job.
    """
    environment = dict(os.environ)
    if os.environ.get("SNAP2NOTES_RESIDENT_VLM") != "1":
        return environment
    address = vlm_server()
    if address:
        environment["SNAP2NOTES_VLM_SERVER"] = str(address)
    return environment


def run(path):
    meta = path / "job.json"
    job = read_json(meta)
    output = path / "result"
    try:
        job.update(status="processing", error=None, failed=[])
        save(meta, job)
        # A retry can reuse inference, but must not serve a PDF left by a previous attempt.
        (output / "notes.pdf").unlink(missing_ok=True)
        with (path / "pipeline.log").open("w", encoding="utf-8") as log:
            result = subprocess.run([
                str(runtime()), str(PIPELINE / "pipeline.py"), "--ocr", "paddle",
                "--input", str(path / "input"), "--output", str(output),
                "--formula-work", str(path / "work"), "--resume",
            ], stdout=log, stderr=subprocess.STDOUT, timeout=1800, env=job_environment())
        if result.returncode not in (0, 2) or not (output / "notes.pdf").is_file():
            raise RuntimeError("Recognition did not produce a PDF. Check setup and retry.")
        document = read_json(output / "document.json")
        failed = [job["files"][int(item["source"].split(".")[0])-1]
                  for item in document.get("failures", [])]
        job.update(status="partial" if failed else "complete", failed=failed)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        message = str(error) if isinstance(error, RuntimeError) else "Recognition failed. Check the job log and retry."
        job.update(status="error", error=message)
    finally:
        with LOCK:
            try:
                save(meta, job)
            finally:
                ACTIVE.discard(path.name)


def enqueue(path):
    with LOCK:
        if path.name in ACTIVE:
            return False
        job = read_json(path / "job.json")
        job.update(status="queued", error=None, failed=[])
        save(path / "job.json", job)
        ACTIVE.add(path.name)
        EXECUTOR.submit(run, path)
        return True


def status(path):
    with LOCK:
        job = read_json(path / "job.json")
        if job["status"] in {"queued", "processing"} and path.name not in ACTIVE:
            job.update(status="interrupted", error="The server stopped during recognition. Retry to continue.")
        return job


def photo_pages(path, count):
    """Return the PDF page where each uploaded photo's notes start, or None for a photo with no notes."""
    output = path / "result"
    try:
        log = (output / "compile.log").read_text(encoding="utf-8", errors="replace")
        sources = [page["source_name"] for page in read_json(output / "document.json")["pages"]]
    except (OSError, ValueError, KeyError):
        return [None] * count
    starts = {int(page): int(number) for page, number in re.findall(r"SOURCE_PAGE_(\d+)_(\d+)", log)}
    if not starts:
        # Runs compiled before SOURCE_PAGE markers: count shipped pages before each photo's first item.
        shipped = 0
        for token in re.finditer(r"CONTENT_ITEM_(\d+)_\d+|(?<![^\s])\[(\d+)(?=[\]\s{<])", log):
            if token.group(2):
                shipped = int(token.group(2))
            else:
                starts.setdefault(int(token.group(1)), shipped + 1)
    pages = [None] * count
    for index, name in enumerate(sources):
        photo = int(Path(name).stem) - 1
        if index in starts and 0 <= photo < count:
            pages[photo] = starts[index]
    return pages


def latex_archive(output):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.write(output / "content.tex", "content.tex")
        for image in sorted((output / "figures").glob("*.png")):
            archive.write(image, f"figures/{image.name}")
    return buffer.getvalue()


def docx_download(output):
    """notes.docx from the run; runs from before Word export get one written on demand."""
    target = output / "notes.docx"
    if not target.is_file():
        if not (output / "content.json").is_file():
            raise FileNotFoundError(target)
        subprocess.run([str(runtime()), "-m", "export.docx_content", "--output", str(output)],
                       cwd=PIPELINE, capture_output=True, text=True, timeout=180, check=True)
    return target.read_bytes()


def markdown_download(output):
    content = read_json(output / "content.json")
    saved = output / "notes.md"
    markdown = saved.read_bytes() if saved.is_file() else make_markdown(content).encode("utf-8")
    figures = sorted({item["path"] for page in content["pages"] for item in page["items"]
                      if item["kind"] == "figure"})
    if not figures:
        return "notes.md", "text/markdown", markdown

    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("notes.md", markdown)
        for name in figures:
            image = (output / name).resolve()
            if image.parent != (output / "figures").resolve() or name != f"figures/{image.name}":
                raise ValueError("Invalid figure path in saved notes.")
            archive.write(image, name)
    return "notes-markdown.zip", "application/zip", buffer.getvalue()
