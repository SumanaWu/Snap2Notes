"""Snap2Notes browser interface for the standalone recognition pipeline."""

from datetime import datetime, timezone
import io
import logging
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

from . import jobs

log = logging.getLogger("snap2notes.web")
STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Snap2Notes")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
register_heif_opener()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/readiness")
def readiness():
    return jobs.readiness()


def decode(name, data):
    """Return an upright RGB image, or raise ValueError with a message for the user."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "HEIF", "WEBP", "TIFF"}:
                raise ValueError(f"{name} is a {image.format} image. Use JPG, PNG, HEIC, WebP or TIFF.")
            if image.width * image.height > 40_000_000:
                raise ValueError(f"{name} exceeds the 40 megapixel limit.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as error:
        log.warning("Could not decode upload %s (%d bytes, starts %r): %s", name, len(data), data[:16], error)
        raise ValueError(f"Could not read {name}: the file is damaged or is not really a "
                         "JPG, PNG, HEIC, WebP or TIFF image. Open it and save or export it again, "
                         "then upload the new copy.") from error


@app.post("/api/notes", status_code=202)
def upload(files: list[UploadFile] = File()):
    if not 1 <= len(files) <= 12:
        raise HTTPException(422, "Choose between 1 and 12 photos.")
    if not jobs.readiness()["ready"]:
        raise HTTPException(503, "The recognition models or XeLaTeX are not ready. Check the setup instructions.")
    path = jobs.directory(str(uuid4()))
    input_dir = path / "input"
    input_dir.mkdir(parents=True)
    names = []
    try:
        for index, file in enumerate(files, 1):
            name = Path(file.filename or "Untitled photo").name
            data = file.file.read(20 * 1024 * 1024 + 1)
            if not data:
                raise ValueError(f"{name} arrived empty. Select it again from its folder on disk and retry.")
            if len(data) > 20 * 1024 * 1024:
                raise ValueError(f"{name} exceeds the 20 MB file limit.")
            image = decode(name, data)
            try:
                image.save(input_dir / f"{index:03d}.png")
            except OSError as error:
                log.exception("Could not save upload %s", name)
                raise RuntimeError(f"The server could not save {name}. Check free disk space and retry.") from error
            names.append(name)
    except ValueError as error:
        shutil.rmtree(path)
        raise HTTPException(422, str(error)) from error
    except RuntimeError as error:
        shutil.rmtree(path)
        raise HTTPException(500, str(error)) from error
    finally:
        for file in files:
            file.file.close()
    jobs.save(path / "job.json", {
        "id": path.name, "files": names, "status": "queued",
        "created": datetime.now(timezone.utc).isoformat(), "failed": [], "error": None,
    })
    jobs.enqueue(path)
    return jobs.status(path)


def locate(job_id):
    try:
        path = jobs.directory(job_id)
    except ValueError as error:
        raise HTTPException(404, "Note not found.") from error
    if (path / "job.json").is_file():
        return path, False
    old = jobs.DATA / path.name
    if (old / "note.json").is_file():
        return old, True
    raise HTTPException(404, "Note not found.")


def legacy(path):
    data = jobs.read_json(path / "note.json")
    return {"id": path.name, "files": [page["name"] for page in data["pages"]],
            "status": "legacy", "markdown": data.get("markdown", "")}


@app.get("/api/notes")
def history():
    current = list(jobs.JOBS.glob("*/job.json"))
    previous = list(jobs.DATA.glob("*/note.json"))
    records = sorted(current + previous, key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"id": path.parent.name,
             "files": jobs.status(path.parent)["files"] if path.name == "job.json" else legacy(path.parent)["files"]}
            for path in records]


@app.get("/api/notes/{job_id}")
def note(job_id: str):
    path, old = locate(job_id)
    if old:
        return legacy(path)
    job = jobs.status(path)
    if job["status"] in {"complete", "partial"}:
        job["photo_pages"] = jobs.photo_pages(path, len(job["files"]))
    return job


@app.get("/api/notes/{job_id}/photos/{index}")
def photo(job_id: str, index: int):
    path, old = locate(job_id)
    if index < 0:
        raise HTTPException(404, "Photo not found.")
    if old:
        pages = jobs.read_json(path / "note.json")["pages"]
        if index >= len(pages):
            raise HTTPException(404, "Photo not found.")
        name = Path(pages[index]["file"]).name
        target = path / name
    else:
        target = path / "input" / f"{index + 1:03d}.png"
    if not target.is_file():
        raise HTTPException(404, "Photo not found.")
    return FileResponse(target)


@app.post("/api/notes/{job_id}/retry", status_code=202)
def retry(job_id: str):
    path, old = locate(job_id)
    if old or jobs.status(path)["status"] not in {"error", "partial", "interrupted"}:
        raise HTTPException(409, "This job cannot be retried right now.")
    if not jobs.readiness()["ready"]:
        raise HTTPException(503, "The recognition environment is not ready.")
    if not jobs.enqueue(path):
        raise HTTPException(409, "The job is already running.")
    return jobs.status(path)


@app.get("/api/notes/{job_id}/export/{kind}")
def export(job_id: str, kind: str):
    path, old = locate(job_id)
    output = path / "result"
    if old and kind == "md":
        return Response(legacy(path)["markdown"], media_type="text/markdown",
                        headers={"Content-Disposition": 'attachment; filename="notes.md"'})
    if old or jobs.status(path)["status"] not in {"complete", "partial"}:
        raise HTTPException(409, "Results are not available yet.")
    if kind == "md":
        try:
            filename, media_type, data = jobs.markdown_download(output)
        except FileNotFoundError as error:
            raise HTTPException(404, "Saved note content or figure is missing.") from error
        return Response(data, media_type=media_type,
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})
    if kind in {"pdf", "preview"}:
        return FileResponse(output / "notes.pdf", media_type="application/pdf",
                            filename="notes.pdf", content_disposition_type="inline" if kind == "preview" else "attachment",
                            headers={"Cache-Control": "no-store"})
    if kind == "docx":
        try:
            data = jobs.docx_download(output)
        except (FileNotFoundError, RuntimeError, subprocess.SubprocessError) as error:
            raise HTTPException(404, "The Word export could not be created.") from error
        return Response(data, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        headers={"Content-Disposition": 'attachment; filename="notes.docx"'})
    if kind == "tex":
        return Response(jobs.latex_archive(output), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="notes-latex.zip"'})
    raise HTTPException(404, "Unknown export format.")
