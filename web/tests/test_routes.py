"""Regression tests for the web adapter without local model weights."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image

from web import jobs
from web.app import app


def photo(color):
    buffer = BytesIO()
    Image.new("RGB", (20, 20), color=color).save(buffer, "PNG")
    return buffer.getvalue()


class WebRoutesTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.enterContext(patch.object(jobs, "DATA", root))
        self.enterContext(patch.object(jobs, "JOBS", root / "web_runs"))
        self.enterContext(patch.object(jobs, "readiness", return_value={"ready": True}))
        self.enterContext(patch.object(jobs, "enqueue", return_value=True))
        self.client = self.enterContext(TestClient(app))

    def submit(self, files):
        return self.client.post("/api/notes", files=[
            ("files", (name, content, "image/png")) for name, content in files
        ])

    def test_upload_order_is_the_pipeline_input_order(self):
        response = self.submit([("second.png", photo("red")), ("first.png", photo("blue"))])
        self.assertEqual(response.status_code, 202)
        note = response.json()
        self.assertEqual(note["files"], ["second.png", "first.png"])
        for index, rgb in enumerate(((255, 0, 0), (0, 0, 255))):
            result = self.client.get(f"/api/notes/{note['id']}/photos/{index}")
            with Image.open(BytesIO(result.content)) as image:
                self.assertEqual(image.getpixel((0, 0)), rgb)

    def test_bad_batch_leaves_no_saved_job(self):
        result = self.submit([("good.png", photo("red")), ("broken.png", b"invalid")])
        self.assertEqual(result.status_code, 422)
        self.assertEqual(list(jobs.JOBS.iterdir()), [])

    def test_partial_run_exposes_pdf_and_portable_tex(self):
        note = self.submit([("a.png", photo("white"))]).json()
        path = jobs.directory(note["id"])
        note["status"] = "partial"
        jobs.save(path / "job.json", note)
        output = path / "result"
        (output / "figures").mkdir(parents=True)
        (output / "notes.pdf").write_bytes(b"%PDF-test")
        (output / "content.tex").write_text("test", encoding="utf-8")
        (output / "figures" / "diagram.png").write_bytes(photo("white"))
        base = f"/api/notes/{note['id']}/export"
        preview = self.client.get(f"{base}/preview")
        self.assertTrue(preview.headers["content-disposition"].startswith("inline"))
        with ZipFile(BytesIO(self.client.get(f"{base}/tex").content)) as archive:
            self.assertEqual(set(archive.namelist()), {"content.tex", "figures/diagram.png"})
