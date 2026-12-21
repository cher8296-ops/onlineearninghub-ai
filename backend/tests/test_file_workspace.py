import asyncio
import io
import unittest
import zipfile

from fastapi import HTTPException, UploadFile

from backend.app.file_workspace import extract_document


def upload(name, data, content_type="application/octet-stream"):
    return UploadFile(
        filename=name,
        file=io.BytesIO(data),
        headers={"content-type": content_type},
    )


class TemporaryDocumentWorkspaceTests(unittest.TestCase):
    def test_extracts_utf8_text_without_persisting(self):
        result = asyncio.run(extract_document(upload("notes.txt", "A useful note. Afaan Oromoo.".encode(), "text/plain")))
        self.assertEqual(result.body is not None, True)
        import json
        payload = json.loads(result.body)
        self.assertEqual(payload["text"], "A useful note. Afaan Oromoo.")
        self.assertEqual(payload["retention"], "not_stored")
        self.assertEqual(payload["processing"], "local_extraction_only")
        self.assertEqual(result.headers["cache-control"], "no-store, private")

    def test_rejects_unsupported_extension(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(extract_document(upload("program.exe", b"MZ...")))
        self.assertEqual(raised.exception.status_code, 415)

    def test_rejects_extension_signature_mismatch(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(extract_document(upload("report.pdf", b"not a PDF", "application/pdf")))
        self.assertEqual(raised.exception.status_code, 415)

    def test_rejects_empty_upload(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(extract_document(upload("empty.txt", b"", "text/plain")))
        self.assertEqual(raised.exception.status_code, 422)

    def test_rejects_invalid_utf8(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(extract_document(upload("bad.txt", b"\xff\xfe", "text/plain")))
        self.assertEqual(raised.exception.status_code, 415)

    def test_extracts_docx_text(self):
        data = io.BytesIO()
        document_xml = b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body><w:p><w:r><w:t>International quality document.</w:t></w:r></w:p></w:body>
        </w:document>"""
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", b"<Types/>")
            archive.writestr("word/document.xml", document_xml)
        result = asyncio.run(extract_document(upload(
            "report.docx", data.getvalue(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )))
        import json
        payload = json.loads(result.body)
        self.assertEqual(payload["text"], "International quality document.")
        self.assertEqual(payload["format"], "docx")

    def test_rejects_non_docx_zip(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("unexpected.txt", "not a word file")
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(extract_document(upload(
                "fake.docx", data.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )))
        self.assertEqual(raised.exception.status_code, 415)


if __name__ == "__main__":
    unittest.main()
