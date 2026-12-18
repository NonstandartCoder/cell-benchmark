import io
import threading
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from cellbench.data.download import download_archive


class _RangeHandler(BaseHTTPRequestHandler):
    payload = b""

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self):
        start_text, end_text = self.headers["Range"].removeprefix("bytes=").split("-")
        start, end = int(start_text), int(end_text)
        content = self.payload[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.payload)}")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format, *args):
        pass


class DownloadTest(unittest.TestCase):
    def setUp(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("toy/01/t000.tif", b"not-a-real-tiff-but-a-valid-zip-member")
        _RangeHandler.payload = buffer.getvalue()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/toy.zip"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_invalid_cached_archive_is_replaced(self):
        with TemporaryDirectory() as temporary:
            destination = Path(temporary) / "toy.zip"
            destination.write_bytes(b"truncated-not-a-zip")
            record = download_archive(self.url, destination, 2, 16)
            self.assertEqual(record["status"], "downloaded_verified")
            self.assertEqual(destination.read_bytes(), _RangeHandler.payload)

    def test_concurrent_downloads_share_one_verified_archive(self):
        with TemporaryDirectory() as temporary:
            destination = Path(temporary) / "toy.zip"
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(download_archive, self.url, destination, 2, 16)
                    for _ in range(2)
                ]
                records = [future.result(timeout=20) for future in futures]
            self.assertEqual(destination.read_bytes(), _RangeHandler.payload)
            self.assertEqual(records[0]["sha256"], records[1]["sha256"])
            self.assertEqual(
                {record["status"] for record in records},
                {"downloaded_verified", "cached_verified"},
            )
            with zipfile.ZipFile(destination) as archive:
                self.assertIsNone(archive.testzip())


if __name__ == "__main__":
    unittest.main()
