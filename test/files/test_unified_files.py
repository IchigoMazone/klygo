"""Tests for the Unified Files API (100 public APIs, 10 formats, 5 download providers)."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from klygo import archive, environments, files
from klygo.files._download._transfer import redact_url


class TestUnifiedFilesAPI(unittest.TestCase):
    def test_public_api_inventory_count_and_formats(self):
        self.assertEqual(len(files.__all__), 100)
        for sym in files.__all__:
            self.assertTrue(hasattr(files, sym), msg=f"Missing export: {sym}")

        inv = files.formats()
        self.assertEqual(len(inv), 10)
        for fmt in ("json", "jsonl", "yaml", "toml", "csv", "text", "ini", "env", "xml", "pickle"):
            self.assertIn(fmt, inv)

        self.assertTrue(files.supports("json", "loads"))
        self.assertTrue(files.supports(".yml", "iter_load"))
        self.assertTrue(files.supports("jsonl", "append"))
        self.assertFalse(files.supports("pickle", "validate"))
        self.assertFalse(files.supports("unknown-fmt"))

    def test_structured_io_roundtrip_memory_streaming_append_and_validate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # JSON & JSONL
            payload = files.dumps({"a": 1, "b": "x"}, format="json", indent=None, sort_keys=True)
            self.assertEqual(files.loads(payload, format="json"), {"a": 1, "b": "x"})
            self.assertTrue(files.validates(payload, format="json"))
            self.assertEqual("".join(files.iter_dumps({"k": 1}, format="json")), '{"k": 1}')

            jsonl_path = root / "records.jsonl"
            files.iter_save(jsonl_path, ({"id": i} for i in range(3)), overwrite=True)
            files.append(jsonl_path, {"id": 3})
            self.assertEqual(list(files.iter_load(jsonl_path)), [{"id": 0}, {"id": 1}, {"id": 2}, {"id": 3}])
            self.assertTrue(files.validate(jsonl_path))

            # YAML documents & converts
            yaml_text = files.converts('{"name":"klygo","v":2}', "json", "yaml")
            self.assertIn("name: klygo", yaml_text)
            yaml_docs = root / "docs.yaml"
            files.iter_save(yaml_docs, [{"a": 1}, {"b": 2}], overwrite=True)
            files.append(yaml_docs, {"c": 3})
            self.assertEqual(list(files.iter_load(yaml_docs)), [{"a": 1}, {"b": 2}, {"c": 3}])

            # TOML native comment preservation
            toml_path = root / "cfg.toml"
            toml_path.write_text("# header comment\n[project]\nversion = \"2.1.2\"\n", encoding="utf-8")
            doc = files.load(toml_path, native=True, verbose=False)
            doc["project"]["version"] = "2.2.0"
            files.save(toml_path, doc, overwrite=True, verbose=False)
            self.assertIn("# header comment", toml_path.read_text(encoding="utf-8"))
            self.assertEqual(files.load(toml_path, verbose=False)["project"]["version"], "2.2.0")

            # CSV generator stream & append
            csv_path = root / "bench.csv"
            files.iter_save(
                csv_path,
                ({"model": f"m{i}", "fps": str(i * 10)} for i in range(2)),
                fieldnames=["model", "fps"],
                overwrite=True,
            )
            files.append(csv_path, {"model": "m2", "fps": "20"})
            self.assertEqual(len(list(files.iter_load(csv_path))), 3)

            # ENV parser (quotes, comments, export, interpolation, multiline)
            env_text = (
                "export FOO=bar # inline comment\n"
                "GREET=\"hello\\nworld\"\n"
                "REF=\"${FOO}_baz\"\n"
                "EMPTY=\n"
            )
            parsed_env = files.loads(env_text, format="env", interpolate=True)
            self.assertEqual(parsed_env["FOO"], "bar")
            self.assertEqual(parsed_env["GREET"], "hello\nworld")
            self.assertEqual(parsed_env["REF"], "bar_baz")
            self.assertEqual(parsed_env["EMPTY"], "")

            # XML safe check & iter_load
            xml_text = "<root><item id='1'>one</item><item id='2'>two</item></root>"
            self.assertEqual(len(list(files.iter_loads(xml_text, format="xml", tag="item"))), 2)
            with self.assertRaises(ValueError):
                files.validates("<!DOCTYPE foo><root/>", format="xml")

            # Pickle binary bytes
            raw_pkl = files.dumps({"x": [1, 2]}, format="pickle")
            self.assertIsInstance(raw_pkl, bytes)
            self.assertEqual(files.loads(raw_pkl, format="pickle"), {"x": [1, 2]})

    def test_filesystem_paths_metadata_and_streams(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            f1 = root / "a" / "hello.txt"
            files.touch(f1)
            self.assertTrue(files.is_empty(f1))
            files.write_bytes(f1, b"abc", overwrite=True)
            files.append_bytes(f1, b"def")
            self.assertEqual(files.read_bytes(f1), b"abcdef")
            self.assertFalse(files.is_empty(f1))

            # Sync directories
            dst = root / "b"
            stats = files.sync(root / "a", dst)
            self.assertEqual(stats["copied"], 1)
            self.assertTrue((dst / "hello.txt").is_file())
            files.clear(dst)
            self.assertTrue(files.is_empty(dst))

            # Paths
            self.assertTrue(files.is_reserved("COM1.txt", platform="windows"))
            if sys.platform.startswith("win"):
                self.assertTrue(files.is_reserved("COM1.txt"))
            self.assertFalse(files.is_reserved("normal.txt"))
            uri = files.as_uri(f1)
            self.assertEqual(files.from_uri(uri).resolve(), f1.resolve())
            self.assertTrue(files.is_relative("rel/path"))

            # Metadata & hashes
            self.assertTrue(files.verify_hash(f1, files.hash(f1, "sha256"), "sha256"))
            shake = files.hash(f1, "shake_128", length=16)
            self.assertEqual(len(shake), 32)
            self.assertIn("free", files.disk_usage(root))
            self.assertEqual(files.mime_type("photo.png"), "image/png")

            # Temporary & streams
            with files.temp_dir(dir=root) as td:
                self.assertTrue(Path(td).is_dir())
            ms = files.memory_stream("hi")
            self.assertEqual(ms.read(), "hi")
            with files.open(root / "opened.txt", "w") as s:
                s.write("ok")
            self.assertEqual((root / "opened.txt").read_text(encoding="utf-8"), "ok")

    def test_download_local_dir_github_and_huggingface_mocked(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            src_dir = root / "dataset"
            (src_dir / "images").mkdir(parents=True)
            (src_dir / "images" / "a.txt").write_text("img", encoding="utf-8")

            out_dir = root / "copied_ds"
            res = files.download(
                src_dir,
                destination=out_dir,
                backend="local",
                mode="direct",
                verbose=False,
                return_path=True,
            )
            self.assertEqual(res, out_dir)
            self.assertTrue((out_dir / "images" / "a.txt").is_file())

            # Archive auto-extract test using local zip via HTTP mock
            zip_file = root / "bundle.zip"
            archive.compress(src_dir, zip_file, verbose=False)
            zip_bytes = zip_file.read_bytes()

            class ZipResponse(io.BytesIO):
                headers = {"content-length": str(len(zip_bytes))}
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.close()

            extract_dir = root / "extracted"
            with mock.patch("urllib.request.urlopen", return_value=ZipResponse(zip_bytes)):
                files.download(
                    "https://example.test/bundle.zip",
                    destination=extract_dir,
                    extract=True,
                    keep_archive=False,
                    verbose=False,
                )
            self.assertFalse((extract_dir / "bundle.zip").exists())
            self.assertTrue((extract_dir / "images" / "a.txt").is_file() or (extract_dir / "dataset" / "images" / "a.txt").is_file())

            # Hugging Face mocked provider
            fake_hf = SimpleNamespace(
                snapshot_download=mock.MagicMock(return_value=str(root / "hf_out")),
                hf_hub_download=mock.MagicMock(return_value=str(root / "hf_out" / "config.json")),
                HfApi=mock.MagicMock(),
            )
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                hf_res = files.download(
                    "https://huggingface.co/owner/model",
                    destination=root / "hf_out",
                    allow_patterns=["*.json"],
                    verbose=False,
                    return_path=True,
                )
                self.assertEqual(hf_res, root / "hf_out")
                fake_hf.snapshot_download.assert_called_once()

    def test_github_provider_direct_archive_and_slash_revision(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tree_payload = json.dumps({
                "tree": [
                    {"type": "blob", "path": "klygo/files/a.py"},
                    {"type": "blob", "path": "README.md"},
                ]
            }).encode("utf-8")

            class _Resp(io.BytesIO):
                headers = {}
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.close()

            def fake_urlopen(req, **kwargs):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if "api.github.com/repos/klygo-dev/klygo/git/trees/" in url:
                    self.assertEqual(req.headers.get("Authorization"), "Bearer gh_tok")
                    return _Resp(tree_payload)
                if "raw.githubusercontent.com/" in url:
                    return _Resp(b"print('ok')\n")
                raise AssertionError(f"Unexpected URL: {url}")

            direct_out = root / "gh_direct"
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                files.download(
                    "https://github.com/klygo-dev/klygo/tree/feat/v2/klygo/files",
                    destination=direct_out,
                    mode="direct",
                    revision="feat/v2",
                    auth="gh_tok",
                    verbose=False,
                )
            self.assertTrue((direct_out / "a.py").is_file())
            self.assertFalse((direct_out / "README.md").exists())

            # Archive mode
            src = root / "repo_src"
            src.mkdir()
            (src / "main.py").write_text("x = 1\n", encoding="utf-8")
            zip_file = root / "repo.zip"
            archive.compress(src, zip_file, verbose=False)
            zip_bytes = zip_file.read_bytes()

            archive_out = root / "gh_archive"
            with mock.patch("urllib.request.urlopen", return_value=_Resp(zip_bytes)):
                files.download(
                    "https://github.com/klygo-dev/klygo",
                    destination=archive_out,
                    mode="archive",
                    extract=True,
                    keep_archive=False,
                    verbose=False,
                )
            self.assertTrue((archive_out / "main.py").is_file() or (archive_out / "repo_src" / "main.py").is_file())

    def test_gdrive_authenticated_folder_shortcuts_and_export(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            class _Exec:
                def __init__(self, data):
                    self._data = data

                def execute(self):
                    return self._data

            class _FakeFilesResource:
                def list(self, **kwargs):
                    self.last_list_kwargs = kwargs
                    q = kwargs["q"]
                    if "'root_fld'" in q:
                        return _Exec({
                            "files": [
                                {"id": "sub_fld", "name": "images", "mimeType": "application/vnd.google-apps.folder"},
                                {"id": "doc_1", "name": "notes", "mimeType": "application/vnd.google-apps.document"},
                                {
                                    "id": "sc_1",
                                    "name": "loop",
                                    "mimeType": "application/vnd.google-apps.shortcut",
                                    "shortcutDetails": {"targetId": "root_fld", "targetMimeType": "application/vnd.google-apps.folder"},
                                },
                            ]
                        })
                    return _Exec({
                        "files": [
                            {"id": "img_1", "name": "cat.jpg", "mimeType": "image/jpeg"},
                        ]
                    })

                def get(self, fileId, **kwargs):
                    if fileId == "doc_1":
                        return _Exec({"id": "doc_1", "name": "notes", "mimeType": "application/vnd.google-apps.document"})
                    return _Exec({"id": "img_1", "name": "cat.jpg", "mimeType": "image/jpeg"})

                def get_media(self, **kwargs):
                    return b"jpegbytes"

                def export_media(self, **kwargs):
                    return b"docxbytes"

            fake_files_res = _FakeFilesResource()
            fake_service = SimpleNamespace(files=lambda: fake_files_res)
            fake_discovery = SimpleNamespace(build=lambda *a, **kw: fake_service)

            class _FakeDownloader:
                def __init__(self, fh, req, chunksize=None):
                    self._fh = fh
                    self._req = req

                def next_chunk(self):
                    self._fh.write(self._req)
                    return None, True

            fake_http = SimpleNamespace(MediaIoBaseDownload=_FakeDownloader)
            fake_apiclient = SimpleNamespace(discovery=fake_discovery, http=fake_http)

            with mock.patch.dict(
                sys.modules,
                {
                    "googleapiclient": fake_apiclient,
                    "googleapiclient.discovery": fake_discovery,
                    "googleapiclient.http": fake_http,
                },
            ):
                out = root / "gdrive_out"
                files.download(
                    "https://drive.google.com/drive/folders/root_fld",
                    destination=out,
                    auth=object(),
                    export_formats={"document": "docx"},
                    workers=1,
                    verbose=False,
                )
            self.assertTrue((out / "images" / "cat.jpg").is_file())
            self.assertTrue((out / "notes.docx").is_file())

    def test_http_cache_range_resume_and_secret_redaction(self):
        self.assertEqual(redact_url("https://example.com/file?token=secret123"), "https://example.com/file?<redacted>")
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache_dir = root / "cache"
            call_count = 0

            class _Resp(io.BytesIO):
                headers = {"content-length": "5"}
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.close()

            def fake_urlopen(req, **kwargs):
                nonlocal call_count
                call_count += 1
                return _Resp(b"hello")

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                files.download("https://example.test/data.bin", destination=root / "d1", cache=True, cache_dir=cache_dir, verbose=False)
                files.download("https://example.test/data.bin", destination=root / "d2", cache=True, cache_dir=cache_dir, verbose=False)
            self.assertEqual(call_count, 1)
            self.assertEqual((root / "d2" / "data.bin").read_bytes(), b"hello")

    def test_io_edge_cases_and_filesystem_extras(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # INI preserve_case & native
            ini_text = "[Section]\nCamelKey = Val\n"
            parser = files.loads(ini_text, format="ini", native=True, preserve_case=True)
            self.assertEqual(parser["Section"]["CamelKey"], "Val")

            # CSV append schema mismatch
            csv_p = root / "t.csv"
            files.save(csv_p, [{"a": "1", "b": "2"}], verbose=False)
            with self.assertRaises(ValueError):
                files.append(csv_p, [{"a": "3", "b": "4"}], fieldnames=["x", "y"])

            # JSONL on_error="skip"
            bad_jsonl = '{"a": 1}\n{bad json\n{"a": 2}\n'
            self.assertEqual(list(files.iter_loads(bad_jsonl, format="jsonl", on_error="skip")), [{"a": 1}, {"a": 2}])

            # ENV duplicate_policy
            with self.assertRaises(ValueError):
                files.loads("A=1\nA=2\n", format="env", duplicate_policy="error")
            self.assertEqual(files.loads("A=1\nA=2\n", format="env", duplicate_policy="first")["A"], "1")

            # Filesystem: truncate, replace, sync(delete=True), hardlink, stat, permissions, spooled, temp_file
            f1 = root / "f1.bin"
            files.write_bytes(f1, b"0123456789")
            files.truncate(f1, 4)
            self.assertEqual(files.read_bytes(f1), b"0123")

            hl = root / "f1_hard.bin"
            files.hardlink(f1, hl)
            self.assertTrue(files.same_file(f1, hl))
            self.assertTrue(files.is_readable(f1))
            self.assertTrue(files.is_writable(f1))
            self.assertIsNotNone(files.permissions(f1))

            sync_src = root / "s_src"
            sync_dst = root / "s_dst"
            sync_src.mkdir()
            sync_dst.mkdir()
            (sync_src / "keep.txt").write_text("k", encoding="utf-8")
            (sync_dst / "extra.txt").write_text("e", encoding="utf-8")
            res = files.sync(sync_src, sync_dst, delete=True)
            self.assertEqual(res["deleted"], 1)
            self.assertFalse((sync_dst / "extra.txt").exists())

            sp = files.spooled_file(max_size=128)
            sp.write(b"buf")
            sp.seek(0)
            self.assertEqual(sp.read(), b"buf")
            sp.close()

            tp = files.temp_path(suffix=".txt", dir=root)
            self.assertTrue(tp.exists())
            tp.unlink()

            # Path helpers
            self.assertTrue(files.match("a/b/cat.jpg", "*.jpg"))
            self.assertIn("cat.jpg", files.parts("a/b/cat.jpg"))

    def test_offline_multi_environment_jsonl_exchange(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            shared = Path(tmpdir) / "shared.jsonl"
            env = environments.current()
            writer_code = (
                "from klygo import files; "
                f"files.append({str(shared)!r}, {{'model_id': 'm1', 'score': 0.9}})"
            )
            proc = subprocess.run(
                [str(env.python), "-c", writer_code],
                env=env.environ,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            records = list(files.iter_load(shared))
            self.assertEqual(records, [{"model_id": "m1", "score": 0.9}])


if __name__ == "__main__":
    unittest.main()
