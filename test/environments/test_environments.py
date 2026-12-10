"""Unit and integration tests for klygo.environments."""

import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

try:
    from klygo import environments
except ModuleNotFoundError:
    # Allow running environments tests on a bare Python without full Klygo core deps (e.g. tqdm/cv2).
    repo_root = Path(__file__).resolve().parents[2]
    klygo_pkg = types.ModuleType("klygo")
    klygo_pkg.__path__ = [str(repo_root / "klygo")]
    sys.modules.setdefault("klygo", klygo_pkg)
    import klygo.environments as environments  # type: ignore[no-redef]
from klygo.environments._configuration import format_dotenv, parse_dotenv
from klygo.environments._display import run_logged_command
from klygo.environments._fingerprint import actual_fingerprint, config_fingerprint
from klygo.environments._profiles import get_profile, list_profiles
from klygo.environments._registry import EnvironmentRegistry
from klygo.environments._security import SecurityError, ToolNotFoundError, ValidationError, ensure_within_root, validate_env_name
from klygo.environments._cli import main as cli_main


class FakeNoFilenoStream:
    """Notebook-like stream without fileno() or isatty()."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.closed = False

    def write(self, text: str) -> int:
        self.lines.append(text)
        return len(text)

    def flush(self) -> None:
        pass


class TestProfilesAndSecurity(unittest.TestCase):
    def test_profiles_loaded_and_include_verified_backends(self):
        names = set(list_profiles())
        expected = {
            "ultralytics", "torch", "torchvision", "transformers", "florence2",
            "locate-anything", "keras", "keras-hub", "keras-cv", "rfdetr",
            "tensorflow", "paddle", "detectron2", "mmdet", "super-gradients",
        }
        self.assertTrue(expected.issubset(names))
        self.assertTrue(get_profile("locate-anything")["python_locked"])

    def test_security_name_and_path_escape(self):
        self.assertEqual(validate_env_name("my-env_1.0"), "my-env_1.0")
        for bad in ("", "../evil", "a/b", ".hidden"):
            with self.assertRaises(SecurityError):
                validate_env_name(bad)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "envs"
            root.mkdir()
            outside = Path(tmp) / "outside"
            outside.mkdir()
            with self.assertRaises(SecurityError):
                ensure_within_root(outside, root)

    def test_dotenv_roundtrip_and_secret_redaction(self):
        text = format_dotenv({"API_TOKEN": "secret-123", "FOO": 'bar "baz"'}, redact=True)
        parsed = parse_dotenv(text)
        self.assertEqual(parsed["API_TOKEN"], "***")
        self.assertEqual(parsed["FOO"], 'bar "baz"')

    def test_fingerprints_are_deterministic(self):
        fp1 = config_fingerprint(mode="venv", python="3.11", backend="uv", requirements=["b", "a"])
        fp2 = config_fingerprint(mode="venv", python="3.11", backend="uv", requirements=["a", "b"])
        self.assertEqual(fp1, fp2)
        afp = actual_fingerprint(python_executable="/usr/bin/python", python_version="3.11.0", packages={"numpy": "2.0"})
        self.assertEqual(len(afp), 64)


class TestDisplayAndCLI(unittest.TestCase):
    def test_run_logged_command_without_fileno_and_unicode(self):
        stream = FakeNoFilenoStream()
        rc, captured = run_logged_command(
            [sys.executable, "-c", "print('hello\\rprogress'); print('tieng viet: đã xong')"],
            env_name="testenv",
            job_name="unit",
            stream=stream,
        )
        self.assertEqual(rc, 0)
        joined = "\n".join(captured)
        self.assertIn("progress", joined)
        self.assertIn("tieng viet", joined)
        self.assertTrue(any("[testenv] [unit]" in ln for ln in stream.lines))

    def test_cli_help_current_and_destructive_guard(self):
        with self.assertRaises(SystemExit) as ctx:
            cli_main(["env", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertEqual(cli_main(["env", "current"]), 0)
        self.assertEqual(cli_main(["env", "cache", "info"]), 0)
        self.assertEqual(cli_main(["env", "remove", "nonexistent"]), 2)
        self.assertEqual(cli_main(["env", "clean"]), 2)


class TestEnvironmentsLifecycle(unittest.TestCase):
    def test_current_system_and_mutation_policies(self):
        sys_env = environments.current()
        self.assertEqual(sys_env.type, "system")
        self.assertTrue(sys_env.python.exists())
        with patch.dict("os.environ", {"MPLBACKEND": "module://matplotlib_inline.backend_inline"}):
            self.assertNotIn("MPLBACKEND", sys_env.environ)
        with self.assertRaises(SecurityError):
            sys_env.install(["numpy"])
        with self.assertRaises(ValueError):
            environments.install("ultralytics", mode="conda", inherit=True)

    def test_missing_tool_raises_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("klygo.environments._validation.find_tool", return_value=None):
                with self.assertRaises(ValidationError):
                    environments.venv("missing-uv", backend="uv", root=Path(tmp))

    def test_venv_create_lease_export_register_remove(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "klygo_home"

            def _fake_create_venv(prefix, **kwargs):
                prefix.mkdir(parents=True, exist_ok=True)
                (prefix / "pyvenv.cfg").write_text("home = mock\n", encoding="utf-8")
                scripts = prefix / ("Scripts" if sys.platform == "win32" else "bin")
                scripts.mkdir(parents=True, exist_ok=True)
                exe_name = "python.exe" if sys.platform == "win32" else "python"
                (scripts / exe_name).write_text("", encoding="utf-8")

            fake_info = {
                "executable": sys.executable,
                "version": "3.12.10",
                "prefix": str(root / "environments" / "real-venv"),
                "base_prefix": sys.base_prefix,
                "site_packages": "",
                "pep668": False,
                "packages": [{"name": "pip", "version": "25.0"}],
            }

            with (
                patch("klygo.environments._validation.find_tool", side_effect=lambda t: sys.executable if t in {"venv", "uv"} else None),
                patch("klygo.environments.create_venv_prefix", side_effect=_fake_create_venv),
                patch("klygo.environments._validation.is_executable_python", return_value=True),
                patch("klygo.environments._validation.query_interpreter", return_value=fake_info),
                patch("klygo.environments.query_interpreter", return_value=fake_info),
                patch("klygo.environments.base.query_interpreter", return_value=fake_info),
            ):
                env = environments.venv("real-venv", backend="venv", root=root)
                self.assertEqual(env.type, "venv")
                self.assertTrue((env.path / "pyvenv.cfg").is_file())
                self.assertTrue(env.python.is_file())
                self.assertTrue(environments.exists("real-venv", root=root))

                report = env.check()
                self.assertTrue(report["ok"], report)

                env.set("MY_VAR", "hello").set("MY_TOKEN", "topsecret")
                self.assertEqual(env.environ["MY_VAR"], "hello")
                env.unset("MY_VAR")
                self.assertNotIn("MY_VAR", env.variables)

                exp_dir = Path(tmp) / "exported"
                req_path = environments.export("real-venv", exp_dir, root=root)
                self.assertTrue(req_path.is_file())
                self.assertTrue((exp_dir / ".python-version").is_file())
                dotenv_text = (exp_dir / ".env").read_text(encoding="utf-8")
                self.assertIn('MY_TOKEN="***"', dotenv_text)

                with env.lease():
                    with self.assertRaises(SecurityError):
                        environments.remove("real-venv", root=root)

                dry = environments.remove("real-venv", dry_run=True, root=root)
                self.assertEqual(dry["results"][0]["action"], "would_remove")
                self.assertTrue(environments.exists("real-venv", root=root))

                # Register external prefix -> remove() must NOT delete it
                ext = environments.register("ext-venv", env.path, root=root)
                self.assertEqual(ext.type, "venv")
                skip = environments.remove("ext-venv", root=root)
                self.assertEqual(skip["results"][0]["action"], "skipped")
                self.assertTrue(env.path.exists())
                environments.unregister("ext-venv", root=root)

                removed = environments.remove("real-venv", root=root)
                self.assertEqual(removed["results"][0]["action"], "removed")
                self.assertFalse(environments.exists("real-venv", root=root))

    def test_clean_removes_only_broken_owned_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "klygo_home"
            reg = EnvironmentRegistry(root)
            paths = reg._paths()
            broken_dir = paths["environments"] / "broken-env"
            broken_dir.mkdir(parents=True)
            (broken_dir / "dummy.txt").write_text("x", encoding="utf-8")
            reg.upsert("broken-env", {
                "canonical_prefix": str(broken_dir),
                "ownership": True,
                "type": "venv",
                "state": "BROKEN",
            })
            res = environments.clean(root=root)
            self.assertEqual(len(res["environments"]), 1)
            self.assertFalse(broken_dir.exists())
            self.assertFalse(reg.exists("broken-env"))


if __name__ == "__main__":
    unittest.main()
