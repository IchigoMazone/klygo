"""Real-environment Colab acceptance runner for Klygo Models + Environments + Files refactor."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from klygo import environments, files


ALL_PROFILES = [
    "ultralytics",
    "torch",
    "torchvision",
    "transformers",
    "florence2",
    "locate-anything",
    "keras",
    "keras-hub",
    "keras-cv",
    "rfdetr",
    "tensorflow",
    "paddle",
    "detectron2",
    "mmdet",
    "super-gradients",
]

PROFILE_SMOKE_MODELS = {
    "ultralytics": "ultralytics/yolov8n",
    "torch": "torch/tiny-yolov2-voc",
    "torchvision": "torchvision/faster-rcnn-mobilenet-v3-large-fpn",
    "transformers": "huggingface/detr-resnet-50",
    "florence2": "huggingface/florence-2-base",
    "locate-anything": "huggingface/locate-anything-3b",
    "keras": "keras/tiny-yolov2-voc",
    "keras-hub": "keras-hub/dfine-nano-coco",
    "keras-cv": "keras-cv/yolo-v8-m-pascalvoc",
    "rfdetr": "rfdetr/nano",
    "tensorflow": "tensorflow/ssd-mobilenet-v2-320-coco",
    "paddle": "paddledetection/ppyoloe-plus-s-coco",
    "detectron2": "detectron2/faster-rcnn-r50-fpn",
    "mmdet": "mmdet/rtmdet-tiny",
    "super-gradients": "super-gradients/yolo-nas-s",
}

PROFILE_IMPORT_CHECKS = {
    "detectron2": "import torch, detectron2; print('detectron2:', detectron2.__file__)",
    "mmdet": "import torch, mmengine, mmcv, mmdet; print('mmdet:', mmdet.__version__, 'mmcv:', mmcv.__version__)",
    "super-gradients": "import torch, super_gradients; print('super_gradients:', super_gradients.__version__)",
}


def run_files_unittest() -> dict:
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir="test/files", pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=1)
    res = runner.run(suite)
    return {
        "ran": res.testsRun,
        "failures": len(res.failures),
        "errors": len(res.errors),
        "skipped": len(res.skipped),
        "ok": res.wasSuccessful(),
    }


def run_real_downloads(tmp_root: Path) -> dict:
    results = {}

    # 1. GitHub direct subdirectory + archive
    try:
        gh_dir = tmp_root / "gh_direct"
        files.download(
            "https://github.com/klygo-dev/klygo/tree/improvements_and_optimization/klygo/validators",
            destination=gh_dir,
            mode="direct",
            revision="improvements_and_optimization",
            verbose=False,
        )
        ok_direct = (gh_dir / "__init__.py").is_file()
        results["github_direct"] = {"status": "PASS" if ok_direct else "FAIL"}
    except Exception as exc:
        results["github_direct"] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}

    try:
        gh_arch = tmp_root / "gh_archive"
        files.download(
            "https://github.com/klygo-dev/klygo",
            destination=gh_arch,
            mode="archive",
            revision="improvements_and_optimization",
            extract=True,
            keep_archive=False,
            verbose=False,
        )
        results["github_archive"] = {"status": "PASS" if any(gh_arch.iterdir()) else "FAIL"}
    except Exception as exc:
        results["github_archive"] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}

    # 2. Hugging Face Hub (if huggingface_hub available)
    try:
        hf_out = tmp_root / "hf_model"
        files.download(
            "https://huggingface.co/facebook/detr-resnet-50",
            destination=hf_out,
            allow_patterns=["config.json"],
            verbose=False,
        )
        results["huggingface_selective"] = {
            "status": "PASS" if (hf_out / "config.json").is_file() else "FAIL"
        }
    except ImportError as exc:
        results["huggingface_selective"] = {"status": "SKIP", "reason": str(exc)}
    except Exception as exc:
        results["huggingface_selective"] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}

    # 3. Google Drive public link (best effort)
    try:
        gd_out = tmp_root / "gdrive_pub"
        files.download(
            "https://drive.google.com/file/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs/view",
            destination=gd_out,
            verbose=False,
        )
        results["gdrive_public"] = {"status": "PASS" if any(gd_out.iterdir()) else "FAIL"}
    except Exception as exc:
        results["gdrive_public"] = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}

    return results


def provision_and_test_profiles(env_root: Path, profiles_to_test: list[str]) -> dict:
    report = {}
    repo_root = str(Path.cwd().resolve())

    for profile_name in profiles_to_test:
        env_name = f"acc-{profile_name}"
        t0 = time.monotonic()
        entry: dict = {"profile": profile_name}
        try:
            policy = "recreate" if os.environ.get("KLYGO_RECREATE_ENVS") == "1" else "reuse"
            env = environments.install(
                profile_name,
                mode="venv",
                backend="uv",
                policy=policy,
                root=env_root,
            )
            env.install([repo_root])

            chk = env.check()
            entry["provision_s"] = round(time.monotonic() - t0, 2)
            entry["python"] = str(env.python)
            entry["check_ok"] = bool(chk.get("ok"))

            import_code = PROFILE_IMPORT_CHECKS.get(profile_name)
            if import_code:
                imp_proc = subprocess.run(
                    [str(env.python), "-c", import_code],
                    env=env.environ,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                entry["import_rc"] = imp_proc.returncode
                entry["import_out"] = (imp_proc.stdout or "").strip().splitlines()[-1:] or []
                if imp_proc.returncode != 0:
                    entry["import_err"] = (imp_proc.stderr or "").strip()[-500:]
                    entry["status"] = "FAIL"
                    report[profile_name] = entry
                    print(f"[{entry['status']}] {profile_name} ({entry.get('provision_s')}s)", flush=True)
                    continue

            # Test model loading + env metadata + RNM inside this venv if a smoke model is mapped
            model_id = PROFILE_SMOKE_MODELS.get(profile_name)
            if model_id:
                extra_load = ""
                dev_expr = "dev"
                pre_code = ""
                pred_args = ""
                if profile_name == "locate-anything":
                    dev_expr = "None"
                    extra_load = ", model_trust_remote_code=True, dtype='float16', device_map='auto'"
                    pred_args = ", prompt='person'"
                elif profile_name == "super-gradients":
                    pre_code = "from super_gradients.training.processing.processing import default_yolo_nas_coco_processing_params\n_sg_proc = default_yolo_nas_coco_processing_params()\n"
                    extra_load = ", model_pretrained_weights=None, model_num_classes=80, model_class_names=[f'cls_{i}' for i in range(80)], model_processing=_sg_proc"
                smoke_code = (
                    "from PIL import Image; from klygo import models\n"
                    + pre_code
                    + "try:\n"
                    "    import torch\n"
                    "    dev = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
                    "except ImportError:\n"
                    "    dev = 'cpu'\n"
                    f"m = models.load({model_id!r}, device={dev_expr}{extra_load})\n"
                    "img = Image.new('RGB', (128, 128))\n"
                    f"out_m = m.predict(img{pred_args})\n"
                    f"out_n = m.predict(img{pred_args}, native=True)\n"
                    "print({'env': m.env, 'managed_n': len(out_m), 'native_ok': out_n is not None})\n"
                )
                proc = subprocess.run(
                    [str(env.python), "-c", smoke_code],
                    env=env.environ,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=False,
                )
                entry["model_id"] = model_id
                entry["model_rc"] = proc.returncode
                entry["model_out"] = (proc.stdout or "").strip().splitlines()[-1:] or []
                if proc.returncode != 0:
                    entry["model_err"] = (proc.stderr or "").strip()[-500:]
                entry["status"] = "PASS" if (entry["check_ok"] and proc.returncode == 0) else "FAIL"
            else:
                entry["status"] = "PASS" if entry["check_ok"] else "FAIL"
        except Exception as exc:
            entry["provision_s"] = round(time.monotonic() - t0, 2)
            entry["status"] = "FAIL"
            entry["error"] = f"{type(exc).__name__}: {exc}"

        report[profile_name] = entry
        print(f"[{entry['status']}] {profile_name} ({entry.get('provision_s')}s)", flush=True)
    return report


def run_multi_env_integration(env_root: Path, tmp_root: Path) -> dict:
    """Verify offline JSONL + realtime socket JSON serialization across two env subprocesses."""
    env = environments.current()
    shared_jsonl = tmp_root / "multi_env.jsonl"

    # Offline exchange
    for idx in range(2):
        code = (
            "from klygo import files; "
            f"files.append({str(shared_jsonl)!r}, {{'worker': {idx}, 'ok': True}})"
        )
        p = subprocess.run([str(env.python), "-c", code], env=env.environ, capture_output=True, text=True)
        if p.returncode != 0:
            return {"status": "FAIL", "error": p.stderr}
    offline_rows = list(files.iter_load(shared_jsonl))

    # Realtime socket exchange
    received = []
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _server():
        conn, _ = srv.accept()
        with conn, conn.makefile("rb") as stream:
            for line in stream:
                received.append(files.loads(line, format="json"))

    t = threading.Thread(target=_server, daemon=True)
    t.start()

    client_code = (
        "import socket; from klygo import files; "
        f"s = socket.create_connection(('127.0.0.1', {port})); "
        "payload = files.dumps({'model_id': 'yolov8n', 'frame_id': 0}, format='json', indent=None); "
        "s.sendall(payload.encode('utf-8') + b'\\n'); s.close()"
    )
    p2 = subprocess.run([str(env.python), "-c", client_code], env=env.environ, capture_output=True, text=True)
    t.join(timeout=5)
    srv.close()

    ok = len(offline_rows) == 2 and received == [{"model_id": "yolov8n", "frame_id": 0}] and p2.returncode == 0
    return {"status": "PASS" if ok else "FAIL", "offline": offline_rows, "realtime": received}


def main() -> None:
    profiles_arg = os.environ.get("KLYGO_ACCEPTANCE_PROFILES", "").strip()
    target_profiles = [p.strip() for p in profiles_arg.split(",") if p.strip()] if profiles_arg else ALL_PROFILES

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        env_root = Path(os.environ.get("KLYGO_ENV_ROOT", "/content/.klygo_envs"))
        env_root.mkdir(parents=True, exist_ok=True)

        summary = {
            "files_unittest": run_files_unittest(),
            "real_downloads": run_real_downloads(tmp_root),
            "multi_env_integration": run_multi_env_integration(env_root, tmp_root),
            "profiles": provision_and_test_profiles(env_root, target_profiles),
        }
        out_path = Path("artifacts/colab_refactor_acceptance.json")
        files.save(out_path, summary, overwrite=True, verbose=False)
        print("ACCEPTANCE_SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
