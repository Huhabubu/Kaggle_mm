#!/usr/bin/env python3
"""Generic private Kaggle Notebook builder for any single strategy folder in `clean/strategies`.

Zero secrets are embedded in the notebook:
- Raw data is pre-converted into a Private Kaggle Dataset (`--dataset-id owner/slug`)
  and mounted natively at `/kaggle/input/<slug>/`.
- Bundles ONLY `tools/` + the requested `<strategy_dir>/`, keeping each strategy folder
  100% pure strategy code.
"""
import argparse
import base64
import hashlib
import io
import json
import shlex
import tarfile
from pathlib import Path

HBT_VERSION = "2.4.4"

CELL = r"""
import base64, io, json, os, pathlib, subprocess, sys, tarfile, time, zipfile

JOB = json.loads(__JOB__)

def _resolve_dataset_dir(dataset_id):
    if not dataset_id:
        return ""
    slug = dataset_id.split("/")[-1]
    candidates = [
        pathlib.Path("/kaggle/input") / slug,
        pathlib.Path("/kaggle/input/datasets") / dataset_id,
        pathlib.Path("/kaggle/input"),
    ]
    mount = None
    for c in candidates:
        if c.is_dir():
            if any(c.rglob("*.npz")) or any(c.rglob("*.zip")):
                mount = c
                break
    if mount is None:
        print("KAGGLE_INPUT_TREE:", [str(p) for p in pathlib.Path("/kaggle/input").rglob("*")][:40], flush=True)
        return str(candidates[0])
    if any(mount.rglob("*.npz")):
        return str(mount)
    # Handle --dir-mode zip archives if Kaggle kept them zipped
    unpack = pathlib.Path("/tmp/kaggle_npz_unpacked")
    unpack.mkdir(parents=True, exist_ok=True)
    for zf in sorted(mount.rglob("*.zip")):
        with zipfile.ZipFile(zf) as z:
            z.extractall(unpack / zf.stem)
    return str(unpack)
root = "/tmp/kaggle_mm_strategy"
os.makedirs(root, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("__BUNDLE__")), mode="r:gz") as tf:
    try:
        tf.extractall(root, filter="data")
    except TypeError:
        tf.extractall(root)

work = "/kaggle/working"
os.makedirs(work, exist_ok=True)
with open(os.path.join(work, "job_manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(JOB, fh, indent=2)

t0 = time.time()
pip = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q",
     "hftbacktest==" + JOB["hbt_version"], "polars"],
    capture_output=True, text=True,
)
ver = subprocess.run(
    [sys.executable, "-c",
     "import importlib.metadata as m, numba, numpy, polars; "
     "print(m.version('hftbacktest'), numba.__version__, numpy.__version__, polars.__version__)"],
    capture_output=True, text=True,
)
env = dict(
    os.environ,
    PYTHONUNBUFFERED="1",
    PYTHONPATH=os.pathsep.join(os.path.join(root, p) for p in JOB["pythonpath"]),
)
rc = 90
with open(os.path.join(work, "run.log"), "w", encoding="utf-8") as log:
    log.write("PIP rc=%d\n%s\n%s\n" % (pip.returncode, pip.stdout[-3000:], pip.stderr[-3000:]))
    log.write("VERSIONS hftbacktest numba numpy polars: " + ver.stdout + ver.stderr + "\n")
    log.flush()
    if pip.returncode == 0:
        ds_dir = _resolve_dataset_dir(JOB.get("dataset_id", ""))
        resolved_args = [ds_dir if a == "__DATASET_DIR__" else a for a in JOB["args"]]
        print("RESOLVED_DATASET_DIR:", ds_dir, flush=True)
        cmd = [sys.executable, "-u", os.path.join(root, JOB["entry"]), *resolved_args]
        proc = subprocess.Popen(
            cmd, cwd=work, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        rc = proc.wait()

status = {
    "returncode": rc,
    "pip_returncode": pip.returncode,
    "versions": ver.stdout.strip(),
    "elapsed_s": round(time.time() - t0, 1),
    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "git_sha": JOB["git_sha"],
    "bundle_sha256": JOB["bundle_sha256"],
    "strategy_dir": JOB["strategy_dir"],
    "entry": JOB["entry"],
    "args": JOB["args"],
}
with open(os.path.join(work, "job_status.json"), "w", encoding="utf-8") as fh:
    json.dump(status, fh, indent=2)
print("JOB_STATUS", json.dumps(status))
if rc != 0:
    raise RuntimeError("strategy task failed with return code %d; logs preserved" % rc)
"""


def build_bundle(repo: Path, strategy_dir: str) -> bytes:
    """Tar+gzip ONLY `tools/*.py` and `<strategy_dir>/*.py`."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_dir in ("tools", strategy_dir):
            d = repo / rel_dir
            if not d.is_dir():
                raise FileNotFoundError(f"Missing directory: {d}")
            for p in sorted(d.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                tf.add(p, arcname=p.relative_to(repo).as_posix())
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description="Build private Kaggle notebook for a single strategy folder")
    ap.add_argument("--nb-dir", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--strategy-dir", required=True, help="e.g. 09_asymmetric_glft_base")
    ap.add_argument("--entry", required=True, help="Entry script inside strategy-dir, e.g. asymmetric_glft.py")
    ap.add_argument("--kernel-id", required=True, help="owner/slug")
    ap.add_argument("--dataset-id", default="", help="Optional private dataset owner/slug mounted at /kaggle/input/<slug>")
    ap.add_argument("--git-sha", required=True)
    ap.add_argument("--strategy-args", default="", help="Shell-quoted args passed to the strategy entrypoint")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    entry_rel = f"{args.strategy_dir.strip('/')}/{args.entry.lstrip('/')}"
    if not (args.repo / entry_rel).is_file():
        raise FileNotFoundError(f"Strategy entrypoint not found: {args.repo / entry_rel}")

    bundle = build_bundle(args.repo, args.strategy_dir)
    job = {
        "strategy_dir": args.strategy_dir,
        "entry": entry_rel,
        "args": shlex.split(args.strategy_args),
        "pythonpath": [".", "tools", args.strategy_dir],
        "hbt_version": HBT_VERSION,
        "dataset_id": args.dataset_id,
        "git_sha": args.git_sha,
        "bundle_sha256": hashlib.sha256(bundle).hexdigest(),
    }

    src = CELL.replace("__JOB__", json.dumps(json.dumps(job))).replace(
        "__BUNDLE__", base64.b64encode(bundle).decode("ascii")
    )
    nb = {
        "cells": [{
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": src.splitlines(keepends=True),
        }],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    owner, slug = args.kernel_id.split("/", 1)
    meta = {
        "id": args.kernel_id,
        "title": args.title or slug,
        "code_file": "runner.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [args.dataset_id] if args.dataset_id else [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }

    args.nb_dir.mkdir(parents=True, exist_ok=True)
    (args.nb_dir / "runner.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")
    (args.nb_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built private Kaggle notebook at {args.nb_dir} | entry={entry_rel} | bundle={len(bundle)}B | dataset={args.dataset_id or 'none'}")


if __name__ == "__main__":
    main()
