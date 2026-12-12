#!/usr/bin/env python3
"""Verified hourly Google Drive archive sync + safe 48h local pruning for tokyo-l2-usdc-collector.

Safety invariants:
- Strictly targets isolated remote `gdrive_main:tokyo_l2_usdc_usdt/` (never touches `tokyo_l2_data/`).
- Only uploads sealed `.tsv.zst` files that have a companion `.manifest.json` (never touches `.partial`).
- Verifies local size + SHA-256 against `.manifest.json` before upload.
- Forbids overwriting a remote file whose size or MD5 disagrees (fail-closed conflict guard).
- Verifies remote size + MD5 via `rclone lsjson --hash` before appending to verified ledger.
- Only prunes local files strictly older than `--prune-hours` (default 48h) AND present in verified ledger.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DATA_ROOT = Path("/data/tokyo_l2_usdc_usdt")
RAW_BASE = DATA_ROOT / "raw" / "binance_futures"
GUARD_DIR = Path("/opt/tokyo_l2_usdc/guard")
LEDGER_PATH = GUARD_DIR / "gdrive_verified_ledger.jsonl"
LOG_PATH = GUARD_DIR / "gdrive_sync.log"
LOCK_PATH = Path("/tmp/tokyo_l2_usdc_gdrive_sync.lock")
REMOTE_ROOT = "gdrive_main:tokyo_l2_usdc_usdt"


def log(msg: str):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{ts} {msg}"
    print(line, flush=True)
    GUARD_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def file_hashes(path: Path):
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    sz = 0
    with path.open("rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            sz += len(buf)
            h_sha.update(buf)
            h_md5.update(buf)
    return sz, h_sha.hexdigest(), h_md5.hexdigest()


def load_ledger():
    verified = {}
    if not LEDGER_PATH.exists():
        return verified
    with LEDGER_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
                verified[rec["rel_path"]] = rec
            except Exception:
                pass
    return verified


def append_ledger(rec: dict):
    GUARD_DIR.mkdir(parents=True, exist_ok=True)
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def rclone_stat(remote_file: str):
    """Return (size, md5) of a remote file, or None if not found."""
    p = subprocess.run(
        ["rclone", "lsjson", "--hash", "--files-only", remote_file],
        capture_output=True, text=True, timeout=60,
    )
    if p.returncode != 0:
        return None
    try:
        arr = json.loads(p.stdout)
    except Exception:
        return None
    if not arr:
        return None
    item = arr[0]
    md5 = (item.get("Hashes") or {}).get("md5") or (item.get("Hashes") or {}).get("MD5") or ""
    return int(item.get("Size", -1)), md5.lower()


def upload_and_verify(local_path: Path, remote_path: str, bwlimit: str):
    sz, sha, md5 = file_hashes(local_path)
    cur = rclone_stat(remote_path)
    if cur is not None:
        r_sz, r_md5 = cur
        if r_sz == sz and r_md5 == md5:
            return sz, sha, md5, "already_verified"
        raise RuntimeError(
            f"REMOTE_CONFLICT {remote_path}: remote=({r_sz},{r_md5}) != local=({sz},{md5}); refusing overwrite!"
        )
    cp = subprocess.run(
        ["rclone", "copyto", "--retries", "3", "--low-level-retries", "5", "--bwlimit", bwlimit,
         str(local_path), remote_path],
        capture_output=True, text=True, timeout=900,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"rclone copyto failed ({cp.returncode}): {cp.stderr.strip()[:300]}")
    chk = rclone_stat(remote_path)
    if chk is None or chk[0] != sz or chk[1] != md5:
        raise RuntimeError(f"REMOTE_VERIFY_MISMATCH {remote_path}: got {chk}, expected ({sz},{md5})")
    return sz, sha, md5, "uploaded_verified"


def sync_meta(bwlimit: str):
    """Sync config, verified ledger, and daily exchangeInfo snapshots to Drive meta/."""
    meta_files = list(GUARD_DIR.glob("exchangeInfo_*.json"))
    cfg = Path("/etc/tokyo_l2_usdc/config.json")
    if cfg.exists():
        meta_files.append(cfg)
    if LEDGER_PATH.exists():
        meta_files.append(LEDGER_PATH)
    for mf in meta_files:
        rpath = f"{REMOTE_ROOT}/meta/{mf.name}"
        subprocess.run(
            ["rclone", "copyto", "--retries", "2", "--bwlimit", bwlimit, str(mf), rpath],
            capture_output=True, text=True, timeout=120,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune-hours", type=float, default=48.0)
    ap.add_argument("--bwlimit", default="20M")
    ap.add_argument("--max-files", type=int, default=0, help="0 = unlimited")
    args = ap.parse_args()

    lock_f = LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("SKIP another gdrive_sync instance is already running")
        return

    verified = load_ledger()
    zst_files = sorted(RAW_BASE.glob("*/*.tsv.zst"))
    uploaded = 0
    errors = 0

    for zst in zst_files:
        if args.max_files > 0 and uploaded >= args.max_files:
            break
        manifest = Path(str(zst)[:-len(".tsv.zst")] + ".manifest.json")
        if not manifest.exists():
            continue  # not sealed yet
        rel = str(zst.relative_to(DATA_ROOT))
        if rel in verified:
            continue

        try:
            mdata = json.loads(manifest.read_text(encoding="utf-8"))
            exp_sha = mdata.get("sha256")
            exp_bytes = mdata.get("bytes")
            sz, sha, md5 = file_hashes(zst)
            if exp_bytes is not None and sz != int(exp_bytes):
                raise RuntimeError(f"LOCAL_SIZE_MISMATCH {zst.name}: disk={sz} manifest={exp_bytes}")
            if exp_sha and sha != exp_sha:
                raise RuntimeError(f"LOCAL_SHA256_MISMATCH {zst.name}: disk={sha} manifest={exp_sha}")

            r_zst = f"{REMOTE_ROOT}/{rel}"
            r_man = f"{REMOTE_ROOT}/{str(manifest.relative_to(DATA_ROOT))}"

            _, _, _, st_z = upload_and_verify(zst, r_zst, args.bwlimit)
            m_sz, m_sha, m_md5, _ = upload_and_verify(manifest, r_man, args.bwlimit)

            rec = {
                "verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "rel_path": rel,
                "size": sz,
                "sha256": sha,
                "md5": md5,
                "manifest_size": m_sz,
                "manifest_md5": m_md5,
                "remote_path": r_zst,
                "status": st_z,
            }
            append_ledger(rec)
            verified[rel] = rec
            uploaded += 1
            log(f"VERIFIED {zst.name} ({sz/1e6:.1f} MB, md5={md5[:10]}, {st_z})")
        except Exception as e:
            errors += 1
            log(f"ERROR {zst.name}: {e}")

    # Safe local pruning: ONLY strictly older than prune_hours AND verified in ledger
    pruned = 0
    cutoff = time.time() - args.prune_hours * 3600.0
    for zst in sorted(RAW_BASE.glob("*/*.tsv.zst")):
        rel = str(zst.relative_to(DATA_ROOT))
        rec = verified.get(rel)
        if not rec:
            continue
        st = zst.stat()
        if st.st_mtime >= cutoff:
            continue
        if st.st_size != int(rec["size"]):
            log(f"SKIP_PRUNE_SIZE_CHANGED {zst.name}")
            continue
        manifest = Path(str(zst)[:-len(".tsv.zst")] + ".manifest.json")
        zst.unlink()
        if manifest.exists():
            manifest.unlink()
        pruned += 1
        log(f"PRUNED_LOCAL_GT_{int(args.prune_hours)}H {zst.name} ({st.st_size/1e6:.1f} MB freed)")

    sync_meta(args.bwlimit)
    log(f"SUMMARY uploaded_verified={uploaded} pruned={pruned} errors={errors} total_verified={len(verified)}")
    if errors > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

