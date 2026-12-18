#!/usr/bin/env python3
"""Shared Google Drive -> hftbacktest `.npz` loader for `tokyo_l2_usdc_usdt/`.

Single shared copy in `tools/`; strategy folders stay pure strategy code.
Supports:
  1. Reading rclone config from env `RCLONE_CONF_B64` (GitHub Actions secret),
     `RCLONE_CONFIG` path, or Kaggle `UserSecretsClient` fallback (never hardcoded).
  2. Listing sealed hourly `.tsv.zst` files under `gdrive_main:tokyo_l2_usdc_usdt/raw/binance_futures/`.
  3. Streaming conversion of selected symbol(s) into validated per-hour `hftbacktest` `.npz`
     files (REST_SNAPSHOT_ANCHOR + depthUpdate + aggTrade, cross-hour exch_ts repair,
     `validate_event_order`), deleting each `.tsv.zst` immediately to keep disk usage small.
"""
import argparse
import base64
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    from hftbacktest.types import (
        event_dtype,
        EXCH_EVENT,
        DEPTH_EVENT,
        DEPTH_SNAPSHOT_EVENT,
        DEPTH_CLEAR_EVENT,
        TRADE_EVENT,
        BUY_EVENT,
        SELL_EVENT,
    )
    from hftbacktest.data import (
        correct_local_timestamp,
        correct_event_order,
        validate_event_order,
    )
    HAS_HBT = True
except ImportError:
    HAS_HBT = False

DEFAULT_REMOTE = "gdrive_main:tokyo_l2_usdc_usdt/raw/binance_futures"
HOUR_RE = re.compile(r"binance_futures_(\d{8}_\d{2})_.*\.tsv\.zst$")


def resolve_rclone_config(tmp_dir: Path) -> str:
    """Materialize an rclone.conf with 0600 permissions from env or Kaggle Secrets."""
    if os.environ.get("RCLONE_CONFIG") and Path(os.environ["RCLONE_CONFIG"]).is_file():
        return os.environ["RCLONE_CONFIG"]

    b64 = os.environ.get("RCLONE_CONF_B64", "").strip()
    if not b64:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore
            b64 = UserSecretsClient().get_secret("RCLONE_CONF_B64").strip()
        except Exception:
            b64 = ""

    if not b64:
        default_cfg = Path.home() / ".config" / "rclone" / "rclone.conf"
        if default_cfg.is_file():
            return str(default_cfg)
        raise RuntimeError(
            "Missing rclone config: set RCLONE_CONF_B64 (env/GitHub/Kaggle secret) or RCLONE_CONFIG"
        )

    cfg_path = tmp_dir / "rclone.conf"
    raw = base64.b64decode(b64)
    fd = os.open(str(cfg_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(raw)
    return str(cfg_path)


def list_remote_zst(remote: str, rclone_cfg: str) -> list[str]:
    """Return sorted relative paths (YYYY-MM-DD/binance_futures_YYYYMMDD_HH_....tsv.zst)."""
    out = subprocess.check_output(
        ["rclone", "--config", rclone_cfg, "lsf", "-R", "--files-only", "--include", "*.tsv.zst", remote],
        text=True,
    )
    rels = []
    for line in out.splitlines():
        rel = line.strip()
        if rel and HOUR_RE.search(os.path.basename(rel)):
            rels.append(rel)
    rels.sort(key=lambda r: HOUR_RE.search(os.path.basename(r)).group(1))
    return rels


def filter_remote_files(
    rels: list[str],
    start_hour: str = "",
    end_hour: str = "",
    last_hours: int = 0,
) -> list[str]:
    """Filter sorted remote `.tsv.zst` paths by YYYYMMDD_HH[:run_tag] bounds or trailing count."""
    name_sub = ""
    if ":" in start_hour:
        start_hour, name_sub = start_hour.split(":", 1)
    selected = []
    for r in rels:
        bn = os.path.basename(r)
        if name_sub and name_sub not in bn:
            continue
        tag = HOUR_RE.search(bn).group(1)
        if start_hour and tag < start_hour:
            continue
        if end_hour and tag > end_hour:
            continue
        selected.append(r)
    if last_hours > 0 and len(selected) > last_hours:
        selected = selected[-last_hours:]
    return selected


def convert_zst_stream(
    zst_files: list[Path],
    symbols: list[str],
    out_root: Path,
    delete_zst_after: bool = False,
    state: dict | None = None,
    start_idx: int = 0,
    write_manifest: bool = True,
) -> dict:
    """Stream-convert `.tsv.zst` files into validated per-symbol `hftbacktest` `.npz` chunks."""
    if not HAS_HBT:
        raise RuntimeError("hftbacktest==2.4.4 is required for .tsv.zst -> .npz conversion")

    syms = [s.upper() for s in symbols]
    sym_lowers = {s: s.lower() for s in syms}
    if state is None:
        state = {}
        for s in syms:
            d = out_root / s
            d.mkdir(parents=True, exist_ok=True)
            for old in d.glob("*.npz"):
                old.unlink()
            state[s] = {
                "dir": d,
                "snap_anchored": False,
                "last_u": 0,
                "prev_max_ex": -1,
                "files": [],
                "events": 0,
                "trades": 0,
                "depth_updates": 0,
                "first_ts_ns": None,
                "last_ts_ns": None,
                "boundary_fixes": 0,
            }

    t0 = time.time()
    for local_i, zst in enumerate(zst_files):
        f_idx = start_idx + local_i
        per_sym = {s: ([], [], [], [], []) for s in syms}
        proc = subprocess.Popen(
            ["zstdcat", str(zst)],
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1024 * 1024,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            matched_sym = None
            for s in syms:
                if sym_lowers[s] in line or s in line:
                    matched_sym = s
                    break
            if matched_sym is None:
                continue

            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            loc_ns = int(parts[0])
            rtype = parts[5]
            obj = json.loads(parts[6])

            st = state[matched_sym]
            evs, ex_tss, loc_tss, pxs, qtys = per_sym[matched_sym]

            if rtype == "META" and obj.get("event") == "REST_SNAPSHOT_ANCHOR":
                sym_tag = str(obj.get("symbol", "")).upper()
                if sym_tag not in (matched_sym, ""):
                    continue
                if not st["snap_anchored"]:
                    sdata = obj.get("snapshot", {})
                    if "bids" in sdata and "asks" in sdata:
                        ex_ns = int(sdata.get("E", loc_ns // 1_000_000)) * 1_000_000
                        evs.append(DEPTH_CLEAR_EVENT | BUY_EVENT); ex_tss.append(ex_ns); loc_tss.append(loc_ns); pxs.append(0.0); qtys.append(0.0)
                        evs.append(DEPTH_CLEAR_EVENT | SELL_EVENT); ex_tss.append(ex_ns); loc_tss.append(loc_ns); pxs.append(0.0); qtys.append(0.0)
                        for p_s, q_s in sdata["bids"]:
                            q = float(q_s)
                            if q > 0.0:
                                evs.append(DEPTH_SNAPSHOT_EVENT | BUY_EVENT); ex_tss.append(ex_ns); loc_tss.append(loc_ns); pxs.append(float(p_s)); qtys.append(q)
                        for p_s, q_s in sdata["asks"]:
                            q = float(q_s)
                            if q > 0.0:
                                evs.append(DEPTH_SNAPSHOT_EVENT | SELL_EVENT); ex_tss.append(ex_ns); loc_tss.append(loc_ns); pxs.append(float(p_s)); qtys.append(q)
                        st["last_u"] = int(obj["lastUpdateId"])
                        st["snap_anchored"] = True
                        if st["first_ts_ns"] is None:
                            st["first_ts_ns"] = loc_ns
                continue

            if rtype != "DATA" or not st["snap_anchored"]:
                continue

            data = obj.get("data", obj)
            if str(data.get("s", "")).upper() != matched_sym:
                continue
            ev_type = data.get("e", "")

            if ev_type == "depthUpdate":
                u_id = int(data["u"])
                if u_id <= st["last_u"]:
                    continue
                st["last_u"] = u_id
                ex_ns = int(data["E"]) * 1_000_000
                for p_s, q_s in data.get("b", []):
                    evs.append(DEPTH_EVENT | BUY_EVENT); ex_tss.append(ex_ns); loc_tss.append(loc_ns); pxs.append(float(p_s)); qtys.append(float(q_s))
                for p_s, q_s in data.get("a", []):
                    evs.append(DEPTH_EVENT | SELL_EVENT); ex_tss.append(ex_ns); loc_tss.append(loc_ns); pxs.append(float(p_s)); qtys.append(float(q_s))
                st["depth_updates"] += 1
                st["last_ts_ns"] = loc_ns
            elif ev_type == "aggTrade":
                ex_ns = int(data["T"]) * 1_000_000
                flag = TRADE_EVENT | (SELL_EVENT if bool(data["m"]) else BUY_EVENT)
                evs.append(flag); ex_tss.append(ex_ns); loc_tss.append(loc_ns); pxs.append(float(data["p"])); qtys.append(float(data["q"]))
                st["trades"] += 1
                st["last_ts_ns"] = loc_ns

        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstdcat failed (rc={rc}) on {zst}")

        for s in syms:
            evs, ex_tss, loc_tss, pxs, qtys = per_sym[s]
            n = len(evs)
            if n == 0:
                continue
            arr = np.zeros(n, dtype=event_dtype)
            arr["ev"] = np.array(evs, dtype=np.uint64)
            arr["exch_ts"] = np.array(ex_tss, dtype=np.int64)
            arr["local_ts"] = np.array(loc_tss, dtype=np.int64)
            arr["px"] = np.array(pxs, dtype=np.float64)
            arr["qty"] = np.array(qtys, dtype=np.float64)

            arr = correct_local_timestamp(arr, 0)
            arr = correct_event_order(
                arr,
                np.argsort(arr["exch_ts"], kind="mergesort"),
                np.argsort(arr["local_ts"], kind="mergesort"),
            )
            st = state[s]
            ex_mask = (arr["ev"] & EXCH_EVENT) == EXCH_EVENT
            if st["prev_max_ex"] >= 0 and np.any(ex_mask):
                bad = ex_mask & (arr["exch_ts"] < st["prev_max_ex"])
                n_bad = int(np.sum(bad))
                if n_bad > 0:
                    arr["exch_ts"][bad] = st["prev_max_ex"]
                    st["boundary_fixes"] += n_bad
            validate_event_order(arr)
            if np.any(ex_mask):
                st["prev_max_ex"] = max(st["prev_max_ex"], int(np.max(arr["exch_ts"][ex_mask])))

            out_p = st["dir"] / f"{s.lower()}_{f_idx:03d}.npz"
            np.savez_compressed(out_p, data=arr)
            st["files"].append(out_p.name)
            st["events"] += len(arr)

        if delete_zst_after:
            try:
                zst.unlink()
            except OSError:
                pass

    elapsed = round(time.time() - t0, 1)
    manifest = {"elapsed_s": elapsed, "source_files": len(zst_files), "symbols": {}}
    for s in syms:
        st = state[s]
        span_h = (
            (st["last_ts_ns"] - st["first_ts_ns"]) / 3.6e12
            if (st["first_ts_ns"] and st["last_ts_ns"])
            else 0.0
        )
        size_mb = sum((st["dir"] / f).stat().st_size for f in st["files"]) / 1e6
        sym_meta = {
            "symbol": s,
            "num_files": len(st["files"]),
            "files": st["files"],
            "events": st["events"],
            "trades": st["trades"],
            "depth_updates": st["depth_updates"],
            "span_hours": round(span_h, 3),
            "size_mb": round(size_mb, 2),
            "boundary_fixes": st["boundary_fixes"],
        }
        (st["dir"] / "manifest.json").write_text(json.dumps(sym_meta, indent=2), encoding="utf-8")
        manifest["symbols"][s] = sym_meta
    if write_manifest:
        (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def download_and_convert(
    symbols: list[str],
    out_dir: Path,
    remote: str = DEFAULT_REMOTE,
    start_hour: str = "",
    end_hour: str = "",
    last_hours: int = 0,
    keep_raw: bool = False,
) -> dict:
    """Pull hourly `.tsv.zst` files from Google Drive and convert sequentially to `.npz`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gdrive_l2_") as td:
        tmp = Path(td)
        cfg = resolve_rclone_config(tmp)
        all_rels = list_remote_zst(remote, cfg)
        rels = filter_remote_files(all_rels, start_hour=start_hour, end_hour=end_hour, last_hours=last_hours)
        if not rels:
            raise RuntimeError(f"No matching .tsv.zst files under {remote} (total={len(all_rels)})")
        print(f"Matched {len(rels)}/{len(all_rels)} remote hours: {os.path.basename(rels[0])} -> {os.path.basename(rels[-1])}", flush=True)

        raw_dir = out_dir / "_raw_zst" if keep_raw else tmp / "raw_zst"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # Batched parallel download (16h per batch, ~2.5 GB peak raw disk) + streaming .npz conversion
        syms_up = [s.upper() for s in symbols]
        shared_state = {}
        for s in syms_up:
            d = out_dir / s
            d.mkdir(parents=True, exist_ok=True)
            for old in d.glob("*.npz"):
                old.unlink()
            shared_state[s] = {
                "dir": d,
                "snap_anchored": False,
                "last_u": 0,
                "prev_max_ex": -1,
                "files": [],
                "events": 0,
                "trades": 0,
                "depth_updates": 0,
                "first_ts_ns": None,
                "last_ts_ns": None,
                "boundary_fixes": 0,
            }

        batch_size = 16
        t_all = time.time()
        manifest = {}
        for b_start in range(0, len(rels), batch_size):
            batch_rels = rels[b_start : b_start + batch_size]
            flist = tmp / f"files_from_{b_start}.txt"
            flist.write_text("\n".join(batch_rels) + "\n", encoding="utf-8")
            subprocess.run(
                [
                    "rclone", "--config", cfg, "copy", remote, str(raw_dir),
                    "--files-from", str(flist),
                    "--transfers", "8",
                    "--checkers", "8",
                ],
                check=True,
            )
            local_zsts = [raw_dir / rel for rel in batch_rels]
            missing = [p for p in local_zsts if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"Missing {len(missing)} downloaded files, e.g. {missing[0]}")

            is_last = (b_start + batch_size) >= len(rels)
            manifest = convert_zst_stream(
                local_zsts,
                symbols=symbols,
                out_root=out_dir,
                delete_zst_after=not keep_raw,
                state=shared_state,
                start_idx=b_start,
                write_manifest=is_last,
            )
            print(
                f"Batch {b_start // batch_size + 1}/{(len(rels) + batch_size - 1) // batch_size} "
                f"done ({min(b_start + batch_size, len(rels))}/{len(rels)} hours, {time.time() - t_all:.1f}s)",
                flush=True,
            )

        manifest["elapsed_s"] = round(time.time() - t_all, 1)
        manifest["source_files"] = len(rels)
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("CONVERTED MANIFEST:", json.dumps(manifest, indent=2), flush=True)
        return manifest


def main():
    ap = argparse.ArgumentParser(description="Pull Google Drive tokyo_l2_usdc_usdt and convert to hftbacktest .npz")
    ap.add_argument("--symbols", required=True, help="Comma-separated symbols, e.g. HYPEUSDC or HYPEUSDC,HYPEUSDT")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for <SYMBOL>/*.npz")
    ap.add_argument("--remote", default=DEFAULT_REMOTE)
    ap.add_argument("--start-hour", default="", help="Inclusive YYYYMMDD_HH, e.g. 20261203_14")
    ap.add_argument("--end-hour", default="", help="Inclusive YYYYMMDD_HH, e.g. 20261205_09")
    ap.add_argument("--last-hours", type=int, default=0, help="Take only trailing N sealed hours (0 = all)")
    ap.add_argument("--keep-raw", action="store_true", help="Keep downloaded .tsv.zst files")
    args = ap.parse_args()

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    download_and_convert(
        symbols=syms,
        out_dir=args.out_dir,
        remote=args.remote,
        start_hour=args.start_hour,
        end_hour=args.end_hour,
        last_hours=args.last_hours,
        keep_raw=args.keep_raw,
    )


if __name__ == "__main__":
    main()
