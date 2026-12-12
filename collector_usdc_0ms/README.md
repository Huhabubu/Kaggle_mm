# Tokyo L2 USDC+USDT `depth@0ms` Collector Backup (`tokyo-arb-az4`)

Complete backup of all local patches, 15-pair (30-symbol) `depth@0ms` configuration, 3h-retention Google Drive MD5-verified sync script, health guard, and `systemd` units exported from `tokyo-arb-az4` (`i-0ab843c5eb6652f27`) prior to pausing/terminating EC2 instances on `2026-12-12`.

## Upstream Base

- **Repository**: `Huhabubu/mm`
- **Branch**: `feat/tokyo-l2-reliability-fixes`
- **Base Commit**: `2e97490` (`docs: define four workstream boundaries and agent rules`)

## Included Files

- `depth0ms_rust.patch`: 5-file Rust patch enabling Binance Futures `depth@0ms` alongside `bookTicker` + `aggTrade` and raising internal buffer capacities (`bounded_queue_capacity` / `DEFAULT_MAX_DEPTH_BUFFER_LEN`).
- `config.json`: Production 15-pair (30-symbol) USDC+USDT `depth@0ms` collector config (previously at `/etc/tokyo_l2_usdc/config.json`).
- `config.json.bak_100ms`: Original `depth@100ms` config snapshot before the `2026-12-06 12:45 UTC` upgrade.
- `live.env`: Environment file for `/etc/tokyo_l2_usdc/live.env` (no secrets).
- `gdrive_sync.py`: Hourly MD5-verified uploader to `gdrive_main:tokyo_l2_usdc_usdt/` with `--prune-hours 3 --bwlimit 40M`.
- `health_guard.sh`: Disk fuse (`>=82%` auto-stop) + daily `exchangeInfo` snapshot script.
- `systemd/*`: All 5 `systemd` service & timer units.

## Data Archive Status (Google Drive)

- **Remote**: `gdrive_main:tokyo_l2_usdc_usdt/raw/binance_futures/`
- **Total**: `205` sealed hourly `.tsv.zst` files (`36.28 GiB`) spanning `2026-12-03 14:00 UTC` ~ `2026-12-12 02:00 UTC`.
  - `2026-12-03 14:00` ~ `2026-12-06 12:45 UTC`: `depth@100ms` (`71` hours)
  - `2026-12-06 12:45` ~ `2026-12-12 02:00 UTC`: pure `depth@0ms` (`134` consecutive hours, `0` gaps)
- **Metadata & Guard Ledger**: `gdrive_main:tokyo_l2_usdc_usdt/meta/guard/` (`exchangeInfo_20261203..1212.json`, `gdrive_verified_ledger.jsonl`, logs) and `meta/collector_usdc_0ms_backup.tar.gz`.

## Quick Rebuild Steps (New Tokyo EC2)

```bash
# 1. Clone base collector and apply depth@0ms patch
sudo mkdir -p /opt/tokyo_l2_usdc /etc/tokyo_l2_usdc /data/tokyo_l2_usdc_usdt
sudo chown -R ec2-user:ec2-user /opt/tokyo_l2_usdc /etc/tokyo_l2_usdc /data/tokyo_l2_usdc_usdt
git clone -b feat/tokyo-l2-reliability-fixes https://github.com/Huhabubu/mm.git /opt/tokyo_l2_usdc/repo
cd /opt/tokyo_l2_usdc/repo
git checkout 2e97490
git apply /path/to/collector_usdc_0ms/depth0ms_rust.patch
cargo build --release --manifest-path collector/Cargo.toml

# 2. Install config, sync scripts, and systemd units
cp config.json live.env /etc/tokyo_l2_usdc/
cp gdrive_sync.py health_guard.sh /opt/tokyo_l2_usdc/
chmod +x /opt/tokyo_l2_usdc/gdrive_sync.py /opt/tokyo_l2_usdc/health_guard.sh
sudo cp systemd/* /etc/systemd/system/
# Restore ~/.config/rclone/rclone.conf (stored in GitHub Secret RCLONE_CONF_B64)
sudo systemctl daemon-reload
sudo systemctl enable --now tokyo-l2-usdc-collector.service tokyo-l2-usdc-gdrive-sync.timer tokyo-l2-usdc-guard.timer
```
