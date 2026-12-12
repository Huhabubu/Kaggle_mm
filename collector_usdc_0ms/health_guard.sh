#!/usr/bin/env bash
set -euo pipefail
DATA_ROOT="/data/tokyo_l2_usdc_usdt"
GUARD_DIR="/opt/tokyo_l2_usdc/guard"
mkdir -p "${GUARD_DIR}"
PCT=$(df --output=pcent / | tail -n 1 | tr -dc '0-9')
NOW=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
CHR=$(chronyc tracking 2>/dev/null | grep -E "Last offset|RMS offset" | tr '\n' ';' || echo "chrony_na")
ACTIVE=$(systemctl is-active tokyo-l2-usdc-collector.service || true)
USED=$(du -sh "${DATA_ROOT}" 2>/dev/null | awk '{print $1}')
echo "${NOW} active=${ACTIVE} root_pct=${PCT}% data_used=${USED} ${CHR}" >> "${GUARD_DIR}/health_guard.log"

TODAY=$(date -u +"%Y%m%d")
META_FILE="${GUARD_DIR}/exchangeInfo_${TODAY}.json"
if [[ ! -f "${META_FILE}" ]]; then
  curl -fsSL --max-time 15 "https://fapi.binance.com/fapi/v1/exchangeInfo" -o "${META_FILE}.tmp" && mv "${META_FILE}.tmp" "${META_FILE}" || rm -f "${META_FILE}.tmp"
fi

if [[ "${PCT}" -ge 82 ]]; then
  echo "${NOW} DISK_FUSE_TRIGGERED pct=${PCT}% stopping tokyo-l2-usdc-collector.service" >> "${GUARD_DIR}/disk_fuse.log"
  systemctl stop tokyo-l2-usdc-collector.service || true
fi

