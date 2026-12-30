#!/usr/bin/env bash
# 下载 NOAA ISD 2020 年全球逐小时 PDS 的站点清单与本域 9 个候选站。
# 站点清单: https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv
# 逐站文件: https://noaa-global-hourly-pds.s3.amazonaws.com/2020/<USAF><WBAN>.csv
set -euo pipefail
out="${1:-new/multistation_obs/data}"
mkdir -p "$out"
curl -sS -L --max-time 180 -o "$out/isd-history.csv" https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv
for id in 45007099999 45011099999 45032099999 45034099999 45035099999 \
          45039099999 45044099999 45045099999 59493099999; do
  curl -sS -L --max-time 600 -o "$out/$id.csv" \
       "https://noaa-global-hourly-pds.s3.amazonaws.com/2020/$id.csv"
done
