#!/bin/bash
# Upload the Key4hep v1.4.0 one-million-event PF and full datasets to the Tallinn Grid.
# See docs/datasets/webdav.md for proxy setup. Preview with ./upload.sh --dry-run.
# Uploads resume automatically. Extra arguments are passed to each upload command.

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

remote='https://xrootd.hep.kbfi.ee:1094/store/user/jpata/mlpf/tfds'
campaign='v1.4.0_1m'
configs=()
for config in {1..10}; do
  configs+=(--config "$config")
done

for detector in cld clic ild; do
  local_root="/local/joosep/mlpf/$detector/v1.4.0/events_1000000/tfds"
  sample_suffix=''
  pf_version='3.5.0'
  case "$detector" in
    clic)
      local_root="/local/joosep/mlpf/clic/v1.4.0/events_1000000_ecm365/tfds"
      sample_suffix='365'
      ;;
    ild) pf_version='0.4.0' ;;
  esac

  for view in pf full; do
    version='1.2.0'
    if [[ $view == pf ]]; then
      version=$pf_version
    fi

    datasets=()
    for sample in ttbar ww_fullhad qq; do
      datasets+=(--dataset "${detector}_edm_${sample}${sample_suffix}_${view}")
    done

    .venv/bin/python scripts/tfds_webdav.py upload \
      --local-root "$local_root" \
      --remote-root "$remote" \
      --detector "$detector" --campaign "$campaign" \
      "${datasets[@]}" "${configs[@]}" --version "$version" "$@"
  done
done
