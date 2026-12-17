#!/bin/bash
# Upload Key4hep v1.4.0 PF and full datasets to the Tallinn Grid.
# Use ./upload.sh --idea for the current IDEA build or --idea --dry-run to preview it.
# See docs/datasets/webdav.md for proxy setup.
# Uploads resume automatically. Extra arguments are passed to each upload command.

set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

remote='https://xrootd.hep.kbfi.ee:1094/store/user/jpata/mlpf/tfds'
detectors=(cld clic ild)
if [[ ${1:-} == --idea ]]; then
  detectors=(idea)
  shift
fi

all_configs=()
for config in {1..10}; do
  all_configs+=(--config "$config")
done

for detector in "${detectors[@]}"; do
  campaign='v1.4.0_1m'
  local_root="/local/joosep/mlpf/$detector/v1.4.0/events_1000000/tfds"
  sample_suffix=''
  pf_version='3.5.0'
  case "$detector" in
    clic)
      local_root="/local/joosep/mlpf/clic/v1.4.0/events_1000000_ecm365/tfds"
      sample_suffix='365'
      ;;
    ild) pf_version='0.4.0' ;;
    idea)
      campaign='v1.4.0_200k'
      local_root='/local/joosep/mlpf/idea/v1.4.0/events_200000/tfds_599860_events'
      pf_version='0.6.0'
      ;;
  esac

  for view in pf full; do
    version='1.2.0'
    configs=("${all_configs[@]}")
    if [[ $view == pf ]]; then
      version=$pf_version
      if [[ $detector == idea ]]; then
        configs=(--config 1)
      fi
    fi

    datasets=()
    for sample in ttbar ww_fullhad qq; do
      datasets+=(--dataset "${detector}_edm_${sample}${sample_suffix}_${view}")
    done

    .venv/bin/python scripts/tfds_webdav.py upload \
      --local-root "$local_root" \
      --remote-root "$remote" \
      --resume \
      --detector "$detector" --campaign "$campaign" \
      "${datasets[@]}" "${configs[@]}" --version "$version" "$@"
  done
done
