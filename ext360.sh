#!/bin/sh
# Run 360 Extractor from a source checkout: ./ext360.sh [video.insv | project.e360]
here="$(cd "$(dirname "$0")" && pwd)"
PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" exec python3 -m ext360 "$@"
