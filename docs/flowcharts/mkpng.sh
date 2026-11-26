#!/bin/bash
# Renders tree_steps.html (formulas with KaTeX from the CDN, so it needs the
# network) to bbsure/products/flowchart.png (the image of the summary page,
# bbsure-page) with headless Chrome.
#   bash docs/flowcharts/mkpng.sh [height in px, default 2580]
cd "$(dirname "$0")"
OUT="$(cd ../../bbsure/products && pwd)/flowchart.png"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
"$CHROME" --headless --disable-gpu --hide-scrollbars --virtual-time-budget=8000 \
    --force-device-scale-factor=1 --window-size=2220,${1:-2580} \
    --screenshot="$OUT" "file://$PWD/tree_steps.html" 2>/dev/null
echo "written $OUT"
