#!/bin/sh
# Try the looks on a photo without a phone:  Tools/looks.sh photo.jpg out/ [name=definition,shadows,color,skin,scene,warmth ...]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
build="${TMPDIR:-/tmp}/instamogger-looks"
swiftc -O -swift-version 5 -parse-as-library -o "$build" "$root"/InstaMogger/Engine/*.swift "$root/Tools/looks.swift"
exec "$build" "$@"
