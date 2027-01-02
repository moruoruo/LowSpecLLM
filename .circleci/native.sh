#!/bin/bash
# Never use a moving branch tip for the tested revision.
set -euo pipefail
candidate="$CIRCLE_SHA1"
fail() { echo "$*" >&2; exit 1; }
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || fail 'Native Apple Silicon macOS required'
[[ "$(sysctl -n hw.optional.arm64)" == 1 ]] || fail 'Apple Silicon required'
os=$(sw_vers -productVersion)
major=${os%%.*}
case "$major" in 15|26) ;; *) fail "Unexpected macOS $os" ;; esac
[[ "$major" == "${1:-$major}" ]] || fail "Wrong image: macOS $os"
xcrun --find swiftc >/dev/null || fail 'Install Apple Command Line Tools first'
echo "macOS $os arm64 / $candidate"
work=$(mktemp -d "${TMPDIR:-/tmp}/lowspec.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
[[ "$(git rev-parse HEAD)" == "$candidate" ]] || fail 'Candidate mismatch'
if [[ "$(git rev-parse --is-shallow-repository)" == true ]]; then
    git fetch --unshallow origin
fi
(
cd "$work"
# The same native CPython archive that desktop/package_macos.py bundles.
curl --fail --silent --show-error --location --retry 3 --proto '=https' --output python.tar.gz \
  'https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18%2B20261215-aarch64-apple-darwin-install_only_stripped.tar.gz'
echo 'd48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8  python.tar.gz' | shasum -a 256 -c -
tar -xzf python.tar.gz
)
export SSL_CERT_FILE=/etc/ssl/cert.pem
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
"$work/python/bin/python3.13" -X utf8 -B .github/native.py mac-arm64 "$major" "$candidate" | tee "$work/smoke.log"
archive=LowSpecLLM-macos-arm64.zip
cd dist
backend=$(awk '/^Native inference mac-arm64 offline-acceleration / {print $5}' "$work/smoke.log")
case "$backend" in metal|cpu) ;; *) fail 'No acceleration result' ;; esac
{
  echo "candidate=$candidate"
  echo "macOS=$os arch=arm64 acceleration_test=$backend"
  shasum -a 256 "$archive"
} | tee result.txt
