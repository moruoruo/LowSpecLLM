#!/bin/bash
# Same candidate and checks as the release controller. No publish credentials.
set -euo pipefail
candidate=b0cbfda8c35cc9d7307556bc006f5ccc85d09a4a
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
out="$PWD/native-macos-$major"
mkdir "$out" || fail "Please move the earlier results from $out before retrying"
echo "Results: $out"
cd "$work"
git init -q src
git -C src fetch -q --depth=1 --no-tags https://github.com/moruoruo/LowSpecLLM.git "$candidate"
git -C src checkout -q --detach FETCH_HEAD
[[ "$(git -C src rev-parse HEAD)" == "$candidate" ]] || fail 'Candidate mismatch'

# The same native CPython archive that desktop/package_macos.py bundles.
curl --fail --silent --show-error --location --retry 3 --proto '=https' --output python.tar.gz \
  'https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18%2B20261215-aarch64-apple-darwin-install_only_stripped.tar.gz'
echo 'd48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8  python.tar.gz' | shasum -a 256 -c -
tar -xzf python.tar.gz
py="$work/python/bin/python3.13"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export SSL_CERT_FILE=/etc/ssl/cert.pem
cd src
"$py" -I -B -c 'import platform; assert platform.machine() == "arm64"; print(platform.python_version())'
"$py" -X utf8 -B -m unittest discover -s tests
"$py" -B desktop/package_macos.py --dest dist
archive=LowSpecLLM-macos-arm64.zip
ditto -x -k "dist/$archive" unpacked
app=unpacked/LowSpecLLM.app
codesign --verify "$app"
"$app/Contents/MacOS/LowSpecLLM" --self-test
res="$app/Contents/Resources"
"$res/python/bin/python3.13" -I -B tools/native_smoke.py "$res" mac-arm64 | tee "$work/smoke.log"
backend=$(awk '/^Native inference mac-arm64 offline-acceleration / {print $5}' "$work/smoke.log")
case "$backend" in metal|cpu) ;; *) fail 'No acceleration result' ;; esac
mv "dist/$archive" "$out/"
cd "$out"
{
  echo "candidate=$candidate"
  echo "macOS=$os arch=arm64 acceleration_test=$backend"
  shasum -a 256 "$archive"
} | tee result.txt
