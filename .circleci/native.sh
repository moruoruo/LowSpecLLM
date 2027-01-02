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
"$res/python/bin/python3.13" -I -B - "$res" <<'PY'
import sys, pathlib, tempfile, traceback, subprocess
sys.path.insert(0,str(pathlib.Path(sys.argv[1]).resolve()))
from lowspecllm import profiles, starter
original=profiles.configure_mac_backend
def configure(plan,backend,**kwargs):
    import os
    os.environ.pop('GGML_CPU_DISABLE_FUSION',None)
    if mode=="nofusion": os.environ["GGML_CPU_DISABLE_FUSION"]="1"
    original(plan,"metal" if mode=="metal" else backend,**kwargs)
    args=plan["argv"]
    if mode in ["metal","nofusion"]: pass
    elif mode.startswith("ub"): args[args.index("-ub")+1]=mode[2:]
    elif mode=="fa-off":
        args[args.index("-fa")+1]="off"
        for arg in ["-ctk","-ctv"]: args[args.index(arg)+1]="f16"
    elif mode=="single":
        args[args.index("-t")+1]="1"
    elif mode!="default": args.extend(mode.split())
    print("DIAG",mode,backend,args[3:],flush=True)
profiles.configure_mac_backend=configure
source=pathlib.Path("tools/native_smoke.py").read_text()
source=source.replace("assert '5' in answer","print('LOG',state.supervisor.status(state.upstream_url)['log_tail'][-4:])\n        assert '5' in answer")
source=source.replace("if not offline:\n            assert deploy", "if not offline:\n            assert deploy")
source=source.replace("if native == 'mac-arm64':", "if False: # CPU isolation only")
exec(compile(source,'diagnose','exec'),scope:={'__name__':'diag'})
failed=[]
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp)
    for i,mode in enumerate(['ub16','ub1','ub32','nofusion','--no-mmap','--no-kv-offload','metal','ub8','ub16']):
        try: scope['smoke'](root,'mac-arm64',offline=i!=0)
        except Exception as exc:
            print('FAIL',mode,str(exc)[-200:],flush=True)
            failed.append(mode)
        if not i:
            info=starter.install_info(root,'mac-arm64','qwen05')
            exe=info['engine_binary_path']
            print(subprocess.run([exe,'--list-devices'],capture_output=True,text=True).stdout)
            print([l for l in subprocess.run([exe,'--help'],capture_output=True,text=True).stdout.splitlines() if 'repack' in l or 'offload' in l])
print("Diagnostics only. Failed:",failed)
if failed:sys.exit(1)
PY
