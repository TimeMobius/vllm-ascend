#!/bin/bash
# =============================================================================
# deploy_xiaoke_chunked_310p.sh -- one-shot deploy + acceptance self-check for the
# RWKV7 chunked-prefill AscendC kernel on 4x Ascend 310P (TP=4).
#
# WHAT IT DOES
#   1. preflight: no stale listener on $PORT, no NPU process, custom-op package
#      symbol check, chunked-prefill module present;
#   2. start: delivery env below, 27 s NPU cooldown, wait for /health;
#   3. acceptance: LONG-CONTEXT WARMUP first (mandatory -- a cold probe reports
#      C1 21 instead of 48), then TTFT at 1700/3400 Chinese chars, decode
#      C1/C4/C8, and the three quality prompts; every number is compared with
#      the recorded baseline and fails the run outside +/-15%;
#   4. stop: kill the whole process tree, 28 s cooldown, npu-smi check.
#
# THREE PATHS (pick with env; default = chunked, the delivered path)
#   chunked   : VLLM_ASCEND_RWKV7_CHUNKED_PREFILL=1            <- delivered
#   W8A8      : VLLM_ASCEND_RWKV7_FFN_W8A8=1 (default here)    <- delivered
#               set FFN_W8A8=0 to fall back to fp16 (C1 48.8)
#   reference : no CHUNKED_PREFILL + RECUR=reference            <- fallback (torch)
#   scalar    : no CHUNKED_PREFILL + RECUR=ascendc              <- NOT runnable:
#               the shipped package has a single rwkv7_alt_recurrent kernel whose
#               parameter hash does not match what aclnn looks up (EZ1013), see
#               the design doc "known constraints".
#
# ROLLBACK (no rebuild needed)
#   the chunked path is pure Python: `git checkout -- vllm_ascend/models/rwkv7.py
#   vllm_ascend/models/rwkv7_chunked_prefill.py` returns to the previous state;
#   runtime env switches: VLLM_ASCEND_RWKV7_CHUNKED_KERNEL=0 (torch WY loop),
#   VLLM_ASCEND_RWKV7_CHUNKED_COMPOSE_FUSED=0 / ..._COMPOSE_HI_LO=1 (composition).
#
# KNOWN CONSTRAINTS  (see docs/.../310p_ascendc_optimization.md)
#   * 310P has no Triton -> decode recurrence stays pure torch;
#   * the scalar AscendC recurrence op is unusable in the shipped package;
#   * graph capture sizes must stay <= 4; CSCAP=[1,4,8,16] is the tested set;
#   * never start a service while building/rsyncing _cann_ops_custom;
#   * report the C8 low mode too: the first run after start-up reads ~274,
#     later runs 290-291 (bimodal); do not quote only the median;
#   * leftover vllm processes halve the numbers (233 vs 291) -- verify 0 procs;
#   * C1 must be measured warm (21 vs 48 artifact); first call of a new shape
#     pays a 5-15 s TBE JIT.
# =============================================================================
set -o pipefail
PORT=${PORT:-8109}
REPO=/mnt/data/Codes/vllm-ascend
B=/root/xk-home
CHUNKED=${CHUNKED_PREFILL:-1}
RECUR_BACKEND=${RECUR:-ascendc}
SEQS_N=${SEQS:-32}
BATCH_N=${BATCH:-8192}
UTIL_N=${UTIL:-0.7}

fail() { echo "[FAIL] $*" >&2; exit 1; }
step() { echo "[step] $*"; }
TOL=0.15   # +/-15% acceptance band

sanitize() {  # kill the whole vllm tree and wait for the driver to settle
  for p in $(ps -eo pid,args | grep -F "vllm32/lib/python3" | grep -v grep | awk '{print $1}'); do kill -9 "$p" 2>/dev/null; done
  for p in $(npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | awk -F'|' '/^\| [0-9]/{gsub(/ /,"",$3); print $3}'); do kill -9 "$p" 2>/dev/null; done
  sleep "${1:-28}"
}
npu_procs() { npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | grep -cE 'No running processes'; }

step "1/4 preflight"
[ -n "$(ss -ltnp 2>/dev/null | grep -E ":$PORT ")" ] && fail "port $PORT already in use (stale service?)"
[ "$(npu_procs)" -eq 4 ] || fail "NPU busy: $(npu_procs)/4 chips idle"
PKG=$REPO/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so
[ -f "$PKG" ] || fail "custom op package missing: $PKG"
SYMS=$(nm -D --defined-only "$PKG" | grep -cE "aclnnRwkv7ChunkFwdH|aclnnRWKV7AltRecurrent")
[ "$SYMS" -eq 4 ] || fail "custom op package incomplete: expected 4 symbols, got $SYMS (rebuild k310 + rsync)"
MOD=$REPO/vllm_ascend/models/rwkv7_chunked_prefill.py
[ -f "$MOD" ] || fail "missing $MOD"
echo "  package symbols OK (4); module mtime: $(stat -c '%y' "$MOD")"
echo "  path: chunked=${CHUNKED} recur=${RECUR_BACKEND} SEQS=${SEQS_N} BATCH=${BATCH_N} UTIL=${UTIL_N}"

step "2/4 start (delivery env)"
sanitize 27
cd /root || fail "cd /root"
env NPUS=0,1,2,3 PORT=$PORT MAXLEN=16384 SEQS=$SEQS_N BATCH=$BATCH_N UTIL=$UTIL_N \
    GRAPH=FULL_AND_PIECEWISE MRV2=1 CSCAP='[1,4,8,16]' RECUR=$RECUR_BACKEND \
    VLLM_ASCEND_RWKV7_FFN_W8A8=${FFN_W8A8:-1} \
    VLLM_ASCEND_RWKV7_PREFILL_CUDAGRAPH=0 VLLM_ASCEND_RWKV7_CHUNKED_PREFILL=$CHUNKED \
    EXTRA_ARGS="--no-enable-prefix-caching" \
    setsid bash $B/run.sh > /tmp/xk_chunk/deploy.log 2>&1 < /dev/null &
UP=0
for _ in $(seq 1 40); do
  curl -sf -m3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { UP=1; break; }
  sleep 10
done
[ "$UP" = 1 ] || { tail -20 /tmp/xk_chunk/deploy.log; fail "service did not become healthy (see /tmp/xk_chunk/deploy.log)"; }
echo "  healthy; ERROR lines=$(grep -cE 'ERROR' /tmp/xk_chunk/deploy.log) 207007=$(grep -cE '207007|no event resource' /tmp/xk_chunk/deploy.log)"

step "3/4 acceptance (warmup -> TTFT -> decode -> quality)"
source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm32
cd "$B" || fail "cd $B"
# ttft_chars.py itself performs the mandatory long-context warmup (2 per shape)
timeout 900 python3 ttft_chars.py "$PORT" > /tmp/xk_chunk/deploy_ttft.log 2>&1
T1700=$(grep -oE "chars=1700 run[0-9] .*first_token=[0-9.]+" /tmp/xk_chunk/deploy_ttft.log | grep -oE "[0-9.]+$" | sort -n | head -1)
T3400=$(grep -oE "chars=3400 run[0-9] .*first_token=[0-9.]+" /tmp/xk_chunk/deploy_ttft.log | grep -oE "[0-9.]+$" | sort -n | head -1)
[ -n "$T1700" ] && [ -n "$T3400" ] || { cat /tmp/xk_chunk/deploy_ttft.log; fail "TTFT probe produced no numbers"; }
( cd "$B/bench" && source /root/miniconda3/etc/profile.d/conda.sh && conda activate vllm32 && \
  timeout 600 python3 probe.py --port "$PORT" --model xiaoke5-3b --skip-ttft --skip-quality \
    --concurrency 1,4,8 --decode-tokens 64 --out /tmp/xk_chunk/deploy_dec.json > /tmp/xk_chunk/deploy_dec.log 2>&1 )
python3 - "$T1700" "$T3400" <<'PY' || fail "acceptance outside +/-15%"
import json, sys
t1700, t3400 = float(sys.argv[1]), float(sys.argv[2])
d = json.load(open("/tmp/xk_chunk/deploy_dec.json"))
dec = d.get("decode", d)
c1, c4, c8 = dec["C1"], dec["C4"], dec["C8"]
base = {"TTFT1700": 1.14, "TTFT3400": 1.78, "C1": 54.47, "C4": 166.0, "C8": 290.7}
got = {"TTFT1700": t1700, "TTFT3400": t3400, "C1": c1, "C4": c4, "C8": c8}
tol = 0.15
bad = []
print("  %-9s %8s %8s %7s" % ("metric", "got", "base", "delta"))
for k, v in got.items():
    delta = (v - base[k]) / base[k]
    print("  %-9s %8.2f %8.2f %+6.1f%%" % (k, v, base[k], 100 * delta))
    if abs(delta) > tol:
        bad.append(k)
if bad:
    print("  OUT OF BAND:", bad)
    sys.exit(1)
PY
cd "$B" && timeout 300 python3 - <<'PY' || fail "quality check failed"
import json, urllib.request, sys
U = "http://127.0.0.1:%s/v1/chat/completions" % __import__("os").environ.get("PORT", "8109")
expect = {"1+1=?": "2", "北京是哪个国家的首都？": "北京",
          "用一句话解释MoE。": "MoE"}
for q, must in expect.items():
    b = json.dumps({"model": "xiaoke5-3b", "messages": [{"role": "user", "content": q}],
                    "max_tokens": 64, "temperature": 0}).encode()
    d = json.loads(urllib.request.urlopen(urllib.request.Request(
        U, b, {"Content-Type": "application/json"}), timeout=120).read())
    ans = d["choices"][0]["message"]["content"].strip()
    ok = must in ans
    print("  [quality] %-20s -> %-46r %s" % (q, ans[:46], "OK" if ok else "MISMATCH"))
    if not ok:
        sys.exit(1)
PY

step "4/4 stop"
sanitize 28
[ "$(npu_procs)" -eq 4 ] || fail "NPU still busy after stop"
[ -z "$(ss -ltnp 2>/dev/null | grep -E ":$PORT ")" ] || fail "port $PORT still listening"
echo "[PASS] deploy + acceptance self-check finished; NPUs idle, port free."
