#!/usr/bin/env bash
# Pre-push security / privacy / repo-hygiene gate.
# Exits non-zero if any tracked file contains forbidden material.
#
# Checks: model binaries, oversized files, .env, private keys, token patterns,
# private home paths, raw cache dirs, backup files, CJK text outside docs/zh/.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FAIL=0
fail(){ printf '[FAIL] %s\n' "$*"; FAIL=1; }
ok(){ printf '[PASS] %s\n' "$*"; }

TRACKED="$(git ls-files 2>/dev/null)"
if [[ -z "$TRACKED" ]]; then
  FILES="$(git diff --cached --name-only 2>/dev/null; git ls-files --others --exclude-standard 2>/dev/null)"
else
  FILES="$TRACKED"
fi

echo "== Forbidden file types =="
bad="$(printf '%s\n' "$FILES" | grep -E '\.(gguf|safetensors|bin|pt|pth|ckpt|ggml)(\.|$)' || true)"
[[ -z "$bad" ]] && ok "no model binaries tracked" || fail "model binaries: $bad"

echo "== Oversized files (> 5 MiB) =="
big=""
while IFS= read -r f; do
  [[ -f "$f" ]] || continue
  sz=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if (( sz > 5242880 )); then big="$big $f ($((sz/1024/1024)) MiB)"; fi
done <<< "$FILES"
[[ -z "$big" ]] && ok "no file exceeds 5 MiB" || fail "oversized: $big"

echo "== Secrets and private material =="
secrets="$(printf '%s\n' "$FILES" | grep -E '(^|/)\.env$|\.env\.(local|prod|dev)$' || true)"
[[ -z "$secrets" ]] && ok "no .env files tracked" || fail ".env tracked: $secrets"

privkeys="$(printf '%s\n' "$FILES" | grep -E '\.(pem|key|p12|pfx)$' || true)"
[[ -z "$privkeys" ]] && ok "no key files tracked" || fail "key files: $privkeys"

echo "== Secret token / password patterns in tracked content =="
pat='(Authorization:[[:space:]]*Bearer|HF_TOKEN=[^[:space:]]|HUGGING_FACE_HUB_TOKEN=[^[:space:]]|GITHUB_TOKEN=[^[:space:]]|OPENAI_API_KEY=[^[:space:]]|API_KEY=[^[:space:]]|PASSWORD=[^[:space:]]|SECRET=[^[:space:]]|BEGIN (OPENSSH|RSA|EC|DSA) PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})'
hits=""
SELF="scripts/security_check.sh"
is_vendor(){ [[ "$1" == docs/assets/plotly.min.js ]]; }
while IFS= read -r f; do
  [[ -f "$f" ]] || continue
  [[ "$f" == "$SELF" ]] && continue
  is_vendor "$f" && continue
  if grep -rniE "$pat" "$f" >/dev/null 2>&1; then hits="$hits $f"; fi
done <<< "$FILES"
[[ -z "$hits" ]] && ok "no token/password patterns" || fail "token/password pattern in: $hits"

echo "== Private home paths / machine identifiers =="
hits2=""
while IFS= read -r f; do
  [[ -f "$f" ]] || continue
  is_vendor "$f" && continue
  if grep -rniE '/home/[a-z_][a-z0-9_]*|/Users/[a-zA-Z0-9_]+|benchmark@colab\.local' "$f" >/dev/null 2>&1; then hits2="$hits2 $f"; fi
done <<< "$FILES"
[[ -z "$hits2" ]] && ok "no private home paths or fake emails" || fail "private/fake identifier in: $hits2"

echo "== Backup / temp files =="
bak="$(printf '%s\n' "$FILES" | grep -E '\.(bak|orig|tmp|swp)$|\.before-' || true)"
[[ -z "$bak" ]] && ok "no backup files tracked" || fail "backup files: $bak"

echo "== Raw cache directories =="
cache="$(printf '%s\n' "$FILES" | grep -E '(^|/)(hf-cache|vllm-cache|torch_compile_cache|__pycache__)/' || true)"
[[ -z "$cache" ]] && ok "no cache dirs tracked" || fail "cache dirs: $cache"

echo "== Non-English text outside docs/zh/ and doc index links =="
cjk=""
while IFS= read -r f; do
  [[ -f "$f" ]] || continue
  [[ "$f" == docs/zh/* || "$f" == README.md || "$f" == docs/README.md ]] && continue
  [[ "$f" == *.png || "$f" == *.jpg || "$f" == *.jpeg || "$f" == *.gif || "$f" == *.webp || "$f" == *.ico ]] && continue
  is_vendor "$f" && continue
  if python3 -c "
import sys, re
txt = open(sys.argv[1], 'rb').read().decode('utf-8', 'ignore')
sys.exit(0 if re.search(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', txt) else 1)
" "$f" 2>/dev/null; then
    cjk="$cjk $f"
  fi
done <<< "$FILES"
[[ -z "$cjk" ]] && ok "no unexpected CJK text in code, configs, or results" || fail "CJK text in: $cjk"

echo
if (( FAIL )); then
  echo "Security check FAILED. Fix the items above before committing/pushing."
  exit 1
fi
echo "Security check PASSED (tracked files checked: $(printf '%s\n' "$FILES" | grep -c .))."
exit 0
