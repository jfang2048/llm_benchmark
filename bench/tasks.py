"""Deterministic multi-domain capability evaluators for >=32B open-weight models.

Evaluates four orthogonal capability domains:
  1. json_extraction       - Bilingual (EN/ZH) nested JSON schema extraction.
                             Scores both strict raw JSON and recovered JSON
                             (after stripping <think>...</think> and one Markdown fence).
  2. code_generation       - Executable Python engineering synthesis graded by
                             running unit tests in an isolated subprocess.
  3. math_reasoning        - Multi-step quantitative reasoning graded by exact
                             numeric answer extraction.
  4. instruction_following - Programmatically verifiable structural & lexical
                             constraints (line/row counts, required/forbidden terms).
"""
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
UNCLOSED_THINK_RE = re.compile(r"^.*?<think>", flags=re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", flags=re.DOTALL)


def strip_thinking(text):
    """Remove <think>...</think> reasoning blocks while reporting if thinking was emitted."""
    if not text:
        return "", False
    had_think = "<think>" in text.lower() or "</think>" in text.lower()
    cleaned = THINK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        cleaned = cleaned.split("</think>")[-1]
    elif "<think>" in cleaned.lower():
        # Unclosed think block (hit token limit mid-thought)
        cleaned = ""
    return cleaned.strip(), had_think


def extract_fenced_block(text):
    """Extract first Markdown code fence payload if present."""
    m = FENCE_RE.search(text)
    if m:
        return m.group(1).strip(), True
    return text.strip(), False


def _lookup_path(obj, dotted_path):
    cur = obj
    for part in dotted_path.split("."):
        if isinstance(cur, list):
            idx = int(part)
            cur = cur[idx]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            raise KeyError(dotted_path)
    return cur


def _values_match(actual, expected):
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            return math.isclose(float(actual), float(expected), rel_tol=1e-4, abs_tol=1e-4)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, str) and isinstance(actual, str):
        return actual.strip().lower() == expected.strip().lower()
    if isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            return False
        return all(_values_match(a, e) for a, e in zip(actual, expected))
    return actual == expected


def _verify_json_assertions(parsed, spec):
    if not isinstance(parsed, dict):
        return False, "root_not_object"
    for req_key in spec.get("required_keys", []):
        try:
            _lookup_path(parsed, req_key)
        except Exception:
            return False, f"missing_key:{req_key}"
    for path, expected in spec.get("expected_fields", {}).items():
        try:
            actual = _lookup_path(parsed, path)
        except Exception:
            return False, f"missing_field:{path}"
        if not _values_match(actual, expected):
            return False, f"mismatch:{path} (got {actual!r}, expected {expected!r})"
    for path, expected_len in spec.get("list_lengths", {}).items():
        try:
            actual = _lookup_path(parsed, path)
        except Exception:
            return False, f"missing_list:{path}"
        if not isinstance(actual, list) or len(actual) != expected_len:
            return False, f"list_len:{path}"
    return True, "ok"


def score_json_task(raw_text, spec):
    """Return (strict_pass, recovered_pass, note)."""
    raw_stripped = (raw_text or "").strip()
    strict_pass = False
    try:
        strict_obj = json.loads(raw_stripped)
        strict_pass, _ = _verify_json_assertions(strict_obj, spec)
    except Exception:
        strict_pass = False

    if strict_pass:
        return True, True, "strict_json_ok"

    cleaned, had_think = strip_thinking(raw_stripped)
    unwrapped, had_fence = extract_fenced_block(cleaned)
    # Also try extracting outermost {...} if model added a short lead-in sentence
    candidates = [unwrapped]
    brace_start = unwrapped.find("{")
    brace_end = unwrapped.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(unwrapped[brace_start:brace_end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            ok, reason = _verify_json_assertions(obj, spec)
            if ok:
                tag = "recovered_think_fence" if (had_think or had_fence) else "recovered_substring"
                return False, True, tag
        except Exception:
            continue
    return False, False, "invalid_or_mismatched_json"


def score_code_task(raw_text, spec, timeout_sec=8):
    """Execute synthesized Python code against unit tests in an isolated subprocess."""
    cleaned, _ = strip_thinking(raw_text or "")
    code, had_fence = extract_fenced_block(cleaned)
    strict_pass = not had_fence and ("def " in (raw_text or "") or "class " in (raw_text or ""))

    test_harness = code + "\n\n" + spec["test_code"] + "\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        script = Path(tmpdir) / "solution_test.py"
        script.write_text(test_harness, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=tmpdir,
            )
            passed = proc.returncode == 0
            note = "tests_passed" if passed else f"AssertionError:{(proc.stderr or proc.stdout).strip().splitlines()[-1:]}"
            return (passed and strict_pass), passed, note
        except subprocess.TimeoutExpired:
            return False, False, "timeout"
        except Exception as e:
            return False, False, f"exec_error:{e}"


def score_math_task(raw_text, spec):
    """Verify exact numeric answer from boxed, FINAL_ANSWER:, or trailing numeric expression."""
    expected = float(spec["expected_number"])
    tol = float(spec.get("tolerance", 1e-3))

    def check_text(txt, require_exact_prefix=False):
        if not txt:
            return False
        if require_exact_prefix:
            m = re.fullmatch(r"FINAL_ANSWER:\s*([-+]?\d+(?:\.\d+)?)", txt.strip())
            return bool(m) and math.isclose(float(m.group(1)), expected, rel_tol=tol, abs_tol=tol)
        patterns = [
            r"FINAL_ANSWER:\s*([-+]?\d[\d,]*(?:\.\d+)?)",
            r"\\boxed\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}",
            r"(?:answer|result)\s*(?:is|=|:)\s*\**([-+]?\d[\d,]*(?:\.\d+)?)\**",
        ]
        for pat in patterns:
            matches = re.findall(pat, txt, flags=re.IGNORECASE)
            if matches:
                val = float(matches[-1].replace(",", ""))
                if math.isclose(val, expected, rel_tol=tol, abs_tol=tol):
                    return True
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", txt)
        if nums:
            val = float(nums[-1].replace(",", ""))
            return math.isclose(val, expected, rel_tol=tol, abs_tol=tol)
        return False

    strict_ok = check_text(raw_text or "", require_exact_prefix=True)
    cleaned, _ = strip_thinking(raw_text or "")
    recovered_ok = strict_ok or check_text(cleaned, require_exact_prefix=False)
    return strict_ok, recovered_ok, ("math_ok" if recovered_ok else "math_mismatch")


def score_instruction_task(raw_text, spec):
    """Verify deterministic formatting, line count, required substrings, and forbidden words."""
    def verify(txt):
        if not txt:
            return False, "empty"
        lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
        if "exact_nonempty_lines" in spec and len(lines) != spec["exact_nonempty_lines"]:
            return False, f"line_count:{len(lines)}!={spec['exact_nonempty_lines']}"
        if "line_prefix" in spec:
            pref = spec["line_prefix"]
            if not all(ln.startswith(pref) for ln in lines):
                return False, f"missing_line_prefix:{pref}"
        low = txt.lower()
        for req in spec.get("required_substrings", []):
            if req.lower() not in low:
                return False, f"missing_required:{req}"
        for forb in spec.get("forbidden_substrings", []):
            if forb.lower() in low:
                return False, f"contains_forbidden:{forb}"
        if "max_words" in spec:
            wc = len(txt.split())
            if wc > spec["max_words"]:
                return False, f"word_count:{wc}>{spec['max_words']}"
        return True, "constraints_ok"

    strict_ok, _ = verify((raw_text or "").strip())
    cleaned, _ = strip_thinking(raw_text or "")
    unwrapped, _ = extract_fenced_block(cleaned)
    rec_ok, note = verify(unwrapped)
    if not rec_ok and cleaned != unwrapped:
        rec_ok, note = verify(cleaned)
    return strict_ok, (strict_ok or rec_ok), note


def evaluate_task_output(task, raw_text, timeout_sec=8):
    """Dispatch task output evaluation by domain category."""
    cat = task["category"]
    spec = task["verifier"]
    _, had_think = strip_thinking(raw_text or "")
    if cat == "json_extraction":
        strict_ok, rec_ok, note = score_json_task(raw_text, spec)
    elif cat == "code_generation":
        strict_ok, rec_ok, note = score_code_task(raw_text, spec, timeout_sec=timeout_sec)
    elif cat == "math_reasoning":
        strict_ok, rec_ok, note = score_math_task(raw_text, spec)
    elif cat == "instruction_following":
        strict_ok, rec_ok, note = score_instruction_task(raw_text, spec)
    else:
        raise ValueError(f"Unsupported task category: {cat}")
    safe_note = str(note).encode("ascii", "backslashreplace").decode("ascii")
    return {
        "strict_pass": bool(strict_ok),
        "recovered_pass": bool(rec_ok),
        "emitted_thinking": bool(had_think),
        "note": safe_note,
    }
