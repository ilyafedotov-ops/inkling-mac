"""Compare request settings (reasoning effort, system prompt) on tasks with checkable answers.

Usage: python3 -I eval_settings.py BASE_URL MODEL OUT.jsonl CONFIG [CONFIG ...]
CONFIG is NAME=JSON with extra request fields, e.g. 'medium={"reasoning_effort":"medium"}'.
A config may set "system" to add a system prompt. EVAL_SET=hard uses the harder task set. Each task runs SEEDS times per config.
Reports per config: correct/total, mean thinking tokens, answer tokens and wall time.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

SEEDS = [11, 23]

TASKS = [
    {"id": "count", "prompt": "How many positive integers less than 1000 are divisible by 7 but not by 11? "
                              "Give the final number on the last line.",
     "check": lambda a: last_int(a) == 130},
    {"id": "days", "prompt": "Today is Wednesday. What day of the week will it be 100 days from today? "
                             "Answer with the day name.",
     "check": lambda a: "friday" in a.lower() and not any(d in a.lower() for d in ("monday", "tuesday", "thursday", "saturday", "sunday"))},
    {"id": "intervals", "prompt": "Write a Python function merge_intervals(intervals) that takes a list of [start, end] "
                                  "integer pairs (unsorted, possibly overlapping or touching) and returns the merged list "
                                  "sorted by start. Touching intervals like [1,2] and [2,3] merge. Return only the code.",
     "check": lambda a: run_tests(a, "merge_intervals", [
         ([[1, 3], [2, 6], [8, 10], [15, 18]], [[1, 6], [8, 10], [15, 18]]),
         ([[1, 4], [4, 5]], [[1, 5]]),
         ([[5, 7], [1, 2]], [[1, 2], [5, 7]]),
         ([], []),
         ([[1, 10], [2, 3], [4, 5]], [[1, 10]])])},
    {"id": "parens", "prompt": "Write a Python function is_balanced(s) that returns True if every bracket in s among "
                               "(), [] and {} is correctly matched and nested, ignoring all other characters. Return only the code.",
     "check": lambda a: run_tests(a, "is_balanced", [
         ("([]{})", True), ("([)]", False), ("a(b[c]d)e", True), ("((", False), ("", True), ("}{", False)])},
    {"id": "explain", "prompt": "Explain what a hash map is and when to use one.",
     "check": lambda a: "hash" in a.lower()},  # open-ended: only length/time matter
]


LRU_TEST = """
c = LRUCache(2); c.put(1, 1); c.put(2, 2); assert c.get(1) == 1
c.put(3, 3); assert c.get(2) == -1
c.put(4, 4); assert c.get(1) == -1; assert c.get(3) == 3; assert c.get(4) == 4
c.put(3, 30); c.put(5, 5); assert c.get(4) == -1 and c.get(3) == 30
print(True)
"""

# Harder tasks: these are where a lower reasoning effort could start to cost correctness.
HARD_TASKS = [
    {"id": "digitsum", "prompt": "How many four-digit positive integers have digits that sum to 9? "
                                 "Give the final number on the last line.",
     "check": lambda a: last_int(a) == 165},
    {"id": "dice", "prompt": "Two fair dice are rolled. Given that at least one die shows a 6, what is the probability "
                             "that the sum is 8? Give the answer as a reduced fraction on the last line.",
     "check": lambda a: "2/11" in a.replace(" ", "").replace("\\frac{2}{11}", "2/11")},
    {"id": "lru", "prompt": "Write a Python class LRUCache with __init__(self, capacity), get(self, key) returning -1 "
                            "when the key is missing, and put(self, key, value); both O(1), evicting the least recently "
                            "used key when full. Updating an existing key counts as a use. Do not use functools. "
                            "Return only the code.",
     "check": lambda a: run_script(a, LRU_TEST)},
    {"id": "duration", "prompt": "Write a Python function parse_duration(s) that converts strings like '1h30m15s', "
                                 "'45s', '2h' or '1d2h' into total seconds. Units are d, h, m, s; each appears at most "
                                 "once and in that order. Return only the code.",
     "check": lambda a: run_tests(a, "parse_duration", [
         ("1h30m15s", 5415), ("45s", 45), ("2h", 7200), ("1d2h", 93600), ("90m", 5400), ("0s", 0)])},
    {"id": "palindrome", "prompt": "Write a Python function longest_palindrome(s) returning the longest palindromic "
                                   "substring of s; on ties return the one that starts first. Return only the code.",
     "check": lambda a: run_tests(a, "longest_palindrome", [
         ("babad", "bab"), ("cbbd", "bb"), ("a", "a"), ("forgeeksskeegfor", "geeksskeeg"), ("", ""), ("abcd", "a")])},
]


def last_int(text):
    nums = re.findall(r"-?\d[\d,]*", text.replace("**", ""))
    return int(nums[-1].replace(",", "")) if nums else None


def run_tests(answer, fn, cases):
    # Every case is (single_argument, expected); JSON keeps lists as lists.
    test = "\nimport json\ncases = json.loads(%r)\nprint(all(%s(c[0]) == c[1] for c in cases))\n" % (
        json.dumps(cases), fn)
    return run_script(answer, test)


def run_script(answer, test):
    """Run the answer's first code block followed by test code; pass if it prints True last."""
    m = re.search(r"```(?:python)?\n(.*?)```", answer, re.S)
    code = m.group(1) if m else answer
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.py")
        with open(path, "w") as f:
            f.write(code + "\n\n" + test)
        try:
            r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=10, cwd=d)
        except subprocess.TimeoutExpired:
            return False
    return r.stdout.strip().endswith("True")


def ask(base, model, prompt, extra, seed):
    extra = dict(extra)
    msgs = []
    if extra.get("system"):
        msgs.append({"role": "system", "content": extra.pop("system")})
    extra.pop("system", None)
    msgs.append({"role": "user", "content": prompt})
    body = {"model": model, "messages": msgs, "seed": seed, "max_tokens": 6000, **extra}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    wall = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    content = content.split("\n\n---\n⚡")[0].split("\n---\n⚡")[0]  # drop the MTPLX stats footer if present
    u = d.get("usage", {})
    think = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return content, think, u.get("completion_tokens", 0) - think, wall


def main():
    base, model, out = sys.argv[1:4]
    configs = [c.split("=", 1) for c in sys.argv[4:]]
    summary = {}
    with open(out, "a") as f:
        for name, js in configs:
            extra = json.loads(js)
            for t in (HARD_TASKS if os.environ.get("EVAL_SET") == "hard" else TASKS):
                for seed in SEEDS:
                    try:
                        content, think, ans, wall = ask(base, model, t["prompt"], extra, seed)
                        ok, err = bool(t["check"](content)), None
                    except urllib.error.HTTPError as e:  # e.g. 507 from MTPLX's memory guard
                        content, think, ans, wall, ok, err = "", 0, 0, 0.0, False, f"HTTP {e.code}"
                    row = {"config": name, "task": t["id"], "seed": seed, "ok": ok, "think_tokens": think,
                           "answer_tokens": ans, "wall_s": round(wall, 1), "error": err}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(json.dumps(row), flush=True)
                    summary.setdefault(name, []).append(row)
    print()
    print(f"{'config':<14}{'correct':>8}{'think':>8}{'answer':>8}{'wall s':>8}")
    for name, rows in summary.items():
        print(f"{name:<14}{sum(r['ok'] for r in rows):>4}/{len(rows):<3}"
              f"{statistics.mean(r['think_tokens'] for r in rows):>8.0f}"
              f"{statistics.mean(r['answer_tokens'] for r in rows):>8.0f}"
              f"{statistics.mean(r['wall_s'] for r in rows):>8.1f}")


if __name__ == "__main__":
    main()
