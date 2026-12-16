"""Compare every holdout artifact file in two artifact stores (milestone 9, part K).

Used for the deterministic rerun: the logged artifacts against a rerun made in a
separate worktree at the governing tag. Data files must be byte-identical; manifest
differences are listed by key (commits, timestamps and runtimes are expected).

    python scripts/compare_holdout_rerun.py artifacts /path/to/worktree/artifacts
"""

import difflib
import hashlib
import json
import sys
from pathlib import Path

# Manifest keys expected to differ between runs: commits, timestamps and runtimes.
VOLATILE = ("created", "commit", "dirty", "utc", "runtime", "seconds", "duration")
MAIN = Path(sys.argv[1])
RER = Path(sys.argv[2])
GLOBS = [
    "features/*-holdout",
    "predictions/*-holdout/*",
    "evaluation/holdout-*",
    "robustness/evaluation-holdout-*",
    "backtest/holdout-*",
    "var/holdout-*",
]


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{pre}{k}."))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flat(v, f"{pre}{i}."))
    else:
        out[pre[:-1]] = d
    return out


same = diff = missing = extra = 0
mdiff = {}
other = []
dirs = sorted(
    {p for g in GLOBS for p in MAIN.glob(g) if p.is_dir() and any(f.is_file() for f in p.iterdir())}
)
for d in dirs:
    rel = d.relative_to(MAIN)
    r = RER / rel
    mfiles = {f.name for f in d.iterdir() if f.is_file()}
    rfiles = {f.name for f in r.iterdir() if f.is_file()} if r.is_dir() else set()
    missing += len(mfiles - rfiles)
    extra += len(rfiles - mfiles)
    for n in sorted(mfiles - rfiles):
        other.append(f"MISSING in rerun: {rel}/{n}")
    for n in sorted(rfiles - mfiles):
        other.append(f"EXTRA in rerun: {rel}/{n}")
    for n in sorted(mfiles & rfiles):
        a, b = d / n, r / n
        if h(a) == h(b):
            same += 1
            continue
        if n == "manifest.json":
            fa, fb = flat(json.loads(a.read_text())), flat(json.loads(b.read_text()))
            keys = sorted(k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k))
            for k in keys:
                kk = ".".join(x for x in k.split(".") if not x.isdigit())
                mdiff.setdefault(kk, set()).add(str(rel))
            stable = [k for k in keys if not any(v in k for v in VOLATILE)]
            if stable:
                other.append(f"MANIFEST non-volatile diff {rel}: {stable[:8]}")
            continue
        diff += 1
        if n.endswith(".md"):
            lines = difflib.unified_diff(
                a.read_text().splitlines(), b.read_text().splitlines(), lineterm="", n=0
            )
            dl = [x for x in lines if x[:1] in "+-" and x[:3] not in ("+++", "---")]
            other.append(f"TEXT DIFF {rel}/{n}: {len(dl)} lines, e.g. {dl[:4]}")
        else:
            other.append(f"BYTES DIFF {rel}/{n}")
print(
    f"directories {len(dirs)}; data files identical {same}; differing {diff}; "
    f"missing {missing}; extra {extra}"
)
print("manifest keys that differ (volatile expected):")
for k, v in sorted(mdiff.items()):
    print(f"  {k}: {len(v)} dirs")
for o in other:
    print(o)
sys.exit(1 if diff or missing else 0)
