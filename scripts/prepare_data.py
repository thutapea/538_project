#!/usr/bin/env python3
"""Prepare experiment corpora (data preparation only; all BPE work is C++).

Produces in --out (default: data/):
  wiki_train.txt     enwik9 bytes [0, 100 MB)       (identical to enwik8)
  wiki_heldout.txt   enwik9 bytes [500 MB, 600 MB)  (held-out encode set)
  code_train.txt     100 MB of Linux kernel .c/.h sources (tarball order)
  code_heldout.txt   the next 20 MB of sources
  synth_r{00,50,90}_train.txt / _heldout.txt
                     seeded synthetic Zipf-word text; rNN = % of lines that
                     repeat an earlier line (repetition factor)
  MANIFEST.json      sizes, sources, seeds and SHA-256 of every file

Downloads stream and stop as soon as enough bytes exist. If a download
fails, that dataset is skipped (the experiment runner falls back to the
synthetic corpus) -- re-run later to retry.
"""
import argparse
import hashlib
import io
import json
import random
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

MB = 1_000_000
ENWIK9_URL = "http://mattmahoney.net/dc/enwik9.zip"
LINUX_URL = "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.12.tar.xz"
USER_AGENT = "bpe-course-project-data-prep/1.0"


def log(msg):
    print(f"[prepare_data] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, last = 0, time.time()
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            out.write(block)
            done += len(block)
            if time.time() - last > 5:
                pct = f" ({100 * done / total:.0f}%)" if total else ""
                log(f"  {dest.name}: {done / MB:.0f} MB{pct}")
                last = time.time()
    tmp.replace(dest)


def prepare_wiki(out, cache):
    train, held = out / "wiki_train.txt", out / "wiki_heldout.txt"
    if train.exists() and held.exists():
        return {"source": ENWIK9_URL}
    zpath = cache / "enwik9.zip"
    if not zpath.exists():
        log(f"downloading {ENWIK9_URL} (~322 MB)")
        download(ENWIK9_URL, zpath)
    log("extracting wiki slices")
    with zipfile.ZipFile(zpath) as z, z.open("enwik9") as src:
        train.write_bytes(src.read(100 * MB))
        remaining = 400 * MB  # skip to 500 MB
        while remaining:
            remaining -= len(src.read(min(remaining, 16 * MB)))
        held.write_bytes(src.read(100 * MB))
    return {"source": ENWIK9_URL, "train_range": [0, 100 * MB],
            "heldout_range": [500 * MB, 600 * MB]}


def prepare_code(out):
    train, held = out / "code_train.txt", out / "code_heldout.txt"
    if train.exists() and held.exists():
        return {"source": LINUX_URL}
    log(f"streaming {LINUX_URL} (stops after 120 MB of .c/.h text)")
    req = urllib.request.Request(LINUX_URL, headers={"User-Agent": USER_AGENT})
    buf = io.BytesIO()
    files = 0
    with urllib.request.urlopen(req, timeout=60) as resp:
        with tarfile.open(fileobj=resp, mode="r|xz") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith((".c", ".h")):
                    continue
                f = tar.extractfile(member)
                if f is None:
                    continue
                buf.write(f.read())
                files += 1
                if buf.tell() >= 120 * MB:
                    break
    data = buf.getvalue()
    if len(data) < 120 * MB:
        raise RuntimeError("not enough source text in tarball")
    train.write_bytes(data[:100 * MB])
    held.write_bytes(data[100 * MB:120 * MB])
    return {"source": LINUX_URL, "files_used": files, "order": "tar member order"}


def synth_text(n_bytes, repeat_rate, seed):
    """Zipf(1.1) words over a 50k-word lexicon, 1-3 sentences per line; with
    probability repeat_rate a line is a copy of one of the last 2000 lines."""
    rng = random.Random(seed)
    letters = "etaoinshrdlcumwfgypbvkjxqz"
    letter_w = [12.7, 9.1, 8.2, 7.5, 7.0, 6.7, 6.3, 6.1, 6.0, 4.3, 4.0, 2.8, 2.8,
                2.4, 2.4, 2.2, 2.0, 2.0, 1.9, 1.5, 1.0, 0.8, 0.15, 0.15, 0.1, 0.07]
    lexicon = set()
    while len(lexicon) < 50_000:
        length = min(12, 1 + int(rng.expovariate(1 / 4.0)))
        lexicon.add("".join(rng.choices(letters, letter_w, k=length)))
    words = sorted(lexicon)
    rng.shuffle(words)
    cum, total = [], 0.0
    for rank in range(1, len(words) + 1):
        total += 1.0 / rank ** 1.1
        cum.append(total)

    parts, size, history = [], 0, []
    pool, pool_i = [], 0
    while size < n_bytes:
        if history and rng.random() < repeat_rate:
            line = history[rng.randrange(len(history))]
        else:
            sentences = []
            for _ in range(rng.randint(1, 3)):
                k = rng.randint(4, 18)
                if pool_i + k > len(pool):
                    pool, pool_i = rng.choices(words, cum_weights=cum, k=200_000), 0
                ws = pool[pool_i:pool_i + k]
                pool_i += k
                sentences.append(" ".join(ws).capitalize() + rng.choice(".,.?!."[:4]))
            line = " ".join(sentences) + "\n"
            history.append(line)
            if len(history) > 2000:
                history.pop(rng.randrange(len(history)))
        parts.append(line)
        size += len(line)
    return "".join(parts).encode("ascii")[:n_bytes]


def prepare_synth(out, name, repeat_rate, train_mb, held_mb, seed):
    train, held = out / f"{name}_train.txt", out / f"{name}_heldout.txt"
    if not (train.exists() and held.exists()):
        log(f"generating {name} (repeat rate {repeat_rate}, {train_mb}+{held_mb} MB)")
        data = synth_text((train_mb + held_mb) * MB, repeat_rate, seed)
        train.write_bytes(data[:train_mb * MB])
        held.write_bytes(data[train_mb * MB:])
    return {"generator": "synth_text", "repeat_rate": repeat_rate, "seed": seed}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--only", choices=["wiki", "code", "synth"], action="append",
                    help="prepare only these datasets (repeatable)")
    ap.add_argument("--synth-only", action="store_true", help="skip all downloads")
    args = ap.parse_args()
    out = Path(args.out)
    cache = out / "cache"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(exist_ok=True)
    wanted = set(args.only or ["synth", "wiki", "code"])
    if args.synth_only:
        wanted = {"synth"}

    manifest = {}
    if "synth" in wanted:
        manifest["synth_r00"] = prepare_synth(out, "synth_r00", 0.0, 100, 20, seed=538)
        manifest["synth_r50"] = prepare_synth(out, "synth_r50", 0.5, 10, 10, seed=539)
        manifest["synth_r90"] = prepare_synth(out, "synth_r90", 0.9, 10, 10, seed=540)
    for name, fn in (("wiki", lambda: prepare_wiki(out, cache)), ("code", lambda: prepare_code(out))):
        if name not in wanted:
            continue
        try:
            manifest[name] = fn()
        except Exception as exc:  # network failures fall back to synthetic data
            log(f"WARNING: {name} unavailable ({exc}); experiments will skip it")

    files = {}
    for p in sorted(out.glob("*.txt")):
        files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    manifest_path = out / "MANIFEST.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    old.update(manifest)
    old["files"] = files
    manifest_path.write_text(json.dumps(old, indent=2))
    for name, info in files.items():
        log(f"{name:24s} {info['bytes'] / MB:8.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
