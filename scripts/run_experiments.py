#!/usr/bin/env python3
"""Experiment runner: executes the C++ `bpe` binary over the experiment grid.

Each run is a separate process (so peak RSS is per run), its `--json`
measurements are appended to results/raw/results.jsonl together with the
run's settings. Re-running resumes: runs already recorded are skipped.

  python scripts/run_experiments.py --plan smoke      # ~1 min pipeline check
  python scripts/run_experiments.py --plan quick      # laptop grid, ~1 h
  python scripts/run_experiments.py --plan full       # overnight grid
  python scripts/run_experiments.py --plan serial     # interference check (1 job at a time)

Factors (see README "Experiments"):
  scale       corpus 1/10/100 MB x vocab 1k/5k/20k x 4 trainer designs
  text        wiki / code / synthetic at 10 MB, vocab 5k
  repetition  synthetic with 0 / 50 / 90 % repeated lines
  chunk       chunk length cap 64 / 512 / 4096 / unlimited
  encode      naive vs heap encoder: held-out size, vocab, chunk length, text type
After the runs, every group of runs that must agree (same corpus and settings)
is checked: identical model fingerprints across trainers, identical token
hashes across encoders. Mismatches are reported and make the exit code 1.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

MB = 1_000_000
DESIGNS = [("rescan", "none"), ("incremental", "scan"), ("incremental", "lazy"),
           ("incremental", "indexed")]
FAST_DESIGNS = DESIGNS[1:]
DEFAULT_CHUNK = 4096
TRAIN_LIMIT_S = 4 * 3600   # per-run cap for training (rescan at 100 MB)
ENCODE_LIMIT_S = 1800

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------- jobs ----

def train_job(dataset, size_mb, vocab, design, rep, chunk=DEFAULT_CHUNK, tag=""):
    trainer, selector = design
    return {"kind": "train", "dataset": dataset, "size_mb": size_mb, "vocab": vocab,
            "chunk_len": chunk, "trainer": trainer, "selector": selector, "rep": rep,
            "tag": tag}


def encode_job(model, encoder, dataset, size_mb, rep, chunk=DEFAULT_CHUNK, tag=""):
    # `model` names a prep model (see prep_models); its vocab is recorded too.
    return {"kind": "encode", "model": model, "encoder": encoder, "dataset": dataset,
            "size_mb": size_mb, "chunk_len": chunk, "rep": rep, "tag": tag}


def key_of(job):
    fields = ["kind", "tag", "dataset", "size_mb", "vocab", "chunk_len", "trainer", "selector",
              "model", "encoder", "rep"]
    return "|".join(str(job.get(f, "")) for f in fields)


def prep_models(plan):
    """Models used by encode experiments: (name -> train settings)."""
    models = {}
    for v in (1000, 5000, 20000):
        models[f"wiki10_v{v}_c{DEFAULT_CHUNK}"] = ("wiki", 10, v, DEFAULT_CHUNK)
    for c in (64, 512, 0):
        models[f"wiki10_v5000_c{c}"] = ("wiki", 10, 5000, c)
    for ds in ("code", "synth_r00", "synth_r50", "synth_r90"):
        models[f"{ds}10_v5000_c{DEFAULT_CHUNK}"] = (ds, 10, 5000, DEFAULT_CHUNK)
    if plan == "smoke":
        models = {"synth1_v1000_c4096": ("synth_r00", 1, 1000, DEFAULT_CHUNK),
                  "synth1_v1000_c0": ("synth_r00", 1, 1000, 0)}
    return models


def build_plan(plan, reps):
    jobs = []
    if plan == "smoke":
        for size in (0.1, 1):
            for vocab in (300, 1000):
                for d in DESIGNS:
                    for r in range(reps):
                        jobs.append(train_job("synth_r00", size, vocab, d, r))
        for model in prep_models(plan):
            chunk = 0 if model.endswith("_c0") else DEFAULT_CHUNK
            for enc in ("naive", "heap"):
                for r in range(reps):
                    jobs.append(encode_job(model, enc, "synth_r00", 1, r, chunk))
        return jobs

    if plan == "serial":
        # Same settings as part of the parallel grid, run one at a time, to
        # quantify interference from running jobs concurrently.
        for d in DESIGNS:
            for r in range(reps):
                jobs.append(train_job("wiki", 10, 5000, d, r, tag="serial"))
        for enc in ("naive", "heap"):
            for r in range(reps):
                jobs.append(encode_job("wiki10_v5000_c4096", enc, "wiki", 10, r, tag="serial"))
        return jobs

    full = plan == "full"
    # 1. Scale: corpus size x vocab x design.
    for ds in (["wiki", "code"] if full else ["wiki"]):
        for size in (1, 10, 100):
            for vocab in (1000, 5000, 20000):
                designs = DESIGNS if (full or size <= 10) else FAST_DESIGNS
                for d in designs:
                    for r in range(reps):
                        jobs.append(train_job(ds, size, vocab, d, r))
        if not full:  # one rescan point at 100 MB for the extrapolation check
            for r in range(reps):
                jobs.append(train_job("wiki", 100, 1000, DESIGNS[0], r))
    # 2. Text type and 3. repetition (10 MB, vocab 5k).
    for ds in ("wiki", "code", "synth_r00", "synth_r50", "synth_r90"):
        for d in DESIGNS:
            for r in range(reps):
                jobs.append(train_job(ds, 10, 5000, d, r))
    # 4. Chunk length cap.
    for c in (64, 512, 0):
        for d in DESIGNS:
            for r in range(reps):
                jobs.append(train_job("wiki", 10, 5000, d, r, chunk=c))
    # 5. Encoding.
    for v in (1000, 5000, 20000):
        for size in (1, 10, 100):
            for enc in ("naive", "heap"):
                for r in range(reps):
                    jobs.append(encode_job(f"wiki10_v{v}_c{DEFAULT_CHUNK}", enc, "wiki", size, r))
    for c in (64, 512, 0):
        for enc in ("naive", "heap"):
            for r in range(reps):
                jobs.append(encode_job(f"wiki10_v5000_c{c}", enc, "wiki", 10, r, chunk=c))
    for ds in ("code", "synth_r00", "synth_r50", "synth_r90"):
        for enc in ("naive", "heap"):
            for r in range(reps):
                jobs.append(encode_job(f"{ds}10_v5000_c{DEFAULT_CHUNK}", enc, ds, 10, r))
    # Deduplicate (e.g. wiki/10 MB/5k appears in several factors).
    seen, unique = set(), []
    for j in jobs:
        k = key_of(j)
        if k not in seen:
            seen.add(k)
            unique.append(j)
    return unique


def est_cost(job):
    """Rough relative cost, used only to start long jobs first."""
    if job["kind"] == "train":
        if job["trainer"] == "rescan":
            return job["size_mb"] * job["vocab"] * 1.2
        return job["size_mb"] * 300
    if job["encoder"] == "naive":
        return job["size_mb"] * 200 * (2 if job["chunk_len"] == 0 else 1)
    return job["size_mb"] * 50


def est_mem_gb(job):
    if job["kind"] == "train":
        return 0.3 + job["size_mb"] * (0.032 if job["trainer"] == "incremental" else 0.008)
    return 0.2 + job["size_mb"] * 0.012


# ------------------------------------------------------------ running ----

def total_ram_gb():
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) / 1024 / 1024
        if sys.platform == "win32":
            import ctypes

            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MemStatus()
            st.dwLength = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / 1024 ** 3
    except Exception:
        pass
    return 8.0


def environment(binary):
    env = {"platform": platform.platform(), "machine": platform.machine(),
           "processor": platform.processor(), "cpu_count": os.cpu_count(),
           "ram_gb": round(total_ram_gb(), 1), "python": platform.python_version(),
           "binary": str(binary)}
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    env["cpu_model"] = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    cache = ROOT / "build" / "CMakeCache.txt"
    if cache.exists():
        for line in cache.read_text(errors="replace").splitlines():
            for k in ("CMAKE_CXX_COMPILER:", "CMAKE_BUILD_TYPE:", "CMAKE_CXX_FLAGS_RELEASE:"):
                if line.startswith(k):
                    env[k.rstrip(":")] = line.split("=", 1)[1]
    try:
        cxx = env.get("CMAKE_CXX_COMPILER", "c++")
        env["compiler_version"] = subprocess.run([cxx, "--version"], capture_output=True,
                                                 text=True).stdout.splitlines()[0]
    except Exception:
        pass
    return env


def dataset_files(data_dir):
    files = {}
    for ds in ("wiki", "code", "synth_r00", "synth_r50", "synth_r90"):
        tr, ho = data_dir / f"{ds}_train.txt", data_dir / f"{ds}_heldout.txt"
        if tr.exists() and ho.exists():
            files[ds] = (tr, ho)
    return files


def run_cmd(cmd, timeout):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        wall = time.time() - t0
        if p.returncode != 0:
            return {"status": "error", "returncode": p.returncode, "wall_s": wall,
                    "stderr": p.stderr[-2000:]}
        stats = json.loads(p.stdout.strip().splitlines()[-1])
        stats.update({"status": "ok", "returncode": 0, "wall_s": wall})
        return stats
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "wall_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=["smoke", "quick", "full", "serial"], default="quick")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--bin", default=None, help="path to bpe executable")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results" / "raw"))
    ap.add_argument("--jobs", type=int, default=0,
                    help="parallel runs (default: half the logical CPUs)")
    ap.add_argument("--mem-gb", type=float, default=0,
                    help="memory budget for concurrent runs (default: 75%% of RAM)")
    ap.add_argument("--dry-run", action="store_true", help="list jobs and exit")
    args = ap.parse_args()

    exe = "bpe.exe" if sys.platform == "win32" else "bpe"
    binary = Path(args.bin) if args.bin else ROOT / "build" / exe
    if not binary.exists():
        sys.exit(f"binary not found: {binary} (build first: cmake --build build)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)
    results_path = out / "results.jsonl"
    jobs_n = args.jobs or max(1, (os.cpu_count() or 2) // 2)
    if args.plan == "serial":
        jobs_n = 1
    mem_budget = args.mem_gb or 0.75 * total_ram_gb()

    files = dataset_files(Path(args.data))
    if not files:
        sys.exit("no datasets found; run scripts/prepare_data.py first")
    jobs = build_plan(args.plan, 2 if args.plan == "smoke" else args.reps)
    if "wiki" not in files and "synth_r00" in files:
        print("NOTE: wiki data missing; substituting synth_r00 for wiki jobs")
        for j in jobs:
            if j["dataset"] == "wiki":
                j["dataset"] = "synth_r00"
                if j["kind"] == "encode":
                    j["model"] = j["model"].replace("wiki", "synth_r00")
    skipped = [j for j in jobs if j["dataset"] not in files]
    jobs = [j for j in jobs if j["dataset"] in files]
    if skipped:
        print(f"NOTE: skipping {len(skipped)} runs whose dataset is missing")

    done = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            try:
                row = json.loads(line)
                if row.get("status") == "ok":
                    done.add(row["key"])
            except json.JSONDecodeError:
                pass
    todo = [j for j in jobs if key_of(j) not in done]
    todo.sort(key=est_cost, reverse=True)
    print(f"plan={args.plan}: {len(jobs)} runs, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to run; {jobs_n} parallel, memory budget {mem_budget:.1f} GB")
    if args.dry_run:
        for j in todo:
            print(key_of(j))
        return 0

    (out / f"environment_{args.plan}.json").write_text(json.dumps(environment(binary), indent=2))

    # Prep models for encode experiments (not timed; built once).
    models = prep_models(args.plan)
    if args.plan != "smoke" and "wiki" not in files:
        models = {k.replace("wiki", "synth_r00"): (("synth_r00",) + v[1:] if v[0] == "wiki" else v)
                  for k, v in models.items()}
    needed = {j["model"] for j in todo if j["kind"] == "encode"}
    for name in sorted(needed):
        path = out / "models" / f"{name}.bpe"
        if path.exists():
            continue
        ds, size, vocab, chunk = models[name]
        print(f"[prep] training model {name}")
        cmd = [str(binary), "train", "--input", str(files[ds][0]), "--max-bytes",
               str(int(size * MB)), "--vocab", str(vocab), "--chunk-len", str(chunk),
               "--model", str(path), "--json"]
        res = run_cmd(cmd, TRAIN_LIMIT_S)
        if res["status"] != "ok":
            sys.exit(f"prep model {name} failed: {res}")

    lock = threading.Lock()
    t_start = time.time()
    finished = [0]

    def execute(job):
        k = key_of(job)
        if job["kind"] == "train":
            model_path = tmp / (k.replace("|", "_").replace(".", "p") + ".bpe")
            cmd = [str(binary), "train", "--input", str(files[job["dataset"]][0]),
                   "--max-bytes", str(int(job["size_mb"] * MB)), "--vocab", str(job["vocab"]),
                   "--chunk-len", str(job["chunk_len"]), "--trainer", job["trainer"],
                   "--selector", job["selector"] if job["selector"] != "none" else "lazy",
                   "--model", str(model_path), "--json", "--time-limit", str(TRAIN_LIMIT_S)]
            res = run_cmd(cmd, TRAIN_LIMIT_S + 900)
            model_path.unlink(missing_ok=True)
        else:
            model_path = out / "models" / f"{job['model']}.bpe"
            cmd = [str(binary), "encode", "--model", str(model_path), "--input",
                   str(files[job["dataset"]][1]), "--max-bytes", str(int(job["size_mb"] * MB)),
                   "--encoder", job["encoder"], "--chunk-len", str(job["chunk_len"]), "--json",
                   "--time-limit", str(ENCODE_LIMIT_S)]
            res = run_cmd(cmd, ENCODE_LIMIT_S + 900)
        row = dict(job)
        row.update(res)
        row["key"] = k
        row["parallel_jobs"] = jobs_n
        row["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with lock:
            with open(results_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            finished[0] += 1
            el = time.time() - t_start
            print(f"[{finished[0]}/{len(todo)} {el / 60:6.1f} min] {res['status']:7s} "
                  f"{res.get('wall_s', 0):8.1f}s  {k}", flush=True)
        return row

    pending = list(todo)
    running = {}
    used_mem = 0.0
    with ThreadPoolExecutor(max_workers=jobs_n) as pool:
        while pending or running:
            # Launch while there are free workers and memory headroom.
            launched = True
            while launched and len(running) < jobs_n and pending:
                launched = False
                for i, j in enumerate(pending):
                    m = est_mem_gb(j)
                    if used_mem + m <= mem_budget or not running:
                        fut = pool.submit(execute, j)
                        running[fut] = m
                        used_mem += m
                        pending.pop(i)
                        launched = True
                        break
            done_set, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fut in done_set:
                used_mem -= running.pop(fut)
                fut.result()

    return check_consistency(results_path)


def check_consistency(results_path):
    """Designs that must agree: same training settings -> same fingerprint;
    same encode settings -> same token hash."""
    groups = {}
    for line in results_path.read_text().splitlines():
        row = json.loads(line)
        if row.get("status") != "ok" or row.get("time_limit_hit"):
            continue
        if row["kind"] == "train":
            g = ("train", row["dataset"], row["size_mb"], row["vocab"], row["chunk_len"])
            groups.setdefault(g, set()).add(row["model_fingerprint"])
        else:
            g = ("encode", row["model"], row["dataset"], row["size_mb"], row["chunk_len"])
            groups.setdefault(g, set()).add(row["token_hash"])
    bad = {g: v for g, v in groups.items() if len(v) > 1}
    report = {"groups_checked": len(groups), "mismatches": [list(map(str, g)) for g in bad]}
    (results_path.parent / "consistency.json").write_text(json.dumps(report, indent=2))
    if bad:
        print(f"CONSISTENCY FAILURE in {len(bad)} groups: {list(bad)[:5]}")
        return 1
    print(f"consistency OK: {len(groups)} groups, every design produced identical output")
    return 0


if __name__ == "__main__":
    sys.exit(main())
