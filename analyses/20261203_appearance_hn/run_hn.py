"""Run the 60-s per-recording appearance procedure on H_1, H_2, N_1 and N_2.

A copy of ``analyses/20261127_appearance_60s/run_60s.py`` with only the recordings and their
order changed and the per-trio (group encoder) steps removed: in the 60-s study one encoder
per trio changed no recording by more than 0.05 percentage points
(``analyses/20261127_identity_scoring_60s/README.md``, finding 4).

Per recording (``config_prepare.toml`` here): bundle, extract, prepare, train, evaluate, then
the S and G exports. Thread A waits for each recording's chain (built on this PC while this
runs; ``c34.provenance.json`` status ``ok``) and runs bundle, extract and prepare; thread B
trains and evaluates each prepared recording. Exports go to
``<work_dir>/identity_candidates/<rec>/<run id>/{S,G}``. Every step logs to its own file
beside this script; ``run_state.json`` is rewritten after every step. Failures are recorded
and the next recording proceeds; nothing is retried. A rerun skips steps recorded ``ok``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

# medaka-3d is a separate checkout (see analyses/medaka3d_checkout.py); REPO names it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medaka3d_checkout import MEDAKA3D as REPO  # noqa: E402
from medaka3d_checkout import PY, STUDY, require_medaka3d_python  # noqa: E402

require_medaka3d_python()
sys.path.insert(0, str(REPO / "src"))
from medaka3d import load_paths  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNNER = REPO / "analyses/20261031_p11_identity_evaluation/run_appearance_clean.py"
EXPORT = {
    "S": STUDY / "export_identity_s.py",
    "G": STUDY / "export_identity_g.py",
}
STATE = HERE / "run_state.json"
CHAIN_WAIT_S = 300

# The runner snapshots its config by its path relative to the medaka-3d checkout, so the config
# must sit inside that checkout. The upstream checkout stays unmodified: run against a separate
# clone at the same commit (MEDAKA3D_ROOT) and place a byte-identical copy of the registered
# config there.
CONFIG_REGISTERED = HERE / "config_prepare.toml"
if REPO == (HERE.parents[2] / "medaka-3d").resolve():
    raise SystemExit("set MEDAKA3D_ROOT to a separate medaka-3d clone; the upstream checkout stays unmodified")
CONFIG = REPO / "analyses" / HERE.name / "config_prepare.toml"
if CONFIG.is_file():
    if CONFIG.read_bytes() != CONFIG_REGISTERED.read_bytes():
        raise SystemExit(f"{CONFIG} differs from the registered {CONFIG_REGISTERED}")
else:
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_bytes(CONFIG_REGISTERED.read_bytes())

cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
ORDER = ["h11", "n11", "h12", "n12", "h22", "h13", "n13", "h23", "n21", "n22", "h21"]   # chain lanes' order; h21 last (its chain is rerun after the lanes finish)
assert sorted(ORDER) == sorted(cfg["run_ids"])
paths = load_paths()
ROOT = paths.raw_data_dir.parent
STAGING = paths.appearance_staging_dir
EXPORT_ROOT = paths.work_dir / "identity_candidates"

if STATE.is_file():
    state: dict = json.loads(STATE.read_text(encoding="utf-8"))
    state.setdefault("resumed", []).append(time.strftime("%Y-%m-%d %H:%M:%S"))
    state.pop("finished", None)
else:
    state = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "recordings": {}}
lock = threading.Lock()
prepared = {k: threading.Event() for k in ORDER}
prepared_ok: dict[str, bool] = {}
recording_done: dict[str, bool] = {}


def save():
    with lock:
        STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")


def record(key, step, **fields):
    with lock:
        state["recordings"].setdefault(key, {})[step] = fields
    save()


def done(key, step) -> bool:
    with lock:
        return state["recordings"].get(key, {}).get(step, {}).get("status") == "ok"


def run_dir(conf, key) -> Path:
    return STAGING / conf[key]["output"] / conf["run_ids"][key]


def run(key, step, cmd) -> bool:
    log = HERE / f"run_{key}_{step}.log"
    started = time.time()
    record(key, step, status="running", started=time.strftime("%H:%M:%S"), log=str(log))
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        f.write("# " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        rc = subprocess.run(
            [str(c) for c in cmd], cwd=str(REPO), stdout=f, stderr=subprocess.STDOUT
        ).returncode
    record(
        key,
        step,
        status="ok" if rc == 0 else "failed",
        returncode=rc,
        seconds=round(time.time() - started),
        log=str(log),
    )
    return rc == 0


def runner(key, step, config) -> bool:
    if done(key, step):
        return True
    return run(key, step, [PY, RUNNER, step, "--recording", key, "--config", config])


def export(conf, key, cand) -> None:
    with lock:
        prior = state["recordings"].get(key, {}).get(f"export_{cand}", {}).get("status")
    if prior in ("ok", "absent"):
        return
    out = run_dir(conf, key)
    start_s = cfg[key]["warning"]["preparation_seconds"]
    prov = json.loads((out / "appearance_clean_evaluate.provenance.json").read_text())
    entry = prov.get("outputs", {}).get(f"identity_tracks_{cand}")
    if entry is None or not (out / "evaluation" / f"identity_tracks_{cand}.npz").exists():
        record(key, f"export_{cand}", status="absent", note="candidate not produced by evaluate")
        return
    dest = EXPORT_ROOT / conf[key]["experiment"] / conf["run_ids"][key] / cand
    run(
        key,
        f"export_{cand}",
        [PY, EXPORT[cand], "--run", out, "--sha256", entry["sha256"], "--output", dest,
         "--analysis-start-s", start_s],
    )


def wait_for_chain(key) -> bool:
    """Block until the recording's chain provenance reports ``ok``; ``False`` if it failed."""
    if done(key, "chain_wait"):
        return True
    sidecar = ROOT / cfg[key]["chain_dir"] / "c34.provenance.json"
    noted = False
    while True:
        status = None
        if sidecar.is_file():
            try:
                status = json.loads(sidecar.read_text(encoding="utf-8")).get("status")
            except json.JSONDecodeError:
                status = None
        if status in ("ok", "failed"):
            record(key, "chain_wait", status=status, until=time.strftime("%H:%M:%S"))
            return status == "ok"
        if not noted:
            record(key, "chain_wait", status="waiting", since=time.strftime("%H:%M:%S"))
            noted = True
        time.sleep(CHAIN_WAIT_S)


def thread_a():
    for key in ORDER:
        ok = wait_for_chain(key)
        if ok and not done(key, "bundle") and run_dir(cfg, key).exists():
            record(key, "bundle", status="failed", note="run directory already exists")
            ok = False
        for step in ("bundle", "extract", "prepare"):
            if not ok:
                break
            ok = runner(key, step, CONFIG)
        prepared_ok[key] = ok
        prepared[key].set()


def thread_b():
    for key in ORDER:
        prepared[key].wait()
        ok = prepared_ok[key]
        if ok and runner(key, "train", CONFIG) and runner(key, "evaluate", CONFIG):
            export(cfg, key, "S")
            export(cfg, key, "G")
        recording_done[key] = ok


def main():
    if STAGING is None:
        raise SystemExit("appearance_staging_dir is not configured")
    save()
    a = threading.Thread(target=thread_a, name="prepare", daemon=False)
    b = threading.Thread(target=thread_b, name="model", daemon=False)
    a.start()
    b.start()
    a.join()
    b.join()
    with lock:
        state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
