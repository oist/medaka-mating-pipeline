"""Run the K_1/P_1 six-recording appearance procedure with a 60-s preparation exclusion.

All five first trials (K_1, P_1, E_1, G_1, O_1), configurations in this folder; the
driver is ``analyses/20261125_local_appearance_rerun/run_rerun.py`` with only the
recording order changed.

The steps and their order are those of the six-recording study's phases 2 and 3
(``analyses/20261108_six_recording_identity/README.md``, "Commands"):

* per recording (``config_prepare.toml``): bundle, extract, prepare, train,
  evaluate, then the S and G exports;
* per group (``config_group.toml``): bundle and prepare of each recording
  (reusing the crops above), ``train_group_encoder.py --group``, evaluate of
  each recording, then the S and G exports.

Thread A waits for each recording's chain (built on this PC while this runs;
``c34.provenance.json`` status ``ok``) and runs bundle, extract and prepare.
Thread B trains and evaluates each prepared recording and, when all three
recordings of a trio are done, runs that trio's group steps. Exports go to
``<work_dir>/identity_candidates/<rec>/<run id>/{S,G}``. Every step logs to its
own file beside this script; ``run_state.json`` is rewritten after every step.
Failures are recorded and the next recording proceeds; nothing is retried.

Resuming (attempt 2, 2026-11-28): if ``run_state.json`` exists it is read and
every step recorded ``ok`` is skipped; a step recorded otherwise runs again
(its old log is in ``attempt1_logs/``). The exports pass the recording's own
``preparation_seconds`` as ``--analysis-start-s``. P_1_1 runs under the key
``p11v``: the runner reserves ``p11`` for the original Registration 1--3
inputs of P-1-1, which are not on this PC.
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
GROUP_TRAIN = STUDY / "train_group_encoder.py"  # this repository's copy of the study
EXPORT = {
    "S": STUDY / "export_identity_s.py",
    "G": STUDY / "export_identity_g.py",
}
CONFIG = HERE / "config_prepare.toml"
GROUP_CONFIG = HERE / "config_group.toml"
STATE = HERE / "run_state.json"
CHAIN_WAIT_S = 300

cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
gcfg = tomllib.loads(GROUP_CONFIG.read_text(encoding="utf-8"))
ORDER = ["e11", "e12", "e13", "g11", "g12", "g13", "o11", "o12", "o13",
         "k11", "k12", "k13", "p11v", "p12", "p13"]
assert sorted(ORDER) == sorted(cfg["run_ids"])
GROUP_OF = {key[2:]: group for group, keys in gcfg["groups"].items() for key in keys}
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
    member = key[2:] if conf is gcfg else key
    start_s = cfg[member]["warning"]["preparation_seconds"]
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


def group_steps(group):
    keys = gcfg["groups"][group]
    for gkey in keys:
        if not done(gkey, "bundle") and run_dir(gcfg, gkey).exists():
            record(gkey, "bundle", status="failed", note="run directory already exists")
            return
        for step in ("bundle", "prepare"):
            if not runner(gkey, step, GROUP_CONFIG):
                return
    if not done(group, "train_group") and not run(
        group, "train_group", [PY, GROUP_TRAIN, "--group", group, "--config", GROUP_CONFIG]
    ):
        return
    for gkey in keys:
        if runner(gkey, "evaluate", GROUP_CONFIG):
            export(gcfg, gkey, "S")
            export(gcfg, gkey, "G")


def thread_b():
    for key in ORDER:
        prepared[key].wait()
        ok = prepared_ok[key]
        if ok and runner(key, "train", CONFIG) and runner(key, "evaluate", CONFIG):
            export(cfg, key, "S")
            export(cfg, key, "G")
        recording_done[key] = ok  # crops prepared: usable by the group encoder
        group = GROUP_OF[key]
        members = [g[2:] for g in gcfg["groups"][group]]
        if all(m in recording_done for m in members):
            if all(recording_done[m] for m in members):
                group_steps(group)
            else:
                record(group, "train_group", status="skipped", note="a recording was not prepared")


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
