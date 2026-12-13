"""A quick save keeps every frame on its own experiment and view.

The bug (sleap-io 0.7): the quick save wrote each frame's video number from
the embedded dataset it was read from, but the video list in first-use
order. Once every moment of one experiment had been visited, the numbering
disagreed and frames were saved under other experiments' videos (450 of 450
on contact1 after 15 edited moments). This edits every moment of the first
experiment plus one more, quick-saves, reloads, and checks each saved frame
against the seed by (experiment, frame, view) and by its points.

argv: annotator.py seed.pkg.slp bundle_dir out_dir
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ANNOTATOR = Path(sys.argv[1])
SEED = Path(sys.argv[2])
BUNDLE = Path(sys.argv[3])
OUT = Path(sys.argv[4])
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(ANNOTATOR.parent))

import numpy as np  # noqa: E402
import sleap_io as sio  # noqa: E402

import pyqt_multiview_annotator as A  # noqa: E402
from annotator_helpers import Calibration  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
out = OUT / "quicksave_keys.pkg.slp"
for p in OUT.glob("quicksave_keys*"):
    p.unlink()

labels = sio.load_slp(str(SEED))
A.set_node_names([n.name for n in labels.skeletons[0].nodes])
cal = Calibration(str(BUNDLE / "calibration"), backend="auto")
groups = A.build_groups(labels)
keys = A.filter_groups(groups, min_views=1)
QtCore, QtGui, QtWidgets = A._qt()
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
win = A.MultiviewWindow(labels=labels, cal=cal, group_keys=keys, groups_src=groups,
                        medaka_data_dir=BUNDLE / "data" / "videos", out_path=out)

failures = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  - ' + detail) if detail else ''}")
    if not ok:
        failures.append(name)


first_exp = keys[0][0]
n_edit = min(len(keys), sum(1 for k in keys if k[0] == first_exp) + 1)
print(f"1. edit moments 1-{n_edit} (all of {first_exp} and one more), then quick save")
edited = {}
for gi in range(n_edit):
    win.cur_idx = gi
    win._render_current()
    for fk in win.cur_group.fish:
        v = next((v for v in A.VIEWS if fk.node(A.MOUTH).get(v) is not None), None)
        if v is not None:
            xy = fk.node(A.MOUTH)[v]
            fk.node(A.MOUTH)[v] = (xy[0] + 3.0, xy[1])
            edited[(keys[gi][0], keys[gi][1], v)] = (xy[0] + 3.0, xy[1])
            break
win.cur_idx = n_edit
win._render_current()
win._do_save(out_path=out, embed=False)


def index(lab):
    d = {}
    for lf in lab.labeled_frames:
        sp = A._video_source_path(lf.video)
        d[(A.experiment_from_video(sp), int(lf.frame_idx), A.classify_view(sp))] = lf
    return d


def pts(lf):
    return sorted(np.round(np.nan_to_num(i.numpy(), nan=-1), 2).tobytes() for i in lf.instances)


seed = index(sio.load_slp(str(SEED)))
saved = index(sio.load_slp(str(out)))
print("2. reload and compare with the seed")
check("every saved frame has a (experiment, frame, view) of the seed",
      all(k in seed for k in saved), f"{sum(k not in seed for k in saved)} of {len(saved)} not")
edited_keys = {(k[0], k[1]) for k in edited}
same = sum(1 for k, lf in saved.items() if (k[0], k[1]) not in edited_keys and k in seed
           and pts(lf) == pts(seed[k]))
unedited = sum(1 for k in saved if (k[0], k[1]) not in edited_keys)
check("unedited frames are identical to the seed", same == unedited, f"{same} / {unedited}")
found = sum(1 for k, xy in edited.items() if k in saved
            and any(np.allclose(i.numpy()[0], xy) for i in saved[k].instances))
check("every edit is under its own key", found == len(edited), f"{found} / {len(edited)}")

print("3. resume from the quick save shows the edits on the right moments")
merged = A._merge_resume_labels(sio.load_slp(str(SEED)), sio.load_slp(str(out)))
m = index(merged)
found = sum(1 for k, xy in edited.items() if k in m
            and any(np.allclose(i.numpy()[0], xy) for i in m[k].instances))
check("resume finds every edit", found == len(edited), f"{found} / {len(edited)}")
check("resume adds no extra frames", len(merged.labeled_frames) == len(sio.load_slp(str(SEED)).labeled_frames))

print(f"\n{len(failures)} failure(s)" + (f": {failures}" if failures else ""))
sys.exit(1 if failures else 0)
