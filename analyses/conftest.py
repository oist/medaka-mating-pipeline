"""Keep pytest out of ``analyses/``.

The pipeline's CI runs ``pytest -q`` from the repository root without medaka-3d. The
folders here are analysis records that need a medaka-3d checkout
(``medaka3d_checkout.py``); ``medaka3d_changes/tests`` is a record of a medaka-3d test,
not a test of this repository.
"""

collect_ignore_glob = ["*"]
