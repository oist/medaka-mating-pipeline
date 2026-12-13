@echo off
REM Re-run the checks on the 3-node annotator and the seed.
REM Run from a local copy of this bundle, after run_pectoral_3node.bat has
REM installed dependencies at least once.

setlocal
cd /d "%~dp0"
set "VIRTUAL_ENV="

set "SEED_RUN=Z:\StephensU\medaka\annotations\sleap_pectoral_seed\pectoral-seed-20260804T103622JST-3d5f46b7c830"
set "SEED=%SEED_RUN%\final\pectoral_seed_139_r8train_v1.pkg.slp"

REM Note the trailing dot on the bundle path. "%~dp0" ends in a backslash, and
REM a backslash immediately before a closing quote escapes that quote on
REM Windows - which silently merges this argument with the next one. The dot
REM keeps the path a valid directory while ending on a non-backslash.
set "BUNDLE=%~dp0."

if not exist ".venv\Scripts\python.exe" (
    echo Dependencies are not installed yet. Run run_pectoral_3node.bat first.
    pause
    exit /b 1
)

if not exist "%SEED%" (
    echo Cannot reach the seed at %SEED%
    echo Is the bucket share mounted as Z: on this PC?
    pause
    exit /b 1
)

echo === headless checks ===
uv run python "tests\test_3node_annotator.py" "pyqt_multiview_annotator.py" "%SEED%" "%BUNDLE%"
if errorlevel 1 goto :failed

echo.
echo === offscreen GUI checks ===
uv run python "tests\test_3node_gui.py" "pyqt_multiview_annotator.py" "%SEED%" "%BUNDLE%" "%TEMP%\pectoral_gui_test.pkg.slp"
if errorlevel 1 goto :failed

echo.
echo === zoom / pan checks (each view on its own) ===
uv run python "tests\test_zoom.py" "pyqt_multiview_annotator.py" "%SEED%" "%BUNDLE%"
if errorlevel 1 goto :failed

echo.
echo === dragging points, Space / 1-9 hiding (the 2026-12-09 drag-pans-the-view path) ===
uv run python "tests\test_point_drag.py" "pyqt_multiview_annotator.py" "%SEED%" "%BUNDLE%"
if errorlevel 1 goto :failed

echo.
echo === F re-pairing, per-view swap, Ctrl+Z (the 2026-12-08 lost-instance path) ===
uv run python "tests\test_f_rematch.py" "pyqt_multiview_annotator.py" "%SEED%" "%BUNDLE%"
if errorlevel 1 goto :failed

echo.
echo === quick-save safety (the 2026-08-10 data-loss path) ===
uv run python "tests\test_quicksave_safety.py" "pyqt_multiview_annotator.py" "%SEED%" "%BUNDLE%" "%TEMP%\quicksave_safety"
if errorlevel 1 goto :failed

echo.
echo === quick save keeps every frame on its own experiment (the 2026-12-07 shifted-save path) ===
uv run python "tests\test_quicksave_keys.py" "pyqt_multiview_annotator.py" "%SEED%" "%BUNDLE%" "%TEMP%\quicksave_keys"
if errorlevel 1 goto :failed

echo.
echo All checks passed.
pause
endlocal
exit /b 0

:failed
echo.
echo CHECKS FAILED - see above.
pause
endlocal
exit /b 1
