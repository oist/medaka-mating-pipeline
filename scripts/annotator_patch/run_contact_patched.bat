@echo off
REM ===================================================================
REM  Contact-scene labelling with the contact patch: independent zoom/pan per
REM  view, safe Ctrl+S quick save, Space / 1-9 hide markers (display only),
REM  a drag grabs the nearest point, patch keys in the Help panel.
REM  The original annotator files are not modified; everything else is original.
REM
REM  Usage:  run_contact_patched.bat contact1 1
REM          run_contact_patched.bat contact2 1
REM
REM  Same seed, same edits file and same resume as run_contact_batch.bat,
REM  so it continues from the last Ctrl+S / autosave.
REM ===================================================================
setlocal
set "VIRTUAL_ENV="
set "SET=%~1"
set "BATCH=%~2"
if "%SET%"=="" set "SET=contact1"
if "%BATCH%"=="" set "BATCH=1"

set "ANNOTATOR=%USERPROFILE%\medaka_annotator_3node"
if not "%MEDAKA_ANNOTATOR%"=="" set "ANNOTATOR=%MEDAKA_ANNOTATOR%"
set "ROOT=D:\medaka_contact_labelling\SLEAP_labelling_contact"
if not "%MEDAKA_CONTACT_ROOT%"=="" set "ROOT=%MEDAKA_CONTACT_ROOT%"
set "PATCH=%~dp0contact_annotator_patch.py"

set "SEED="
for %%F in ("%ROOT%\%SET%\final\%SET%_batch0%BATCH%_n*.pkg.slp") do set "SEED=%%~fF"
set "OUTDIR=%USERPROFILE%\medaka_%SET%_edits"
set "OUT=%OUTDIR%\%SET%_batch0%BATCH%_edits.pkg.slp"

echo.
echo %SET% batch %BATCH%  (contact patch)
echo   annotator: %ANNOTATOR%
echo   seed     : %SEED%
echo   edits    : %OUT%
echo.
if "%SEED%"=="" (echo ERROR: no seed under %ROOT%\%SET%\final & pause & exit /b 1)
if not exist "%ANNOTATOR%\.venv\Scripts\python.exe" (echo ERROR: annotator environment missing in %ANNOTATOR% & pause & exit /b 1)
if not exist "%OUTDIR%" mkdir "%OUTDIR%"

echo Ctrl+S quick save       Ctrl+Shift+S full save -- send the _full file back
echo.
cd /d "%ANNOTATOR%"
"%ANNOTATOR%\.venv\Scripts\python.exe" "%PATCH%" --annotator "%ANNOTATOR%" -- --in "%SEED%" --out "%OUT%" --paths-config paths.local.toml --calibration-backend auto --min-views 1
if errorlevel 1 (echo. & echo The annotator exited with an error - see above. & pause & exit /b 1)
endlocal
