@echo off
rem For developers: runs Atlas straight from this folder (needs Python 3.10+ with numpy and pillow).
rem Everyone else should use the installer from the Releases page.
title DownBad Atlas (source)
cd /d "%~dp0"
set "PY="
py -3 -c "import numpy, PIL" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import numpy, PIL" >nul 2>nul && set "PY=python"
if not defined PY goto notready
%PY% -m atlas
pause
exit /b 0
:notready
echo Python with numpy and pillow is needed. Install Python, then run:  py -3 -m pip install numpy pillow
pause
exit /b 1
