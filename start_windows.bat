@echo off
setlocal DisableDelayedExpansion
rem Double-click to set up and open the Leaf CT Segmentation App.
rem The execution policy flag applies only to this PowerShell process.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -Sta -ExecutionPolicy Bypass -File "%~dp0launcher\start_windows.ps1" %*
set "code=%errorlevel%"
rem Any non-zero code (including negative crash codes) keeps the window open so the message can be read.
if not "%code%"=="0" (
  echo.
  echo The Leaf CT Segmentation App stopped unexpectedly ^(code %code%^).
  echo Please send a screenshot of this window to the developers. You can retry by opening this file again.
  pause
  exit /b 1
)
