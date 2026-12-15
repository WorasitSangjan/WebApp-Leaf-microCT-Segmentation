@echo off
setlocal DisableDelayedExpansion
rem Double-click to set up and open the Leaf CT Segmentation App.
rem The execution policy flag applies only to this PowerShell process.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -Sta -ExecutionPolicy Bypass -File "%~dp0launcher\start_windows.ps1" %*
if errorlevel 1 (
  echo.
  echo The Leaf CT Segmentation App could not start. You can retry by opening this file again.
  pause
  exit /b 1
)
