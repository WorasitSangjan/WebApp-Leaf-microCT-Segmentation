# Launched by start_windows.bat. Sets up and opens the Leaf CT Segmentation App.
# Everything it installs (Python, libraries, models) stays inside the app folder.
$ErrorActionPreference = 'Stop'
$appArguments = $args
$env:PYTHONUTF8 = '1'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')

function Test-AppReady {
    param([string]$Python)
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { return $false }
    $ErrorActionPreference = 'SilentlyContinue'
    & $Python -B -c "import sys; assert sys.version_info >= (3, 10); import gradio, torch, transformers, segmentation_models_pytorch, scipy" *> $null
    return ($LASTEXITCODE -eq 0)
}

function Confirm-AppSetup {
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    [System.Windows.Forms.Application]::EnableVisualStyles()
    $dialog = [System.Windows.Forms.Form]::new()
    try {
        $dialog.Text = 'Set up Leaf CT Segmentation App'
        $dialog.StartPosition = 'CenterScreen'
        $dialog.FormBorderStyle = 'FixedDialog'
        $dialog.MinimizeBox = $false
        $dialog.MaximizeBox = $false
        $dialog.TopMost = $true
        $dialog.AutoScaleMode = 'Dpi'
        $dialog.AutoScaleDimensions = [System.Drawing.SizeF]::new(96, 96)
        $dialog.ClientSize = [System.Drawing.Size]::new(460, 164)

        $message = [System.Windows.Forms.Label]::new()
        $message.Location = [System.Drawing.Point]::new(18, 18)
        $message.Size = [System.Drawing.Size]::new(424, 92)
        $message.Text = ('The Leaf CT Segmentation App needs Python and some libraries before it can open.' +
            "`r`n`r`n" + 'Choose Install to download them into this folder. Setup needs an internet connection and takes a few minutes.')

        $cancel = [System.Windows.Forms.Button]::new()
        $cancel.Text = 'Cancel'
        $cancel.Location = [System.Drawing.Point]::new(262, 116)
        $cancel.Size = [System.Drawing.Size]::new(84, 30)
        $cancel.DialogResult = 'Cancel'

        $install = [System.Windows.Forms.Button]::new()
        $install.Text = 'Install'
        $install.Location = [System.Drawing.Point]::new(358, 116)
        $install.Size = [System.Drawing.Size]::new(84, 30)
        $install.DialogResult = 'OK'

        $dialog.Controls.AddRange(@($message, $cancel, $install))
        $dialog.CancelButton = $cancel
        $dialog.AcceptButton = $install
        $dialog.ActiveControl = $install
        return ($dialog.ShowDialog() -eq 'OK')
    }
    finally {
        $dialog.Dispose()
    }
}

function Invoke-Uv {
    param([string]$Uv)
    & $Uv @args
    if ($LASTEXITCODE -ne 0) { throw "Setup failed during uv $($args[0])." }
}

function Install-App {
    param([string]$Python)
    $appData = Join-Path (Get-Location).Path '.leafct'
    $setupDir = Join-Path $appData ('setup-' + [Guid]::NewGuid())
    $null = New-Item -ItemType Directory -Path $setupDir -Force
    try {
        # Download the official uv installer tool and check it before running it.
        $uvVersion = '0.13.9'
        $uvTarget = 'uv-x86_64-pc-windows-msvc.zip'
        $uvSha256 = 'edd61f7f5728a56cc62455386661860bdfc7bab65872f39b0c25bdcc1d8e1beb'
        $archive = Join-Path $setupDir $uvTarget
        $ProgressPreference = 'SilentlyContinue'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -TimeoutSec 90 -OutFile $archive `
            -Uri "https://github.com/astral-sh/uv/releases/download/$uvVersion/$uvTarget"
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $uvSha256) {
            throw 'The setup download could not be verified. Please open the launcher again to retry.'
        }
        Expand-Archive -LiteralPath $archive -DestinationPath $setupDir
        $uv = Join-Path $setupDir 'uv.exe'
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $appData 'python'
        $env:UV_CACHE_DIR = Join-Path $appData 'uv-cache'
        $env:UV_PYTHON_INSTALL_REGISTRY = '0'
        $env:UV_PYTHON_INSTALL_BIN = '0'

        # Start from a clean environment, so a broken earlier setup is replaced.
        Invoke-Uv $uv venv --no-config --clear --managed-python --python 3.11 .venv
        # NVIDIA GPU found: install the NVIDIA (CUDA) version of PyTorch. Otherwise the CPU version.
        # (Other GPUs, such as Intel or AMD graphics, are not used by the app.)
        $torchBackend = 'cpu'
        if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) { $torchBackend = 'auto' }
        Write-Host "Installing PyTorch for: $(if ($torchBackend -eq 'cpu') { 'CPU' } else { 'NVIDIA GPU' })"
        Invoke-Uv $uv pip install --no-config --torch-backend $torchBackend --python $Python -r requirements.txt
        if (-not (Test-AppReady -Python $Python)) { throw 'Some libraries are missing after setup.' }
    }
    finally {
        Remove-Item -LiteralPath $setupDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

try {
    Write-Host 'Checking the Leaf CT Segmentation App setup on this PC.'
    if (-not ((Test-Path -LiteralPath 'requirements.txt' -PathType Leaf) -and
              (Test-Path -LiteralPath 'app.py' -PathType Leaf))) {
        throw 'Extract all files from the ZIP before opening the launcher.'
    }
    $python = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'
    if (-not (Test-AppReady -Python $python)) {
        if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -and $env:PROCESSOR_ARCHITEW6432 -ne 'AMD64') {
            throw 'Automatic setup needs 64-bit Windows on an Intel or AMD PC. On other computers, use the Google Colab option in the README.'
        }
        if (-not (Confirm-AppSetup)) {
            Write-Host 'Setup canceled. Open start_windows.bat again whenever you are ready.'
            exit 0
        }
        Write-Host 'Setting up. Keep this window open while Python and the libraries are installed.'
        Install-App -Python $python
    }
    Write-Host 'Opening the Leaf CT Segmentation App in your browser.'
    Write-Host 'Keep this window open while you work. Close it to stop the app.'
    $env:LEAFCT_OPEN_BROWSER = '1'
    & $python -B -u app.py @appArguments
    if ($LASTEXITCODE -ne 0) { throw "The app stopped with exit code $LASTEXITCODE." }
    exit 0
}
catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
