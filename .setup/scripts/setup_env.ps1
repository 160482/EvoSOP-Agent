# EvoSOP-Agent environment setup script (REQUIRES ADMINISTRATOR)
# 1) Enable Windows features (VirtualMachinePlatform + WSL)
# 2) Install WSL 3.0.5 MSI
# 3) Install Docker Desktop (program -> D:\environment\Docker, data -> D:\environment\DockerData)
# All output is transcribed to D:\environment\_downloads\setup_log.txt
$ErrorActionPreference = 'Continue'

# --- Admin self-check: exit with clear message when not elevated ---
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host '[ERROR] This window is NOT elevated. Please re-run inside an ADMIN terminal (right-click Start -> Terminal (Administrator)).' -ForegroundColor Red
    Read-Host 'Press ENTER to exit'
    exit 1
}

Start-Transcript -Path 'D:\environment\_downloads\setup_log.txt' -Force

Write-Host '=== [1/4] Enabling Windows features (VirtualMachinePlatform + WSL) ==='
dism /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
dism /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart

Write-Host '=== [2/4] Installing WSL 3.0.5 MSI ==='
$msiProc = Start-Process -FilePath 'msiexec.exe' `
    -ArgumentList '/i','D:\environment\_downloads\wsl\wsl.3.0.5.0.x64.msi','/qn','/norestart','/l*v','D:\environment\_downloads\wsl_install_log.txt' `
    -Wait -PassThru
Write-Host ("WSL MSI exit code: " + $msiProc.ExitCode)

Write-Host '=== [3/4] Installing Docker Desktop (custom directories) ==='
$dockerProc = Start-Process -FilePath 'D:\environment\_downloads\docker\DockerDesktopInstaller.exe' `
    -ArgumentList 'install','--accept-license','--quiet','--installation-dir=D:\environment\Docker','--wsl-default-data-root=D:\environment\DockerData' `
    -Wait -PassThru
Write-Host ("Docker installer exit code: " + $dockerProc.ExitCode)

Write-Host '=== [4/4] Verifying installation ==='
Write-Host '--- wsl --version ---'
wsl.exe --version 2>&1 | Out-String | Write-Host
Write-Host '--- docker.exe ---'
if (Test-Path 'D:\environment\Docker\resources\bin\docker.exe') {
    & 'D:\environment\Docker\resources\bin\docker.exe' --version
} else {
    Write-Host 'docker.exe NOT found at expected path. Listing install dir:'
    Get-ChildItem 'D:\environment\Docker' -ErrorAction SilentlyContinue | Select-Object Name
}

Write-Host '=== SETUP_DONE ==='
Stop-Transcript
