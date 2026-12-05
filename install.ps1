$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$Repo = if ($env:IVONAR_REPO) { $env:IVONAR_REPO } else { 'LuisOezdem/ivonar-inference' }
$Version = if ($env:IVONAR_VERSION) { $env:IVONAR_VERSION } else { 'latest' }
$InstallDir = if ($env:IVONAR_INSTALL_DIR) { $env:IVONAR_INSTALL_DIR } else { Join-Path $env:USERPROFILE '.ivonar\bin' }

$Arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
if ($Arch -ne 'AMD64' -and $Arch -ne 'ARM64') {
    throw "ivonar install: no prebuilt binary for $Arch"
}
$Target = 'x86_64-pc-windows-msvc'
$Asset = "ivonar-$Target.zip"
if ($Version -eq 'latest') {
    $Base = "https://github.com/$Repo/releases/latest/download"
} else {
    $Base = "https://github.com/$Repo/releases/download/$Version"
}

$Temp = Join-Path ([IO.Path]::GetTempPath()) ("ivonar-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $Temp | Out-Null
try {
    Write-Host "Downloading $Asset"
    $Archive = Join-Path $Temp $Asset
    $Sums = Join-Path $Temp 'SHA256SUMS.txt'
    Invoke-WebRequest -UseBasicParsing -Uri "$Base/$Asset" -OutFile $Archive
    Invoke-WebRequest -UseBasicParsing -Uri "$Base/SHA256SUMS.txt" -OutFile $Sums

    $Expected = $null
    foreach ($Line in Get-Content $Sums) {
        $Parts = $Line.Trim() -split '\s+', 2
        if ($Parts.Count -eq 2 -and $Parts[1].TrimStart('*') -eq $Asset) { $Expected = $Parts[0].ToLower() }
    }
    if (-not $Expected) { throw "ivonar install: $Asset is not listed in SHA256SUMS.txt" }
    $Actual = (Get-FileHash -Algorithm SHA256 $Archive).Hash.ToLower()
    if ($Actual -ne $Expected) { throw "ivonar install: checksum mismatch for $Asset (expected $Expected, got $Actual)" }
    Write-Host 'Checksum verified'

    $Unpacked = Join-Path $Temp 'unpacked'
    Expand-Archive -Path $Archive -DestinationPath $Unpacked -Force
    New-Item -ItemType Directory -Force $InstallDir | Out-Null
    $Exe = Join-Path $InstallDir 'ivonar.exe'
    Copy-Item -Force (Join-Path $Unpacked 'ivonar.exe') $Exe
    Write-Host "Installed $Exe"
} finally {
    Remove-Item -Recurse -Force $Temp -ErrorAction SilentlyContinue
}

$UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (-not $UserPath) { $UserPath = '' }
$Entries = $UserPath -split ';' | Where-Object { $_ -ne '' }
if ($Entries -notcontains $InstallDir) {
    [Environment]::SetEnvironmentVariable('Path', (($Entries + $InstallDir) -join ';'), 'User')
    Write-Host "Added $InstallDir to your user PATH (new terminals pick it up)"
}
if (($env:Path -split ';') -notcontains $InstallDir) {
    $env:Path = "$InstallDir;$env:Path"
}

Write-Host 'Downloading Ivonar Mini (about 550 MB)'
& $Exe pull
if ($LASTEXITCODE -ne 0) { Write-Host "The download did not finish; run 'ivonar pull' again later." }

Write-Host 'Starting Ivonar; next time run: ivonar serve'
& $Exe serve @args
