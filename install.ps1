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
    Get-ChildItem -Path $InstallDir -Filter 'ivonar.old-*.exe' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
    try {
        Copy-Item -Force (Join-Path $Unpacked 'ivonar.exe') $Exe
    } catch {
        $Stale = Join-Path $InstallDir ("ivonar.old-" + [Guid]::NewGuid().ToString('N') + ".exe")
        Rename-Item -Path $Exe -NewName (Split-Path $Stale -Leaf)
        Copy-Item -Force (Join-Path $Unpacked 'ivonar.exe') $Exe
        Write-Host 'Ivonar is still running; the new version starts the next time you run it.'
    }
    Write-Host "Installed $Exe"
} finally {
    Remove-Item -Recurse -Force $Temp -ErrorAction SilentlyContinue
}

function Invoke-Quietly {
    param([string]$Program, [string[]]$Arguments)
    $Previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $Output = (& $Program @Arguments 2>&1 | ForEach-Object { "$_" }) -join "`n"
        return @{ Ok = ($LASTEXITCODE -eq 0); Text = $Output }
    } catch {
        return @{ Ok = $false; Text = '' }
    } finally {
        $ErrorActionPreference = $Previous
    }
}

if (Get-Command uv -ErrorAction SilentlyContinue) {
    $Listed = Invoke-Quietly 'uv' @('tool', 'list')
    if ($Listed.Text -match 'ivonar-inference') {
        $null = Invoke-Quietly 'uv' @('tool', 'uninstall', 'ivonar-inference')
        Write-Host 'Removed the old Python version of Ivonar (uv)'
    }
}
foreach ($Python in @('py', 'python', 'python3')) {
    if (Get-Command $Python -ErrorAction SilentlyContinue) {
        $Shown = Invoke-Quietly $Python @('-m', 'pip', 'show', 'ivonar-inference')
        if ($Shown.Ok -and $Shown.Text -match 'ivonar-inference') {
            $null = Invoke-Quietly $Python @('-m', 'pip', 'uninstall', '-y', 'ivonar-inference')
            Write-Host "Removed the old Python version of Ivonar ($Python)"
        }
    }
}

$Same = { param($Entry) $Entry.TrimEnd('\') -ieq $InstallDir.TrimEnd('\') }
$UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (-not $UserPath) { $UserPath = '' }
$Entries = @($UserPath -split ';' | Where-Object { $_ -ne '' -and -not (& $Same $_) })
[Environment]::SetEnvironmentVariable('Path', ((@($InstallDir) + $Entries) -join ';'), 'User')
$env:Path = (@($InstallDir) + @($env:Path -split ';' | Where-Object { $_ -ne '' -and -not (& $Same $_) })) -join ';'

$Found = Get-Command ivonar -ErrorAction SilentlyContinue | Select-Object -First 1
if ($Found -and $Found.Source -and ($Found.Source -ine $Exe)) {
    Write-Host "Warning: 'ivonar' currently starts $($Found.Source), not this installation."
    Write-Host "Remove or rename that file; until then start Ivonar with: & '$Exe' serve"
}

Write-Host 'Downloading Ivonar Mini (about 550 MB)'
& $Exe pull
if ($LASTEXITCODE -ne 0) { Write-Host "The download did not finish; run 'ivonar pull' again later." }

Write-Host 'Starting Ivonar; next time run: ivonar serve'
& $Exe serve @args
