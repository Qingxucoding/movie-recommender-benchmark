$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$bootstrapDir = Join-Path $projectRoot '.bootstrap'
New-Item -ItemType Directory -Path $bootstrapDir -Force | Out-Null
$uvExe = Join-Path $bootstrapDir 'uv.exe'

if (-not (Test-Path -LiteralPath $uvExe)) {
    $metadata = Invoke-RestMethod -Uri 'https://pypi.org/pypi/uv/0.13.10/json'
    $wheel = @($metadata.urls | Where-Object { $_.filename.EndsWith('win_amd64.whl') })
    if ($wheel.Count -ne 1) { throw 'Cannot identify the Windows x64 uv wheel.' }
    $wheelPath = Join-Path $bootstrapDir $wheel[0].filename
    Invoke-WebRequest -Uri $wheel[0].url -OutFile $wheelPath
    $actualHash = (Get-FileHash -LiteralPath $wheelPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $wheel[0].digests.sha256) { throw 'uv wheel hash verification failed.' }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($wheelPath)
    try {
        $entry = @($archive.Entries | Where-Object { $_.FullName.EndsWith('/uv.exe') -or $_.FullName -eq 'uv.exe' })
        if ($entry.Count -ne 1) { throw 'Cannot identify uv.exe inside the wheel.' }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry[0], $uvExe, $false)
    } finally { $archive.Dispose() }
}

$env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot '.runtime'
$env:UV_CACHE_DIR = Join-Path $projectRoot '.cache\uv'
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    & $uvExe venv --python 3.11.18 --managed-python .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $uvExe pip install --python $pythonExe --index-url 'https://download.pytorch.org/whl/cpu' 'torch==2.2.2+cpu'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $uvExe pip install --python $pythonExe -r (Join-Path $projectRoot 'requirements-lock.txt')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $uvExe pip check --python $pythonExe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
