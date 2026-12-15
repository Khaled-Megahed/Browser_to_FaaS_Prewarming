param(
    [string]$HtmlPath = (Join-Path $PSScriptRoot "project_proposal.html"),
    [string]$PdfPath  = (Join-Path $PSScriptRoot "project_proposal.pdf")
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $HtmlPath)) {
    throw "Source HTML not found: $HtmlPath"
}

$candidates = @(
    "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "C:\Program Files\Google\Chrome\Application\chrome.exe",
    "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"
)

$browser = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $browser) {
    throw "No headless Chromium/Edge executable found on this host."
}

$resolvedHtml = (Resolve-Path $HtmlPath).Path
$fileUri = [System.Uri]::new($resolvedHtml).AbsoluteUri
$outDir = Split-Path -Parent $PdfPath
if (-not (Test-Path $outDir)) {
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}
$resolvedPdf = [System.IO.Path]::GetFullPath($PdfPath)

$tempProfile = Join-Path ([System.IO.Path]::GetTempPath()) ("edge_pdf_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tempProfile | Out-Null

try {
    $args = @(
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--no-pdf-header-footer",
        "--user-data-dir=$tempProfile",
        "--print-to-pdf=$resolvedPdf",
        $fileUri
    )
    $proc = Start-Process -FilePath $browser -ArgumentList $args -Wait -PassThru -NoNewWindow
    if ($proc.ExitCode -ne 0) {
        throw "Browser exited with code $($proc.ExitCode)"
    }
    if (-not (Test-Path $resolvedPdf) -or ((Get-Item $resolvedPdf).Length -eq 0)) {
        throw "PDF was not generated or is empty: $resolvedPdf"
    }
    Write-Output ("Compiled PDF: {0} ({1} bytes)" -f $resolvedPdf, (Get-Item $resolvedPdf).Length)
}
finally {
    if (Test-Path $tempProfile) {
        Remove-Item -Recurse -Force $tempProfile -ErrorAction SilentlyContinue
    }
}
