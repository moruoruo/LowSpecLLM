$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$csc = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) {
    throw "Built-in Windows .NET Framework csc.exe not found at $csc"
}

# Never stop other sessions to replace an in-use executable.
$src = Join-Path $PSScriptRoot 'LowSpecDesktop.cs'
$outExe = Join-Path $projectRoot 'LowSpecLLM-Desktop.exe'
$wpfDir = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\WPF'

& $csc /nologo /codepage:65001 /target:winexe /optimize+ `
    /out:$outExe `
    /r:"$wpfDir\PresentationFramework.dll" `
    /r:"$wpfDir\PresentationCore.dll" `
    /r:"$wpfDir\WindowsBase.dll" `
    /r:"System.Windows.Forms.dll" `
    /r:"System.Xaml.dll" `
    /r:"System.Web.Extensions.dll" `
    $src

if ($LASTEXITCODE -ne 0) {
    throw "WPF desktop compilation failed with exit code $LASTEXITCODE"
}
Write-Output "[LowSpecLLM] Built native Windows launcher: $outExe"
