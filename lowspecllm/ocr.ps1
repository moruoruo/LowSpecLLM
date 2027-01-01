# Windows PowerShell 5.1. The parent supplies a private temporary file, never a script from a document.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$methods = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1
}
$asTask = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation' + [char]96 + '1' } | Select-Object -First 1
$action = $methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' } | Select-Object -First 1
function Wait-WinRTResult($Operation, [Type]$ReturnType) {
    $task = $asTask.MakeGenericMethod($ReturnType).Invoke($null, @($Operation))
    return $task.GetAwaiter().GetResult()
}
function Read-PageText($Stream) {
    $Stream.Seek(0)
    $decoder = Wait-WinRTResult ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($Stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    if ($decoder.PixelWidth -gt 4096 -or $decoder.PixelHeight -gt 4096) { throw 'Image dimensions exceed 4096.' }
    $bitmap = Wait-WinRTResult ($decoder.GetSoftwareBitmapAsync([Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8, [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied)) ([Windows.Graphics.Imaging.SoftwareBitmap])
    try {
        $result = Wait-WinRTResult ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        return (($result.Lines | ForEach-Object { $_.Text }) -join [Environment]::NewLine)
    } finally { $bitmap.Dispose() }
}

$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) { throw 'No Windows OCR language installed.' }
$file = Wait-WinRTResult ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:LOWSPEC_DOC_FILE)) ([Windows.Storage.StorageFile])
if ($file.FileType -eq '.pdf') {
    $pdf = Wait-WinRTResult ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
    if ($pdf.PageCount -gt 120) { throw 'PDF exceeds 120 pages.' }
    for ($i=0; $i -lt $pdf.PageCount; $i++) {
        $page = $pdf.GetPage($i)
        $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
        try {
            $opts = [Windows.Data.Pdf.PdfPageRenderOptions]::new()
            $scale = [Math]::Min(2.0, 2400.0 / [Math]::Max($page.Size.Width, $page.Size.Height))
            $opts.DestinationWidth = [uint32][Math]::Max(1.0, $page.Size.Width * $scale)
            $opts.DestinationHeight = [uint32][Math]::Max(1.0, $page.Size.Height * $scale)
            $null = $action.Invoke($null, @($page.RenderToStreamAsync($stream,$opts))).GetAwaiter().GetResult()
            $text = Read-PageText $stream
            Write-Output ('[Page ' + ($i+1) + ']')
            Write-Output $text
        } finally { $stream.Dispose(); $page.Dispose() }
    }
} else {
    $reader = Wait-WinRTResult ($file.OpenReadAsync()) ([Windows.Storage.Streams.IRandomAccessStreamWithContentType])
    try { Read-PageText $reader } finally { $reader.Dispose() }
}
