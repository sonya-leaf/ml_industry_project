param([string]$Source, [string]$Destination)
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
try {
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3  # Disable document macros.
    $document = $word.Documents.Open([ref]$Source, [ref]$false, [ref]$true, [ref]$false)
    try {
        $document.SaveAs2([ref]$Destination, [ref]12)  # wdFormatXMLDocument
    } finally {
        $document.Close([ref]0)
    }
} finally {
    $word.Quit([ref]0)
}