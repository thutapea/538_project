# Live demo of the BPE tokenizer (about 5 minutes).
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1            # pauses between steps
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 -NoPause   # runs straight through
# Needs build\bpe.exe (cmake --build build) and data\ (python scripts\prepare_data.py).
param([switch]$NoPause)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$bpe = "build\bpe.exe"
$tmp = Join-Path $env:TEMP "bpe_demo"
New-Item -ItemType Directory -Force $tmp | Out-Null

function Step($title) {
    Write-Host ""
    Write-Host "=== $title ===" -ForegroundColor Cyan
    if (-not $NoPause) { Read-Host "(Enter to run)" | Out-Null }
}
function Show-Json($json, $fields) {
    $r = $json | ConvertFrom-Json
    ($fields | ForEach-Object { "{0} = {1}" -f $_, $r.$_ }) -join "   "
}

Step "1. Tests: unit tests + end-to-end CLI test"
Push-Location build; ctest --output-on-failure; Pop-Location

Step "2. Train on 1 MB of Wikipedia, vocab 5000: full-rescan baseline"
$j = & $bpe train --input data\wiki_train.txt --max-bytes 1000000 --vocab 5000 `
    --trainer rescan --model "$tmp\rescan.bpe" --json
Show-Json $j @("train_ms", "model_fingerprint", "tokens_per_byte")

Step "3. Same corpus, incremental trainer + indexed heap"
$j = & $bpe train --input data\wiki_train.txt --max-bytes 1000000 --vocab 5000 `
    --model "$tmp\wiki.bpe" --json
Show-Json $j @("train_ms", "model_fingerprint", "tokens_per_byte", "heap_ops")
Write-Host "-> same fingerprint = identical model, built far faster" -ForegroundColor Green

Step "4. Inspect the model file (checksum verified on load)"
& $bpe info --model "$tmp\wiki.bpe" | Select-Object -First 12

Step "5. Encode and decode a sentence"
Set-Content -NoNewline -Encoding ascii "$tmp\hi.txt" "Hello world, hello tokenizer!`n"
& $bpe encode --model "$tmp\wiki.bpe" --input "$tmp\hi.txt" --output "$tmp\hi.ids"
Write-Host "token ids: $(Get-Content $tmp\hi.ids)"
& $bpe decode --model "$tmp\wiki.bpe" --input "$tmp\hi.ids" --output "$tmp\hi.out"
Write-Host "decoded:   $(Get-Content $tmp\hi.out)"

Step "5b. How text is split into tokens (type your own lines; empty line to continue)"
& $bpe show --model "$tmp\wiki.bpe" --text "The tokenizer splits unbelievably long words, like antidisestablishmentarianism, into pieces."
if (-not $NoPause) { & $bpe show --model "$tmp\wiki.bpe" }

Step "6. Encode 10 MB of held-out text: naive vs heap encoder"
foreach ($e in "naive", "heap") {
    $j = & $bpe encode --model "$tmp\wiki.bpe" --input data\wiki_heldout.txt --max-bytes 10000000 `
        --encoder $e --format bin --output "$tmp\$e.bin" --json
    Write-Host ("{0,-6} " -f $e) -NoNewline; Show-Json $j @("encode_ms", "mb_per_s", "token_hash")
}
Write-Host "-> same token_hash = identical output" -ForegroundColor Green

Step "7. Lossless round trip of the 10 MB"
& $bpe decode --model "$tmp\wiki.bpe" --input "$tmp\heap.bin" --format bin --output "$tmp\back.txt"
$fs = [IO.File]::OpenRead((Resolve-Path data\wiki_heldout.txt))
$buf = New-Object byte[] 10000000; [void]$fs.Read($buf, 0, $buf.Length); $fs.Close()
$back = [IO.File]::ReadAllBytes("$tmp\back.txt")
$same = ($back.Length -eq $buf.Length) -and [Linq.Enumerable]::SequenceEqual($back, $buf)
Write-Host "decoded bytes identical to original: $same" -ForegroundColor Green

Step "8. Error handling: corrupted model file and bad command line"
$bytes = [IO.File]::ReadAllBytes("$tmp\wiki.bpe"); $bytes[100] = $bytes[100] -bxor 0xFF
[IO.File]::WriteAllBytes("$tmp\bad.bpe", $bytes)
$ErrorActionPreference = "Continue"
& $bpe info --model "$tmp\bad.bpe" 2>&1 | Write-Host; Write-Host "exit code $LASTEXITCODE"
& $bpe encode --model "$tmp\wiki.bpe" 2>&1 | Select-Object -First 1 | Write-Host
Write-Host "exit code $LASTEXITCODE"

Step "9. Results from the full experiment grid"
Write-Host "Open results\RESULTS.md and results\figures\train_time_vs_size.png"
if (-not $NoPause) { Start-Process "results\figures\train_time_vs_size.png" }
