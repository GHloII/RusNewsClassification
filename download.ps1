param([ValidateSet('qwen','e5','data')][string]$Target)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$base = 'https://huggingface.co'
switch ($Target) {
    'qwen' {
        $repository = "$base/Qwen/Qwen3-1.7B/resolve/main"
        $files = @('config.json','generation_config.json','merges.txt','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','vocab.json','model-00001-of-00002.safetensors','model-00002-of-00002.safetensors')
    }
    'e5' {
        $repository = "$base/intfloat/multilingual-e5-small/resolve/main"
        $files = @('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','sentencepiece.bpe.model','model.safetensors')
    }
    'data' {
        $repository = "$base/datasets/data-silence/rus_news_classifier/resolve/main"
        $files = @('data/train-00000-of-00001.parquet','data/test-00000-of-00001.parquet')
    }
}
$destination = Join-Path $PSScriptRoot "downloads/$Target"
New-Item -ItemType Directory -Force $destination | Out-Null
foreach ($file in $files) {
    $name = Split-Path $file -Leaf
    $path = Join-Path $destination $name
    if (Test-Path -LiteralPath $path) { continue }
    Write-Output "Downloading $Target/$name"
    $partial = "$path.partial"
    & curl.exe -L -f -sS --retry 4 --retry-delay 2 --connect-timeout 30 -C - -o $partial "$repository/$file`?download=true"
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $repository/$file" }
    Move-Item -LiteralPath $partial -Destination $path
    Write-Output "$name`: $((Get-Item -LiteralPath $path).Length) bytes"
}
