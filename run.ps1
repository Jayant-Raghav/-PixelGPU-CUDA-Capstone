
$ErrorActionPreference = "Stop"

$filters = @("grayscale", "brightness", "contrast", "blur", "sobel")

New-Item -ItemType Directory -Force -Path "results/logs" | Out-Null

foreach ($filter in $filters) {
    Write-Host "`nRunning $filter filter..." -ForegroundColor Cyan

    python main.py `
        --input_dir data/input `
        --output_dir results/images `
        --filter $filter `
        --mode both `
        --benchmark_file "results/benchmark_$filter.csv" |
        Tee-Object -FilePath "results/logs/$filter.log"

    if ($LASTEXITCODE -ne 0) {
        throw "Execution failed for $filter"
    }
}

Write-Host "`nAll filters completed successfully!" -ForegroundColor Green
