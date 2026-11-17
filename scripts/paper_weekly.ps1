# Weekly paper-trading run for the ETF momentum book (called by Windows Task Scheduler).
# Appends the command's output to paper/etf_momentum/runs.log. Places no real orders.
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logDir = Join-Path $repo "paper\etf_momentum"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir "runs.log"
$ErrorActionPreference = "Continue"
"`n===== run started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') =====" | Out-File $log -Append -Encoding utf8
$out = & uv run qrp paper -c config/etf_momentum.yaml --capital 100000 2>&1 | ForEach-Object { "$_" }
$code = $LASTEXITCODE
$out | Out-File $log -Append -Encoding utf8
"===== exit code $code =====" | Out-File $log -Append -Encoding utf8
exit $code
