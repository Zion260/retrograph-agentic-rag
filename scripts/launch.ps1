param(
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Runtime = Join-Path $Root ".runtime"
$OutLog = Join-Path $Runtime "server.out.log"
$ErrLog = Join-Path $Runtime "server.err.log"
$PidFile = Join-Path $Runtime "server.pid"
$Url = "http://127.0.0.1:8000"
$HealthUrl = "$Url/api/health"

function Show-Message([string]$Text, [int]$Icon = 64) {
    try {
        $ws = New-Object -ComObject WScript.Shell
        $ws.Popup($Text, 12, "RetroGraph 智能客服", $Icon) | Out-Null
    } catch {
        # If COM is unavailable, the hidden launcher simply exits.
    }
}

function Test-App {
    try {
        $health = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
        return ($health.status -eq "ok" -and $health.app -eq "RetroGraph")
    } catch {
        return $false
    }
}

if (Test-App) {
    if (-not $NoOpen) {
        Start-Process $Url
    }
    exit 0
}

if (-not (Test-Path -LiteralPath $Python)) {
    $MissingMessage = @(
        "没有找到运行环境："
        $Python
        ""
        "请确认 .venv 文件夹存在，或按 README 重新安装依赖。"
    ) -join "`n"
    Show-Message $MissingMessage 16
    exit 1
}

New-Item -ItemType Directory -Force -Path $Runtime | Out-Null

# If a stale server process is recorded, leave it alone; the health check above
# is the source of truth.  A new process will fail fast if port 8000 is occupied.
$Arguments = @(
    "-m", "uvicorn", "retrograph.app:app",
    "--host", "127.0.0.1",
    "--port", "8000"
)

try {
    $Process = Start-Process `
        -FilePath $Python `
        -ArgumentList $Arguments `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput $OutLog `
        -RedirectStandardError $ErrLog `
        -PassThru
    Set-Content -LiteralPath $PidFile -Value $Process.Id -Encoding ascii
} catch {
    Show-Message "启动失败：`n$($_.Exception.Message)`n`n日志：$ErrLog" 16
    exit 1
}

# Wait for the FastAPI lifespan (database + retrieval index) to finish.
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 500
    if (Test-App) {
        if (-not $NoOpen) {
            Start-Process $Url
        }
        exit 0
    }
    if ($Process.HasExited) {
        break
    }
}

$FailureMessage = @(
    "服务启动失败或超时。"
    ""
    "日志：$ErrLog"
    ""
    "可以尝试手动运行："
    "$Python -m uvicorn retrograph.app:app --host 127.0.0.1 --port 8000"
) -join "`n"
Show-Message $FailureMessage 16
exit 1
