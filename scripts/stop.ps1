$ErrorActionPreference = "SilentlyContinue"

$Root = Split-Path -Parent $PSScriptRoot
$Runtime = Join-Path $Root ".runtime"
$PidFile = Join-Path $Runtime "server.pid"
$Url = "http://127.0.0.1:8000"

function Show-Message([string]$Text, [int]$Icon = 64) {
    try {
        $ws = New-Object -ComObject WScript.Shell
        $ws.Popup($Text, 8, "RetroGraph 智能客服", $Icon) | Out-Null
    } catch { }
}

$Stopped = $false
if (Test-Path -LiteralPath $PidFile) {
    $ServerPid = (Get-Content -LiteralPath $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($ServerPid -and ($ServerPid -as [int])) {
        $Process = Get-Process -Id ([int]$ServerPid) -ErrorAction SilentlyContinue
        if ($Process) {
            Stop-Process -Id $Process.Id -Force
            $Stopped = $true
        }
    }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
}

if (-not $Stopped) {
    try {
        $Health = Invoke-RestMethod -Uri "$Url/api/health" -TimeoutSec 2
        if ($Health.app -eq "RetroGraph") {
            Show-Message "检测到服务仍在运行，但缺少 PID 记录。`n请关闭之前启动的终端，或重启电脑后再试。" 48
            exit 1
        }
    } catch { }
}

if ($Stopped) {
    Show-Message "RetroGraph 智能客服已停止。"
} else {
    Show-Message "当前没有检测到由一键启动器启动的服务。"
}
