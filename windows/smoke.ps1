# Launch desktop + standalone in an isolated profile, including a repeat launch.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$root = Split-Path $PSScriptRoot -Parent
$profileDir = Join-Path ([IO.Path]::GetTempPath()) ('Vazhe-test-' + [guid]::NewGuid().ToString('N'))
New-Item $profileDir -ItemType Directory | Out-Null
function Find-Label($window, $text) {
    $condition = [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, $text)
    $window.FindFirst([Windows.Automation.TreeScope]::Descendants, $condition)
}
function Test-Vazhe($name) {
    $exe = Join-Path $root ('dist\' + $name)
    $start = [Diagnostics.ProcessStartInfo]::new($exe)
    $start.UseShellExecute = $false
    $start.WorkingDirectory = $profileDir
    $start.EnvironmentVariables['LOCALAPPDATA'] = $profileDir
    $start.EnvironmentVariables['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
    $start.EnvironmentVariables.Remove('PYTHONPATH')
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $proc = [Diagnostics.Process]::Start($start)
    $gui = $null
    try {
        do {
            if ($timer.Elapsed.TotalSeconds -gt 45) { throw 'Window did not open' }
            if ($proc.HasExited -and $proc.ExitCode -ne 0) { throw ('Launcher error: ' + $proc.ExitCode) }
            $gui = Get-Process -Name Vazhe -ErrorAction SilentlyContinue | Where-Object {
                $_.MainWindowTitle -like 'Vazhe - *' -and ($_.Id -eq $proc.Id -or $_.Path.StartsWith($profileDir))
            } | Select-Object -First 1
            if (!$gui) { Start-Sleep -Milliseconds 60 }
        } until ($gui)
        # Hold the process handle while it runs so Get-Process can retrieve
        # the exit code after the window has disappeared.
        $null = $gui.Handle
        $opened = $timer.ElapsedMilliseconds
        $win = [Windows.Automation.AutomationElement]::FromHandle($gui.MainWindowHandle)
        while (!(Find-Label $win 'Live ready')) {
            if ($timer.Elapsed.TotalSeconds -gt 65) { throw 'No Live ready' }
            Start-Sleep -Milliseconds 100
        }
        Write-Host "$name opened: $opened ms; Live ready: $($timer.ElapsedMilliseconds) ms"
        if (!(Find-Label $win 'Say a word or its synonym')) { throw 'Wrong lookup mode' }
        if (Find-Label $win 'Open settings') { throw 'Unexpected setup warning' }
        (Find-Label $win 'Settings').GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
        Start-Sleep -Milliseconds 250
        (Find-Label $win 'Pre-generate all speech').GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
        Start-Sleep -Milliseconds 300
        if (!(Find-Label $win 'Speech cache ready.')) { throw 'Cache coverage failed' }
    } finally {
        if ($gui) {
            $null = $gui.CloseMainWindow()
            if (!$gui.WaitForExit(12000)) { throw 'Window did not close' }
            if ($gui.ExitCode -ne 0) { throw "Exit code: $($gui.ExitCode)" }
        } elseif (!$proc.HasExited) { $null = $proc.CloseMainWindow() }
    }
}
function Assert-Release {
    foreach ($row in (Get-Content (Join-Path $root 'dist\SHA256SUMS.txt'))) {
        $digest, $file = $row -split '  '
        if ((Get-FileHash (Join-Path $root "dist\$file")).Hash -ne $digest) { throw "Modified: $file" }
    }
}
try {
    Assert-Release
    Test-Vazhe 'Vazhe-Standalone.exe'
    $app = Get-ChildItem "$profileDir\Vazhe\runtime\*\Vazhe.exe"
    if (!$app) { throw 'Missing extracted app' }
    Test-Vazhe 'Vazhe-Standalone.exe'
    if ((Get-Item $app.FullName).CreationTimeUtc -ne $app.CreationTimeUtc) { throw 'Unnecessary extraction' }
    Test-Vazhe 'Vazhe\Vazhe.exe'
    Assert-Release
} finally {
    Remove-Item -LiteralPath $profileDir -Force -Recurse
}
