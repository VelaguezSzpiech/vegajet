# SPDX-License-Identifier: AGPL-3.0-only
# VJ-310 owner-only Windows qualification. No remote control, driver changes or uploads.
# Run locally on Radeon VII / Radeon Pro VII after a native Vulkan engine exists.
# The current Linux/dlopen correctness slice is NOT that native engine.
#
# Required private JSON evidence from real end-to-end runs, not test_vk_dense:
# KfdRecord/VulkanRecord: backend (kfd/vulkan), model_sha256, plan_sha256,
#   tokens (129 integer IDs), decode_tok_s (positive number), platform (linux/windows).
# SoakRecord: duration_seconds >=600, tdr_count=0, page_fault_count=0,
#   token_parity=true, started_utc, ended_utc (ISO timestamps).
# Use identical model/plan and deterministic sampling, TP=1, twenty measured repeats.
# Missing engine/evidence stays pending (77); no synthetic data may qualify hardware.
[CmdletBinding()]
param(
    [string]$DenseOracle = 'build-vk/test_vk_dense.exe',
    [string]$KfdRecord,
    [string]$VulkanRecord,
    [string]$SoakRecord,
    [string]$OutDir = 'rig-results/VJ-310-windows',
    [switch]$ValidateRecordsOnly
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
function Read-Record([string]$Path) {
    if (-not $Path -or -not (Test-Path -LiteralPath $Path -PathType Leaf)) { throw 'Missing private qualification record' }
    return Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
}
function Is-Number($Value) {
    return ($Value -is [int] -or $Value -is [long] -or $Value -is [double] -or $Value -is [decimal]) -and
        -not [double]::IsInfinity([double]$Value) -and -not [double]::IsNaN([double]$Value)
}
function Check-Records {
    $k = Read-Record $KfdRecord
    $v = Read-Record $VulkanRecord
    $s = Read-Record $SoakRecord
    if ($k.backend -cne 'kfd' -or $v.backend -cne 'vulkan' -or
        $k.platform -cne 'linux' -or $v.platform -cne 'windows') { throw 'Backend/platform mismatch' }
    foreach ($field in @('model_sha256', 'plan_sha256')) {
        if ($k.$field -cnotmatch '^[0-9a-f]{64}$' -or $k.$field -cne $v.$field) { throw 'Model/plan identity mismatch' }
    }
    if (@($k.tokens).Count -ne 129 -or @($v.tokens).Count -ne 129) { throw 'Require 129 reference token IDs' }
    for ($i = 0; $i -lt 129; $i++) {
        if ($k.tokens[$i] -isnot [long] -and $k.tokens[$i] -isnot [int]) { throw 'Token ID must be an integer' }
        if ($v.tokens[$i] -isnot [long] -and $v.tokens[$i] -isnot [int]) { throw 'Token ID must be an integer' }
        if ($k.tokens[$i] -lt 0 -or $k.tokens[$i] -ne $v.tokens[$i]) { throw 'Token parity mismatch' }
    }
    foreach ($rate in @($k.decode_tok_s, $v.decode_tok_s)) {
        if (-not (Is-Number $rate) -or -not ($rate -gt 0)) { throw 'Invalid decode rate' }
    }
    $ratio = [double]$v.decode_tok_s / [double]$k.decode_tok_s
    if ($ratio -lt 0.5) { throw 'Vulkan decode below 50 percent of KFD' }
    if (-not (Is-Number $s.duration_seconds) -or -not (Is-Number $s.tdr_count) -or
        -not (Is-Number $s.page_fault_count) -or $s.duration_seconds -lt 600 -or $s.tdr_count -ne 0 -or $s.page_fault_count -ne 0 -or
        $s.token_parity -isnot [bool] -or -not $s.token_parity) { throw 'Soak failed or incomplete' }
    $start = [DateTimeOffset]::Parse($s.started_utc)
    $end = [DateTimeOffset]::Parse($s.ended_utc)
    if (($end - $start).TotalSeconds -lt $s.duration_seconds -or $end -gt [DateTimeOffset]::UtcNow) { throw 'Invalid soak interval' }
    return @{ ratio = $ratio; started = $start; ended = $end }
}
try {
    if ($ValidateRecordsOnly) {
        $checked = Check-Records
        Write-Output "VJ-310 records valid, ratio=$($checked.ratio); NOT hardware qualification"
        exit 0
    }
    if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
        Write-Output 'SKIP hw:radeon-vii-windows: run this script locally on Windows'
        exit 77
    }
    if (Test-Path -LiteralPath $OutDir) { throw 'Output directory exists; preserve earlier evidence' }
    $null = New-Item -ItemType Directory -Path $OutDir
    $gpu = @(Get-CimInstance Win32_VideoController)
    if ($gpu.Count -ne 1 -or $gpu[0].Name -notmatch '\bRadeon\b.*\bVII\b') { throw 'Select exactly one Radeon VII/Pro VII device for qualification' }
    # Capture raw caps privately: may contain identifiers; never commit/upload without review.
    $caps = & vulkaninfo 2>&1
    if ($LASTEXITCODE -ne 0) { throw 'vulkaninfo failed; no usable Windows ICD' }
    $caps | Set-Content -LiteralPath (Join-Path $OutDir 'vulkaninfo.private.txt')
    if (-not (Test-Path -LiteralPath $DenseOracle -PathType Leaf) -or
        -not $KfdRecord -or -not $VulkanRecord -or -not $SoakRecord) {
        Write-Output 'SKIP hw:radeon-vii-windows: native engine/oracle and real e2e/soak records still required'
        exit 77
    }
    & $DenseOracle
    if ($LASTEXITCODE -ne 0) { throw 'Dense Vulkan oracle failed or skipped; cannot qualify' }
    $checked = Check-Records
    # Fail closed if the Windows display driver reset during the recorded soak.
    $events = @(Get-WinEvent -FilterHashtable @{ LogName='System'; StartTime=$checked.started.LocalDateTime; EndTime=$checked.ended.LocalDateTime } |
        Where-Object { $_.Id -eq 4101 -or $_.Message -match 'TDR|page fault|display driver.*stopped responding' })
    if ($events.Count) { throw 'Driver fault/reset in soak interval' }
    @{ task='VJ-310'; status='candidate-needs-owner-review'; device=$gpu[0].Name;
       driver_version=$gpu[0].DriverVersion; integer_dot_product=([string]($caps -join "`n") -match 'VK_KHR_shader_integer_dot_product');
       decode_ratio=$checked.ratio; parity_tokens=129; soak_seconds=600;
       note='Review private caps, timings, tokens and Windows logs before declaring support' } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutDir 'qualification.json')
    Write-Output 'VJ-310 candidate evidence recorded; hardware support still requires owner review'
} catch {
    Write-Error $_
    exit 1
}
