# Provision a 3-node ESP32-S3 mesh, one board at a time.
# Credentials are asked at run time and are never stored in this file.
#
#   .\reprovision-all.ps1 -Ssid MyHotspot
#   .\reprovision-all.ps1 -Ssid MyHotspot -Ports COM7,COM8,COM9
param(
    [Parameter(Mandatory)] [string] $Ssid,
    [string]   $TargetIp = "192.168.137.1",
    [int]      $Channel  = 6,
    [int]      $EdgeTier = 0,   # 0 = raw CSI, needed for room calibration
    [string[]] $Ports    = @("COM5", "COM3", "COM6")
)

$secure = Read-Host "Password for $Ssid" -AsSecureString
$password = [System.Net.NetworkCredential]::new("", $secure).Password

Set-Location $PSScriptRoot

for ($i = 0; $i -lt $Ports.Count; $i++) {
    Read-Host "Plug in node $($i + 1) on $($Ports[$i]), then press Enter"
    python provision.py --port $Ports[$i] --ssid $Ssid --password $password `
        --target-ip $TargetIp --target-port 5005 --node-id ($i + 1) `
        --channel $Channel --tdm-slot $i --tdm-total $Ports.Count --edge-tier $EdgeTier
    if ($LASTEXITCODE -ne 0) { throw "Provisioning node $($i + 1) failed" }
}

Write-Host "All $($Ports.Count) nodes provisioned for $Ssid -> ${TargetIp}:5005"
