param(
  [string]$Instance = "cs321m",
  [string]$Zone = "us-west4-a",
  [string]$RemoteDir = "/home/yikun/personality-benchmark"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

$Targets = @(
  "data/raw/personas",
  "data/raw/transcripts",
  "data/raw/judgments",
  "data/processed/rbq_scores",
  "results",
  "reports",
  "logs",
  "project.md"
)

foreach ($Target in $Targets) {
  $RemotePath = "$RemoteDir/$Target"
  $Exists = gcloud compute ssh $Instance --zone $Zone --command "test -e $RemotePath && echo yes || echo no"
  if (($Exists | Select-Object -Last 1).Trim() -ne "yes") {
    Write-Host "Skipping missing remote path: $RemotePath"
    continue
  }

  $LocalPath = Join-Path $Root $Target
  $LocalParent = Split-Path -Parent $LocalPath
  if ($LocalParent) {
    New-Item -ItemType Directory -Force -Path $LocalParent | Out-Null
  }
  gcloud compute scp --recurse --zone $Zone "${Instance}:${RemotePath}" $LocalParent
}

Write-Host "Artifacts synced from ${Instance}:${RemoteDir} to $Root"
