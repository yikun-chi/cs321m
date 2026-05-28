param(
  [string]$Instance = "cs321m",
  [string]$Zone = "us-west4-a",
  [string]$RemoteDir = "/home/yikun/personality-benchmark",
  [switch]$IncludeSecrets
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

gcloud compute ssh $Instance --zone $Zone --command "mkdir -p $RemoteDir"

$Items = @(
  "config",
  "data/instruments",
  "prompts",
  "src",
  "tests",
  "scripts",
  "pixi.toml",
  "pyproject.toml",
  "project.md",
  ".gitignore"
)

foreach ($Item in $Items) {
  $LocalPath = Join-Path $Root $Item
  if (Test-Path $LocalPath) {
    $RemoteParent = Split-Path -Parent $Item
    $RemoteDestination = "$RemoteDir/"
    if ($RemoteParent) {
      $RemoteParent = $RemoteParent -replace "\\", "/"
      gcloud compute ssh $Instance --zone $Zone --command "mkdir -p $RemoteDir/$RemoteParent"
      $RemoteDestination = "$RemoteDir/$RemoteParent/"
    }
    gcloud compute scp --recurse --zone $Zone $LocalPath "${Instance}:${RemoteDestination}"
  }
}

if ($IncludeSecrets) {
  $SecretPath = Join-Path $Root "environment.txt"
  if (Test-Path $SecretPath) {
    gcloud compute scp --zone $Zone $SecretPath "${Instance}:${RemoteDir}/environment.txt"
    Write-Host "Copied environment.txt to ${Instance}:${RemoteDir}"
  }
}

Write-Host "Project pushed to ${Instance}:${RemoteDir}"
