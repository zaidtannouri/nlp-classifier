
param(
    [string]$DefaultConfig = "configs/kaggle_config.yaml",
    [string]$ExperimentConfig,
    [string]$TrainingScript = "train.py",
    [int]$NProcPerNode = 2,
    [string]$MachineShape = "NvidiaTeslaT4",
    [int]$PollIntervalSeconds = 30,
    [int]$TimeoutMinutes = 600,
    [int]$UploadVerificationTimeoutMinutes = 10
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ProjectName = Split-Path $ProjectRoot -Leaf

$ProjectSlug = (
    $ProjectName.ToLower() -replace '[^a-z0-9]+', '-'
).Trim('-')

$EnvFile = Join-Path $ProjectRoot ".env"

$TempRoot = Join-Path $env:TEMP "$ProjectSlug-kaggle"
$DatasetDir = Join-Path $TempRoot "source"
$KernelDir = Join-Path $TempRoot "kernel"

# ============================================================
# 2. VALIDATE PROJECT
# ============================================================

if ($PollIntervalSeconds -lt 5) {
    throw "PollIntervalSeconds must be at least 5."
}

if (
    $TimeoutMinutes -lt 1 -or
    $UploadVerificationTimeoutMinutes -lt 1
) {
    throw "Timeout values must be greater than zero."
}

if ($NProcPerNode -lt 1) {
    throw "NProcPerNode must be at least 1."
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv was not found. Install uv first."
}

$RequiredFiles = @(
    ".env"
    "pyproject.toml"
    "uv.lock"
    $TrainingScript
    "kaggle_train.py"
    $DefaultConfig
)

if ($ExperimentConfig) {
    $RequiredFiles += $ExperimentConfig
}

foreach ($File in $RequiredFiles) {
    $Path = Join-Path $ProjectRoot $File

    if (-not (Test-Path $Path -PathType Leaf)) {
        throw "Required file not found: $File"
    }
}

if ((Get-Item $EnvFile).Length -eq 0) {
    throw ".env is empty."
}

# ============================================================
# 3. LOAD KAGGLE CREDENTIALS
# ============================================================

function Import-DotEnvValue {
    param(
        [string]$Path,
        [string]$Name
    )

    foreach ($Line in Get-Content $Path) {
        $Line = $Line.Trim()

        if (-not $Line -or $Line.StartsWith("#")) {
            continue
        }

        $Line = $Line -replace "^export\s+", ""
        $Parts = $Line -split "=", 2

        if ($Parts.Count -ne 2) {
            continue
        }

        if ($Parts[0].Trim() -eq $Name) {
            $Value = $Parts[1].Trim()

            if (
                ($Value.StartsWith('"') -and $Value.EndsWith('"')) -or
                ($Value.StartsWith("'") -and $Value.EndsWith("'"))
            ) {
                $Value = $Value.Substring(1, $Value.Length - 2)
            }

            return $Value
        }
    }

    return $null
}

if ([string]::IsNullOrWhiteSpace($env:KAGGLE_API_TOKEN)) {
    $env:KAGGLE_API_TOKEN = Import-DotEnvValue `
        -Path $EnvFile `
        -Name "KAGGLE_API_TOKEN"
}

if ([string]::IsNullOrWhiteSpace($env:KAGGLE_API_TOKEN)) {
    throw "KAGGLE_API_TOKEN was not found."
}

Write-Host "Kaggle credentials loaded."

# ============================================================
# 4. GENERAL HELPERS
# ============================================================

function Invoke-Kaggle {
    param(
        [Parameter(Mandatory)]
        [string[]]$Arguments
    )

    $PreviousPreference = $ErrorActionPreference

    try {
        $ErrorActionPreference = "Continue"

        $Output = & uv run `
            --project $ProjectRoot `
            --no-sync `
            python -m kaggle @Arguments 2>&1

        $ExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $PreviousPreference
    }

    $OutputText = $Output -join "`n"

    if ($ExitCode -ne 0) {
        throw "Kaggle command failed (exit code $ExitCode):`n$OutputText"
    }

    return $OutputText
}

function Get-KaggleUsername {
    if (-not [string]::IsNullOrWhiteSpace($env:KAGGLE_USERNAME)) {
        return $env:KAGGLE_USERNAME.Trim()
    }

    $FromEnvFile = Import-DotEnvValue `
        -Path $EnvFile `
        -Name "KAGGLE_USERNAME"

    if (-not [string]::IsNullOrWhiteSpace($FromEnvFile)) {
        return $FromEnvFile.Trim()
    }

    $ConfigView = Invoke-Kaggle -Arguments @(
        "config"
        "view"
    )

    if ($ConfigView -match '(?m)username:\s*(\S+)') {
        return $Matches[1]
    }

    throw "Could not determine Kaggle username. Set KAGGLE_USERNAME in .env."
}

# ============================================================
# 5. READ MERGED CONFIGURATION
# ============================================================

function Get-DeploymentInfo {
    $HelperPath = Join-Path $TempRoot "read_config.py"

    $HelperCode = @'
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

from nlp_classifier.configs import load_config


default_path = Path(sys.argv[1])
experiment_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

config = load_config(
    default_path=default_path,
    experiment_path=experiment_path,
)


def select_container(path):
    value = OmegaConf.select(config, path)

    if value is None:
        return None

    return OmegaConf.to_container(value, resolve=True)


def required_string(value, description):
    if value is None or not str(value).strip():
        raise ValueError(f"Missing {description} in configuration.")

    return str(value).strip()


def process_source(source, description, datasets, competitions, local_paths):
    if not isinstance(source, dict):
        raise ValueError(f"{description} must be a configuration mapping.")

    provider = str(source.get("provider", "")).lower().strip()

    if provider == "local":
        path = required_string(
            source.get("path"),
            f"{description}.path",
        )

        local_paths.append(path)
        return

    if provider != "kaggle":
        raise ValueError(
            f"Unsupported provider '{provider}' in {description}. "
            "Supported providers: local, kaggle."
        )

    resource = str(source.get("resource", "")).lower().strip()

    resource_id = required_string(
        source.get("id"),
        f"{description}.id",
    )

    if resource == "dataset":
        datasets.append(resource_id)

    elif resource == "competition":
        competitions.append(resource_id)

    else:
        raise ValueError(
            f"Unsupported resource '{resource}' in {description}. "
            "Supported resources: dataset, competition."
        )


# ------------------------------------------------------------
# Experiment information
# ------------------------------------------------------------

experiment_name = OmegaConf.select(config, "experiment.name")

if not experiment_name:
    model_name = OmegaConf.select(config, "model.name")

    if model_name:
        experiment_name = str(model_name).replace("/", "--")

if not experiment_name:
    experiment_name = "experiment"

artifacts_dir = (
    OmegaConf.select(config, "artifacts.directory") or "outputs"
)


# ------------------------------------------------------------
# Data sources
# ------------------------------------------------------------

main = select_container("data.main")

if not isinstance(main, dict):
    raise ValueError("data.main must be configured.")

dataset_sources = []
competition_sources = []
local_paths = []

process_source(
    main,
    "data.main",
    dataset_sources,
    competition_sources,
    local_paths,
)


# ------------------------------------------------------------
# External data sources
# ------------------------------------------------------------

external = select_container("data.external")

if external and external.get("enabled", False):
    sources = external.get("sources") or []

    for index, source in enumerate(sources):
        process_source(
            source,
            f"data.external.sources[{index}]",
            dataset_sources,
            competition_sources,
            local_paths,
        )


# ------------------------------------------------------------
# Remove duplicate sources while preserving order
# ------------------------------------------------------------

dataset_sources = list(dict.fromkeys(dataset_sources))
competition_sources = list(dict.fromkeys(competition_sources))
local_paths = list(dict.fromkeys(local_paths))


print(json.dumps({
    "experiment": str(experiment_name),
    "artifacts": str(artifacts_dir),
    "dataset_sources": dataset_sources,
    "competition_sources": competition_sources,
    "local_paths": local_paths,
}))
'@

    [System.IO.File]::WriteAllText(
        $HelperPath,
        $HelperCode,
        [System.Text.UTF8Encoding]::new($false)
    )

    $HelperArgs = @($DefaultConfig)

    if ($ExperimentConfig) {
        $HelperArgs += $ExperimentConfig
    }

    $PreviousPreference = $ErrorActionPreference

    Push-Location $ProjectRoot

    try {
        $ErrorActionPreference = "Continue"

        $Output = & uv run `
            --project $ProjectRoot `
            --no-sync `
            python $HelperPath @HelperArgs 2>&1

        $ExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $PreviousPreference
        Pop-Location
    }

    $OutputText = $Output -join "`n"

    if ($ExitCode -ne 0) {
        throw "Could not read deployment configuration:`n$OutputText"
    }

    $JsonLine = ($OutputText -split "`n") |
        Where-Object {
            $_.Trim().StartsWith("{")
        } |
        Select-Object -Last 1

    if (-not $JsonLine) {
        throw "Could not parse deployment configuration:`n$OutputText"
    }

    try {
        return $JsonLine | ConvertFrom-Json
    }
    catch {
        throw "Invalid JSON returned by configuration helper: $_"
    }
}

# ============================================================
# 6. REMOTE DATASET INFORMATION
# ============================================================

function Get-RemoteDatasetInfo {
    param(
        [Parameter(Mandatory)]
        [string]$DatasetId
    )

    $Csv = Invoke-Kaggle -Arguments @(
        "datasets"
        "files"
        $DatasetId
        "--csv"
        "--page-size"
        "200"
    )

    $Rows = $Csv | ConvertFrom-Csv

    $ManifestRow = $Rows |
        Where-Object {
            $_.name -eq "deployment-manifest.json"
        } |
        Select-Object -First 1

    if ($null -eq $ManifestRow) {
        return $null
    }

    return [PSCustomObject]@{
        Size = [long]$ManifestRow.size
        CreationDate = [string]$ManifestRow.creationDate
    }
}

# ============================================================
# 7. DERIVED NAMES AND CONFIGURATION
# ============================================================

if (Test-Path $TempRoot) {
    Remove-Item $TempRoot -Recurse -Force
}

New-Item -ItemType Directory -Path $TempRoot -Force | Out-Null

$KaggleUsername = Get-KaggleUsername
$DeploymentInfo = Get-DeploymentInfo

$ExperimentName = [string]$DeploymentInfo.experiment
$ArtifactsDirectory = [string]$DeploymentInfo.artifacts

$DatasetSourcesFromConfig = @($DeploymentInfo.dataset_sources)
$CompetitionSources = @($DeploymentInfo.competition_sources)
$LocalDataPaths = @($DeploymentInfo.local_paths)

$DatasetSourcesFromConfig = @(
    $DatasetSourcesFromConfig |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
)

$CompetitionSources = @(
    $CompetitionSources |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
)

$LocalDataPaths = @(
    $LocalDataPaths |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
)

$InvalidChars = [System.IO.Path]::GetInvalidFileNameChars() -join ""

$SafeExperimentName = $ExperimentName -replace `
    "[$([regex]::Escape($InvalidChars))]", "_"

$KernelSlug = "$ProjectSlug-training"
$DatasetSlug = "$ProjectSlug-source"

$KernelId = "$KaggleUsername/$KernelSlug"
$DatasetId = "$KaggleUsername/$DatasetSlug"

Write-Host "`nDeployment configuration:"
Write-Host "Kaggle user:       $KaggleUsername"
Write-Host "Experiment:        $ExperimentName"
Write-Host "Kernel:            $KernelId"
Write-Host "Source dataset:    $DatasetId"
Write-Host "External datasets: $($DatasetSourcesFromConfig.Count)"
Write-Host "Competitions:      $($CompetitionSources.Count)"
Write-Host "Local paths:       $($LocalDataPaths.Count)"

# ============================================================
# 8. PREPARE SOURCE DATASET
# ============================================================

Write-Host "`nPreparing source dataset..."

New-Item -ItemType Directory -Path $DatasetDir -Force | Out-Null

# ------------------------------------------------------------
# Collect project files
# ------------------------------------------------------------

$Files = @()

if (Get-Command git -ErrorAction SilentlyContinue) {
    $GitFiles = @(
        & git -C $ProjectRoot ls-files --cached --others --exclude-standard
    )

    if ($LASTEXITCODE -eq 0) {
        $Files = $GitFiles
    }
}

if ($Files.Count -eq 0) {
    $Files = @(
        Get-ChildItem $ProjectRoot -File -Recurse -Force |
            ForEach-Object {
                $_.FullName.Substring($ProjectRoot.Length + 1)
            }
    )
}

# Never include .env or other secret files.
$SelfRelativePath = $PSCommandPath.Substring($ProjectRoot.Length + 1)

foreach ($File in $Files) {
    $RelativePath = $File.Replace("/", "\")

    if (
        $RelativePath -match '(^|\\)(\.git|\.venv|outputs|__pycache__|\.pytest_cache|\.ruff_cache|\.mypy_cache|node_modules)(\\|$)' -or
        $RelativePath -match '(^|\\)\.env($|\.)' -or
        $RelativePath -match '^data\\raw(\\|$)' -or
        $RelativePath -eq "kaggle_train.py" -or
        $RelativePath -eq "kernel-metadata.json" -or
        $RelativePath -ieq $SelfRelativePath
    ) {
        continue
    }

    $Source = Join-Path $ProjectRoot $RelativePath

    if (-not (Test-Path $Source -PathType Leaf)) {
        continue
    }

    $Destination = Join-Path $DatasetDir $RelativePath
    $Parent = Split-Path $Destination -Parent

    New-Item -ItemType Directory -Path $Parent -Force | Out-Null

    Copy-Item $Source $Destination -Force
}

Write-Host "Project files staged."

# ------------------------------------------------------------
# Copy explicitly configured local data paths.
# ------------------------------------------------------------

foreach ($ConfiguredPath in $LocalDataPaths) {
    $ResolvedPath = if ([System.IO.Path]::IsPathRooted($ConfiguredPath)) {
        [System.IO.Path]::GetFullPath($ConfiguredPath)
    }
    else {
        [System.IO.Path]::GetFullPath(
            (Join-Path $ProjectRoot $ConfiguredPath)
        )
    }

    if (-not (Test-Path $ResolvedPath)) {
        throw "Configured local data path does not exist: $ConfiguredPath"
    }

    $RootPrefix = $ProjectRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar

    if (
        -not $ResolvedPath.StartsWith(
            $RootPrefix,
            [System.StringComparison]::OrdinalIgnoreCase
        )
    ) {
        throw "Local data path must be inside the project directory: $ConfiguredPath"
    }

    $RelativePath = $ResolvedPath.Substring($RootPrefix.Length)
    $Destination = Join-Path $DatasetDir $RelativePath

    $DestinationParent = Split-Path $Destination -Parent

    New-Item -ItemType Directory -Path $DestinationParent -Force | Out-Null

    if (Test-Path $ResolvedPath -PathType Container) {
        New-Item -ItemType Directory -Path $Destination -Force | Out-Null

        Get-ChildItem $ResolvedPath -Force |
            Copy-Item -Destination $Destination -Recurse -Force
    }
    else {
        Copy-Item $ResolvedPath $Destination -Force
    }

    Write-Host "Staged local data: $ConfiguredPath"
}

# ------------------------------------------------------------
# Confirm .env was NOT staged.
# ------------------------------------------------------------

if (Test-Path (Join-Path $DatasetDir ".env")) {
    throw ".env must not be uploaded to Kaggle."
}

Write-Host "Source dataset prepared."
Write-Host "Local secrets excluded."

# ============================================================
# 9. TRAINING SETTINGS
# ============================================================

$TrainArgs = @(
    "--default"
    $DefaultConfig
)

if ($ExperimentConfig) {
    $TrainArgs += @(
        "--experiment"
        $ExperimentConfig
    )
}

$Settings = [ordered]@{
    train_args = $TrainArgs
    training_script = $TrainingScript
    nproc_per_node = $NProcPerNode
    artifacts_dir = $ArtifactsDirectory
    experiment_name = $ExperimentName
}

[System.IO.File]::WriteAllText(
    (Join-Path $DatasetDir "kaggle_train_args.json"),
    ($Settings | ConvertTo-Json -Depth 5),
    [System.Text.UTF8Encoding]::new($false)
)

# ============================================================
# 10. DEPLOYMENT MANIFEST
# ============================================================

$DeploymentId = [guid]::NewGuid().ToString()

$Manifest = [ordered]@{
    project = $ProjectSlug
    experiment = $ExperimentName
    deployment_id = $DeploymentId
    created_at = (Get-Date).ToUniversalTime().ToString("o")
    dataset_sources = $DatasetSourcesFromConfig
    competition_sources = $CompetitionSources
    local_data_paths = $LocalDataPaths
}

$ManifestPath = Join-Path $DatasetDir "deployment-manifest.json"

[System.IO.File]::WriteAllText(
    $ManifestPath,
    ($Manifest | ConvertTo-Json -Depth 10),
    [System.Text.UTF8Encoding]::new($false)
)

$ExpectedManifestSize = (Get-Item $ManifestPath).Length

# ============================================================
# 11. DATASET METADATA
# ============================================================

$DatasetMetadata = [ordered]@{
    title = $DatasetSlug
    id = $DatasetId
    licenses = @(
        @{ name = "other" }
    )
    description = "Private source files for the Kaggle training kernel."
}

[System.IO.File]::WriteAllText(
    (Join-Path $DatasetDir "dataset-metadata.json"),
    ($DatasetMetadata | ConvertTo-Json -Depth 5),
    [System.Text.UTF8Encoding]::new($false)
)

# ============================================================
# 12. UPLOAD SOURCE DATASET
# ============================================================

Write-Host "`nChecking existing Kaggle dataset..."

$PreviousDatasetInfo = $null
$DatasetExists = $false

try {
    $PreviousDatasetInfo = Get-RemoteDatasetInfo -DatasetId $DatasetId
    $DatasetExists = $true
}
catch {
    Write-Host "Could not find an existing dataset. It will be created."
}

if ($DatasetExists) {
    Write-Host "Existing dataset found."
    Write-Host "Uploading a new dataset version..."

    $UploadMessage = "Source update $(Get-Date -Format 'yyyy-MM-dd_HH-mm-ss')"

    Invoke-Kaggle -Arguments @(
        "datasets"
        "version"
        "--path"
        $DatasetDir
        "--message"
        $UploadMessage
        "--dir-mode"
        "tar"
        "--keep-tabular"
    ) | Write-Host
}
else {
    Write-Host "Creating private source dataset..."

    Invoke-Kaggle -Arguments @(
        "datasets"
        "create"
        "--path"
        $DatasetDir
        "--dir-mode"
        "tar"
        "--keep-tabular"
    ) | Write-Host
}

# ============================================================
# 13. VERIFY REMOTE DATASET
# ============================================================

Write-Host "`nVerifying uploaded dataset..."

$UploadDeadline = (Get-Date).AddMinutes(
    $UploadVerificationTimeoutMinutes
)

$RemoteDatasetVerified = $false

while ((Get-Date) -lt $UploadDeadline) {
    try {
        $RemoteDatasetInfo = Get-RemoteDatasetInfo -DatasetId $DatasetId

        if ($RemoteDatasetInfo) {
            $CorrectSize = (
                $RemoteDatasetInfo.Size -eq $ExpectedManifestSize
            )

            $NewVersion = (
                $null -eq $PreviousDatasetInfo -or
                $RemoteDatasetInfo.CreationDate -ne $PreviousDatasetInfo.CreationDate
            )

            if ($CorrectSize -and $NewVersion) {
                $RemoteDatasetVerified = $true
                break
            }
        }
    }
    catch {
        Write-Warning "Remote dataset is not ready: $_"
    }

    Start-Sleep -Seconds 10
}

if (-not $RemoteDatasetVerified) {
    throw "Remote dataset verification failed. Kernel will not be pushed."
}

Write-Host "Remote dataset verification passed."

# ============================================================
# 14. PREPARE KERNEL METADATA
# ============================================================

Write-Host "`nPreparing Kaggle kernel..."

New-Item -ItemType Directory -Path $KernelDir -Force | Out-Null

Copy-Item `
    (Join-Path $ProjectRoot "kaggle_train.py") `
    $KernelDir

# Always attach the project source dataset.
$AttachedDatasetSources = [System.Collections.Generic.List[string]]::new()

$AttachedDatasetSources.Add($DatasetId)

foreach ($SourceId in $DatasetSourcesFromConfig) {
    if (-not $AttachedDatasetSources.Contains($SourceId)) {
        $AttachedDatasetSources.Add($SourceId)
    }
}

$AttachedCompetitionSources = [System.Collections.Generic.List[string]]::new()

foreach ($CompetitionId in $CompetitionSources) {
    if (-not $AttachedCompetitionSources.Contains($CompetitionId)) {
        $AttachedCompetitionSources.Add($CompetitionId)
    }
}

$KernelMetadata = [ordered]@{
    id = $KernelId
    title = $KernelSlug
    code_file = "kaggle_train.py"
    language = "python"
    kernel_type = "script"
    is_private = $true
    enable_gpu = $true
    enable_tpu = $false
    enable_internet = $true
    dataset_sources = @($AttachedDatasetSources.ToArray())
    competition_sources = @($AttachedCompetitionSources.ToArray())
    kernel_sources = @()
    model_sources = @()
    machine_shape = $MachineShape
}

$MetadataPath = Join-Path $KernelDir "kernel-metadata.json"

[System.IO.File]::WriteAllText(
    $MetadataPath,
    ($KernelMetadata | ConvertTo-Json -Depth 10),
    [System.Text.UTF8Encoding]::new($false)
)

Write-Host "`nKaggle attachments:"
Write-Host "Datasets:"

foreach ($SourceId in $AttachedDatasetSources) {
    Write-Host "  - $SourceId"
}

Write-Host "Competitions:"

foreach ($CompetitionId in $AttachedCompetitionSources) {
    Write-Host "  - $CompetitionId"
}

# ============================================================
# 15. OUTPUT DIRECTORIES
# ============================================================

$ExperimentDir = Join-Path $ProjectRoot "outputs/kaggle/$SafeExperimentName"
$LogDir = Join-Path $ExperimentDir "kaggle_run"

New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

# ============================================================
# 16. PUSH KERNEL
# ============================================================

Write-Host "`nPushing Kaggle kernel..."

Invoke-Kaggle -Arguments @(
    "kernels"
    "push"
    "--path"
    $KernelDir
) | Write-Host

# ============================================================
# 17. MONITOR TRAINING
# ============================================================

Write-Host "`nWaiting for Kaggle training..."

$Deadline = (Get-Date).AddMinutes($TimeoutMinutes)
$Succeeded = $false
$Status = ""

while ((Get-Date) -lt $Deadline) {
    try {
        $Status = (
            Invoke-Kaggle -Arguments @(
                "kernels"
                "status"
                $KernelId
            )
        ).Trim()
    }
    catch {
        Write-Warning "Could not read kernel status: $_"
        Start-Sleep -Seconds $PollIntervalSeconds
        continue
    }

    Write-Host "Status: $Status"

    if ($Status -match '\bCOMPLETE\b') {
        $Succeeded = $true
        break
    }

    if ($Status -match 'ERROR|CANCEL') {
        break
    }

    Start-Sleep -Seconds $PollIntervalSeconds
}

if (-not $Succeeded -and (Get-Date) -ge $Deadline) {
    $Status = "TIMED OUT: $Status"
}

# ============================================================
# 18. SAVE STATUS, LOGS AND ARTIFACTS
# ============================================================

$Status | Set-Content (Join-Path $LogDir "status.txt")

Write-Host "`nDownloading kernel logs..."

try {
    $KernelLogs = Invoke-Kaggle -Arguments @(
        "kernels"
        "logs"
        $KernelId
    )

    $KernelLogs | Set-Content (Join-Path $LogDir "kernel.log")

    Write-Host "Kernel logs saved."
}
catch {
    Write-Warning "Could not download kernel logs: $_"
}

Write-Host "`nDownloading kernel artifacts..."

try {
    Invoke-Kaggle -Arguments @(
        "kernels"
        "output"
        $KernelId
        "--path"
        $ExperimentDir
        "--force"
    ) | Write-Host

    Write-Host "Kernel artifacts downloaded."
}
catch {
    Write-Warning "Could not download kernel artifacts: $_"
}

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

Write-Host "`n============================================================"
Write-Host "KAGGLE DEPLOYMENT SUMMARY"
Write-Host "============================================================"

Write-Host "Experiment:       $ExperimentName"
Write-Host "Kernel:           $KernelId"
Write-Host "Source dataset:   $DatasetId"
Write-Host "Deployment ID:    $DeploymentId"
Write-Host "Datasets attached: $($AttachedDatasetSources.Count)"
Write-Host "Competitions:     $($AttachedCompetitionSources.Count)"
Write-Host "Local paths:      $($LocalDataPaths.Count)"
Write-Host "Status:           $Status"
Write-Host "Results:          $ExperimentDir"
Write-Host "Logs:             $LogDir"

Write-Host "============================================================"

if (-not $Succeeded) {
    throw "Kaggle training did not complete successfully. Check: $LogDir"
}

Write-Host "`nTraining completed successfully."
