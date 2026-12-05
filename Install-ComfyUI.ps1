[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $ComfyUI
)

$ErrorActionPreference = 'Stop'
$comfyRoot = (Resolve-Path -LiteralPath $ComfyUI).Path
if (-not (Test-Path -LiteralPath (Join-Path $comfyRoot 'main.py') -PathType Leaf)) {
    throw "Select the ComfyUI folder containing main.py: $comfyRoot"
}

$plugin = Join-Path $comfyRoot 'custom_nodes\ComfyUI-Live2D-Layers'
$workflows = Join-Path $comfyRoot 'user\default\workflows'
$inputFolder = Join-Path $comfyRoot 'input'
$exampleFolder = Join-Path $PSScriptRoot 'example_workflows'
New-Item -ItemType Directory -Force -Path $plugin, $workflows, $inputFolder,
    (Join-Path $plugin 'example_workflows'), (Join-Path $plugin 'engine'), (Join-Path $plugin 'web') | Out-Null

foreach ($file in @('__init__.py', 'psd_worker.py', 'layer_adjust.py', 'README.md', 'LICENSE', 'NOTICE.md')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination (Join-Path $plugin $file)
}
foreach ($file in @('run_live2d.py', 'see_through_worker.py', 'tune_layers.py', 'config.json')) {
    $relative = Join-Path 'engine' $file
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $relative) -Destination (Join-Path $plugin $relative)
}
foreach ($file in (Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'web') -File)) {
    Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $plugin ('web\' + $file.Name))
}
foreach ($file in (Get-ChildItem -LiteralPath $exampleFolder -Filter '*.json' -File)) {
    Copy-Item -LiteralPath $file.FullName -Destination (Join-Path $plugin ("example_workflows\" + $file.Name))
    $target = Join-Path $workflows $file.Name
    if (-not (Test-Path -LiteralPath $target)) {
        Copy-Item -LiteralPath $file.FullName -Destination $target
    }
}
Write-Host "Installed: $plugin"
Write-Host "Workflows: $workflows"
