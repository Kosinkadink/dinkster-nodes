# Runs the seven Windows-failing cases in one dinkster-nodes checkout with its locked environment.
# Usage: seven_cases_on_tree.ps1 <checkout directory> <label>
param([Parameter(Mandatory)][string]$Tree, [Parameter(Mandatory)][string]$Label)
$ErrorActionPreference = 'Continue'
$out = Join-Path $PSScriptRoot "seven-cases\$Label"
New-Item -ItemType Directory -Force -Path $out | Out-Null
Push-Location $Tree
try {
    git rev-parse HEAD | Set-Content (Join-Path $out 'head.txt')
    git status --short | Set-Content (Join-Path $out 'status.txt')
    uv lock --check *> (Join-Path $out 'lock_check.txt')
    "lock_check_exit=$LASTEXITCODE" | Add-Content (Join-Path $out 'lock_check.txt')
    uv pip freeze --python .venv\Scripts\python.exe 2>$null | Set-Content (Join-Path $out 'freeze.txt')
    (Get-FileHash uv.lock -Algorithm SHA256).Hash.ToLower() | Set-Content (Join-Path $out 'uv_lock_sha256.txt')
    $env:CUDA_VISIBLE_DEVICES = ''
    $env:DINKSTER_ACCELERATOR = 'cpu'
    try {
        uv run --no-sync python -c "import sys, platform, torch, numpy, PIL; print('python', sys.version.split()[0]); print('platform', platform.platform()); print('torch', torch.__version__); print('numpy', numpy.__version__); print('pillow', PIL.__version__); print('cpu', platform.processor()); print('threads', torch.get_num_threads())" *> (Join-Path $out 'runtime.txt')
        uv run --no-sync pytest -q --timeout=180 -p no:cacheprovider -rA `
            "tests/test_protected_publication.py::test_protected_main_push" `
            "packages/dinkster-nodes-image/tests/test_image_files.py::test_single_and_folder_loads_budget_decoder_separately_from_retained_pixels" `
            "packages/dinkster-nodes-video/tests/test_interpolation_loader_torch.py::test_real_checkpoint_loads_exact_weights_and_configuration" `
            *> (Join-Path $out 'pytest.log')
        "pytest_exit=$LASTEXITCODE" | Add-Content (Join-Path $out 'pytest.log')
    }
    finally {
        Remove-Item Env:\CUDA_VISIBLE_DEVICES
        Remove-Item Env:\DINKSTER_ACCELERATOR
    }
}
finally { Pop-Location }
Get-Content (Join-Path $out 'pytest.log') | Select-String -Pattern '^(PASSED|FAILED|ERROR|SKIPPED) |passed|failed|pytest_exit'
