@echo off
REM Quick evaluation runner for Windows
REM Usage: eval\run_quick.bat [mode]

setlocal

set MODE=%1
if "%MODE%"=="" set MODE=help

cd /d "%~dp0\.."

if "%MODE%"=="dev" (
    echo Running evaluation on dev split...
    python eval/run_eval.py --dataset mmlongbench --split dev --sample-size 50
    goto end
)

if "%MODE%"=="golden" (
    echo Running evaluation on golden set...
    python eval/run_eval.py --dataset golden
    goto end
)

if "%MODE%"=="baselines" (
    echo Running baseline comparisons...
    echo 1. PyMuPDF baseline...
    python eval/run_eval.py --baseline pymupdf --split dev --sample-size 30
    echo 2. Tesseract baseline...
    python eval/run_eval.py --baseline tesseract --split dev --sample-size 30
    goto end
)

if "%MODE%"=="experiments" (
    echo Running all experiments...
    for %%e in (parse_format chunk_strategy retrieval_mode rerank) do (
        echo Running experiment: %%e
        python eval/run_eval.py --experiment %%e --split dev --sample-size 30
    )
    goto end
)

if "%MODE%"=="test" (
    echo Running FINAL TEST evaluation (use only ONCE with best config^)...
    set /p confirm="Are you sure? This should only be run once. (yes/no): "
    if "%confirm%"=="yes" (
        python eval/run_eval.py --dataset mmlongbench --split test
        python eval/run_eval.py --dataset mp_docvqa --split test
    ) else (
        echo Cancelled.
    )
    goto end
)

if "%MODE%"=="cached" (
    echo Running from cache (no GPU/LLM needed^)...
    python eval/run_eval.py --dataset mmlongbench --split dev --from-cache
    goto end
)

if "%MODE%"=="fresh" (
    echo Running fresh (recompute everything^)...
    python eval/run_eval.py --dataset mmlongbench --split dev --fresh --sample-size 20
    goto end
)

if "%MODE%"=="all" (
    echo Running complete evaluation pipeline...
    echo 1. Dev split...
    python eval/run_eval.py --dataset mmlongbench --split dev
    python eval/run_eval.py --dataset mp_docvqa --split dev
    python eval/run_eval.py --dataset golden
    
    echo 2. Baselines...
    python eval/run_eval.py --baseline pymupdf --split dev
    
    echo 3. Key experiments...
    python eval/run_eval.py --experiment retrieval_mode --split dev
    python eval/run_eval.py --experiment rerank --split dev
    
    echo 4. Test split (best config^)...
    python eval/run_eval.py --dataset mmlongbench --split test
    python eval/run_eval.py --dataset mp_docvqa --split test
    goto end
)

if "%MODE%"=="stats" (
    echo Evaluation statistics...
    python eval/prepare.py --stats
    python eval/golden/generator.py
    if exist eval\results\*.json (
        dir /b eval\results\*.json | find /c ".json"
    ) else (
        echo No evaluation runs found.
    )
    goto end
)

:help
echo Quick evaluation runner
echo.
echo Usage: eval\run_quick.bat [mode]
echo.
echo Modes:
echo   dev          - Run evaluation on dev split (sample=50)
echo   golden       - Run evaluation on golden set
echo   baselines    - Run baseline comparisons (PyMuPDF, Tesseract)
echo   experiments  - Run all experiments (one variable at a time)
echo   test         - Run FINAL test evaluation (use only once)
echo   cached       - Run from cache (no GPU/LLM)
echo   fresh        - Recompute everything from scratch
echo   all          - Complete pipeline (dev + baselines + experiments + test)
echo   stats        - Show evaluation statistics
echo   help         - Show this help
echo.
echo Examples:
echo   eval\run_quick.bat dev
echo   eval\run_quick.bat baselines
echo   eval\run_quick.bat test

:end
endlocal
