#!/bin/bash
# Quick evaluation runner with common configurations
# Usage: ./eval/run_quick.sh [mode]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

MODE="${1:-help}"

case "$MODE" in
    dev)
        echo "Running evaluation on dev split..."
        python eval/run_eval.py --dataset mmlongbench --split dev --sample-size 50
        ;;
    
    golden)
        echo "Running evaluation on golden set..."
        python eval/run_eval.py --dataset golden
        ;;
    
    baselines)
        echo "Running baseline comparisons..."
        echo "1. PyMuPDF baseline..."
        python eval/run_eval.py --baseline pymupdf --split dev --sample-size 30
        echo "2. Tesseract baseline..."
        python eval/run_eval.py --baseline tesseract --split dev --sample-size 30
        ;;
    
    experiments)
        echo "Running all experiments..."
        for exp in parse_format chunk_strategy retrieval_mode rerank; do
            echo "Running experiment: $exp"
            python eval/run_eval.py --experiment "$exp" --split dev --sample-size 30
        done
        ;;
    
    test)
        echo "Running FINAL TEST evaluation (use only ONCE with best config)..."
        read -p "Are you sure? This should only be run once. (yes/no): " confirm
        if [ "$confirm" = "yes" ]; then
            python eval/run_eval.py --dataset mmlongbench --split test
            python eval/run_eval.py --dataset mp_docvqa --split test
        else
            echo "Cancelled."
        fi
        ;;
    
    cached)
        echo "Running from cache (no GPU/LLM needed)..."
        python eval/run_eval.py --dataset mmlongbench --split dev --from-cache
        ;;
    
    fresh)
        echo "Running fresh (recompute everything)..."
        python eval/run_eval.py --dataset mmlongbench --split dev --fresh --sample-size 20
        ;;
    
    all)
        echo "Running complete evaluation pipeline..."
        echo "1. Dev split..."
        python eval/run_eval.py --dataset mmlongbench --split dev
        python eval/run_eval.py --dataset mp_docvqa --split dev
        python eval/run_eval.py --dataset golden
        
        echo "2. Baselines..."
        python eval/run_eval.py --baseline pymupdf --split dev
        
        echo "3. Key experiments..."
        python eval/run_eval.py --experiment retrieval_mode --split dev
        python eval/run_eval.py --experiment rerank --split dev
        
        echo "4. Test split (best config)..."
        python eval/run_eval.py --dataset mmlongbench --split test
        python eval/run_eval.py --dataset mp_docvqa --split test
        ;;
    
    stats)
        echo "Evaluation statistics..."
        python eval/prepare.py --stats
        python eval/golden/generator.py
        ls -lh eval/results/*.json 2>/dev/null | wc -l | xargs echo "Total evaluation runs:"
        ;;
    
    help|*)
        echo "Quick evaluation runner"
        echo ""
        echo "Usage: ./eval/run_quick.sh [mode]"
        echo ""
        echo "Modes:"
        echo "  dev          - Run evaluation on dev split (sample=50)"
        echo "  golden       - Run evaluation on golden set"
        echo "  baselines    - Run baseline comparisons (PyMuPDF, Tesseract)"
        echo "  experiments  - Run all experiments (one variable at a time)"
        echo "  test         - Run FINAL test evaluation (use only once)"
        echo "  cached       - Run from cache (no GPU/LLM)"
        echo "  fresh        - Recompute everything from scratch"
        echo "  all          - Complete pipeline (dev + baselines + experiments + test)"
        echo "  stats        - Show evaluation statistics"
        echo "  help         - Show this help"
        echo ""
        echo "Examples:"
        echo "  ./eval/run_quick.sh dev"
        echo "  ./eval/run_quick.sh baselines"
        echo "  ./eval/run_quick.sh test"
        ;;
esac
