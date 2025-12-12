#!/usr/bin/env python3
"""
Test Qwen3 Determinism
Wrapper around determinism_check.py for Qwen3 models.
"""
import sys
import os

# Ensure we can import from the current directory if needed
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from determinism_check import main as check_main

def main():
    # Set default arguments for Qwen3 testing
    # We simulate command line arguments by modifying sys.argv
    # or we could refactor determinism_check to be more library-friendly,
    # but for a quick test script, invoking the main function with constructed args is easiest
    # if the main function parsed args internally.
    
    # However, determinism_check.py uses argparse inside main(). 
    # Let's construct sys.argv.
    
    base_args = [
        "determinism_check.py",
        "--model", "mlx-community/Qwen3-4B-4bit",
        "--metal", # Enable deterministic mode
        "--verbose",
        "--quick" # Use quick mode first to fail fast
    ]
    
    print(f"Running Qwen3 Determinism Test with: {' '.join(base_args)}")
    sys.argv = base_args
    
    return check_main()

if __name__ == "__main__":
    sys.exit(main())
