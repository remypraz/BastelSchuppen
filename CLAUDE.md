# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Python 3.13 project managed with **uv**. The `CharacteristicFunctions` package is intended for implementing characteristic functions as used in the numerical investigation of stochastic random variables and processes.

## Development commands

```bash
# Install dependencies
uv sync

# Add a dependency
uv add <package>

# Run a script
uv run python <script.py>

# Run tests
uv run pytest

# Run a single test
uv run pytest <path/to/test_file.py>::<test_name>
```

## Environment

The venv is at `.venv/` and is managed exclusively by uv — do not use pip directly.
