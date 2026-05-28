Personality Benchmark Code Package
Generated: 2026-05-28T00:16:37.4476080-07:00

Included:
- src/: benchmark implementation
- scripts/: VM, paper, and workflow scripts
- tests/: unit tests
- config/: benchmark configuration
- prompts/: generation and judging prompts
- data/instruments/: RBQ/RSQ-derived benchmark instrument files
- paper/: LaTeX source, NeurIPS style, references, generated tables/figures, compiled PDF
- pixi.toml, pixi.lock, pyproject.toml, project.md

Excluded:
- environment.txt and API keys
- .pixi environments and caches
- raw transcripts/judgments, processed score CSVs, logs, and full results
- Python bytecode and LaTeX intermediates

Useful commands:
- pixi run test
- pixi run paper-assets
- pixi run paper-build
- pixi run paper
