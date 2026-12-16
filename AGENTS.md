# Project environment

- Use the Conda environment at `./venv` for all Python coding, execution, testing,
  formatting, and type checking in this repository.
- Run commands from the repository root with
  `conda run --no-capture-output --prefix ./venv python ...`.
- Install dependencies using that environment's `python -m pip`; runtime
  requirements are in `requirements.txt` and development requirements are in
  `requirements-dev.txt`.
- Do not use base Python or another Conda environment for project checks.
