# Contributing to modenexus

Contributions, bug reports, and modeling questions are welcome.

## Reporting Bugs and Requesting Features

- Open an issue on [GitHub Issues](https://github.com/alanoursland/modenexus/issues).
- For bug reports, include your Python version, `modenexus.__version__`, whether PyTorch is installed, and a minimal self-contained snippet (`CNF`, `FDCnf`, `SystemModel`, or `Planner`) showing the expected versus actual result.
- For feature or API proposals, describe the motivating modeling or inference task first so we can check how it interacts with the exactness and representation contracts in [`CONTRACTS.md`](CONTRACTS.md).

## Development Setup

Clone the repository and install in editable mode:

```bash
git clone https://github.com/alanoursland/modenexus.git
cd modenexus
python -m pip install -e .[dev]          # core + pytest
python -m pip install -e .[dev,torch]    # + PyTorch backend tests
```

Run the test suite and worked examples:

```bash
python -m pytest
python examples/valve_diagnosis.py
```

## Pull Request and Verification Guidelines

- Open pull requests against `main` with a focused description of the change.
- Run `python -m pytest` before submitting. Every inference, compilation, tracking, learning, and planning path is cross-validated against brute-force enumeration, closed forms, or independent reference oracles, and changes must keep those checks passing.
- New queries, compiler transformations, or planner guarantees must include a reference/property test on small randomized instances (see `tests/helpers.py`, `tests/test_fd.py`, and `tests/planning_oracle.py` for the pattern) and update [`CONTRACTS.md`](CONTRACTS.md) when adding or changing a semantic contract.
- For compiler or evaluator performance changes, run `python bench/run.py` and `python bench/scale.py` and report circuit node counts and timings in the PR description.
- Background architecture lives in [`docs/DESIGN.md`](docs/DESIGN.md), exactness and invariant contracts in [`CONTRACTS.md`](CONTRACTS.md), and open roadmap directions in [`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md) and [`gaps/README.md`](gaps/README.md).

## Support and Governance

`modenexus` is maintained by Alan Oursland as an open-source research and engineering library under the MIT license. All user support, bug triage, and design discussions take place publicly on [GitHub Issues](https://github.com/alanoursland/modenexus/issues) and pull requests. Bug reports that affect documented exactness or runtime invariant contracts in [`CONTRACTS.md`](CONTRACTS.md) are prioritized ahead of new features, and breaking API changes are documented in [`CHANGELOG.md`](CHANGELOG.md) with versioned releases on GitHub and PyPI.
