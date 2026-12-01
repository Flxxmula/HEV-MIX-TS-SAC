# Package verification

Verification date: 2026-12-01.

## Checks completed

- All nine tests in `test_recovered_training.py` passed in 15.073 s. These cover uniform replay and restoration, original policy-action storage, step-weighted cycle sampling, input units and interpolation, rejection of the incorrect HIGHWAY geometry, four-cycle selection and its fallback order, critic-only calibration, interrupted training with deterministic restoration, and the complete five-seed reporting flow. The suite also checks the CLI resume flow with an explicit relocated data directory.
- All eight included input files passed the real-data checks. Durations and distances agree with the manuscript settings. The confirmed HIGHWAY file has 1036 samples, 1035 s duration, and 34.763046574 km distance.
- The portable package was copied to a separate staging location and launched from an unrelated working directory. Default data discovery loaded all eight files from the package's own `data/` directory.
- Input data files and the Prius model are byte-identical to the supplied originals. The manuscript is byte-identical to the final English DOCX, and all 12 figure files match their corresponding embedded manuscript images.
- Citation metadata was parsed and checked for the four authors in their specified order. Text configuration and documentation contain no original author-specific drive paths.

The manuscript was rendered and inspected before packaging. Its 31 pages have no comments or tracked revisions. The existing repository URL placeholder is retained as requested.

## Test environment

Python 3.10.11; PyTorch 1.13.1+cpu; NumPy 1.23.4; pandas 2.2.2; OpenPyXL 3.1.5; Matplotlib 3.7.1. Testing used CPU execution. The dependency ranges in `requirements.txt` are not an exact environment lock.

## Recheck a downloaded copy

From the repository root, run:

```bash
python verify_package.py
python train_mix_ts_sac.py --check-data
python test_recovered_training.py
```

The first command uses only the Python standard library. It checks the file sizes and SHA-256 hashes recorded in `PACKAGE_MANIFEST.json`; that manifest excludes itself. Install the dependencies before running the other two commands.

## Scope of verification

The automated training checks use short synthetic profiles with the real vehicle plant, smaller networks, and reduced budgets. They validate implementation behavior rather than full-training fuel-economy performance. The full 540,000-interaction experiment for each of the five seeds was not rerun during packaging. Historical trained weights and standalone implementations of the comparison methods are not part of this release. Exact reproduction of all numerical results in the manuscript has therefore not been established by these checks.
