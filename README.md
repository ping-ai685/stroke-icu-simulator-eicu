# Where does a stroke ICU trajectory simulator lose accuracy in other hospitals?

Analysis code for:

> Lei P, Xu Y, Zhang Y, Ray N, Gao Y. Where does a stroke ICU trajectory simulator lose accuracy
> in other hospitals? (Submitted.)

The study takes the hourly ICU trajectory simulator developed in MIMIC-IV (development study:
https://github.com/ping-ai685/stroke-icu-simulator-mimic) and applies it, frozen, to stroke ICU
stays in the eICU Collaborative Research Database. Part 1 is an unchanged external validation
against direct prediction models; it locates the step of the simulated pathway at which accuracy
is lost. Part 2 corrects how two inputs are read from eICU records, without changing any model
parameter, and re-evaluates the simulator. Part 3 re-estimates the models on increasing amounts
of eICU data under a pre-specified plan and describes the learning curves.

---

## This repository contains no patient data

eICU-CRD and MIMIC-IV are distributed by PhysioNet under credentialed access and the PhysioNet
Credentialed Health Data Use Agreement, which forbids redistributing the data or patient-level
material derived from it. To run this code you need your own access:
https://physionet.org/content/eicu-crd/2.0/ and https://physionet.org/content/mimiciv/3.1/

Only code and the locked analysis documents are published. The repository was built from an
explicit allow-list, and every file was audited automatically (file type, local paths, anything
resembling a patient or stay identifier, hospital identifiers, e-mail addresses, credentials)
before release.

**Not posted here**, because they are derived from credentialed data: the frozen model package of
the development study, the models re-estimated in Parts 2 and 3, the frozen eICU term
dictionaries (versions 1.0–1.2) and the frozen list of oxygen-device values used as boundaries in
Part 2. They contain no patient records but include values taken from the databases. They will be
shared through PhysioNet under credentialed access; until then the corresponding author
(Ping.Pinglei@unige.ch) provides them to investigators with eICU-CRD and MIMIC-IV access.

**Hospital identifiers are withheld**, as in the paper and its supplement. Two Part 3 sensitivity
analyses refer to specific hospitals: S-a excludes the hospital whose GCS entries have almost no
values, and S-b shifts the clock offset of eight hospitals. In the published copy of
`39_part3_lib.py` and `42_part3_evaluate.py` these identifiers are read from a local file,
`10_paper5_eicu_simulator/withheld_hospitals.json` (`{"sa": <id>, "sb": [<8 ids>]}`), which is
not published. Both sets are defined by rules in the Part 3 plan (section 1.1) and can be
identified from the outputs of `36_part3a_clock.py` and `40_part3_qc.py`. This is the only change
from the code that was run, apart from output folders (below).

---

## Contents

| Path | What it is |
|---|---|
| `docs/locked_documents_ZH/` | The four documents locked before the corresponding analyses were run, in the Chinese original: input-mapping table v1.0, statistical analysis plan v1.0, Part 2 plan v1.1 (v1.0 kept), Part 3 plan v1.0, and the Part 3a input-check report. Hospital identifiers are withheld and a few sentences are reworded (see the note at the top of each file); nothing else is changed |
| `docs/locked_documents_EN/` | English translations of the same documents (Supplementary S2, S5, S14 and S17 of the paper) |
| `docs/frozen_model_hashes.md` | SHA-256 hashes of the 13 frozen model files of the development study and their manifest, so that recipients of the model package can check it |
| `10_paper5_eicu_simulator/01`–`08` | eICU data checks, term lists for clinical review, review decisions, frozen term dictionaries, pre-lock checks and fixed lists |
| `09`–`10` | Rebuild of the frozen development models on MIMIC-IV only and determinism check, before any eICU data were used |
| `11`–`16` | eICU extraction: ICU segments and windows, condition states, hourly transfer readiness and reperfusion, assembled tables, data checks, dictionary completeness |
| `17`–`30` | Part 1: simulation and direct predictions, primary evaluation, sensitivity analyses, secondary analyses, ablations, recalibration, Q2–Q3, manuscript table and figure data, figures 1–4, post-hoc description of readiness blockers |
| `31`–`35` | Part 2: boundary-device list, quality control, run, evaluation, first-readiness diagnostics |
| `36`–`42` | Part 3: Part 3a clock and input checks (36–38), shared functions (39), quality control (40), run (41), evaluation (42) |
| `43`–`45` | Figure 5, supplementary tables, unrounded values of the primary results |
| `27_verify_manuscript.py` | Recomputes every number cited in the manuscript from the result files and checks the text |
| `p5lib.py` | Extraction rules (eICU records → simulator inputs), with unit tests in `tests/` |
| `p5_frozen.py`, `p5_engine.py` | Loading the frozen development models; the simulation engine used for eICU |

## Setup

1. Clone the development repository (https://github.com/ping-ai685/stroke-icu-simulator-mimic)
   and copy the folder `10_paper5_eicu_simulator/` of this repository into it, next to
   `09_icu_simulator/`. The scripts import the simulator modules (`simlib.py`, `final_lib.py`,
   `baseline_lib.py`, `selection_lib.py`) and `03_code/` from there, and read the data paths from
   its `project_paths.py` and `data_paths.cfg`.
2. Python 3.9 and `pip install -r requirements.txt` (the same versions as the development study).
3. Edit `data_paths.cfg` to point to your eICU-CRD 2.0 and MIMIC-IV 3.1 folders.
4. Obtain the frozen inputs listed above (development model package, the frozen cohort and term
   dictionary v1.0 of our earlier eICU study, and the frozen eICU term dictionaries of this study),
   and create `withheld_hospitals.json` before running Part 3.
5. Run the scripts in numerical order. Scripts write patient-level intermediates to `work*/`
   folders and aggregate results to `results/`; neither may be shared. Figures and supplementary
   tables are written to `outputs/`.

`python -m unittest discover 10_paper5_eicu_simulator/tests` runs the unit tests of the
extraction rules; they use small synthetic examples and need no data.

## Licence

MIT (see `LICENSE`). The licence covers the code only, not the databases.
