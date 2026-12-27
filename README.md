# Radar illumination direction predicts relief inversion in Sentinel-1 height estimates across map grids: code and results

Networks can draw a height map from a single Sentinel-1 radar image. TerraMind, and height networks that we trained on north-up images, draw mountains as valleys when the radar illuminates the image from its upper half. On north-up images of Sentinel-1 the light never comes from there; on some map grids it does. This repository holds the code, the results and an account of all tests. Satellite images (apart from one picture with examples), model weights and the working papers of the project are not included.

Repository: https://github.com/mehran-tarif/radar-relief-inversion

Start here:
- `ANALYSIS_PLAN.md`: every test with its question, rules, prediction, outcome and changes, including the tests that failed, gave no verdict or were never run, the analyses made after the results were known, and the errors that were corrected.
- `results/`: the verdict of every test as JSON. `results/posthoc/`: analyses made after the results were known. `results/inputs/`: lists of tiles and places and the values of the gates. `results/per_place/`: scores of TerraMind at every place on the two grids, and of 14 trained networks at every place and test image; `results/per_place_S9.csv`: scores of S9; `results/tiles_S1.csv`: scores of S1. Scores per image of the other tests are not stored here.
- `DATA.md`: where images, heights and weights come from.

## Tests and scripts

| Test | Question | Scripts | Result |
|---|---|---|---|
| S0 | Depth networks on simulated radar images | only the simulator `sar_sim.py`, which S2a also uses; S0 was never run on any network | none |
| S1 | TerraMind on mirrored images | `s1_data.py`, `s1_check_device.py`, `s1_run.py`, `s1_analyze.py`, `s1_selftest.py` | `verdict_S1.json` |
| S2a | Images turned to 40 directions (no verdict) | `s2a_*.py` | `verdict_S2a*.json`, `curves_S2a.csv` |
| S2r | S2a again, decided on images from new cells | `s2r.py`, `s2r_flat.py` | `verdict_S2r.json`, `flat_S2r.json` |
| S2b2, S2b3 | The same scenes on UTM and on Equi7 | `s2b2.py`, `s2b2_fetch_parts.py`, `s2b2_shift.py`, `s2b3.py` | `verdict_S2b2.json`, `verdict_S2b3.json` |
| S3, U-Net and repair | Turns in training, the direction as an input, repair of TerraMind | `s3.py`, `s3_parity.py` | `verdict_S3_A.json`, `verdict_S3_repair.json`, `S3_parity.json` |
| S3, Copernicus-FM | The same for a head on a frozen encoder | `s3b.py` | `verdict_S3_B.json` |
| S4 | Images with 20 m pixels (gate failed) | `s4_gate20.py` | `gate_S4_20m.json` |
| S4b | A published Equi7 product (not testable) | `s4b.py` | `verdict_S4b.json` |
| S5 | Does the image itself hold a cue that settles the sign of the relief? | `s5.py`; control: `s5_long_asis.py` | `verdict_S5_A.json`, `verdict_S5_B.json`; control: `verdict_S5_control.json` |
| S7 | Added later: all training images mirrored north-south; the direction without mirrors and turns | `s7_controls.py` | `verdict_S7.json` |
| S8 | Added later: mirrors and turns that keep the light in the lower half; the way back to a north-up grid | `s8_controls.py` | `verdict_S8_half8.json`, `verdict_S8_return.json` |
| S9 | Added later: independent overpasses in twelve new regions | `s9_scenes.py` | `verdict_S9.json`, `per_place_S9.csv` |
| S10 | Added later: seven more seeds for the direction without mirrors and turns | `s10_seeds.py` | `verdict_S10.json` |
| Geometry | Where on land the light comes from the upper half | `geometry_all_latitudes.py`, `where_light.py` | `geometry.json`, `where_light.json` |

S0 was planned and never run. Its other scripts use code of another project of the authors and are not included.

`draft_check_posthoc.py`, `draft_check2_posthoc.py`, `draft_check3_posthoc.py` and `draft_check4_posthoc.py` hold further counts for the paper; the last one needs only the files in `results/`. `*_posthoc_*.py` count the results again with separate code or look closer at them; `s9_posthoc_negation.py` compares the mirror with a plain change of sign. `make_figures.py` draws the figures of the paper and of its supplement.

## Running it

```bash
pip install -r requirements.txt
cd code
python s1_data.py ..                    # every script takes the root of this repository; its first lines list the steps
python make_figures.py .. ../figures    # needs the answers in data/ that the scripts of the tests write
```

- The code is kept as it was run. Comments at the head of the scripts were shortened for the release; the programs did not change, except for the wording of two messages in `s1_analyze.py` that belong to outcomes that did not occur. The word "registered" in them means: fixed in advance in our project log, not with an external service. `make_figures.py` got an optional output folder.
- `s3_asus.sh`, `s5_queue.sh`, `s5_long_asis_queue.sh`, `s7_queue.sh`, `s8_queue.sh`, `s10_queue.sh` and `s1_setup.sh` hold paths of our own machine. The scripts stop when another run of this project is active on the computer.
- The scenes for S2b2, S2b3 and S9, and the heights and land cover for S4b, are read from Google Earth Engine with your own account (`--project`).
- TerraMind and the frozen encoders ran on a laptop with an Apple GPU, the 10 m U-Nets were trained on a laptop with an NVIDIA RTX 3060.

## Licences

Code: MIT (`LICENSE`). Results and `ANALYSIS_PLAN.md`: CC BY 4.0. Images, heights and weights keep the licences of their publishers (`DATA.md`).

## Citation

Please cite this repository as given in `CITATION.cff`. It is archived at Zenodo: https://doi.org/10.5281/zenodo.25693470 (all versions). The reference of the article will be added when it is published.
