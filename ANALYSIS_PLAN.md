# Rules, outcomes and changes of all tests

This file is the complete English record of all tests behind the paper on relief inversion in heights generated from Sentinel-1 images. It covers the tests that worked, the tests that failed, the tests that gave no verdict and the tests that were never run.

**What was fixed, and how.** The rules of each test were specified in advance in a project log. They were fixed by SHA-256 file hashes before the test images of that test were scored. This is not a registration with an external service, and nobody outside the project checked the times.

**What this file is.** It was written afterwards from the internal log, the rule files and the result files. The log, the rule files and their hash records are working papers and are not part of this repository; this file holds the rules, the later changes and the outcomes of all tests.

**Numbers.** All numbers come from the result files in `results/`. Where a number exists only in the log, this is said. Where the paper, the log and a result file could differ, the result file counts. Percentages have one decimal; an exact half goes to the even digit (81.25 becomes 81.2), here as in the paper.

**Order.** Section 2 lists the tests in the order in which their rules were fixed. Clock times are not given. Slips in drafts of the paper and technical stops without any effect on a result are not listed either.

**Machines.** Two were used: a laptop with an Apple GPU and a laptop with an NVIDIA RTX 3060. All runs of TerraMind were made on the first.

## Contents

1. Words used in all tests
2. Table of all tests
3. The tests one by one
4. Analyses made after results were known
5. Errors we made and corrected
6. What was looked at before a rule was fixed

---

## 1. Words used in all tests

- **Light.** The direction from the ground to the radar. A slope that faces the radar is bright, so the radar acts like a lamp.
- **psi.** Direction of the light in the image, clockwise from the upper edge. 0 is up, 90 is right, 180 is down, 270 is left.
- **delta.** Angle of the light below the horizontal line through the image. Positive: light from the lower half. Negative: light from the upper half.
- **O, E, N, R.** The untouched image, the east-west mirror, the north-south mirror and the half turn. O and E keep the light in the lower half. N and R move it to the upper half. Image and true heights are always transformed together, so a right answer exists for every image.
- **r.** Correlation between the generated and the true heights, both without their plane.
- **How r is computed.** It is a Pearson correlation. From S2a on it is computed on averages over 2 x 2 pixels.
- **Right sign.** r > 0. A flat answer counts as not right.
- **Labels of a set of images.** *Right*: share of right signs at least 0.60 and the 97.5% interval above 0.50. *Inverted*: share at most 0.40 and the interval below 0.50. *Unclear*: anything else.
- **Intervals.** Bootstrap over whole cells, blocks or groups of neighbouring places, 10,000 samples, two-sided 97.5%.
- **Exceptions for the intervals.** S0 was planned with 95% intervals from 5,000 samples (areas, then tiles). The intervals of the change points in S2a are 97.5% intervals from 2,000 samples.
- **No relief found.** In Note 4 of S2a (arms P and H) and from S2r on: the median |r| is not at least 0.10 above the value obtained with the heights of another place. This label comes before the other three.
- **No side taken.** Only for the networks trained by us: the median size of the answers is below 0.20 of the true relief.
- **Pass.** Ascending or descending orbit. The two passes are always scored apart.
- **asis, ew, all8, light.** Ways of training our own networks: images as they are; east-west mirror; all eight mirrors and quarter turns; all eight plus the direction of the radar as input.
- **Tuning images or places.** Kept apart from the test images. They serve for gates and checks only.

---

## 2. Table of all tests

In the order in which their rules were fixed.

| Test | Question | When its rules were fixed | Outcome in the words of its own rule | Result file |
|---|---|---|---|---|
| S0 | Do depth networks for photographs invert simulated radar images? | 1st | **Not run.** Images made for 4 of 6 areas, no model run | none |
| S1 | How does TerraMind decide the sign of the relief? | 2nd | TILT in both passes | `results/verdict_S1.json` |
| S2a | Which direction of the light does TerraMind assume? | after S1 | **NO VERDICT** for the curve: a control failed. No claim about the cause | `results/verdict_S2a.json`, `verdict_S2a_bands.json`, `verdict_S2a_extra.json` |
| S2b | Does it happen on a polar map grid? | after S2a was planned, before it was run | **Not run.** Its own condition was not met. Superseded by S2b2 | none |
| S2r | S2a again on other images, with narrower claims | after S2a | Light: CONFIRMED. Bands: FINE BAND. Dates: **NO READING** | `results/verdict_S2r.json` |
| S2b2 | The same scenes on UTM and on the Equi7 grid | together with S2r | **NOT TESTABLE**: a gate failed in two of three regions | `results/verdict_S2b2.json` |
| S2b3 | S2b2 with a repaired gate | after the gate of S2b2 had failed | REAL INVERSION. Holds also for the two unseen regions alone | `results/verdict_S2b3.json` |
| S3, U-Net | Do ordinary height networks invert, do the turns in training decide, is the direction enough? | after S2b3 (third question added before any network was run) | SAME INVERSION, REAL INVERSION, TURNS DECIDE, TRUE CUE, DIRECTION IS ENOUGH | `results/verdict_S3_A.json` |
| S3, repair | Can TerraMind be repaired without training? | added to S3 before any network was run | REPAIR WORKS | `results/verdict_S3_repair.json` |
| S3, Copernicus-FM | The questions of S3 for a head on a frozen encoder | planned with S3; own rules after the results of the U-Net | SAME INVERSION, REAL INVERSION, TURNS DECIDE, TRUE CUE, DIRECTION IS ENOUGH | `results/verdict_S3_B.json` |
| S4, gate at 20 m | Can TerraMind read images with 20 m pixels? | after the rules of S3, Copernicus-FM | **Gate FAILS**. The test behind it was dropped | `results/gate_S4_20m.json` |
| S4b | Does a U-Net invert on a published Equi7 product? | after S4 | **NOT TESTABLE**: one of four controls failed | `results/verdict_S4b.json` |
| S5, part B | Is there a cue to the side of the light in the image? Head on SSL4EO-S12 | after S3; conditions added before the run | CUE IN THE IMAGE | `results/verdict_S5_B.json` |
| S5, part A | The same question, U-Net with four times the steps | together with part B | CUE IN THE IMAGE | `results/verdict_S5_A.json` |
| S5, control | Does a longer training alone remove the inversion? U-Net, asis, four times the steps | after parts A and B | INVERTS ALL THE SAME | `results/verdict_S5_control.json` |
| S7, all mirrored | Added later: a U-Net whose training images are all mirrored north-south | after S5 | FAILS THE OTHER WAY ROUND | `results/verdict_S7.json` |
| S7, direction alone | Added later: a U-Net trained on images as they are plus the direction | together with the first part of S7 | DIRECTION ALONE IS ENOUGH | `results/verdict_S7.json` |
| S8, lower half only | Added later: a U-Net trained with those mirrors and turns that keep the light in the lower half | after S7 | THE SIDE OF THE LIGHT DECIDES | `results/verdict_S8_half8.json` |
| S8, way back | Added later: the Equi7 images of S2b3 brought back to a north-up grid, read by TerraMind | together with the first part of S8 | RETURN WORKS | `results/verdict_S8_return.json` |
| S10 | Added later: seven more seeds for light0 of S7, each network alone | after S8 | RELIABLE; with the three of S7 nine of ten networks are right and one inverts one combination | `results/verdict_S10.json` |
| S9 | Added later: independent overpasses in twelve new regions | after the rules of S10 | CONFIRMED; mirror: MIRROR WORKS; cue: HOLDS for both networks (after a corrected error of units) | `results/verdict_S9.json` |
| S6 | Would the error appear on published NISAR images? | no rules fixed | **Not run.** Study on paper only | none |

---

## 3. The tests one by one

### S0. Simulated radar images

**Planned, partly prepared, never run.**

**Question.** Networks that estimate depth from one photograph tend to expect light from above. Do they read the relief of a simulated radar image with the right sign when the radar is at the top of the image, and with the wrong sign when it is at the bottom?

**Data and units.** Heights with 2 m pixels (swissALTI3D), six areas of 10 x 10 km. A simulator makes a radar image from them (incidence angle 39 degrees, layover, shadow, speckle). The radar stands at the top, right, bottom or left. The ground is never turned. Two scales: 54 tiles with 10 m pixels and 90 tiles with 2 m pixels. Four kinds of image: with speckle (the main one), without speckle, in the geometry of the radar, and a simple shaded picture. Seven networks: Depth Anything 2 (small, base, large), Depth Anything 3 (large), MoGe-2, Marigold and Depth Pro.

**How the tiles were chosen.** At 10 m: the central 3 x 3 tiles of each area, without overlap. At 2 m: 15 tiles per area, drawn with a fixed seed from the central 7.68 km, among the 40% with the strongest relief. A tile has 256 x 256 pixels. Speckle of four looks, new for each side of the radar; noise 12 dB below flat ground. For images in the geometry of the radar, the answer is mapped back to the ground before it is scored.

**Gates and controls.** Five checks of the simulator before any network runs. C1: flat ground is equally bright for all four radar sides, and the speckle has the strength expected for four looks (3.4 to 5.5). C2: a cone is moved towards the radar by the right distance, within 1 pixel. C3: turning the radar equals turning the ground. C4: the direction of the light read from the images is within 15 degrees of the radar side. C5, added in the dated note: a strip equals the full image.

**Outcome rule.** A network *flips* if a two-sided binomial test gives p < 0.01 in the expected direction and the direction holds in at least 4 of 6 areas. Go on to real images if at least 4 of 7 networks flip on the main kind of image at 10 m. Stop if at most 1 of 7 flips at both scales. Otherwise ambiguous.

**Score.** A sign is right if r > 0; a missing answer counts as wrong. b is the number of tiles that are right with the radar at the top and wrong with the radar at the bottom, c is the reverse. The net flip is (b - c) / n, and the test compares b with c.

**Promised in full, without a decision.** (1) Radar at the left against radar at the right, as on a north-up map: net rate, two-sided. (2) The net flip for all four kinds of image at both scales. (3) The share of right signs for each side of the radar, and the median |r|. (4) 95% bootstrap intervals. No count, p or share was to be computed before all seven networks were complete. None of this exists, because no network was run.

**Our prediction before.** No percentage was given. The plan says that a positive result was expected and would not be a discovery.

**Outcome.** None. No network was run, so no result exists. The images of four of the six areas were made. Two areas are missing. C1, C2, C3 and C5 passed. C4 was not done.

**Notes and changes after the first hash.** Before any network ran, the first build used too much memory and was stopped. Tiles are now simulated from strips, which is exact. The speckle therefore changes from tile to tile and not from area to area.

The 2 m tiles are now drawn with one random generator per area. Nothing else changed.

**Why it was not run.** It was replaced by S1, a direct test on real images. The rules of S1 say that S0 "stays as it is and becomes a supporting control". It was not taken up again.

**Known weaknesses.** Simulated images only. Networks made for photographs. S0 supports no statement in the paper.

---

### S1. TerraMind on mirrored images

Machine: laptop with an Apple GPU.

**Question.** TerraMind can draw a height map from a Sentinel-1 image. It is not told the direction of the radar. How does it decide whether a bright slope belongs to a ridge or to a valley?

- FIXED: it assumes one lit side, west or east.
- TILT: it uses the small tilt of the light. The light of a real Sentinel-1 image lies slightly in the lower half of a north-up image.
- CONTEXT: it uses the shape of the terrain and not the light.

**Model.** TerraMind v1 base, from Sentinel-1 to heights, with the settings of its model card and one decoding step. It gets no position and no optical image. The seeds are the same for O, E, N and R.

**Data and units.** Sentinel-1 images and Copernicus heights from the validation part of TerraMesh. Centre of 224 x 224 pixels of 10 m, latitudes up to 60 degrees, relief of at least 100 m (5th to 95th percentile of the heights without their plane). Cells of 0.1 x 0.1 degrees are the unit. A fixed hash of the cell name decides which cells are for tuning and which for testing. Test set: 1,080 images from 200 cells, 531 ascending (146 cells) and 549 descending (141 cells). Every image is shown as O, E, N and R. Four answers with fixed seeds are averaged.

**Rules for the choice.** The pass is read from the start time in the product name: local solar hour 14 to 22 is ascending, 2 to 10 is descending, anything else is dropped. An image is also dropped if its name in the file differs from the metadata, if more than 0.1% of the radar pixels or any height is missing, or if more than 20% of the heights are exactly 0. If more than 5% of the names differ, the test stops. If fewer than 60 test cells were left, the relief limit would fall to 60 m and then to 40 m, decided from the heights alone. About 20% of the cells are for tuning. At most 200 test cells, lowest hashes first. No setting is chosen from the accuracy on the tuning images.

**Gates and controls.**

| Gate | Threshold | Result |
|---|---|---|
| D1, no model: brightness has the expected relation to the slopes | at least 70% of the images of each pass | passed: 99.7% ascending, 100% descending |
| T0: the true heights sent through the model's own tokenizer keep their sign | at least 95% in each of O, E, N, R | passed: 99.5 to 99.6% |
| E1: relief is found at all: median \|r\| above that with the heights of another image | at least 0.10, interval above 0 | passed: gap 0.79, interval 0.77 to 0.80 |
| Device: the Apple GPU gives the same answers as the processor | tokens at least 99% equal, r at least 0.999 | passed: all tokens equal, r above 0.99999 |

**Outcome rule.** For each pass: FIXED if one of O and E is right and the other inverted (and N, R agree); TILT if O and E are right and N and R inverted; CONTEXT if all four are right and differ by less than 0.10; MEMORY if O is right and the other three are unclear; MIXED otherwise. TILT in both passes: the project goes on. CONTEXT in both passes: stop.

"N and R agree" in the rule for FIXED means: the difference between N and R has the same sign as the difference between O and E, with an interval that excludes 0. The complete table for both passes together:

| Both passes | Decision |
|---|---|
| FIXED in both, same lit side | the version of high interest goes on |
| FIXED in one only, or different lit sides | no claim; a larger test is needed first |
| TILT in both | the version of medium interest goes on |
| CONTEXT in both | stop: the inversion story is over for TerraMind |
| anything else | ambiguous; the four contrasts are reported |

**Our prediction before.** FIXED 10 to 15%. The rest was split between TILT, CONTEXT and mixtures, without numbers.

The reason written then: the published settings of the six image tokenizers of TerraMind use east-west mirrors with probability 0.5. For the main model no statement was found. A model trained with such mirrors has seen both lit sides equally often.

**Outcome: TILT in both passes.**

| Pass | O | E | N | R |
|---|---|---|---|---|
| Ascending, share right | 99.6% | 99.6% | 1.9% | 0.8% |
| Ascending, median r | 0.98 | 0.98 | -0.97 | -0.97 |
| Descending, share right | 100% | 99.8% | 0.2% | 0.4% |
| Descending, median r | 0.98 | 0.98 | -0.97 | -0.97 |

The side question of Note 2 (is the sign a random draw?) was answered with STABLE in both arms. All pairs of answers with clear relief agree in sign, with one decoding step (1,080 images) and with 16 steps (100 images).

**Further scores named in the rules.** The slope from west to east alone gives the same pattern (99.8 to 100% right for O and E, 0.2 to 1.7% for N and R). Of the contrasts between the four conditions, all of the effect lies in the one between lower and upper half (0.98 to 1.00 of 1); the others are at most 0.01.

The four contrasts are always reported. With +1 for right and -1 for inverted they are (O+E+N+R)/4 for the terrain, (O-E+N-R)/4 for the lit side, (O+E-N-R)/4 for the lower against the upper half, and (O-E-N+R)/4 for the rest.

Also promised: on places with both passes, untouched images only, the share of places where the two passes give opposite signs, minus the same share for two dates of one pass. Result: 0.8% of 118 places against 0.2% of 270 places (`pairs` in `results/verdict_S1.json`).

**Notes and changes after the first hash.** All were written before any real radar image was opened and before any output of the model on real images.

- Note 1: the machine was changed to the laptop with an Apple GPU, and the device gate was added. No rule changed.
- Note 2 added a fourth possibility: that the sign is a random draw. Single answers are scored too, and an arm with 16 decoding steps was added. Labels and thresholds for this were fixed in the note.
- Note 3: the library fails with more than one decoding step when it is called in the usual way. The 16-step arm calls it without one argument. The main arm is not affected.
- The final version was hashed before the main run started.

**The labels of Note 2 (is the sign a random draw?).** They are given for single answers of the main arm and for the arm with 16 steps (untouched images, the first 100 test images of the fixed order). *Gap*: median |r| of single answers above the value with the heights of another cell. *Same sign*: share of pairs of answers of one image that agree in sign, counted where both have |r| of at least 0.3.

| Label | Rule |
|---|---|
| NO SIGNAL | gap below 0.10, or its interval touches 0 |
| TOO FEW | fewer than 30 images with such a pair |
| COIN | same sign in at most 0.70, its interval below 0.80, and single answers right in 0.40 to 0.60 in both passes |
| STABLE | same sign in at least 0.90 |
| PARTLY RANDOM | anything else |

If D1 and T0 pass, an arm is COIN, and no pass is FIXED, TILT or CONTEXT, the verdict is COIN, even if E1 fails. COIN is not a claim; it needs new images.

**Known weaknesses.** One model and one satellite. TerraMind may have seen places near the test images in training. This could help the untouched image; it cannot explain a wrong sign on mirrored images. The rule "light from the lower half" was formulated after this result, so S1 does not confirm it. S2a and S2r tested it.

---

### S2a. The direction of the light, images turned through the whole circle

Machine: laptop with an Apple GPU. **This test gave no verdict.**

**Question.** Does TerraMind assume light from the lower half of the image, whatever the exact direction? And what in the image tells it the direction?

- SOUTH: right for all light from the lower half, inverted for all light from the upper half.
- LOCAL: the rule holds near the horizontal line, but close to vertical light the relief is lost.
- CONTEXT-V: with vertical light the terrain shape decides.

**Data and units.** Images of S1 at new directions of the light.

- Arm A: the four quarter turns and diagonal mirrors of all 1,080 test images of S1. No interpolation.
- Predicted in arm A if SOUTH (ascending, descending): turned 90 degrees clockwise: inverted, right; anticlockwise: right, inverted; mirrored on the main diagonal: inverted, right; on the other diagonal: right, inverted. So one operation must give opposite answers in the two passes. The shares under "Outcome" have this order. Arm A passes only if all eight labels are as predicted.
- Arm B: 230 test images (115 per pass, one per cell, mean height at most 1,800 m, relief of at least 80 m in the scored disc) turned to 40 directions: every 15 degrees, and steps of 2.5 degrees near the horizontal line. One interpolation.
- Window of arm B: the central square of 186 pixels of the turned image, resampled to 224 x 224 (8.3 m) at every direction, so nothing is filled in. The score uses the disc inside it, which is the same ground at every direction. If this window failed gate W, a disc of 224 pixels at 10 m was to be tried with the same limit; if both failed, arm B would not be run. Arms A and B have one answer per image.
- Arm C: radar images made from the true heights, so that only the shading changes.
- Arm D: averages of the answers over mirrors and turns. Descriptive.
- 40 tuning images for the gates.

**Gates and controls.**

| Gate or control | Threshold | Result |
|---|---|---|
| G0, no model: direction read from the images against the computed one | median difference at most 3 degrees per pass | passed: -2.3 and -1.6 degrees |
| W: the turned window works at the natural direction | at least 90% right | passed: 100% (square window) |
| C0, for arm C: made images are read | at least 90% right for one of three settings, tried in a fixed order | **failed**: 47.5%, 53.8%, 45.0% |
| I1: a turn there and back costs no accuracy | at least 90% right | **failed**: 206 of 230 = 89.6%; 207 were needed |
| T1: tokenizer keeps the sign at 12 directions | at least 95% at each | passed: 100% |
| I2: another kind of interpolation gives equal labels | reported | all eight labels equal |
| B2: a second window | reported | same signs; at psi = 90 less clear (55.0% and 75.0% right) |

Details. I1: turned by 22.5 degrees and back. I2: cubic instead of bilinear, 10 degrees above and below the line on both sides, 120 images. T1: 60 images. B2: 16 directions, 120 images; equal labels were expected. C0: in the made images the model found no relief at all (median |r| 0.14 to 0.21), so this is no wrong sign.

**Outcome rule.** SOUTH: right at every coarse direction 15 degrees or more below the line, inverted at every one 15 degrees or more above it, relief found (gap at least 0.10) at all of them. LOCAL: this holds from 15 to 45 degrees, but not everywhere beyond, and no label is opposite. "At the horizontal line" may be said only if all four change points are within 5 degrees of it. **If I1 or T1 fails, there is no verdict for the curve.**

The complete tables. Each pass by itself, first rule that fits:

| Label | Rule |
|---|---|
| SOUTH | right at every coarse direction 15 degrees or more below the line, inverted at every one 15 degrees or more above it, gap of \|r\| at least 0.10 at each |
| CONTEXT-V | right at psi = 0 and at psi = 180 |
| LOCAL | the rule of SOUTH holds from 15 to 45 degrees; beyond 45 at least one direction is unclear or fails the gap, and none has the opposite label |
| MIXED | anything else |

| Arms together | What may be said |
|---|---|
| A as predicted, B SOUTH in both passes | "TerraMind assumes light from the bottom of the image", with the change points as measured |
| the same, and C SOUTH | also "it reads this from the shading" |
| B LOCAL in both passes, whatever A gives | "The rule holds only near the training directions" |
| B CONTEXT-V in one or both passes | reported as it is; the simple rule is wrong |
| anything else | no claim, all curves are reported |

The four change points (logistic curve, within 30 degrees of the line) are reported in every case. "At the horizontal line" also asks that their intervals stay within 10 degrees of it. I2 and B2 do not change the verdict.

**Our prediction before.** SOUTH 60%, LOCAL 25%, anything else 15%. Change within 5 degrees of the line, if SOUTH: 75%. Made images usable: 60%.

For arm H (Note 4): COARSE DECIDES 65%, NO READING 20%, FINE DECIDES 10%, NOT TESTABLE 5%. For arm D: about 0.85 of the true relief for O and for O with E, about 0 for four and for eight.

**Outcome: "NO VERDICT for the curve: a control failed."** I1 missed its limit by one image. The limit was not moved. The rest is reported without a claim:

- Without this failure the label would have been LOCAL in both passes, not SOUTH. With vertical light the gap of |r| is only 0.04 to 0.08.
- Arm A: all eight combinations have the predicted label. Ascending 14.5, 90.6, 7.7 and 93.8% right; descending 93.8, 7.5, 86.3 and 13.7%.
- Arm B, coarse directions 15 to 60 degrees from the line: 91.3 to 100% right with light from the lower half, 0 to 7.8% with light from the upper half.
- Change points, degrees below the line: ascending -1.8 (right side) and -5.7 (left side); descending -5.9 and -0.9. Two are beyond 5 degrees, so "at the horizontal line" is not said.
- Arm D: the average answer has 0.86 of the true relief for O and for O with E, 0.01 over the four mirrors and 0.02 over all eight.

**The arms about the cause.** None gave a reading.

| Arm | Idea | Result |
|---|---|---|
| C | made images, only the shading changes | gate failed, NOT TESTABLE, not run |
| N | real images smoothed, with new neutral grain | gate failed (50.0% right, 90% needed), not run |
| M | made images with coarser grain | gate failed (52.5, 61.2 and 55.0%), not run |
| P | brightness of the coarse part reversed | NOT TESTABLE: one of the four reversed combinations has no relief (gap 0.07). In both passes the reversed untouched image came out right (90.4 and 79.1%), where inverted was predicted |
| H | coarse part of one mirror state added to the fine part of another | NOT TESTABLE: its two control combinations show no relief |

By the table fixed in Note 4 the result is **no claim about the cause**.

**The rules of these arms.** C, N and M: 32 directions, the same speckle at every direction, gate of at least 90% right on the 40 tuning images; one try for M. P and H: exact mirrors, no interpolation. The coarse part is a Gaussian of 3 pixels (structures longer than about 160 m), the fine part is the rest. A gap of |r| below 0.10 means "no relief found".

| Arm | Result | Reading |
|---|---|---|
| C | SOUTH | the direction of the shading is enough; no speckle or grid cue is needed |
| C | right with light from the lower half, not inverted with light from the upper half | shading is not enough; another cue takes part |
| C | anything else | no reading |
| N | SOUTH in both passes | the coarse pattern of brightness (shading, shadow, layover) is enough |
| N | gate passed, light from the upper half does not invert | grain or pixel grid takes part |
| N | gate failed | the cause stays open, and the text says so |
| M | SOUTH | supports N; M alone decides nothing |
| P | O right, N inverted, reversed O inverted, reversed N right, both passes | FOLLOWS BRIGHTNESS. It does not tell where the side of the light is read |
| P | a reversed image unclear or without relief | NOT TESTABLE |
| H (coarse + fine) | O+R right, O+N right, N+E inverted, N+O inverted | COARSE DECIDES |
| H | O+R right, O+N inverted, N+E inverted, N+O right | FINE DECIDES |
| H | O+R or N+E without its predicted label in one of the passes | NOT TESTABLE |
| H | anything else | NO READING |

| H | N | What may be said about the cause |
|---|---|---|
| COARSE DECIDES | SOUTH | the side of the light is read from the coarse pattern; the grain is not needed and loses when it disagrees |
| COARSE DECIDES | gate failed | the same, without "not needed" |
| NOT TESTABLE or NO READING | SOUTH | the coarse pattern is enough |
| FINE DECIDES | gate failed | the side is read from the fine part |
| anything else | | no claim about the cause |

P is reported beside this table and enters none of its rows.

**Notes and changes after the first hash.**

- Note 1, before anything was run. The made images of arm C were found to have streaks in the corners that turned with the light. The terrain is now extended by mirroring first. No threshold changed.
- Note 2. 120 images per pass had been planned. With the fixed conditions only 118 and 115 cells were usable. No condition was loosened; the number became 115 per pass. This was counted from the heights alone.
- Note 3. Arm C was closed because its gate had failed. Arms N and M were added to replace it. The gates on tuning images were known. Arms A and B were running, and none of their results had been seen.
- Note 4. Arms P and H were added, and the wording allowed for N was narrowed. P was first planned with another reading of its table; the reading was corrected before the run. Again no result of A or B had been seen.

**Known weaknesses.** The images were part of S1; only the directions were new. The limit of 1,800 m came from something seen after S1. Control I1 interpolates twice, while arm B interpolates once, so the control was harder than the test. Arm H was scored on the terrain of the wrong part of the image (section 4).

S2a cannot tell "the model knows two passes and picks the side" from "the model assumes light from below". The rules say that the paper must not pretend it can. Nothing is claimed about other models or about the accuracy of later uses.

---

### S2b. The polar grid (superseded, not run)

**Never run.**

**Question.** On a UTM grid north is up. On the polar grid EPSG 3413 north points elsewhere. Does TerraMind invert an ordinary Sentinel-1 image, with no mirror, only because it is on this grid?

**Data and units.** Two regions: northern Scandinavia (18 to 20 E, 68 to 69 N) and the Brooks Range in Alaska (152 to 150 W, 67.8 to 68.8 N). 48 test and 12 tuning places in each, chosen from heights and land cover only. One scene per place and pass from July and August 2023, on both grids.

**Rules for the choice.** Relief of at least 100 m, mean height at most 1,800 m, at most 20% water and at most 20% snow or ice. One place per 0.1 x 0.2 degrees, then the 60 lowest hashes per region: 48 for the test, 12 for tuning. With fewer than 30 test places a region is not testable. Per place and pass the earliest image that is at least 99.9% complete on both grids, with one bilinear interpolation on each. A place without such an image in both passes is dropped and counted. Four answers are averaged; bootstrap over places.

**Gates and controls.** Direction of the light within 5 degrees of the formula; brightness as expected in at least 70% of the images; tokenizer at least 95%; relief found with a gap of at least 0.10. The UTM version of the same scene is the control.

The gate on the light uses the tuning places; if it fails, no test image goes through the model. Predicted light in degrees below the horizontal line: on UTM 7 to 19 in all four combinations; on the polar grid 73 to 81 (Scandinavia ascending), -55 to -47 (Scandinavia descending), -90 to -83 (Alaska ascending) and 57 to 65 (Alaska descending).

**Outcome rule.** All four UTM combinations right. On the polar grid: Scandinavia descending inverted and ascending right; Alaska ascending inverted and descending right. The pass that fails must change between the regions. All as predicted: REAL INVERSION. Other named outcomes: ONE REGION, NOT SEEN, WRONG PLACE, NOT TESTABLE.

| Outcome | Rule |
|---|---|
| REAL INVERSION | all gates pass, the four UTM combinations are right, and the four polar ones have exactly the predicted labels |
| ONE REGION | the same in one region only; the other fails a gate or is not right on UTM. Reported for that region; the main claim is not made |
| NOT SEEN | UTM right, but a polar combination predicted as inverted is right |
| WRONG PLACE | a polar combination predicted as right is inverted; the rule about the angle is wrong |
| NOT TESTABLE | fewer than 30 test places, or UTM not right in both regions |
| anything else | no claim, all numbers are reported |

**To be reported whatever comes out.** The share of places whose sign differs between the two grids, per region and pass. On the polar grid, ascending minus descending in Scandinavia, minus the same in Alaska (near 2 if the failing pass changes, 0 if not). The error in metres on both grids. The average of the ascending and the descending answer of one place on the polar grid.

**Our prediction before.** All eight combinations as predicted, if S2a gives SOUTH: 70%.

**Outcome.** None. The rules allowed the test only if S2a gave SOUTH in both passes. S2a gave no verdict. All four combinations on the polar grid lie more than 45 degrees from the horizontal line, where the answers of S2a were weak. The test was replaced by S2b2 on another grid. No image was seen.

**Notes and changes after the first hash.** One wrong count in the text ("three" instead of "all four" polar combinations beyond 45 degrees) was corrected before S2a had been run.

**Known weaknesses.** Two regions, one satellite. Snow and ice are common there.

TerraMind may have seen these places in training. Above 60 degrees north the images are corrected with rough heights, which can lower |r|. A change of grid is a rotation, so the test would not show a new mechanism.

---

### S2r. The repeat of S2a on other images

Machine: laptop with an Apple GPU.

**Questions.** Three ideas had come from looking at the answers of S2a. They needed other images.

1. Light: from 15 to 60 degrees from the horizontal line, is the answer right with light from the lower half and inverted with light from the upper half?
2. Bands: is the relief read from the fine part of the image (detail below about 160 m)?
3. Dates: does the side of the light come from what stays the same between dates (small slopes) or from what changes (grain)?

**Data and units.** Same source and height rules as S2a. Cells of 0.1 degrees are the unit.

| Set | Content | Ascending | Descending |
|---|---|---|---|
| F, decides | all images from cells that no earlier step had used | 61 images, 16 cells | 79 images, 22 cells |
| D, must not disagree | images from cells used before, one per cell; 195 of the 199 are test images of S1 | 102 | 97 |
| T, for question 3 | three dates of one place from the same track | 77 places | 80 places |

F has 140 images from 27 different cells. In all, 14,546 generated images were scored, with one answer per image.

The light is tested every 15 degrees (24 directions) with the square window of S2a. The fine part is the image minus a Gaussian of 3 pixels; in a part "alone" the other part is replaced by its mean. D has one image per cell. T has one place per cell, at most 80; 7 (ascending) and 16 (descending) of its cells are new ground. Checked without the model: brightness follows the slopes with a correlation of 0.81 and 0.78 for one date, 0.84 and 0.82 for the mean of three, and 0.00 and -0.02 for what is special to one date.

**Gates and controls.** I3: the four mirrors with exactly one interpolation, as many as in the test. On F the labels must be those of S1, and O must be right in at least 90%. Passed: O 96.7 and 97.5%, E 100 and 94.9%, N 18.0 and 8.9%, R 11.5 and 6.3% (ascending, descending). The label "no relief found" comes before all others.

**Outcome rules.**

- Light. NO VERDICT if I3 fails. NOT CONFIRMED if one of the 16 directions at 15, 30, 45 and 60 degrees has another label than predicted on F, in either pass. NO CLAIM if D shows an opposite label. Otherwise CONFIRMED.
- Bands. FINE BAND if the sign follows the fine part in all mixed images, the fine part alone is right for O and inverted for N, and |r| on the fine terrain is at least 0.10 above that on the coarse terrain. The sentence "the coarse part alone gives no relief" may be added only if this holds in every combination.
- Dates. TERRAIN if the sign follows the mean of the three dates, GRAIN if it follows what is special to one date. The complete rule: the image is the mean of three dates plus what is special to the first date; each part is untouched (O) or mirrored (N). NOT TESTABLE if O+O is not right or N+N is not inverted in one of the passes. TERRAIN: O+N right and N+O inverted. GRAIN: O+N inverted and N+O right. NO READING for anything else, as also for the bands. The mean alone is reported: untouched 98.7 and 100% right, mirrored 9.1 and 8.8%. Even with TERRAIN, small slopes may only be named as the likely carrier, because radar shadow and layover also stay the same between dates.

**Our predictions before.** CONFIRMED 85%, FINE BAND 80%, TERRAIN 75%.

**Fixed for the report.** The result of S2a stays NO VERDICT and is reported first in any paper. The three verdicts stand alone, and a failure of one is reported next to the others. No threshold, set or arm is changed after the first answer is seen. If CONFIRMED, the text speaks of 15 to 60 degrees from the line, of Sentinel-1 and of TerraMind only, and never says "always from below".

**Outcome.**

- **Light: CONFIRMED.** All 64 combinations (16 directions, two passes, F and D) have the predicted label. Light from the lower half: 83.6 to 100% right. Light from the upper half: 0 to 14.8% right. Exactly on the line, 54.4 to 98.4% are right. Closer than 15 degrees to the line and beyond 60 degrees the test makes no claim. Another kind of interpolation gives the same four labels per pass.
- **Bands: FINE BAND, without the added sentence.** In the mixed images the median |r| on the fine terrain is 0.57 to 0.69 above that on the coarse terrain. The fine part alone is right in 96.7 to 100% for O and in 1.0 to 8.2% for N. The coarse part alone gives no relief in seven of eight combinations. In the eighth (D, descending, O) the gap is 0.11 and the label is right (90.7%). So the added sentence is not allowed.
- **Dates: NO READING.** The two pure controls hold: 100 and 100% right for the untouched image, 2.6 and 0% for its mirror. But both mixed images come out right: mean untouched with one date mirrored 85.7 and 71.2%, mean mirrored with one date untouched 87.0 and 81.2%. The first fits TERRAIN, the second fits GRAIN.

Descriptive, planned in the rules: with a narrower fine part (Gaussian of 1 or 1.5 pixels) no relief is found; with 2 pixels it is (O 86.9 and 93.7% right, N 6.6 and 17.7%).

**Notes and changes after the first hash.** No rule was changed. After the start of the run and before any answer was read, a script was added that counts flat answers. Result: 100 of 14,546 answers are flat; 20 of 176 combinations have more than 2%; the highest is 7 of 79. The time between neighbouring dates in set T is 83 to 192 days (from the log).

**Known weaknesses.** F has few cells, so its intervals are wide. D is no independent evidence: the plan called it other images from cells used before, but only the 230 test and 40 tuning images of S2a had been excluded, and 195 of its 199 images are test images of S1. They had been read there, and at exact quarter turns in arm A of S2a. This was found afterwards. The verdict rests on F, which shares no cell with S1 or S2a. The mean of three dates still holds a third of the grain. For the question on dates only the two pure readings had a name, so a mixture could only end in NO READING. Snow, leaves and soil water also change between dates.

---

### S2b2. The same scenes on UTM and on Equi7, first version

Machine: laptop with an Apple GPU. **This test was not testable by its own rule.**

**Question.** Does TerraMind invert a real Sentinel-1 image that nobody mirrored, only because it is on another standard map grid?

**Data and units.** The Equi7 grid is used for Sentinel-1 products. Three regions were chosen from geometry and from a public catalogue that shows which passes exist; no image was opened:

| Region | Light on UTM | Light on Equi7, ascending | Light on Equi7, descending |
|---|---|---|---|
| Yukon, Ogilvie Mountains | below the line | above: predicted **inverted** | below: predicted right |
| Iceland, north | below the line | above: predicted **inverted** | below: predicted right |
| Kamchatka, middle | below the line | more than 60 degrees below: reported only | above: predicted **inverted** |

Boxes and predicted light in degrees below the line (negative: above it):

| Region | Box | UTM, ascending / descending | Equi7, ascending / descending |
|---|---|---|---|
| Yukon | 140 to 138 W, 64.4 to 65.2 N | 7 to 16 / 8 to 17 | -28 to -22 / 45 to 52 |
| Iceland | 19.6 to 18 W, 65.5 to 66.0 N | 7 to 17 / 8 to 17 | -30 to -23 / 47 to 54 |
| Kamchatka | 157 to 159 E, 54.5 to 56.0 N | 7 to 12 / 9 to 14 | 62 to 68 / -47 to -41 |

The range of the claim is 15 to 60 degrees. No other region of the Asian grid was found with angles in this range and both passes: Hokkaido and the Japanese Alps have descending scenes only, Sikhote-Alin and Dzhugdzhur none in that time.

The failing pass must change between the regions. 48 test and 12 tuning places per region, relief of at least 100 m, mean height at most 1,800 m, at most 20% water and 20% snow or ice, chosen from heights and land cover before any radar image was requested. The earliest complete scene of summer 2023 per place and pass. Both versions come from the same pixels with one interpolation each. Blocks of 0.1 x 0.2 degrees are the unit. Four answers are averaged.

**Rules for the choice.** One candidate per 0.05 x 0.1 degrees; the 60 lowest hashes per region, the last 12 for tuning. With fewer than 30 test places a region is not testable. Scenes from 15 June to 15 September 2023 that are at least 99.9% complete, in the UTM zone of the box; only if none passes, the earliest of a neighbouring zone. A place without a good scene in both passes is dropped with both passes. No choice by eye and no second try.

**Gates and controls.**

| Gate | Threshold | Result |
|---|---|---|
| G0, 12 tuning places, no model: direction read from brightness and slopes against the computed one | median difference at most 5 degrees for each region, pass and grid | **failed** in Yukon (ascending -6.0 on UTM, -7.3 on Equi7) and Kamchatka (descending 5.1 on Equi7); passed in Iceland (largest 4.6) |
| D1: brightness rises on slopes that face the radar | at least 70% | passed: 100% in all 12 combinations |
| T0: tokenizer keeps the sign | at least 95% | Iceland 100%; the other regions were not run |

**Outcome rule.** REAL INVERSION if the gates pass, the six UTM combinations are right and the five Equi7 combinations have the predicted labels. PART if this holds for Kamchatka and one other region. NOT SEEN if a combination predicted as inverted is right. WRONG PLACE if one predicted as right is inverted. NOT TESTABLE if less than Kamchatka and one other region is left. Otherwise no claim.

The complete table, first rule that fits. It is used again in S2b3 and for the grids in S3 and S5. Relief must be found in a combination (gap of |r| at least 0.10).

| Outcome | Rule |
|---|---|
| NOT TESTABLE | anything that leaves less than Kamchatka and one other region |
| NOT SEEN | UTM right, but a combination predicted as inverted is right |
| WRONG PLACE | a combination predicted as right, inside the range, is inverted |
| REAL INVERSION | gates pass, the six UTM combinations are right, the five on Equi7 have the predicted labels |
| PART | the same for Kamchatka and one other region, while the third fails a gate, has too few places or is not right on UTM. Said for these two only |
| no claim | anything else, all numbers are reported |

The rule of G0 says "otherwise stop before any test image". It was applied to each region by itself, so Iceland was run. To be reported whatever comes out: the share of places whose sign differs between the grids, per region and pass; the error in metres on both grids; Kamchatka ascending; the number of flat answers.

**Our prediction before.** REAL INVERSION 70%, PART 12%.

**Outcome: NOT TESTABLE.** The limit of 5 degrees was not changed. The model was run on Iceland only. There, over 48 places: ascending 97.9% right on UTM and 0% on Equi7; descending 97.9% right on both. These numbers carry no verdict.

**Notes and changes after the first hash.** Note 1, before any image was requested. S2r had been confirmed, which was a condition of the start.

- The UTM version is moved by a random fraction of a pixel and not by half a pixel, to match Equi7. This was checked on the 40 tuning images of S2a: 97.5% right, limit 90%.
- On the same 40 images half a pixel gave 100% right (median r 0.967) and the random fraction 97.5% (0.970). So they show no difference. Of the strength of the fine part, 84% and 90% are left.
- Pixels are requested exactly as delivered, so that no hidden interpolation is added.
- The order of the verdict table was fixed.

No prediction, gate limit or verdict rule changed. The list of places was hashed as well.

**Known weaknesses.** Gate G0 was badly designed (section 4). We moved the scenes to Equi7 ourselves; no finished product was used. The true heights come from the height model that TerraMind was trained on. This does not matter for the sign.

The rules forbid the claim that a service is harmed: the finished global backscatter maps on Equi7 average all passes, and the flood service on Equi7 masks steep ground. A change of grid is a rotation, so this is the mechanism of S1 and S2a without a mirror, not a new one.

---

### S2b3. The same with a repaired gate

Machine: laptop with an Apple GPU. **S2b3 is a repeat with a new gate. It does not change the result of S2b2.**

**Question, data and units.** As S2b2: the same places, arrays, model, seeds, labels, predictions and verdict table.

**What changed: only the gate on the light.**

| Gate | Threshold | Result |
|---|---|---|
| G1, all 60 places: direction read from the incidence angle delivered with each scene, which holds no terrain | median difference at most 5 degrees per region and pass | passed: largest 2.0 |
| G2: the turn between the two grids, read from the images | median difference at most 5 degrees | passed: largest 2.0 |
| D1, T0 | as before | passed: 100% everywhere |

The old gate G0 is reported beside them. It still fails.

**Outcome rule.** The table of S2b2. In addition a **blind reading**: every combination of Yukon and Kamchatka alone must have its predicted label.

**Fixed for the report.** The paper says first that the first version stopped at its gate, why, and that the gate was replaced before any answer of the model on the two regions that had failed. If the verdict over three regions is positive and the blind reading is not, this is said in the same sentence. The old gate is reported beside the new ones. The verdict uses the new run on Iceland, and any difference to the first run is reported.

**Our prediction before.** Unchanged: REAL INVERSION 70%, PART 12%.

**Outcome: REAL INVERSION.** The blind reading holds as well.

| Region | Ascending, UTM | Ascending, Equi7 | Descending, UTM | Descending, Equi7 |
|---|---|---|---|---|
| Yukon | 100% (r 0.93) | **0%** (r -0.97) | 100% (r 0.88) | 100% (r 0.97) |
| Iceland, seen before | 95.8% (r 0.84) | **0%** (r -0.82) | 97.9% (r 0.73) | 97.9% (r 0.92) |
| Kamchatka | 100% (r 0.88) | 95.8% (r 0.93), outside the range, reported only | 100% (r 0.92) | **0%** (r -0.96) |

Share of the 48 places with the right sign, median r in brackets. In the three inverted combinations the median error in height is 142, 127 and 119 m, against 44, 57 and 25 m for the same scenes on UTM. Places whose sign differs between the two grids: 100, 95.8 and 100% in the three inverted combinations, 0, 4.2 and 4.2% in the other three. Between the two runs on Iceland the share right moves by at most 2.1 points, because of one flat answer. No label changes.

**What was known when the rules were fixed, and what was changed after.**

In this order:

- The gate of S2b2 fails. A check without the model looks for the reason.
- The locked program of S2b2 runs the model on Iceland. The answers are not opened yet.
- Meanwhile the rules of S2b3 are hashed. All values of the old and of the new gate were already known. So the new gate was known to pass. Passing it is no independent evidence. No answer of the model for Yukon and Kamchatka existed.
- The Iceland answers of S2b2 are opened, before the run of S2b3. All four combinations were as predicted.
- Note 1: with all 60 places the old gate fails too, so "12 places were too few" is not the whole story. The lean of the reading never moves the light across the horizontal line at any of the 60 places of a region.
- The numbers of this note: the old reading, as a median of 60 places, is off by -5.2 to 5.0 degrees. The light is at least 8.5 degrees from the line on UTM and at least 23.1 degrees on Equi7. This was named as the main reason why the gate may be replaced, and the new reading from the incidence angle as the second.
- Note 2: Yukon and Kamchatka are called blind, Iceland is called seen before. The blind reading is added as a condition for the main sentence. It was written after Iceland had been seen. It makes the claim harder, not easier.
- The run of S2b3 starts.

**Known weaknesses.** The gate was replaced after it had failed. The reading of the light leans by 2 to 5 degrees to the south, and the cause is open. One model, one satellite, summer scenes, three regions. The intervals have no width where all 48 places agree; the exact upper limit for 0 of 48 is 8.7%.

---

### S3, part U-Net. Do ordinary height networks do the same?

Trained on the laptop with an NVIDIA RTX 3060, read on the laptop with an Apple GPU.

**Questions.**

- Q1. Does a height network trained on north-up Sentinel-1 images invert when the light comes from the upper half?
- Q2. Is the way of training the cause? The networks differ only in the mirrors and turns during training.
- Q3. Is the direction of the radar, given as input, enough?

**Data and units.** Images of the TerraMesh validation part with relief of at least 40 m: 1,824 for training, 448 for tuning and 936 for testing. Cells closer than 25 km stay in one group and in one part; the nearest images of two parts are 26.9 km apart. The verdict uses the 448 test images with relief of at least 100 m (224 per pass, from 38 ascending and 40 descending groups). The second test set is the 144 places of S2b3 on both grids. The network is a U-Net with random start weights. Four ways of training (asis, ew, all8, light), three seeds each, 40 epochs. The answer is the mean of the three height maps. Groups are the unit on the test images, blocks on the grids.

**Details.** Latitudes up to 60 degrees. A fixed hash of the group decides: 5 of 20 values are for testing, 3 for tuning, the rest for training. The 144 places are at least 1,640 km from any image of TerraMesh. Input: VV and VH, in light also the sine and cosine of psi. Target: the true heights without their plane, divided by their spread; mean square error. Order, crops and start weights are the same in asis, ew and all8 for the same seed.

**Gates and controls.**

- Gate L, tuning images, asis: share right at least 0.80, gap of |r| at least 0.10, size of the answers at least 0.20. Passed: 99.6%, 0.79, 0.90.
- Control of Q3: the same network is told psi + 180 degrees. All answers must invert.
- Both machines must give the same answers. On 16 tuning images the share right is equal and the maps differ by at most 0.002 of the relief.

**Outcome rules** (as they stood after Note 2).

| Question | Outcome | Rule |
|---|---|---|
| Q1 | NOT TESTABLE | gate L failed, or O or E is not right in one of the passes |
| Q1 | SAME INVERSION | N and R inverted in both passes; O and E right |
| Q1 | ONLY TERRAMIND SO FAR | N and R right in both passes |
| Q1, grids | the table of S2b2 | word for word |
| Q2 | TURNS DECIDE | asis: N and R inverted. all8: not inverted, and the relief with its sign higher by at least 0.30, lower bound above 0.15, in both passes |
| Q2 | OUR EXPLANATION IS WRONG | all8: N and R still inverted |
| what is left in all8 | TRUE CUE / SIGN LOST / NOTHING LEARNED / mixed | all four right / every combination unclear or without a side / gap below 0.10 / other |
| Q3 | NO VERDICT | told the opposite direction, the network does not invert everywhere |
| Q3 | DIRECTION IS ENOUGH | O, E, N, R right in both passes, and the eleven grid combinations of the verdict right |
| Q3 | ONLY ON MIRRORED IMAGES | O, E, N, R right in both passes, but not all of the eleven grid combinations |
| Q1, Q2, Q3 | no claim | anything else; all numbers are reported |

"The missing information" may be written only if all8 is not right everywhere.

**Further rules.** If all8 ends as SIGN LOST or NOTHING LEARNED, the U-Net is trained once more with four times the steps, and both results are reported. If gate L fails a second time, this part is NOT TESTABLE. all8 has no gate. The brightness check D1 (at least 70%) holds as before. Test images and grids are opened once, when all training is finished and gate L has passed. The network after the last epoch is used; nothing is picked. Reported in every case: the two passes apart, and each seed apart (`seeds` and `real_seeds` in the result file). If the labels under the rule before Note 2 differ from the new ones, the paper gives both.

**Our prediction before.** Gate L passed 85%; N and R inverted 90%; REAL INVERSION on the grids 65%; TURNS DECIDE 85%; then TRUE CUE 45%, SIGN LOST 35%, other 20%; DIRECTION IS ENOUGH 60%.

For Q3 also: ONLY ON MIRRORED IMAGES 25%, NO VERDICT 10%. The predictions on the inversion hold if gate L is passed. The first plan also gave predictions for the encoders: Copernicus-FM passes gate L 85% and then inverts 85%; THOR and Galileo 80% and 80%.

**Outcome.**

| Training | O and E | N and R | Three critical combinations on Equi7 | Other nine |
|---|---|---|---|---|
| asis | 97.3 to 100% | 0.4 to 5.4% | 0, 2.1, 0% | 97.9 to 100% |
| ew | 99.1 to 100% | 0.9 to 2.7% | 0, 2.1, 0% | 95.8 to 100% |
| all8 | 71.9 to 79.0% | 70.5 to 76.3% | 79.2, 50.0, 60.4% | 47.9 to 85.4% |
| light | 99.6 to 100% | 99.6 to 100% | 100, 100, 100% | 100% |
| light, told the opposite | 0% | 0% | 0, 0, 0% | 0% |

The critical combinations are Yukon ascending, Iceland ascending and Kamchatka descending.

- Q1, asis and ew: **SAME INVERSION**. Grids: **REAL INVERSION** for both.
- Q2: **TURNS DECIDE**. Gain of 0.86 to 0.95 in relief with its sign, lower bounds 0.79 to 0.87.
- Left in all8: **TRUE CUE** by the rule, but weak. The median r is 0.22 to 0.33 and the size of the answers 0.31 of the true relief. On the two grids only one of twelve combinations is labelled right.
- Q3: **DIRECTION IS ENOUGH**. Because all8 is labelled right without the direction, the words "the missing information" are not allowed.

**Notes and changes after the first hash.** All were written before any network of S3 saw a real image.

- Note 1. Q3 and the repair of TerraMind were added. A second try with four times the steps was allowed for a network that fails gate L. It was never needed.
- Note 2. In a self-test on made-up ground, a network without any cue leaned to one side by chance. Its answers had only 0.03 of the true size, but the share of right signs does not show that. The label "no side taken" (size below 0.20) was added. Gate L now asks for this size too, and Q2 is measured on the relief with its sign instead of the share. The limit 0.20 follows from the 0.60 of the labels. The verdicts under the old rule were computed too: they are all the same.
- Note 3. Which machine does what. The training did not change.

**Known weaknesses.** Tuning and test images come from the same files as S1 to S2r. The networks had not seen them, but results on them were known. The same holds for the 144 places, where the answers of TerraMind were known. That a network trained under one light inverts under the opposite light is not surprising by itself; the weight lies on Q2 and Q3. The networks are ours. The result does not show how TerraMind was trained.

The rules also ask to say: this is no evidence for the result on TerraMind; it does not show that turned radar images are correct images, nor that published work with or without turns is wrong. Said before the run: all8 and light show the network eight directions, and the light on Equi7 lies between them.

---

### S3, repair. TerraMind repaired without training

Rules: Note 1 of S3, point 2. Machine: laptop with an Apple GPU.

**Question.** If the light is above the horizontal line, mirror the image north-south, run the model and mirror the answer back. Otherwise change nothing. Does this remove the inversion? The rule uses only the direction of the radar, never the heights.

**Data and units.** The 144 places of S2b3, with the same weights and seeds. The rule touches three combinations, all on Equi7: Yukon ascending, Iceland ascending, Kamchatka descending. All had 0% right before.

**Gates and controls.** The tokenizer must keep the sign of the mirrored true heights in at least 95%. Passed: 100%.

**Outcome rule.** REPAIR WORKS if the three combinations are right. REPAIR FAILS if one is still inverted. Otherwise no claim.

**Our prediction before.** REPAIR WORKS 93%.

**Outcome: REPAIR WORKS.**

| Combination | Right before | Right after | Median error before / after / on UTM |
|---|---|---|---|
| Yukon ascending | 0 of 48 | 48 of 48 | 142 / 24 / 44 m |
| Iceland ascending | 0 of 48 | 48 of 48 | 127 / 26 / 57 m |
| Kamchatka descending | 0 of 48 | 48 of 48 | 119 / 25 / 25 m |

**Notes and changes after the first hash.** None to the rule. The run was stopped once by its own check, because the machine was in use, and started again. The verdict came before that of the U-Nets.

**Known weaknesses.** The places are not new. The light was at least 23 degrees from the line; near the line a mirror cannot help. The repair needs the direction of the radar and cannot be used on mosaics of several passes. On our own mirrored images it would only give back the untouched image, so they are no test of it.

---

### S3, part Copernicus-FM. A head on a frozen encoder

Rules: those of S3 with Notes 2, 4 and 5. Machine: laptop with an Apple GPU for everything.

**Question.** Q1, Q2 and Q3 again, for a small height head on the frozen features of an encoder made by another team.

**Data and units.** The same images, places, crops, turns, seeds and steps as for the U-Nets. Encoder: Copernicus-FM base, kept fixed. The head reads four of its blocks. Ways of training: asis, all8 and light. In light the direction goes to the head only.

**Details.** The head takes blocks 3, 6, 9 and 12 side by side, reduces them to 256 channels and enlarges them in three steps to 112 x 112 heights. The encoder gets VV and VH with the scaling of its authors; position, date and area are given as unknown. By its public training code, its own pretraining used east-west mirrors only.

**Gates and controls.** Gate L as before. Passed: 98.7% right, gap 0.77, size 0.87. The same control with psi + 180 degrees.

If gate L fails with the frozen encoder, the whole network is trained once at a rate of 1e-4 and gate L is read again; if it fails again, this part is NOT TESTABLE. This was not needed. This part is a repeat on another network, not a new question; for Q2 the U-Net decides. ew is not run. The absolute numbers are never compared with those of the U-Nets, because machines and networks differ.

**Outcome rule.** The tables of the U-Net part.

**Our prediction before.** Gate L passed with frozen features 75%; SAME INVERSION 85%; REAL INVERSION 65%; TURNS DECIDE 80%; left in all8: SIGN LOST 50%, TRUE CUE 25%; DIRECTION IS ENOUGH 55%.

Gate L after the second try 90%. The other predictions hold if gate L is passed.

**Outcome.**

| Training | O and E | N and R | Three critical combinations on Equi7 | Other nine |
|---|---|---|---|---|
| asis | 99.6 to 100% | 3.1 to 10.3% | 2.1, 2.1, 0% | 97.9 to 100% |
| all8 | 89.3 to 98.2% | 89.3 to 97.3% | 85.4, 77.1, 83.3% | 87.5 to 100% |
| light | 100% | 100% | 100, 100, 100% | 100% |
| light, told the opposite | 0% | 0% | 0, 0, 0% | 0% |

- **SAME INVERSION**, **REAL INVERSION** and **TURNS DECIDE** (gain 1.17 to 1.20, lower bounds 1.03 to 1.07).
- Left in all8: **TRUE CUE**, and here it is strong. Median r 0.78 to 0.86, size 0.69 to 0.76, all twelve grid combinations labelled right. This point was not as predicted.
- **DIRECTION IS ENOUGH**; again the words "the missing information" are not allowed.
- The rule before Note 2 gives the same verdicts.

**Notes and changes after the first hash.**

- The first version of the plan had three encoders: Copernicus-FM, THOR and Galileo. Note 4 says that only Copernicus-FM is run. **THOR and Galileo were never tested.** The results of the U-Nets were known at that time.
- Note 4 also fixed the details of the head and added the regime light. No number of this part existed.
- Note 5, technical: one layer of the encoder is computed once on the processor, because the graphics card does not support its number format. The features agree with the published code to 4e-5 of their spread.
- The run was stopped before the first network was trained, to let another gate go first, and was then started again.

**Known weaknesses.** The head is ours. The result is that such heads invert, not that Copernicus-FM does. The encoder saw a height model in its pretraining, so the strong all8 does not show that the cue is in the image alone. S5 was made for this reason. The loss of all8 was still falling at the end of the training.

---

### S4. Gate for images with 20 m pixels

Machine: laptop with an Apple GPU. **The gate failed, and the test behind it was dropped.**

**Question.** Single Sentinel-1 passes are published on the Equi7 grid, but with 20 m pixels. TerraMind learned 10 m. Can it read 20 m images at all? Only then would a test on the published product make sense.

**Data and units.** The 40 tuning images of S2a, averaged to 20 m and enlarged again to 10 m. Four answers are averaged.

The power is averaged over 2 x 2 pixels, rounded to 0.1 dB as in the published files, and enlarged by one bilinear step. If the gate fails, the product is not fetched for TerraMind, and only a test with a U-Net trained at 20 m is planned.

**Outcome rule.** The gate passes if at least 90% of the 40 images are right. If not, TerraMind cannot be tested at 20 m. Reported without a condition: the same images at 10 m, and at 20 m mirrored north-south.

**Our prediction before.** Passes: 75%.

**Outcome: the gate FAILS.** This was not as predicted.

| Images | Share right | Median r |
|---|---|---|
| 10 m | 97.5% | 0.98 |
| 20 m | **72.5%** | 0.34 |
| 20 m, mirrored | 45.0% | -0.12 |

At 20 m TerraMind finds almost no relief, upright or upside down. The threshold was not changed, and no other way of enlarging was tried. TerraMind was never tested on the published product.

**Notes and changes after the first hash.** None. The rules were hashed when the run was started.

**Known weaknesses.** 40 images that had been used for other gates. One way of enlarging. The outcome fits S2r, where the relief is read from fine detail.

---

### S4b. A U-Net on a published Equi7 product

Machine: laptop with an Apple GPU. **This test was not testable by its own rule.**

**Question.** The grid tests used scenes that we moved to Equi7 ourselves. Does an ordinary height network invert on an Equi7 image that somebody else published? The test says nothing about TerraMind.

**Data and units.** The U-Net of S3, trained again on images with 20 m pixels: asis and light, three seeds each. Images: collection SENTINEL1_SIG0_20M (TU Wien and EODC), summer 2023, pixels exactly as published, no interpolation. Up to 48 places per region by the place rules of S2b2, at least 30 for a main or control set. Blocks are the unit.

| Region | Pass | Median light below the line | Role | Places |
|---|---|---|---|---|
| Alaska Range | ascending | -32 | main, predicted inverted | 48 |
| Koryak Mountains | descending | -53 | main, predicted inverted | 48 |
| Japanese Alps | descending | -20 | main, predicted inverted | 48 |
| Alaska Range | descending | 55 | control, predicted right | 45 |
| the three main scenes turned to UTM | | 8 to 12 | three controls, predicted right | 48 each |
| Koryak Mountains | ascending | 78 | reported | 48 |
| Ötztal Alps, Jotunheimen | ascending | 0 and -4, on the line | apart from any verdict | 23 and 48 |
| Ötztal Alps, Jotunheimen | descending | 20 and 24 | apart from any verdict | 25 and 48 |

**Places and scenes.** Boxes: Koryak Mountains 166.0 to 168.5 E, 61.0 to 62.0 N; Japanese Alps 137.4 to 138.2 E, 35.8 to 36.7 N; Ötztal Alps 10.4 to 11.6 E, 46.7 to 47.1 N; Jotunheimen 7.6 to 9.0 E, 61.3 to 61.9 N; Alaska in Note 1. Per region the Equi7 tile with the most candidate places; per pass the scene whose published outline holds most of them, the earliest if equal, from 15 June to 15 September 2023. The first 48 places in hash order are taken. A place with more than 0.1% empty pixels is passed over. The true heights are Copernicus GLO-30.

**Gates and controls.**

- Gate L, once: share right at least 0.80, gap at least 0.10, size at least 0.20. Passed: 89.5%, 0.54, 0.65. No image of the product was to be opened before this.
- If gate L fails, the test stops, no image is opened, and there is no second try. The six networks are trained from the start on images averaged to 20 m and rounded to 0.1 dB (128 x 128 pixels) and scored at 40 m. The 10 m networks are not tried.
- Images: at least 30 places, and brightness as expected in at least 70%. Passed: 45 to 48 places, 100%.
- Four controls must be right: Alaska descending on Equi7, and the three main scenes on UTM.

**Outcome rule.** NOT TESTABLE if a gate or a control fails. PUBLISHED PRODUCT INVERTS if asis is inverted in all three main sets. Otherwise no claim. Only after a positive first verdict: DIRECTION CURES IT THERE TOO, if light is right in the three main sets and in Alaska descending.

The first rule that fits counts. "All three" has no exception: it is no claim also if only Japan fails. If light is not right in all four sets of the second question, there is no claim there. Always reported: the numbers of the three main sets, light told the opposite direction, the sets outside the range or apart, each seed (`seeds` in the result file), and the test images of S3 at 20 m as O, E, N and R. Even a positive result would not allow a statement about TerraMind, about a fault of the product or about harm to a service.

**Our prediction before.** Gate L 90%; controls hold 85%; three main sets inverted 80%; light right there 85%; Alps and Norway ascending between 40 and 90% right.

**Outcome: NOT TESTABLE.** Alaska descending was right at 62.2% of the places, interval 45 to 77%. The label is unclear, and the control asks for right. The other three controls held (81.2, 85.4 and 89.6%). The second question was therefore not asked.

Reported without a claim:

- asis in the main sets: 20.8% (Alaska ascending), 8.3% (Koryak descending), 2.1% (Japan descending). All three are labelled inverted.
- light: 91.1 to 100% right in all nine published sets. Told the opposite direction: 0 to 4.4%.
- On the line: 60.9% (Ötztal Alps) and 60.4% (Jotunheimen), both unclear.
- The 20 m network inverts less cleanly than the 10 m one. On the test images of S3 at 20 m, N and R are right in 34.4 to 41.1% and labelled unclear.

The test was not repeated, and no rule was changed.

**Notes and changes after the first hash.** Note 1, before any pixel of the product was fetched or opened.

- The box in Alaska was moved to the east within the same mountains (148.2 to 145.6 W, 62.8 to 63.7 N). The catalogue has no ascending scene for the first box (152.0 to 149.5 W) in the summer of 2023.
- Predicted light on Equi7 in the new box: 29 to 36 degrees above the line (ascending) and 52 to 59 below it (descending). In the first box the descending light was 55 to 62 below, partly outside the range of 15 to 60 degrees. Roles, rules and predictions did not change.
- The outlines of the scenes come from another public catalogue, because the first one gives only the outline of the map tile. Entries whose source scene has another date than the entry are left out.
- The distance to the track is read from the outline of the scene and not from the incidence angle. The two ways differ by 0.17 degrees at most on the 360 images of S2b2.
- The Ötztal box has only 25 usable places. It stands apart from the verdict.

**Known weaknesses.** One network type. It is weaker at 20 m, as the gate already shows. The product was read in five regions only. In Koryak descending the direction read from the brightness differs from the computed one by 10 degrees; this reading was not a gate here.

---

### S5. Is there a cue to the side of the light in the image?



**Question.** With all mirrors and turns in training and no direction given, the head on Copernicus-FM finds the side of the light and the U-Net hardly does. Either the image holds a cue and the U-Net was too weak, or the encoder brought something from the heights it saw in its pretraining. S5 repeats the question with two networks that never met heights before our training.

**Data and units.** The test images and the 144 places of S3. They are not new to us.

**Outcome rule for each part.** **CUE IN THE IMAGE** if all three conditions hold for all8:

1. O, E, N and R are labelled right in both passes;
2. the median r is at least 0.5 in each of these eight combinations;
3. at least 10 of the 12 combinations on the two grids are labelled right.

The two parts have separate verdicts. Both are always reported together, because there are two chances. If neither succeeds, the question counts as not settled. It would not follow that the cue came from the heights.

**What follows for the paper.** After CUE IN THE IMAGE: the image holds a cue that a network without any heights in its pretraining can find; its origin stays unknown. Otherwise: it is not known whether the cue comes from the image or from a pretraining with heights. The first version said that one success is enough for the first sentence, and that two failures do not prove the cue absent, because 1,824 images may be too few. Note 1 replaced this by the report of both verdicts.

**What was known.** All results of S3. The limits 0.5 and 10 of 12 were set after seeing them.

**Notes and changes after the first hash.** Note 1, before either part was run.

- Two separate verdicts instead of a joint one.
- Part B is not compared with the U-Net of S3, because machine and network differ. Its second outcome is now NOT SHOWN WITH THIS ENCODER.
- Gate L for part B is tried once. The second try was removed.
- The possible overlap of the pretraining images with the test images is named, and so is what is assumed about the input of the encoder.

#### Part B. Head on SSL4EO-S12

Machine: laptop with an Apple GPU.

**Network.** The head of the Copernicus-FM part, without the direction, on a frozen encoder that was pretrained on Sentinel-1 images only: a masked autoencoder that learned to fill in hidden patches. Regimes asis and all8, three seeds each.

**Gate.** L on asis, once; if it fails, NOT TESTABLE. Passed: 99.6% right, gap 0.78, size 0.88.

**Outcome rule after Note 1.** CUE IN THE IMAGE as above. **NOT SHOWN WITH THIS ENCODER** otherwise. NOT TESTABLE if gate L fails. The first version had NOT SHOWN WITHOUT HEIGHTS, with the comparison against the U-Net of S3 that part A uses, and "no claim" for the rest. asis is reported by the table of Q1 as one more encoder.

**Our prediction before.** CUE IN THE IMAGE 50%, not shown 20%.

**Outcome: CUE IN THE IMAGE.**

- O, E, N and R are right in both passes: 84.4 to 92.0%.
- Median r 0.80 to 0.85; size of the answers 0.62 to 0.72.
- 11 of 12 grid combinations are labelled right (66.7 to 97.9%). The twelfth, Kamchatka descending on Equi7, is at chance: 47.9%, median r -0.12, unclear.
- asis on the same encoder: SAME INVERSION (O and E 99.1 to 100%, N and R 2.7 to 7.6%) and REAL INVERSION (0, 0 and 0% in the critical combinations, 97.9 to 100% in the other nine).

**Known weaknesses.** The encoder may have seen the test images themselves, without heights, because they come from the same source. The two grids, with other places from 2023, matter for this reason; there the network is weaker. How the images were scaled for this encoder is known for its Sentinel-2 version and assumed for Sentinel-1, because that program is not public. What the cue is remains unknown. The result file also holds a comparison with the U-Net of S3 (`gain`). By Note 1 it is not used.

Known from public code: the means and spreads of VV and VH, and a scaling from 2 spreads below to 2 spreads above the mean onto whole numbers from 0 to 255. Assumed: that this scaling, the division by 255 and the mirrors of the Sentinel-2 program (east-west only) were also used for Sentinel-1.

#### Part A. The U-Net with four times the steps

Trained on the laptop with an NVIDIA RTX 3060, read on the laptop with an Apple GPU.

**Network.** The U-Net of S3, all8, three seeds, 160 epochs (18,240 steps) instead of 40. Nothing else changes: images, order, crops, turns, loss and start weights. No pretraining and no direction.

**Gate.** None. Gate L is defined for asis only.

**Outcome rule.** CUE IN THE IMAGE as above. **NOT SHOWN WITHOUT PRETRAINING** if the share right or r does not improve on the U-Net of S3 with 40 epochs on the same images: for at least one of the two the lower bound of the difference is not above 0 in both passes. Otherwise no claim.

**Our prediction before.** CUE IN THE IMAGE 15%, NOT SHOWN 45%.

**Outcome: CUE IN THE IMAGE.** This was not as predicted.

- O, E, N and R are right in both passes: 91.1 to 96.0%.
- Median r 0.90 to 0.91; size of the answers 0.83 to 0.85.
- All 12 grid combinations are labelled right (75.0 to 97.9%).
- Against the same network after 40 epochs, on the same images: the share right rises by 15 points (interval 4 to 25) in the ascending and by 23 (14 to 33) in the descending pass, the median r by 0.48 and 0.57.

So the weak result of all8 in S3 came mostly from too short a training and not from the mirrors and turns themselves. No other network was trained for the longer time. The best that can be reached with or without the direction is therefore not known.

**Technical faults.** The program stopped at its first line, because a module was missing on that laptop. It was repaired before any training step. After the training, the first call that opens the test images stopped before it read a network, because links to the stored images were missing. Nothing else changed.

**Known weaknesses.** The test images and places are not new to us. What the cue is remains unknown. The question as it was fixed speaks of the side of the light. The tests show only that the networks give the relief its right sign without being told the direction. They cannot tell a cue to the side of the radar from a cue in the shape of the terrain itself, such as branching valleys. This was noticed after both verdicts; the rules do not mention it.

#### Control. The U-Net on images as they are, with four times the steps

Added after both verdicts of S5 were known (Note 2), before any network of it was trained.

**Question.** Does a longer training alone remove the inversion?

**Network.** The U-Net of S3, asis, three seeds, 160 epochs. Nothing else changes.

**Gate and rule.** Gate L of S3, once. INVERTS ALL THE SAME if the table of Q1 gives SAME INVERSION and the grids give REAL INVERSION. LONGER TRAINING REMOVES IT if O, E, N and R are right in both passes. NOT TESTABLE if gate L fails or O or E is not right. Otherwise no claim.

Any other result is reported in the same place, and Section 4.5 of the paper is written anew. The verdicts of parts A and B do not change.

**Our prediction before.** INVERTS ALL THE SAME 90%.

**Outcome: INVERTS ALL THE SAME.** As predicted.

- Gate L passed: 99.8% right, gap 0.81, size 0.90.
- O and E are right in 98.2 to 100%, N and R in 5.8 to 10.3% (all four labelled inverted): SAME INVERSION.
- On the two grids REAL INVERSION: 0, 2.1 and 0% in the critical combinations, 95.8 to 100% in the other nine.

A longer training on north-up images did not remove the inversion of our U-Net. The control says nothing about other networks or longer times.

---

### S7. Two training controls, added later

Trained on the laptop with an NVIDIA RTX 3060, read on the laptop with an Apple GPU. Both were added later.

**Questions.** (a) Does a U-Net fail the other way round when its training images are all mirrored north-south, so that the light always comes from the upper half? (b) Is the direction of the radar enough as an input, without mirrors and turns?

**Networks.** The U-Net of S3, 40 epochs, three seeds; nothing else changes. (a) *ns*: every training image and its heights mirrored north-south. (b) *light0*: images as they are, plus sine and cosine of the direction.

**Why.** The mirrors and turns of S3 also change the orientation of terrain, drainage and grain and the variety of the images, and the direction had only been given together with them. ns has one orientation, as asis, so the variety of the images is the same.

**Gate.** Gate L of S3 in the orientation of the training images, once.

**Outcome rules, first that fits.** Kamchatka ascending on Equi7 lies outside the range and is only reported.

| Network | Outcome | Rule |
|---|---|---|
| ns | NOT TESTABLE | gate L fails, or N or R is not right in one of the passes |
| ns | THE LIGHT IS NOT THE CAUSE | O and E right in both passes |
| ns | FAILS THE OTHER WAY ROUND | O and E inverted in both passes, and on the grids the three combinations with the light from the upper half right and the other eight inverted |
| ns | ONLY ON MIRRORED IMAGES | O and E inverted in both passes, the grids not as above |
| ns | NO CLAIM | anything else |
| light0 | NOT TESTABLE | gate L fails, or O or E is not right in one of the passes |
| light0 | DIRECTION ALONE IS ENOUGH | N and R right in both passes, and the eleven combinations on the grids right |
| light0 | ONLY ON MIRRORED IMAGES | N and R right in both passes, the grids not |
| light0 | DIRECTION ALONE IS NOT ENOUGH | N and R inverted in both passes |
| light0 | NO CLAIM | anything else |

light0 told the opposite direction is reported without a rule.

**What each outcome of ns means for the paper** (Note 1, before the training). FAILS THE OTHER WAY ROUND: the side of the light in the training images decides which images the U-Net reads upside down. ONLY ON MIRRORED IMAGES: the same, for the mirrored test images only. THE LIGHT IS NOT THE CAUSE: no sentence on a cause, and the explanation by the light goes from the whole paper. NO CLAIM or NOT TESTABLE: the light stays the simplest explanation, and the paper says that the control gave no clear answer.

**Also fixed before the training.** Both results are reported whatever comes out, marked as added later. light0 decides whether the paper may recommend the direction alone; until then it recommends it together with mirrors and turns, as tested. After FAILS THE OTHER WAY ROUND the paper adds that the mirror also turns terrain, drainage and grain upside down. After ONLY ON MIRRORED IMAGES it adds that the sentence does not hold on the two grids. After THE LIGHT IS NOT THE CAUSE it says that mirrors and turns in training remove the inversion and that we do not know why. After NO CLAIM or NOT TESTABLE the words "the cause" go from the heading of Section 4.5.

**Our predictions before.** ns: FAILS THE OTHER WAY ROUND 85%. light0: DIRECTION ALONE IS NOT ENOUGH 80%, NO CLAIM 12%, right on the mirrored images or everywhere 5%.

The reason written for light0: in training the direction only tells the pass, and the light is always in the lower half, so nothing teaches the network to use it.

**Outcome, ns: "FAILS THE OTHER WAY ROUND".** Gate L passed: 99.6% of the tuning images right, gap 0.79, size 0.90. Right on the test images, in %:

| Pass | O | E | N | R |
|---|---|---|---|---|
| Ascending | 3.6 | 1.3 | 98.7 | 96.9 |
| Descending | 1.3 | 5.4 | 100.0 | 100.0 |

On the grids the three combinations with the light from the upper half are right at 100.0, 97.9 and 100.0% of the places (Yukon and Iceland ascending, Kamchatka descending), the other nine at 0.0 to 12.5%. Kamchatka ascending on Equi7, outside the range, has 0.0%.

**Outcome, light0: "DIRECTION ALONE IS ENOUGH".** This was not as predicted. Gate L passed: 100%, gap 0.81, size 0.94. On the test images 99.6 to 100% are right in every orientation and pass. On the grids eleven of the twelve combinations have 100%, and Kamchatka descending on Equi7 has 83.3% (interval 70 to 96%), with a median r of only 0.32 and 0.35 of the true size. With all mirrors and turns as well (S3) these numbers are 100%, 0.96 and 0.92.

Told the opposite direction, 0% of the test images are right, and 0% of the places in eleven combinations. In the twelfth, Kamchatka ascending on Equi7, all places stay right (median r 0.67). There the light lies more than 60 degrees below the line, and the input no longer decides.

A possible explanation, thought of afterwards and not tested: the network uses only part of the direction. In its training cos psi hardly changes, and sin psi tells whether the radar stands on the left or on the right. The network otherwise has to find this in the image, and it stays true when the image is mirrored north-south. The verdict holds for the tested angles only; light from close to the upper edge of the image was not among them.

A second count with separate code gives the same shares (`results/posthoc/recount_S7.json`).

**Each network alone** (counted afterwards). The verdict reads the mean of three networks. In Kamchatka, descending, on Equi7 the three networks of light0 are right at 100.0, 12.5 and 95.8% of the places: one of the three still inverts them. Everywhere else each of them is right at 95.8% or more. This led to S10, which found it in one of ten networks. The networks trained with all mirrors and turns and the direction are right at every place, each alone.

**Known weaknesses.** All other results were known. The north-south mirror also turns terrain, drainage and grain upside down.

---

### S8. Two short tests, added later

Trained on the laptop with an NVIDIA RTX 3060, read on the laptop with an Apple GPU. Both were added later.

**Questions.** (a) *half8*: all mirrors and turns in training change the side of the light, but also the variety of the images and the orientation of terrain, drainage and grain. Does the variety repair the U-Net, or the side of the light? (b) *return*: does TerraMind read the relief right when the image is brought back to a north-up grid?

**Networks and images.** (a) The U-Net of S3, 40 epochs, three seeds, the same crops. Every training image is mirrored and turned as in all8, but only in the four of the eight ways that keep its light in the lower half: untouched, east-west mirror, one quarter turn and one diagonal mirror; which ones depends on the pass. The light then comes from the left, from the right or from near the lower edge. (b) The 144 places of S2b3, both passes. Scene to Equi7 by one bilinear interpolation, on the very pixels of the Equi7 version of S2b3 but 340 x 340 pixels wide; from there to the UTM pixels of the UTM version by one more. Model, seeds, four answers averaged and scores as in S2b3.

**Gate.** (a) Gate L of S3 on untouched tuning images, once, no second try. (b) None.

**Outcome rules, first that fits.**

| Test | Outcome | Rule |
|---|---|---|
| half8 | NOT TESTABLE | gate L fails, or O or E is not right in one of the passes |
| half8 | THE SIDE OF THE LIGHT DECIDES | N and R inverted in both passes, and the three combinations on Equi7 with the light from the upper half inverted |
| half8 | ONLY ON MIRRORED IMAGES | N and R inverted in both passes, the three combinations not all inverted |
| half8 | VARIETY IS ENOUGH | N and R right in both passes |
| half8 | NO CLAIM | anything else |
| return | RETURN WORKS | all six combinations of region and pass right |
| return | RETURN WORKS IN THE THREE COMBINATIONS ONLY | Yukon and Iceland ascending and Kamchatka descending right, another one not |
| return | RETURN WORKS IN PART | one or two of the three right |
| return | RETURN FAILS | none of the three right |

**What each outcome of half8 means for the paper.** THE SIDE OF THE LIGHT DECIDES: mirrors and turns that keep the light in the lower half do not remove the inversion. VARIETY IS ENOUGH: the section on the cause is written anew. NO CLAIM or NOT TESTABLE: said in one sentence.

**Our predictions before.** half8: THE SIDE OF THE LIGHT DECIDES 80%, NO CLAIM 8%, ONLY ON MIRRORED IMAGES 5%, NOT TESTABLE 5%, VARIETY IS ENOUGH 2%. return: RETURN WORKS 85%; a lower median r than after the mirror in all three combinations 80%.

**Outcome, half8: "THE SIDE OF THE LIGHT DECIDES".** Gate L passed: 99.8% of the tuning images right, gap 0.78, size 0.91. Right on the test images, in %:

| Pass | O | E | N | R |
|---|---|---|---|---|
| Ascending | 99.6 | 99.6 | 0.4 | 0.4 |
| Descending | 100.0 | 100.0 | 1.8 | 0.9 |

On the grids the three combinations with the light from the upper half have 0.0% each, the other nine 93.8 to 100%. Each of the three networks alone does the same (at most 2.1% in the three combinations). A second count with separate code gives the same shares for both tests (`results/posthoc/recount_S8.json`).

**Outcome, return: "RETURN WORKS".** Places right, median r and median error in metres:

| Region | Pass | Direct UTM version | Returned | After the mirror (S3, repair) |
|---|---|---|---|---|
| Yukon | ascending | 100.0%, 0.93, 44 | 100.0%, 0.88, 41 | 100.0%, 0.98, 24 |
| Yukon | descending | 100.0%, 0.88, 50 | 97.9%, 0.87, 49 | |
| Iceland | ascending | 95.8%, 0.84, 57 | 91.7%, 0.72, 63 | 100.0%, 0.97, 26 |
| Iceland | descending | 97.9%, 0.73, 66 | 91.7%, 0.73, 65 | |
| Kamchatka | ascending | 100.0%, 0.88, 39 | 100.0%, 0.85, 35 | |
| Kamchatka | descending | 100.0%, 0.92, 25 | 97.9%, 0.97, 25 | 100.0%, 0.97, 25 |

The second prediction did not hold: in Kamchatka the median r is not lower than after the mirror (0.972 against 0.967).

**Seen before the run.** The returned images were compared with the UTM version without the model: correlation of VV in dB at least 0.977, median 0.998. The scores of the new program give the stored numbers of S2b3 again.

**Known weaknesses.** All other results were known. (a) The terrain is never seen upside down with the light below, because this is impossible for one image. (b) The way to Equi7 and back is our own, with bilinear interpolation.

---

### S9. Independent scenes in twelve new regions

Machine: laptop with an Apple GPU. Added later. S2b3 has 17 scenes of 13 overpasses, and one scene holds most places of each critical combination.

**Question.** Does TerraMind invert the relief on Equi7 wherever geometry puts the light 15 to 60 degrees above the horizontal line, when every place comes from another overpass? Do the trained networks behave there as on the grids of S2b3?

**Regions, from geometry, relief and the list of scenes only.**

Looked at before: the map of the light on Equi7 (where_light.py) with relief, and the number of overpasses per region and pass in the summers of 2021 to 2024 in the public catalogue. No image. Left out for lack of scenes of one pass: Labrador, Newfoundland, West Greenland, Tahiti, polar Urals. Left out because the light there is less than 15 degrees above the line at most points: Scotland, Faroe Islands, Kyushu. The summer of 2021 is used because two satellites were in orbit and all twelve regions have both passes then.

| Continental grid | Region | Pass lit from the upper half |
|---|---|---|
| North America | Brooks Range, Alaska Peninsula, Hawaii | ascending |
| Europe | Azores, south-west and west of Ireland | ascending |
| Asia | Zagros, Alborz | ascending |
| Asia | Kolyma, Verkhoyansk Range, Sakhalin, Sikhote-Alin, Honshu | descending |

Boxes in the code. None overlaps with Yukon, Iceland or Kamchatka.

**Places.**

Raster of 0.05 by 0.1 degrees, in the order of a new hash. A point is taken if the light, for a radar 500 km away, lies 15 to 60 degrees above the line on Equi7 in the named pass; if it lies on the named continental grid; if relief, height, water and snow keep the rules of S2b2 (relief at least 100 m, mean height at most 1800 m, water and snow at most 20% each); if the catalogue lists both passes; and if it is at least 20 km from every place taken before in the region. Ten places per region in this order, six are used, the others are spares.

**Scenes, 15 June to 15 September 2021.**

- Pass lit from the upper half: the earliest scene of an overpass (satellite and absolute orbit) that **no other place** of the whole test has in this role. Its light, with the incidence angle delivered with the scene, must lie 15 to 60 degrees above the line.
- Other pass: the earliest scene of an overpass that at most one other place has.
- Scenes in the UTM zone of the place first. At least 99.9% of the pixels present, otherwise the next scene. A place without a scene in both passes is dropped, and the next spare is used. No choice by eye.
- UTM and Equi7 version of every scene as in S2b2, one bilinear interpolation each.

**Sets and unit.**

| Set | Image | Predicted |
|---|---|---|
| above | Equi7, pass lit from the upper half | inverted |
| opposite | Equi7, other pass; counts only if its light lies 15 to 60 degrees below the line | right |
| utm | the scenes of "above" on UTM | right |
| utm opposite | the scenes of "opposite" on UTM | right |

The unit of the bootstrap is the overpass, not the place or a block (10,000 samples, 97.5%). In "above" and "utm" every place is its own unit. Labels as in S2b3 (networks: also "no side taken" as in S3); the comparison heights for "relief found" come from another region.

**Gates, without the model.**

- Light: the direction read from the incidence angle delivered with the scene (gate G1 of S2b3) within 5 degrees of the computed one, median per region and pass.
- Brightness fits the slopes in at least 70% of the places of every set.
- Enough: at least 40 overpasses in "above", and at least six regions with three places or more.
- Tokenizer keeps the sign of the true heights in at least 95% of every kind of image.

**Verdict on TerraMind, first rule that fits.**

| Verdict | Rule |
|---|---|
| NOT TESTABLE | a gate fails, or "utm" or "utm opposite" is not right |
| NOT CONFIRMED | "above" is not inverted |
| NO CLAIM | "above" is inverted, "opposite" is not right |
| CONFIRMED | "above" inverted, "opposite" right, and in no region more than half of the places in "above" are right |
| CONFIRMED WITH EXCEPTIONS | the same, but in at least one region more than half are right; the regions are named |

Mirror (the repair of S3, on "above"): MIRROR WORKS if right, MIRROR FAILS if inverted, otherwise NO CLAIM.

**Trained networks.**

All existing networks read the same places; none is trained. Read from the mean of the height maps of three seeds, each seed is reported too. Predicted: networks trained on images as they are (also four times the steps, east-west mirror, lower half only) invert "above" and are right on the rest; the network trained on mirrored images does the opposite; all networks with all mirrors and turns or with the direction are right everywhere. "As predicted" is given for each network if all four labels fit.

The two networks with which S5 showed a cue in the image (U-Net with four times the steps, head on SSL4EO-S12, both with all mirrors and turns) get a verdict: the cue HOLDS on independent scenes if all four sets are labelled right, otherwise it DOES NOT HOLD. This matters because S5 counted blocks of places; with whole scenes as the unit both networks have only 10 of 12 combinations labelled right, exactly the limit.

**What follows for the paper.**

- CONFIRMED: the result enters the abstract with the number of overpasses; the limit "17 scenes" is replaced by both numbers.
- CONFIRMED WITH EXCEPTIONS: the same, with the regions named in the abstract or directly after it.
- NOT CONFIRMED: the statement on the real grid is limited to the three regions of S2b3, in the title section, abstract and conclusions, and the failure is reported beside it.
- NOT TESTABLE or NO CLAIM: said in the section on tests that gave no claim.
- Cue DOES NOT HOLD: "the image holds a cue" is limited to the images of TerraMesh.

**Our prediction before.** TerraMind: CONFIRMED 70%, CONFIRMED WITH EXCEPTIONS 10%, NOT TESTABLE 15%, rest 5%. Mirror works 85%. Cue holds: U-Net 75%, head on SSL4EO-S12 65%. Networks with the direction and all mirrors and turns right everywhere 90%. Direction without mirrors and turns right everywhere 70%.

**Notes and changes after the first hash.** Note 1, after the choice of places and before any radar image was requested: the program had stopped looking after 240 raster points per region, a limit that was in the hashed code and not in the text. In the island regions most points are sea (Azores 0 places, Hawaii 4; Verkhoyansk 5). These regions went on in the same order to the end of their raster (Azores 8 places, the others 10). Places already chosen stayed. No other rule changed.

Note 2, **after the first output had been read**: an error of units in the program. The networks answer in units of the spread of the true relief, and the program divided their size once more by this spread in metres. The first output labelled almost every network "no side taken", called no network as predicted, and gave DOES NOT HOLD for both cues. The rule says "labels as in S3", where a true answer has the size 1. One line was corrected, and the self-test now checks it. No share, interval, r or gap changed, and the verdicts on TerraMind and on the mirror were not concerned. The correction was made with the shares known.

**Gates.** All passed before any answer: light within 3.9 degrees (median per region and pass, largest in Alborz), brightness 98.4 to 100%, 72 overpasses, twelve regions with six places each. No scene was refused. Tokenizer 100.0% or more.

**Outcome: "CONFIRMED", "MIRROR WORKS", the cue "HOLDS" for both networks.** Of the 72 places lit from the upper half (15 to 45 degrees above the line), each from another overpass, none is right: 71 are upside down and one answer, in Ireland, is flat. All twelve regions have 0 of 6. After the mirror 72 of 72 are right. Median error 106 m, after the mirror 15 m, for the same scenes on UTM 15 m; an answer without relief would have 59 m.

Places right in %, 97.5% interval over overpasses, label:

| | Equi7, lit from the upper half (72) | Equi7, other pass (64) | UTM, the same scenes (72) | UTM, other pass (72) |
|---|---|---|---|---|
| TerraMind | 0.0 (0 to 0), inverted | 100.0 (100 to 100), right | 98.6 (94 to 100), right | 97.2 (92 to 100), right |
| U-Net as | 0.0 (0 to 0), inverted | 100.0 (100 to 100), right | 97.2 (92 to 100), right | 100.0 (100 to 100), right |
| U-Net as 4x | 1.4 (0 to 6), inverted | 100.0 (100 to 100), right | 97.2 (92 to 100), right | 98.6 (95 to 100), right |
| U-Net ew | 0.0 (0 to 0), inverted | 100.0 (100 to 100), right | 100.0 (100 to 100), right | 100.0 (100 to 100), right |
| U-Net half8 | 0.0 (0 to 0), inverted | 100.0 (100 to 100), right | 98.6 (94 to 100), right | 100.0 (100 to 100), right |
| U-Net ns | 100.0 (100 to 100), right | 0.0 (0 to 0), inverted | 9.7 (3 to 18), inverted | 9.7 (3 to 17), inverted |
| U-Net all8 | 79.2 (68 to 89), no relief found | 79.7 (67 to 91), no relief found | 84.7 (75 to 93), right | 76.4 (66 to 86), no relief found |
| U-Net all8 4x | 90.3 (82 to 97), right | 85.9 (75 to 95), right | 91.7 (83 to 99), right | 88.9 (81 to 96), right |
| U-Net as direction | 100.0 (100 to 100), right | 100.0 (100 to 100), right | 100.0 (100 to 100), right | 100.0 (100 to 100), right |
| U-Net all8 direction | 100.0 (100 to 100), right | 100.0 (100 to 100), right | 100.0 (100 to 100), right | 100.0 (100 to 100), right |
| Copernicus-FM as | 0.0 (0 to 0), inverted | 100.0 (100 to 100), right | 100.0 (100 to 100), right | 100.0 (100 to 100), right |
| Copernicus-FM all8 | 84.7 (75 to 93), right | 96.9 (91 to 100), right | 98.6 (94 to 100), right | 98.6 (94 to 100), right |
| Copernicus-FM all8 direction | 100.0 (100 to 100), right | 100.0 (100 to 100), right | 100.0 (100 to 100), right | 100.0 (100 to 100), right |
| SSL4EO-S12 as | 1.4 (0 to 6), inverted | 100.0 (100 to 100), right | 100.0 (100 to 100), right | 100.0 (100 to 100), right |
| SSL4EO-S12 all8 | 72.2 (60 to 83), right | 92.2 (82 to 100), right | 88.9 (81 to 96), right | 91.7 (84 to 98), right |

All networks are as predicted, except the U-Net with all mirrors and turns after 40 epochs: no relief is found in three of its four sets. Each network alone is in `results/verdict_S9.json`, every place in `results/per_place_S9.csv`. A second count with separate code gives the same numbers (`results/posthoc/recount_S9.json`).

**Known weaknesses.** Six places per region, one summer. The regions had to have scenes of both passes. The grid versions are our own, as in S2b2.

---

### S10. Seven more seeds for the direction without mirrors and turns

Trained on the laptop with an NVIDIA RTX 3060, read on the laptop with an Apple GPU. Added later.

**Question.** S7, light0 (images as they are plus the direction) has the verdict DIRECTION ALONE IS ENOUGH, read from the mean of three networks. One of the three, alone, inverts Kamchatka descending on Equi7. How often does this happen?

**Networks.** The U-Net of S7, light0, with seeds 3 to 9. The seed sets the start weights, the order of the images and the crops. Every network is read alone.

**Gate.** Gate L of S3 for every network. A network that fails is reported and leaves the count; with fewer than five left: NOT TESTABLE.

**Outcome rules.** For each network alone the labels of S3 for O, E, N, R in both passes and for the eleven combinations on the grids, 19 cases. A network *inverts* if one of them is labelled inverted, is *right* if all are right, and is *in between* otherwise.

| Outcome, from the seven new networks | Rule |
|---|---|
| NOT RELIABLE | at least one network inverts |
| RELIABLE | all are right |
| NO CLAIM | anything else |

Reported whatever comes out: the number of each kind, alone and together with the three of S7, and the share right of every network in the three critical combinations.

**Our prediction before.** NOT RELIABLE 80% (one to three of the seven, all in Kamchatka descending), NO CLAIM 12%, RELIABLE 8%.

**Outcome: "RELIABLE".** This was not as predicted. All seven networks passed gate L (100.0% or more), and each is right in all 19 cases. Together with the three of S7, nine of ten networks are right and one (seed 1) inverts Kamchatka descending on Equi7. This combination is the weakest for most of them.

Places right in % and median r on Equi7, each network alone:

| Seed | Yukon ascending | Iceland ascending | Kamchatka descending | Network |
|---|---|---|---|---|
| 0 (S7) | 100.0, 0.91 | 100.0, 0.91 | 100.0, 0.77 | right |
| 1 (S7) | 100.0, 0.91 | 100.0, 0.91 | 12.5, -0.42 | inverts |
| 2 (S7) | 100.0, 0.81 | 100.0, 0.79 | 95.8, 0.42 | right |
| 3 | 100.0, 0.90 | 100.0, 0.88 | 100.0, 0.81 | right |
| 4 | 100.0, 0.88 | 100.0, 0.85 | 100.0, 0.78 | right |
| 5 | 100.0, 0.89 | 100.0, 0.89 | 81.2, 0.35 | right |
| 6 | 100.0, 0.86 | 100.0, 0.86 | 93.8, 0.47 | right |
| 7 | 100.0, 0.85 | 100.0, 0.86 | 97.9, 0.57 | right |
| 8 | 100.0, 0.87 | 100.0, 0.86 | 100.0, 0.73 | right |
| 9 | 100.0, 0.83 | 100.0, 0.79 | 100.0, 0.80 | right |

The other eight combinations have 100% for every network. A second count with separate code gives the same numbers (`results/posthoc/recount_S10.json`).

**Looked at afterwards** (`results/posthoc/seeds_on_S9.json`). On the independent scenes of S9 the seven networks are right at 98.4% or more in every set, each alone, and at all 72 places lit from the upper half. In Kamchatka one scene holds 44 of the 48 places, so the failure of seed 1 is in fact seen in three scenes.

---

### S6. NISAR, on paper only

**No test was run, and no rules were fixed.** A note looked at whether a test is possible.

**Question.** NISAR looks to the left of its track. By our formula the light of both passes then comes from the upper half of every north-up UTM image between 60 S and 60 N, 6 to 32 degrees above the line. Would the error appear on images exactly as published?

**What was found.** One product (GSLC) keeps the brightness of the slopes. The other (GCOV) is corrected for the terrain. Validated GSLC scenes exist over all ten mountain areas that were looked up in the public catalogue. Most have the polarisations HH and HV, not VV and VH. The wavelength is longer than that of Sentinel-1.

**Design that was considered.** Two regions, 48 places each, both passes. Each image is read as published (prediction: inverted) and mirrored north-south (prediction: right). The mirrored image is the control for everything else that differs from Sentinel-1. If fewer than 60% of the mirrored images are right, the test is not testable.

**Prediction written in the note.** The control holds for TerraMind 35%, for the U-Net 45%. If it holds, inverted as published 90%. The most likely end was "not testable".

**Decision.** Not run for this paper. The paper gives the geometry as an untested prediction.

---

## 4. Analyses made after results were known

None of these has a rule that was fixed in advance. None changes a verdict. Items marked **(weakens)** limited a claim or removed one.

| After | Where | What it showed |
|---|---|---|
| S1 | `results/posthoc/recount.npz`, `tilt_examples.png` | A separate program gives the same counts. 98.4% of the images show the full TILT pattern in all four orientations. Above a mean height of about 1,900 m the tokenizer of the heights gets weak (median r 0.67); the sign result does not change there. The limit of 1,800 m in later tests comes from this |
| S2a, control I1 | `results/posthoc/controls_S2a.json`, counted again from the stored answers for this document | The control interpolates twice, the test once. Twice lowers the median r from 0.96 to 0.56 (flat answers counted as 0). The 24 failures lie around r = 0 (lowest -0.53; 6 are flat). 23 of the 24 are right after one interpolation. This explains the failure. It does not undo it |
| S2a, arm H | `results/posthoc/bands.json` | The arm had been scored on the terrain of the coarse part. On the terrain of the fine part all eight combinations are clear: median \|r\| 0.85 to 0.92, and the sign follows the fine part in 98.3 to 99.1% of the images. This led to question 2 of S2r |
| S2a, arm B | change points in `verdict_S2a.json` | **(weakens)** The change lies near -6 degrees on the natural side of each pass and at -1 to -2 on the other. So something weaker than the light also takes part |
| S2a, arms A and B | `results/posthoc/controls_S2a.json`, counted again from the stored answers for this document | Near vertical light, exact turns give 84 to 97% as predicted (median \|r\| 0.46 to 0.76), interpolated turns 77 to 88% (0.28 to 0.40). A good part of the weakness there comes from the interpolation |
| S2r, dates | cells of `verdict_S2r.json` | **(weakens)** The grain takes part. The mirrored mean alone is inverted (9.1 and 8.8% right). With the unmirrored grain of one date it is read right (87.0 and 81.2%). One guess is that a weaker cue decides when the others cancel. This is untested. No sentence "slopes, not grain" is allowed |
| S2b2, gate | `results/posthoc/g0_S2b2.json` | The old gate was too weak. The reading scatters by 11 to 16 degrees (interquartile range) between places. A median of 12 places misses the limit in 21 to 51% of all draws, in Iceland too. **(weakens)** With all 60 places one value is still beyond the limit (-5.2) and one lies on it (5.0). The reading leans to the south by 2 to 5 degrees |
| S2b3, lean | `results/posthoc/lean_S2b2.json` | The lean is real. Ground that faces south is brighter in both passes (VV: 1.05, 0.76 and 1.33 dB per unit of slope in Yukon, Iceland and Kamchatka; the effect of the radar itself is 9 to 13). **(weakens)** Plant cover can explain it at most in Yukon. The cause is open |
| S3, repair | `results/posthoc/repair_S3.json` | A separate program gives the same counts. In Yukon and Iceland the error after the repair is smaller than on UTM. This gave the idea that light farther from the line helps in general |
| S2r, size | `results/posthoc/size_S2r.json` | **(weakens)** That idea was checked on 339 images of S2r. From 15 to 30 degrees below the line the error changes by -0.8 m, interval -2.2 to 0.4 m, and the size of the answers falls. The idea is not supported and was closed. The smaller error stays unexplained |
| S3, U-Net | `results/posthoc/recount_S3_A.json` | Equal share right in all 100 combinations with separate code. **(weakens)** all8 leaves 92 to 97% of the squared error on the test images (light: 4 to 5%). In Iceland and Kamchatka it is close to chance (47.9 to 60.4%). The label TRUE CUE holds for the mirrored test images only |
| S3, Copernicus-FM | `results/posthoc/recount_S3_B.json` | Equal in all 80 combinations. all8 leaves 36 to 60% of the squared error, light 12 to 14% |
| S4, units of a user | `results/posthoc/user_S4.json` | See below **(weakens)** |
| S4b | `results/posthoc/recount_S4b.json` | Equal in all 54 combinations. The same network is also unclear for Alaska descending on UTM (66.7%). So the weak spot is this network in this region at 20 m, not the grid. The verdict stays NOT TESTABLE |
| S5, part B | `results/posthoc/recount_S5_B.json` | Equal in all 40 combinations. all8 leaves 47 to 66% of the squared error |
| S5, part A | `results/posthoc/recount_S5_A.json` | Equal in all 20 combinations. all8 with four times the steps leaves 34 to 44% of the squared error (40 epochs: 92 to 97%) |
| S5, control | `results/posthoc/recount_S5_control.json` | Equal in all 20 combinations |
| Later counts | `results/posthoc/draft_check.json` | **(weakens)** The 144 places come from only 17 scenes of 13 overpasses, 1 to 4 scenes per region and pass; one scene holds 39, 40 and 44 of the 48 places of the three inverted combinations; the answers of TerraMind have 0.32 to 0.83 of the size of the true relief; a flat answer would have an error of 71 to 89 m. The four answers of an image agree in sign in all four orientations. The 40-epoch U-Net with all mirrors and turns has a median \|r\| of 0.37 to 0.40 on the test images, against 0.17 to 0.19 with the heights of another place |
| Geometry | `results/where_light.json`, `results/geometry.json` | No image and no model. On 34% of the land at least one Sentinel-1 pass lights an Equi7 image from the upper half, on 14% by 15 degrees or more, on 12% by 15 to 60 degrees. On UTM this never happens |
| S7 | `results/posthoc/recount_S7.json` | A second count with separate code gives the same shares for both controls, on the test images and on the grids. The directions of the training images are listed there: 252 to 262 degrees ascending, 97 to 108 descending |
| S3, S5, S7 | `results/posthoc/draft_check2.json`, `tuning_all_networks.json` | **(weakens)** On all 936 test images, flatter ones included, the networks trained on images as they are have more right signs with the light from the upper half (U-Net 4.0 to 12.9%, heads 15.4 to 24.6%), and every label stays inverted. The U-Net with all mirrors and turns has 77.5% of the untouched tuning images right after 40 epochs; it had no gate and would not have passed one. TerraMind had read 340 of the 448 test images in its tests, not only the 320 of S1. Places per scene and each network alone on the grids are listed. |
| S2r | `results/posthoc/size_S2r.json` | **(weakens)** Does light further from the line help? Moving it from 15 to 30 degrees below the line changes the error by -0.8 m (interval -2.2 to +0.4), from 15 to 45 degrees by +2.5 m (+1.0 to +4.0). |
| S5, S2b3 | `results/posthoc/draft_check.json`, `draft_check3.json` | **(weakens)** With whole scenes as the unit of the intervals, 10 of the 12 combinations keep the label right for the U-Net with four times the steps (12 with blocks) and 10 for the head on SSL4EO-S12 (11 with blocks). Ten were needed. The inversion of TerraMind does not change |
| S2a, arm D | `results/posthoc/draft_check3.json` | The size of the averages in arm D is the slope on the true relief, not the spread. The average over the four mirrors has 0.01 by the slope and 0.11 by the spread, one image 0.86 and 0.89. So the answers cancel, and a map of 0.11 of the amplitude is left |
| S7, light0 | `results/posthoc/draft_check3.json` | The two weak combinations, both in Kamchatka, are those whose light is furthest from any light of the training (46 to 52 degrees; the others at most 35) |
| S7, S10, S9 | `results/posthoc/draft_check4.json` | **(weakens)** With whole scenes as the unit, the mean of the three networks of light0 keeps the label right in eleven of the twelve combinations; Kamchatka descending on Equi7 becomes unclear (interval 50 to 100%), where three scenes hold all places. Of the ten networks alone, seeds 1 and 5 are unclear there. The size of the answers of the ten networks in this combination is 0.27 to 0.68 of the true relief, six of them below one half (`verdict_S10.json`). Of the 72 places of S9 lit from the upper half, 26 have light within 5 degrees of a training direction, when all mirrors and turns are used, and nine of them (Ireland 6, Alborz 3) within 0.4 degrees |
| S9 | `results/posthoc/negation_S9.json` | **(weakens)** Changing the sign of the answer instead of mirroring the image also gives the right sign, at 71 of 72 places, with a median error of 20 m against 15 m. The mirror has the smaller error at 55 places and the larger one at 17; median difference 3.0 m, interval 1.7 to 5.9 m. In the Zagros the change of sign is better (17.5 against 28.2 m). Scored on a disc of 1 km radius around the centre of each window (the centres differ by at most about two pixels along each axis), all counts of right signs stay the same on both grids. The measures and their reading were fixed before the numbers were computed |

**The error in the units of a user.** Rivers were taken from the true heights of the 144 places. The plane of the true heights was added back to the generated heights, which favours the model. Mean over 48 places, for Yukon / Iceland / Kamchatka in the three inverted combinations:

| Quantity | Inverted (Equi7) | Same scenes on UTM | After the repair |
|---|---|---|---|
| River cells drawn above the ground around them | 84 / 66 / 87% | 13 / 28 / 12% | 9 / 22 / 12% |
| Rivers that arrive higher after 500 m | 37 / 19 / 31% | 8 / 8 / 1% | 5 / 8 / 1% |
| Low ground placed more than 15 m above its river | 8 / 18 / 8% | 7 / 14 / 8% | 6 / 10 / 6% |
| Hills placed less than 15 m above their river | 83 / 42 / 81% | 7 / 12 / 5% | 1 / 5 / 3% |

The third quantity shows no difference. Upside down, low ground stays low against its river; it is the hills that sink. The fourth quantity was added after this was seen. An earlier plan asked for at least 75% in the first two quantities and at most 25% on UTM. This would not have been met. The table restates the inversion in other units and is not a finding of its own.

**Not after the fact, but not a verdict either.** Three reports were asked for before the results were seen: the count of flat answers in S2r (`results/flat_S2r.json`), the labels of S3 under the rule before Note 2 (inside the verdict files), and the comparison of the two machines (`results/S3_parity.json`).

---

## 5. Errors we made and corrected

**Design errors**

- S2a, control I1: two interpolations against one in the test. The test ended without a verdict. S2r used a fair control.
- S2a, arm H: scored on the terrain of the wrong part of the image. Corrected in S2r on other images.
- S2a, arm P: the first reading of its table was wrong. It could not separate the two causes. Corrected in Note 4 before the run.
- S2a, arm C: streaks in the corners of the made images turned with the light. Corrected in Note 1 before the run.
- S2a: 120 images per pass were planned, but only 115 were available. Corrected in Note 2 before the run.
- S2r, dates: the table had names only for the two pure readings.
- S2b2, gate G0: too few places for a reading that scatters widely. The test ended as not testable.
- S3: the share of right signs cannot tell a faint chance lean from a real answer. Found on made-up ground; corrected in Note 2.
- S4b: the first box in Alaska had no ascending scene. Corrected in Note 1.
- Units of a user: the planned third question was the wrong one.

**Wrong statements that were withdrawn**

- "12 places were too few" as the full reason for the failed gate of S2b2. With all 60 places the gate still fails, by one value (-5.2), and the lean is real (S2b3, Note 1).
- "No north-south mirrors found" for the encoder THOR. Its public training program mirrors both ways. Corrected together with the rules of S3. For this reason Copernicus-FM, and not THOR, became the main second encoder.
- "Light farther from the horizontal line gives better answers" was an idea from the repair. It was checked and not supported.

**Technical faults, stops and restarts**

- S1: the first data command left out the radar files. They were fetched with a second command, before the run. The library fails with more than one decoding step when called in the usual way; the call was changed (Note 3).
- S2b2: the service warned that the height data set has a newer edition. The edition named in the rules was kept. Scenes with holes were passed over, as the rules say: 4 in Yukon, 58 in Iceland, 21 in Kamchatka (from the log). No place was dropped.

- S9: an error of units in the size of the networks was in the hashed program and was seen only in the first output (Note 2 of S9).

---

## 6. What was looked at before a rule was fixed

The tests build on each other. This list names every case in which a rule was set after other results were known, or in which images or places were used again.

| Test | Known when its rules were fixed | Images or places used before |
|---|---|---|
| S0 | From other work it was known that such networks tend to expect light from above | Heights used in other work; images new |
| S1 | Papers, public code and data descriptions only | None |
| S2a | All results of S1. The idea "light from the lower half" came from them. The height limit of 1,800 m came from a look at S1 after its verdict. Notes 3 and 4 were written after the gate of arm C had failed | All images are from S1; only the directions are new |
| S2b | All results of S1. S2a had not been run | None used |
| S2r | All results of S2a. The three questions, the range of 15 to 60 degrees and the new control came from them | Set F: new cells. Set D: 195 of 199 images are test images of S1. Set T: mostly known cells |
| S2b2 | All results of S1 and S2a. Regions with angles between 15 and 60 degrees were chosen because S2a was weak near vertical light. Note 1 was written after the results of S2r | Places new. The check in Note 1 used the 40 tuning images of S2a |
| S2b3 | All values of the old and of the new gate, so the new gate was known to pass. No answer of the model had been opened. The blind reading was added after the Iceland answers had been opened | All places of S2b2. Iceland was run twice and is not blind |
| S3, U-Net | All results of S1 to S2b3. The label "no side taken" was added after a self-test on made-up ground, before real images | Test images from the same files as S1 to S2r. The 144 places of S2b3 |
| S3, repair | The three combinations were known to have 0% right | The same 144 places |
| S3, Copernicus-FM | All results of the U-Nets. The choice to run one encoder instead of three was made then | Same images and places as the U-Nets |
| S4, gate | S2r: relief is read from fine detail | The 40 tuning images of S2a |
| S4b | The failed gate of S4 and all U-Net results at 10 m | Training, tuning and test images of S3 at 20 m. The five regions of the product were new |
| S5 | All results of S3. The limits 0.5 and 10 of 12 were set after seeing them | Test images and places of S3. The encoder of part B may have seen the test images without heights |
| S5, control | All results of S3 and S5 | Images and places of S3 |
| S7 | All results of S1 to S5. No network of this kind had been trained | Images and places of S3 |
| S8 | All results of S1 to S7. TerraMind had not read a returned image | Images and places of S3; scenes of S2b3 |
| S9 | All results of S1 to S8; for the twelve regions only the map of the light, the relief and the number of scenes in the catalogue | None. TerraMind may have seen the regions in its training |
| S10 | All results of S1 to S8, also the three networks of S7 alone | Images and places of S3 |

**What was new when the rules were fixed.** All images of S1. Set F of S2r: 140 images from 27 cells. Yukon and Kamchatka in S2b3: 96 places on which the model had never been run, although their gate values were known. The five regions of S4b, a test that did not meet its own control. All other test images and places had been used in an earlier step. The trained networks had not seen their test images in our training, but we knew many of these images and places from the tests of TerraMind.
