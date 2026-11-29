# gait — tardigrade gait analysis

Python tools for tracking walking tardigrades (water bears) in video and quantifying their locomotion: path tracking, speed, turns and stops, step-by-step leg timing, step kinematics, interleg coordination, and group comparisons.

These scripts were used to collect and analyze the data in:

> Anderson EM, Houck SG, Conklin CL, Tucci KL, Rodas JD, Mori KE, Armstrong LJ, Illingworth VB, Lo T-W, Woods IG. (2024). **Comparative analysis of tardigrade locomotion across life stage, species, and disulfiram treatment.** *PLoS ONE* 19(9): e0310738. https://doi.org/10.1371/journal.pone.0310738
>
> Preprint: https://www.biorxiv.org/content/10.1101/2024.05.24.595396v3

Step-by-step protocols for data collection and script use are on protocols.io:
https://dx.doi.org/10.17504/protocols.io.kxygxy8nwl8j/v1

# Updated versions of these scripts
The scripts here are kept as they were for Anderson et al. (2024), so the analyses in the paper can be reproduced. Updated versions are maintained at https://github.com/enwudz/crittergait. They include automatic, size-aware tracking with a tracking confidence for each frame, a single plotting window, a batch menu for the whole pipeline, and a user guide.

---

## Contents

| Type | What's here |
|---|---|
| **Scripts (`*.py`)** | Tracking, step annotation, analysis, plotting, and animation tools (described below) |
| **Notebooks (`*.ipynb`)** | Analyses and figures from the paper (`01`–`07`, plus supplementary `0S2`, `0S4`) |
| **Data (`*.xlsx`)** | Combined data sets for each comparison, plus a sample clip's per-clip workbook |
| **Sample clip** | `02_sampleclip.mov` with its analyzed workbook `02_sampleclip.xlsx` |
| **Images** | `01_micrometer.png` (scale reference), `01_videoframe.png`, `02 coordination consistency table.png` |

## Requirements

- Python 3
- `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `opencv-python` (`cv2`), `openpyxl`
- [`ffmpeg`](https://ffmpeg.org/) (only for turning saved frames into movies)
- Jupyter, to run the notebooks

```bash
pip install numpy pandas scipy matplotlib seaborn opencv-python openpyxl jupyter
```

The interactive tools (`frameStepper.py`, `clickerTracker.py`, `manualCritterMeasurement.py`, `measureImage.py`) open OpenCV windows, so run them on a machine with a display.

## How it works

Every video clip (`.mov` or `.mp4`) gets a companion Excel workbook with the same file stem (e.g. `clip.mov` → `clip.xlsx`). Each step of the pipeline reads from and writes new sheets to that workbook — for example `identity`, `pathtracking`, `path_stats`, `steptracking`, and `gait_styles`.

`initializeClip.py` tries to fill in the `identity` sheet (date, species, treatment, individual ID, time range, initials) by parsing the file name, so consistent, descriptive file names save work. Check the identity sheet after initializing and edit it by hand if anything was guessed wrong.

Most scripts take a movie file as their first argument. If you leave it off, they list the movie files in the current folder and ask you to pick one.

## Typical workflow

### 1. Per clip: path tracking

```bash
python initializeClip.py clip.mov        # create clip.xlsx and the identity sheet
python manualCritterMeasurement.py clip.mov   # measure body length/width in a frame (pixels)
python autoTracker.py clip.mov 12 True   # track the animal's centroid
python analyzeTrack.py clip.mov          # speed, distance, turns, stops, cruise bouts
python plotClip.py clip.mov track        # plot the tracked path
```

- `autoTracker.py movie [threshold] [show]` — the threshold (default 12) is the pixel-difference cutoff for detecting the animal; if tracking looks off, try 25 or 40. Pass `False` as the third argument to hide the live tracking display.
- If automatic tracking fails, use `clickerTracker.py` to click the animal's position on a subset of frames; positions in between are interpolated.
- Use a micrometer image at the same magnification (see `01_micrometer.png`) with `measureImage.py` to convert pixels to real distances.

### 2. Per clip: step tracking

```bash
python frameStepper.py clip.mov 100      # annotate leg down/up times frame by frame
python analyzeSteps.py clip.mov          # step parameters and gait styles
```

`frameStepper.py` works on the "cruise bouts" (stretches of steady walking) found by `analyzeTrack.py`. In the image window:

| Key | Action |
|---|---|
| `n` / `p` | next / previous frame |
| `b` / `e` | jump to beginning / end |
| `d` / `u` | record a foot **d**own / **u**p |
| `x` | clear the most recent entry |
| `q` | quit |

The optional second argument resizes the displayed frames (percent; default 100).

`analyzeSteps.py` then calculates, for every complete gait cycle of every leg, stance and swing duration, gait cycle duration, and duty factor; the mid-swing timing of all other legs as a fraction of that leg's cycle; per-leg averages; and the gait style at every frame.

### 3. Combine and compare

```bash
python combineClips.py                   # merge all clip workbooks in a folder
python compareGroups.py combined.xlsx    # interactive group comparisons and plots
```

`combineClips.py` builds one workbook with `path_summaries`, `step_timing`, `step_summaries`, and `gait_summaries` sheets (one row per individual or per step). `compareGroups.py` reads that file and offers comparisons between treatments or individuals.

### Running several steps at once

`runClip.py` chains the per-clip steps. Edit `main()` to comment steps on or off, then run:

```bash
python runClip.py clip.mov    # one clip
python runClip.py all         # every .mov/.mp4 in the folder
```

## Script reference

**Core**
- `gaitFunctions.py` — shared library used by nearly every other script (file selection, video I/O, Excel helpers, step and gait calculations, plotting).
- `initializeClip.py` — creates the clip workbook and identity sheet.
- `runClip.py` — runs a configurable sequence of per-clip steps.

**Tracking and measurement**
- `autoTracker.py` — automatic centroid tracking by frame differencing.
- `clickerTracker.py` — manual point-and-click tracking for clips that defeat `autoTracker`.
- `analyzeTrack.py` — path statistics: speed, stops, turns, and cruise bouts.
- `manualCritterMeasurement.py` — measures animal length and width on a chosen frame.
- `measureImage.py` — measures distances on a single image and saves an annotated copy.
- `frameStepper.py` — frame-by-frame annotation of leg down/up times.
- `analyzeSteps.py` — step kinematics, interleg timing, and gait styles.

**Combining, comparing, QC**
- `combineClips.py` — merges per-clip workbooks into one data set.
- `compareGroups.py` — compares groups or individuals from the combined file.
- `cruiseSummaries.py` — summarizes cruise-bout timing and duration across workbooks in a folder.
- `qcStepTracking.py` — compares two step-tracking passes of the same clip (e.g. for inter-rater consistency).

**Plotting and animation**
- `plotClip.py` — plots for one clip (`track`, `speed`, or `steps`).
- `demoTracking.py` — overlays the tracked path, turns, and stops on movie frames.
- `rotaZoomer.py` — makes frames in which the animal stays centered and upright while the background moves.
- `boxWalker.py` — frames illustrating the gait style at each moment.
- `walkaPalooza.py` — combines rotated video with animated step and gait plots.
- `legAnimator.py` — animates simulated leg movements from chosen step parameters.
- `makeMovieFromImages.py` — wraps `ffmpeg` to turn saved frames into a movie:
  ```bash
  python makeMovieFromImages.py '*frames*.png' 30 out.mp4
  ```

**Maintenance utilities** (written for specific data sets; edit before use)
- `batchRename.py` — renames movies, images, and workbooks and updates their identity sheets.
- `retrack.py` — re-runs path tracking while keeping existing step data.
- `legacyStepTracking.py` — splits older step-tracking sheets into cruise bouts.

## Notebooks and data

| Notebook | Topic | Data |
|---|---|---|
| `01_Tracking_Overview` | Tracking overview (Fig. 1, S1) | `01_*.png`, `all_exemplaris_2024-07-29.xlsx` |
| `02_Single_Clip_Quantification` | Step kinematics and interleg coordination for one clip (Fig. 2) | `02_sampleclip.*`, `02 coordination consistency table.png` |
| `03_Step_Kinematics_lateral_rear` | Speed vs. stance, swing, and duty factor; lateral vs. rear legs (Fig. 3) | `all_exemplaris_2024-07-29.xlsx`, `Step Kinematics Table.xlsx` |
| `04_Phase_Offsets_ICPs` | Phase offsets and interleg coordination patterns | `all_exemplaris_2024-07-29.xlsx`, `Interleg_Coordination.xlsx` |
| `05_Rear_leg_coordination` | Which legs swing together; rear-leg timing | `all_exemplaris_2024-07-29.xlsx` |
| `06_Speed_Partitions` | Partitioning walking speed | `all_exemplaris_2024-07-29.xlsx` |
| `07a_Adults_vs_Juveniles` | Life-stage comparison | `adults_v_juveniles.xlsx` |
| `07b_exemplaris_vs_Ramazzottius` | Species comparison | `exemplaris_v_ramazzottius.xlsx` |
| `07c_Control_vs_disulfiram` | Drug-treatment comparison | `control_v_disulfiram.xlsx` |
| `0S2_Example_ICPs` | Example and idealized coordination patterns (supplement) | — |
| `0S4_Suppression_release_leg_swings` | Suppression of simultaneous leg swings (supplement) | `all_exemplaris_2024-04-03.xlsx` (not in the repo; an earlier version of the combined data) |
| `prototyping` | Scratch work and data-maintenance snippets | — |

Run the notebooks from the repository folder so they can import `gaitFunctions.py` and find the data files.

## Citation

If you use this code, please cite the paper and the protocols.io protocol:

```
Anderson EM, Houck SG, Conklin CL, Tucci KL, Rodas JD, Mori KE, Armstrong LJ,
Illingworth VB, Lo T-W, Woods IG (2024) Comparative analysis of tardigrade
locomotion across life stage, species, and disulfiram treatment.
PLoS ONE 19(9): e0310738. https://doi.org/10.1371/journal.pone.0310738
```

Protocols: https://dx.doi.org/10.17504/protocols.io.kxygxy8nwl8j/v1
