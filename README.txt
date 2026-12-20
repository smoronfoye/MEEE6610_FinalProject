===============================================================================
 Adaptive Nonlinear Control of Tokamak Plasma Dynamics Using Experimental Data
 MEEE6610 final project, Columbia University
 Author: Oluwaseyi Moronfoye (UNI: om2425)
===============================================================================

What the project does
---------------------
1. It identifies physics-based circuit models of the plasma current and the
   coil currents of the MAST tokamak from experimental data (FAIR-MAST /
   TokaMark).
2. It evaluates these models on TokaMark Task 2-1 (forecast 25 ms of currents
   from 5 ms of history plus the coil voltages) against the Mean, Persistence
   and ARX baselines.
3. It runs a Lyapunov-based adaptive law online on real shots.
4. It compares a certainty-equivalence adaptive controller with fixed-parameter
   and PID controllers in closed-loop simulations built from real shots.

This repository holds only the code, data and models needed to run these
experiments. The testing pipeline writes every result (CSV), figure (PNG) and
table (CSV) to results/, figures/ and tables/.

-------------------------------------------------------------------------------
1. QUICK START
-------------------------------------------------------------------------------
Requirements: Python >= 3.10. Install the packages from the repository root:

    pip install -r requirements.txt

The two main scripts need no intervention. Run them from the repository root:

    bash scripts/run_training.sh          # training  (about 1 min)
    bash scripts/run_testing.sh           # testing / inference      (about 2 min)

The same scripts are available as Make targets:

    make train
    make test
    make clean

The repository already contains the preprocessed data (data/processed/), so
the commands above run offline. To rebuild the processed data from the raw
FAIR-MAST data (internet needed; about 1.2 GB, about 20 min), run:

    bash scripts/run_training.sh --download

The trained models are committed in models/. You can therefore run
run_testing.sh directly, without training first.

-------------------------------------------------------------------------------
2. DIRECTORY STRUCTURE
-------------------------------------------------------------------------------
README.txt                 this file
requirements.txt           Python dependencies
Makefile                   train / test / clean targets                     

scripts/                   all runnable scripts (section 3)                 
  run_training.sh          MAIN TRAINING SCRIPT: steps 1-3
  run_testing.sh           MAIN TESTING SCRIPT: steps 4-8
  01_build_dataset.py      select shots, download, preprocess, quality filter
  02_train_models.py       fit all forecasting models
  03_tune_controllers.py   tune PID / fixed-parameter / adaptive controllers
  04_evaluate_forecasts.py TokaMark Task 2-1 evaluation (NRMSE)
  05_online_estimation.py  adaptive law run online on real shots (open loop)
  06_closed_loop_test.py   closed-loop comparison on 100 test shots
  07_summary_figures.py    summary figures, result tables, summary statistics
  08_shot_figures.py       example-shot and simulation figures, example-shot table

src/ipctrl/                Python package used by the scripts               
  pipeline.py              shared paths, shot loading, model save/load, display names
  plotstyle.py             common figure style
  data/fairmast.py         read-only HTTP zarr store with a local cache (FAIR-MAST)
  data/splits.py           TokaMark metadata: splits, availability, NRMSE sigma
  data/preprocess.py       4 kHz alignment, loop voltage, derivatives, plasma phase,
                           EFIT validity times; ShotData container
  eval/windows.py          TokaMark Task 2-1 windows (5 ms in, 25 ms out, 1 ms stride)
  eval/metrics.py          TokaMark NRMSE aggregation (window RMSE -> shot -> mean)
  models/common.py         state/actuator layout, window gathering helpers
  models/baselines.py      Mean, Persistence, ARX (ridge)
  models/circuit.py        Coil-circuit, Transformer, Basic / Heating /
                           Heating+Profile plasma-circuit models
  models/adaptive_forecast.py  Heating model with online (Lyapunov observer) parameters
  control/adaptive.py      CE adaptive controller (sigma-modification, projection),
                           fixed-parameter controller, PID
  control/plant.py         closed-loop plant built from a real shot
                           (Heating+Profile model + real model residual)

data/
  metadata/                TokaMark split/availability/normalisation files (downloaded
                           from the TokaMark GitHub repository, unmodified)
  selection.csv            the 889 shots used: shot_id, protocol, split
  processed/<shot>.npz     PREPROCESSED DATA, one file per shot (section 5)
  shot_quality.csv         per-shot quality metrics and keep flag
  dataset_summary.csv      shot counts and l_i statistics

models/                    TRAINED MODELS
  forecast_random.pkl      all forecasting models fitted on the random-split training shots
  forecast_temporal.pkl    the same models fitted on the temporal-split training shots
  controller_gains.json    tuned controller gains per activity limit

results/                   CSV outputs of the training/testing pipelines (section 3)
figures/                   result figures (PNG), written by steps 7-8
tables/                    result tables (CSV), written by steps 7-8

-------------------------------------------------------------------------------
3. DATA AND MODELS
-------------------------------------------------------------------------------
Raw data source:
  * FAIR-MAST / TokaMark zarr stores of MAST shots, one per shot:
        https://s3.echo.stfc.ac.uk/mast/tokamark/v1/<shot>.zarr
    The data is read over plain HTTPS by src/ipctrl/data/fairmast.py. Only the
    arrays used are downloaded and cached in data/cache/. The signals used
    are: plasma current, solenoid and PF coil currents and voltages,
    central-column flux loop (loop voltage), NBI power, and the EFIT
    equilibrium (l_i, elongation, minor radius, magnetic axis).

  * TokaMark benchmark metadata (shot splits, signal availability, per-signal
    normalisation statistics), downloaded unmodified into data/metadata/ from
        https://github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark  (src/ folder)

Preprocessed data (committed, data/processed/<shot>.npz, about 336 MB):
  Each file holds the signals of one shot aligned on a 4 kHz grid:
    t, ip, ip_ref, sol_current, coil_current (+names), coil_voltage (+names),
    v_loop, power_nbi, ne_line, smoothed derivatives (dip_dt, dsol_dt,
    dcoil_dt), mask_plasma, EFIT quantities (eq_li, eq_minor_radius,
    eq_magnetic_axis_r, eq_elongation, eq_vloop_efit) and efit_valid_t (EFIT
    times used to place the TokaMark windows).
  It is loaded with ipctrl.data.preprocess.load_processed(path). This is all
  that training and testing need.

Trained models (committed, models/): see section 2. Load them with
  ipctrl.pipeline.load_models(protocol) and load_gains().


-------------------------------------------------------------------------------
4. OPEN-SOURCE SOFTWARE USED
-------------------------------------------------------------------------------
  NumPy       https://numpy.org                
  SciPy       https://scipy.org                
  pandas      https://pandas.pydata.org        
  Matplotlib  https://matplotlib.org           
  zarr (<3)   https://zarr.readthedocs.io      
  numcodecs   https://numcodecs.readthedocs.io 
  requests    https://requests.readthedocs.io  
  PyYAML      https://pyyaml.org               
  Tested with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, matplotlib 3.11,
  zarr 2.18.


-------------------------------------------------------------------------------
5. FILES TOUCHED
-------------------------------------------------------------------------------
All files below were written by me
  README.txt, requirements.txt, Makefile, .gitignore
  scripts/run_training.sh, scripts/run_testing.sh
  scripts/01_build_dataset.py   ... scripts/08_shot_figures.py  (8 files)
  src/ipctrl/__init__.py, pipeline.py, plotstyle.py
  src/ipctrl/data/{__init__,fairmast,splits,preprocess}.py
  src/ipctrl/eval/{__init__,windows,metrics}.py
  src/ipctrl/models/{__init__,common,baselines,circuit,adaptive_forecast}.py
  src/ipctrl/control/{__init__,adaptive,plant}.py
Generated by my scripts (not hand-edited): data/selection.csv,
  data/processed/*, data/shot_quality.csv, data/dataset_summary.csv,
  models/*, results/*, figures/*, tables/*.csv
Downloaded, unmodified: data/metadata/* (TokaMark)
