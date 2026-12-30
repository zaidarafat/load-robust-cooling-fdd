# load-robust-cooling-fdd

Code for the paper **"Suitability of Traffic-Driven Synthetic IT Load for Training Fault Detectors of Data-Center Cooling under Limited Real Data"** (Z. Arafat and M. Ronkin).

The code tests whether synthetic IT load, generated from microservice traffic, is suitable for training fault detectors of data-center cooling. Real cooling records with labeled faults are combined with rack load profiles through a load-response model fitted on real load levels of the same cooling unit.

Every script states in its header what it does and when the analysis was specified, before it was run. Changes made after a first run are listed there with their reason.

## Data (download separately)

| Dataset | Source | Place in |
|---|---|---|
| DC-HVAC-S12 | IEEE DataPort, doi 10.21227/wn93-2472 | `DC-HVAC-12/dc/streams.csv.gz` |
| DC-HVAC-DT23 | IEEE DataPort, doi 10.21227/nrzp-ew63 | `DC-HVAC-DT23/trainig_dataset/` (`train.csv`, `val.csv`, `test.csv`; folder name as in the archive) |
| Rack load profiles | included in `data/`; made by `32_load_profiles.py` from the output of [traffic-heat-load](https://github.com/zaidarafat/traffic-heat-load) and the Alibaba microservice trace v2022 | `data/` |

## Pipeline

| Step | Script | Output |
|---|---|---|
| RQ1: baseline detectors at constant load | `31_baseline_fdd.py` | `results/baseline/` |
| Rack load profiles | `32_load_profiles.py` | `data/load_profiles*.npz` |
| RQ2, RQ3: realistic load and augmentation (`--swap`: halves of the services swapped) | `33_load_rq2.py` | `results/load_dt23/`, `results/load_swap_dt23/` |
| RQ5: load generators | `34_rq4_generators.py` | `results/rq4_dt23/` |
| Compensation, robustness, time course | `35_load_aware.py` | `results/load_aware_dt23/` |
| Bootstrap intervals | `36_bootstrap.py` | `results/bootstrap_dt23/` |
| Check of the first response model on DT23 | `37_dt23_response_check.py` | `results/dt23_check/` |
| Load-response model fitted on DT23 | `38_response_dt23.py` | `results/response_dt23/` |
| Real periods of reduced load | `39_real_lowload.py` | `results/real_lowload/` |
| RQ4: limited real history | `40_limited_history.py` | `results/limited_history/` |
| Figures of the paper | `figures.py` | `figures/` |
| Number of copies; response model held out under imposed load | `41_thesis_ch4.py` | `results/thesis_ch4/runs_*.csv` |
| False alarms in L2 by discharge pressure | `44_l2_episodes.py` | `results/thesis_ch4/l2_episodes.csv` |
| Further analyses of the thesis, not in the paper | `41_thesis_ch4.py` (thresholds, smoothing, repetitions), `42_signatures.py`, `43_cases.py` | `results/thesis_ch4/` |

Run order: 31, 37, 38, then `run_p3_dt23.bat` (33, 33 `--swap`, 40, 35, 34, 36), 39, `python 41_thesis_ch4.py 0 1`, `python 41_thesis_ch4.py summary`, 42–44, and `figures.py`. The batch file sets `P3_RESPONSE=dt23`. Without this variable, scripts 33–36 use the first response model, which was fitted on an event that turned out to be a stop of the unit; it is kept as a contrast. In the script headers, "Paper 2" is the study behind traffic-heat-load, and the generator comparison is called RQ4 (RQ5 in the paper).

## Results

`results/` contains the files behind the tables and figures of the paper.

## Requirements

Python 3.10+ and the packages in `requirements.txt`. No GPU is needed.

## License

MIT. The datasets and the Alibaba trace have their own licenses; see their pages.
