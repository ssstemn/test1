# v1.2 — Sum-rate objective, separation audit and tracking pilot

Base: f9cd24b485ccd118e845f3d421a20c9fed236f4e. Four scripts in this directory were run locally using NumPy 2.3.5. Projection-only numerical path and geometry predictor reconstructed from frozen Stage 5 sources because original NPZ was unavailable locally. Ambiguity 760/1248 and CRPS reproduce the earlier report to displayed precision; active matching detection/range/false-alarm rates reproduce EXP26a1. Not a bytewise NPZ reproduction or a new independent confirmation.

Run in repository root:
```sh
python -m pip install numpy
python isac_v11/run.py
python isac_v11/refine.py
python isac_v11/frontend.py
python isac_v11/tracking.py
```

Results regenerated under results/. Local archive contains CSV, NPZ and logs. Original files untouched; all four scripts use the same source as actual local runs. No full upstream test suite run.

## Sum-rate (fixed illumination, no coding rate or risk constraints)

108 train trajectories, 96 test, 16 frames, 1248 decisions after three observed frames; seeds 241000/246000 + motion offsets of 100. 64 nearest joint transition samples. No observation uses all training transitions. Paired stratified trajectory bootstrap 4000 draws seed 465001.

| Method | 3 dB | 6 dB |
|---|---:|---:|
| Equal/no observation | 6.970020 | 7.026754 |
| Passive | 6.980660 | 7.033989 |
| Geometry prior | 6.979680 | 7.033263 |
| Ideal current range | 6.989919 | 7.042142 |
| Ideal current position | 6.990643 | 7.041765 |
| Future oracle | 7.031058 | 7.106006 |

Units bit/s/Hz. Ideal range vs geometry prior: +.0102385 [.0022608,.0191276] and +.0088795 [.0024157,.0160203]. Ambiguity group +.0161981/.0140160, remainder +.0009572/.0008801. 201-action grid: +.0096695/.0076937. Continuous future-CSI oracle +.0613971/.0795801 over equal. 76.92%/71.96% oracle power fraction within [.4,.6]. Small effect, not attributable to coarse grid; no reason to change objective again. Fixed equal illumination and symmetric fixed ZF only. Ideal range is a diagnostic, not a universal information upper bound.

## Frontend separation

1536 test snapshots: static clutter residual max 7.7814e-14 under exact row-space model. Median retained echo energy .0017547/.370966/.400033 by low radial/turning/moving. Post-projection array-energy SIJNR -48.54/-26.32/-23.31 dB (before matched processing gain). 36 calibration and 54 test trajectories, 648 target frames, 216 null frames, same EXP26a1 seeds. Raw/weighted valid range fraction .311728/.339506; test false alarm .083333/.013889, not matched. Linear JNR RMSE .0373417 before reconstruction -> .0327067/.0322450; covariance mean relative Frobenius error .0750676 -> .0671116/.0670895. Low radial raw JNR .033774 -> .034147: incorrect subtraction can hurt. No new claim of white filter superiority. Static row projection cannot recover zero-radial echo; acknowledge limitation.

## Exploratory causal tracking

Same 54 test trajectories, raw projection estimates. Fixed physical priors, not independently calibrated. 100 ms CV EKF, range and passive DOA, no duplicate active angle update. Two consecutive credible observations plus innovation gate. Recorded measurement is reconstructed algebraically from truth + recorded error; deployable interface should pass measurement directly and check no truth leakage. Sparse ideal uses actual accepted schedule and smaller measurement variance, so not pure error-only ablation. Range RMSE passive 8.7315, actual 6.8800, sparse ideal 6.7889, continuous ideal .03265 m. Actual accepts 23.30% frames, 19/54 tracks with anchor, 31.33% frames ever anchored. Low radial 0/18 anchors, no improvement; turning 8.0415->5.8750, moving 10.6306->7.5132. Nominal 90% coverage 100% for passive/actual, conservative. No next-frame predictive calibration or communication coupling yet.

## Next task

Use actual measured-range tracking in the same 16-frame train/cal/confirmation partition and feed causal posterior geometry samples to joint distance-ratio interference prediction; preserve radiation/geometry dependence and residual propagation errors. Assess prediction, achievable sum rate, oracle regret with same power grids and equal budget. Preserve all low-radial failures. Compare passive geometry prior, actual range tracking, sparse/continuous ideal, future oracle. Before general beamforming, prespecify physically consistent sweeps of user angular separation, interference strength relative to legal link, and user count; quantify oracle opportunity. Do not cherry-pick favorable topologies, do not reintroduce old risk/throughput target, no unconditional guarantee of full system gain. Use actual beam/power-dependent observations for any full closed-loop claim.
