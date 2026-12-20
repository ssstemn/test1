# EXP29 execution log (2026-12-20)

## Recovery
- Branch research/stage5-exp23-exp25 fetched through authenticated GitHub API; HEAD 250e196883a6f273e509a1a7849b598f18ea0563, tree d5620b861fbf769d90990a8594aca9c879b03032.
- Remote does not contain isac_v12 through isac_v17. Direct HTTPS git ls-remote failed due to environment TLS certificate verification; no insecure TLS bypass; GitHub connector used for repository operations. Isolated branch research/exp29-diagnostics based on that commit.
- Recovered previous user artifacts ISAC_EXP26e_v1.7.zip, ISAC_EXP26f_v1.9_partial.zip, ISAC_EXP27_v2.1_partial.zip, ISAC_EXP28_v2.4.zip and EXP28_E2_results.zip. v2.4 manifest: all 24 entries OK; v1.7 isac_v14 manifest checked. Dependency files copied unchanged. Only needed historical synthetic observation NPZ files included.
- Old NPZ seed arrays inspected for ledger; new high-entropy deterministic seeds checked against recovered trajectory seeds. No reserved blind pool used. Seed ledger is not a full proof against every pre-v1.7 random seed in remote historical scripts.
- Python 3.12; numpy 2.3.5, scipy 1.17.0, pandas 2.2.3, matplotlib 3.10.8. OPENBLAS_NUM_THREADS=1 in simulation scripts.

## Commands and checks
- `python isac_v18/exp29/a.py`: 36 T2 historical calibration trajectories ×16 frames, all 8 branches H0/H1; reproduced old/scalar/rank1 scores exactly (576 frames each), range error differences below 1.5e-14 m. 11 unit checks passed.
- `python isac_v18/exp29/a.py --new`: 60 select and 60 accept independent development trajectories, 960 frames each, same 8 branches; paired threshold and 4000 stratified bootstrap.
- `python isac_v18/exp29/c.py`: both topologies ×96 historical tracks ×13 decision frames; 12 information branches, fixed ZF and WMMSE. Historical 24 means exactly reproduced to floating precision. Nested 64/256/1024 SAA on 36 states per topology, independent 2048 samples score and 64/256/1024 SLSQP audit. First attempt failed on pandas DataFrame.info name collision; fixed bracket indexing, reran entire C script; retained failure log.
- `python isac_v18/exp29/b.py`: four physical configurations, 36 historical tracks ×16 frames each, 288 selection and 288 acceptance. First attempt failed in projection axis/rank initialization; corrected array layout and QR of rank-3 QPSK symbol subspace; restarted and completed. Ideal known angle only and randomized shared QPSK; no dedicated sensing stream.
- `python isac_v18/exp29/audit.py`: exact old replay, 100000 known-template sufficient-coordinate Monte Carlo trials per rho, PFA equivalence checks, B paired CI.
- `python isac_v18/exp29/plot.py`: three-panel results image.

## Findings
- A historical D0/D1 valid 56.25%/27.08%. New independent developer acceptance D0/D1 54.79%/26.56%, paired D1-D0 -28.23 percentage points [−33.75,−23.02], PFA difference +0.31 pp [−1.25,+1.88] (within ±2 pp equivalence). D1 moving/turning 40.63%/36.25%, low radial 2.81%; active/silent 11.06%/52.07%. D1a known-template empirical PD 37.50%, theoretical 39.02% under ideal Gaussian covariance; PFA 4.69%. D1 vs D2 = -4.58 pp for angle loss, D3 vs D2 +1.56 pp under fixed thresholds. Scalar and old candidate positions identical on all historical 576 frames; score scaling explains threshold/normalization gain.
- B ideal P 62.15%, P-f 48.96%, P-T fixed energy 78.47%, P-T fixed average power 82.99%; PFA 2.78%,4.51%,5.56%,5.56%. P-T vs P fixed-energy +16.32 pp [8.33,25.00]; PFA +2.78 pp [0.69,4.86], NOT established equal PFA. High-frequency search grid is undersampled relative to Doppler resolution; do not attribute P-f result to carrier alone.
- C T2 strong passive 7.536390, actual 7.533516, G 7.543786, R 7.543384, C_learn 7.544105, U_current 7.541507, C 7.559386, F 7.730491 bit/s/Hz. C-B +0.0230 [0.01343,0.03282]. No C2 or downstream D/E/F. The known full-state opportunity remains small. See tables.
- G0: frozen replay and listed checks passed; not full reference-paper reproduction. G1: historical/new D1 fails 70% moving/turning; B physical feasibility candidate only (historical and unequal PFA). G2: C-B ~0.023 < planning reference 0.05, no sufficient evidence of larger causal benefit. Route back to analysis GPT, no automatic change of main model.

## Limits
- U is true current UE power with learned KNN, not actual 8-bit feedback. C learned geometry/radiation features added with training SD scaling, not strict Bayes information value. Old B uses the historical separated-power measurements; raw-passive-only is not newly retuned.
- SAA audit on preselected 36 states, not full 1024-sample repeat. WMMSE local solver; small numerical nonmonotonic deviations (~1e-8), no global bound. Fixed channel/observations, not closed loop.
- A D3 only shrink 0.2 fixed-angle plus D4 old/scalar/rank1 full search; not every D3 variant run separately. Historical known covariance assumed white coherent rank-1 jammer. D1a records diagnostic q/rho, not range. A scalar match positions exactly equivalent for historical tracks.
- B R full reference configurations, P-A/P-W shared-waveform optimization, real pulse timing/propagation hardware checks, no residual SI; no independent physical validation set. P-T total energy accounts for CP but slight finite-QPSK power realization deviation. Full covariance arrays and activity probability are not exported; power+angle/covariance errors, raw and gated estimates available/reconstructable. No parameter tuning on acceptance or formal blind.
