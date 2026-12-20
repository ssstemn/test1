# EXP29: physical observability + causal information value

This is the isolated research branch of ssstemn/test1, based on 250e196883a6f273e509a1a7849b598f18ea0563. Recovered source/data dependencies from user-provided v1.7/v1.9/v2.4 archives are included only as needed to replay EXP29. No modification to historical results or original main branch. No paper PDFs included.

Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3. Run from repository root:
```bash
python isac_v18/exp29/a.py
python isac_v18/exp29/a.py --new
python isac_v18/exp29/c.py
python isac_v18/exp29/b.py
python isac_v18/exp29/audit.py
```
The output folder is overwritten only within EXP29; old historical code is read-only. Do not execute legacy resume_v24.py directly: it appends records. C imports only rate/solve function ASTs. A historical and C replay frozen observations. A new uses independent DEVELOPMENT seeds, not the reserved blind set. B is an isolated ideal-direction physical-budget contrast, not a deployable or feedback-closed-loop system.

See physical_budget.md and the v2.6 handoff for limits and next decision. All rows of all trajectories are included; undetected candidates are stored for diagnosis, gated CSVs mark failed estimates missing. Covariance matrix is not exported; covariance error and passive angle/power are exported. Reconstructed source dependencies are only the minimum needed, not a complete history archive. Raw outputs are reproducible locally from the scripts and included frozen synthetic observations. Complete A and B frame candidates and C trajectory rates are in results/raw (split compressed files; see its README).
