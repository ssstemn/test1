# Raw results
Reassemble compressed files from binary parts, verify SHA256, then decompress, e.g.
```bash
cat a_historical.csv.gz.part* > a_historical.csv.gz
cat a_new.csv.gz.part* > a_new.csv.gz
cat b_physics_frames.csv.gz.part* > b_physics_frames.csv.gz
sha256sum -c raw.sha256
gzip -dk a_historical.csv.gz a_new.csv.gz b_physics_frames.csv.gz c_tracks.csv.gz
```
The A CSVs record ungated candidates for every H1 frame and paired H0 maximum scores. Use a_summary.csv / independent_dev/a_summary.csv for the per-method gates. A.py also emits separate gated tables locally. Raw data are synthetic simulation outputs, not paper PDFs or personal information.
