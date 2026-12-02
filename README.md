Effects of lateral trunk lean and foot progression angle modifications on local dynamic stability during gait in healthy adults

Hyeonsu Oh, MS, Seungryong Lee, MS, Sangsoo Park, PhD*
Department of Sports Convergence, Korea University, 30019 Sejong-city, South Korea

DOI: [10.5281/zenodo.24748977](https://doi.org/10.5281/zenodo.24748977)


## Data

`data/S01`–`S10`, trial 1 = N, 2 = LTL, 3 = TI, 4 = TO

- `{trial}_marker.csv`: marker positions (mm, 100 Hz), X = AP, Y = ML, Z = VT
  1 Sternum, 2 T1, 3 T2, 4 T10, 5 Offset, 6 V.Sacral,
  7 L.Ankle, 8 L.Toe, 9 L.Heel, 10 R.Ankle, 11 R.Toe, 12 R.Heel
- `{trial}_angle.csv`: trunk lean and foot progression angles (deg)
- `fatigue.csv`: fatigue VAS. `100` on arrival, `110`/`120`/`130`/`140` before
  trial 1/2/3/4

## Code

Run in order from `code/`:

```
pip install -r requirements.txt
python 01_time_series.py     # sacrum velocity, 150 strides x 100 points
python 02_tau_dim.py         # tau (AMI), embedding dimension (FNN)
python 03_LyE.py             # LyE (tau = 16, 16, 12; dE = 5)
python 04_spatiotemporal.py  # step width/length, stance time, trunk lean, FPA
python 05_variability.py     # sacrum velocity variability
python 06_SnPM.py            # SnPM, N vs LTL
python 07_statistics.py      # RM-ANOVA, paired t-tests
python 08_figures.py         # figures
```

Results are saved in `output/`.

`code/nonlinear_toolkit/` contains `AMI_Stergiou.py`, `FNN_modified.py` and
`LyE_R_modified.py` from the Nonlinear Analysis Toolkit (Sarwar et al., 2023),
under its own license (BSD 3-Clause, see `code/nonlinear_toolkit/LICENSE.txt`).

## License

Code: MIT (except `code/nonlinear_toolkit/`). Data: CC BY 4.0.
