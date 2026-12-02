#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 13 15:08:44 2026

@author: hyeonsu
"""

import os
import pandas as pd
from gait_utils import subjects, trials, n_points, n_strides, output_dir


markers = ['X6', 'Y6', 'Z6']
direction = {'X6': 'AP', 'Y6': 'ML', 'Z6': 'VT'}
ts_dir = os.path.join(output_dir, "time_series")


all_res = []

for subject in subjects:
    for trial in trials:
        norm_dat = pd.read_csv(os.path.join(ts_dir, f"{subject}_trial_{trial}.csv"))

        row = {'Subject': subject, 'Trial': trial}
        for m in markers:
            cycles = norm_dat[m].values.reshape(n_strides, n_points)
            row[f"SD_{direction[m]}"] = cycles.std(axis=0).mean()
        all_res.append(row)
        print(f"✅ {subject} trial {trial}")

pd.DataFrame(all_res).to_csv(os.path.join(output_dir, "variability.csv"), index=False)
print(f"\n✅ Saved: {os.path.join(output_dir, 'variability.csv')}")
