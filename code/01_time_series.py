#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 4 14:41:05 2026

@author: hyeonsu
"""

import os
import numpy as np
import pandas as pd
from gait_utils import (butter_lowpass_filter, read_marker, heel_strike_detection,
                        time_normalization, cutoff, order, sf, n_points, n_strides,
                        subjects, trials, output_dir)


markers = ['X6', 'Y6', 'Z6']
save_dir = os.path.join(output_dir, "time_series")
os.makedirs(save_dir, exist_ok=True)


def process_trial(subject, trial):
    md = read_marker(subject, trial)

    hs = heel_strike_detection(md['X12'].values, md['X6'].values, mph=100)
    if len(hs) < n_strides + 1:
        print(f"  ❌ not enough heel strikes ({len(hs)})")
        return None

    data_cycles = {}
    for marker in markers:
        pos = butter_lowpass_filter(md[marker].values, cutoff, sf, order)
        vel = np.gradient(pos, 1 / sf)

        cycles = [time_normalization(vel[hs[i]:hs[i + 1]], n_points)
                  for i in range(n_strides)]
        data_cycles[marker] = np.concatenate(cycles)
    return pd.DataFrame(data_cycles)


for subject in subjects:
    for trial in trials:
        df = process_trial(subject, trial)
        if df is None:
            continue
        df.to_csv(os.path.join(save_dir, f"{subject}_trial_{trial}.csv"), index=False)
        print(f"✅ {subject} trial {trial} : {len(df)} points")

print(f"\n✅ Saved: {save_dir}")
