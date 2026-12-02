#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 12 13:55:02 2026

@author: hyeonsu
"""

import os
import numpy as np
import pandas as pd
from gait_utils import (butter_lowpass_filter, read_marker, read_angle,
                        heel_strike_detection, toe_off_detection, time_normalization,
                        cutoff, order, sf, dt, n_points, subjects, trials, output_dir)


def calculate_stance_times(hs, to):
    stance_times = []
    for i in range(len(hs) - 1):
        cand = [t for t in to if hs[i] < t < hs[i + 1]]
        if not cand:
            stance_times.append(np.nan)
            continue
        stance_time = (cand[0] - hs[i]) / sf
        stance_times.append(stance_time if 0 < stance_time < 2.0 else np.nan)
    return stance_times


def stride_cycles(signal, hs, n_limit, filt=True):
    cycles = []
    for i in range(len(hs) - 1):
        start, end = hs[i], hs[i + 1]
        if end <= start or start >= n_limit or end > n_limit:
            cycles.append(np.full(n_points, np.nan))
            continue
        seg = signal[start:end]
        if filt:
            seg = butter_lowpass_filter(seg, cutoff, sf, order)
        cycles.append(time_normalization(seg, n_points))
    return np.array(cycles)


def process_trial(subject, trial):
    md = read_marker(subject, trial)
    ad = read_angle(subject, trial)

    for col in ['X9', 'Y9', 'X12', 'Y12']:
        md[col] = butter_lowpass_filter(md[col].values, cutoff, sf, order)

    L_heel_X, L_heel_Y = md['X9'].values, md['Y9'].values
    R_heel_X, R_heel_Y = md['X12'].values, md['Y12'].values
    R_toe_X = md['X11'].values
    sacrum_X = md['X6'].values

    R_hs = heel_strike_detection(R_heel_X, sacrum_X)
    R_to = toe_off_detection(R_hs, R_toe_X, sacrum_X)

    R_step_length = [abs(R_heel_X[b] - L_heel_X[b]) / 1000 for b in R_hs]
    R_step_width = [abs(R_heel_Y[b] - L_heel_Y[b]) / 1000 for b in R_hs]

    R_stance_time = calculate_stance_times(R_hs, R_to)

    trunk_cycles = stride_cycles(ad['Trunk Lean'].values, R_hs, len(ad))
    fpa_cycles = stride_cycles(ad['Right'].values, R_hs, len(ad))

    peak_lean = [np.max(c) for c in trunk_cycles if not np.all(np.isnan(c))]
    fpa_mean = np.nanmean(fpa_cycles, axis=0)

    R_heel_ML_v = np.gradient(R_heel_Y, dt)
    heel_cycles = stride_cycles(R_heel_ML_v, R_hs, len(md), filt=False)

    results = {'Subject': subject,
               'Trial': trial,
               'Step_width': np.nanmean(R_step_width),
               'Step_length': np.nanmean(R_step_length),
               'Stance_time': np.nanmean(R_stance_time),
               'Peak_trunk_lean': np.nanmean(peak_lean),
               'FPA': np.nanmean(fpa_mean[15:40])}
    return results, np.nanmean(heel_cycles, axis=0)


all_res = []
heel_res = []

for subject in subjects:
    for trial in trials:
        res, heel_v = process_trial(subject, trial)
        all_res.append(res)
        heel_res.append([subject, trial] + list(heel_v))
        print(f"✅ {subject} trial {trial} : width {res['Step_width']:.3f} m, "
              f"lean {res['Peak_trunk_lean']:.2f} deg, FPA {res['FPA']:.2f} deg")

pd.DataFrame(all_res).to_csv(os.path.join(output_dir, "spatiotemporal.csv"), index=False)
pd.DataFrame(heel_res, columns=['Subject', 'Trial'] + [f"p{i}" for i in range(n_points)]) \
  .to_csv(os.path.join(output_dir, "heel_ML_velocity.csv"), index=False)
print(f"\n✅ Saved: {output_dir}")
