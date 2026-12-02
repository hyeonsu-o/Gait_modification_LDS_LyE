#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 19 17:20:31 2026

@author: hyeonsu
"""

import os
import numpy as np
import pandas as pd
import spm1d
from gait_utils import (butter_lowpass_filter, read_marker, read_angle,
                        heel_strike_detection, time_normalization,
                        cutoff, order, sf, dt, n_points, subjects, output_dir)


alpha = 0.05
iterations = 1024


def trunk_angular_velocity(subject, trial):
    md = read_marker(subject, trial)
    ad = read_angle(subject, trial)

    for col in ['X6', 'X12']:
        md[col] = butter_lowpass_filter(md[col].values, cutoff, sf, order)
    trunk = butter_lowpass_filter(ad['Trunk Lean'].values, cutoff, sf, order)

    R_hs = heel_strike_detection(md['X12'].values, md['X6'].values)

    cycles = []
    for i in range(len(R_hs) - 1):
        start, end = R_hs[i], R_hs[i + 1]
        if end <= start or end > len(trunk):
            continue
        vel = np.gradient(trunk[start:end], dt)
        cycles.append(time_normalization(vel, n_points))
    return np.nanmean(cycles, axis=0)


def snpm_paired(A, B):
    np.random.seed(0)
    t = spm1d.stats.nonparam.ttest_paired(A, B)
    return t.inference(alpha=alpha, two_tailed=True, iterations=iterations)


def save_result(name, N, L, ti):
    rows = []
    for k, c in enumerate(ti.clusters or [], 1):
        if c.P < alpha:
            rows.append({'Figure': name, 'Cluster': k,
                         'Start (%)': round(c.endpoints[0], 1),
                         'End (%)': round(c.endpoints[1], 1),
                         'p': round(c.P, 4)})
            print(f"  cluster {k} : {c.endpoints[0]:.1f}-{c.endpoints[1]:.1f}%  p = {c.P:.4f}")
    clusters = np.array([[c.endpoints[0], c.endpoints[1], c.P] for c in (ti.clusters or [])
                         if c.P < alpha]).reshape(-1, 3)
    np.savez(os.path.join(output_dir, f"SnPM_{name}.npz"),
             N=N, L=L, t=ti.z, tstar=ti.zstar, clusters=clusters)
    return rows


all_rows = []

print("S1 : Trunk angular velocity (N vs LTL)")
N = np.array([trunk_angular_velocity(s, '1') for s in subjects])
L = np.array([trunk_angular_velocity(s, '2') for s in subjects])
ti = snpm_paired(L, N)
print(f"  t* = ±{ti.zstar:.3f}")
all_rows += save_result('S1', N, L, ti)

print("\nS2 : Right heel ML velocity (N vs LTL)")
heel = pd.read_csv(os.path.join(output_dir, "heel_ML_velocity.csv"))
heel['Trial'] = heel['Trial'].astype(str)
cols = [c for c in heel.columns if c.startswith('p')]
N = np.array([heel[(heel.Subject == s) & (heel.Trial == '1')][cols].values[0] for s in subjects])
L = np.array([heel[(heel.Subject == s) & (heel.Trial == '2')][cols].values[0] for s in subjects])
N, L = -N[:, 1:], -L[:, 1:]
ti = snpm_paired(N, L)
print(f"  t* = ±{ti.zstar:.3f}")
all_rows += save_result('S2', N, L, ti)

pd.DataFrame(all_rows).to_csv(os.path.join(output_dir, "SnPM_clusters.csv"), index=False)
print(f"\n✅ Saved: {os.path.join(output_dir, 'SnPM_clusters.csv')}")
