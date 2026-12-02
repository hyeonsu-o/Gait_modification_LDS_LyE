#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 7 11:27:19 2026

@author: hyeonsu
"""

import os
import pandas as pd
import numpy.polynomial.polynomial as poly
from nonlinear_toolkit.LyE_R_modified import LyE_R_modified
from gait_utils import subjects, trials, cond_names, output_dir, sf


int_var = ['X6', 'Y6', 'Z6']
direction = {'X6': 'AP', 'Y6': 'ML', 'Z6': 'VT'}
ts_dir = os.path.join(output_dir, "time_series")

start = 0
finish = 50

group_tau = {'X6': 16, 'Y6': 16, 'Z6': 12}
group_dim = {'X6': 5, 'Y6': 5, 'Z6': 5}


all_res = []

for subject in subjects:
    for trial in trials:
        filename = os.path.join(ts_dir, f"{subject}_trial_{trial}.csv")
        if not os.path.exists(filename):
            print(f"  ❌ File not found: {filename}")
            continue

        norm_dat = pd.read_csv(filename)

        for v in int_var:
            temp = norm_dat[v].values
            tau_val = int(group_tau[v])
            DE = int(group_dim[v])

            x = LyE_R_modified(temp, Fs=sf, tau=tau_val, dim=DE)
            time = x[0]
            [intercept, slope] = poly.polyfit(time[start:finish], x[2, start:finish], 1)

            all_res.append({'subject': subject,
                            'trial': trial,
                            'condition': cond_names[trial],
                            'direction': direction[v],
                            'tau': tau_val,
                            'dim': DE,
                            'LyE': slope * sf})
        print(f"✅ {subject} trial {trial}")

all_res = pd.DataFrame(all_res)
all_res.to_csv(os.path.join(output_dir, "LyE.csv"), index=False)
print(f"\n✅ Saved: {os.path.join(output_dir, 'LyE.csv')}")
