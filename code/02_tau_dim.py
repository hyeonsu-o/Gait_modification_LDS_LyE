#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 6 16:03:48 2026

@author: hyeonsu
"""

import os
import numpy as np
import pandas as pd
from nonlinear_toolkit.AMI_Stergiou import AMI_Stergiou
from nonlinear_toolkit.FNN_modified import FNN_modified
from gait_utils import subjects, trials, cond_names, output_dir


int_var = ['X6', 'Y6', 'Z6']
direction = {'X6': 'AP', 'Y6': 'ML', 'Z6': 'VT'}
ts_dir = os.path.join(output_dir, "time_series")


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

            [tau, ami] = AMI_Stergiou(temp, L=200, to_matlab=False, n_bins=0)
            tau_val = int(tau[0][0])

            [dE, dim] = FNN_modified(temp, tau=tau_val, MaxDim=12, Rtol=15, Atol=2, speed=1)

            all_res.append({'subject': subject,
                            'trial': trial,
                            'condition': cond_names[trial],
                            'channel': v,
                            'direction': direction[v],
                            'tau': tau_val,
                            'dim': int(dim)})
        print(f"✅ {subject} trial {trial}")

all_res = pd.DataFrame(all_res)
all_res.to_csv(os.path.join(output_dir, "tau_dim_individual.csv"), index=False)

med = all_res.groupby(['channel', 'direction'])[['tau', 'dim']].median().reset_index()
med['tau_fixed'] = med['tau'].round().astype(int)
med['dim_fixed'] = med['dim'].round().astype(int)
med.to_csv(os.path.join(output_dir, "tau_dim_median.csv"), index=False)

print("\n", med)
print(f"\n✅ Saved: {output_dir}")
