#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 21 10:46:09 2026

@author: hyeonsu
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import shapiro, ttest_rel
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multitest import multipletests
from gait_utils import output_dir, data_dir


conds = ['N', 'LTL', 'TI', 'TO']
trial_to_cond = {1: 'N', 2: 'LTL', 3: 'TI', 4: 'TO'}
planned = [('LTL', 'N'), ('TI', 'N'), ('TO', 'N')]
alpha = 0.05


def to_wide(df, value):
    d = df.copy()
    d['cond'] = d['Trial'].astype(int).map(trial_to_cond)
    return d.pivot(index='Subject', columns='cond', values=value)[conds]


lye = pd.read_csv(os.path.join(output_dir, "LyE.csv"))
lye = lye.rename(columns={'subject': 'Subject', 'trial': 'Trial'})
st = pd.read_csv(os.path.join(output_dir, "spatiotemporal.csv"))
var = pd.read_csv(os.path.join(output_dir, "variability.csv"))
fat = pd.read_csv(os.path.join(data_dir, "fatigue.csv"))

variables = {}
for d in ['AP', 'ML', 'VT']:
    variables[f"LyE_{d}"] = to_wide(lye[lye.direction == d], 'LyE')
for v in ['Step_width', 'Step_length', 'Stance_time', 'Peak_trunk_lean', 'FPA']:
    variables[v] = to_wide(st, v)
for d in ['AP', 'ML', 'VT']:
    variables[f"Variability_{d}"] = to_wide(var, f"SD_{d}")
variables['Fatigue_VAS'] = pd.DataFrame(fat[['110', '120', '130', '140']].values,
                                        index=fat['Subject'], columns=conds)


def mauchly_test(X):
    n, k = X.shape
    p = k - 1
    C = np.linalg.qr(np.column_stack([np.ones(k), np.eye(k)[:, :p]]))[0][:, 1:]
    T = C.T @ np.cov(X, rowvar=False, ddof=1) @ C
    W = np.linalg.det(T) / (np.trace(T) / p) ** p
    f = 1 - (2 * p ** 2 + p + 2) / (6 * p * (n - 1))
    chi2 = -(n - 1) * f * np.log(W)
    dof = p * (p + 1) / 2 - 1
    p_val = stats.chi2.sf(chi2, dof)
    eps = np.trace(T) ** 2 / (p * np.trace(T @ T))
    return W, chi2, int(dof), p_val, eps


desc_rows, norm_rows, aov_rows, ph_rows = [], [], [], []

for name, wide in variables.items():
    X = wide.values.astype(float)
    n = X.shape[0]

    for c in conds:
        desc_rows.append({'variable': name, 'condition': c, 'n': n,
                          'mean': wide[c].mean(), 'sd': wide[c].std(ddof=1)})

    for c in conds:
        W, p = shapiro(wide[c])
        norm_rows.append({'variable': name, 'condition': c, 'W': W, 'p': p,
                          'normal': p >= alpha})

    W_m, chi2, dof, p_m, eps = mauchly_test(X)

    long = wide.reset_index().melt(id_vars='Subject', var_name='cond', value_name='value')
    res = AnovaRM(data=long, depvar='value', subject='Subject', within=['cond']).fit()
    F = res.anova_table['F Value'].iloc[0]
    df1 = res.anova_table['Num DF'].iloc[0]
    df2 = res.anova_table['Den DF'].iloc[0]
    p_unc = res.anova_table['Pr > F'].iloc[0]
    eta = (F * df1) / (F * df1 + df2)

    gg = p_m < alpha
    if gg:
        df1_r, df2_r = df1 * eps, df2 * eps
        p_r = stats.f.sf(F, df1_r, df2_r)
    else:
        df1_r, df2_r, p_r = df1, df2, p_unc

    aov_rows.append({'variable': name, 'mauchly_W': W_m, 'mauchly_p': p_m,
                     'eps_GG': eps, 'GG_corrected': gg,
                     'df1': df1_r, 'df2': df2_r, 'F': F, 'p': p_r,
                     'p_uncorrected': p_unc, 'eta_p2': eta,
                     'significant': p_r < alpha})
    print(f"{name:18s} F({df1_r:.2f}, {df2_r:.2f}) = {F:.2f}, p = {p_r:.4f}, "
          f"eta_p2 = {eta:.2f}{'  (GG)' if gg else ''}")

    raw_p, rows = [], []
    for a, b in planned:
        diff = wide[a] - wide[b]
        t, p = ttest_rel(wide[a], wide[b])
        se = diff.std(ddof=1) / np.sqrt(n)
        t_crit = stats.t.ppf(1 - alpha / 2, n - 1)
        rows.append({'variable': name, 'contrast': f"{a} vs {b}",
                     'mean_diff': diff.mean(), 't': t, 'df': n - 1, 'p': p,
                     'CI95_low': diff.mean() - t_crit * se,
                     'CI95_high': diff.mean() + t_crit * se,
                     'cohens_dz': diff.mean() / diff.std(ddof=1)})
        raw_p.append(p)
    p_bonf = multipletests(raw_p, method='bonferroni')[1]
    for r, pb in zip(rows, p_bonf):
        r['p_bonf'] = pb
        r['main_effect_significant'] = p_r < alpha
        ph_rows.append(r)


pd.DataFrame(desc_rows).to_csv(os.path.join(output_dir, "stats_descriptive.csv"), index=False)
pd.DataFrame(norm_rows).to_csv(os.path.join(output_dir, "stats_normality.csv"), index=False)
pd.DataFrame(aov_rows).to_csv(os.path.join(output_dir, "stats_anova.csv"), index=False)
pd.DataFrame(ph_rows).to_csv(os.path.join(output_dir, "stats_posthoc.csv"), index=False)
print(f"\n✅ Saved: {output_dir}")
