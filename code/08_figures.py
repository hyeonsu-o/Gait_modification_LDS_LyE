#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 26 14:02:56 2026

@author: hyeonsu
"""

import io
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from PIL import Image
from gait_utils import output_dir


fig_dir = os.path.join(output_dir, "figures")
os.makedirs(fig_dir, exist_ok=True)

dpi = 300
width_in = 7.5
conds = ['N', 'LTL', 'TI', 'TO']
colors = ['#404040', '#737373', '#a6a6a6', '#d9d9d9']

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
})

desc = pd.read_csv(os.path.join(output_dir, "stats_descriptive.csv"))
ph = pd.read_csv(os.path.join(output_dir, "stats_posthoc.csv"))


def save_tiff(fig, name):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    if im.size[0] > 2250:
        im = im.resize((2250, round(im.size[1] * 2250 / im.size[0])), Image.LANCZOS)
    im.save(os.path.join(fig_dir, name), compression="tiff_lzw", dpi=(dpi, dpi))
    print(f"✅ {name} : {im.size[0]} x {im.size[1]} px")


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


def bar_figure(variables, titles, ylabels, name):
    fig, axes = plt.subplots(1, 3, figsize=(width_in, 2.5))
    for ax, v, title, ylabel in zip(axes, variables, titles, ylabels):
        d = desc[desc.variable == v].set_index('condition').loc[conds]
        means, sds = d['mean'].values, d['sd'].values
        x = np.arange(len(conds))
        ax.bar(x, means, color=colors, width=0.7, zorder=2)
        ax.errorbar(x, means, yerr=sds, fmt='none', ecolor='black',
                    elinewidth=0.9, capsize=3, capthick=0.9, zorder=3)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(conds)
        ax.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.7, zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins='auto'))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.tick_params(axis='y', length=0)

        lo, hi = (means - sds).min(), (means + sds).max()
        rng = hi - lo
        top = hi + rng * 0.05
        sig = ph[(ph.variable == v) & ph.main_effect_significant & (ph.p_bonf < 0.05)]
        for k, (_, r) in enumerate(sig.iterrows()):
            a, b = r.contrast.split(' vs ')
            x1, x2 = sorted((conds.index(a), conds.index(b)))
            y = hi + rng * (0.05 + 0.12 * k)
            ax.plot([x1, x1, x2, x2], [y, y + rng * 0.02, y + rng * 0.02, y], lw=0.9, c='black')
            ax.text((x1 + x2) / 2, y + rng * 0.03, stars(r.p_bonf), ha='center', va='bottom',
                    fontsize=10)
            top = y + rng * 0.15
        ax.set_ylim(lo - rng * 0.10, top + rng * 0.05)
    fig.tight_layout(w_pad=1.2)
    save_tiff(fig, name)


bar_figure(['Step_width', 'Step_length', 'Stance_time'],
           ['Step Width', 'Step Length', 'Stance Time'], ['m', 'm', 'Time (s)'], "Fig2.tif")
bar_figure(['LyE_AP', 'LyE_ML', 'LyE_VT'], ['AP', 'ML', 'VT'], ['LyE'] * 3, "Fig3.tif")
bar_figure(['Variability_AP', 'Variability_ML', 'Variability_VT'],
           ['AP', 'ML', 'VT'], ['Mean SD'] * 3, "Fig4.tif")


def snpm_figure(npz_name, ylabel, name, label_x=0.65):
    r = np.load(os.path.join(output_dir, npz_name))
    N, L, t, tstar, clusters = r['N'], r['L'], r['t'], float(r['tstar']), r['clusters']
    x = np.arange(N.shape[1])

    fig, axes = plt.subplots(1, 2, figsize=(width_in, 2.8),
                             gridspec_kw={'width_ratios': [1.3, 1], 'wspace': 0.32})
    ax = axes[0]
    for Y, col, lab in [(N, 'black', 'N'), (L, 'red', 'LTL')]:
        m, s = Y.mean(0), Y.std(0)
        ax.plot(x, m, color=col, lw=1.5, label=lab)
        ax.fill_between(x, m - s, m + s, color=col, alpha=0.08, lw=0)
    for c in clusters:
        ax.axvspan(c[0], c[1], color='gray', alpha=0.3, zorder=0, lw=0)
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xlabel('Gait Cycle (%)')
    ax.set_ylabel(ylabel)
    ax.legend(loc='lower left')
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.4)
    ax.set_xlim(0, 100)
    ax.text(-0.2, 1.06, '(a)', transform=ax.transAxes, fontsize=12, va='top')

    ax2 = axes[1]
    ax2.plot(x, t, 'k-', lw=1.3)
    for y in (tstar, -tstar):
        ax2.axhline(y, color='red', linestyle='--', lw=0.9)
    ax2.axhline(0, color='gray', linestyle=':', lw=0.6)
    ax2.fill_between(x, tstar, t, where=(t > tstar), color='gray', alpha=0.5, lw=0)
    ax2.fill_between(x, -tstar, t, where=(t < -tstar), color='gray', alpha=0.5, lw=0)
    for c in clusters:
        idx = np.where((x >= c[0]) & (x <= c[1]))[0]
        if len(idx) == 0:
            continue
        pk = idx[np.argmax(np.abs(t[idx]))]
        ax2.text(np.clip(x[pk], 14, 86), t[pk] + (0.6 if t[pk] > 0 else -0.6), f'p = {c[2]:.3f}',
                 ha='center', va='bottom' if t[pk] > 0 else 'top', fontsize=8,
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='white', linewidth=0.6))
    ax2.set_xlabel('Gait Cycle (%)')
    ax2.set_ylabel('SnPM{ t }')
    ax2.grid(True, linestyle='--', linewidth=0.5, alpha=0.3)
    ax2.set_xlim(0, 100)
    y0, y1 = ax2.get_ylim()
    ax2.set_ylim(y0 - 1.5, y1 + 1.5)
    ax2.text(label_x, tstar, f'α=0.05;  $t^*$={tstar:.3f} ', color='red', ha='right', va='bottom',
             fontsize=8, transform=ax2.get_yaxis_transform())
    ax2.text(-0.2, 1.06, '(b)', transform=ax2.transAxes, fontsize=12, va='top')
    save_tiff(fig, name)


snpm_figure("SnPM_S1.npz", 'Angular Velocity (°/s)', "S1_Fig.tif")
snpm_figure("SnPM_S2.npz", 'Velocity (mm/s)', "S2_Fig.tif", label_x=0.50)
print(f"\n✅ Saved: {fig_dir}")
