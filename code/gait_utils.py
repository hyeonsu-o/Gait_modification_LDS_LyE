#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 4 10:12:37 2026

@author: hyeonsu
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.interpolate import CubicSpline
from detecta import detect_peaks


cutoff = 11
order = 4
sf = 100
dt = 1 / sf
n_points = 100
n_strides = 150

subjects = [f"S{i:02d}" for i in range(1, 11)]
trials = ['1', '2', '3', '4']
cond_names = {'1': 'N', '2': 'LTL', '3': 'TI', '4': 'TO'}

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")
output_dir = os.path.join(base_dir, "output")


def butter_lowpass_filter(data, cutoff, sf, order):
    nyq = 0.5 * sf
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low')
    y = filtfilt(b, a, data)
    return y


def read_marker(subject, trial):
    marker_file = os.path.join(data_dir, subject, f"{trial}_marker.csv")
    md = pd.read_csv(marker_file, sep='\t', skiprows=6)
    md.columns = pd.read_csv(marker_file, sep='\t', skiprows=4, nrows=1).columns
    return md


def read_angle(subject, trial):
    angle_file = os.path.join(data_dir, subject, f"{trial}_angle.csv")
    ad = pd.read_csv(angle_file, sep='\t', skiprows=3)
    ad.columns = pd.read_csv(angle_file, sep='\t', skiprows=2, nrows=1).columns
    return ad


def heel_strike_detection(heel, sacrum, mph=None):
    hs = detect_peaks(np.asarray(heel) - np.asarray(sacrum), mph=mph, show=False)
    if len(hs) >= n_strides + 1:
        mid = len(hs) // 2
        hs = hs[mid - 75:mid + 76]
    return hs


def toe_off_detection(hs, toe, sacrum):
    to_all = detect_peaks(np.asarray(sacrum) - np.asarray(toe), show=False)
    to_all = [t for t in to_all if hs[0] <= t <= hs[-1]]
    to = []
    for i in range(len(hs) - 1):
        cand = [t for t in to_all if hs[i] < t < hs[i + 1]]
        if cand:
            to.append(cand[0])
    return np.array(to)


def time_normalization(data, n=n_points):
    secs = len(data) / sf
    old_time = np.linspace(0, secs, len(data))
    new_time = np.linspace(0, secs, n)
    f = CubicSpline(old_time, data, bc_type='natural')
    return f(new_time)
