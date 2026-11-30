"""
observation_temperature_diagnostic.py

Author: Mattia Bianchessi
Email: mbianchess@apc.in2p3.fr
Created: 2026-10-21

Plot the 1K and TES stage temperatures around a multi-dataset
observation, flagging the fridge cycles that overlap it. Each dataset is
shaded green if the temperatures are stable, or red if its time span overlaps
a fridge cycle.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pathlib import Path

from qubicpack.qubicfp import qubicfp
from qubic_sys.hk_utilities import HK_QUANTITIES, load_hk, load_fridge_cycles

from plot_functions import plot_flags
#from my_themes import set_theme, get_color, THEMES
from my_themes import get_color

CYCLES_DIR = Path('/home/mattia/se/cryogenics/')

def plot_temperature_diagnostic(datasets):
    # Observation start/end: first sample of the first dataset, last sample of the last one
    a = qubicfp()
    a.read_qubicstudio_dataset(str(datasets[0]))
    start_obs = a.timeaxis(asic=1)[0].astype('datetime64[s]')
    del a

    a = qubicfp()
    a.read_qubicstudio_dataset(str(datasets[-1]))
    end_obs = a.timeaxis(asic=1)[-1].astype('datetime64[s]')
    del a

    flags_observation = {start_obs: "Observation start", end_obs: "Observation end"}

    # Plot window: observation padded by 5 h on each side
    start_date_plot = start_obs + np.timedelta64(-5, 'h')
    end_date_plot = end_obs + np.timedelta64(5, 'h')

    # Dataset boundaries: start times are parsed from the folder names, each dataset ends where the next begins
    starts_all_ds = np.array([np.datetime64(d.name[:19].replace("_", "T").replace(".", ":", 2)) for d in datasets])
    ends_all_ds = np.append(starts_all_ds[1:], end_obs)

    ### Load housekeeping data in the plot window
    data = {
        '1K_stage': load_hk(HK_QUANTITIES['1K']['1K_stage'], start_date_plot, end_date_plot),
        'tes_stage': load_hk(HK_QUANTITIES['300mK']['tes_stage'], start_date_plot, end_date_plot),
    }

    ### Fridge cycles overlapping the observation
    cycles_1K_starts, cycles_1K_ends = load_fridge_cycles(CYCLES_DIR / 'cycles_1Kstage.csv', start_obs, end_obs)
    cycles_300mK_starts, cycles_300mK_ends = load_fridge_cycles(CYCLES_DIR / 'cycles_300mKstage.csv', start_obs, end_obs)

    flags_1K_cycle = {t: "1K fridge cycle start" for t in cycles_1K_starts}
    flags_1K_cycle.update({t: "1K fridge cycle end" for t in cycles_1K_ends})
    flags_300mK_cycle = {t: "300mK fridge cycle start" for t in cycles_300mK_starts}
    flags_300mK_cycle.update({t: "300mK fridge cycle end" for t in cycles_300mK_ends})

    # A dataset is bad if its time span overlaps any cycle 
    cycles_starts = np.concatenate([cycles_1K_starts, cycles_300mK_starts])
    cycles_ends = np.concatenate([cycles_1K_ends, cycles_300mK_ends])
    bad_ds = ((starts_all_ds[:, None] < cycles_ends[None, :]) & (ends_all_ds[:, None] > cycles_starts[None, :])).any(axis=1)

    ### Figure
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(19,10), gridspec_kw={'hspace': 0.05})
    fig.autofmt_xdate()

    ax1.plot(data['1K_stage']['date'], data['1K_stage']['temperature'], marker='.', ls='none', color=get_color(0), zorder=3)
    ax1.set_ylim(0.9, 3)
    ax1.set_ylabel('Temperature [K]')

    ax2.plot(data['tes_stage']['date'], data['tes_stage']['temperature'], marker='.', ls='none', color=get_color(1), zorder=3)
    ax2.set_ylim(0.31, 0.37)
    ax2.set_ylabel('Temperature [K]')
    ax2.set_xlabel('Date [UT]')

    # Colour code: green = good dataset (stable T), red = overlaps a fridge cycle
    ds_colors = [get_color(3) if bad else get_color(2) for bad in bad_ds]
    for ax in (ax1, ax2):
        for s, e, col in zip(starts_all_ds, ends_all_ds, ds_colors):
            ax.axvspan(s, e, facecolor=col, alpha=0.25, lw=0, zorder=0)
        # Grey lines delimiting consecutive datasets
        for s in starts_all_ds[1:]:
            ax.axvline(s, ls='-', lw=0.8, color='grey', zorder=2)
        # Observation and fridge cycle flags
        for flags in (flags_observation, flags_1K_cycle, flags_300mK_cycle):
            plot_flags(ax, flags)

    # Dataset numbers above the top axis, centred on each dataset
    x_c = starts_all_ds + (ends_all_ds - starts_all_ds) / 2
    for i, (x, col) in enumerate(zip(x_c, ds_colors)):
        ax1.text(x, 1.01, str(i + 1), ha='center', va='bottom', fontsize=9, color=col, transform=ax1.get_xaxis_transform())
    ax1.text(0.5, 1.06, 'Dataset number', transform=ax1.transAxes, ha='center', va='bottom', fontsize=10)

    # Legends: stage temperature + dataset colour code
    ds_patches = [Patch(facecolor=get_color(2), alpha=0.4, label='Good dataset'),
                  Patch(facecolor=get_color(3), alpha=0.4, label='Bad dataset: during fridge cycle')]
    ax1.legend(handles=[Line2D([], [], marker='.', ls='none', color=get_color(0), label='1K stage temperature')] + ds_patches)
    ax2.legend(handles=[Line2D([], [], marker='.', ls='none', color=get_color(1), label='TES stage temperature')] + ds_patches)
    
    return fig, (ax1,ax2)
