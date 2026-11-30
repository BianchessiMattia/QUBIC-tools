"""
qubic_daily_diagnostic.py

Author: Mattia Bianchessi
Email: mbianchess@apc.in2p3.fr
Created: 2026-10-27

"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from qubicpack.qubicfp import qubicfp
import interactive_timeline as it
from observation_temperature_diagnostic import plot_temperature_diagnostic
from generate_report import create_dataset_yaml, build_report, build_index

from plot_functions import plot_flags, save_figure
from my_themes import set_theme
set_theme('terminal')
plt.ion()

DATA_DIR = Path('/home/mattia/se/data/')
OUTPUT_DIR = Path('/home/mattia/se/daily_diagnostic/')
obs_date = '2026-11-29'
keyword = '__'
output_dir = OUTPUT_DIR / obs_date
output_dir.mkdir(parents=True, exist_ok=True)


### Select the datasets of the observation
datasets = sorted((DATA_DIR / obs_date).glob(f"*{keyword}*"))
datasets

# Keep only the datasets belonging to the observation
datasets = datasets[:1]
datasets

### Observation temperature diagnostic plot
fig, axes = plot_temperature_diagnostic(datasets)
save_figure(output_dir / 'temperature_diagnostic', fig=fig, x_is_date=True, extension='png', dpi=300)

### Interactive timeline of one dataset
dataset_index = 0
a = qubicfp()
a.read_qubicstudio_dataset(str(datasets[dataset_index]))
timeline = it.InteractiveTimeline(a, TES=96, asic=1)
timeline.compute_hk_statistics(scan_axis='Elevation')
timeline.plot()

### HTML report
dataset_path = datasets[dataset_index]
create_dataset_yaml(dataset_path, timeline.hk_stats)
build_report(dataset_path)
build_index()



###################################################



