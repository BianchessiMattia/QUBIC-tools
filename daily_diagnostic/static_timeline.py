"""
static_timeline.py
Author: Mattia Bianchessi
Email: mbianchess@apc.in2p3.fr
Created: 2026-12-02

Non-interactive version of interactive_timeline.py: TES signal on the host axis with all available housekeeping quantities on their own twinned Y axes.
"""
import numpy as np
import matplotlib.pyplot as plt

from my_themes import get_color
from plot_functions import save_figure

SPINE_STEP = 80


class StaticTimeline:
    """
    Static daily diagnostic figure: TES signal on the host axis, all
    available housekeeping quantities on their own outward-shifted
    twinned Y axes.

    Attributes
    ----------
    fig, host_ax : Figure, Axes
        The figure and the host (TES signal) axis.
    axes : dict
        Housekeeping quantity name -> its own twinned Axes.
    hk_stats : dict
        Minimal statistics filled by compute_summary().
    """

    def __init__(self, a, TES=96, asic=1):
        self.dataset_name = a.dataset_name
        self.read_data(a, TES, asic)


    def read_data(self, a, TES=96, asic=1):
        # TES signal
        args = a.args_ok(TES, asic)
        if args is not None:
            TES, asic = args
        self.TES = TES
        self.asic = asic

        ADU = a.asic(asic).timeline(TES=TES)
        t_tes = a.asic(asic).timeline_timeaxis()
        d_tes = t_tes.astype('datetime64[s]')
        self.tes_data = (t_tes, d_tes, ADU)

        # Housekeeping data
        hk_quantities = []
        hk_data = {}

        az = a.azimuth()
        if az is not None:
            t_az = a.timeaxis(datatype='azimuth')
            d_az = t_az.astype('datetime64[s]')
            hk_quantities.append("Azimuth")
            hk_data["Azimuth"] = (t_az, d_az, az)
        else:
            print("WARNING: Azimuth data not available.")

        el = a.elevation()
        if el is not None:
            t_el = a.timeaxis(datatype='elevation')
            d_el = t_el.astype('datetime64[s]')
            hk_quantities.append("Elevation")
            hk_data["Elevation"] = (t_el, d_el, el)
        else:
            print("WARNING: Elevation data not available.")

        Tbath = a.Tbath[1]
        if Tbath is not None:
            t_Tbath = a.Tbath[0]
            d_Tbath = t_Tbath.astype('datetime64[s]')
            hk_quantities.append("Tbath")
            hk_data["Tbath"] = (t_Tbath, d_Tbath, Tbath)
        else:
            print("WARNING: Tbath data not available.")

        T1K = a.get_hk('1K Stage')
        if T1K is not None:
            t_T1K = a.timeaxis(datatype='1K Stage')
            d_T1K = t_T1K.astype('datetime64[s]')
            hk_quantities.append("T_1K")
            hk_data["T_1K"] = (t_T1K, d_T1K, T1K)
        else:
            print("Warning: T_1K data not available.")

        hwp = a.hwp_position()
        if hwp is not None:
            t_hwp = a.timeaxis(datatype='hwp')
            d_hwp = t_hwp.astype('datetime64[s]')
            hk_quantities.append("HWP")
            hk_data["HWP"] = (t_hwp, d_hwp, hwp)
        else:
            print("Warning: HWP data not available.")

        dome = a.dome()
        if dome['ok']:
            dome_a = dome['DOME A']
            dome_b = dome['DOME B']
            t_dome = a.timeaxis(datatype='dome')
            d_dome = t_dome.astype('datetime64[s]')
            hk_quantities.append("Dome")
            hk_data["Dome"] = (t_dome, d_dome, dome_a, dome_b)
        else:
            print("Warning: Dome status data not available.")

        self.hk_quantities = hk_quantities
        self.hk_data = hk_data
        del a


    def compute_summary(self):
        """
        Minimal statistics for the automatic report, in the format that
        build_summary() in generate_report.py reads from hk_stats.
        """
        # Time span from the TES timeline
        t, date, _ = self.tes_data
        self.hk_stats = {"general": {"start_time": date[0],
                                     "end_time": date[-1],
                                     "duration": t[-1] - t[0]}}

        # Azimuth/Elevation range shown in the summary
        for name in ("Azimuth", "Elevation"):
            pos = self.hk_data[name][2]
            self.hk_stats[name] = {"min": np.min(pos), "max": np.max(pos)}

        # Temperature of the two stages
        for name in ("Tbath", "T_1K"):
            if name in self.hk_quantities:
                temp = self.hk_data[name][2]
                self.hk_stats[name] = {"mean": np.nanmean(temp),
                                       "min": np.nanmin(temp),
                                       "max": np.nanmax(temp)}

        # Dome door angles
        if "Dome" in self.hk_quantities:
            _, _, dome_a, dome_b = self.hk_data["Dome"]
            self.hk_stats["Dome"] = {"min": min(np.nanmin(dome_a), np.nanmin(dome_b)),
                                     "max": max(np.nanmax(dome_a), np.nanmax(dome_b))}


    def plot(self):
        # Build figure and axes
        fig, ax = plt.subplots()
        fig.subplots_adjust(right=0.65, left=0.07, top=0.95, bottom=0.1)
        ax.set_title(f'Dataset: {self.dataset_name}, TES={self.TES}, ASIC={self.asic}')

        # Plot TES signal
        color = get_color(0)
        ax.spines["left"].set_position(("outward", 0))
        ax.spines["left"].set_color(color)
        _, d_tes, ADU = self.tes_data
        ax.plot(d_tes, ADU, color=color)
        ax.tick_params(axis='y', labelcolor=color, pad=5)
        ax.set_ylabel('ADU', color=color, ha='center', va='bottom')
        ax.set_xlabel('Time (UTC)')
        fig.autofmt_xdate()

        # Plot Housekeeping data, one outward-shifted twinned axis each
        spine_pos = 0
        axes_hk = {}
        if "Azimuth" in self.hk_quantities:
            color = get_color(1)
            axaz = ax.twinx()
            axaz.spines["right"].set_position(("outward", spine_pos))
            axaz.spines['right'].set_edgecolor(color)
            axaz.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_az, az = self.hk_data["Azimuth"]
            axaz.plot(d_az, az, color=color)
            axaz.set_ylabel('Azimuth', color=color, rotation=270, ha='center', va='bottom')
            axaz.set_ylim(0, 360)
            spine_pos += SPINE_STEP
            axes_hk["Azimuth"] = axaz

        if "Elevation" in self.hk_quantities:
            color = get_color(2)
            axel = ax.twinx()
            axel.spines['right'].set_position(('outward', spine_pos))
            axel.spines['right'].set_edgecolor(color)
            axel.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_el, el = self.hk_data["Elevation"]
            axel.plot(d_el, el, color=color)
            axel.set_ylabel('Elevation', color=color, rotation=270, ha='center', va='bottom')
            axel.set_ylim(25, 75)
            spine_pos += SPINE_STEP
            axes_hk["Elevation"] = axel

        if "Tbath" in self.hk_quantities:
            color = get_color(3)
            axbath = ax.twinx()
            axbath.spines['right'].set_position(('outward', spine_pos))
            axbath.spines['right'].set_edgecolor(color)
            axbath.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_Tbath, Tbath = self.hk_data["Tbath"]
            axbath.plot(d_Tbath, Tbath, color=color)
            axbath.set_ylabel('T$_\\mathrm{bath}$ [K]', rotation=270, ha='center', va='bottom', color=color)
            spine_pos += SPINE_STEP
            axes_hk["Tbath"] = axbath

        if "T_1K" in self.hk_quantities:
            color = get_color(4)
            ax1K = ax.twinx()
            ax1K.spines['right'].set_position(('outward', spine_pos))
            ax1K.spines['right'].set_edgecolor(color)
            ax1K.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_T1K, T1K = self.hk_data["T_1K"]
            ax1K.plot(d_T1K, T1K, color=color)
            ax1K.set_ylabel('T$_\\mathrm{1K}$ [K]', rotation=270, ha='center', va='bottom', color=color)
            spine_pos += SPINE_STEP
            axes_hk["T_1K"] = ax1K

        if "HWP" in self.hk_quantities:
            color = get_color(5)
            axhwp = ax.twinx()
            axhwp.spines['right'].set_position(('outward', spine_pos))
            axhwp.spines['right'].set_edgecolor(color)
            axhwp.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_hwp, hwp = self.hk_data["HWP"]
            axhwp.plot(d_hwp, hwp, ls='none', marker='.', color=color)
            axhwp.set_ylabel('HWP position', rotation=270, ha='center', va='bottom', color=color)
            axhwp.set_ylim(-0.5, 7.5)
            spine_pos += SPINE_STEP
            axes_hk["HWP"] = axhwp

        if "Dome" in self.hk_quantities:
            color = get_color(6)
            axdome = ax.twinx()
            axdome.spines['right'].set_position(('outward', spine_pos))
            axdome.spines['right'].set_edgecolor(color)
            axdome.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_dome, dome_a, dome_b = self.hk_data["Dome"]
            axdome.plot(d_dome, dome_a, ls='none', marker='x', color=color)
            axdome.plot(d_dome, dome_b, ls='none', marker='o', color=color)
            axdome.set_ylabel('DOME Door Open angle', rotation=270, ha='center', va='bottom', color=color)
            axdome.set_ylim(20, 95)
            spine_pos += SPINE_STEP
            axes_hk["Dome"] = axdome

        self.fig = fig
        self.host_ax = ax
        self.axes = axes_hk


    def save(self, output_dir):
        """
        Save the figure as a PNG (publication theme) in output_dir.

        Parameters
        ----------
        output_dir : pathlib.Path
            Folder of the observation day (reports/<date_obs>/).

        Returns
        -------
        str
            File name of the PNG, to be listed under `figures` in the
            dataset yaml (paths there are relative to reports/<date_obs>/).
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"static_timeline_{self.dataset_name}"
        axes_list = [self.host_ax] + list(self.axes.values())

        save_figure(output_dir / stem, fig=self.fig, ax=axes_list, x_is_date=True, tag="auto", extension="png", themes=["publication"])

        return f"{stem}_auto_publication.png"
