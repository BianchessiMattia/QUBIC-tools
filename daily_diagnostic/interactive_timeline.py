"""
interactive_timeline.py

Author: Mattia Bianchessi
Email: mbianchess@apc.in2p3.fr
Created: 2026-08-11

Interactive daily diagnostic tool for QUBIC TES timelines. Loads the TES signal for a given TES/ASIC together with all available housekeeping quantities (Azimuth, Elevation, Tbath, T_1K, HWP position, Dome status), and produces a multi-axis interactive plot with the TES signal on the host axis and each housekeeping quantity on its own outward-shifted twin Y axis.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, TextBox
from pathlib import Path

from my_themes import get_color, apply_theme, THEMES
from plot_functions import on_click, save_figure

SPINE_STEP = 80


class InteractiveTimeline:
    """
    Interactive daily diagnostic viewer: TES signal on the host axis, all
    available housekeeping quantities overlaid on their own outward-shifted
    twinned Y axes, with checkboxes to toggle curves, per-axis Y min/max
    textboxes, and a Save PDF button.

    Attributes
    ----------
    fig, host_ax : Figure, Axes
        The figure and the host (TES signal) axis.
    axes : dict
        Housekeeping quantity name -> its own twinned Axes.
    curve_tes : Line2D
        The TES signal line on the host axis.
    curves_hk : dict
        Housekeeping quantity name -> Line2D (or list of Line2D for Dome).
    """

    def __init__(self, a, TES=96, asic=1):
        self.dataset_name = a.dataset_name
        self.read_data(a, TES, asic)

        # Thresholds/tolerances used by compute_hk_statistics()
        self.v_tolerance = 0.11     # deg/s 
        self.v_max_nominal = 1.0    # deg/s
        self.Tbath_threshold = 0.380  # K
        self.T1K_threshold = 1.1      # K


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


    def plot(self):
        # Build figure and axes
        fig, ax = plt.subplots()
        fig.subplots_adjust(right=0.5, left=0.07, top=0.95, bottom=0.1)
        ax.set_title(f'Dataset: {self.dataset_name}, TES={self.TES}, ASIC={self.asic}')

        # Plot TES signal
        color = get_color(0)
        ax.spines["left"].set_position(("outward", 0))
        ax.spines["left"].set_color(color)
        _, d_tes, ADU = self.tes_data
        curve_tes = ax.plot(d_tes, ADU, color=color)
        ax.tick_params(axis='y', labelcolor=color, pad=5)
        ax.set_ylabel('ADU', color=color, ha='center', va='bottom')
        ax.set_xlabel('Time (UTC)')
        fig.autofmt_xdate()

        # Plot Housekeeping data
        spine_pos = 0
        curves_hk = {}
        axes_hk = {}
        if "Azimuth" in self.hk_quantities:
            color = get_color(1)
            axaz = ax.twinx()
            axaz.spines["right"].set_position(("outward", spine_pos))
            axaz.spines['right'].set_edgecolor(color)
            axaz.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_az, az = self.hk_data["Azimuth"]
            curve = axaz.plot(d_az, az, color=color)
            axaz.set_ylabel('Azimuth', color=color, rotation=270, ha='center', va='bottom')
            axaz.set_ylim(0, 360)
            spine_pos += SPINE_STEP
            curves_hk["Azimuth"] = curve[0]
            axes_hk["Azimuth"] = axaz

        if "Elevation" in self.hk_quantities:
            color = get_color(2)
            axel = ax.twinx()
            axel.spines['right'].set_position(('outward', spine_pos))
            axel.spines['right'].set_edgecolor(color)
            axel.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_el, el = self.hk_data["Elevation"]
            curve = axel.plot(d_el, el, color=color)
            axel.set_ylabel('Elevation', color=color, rotation=270, ha='center', va='bottom')
            axel.set_ylim(25, 75)
            spine_pos += SPINE_STEP
            curves_hk["Elevation"] = curve[0]
            axes_hk["Elevation"] = axel

        if "Tbath" in self.hk_quantities:
            color = get_color(3)
            axbath = ax.twinx()
            axbath.spines['right'].set_position(('outward', spine_pos))
            axbath.spines['right'].set_edgecolor(color)
            axbath.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_Tbath, Tbath = self.hk_data["Tbath"]
            curve = axbath.plot(d_Tbath, Tbath, color=color)
            axbath.set_ylabel('T$_\\mathrm{bath}$ [K]', rotation=270, ha='center', va='bottom', color=color)
            spine_pos += SPINE_STEP
            curves_hk["Tbath"] = curve[0]
            axes_hk["Tbath"] = axbath

        if "T_1K" in self.hk_quantities:
            color = get_color(4)
            ax1K = ax.twinx()
            ax1K.spines['right'].set_position(('outward', spine_pos))
            ax1K.spines['right'].set_edgecolor(color)
            ax1K.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_T1K, T1K = self.hk_data["T_1K"]
            curve = ax1K.plot(d_T1K, T1K, color=color)
            ax1K.set_ylabel('T$_\\mathrm{1K}$ [K]', rotation=270, ha='center', va='bottom', color=color)
            spine_pos += SPINE_STEP
            curves_hk["T_1K"] = curve[0]
            axes_hk["T_1K"] = ax1K

        if "HWP" in self.hk_quantities:
            color = get_color(5)
            axhwp = ax.twinx()
            axhwp.spines['right'].set_position(('outward', spine_pos))
            axhwp.spines['right'].set_edgecolor(color)
            axhwp.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_hwp, hwp = self.hk_data["HWP"]
            curve = axhwp.plot(d_hwp, hwp, ls='none', marker='.', color=color)
            axhwp.set_ylabel('HWP position', rotation=270, ha='center', va='bottom', color=color)
            axhwp.set_ylim(-0.5, 7.5)
            spine_pos += SPINE_STEP
            curves_hk["HWP"] = curve[0]
            axes_hk["HWP"] = axhwp

        if "Dome" in self.hk_quantities:
            color = get_color(6)
            axdome = ax.twinx()
            axdome.spines['right'].set_position(('outward', spine_pos))
            axdome.spines['right'].set_edgecolor(color)
            axdome.tick_params(axis='y', labelcolor=color, pad=5)
            _, d_dome, dome_a, dome_b = self.hk_data["Dome"]
            curve = axdome.plot(d_dome, dome_a, ls='none', marker='x', color=color)
            curve += axdome.plot(d_dome, dome_b, ls='none', marker='o', color=color)
            axdome.set_ylabel('DOME Door Open angle', rotation=270, ha='center', va='bottom', color=color)
            axdome.set_ylim(20, 95)
            spine_pos += SPINE_STEP
            curves_hk["Dome"] = curve
            axes_hk["Dome"] = axdome

        self.fig = fig
        self.host_ax = ax
        self.curve_tes = curve_tes
        self.curves_hk = curves_hk
        self.axes = axes_hk

        # Checkboxes
        n = len(self.hk_quantities)
        ax_checkbox = fig.add_axes([0.87, 0.75, 0.1, 0.2])
        self.check_buttons = CheckButtons(ax_checkbox, self.hk_quantities, [True] * n)

        for label in self.check_buttons.labels:
            label.set_fontsize(12)

        self.check_buttons.set_check_props({'sizes': [110] * n, 'facecolor': '#ECEFF4'})
        self.check_buttons.set_frame_props({'sizes': [110] * n, 'edgecolor': '#ECEFF4'})
        self.check_buttons.on_clicked(self._toggle_curve)

        # Textboxes for y limits
        axes_textbox = []
        self.textboxes = {}
        for i, name in enumerate(self.hk_quantities):
            ax_ylim = fig.add_axes([0.90, 0.65 - i * 0.07, 0.07, 0.05])
            axes_textbox.append(ax_ylim)
            box_ylim = TextBox(ax_ylim, f"{name} min/max", hovercolor='none', color='none', label_pad=0.05)
            box_ylim.on_submit(lambda val, ax=axes_hk[name]: self._on_y_submit(val, ax))
            self.textboxes[name] = box_ylim

        # Save PDF button
        ax_save = fig.add_axes([0.87, 0.15, 0.05, 0.05])
        self.widget_axes = [ax_checkbox, ax_save] + axes_textbox
        self.save_button = Button(ax_save, 'Save PDF', color='none', hovercolor='none')
        self.save_counter = [0]  # single-element list so the callback can mutate it
        self.save_button.on_clicked(self._save_pdf)

        # Click handler: print (date, y) under the mouse on left-click
        data_axes = [self.host_ax] + list(self.axes.values())
        self.fig.canvas.mpl_connect('button_press_event', lambda event: on_click(event, axes=data_axes))

        plt.show()

    def _toggle_curve(self, label):
        """Checkbox callback: show/hide a curve together with its own Y axis."""
        item = self.curves_hk[label]
        if isinstance(item, (list, tuple)):
            visible = not item[0].get_visible()
            for line in item:
                line.set_visible(visible)
        else:
            visible = not item.get_visible()
            item.set_visible(visible)

        self.axes[label].yaxis.set_visible(visible)
        self.axes[label].spines["right"].set_visible(visible)

        # Re-pack outward spine offsets for the remaining visible axes,
        spine_pos = 0
        for name in self.hk_quantities:
            if self.axes[name].yaxis.get_visible():
                self.axes[name].spines['right'].set_position(('outward', spine_pos) )
                spine_pos += SPINE_STEP

        plt.draw()

    def _on_y_submit(self, value, ax):
        """
        Textbox callback: parse 'min, max' (or 'min max') from a single
        string and set both Y limits of the given axis at once.
        """
        parts = value.replace(',', ' ').split()
        if len(parts) != 2:
            print(f"WARNING: Expected 'min max', got '{value}'; ignoring.")
            return

        try:
            ymin, ymax = float(parts[0]), float(parts[1])
        except ValueError:
            print(f"WARNING: '{value}' contains invalid numbers; ignoring.")
            return

        ax.set_ylim(ymin, ymax)
        plt.draw()

    def _save_pdf(self, event):
        """
        Save-button callback: export the plot area only (widgets hidden
        for the duration) to an incrementally numbered vector PDF.
        """
        fig = event.canvas.figure
        axes_list = [self.host_ax] + list(self.axes.values())

        for ax in self.widget_axes:
            ax.set_visible(False)

        date_str = self.dataset_name.split("_")[0]
        output_dir = Path(__file__).parent / date_str
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = output_dir / f'interactive_timeline_{self.dataset_name}'

        try:
            self.save_counter[0] += 1
            save_figure(filename, fig=fig, ax=axes_list, x_is_date=True, tag=f"{self.save_counter[0]:02d}")
        finally:
            for ax in self.widget_axes:
                ax.set_visible(True)
            fig.canvas.draw_idle()

        #for theme_name in THEMES:
        #    apply_theme(theme_name, fig=fig, ax=axes_list)
        #    output_path = output_dir / f"{self.dataset_name}_{self.save_counter[0]:#02d}_{theme_name}.pdf"
        #    fig.savefig(output_path, bbox_inches='tight', facecolor=THEMES[theme_name]["bg"])
        #    print(f"Saved {output_path}")

        #apply_theme("terminal", fig=fig, ax=axes_list, x_is_date=True)

        #for ax in self.widget_axes:
        #    ax.set_visible(True)
        #plt.draw()


    def _basic_stats(self, values):
        """Mean, min, max, and standard deviation over the full array."""
        return {
            'mean': np.mean(values),
            'min': np.min(values),
            'max': np.max(values),
            'std': np.std(values),
        }

    def compute_hk_statistics(self, scan_axis=None):
        """
        Compute diagnostic statistics for each available housekeeping
        quantity in self.hk_quantities. Results are stored in
        self.hk_stats as a nested dict: {quantity_name: {stat_name: value}}.

        Parameters
        ----------
        scan_axis : str or None
            Which axis ("Azimuth" or "Elevation") is actively scanning in
            this dataset.
        """
        self.hk_stats = {}

        # TES signal
        t, date, _ = self.tes_data
        self.hk_stats["general"] = {'start_time': date[0], 'end_time': date[-1], 'duration': t[-1] - t[0]}


        # Azimuth / Elevation
        for name in ("Azimuth", "Elevation"):
            if name not in self.hk_quantities:
                continue

            t_unix, date, pos = self.hk_data[name]
            stats = self._basic_stats(pos)

            if name == scan_axis:
                total_time = t_unix[-1] - t_unix[0] 
                dt = np.diff(t_unix)
                v = np.diff(pos) / dt

                # +1/-1/0 state per sample interval: moving forward,
                # moving backward, or stationary (turnaround)
                states = np.where(np.abs(v) < 0+self.v_tolerance, 0, np.sign(v)).astype(int)
                boundaries = np.where(np.diff(states) != 0)[0] + 1
                seg_starts = np.concatenate(([0], boundaries))
                seg_ends = np.concatenate((boundaries, [len(states)]))


                leg_times = []
                dead_times = []
                max_speed_time = 0.0

                for k in range(max(len(seg_starts -1), 0)):
                    s, e = seg_starts[k], seg_ends[k]
                    duration = t_unix[e] - t_unix[s]
                    if states[s] == 0:
                        dead_times.append(duration)
                    else:
                        leg_times.append(duration)
                        seg_dt = dt[s:e]
                        max_speed_time += seg_dt[ np.abs(v[s:e]) >= (self.v_max_nominal - self.v_tolerance)].sum()

                stats.update({
                    'n_scans': len(leg_times) // 2,
                    'n_legs': len(leg_times),
                    'leg_durations': leg_times,
                    'dead_times': dead_times,
                    'total_duration': total_time,
                    'total_dead_time': sum(dead_times),
                    'dead_time_fraction': sum(dead_times) / total_time,                    
                    'time_at_max_speed': max_speed_time,
                    'time_at_max_speed_fraction': max_speed_time / total_time,
                })

            self.hk_stats[name] = stats

        # Tbath / T_1K
        for name, threshold in (("Tbath", self.Tbath_threshold), ("T_1K", self.T1K_threshold)):
            if name not in self.hk_quantities:
                continue

            t_unix, d, temp = self.hk_data[name]
            stats = self._basic_stats(temp)

            total_time = t_unix[-1] - t_unix[0]

            above = temp > threshold
            time_above = 0.
            if above.any:
                time_above = t_unix[1:][above[1:]].sum() - t_unix[:-1][above[1:]].sum()

            stats.update({
                'start_value': temp[0],
                'end_value': temp[-1],
                'delta': temp[-1] - temp[0],
                'time_above_threshold': time_above,
                'time_above_threshold_fraction': time_above / total_time,
            })

            self.hk_stats[name] = stats

        # HWP
        if "HWP" in self.hk_quantities:
            t_hwp, d_hwp, hwp = self.hk_data["HWP"]

            boundaries = np.where(np.diff(hwp) != 0)[0] + 1
            seg_starts = np.concatenate(([0], boundaries))
            seg_ends = np.concatenate((boundaries, [len(hwp)-2]))

            starts_mid_rotation = hwp[seg_starts[0]] == 0
            
            
            seg_durations = t_hwp[seg_ends] - t_hwp[seg_starts]
            remove_idx = np.where(seg_durations < 4)[0]

            remove_starts = []
            remove_ends = []
            for i in remove_idx:
                if hwp[seg_starts[i]-1] == 0 and hwp[seg_ends[i]+1] != 0:
                    remove_starts.append(i)
                    remove_ends.append(i-1)
                if hwp[seg_starts[i]-1] != 0 and hwp[seg_ends[i]+1] == 0:
                    remove_ends.append(i)
                    remove_starts.append(i+1)
                if hwp[seg_starts[i]-1] == 0 and hwp[seg_ends[i]+1] == 0:
                    remove_starts.append(i)
                    remove_ends.append(i-1)
                    remove_ends.append(i)
                    remove_starts.append(i+1)
            seg_starts = np.delete(seg_starts, remove_starts)
            seg_ends = np.delete(seg_ends, remove_ends)
            
            seg_positions = []
            seg_durations = []
            seg_start_times = []
            for k in range(max(len(seg_starts), 0)):
                s, e = seg_starts[k], seg_ends[k]
                positions, frequencies = np.unique(hwp[s:e], return_counts=True)
                seg_positions.append(positions[np.argmax(frequencies)])
                seg_durations.append(t_hwp[e]- t_hwp[s])
                seg_start_times.append(t_hwp[s])


            position_events = []
            rotation_events = []
            for k in range(max(len(seg_starts), 0)):
                if seg_positions[k] == 0:
                    from_pos = seg_positions[k - 1] if k > 0 else None
                    to_pos = seg_positions[k + 1] if k + 1 < len(seg_starts) else None
                    rotation_events.append({
                        'from': from_pos,
                        'to': to_pos,
                        'start': seg_start_times[k],
                        'duration': seg_durations[k],
                    })
                else:
                    position_events.append({
                        'position': seg_positions[k],
                        'start': seg_start_times[k],
                        'duration': seg_durations[k],
                    })

            rotation_durations = [ev['duration'] for ev in rotation_events]

            self.hk_stats["HWP"] = {
                'starts_mid_rotation': bool(starts_mid_rotation),
                'position_events': position_events,
                'rotation_events': rotation_events,
                'rotation_duration_mean': np.mean(rotation_durations) if rotation_durations else None,
                'rotation_duration_median': np.median(rotation_durations) if rotation_durations else None,
                'rotation_duration_std': np.std(rotation_durations) if rotation_durations else None,
                'total_time_rotating': np.sum(rotation_durations) if rotation_durations else None,
                'fraction_time_rotating': np.sum(rotation_durations) / (t_hwp[-1] - t_hwp[0]) if rotation_durations else None
            }

        for quantity, stats in self.hk_stats.items():
            print(f"\n=== {quantity} ===")
            for key, value in stats.items():
                print(f"  {key}: {value}")
