#!/usr/bin/env python3
"""
Filename: coinft_axis_check.py
Description: Guided "does the sensor respond?" check for a single CoinFT connected
             directly through a KitProg (USB-UART bridge, 1 Mbaud, 0x02 ... 0x03 packets).
             No Teensy or reference sensor needed.

Flow:
  1. HANDS OFF while the sensor is zeroed (shown in red at the top of the plot).
  2. Guided steps, one per axis: RELAX, then a prompt such as "PRESS DOWN" with a countdown.
  3. A summary in the terminal: which axis responded most in each step, and how far the
     raw capacitance channels moved above their noise floor.
  4. The live plot keeps running until you close the window.

The force/torque numbers come from the trained model in hardware_configs/. If that model was
trained on a different CoinFT unit, the absolute values (N, Nm) will be off, but the raw-channel
check still tells you whether the sensor itself responds.

Usage:
  python visualization/coinft_axis_check.py              # auto-detects the KitProg
  python visualization/coinft_axis_check.py --port /dev/ttyACM0
  python visualization/coinft_axis_check.py --free       # live view only, no guided steps
"""

import argparse
import json
import os
import struct
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import serial
import serial.tools.list_ports
from matplotlib.animation import FuncAnimation

# =========================
# Configuration
# =========================
BAUD_RATE      = 1000000
KITPROG_VID    = 0x04B4     # Cypress
SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR     = os.path.join(SCRIPT_DIR, '..', 'hardware_configs')
DEFAULT_SENSOR = 'CFT24'

SKIP_SAMPLES   = 1000       # ~5 s at 200 Hz: let the start-up drift settle before taring (it is fastest
                            # right after the stream starts; taring on it locks onto a moving baseline)
ZERO_SECONDS   = 2.0        # How long to average for the zero offset
TRACK_TC_S     = 20.0       # Zero tracking (live views only): time constant for following slow drift
TRACK_WINDOW   = 100        # packets (~0.5 s) checked for "small and steady" before the zero is moved
TRACK_SMALL    = 8.0        # ... every channel's change within this many noise-std of zero
TRACK_STEADY   = 3.0        # ... and its spread within this many noise-std
SMOOTH_WINDOW  = 10         # Moving-average window for display
PLOT_SECONDS   = 10.0
RELAX_SECONDS  = 5.0        # Rest between steps; the next instruction is shown during this time
STEP_SECONDS   = 7.0        # How long to hold each load
RESPONSE_SNR   = 10.0       # Raw change must exceed this many noise-std to count as "responds"

AXES  = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
UNITS = ['N', 'N', 'N', 'Nm', 'Nm', 'Nm']

# (everyday comparison, what is being tested, what to do, expected axis index)
# Assumes a ruler/stick screwed across the top disc, lying left-right, connector tail toward you.
# "Forward" = away from you, "side" = to your right. Signs don't matter, only which axis dominates.
GUIDED_STEPS = [
    ("Pressing a doorbell",          "Fz - straight-down force",
     "Press straight DOWN on the middle of the ruler",                       2),
    ("Sliding a coaster forward",    "Fx - sideways force (forward)",
     "Push the ruler FORWARD, flat - don't press down or tilt",              0),
    ("Sliding a coaster sideways",   "Fy - sideways force (to the side)",
     "Push the ruler to the RIGHT, flat - don't press down or tilt",         1),
    ("One side of a seesaw",         "Mx - roll (tilt left/right)",
     "Press down on the RIGHT end of the ruler",                             3),
    ("Seesaw turned 90 degrees",     "My - pitch (tilt forward/back)",
     "Press down on the FAR side of the disc (12 o'clock)",                  4),
    ("Turning a key",                "Mz - yaw (twist)",
     "Rotate the ruler flat, like a clock hand",                             5),
]


# =========================
# Helpers
# =========================
def banner(msg):
    print("\n" + "=" * 60 + f"\n  {msg}\n" + "=" * 60, flush=True)


def find_port(default='/dev/ttyACM0'):
    for p in serial.tools.list_ports.comports():
        if p.vid == KITPROG_VID:
            return p.device
    return default


def open_coinft(port):
    """Opens the port, puts the CoinFT in idle and returns (serial, packet_size)."""
    try:
        ser = serial.Serial(port, BAUD_RATE, timeout=0.1, exclusive=True)
    except serial.SerialException as e:
        raise RuntimeError(f"Can't open {port}: {e}\n"
                           f"Another program (an older coinft script?) may still have it open. "
                           f"Check with: pgrep -af coinft") from e
    ser.write(b'i'); time.sleep(0.2); ser.reset_input_buffer()
    ser.write(b'q'); time.sleep(0.05)
    r = ser.read(1)
    if not r:
        ser.close()
        raise RuntimeError(f"No reply from CoinFT on {port}. Is the board powered and connected?")
    return ser, r[0] - 1      # bytes after the start byte (incl. end byte)


def load_model(sensor):
    linear_path = os.path.join(CONFIG_DIR, f'{sensor}_linear.json')
    if os.path.exists(linear_path):         # this coin's own fit (coinft_grid_fit.py)
        W = np.array(json.load(open(linear_path))['W'], dtype=np.float32)
        return (lambda raw_zeroed: W @ np.asarray(raw_zeroed, dtype=np.float32)), linear_path
    model_path = os.path.join(CONFIG_DIR, f'{sensor}_MLP.onnx')
    norm_path  = os.path.join(CONFIG_DIR, f'{sensor}_norm.json')
    session = ort.InferenceSession(model_path)
    with open(norm_path) as f:
        n = json.load(f)
    norm = {k: np.array(n[k], dtype=np.float32) for k in ('mu_x', 'sd_x', 'mu_y', 'sd_y')}
    input_name = session.get_inputs()[0].name

    def predict(raw_zeroed):
        x = ((raw_zeroed - norm['mu_x']) / norm['sd_x']).astype(np.float32).reshape(1, -1)
        y = session.run(None, {input_name: x})[0].flatten()
        return y * norm['sd_y'] + norm['mu_y']

    return predict, model_path


class CoinFT:
    """Reads packets in a background thread and runs the model on each one."""

    def __init__(self, port, predict, auto_port=True, track_zero=False):
        """track_zero: after taring, let the zero follow slow drift (TRACK_TC_S) while the load is small
        and steady. For live views; measurement scripts cancel drift themselves and leave it off."""
        self.port = port
        self.track_zero = track_zero
        self._recent = deque(maxlen=TRACK_WINDOW)
        self.auto_port = auto_port      # re-detect the KitProg after a disconnect (its name can change)
        self.ser, self.packet_size = open_coinft(port)
        self.predict = predict
        self.num_ch = (self.packet_size - 1) // 2
        self.connected = True
        self.disconnect_times = []

        self.lock = threading.Lock()
        self.zero_samples = []
        self.offset = None
        self.ft_zero = None
        self.noise_std = None
        self.history = deque(maxlen=int(PLOT_SECONDS * 400))   # (t, ft[6], raw_delta[ch])
        self.record = None                                     # list to append to during a step
        self.count = 0
        self.running = True

    def start(self):
        self.ser.write(b's')
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        try:
            self.ser.write(b'i')
        except (serial.SerialException, OSError):
            pass
        finally:
            self.ser.close()

    def zero_progress(self):
        """0..1 over the warm-up wait (SKIP_SAMPLES) and the zero average together."""
        target = ZERO_SECONDS * self.rate_estimate()
        done = min(self.count, SKIP_SAMPLES) + len(self.zero_samples)
        return min(1.0, done / max(SKIP_SAMPLES + target, 1))

    def rate_estimate(self):
        return 200.0   # Hz; measured on the KitProg link, only used for the progress bar

    def finish_zero(self):
        z = np.array(self.zero_samples)
        self.noise_std = np.maximum(z.std(axis=0), 1.0)
        self.ft_zero = self.predict(np.zeros(self.num_ch, dtype=np.float32))
        self.offset = z.mean(axis=0)    # set last: the reader thread starts using all three once this is set

    def _loop(self):
        while self.running:
            try:
                self._read_packets()
            except (serial.SerialException, OSError) as e:
                if not self.running:
                    break
                self.connected = False
                self.disconnect_times.append(time.time())
                print(f"\n!! USB DISCONNECTED ({e.__class__.__name__}) - the KitProg dropped off USB. "
                      f"Reconnecting...", flush=True)
                try:
                    self.ser.close()
                except Exception:
                    pass
                self._reconnect()

    def _reconnect(self):
        while self.running:
            time.sleep(0.5)
            port = find_port(self.port) if self.auto_port else self.port
            if not os.path.exists(port):
                continue
            try:
                self.ser, _ = open_coinft(port)
                self.ser.write(b's')
            except (serial.SerialException, OSError, RuntimeError):
                continue
            self.port = port
            self.connected = True
            print(f"!! Reconnected on {port}. If readings look shifted, rerun to re-zero.", flush=True)
            return

    def _track(self, delta):
        """Moves the zero a little toward the reading when nothing is pressing (small and steady)."""
        self._recent.append(delta)
        if len(self._recent) < TRACK_WINDOW:
            return
        R = np.asarray(self._recent)
        if (np.abs(R.mean(axis=0)) < TRACK_SMALL * self.noise_std).all() and \
           (R.std(axis=0) < TRACK_STEADY * self.noise_std).all():
            self.offset = self.offset + delta / (TRACK_TC_S * self.rate_estimate())

    def _read_packets(self):
        while self.running:
            if self.ser.read(1) != b'\x02':
                continue
            d = self.ser.read(self.packet_size)
            if len(d) != self.packet_size or d[-1] != 3:
                continue
            raw = np.array(struct.unpack(f'<{self.num_ch}H', d[:-1]), dtype=np.float32)
            self.count += 1
            if self.count <= SKIP_SAMPLES:
                continue
            if self.offset is None:
                self.zero_samples.append(raw)
                continue
            delta = raw - self.offset
            if self.track_zero:
                self._track(delta)
            ft = self.predict(delta) - self.ft_zero
            row = (time.time(), ft, delta)
            with self.lock:
                self.history.append(row)
                if self.record is not None:
                    self.record.append(row)


# =========================
# Guided test controller
# =========================
class Guide:
    def __init__(self, sensor, guided):
        self.sensor = sensor
        self.guided = guided
        self.status = "HANDS OFF - zeroing"
        self.color = 'red'
        self.done = False
        self.results = []

    def run(self):
        s = self.sensor
        banner("HANDS OFF - zeroing the CoinFT. Do not touch it.")
        while s.zero_progress() < 1.0:
            self.status = f"HANDS OFF - zeroing ({100 * s.zero_progress():.0f}%)"
            time.sleep(0.1)
        s.finish_zero()
        print(f"Zeroed. Raw noise floor per channel (counts): {np.round(s.noise_std, 1)}")

        if not self.guided:
            banner("APPLY LOAD - free mode. Close the plot window to quit.")
            self.status, self.color = "APPLY LOAD (free mode)", 'green'
            return

        n = len(GUIDED_STEPS)
        for i, (label, tested, action, axis) in enumerate(GUIDED_STEPS, 1):
            print(f"\n[{i}/{n}] Let go. NEXT: {label}  -  testing {tested}\n        {action}", flush=True)
            self._countdown(f"[{i}/{n}] LET GO.  Next: {label}\nTesting {tested}\n{action}\nstarts in",
                            RELAX_SECONDS, 'darkorange')
            banner(f"[{i}/{n}] GO: {label}  -  testing {tested}\n  {action}. Hold it.")
            rec = []
            t_start = time.time()
            with s.lock:
                s.record = rec
            self._countdown(f"[{i}/{n}] GO: {label}\nTesting {tested}\n{action}\nhold for",
                            STEP_SECONDS, 'green')
            with s.lock:
                s.record = None
            drops = sum(t_start <= t <= time.time() for t in s.disconnect_times)
            self.results.append((f"{label} ({AXES[axis]})", axis, rec, drops))
            print("  -> result:", flush=True)
            self._step_line(self.results[-1])

        self.status, self.color = "DONE - results in terminal. Free play until you close the window.", 'blue'
        banner("DONE - let go.")
        self._report()

    def _countdown(self, text, seconds, color):
        end = time.time() + seconds
        while (left := end - time.time()) > 0:
            self.status, self.color = f"{text}   {left:.0f}s", color
            time.sleep(0.1)

    def _report(self):
        s = self.sensor
        print("\nRESULTS")
        print(f"{'Step':<36} {'Expect':>6} {'Biggest':>8} {'Match':>6} {'Raw SNR':>8} {'Responds':>9}")
        print("-" * 78)
        all_ok = True
        for result in self.results:
            all_ok &= self._step_line(result)
        self._legend(all_ok)

    def _step_line(self, result):
        """Prints one results row; returns True if the sensor responded in that step."""
        s = self.sensor
        prompt, axis, rec, drops = result
        if True:
            drop_txt = f"   !! USB disconnected {drops}x during this step" if drops else ""
            if len(rec) < 10:
                print(f"{prompt:<36} {AXES[axis]:>6}   (no data){drop_txt}")
                return False
            ft = np.array([r[1] for r in rec])
            raw = np.array([r[2] for r in rec])
            # 95th percentile of |value| rejects single-sample spikes
            peak = np.percentile(np.abs(ft), 95, axis=0)
            group = [0, 1, 2] if axis < 3 else [3, 4, 5]
            biggest = group[int(np.argmax(peak[group]))]
            snr = float(np.max(np.percentile(np.abs(raw), 95, axis=0) / s.noise_std))
            responds = snr >= RESPONSE_SNR
            match = biggest == axis
            match_txt = ('yes' if match else 'no') if responds else '-'
            print(f"{prompt:<36} {AXES[axis]:>6} {AXES[biggest]:>8} {match_txt:>6} "
                  f"{snr:8.0f} {'YES' if responds else 'NO':>9}{drop_txt}")
            vals = "  ".join(f"{AXES[j]}={peak[j]:.3g}{UNITS[j]}" for j in range(6))
            print(f"    peaks: {vals}")
            return responds

    def _legend(self, all_ok):
        s = self.sensor
        print("-" * 78)
        print("Responds = raw channels moved well above their noise floor (the sensor itself works).")
        print("Match    = the model put the most signal on the expected axis.")
        print("           A mismatch between Fx/Fy (or Mx/My) usually just means your directions A/B")
        print("           were rotated relative to the sensor's axes. Persistent mismatches with a")
        print("           strong raw response usually mean the model isn't calibrated for this unit.")
        print("\nOVERALL:", "sensor responds on every step." if all_ok
              else "some steps showed little raw response; repeat them with a firmer load.")
        if s.disconnect_times:
            print(f"\n!! The KitProg dropped off USB {len(s.disconnect_times)} time(s). This is a hardware issue,")
            print("   usually static from a finger, a loose/strained cable, or the board flexing under load.")
            print("   Try pressing with a plastic tool (pen cap), and make sure the cable isn't pulled or bent.")


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser(description="Guided CoinFT response check over a KitProg.")
    ap.add_argument('--port', default=None, help="Serial port (default: auto-detect the KitProg)")
    ap.add_argument('--sensor', default=DEFAULT_SENSOR, help="Model name prefix in hardware_configs/")
    ap.add_argument('--free', action='store_true', help="Skip the guided steps; live view only")
    args = ap.parse_args()

    port = args.port or find_port()
    predict, model_path = load_model(args.sensor)
    print(f"Model: {os.path.relpath(model_path)}")
    print(f"Port:  {port}")

    sensor = CoinFT(port, predict, auto_port=args.port is None, track_zero=True)
    print(f"CoinFT replied: {sensor.num_ch} channels")
    sensor.start()

    guide = Guide(sensor, guided=not args.free)
    threading.Thread(target=guide.run, daemon=True).start()

    # --- Plot ---
    fig, (ax_f, ax_m, ax_r) = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    fig.subplots_adjust(top=0.80, hspace=0.3)
    title = fig.suptitle("", fontsize=13, fontweight='bold')
    colors = ['tab:red', 'tab:green', 'tab:blue']
    lines_f = [ax_f.plot([], [], color=c, label=AXES[i])[0] for i, c in enumerate(colors)]
    lines_m = [ax_m.plot([], [], color=c, label=AXES[i + 3])[0] for i, c in enumerate(colors)]
    lines_r = [ax_r.plot([], [], lw=1, label=f'Ch{i + 1}')[0] for i in range(sensor.num_ch)]
    for ax, ylabel in ((ax_f, 'Force (N)'), (ax_m, 'Moment (Nm)'), (ax_r, 'Raw change (counts)')):
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    ax_f.legend(loc='upper left'); ax_m.legend(loc='upper left')
    ax_r.legend(loc='upper left', ncol=6, fontsize='x-small')
    ax_r.set_xlabel('Time (s)')

    def smooth(a):
        if len(a) < SMOOTH_WINDOW:
            return a
        k = np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW
        return np.column_stack([np.convolve(a[:, j], k, mode='same') for j in range(a.shape[1])])

    def update(_):
        if not sensor.connected:
            title.set_text("USB DISCONNECTED - reconnecting... (let go of the sensor)")
            title.set_color('purple')
        else:
            title.set_text(guide.status)
            title.set_color(guide.color)
        with sensor.lock:
            rows = list(sensor.history)
        if len(rows) < 2:
            return
        t = np.array([r[0] for r in rows]); t -= t[-1]
        ft = smooth(np.array([r[1] for r in rows]))
        raw = np.array([r[2] for r in rows])
        for i, l in enumerate(lines_f): l.set_data(t, ft[:, i])
        for i, l in enumerate(lines_m): l.set_data(t, ft[:, i + 3])
        for i, l in enumerate(lines_r): l.set_data(t, raw[:, i])
        for ax in (ax_f, ax_m, ax_r):
            ax.set_xlim(-PLOT_SECONDS, 0)
            ax.relim(); ax.autoscale_view(scalex=False)

    _ani = FuncAnimation(fig, update, interval=50, cache_frame_data=False)
    try:
        plt.show()
    finally:
        sensor.stop()
        print("Closed.")


if __name__ == '__main__':
    main()
