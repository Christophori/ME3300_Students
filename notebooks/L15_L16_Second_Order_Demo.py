# /// script
# requires-python = ">=3.10"
# dependencies = ["marimo", "numpy", "scipy", "matplotlib"]
# ///
"""
L15 + L16 second-order demo — ME 3300, Fall 2026 (marimo notebook).

Interactive companion to the L15 Second-Order Step Response and L16 Second-Order
Frequency Response decks. Notation follows the decks (ME 3130 canonical form):

    (1/wn^2) y'' + (2 zeta / wn) y' + y = K u(t)

    marimo edit L15_L16_Second_Order_Demo.py   # edit / rehearse
    marimo run  L15_L16_Second_Order_Demo.py   # present (code hidden, slides layout from
                                               # layouts/L15_L16_Second_Order_Demo.slides.json)

Sections (one slide each in the slides layout):
  1  Build the sensor: m, k, c  ->  wn, zeta, K
  2  Anatomy of a step response (overshoot, Td, settling) and the zeta family
  3  Mystery sensor: log decrement from a trace (with a reveal)
  4  Sine in, sine out: M and phi at one drive frequency
  5  How far up can I trust it? (usable band)
  6  Does it change the shape? (two-tone input)
  7  Inside a seismic accelerometer: stiff for bandwidth, soft for sensitivity
  8  Tap test: find f_n from the ringing (hand-off to the FFT lecture)
  9  Summary
"""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", layout_file="layouts/L15_L16_Second_Order_Demo.slides.json")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy import signal as sps

    GOLD, GOLD_DEEP, INK, SILVER = "#F1B300", "#8a6400", "#191919", "#808080"
    BLUE, RED, GREEN, LIGHT = "#1f4e9c", "#c0392b", "#2e7d32", "#d9d9d9"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 13,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "figure.dpi": 100, "savefig.dpi": 100,
    })
    BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9)
    ZETA_STEPS = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
                  0.45, 0.5, 0.55, 0.6, 0.65, 0.707, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0]

    def logsteps(lo, hi, per_decade=20):
        """Slider stops evenly spaced on a log axis, rounded to 3 significant figures."""
        n = int(round(np.log10(hi / lo) * per_decade))
        return [float(f"{lo * 10 ** (i / per_decade):.3g}") for i in range(n + 1)]

    def nearest(steps, v):
        return min(steps, key=lambda s: abs(s - v))

    def step_resp(t, zeta, wn):
        """Normalised step response y/(KU) of the canonical 2nd-order system, from rest."""
        t = np.asarray(t, float)
        if abs(zeta - 1) < 1e-3:
            return 1 - (1 + wn * t) * np.exp(-wn * t)
        if zeta < 1:
            wd = wn * np.sqrt(1 - zeta ** 2)
            return 1 - np.exp(-zeta * wn * t) * (zeta / np.sqrt(1 - zeta ** 2) * np.sin(wd * t)
                                                 + np.cos(wd * t))
        r = np.sqrt(zeta ** 2 - 1)
        s1, s2 = -wn * (zeta - r), -wn * (zeta + r)
        return 1 - (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s2 - s1)

    def freq_resp(W, zeta):
        """Magnitude ratio M and phase phi (deg) at frequency ratio W = w/wn."""
        W = np.asarray(W, float)
        M = 1 / np.sqrt((1 - W ** 2) ** 2 + (2 * zeta * W) ** 2)
        phi = -np.degrees(np.arctan2(2 * zeta * W, 1 - W ** 2))
        return M, phi

    def overshoot(zeta):
        zeta = np.asarray(zeta, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            os_ = np.exp(-np.pi * zeta / np.sqrt(1 - zeta ** 2))
        return np.where(zeta < 1, os_, 0.0)

    def slowest_rate(zeta, wn):
        """Decay rate of the slowest part of the response (1/s)."""
        return zeta * wn if zeta <= 1 else wn * (zeta - np.sqrt(zeta ** 2 - 1))

    def settle_time(t, y, band=0.02):
        out = np.nonzero(np.abs(y - 1) > band)[0]
        if out.size == 0:
            return t[0]
        return t[min(out[-1] + 1, t.size - 1)]

    def amp_spectrum(x, fs, hann=True):
        """Single-sided amplitude spectrum, coherent-gain corrected. Use hann=False for a
        tap (free decay): the ringing sits at the start, where a Hann window is ~0."""
        x = np.asarray(x, float) - np.mean(x)
        w = np.hanning(x.size) if hann else np.ones(x.size)
        A = 2 * np.abs(np.fft.rfft(x * w)) / w.sum()
        return np.fft.rfftfreq(x.size, 1 / fs), A

    def eng(v, unit):
        """Format a length in m as mm / um / nm."""
        for s, u in ((1e-3, "mm"), (1e-6, "µm"), (1e-9, "nm"), (1e-12, "pm")):
            if abs(v) >= s:
                return f"{v / s:.3g} {u}"
        return f"{v:.2g} {unit}"

    def show(fig):
        out = mo.as_html(fig)
        plt.close(fig)
        return out

    return (BLUE, BOX, GOLD, GOLD_DEEP, GREEN, INK, LIGHT, RED, SILVER, ZETA_STEPS,
            amp_spectrum, eng, freq_resp, logsteps, mo, nearest, np, overshoot, plt,
            settle_time, show, slowest_rate, sps, step_resp)


# ================================================================ 0. title
@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Second-order sensors, live

    **ME 3300 · L15 + L16 demo** · step response, ringing, and what a second-order sensor does to the signal you're measuring.

    $$\frac{1}{\omega_n^2}\,\ddot y + \frac{2\zeta}{\omega_n}\,\dot y + y = K\,u(t)$$

    Two numbers run the whole show: **$\omega_n$** (how fast it wants to swing) and **$\zeta$** (how fast the swinging dies).
    """)
    return


# ================================================================ 1. build the sensor
@app.cell(hide_code=True)
def _(logsteps, mo):
    s1_m = mo.ui.slider(steps=logsteps(1, 1000), value=100.0, label="mass m (g)",
                        show_value=True, full_width=True)
    s1_k = mo.ui.slider(steps=logsteps(10, 1e5), value=1000.0, label="spring k (N/m)",
                        show_value=True, full_width=True)
    s1_c = mo.ui.slider(steps=logsteps(0.01, 100), value=3.98, label="damper c (N·s/m)",
                        show_value=True, full_width=True)
    s1_norm = mo.ui.switch(label="normalise: plot y / KU", value=False)
    s1_auto = mo.ui.switch(label="auto-fit time axis", value=False)
    return s1_auto, s1_c, s1_k, s1_m, s1_norm


@app.cell(hide_code=True)
def _(BLUE, BOX, INK, SILVER, mo, np, plt, s1_auto, s1_c, s1_k, s1_m, s1_norm, show,
      slowest_rate, step_resp):
    _m, _k, _c = s1_m.value / 1000, s1_k.value, s1_c.value
    _wn = np.sqrt(_k / _m)
    _z = _c / (2 * np.sqrt(_k * _m))
    _fn = _wn / (2 * np.pi)
    _K = 1 / _k                                     # m per N
    if _z < 0.999:
        _reg = "underdamped: it rings"
    elif _z <= 1.001:
        _reg = "critically damped"
    else:
        _reg = "overdamped: sluggish, no overshoot"
    _tend = 0.4
    if s1_auto.value:
        _tend = min(max(6 / slowest_rate(_z, _wn), 4 * 2 * np.pi / _wn), 60 * 2 * np.pi / _wn)
    _t = np.linspace(0, _tend, 3000)
    _y = step_resp(_t, _z, _wn)
    _fig, _a = plt.subplots(figsize=(12, 4.0))
    if s1_norm.value:
        _a.plot(_t * 1e3, _y, color=BLUE, lw=2.2)
        _a.axhline(1, color=SILVER, ls="--", lw=1)
        _a.set_ylabel("y / KU")
    else:
        _a.plot(_t * 1e3, _y * _K * 1e3, color=BLUE, lw=2.2)
        _a.axhline(_K * 1e3, color=SILVER, ls="--", lw=1)
        _a.set_ylabel("deflection for a 1 N step (mm)")
    _a.set_xlim(0, _tend * 1e3)
    _a.set_ylim(bottom=0)
    _a.set_xlabel("time (ms)")
    _a.text(0.99, 0.06, f"f_n = {_fn:.3g} Hz    ζ = {_z:.3g}", transform=_a.transAxes,
            ha="right", va="bottom", fontsize=14, color=INK, bbox=BOX)
    _fig.tight_layout()
    mo.vstack([
        mo.md(r"## 1 · Build the sensor from $m$, $k$, $c$"
              "\n$m\\ddot y + c\\dot y + ky = F$  →  "
              r"$\omega_n = \sqrt{k/m}$,  $\zeta = \dfrac{c}{2\sqrt{km}}$,  $K = 1/k$"),
        mo.hstack([mo.vstack([s1_m, s1_k, s1_c]),
                   mo.vstack([s1_norm, s1_auto])], widths=[3, 1], align="center"),
        mo.md(f"**ω_n = {_wn:.4g} rad/s  (f_n = {_fn:.4g} Hz)  ·  ζ = {_z:.3g}  ·  "
              f"K = {_K * 1e3:.3g} mm/N  ·  {_reg}**"),
        show(_fig),
    ])
    return


# ================================================================ 2. anatomy
@app.cell(hide_code=True)
def _(ZETA_STEPS, mo):
    s2_z = mo.ui.slider(steps=ZETA_STEPS, value=0.3, label="ζ", show_value=True,
                        full_width=True)
    s2_fn = mo.ui.slider(2, 50, value=10, step=1, label="f_n (Hz)", show_value=True,
                         full_width=True)
    s2_axis = mo.ui.dropdown(["time (ms)", "ωn·t"], value="time (ms)", label="x axis")
    s2_anat = mo.ui.switch(label="label the anatomy", value=True)
    s2_env = mo.ui.switch(label="envelope + ±2 % band", value=False)
    s2_fam = mo.ui.switch(label="show the ζ family", value=False)
    return s2_anat, s2_axis, s2_env, s2_fam, s2_fn, s2_z


@app.cell(hide_code=True)
def _(BLUE, BOX, GOLD, GOLD_DEEP, INK, LIGHT, RED, SILVER, mo, np, overshoot, plt,
      s2_anat, s2_axis, s2_env, s2_fam, s2_fn, s2_z, settle_time, show, step_resp):
    _z, _fn = s2_z.value, s2_fn.value
    _wn = 2 * np.pi * _fn
    _norm = s2_axis.value == "ωn·t"
    _xmax = 30.0 if _norm else 500.0                  # ωn·t units or ms
    _tmax = _xmax / _wn if _norm else _xmax / 1e3
    _t = np.linspace(0, max(_tmax, 12 / _wn) * 1.0, 6000)
    _sx = (_wn * _t) if _norm else (_t * 1e3)          # x-axis values
    _xs = 1.0 if _norm else 1e3 / _wn                  # x units per (1/wn) second
    _y = step_resp(_t, _z, _wn)

    _fig = plt.figure(figsize=(12.5, 4.4))
    _gs = _fig.add_gridspec(1, 2, width_ratios=[2.3, 1], wspace=0.22)
    _a = _fig.add_subplot(_gs[0])
    _b = _fig.add_subplot(_gs[1])

    if s2_fam.value:
        for _zz, _ls in ((0.1, "-"), (0.3, "-"), (0.707, "-"), (1.0, "--"), (2.0, ":")):
            _a.plot(_sx, step_resp(_t, _zz, _wn), color=SILVER, lw=1.1, ls=_ls,
                    label=f"ζ = {_zz}")
        _a.legend(loc="upper right", fontsize=10, ncol=3, frameon=True, framealpha=0.9)
    _a.axhline(1, color=SILVER, ls="--", lw=1)
    if s2_env.value:
        _a.axhspan(0.98, 1.02, color=GOLD, alpha=0.25, lw=0)
        if _z < 1:
            _env = np.exp(-_z * _wn * _t)
            _a.plot(_sx, 1 + _env, color=GOLD_DEEP, ls=":", lw=1.4)
            _a.plot(_sx, 1 - _env, color=GOLD_DEEP, ls=":", lw=1.4)
    _a.plot(_sx, _y, color=BLUE, lw=2.4)
    _a.set_xlim(0, _xmax)
    _a.set_ylim(0, 2.0)
    _a.set_xlabel("ωn·t" if _norm else "time (ms)")
    _a.set_ylabel("y / KU")

    _OS = float(overshoot(_z))
    _ts = settle_time(_t, _y)
    _rows = [f"ζ = {_z}", f"f_n = {_fn} Hz"]
    if _z < 1:
        _wd = _wn * np.sqrt(1 - _z ** 2)
        _Td, _tp = 2 * np.pi / _wd, np.pi / _wd
        _rows += [f"ω_d = {_wd:.1f} rad/s", f"T_d = {_Td * 1e3:.1f} ms",
                  f"t_p = {_tp * 1e3:.1f} ms", f"overshoot = {100 * _OS:.1f} %",
                  f"t_s ≈ 4/ζω_n = {4 / (_z * _wn) * 1e3:.0f} ms",
                  f"t_s (actual, ±2 %) = {_ts * 1e3:.0f} ms"]
        if s2_anat.value and _tp * _wn * _xs < _xmax:
            _px = _tp * _wn * _xs
            _a.plot([_px], [1 + _OS], "o", color=RED, ms=8, zorder=5)
            _p2 = (_tp + _Td) * _wn * _xs
            _a.annotate(f"overshoot {100 * _OS:.0f} %", xy=(_px, 1 + _OS),
                        xytext=(max(_p2, _px) + 0.04 * _xmax, min(1 + _OS + 0.05, 1.9)),
                        color=RED, fontsize=12, bbox=BOX, va="center",
                        arrowprops=dict(arrowstyle="-", color=RED, lw=1))
            if _p2 < _xmax and _OS > 0.03:
                _yh = min(1 + _OS + 0.14, 1.8)
                _a.annotate("", xy=(_px, _yh), xytext=(_p2, _yh),
                            arrowprops=dict(arrowstyle="<->", color=INK, lw=1.2))
                _a.text((_px + _p2) / 2, _yh + 0.03, f"T_d = {_Td * 1e3:.0f} ms",
                        ha="center", va="bottom", fontsize=12, color=INK, bbox=BOX)
    else:
        _rows += ["no ringing, no overshoot", f"t_s (actual, ±2 %) = {_ts * 1e3:.0f} ms"]
    if s2_anat.value and _ts * _wn * _xs < _xmax:
        _sxv = _ts * _wn * _xs
        _a.axvline(_sxv, color=GREEN, lw=1.3, ls="--")
        _a.text(_sxv + 0.01 * _xmax, 0.12, f"settled (±2 %)\n{_ts * 1e3:.0f} ms",
                color=GREEN, fontsize=11, va="bottom", bbox=BOX)

    _zz = np.linspace(0.005, 1, 400)
    _b.plot(_zz, 100 * overshoot(_zz), color=INK, lw=2)
    if _z < 1:
        _b.plot([_z], [100 * _OS], "o", color=RED, ms=10, zorder=5)
        _b.plot([0, _z], [100 * _OS] * 2, color=RED, lw=1, ls=":")
    _b.axvline(0.707, color=LIGHT, lw=1.2)
    _b.text(0.72, 85, "0.707", color=SILVER, fontsize=11)
    _b.set_xlim(0, 1.05)
    _b.set_ylim(0, 100)
    _b.set_xlabel("ζ")
    _b.set_ylabel("overshoot (%)")
    _b.set_title("overshoot depends only on ζ", fontsize=12)
    _fig.subplots_adjust(left=0.06, right=0.98, bottom=0.14, top=0.92)
    mo.vstack([
        mo.md(r"## 2 · Anatomy of a step response"
              "\nA sine at $\\omega_d = \\omega_n\\sqrt{1-\\zeta^2}$ inside a shrinking envelope "
              "$e^{-\\zeta\\omega_n t}$. Switch the x axis to $\\omega_n t$ and $f_n$ stops mattering."),
        mo.hstack([mo.vstack([s2_z, s2_fn]),
                   mo.vstack([s2_axis, s2_anat, s2_env, s2_fam])], widths=[3, 1.4],
                  align="center"),
        mo.md("  ·  ".join(_rows)),
        show(_fig),
    ])
    return


# ================================================================ 3. mystery sensor
@app.cell(hide_code=True)
def _(mo):
    MYSTERY = {
        "Sensor A (pressure transducer)": dict(fn=79.0, z=0.22, U=1.0, seed=11),
        "Sensor B (load cell in a fixture)": dict(fn=42.0, z=0.06, U=2.5, seed=12),
        "Sensor C (small accelerometer)": dict(fn=350.0, z=0.12, U=0.8, seed=13),
        "Sensor D (well damped)": dict(fn=25.0, z=0.45, U=1.2, seed=14),
    }
    s3_pick = mo.ui.dropdown(list(MYSTERY), value="Sensor A (pressure transducer)",
                             label="trace")
    s3_noise = mo.ui.slider(0, 0.06, value=0.0, step=0.005, label="noise (fraction of step)",
                            show_value=True)
    s3_fit = mo.ui.switch(label="find the peaks + fit", value=False)
    s3_reveal = mo.ui.switch(label="reveal the truth", value=False)
    return MYSTERY, s3_fit, s3_noise, s3_pick, s3_reveal


@app.cell(hide_code=True)
def _(BLUE, BOX, GOLD_DEEP, INK, MYSTERY, RED, SILVER, mo, np, plt, s3_fit, s3_noise,
      s3_pick, s3_reveal, show, sps, step_resp):
    _p = MYSTERY[s3_pick.value]
    _wn = 2 * np.pi * _p["fn"]
    _Td_true = 2 * np.pi / (_wn * np.sqrt(1 - _p["z"] ** 2))
    _fs = 60 * _p["fn"]
    _dur = max(5.5 / (_p["z"] * _wn), 4 * _Td_true)
    _t0 = 0.08 * _dur
    _t = np.arange(0, _dur * 1.08, 1 / _fs)
    _rng = np.random.default_rng(_p["seed"])
    _y = _p["U"] * np.where(_t >= _t0, step_resp(np.clip(_t - _t0, 0, None), _p["z"], _wn), 0)
    _y = _y + s3_noise.value * _p["U"] * _rng.standard_normal(_t.size)
    _tms = _t * 1e3

    _final = np.mean(_y[_t > 0.85 * _t[-1]])
    _show_fit = s3_fit.value
    _fig = plt.figure(figsize=(12.5, 4.4))
    if _show_fit:
        _gs = _fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.25)
        _a = _fig.add_subplot(_gs[0])
        _b = _fig.add_subplot(_gs[1])
    else:
        _a = _fig.add_subplot(111)
    _a.plot(_tms, _y, color=BLUE, lw=1.4)
    _a.minorticks_on()
    _a.grid(which="minor", color="#f2f2f2", lw=0.5)
    _a.set_xlim(0, _tms[-1])
    _a.set_xlabel("time (ms)")
    _a.set_ylabel("output (V)")

    _txt = ""
    if _show_fit:
        _h = _y - _final
        _thr = max(4 * s3_noise.value * _p["U"], 0.01 * _p["U"])
        _pk, _ = sps.find_peaks(np.where(_t >= _t0, _h, 0), height=_thr,
                                distance=max(int(0.7 * _Td_true * _fs), 1))
        _a.axhline(_final, color=SILVER, ls="--", lw=1)
        _a.plot(_tms[_pk], _y[_pk], "o", color=RED, ms=7, zorder=5)
        for _i, _k in enumerate(_pk[:3]):
            _a.annotate("", xy=(_tms[_k], _y[_k]), xytext=(_tms[_k], _final),
                        arrowprops=dict(arrowstyle="->", color=GOLD_DEEP, lw=1.3))
            _a.text(_tms[_k] + 0.006 * _tms[-1], (_y[_k] + _final) / 2, f"y{_i + 1}",
                    color=GOLD_DEEP, fontsize=12, va="center", bbox=BOX)
        if _pk.size >= 2:
            _n = np.arange(_pk.size)
            _ln = np.log(_h[_pk])
            _slope, _icpt = np.polyfit(_n, _ln, 1)
            _d_fit = -_slope
            _d_two = np.log(_h[_pk[0]] / _h[_pk[1]])
            _Td = np.mean(np.diff(_t[_pk]))
            _zf = _d_fit / np.sqrt(4 * np.pi ** 2 + _d_fit ** 2)
            _z2 = _d_two / np.sqrt(4 * np.pi ** 2 + _d_two ** 2)
            _fnf = 1 / _Td / np.sqrt(1 - _zf ** 2)
            _b.plot(_n + 1, _ln, "o", color=RED, ms=7)
            _b.plot(_n + 1, _icpt + _slope * _n, color=INK, lw=1.5)
            _b.set_xlabel("peak number")
            _b.set_ylabel("ln(height above final)")
            _b.set_title(f"slope = −δ = {_slope:.3f}", fontsize=12)
            _txt = (f"**{_pk.size} peaks found.** Two peaks: δ = ln(y1/y2) = {_d_two:.3f} → ζ = {_z2:.3f}  ·  "
                    f"all peaks (fit): δ = {_d_fit:.3f} → **ζ = {_zf:.3f}**  ·  "
                    f"T_d = {_Td * 1e3:.2f} ms → **f_n = {_fnf:.1f} Hz**")
        else:
            _b.text(0.5, 0.5, "fewer than 2 peaks\nabove the noise", ha="center",
                    va="center", transform=_b.transAxes, fontsize=13)
            _b.set_axis_off()
            _txt = "**Only one peak.** Use the overshoot instead."
        _OS = (_y[_pk[0]] - _final) / _final if _pk.size else np.nan
        if _pk.size:
            _lnos = np.log(_OS)
            _zos = -_lnos / np.sqrt(np.pi ** 2 + _lnos ** 2)
            _txt += f"  ·  from overshoot ({100 * _OS:.1f} %): ζ = {_zos:.3f}"
    if s3_reveal.value:
        _a.text(0.99, 0.95, f"truth: f_n = {_p['fn']:g} Hz, ζ = {_p['z']:g}",
                transform=_a.transAxes, ha="right", va="top", fontsize=13, color=RED,
                bbox=BOX)
    _fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.9)
    mo.vstack([
        mo.md(r"## 3 · Mystery sensor: read $\zeta$ and $f_n$ off the trace"
              "\nHeights are measured **above the final value**. "
              r"$\delta = \ln(y_1/y_2)$,  $\zeta = \delta/\sqrt{4\pi^2+\delta^2}$,  "
              r"$\omega_n = \omega_d/\sqrt{1-\zeta^2}$"),
        mo.hstack([s3_pick, s3_noise, s3_fit, s3_reveal], justify="space-between",
                  align="center"),
        mo.md(_txt) if _txt else mo.md("&nbsp;"),
        show(_fig),
    ])
    return


# ================================================================ 4. sine in, sine out
@app.cell(hide_code=True)
def _(ZETA_STEPS, logsteps, mo):
    s4_W = mo.ui.slider(steps=logsteps(0.1, 10), value=0.316, label="drive ratio Ω = ω/ωn",
                        show_value=True, full_width=True)
    s4_z = mo.ui.slider(steps=ZETA_STEPS, value=0.1, label="ζ", show_value=True,
                        full_width=True)
    s4_trans = mo.ui.switch(label="show the start-up transient", value=False)
    return s4_W, s4_trans, s4_z


@app.cell(hide_code=True)
def _(BLUE, BOX, INK, LIGHT, RED, SILVER, freq_resp, mo, np, plt, s4_W, s4_trans, s4_z,
      show, sps):
    _W, _z = s4_W.value, s4_z.value
    _fn = 10.0
    _wn = 2 * np.pi * _fn
    _w = _W * _wn
    _Tin = 2 * np.pi / _w
    _tdecay = 5 / (_z * _wn) if _z < 1 else 8 / (_wn * (_z - np.sqrt(_z ** 2 - 1)))
    _ttot = _tdecay + 5 * _Tin
    _dt = min(_Tin, 2 * np.pi / _wn) / 60
    _t = np.arange(0, _ttot, _dt)
    _u = np.sin(_w * _t)
    _sys = sps.lti([_wn ** 2], [1, 2 * _z * _wn, _wn ** 2])
    _, _y, _ = sps.lsim(_sys, _u, _t)
    _M, _phi = freq_resp(_W, _z)

    _fig = plt.figure(figsize=(12.5, 4.6))
    _gs = _fig.add_gridspec(2, 2, width_ratios=[1.7, 1], hspace=0.12, wspace=0.25)
    _a = _fig.add_subplot(_gs[:, 0])
    _bm = _fig.add_subplot(_gs[0, 1])
    _bp = _fig.add_subplot(_gs[1, 1], sharex=_bm)
    if s4_trans.value:
        _sel = slice(None)
        _xx = _t / _Tin
        _a.set_xlabel("time (input cycles from switch-on)")
    else:
        _sel = _t >= _ttot - 4 * _Tin
        _xx = (_t - (_ttot - 4 * _Tin)) / _Tin
        _a.set_xlabel("time (input cycles, steady state)")
    _a.plot(_xx[_sel], _u[_sel], color=SILVER, lw=2.2, label="input  KA sin ωt")
    _a.plot(_xx[_sel], _y[_sel], color=BLUE, lw=2, label="sensor output")
    _a.set_ylabel("÷ KA")
    _a.set_xlim(_xx[_sel][0], _xx[_sel][-1])
    _ylim = max(1.15, 1.15 * np.max(np.abs(_y[_sel])))
    _a.set_ylim(-_ylim, _ylim * 1.25)
    _a.legend(loc="upper left", ncol=2, fontsize=11, frameon=False)

    _WW = np.logspace(-1.3, 1.3, 600)
    _MM, _PP = freq_resp(_WW, _z)
    _bm.loglog(_WW, _MM, color=INK, lw=1.8)
    _bm.loglog([_W], [_M], "o", color=RED, ms=10, zorder=5)
    _bm.axhline(1, color=LIGHT, lw=1)
    _bm.set_ylabel("M")
    _bm.set_ylim(min(0.004, _MM.min()), max(30, _MM.max() * 1.3))
    plt.setp(_bm.get_xticklabels(), visible=False)
    _bp.semilogx(_WW, _PP, color=INK, lw=1.8)
    _bp.semilogx([_W], [_phi], "o", color=RED, ms=10, zorder=5)
    _bp.axhline(-90, color=LIGHT, lw=1)
    _bp.set_ylim(-190, 10)
    _bp.set_yticks([0, -90, -180])
    _bp.set_ylabel("φ (deg)")
    _bp.set_xlabel("Ω = ω/ωn")
    _fig.subplots_adjust(left=0.06, right=0.98, bottom=0.13, top=0.95)

    _lag = -_phi / 360 * _Tin
    if _W < 0.3:
        _where = "well below resonance: the sensor tells the truth"
    elif _W < 3:
        _where = "near resonance: watch M and the −90° crossing"
    else:
        _where = "well above resonance: M ≈ 1/Ω², output nearly gone, ≈180° out of phase"
    mo.vstack([
        mo.md(r"## 4 · Sine in, sine out"
              "\nSensor with $f_n$ = 10 Hz. Drive it, wait for the transient to die, compare. "
              r"$M = \dfrac{1}{\sqrt{(1-\Omega^2)^2+(2\zeta\Omega)^2}}$"),
        mo.hstack([mo.vstack([s4_W, s4_z]), s4_trans], widths=[3, 1], align="center"),
        mo.md(f"**Ω = {_W:g}  (drive {_W * _fn:.3g} Hz)  ·  M = {_M:.3g}  ·  "
              f"φ = {_phi:.1f}°  ·  lag = {_lag * 1e3:.1f} ms**  ·  {_where}"),
        show(_fig),
    ])
    return


# ================================================================ 5. usable band
@app.cell(hide_code=True)
def _(mo):
    s5_z = mo.ui.slider(0.01, 1.2, value=0.05, step=0.01, label="ζ", show_value=True,
                        full_width=True)
    s5_tol = mo.ui.dropdown(["±1 %", "±2 %", "±5 %", "±10 %"], value="±5 %",
                            label="tolerance")
    s5_fn = mo.ui.number(start=1, stop=1e6, value=30000, step=1, label="sensor f_n (Hz)")
    return s5_fn, s5_tol, s5_z


@app.cell(hide_code=True)
def _(BLUE, BOX, GOLD, INK, LIGHT, RED, SILVER, freq_resp, mo, np, plt, s5_fn, s5_tol,
      s5_z, show):
    _z = s5_z.value
    _tol = float(s5_tol.value.strip("±% ")) / 100
    _W = np.linspace(0, 1.5, 15001)

    def _exit(z):
        _M, _ = freq_resp(_W, z)
        _out = np.nonzero(np.abs(_M - 1) > _tol)[0]
        return _W[_out[0]] if _out.size else _W[-1]

    _fig, _a = plt.subplots(figsize=(12, 4.3))
    _a.axhspan(1 - _tol, 1 + _tol, color=GOLD, alpha=0.3, lw=0)
    for _zz in (0.02, 0.2, 0.6, 0.707, 1.0):
        if abs(_zz - _z) < 1e-9:
            continue
        _M, _ = freq_resp(_W, _zz)
        _a.plot(_W, _M, color=LIGHT, lw=1.3)
    _M, _ = freq_resp(_W, _z)
    _a.plot(_W, _M, color=BLUE, lw=2.6, label=f"ζ = {_z:.2f}")
    _a.plot([], [], color=LIGHT, lw=1.3, label="ζ = 0.02, 0.2, 0.6, 0.707, 1")
    _a.legend(loc="upper right", fontsize=11, framealpha=0.95)
    _Wx = _exit(_z)
    _Mx = freq_resp(_Wx, _z)[0]
    _a.plot([_Wx], [_Mx], "o", color=RED, ms=11, zorder=5)
    _a.axvline(_Wx, color=RED, lw=1, ls=":")
    _a.annotate(f"leaves the {s5_tol.value} band at Ω = {_Wx:.2f}", xy=(_Wx, _Mx),
                xytext=(0.05, 2.15), color=RED, fontsize=13, bbox=BOX,
                arrowprops=dict(arrowstyle="-", color=RED, lw=1))
    _a.set_xlim(0, 1.55)
    _a.set_ylim(0, 2.5)
    _a.set_xlabel("Ω = ω/ωn")
    _a.set_ylabel("M")
    _fig.tight_layout()
    _best = max(np.arange(0.3, 1.0, 0.01), key=_exit)
    mo.vstack([
        mo.md(r"## 5 · How far up can I trust it?"
              "\nThe usable range is where $|M-1|$ stays inside your tolerance. "
              "Lightly damped: about $f_n/5$. Damped near 0.6–0.7: most of the way to $f_n$."),
        mo.hstack([s5_z, s5_tol, s5_fn], widths=[3, 1, 1.4], align="center"),
        mo.md(f"**ζ = {_z:.2f}: usable to Ω = {_Wx:.3f} → f_max = {_Wx * s5_fn.value:,.0f} Hz** "
              f"for f_n = {s5_fn.value:,.0f} Hz  ·  widest {s5_tol.value} band is at "
              f"ζ ≈ {_best:.2f} (Ω = {_exit(_best):.2f})"),
        show(_fig),
    ])
    return


# ================================================================ 6. shape distortion
@app.cell(hide_code=True)
def _(ZETA_STEPS, mo):
    s6_z = mo.ui.slider(steps=ZETA_STEPS, value=0.05, label="ζ", show_value=True,
                        full_width=True)
    s6_f2 = mo.ui.slider(40, 300, value=90, step=5, label="second tone (Hz)",
                         show_value=True, full_width=True)
    s6_a2 = mo.ui.slider(0, 1, value=0.45, step=0.05, label="second tone amplitude",
                         show_value=True, full_width=True)
    return s6_a2, s6_f2, s6_z


@app.cell(hide_code=True)
def _(BLUE, BOX, INK, LIGHT, RED, SILVER, freq_resp, mo, np, plt, s6_a2, s6_f2, s6_z,
      show):
    _z, _fn = s6_z.value, 100.0
    _tones = [(30.0, 1.0), (float(s6_f2.value), s6_a2.value)]
    _t = np.linspace(0, 0.1, 4000)
    _x = sum(a * np.sin(2 * np.pi * f * _t) for f, a in _tones)
    _y = np.zeros_like(_t)
    _info = []
    for _f, _amp in _tones:
        _M, _phi = freq_resp(_f / _fn, _z)
        _y += _amp * _M * np.sin(2 * np.pi * _f * _t + np.radians(_phi))
        _info.append((_f, _M, _phi, -_phi / 360 / _f))

    _fig = plt.figure(figsize=(12.5, 4.3))
    _gs = _fig.add_gridspec(1, 2, width_ratios=[1.8, 1], wspace=0.22)
    _a = _fig.add_subplot(_gs[0])
    _b = _fig.add_subplot(_gs[1])
    _a.plot(_t * 1e3, _x, color=SILVER, lw=3, label="true input")
    _a.plot(_t * 1e3, _y, color=BLUE, lw=1.8, label="what the sensor reports")
    _a.set_xlim(0, 100)
    _lim = 1.15 * max(np.abs(_x).max(), np.abs(_y).max())
    _a.set_ylim(-_lim, 1.3 * _lim)
    _a.set_xlabel("time (ms)")
    _a.set_ylabel("signal (÷ K)")
    _a.legend(loc="upper left", ncol=2, fontsize=11, frameon=False)
    _ff = np.linspace(1, 400, 1500)
    _MM, _ = freq_resp(_ff / _fn, _z)
    _b.plot(_ff, _MM, color=INK, lw=1.8)
    _b.axhline(1, color=LIGHT, lw=1)
    for (_f, _M, _phi, _d), _c in zip(_info, (RED, "#7b3fa0")):
        _b.plot([_f], [_M], "o", color=_c, ms=10, zorder=5)
        _b.annotate(f"{_f:g} Hz: ×{_M:.2f}", xy=(_f, _M), xytext=(_f + 25, _M * 1.25 + 0.15),
                    color=_c, fontsize=11, bbox=BOX,
                    arrowprops=dict(arrowstyle="-", color=_c, lw=1))
    _b.set_yscale("log")
    _b.set_ylim(0.02, max(30, _MM.max() * 2))
    _b.set_xlim(0, 400)
    _b.set_xlabel("frequency (Hz)")
    _b.set_ylabel("M  (f_n = 100 Hz)")
    _fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.95)
    _dd = abs(_info[0][3] - _info[1][3]) * 1e3
    _verdict = ("same delay for both tones → **shape kept, just shifted**" if _dd < 0.3
                and abs(_info[0][1] - _info[1][1]) < 0.1 else
                "different gains and/or delays → **the shape changes**")
    mo.vstack([
        mo.md(r"## 6 · Does it change the shape?"
              "\nInput = 30 Hz sine + a second tone. Sensor $f_n$ = 100 Hz. Each piece gets its own $M$ and its own delay."),
        mo.hstack([s6_z, s6_f2, s6_a2], align="center"),
        mo.md("  ·  ".join(f"{f:g} Hz: M = {M:.2f}, delay = {d * 1e3:.2f} ms"
                           for f, M, _p, d in _info) + f"  ·  {_verdict}"),
        show(_fig),
    ])
    return


# ================================================================ 7. seismic accelerometer
@app.cell(hide_code=True)
def _(ZETA_STEPS, logsteps, mo, nearest):
    _st = logsteps(10, 50000, 15)
    s7_fn = mo.ui.slider(steps=_st, value=nearest(_st, 1000), label="sensor f_n (Hz)",
                         show_value=True, full_width=True)
    s7_z = mo.ui.slider(steps=ZETA_STEPS, value=0.05, label="ζ", show_value=True,
                        full_width=True)
    return s7_fn, s7_z


@app.cell(hide_code=True)
def _(BLUE, BOX, LIGHT, RED, SILVER, eng, freq_resp, mo, np, plt, s7_fn, s7_z, show):
    _fn, _z = s7_fn.value, s7_z.value
    _f = np.logspace(0, 5.3, 1500)

    def _z_per_g(fn, z):
        _wn = 2 * np.pi * fn
        return 9.81 / _wn ** 2 * freq_resp(_f / fn, z)[0]

    def _band(fn, z, tol=0.05):
        _W = np.linspace(0, 1.5, 6001)
        _M = freq_resp(_W, z)[0]
        _out = np.nonzero(np.abs(_M - 1) > tol)[0]
        return _W[_out[0]] * fn

    _fig, _a = plt.subplots(figsize=(12, 4.4))
    for _ref in (100, 1000, 30000):
        if abs(_ref - _fn) / _ref < 0.05:
            continue
        _a.loglog(_f, _z_per_g(_ref, 0.05), color=LIGHT, lw=1.3)
        _a.text(1.3, 9.81 / (2 * np.pi * _ref) ** 2 * 1.4, f"f_n = {_ref:g} Hz",
                color=SILVER, fontsize=10)
    _zz = _z_per_g(_fn, _z)
    _a.loglog(_f, _zz, color=BLUE, lw=2.6)
    _fb = _band(_fn, _z)
    _zb = 9.81 / (2 * np.pi * _fn) ** 2 * freq_resp(_fb / _fn, _z)[0]
    _a.loglog([_fb], [_zb], "o", color=RED, ms=10, zorder=5)
    _a.annotate(f"±5 % band ends at {_fb:,.0f} Hz", xy=(_fb, _zb),
                xytext=(_fb * 0.25, _zb * 0.06), color=RED, fontsize=12, bbox=BOX,
                arrowprops=dict(arrowstyle="-", color=RED, lw=1))
    _a.set_xlim(1, 2e5)
    _a.set_ylim(1e-14, 1e-1)
    _a.set_xlabel("vibration frequency (Hz)")
    _a.set_ylabel("proof-mass deflection per g (m)")
    _fig.tight_layout()
    mo.vstack([
        mo.md(r"## 7 · Inside a seismic accelerometer: stiff for bandwidth, soft for sensitivity"
              "\nThe housing shakes, the proof mass lags; the stretch is "
              r"$z \approx a/\omega_n^2$ below resonance. Double $f_n$ → **¼** the deflection."),
        mo.hstack([s7_fn, s7_z], align="center"),
        mo.md(f"**f_n = {_fn:,.0f} Hz: {eng(9.81 / (2 * np.pi * _fn) ** 2, 'm')} per g  ·  "
              f"flat (±5 %) to {_fb:,.0f} Hz ≈ f_n / {_fn / _fb:.1f}**"),
        show(_fig),
    ])
    return


# ================================================================ 8. tap test
@app.cell(hide_code=True)
def _(ZETA_STEPS, mo):
    s8_fn = mo.ui.slider(50, 4000, value=2000, step=50, label="sensor f_n (Hz)",
                         show_value=True, full_width=True)
    s8_z = mo.ui.slider(steps=ZETA_STEPS[:12], value=0.02, label="ζ", show_value=True,
                        full_width=True)
    s8_noise = mo.ui.slider(0, 0.2, value=0.02, step=0.01, label="noise", show_value=True,
                            full_width=True)
    s8_db = mo.ui.switch(label="dB scale", value=False)
    return s8_db, s8_fn, s8_noise, s8_z


@app.cell(hide_code=True)
def _(BLUE, BOX, INK, RED, amp_spectrum, mo, np, plt, s8_db, s8_fn, s8_noise, s8_z,
      show):
    _fn, _z = float(s8_fn.value), s8_z.value
    _fs, _T = 20000.0, 0.1
    _t = np.arange(0, _T, 1 / _fs)
    _wn = 2 * np.pi * _fn
    _wd = _wn * np.sqrt(1 - _z ** 2)
    _t0 = 0.01
    _tt = np.clip(_t - _t0, 0, None)
    _x = (_t >= _t0) * np.exp(-_z * _wn * _tt) * np.sin(_wd * _tt)
    _x = _x + s8_noise.value * np.random.default_rng(5).standard_normal(_t.size)
    _f, _A = amp_spectrum(_x, _fs, hann=False)
    _k = np.argmax(_A[_f > 20]) + np.count_nonzero(_f <= 20)

    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(12.5, 4.0))
    _a.plot(_t * 1e3, _x, color=BLUE, lw=0.9)
    _a.set_xlim(0, min(_T, _t0 + 8 / (_z * _wn)) * 1e3)
    _a.set_xlabel("time (ms)")
    _a.set_ylabel("output after a tap")
    _a.set_title("time: it rings", fontsize=12)
    if s8_db.value:
        _b.plot(_f, 20 * np.log10(np.maximum(_A, 1e-9) / _A.max()), color=BLUE, lw=1.2)
        _b.set_ylim(-80, 5)
        _b.set_ylabel("amplitude (dB re peak)")
        _yp = 0
    else:
        _b.plot(_f, _A, color=BLUE, lw=1.2)
        _b.set_ylim(0, _A.max() * 1.35)
        _b.set_ylabel("amplitude")
        _yp = _A[_k]
    _b.set_xlim(0, 5000)
    _b.set_xlabel("frequency (Hz)")
    _b.set_title("spectrum: the peak is at f_d ≈ f_n", fontsize=12)
    _b.annotate(f"peak at {_f[_k]:.0f} Hz", xy=(_f[_k], _yp),
                xytext=(min(_f[_k] + 600, 3600), _yp * 0.9 if not s8_db.value else -8),
                color=RED, fontsize=12, bbox=BOX,
                arrowprops=dict(arrowstyle="-", color=RED, lw=1))
    _fig.tight_layout()
    mo.vstack([
        mo.md(r"## 8 · Tap test: hit it, let it ring, look at the spectrum"
              "\nOne tap excites every frequency; the sensor answers at its own. "
              "Lower ζ → longer ringing → sharper peak. (The FFT lecture explains the right-hand plot.)"),
        mo.hstack([s8_fn, s8_z, s8_noise, s8_db], align="center"),
        mo.md(f"**true f_n = {_fn:.0f} Hz, f_d = {_wd / 2 / np.pi:.0f} Hz  ·  "
              f"spectrum peak at {_f[_k]:.0f} Hz (bin spacing {1 / _T:.0f} Hz)**"),
        show(_fig),
    ])
    return


# ================================================================ 9. summary
@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9 · What to take away

    | question | answer |
    |---|---|
    | what sets how fast it swings? | $\omega_n = \sqrt{k/m}$ (stiffer or lighter → faster) |
    | what sets the ringing? | $\zeta = c/(2\sqrt{km})$; overshoot $= e^{-\pi\zeta/\sqrt{1-\zeta^2}}$ depends only on $\zeta$ |
    | how do I measure them? | log decrement: $\delta = \ln(y_1/y_2)$, $\zeta = \delta/\sqrt{4\pi^2+\delta^2}$, $\omega_n = \omega_d/\sqrt{1-\zeta^2}$ |
    | what happens at resonance? | $M = 1/(2\zeta)$, $\phi = -90^\circ$ for every $\zeta$ |
    | how far up can I trust it? | lightly damped: about $f_n/5$ (±5 %); $\zeta \approx 0.6$–$0.7$: most of the way to $f_n$ |
    | why build instruments near $\zeta \approx 0.7$? | little overshoot, fast settling, flattest band, nearly equal delay at every frequency |
    | the catch? | $z \approx a/\omega_n^2$: a wider band costs sensitivity |
    """)
    return


if __name__ == "__main__":
    app.run()
