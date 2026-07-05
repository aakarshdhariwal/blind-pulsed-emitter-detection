import os
import numpy as np
import matplotlib
matplotlib.use('Agg')          # save figures to disk, run non-interactively
import matplotlib.pyplot as plt
import pdb

BASE_DIR  = os.path.dirname(__file__)
PLOTS_DIR = os.path.join(BASE_DIR, 'Plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

NFFT = 8192         # zero-padded FFT length used for fc + DoA (shared everywhere)

#  Visualisation of the raw capture + the pulse detection results, to verify the raw data

def plot_capture(data, fs, tag):
    """ Plot |x[n]| (envelope) for the 4 channels + PSD of channel 0."""
    M, N = data.shape
    print(f'Plot capture: shape={data.shape}  fs={fs/1e6:.1f} MHz')
    n = np.arange(N)

    fig, axes = plt.subplots(M, 1, figsize=(14, 8), sharex=True)
    for ch in range(M):
        axes[ch].plot(n, np.abs(data[ch, :]), linewidth=0.6)   # ENVELOPE, not real part
        axes[ch].set_ylabel(f'|Ch {ch}|')
        axes[ch].grid(True, alpha=0.3)
    axes[-1].set_xlabel('Sample Index (n)')
    fig.suptitle(f'Envelope |x[n]| - dataset {tag}')
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, f'envelope_{tag}.png')
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f'[plot] wrote {out}')

    # PSD of channel 0 - shows the carriers as peaks in the spectrum
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.psd(data[0], NFFT=4096, Fs=fs/1e3, window=np.hanning(4096))
    ax.set_xlabel('Frequency (kHz)')
    ax.set_title(f'PSD channel 0 - dataset {tag}')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, f'psd_{tag}.png'), dpi=110)
    plt.close(fig)
    out = os.path.join(PLOTS_DIR, f'psd_{tag}.png')
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f'[plot] wrote {out}')


def pulse_events_and_TOA(data, fs, smooth_L=32, min_width=200,
                         merge_gap=100, tag='A', debug=True):
    """ Detect pulse events in a (4, N) complex capture and estimate their TOA.

    Returns
    -------
    events : list of dict  {TOA, start_index, end_index, pulse_width}
    diag   : dict of internal arrays for debugging / plotting
    """
    M, N = data.shape

    p_n = np.mean(np.abs(data) ** 2, axis=0)          # shape (N,)

    # Smoothing over alpha*fs typical pulse widths (e.g. 8 ms -> 8000 samples) gives a cleaner envelope
    if smooth_L > 1:
        h = np.ones(smooth_L) / smooth_L
        e_n = np.convolve(p_n, h, mode='same')
    else:
        e_n = p_n

    # Estimate the NOISE alone, then threshold k*sigma above it.  
    mu0  = np.median(p_n)
    sig0 = 1.4826 * np.median(np.abs(p_n - mu0))
    for _ in range(5):
        keep = p_n < mu0 + 3 * sig0                   # reject pulse outliers
        mu0  = np.median(p_n[keep])                   # re-measure on noise only
        sig0 = 1.4826 * np.median(np.abs(p_n[keep] - mu0))
    k = 6.0                                            # sigmas above noise floor
    T = mu0 + k * sig0

    # Computing Pulse Events 
    mask  = (e_n > T).astype(int)
    edges = np.diff(np.concatenate(([0], mask, [0])))
    starts = np.where(edges == 1)[0]
    ends   = np.where(edges == -1)[0] - 1

    #merge fragments separated by a gap smaller than merge_gap
    if starts.size:
        m_starts = [starts[0]]
        m_ends   = [ends[0]]
        for s, e in zip(starts[1:], ends[1:]):
            if s - m_ends[-1] <= merge_gap:
                m_ends[-1] = e                        # extend previous region
            else:
                m_starts.append(s)
                m_ends.append(e)
        starts = np.array(m_starts)
        ends   = np.array(m_ends)

    #  drop regions narrower than min_width (noise spikes / multipath specks)
    widths = ends - starts + 1
    keep   = widths >= min_width
    starts, ends, widths = starts[keep], ends[keep], widths[keep]

    events = []
    for s, e in zip(starts, ends):
        events.append({
            'TOA'        : s / fs,           # leading edge = TOA
            'start_index': int(s),
            'end_index'  : int(e),
            'pulse_width': (e - s + 1) / fs,
        })
    # Debugging Plots
    diag = dict(p_n=p_n, e_n=e_n, T=T, mu0=mu0, sig0=sig0,
                starts=starts, ends=ends, widths=widths)

    if debug:
        print_detection_report(events, diag, fs, tag)
        _plot_detection(diag, fs, tag)

    return events, diag


def coarse_fc_per_pulse(data, events, fs, Nfft=NFFT):
    """ Return the integer peak-bin index k for each pulse, from the channel-averaged
    periodogram  P[k] = sum_m |FFT(x_m)|^2  (averaging over the 4 channels gives
    a ~6 dB SNR boost).  The bin INDEX (not Hz) is the currency passed downstream.
    """
    k_peak = []
    for ev in events:
        seg = data[:, ev['start_index']:ev['end_index'] + 1]      # 4 x K
        P = np.sum(np.abs(np.fft.fft(seg, Nfft, axis=1)) ** 2, axis=0)
        k_peak.append(int(np.argmax(P)))
    return np.array(k_peak)


def fine_fc_estimator(data, events, fs, k_peak, Nfft=NFFT):
    """ Quadratic 3-bin complex interpolation around the coarse peak bin k:
        delta = -Re{ (X[k+1]-X[k-1]) / (2 X[k] - X[k-1] - X[k+1]) }
        fc    = f_bin[k] + delta * (fs/Nfft)
    Uses channel-0 unshifted complex spectrum.  Returns fc in Hz.
    """
    f_bin = np.fft.fftfreq(Nfft, 1 / fs)        # signed frequency of each bin
    fcs = []
    for ev, k in zip(events, k_peak):
        seg = data[0, ev['start_index']:ev['end_index'] + 1]
        X = np.fft.fft(seg, Nfft)               # unshifted complex spectrum
        km1, kp1 = (k - 1) % Nfft, (k + 1) % Nfft
        denom = 2 * X[k] - X[km1] - X[kp1]
        delta = 0.0 if denom == 0 else -np.real((X[kp1] - X[km1]) / denom)
        delta = np.clip(delta, -0.5, 0.5)       # valid only in [-0.5, 0.5]
        fcs.append(f_bin[k] + delta * fs / Nfft)
    return np.array(fcs)


def bartlett_doa(data, events, fs, k_peak, Nfft=NFFT, q=2, n_grid=361):
    """ For each pulse, build the spatial covariance from FFT bins AROUND the carrier
    bin (frequency-selective -> rejects other emitters / noise), 
    
    Returns DoA in degrees
    """
    grid = np.linspace(-90.0, 90.0, n_grid)
    u    = np.sin(np.deg2rad(grid))                 # n_grid
    m    = np.arange(4)[:, None]                    # 4 x 1
    Asteer = np.exp(-1j * np.pi * m * u[None, :])   # 4 x n_grid steering matrix

    doas = []
    for ev, k in zip(events, k_peak):
        seg = data[:, ev['start_index']:ev['end_index'] + 1]    # 4 x K
        X = np.fft.fft(seg, Nfft, axis=1)                       # 4 x Nfft
        bins = [(k + j) % Nfft for j in range(-q, q + 1)]       # carrier band
        V = X[:, bins]                                          # 4 x (2q+1) snapshots
        R = V @ V.conj().T / V.shape[1]                         # 4 x 4 covariance
        # a^H R a for every angle at once (vectorised over theta)
        P = np.real(np.sum(np.conj(Asteer) * (R @ Asteer), axis=0))   # n_grid
        doas.append(grid[np.argmax(P)])
    return np.array(doas)


def PDW(events, fine_freqs, doas):
    """Pulse Descriptor Word: TOA (s), Freq (Hz), DoA (deg)."""
    return [{'TOA': ev['TOA'], 'Freq': f, 'DoA': th}
            for ev, f, th in zip(events, fine_freqs, doas)]


def deinterleave(pdw_list, fc_tol=1000.0, doa_tol=5.0):
    """Group pulses that share a carrier and an angle into emitter clusters.
      Greedy nearest-neighbour to the first pulse in each cluster.
      Sufficient because emitters here are well-separated in (fc, DoA)."""
    clusters = []                       # each is a list of pdw indices
    for i, p in enumerate(pdw_list):
        placed = False
        for c in clusters:
            # compare against the first pulse in the cluster
            ref = pdw_list[c[0]]
            if abs(p['Freq'] - ref['Freq']) < fc_tol and abs(p['DoA'] - ref['DoA']) < doa_tol:
                c.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
        
    return clusters

def pri_from_cluster(toas):
    """
    PRI from sparse TOAs, tolerant to missed pulses.

    Returns PRI in the same unit as `toas` (seconds), or nan if <2 pulses.
    """
    toas = np.sort(np.asarray(toas, dtype=float))
    if toas.size < 2:
        return np.nan
    d    = np.diff(toas)
    base = np.percentile(d, 15)                  # smallest gaps ~ true PRI (ignores a stray short gap)
    n    = np.maximum(np.round(d / base), 1)     # integer PRIs per gap
    return float(np.sum(d) / np.sum(n))          # least-squares fundamental


# Output Structured Emitter Table
def build_emitter_table(clusters, pdw_list, fs, tag='A', min_pulses=4):
    """
    Turn clusters into the emitter summary table.  Clusters with fewer than
    min_pulses pulses are dropped (kills multipath ghosts / spurious specks).
    Reports the MEDIAN fc / DoA of each cluster (robust) and its PRI.
    """
    rows = []
    for c in clusters:                      # c is a list of pdw indices
        if len(c) < min_pulses:
            continue
        toas = np.array([pdw_list[i]['TOA']  for i in c])
        fcs  = np.array([pdw_list[i]['Freq'] for i in c])
        doas = np.array([pdw_list[i]['DoA']  for i in c])
        rows.append({
            'fc_Hz'  : float(np.median(fcs)),
            'PRI_ms' : pri_from_cluster(toas) * 1e3,
            'DoA_deg': float(np.median(doas)),
            'n'      : len(c),
        })
    rows.sort(key=lambda r: r['fc_Hz'])

    print('\n' + '=' * 64)
    print(f' EMITTER TABLE  -  dataset {tag}   ({len(rows)} emitters)')
    print('=' * 64)
    print(f'  {"#":>2}  {"fc (Hz)":>12}  {"PRI (ms)":>10}  {"DoA (deg)":>10}  {"pulses":>7}')
    print('  ' + '-' * 56)
    for i, r in enumerate(rows):
        print(f'  {i+1:>2}  {r["fc_Hz"]:>12.1f}  {r["PRI_ms"]:>10.3f}  '
              f'{r["DoA_deg"]:>10.2f}  {r["n"]:>4d}')
    print('=' * 64)
    return rows


#  Debugging / verification plots

def print_detection_report(events, diag, fs, tag):
    w  = diag['widths']
    st = diag['starts']
    print('\n' + '=' * 62)
    print(f' DETECTION REPORT  -  dataset {tag}')
    print('=' * 62)
    print(f'  noise mean (median power) mu0  = {diag["mu0"]:.5g}')
    print(f'  noise std  (1.4826*MAD)   sig0 = {diag["sig0"]:.5g}')
    print(f'  threshold  T                   = {diag["T"]:.5g}'
          f'   (T over floor = {10*np.log10(diag["T"]/diag["mu0"]):.1f} dB)')
    print(f'  pulses detected                = {len(events)}')
    if w.size:
        print(f'  pulse width (us): min={1e6*w.min()/fs:.0f}  '
              f'med={1e6*np.median(w)/fs:.0f}  max={1e6*w.max()/fs:.0f}')
        gaps = np.diff(st)
        print(f'  start-to-start gap (us): min={1e6*gaps.min()/fs:.0f}  '
              f'med={1e6*np.median(gaps)/fs:.0f}  max={1e6*gaps.max()/fs:.0f}')
    print('  first 8 TOAs (ms): ' +
          ', '.join(f'{ev["TOA"]*1e3:.3f}' for ev in events[:8]))
    print('=' * 62)


def _plot_detection(diag, fs, tag):
    p_n, e_n, T = diag['p_n'], diag['e_n'], diag['T']
    st, en      = diag['starts'], diag['ends']
    n = np.arange(p_n.size)

    fig, ax = plt.subplots(figsize=(15, 5))
    ax.plot(n, p_n, color='0.75', lw=0.5, label='raw power p[n]')
    ax.plot(n, e_n, color='C0',  lw=0.7, label='smoothed e[n]')
    ax.axhline(T, color='r', ls='--', lw=1, label=f'threshold T={T:.3g}')
    for s, e in zip(st, en):
        ax.axvspan(s, e, color='orange', alpha=0.25)
    ax.set_yscale('log')
    ax.set_xlabel('Sample Index (n)')
    ax.set_ylabel('power (log)')
    ax.set_title(f'Pulse detection - dataset {tag}  ({st.size} pulses)')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, f'detection_{tag}.png')
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f'[plot] wrote {out}')


def plot_pdw_clusters(pdw_list, clusters, tag):
    """Scatter of pulses in (fc, DoA) coloured by cluster + a 2-D histogram."""
    fc  = np.array([p['Freq'] for p in pdw_list]) / 1e3      # kHz
    doa = np.array([p['DoA']  for p in pdw_list])            # deg

    labels = np.full(len(pdw_list), -1)
    for ci, c in enumerate(clusters):       # c is a list of pdw indices
        for i in c:
            labels[i] = ci

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))

    ax[0].scatter(fc, doa, c=labels, cmap='tab10', s=35, edgecolor='k', lw=0.3)
    ax[0].set_xlabel('fc (kHz)'); ax[0].set_ylabel('DoA (deg)')
    ax[0].set_title(f'PDW coloured by cluster  ({len(clusters)} found)')
    ax[0].grid(True, alpha=0.3)

    H, xe, ye = np.histogram2d(fc, doa, bins=[80, 60])
    im = ax[1].imshow(H.T, origin='lower', aspect='auto',
                      extent=[xe[0], xe[-1], ye[0], ye[-1]], cmap='viridis')
    ax[1].set_xlabel('fc (kHz)'); ax[1].set_ylabel('DoA (deg)')
    ax[1].set_title('2-D histogram of (fc, DoA)')
    fig.colorbar(im, ax=ax[1], label='pulse count')

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, f'clusters_{tag}.png')
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f'[plot] wrote {out}')



if __name__ == "__main__":
    fs   = 1e6                                               # sampling rate (Hz)
    FILE = "data/dataset_B_capture.npy"       # <-- point this at your capture

    data = np.load(FILE)
    tag  = os.path.splitext(os.path.basename(FILE))[0]      # used for plot filenames
    print(f"loaded {FILE}  shape={data.shape}  dtype={data.dtype}")

    plot_capture(data, fs, tag)
    events, diag = pulse_events_and_TOA(data, fs, tag=tag)

    k_peak     = coarse_fc_per_pulse(data, events, fs)
    fine_freqs = fine_fc_estimator(data, events, fs, k_peak)
    doas       = bartlett_doa(data, events, fs, k_peak)
    #print("DOA: ", doas)
    pdw_list   = PDW(events, fine_freqs, doas)
    # print(f'PDW: {len(pdw_list)} pulses detected, first 5:')
    # for p in pdw_list[:5]:
    #     print(f'  TOA={p["TOA"]*1e3:.3f} ms, fc={p["Freq"]/1e3:.1f} kHz, DoA={p["DoA"]:.2f} deg')
    clusters = deinterleave(pdw_list)
    plot_pdw_clusters(pdw_list, clusters, tag)
    build_emitter_table(clusters, pdw_list, fs, tag=tag)
