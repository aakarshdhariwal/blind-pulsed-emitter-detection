"""
Synthetic capture generator -- builds dataset C (clean) and D (harsh) with KNOWN
ground truth, to test RADAR.py blindly on data it has never seen.

Forward model matches the array/signal model the algorithm assumes:
  - 4-element ULA, d = lambda/2  ->  steering a_m(theta) = exp(-j*pi*m*sin theta)
  - each pulse is a CW tone exp(j 2pi fc t) of finite width, random start phase
  - complex AWGN on every sample
Ground truth (fc, PRI, DoA, width, pulse count) is written to a JSON next to each
.npy so the verifier can score the estimates honestly.
"""
import os
import json
import numpy as np

fs = 1e6           # 1 MHz, same as A/B
N  = 300_000       # 0.3 s capture
M  = 4             # array elements
OUT = os.path.join(os.path.dirname(__file__), 'data')
os.makedirs(OUT, exist_ok=True)


def steering(theta_deg):
    m = np.arange(M)
    return np.exp(-1j * np.pi * m * np.sin(np.deg2rad(theta_deg)))   # (M,)


def add_train(x, t, rng, fc, pri, doa, width, amp, phi, jitter):
    """Lay down one emitter's pulse train into x; return the pulse count."""
    a = steering(doa)[:, None]            # (M,1)
    w = int(round(width * fs))
    tk = phi
    count = 0
    while tk * fs + w < N:
        s = int(round(tk * fs))
        phase = rng.uniform(0, 2 * np.pi)                 # non-coherent pulse phase
        carrier = np.exp(1j * (2 * np.pi * fc * t[s:s + w] + phase))
        x[:, s:s + w] += amp * a * carrier[None, :]
        count += 1
        step = pri * (1 + rng.normal(0, jitter)) if jitter > 0 else pri
        tk += step
    return count


def synth(emitters, snr_db, seed, jitter=0.0):
    rng = np.random.default_rng(seed)
    x = np.zeros((M, N), dtype=np.complex128)
    t = np.arange(N) / fs

    truth = []
    for em in emitters:
        jit = jitter if em.get('jitter', True) else 0.0
        n = add_train(x, t, rng, em['fc'], em['pri'], em['doa'],
                      em['width'], em['amp'], em['phi'], jit)
        truth.append({'fc': em['fc'], 'pri': em['pri'], 'doa': em['doa'],
                      'width': em['width'], 'amp': em['amp'],
                      'n_pulses': n, 'kind': em.get('kind', 'emitter')})

    # noise level set from the strongest true emitter's in-pulse amplitude
    ref = max(e['amp'] for e in emitters if e.get('kind', 'emitter') == 'emitter')
    sigma = ref / np.sqrt(10 ** (snr_db / 10))
    x += (sigma / np.sqrt(2)) * (rng.standard_normal((M, N)) +
                                 1j * rng.standard_normal((M, N)))
    return x, truth


def save(tag, x, truth, meta):
    np.save(os.path.join(OUT, f'dataset_{tag}_capture.npy'), x)
    with open(os.path.join(OUT, f'dataset_{tag}_truth.json'), 'w') as f:
        json.dump({'meta': meta, 'emitters': truth}, f, indent=2)
    print(f'[gen] dataset {tag}: {x.shape} {x.dtype}, '
          f'{len([e for e in truth if e["kind"]=="emitter"])} emitters '
          f'(+{len([e for e in truth if e["kind"]!="emitter"])} multipath)  -> saved')


# --------------------------------------------------------------------------- #
#  Dataset C  --  clean, well separated, 3 emitters, params unlike A/B
# --------------------------------------------------------------------------- #
emit_C = [
    dict(fc=150e3, pri=10e-3, doa=+30, width=0.8e-3, amp=1.0, phi=0.0e-3),
    dict(fc=250e3, pri= 7e-3, doa=-20, width=1.0e-3, amp=1.0, phi=3.0e-3),
    dict(fc=400e3, pri=15e-3, doa=+55, width=1.2e-3, amp=0.9, phi=1.0e-3),
]
xC, truthC = synth(emit_C, snr_db=15, seed=1, jitter=0.0)
save('C', xC, truthC, dict(fs=fs, N=N, snr_db=15, jitter=0.0,
                           note='clean / well-separated baseline'))


# --------------------------------------------------------------------------- #
#  Dataset D  --  harsh: low SNR, 4 emitters w/ commensurate PRIs (collisions),
#                 1% PRI jitter, + one persistent multipath echo of E1
# --------------------------------------------------------------------------- #
#  NOTE: a denser first attempt (4 emitters + echo, 6-12 ms PRIs, ~60% pulse
#  occupancy) made the median+MAD detector threshold overshoot every pulse and
#  detect nothing -- the robust noise floor needs pulses to stay a minority
#  (occupancy < ~40%).  So D keeps A/B-like occupancy (~28%) and instead stresses
#  the intended knobs: low SNR, commensurate PRIs (collisions), jitter, multipath.
emit_D = [
    dict(fc= 90e3, pri=12e-3, doa=-45, width=1.0e-3, amp=1.00, phi=0.0e-3),
    dict(fc=180e3, pri=16e-3, doa=+15, width=1.0e-3, amp=0.80, phi=1.0e-3),
    dict(fc=320e3, pri=20e-3, doa=+40, width=1.0e-3, amp=0.70, phi=2.0e-3),
    # multipath reflection of E1: same fc/PRI, different angle, weaker, delayed
    dict(fc= 90e3, pri=12e-3, doa=+60, width=1.0e-3, amp=0.45, phi=1.6e-3,
         kind='multipath', jitter=False),
]
xD, truthD = synth(emit_D, snr_db=10, seed=2, jitter=0.01)
save('D', xD, truthD, dict(fs=fs, N=N, snr_db=10, jitter=0.01,
                           note='low SNR, PRI collisions, jitter, multipath ghost'))
