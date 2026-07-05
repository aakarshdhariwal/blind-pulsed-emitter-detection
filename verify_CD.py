"""
Run RADAR.py UNCHANGED on the synthetic datasets and score it against the known
ground truth.  Honest report: per-emitter errors, plus any MISSED emitters and
any FALSE/ghost detections.
"""
import os
import json
import numpy as np
import RADAR as R

fs = 1e6
BASE = os.path.dirname(__file__)


def run_pipeline(data):
    """Exactly the sequence in RADAR.py's __main__, with default parameters."""
    events, _  = R.pulse_events_and_TOA(data, fs, debug=False)
    k_peak     = R.coarse_fc_per_pulse(data, events, fs)
    fine_freqs = R.fine_fc_estimator(data, events, fs, k_peak)
    doas       = R.bartlett_doa(data, events, fs, k_peak)
    pdw        = R.PDW(events, fine_freqs, doas)
    clusters   = R.deinterleave(pdw)

    est = []
    for c in clusters:
        if len(c) < 4:                      # same min_pulses as build_emitter_table
            continue
        est.append(dict(
            fc =float(np.median([pdw[i]['Freq'] for i in c])),
            pri=float(R.pri_from_cluster(np.array([pdw[i]['TOA'] for i in c]))),
            doa=float(np.median([pdw[i]['DoA'] for i in c])),
            n  =len(c)))
    return sorted(est, key=lambda r: r['fc']), len(pdw)


for tag in ['C', 'D']:
    data  = np.load(os.path.join(BASE, 'data', f'dataset_{tag}_capture.npy'))
    truth = json.load(open(os.path.join(BASE, 'data', f'dataset_{tag}_truth.json')))
    emit  = truth['emitters']
    est, n_regions = run_pipeline(data)

    print('\n' + '=' * 92)
    print(f' DATASET {tag}   ({truth["meta"]["note"]};  SNR={truth["meta"]["snr_db"]} dB, '
          f'jitter={truth["meta"]["jitter"]})')
    print(f' detected {n_regions} pulse-regions  ->  {len(est)} emitters reported')
    print('=' * 92)
    hdr = (f'  {"TRUTH fc":>9} {"PRI":>7} {"DoA":>6} {"n":>4}  |  '
           f'{"EST fc":>9} {"PRI":>7} {"DoA":>6} {"n":>4}  |  '
           f'{"dFc(Hz)":>8} {"dPRI%":>7} {"dDoA":>6}')
    print(hdr)
    print('  ' + '-' * 88)

    used = [False] * len(est)
    for em in emit:
        # nearest estimate by carrier (within 5 kHz) AND angle (within 10 deg)
        best, bj = None, -1
        for j, e in enumerate(est):
            if used[j]:
                continue
            if abs(e['fc'] - em['fc']) < 5e3 and abs(e['doa'] - em['doa']) < 10:
                if best is None or abs(e['fc'] - em['fc']) < abs(best['fc'] - em['fc']):
                    best, bj = e, j
        kind = '' if em['kind'] == 'emitter' else '  (multipath)'
        if best is None:
            print(f'  {em["fc"]/1e3:>8.1f}k {em["pri"]*1e3:>6.2f} {em["doa"]:>+6.0f} '
                  f'{em["n_pulses"]:>4}  |  {"-- MISSED --":>34}{kind}')
            continue
        used[bj] = True
        dfc  = best['fc'] - em['fc']
        dpri = (best['pri'] - em['pri']) / em['pri'] * 100
        ddoa = best['doa'] - em['doa']
        print(f'  {em["fc"]/1e3:>8.1f}k {em["pri"]*1e3:>6.2f} {em["doa"]:>+6.0f} '
              f'{em["n_pulses"]:>4}  |  {best["fc"]/1e3:>8.1f}k {best["pri"]*1e3:>6.2f} '
              f'{best["doa"]:>+6.0f} {best["n"]:>4}  |  {dfc:>+8.1f} {dpri:>+6.2f}% '
              f'{ddoa:>+5.1f}{kind}')

    for j, e in enumerate(est):
        if not used[j]:
            print(f'  {"":>30}  |  {e["fc"]/1e3:>8.1f}k {e["pri"]*1e3:>6.2f} '
                  f'{e["doa"]:>+6.0f} {e["n"]:>4}  |   <-- FALSE / unmatched detection')
    print('=' * 92)
