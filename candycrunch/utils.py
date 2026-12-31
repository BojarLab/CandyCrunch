"""Readers for mzML, mzXML, mzData, mgf, Thermo .raw, Waters .raw, Agilent MassHunter .d, Bruker Q-TOF and timsTOF (.tsf) .d, SCIEX .wiff, and MALDI-TOF (Bruker flex, SCIEX .t2d, text) spectra files, on the standard library and numpy; and
the palette of CandyCrunch's figures, drawn with viscose in the app's colors, lilac and candy red"""
import base64
import heapq
import itertools
import os
import pathlib
import re
import sqlite3
import struct
import zlib
import xml.etree.ElementTree as ET
import numpy as np
import viscose as vc
PALETTE = 'candy'
# No soft shadow, as the app paints a spectrum again with every step of a zoom, and that painting leaves shadows out
vc.register_palette(vc.Palette(PALETTE, ['#5c3a7d', '#8c5bb5', '#b99bd4', '#e6d9f1'], ['#8e1a2e', '#c8243f', '#e27a8c', '#f6d3da'], '#2a2133', '#857a90', '#efe9f4',
                               'Lilac and candy red, with thin marks and small type for spectra and for charts in a window.', line_width = 1.0, bar_width = 0.6,
                               spine_width = 0.8, tick_length = 3.0, tick_size = 7.5, tick_color = '#2a2133', label_size = 8.5, title_size = 12.0, title_bold = False))
# Thermo .raw trailer extra fields: numpy types of the generic data types (0 is a gap, 2-4 are booleans; 12 and 13, strings of the declared length
# in ASCII or UTF-16, are only read for HCD Energy)
RAW_FIELD_TYPES = {0: 'V0', 1: 'i1', 2: 'u1', 3: 'u1', 4: 'u1', 5: 'u1', 6: '<i2', 7: '<u2', 8: '<i4', 9: '<u4', 10: '<f4', 11: '<f8'}
# The trailer extra fields read per scan (Thermo writes 0 for a monoisotopic m/z or charge state it did not determine)
RAW_TRAILER_FIELDS = ('Monoisotopic M/Z:', 'Charge State:', 'MS2 Isolation Width:', 'MSn Isolation Width:', 'Master Scan Number:', 'HCD Energy:')
# Activation of a scan event reaction, bits 1 to 11 of the u32 after its energy (Thermo's ActivationType); newer orbitraps flag a supplemental one in bit 12
RAW_ACTIVATIONS = {0: 'cid', 1: 'mpd', 2: 'ecd', 3: 'pqd', 4: 'etd', 5: 'hcd', 8: 'ptr', 9: 'netd', 10: 'nptr', 11: 'uvpd'}
# A timsTOF survey frame summed over its ion mobility scans holds ~40k centroids, mostly single-ion noise; the 5000 most intense reach down to ~0.04%
# of the base peak and keep the MS1 data of an hour-long run near 150 MB
TIMS_MS1_PEAKS = 5000
# A PASEF MS2 spectrum (a precursor's mobility scans summed) holds a median of ~190 centroids, most of them single ions, against the 10-50 peaks of the ion
# trap spectra the model was trained on; its 100 most intense peaks gave more glycans, with fewer false ones, than all of them or than intensity cut-offs
TIMS_MS2_PEAKS = 100
# Ion-trap analyzers, and the models of the Bruker ion traps (HCT, esquire, amaZon) and the Agilent 6300 ion traps Bruker built; without a Thermo filter
# string, their profile spectra are centroided as Bruker ion-trap scans
ION_TRAP_TERMS = {'MS:1000264', 'MS:1000082', 'MS:1000083', 'MS:1000078', 'MS:1000291', 'MS:1000697', 'MS:1000160', 'MS:1000161', 'MS:1000698',
                  'MS:1000699', 'MS:1000700', 'MS:1001533', 'MS:1000156', 'MS:1000157', 'MS:1003461', 'MS:1001545', 'MS:1001542', 'MS:1001546',
                  'MS:1002300', 'MS:1002301', 'MS:1003466', 'MS:1000473', 'MS:1000474', 'MS:1000475', 'MS:1000476'}


def figure(width, height, palette = None):
    """A figure in inches, in the palette given, else in one chosen with viscose.set_palette, else in CandyCrunch's"""
    return vc.Figure(width, height, vc.get_palette(palette, PALETTE))


def finish(fig, filepath = ''):
    """Saves the figure if a path is given, then shows it inline in a notebook, or from a terminal in the system's viewer if it was not saved"""
    if filepath:
        fig.save(filepath)
    fig.show(viewer = not filepath)


def fragment_glyph(label, vertical = False):
    """The compact SNFG drawing of a glycan, fragment, or named motif, which spectra and the comparison's volcano draw as viscose glyphs ('fragment'), at
    GlycoDraw's 30 points per symbol before scaling; None where GlycoDraw cannot draw it"""
    from glycowork.motif.draw import GlycoDraw
    try:
        return GlycoDraw(label, suppress = True, compact = True, dim = 30, vertical = vertical)
    except Exception:
        return None


vc.register_glyphs('fragment', fragment_glyph)


def centroid_ion_trap(mzs, ints, min_gap = 0.5, bin_shift = True):
    """centroids a Thermo ion-trap profile spectrum as Thermo's centroider does (it made the centroids of the mzML files CandyCrunch was validated on)\n
   | Arguments:
   | :-
   | mzs (array): profile m/z values, on Thermo's profile axis (as in mzML files from msconvert)
   | ints (array): profile intensities
   | min_gap (float): neighboring centroids closer than this are merged; default:0.5 (Thermo's centroids are always >= 0.5 m/z apart)
   | bin_shift (bool): whether centroids of wide peaks move one profile bin down, as Thermo's do; default:True\n
   | Returns:
   | :-
   | Returns an (n, 2) array of centroid m/z and intensity: profile points below min(1, 5% of the scan's maximum) are dropped, the profile is split at the lowest point between
   | maxima and neighboring centroids closer than min_gap are merged, each carrying the summed signal of its share of the profile
   """
    # Thermo's centroider drops points below 1; some ion traps store intensities ~1000x lower (GPST000374, GPST000596: MS2 base peaks of 1-30), where that
    # dropped most fragments, so the floor is at most 5% of the scan's maximum. Centroids below 1 in ordinary scans annotate as fragments of the precursor's
    # glycan barely above chance, and keeping them down to 0.1% of the maximum cost F1 on raw ion-trap runs
    ints = np.where(ints < min(1, 5e-2 * ints.max(initial = 0)), 0, ints)
    apex = np.where((ints[1:-1] > ints[:-2]) & (ints[1:-1] >= ints[2:]) & (ints[1:-1] > 0))[0] + 1
    if not len(apex):
        return np.zeros((0, 2))
    # The lowest point between neighboring maxima (its first occurrence): the minimum of each stretch, then the first point of the stretch at it; a stretch
    # may run on to the next maximum, which is never its minimum (it rises from the point before it)
    lows = np.minimum.reduceat(ints[:apex[-1]], apex[:-1] + 1) if len(apex) > 1 else np.zeros(0)
    stretch = np.repeat(np.arange(len(lows)), np.diff(apex))
    at_low = np.flatnonzero(ints[apex[0] + 1:apex[-1] + 1] == lows[stretch])
    edges = np.concatenate([[0], apex[0] + 1 + at_low[np.diff(stretch[at_low], prepend = -1) > 0]])
    while True:
        peak_ints = np.add.reduceat(ints, edges)
        peak_mzs = np.add.reduceat(ints * mzs, edges) / peak_ints
        gaps = np.diff(peak_mzs)
        if not len(gaps) or gaps.min() >= min_gap:
            break
        # Merges every pair closer than min_gap whose gap is the smallest among its neighboring gaps, until none is left
        left, right = np.concatenate([[np.inf], gaps[:-1]]), np.concatenate([gaps[1:], [np.inf]])
        edges = np.delete(edges, np.where((gaps < min_gap) & (gaps <= left) & (gaps < right))[0] + 1)
    # Thermo's centroids of peaks spanning 9 or more profile points sit one bin below their intensity-weighted mean (the bin is the median spacing,
    # as converters drop runs of zero points)
    if bin_shift:
        peak_mzs = peak_mzs - np.median(np.diff(mzs)) * (np.add.reduceat((ints > 0).astype(int), edges) >= 9)
    return np.stack([peak_mzs, peak_ints], axis = 1)


def centroid_tof(mzs, ints, max_peaks = None, valley = 0.7, min_height = 0):
    """centroids the summed TOF points of a timsTOF frame (or of one precursor's PASEF scans), which sit on the TOF digitizer grid, evenly spaced in sqrt(m/z)\n
   | Arguments:
   | :-
   | mzs (array): m/z values of the points, repeated where several ion mobility scans hit the same TOF bin
   | ints (array): their intensities
   | max_peaks (int): keep only this many of the most intense centroids; default:None (all)
   | valley (float): split a run where the smoothed signal dips below this share of the smaller of the two maxima around it; default:0.7
   | min_height (float): only points above this share of their peak's apex weigh its m/z; default:0 (all)\n
   | Returns:
   | :-
   | Returns an (n, 2) array of centroid m/z and intensity: points of one TOF bin are summed, runs of neighboring bins are split where the signal
   | (smoothed over neighboring bins) dips below 70% of the smaller of the two maxima around it, and each centroid carries the summed signal of its
   | run at its intensity-weighted m/z
   """
    order = np.argsort(mzs, kind = 'stable')
    mzs, ints = np.asarray(mzs, dtype = np.float64)[order], np.asarray(ints, dtype = np.float64)[order]
    if not len(mzs):
        return np.zeros((0, 2))
    # A TOF bin is 6e-5 to 1.3e-4 wide in sqrt(m/z), so points closer than 2e-5 are one bin (hit in several ion mobility scans, or written twice
    # as 32-bit m/z in combined spectra); one bin is then the smallest step left, and a run of bins may skip one empty bin
    same = np.concatenate([[0], np.cumsum(np.diff(np.sqrt(mzs)) >= 2e-5)])
    sums = np.bincount(same, weights = ints)
    mzs, ints = np.bincount(same, weights = mzs * ints)[sums > 0] / sums[sums > 0], sums[sums > 0]
    if len(mzs) < 3:
        return np.stack([mzs, ints], axis = 1)
    gaps = np.diff(np.sqrt(mzs))
    starts = np.concatenate([[True], gaps > 2.5 * gaps.min()])
    smooth = ints.copy()
    smooth[1:] += 0.5 * ints[:-1] * (gaps <= 1.5 * gaps.min())
    smooth[:-1] += 0.5 * ints[1:] * (gaps <= 1.5 * gaps.min())
    minima = np.where(~starts[1:-1] & ~starts[2:] & (smooth[1:-1] < smooth[:-2]) & (smooth[1:-1] <= smooth[2:]))[0] + 1
    # Boundaries as a mask over the points (np.union1d of the index arrays gives the same, but slowly: half of loading a timsTOF run)
    is_bound = starts.copy()
    is_bound[minima] = True
    bounds = np.flatnonzero(is_bound)
    tops, pos = np.maximum.reduceat(smooth, bounds), np.searchsorted(bounds, minima)
    is_bound = starts.copy()
    is_bound[minima[smooth[minima] < valley * np.minimum(tops[pos - 1], tops[pos])]] = True
    bounds = np.flatnonzero(is_bound)
    peak_ints = np.add.reduceat(ints, bounds)
    weights = ints * (ints >= min_height * np.maximum.reduceat(ints, bounds)[np.cumsum(is_bound) - 1]) if min_height else ints
    peak_mzs = np.add.reduceat(weights * mzs, bounds) / np.add.reduceat(weights, bounds)
    if max_peaks is not None and len(peak_ints) > max_peaks:
        # The most intense centroids and, of those at the cut-off intensity, the first in m/z order: argpartition left which of these ties stay to its
        # algorithm, which differs between numpy builds (x86 SIMD vs the browser's wasm), and so did the survey frames of a timsTOF run
        kth = np.partition(peak_ints, -max_peaks)[-max_peaks]
        above = np.flatnonzero(peak_ints > kth)
        top = np.concatenate([above, np.flatnonzero(peak_ints == kth)[:max_peaks - len(above)]])
        top.sort()
        peak_mzs, peak_ints = peak_mzs[top], peak_ints[top]
    return np.stack([peak_mzs, peak_ints], axis = 1)


def centroid_maldi(mzs, ints, min_sn = 3.0):
    """picks the peaks of a MALDI-TOF profile, whose baseline and noise change with m/z\n
   | Arguments:
   | :-
   | mzs (array): profile m/z values
   | ints (array): profile intensities
   | min_sn (float): lowest height of a peak above the baseline, as a multiple of the noise around it; default:3\n
   | Returns:
   | :-
   | Returns an (n, 2) array of centroid m/z and peak area: the summed signal above the baseline between the valleys on both sides of a peak, at the
   | intensity-weighted m/z of the peak's top
   """
    from scipy.ndimage import gaussian_filter1d, median_filter, minimum_filter1d
    from scipy.signal import find_peaks
    # (exports that round m/z repeat it over neighboring points)
    mzs, same = np.unique(np.asarray(mzs, dtype = np.float64), return_inverse = True)
    ints = np.bincount(same, weights = ints) / np.maximum(np.bincount(same), 1)
    if len(mzs) < 50:
        return np.stack([mzs, ints], axis = 1)
    if ints.min() == 1:
        # Exports of counts leave out the points without any (CompassXport), up to half of a spectrum, which are put back on the grid of flight times
        steps = np.diff(np.sqrt(mzs))
        holes = np.round(steps / minimum_filter1d(steps, 101)).astype(np.intp) - 1
        left = np.repeat(np.arange(len(holes)), holes)
        nth = np.arange(len(left)) - np.repeat(np.cumsum(holes) - holes, holes) + 1
        filled = np.concatenate([mzs, (np.sqrt(mzs[left]) + steps[left] * nth / (holes[left] + 1)) ** 2])
        order = np.argsort(filled, kind = 'stable')
        mzs, ints = filled[order], np.concatenate([ints, np.zeros(len(left))])[order]
    # Baseline and noise of every 2% of the m/z range (at least 20 m/z): the median and the scatter below it, of the points left once those more than 3 noise
    # widths above the median are taken out
    edges = [mzs[0]]
    while edges[-1] < mzs[-1]:
        edges.append(edges[-1] + max(20.0, 0.02 * edges[-1]))
    cuts = np.searchsorted(mzs, edges[:-1] + [np.inf])
    spans = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= 10] or [(0, len(mzs))]
    # The noise is at least one count where many points have none
    count = ints[ints > 0].min(initial = np.inf) if np.mean(ints == ints.min()) > 0.05 else 0.0

    def baseline(values, floor):
        levels = []
        for a, b in spans:
            kept, n = values[a:b], 0
            while len(kept) != n and len(kept) >= 10:
                n, base = len(kept), np.median(kept)
                noise = 1.4826 * np.median(base - kept[kept < base]) if base > kept.min() else 0.0
                kept = kept[kept <= base + 3 * noise]
            levels.append((base, noise))
        bases, noises = median_filter(np.array(levels), (3, 1), mode = 'nearest').T
        centers = [mzs[a:b].mean() for a, b in spans]
        return np.interp(mzs, centers, bases), np.interp(mzs, centers, np.maximum(noises, max(0.1 * np.median(noises), floor, 1e-9)))

    # The width of a peak in points, from the narrower ones of the 50 tallest (isotopes that merge are wide), sets how much the profile is smoothed
    base, noise = baseline(ints, count)
    apex, tall = find_peaks(gaussian_filter1d(ints - base, 1), height = 10 * noise, prominence = 5 * noise, width = 0, rel_height = 0.5)
    width = max(1.0, np.quantile(tall['widths'][np.argsort(-tall['peak_heights'], kind = 'stable')[:50]], 0.25)) if len(apex) else 5.0
    smooth = gaussian_filter1d(ints, 0.2 * width)
    base, noise = baseline(smooth, count / max(1.0, 0.5 * width))
    smooth = smooth - base
    apex, _ = find_peaks(smooth, height = min_sn * noise, prominence = min_sn / 2 * noise)
    if not len(apex):
        return np.zeros((0, 2))
    # A peak reaches from its apex to the next points at the baseline, or to the valley between it and its neighbor
    low = np.concatenate([[-1], np.flatnonzero(smooth <= 0), [len(smooth)]])
    k = np.searchsorted(low, apex)
    valleys = [a + int(np.argmin(smooth[a:b])) for a, b in zip(apex[:-1], apex[1:])]
    starts, stops = np.maximum(low[k - 1] + 1, [0] + valleys), np.minimum(low[k], valleys + [len(smooth)])
    sums = np.concatenate([[0.0], np.cumsum(ints - base)])
    areas = sums[stops] - sums[starts]
    around = apex[:, None] + np.arange(-max(1, round(width / 2)), max(1, round(width / 2)) + 1)
    inside = (around >= starts[:, None]) & (around < stops[:, None])
    around = np.clip(around, 0, len(mzs) - 1)
    weights = np.maximum(smooth[around], 0) * inside
    return np.stack([(weights * mzs[around]).sum(axis = 1) / weights.sum(axis = 1), areas], axis = 1)[areas > 0]


def centroid_gaussian(mzs, ints):
    """centroids a profile spectrum by a 3-point Gaussian fit at each local maximum, as pymzml's highest_peaks did (positions 0 and 1 skipped)\n
   | Arguments:
   | :-
   | mzs (array): profile m/z values
   | ints (array): profile intensities\n
   | Returns:
   | :-
   | Returns an (n, 2) array of centroid m/z and the fitted apex intensity (the highest point itself where the fit comes out over twice its height)
   """
    x, y = np.asarray(mzs, dtype = np.float64), np.asarray(ints, dtype = np.float64)
    pos = np.arange(2, len(y) - 1)
    x1, x2, x3, y1, y2, y3 = x[pos - 1], x[pos], x[pos + 1], y[pos - 1], y[pos], y[pos + 1]
    keep = (0 < y1) & (y1 < y2) & (y2 > y3) & (y3 > 0) & ~(x2 - x1 > (x3 - x2) * 10) & ~((x2 - x1) * 10 < x3 - x2)
    x1, x2, x3, y1, y2, y3 = x1[keep], x2[keep], x3[keep], y1[keep], y2[keep], y3[keep]
    y3 = np.where(y3 == y1, y3 + 0.01 * y1, y3)
    # Fits the scalar version skipped (ZeroDivisionError, OverflowError) come out as inf or nan and are dropped
    with np.errstate(divide = 'ignore', over = 'ignore', invalid = 'ignore'):
        double_log = np.log(y2 / y1) / np.log(y3 / y1)
        mu = (double_log * (x1 * x1 - x3 * x3) - x1 * x1 + x2 * x2) / (2 * (x2 - x1) - 2 * double_log * (x3 - x1))
        c_squared = (x2 * x2 - x1 * x1 - 2 * x2 * mu + 2 * x1 * mu) / (2 * np.log(y1 / y2))
        apex = y1 * np.exp((x1 - mu) * (x1 - mu) / (2 * c_squared))
        # A fit over twice its highest point is no peak these points sample: a lone point beside a gap of a zero-suppressed profile fits a peak hidden in
        # the gap, thousands of times its height, so such a maximum is its highest point
        off = apex > 2 * y2
    mu, apex = np.where(off, x2, mu), np.where(off, y2, apex)
    fine = np.isfinite(mu) & np.isfinite(apex)
    return np.stack([mu[fine], apex[fine]], axis = 1)


def one_file_per_run(paths):
    """keeps one file of each run that paths give in several formats, in their order: its .cc, else its vendor file (.raw, .wiff, .d), else the first
    copy converted from it (a converted copy can lack what the vendor file holds); a folder that is no run stands for itself\n
   | Arguments:
   | :-
   | paths (list): paths of files and folders\n
   | Returns:
   | :-
   | Returns the paths kept
   """
    runs = [os.path.normpath(p).lower() for p in paths]
    runs = [r + os.sep if not r.endswith(('.d', '.raw')) and os.path.isdir(p) else os.path.splitext(r.removesuffix('.gz').removesuffix('.xml'))[0].removesuffix('.mzdata')
            for r, p in zip(runs, paths)]
    ranks = [0 if p.lower().endswith('.cc') else 1 if os.path.normpath(p).lower().endswith(('.raw', '.wiff', '.d')) else 2 for p in paths]
    best = {}
    for i, run in enumerate(runs):
        if run not in best or ranks[i] < ranks[best[run]]:
            best[run] = i
    return [p for i, p in enumerate(paths) if best[runs[i]] == i]


def run_labels(paths):
    """the run name of each spectra file of a batch, as wrap_inference_batch names its files, their tables, and the feature table's columns: the file's
    name, with its position in the list where files in different folders share one\n
   | Arguments:
   | :-
   | paths (list): the spectra files, in the batch's order\n
   | Returns:
   | :-
   | Returns the run names in the same order
   """
    # (a MALDI folder's name has no extension: 'patient 1.5')
    labels = [name if os.path.isdir(p) and not name.lower().endswith(('.d', '.raw')) else os.path.splitext(name)[0] for p in paths for name in [os.path.basename(os.path.normpath(p))]]
    # (compared without case, as Windows and macOS file systems compare the files named after them)
    while len({label.lower() for label in labels}) < len(labels):
        lowered = [label.lower() for label in labels]
        labels = [label if lowered.count(label.lower()) == 1 else f"{label}_{i}" for i, label in enumerate(labels)]
    return labels


def read_mzml(filepath, centroid_levels = ()):
    """iterates over the spectra of an .mzML file\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the .mzML file
   | centroid_levels (tuple): MS levels whose profile spectra are centroided (Thermo ion-trap scans as by Thermo's centroider, Bruker and Agilent ion-trap
   |                          scans at valleys as in read_mzxml, TOF spectra with centroid_tof, others by a 3-point Gaussian fit at each local maximum); default:()\n
   | Returns:
   | :-
   | Yields a dict per spectrum: element (its XML element, with the params of a referenced param group appended), ms_level (int or None),
   | rt (scan start time in minutes; None if absent), peaks ((n, 2) array of m/z and intensity), and precursor (mz, and if given charge and
   | intensity i, of the first selected ion in the spectrum; None if there is none), instrument (CV accessions of the spectrum's instrument
   | configuration, i.e., its analyzers and instrument model; those of the first configuration if the scan names none), and ion_mobility (whether
   | it is timsTOF data, whose spectra of centroid_levels are then centroided with centroid_tof; files converted without combining ion mobility
   | scans hold one spectrum per scan, so the scans of one frame, and in MS2 of one precursor, are summed into one spectrum)
   """
    def merged(scans):
        peaks = np.concatenate([x['peaks'] for x in scans])
        if scans[0]['ms_level'] in centroid_levels:
            peaks = centroid_tof(peaks[:, 0], peaks[:, 1], max_peaks = TIMS_MS1_PEAKS if scans[0]['ms_level'] == 1 else None)
        return dict(scans[0], peaks = peaks[np.argsort(peaks[:, 0], kind = 'stable')], ion_mobility = True)
    groups, configs, pending, pending_key = {}, {}, [], None
    for _, el in ET.iterparse(filepath):
        tag = el.tag.rsplit('}', 1)[-1]
        if tag == 'referenceableParamGroup':
            groups[el.get('id')] = el
        elif tag == 'instrumentConfiguration':
            # Param groups precede the instrument configurations, which hold the instrument model in a referenced group (Thermo) or directly
            # msconvert writes every Bruker ion trap as HCT series and names an amaZon only in an 'instrument model' userParam, which counts as the amaZon series
            configs[el.get('id')] = {e.get('accession') or 'MS:1001545' for p in [el] + [groups[r.get('ref')] for r in el.iter() if r.tag.endswith('referenceableParamGroupRef') and r.get('ref') in groups]
                                     for e in p.iter() if e.get('accession') or (e.get('name') == 'instrument model' and 'amazon' in e.get('value', '').lower())}
        elif tag == 'chromatogram':
            el.clear()
        if tag != 'spectrum':
            continue
        ns = el.tag[:-len(tag)]
        # Param groups can be referenced by the spectrum and any of its parts (binary data arrays naming their type and encoding), and several times
        for parent, ref in [(p, r) for p in el.iter() for r in p.findall(f'{ns}referenceableParamGroupRef')]:
            parent.extend(groups.get(ref.get('ref'), ()))
        # The first element of each CV term anywhere in the spectrum
        first = {}
        for e in el.iter():
            first.setdefault(e.get('accession'), e)
        arrays, mobility = {}, False
        for bda in el.iter(f'{ns}binaryDataArray'):
            terms = {c.get('accession') for c in bda.findall(f'{ns}cvParam')}
            # An ion mobility array marks a timsTOF spectrum combined over its mobility scans, whose points sit on the TOF grid, many per peak
            mobility = mobility or bool(terms & {'MS:1002816', 'MS:1003006', 'MS:1003007', 'MS:1003008'})
            kind = 'mz' if 'MS:1000514' in terms else 'i' if 'MS:1000515' in terms else None
            if kind is None or kind in arrays:
                continue
            data = base64.b64decode(bda.findtext(f'{ns}binary') or '')
            if terms & {'MS:1003089', 'MS:1003090'}:
                # msconvert's --mzDelta / --mzLinear (and their intensity options): values stored as predictions, which read as plain numbers gave garbage
                raise ValueError(f"{os.path.basename(filepath)} stores its peaks with msconvert's truncation and delta or linear prediction, which CandyCrunch "
                                 f"does not read; convert the run again without --mzDelta, --mzLinear, --intenDelta, and --intenLinear (zlib or numpress is fine)")
            # (truncation and zlib, msconvert's --mzTruncation / --intenTruncation alone, stores plain numbers with fewer mantissa bits)
            if data and terms & {'MS:1000574', 'MS:1002746', 'MS:1002747', 'MS:1002748', 'MS:1003088'}:
                data = zlib.decompress(data)
            if not data:
                arrays[kind] = np.zeros(0)
            elif terms & {'MS:1002314', 'MS:1002748'}:
                # MS-Numpress short logged float: a big-endian double fixed point, then each log(x + 1) * fixed point as a 16-bit integer
                arrays[kind] = np.exp(np.frombuffer(data, '<u2', offset = 8) / struct.unpack('>d', data[:8])[0]) - 1
            elif terms & {'MS:1002312', 'MS:1002313', 'MS:1002746', 'MS:1002747'}:
                # MS-Numpress linear prediction (a fixed point, two 32-bit start values, then the residuals of a linear extrapolation) and
                # positive integer compression store integers as half-byte codes: a head n (<= 8: n leading zero half-bytes, else n - 8
                # leading 0xf half-bytes), then the other half-bytes, least significant first; a zero half-byte can pad the last byte
                linear = bool(terms & {'MS:1002312', 'MS:1002746'})
                b = np.frombuffer(data, np.uint8)[16 if linear else 0:]
                half = np.stack([b >> 4, b & 15], axis = 1).ravel().tolist()
                ints, p = [], 0
                while p < len(half) and not (p == len(half) - 1 and half[p] == 0):
                    n = half[p] if half[p] <= 8 else half[p] - 8
                    x = sum(v << (4 * k) for k, v in enumerate(half[p + 1:p + 9 - n]))
                    ints.append(x | ((1 << 4 * n) - 1) << (32 - 4 * n) if half[p] > 8 else x)
                    p += 9 - n
                if linear:
                    ys = [int.from_bytes(data[i:i + 4], 'little') for i in (8, 12) if len(data) >= i + 4]
                    for x in ints:
                        ys.append(2 * ys[-1] - ys[-2] + (x - (1 << 32) if x >= 1 << 31 else x))
                    arrays[kind] = np.array(ys, dtype = float) / struct.unpack('>d', data[:8])[0]
                else:
                    arrays[kind] = np.array(ints, dtype = float)
            else:
                arrays[kind] = np.frombuffer(data, next((d for acc, d in (('MS:1000521', '<f4'), ('MS:1000523', '<f8'), ('MS:1000519', '<i4'),
                                                                        ('MS:1000522', '<i8')) if acc in terms), '<f8'))
        peaks = np.stack((arrays.get('mz', np.zeros(0)), arrays.get('i', np.zeros(0))), axis = -1)
        ms_level = int(first['MS:1000511'].get('value')) if 'MS:1000511' in first else None
        scan = el.find(f'{ns}scanList/{ns}scan')
        instrument = configs.get(scan.get('instrumentConfigurationRef') if scan is not None else None, next(iter(configs.values()), set()))
        if ms_level in centroid_levels and 'MS:1000128' in first and (first['MS:1000512'].get('value', '') if 'MS:1000512' in first else '').startswith('ITMS'):
            # msconvert writes ion-trap scans as profiles unless asked to peak-pick; Thermo's centroids of them gave GPST000017 F1 0.735 (as from the
            # .raw file) against 0.695 with the Gaussian fit below
            peaks = centroid_ion_trap(peaks[:, 0], peaks[:, 1])
        elif ms_level in centroid_levels and mobility:
            peaks = centroid_tof(peaks[:, 0], peaks[:, 1], max_peaks = TIMS_MS1_PEAKS if ms_level == 1 else None)
        elif ms_level in centroid_levels and 'MS:1000128' in first and 'MS:1000512' not in first and instrument & ION_TRAP_TERMS and 'MS:1000084' not in instrument:
            # As in read_mzxml: Bruker and Agilent ion traps resolve the isotopes of doubly charged ions, so peaks are split at valleys and only merged
            # below 0.3 m/z; on an HCT run the Gaussian fit below kept 56% of the MS2 intensity of Bruker's own line spectra within 0.1 m/z, this 94%
            peaks = centroid_ion_trap(peaks[:, 0], peaks[:, 1], min_gap = 0.3, bin_shift = False)
        elif ms_level in centroid_levels and 'MS:1000128' in first and 'MS:1000084' in instrument:
            # A TOF profile is ion counts on the digitizer grid, ragged at a peak's top and zero-suppressed between peaks, where the Gaussian fit below makes
            # several centroids of one peak and fits lone points beside a gap far over their height. As for timsTOF frames, each peak is one centroid of its
            # summed signal, as the instrument's own centroids are: EAD spectra of two isomers read so explain those of their mixtures, centroided by the
            # instrument, at a cosine of 0.996-0.999 (0.48-0.54 with the fit), the precursor as one centroid within 5 ppm (five within 11-18 ppm). Survey
            # scans keep their TIMS_MS1_PEAKS most intense centroids, as those read from the vendor's own files do
            peaks = centroid_tof(peaks[:, 0], peaks[:, 1], max_peaks = TIMS_MS1_PEAKS if ms_level == 1 else None)
        elif ms_level in centroid_levels and 'MS:1000128' in first:
            peaks = centroid_gaussian(peaks[:, 0], peaks[:, 1])
        rt = first.get('MS:1000016')
        if rt is not None:
            # The unit by name, else by its unit ontology accession (unitName is optional)
            unit = (rt.get('unitName') or {'UO:0000010': 'second', 'UO:0000028': 'millisecond', 'UO:0000032': 'hour'}.get(rt.get('unitAccession'), 'minute')).lower()
            rt = float(rt.get('value'))
            rt = rt * 60.0 if unit == 'hour' else rt / {'minute': 1, 'second': 60.0, 'millisecond': 60000.0}[unit]
        precursor = {key: conv(first[acc].get('value')) for key, acc, conv in (('mz', 'MS:1000744', float), ('charge', 'MS:1000041', int),
                                                                               ('i', 'MS:1000042', float)) if first.get(acc, {}).get('value')} if first.get('MS:1000744', {}).get('value') else None
        spectrum = {'element': el, 'ms_level': ms_level, 'rt': rt, 'peaks': peaks, 'precursor': precursor,
                    'instrument': instrument, 'ion_mobility': mobility}
        # One spectrum per ion mobility scan (native ID frame=f scan=s, from msconvert without combining them): its scans of one frame, MS level, and
        # precursor are summed once that group ends. Taken one by one, every scan of a frame was a survey scan of its own at the same retention time,
        # whose zero time step crashed the XIC smoothing (OverflowError: cannot convert float infinity to integer)
        tims = re.match(r'frame=(\d+) scan=\d+$', el.get('id', ''))
        key = (tims.group(1), ms_level, precursor and precursor.get('mz')) if tims else None
        if pending and key != pending_key:
            yield merged(pending)
            for x in pending:
                x['element'].clear()
            pending = []
        if key is None:
            yield spectrum
            el.clear()
        else:
            pending.append(spectrum)
            pending_key = key
    if pending:
        yield merged(pending)


def read_mzxml(filepath, centroid_levels = ()):
    """iterates over the scans of an .mzXML file, by scan number up to each MS1 scan (nested scans end before the MS1 scan enclosing them)\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the .mzXML file
   | centroid_levels (tuple): MS levels whose profile scans (centroided="0") are centroided as in read_mzml; default:()\n
   | Returns:
   | :-
   | Yields a dict per scan: its attributes as strings (msLevel as int, retentionTime in minutes, id as num), precursorMz (a list of the
   | precursorMz elements' attributes, their value as precursorMz, precursorCharge as int, precursorIntensity as float), m/z array,
   | intensity array, instrument (msModel and msMassAnalyzer of the scan's msInstrument, lower-case; of the first one if the scan names none), and parent (the path
   | of the file it was converted from, None if there are several)
   """
    queue, order, instruments, parents = [], itertools.count(), {}, []
    for _, el in ET.iterparse(filepath):
        tag = el.tag.rsplit('}', 1)[-1]
        if tag == 'parentFile':
            parents.append(el.get('fileName'))
        if tag == 'msInstrument':
            instruments[el.get('msInstrumentID', el.get('id'))] = ' '.join(c.get('value', '') for c in el if c.tag.rsplit('}', 1)[-1] in ('msModel', 'msMassAnalyzer')).lower()
        if tag != 'scan':
            continue
        ns = el.tag[:-4]
        scan = dict(el.attrib)
        scan['msLevel'], scan['id'] = int(scan['msLevel']), scan.get('num')
        if scan.get('retentionTime', '').startswith('P'):
            # xs:duration, e.g. PT1503.97S
            h, m, s = (float(v or 0) for v in re.search(r'P(?:\d+\.?\d*Y)?(?:\d+\.?\d*M)?(?:\d+\.?\d*D)?(?:T(?:(\d+\.?\d*)H)?(?:(\d+\.?\d*)M)?'
                                                        r'(?:(\d+\.?\d*)S)?)?', scan['retentionTime']).groups())
            scan['retentionTime'] = m + h * 60.0 + s / 60.0
        elif 'retentionTime' in scan:
            scan['retentionTime'] = float(scan['retentionTime'])
        elif centroid_levels:
            # (as for MGF spectra without RTINSECONDS; MALDI spectra, which have none, are read without centroid_levels: untimed_export)
            raise ValueError(f"{os.path.basename(filepath)} has no retentionTime for scan {scan.get('num')}; CandyCrunch needs the retention times of a chromatography run")
        scan['precursorMz'] = []
        for p in el.findall(f'{ns}precursorMz'):
            prec = dict(p.attrib)
            prec.update({k: conv(prec[k]) if prec[k] else None for k, conv in (('precursorCharge', int), ('precursorIntensity', float)) if k in prec})
            prec['precursorMz'] = float(p.text)
            scan['precursorMz'].append(prec)
        peaks = next(iter(el.findall(f'{ns}peaks')), ET.Element('peaks'))
        data = base64.b64decode(peaks.text or '')
        if data and peaks.get('compressionType') == 'zlib':
            data = zlib.decompress(data)
        precision = 'f4' if peaks.get('precision', '32') == '32' else 'f8'
        values = np.frombuffer(data, ('>' if peaks.get('byteOrder', 'network') in ('network', 'big') else '<') + precision).astype(precision)
        scan['m/z array'], scan['intensity array'] = values[0::2], values[1::2]
        scan['instrument'] = instruments.get(scan.get('msInstrumentID'), next(iter(instruments.values()), ''))
        scan['parent'] = parents[0] if len(parents) == 1 else None
        # Profile scans (e.g., Bruker ion-trap files converted by msconvert) are centroided like those of mzML files
        if scan['msLevel'] in centroid_levels and scan.get('centroided') == '0' and len(values):
            if str(scan.get('filterLine', '')).startswith('ITMS'):
                cents = centroid_ion_trap(values[0::2], values[1::2])
            # Other ion traps (Bruker HCT, amaZon) resolve the isotopes of doubly charged ions, and the Gaussian fit split their noisy peak tops into
            # centroids 0.1-0.2 m/z apart (1040.39 and 1040.58 for one peak), so peaks are split at valleys as for Thermo, but only merged below 0.3 m/z
            elif 'filterLine' not in scan and 'ion trap' in scan['instrument']:
                cents = centroid_ion_trap(values[0::2], values[1::2], min_gap = 0.3, bin_shift = False)
            # (a TOF profile as in read_mzml)
            elif 'tof' in scan['instrument'] or 'time-of-flight' in scan['instrument']:
                cents = centroid_tof(values[0::2], values[1::2], max_peaks = TIMS_MS1_PEAKS if scan['msLevel'] == 1 else None)
            else:
                cents = centroid_gaussian(values[0::2], values[1::2])
            scan['m/z array'], scan['intensity array'] = cents[:, 0], cents[:, 1]
        el.clear()
        heapq.heappush(queue, (int(scan['num']), next(order), scan))
        if scan['msLevel'] == 1:
            while queue[0][0] < int(scan['num']):
                yield heapq.heappop(queue)[2]
    while queue:
        yield heapq.heappop(queue)[2]


def untimed_export(filepath):
    """whether an .mzML or .mzXML file holds MALDI spectra, i.e., has no time axis\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the .mzML or .mzXML file\n
   | Returns:
   | :-
   | Returns True if its first two spectra have no time or time 0, unless its source is an electrospray one; two spectra at time 0 also need a source or
   | an instrument named as a MALDI one
   """
    times, source = [], ''
    with open(filepath, 'rb') as f:
        for _, el in ET.iterparse(f):
            tag = el.tag.rsplit('}', 1)[-1]
            if tag in ('msModel', 'msIonisation', 'parentFile') or tag == 'cvParam' and not times:
                source += f" {el.get('value', '')} {el.get('name', '')} {el.get('fileName', '')}".lower()
            # (an mzML spectrum also has a scan element, without a level)
            if tag == 'spectrum' or el.get('msLevel'):
                time = el.get('retentionTime') if tag != 'spectrum' else next((cv.get('value') for cv in el.iter() if cv.get('accession') == 'MS:1000016'), None)
                times.append(None if time is None else float(re.sub(r'^PT([\d.]+)S$', r'\1', time)) if re.match(r'(PT)?[\d.]+S?$', time) else 1.0)
                if len(times) == 2:
                    break
    if not times or any(times) or re.search(r'electrospray|nanospray|\b[en]si\b', source):
        return False
    return len(times) == 1 or times == [None, None] or bool(re.search(r'maldi|laser desorption|flex|\.lift', source))


def read_flex(folder):
    """iterates over the spectra of a Bruker flex series MALDI-TOF folder (autoflex, ultraflex, rapifleX), each a folder holding a fid beside its acqus\n
   | Arguments:
   | :-
   | folder (string): absolute path to the folder of one spectrum (e.g., 1SRef) or to any folder above it, such as a sample's\n
   | Returns:
   | :-
   | Yields a dict per spectrum, in the order of their paths: name (its path below the folder), ms_level (2 for a LIFT fragment spectrum, else 1), precursor
   | (its m/z; None for MS spectra), polarity ('+', '-', or None if not stated), m/z array, and intensity array (the profile as recorded)
   """
    paths = sorted((os.path.join(d, 'fid') for d, _, files in os.walk(folder) if {'fid', 'acqus'} <= set(files)), key = lambda p: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', p)])
    for path in paths:
        with open(os.path.join(os.path.dirname(path), 'acqus'), encoding = 'latin-1') as f:
            params = dict(re.findall(r'##\$?([^=\n]+)=\s*(.*?)\s*(?=\n##|\Z)', f.read(), re.S))
        ints = np.fromfile(path, '>i4' if params.get('BYTORDA') == '1' else '<i4').astype(np.float64)
        # The flight time (ns) of an ion is a polynomial of s = sqrt(m/z), which holds the calibration's constants. MS spectra: t = c0 + sqrt(1e12 / ML1) s + c2 s^2, to
        # which later instruments add c3 s^3 and a shift of m/z. LIFT spectra: a polynomial of degree 6 made for the precursor, which its tangents continue
        # outside its range of s. Both give the m/z of the vendor's own peak lists to its last digit
        cal, lift, low, high, shift = params.get('NTBCal', ''), None, 0.0, np.inf, 0.0
        if 'CLift2CalibrationConstants' in cal:
            # The precursor's polynomial (number of coefficients, the coefficients, its m/z, and its range of s) follows the m/z and its offset in time, among
            # those of the instrument's reference masses
            blocks = [b.split() for b in cal.split('CLift2CalibrationConstants')[1].split('V1.0CCalibPolynomial V1.0VectorDouble')]
            lift = next(([float(x) for x in blocks[0][1:3] + before[-2:-1] + own[1:8] + own[9:11]] for before, own in zip(blocks, blocks[1:]) if own[0] == '7' and own[8] == before[-1]), None)
        if lift:
            start, step, coefs, (low, high) = lift[0], lift[1], [lift[2] + lift[3]] + lift[4:10], lift[10:]
        elif 'Lift' in cal or '.LIFT' in path:
            raise ValueError(f"{path} is a LIFT spectrum without the calibration of its precursor; export it from flexAnalysis as mzXML")
        else:
            # (older files give only the constants, without the calibrator's own line)
            tof = re.search(r'CTOF(2?)CalibrationConstants([-+.\deE\s]+)', cal)
            if not tof and not {'DELAY', 'DW', 'ML2', 'ML1', 'ML3'} <= set(params):
                raise ValueError(f"{path} is no MALDI-TOF spectrum: its acqus file, such as that of an NMR spectrum, has no calibration of flight times")
            values = [float(x) for x in tof.group(2).split()] if tof else [float(params[k]) for k in ('DELAY', 'DW', 'ML2', 'ML1', 'ML3')]
            later = bool(tof and tof.group(1))
            start, step, coefs = values[0], values[1], [values[2], np.sqrt(1e12 / values[3])] + values[4:6 if later else 5]
            shift = values[6] if later else 0.0
        times = start + step * np.arange(len(ints))
        poly = np.polynomial.Polynomial(coefs)
        slope, s = poly.deriv(), (times - coefs[0]) / coefs[1]
        for _ in range(8):
            inside = np.clip(s, low, high)
            s = s - (poly(inside) - times) / slope(inside) - (s - inside)
        mzs = s * s - shift
        kept = (s > 0) & (mzs > 0)
        yield {'name': os.path.relpath(os.path.dirname(path), folder).replace(os.sep, '/').strip('.'), 'ms_level': 2 if lift else 1, 'precursor': float(params['Parent']) if lift else None,
               'polarity': {'1': '+', '0': '-'}.get(params.get('POLARI')), 'm/z array': mzs[kept], 'intensity array': ints[kept]}


def read_t2d(filepath):
    """reads the spectrum of a SCIEX (Applied Biosystems) TOF/TOF .t2d file (4700, 4800, 5800)\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the .t2d file\n
   | Returns:
   | :-
   | Returns its spectrum as read_flex yields them, with an empty name (the file does not state its polarity)
   """
    with open(filepath, 'rb') as f:
        data = f.read()
    # The header holds the number of points and the size of the packed intensities, the flight time (ns) of the first point and the step to the next, and
    # the calibration: time offset, slope, a term of second order, and the precursor m/z (0 in an MS spectrum)
    if data[:8] != b'\xf1\xb6\xa4\x00\x34\x12\x5a\xa5' or len(data) < 0x1e4 or len(data) < 0x1e4 + struct.unpack_from('<I', data, 0xcc)[0]:
        raise ValueError(f"{os.path.basename(filepath)} is not a .t2d file of a SCIEX TOF/TOF instrument, or it was cut short while being copied or downloaded")
    n, size, start, step = struct.unpack_from('<2I2d', data, 0xc8)
    offset, slope, second, precursor = struct.unpack_from('<4d', data, 0x10c)
    ints = np.frombuffer(zlib.decompress(data[0x1e4:0x1e4 + size]), '<f4', count = n).astype(np.float64)
    # (t - offset) sqrt(slope) = s - bend s^2 with s = sqrt(m/z). The bend of an MS/MS spectrum goes with 1 / sqrt(precursor), as fragments enter the second source at
    # their precursor's speed; without it, fragments read 1-3% low, and the peaks of an MS spectrum drift by 100 ppm between m/z 700 and 1700
    s = (start + step * np.arange(n) - offset) * np.sqrt(slope)
    bend = second / np.sqrt(precursor) if precursor else second
    s = 2 * s / (1 + np.sqrt(np.maximum(1 - 4 * bend * s, 0)))
    return {'name': '', 'ms_level': 2 if precursor else 1, 'precursor': precursor or None, 'polarity': None, 'm/z array': s[s > 0] ** 2, 'intensity array': ints[s > 0]}


def read_spectrum_text(filepath):
    """iterates over the spectra of a text file of m/z and intensities (.txt, .xy, .csv, .tsv), as MALDI software exports them\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the text file: m/z in the first column and the intensities of a spectrum in each column after it, separated by
   |                    tabs, semicolons, commas, or spaces, with any lines above the numbers; or a peak list that names its columns (e.g., flexAnalysis' m/z,
   |                    time, Intens., SN), of which the first one named as intensities, else as areas or heights, is read against that named m/z or mass\n
   | Returns:
   | :-
   | Yields its spectra as read_flex yields them (MS spectra of unknown polarity), named by the lines above their columns
   """
    import io
    import pandas as pd
    with open(filepath, 'rb') as f:
        raw = f.read()
    try:
        text = raw.decode('utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig')
    except UnicodeDecodeError:
        text = raw.decode('latin-1')
    lines, number = text.split('\n', 200)[:200], re.compile(r'[-+]?(?:\d+(?:[.,]\d+|\.)?|\.\d+)(?:[eE][-+]?\d+)?$')

    def cells(line, sep):
        return [c.strip().strip('"') for c in line.strip('\r\n').split(sep)]

    # The first line of numbers and its separator (a comma last but spaces, as it is also a decimal mark: 1257,42 113)
    first, sep = next(((k, sep) for k, line in enumerate(lines) for sep in ('\t', ';', ',', None) if len(c := cells(line, sep)) > 1 and c[0] and any(c[1:]) and
                       all(number.match(x) for x in c if x)), (None, None))
    if first is None:
        raise ValueError(f"{os.path.basename(filepath)} holds no columns of m/z and intensities; CandyCrunch reads text files of spectra, not result tables")
    row = cells(lines[first], sep)
    table = pd.read_csv(io.StringIO(text), sep = sep or r'\s+', header = None, skiprows = first, names = range(len(row)), index_col = False, on_bad_lines = 'skip', skip_blank_lines = False,
                        decimal = ',' if sep != ',' and any(',' in x and number.match(x) for line in lines[first:] for x in cells(line, sep)) else '.').apply(pd.to_numeric, errors = 'coerce')
    # (a comment starts with #, but # can also name the column that numbers the peaks before their m/z)
    heads = [h for h in (cells(line, sep) for line in lines[:first]) if len(h) > 1 and (not h[0].startswith('#') or sep and h[0] == '#')]
    # (the names can go on after the last number, as those of an empty last column do; words with spaces between them name columns only if they are no more)
    titles = dict(enumerate(heads[-1])) if heads and (sep or len(heads[-1]) <= len(row)) else {}
    mz = next((k for k in table.columns if re.match(r'(?i)(centroid |observed )?(m/z|mass)\b', titles.get(k, ''))), 0)
    table = table[table[mz] > 0].dropna(axis = 1, how = 'all')
    values = [k for k in table.columns if k != mz]
    # The columns named as intensities, else as areas or heights: a peak list has one beside its times, S/N, or resolutions, a table of spectra has nothing else
    named = next((n for pattern in (r'(?i)(abs\.? ?)?int(ens|\b)|abundance', r'(?i)area\b', r'(?i)height\b') if (n := [k for k in values if re.match(pattern, titles.get(k, ''))])), [])
    # (the same intensities in percent are no other spectrum)
    named = [k for k in named if not re.search(r'(?i)%|\brel', titles[k])] or named
    unit = re.compile(r'(?i)((abs\.? ?)?int(ens\w*)?\.?|abundance|area|height)$')
    for k in values if len(named) == len(values) else named[:1] or values:
        peaks = table[[mz, k]].dropna().to_numpy(float)
        peaks = peaks[np.argsort(peaks[:, 0], kind = 'stable')]
        yield {'name': ' '.join(h[k] for h in heads if k < len(h) and h[k] and not unit.match(h[k])), 'ms_level': 1, 'precursor': None, 'polarity': None,
               'm/z array': peaks[:, 0], 'intensity array': peaks[:, 1]}


# mzData terms by their PSI accession; a term a writer gives by name alone is read by its name in lower case
MZDATA_TERMS = {'PSI:1000037': 'polarity', 'PSI:1000038': 'timeinminutes', 'PSI:1000039': 'timeinseconds', 'PSI:1000040': 'masstochargeratio',
                'PSI:1000041': 'chargestate', 'PSI:1000042': 'intensity', 'PSI:1000044': 'method', 'PSI:1000045': 'collisionenergy'}


def read_mzdata(filepath, centroid_levels = ()):
    """iterates over the spectra of an mzData file (PSI's XML format before mzML, which Agilent MassHunter's MzDataExport writes, e.g., as run.mzdata.xml)\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the mzData file
   | centroid_levels (tuple): MS levels whose profile spectra (spectrumType continuous) are centroided (ion-trap scans at valleys, as Bruker and Agilent
   |                          ion-trap scans in read_mzml, others by a 3-point Gaussian fit at each local maximum); default:()\n
   | Returns:
   | :-
   | Yields a dict per spectrum: id (the spectrum's id, a string), ms_level (int or None), rt (minutes; None if absent), polarity ('+', '-' or None), peaks
   | ((n, 2) array of m/z and intensity), precursor (mz, and if given charge and intensity i, of the first precursor, with ref, the id of the spectrum it
   | was selected in; None if there is none), activation (its method term, e.g., 'CID'; None if absent), collision_energy (float or None), and instrument
   | (the names and values of the file's analyzer terms in lower-case letters only, e.g., 'analyzertypequadrupoletimeofflight')
   """

    def terms(node):
        return {MZDATA_TERMS.get(p.get('accession')) or (p.get('name') or '').lower(): p.get('value') for p in (node.iter() if node is not None else ())
                if p.tag.rsplit('}', 1)[-1] in ('cvParam', 'userParam')}

    instrument = ''
    for _, el in ET.iterparse(filepath):
        tag = el.tag.rsplit('}', 1)[-1]
        if tag == 'analyzer':
            # The file's one instrument names its analyzers in words (QuadrupoleTimeOfFlight, IonTrap, ...), before the spectra
            instrument += re.sub('[^a-z]', '', ''.join((p.get('name') or '') + (p.get('value') or '') for p in el.iter()).lower())
        if tag != 'spectrum':
            continue
        ns = el.tag[:-len(tag)]
        settings = el.find(f'{ns}spectrumDesc/{ns}spectrumSettings')
        scan = settings.find(f'{ns}spectrumInstrument') if settings is not None else None
        params = terms(scan)
        precursor_el = el.find(f'{ns}spectrumDesc/{ns}precursorList/{ns}precursor')
        selected = terms(precursor_el)
        arrays = []
        for kind in ('mzArrayBinary', 'intenArrayBinary'):
            # Base64 of 32- or 64-bit floats in either byte order; mzData has no compression
            data = el.find(f'{ns}{kind}/{ns}data')
            text = data.text if data is not None else None
            arrays.append(np.frombuffer(base64.b64decode(text), ('>' if data.get('endian') == 'big' else '<') + ('f4' if data.get('precision') == '32' else 'f8'))
                          if text and text.strip() else np.zeros(0))
        peaks = np.stack(arrays, axis = -1)
        ms_level = int(scan.get('msLevel')) if scan is not None and scan.get('msLevel') else None
        acquisition = settings.find(f'{ns}acqSpecification') if settings is not None else None
        if ms_level in centroid_levels and len(peaks) and acquisition is not None and acquisition.get('spectrumType') == 'continuous':
            peaks = (centroid_ion_trap(peaks[:, 0], peaks[:, 1], min_gap = 0.3, bin_shift = False) if 'trap' in instrument and 'orbitrap' not in instrument else
                     centroid_gaussian(peaks[:, 0], peaks[:, 1]))
        rt = float(params['timeinminutes']) if params.get('timeinminutes') else float(params['timeinseconds']) / 60 if params.get('timeinseconds') else None
        precursor = {key: conv(selected[term]) for key, term, conv in (('mz', 'masstochargeratio', float), ('charge', 'chargestate', lambda x: int(float(x))),
                                                                        ('i', 'intensity', float)) if selected.get(term)} if selected.get('masstochargeratio') else None
        if precursor:
            precursor['ref'] = precursor_el.get('spectrumRef')
        yield {'id': el.get('id'), 'ms_level': ms_level, 'rt': rt, 'polarity': {'p': '+', '+': '+', 'n': '-', '-': '-'}.get((params.get('polarity') or ' ')[0].lower()),
               'peaks': peaks, 'precursor': precursor, 'activation': selected.get('method'),
               'collision_energy': float(selected['collisionenergy']) if selected.get('collisionenergy') else None, 'instrument': instrument}
        el.clear()


def read_mgf(filepath):
    """iterates over the spectra of an .mgf file\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the .mgf file\n
   | Returns:
   | :-
   | Yields a dict per spectrum: params (lower-case keys, including those before the first spectrum; pepmass as an (m/z, intensity or None)
   | tuple, charge as a list of ints, rtinseconds as float, also from RTINMINUTES or a retention time in the title, then with rt_from_title True
   | if from the title), m/z array and intensity array
   """
    header, params, started = {}, None, False
    # utf-8-sig drops a byte order mark, which hid the first BEGIN IONS (its params then became the defaults of every other spectrum)
    with open(filepath, encoding = 'utf-8-sig', errors = 'replace') as f:
        for line in f:
            sline = line.strip()
            if sline == 'BEGIN IONS':
                params, mzs, ints, started = dict(header), [], [], True
            elif params is None:
                if not started and len(parts := line.split('=')) == 2:
                    header[parts[0].strip().lower()] = parts[1].strip()
            elif sline == 'END IONS':
                if 'pepmass' in params:
                    pepmass = params['pepmass'].split()
                    params['pepmass'] = tuple(float(v) for v in pepmass[:2]) + (None,) * (2 - len(pepmass[:2]))
                    if len(pepmass) == 3:
                        params['charge'] = pepmass[2]
                if isinstance(params.get('charge'), str):
                    # e.g., 2+, 3+ and 4+; their sign is the ion mode if every charge carries the same one (a bare number tells neither)
                    charges = [c for c in re.split(r',\s*|\s*and\s*', params['charge'].strip()) if c.strip('+-').isdigit()]
                    params['polarity'] = charges[0][-1] if charges and charges[0][-1] in '+-' and all(c[-1] == charges[0][-1] for c in charges) else None
                    params['charge'] = [int(c[-1] + c[:-1]) if c[-1:] in ('+', '-') else int(c) for c in charges]
                if 'rtinseconds' in params:
                    # A retention time, or ranges and lists of them (e.g., 600.5-612.5): the middle of their span
                    rts = [float(v) for v in re.findall(r'\d*\.?\d+(?:[eE][-+]?\d+)?', params['rtinseconds'])]
                    if rts:
                        params['rtinseconds'] = (min(rts) + max(rts)) / 2
                    else:
                        del params['rtinseconds']
                if 'rtinseconds' not in params:
                    # Writers without RTINSECONDS: RTINMINUTES (MS-DIAL, MZmine 2), else Mascot Distiller's 'Elution from: 28.63 to 28.64' or the last time in
                    # minutes in the title (Bruker DataAnalysis: 'Cmpd 12, +MSn(864.89), 28.63 min'; SCIEX: 'Elution: 28.63 min'); rt_from_title marks those
                    title = params.get('title', '')
                    span = re.search(r'(?i)elution from:\s*(\d*\.?\d+)\s*to\s*(\d*\.?\d+)', title)
                    rts = ([float(v) for v in re.findall(r'\d*\.?\d+(?:[eE][-+]?\d+)?', params['rtinminutes'])] if 'rtinminutes' in params else
                           [float(v) for v in span.groups()] if span else [float(v) for v in re.findall(r'(?i)(\d*\.?\d+)\s*min(?:s|utes?)?\b', title)[-1:]])
                    if rts:
                        params['rtinseconds'], params['rt_from_title'] = (min(rts) + max(rts)) / 2 * 60, 'rtinminutes' not in params
                yield {'params': params, 'm/z array': np.array(mzs), 'intensity array': np.array(ints)}
                params = None
            elif not sline or sline[0] in '#;!/':
                continue
            elif '=' in sline:
                key, value = sline.split('=', 1)
                params[key.strip().lower()] = value.strip()
            elif len(parts := sline.split()) > 1 and np.isfinite(intensity := float(parts[1])):
                # (a peak whose intensity is nan or inf, as some writers give a peak without one, is no peak: binned, it made the spectrum NaN)
                mzs.append(float(parts[0]))
                ints.append(intensity)


def read_raw_scan_table(filepath):
    """reads the scan table of a Thermo .raw file (format versions 57 to 66, i.e. Xcalibur 2.0 and later) from its scan index, scan events and trailer\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the .raw file\n
   | Returns:
   | :-
   | Returns the scan table as a list per column, one entry per scan: scan, ms_level, polarity, scan_mode, analyzer, filter_string (isolation m/z,
   | activation and energy of each stage, e.g., 1022.4700@etd50.00), precursor_mz, charge, isolation_width, master_scan, retention_time, scan_range
   | ((lowest, highest) m/z of its scan windows; an ion-trap MS2's lower limit is its low-mass cutoff), packet (the file offset of the scan's data
   | packet, for read_raw_packet), and RealEnergy (the trailer's HCD Energy of MSn scans: a float, or text such as 30.00,42.00,72.00 for stepped energies)
   """
    # A copy cut short or left zero-filled (an interrupted download), or a file saved before its acquisition ended, gets its own message instead of reading
    # as an old format version or SRM file
    incomplete = (f"{filepath} is a damaged or incomplete Thermo .raw file (e.g. an interrupted download or acquisition); download or copy it again, and if "
                  f"the source's copy is the same, the file itself is incomplete.")
    with open(filepath, 'rb') as f:
        head = f.read(1356)
        file_size = f.seek(0, 2)
        version = int.from_bytes(head[36:40], 'little')
        if head[2:18] != 'Finnigan'.encode('utf-16-le'):
            raise ValueError(incomplete)
        if version < 57:
            raise ValueError(f"{filepath} is not a Thermo .raw file of Xcalibur 2.0 or later (format version {version}); convert it to mzML with "
                             f"ThermoRawFileParser or msconvert first.")
        wide = version >= 64
        # Skips the sequence row (64 bytes, then 16 strings, a u32 and, from version 60, 15 more strings) and the autosampler info (24 bytes, a
        # string), each string being a u32 count of UTF-16 characters followed by them
        f.seek(1420)
        for size in [None] * 16 + [4] + [None] * (15 if version >= 60 else 0) + [24, None]:
            f.seek(size or 2 * int.from_bytes(f.read(4), 'little'), 1)
        # The file info lists the run header of each controller (MS, UV, pump, ...) from byte 824 as u64 every 16 bytes, before version 64 from byte 44
        # as u32 every 12 bytes; the MS controller is the one with scan events
        info = f.read(824 if wide else 44)
        stride, width = (16, 8) if wide else (12, 4)
        addrs = f.read(stride * max(int.from_bytes(info[28:32], 'little'), 2))
        for a in range(0, len(addrs), stride):
            addr = int.from_bytes(addrs[a:a + width], 'little')
            f.seek(addr)
            run_header = f.read(7464)
            if addr and len(run_header) == 7464 and int.from_bytes(run_header[7376:7380], 'little'):
                break
        else:
            raise ValueError(incomplete if any(int.from_bytes(addrs[a:a + width], 'little') >= file_size for a in range(0, len(addrs), stride)) else
                             f"{filepath} holds no scan events (e.g., SRM data of a triple quadrupole), which CandyCrunch cannot use.")
        first, last, _, n_errors = struct.unpack_from('<4I', run_header, 8)
        if wide:
            index_addr, data_addr, _, error_addr, _, trailer_addr, params_addr = struct.unpack_from('<7Q', run_header, 7408)
        else:
            (index_addr, data_addr, _, error_addr), (trailer_addr, params_addr) = struct.unpack_from('<4I', run_header, 28), struct.unpack_from('<2I', run_header, 7368)
        n_scans = last - first + 1
        if params_addr >= file_size:
            raise ValueError(incomplete)
        # Scan index: 72 bytes per scan (88 from version 66) with the retention time (minutes) at byte 24 and the packet offset at 0 (u32), from
        # version 64 at 72 (u64)
        f.seek(index_addr)
        index = np.frombuffer(f.read((88 if version >= 66 else 80 if wide else 72) * n_scans),
                              {'names': ['offset', 'rt'], 'formats': ['<u8' if wide else '<u4', '<f8'], 'offsets': [72 if wide else 0, 24],
                               'itemsize': 88 if version >= 66 else 80 if wide else 72})
        f.seek(trailer_addr + 4)
        stream = f.read(params_addr - trailer_addr - 4)
        # The trailer extra header (a u32 field count, then per field a u32 type, a u32 length and its label) follows the error log and the method's
        # scan event templates; its records, one per scan, start at params_addr
        f.seek(error_addr + 4 * wide)
        for _ in range(n_errors):
            f.seek(4, 1)
            f.seek(2 * int.from_bytes(f.read(4), 'little'), 1)
        region = f.read(1 << 20)
        trailer, end = {}, region.find('Charge State:'.encode('utf-16-le'))
        for pos in range(0, max(end, 0), 2):
            n, fields, p = int.from_bytes(region[pos:pos + 4], 'little'), [], pos + 4
            while 2 <= n <= 500 and len(fields) < n and p + 12 <= len(region):
                kind, length, chars = struct.unpack_from('<3I', region, p)
                if kind > 13 or chars > 200:
                    break
                fields.append((kind, length, region[p + 12:p + 12 + 2 * chars].decode('utf-16-le', 'replace').split('\x00')[0]))
                p += 12 + 2 * chars
            sizes = [np.dtype(RAW_FIELD_TYPES[kind]).itemsize if kind in RAW_FIELD_TYPES else length * (1 + (kind == 13)) for kind, length, _ in fields]
            if len(fields) == n and 'Charge State:' in [label for _, _, label in fields] and n_scans * sum(sizes) <= f.seek(0, 2) - params_addr:
                # First field of each label, as the instrument's software reads them
                columns = {label: (RAW_FIELD_TYPES[kind], int(o)) for (kind, _, label), o in reversed(list(zip(fields, np.cumsum([0] + sizes))))
                           if label in RAW_TRAILER_FIELDS and kind in RAW_FIELD_TYPES}
                record_size = sum(sizes)
                f.seek(params_addr)
                raw_records = f.read(n_scans * record_size)
                records = np.frombuffer(raw_records, {'names': list(columns), 'formats': [t for t, _ in columns.values()],
                                                                        'offsets': [o for _, o in columns.values()], 'itemsize': sum(sizes)})
                trailer = {label: records[label].tolist() for label in columns}
                # HCD Energy: is text on newer orbitraps (kind 12 one byte per character, 13 UTF-16), e.g., 30.00,42.00,72.00 for stepped energies, and a
                # float on older ones, which the records above read
                energy_idx = next((i for i, (_, _, label) in enumerate(fields) if label == 'HCD Energy:'), None)
                if energy_idx is not None and fields[energy_idx][0] in (12, 13):
                    energy_offset, energy_size = sum(sizes[:energy_idx]), sizes[energy_idx]
                    trailer['HCD Energy:'] = [raw_records[i * record_size + energy_offset:i * record_size + energy_offset + energy_size].decode(
                        'utf-16-le' if fields[energy_idx][0] == 13 else 'latin-1', 'replace').split('\x00')[0].strip() or None for i in range(n_scans)]
                break
    # Scan events, one per scan, are self-describing: a preamble (120 bytes in version 62, 128 in 63 and 64, 136 from 66) with polarity at byte 4,
    # profile mode at 5, MS level at 6 and analyzer at 40, then counted reactions (isolation m/z, isolation width and energy as doubles, then the
    # activation in bits 1 and up of a u32; 32 bytes, 56 from version 66), counted scan windows (16 bytes) and counted calibration coefficients (8 bytes),
    # then a few u32 (2 before version 66, then 3, 5 in newer Q Exactive firmware), so the layout is the one that walks exactly over the stream
    preamble, reaction = {57: 80, 60: 80, 62: 120, 63: 128, 64: 128}.get(version, 136), 56 if version >= 66 else 32
    for tail in (12, 20, 8, 4, 16, 24, 28):
        starts, pos = [], 0
        while pos + preamble + 4 <= len(stream) and len(starts) < n_scans:
            starts.append(pos)
            pos += preamble + 4 + reaction * int.from_bytes(stream[pos + preamble:pos + preamble + 4], 'little')
            pos += 4 + 16 * int.from_bytes(stream[pos:pos + 4], 'little')
            pos += 4 + 8 * int.from_bytes(stream[pos:pos + 4], 'little') + tail
        if pos == len(stream) and len(starts) == n_scans:
            break
    else:
        raise ValueError(f"{filepath} stores its scan events in a layout CandyCrunch does not know; convert it to mzML with ThermoRawFileParser or "
                         f"msconvert first.")
    table = {key: [] for key in ['scan', 'ms_level', 'polarity', 'scan_mode', 'analyzer', 'filter_string', 'precursor_mz', 'charge',
                                 'isolation_width', 'master_scan', 'retention_time', 'scan_range', 'packet', 'RealEnergy']}
    for i, s in enumerate(starts):
        level = max(stream[s + 6], 1)
        # MS1 events of some orbitraps carry their scan range as a reaction
        reactions = [struct.unpack_from('<3dI', stream, s + preamble + 4 + reaction * k)
                     for k in range(int.from_bytes(stream[s + preamble:s + preamble + 4], 'little'))] if level > 1 else []
        mono, charge, ms2_width, msn_width, master, real_energy = (trailer[label][i] if label in trailer and level > 1 else None for label in RAW_TRAILER_FIELDS)
        table['scan'].append(first + i)
        table['ms_level'].append(level)
        table['polarity'].append({0: '-', 1: '+'}.get(stream[s + 4]))
        table['scan_mode'].append({0: 'centroid', 1: 'profile'}.get(stream[s + 5]))
        table['analyzer'].append({0: 'ITMS', 1: 'TQMS', 2: 'SQMS', 3: 'TOFMS', 4: 'FTMS', 5: 'Sector', 7: 'ASTMS'}.get(stream[s + 40]))
        # A supplemental activation (EThcD, ETciD) is a further reaction without an m/z of its own or with the stage's m/z
        stages = []
        for mz, _, energy, code in reactions:
            if stages and (mz <= 0 or mz == stages[-1][0]):
                stages[-1][1] += f"@{RAW_ACTIVATIONS.get((code >> 1) & 0x7FF, 'cid')}{energy:.2f}"
            elif mz > 0:
                stages.append([mz, f"@{RAW_ACTIVATIONS.get((code >> 1) & 0x7FF, 'cid')}{energy:.2f}"])
        table['filter_string'].append(' '.join(f'{mz:.4f}{activations}' for mz, activations in stages))
        # The instrument's monoisotopic m/z where it determined one (else 0), otherwise the isolation m/z of the last stage
        table['precursor_mz'].append(mono if mono and mono > 0 else reactions[-1][0] if reactions else None)
        table['charge'].append(int(charge) if charge and charge > 0 else None)
        # Without one in the trailer (LTQ, Velos) the stage's reaction gives it, which equals the trailer's where both exist
        table['isolation_width'].append(ms2_width or msn_width or (reactions[-1][1] if reactions else None))
        table['master_scan'].append(master)
        table['retention_time'].append(float(index['rt'][i]))
        table['RealEnergy'].append(real_energy)
        # The scan windows (two doubles each) after the reactions
        w = s + preamble + 4 + reaction * int.from_bytes(stream[s + preamble:s + preamble + 4], 'little')
        windows = [struct.unpack_from('<2d', stream, w + 4 + 16 * k) for k in range(int.from_bytes(stream[w:w + 4], 'little'))]
        table['scan_range'].append((min(lo for lo, _ in windows), max(hi for _, hi in windows)) if windows else None)
        table['packet'].append(data_addr + int(index['offset'][i]))
    return table


def read_raw_packet(f, address, drop_flagged = False):
    """reads the data packet of one scan of a Thermo .raw file\n
   | Arguments:
   | :-
   | f (file): the .raw file, opened in binary mode
   | address (int): file offset of the scan's data packet (the scan table's packet)
   | drop_flagged (bool): whether to leave out the orbitrap centroids that Thermo's centroid stream leaves out (flag 0x10: FT side lobes and ghosts); default:False\n
   | Returns:
   | :-
   | Returns m/z (float64) and intensity of the scan's centroids (float32), or if it has none, of its profile points (float64) as stored (one bin
   | below the axis of Thermo's own export; orbitrap profiles are in frequency), and whether these are profile points
   """
    # 40-byte header (number of scan segments, then the sizes of the profile and the centroid list in 4-byte words and the layout flags), 8 bytes
    # (m/z range) per further segment, the profile, then the centroid list: its length, then float32 m/z (double with layout flag 0x10000) and
    # float32 intensity per centroid; orbitrap centroids are followed by one descriptor per centroid (u16 index, u8 flags, u8 charge)
    f.seek(address)
    n_segments, profile_size, peaks_size, layout = struct.unpack_from('<4I', f.read(40))
    profile_addr = f.seek(8 * max(n_segments - 1, 0), 1)
    if peaks_size:
        f.seek(4 * profile_size, 1)
        n = int.from_bytes(f.read(4), 'little')
        peaks = np.frombuffer(f.read(n * (12 if layout & 0x10000 else 8)), [('mz', '<f8' if layout & 0x10000 else '<f4'), ('int', '<f4')])
        if n and drop_flagged:
            # Ion-trap centroids have no descriptors, which the index check tells
            descriptors = f.read(4 * n)
            descriptors = np.frombuffer(descriptors[:len(descriptors) // 4 * 4], '<u4')
            keep = (descriptors & 0x100000) == 0 if len(descriptors) == n and np.array_equal(descriptors & 0xFFFF, np.arange(n) & 0xFFFF) else slice(None)
            return peaks['mz'][keep].astype(np.float64), peaks['int'][keep].copy(), False
        if n:
            return peaks['mz'].astype(np.float64), peaks['int'].copy(), False
    # Profile: first value and step of the bin axis (doubles), the number of chunks, then per chunk its first bin and number of bins (u32), a
    # float32 m/z offset if the layout has one, and its intensities (float32)
    f.seek(profile_addr)
    prof = f.read(4 * profile_size)
    if len(prof) < 24:
        return np.zeros(0), np.zeros(0), False
    (first_value, step), fudge, pos, mzs, ints = struct.unpack_from('<2d', prof), layout & 0xFF > 0, 24, [np.zeros(0)], [np.zeros(0)]
    for _ in range(int.from_bytes(prof[16:20], 'little')):
        first_bin, n = struct.unpack_from('<2I', prof, pos)
        mzs.append(first_value + np.arange(first_bin, first_bin + n) * step + (np.frombuffer(prof, '<f4', 1, pos + 8)[0] if fudge else 0))
        ints.append(np.frombuffer(prof, '<f4', n, pos + 8 + 4 * fudge))
        pos += 8 + 4 * fudge + 4 * n
    return np.concatenate(mzs), np.concatenate(ints), True


# Agilent MassHunter scan index (AcqData/MSScan.bin): one 284-byte record per scan with the fields of the folder's MSScan.xsd in its order (ScanID,
# ScanMethodID, TimeSegmentID, ScanTime in min, MSLevel, ScanType, TIC, base peak m/z and value, CalibrationID, CycleNumber, IonMode, IonPolarity (0 positive,
# 1 negative), Fragmentor, CollisionEnergy, MzOfInterest, AbundanceLimit, SamplingPeriod, Threshold, ChargeState, then ChromScaleFactor as 4 bytes, not the
# schema's 8, MassCalOffset, ...), ending in a profile and a centroid SpectrumParamValues block (format ID 1 and 2: offset into MSProfile.bin / MSPeak.bin,
# byte and point count, x and y range, noise); of them the fields read here and CalibrationID (DefaultMassCal.xml's DefaultCalibrationID). Scans of a time
# segment stored as centroids only list their centroid block first and an empty profile block second (MASSHUNTER_FIRST_BLOCK)
MASSHUNTER_SCAN = np.dtype({'names': ['scan', 'rt', 'level', 'polarity', 'energy', 'mz', 'charge', 'calibration', 'format', 'offset', 'n', 'calibration_id'],
                            'formats': ['<i4', '<f8', '<i4', '<i4', '<f8', '<f8', '<i4', '<i8', '<i4', '<i8', '<i4', '<i4'],
                            'offsets': [0, 12, 20, 64, 76, 84, 116, 124, 220, 224, 236, 52], 'itemsize': 284})
MASSHUNTER_FIRST_BLOCK = np.dtype({'names': ['format', 'offset', 'n'], 'formats': ['<i4', '<i8', '<i4'], 'offsets': [156, 160, 172], 'itemsize': 284})


def read_masshunter_scans(folder):
    """reads the scan index of an Agilent MassHunter .d folder (AcqData/MSScan.bin of the 6200 series TOF / 6500 series Q-TOF acquisition software)\n
   | Arguments:
   | :-
   | folder (string): absolute path to the .d folder\n
   | Returns:
   | :-
   | Returns a structured array (MASSHUNTER_SCAN) with one row per scan: scan, rt (min), level, polarity, energy (collision energy), mz (an MS/MS scan's
   | precursor, MassHunter's isolation target), charge (0 if not determined), calibration (the offset of the scan's record in MSMassCal.bin), format (2 where
   | the scan has a centroided spectrum), offset and n (its place and point count in MSPeak.bin, from whichever of the record's two blocks is the centroid one)
   | and calibration_id (its default calibration in DefaultMassCal.xml)
   """
    name = os.path.basename(os.path.normpath(folder))
    with open(os.path.join(folder, 'AcqData', 'MSScan.bin'), 'rb') as f:
        index = f.read()
    # MSTS.xml gives the number of scans of each time segment, the header's int32 at byte 88 the offset of the first record
    with open(os.path.join(folder, 'AcqData', 'MSTS.xml'), 'rb') as f:
        n = sum(int(x) for x in re.findall(rb'<NumOfScans>(\d+)</NumOfScans>', f.read()))
    start = struct.unpack_from('<i', index, 88)[0]
    if not n or len(index) - start != n * MASSHUNTER_SCAN.itemsize:
        raise ValueError(f"{name} has an MSScan.bin layout CandyCrunch does not know; convert it to mzML with msconvert (with peak picking) first.")
    scans = np.frombuffer(index, dtype = MASSHUNTER_SCAN, count = n, offset = start).copy()
    # The time segments of a method store 'Both' or 'Centroid' (or 'Profile'); a centroid-only scan has its centroid block first
    first = np.frombuffer(index, dtype = MASSHUNTER_FIRST_BLOCK, count = n, offset = start)
    centroid_first = (scans['format'] != 2) & (first['format'] == 2)
    for key in ('format', 'offset', 'n'):
        scans[key][centroid_first] = first[key][centroid_first]
    return scans


def read_masshunter(folder):
    """iterates over the scans of an Agilent MassHunter .d folder, from the centroided spectra MassHunter stores next to its profile spectra\n
   | Arguments:
   | :-
   | folder (string): absolute path to the .d folder\n
   | Returns:
   | :-
   | Yields a dict per scan: scan, ms_level, rt (min), peaks ((n, 2) array of m/z and abundance), precursor (mz and charge, None for survey scans; the
   | charge None where MassHunter determined none), polarity ('+'/'-') and collision_energy
   """
    name = os.path.basename(os.path.normpath(folder))
    scans = read_masshunter_scans(folder)
    # A time segment stored as profiles only has no centroids: its scans are skipped, unless they hold all scans of an MS level (a profile-only run)
    if not os.path.exists(os.path.join(folder, 'AcqData', 'MSPeak.bin')) or not set(scans['level'].tolist()) <= set(scans['level'][scans['format'] == 2].tolist()):
        raise ValueError(f"{name} holds profile spectra only (no AcqData/MSPeak.bin); convert it to mzML with msconvert (with peak picking) first.")
    scans = scans[scans['format'] == 2]
    with open(os.path.join(folder, 'AcqData', 'MSPeak.bin'), 'rb') as f:
        peaks = f.read()
    with open(os.path.join(folder, 'AcqData', 'MSMassCal.bin'), 'rb') as f:
        calibration = f.read()
    # The powers of t of each default calibration's 'Polynomial' step are the bits of its ValueUseFlags (126, powers 1-6, on a 6550)
    powers = {}
    if os.path.exists(os.path.join(folder, 'AcqData', 'DefaultMassCal.xml')):
        with open(os.path.join(folder, 'AcqData', 'DefaultMassCal.xml'), 'rb') as f:
            for number, body in re.findall(rb'<DefaultCalibration DefaultCalibrationID="(\d+)">(.*?)</DefaultCalibration>', f.read(), re.S):
                flags = re.search(rb'<CalibrationFormula>Polynomial</CalibrationFormula>.*?<ValueUseFlags>(\d+)</ValueUseFlags>', body, re.S)
                powers[int(number)] = [k for k in range(32) if flags and int(flags.group(1)) >> k & 1]
    # MSPeak.bin holds each scan's centroids as their float64 flight times, then their float32 abundances; MSMassCal.bin each scan's calibration (a count,
    # then the 'Traditional' step's A and t0 and the 'Polynomial' step's flight time range and coefficients): m/z = (A (t - t0))^2 with the A of the scan's
    # reference-mass correction, minus the polynomial in t, clipped to its range: as MassHunter's base peak m/z of centroid-only 6550 scans (to 0.5 ppm on
    # 3205 of 3205), and it puts a 6530's reference masses 119.0363 and 966.0007 at 0.00 / +0.01 ppm (-5.09 / -0.83 ppm without; up to 10 ppm at m/z 200-500)
    for s in scans:
        times = np.frombuffer(peaks, '<f8', s['n'], s['offset'])
        count = struct.unpack_from('<i', calibration, s['calibration'])[0]
        a, t0, *step = struct.unpack_from(f'<{count}d', calibration, s['calibration'] + 4)
        mzs, exponents = (a * (times - t0)) ** 2, powers.get(int(s['calibration_id']), [])
        if exponents and len(step) == 2 + len(exponents):
            mzs -= sum(c * np.clip(times, step[0], step[1]) ** k for c, k in zip(step[2:], exponents))
        yield dict(scan = int(s['scan']), ms_level = int(s['level']), rt = float(s['rt']),
                   peaks = np.column_stack([mzs, np.frombuffer(peaks, '<f4', s['n'], s['offset'] + 8 * s['n'])]),
                   precursor = dict(mz = float(s['mz']), charge = int(s['charge']) or None) if s['level'] > 1 and s['mz'] > 0 else None,
                   polarity = '-' if s['polarity'] == 1 else '+', collision_energy = float(s['energy']))


def read_compound_file(filepath):
    """reads the streams of an OLE compound file (Microsoft's structured storage, the container of SCIEX .wiff files)\n
   | Arguments:
   | :-
   | filepath (string): absolute path to the file\n
   | Returns:
   | :-
   | Returns a dict of stream paths ('Storage/Substorage/Stream') to their bytes
   """
    with open(filepath, 'rb') as f:
        data = f.read()
    if data[:8] != b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1':
        raise ValueError(f"{os.path.basename(filepath)} is not an OLE compound file, as a .wiff is")
    sector, mini = 1 << struct.unpack_from('<H', data, 30)[0], 1 << struct.unpack_from('<H', data, 32)[0]
    n_fat, first_dir, cutoff, first_minifat, n_minifat, difat_sector, n_difat = struct.unpack_from('<2I4x5I', data, 44)
    # The sectors of the allocation table: 109 listed in the header, the rest in a chain of DIFAT sectors whose last entry points to the next one
    difat = list(struct.unpack_from('<109I', data, 76))
    for _ in range(n_difat):
        entries = struct.unpack_from(f'<{sector // 4}I', data, (difat_sector + 1) * sector)
        difat, difat_sector = difat + list(entries[:-1]), entries[-1]
    fat = np.concatenate([np.frombuffer(data, '<u4', sector // 4, (s + 1) * sector) for s in difat[:n_fat]])

    def chain(start, table):
        # Sector numbers of a stream up to the end-of-chain mark (values from 0xFFFFFFFA up are marks); a damaged file's cycle stops at the table's length
        out = []
        while start < 0xFFFFFFFA and len(out) <= len(table):
            out.append(start)
            start = int(table[start])
        return out

    read = lambda start: b''.join(data[(s + 1) * sector:(s + 2) * sector] for s in chain(start, fat))
    directory = read(first_dir)
    # Directory entries of 128 bytes: UTF-16 name and its byte length, type (1 storage, 2 stream, 5 root), left and right sibling and child in a red-black
    # tree, first sector and size (of which version 3 files, with 512-byte sectors, only use the lower 4 bytes)
    entries = [(directory[k:k + struct.unpack_from('<H', directory, k + 64)[0]].decode('utf-16-le').rstrip('\x00'), directory[k + 66],
                *struct.unpack_from('<3i', directory, k + 68), *struct.unpack_from('<IQ', directory, k + 116)) for k in range(0, len(directory) - 127, 128)]
    ministream = read(entries[0][5])[:entries[0][6]]
    minifat = np.frombuffer(read(first_minifat), '<u4') if n_minifat else np.zeros(0, '<u4')
    streams, stack = {}, [(entries[0][4], '')]
    while stack:
        i, prefix = stack.pop()
        if not 0 <= i < len(entries):
            continue
        name, kind, left, right, child, start, size = entries[i]
        size &= 0xFFFFFFFF if sector == 512 else 0xFFFFFFFFFFFFFFFF
        stack += [(left, prefix), (right, prefix)] + ([(child, prefix + name + '/')] if kind == 1 else [])
        if kind == 2:
            # Streams below the cutoff (4096 bytes) live in the 64-byte sectors of the root's mini stream
            streams[prefix + name] = (b''.join(ministream[s * mini:(s + 1) * mini] for s in chain(start, minifat)) if size < cutoff else read(start))[:size]
    return streams


# SCIEX .wiff scan index (SampleSubtree/Sample1/Idx, after 32 bytes of header): one 54-byte record per scan, cycle by cycle and within a cycle experiment by
# experiment, with the offset and size of its spectrum in the .wiff.scan (0 bytes for a dependent scan without precursor), its time in ms, TIC, base peak
# intensity and base peak TOF bin
WIFF_SCAN = np.dtype({'names': ['offset', 'size', 'rt', 'tic', 'base_peak', 'base_peak_bin'], 'formats': ['<u4', '<u4', '<f8', '<f8', '<f8', '<f8'],
                      'offsets': [0, 4, 8, 18, 26, 42], 'itemsize': 54})


def read_wiff(filepath):
    """iterates over the scans of a SCIEX .wiff file (Analyst or SCIEX OS, information-dependent acquisition on a TripleTOF, QSTAR, or ZenoTOF), from the .wiff.scan beside it\n
   | Arguments:
   | :-
   | filepath (string): absolute path to the .wiff file\n
   | Returns:
   | :-
   | Yields a dict per scan: scan (its row in the scan index), cycle and experiment (1-based, as SCIEX and pwiz number them), ms_level, rt (min), peaks
   | ((n, 2) array of centroid m/z and intensity), precursor (mz and i of the survey peak IDA chose, None for survey scans), scan_low (the lower end
   | of the experiment's mass range), activation (ECD for electron-activated dissociation, EThcD for it with a collision energy (EAciD), HCD for the
   | collision cell, None for survey scans) and charges (the charge states IDA selects precursors of, None for survey scans and where the method does
   | not say); dependent scans without a precursor are skipped
   """
    name = os.path.basename(filepath)
    if not os.path.exists(filepath + '.scan'):
        raise ValueError(f"{name} has no {name}.scan beside it; SCIEX keeps the spectra of a .wiff file in its .wiff.scan, so both have to be copied.")
    streams = read_compound_file(filepath)
    samples = {m.group(1) for k in streams if (m := re.match(r'SampleSubtree/(Sample\d+)/', k))}
    periods = {m.group(1) for k in streams if (m := re.match(r'MethodSubtree/Method1/DeviceMethod\d+/(Period\d+)/', k))}
    if samples != {'Sample1'} or periods != {'Period0'}:
        raise ValueError(f"{name} holds {len(samples)} samples acquired in {len(periods)} periods; CandyCrunch reads .wiff files of one sample and one period.")
    sample = {k.split('/', 2)[2]: v for k, v in streams.items() if k.startswith('SampleSubtree/Sample1/')}
    headers = {int(m.group(1)): v for k, v in streams.items() if (m := re.match(r'MethodSubtree/Method1/DeviceMethod\d+/Period0/Experiment(\d+)/ExperimentHeaderEx$', k))}
    if 'TDCInfo' not in sample or 'TOFCalibrationData' not in sample or 'Idx' not in sample:
        raise ValueError(f"{name} holds no TOF spectra (a triple quadrupole or QTRAP run); CandyCrunch reads the .wiff files of SCIEX TOF instruments.")
    n_exp = len(headers)
    # Information-dependent acquisition: after a 32-byte header, a 32-byte slot per dependent scan of the index (cycle by cycle, experiment by experiment)
    # with the m/z and intensity of the survey peak it fragmented (float64 at bytes 0 and 16; zero where IDA found no candidate), up to the last dependent
    # scan acquired: a run stopped within a cycle ends with part of one (a TripleTOF 5600+ run of 2337 cycles of 16 experiments, then a survey scan and one
    # dependent scan, has 35,056 slots). No charge state is stored
    dde = sample.get('DDERealTimeData', b'')
    rows, n_slots = (len(sample['Idx']) - 32) // WIFF_SCAN.itemsize, (len(dde) - 32) // 32
    # A stream with more slots than the index has dependent scans has another layout
    if (n_exp < 2 or sorted(headers) != list(range(n_exp)) or len(dde) < 32 or (len(dde) - 32) % 32 or (len(sample['Idx']) - 32) % WIFF_SCAN.itemsize or
            n_slots > rows - -(-rows // n_exp)):
        raise ValueError(f"{name} has no information-dependent MS/MS scans CandyCrunch can read (TOF MS only, SWATH, or an unknown layout); CandyCrunch needs "
                         f"data-dependent MS2 spectra.")
    slots = np.zeros((-(-rows // n_exp), n_exp - 1, 4))
    slots.reshape(-1, 4)[:n_slots] = np.frombuffer(dde, '<f8', n_slots * 4, 32).reshape(-1, 4)
    scans = np.frombuffer(sample['Idx'], WIFF_SCAN, offset = 32)
    # The flight time of a TOF bin in ns (25.1 ps on a TripleTOF 5600), and per experiment the number of bins summed into one stored point (4 for TOF MS,
    # 4 or 8 for product ion scans) and its mass range (float64 at 66)
    bin_ns = struct.unpack_from('<d', sample['TDCInfo'], 32)[0]
    summed = [struct.unpack_from('<I', headers[e], 56)[0] for e in range(n_exp)]
    scan_low = [struct.unpack_from('<d', headers[e], 66)[0] for e in range(n_exp)]
    # A ZenoTOF names the fragmentation of an electron-activated product ion experiment in its ExperimentTOFEx ('EAD Simultaneous Trapping'), read as ECD
    # for its radical fragments, as msconvert's EAD term is; every other product ion scan is beam-type CID. Where the IDA method sets the collision energy
    # by the precursor (byte 82 of DDE/DataDependantExEx: 1 in the dynamic-CE CID and EAciD methods of PXD050173 and MSV000098519, 0 in their EAD methods
    # at a fixed 10 V), the electron-activated ions are also collisionally activated (EAciD), read as EThcD for their b/y and c/z fragments. The charge
    # states IDA selects precursors of are uint16 at bytes 48 and 50 of DDE/DataDependant (2-4 on a QSTAR Elite, 2-6 and 2-10 on ZenoTOFs; a range
    # outside 1-20 there is another layout, read as none)
    tof_ex = {int(m.group(1)): v for k, v in streams.items() if (m := re.match(r'MethodSubtree/Method1/DeviceMethod\d+/Period0/Experiment(\d+)/ExperimentTOFEx$', k))}
    ida = {m.group(1): v for k, v in streams.items() if (m := re.match(r'MethodSubtree/Method1/DeviceMethod\d+/DDE/(DataDependant(?:ExEx)?)$', k))}
    electron = 'EThcD' if ida.get('DataDependantExEx', b'')[82:83] == b'\x01' else 'ECD'
    activation = [None] + [electron if 'EAD' in tof_ex.get(e, b'').decode('utf-16-le', 'ignore') else 'HCD' for e in range(1, n_exp)]
    low, high = struct.unpack_from('<2H', ida['DataDependant'], 48) if len(ida.get('DataDependant', b'')) >= 52 else (0, 0)
    charges = list(range(low, high + 1)) if 1 <= low <= high <= 20 else None
    # TOF calibration m/z = (A (t - t0))^2, t in ns: a default (A, t0) at byte 32, then a count and, where the instrument recalibrated each scan (TripleTOF
    # survey and product ion scans each have their own), one (A, t0, int32) per scan of the index
    calibration = sample['TOFCalibrationData']
    default = struct.unpack_from('<2d', calibration, 32)
    n_calibrations = struct.unpack_from('<I', calibration, 52)[0] if len(calibration) >= 56 else 0
    per_scan = np.frombuffer(calibration, np.dtype({'names': ['a', 't0'], 'formats': ['<f8', '<f8'], 'itemsize': 20}), len(scans), 56) if n_calibrations == len(scans) else None
    with open(filepath + '.scan', 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8)
    # A spectrum in the .wiff.scan (after 44 bytes of header): FF FF FF FF, the TOF bin its points count from (uint32), a zero byte, then its profile as a
    # byte code: below 7C an intensity, 7C/7D/7E an intensity in the next 1/2/4 bytes, 80-FB a gap of 0-123 empty points, FC/FD/FE a gap in the next 1/2/4
    # bytes, FF the end (FF padding to 4 bytes follows)
    has = np.flatnonzero(scans['size'] > 0)
    starts = scans['offset'][has].astype(np.int64) + 44
    ends = starts + scans['size'][has]
    if len(has) and (ends[-1] > len(data) or (np.diff(starts) <= 0).any() or not (data[starts[:, None] + np.arange(4)] == 0xFF).all()):
        raise ValueError(f"{name}.scan does not hold the spectra its scan index points to (an incomplete copy?).")
    first_bin = (data[starts[:, None] + np.arange(4, 8)].astype(np.int64) << np.arange(0, 32, 8)).sum(1)
    # Operand bytes take any value, so the tokens are walked from each spectrum's start, all spectra at once, one token per step
    length = np.ones(256, np.int64)
    length[[0x7C, 0xFC]], length[[0x7D, 0xFD]], length[[0x7E, 0xFE]] = 2, 3, 5
    token, at, stop = np.zeros(len(data), bool), starts + 9, ends
    while len(at):
        going = at < stop
        going[going] = data[at[going]] != 0xFF
        at, stop = at[going], stop[going]
        token[at] = True
        at = at + length[data[at]]
    # Decoded in chunks of ~4 MB of spectra, as the ~70 million tokens of a 90 MB .wiff.scan take gigabytes as arrays
    chunks = np.flatnonzero(np.diff((starts - starts[0]) >> 22, prepend = -1, append = -1)) if len(has) else []
    for k0, k1 in zip(chunks[:-1], chunks[1:]):
        pos = np.flatnonzero(token[starts[k0]:ends[k1 - 1]]) + starts[k0]
        code = data[pos]
        if (code == 0x7F).any():
            raise ValueError(f"{name}.scan holds spectra in a code CandyCrunch does not know.")
        first = np.searchsorted(pos, np.append(starts[k0:k1], ends[k1 - 1]))
        gap, low = code >= 0x80, (code & 0x7F).astype(np.int64)
        value = np.where(gap, low, code).astype(np.int64)
        wide = np.flatnonzero((low >= 0x7C) & (low <= 0x7E))
        value[wide] = 0
        for j in range(4):
            # Little-endian operands: 1, 2 or 4 bytes for 7C/FC, 7D/FD, 7E/FE
            take = wide[(low[wide] - 0x7B).clip(max = 3) + (low[wide] == 0x7E) > j]
            value[take] |= data[np.minimum(pos[take] + 1 + j, len(data) - 1)].astype(np.int64) << 8 * j
        # A point is one step, a gap that many steps; the k-th point of a spectrum lies k + 1 steps of summed bins after its first bin (the scan index's base
        # peak bin is exactly that)
        steps = np.concatenate([[0], np.cumsum(np.where(gap, value, 1))])
        before = steps[:-1] - np.repeat(steps[first[:-1]], np.diff(first).astype(np.intp))
        point_steps, point_ints, bounds = before[~gap], value[~gap], np.concatenate([[0], np.cumsum(~gap)])[first]
        for k in range(k0, k1):
            row = int(has[k])
            cycle, experiment = divmod(row, n_exp)
            precursor = None
            if experiment:
                if cycle >= len(slots) or not slots[cycle, experiment - 1, 0] > 0:
                    continue
                precursor = dict(mz = float(slots[cycle, experiment - 1, 0]), i = float(slots[cycle, experiment - 1, 2]))
            a, t0 = (per_scan['a'][row], per_scan['t0'][row]) if per_scan is not None else default
            t = (first_bin[k] + summed[experiment] * (point_steps[bounds[k - k0]:bounds[k - k0 + 1]] + 1)) * bin_ns
            # The profile is centroided as TOF data (points evenly spaced in sqrt(m/z)); survey scans keep their TIMS_MS1_PEAKS most intense centroids
            peaks = centroid_tof((a * (t - t0)) ** 2, point_ints[bounds[k - k0]:bounds[k - k0 + 1]], max_peaks = None if experiment else TIMS_MS1_PEAKS)
            yield dict(scan = row, cycle = cycle + 1, experiment = experiment + 1, ms_level = 2 if experiment else 1, rt = float(scans['rt'][row]) / 60000,
                       peaks = peaks, precursor = precursor, scan_low = scan_low[experiment], activation = activation[experiment],
                       charges = charges if experiment else None)


def read_baf(folder, peaks = True):
    """iterates over the spectra of a Bruker .d folder of an otofControl Q-TOF (maXis, impact, compact, micrOTOF-Q, timsTOF without ion mobility; with an
    analysis.baf), from the line (centroided) spectra the instrument stores next to its profile spectra\n
   | Arguments:
   | :-
   | folder (string): absolute path to the .d folder
   | peaks (bool): whether to read the spectra or only their headers (peaks then None); default:True\n
   | Returns:
   | :-
   | Yields a dict per spectrum: scan (Bruker's spectrum number), ms_level, rt (min), peaks ((n, 2) array of centroid m/z and intensity), precursor (mz, the
   | isolation mass, and charge, None for survey scans; the charge None where Bruker determined none), polarity ('+'/'-'), collision_energy,
   | isolation_width and scan_low (the lower end of the acquisition range)
   """
    name = os.path.basename(os.path.normpath(folder))
    # analysis.baf is a chain of blocks (uint32 byte length, uint16 type, the signature A0 BF, then a uint32 header length): 3001 defines the acquisition
    # parameters (per entry its byte length, number, value type and flags, then the offsets of its names, the short name at byte 20), 2001 holds the
    # method's parameter values in sets of (uint16 number, 8-byte value) records, one set per acquisition key; per spectrum a 2002 header, a 1001 profile
    # and a 1002 line spectrum follow. Sub-blocks have the same frame
    with open(os.path.join(folder, 'analysis.baf'), 'rb') as f:
        size, pos, ids, method, spectrum, headers, n_read = os.fstat(f.fileno()).st_size, 0, None, {}, None, 0, 0
        while pos + 8 <= size:
            f.seek(pos)
            length, kind = struct.unpack('<2I', f.read(8))
            if length < 8 or kind >> 16 != 0xbfa0:
                break
            kind &= 0xffff
            block = f.read(length - 8) if kind in (0x3001, 0x2001, 0x2002) or (kind == 0x1002 and peaks and spectrum) else b''
            subs, j = {}, struct.unpack_from('<I', block, 0)[0] - 8 if kind in (0x2001, 0x2002) else len(block)
            while j + 8 <= len(block):
                sub_length, sub_kind = struct.unpack_from('<2I', block, j)
                if sub_length < 8 or sub_kind >> 16 != 0xbfa0:
                    break
                subs.setdefault(sub_kind & 0xffff, block[j:j + sub_length])
                j += sub_length
            if kind == 0x3001:
                ids = {}
                for key in ('Mode_IonPolarity', 'Mode_ScanBegin', 'MSMS_IsolationMass_Act', 'MSMS_PreCursorChargeState', 'Collision_Energy_Act',
                            'Quadrupole_IsolationResolution_Act', 'Calibration_Tof2CalC1', 'TOF_DeviceTempGradient1', 'TOF_DeviceTempGradient2'):
                    i = next((m.start() for m in re.finditer(re.escape(key.encode() + b'\x00'), block) if m.start() >= 20 and
                              struct.unpack_from('<H', block, m.start() - 12)[0] == 20), None)
                    if i is not None:
                        ids[key] = struct.unpack_from('<H', block, i - 18)[0]
            elif kind == 0x2001 and 0x000d in subs:
                # The first set of the method's values (sub-block 000D: header length, number of records, acquisition key)
                header, n = struct.unpack_from('<2I', subs[0x000d], 8)
                method = {struct.unpack_from('<H', subs[0x000d], j)[0]: subs[0x000d][j + 2:j + 10] for j in range(header, header + 10 * n, 10)}
            elif kind == 0x2002 and ids is not None:
                # Spectrum header: segment, spectrum number, ..., RT in ms, ..., acquisition key; its sub-blocks are 1 the spectrum's parameter values
                # (header length, number of records, records as in 2001), 5 the precursor list (count, then a float32 m/z per MS level above 1) and 6
                # the TOF calibration
                values = dict(method)
                if 1 in subs:
                    header, n = struct.unpack_from('<2I', subs[1], 8)
                    values.update({struct.unpack_from('<H', subs[1], j)[0]: subs[1][j + 2:j + 10] for j in range(header, header + 10 * n, 10)})

                def value(key, code = '<d'):
                    return struct.unpack(code, values[ids[key]])[0] if ids.get(key) in values else None

                levels = struct.unpack_from('<I', subs[5], 12)[0] if 5 in subs else 0
                mz = value('MSMS_IsolationMass_Act') or (struct.unpack_from('<f', subs[5], 16)[0] if levels else None)
                spectrum = dict(scan = struct.unpack_from('<I', block, 8)[0], ms_level = levels + 1, rt = struct.unpack_from('<I', block, 16)[0] / 60000,
                                peaks = None, precursor = dict(mz = mz, charge = value('MSMS_PreCursorChargeState', '<q') or None) if levels and mz else None,
                                polarity = '-' if value('Mode_IonPolarity', '<q') == 1 else '+', collision_energy = value('Collision_Energy_Act'),
                                isolation_width = value('Quadrupole_IsolationResolution_Act') if levels else None, scan_low = value('Mode_ScanBegin'))
                calibration, headers = subs.get(6), headers + 1
                if not peaks:
                    yield spectrum
                    spectrum = None
            elif kind == 0x1002 and spectrum and struct.unpack_from('<I', block, 4)[0] == spectrum['scan']:
                # Line spectrum: after a 44-byte header (number of arrays at 12, of lines at 16), the line count and the offsets of the arrays from there:
                # the lines' float64 positions on the digitizer's time axis (in sample steps), their float32 intensities and signal to noise ratios
                n, (_, at_positions, at_intensities) = struct.unpack_from('<I', block, 16)[0], struct.unpack_from('<3I', block, 44)
                positions = np.frombuffer(block, '<f8', n, 44 + at_positions)
                # TOF calibration as for timsTOF frames: digitizer delay and time base, then C0-C4; flight time t = C0 + sqrt(1e12 / C1 * (m/z + C4)) +
                # C2 * m/z, solved in closed form. The spectrum's C1 carries the temperature compensation as the method's C1 times 1 + e: m/z come from
                # the method's C1, divided by 1 + e, as Bruker's DataAnalysis gives them (with the spectrum's C1 they drift by 2 e, ppm over a run);
                # a method C1 far from the spectrum's belongs to another calibration and is not used. Where the method sets temperature gradients
                # (TOF_DeviceTempGradient1/2, ppm/C: 45 and 0 on a compact, 48.7 and 22.9 on a maXis, 0 on a timsTOF), e is the instrument's own
                # compensation from its device temperatures and the spectrum's C1 the calibration it used: its isolation masses equal the survey lines
                # with it (median 0.2 / 0.01 ppm), against 175 / 99 ppm off with the method's C1 divided by 1 + e
                if calibration is None or len(calibration) < 72 or struct.unpack_from('<d', calibration, 56)[0]:
                    raise ValueError(f"{name} uses a mass calibration CandyCrunch does not know (not a Bruker Q-TOF); convert it to mzML with msconvert first.")
                delay, timebase, c0, c1, c2, _, c4 = struct.unpack_from('<7d', calibration, 16)
                reference = value('Calibration_Tof2CalC1')
                compensated = value('TOF_DeviceTempGradient1') or value('TOF_DeviceTempGradient2')
                reference = reference if reference and not compensated and abs(reference / c1 - 1) < 1e-4 else c1
                a, q = np.sqrt(1e12 / reference), positions * timebase + delay - c0 + c2 * c4
                x = 2 * q / (a + np.sqrt(a * a + 4 * c2 * q))
                spectrum['peaks'] = np.column_stack([(x * x - c4) * reference / c1, np.frombuffer(block, '<f4', n, 44 + at_intensities)])
                yield spectrum
                spectrum, n_read = None, n_read + 1
            pos += length
    if ids is None:
        raise ValueError(f"{name} has no readable analysis.baf; convert it to mzML with msconvert first.")
    if peaks and headers and not n_read:
        raise ValueError(f"{name} holds profile spectra only (no line spectra in its analysis.baf); convert it to mzML with msconvert (with peak picking) first.")


def read_tsf(folder, peaks = True):
    """iterates over the spectra of a Bruker timsTOF .d folder acquired without ion mobility (timsTOF fleX in ESI mode, with an analysis.tsf and
    analysis.tsf_bin), from the line (centroided) spectra the instrument stores\n
   | Arguments:
   | :-
   | folder (string): absolute path to the .d folder
   | peaks (bool): whether to read the spectra or only their headers (peaks then None); default:True\n
   | Returns:
   | :-
   | Yields a dict per spectrum as read_baf: scan (the frame number), ms_level, rt (min), peaks ((n, 2) array of centroid m/z and intensity), precursor (mz,
   | the trigger mass, and charge, None for survey scans; the charge None where Bruker determined none), polarity ('+'/'-'), collision_energy,
   | isolation_width and scan_low (the lower end of the acquisition range)
   """
    name = os.path.basename(os.path.normpath(folder))
    # analysis.tsf is an SQLite database like a timsTOF's analysis.tdf, with one frame per spectrum and no ion mobility scans; read-only, so nothing is
    # written next to the data
    db = sqlite3.connect(pathlib.Path(folder, 'analysis.tsf').resolve().as_uri() + '?mode=ro', uri = True)
    try:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        metadata = dict(db.execute('SELECT Key, Value FROM GlobalMetadata').fetchall())
        maldi = 'MaldiFrameInfo' in tables and db.execute('SELECT COUNT(*) FROM MaldiFrameInfo').fetchone()[0]
        frames = db.execute('SELECT Id, Time, Polarity, MsMsType, TimsId, NumPeaks, MzCalibration, T1, T2 FROM Frames ORDER BY Id').fetchall()
        calibrations = {row[0]: row[1:] for row in db.execute('SELECT Id, ModelType, DigitizerTimebase, DigitizerDelay, T1, T2, dC1, dC2, C0, C1, C2, C3, C4 FROM MzCalibration')}
        msms = {row[0]: row[1:] for row in db.execute('SELECT Frame, TriggerMass, IsolationWidth, PrecursorCharge, CollisionEnergy FROM FrameMsMsInfo')} if 'FrameMsMsInfo' in tables else {}
    finally:
        db.close()
    if maldi:
        raise ValueError(f"{name} is a MALDI run; CandyCrunch reads LC-MS/MS runs.")
    if metadata.get('HasLineSpectra') != '1':
        raise ValueError(f"{name} holds profile spectra only (no line spectra in its analysis.tsf_bin); convert it to mzML with msconvert (with peak picking) first.")
    if metadata.get('TimsCompressionType') != '3' or any(cal[0] != 1 or cal[10] for cal in calibrations.values()):
        raise ValueError(f"{name} stores its spectra in a format CandyCrunch does not know; convert it to mzML with msconvert first.")
    scan_low = float(metadata['MzAcqRangeLower']) if metadata.get('MzAcqRangeLower') else None
    if peaks:
        try:
            from compression.zstd import decompress as zstd_decompress
        except ImportError:
            from zstandard import decompress as zstd_decompress
        f = open(os.path.join(folder, 'analysis.tsf_bin'), 'rb')
    try:
        for frame, time, polarity, kind, offset, n, cal_id, t1, t2 in frames:
            # Survey frames are MsMsType 0, MS/MS frames are listed in FrameMsMsInfo (trigger mass, isolation width, charge, collision energy with the
            # polarity's sign); other frames are left out
            if kind and frame not in msms:
                continue
            spectrum = dict(scan = frame, ms_level = 2 if kind else 1, rt = time / 60, peaks = None, precursor = None, polarity = polarity,
                            collision_energy = None, isolation_width = None, scan_low = scan_low)
            if kind:
                mz, width, charge, energy = msms[frame]
                spectrum.update(precursor = dict(mz = mz, charge = charge or None), collision_energy = abs(energy), isolation_width = width)
            if peaks:
                # A frame in analysis.tsf_bin is its byte size, the size of its zstd block, then the block: the lines' float64 positions on the digitizer's
                # time axis (in sample steps), then their float32 intensities
                lines = np.zeros((0, 2))
                if n:
                    f.seek(offset)
                    size = struct.unpack('<2I', f.read(8))[0]
                    raw = zstd_decompress(f.read(size - 8))
                    if len(raw) != 12 * n:
                        raise ValueError(f"{name} stores its spectra in a format CandyCrunch does not know; convert it to mzML with msconvert first.")
                    # TOF calibration as for timsTOF frames (model 1): flight time t = C0 + sqrt(1e12 / C1 * (m/z + C4)) + C2 * m/z, solved in closed form,
                    # then the linear temperature correction with the frame's T1 and T2
                    _, timebase, delay, t1_ref, t2_ref, dc1, dc2, c0, c1, c2, _, c4 = calibrations[cal_id]
                    a, q = np.sqrt(1e12 / c1), np.frombuffer(raw, '<f8', n) * timebase + delay - c0 + c2 * c4
                    x = 2 * q / (a + np.sqrt(a * a + 4 * c2 * q))
                    lines = np.column_stack([(x * x - c4) / (1 + dc1 * 1e-6 * (t1 - t1_ref) + dc2 * 1e-6 * (t2 - t2_ref)), np.frombuffer(raw, '<f4', n, 8 * n)])
                    if not kind and n > TIMS_MS1_PEAKS:
                        # A survey frame holds 20-40k lines, most of them single ions near the line threshold (2 GB of MS1 data for a 100-min run); as of
                        # a timsTOF frame, its TIMS_MS1_PEAKS most intense lines are kept and, of those at the cut-off intensity, the first in m/z order
                        kth = np.partition(lines[:, 1], -TIMS_MS1_PEAKS)[-TIMS_MS1_PEAKS]
                        above, tied = lines[:, 1] > kth, lines[:, 1] == kth
                        lines = lines[above | (tied & (np.cumsum(tied) <= TIMS_MS1_PEAKS - above.sum()))]
                spectrum['peaks'] = lines
            yield spectrum
    finally:
        if peaks:
            f.close()


# MassLynx scan index records (_FUNCnnn.IDX) by their size: the number of points in the low 22 bits of info (bit 30: m/z already calibrated), TIC, RT in
# minutes and the scan's byte offset in the .DAT, a uint32 at 0 in the 22-byte records of older runs, a uint64 at 22 in the 30-byte ones
WATERS_INDEX = [np.dtype({'names': ['info', 'tic', 'rt', 'offset'], 'formats': ['<u4', '<f4', '<f4', '<u8' if size == 30 else '<u4'],
                          'offsets': [4, 8, 12, 22 if size == 30 else 0], 'itemsize': size}) for size in (30, 22)]


def read_waters(folder, peaks = True):
    """iterates over the scans of a Waters MassLynx .raw folder of a Q-TOF (SYNAPT, Xevo G2, Q-Tof Premier) run with a survey and MS/MS functions (DDA,
    e.g., Fast DDA), in acquisition order; the lock mass function and functions of other scan types are skipped\n
   | Arguments:
   | :-
   | folder (string): absolute path to the .raw folder
   | peaks (bool): whether to read the spectra or only their headers (peaks then None); default:True\n
   | Returns:
   | :-
   | Yields a dict per scan: scan (msconvert's native ID, 'function=f process=0 scan=s'), ms_level, rt (min), peaks ((n, 2) array of centroid m/z and
   | intensity; continuum scans are centroided), precursor (mz, the DDA set mass, and charge None, as MassLynx stores none; None for survey scans),
   | polarity ('+'/'-'), collision_energy and scan_low (the lower end of the function's mass range)
   """
    name = os.path.basename(os.path.normpath(folder))
    # File names differ in case between MassLynx versions (_FUNC001.DAT, _func001.cdt, _inlet.inf)
    files = {x.lower(): os.path.join(folder, x) for x in os.listdir(folder)}
    if '_functns.inf' not in files:
        raise ValueError(f"{name} is not a Waters MassLynx .raw folder (no _FUNCTNS.INF).")
    with open(files['_functns.inf'], 'rb') as f:
        functions = f.read()
    # Uncalibrated scans (continuum data) take the header's calibration of their function, a polynomial in sqrt(m/z) ('T1') whose square is the m/z
    with open(files['_header.txt'], 'rb') as f:
        calibrations = {int(k): v.split(',') for k, v in re.findall(r'Cal Function (\d+): ([^\r\n]+)', f.read().decode('latin-1'))}
    scans = []
    # _FUNCTNS.INF: a 416-byte record per function, first a uint16 (bits 0-4 the scan type, 16 TOF MS/MS and 18 TOF MS; bits 5-9 the ionization mode,
    # odd for the negative ones such as ES-; bit 10 centroided data; bit 15 the lock mass reference function), the float32 mass range at 160 and 288
    for k in range(len(functions) // 416):
        head, low = struct.unpack_from('<H', functions, 416 * k)[0], struct.unpack_from('<f', functions, 416 * k + 160)[0]
        stem = f'_func{k + 1:03d}'
        if head & 0x8000 or head & 31 not in (16, 18) or stem + '.idx' not in files or not os.path.getsize(files[stem + '.idx']):
            continue
        if stem + '.cdt' in files:
            raise ValueError(f"{name} holds ion mobility (HDMS) data, which CandyCrunch cannot read; convert it to mzML with msconvert first.")
        with open(files[stem + '.idx'], 'rb') as f:
            index = f.read()
        size = os.path.getsize(files[stem + '.dat'])
        # The index layout whose offsets step through the .DAT in points of 8 (continuum) or 12 bytes (centroids)
        for record in WATERS_INDEX:
            rows = np.frombuffer(index, dtype = record, count = len(index) // record.itemsize)
            n = rows['info'].astype(np.int64) & 0x3fffff
            width = size // max(int(n.sum()), 1)
            if (len(index) % record.itemsize == 0 and width in (8, 12) and size == width * n.sum() and
                    np.array_equal(rows['offset'], np.concatenate([[0], np.cumsum(n * width)[:-1]]))):
                break
        else:
            raise ValueError(f"{name} has a MassLynx scan index CandyCrunch does not know; convert it to mzML with msconvert first.")
        # _FUNCnnn.STS: per scan a record of the parameters its header defines (48 bytes each from byte 32: uint16 number, type 0-3 for uint8, int16,
        # int32, float32, offset in the record, then the name); of them the DDA set mass and the collision energy
        with open(files[stem + '.sts'], 'rb') as f:
            stats = f.read()
        start, _, length, count = struct.unpack_from('<4H', stats, 0)
        fields = {stats[j + 6:j + 32].split(b'\x00')[0]: struct.unpack_from('<2H', stats, j + 2) for j in range(32, 32 + 48 * count, 48)}

        def stat(key):
            if key not in fields or not length or len(stats) < start + length * len(rows):
                return [None] * len(rows)
            kind, at = fields[key]
            return np.frombuffer(stats, np.dtype({'names': ['v'], 'formats': [['<u1', '<i2', '<i4', '<f4'][kind]], 'offsets': [at], 'itemsize': length}),
                                 len(rows), start)['v'].tolist()

        scans += [(float(row['rt']), k, j, head, low, width, row, mz, energy) for j, (row, mz, energy) in enumerate(zip(rows, stat(b'Set Mass'), stat(b'Collision Energy')))]
    handles = {}
    try:
        for rt, k, j, head, low, width, row, mz, energy in sorted(scans, key = lambda s: s[:3]):
            spectrum = dict(scan = f'function={k + 1} process=0 scan={j + 1}', ms_level = 2 if head & 31 == 16 else 1, rt = rt, peaks = None,
                            precursor = dict(mz = mz, charge = None) if head & 31 == 16 and mz else None, polarity = '-' if head >> 5 & 1 else '+',
                            collision_energy = energy, scan_low = low)
            if peaks:
                n = int(row['info']) & 0x3fffff
                f = handles[k] if k in handles else handles.setdefault(k, open(files[f'_func{k + 1:03d}.dat'], 'rb'))
                f.seek(int(row['offset']))
                words = np.fromfile(f, '<u4', n * width // 4).reshape(n, width // 4).astype(np.int64)
                # A point is two (continuum) or three (centroid) uint32: the intensity as a 22-bit mantissa (bits 0-21) and a 5-bit exponent (22-26), the
                # m/z as a 27-bit mantissa and a 5-bit exponent (27-31); the third word is not needed
                ints = np.ldexp((words[:, 0] & 0x3fffff).astype(np.float64), (words[:, 0] >> 22 & 31) - 21)
                mzs = np.ldexp((words[:, 1] & 0x7ffffff).astype(np.float64), (words[:, 1] >> 27) - 27)
                if not int(row['info']) >> 30 & 1 and n:
                    if calibrations.get(k + 1, [''])[-1].strip() != 'T1':
                        raise ValueError(f"{name} uses a mass calibration CandyCrunch does not know; convert it to mzML with msconvert first.")
                    mzs = np.polyval(np.array(calibrations[k + 1][:-1], dtype = np.float64)[::-1], np.sqrt(mzs)) ** 2
                # Continuum scans are centroided as MassLynx does by default (its centroid top of 80%): the m/z from the points above 20% of a peak's apex,
                # the intensity summed over the peak
                spectrum['peaks'] = np.column_stack([mzs, ints]) if head & 0x400 else centroid_tof(mzs, ints, valley = 0.9, min_height = 0.2)
            yield spectrum
    finally:
        for f in handles.values():
            f.close()


def mz_order(mzs, rts, charges, compositions):
    """Rank of each result row by m/z, except that the rows of one composition and charge within 1 Da of each other (one ion, whose m/z differ only by noise;
    its adducts and reducing-end variants are several Da apart even at z = 4) rank together by RT, at the m/z of the lightest of them"""
    mzs, rts = np.asarray(mzs, dtype = float), np.asarray(rts, dtype = float)
    heads, last = np.arange(len(mzs)), {}
    for i in np.argsort(mzs, kind = 'stable'):
        composition = compositions[i]
        if not isinstance(composition, (dict, str)) or not composition:
            continue
        key = (str(sorted(composition.items())) if isinstance(composition, dict) else composition, charges[i])
        if key in last and mzs[i] - mzs[heads[last[key]]] < 1:
            heads[i] = heads[last[key]]
        last[key] = i
    ranks = np.empty(len(mzs), dtype = int)
    ranks[np.lexsort((mzs, rts, heads, mzs[heads]))] = np.arange(len(mzs))
    return ranks


ACIDIC_RESIDUES = {'Neu5Ac', 'Neu5Gc', 'Kdn', 'S', 'P', 'HexA', 'Neu5Az', 'Neu5Gly'}


def acidic_count(composition):
    # Charged residues of a composition (linkage-split keys of derivatized sialic acids are neutral and do not count)
    return sum(v for k, v in composition.items() if k in ACIDIC_RESIDUES) if isinstance(composition, dict) else 0


def rt_drift(model, rts, acidic = None):
    """the drift of fit_rt_drift (candycrunch.prediction) at retention times rts and acidic residues (each within the range of the anchors), to add to this run's
    RTs for the other run's; here, not in prediction.py, so the app and the reports map a batch's feature RTs without importing the pipeline\n
    | Arguments:
    | :-
    | model (tuple): from fit_rt_drift
    | rts (array-like): retention times in this run
    | acidic (array-like): charged residues of each; default:None (none)\n
    | Returns:
    | :-
    | Returns an array of drifts in minutes
    """
    a, b, c, lo, hi, n_max = model[:6]
    rts = np.asarray(rts, dtype = float)
    return a + b * np.clip(rts, lo, hi) + c * np.minimum(np.zeros(len(rts)) if acidic is None else acidic, n_max)


def format_composition(composition, style = 'names'):
    """a composition as a table writes it: 'names' by monosaccharide names and counts (Hex5HexNAc4dHex1), 'letters' by the one-letter codes of glycomics
    papers (H5N4F1; A Neu5Ac, G Neu5Gc, S sulfate, P phosphate), 'dict' as the dictionary itself ({'Hex': 5, 'HexNAc': 4, 'dHex': 1}); sialic acids of known
    linkage (from a linkage-specific derivatization) are the E and L of the one-letter codes in names and letters alike (H5N4E1L1)\n
   | Arguments:
   | :-
   | composition (dict): a composition, as wrap_inference gives it
   | style (str): 'names', 'letters', or 'dict'; default:'names'\n
   | Returns:
   | :-
   | Returns the composition in that style; anything that is no composition (a row without one) as it is
   """
    if style == 'dict' or not isinstance(composition, dict) or not composition:
        return composition
    from glycowork.glycan_data.loader import stringify_dict
    from glycowork.motif.processing import canonicalize_composition
    return canonicalize_composition(composition, as_string = True) if style == 'letters' or any('_a2-' in k for k in composition) else stringify_dict(
        {(f'({k})' if k[:1] in '+-' else k): v for k, v in composition.items()})


# Glycan databases already read (read_glycan_database), by their file and its time of change or by their entries: every pass over a run and every file of
# a batch reads the same one
_GLYCAN_DATABASES = {}


def read_glycan_database(source):
    """a glycan database of the user's, which wrap_inference takes in place of glycowork's or beside it (glycan_database): glycan structures in any notation
    glycowork's canonicalize_iupac reads (IUPAC-condensed, WURCS, GlycoCT, GlyTouCan IDs) and compositions (H5N4F1A1, Hex5HexNAc4dHex1Neu5Ac1, or as a
    dictionary, {'Hex': 5, 'HexNAc': 4, 'dHex': 1, 'Neu5Ac': 1}, as CandyCrunch's tables write them)\n
   | Arguments:
   | :-
   | source (string or list): path of a .txt file with one glycan per line, or of a .csv, .tsv, or .xlsx file with one glycan per row (in its column named
   |                          glycan, structure, composition, or iupac, else its first; a first row that is no glycan is taken as a header), or a list of
   |                          glycans; empty lines and lines starting with # are skipped\n
   | Returns:
   | :-
   | Returns the database's glycans in their order without repeats: structures as IUPAC-condensed strings, compositions as dictionaries; a ValueError names
   | every entry that is neither
   """
    from glycowork.motif.processing import canonicalize_composition, canonicalize_iupac, is_composition
    from glycowork.motif.tokenization import composition_to_mass, glycan_to_composition
    import ast
    import pandas as pd
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        if not os.path.isfile(path):
            raise ValueError(f'The glycan database {path} does not exist.')
        key = (os.path.abspath(path), os.path.getmtime(path))
        if key in _GLYCAN_DATABASES:
            return _GLYCAN_DATABASES[key]
        if path.lower().endswith('.xls'):
            raise ValueError(f'The glycan database {os.path.basename(path)} is an Excel 97-2003 workbook (.xls); save it as .xlsx, .csv, or .txt.')
        if path.lower().endswith(('.csv', '.tsv', '.xlsx')):
            if path.lower().endswith('.xlsx'):
                table = pd.read_excel(path, header = None, dtype = str)
            else:
                # (Excel writes ;-separated CSV where the decimal separator is a comma)
                with open(path, encoding = 'utf-8-sig') as file:
                    head = file.readline()
                table = pd.read_csv(path, header = None, dtype = str, sep = '\t' if path.lower().endswith('.tsv') or '\t' in head else ';' if head.count(';') > head.count(',') else ',',
                                    skip_blank_lines = True, encoding = 'utf-8-sig')
            named = [k for k, x in table.iloc[0].items() if isinstance(x, str) and re.sub(r'[^a-z]', '', x.lower()) in ('glycan', 'glycans', 'structure', 'structures', 'composition',
                     'compositions', 'iupac', 'iupaccondensed', 'glycanstructure', 'glycancomposition', 'glytoucanid', 'glytoucan', 'wurcs', 'glycoct')] if len(table) else []
            entries = table[named[0]].iloc[1:].tolist() if named else table[table.columns[0]].tolist() if len(table.columns) else []
        else:
            with open(path, 'rb') as file:
                raw = file.read()
            # (Excel's Unicode Text is UTF-16)
            entries = raw.decode('utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig').splitlines()
    else:
        path, key = None, tuple(str(x) for x in source)
        if key in _GLYCAN_DATABASES:
            return _GLYCAN_DATABASES[key]
        entries = list(source)
    glycans, unreadable = [], []
    for n, entry in enumerate(entries):
        if isinstance(entry, dict):
            text = entry
        elif not isinstance(entry, str) or not entry.strip() or entry.strip().startswith('#'):
            continue
        else:
            text = entry.strip()
        try:
            if isinstance(text, dict) or text.startswith('{') and ':' in text:
                glycan = canonicalize_composition({str(k): int(v) for k, v in (text if isinstance(text, dict) else ast.literal_eval(text)).items() if int(v)})
                composition_to_mass(glycan)
            elif is_composition(text):
                glycan = canonicalize_composition(text)
                composition_to_mass(glycan)
            else:
                glycan = canonicalize_iupac(text)
                # (canonicalize_iupac returns what it cannot read as it is)
                composition_to_mass(glycan_to_composition(glycan))
            if not glycan:
                raise ValueError
        except Exception:
            # A file's first row may be its header
            if n == 0 and path is not None and len(entries) > 1:
                continue
            unreadable.append(str(entry).strip())
            continue
        if glycan not in glycans:
            glycans.append(glycan)
    if unreadable:
        raise ValueError(f"The glycan database{' ' + os.path.basename(path) if path else ''} has entries that are neither a glycan structure (IUPAC-condensed, "
                         f"WURCS, GlycoCT, or a GlyTouCan ID) nor a composition (e.g., H5N4F1 or Hex5HexNAc4dHex1): " + ', '.join(unreadable[:5]) + (', ...' if len(unreadable) > 5 else ''))
    if not glycans:
        raise ValueError(f"The glycan database{' ' + os.path.basename(path) if path else ''} holds no glycans.")
    _GLYCAN_DATABASES[key] = glycans
    return glycans


def write_excel(df, target, sheet_name = 'Sheet1', index = False):
    """Writes a table into an .xlsx path or an open pd.ExcelWriter with openpyxl (text stays text: xlsxwriter, which pandas takes where installed, turns
    references into hyperlinks and leaves a cell empty where they are longer than Excel's 255 characters for a link), its header and index cells bold,
    framed, and centered as pandas wrote them before 3.0, which writes them plain"""
    import pandas as pd
    from openpyxl.styles import Alignment, Border, Font, Side
    if not isinstance(target, pd.ExcelWriter):
        with pd.ExcelWriter(target, engine = 'openpyxl') as writer:
            write_excel(df, writer, sheet_name, index)
        return
    df.to_excel(target, sheet_name = sheet_name, index = index)
    ws, side = target.sheets[sheet_name], Side(style = 'thin')
    # (the corner cell only where the index has a name, as pandas leaves it empty otherwise)
    cells = [ws.cell(1, j) for j in range(1 + index, df.shape[1] + 1 + index)] + ([ws.cell(1, 1)] if index and df.index.name else []) + ([ws.cell(i, 1) for i in range(2, len(df) + 2)] if index else [])
    for cell in cells:
        cell.font, cell.border, cell.alignment = Font(bold = True), Border(left = side, right = side, top = side, bottom = side), Alignment(horizontal = 'center', vertical = 'top')


# Column names of a transition list, as people and Skyline's small-molecule transition lists write them, with case, spaces, and punctuation dropped
TRANSITION_COLUMNS = {'name': ('name', 'precursorname', 'moleculename', 'molecule', 'glycanname', 'id', 'label'),
                      'glycan': ('glycan', 'structure', 'composition', 'iupac', 'glytoucanid', 'glytoucan'),
                      'mz': ('mz', 'precursormz', 'mzvalue', 'targetmz'),
                      'charge': ('charge', 'z', 'precursorcharge'),
                      'adduct': ('adduct', 'precursoradduct', 'ion'),
                      'rt': ('rt', 'retentiontime', 'explicitretentiontime', 'rtmin', 'retentiontimemin', 'apexrt', 'time'),
                      'rt_window': ('rtwindow', 'explicitretentiontimewindow', 'window', 'rtwindowmin', 'retentiontimewindow'),
                      'rt_tolerance': ('rttolerance', 'rtdeviation', 'retentiontimetolerance')}


def read_transition_list(source):
    """a transition list of the user's: glycans known to be in the runs, each at a retention time, which wrap_inference and wrap_inference_batch quantify from
    the survey scans wherever a run does not report them (transitions). Every entry needs a retention time and a glycan or an m/z: a glycan alone is searched
    at its ions (each charge state its mass allows, protonated or with the run's charge carrier), an m/z at that ion with its charge (given, or told by the
    glycan or an adduct); a glycan with an m/z is quantified at that m/z as that glycan\n
   | Arguments:
   | :-
   | source (string or list): path of a .csv, .tsv, or .xlsx file with a header row, or a list of dicts with the same keys. Columns are found by name (case,
   |                          spaces, and punctuation do not count; Skyline's small-molecule transition lists read as they are): name (Precursor Name,
   |                          Molecule Name), glycan (a structure in any notation glycowork's canonicalize_iupac reads, or a composition such as H5N4F1 or
   |                          Hex5HexNAc4dHex1; also Composition, Structure), m/z (Precursor m/z), charge (Precursor Charge, unsigned or signed), adduct
   |                          (Precursor Adduct, e.g., [M-2H]), RT (Explicit Retention Time, in minutes), RT window (Explicit Retention Time Window, its full
   |                          width in minutes; or RT tolerance, half of it; default 1 min). An entry with neither a glycan nor an m/z takes its name as its
   |                          glycan, an entry without a name its glycan as its name\n
   | Returns:
   | :-
   | Returns the entries as dicts of name, glycan (IUPAC-condensed string, composition dictionary, or None), mz (or None), charge (unsigned int or None), rt,
   | and rt_window (full width); a ValueError names every entry that cannot be read
   """
    from glycowork.motif.processing import canonicalize_composition, canonicalize_iupac, is_composition
    from glycowork.motif.tokenization import composition_to_mass, glycan_to_composition
    import ast
    import pandas as pd
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        if not os.path.isfile(path):
            raise ValueError(f'The transition list {path} does not exist.')
        if path.lower().endswith('.xls'):
            raise ValueError(f'The transition list {os.path.basename(path)} is an Excel 97-2003 workbook (.xls); save it as .xlsx or .csv.')
        if path.lower().endswith('.xlsx'):
            table = pd.read_excel(path, dtype = str)
        else:
            # Skyline writes comma- or tab-separated text whatever the file is called
            with open(path, encoding = 'utf-8-sig') as file:
                head = file.readline()
            sep = '\t' if path.lower().endswith('.tsv') or head.count('\t') > head.count(',') else ';' if head.count(';') > head.count(',') else ','
            table = pd.read_csv(path, dtype = str, sep = sep, encoding = 'utf-8-sig')
            if sep == ';':
                # (where Excel writes ;-separated CSV, numbers have a decimal comma)
                table = table.replace(r'^\s*(-?\d+),(\d+)\s*$', r'\1.\2', regex = True)
        name = os.path.basename(path)
    else:
        table, name = pd.DataFrame(list(source), dtype = object), None
    # each field's columns in the order of its names (a list of dicts may name a field in several ways)
    # (rows Excel writes without values, as ',,,', are no entries)
    table = table.dropna(how = 'all')
    keys = [(re.sub(r'[^a-z0-9]', '', str(c).lower()), c) for c in table.columns]
    columns = {field: [c for a in aliases for k, c in keys if k == a] for field, aliases in TRANSITION_COLUMNS.items()}
    if not columns['rt'] or not (columns['glycan'] or columns['mz'] or columns['name']):
        raise ValueError(f"The transition list{' ' + name if name else ''} needs a column of retention times (e.g., RT or Explicit Retention Time) and one of "
                         f"glycans (glycan, composition, or structure) or of m/z (m/z or Precursor m/z); its columns are: {', '.join(map(str, table.columns))}.")

    def value(row, field):
        # the field's first value in the row
        return next((x for x in (row[c] for c in columns[field]) if not (x is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, str) and not x.strip()))), None)

    def glycan_of(text):
        # a structure as IUPAC-condensed, a composition as a dictionary; None if it is neither
        try:
            if isinstance(text, dict) or text.startswith('{') and ':' in text:
                glycan = canonicalize_composition({str(k): int(v) for k, v in (text if isinstance(text, dict) else ast.literal_eval(text)).items() if int(v)})
                composition_to_mass(glycan)
            elif is_composition(text):
                glycan = canonicalize_composition(text)
                composition_to_mass(glycan)
            else:
                glycan = canonicalize_iupac(text)
                composition_to_mass(glycan_to_composition(glycan))
            return glycan or None
        except Exception:
            return None

    entries, unreadable = [], []
    for n, (_, row) in enumerate(table.iterrows()):
        given, label = value(row, 'glycan'), value(row, 'name')
        glycan = glycan_of(given if isinstance(given, dict) else str(given).strip()) if given is not None else None
        try:
            mz = float(value(row, 'mz')) if value(row, 'mz') is not None else None
            rt = float(value(row, 'rt'))
            charge = abs(int(float(value(row, 'charge')))) if value(row, 'charge') is not None else None
            window = float(value(row, 'rt_window')) if value(row, 'rt_window') is not None else 2 * float(value(row, 'rt_tolerance')) if value(row, 'rt_tolerance') is not None else 1.0
        except (TypeError, ValueError):
            unreadable.append(str(label or given or f'row {n + 1}'))
            continue
        # Without an m/z, a name is read as the glycan (Skyline names molecules by their compositions, as H5N4F1); with one it stays a name, as names such as
        # A2G2S2 read as compositions of other monosaccharides
        if given is None and label is not None and mz is None:
            glycan = glycan_of(str(label).strip())
        adduct = value(row, 'adduct')
        if charge is None and adduct is not None:
            # [M-2H]2-, [M+H+Na]2+, or Skyline's [M-2H]: the charge written after it, else its charge carriers counted
            ion = re.fullmatch(r'\s*\[M([^\]]*)\](\d*)([+-]?)\s*', str(adduct))
            if ion:
                carriers = re.findall(r'([+-])(\d*)(HCOO|HCO3|CH3COO|Formate|Acetate|NH4|Na|Li|Cl|K|H)(?![a-z\d])', ion.group(1))
                # (the net charge: a gained cation or a lost proton counts with its sign, a gained anion against it)
                charge = int(ion.group(2)) if ion.group(2) else abs(sum((1 if s == '+' else -1) * int(k or 1) * (1 if c in ('NH4', 'Na', 'Li', 'K', 'H') else -1) for s, k, c in carriers)) or None
        if (given is not None and glycan is None) or (glycan is None and (mz is None or charge is None)) or charge == 0 or window <= 0 or not np.isfinite(rt):
            unreadable.append(str(label or given or f'row {n + 1}'))
            continue
        entries.append({'name': str(label) if label is not None else format_composition(glycan) if isinstance(glycan, dict) else glycan or f'm/z {mz:.4f}',
                        'glycan': glycan, 'mz': mz, 'charge': charge, 'rt': rt, 'rt_window': window})
    if unreadable:
        raise ValueError(f"The transition list{' ' + name if name else ''} has entries without a retention time, without a glycan (structure or composition) or an "
                         f"m/z with its charge, or whose glycan cannot be read: " + ', '.join(unreadable[:5]) + (', ...' if len(unreadable) > 5 else ''))
    if not entries:
        raise ValueError(f"The transition list{' ' + name if name else ''} holds no entries.")
    return entries