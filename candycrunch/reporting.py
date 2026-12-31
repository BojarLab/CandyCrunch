"""Reports of a batch for the people whose samples it measured: wrap_inference_batch's feature table as one workbook with the glycan profile of every sample,
its glycowork motifs, sample checks against an internal standard, and every peak with what it is"""
import re
import numpy as np
import pandas as pd

# Notes of the peaks outside the glycan profile, by the flags of wrap_inference_batch (FLAG_NOTES); 'other class' names the glycan's class
PEAK_NOTES = {'in-source fragment': 'In-source fragment of a co-eluting glycan', 'peeling product': 'Peeling product of a larger O-glycan',
              'glucose oligomer': 'Glucose oligomer (hexose ladder from glycogen, starch, or dextrins)', 'other class': "not of the runs' glycan class"}
# A glycan by its class (glycowork's get_class), for the note of a glycan of another class than the runs'
CLASS_NAMES = {'N': 'N-glycan', 'O': 'O-glycan', 'free': 'Free oligosaccharide', 'lipid': 'Glycolipid glycan', 'lipid/free': 'Free or glycolipid glycan',
               'repeat': 'Repeating-unit glycan'}
# Mass analyzers by the spectra loaders' names of them (detected_ms1_trap, detected_trap)
ANALYZER_NAMES = {'linear': 'linear ion trap', 'amazon': '3D ion trap', 'orbitrap': 'Orbitrap', 'tof': 'TOF'}


def read_standard(text):
    """an internal standard as the CLI and the app take it: a composition (H5N3A2, Hex5HexNAc3Neu5Ac2, or as glycowork reads it), optionally followed by its
    charge and its RT in minutes, separated by commas (H5N3A2,-2,17.1)\n
   | Arguments:
   | :-
   | text (string): the standard as typed\n
   | Returns:
   | :-
   | Returns a dict of 'composition', 'charge' (None: from a feature of it), and 'rt' (None: likewise), as glycan_report's standards take it; raises
   | ValueError where the text reads as none
   """
    from glycowork.motif.processing import canonicalize_composition
    from glycowork.motif.tokenization import composition_to_mass
    parts = [p.strip() for p in text.split(',')]
    try:
        composition = canonicalize_composition(parts[0])
        if not composition:
            raise ValueError
        composition_to_mass(composition)
        return {'composition': composition, 'charge': int(parts[1]) if len(parts) > 1 and parts[1] else None, 'rt': float(parts[2]) if len(parts) > 2 and parts[2] else None}
    except (ValueError, KeyError):
        raise ValueError(f'{text}: expected a composition, optionally with its charge and RT in minutes (e.g., H5N3A2 or H5N3A2,-2,17.1)') from None


def glycan_report(features, runs, filepath = None, spectra_filepaths = None, standards = None, sample_names = None, modification = 'reduced',
                  sample_prep = 'underivatized', title = 'Glycan profiles', settings = None, drawings = True, linked_slope = 0.3, spectra = True, mass_tag = None,
                  sialic_derivatization = None):
    """the report of a batch: wrap_inference_batch's features as the glycan profile of every sample (structures, or compositions, summed over their peaks
    at different retention times, in % of the sample's glycan signal), glycowork's motifs per sample, sample checks, and every peak with a note on what is not in the
    profile; with an internal standard, each sample's glycan signal relative to it, and the standard (and any ion that comes with it) out of the profile; as
    each glycan's evidence, the diagnostic ions of the spectrum behind its best confidence and, with the batch's spectra, that spectrum annotated\n
   | Arguments:
   | :-
   | features (dataframe): the feature table of wrap_inference_batch; rows with a flag (in-source fragment, peeling product, glucose oligomer, other
   |                       class) or excluded (curation) stay out of the profile and are noted in the peaks
   | runs (dict): the per-file tables of wrap_inference_batch (its second output), by run; with spectra = True there, each glycan's spectrum is annotated
   | filepath (string): .xlsx file to write the report to; default:None (only the tables are returned)
   | spectra_filepaths (list): the runs' spectra files (as given to wrap_inference_batch), needed for standards; default:None
   | standards (list): internal standards spiked into every sample, each a composition (dict, or a string as H5N3A2 or Hex5HexNAc3Neu5Ac2) or a dict
   |                   {'composition': ..., 'charge': ..., 'rt': ..., 'name': ...} (charge and RT are taken from a feature of the composition where
   |                   missing, else the charge is the runs' first and the RT the standard's highest MS1 point); integrated in every run, the first is the
   |                   reference of the glycan amounts, and a feature that holds a constant ratio to it while the samples' glycan amounts differ (log slope
   |                   below linked_slope over at least 6 runs spanning a 5-fold range) is taken as part of the standard; default:None
   | sample_names (dict): names of the samples by run; default:None (the run names, in natural order)
   | modification (string or list): reducing end of the runs, as given to wrap_inference_batch, for formulas and theoretical m/z; default:'reduced'
   | sample_prep (string): derivatization of the runs, as given to wrap_inference_batch; default:'underivatized'
   | title (string): title of the report; default:'Glycan profiles'
   | settings (dict): settings of the batch to list in the report (e.g., glycan class, LC, mass analyzer); default:None
   | drawings (bool): whether the glycans sheet shows an SNFG drawing of each glycan; default:True
   | linked_slope (float): slope of a feature's log ratio to the standard against the log glycan amount below which it is part of the standard; default:0.3
   | spectra (bool): whether the workbook has a sheet of each glycan's annotated MS2 spectrum, where runs holds the spectra; default:True
   | mass_tag (float): mass of a 'custom' reducing-end label, as given to wrap_inference_batch; default:None
   | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization of the runs, as given to wrap_inference_batch; default:None\n
   | Returns:
   | :-
   | Returns a dict of dataframes: 'glycans' (one row per glycan by mass, isomers by retention time, then one column per sample), 'motifs', 'samples',
   | 'peaks' (in the same order), and 'spectra' (per glycan with a spectrum, in the order of glycans: the sample and peak of its evidence, and what annotating
   | its spectrum takes)
   """
    if features.empty:
        raise ValueError('No run of the batch has a glycan peak, so there is no glycan profile to report.')
    from glycowork.motif.processing import canonicalize_composition, get_class
    from glycowork.motif.tokenization import composition_to_mass, get_formula, get_ion_mzs, modification_formula_dict
    from glycowork.motif.annotate import quantify_motifs
    from candycrunch.differential import abundance_table, _row_label
    from candycrunch import __version__
    from candycrunch.utils import acidic_count, format_composition, rt_drift, run_labels
    # (with spectra = True the batch gives each run as its table and its spectra, the peaks behind each row)
    peak_lists = {r: t[1] for r, t in runs.items() if isinstance(t, tuple)}
    runs = {r: t[0] if isinstance(t, tuple) else t for r, t in runs.items()}
    # Runs in natural order (K2 before K10)
    run_cols = sorted([r for r in runs if r in features.columns], key = lambda r: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', str(r))])
    names = {r: (sample_names or {}).get(r, r) for r in run_cols}
    samples = [names[r] for r in run_cols]
    ends = list(modification) if isinstance(modification, (list, tuple)) else [modification]
    end = None if ends[0] in ('custom', 'unreduced') else ends[0]
    # A glycan as measured: the runs' reducing end with its label's mass_tag, or the one its feature names (another of the runs' ends, or a side product's
    # group on the free glycan), and its sialic acids as derivatized
    other = lambda e: isinstance(e, str) and (e in ends[1:] or e in REDUCING_END_GROUPS)
    own_end = lambda e: (e if e in modification_formula_dict else None) if other(e) else end
    group = lambda e: REDUCING_END_GROUPS.get(e, '') if other(e) else ''
    neutral = lambda c, e: composition_to_mass(c, sample_prep = sample_prep, modification = own_end(e), sialic_derivatization = sialic_derivatization, adduct = group(e) or None) + (0 if other(e) else mass_tag or 0)
    # (the (de)protonated ion of charge z: glycowork's ions of a mass come by charge, from 1 to z)
    ion_mz = lambda c, z, e = None: list(get_ion_mzs(neutral(c, e), max_charge = z).values())[abs(z) - 1]
    formula = lambda c, e = None: get_formula(c, sample_prep = sample_prep, modification = own_end(e), sialic_derivatization = sialic_derivatization, adduct = group(e) or None)
    mass = lambda c, e = None: neutral(c, e) if isinstance(c, dict) and c else np.nan
    feature_ends = features['reducing_end'] if 'reducing_end' in features.columns else pd.Series(None, index = features.index, dtype = object)
    flags = features['flag'].fillna('').astype(str) if 'flag' in features.columns else pd.Series('', index = features.index)
    excluded = features['excluded'].astype(bool) if 'excluded' in features.columns else pd.Series(False, index = features.index)
    note = pd.Series(['; '.join(f"{CLASS_NAMES.get(get_class(s) if isinstance(s, str) else '', 'Glycan')}, {PEAK_NOTES[f]}" if f == 'other class' else PEAK_NOTES.get(f, f)
                          for f in fl.split('; ') if f) for fl, s in zip(flags, features['top1_pred'])], index = features.index)
    note[excluded] = 'Excluded in curation'
    # Standards: their compositions, ions, and RTs, and the features that are them
    specs = []
    for s in standards or []:
        s = s if isinstance(s, dict) and 'composition' in s else {'composition': s}
        comp = canonicalize_composition(s['composition']) if isinstance(s['composition'], str) else dict(s['composition'])
        hits = features[[c == comp for c in features['composition']]]
        best = hits.loc[hits['n_files_ms2'].idxmax()] if len(hits) else None
        charge = int(s.get('charge') or (best['charge'] if best is not None else features['charge'].iloc[0]))
        # (a charge given without its sign has the runs' polarity)
        charge = abs(charge) * (-1 if (features['charge'] < 0).mean() >= 0.5 else 1)
        specs.append({'composition': comp, 'charge': charge, 'rt': s.get('rt') or (float(best['RT']) if best is not None else None), 'mz': ion_mz(comp, charge),
                      'name': s.get('name') or format_composition(comp, 'letters'), 'feature': best.name if best is not None and not s.get('rt') else None})
        note[[c == comp for c in features['composition']]] = f"Internal standard {specs[-1]['name']}"
    # Per run: the standards' integrated MS1 signal and apex, the run's integrated glycan signal (its (de)protonated rows integrated again at their
    # theoretical m/z and own RT), and the MS1 apex of every candidate glycan of the profile near its RT
    checks, analyzers = {r: {} for r in run_cols}, {}
    in_profile = (note == '') & ~excluded
    candidates = features.index[in_profile & np.array([isinstance(c, dict) and bool(c) for c in features['composition']])]
    cand_mz = [ion_mz(features.loc[i, 'composition'], int(features.loc[i, 'charge']), feature_ends[i]) for i in candidates]
    measured, genuine = pd.DataFrame(np.nan, index = candidates, columns = run_cols), pd.DataFrame(False, index = candidates, columns = run_cols)
    labels = [_row_label(s, c) for s, c in zip(features['top1_pred'], features['composition'])]
    if specs and spectra_filepaths:
        from candycrunch.prediction import load_spectra_filepath, extract_xic_areas, in_source_rows
        by_run = dict(zip(run_labels(spectra_filepaths), spectra_filepaths))
        for r in run_cols:
            df = load_spectra_filepath(by_run[r], extract_ms1 = True)
            if df.attrs.get('ms1') is None:
                raise ValueError(f"The internal standard is measured in the runs' MS1 survey scans, which {r} does not hold (as .mgf files and .xlsx spectra tables do not).")
            ms1, trap = df.attrs['ms1'][:4], df.attrs.get('detected_ms1_trap') in ('linear', 'amazon')
            # (an uncalibrated run reads its ions tens of ppm off, which its results are corrected by)
            if (offset := runs[r].attrs.get('mz_offset')):
                df['m/z'], ms1 = df['m/z'] / (1 + offset * 1e-6), (ms1[0], (ms1[1] / (1 + offset * 1e-6)).astype(ms1[1].dtype), *ms1[2:])
            analyzers[r] = (df.attrs.get('detected_ms1_trap'), df.attrs.get('detected_trap'))
            # Each feature's RT in this run: that of the run's row of it where the run reports it (of its structure, or composition, the one nearest to it on
            # the batch's reference clock), else the feature's RT taken back by the run's drift. The feature table's RTs are the reference file's, and a run
            # drifting by minutes from it was searched off its peaks
            model, run_rows = features.attrs.get('rt_drift', {}).get(r), runs[r]
            shift = lambda rts, comps: rt_drift(model, rts, [acidic_count(c) for c in comps]) if model else np.zeros(len(rts))
            local = features['RT'].values.astype(float)
            for _ in range(10):
                local = features['RT'].values.astype(float) - shift(local, features['composition'])
            own_rts = run_rows['RT'].values.astype(float)
            own_labels, aligned = np.array([_row_label(s, c) for s, c in zip(run_rows['top1_pred'], run_rows['composition'])], dtype = object), own_rts + shift(own_rts, run_rows['composition'])
            for k, (label, rt, value) in enumerate(zip(labels, features['RT'], features[r])):
                same = own_labels == label
                if pd.notna(value) and label is not None and same.any():
                    local[k] = own_rts[same][np.argmin(np.abs(aligned[same] - rt))]
            local = pd.Series(local, index = features.index)
            tol = 0.5 if trap else 0.02
            t = runs[r].reset_index()
            t = t[np.array([isinstance(c, dict) and bool(c) for c in t['composition']]) & t.get('adduct', pd.Series(None, index = t.index)).isna().values & (t['rel_abundance'] > 0).values
                  & ~in_source_rows(t, runs[r].attrs.get('accurate_survey', False))]
            row_ends = t['reducing_end'] if 'reducing_end' in t.columns else [None] * len(t)
            areas = extract_xic_areas(ms1, [ion_mz(c, z, e) for c, z, e in zip(t['composition'], t['charge'], row_ends)], t['RT'].values, charges = t['charge'].values,
                                      mz_tolerance = tol, weights = t['rel_abundance'].values, glycans = [formula(c, e) for c, e in zip(t['composition'], row_ends)]) if len(t) else np.zeros(0)
            checks[r].update({'signal': float(areas.sum()), 'ms2': len(df)})
            if len(candidates):
                # (apex heights, not areas, as integration bounds scatter more; whether the apex is a peak of its own is kept apart, as where a run's RT
                # shift puts the apex near the window's edge it fails that test but still measures the ion)
                found = extract_xic_areas(ms1, cand_mz, local[candidates].values, charges = features.loc[candidates, 'charge'].values,
                                          mz_tolerance = tol, search_window = 1.0)
                measured[r], genuine[r] = found[2], found[3]
            span = (float(df['RT'].min()), float(df['RT'].max()))
            for k, spec in enumerate(specs):
                center, window = (spec['rt'] if spec['feature'] is None else local[spec['feature']], 1.0) if spec['rt'] is not None else (sum(span) / 2, (span[1] - span[0]) / 2)
                area, apex, height = extract_xic_areas(ms1, [spec['mz']], [center], charges = [spec['charge']], mz_tolerance = tol, search_window = window,
                                                       glycans = [formula(spec['composition'])])[:3]
                # (ion-trap precursors read up to a few tenths of an m/z off)
                near = ((df['m/z'] - spec['mz']).abs() <= (0.6 if trap else tol)) & ((df['RT'] - apex[0]).abs() <= 1.5)
                checks[r].update({f'std{k}': float(area[0]), f'std{k}_rt': float(apex[0]) if area[0] > 0 else np.nan, f'std{k}_height': float(height[0]), f'std{k}_ms2': int(near.sum())})
        for k, spec in enumerate(specs):
            spec['found'] = any(checks[r][f'std{k}'] > 0 for r in run_cols)

    def profile_of(keep):
        return abundance_table(values[keep], run_cols)[0].set_index('glycan').reindex(columns = run_cols, fill_value = 0)

    def amounts(table):
        # Glycan signal per run relative to the first standard: the profile's share of the run's rows times their integrated signal, over the standard's
        return pd.Series({r: table[r].sum() / 100 * checks[r]['signal'] / checks[r]['std0'] if checks[r].get('std0', 0) > 0 else np.nan for r in run_cols})

    values = features.copy()
    table = profile_of(in_profile)
    amount, linked = pd.Series(dtype = float), {}
    if specs and spectra_filepaths and specs[0]['found']:
        amount = amounts(table)
        # A background that comes with the standard (an impurity of it, a by-product of its preparation, the reagents spiked with it, or carryover) holds a
        # constant ratio to it in nearly every run, also where a sample holds no glycan, while the samples' glycans follow their glycan amounts. Its share
        # is subtracted, not the glycan: the background is the ion's median ratio to the standard, and a run keeps what rises clearly above it (3 robust
        # standard deviations of the ratio, and 1.5-fold at least), so a glycan that is also the samples' own stays where they hold it
        stds = pd.Series({r: checks[r].get('std0_height', 0) for r in run_cols})
        usable = [r for r in run_cols if stds[r] > 0 and amount[r] > 0]
        for i in candidates:
            # whether the ion comes with the standard is judged on the runs where it has a peak of its own (an absent glycan's window holds noise, which keeps
            # a constant ratio to the standard too); what a run keeps of it, on every run where it was measured
            ratio = (measured.loc[i, usable] / stds[usable]).astype(float)
            own = ratio[genuine.loc[i, usable].values & (ratio > 0)]
            x = np.log10(amount[own.index].astype(float))
            if len(own) >= max(6, 2 / 3 * len(usable)) and x.max() - x.min() >= np.log10(5) and np.polyfit(x, np.log10(own), 1)[0] < linked_slope:
                floor = np.log10(own).median()
                cut = floor + max(3 * 1.4826 * (np.log10(own) - floor).abs().median(), np.log10(1.5))
                ratio = ratio[ratio > 0]
                # (a run where the ion was not measured keeps none of it: nothing shows it above the background there)
                kept = pd.Series(0.0, index = run_cols)
                kept[ratio.index] = np.where(np.log10(ratio) > cut, 1 - 10 ** floor / ratio, 0)
                values.loc[i, run_cols] = features.loc[i, run_cols].astype(float) * kept
                n = int((values.loc[i, run_cols].astype(float).fillna(0) > 0).sum())
                linked[i] = (10 ** floor, n)
                if n:
                    note[i] = f"Background of internal standard {specs[0]['name']} subtracted ({10 ** floor:.0%} of its signal in every sample); above it in {n} sample{'s' if n > 1 else ''}"
                else:
                    note[i] = f"Comes with internal standard {specs[0]['name']} ({10 ** floor:.0%} of its signal in every sample), none above it"
                    in_profile[i] = False
                    values.loc[i, run_cols] = features.loc[i, run_cols]
        if linked:
            table = profile_of(in_profile)
            amount = amounts(table)
    total = table.sum()
    table = table / total.replace(0, np.nan) * 100
    table.columns = samples
    # One row per glycan with its main ion (its most abundant feature), the RTs of its peaks, and glycowork's named motifs it carries
    feats = values[in_profile].assign(label = [_row_label(s, c) for s, c in zip(features.loc[in_profile, 'top1_pred'], features.loc[in_profile, 'composition'])])
    # Per glycan the row of its evidence: of its rows with MS2, the one of its best confidence (a composition: of most spectra), whose diagnostic ions
    # (supported_by) and spectrum the report shows, so evidence and confidence come from one spectrum
    from candycrunch.prediction import in_source_rows
    confidence, evidence = {}, {}
    for r in run_cols:
        t = runs[r]
        scores = t['confidence'] if 'confidence' in t.columns else pd.Series(np.nan, index = t.index)
        # (a row excluded in curation, in the app, is evidence of nothing, and nor is an in-source fragment the batch keeps beside the glycans)
        excluded = (t['excluded'].astype(bool).values if 'excluded' in t.columns else np.zeros(len(t), dtype = bool)) | in_source_rows(t, t.attrs.get('accurate_survey', False))
        for k, (s, c, x, n, out) in enumerate(zip(t['top1_pred'], t['composition'], scores, t['num_spectra'] if 'num_spectra' in t.columns else [1] * len(t), excluded)):
            if out:
                continue
            if isinstance(s, str) and pd.notna(x):
                confidence[s] = max(confidence.get(s, 0), float(x))
            g, rank = _row_label(s, c), (float(x) if pd.notna(x) else -1.0, float(n))
            if g is not None and n > 0 and (g not in evidence or rank > evidence[g][0]):
                evidence[g] = (rank, r, k)
    structures = [g for g in table.index if '(' in g]
    # glycowork's motifs per sample (quantify_motifs with its default feature set: each glycan's abundance times the times it carries the motif, identical
    # motif rows merged; a glycan known by its composition alone carries its monosaccharides), and per glycan the motifs of that table it carries
    empty = [s for s, r in zip(samples, run_cols) if not total[r] > 0]
    measured = [s for s in samples if s not in empty]
    if len(table) and measured:
        motif_table, counts = quantify_motifs(table[measured].fillna(0), return_counts = True)
        motif_table = motif_table.reindex(columns = samples)
        motifs = counts[[m for m in motif_table.index if m in counts.columns]] > 0
    else:
        motif_table, motifs = pd.DataFrame(columns = samples), pd.DataFrame()
    rows = []
    for g in table.index:
        f = feats[feats['label'] == g]
        main = f.loc[f[run_cols].fillna(0).mean(axis = 1).idxmax()]
        comp, z, structure, end_of = main['composition'], int(main['charge']), g if g in structures else '', feature_ends[main.name]
        e = evidence.get(g)
        support = runs[e[1]]['supported_by'].iat[e[2]] if structure and e and 'supported_by' in runs[e[1]].columns else ''
        rows.append({'Structure': structure, 'Composition': format_composition(comp, 'names'),
                     'Class': get_class(structure) if structure else '', 'Formula': formula(comp, end_of) + (f' + {mass_tag:g} Da label' if mass_tag and not other(end_of) else ''),
                     'Mass': mass(comp, end_of),
                     # (the ion measured: of the mode's usual adduct ions the one within 1 of its m/z, as MALDI's [M+Na]+, else the (de)protonated one)
                     'm/z (theoretical)': min([m for m in get_ion_mzs(neutral(comp, end_of), max_charge = z, adducts = ['Na+', 'K+', 'NH4+'] if z > 0 else ['Acetate', 'Formate', 'HCO3-']).values()
                                               if abs(m - main['m/z']) < 1] or [ion_mz(comp, z, end_of)], key = lambda m: abs(m - main['m/z'])),
                     'Charge': z, 'RT (min)': ', '.join(f'{x:.1f}' for x in sorted(f['RT'])),
                     'GlyTouCan ID': next((x for x in f.get('GlyTouCan_ID', []) if isinstance(x, str) and x), ''), 'Best confidence': confidence.get(structure, np.nan),
                     # (the residues placed and the readings, without the count of residues before them)
                     'Diagnostic ions': re.sub(r'^\d+/\d+ residues supported(: |; |$)', '', support) if isinstance(support, str) else '',
                     'Motifs': ', '.join(m for m in motifs.columns if motifs.loc[g, m]) if g in motifs.index else '', 'Samples detected': int((table.loc[g] > 0).sum()), 'Mean (%)': table.loc[g].mean(), 'Median (%)': table.loc[g].median(), '_composition': comp,
                     '_rt': f['RT'].min()})
    meta = pd.DataFrame(rows, index = table.index, columns = ['Structure', 'Composition', 'Class', 'Formula', 'Mass', 'm/z (theoretical)', 'Charge', 'RT (min)',
                                                              'GlyTouCan ID', 'Best confidence', 'Diagnostic ions', 'Motifs', 'Samples detected', 'Mean (%)', 'Median (%)', '_composition',
                                                              '_rt'])
    # By mass, isomers by retention time
    order = meta.sort_values(['Mass', '_rt'], kind = 'stable').index
    meta, table = meta.loc[order].drop(columns = '_rt'), table.loc[order]
    # Each glycan's evidence spectrum, annotated as the app annotates a run's spectrum: at the run's fragment tolerance (wrap_inference_batch's attrs, else
    # its default mass tolerance), with the reducing end of its row, metal-carrying fragments unless the row is (de)protonated, radical fragmentation
    # where the run used it, and permethylated glycans without cross-rings under collisional activation
    from candycrunch.analysis import precursor_metals, RADICAL_METHODS
    from candycrunch.prediction import crumbs_mass_dict, MZ_REF
    spectrum_rows = []
    for j, g in enumerate(order):
        if g not in evidence or evidence[g][1] not in peak_lists or not spectra:
            continue
        rank, r, k = evidence[g]
        t, peaks = runs[r], peak_lists[r][k]
        if not isinstance(peaks, dict) or not peaks:
            continue
        own = t['reducing_end'].iat[k] if 'reducing_end' in t.columns else None
        row_end = 'custom' if own == 'free' else own if isinstance(own, str) else end
        da, ppm = t.attrs.get('fragment_tolerance', (None, None))
        activation, adduct = t.attrs.get('activation'), t['adduct'].iat[k] if 'adduct' in t.columns else None
        kwargs = {'metal_cations': 'adduct' not in t.columns or (precursor_metals([adduct]) if isinstance(adduct, str) else False)}
        kwargs |= {'fragmentation_method': activation} if activation in RADICAL_METHODS else {'disable_X_cross_rings': True, 'disable_A_cross_rings': True} if sample_prep in ('permethylated', 'deuteropermethylated') else {}
        kwargs |= {'sialic_derivatization': sialic_derivatization} if sialic_derivatization is not None else {}
        preds = t['predictions'].iat[k] if 'predictions' in t.columns else None
        spectrum_rows.append({'Glycan': g if g in structures else format_composition(meta.loc[g, '_composition'], 'names'), 'Sample': names[r], 'RT (min)': float(t['RT'].iat[k]),
                              'Precursor m/z': float(t['m/z'].iat[k] if 'm/z' in t.columns else t.index[k]), 'Charge': int(t['charge'].iat[k]), 'Confidence': rank[0] if rank[0] >= 0 else np.nan,
                              '_glycan': j, '_annotation': {'structure': g, 'peaks': peaks, 'charge': int(t['charge'].iat[k]), 'tolerance': da or 300 * MZ_REF / 1e6,
                                                            'ppm': ppm, 'mass_tag': crumbs_mass_dict.get((row_end, sample_prep), 0) + (
                                                                (mass_tag or 0) if not isinstance(own, str) or own.startswith('custom') else 0), 'sample_prep': sample_prep,
                                                            'candidates': [p[0] for p in preds if p[0] != g] if g in structures and isinstance(preds, list) else [],
                                                            'ion_trap': ppm is None and (da or 1) > 0.1, 'kwargs': kwargs}})
    # (most abundant first)
    motif_table = motif_table[(motif_table.fillna(0) > 0).any(axis = 1)]
    motif_table = motif_table.loc[motif_table.mean(axis = 1).sort_values(ascending = False, kind = 'stable').index]
    # Samples
    sample_rows = []
    for r in run_cols:
        row = {'Sample': names[r], 'Run': r, 'MS2 spectra': checks[r].get('ms2'), 'Glycan peaks': int((values.loc[in_profile, r].fillna(0) > 0).sum()),
               'Glycans': int((table[names[r]].fillna(0) > 0).sum())}
        for k, spec in enumerate(specs if checks[r] else []):
            row.update({f"{spec['name']}: MS2 spectra": checks[r][f'std{k}_ms2'], f"{spec['name']}: RT (min)": checks[r][f'std{k}_rt'],
                        f"{spec['name']}: MS1 signal": checks[r][f'std{k}']})
        if len(amount):
            row['Glycan signal / standard'] = amount[r]
        sample_rows.append(row)
    sample_table = pd.DataFrame(sample_rows).dropna(axis = 1, how = 'all')
    if 'Glycan signal / standard' in sample_table.columns:
        sample_table['Relative glycan amount (median sample = 1)'] = sample_table['Glycan signal / standard'] / sample_table['Glycan signal / standard'].median()
    # Every peak, on the scale of its sample's glycan profile (the profile's peaks sum to 100)
    # (a glycan that also comes with the standard shows what rises above its background)
    vals = values[run_cols].astype(float).div(total.replace(0, np.nan), axis = 1) * 100
    vals.columns = samples
    theoretical = pd.Series([ion_mz(c, z, e) if isinstance(c, dict) and c else np.nan for c, z, e in zip(features['composition'], features['charge'], feature_ends)], index = features.index)
    # (a peak read as another ion than its (de)protonated one, a metal or anion adduct, keeps only its measured m/z)
    theoretical[(theoretical - features['m/z']).abs() > 1] = np.nan
    peak_table = pd.concat([pd.DataFrame({'Note': note, 'Structure': features['top1_pred'].fillna(''), 'Composition': [format_composition(c, 'names') for c in features['composition']],
                                          'Mass': [mass(c, e) for c, e in zip(features['composition'], feature_ends)], 'm/z (theoretical)': theoretical,
                                          'm/z (measured)': features['m/z'], 'Charge': features['charge'].astype(int), 'RT (min)': features['RT'],
                                          'GlyTouCan ID': features.get('GlyTouCan_ID', ''), 'Samples with MS2': features['n_files_ms2'],
                                          'Samples detected': (vals > 0).sum(axis = 1)}), vals.where(vals > 0)], axis = 1)
    peak_table = peak_table.sort_values(['Mass', 'RT (min)'], kind = 'stable').reset_index(drop = True)
    report = {'glycans': pd.concat([meta, table.where(table > 0)], axis = 1).reset_index(drop = True), 'motifs': motif_table.rename_axis('Motif').reset_index(),
              'samples': sample_table, 'peaks': peak_table,
              'spectra': pd.DataFrame(spectrum_rows, columns = ['Glycan', 'Sample', 'RT (min)', 'Precursor m/z', 'Charge', 'Confidence', '_glycan', '_annotation'])}
    # The settings, and what the runs tell of their acquisition where the caller does not give it: ion mode by the charges, mass analyzers where the spectra
    # were read, activation as the runs name it
    shown = {'CandyCrunch': __version__} | (settings or {})
    modes = {'negative' if z < 0 else 'positive' for z in features['charge']}
    named = lambda xs: ' and '.join(sorted({ANALYZER_NAMES[x] for x in xs if x in ANALYZER_NAMES}))
    ms1, ms2 = named(a[0] for a in analyzers.values()), named(a[1] for a in analyzers.values())
    activation = ' and '.join(sorted({str(runs[r].attrs['activation']) for r in run_cols if runs[r].attrs.get('activation')}))
    told = {'ion mode': ' and '.join(sorted(modes)), 'mass analyzer': (f'{ms1} (MS1 and MS2)' if ms1 == ms2 else ', '.join(f'{a} ({k})' for a, k in ((ms1, 'MS1'), (ms2, 'MS2')) if a)) if ms1 or ms2 else '',
            'activation': activation}
    shown |= {k: v for k, v in told.items() if v and k not in shown}
    reference = features.attrs.get('rt_reference')
    report['glycans'].attrs = {'title': title, 'settings': shown, 'standards': specs, 'samples': samples, 'empty': empty, 'reference': names.get(reference, reference),
                               'linked': [f"{format_composition(features.loc[i, 'composition'])} at m/z {theoretical[i] if theoretical[i] == theoretical[i] else features.loc[i, 'm/z']:.2f}, {features.loc[i, 'RT']:.1f} min, {f:.0%} of the standard's signal"
                                          + (f" (above it in {n} sample{'s' if n > 1 else ''})" if n else '') for i, (f, n) in linked.items()]}
    if filepath:
        write_report(report, filepath, drawings = drawings, spectra = spectra)
    return report


def write_report(report, filepath, drawings = True, spectra = True):
    """writes the report of glycan_report as an .xlsx workbook: About, Glycans (with SNFG drawings), Motifs, Samples, Peaks, and Spectra (each glycan's
    annotated MS2 spectrum, which its diagnostic ions link to)\n
   | Arguments:
   | :-
   | report (dict): what glycan_report returns
   | filepath (string): .xlsx file to write
   | drawings (bool): whether the glycans sheet shows an SNFG drawing of each glycan; default:True
   | spectra (bool): whether the workbook has the sheet of annotated spectra, where the report holds them; default:True
   """
    from openpyxl import Workbook
    from glycowork.motif.draw import add_svg_twins
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from candycrunch.utils import format_composition
    glycans, info = report['glycans'], report['glycans'].attrs
    samples, standards = info['samples'], info['standards']
    head, line = PatternFill('solid', fgColor = 'DCE6F0'), Border(bottom = Side(style = 'thin', color = '8EA9C8'))
    formats = {'Mass': '0.0000', 'm/z (theoretical)': '0.0000', 'm/z (measured)': '0.00', 'Precursor m/z': '0.00', 'RT (min)': '0.00', 'Best confidence': '0.00',
               'Confidence': '0.00', 'Mean (%)': '0.00', 'Median (%)': '0.00',
               'Glycan signal / standard': '0.000', 'Relative glycan amount (median sample = 1)': '0.000', 'MS2 spectra': '#,##0'}
    # (the standards' columns of the samples sheet)
    formats |= {f"{s['name']}: {k}": f for s in standards for k, f in (('MS2 spectra', '#,##0'), ('RT (min)', '0.00'), ('MS1 signal', '#,##0'))}
    # Widths in characters: these columns as wide as their longest entry up to the width given, the rest fixed
    fitted = {'Structure': 60, 'Note': 40, 'Composition': 30, 'Formula': 20, 'Diagnostic ions': 50, 'Motifs': 60, 'Run': 30, 'Motif': 30, 'Glycan': 40,
              'Sample': 20}
    widths = {'Mass': 10, 'Glycan signal / standard': 14, 'Relative glycan amount (median sample = 1)': 16}
    wrapped = ('Structure', 'Note', 'Diagnostic ions', 'Motifs', 'Glycan')
    shown_spectra = report.get('spectra', pd.DataFrame()) if spectra else pd.DataFrame()

    def lines(text, width, bold = False):
        # Lines a wrapped cell takes: its words filled into the column's width, in widths of '0' (plain text fits about a tenth more characters, bold
        # about as many)
        n, used = 1, 0
        for word in str(text).split(' '):
            if used and used + 1 + len(word) > width * (1 if bold else 1.1) - 1:
                n, used = n + 1, len(word)
            else:
                used += len(word) + (1 if used else 0)
        return n

    def sheet(name, df, number_format, first):
        ws = wb.create_sheet(name)
        width = {c: min(fitted[c], max([len(c), *(len(str(v)) for v in df[c] if isinstance(v, str))]) + 2) if c in fitted else widths.get(c, 7 if c in samples else 11)
                 for c in df.columns}
        for j, c in enumerate(df.columns, 1):
            cell = ws.cell(row = 1, column = j, value = c)
            cell.font, cell.fill, cell.border, cell.alignment = Font(bold = True), head, line, Alignment(wrap_text = True, vertical = 'bottom')
            ws.column_dimensions[get_column_letter(j)].width = width[c]
        # (rows as high as their wrapped text, as Excel sizes a row to its text only when it edits it, and the drawings set their rows' heights)
        ws.row_dimensions[1].height = 15 * max([lines(c, width[c], bold = True) for c in df.columns] or [1])
        for i, row in enumerate(df.itertuples(index = False), 2):
            for j, (c, v) in enumerate(zip(df.columns, row), 1):
                cell = ws.cell(row = i, column = j, value = None if isinstance(v, float) and np.isnan(v) else v.item() if isinstance(v, np.generic) else v)
                cell.number_format = formats.get(c, number_format if c in samples else 'General')
                cell.alignment = Alignment(wrap_text = c in wrapped, vertical = 'center')
            text = max([lines(v, width[c]) for c, v in zip(df.columns, row) if c in wrapped and isinstance(v, str)] or [1])
            if text > 1:
                ws.row_dimensions[i].height = 15 * text
        ws.freeze_panes = ws.cell(row = 2, column = first + 1)
        if len(df):
            ws.auto_filter.ref = f'A1:{get_column_letter(len(df.columns))}{len(df) + 1}'
        return ws

    wb = Workbook()
    ws = wb.active
    ws.title = 'About'
    listed = lambda xs: xs[0] if len(xs) == 1 else ' and '.join(xs) if len(xs) == 2 else ', '.join(xs[:-1]) + ', and ' + xs[-1]
    text = [(info['title'], 14), ('', 0),
            (f'{len(glycans)} glycans' + (', each with a full or partial structure,' if (glycans['Structure'] != '').all() else f' ({int((glycans["Structure"] != "").sum())} with a full or partial structure)') +
             f' across {len(samples)} samples; '
             f'{int((glycans["Samples detected"] >= len(samples) / 2).sum())} of them in at least half of the samples.', 0)]
    if info['empty']:
        text.append((f"{listed(info['empty'])} hold{'s' if len(info['empty']) == 1 else ''} no glycan of the profile; {'its column is' if len(info['empty']) == 1 else 'their columns are'} empty.", 0))
    if info['settings']:
        text.append(('Settings: ' + '; '.join(f'{k} {v}' for k, v in info['settings'].items()) + '.', 0))
    if info.get('reference'):
        own = [name for name, shown in (('Samples', standards), ('Spectra', len(shown_spectra))) if shown]
        text.append((f"Retention times of the Glycans and Peaks sheets are on the clock of {info['reference']}: the other samples' retention times were aligned to it by "
                     "the glycans they share" + (f"; the {' and '.join(own)} sheet{'s give' if len(own) > 1 else ' gives'} each sample's own" if own else '') + '.', 0))
    text += [('', 0), ('Sheets', 12),
             ("Glycans: one row per glycan (a structure's peaks at different retention times, or those of a composition without a structure, summed; their retention times are listed), "
              "by mass and, among isomers, by retention time, per sample in % of that sample's glycan signal, so every sample sums to 100. Mass is the neutral "
              "monoisotopic mass of the glycan as measured, with its reducing end; m/z is the theoretical m/z of its main ion; Best confidence is the calibrated "
              "probability that the structure is right, the best over the samples; Diagnostic ions are the fragments of that best spectrum that place each residue "
              "that could sit elsewhere (each residue with its fragments' m/z and Domon-Costello names), a fragment that only another "
              "placement explains ('against'), and, on ion traps, the linkage of a lone Neu5Ac as its [M-H-Neu5Ac]- ion reads" + (
              "; the cell links to that spectrum, annotated, in the Spectra sheet" if len(shown_spectra) else '') + "; Motifs are the motifs of the Motifs sheet it carries.", 0),
             ("Motifs: glycowork's motifs per sample (quantify_motifs, its named motifs and every monosaccharide and disaccharide): the abundance of each glycan, "
              "times the number of times it carries the motif, summed; a glycan known by its composition alone carries its monosaccharides, so where there is one, "
              "monosaccharides are counted as Hex, HexNAc, and so on for every glycan; motifs that every glycan carries alike are merged.", 0),
             ('Samples: per sample its glycan peaks and glycans' + (', its MS2 spectra, the internal standard, and the glycan signal relative to the standard.' if standards else '.'), 0),
             ('Peaks: every glycan peak by mass and retention time, with its theoretical and measured m/z and charge, per sample on the scale of the glycan profile. Note names '
              'what is not part of the profile (internal standards, in-source fragments, peeling products, glucose oligomers, and glycans of another class) and the '
              'background subtracted from a glycan that also comes with the standard.', 0)]
    if len(shown_spectra):
        text.append(("Spectra: for every glycan the MS2 spectrum of its best confidence (for a glycan known by its composition, that of its peak with the most MS2 scans), with "
                     "its sample, retention time, precursor m/z, and charge, annotated by CandyCrunch's CandyCrumbs: fragments in Domon-Costello nomenclature with "
                     "their SNFG cartoons, the diagnostic ions in lilac.", 0))
    if standards:
        s = standards[0]
        text += [('', 0), ('Internal standard', 12),
                 (f"{s['name']} ({format_composition(s['composition'], 'names')}, m/z {s['mz']:.2f} at charge {s['charge']}) " + (
                  "is integrated in every sample from its MS1 isotope envelope and left out of the profile. Glycan signal / standard: the sample's integrated glycan "
                  "signal over the standard's; the relative glycan amount scales it so that the median sample is 1." if s.get('found') else
                  "has no MS1 peak in any sample, so the samples' glycan amounts are not given."), 0)]
        if info['linked']:
            # (one line per ion: listed in one sentence, they ran on for lines)
            text.append(("Ions that come with the standard hold a constant ratio to it in every sample, also where a sample holds no glycan: that background is "
                         "subtracted, and a glycan keeps what rises clearly above it in a sample (3 robust standard deviations of its ratio to the standard, and "
                         "1.5-fold at least). These ions came with it:", 0))
            text += [(f'\u2022 {x}', 0) for x in info['linked']]
    text += [('', 0), ('Notation', 12),
             ('Structures in IUPAC-condensed notation, without the reducing-end label or alditol. Linkages the spectra do not resolve are written with their '
              'alternatives (b1-3/4) or ?; a residue in braces {} sits at an open position. Short compositions: H Hex, N HexNAc, F dHex (Fuc), A Neu5Ac, G Neu5Gc, '
              'S sulfate, P phosphate. Formula: the neutral glycan as measured, with its reducing end.', 0)]
    for i, (t, size) in enumerate(text, 1):
        cell = ws.cell(row = i, column = 1, value = t)
        cell.alignment = Alignment(wrap_text = True, vertical = 'top')
        if size:
            cell.font = Font(bold = True, size = size)
        ws.row_dimensions[i].height = 1.5 * size if size else 15 * lines(t, 150)
    ws.column_dimensions['A'].width = 150
    shown, svgs = glycans.drop(columns = ['_composition']), {}
    ws = sheet('Glycans', pd.concat([pd.DataFrame({'Drawing': [None] * len(shown)}), shown], axis = 1) if drawings else shown, '0.00', 2 if drawings else 1)
    if len(shown_spectra):
        # Each glycan's diagnostic ions link to its annotated spectrum (a glycan without them: the link alone)
        from openpyxl.worksheet.hyperlink import Hyperlink
        column = list(shown.columns).index('Diagnostic ions') + 1 + bool(drawings)
        for k, j in enumerate(shown_spectra['_glycan']):
            cell = ws.cell(row = j + 2, column = column)
            cell.value = cell.value or 'Annotated spectrum'
            cell.hyperlink = Hyperlink(ref = cell.coordinate, location = f"'Spectra'!A{k + 2}")
            cell.font = Font(color = '0563C1', underline = 'single')
    if drawings:
        # glycowork's SNFG drawings, one scale for every glycan, each with its vector twin for Excel 2016+ once the workbook is saved
        from glycowork.motif.draw import draw_glycans_in_sheet
        from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
        from openpyxl.drawing.xdr import XDRPositiveSize2D
        heights = {i: ws.row_dimensions[i].height or 15 for i in range(2, len(shown) + 2)}
        svgs = draw_glycans_in_sheet(ws, [structure or composition for structure, composition in zip(glycans['Structure'], glycans['_composition'])], 1)
        # (a row as high as its drawing or its text, whichever is higher, and each drawing in the middle of its row, as the text beside it)
        for i, h in heights.items():
            ws.row_dimensions[i].height = max(h, ws.row_dimensions[i].height or 15)
        for image in ws._images:
            cell = ws[image.anchor]
            offset = max(0, ws.row_dimensions[cell.row].height - image.height * 0.75) / 2
            image.anchor = OneCellAnchor(_from = AnchorMarker(col = cell.column - 1, row = cell.row - 1, rowOff = round(offset * 12700)),
                                         ext = XDRPositiveSize2D(round(image.width * 9525), round(image.height * 9525)))
    sheet('Motifs', report['motifs'], '0.0', 1)
    sheet('Samples', report['samples'], 'General', 1)
    sheet('Peaks', report['peaks'], '0.00', 2)
    if len(shown_spectra):
        # Each glycan's spectrum annotated as the app annotates it, drawn by Excel 2016+ from its vector twin, by other readers from its PNG at the size shown
        import struct
        from io import BytesIO
        from openpyxl.drawing.image import Image
        from openpyxl.utils import get_column_letter
        from candycrunch.analysis import plot_annotated_spectrum, spectrum_hits, supporting_ions

        class Picture(Image):
            # (openpyxl calls Pillow only to learn a PNG's size and to hand back its bytes, both of which are known here)
            def __init__(self, data, width, height):
                self.ref, self.width, self.height, self.format = BytesIO(data), width, height, 'png'

            def _data(self):
                return self.ref.getvalue()

        ws = sheet('Spectra', shown_spectra.drop(columns = ['_glycan', '_annotation']).assign(Spectrum = None), '0.00', 1)
        column = get_column_letter(len(shown_spectra.columns) - 1)
        for i, a in enumerate(shown_spectra['_annotation'], 2):
            hits = spectrum_hits(a['structure'], a['peaks'], a['charge'], a['tolerance'], mass_threshold_ppm = a['ppm'], mass_tag = a['mass_tag'],
                                 sample_prep = a['sample_prep'], **a['kwargs'])
            # the peaks that place a residue or tell the structure from the other candidates, and an a2-3 reading of a lone Neu5Ac on ion traps, as in the app
            # (where it cannot place a structure, its spectrum is drawn without diagnostic ions, as there)
            try:
                support = supporting_ions(a['structure'], a['peaks'], charge = a['charge'], candidates = a['candidates'], mass_tag = a['mass_tag'],
                                          sample_prep = a['sample_prep'], sialic_derivatization = a['kwargs'].get('sialic_derivatization')) if '(' in a['structure'] else None
            except Exception:
                support = None
            diagnostic = sorted({s[0] for e in support['residues'] for s in e['support']} | {s[0] for c in support['candidates'] for s in c['support']} |
                                {e['linkage'][0] for e in support['residues'] if a['ion_trap'] and e.get('linkage') and e['linkage'][2] == 'a2-3'} |
                                ({support['bisect'][0]} if a['ion_trap'] and support.get('bisect') and support['bisect'][2] == 'bisected' else set())) if support else None
            _, ax = plot_annotated_spectrum(a['structure'], list(a['peaks']), list(a['peaks'].values()), mass_threshold = a['tolerance'], charge = a['charge'],
                                            mass_tag = a['mass_tag'], sample_prep = a['sample_prep'], hit_dict = hits, diagnostic = diagnostic, figsize = (9, 3.6),
                                            label_fontsize = 7)
            png = ax.figure.to_png(dpi = 96)
            svgs[png] = ax.figure.to_svg().encode('utf-8')
            width, height = struct.unpack('>II', png[16:24])
            ws.add_image(Picture(png, width, height), f'{column}{i}')
            ws.row_dimensions[i].height = max(ws.row_dimensions[i].height or 15, height * 0.75)
            ws.column_dimensions[column].width = width / 7
    wb.save(filepath)
    add_svg_twins(filepath, svgs)


# Groups on the free glycan's reducing end of the side products wrap_inference reports at their own m/z, named in reducing_end (its default reducing_end_variants)
REDUCING_END_GROUPS = {'free': '', 'glycosylaminitol': 'NH3-O', 'glycosylamine': 'C5H4N2-O', 'free glycosylamine': 'NH-O', 'ethyl glycoside': 'C2H4'}
# CandyCrunch's settings in the terms of GlycoPOST's MIRAGE 2025 submission form (project type Glycomics MS 2025), its dropdown entries where it has them
MIRAGE_SAMPLES = {'N': 'N-linked oligosaccharides', 'O': 'O-linked oligosaccharides', 'free': 'Oligosaccharides', 'lipid': 'Glycolipids'}
MIRAGE_ENDS = {'reduced': 'Reduction to alditols', 'reduced_D': 'Reduction to alditols with borodeuteride', '2AA': '2-AA label', '2AB': '2-AB label',
               'procainamide': 'Procainamide label', 'PA': '2-PA label (pyridylamination)', 'APTS': 'APTS label', 'RFMS': 'RapiFluor-MS label',
               'InstantPC': 'InstantPC label', 'aminoxyTMT': 'aminoxyTMT label',
               'GirardP': "Girard's reagent P label", 'benzyl': 'Benzyl glycosides', 'glycolate': 'Oxidative release (glycolic acid of Ser)',
               'lactate': 'Oxidative release (lactic acid of Thr)', 'custom': 'Free reducing end'}
MIRAGE_PREPS = {'permethylated': 'Permethylation', 'deuteropermethylated': 'Permethylation (deuterated)', 'peracetylated': 'Peracetylation', 'deuteroperacetylated': 'Peracetylation (deuterated)'}
MIRAGE_LC = {'PGC': 'Porous graphitized carbon (PGC)', 'C18': 'Reversed phase (C18)', 'infusion': 'Direct infusion (no LC)'}
SIALIC_NAMES = {'EE': 'ethyl esterification', 'EEA': 'ethyl esterification and amidation', 'ME': 'methyl esterification', 'DMA': 'dimethylamidation',
                ('methylamide', 'methylamide'): 'methylamidation',
                'SALSA': 'linkage-specific alkylamidation (SALSA)', 'GQ': 'glycoqueuing (aniline)', 'GQ-d5': 'glycoqueuing (d5-aniline on a2-6, d0 on a2-3)',
                '3-NPH': '3-nitrophenylhydrazine derivatization (3-NPH)'}
MIRAGE_TAXA = ['Arabidopsis thaliana (Mouse-ear cress)', 'Caenorhabditis elegans', 'Drosophila melanogaster (Fruit fly)', 'Escherichia coli', 'Homo sapiens (Human)',
               'Mus musculus (Mouse)', 'Rattus rattus (Black rat)', "Saccharomyces cerevisiae (Baker's yeast)", 'Schizosaccharomyces pombe (Fission yeast)']


def mirage_report(runs, filepath = None, features = None, settings = None, files = None, title = 'Glycomics results', groups = None):
    """CandyCrunch's results as MIRAGE 2025 asks glycomics MS data to be reported (Lisacek et al. 2025, Mol Cell Proteomics), for GlycoPOST (project type
    Glycomics MS 2025) and other MIRAGE repositories: the values of GlycoPOST's MIRAGE presets that the settings and the runs give (peak list
    generation, glycomic search, glycomic annotation, quantification, and what they tell of the samples and the chromatography), every glycan peak with its
    retention time, precursor m/z and charge, theoretical m/z and mass error, MS level, structure or composition with its structure features, evidence, and
    abundance (glycomic annotation), and for several runs each glycan's abundances across them with their variance and outliers (quantification)\n
   | Arguments:
   | :-
   | runs (dict): result tables of wrap_inference by run (a table, or a tuple of table and spectra; m/z as index or column); rows excluded in curation (column
   |              excluded) are left out
   | filepath (string): .xlsx file to write the report to; default:None (only the tables are returned)
   | features (dataframe): the feature table of wrap_inference_batch, for the quantification across runs; features excluded in curation are left out; default:None
   | settings (dict): the keyword arguments the runs were made with (wrap_inference's or wrap_inference_batch's); default:None (wrap_inference's defaults)
   | files (list): the runs' spectra files, whose formats the report names; default:None
   | title (string): title of the report; default:'Glycomics results'
   | groups (dict): group of each run ({run: group}, as Compare groups gives them), whose runs the quantification's statistics are computed over
   |                separately, runs without a group left out of them; default:None (over all runs)\n
   | Returns:
   | :-
   | Returns a dict of dataframes: 'glycopost' (preset, section, field, value), 'annotation' (one row per glycan peak), and 'quantification' (one row per
   | feature; empty without features)
   """
    import contextvars
    import inspect
    import os
    from glycowork.motif.processing import get_class
    from glycowork.motif.tokenization import composition_to_mass
    from candycrunch import __version__
    from candycrunch.prediction import wrap_inference, wrap_inference_batch, mass_check, RUN_ADDUCTS, MZ_REF, TRANSITION_NOTE, glycans as vocabulary
    from candycrunch.utils import format_composition
    defaults = {k: p.default for f in (wrap_inference, wrap_inference_batch) for k, p in inspect.signature(f).parameters.items() if p.default is not inspect.Parameter.empty}
    s = defaults | {'glycan_class': 'N'} | {k: v for k, v in (settings or {}).items() if v is not None}
    runs = {r: (t[0] if isinstance(t, tuple) else t) for r, t in runs.items()}
    # (the app keeps each run's m/z as a column)
    runs = {r: t.set_index('m/z') if 'm/z' in t.columns else t for r, t in runs.items()}
    runs = {r: t[~t['excluded'].astype(bool)] if 'excluded' in t.columns else t for r, t in runs.items()}
    # (glycans of a transition list, quantified in the run or added to its results afterward)
    listed = any(t['notes'].fillna('').astype(str).str.startswith(TRANSITION_NOTE).any() for t in runs.values() if 'notes' in t.columns)
    classes = [s['glycan_class']] if isinstance(s['glycan_class'], str) else list(s['glycan_class'])
    ends = list(s['modification']) if isinstance(s['modification'], (list, tuple)) else [s['modification']]
    prep, tolerance, sialic = s['sample_prep'], s['ppm_thresh'] * MZ_REF / 1e6, s['sialic_derivatization']
    # What the runs tell: ion modes by their charges, activation, MS1-only and MS3 evidence, curation, fragment tolerances, precursor calibrations
    modes = sorted({'Negative' if z < 0 else 'Positive' for t in runs.values() for z in t['charge'].dropna()}) or ['Positive' if s['max_charge'] > 0 else 'Negative']
    activations = sorted({str(t.attrs['activation']) for t in runs.values() if t.attrs.get('activation')})
    ms1_only = any((t['num_spectra'].fillna(0) == 0).any() for t in runs.values() if 'num_spectra' in t.columns)
    ms3 = any(t['ms3'].apply(lambda x: isinstance(x, list) and len(x) > 0).any() for t in runs.values() if 'ms3' in t.columns)
    curated = sum(int(t['curation'].fillna('').astype(bool).sum()) for t in runs.values() if 'curation' in t.columns)
    calibrations = [t.attrs['precursor_calibration'] for t in runs.values() if t.attrs.get('precursor_calibration')]
    fragment_tolerances = sorted({f'{ppm:g} ppm' if ppm else f'{da:.2f} Da' for da, ppm in (t.attrs['fragment_tolerance'] for t in runs.values() if t.attrs.get('fragment_tolerance'))
                                  if da or ppm})
    formats = sorted({os.path.basename(f.rstrip('/\\')).split('.', 1)[-1].lower() for f in map(os.fspath, files or []) if '.' in os.path.basename(f.rstrip('/\\'))})
    taxon = str(s['taxonomy_filter']).replace('_', ' ')
    adducts = {'Negative': '[M-nH]n-, and formate, acetate, and HCO3- adducts', 'Positive': '[M+nH]n+, and Na+, K+, and NH4+ adducts (with orbitrap survey scans also Ca2+ and Mg2+)'}
    user_adducts = [s['adducts']] if isinstance(s['adducts'], str) else list(s['adducts'] or [])
    multiple = len(runs) > 1
    # (a batch's feature table names the run its RTs are on, and holds no drift where no run was aligned to it, as runs that share too few glycans)
    reference = features.attrs.get('rt_reference') if features is not None else None
    aligned = multiple and not (features is not None and features.attrs.get('rt_drift') == {})
    # (MALDI-TOF files, whose glycans have a q-value from their MS spectra, LC runs, or both, and whether any glycan was read from MS2 spectra)
    maldi = any('q_value' in t.columns for t in runs.values())
    lc = not maldi or any(len(t) and 'q_value' not in t.columns for t in runs.values())
    spectra = lc or any((t['num_spectra'].fillna(0) > 0).any() for t in runs.values() if 'num_spectra' in t.columns)
    aligned = aligned and lc
    rows = [
        ('Sample preparation', 'Defined sample', 'Sample name', '; '.join(MIRAGE_SAMPLES[c] for c in classes if c in MIRAGE_SAMPLES)),
        ('Sample preparation', 'Sample Processing – Modification', 'Type of modification', '; '.join(
            [f"Label of {s['mass_tag']:g} Da" if e == 'custom' and s.get('mass_tag') else MIRAGE_ENDS.get(e, str(e)) for e in ends if e] + ([MIRAGE_PREPS[prep]] if prep in MIRAGE_PREPS else []) + (
                [f'Sialic acid {SIALIC_NAMES.get(sialic, str(sialic))}'] if sialic else []))),
        ('Liquid chromatography', 'Column details & characteristics', 'Separation Mode', MIRAGE_LC.get(s['lc'], '') if lc else ''),
        ('Peak list generation', 'MS raw data processing software', 'Software name', 'CandyCrunch'),
        ('Peak list generation', 'MS raw data processing software', 'Software version', __version__),
        ('Peak list generation', 'MS raw data processing strategy', 'Strategy', '; '.join(
            (['Peak picking', 'De-isotoping', 'm/z calibration', 'Adduct deconvolution', 'Data filtering'] if not lc else
             ['Peak picking', 'De-isotoping', 'Precursor recalculation', 'm/z calibration', 'Charge state calculation', 'Adduct deconvolution', 'Data filtering']) +
            (['Retention time alignment'] if aligned else []))),
        ('Peak list generation', 'MS raw data processing strategy', 'Parameters',
         '; '.join(["each MALDI-TOF MS spectrum calibrated on its glycans and resolved into isotope envelopes"] * maldi + [
         f"MS2 spectra of one precursor m/z (within {s['ppm_thresh']:g} ppm) and chromatographic peak (within {s['rt_diff']:g} min) pooled into one peak; "
         "precursor m/z refined on the survey scans (monoisotopic peak, charge from the isotope spacing); the ions of one glycan at other charge states and "
         "with adducts combined" + ("; runs aligned by their retention time drift" if aligned else '') + (
             f"{',' if aligned else ';'} a glycan's peaks across runs within {s['intra_cat_thresh']:g} min" if multiple and s.get('intra_cat_thresh') is not None else '') + (
             f"; the Quantification sheet's retention times on the clock of {reference}, the run the others are aligned to" if reference else '')] * lc)),
        ('Peak list generation', 'Processed data file', 'Format', ', '.join(formats)),
        ('Glycomic search', 'Identification software', 'Software name', 'CandyCrunch'),
        ('Glycomic search', 'Identification software', 'Software version', __version__),
        ('Glycomic search', 'Identification software', 'Identification strategy',
         '. '.join(["Compositions matched to the isotope envelopes of the MALDI-TOF MS spectra, with q-values from masses no glycan has"] * maldi + [
         f"Structures predicted from each peak's MS2 spectra by CandyCrunch's deep learning model ({len(vocabulary):,} glycan structures) among the compositions "
         "that fit the precursor, checked by the annotation of their fragments (CandyCrumbs, Domon-Costello nomenclature) and by the biosynthetic context of "
         "the run's other glycans" + (f"; spectra the model does not name searched against glycowork's glycan database ({s['taxonomy_level']} {taxon})"
                                       if s['experimental'] else '') + (
             f"; the user's glycan database {'in place of' if s['database_mode'] == 'only' else 'beside'} glycowork's" if s['glycan_database'] is not None else '')] * spectra)),
        ('Glycomic search', 'Scoring algorithm', 'Scoring method/Score name',
         '; '.join(['q-value of each composition in the MALDI-TOF MS spectra'] * maldi + ['Calibrated confidence (probability that the reported structure is right); model probability of each candidate structure; annotation score (fragments explained)'] * spectra)),
        ('Glycomic search', 'Scoring algorithm', 'Software name', 'CandyCrunch'),
        ('Glycomic search', 'Scoring algorithm', 'Software version', __version__),
        ('Glycomic search', 'Glycomic Search', 'Taxonomy', next((t for t in MIRAGE_TAXA if t.lower().startswith(taxon.lower())), '') if s['taxonomy_level'] == 'Species' else ''),
        ('Glycomic search', 'Glycomic Search', 'Glycan modifications', '; '.join(
            (['Reduction'] if any(e in ('reduced', 'reduced_D') for e in ends) else []) + (['Permethylation'] if prep in ('permethylated', 'deuteropermethylated') else []) +
            (['Acetylation'] if prep in ('peracetylated', 'deuteroperacetylated') else []))),
        ('Glycomic search', 'Glycomic Search', 'Allowed adducts', '; '.join(adducts[m] for m in modes) + (f"; {', '.join(user_adducts)}" if user_adducts else '') +
         f"; up to charge {abs(s['max_charge'])}"),
        ('Glycomic search', 'Glycomic Search', 'Loss of small molecules', 'H2O'),
        ('Glycomic search', 'Glycomic Search', 'Glycan fragmentation', 'A; B; C; X; Y; Z' if spectra else ''),
        ('Glycomic search', 'Precursor-ion and fragment-ion mass tolerance for tandem MS', 'Precursor-ion mass tolerance', '' if not spectra else
         f"{s['ppm_thresh']:g} ppm of m/z {MZ_REF:g} ({tolerance:.2f} Da)" + (
             f"; with Orbitrap or TOF survey scans each run's own calibrated window, {'-'.join(dict.fromkeys(f'{f(c[1] for c in calibrations):.1f}' for f in (min, max)))} ppm"
             if calibrations else '')),
        ('Glycomic search', 'Precursor-ion and fragment-ion mass tolerance for tandem MS', 'Fragment-ion mass tolerance', '' if not spectra else
         ', '.join(fragment_tolerances) or {'orbitrap': '0.02 Da', 'other': '0.05 Da'}.get(s['trap'], f'{tolerance:.2f} Da')),
        ('Glycomic search', 'Glycomic Search', 'Thresholding and filtering', '; '.join(['q-value of at most 0.05' + ' in MALDI-TOF MS spectra' * spectra] * maldi + [
         f"Model probability of at least {s['pred_thresh']:g} among the isomers of a composition; annotation score above {s['crumbs_thresh']:g} (2 lower with "
         f"Orbitrap or TOF survey scans); structures of another glycan class from a model probability of {s['extra_thresh']:g}; with survey scans, a peak of its "
         "own in MS1 and, with Orbitrap or TOF survey scans, the isotope envelope of its composition" + (
             f"; compositions with {', '.join(sorted(s['filter_out']))} ignored" if s['filter_out'] else '')] * spectra)),
        ('Glycomic search', 'Glycomic Search', 'Any other relevant parameters', '' if not spectra else '; '.join(
            (["biosynthetic intermediates of the run's glycans imputed"] if s['supplement'] else []) +
            (['MS1-only peaks of glycans that other runs show by MS2 (gap filling)'] if multiple else []) +
            (['glycans of a transition list quantified from the survey scans'] if listed else []))),
        ('Glycomic annotation', 'Peak List & Identification Annotation', 'MS level', '; '.join((['MS1'] if ms1_only else []) + (['MS2'] if spectra else []) + (['MS3'] if ms3 else []))),
        ('Glycomic annotation', 'Peak List & Identification Annotation', 'Fragmentation type', '; '.join(activations) or ('CID' if s['trap'] in ('linear', 'amazon') else '')),
        ('Glycomic annotation', 'Peak List & Identification Annotation', 'Ion mode', '; '.join(modes)),
        ('Glycomic annotation', 'Validation', 'Manual curation and validation',
         f"{curated} peak{'s' if curated != 1 else ''} curated in CandyCrunch (structure reassigned or entered, area edited), as the Curation column of the Annotation "
         "sheet names" if curated else f"Every peak as CandyCrunch reports it, with its {' or '.join(['calibrated confidence'] * spectra + ['q-value'] * maldi)}"),
        ('Glycomic annotation', 'Validation', 'Structural ambiguity',
         "Structures in IUPAC-condensed notation; linkages the spectra do not resolve are written with their alternatives (b1-3/4) or ?, a residue at an open "
         "position in braces {}, and a glycan without a structure by its composition; the Structure features column of the Annotation sheet names each peak's level"),
        ('Quantification', 'Quantification method', 'Method', 'MS1 precursor intensity'),
        ('Quantification', 'Quantification method', 'Customizations',
         '. '.join(["Each glycan's isotope envelope integrated in every MALDI-TOF MS spectrum, its adduct ions summed; a file of several spectra gives the mean of its shares"] * maldi + [
         "Each glycan's MS1 isotope envelope integrated above baseline over its chromatographic peak, at every charge state and adduct ion of it, summed "
         "(the precursor intensities of its MS2 spectra where there are no survey scans)"] * lc)),
        ('Quantification', 'Quantification software', 'Software name', 'CandyCrunch'),
        ('Quantification', 'Quantification software', 'Software version', __version__),
        ('Quantification', 'Reference points', 'Standards', 'No standard used'),
        ('Quantification', 'Data normalization', 'Normalization method', 'TIC proportionate normalization'),
        ('Quantification', 'Data normalization', 'Description', "Each glycan in % of its run's summed glycan signal (in-source fragments kept apart)")]
    if features is not None:
        rows.append(('Quantification', 'Quantification Processing', 'Evaluation method',
                     f"Per glycan across the runs {'of each group ' if groups and any(groups.get(r) for r in runs) else ''}that show it: mean, standard "
                     'deviation, and coefficient of variation, and the runs whose log abundance lies more than 3.5 robust standard deviations from the median '
                     '(Quantification sheet)'))
    glycopost = pd.DataFrame([r for r in rows if r[3]], columns = ['Preset', 'Section', 'Field', 'Value'])
    # Every glycan peak: its ion as measured and as computed from its glycan (with the run's charge carriers), and its evidence
    carriers = contextvars.copy_context()
    carriers.run(RUN_ADDUCTS.set, tuple(user_adducts))

    def theoretical(mz, z, structure, composition, end, group = None):
        # (a side product of another reducing end, at its observed m/z: the free glycan plus its group)
        glycan = structure if structure and group is None else composition_to_mass(composition, sample_prep = prep, sialic_derivatization = sialic, adduct = group or None) if (
            isinstance(composition, dict) and composition) else None
        if glycan is None or not z:
            return np.nan
        ions = carriers.run(mass_check, mz, glycan, mode = 'negative' if z < 0 else 'positive', modification = end if group is None else None, sample_prep = prep,
                            mass_tag = s.get('mass_tag') if group is None else None,
                            double_thresh = 0, triple_thresh = 0, quadruple_thresh = 0, mass_tolerance = 1.0, permitted_charges = [abs(z)], sialic_derivatization = sialic)
        return min(ions, key = lambda m: abs(m - mz)) if ions else np.nan

    def level(structure):
        if not structure:
            return 'Composition'
        if '{' in structure:
            return 'Topology with residues at open positions'
        return 'Topology, linkages partly defined' if '?' in structure or '/' in structure else 'Fully defined structure'

    annotation = []
    for r, t in runs.items():
        for mz, row in t.iterrows():
            structure, composition, z = row.get('top1_pred'), row.get('composition'), row.get('charge')
            structure, z = structure if isinstance(structure, str) else '', int(z) if pd.notna(z) else 0
            own = row.get('reducing_end')
            end = own if isinstance(own, str) and own in ends else ends[0]
            theory = theoretical(float(mz), z, structure, composition, None if end == 'custom' else end, REDUCING_END_GROUPS.get(own) if isinstance(own, str) and own not in ends else None)
            spectra = int(row['num_spectra']) if pd.notna(row.get('num_spectra')) else 0
            support = row.get('supported_by')
            # (the m/z of the row's (de)protonated ion, which CandyCrunch reports at the monoisotopic m/z where survey scans merge the isotopes of a multiply charged
            # ion; its ppm_error is that of the precursor as measured)
            annotation.append({'Run': r, 'RT (min)': row.get('RT'), 'm/z': float(mz), 'Charge': z or np.nan, 'Adduct': row['adduct'] if isinstance(row.get('adduct'), str) else '',
                               'Theoretical m/z': theory, 'Mass error (ppm)': row.get('ppm_error', np.nan),
                               'MS level': 'MS2' if spectra else 'MS1', 'Fragmentation type': (t.attrs.get('activation') or '') if spectra else '',
                               'Ion mode': 'Negative' if z < 0 else 'Positive', 'MS2 spectra': spectra, 'Structure': structure,
                               'Composition': format_composition(composition, 'names') if isinstance(composition, dict) else '',
                               'Glycan class': CLASS_NAMES.get(get_class(structure), '') if structure else '',
                               'GlyTouCan ID': row['GlyTouCan_ID'] if isinstance(row.get('GlyTouCan_ID'), str) else '', 'Structure features': level(structure),
                               'Confidence': row.get('confidence', np.nan), **({'q-value': row['q_value']} if 'q_value' in t.columns else {}),
                               'Diagnostic ions': re.sub(r'^\d+/\d+ residues supported(: |; |$)', '', support) if isinstance(support, str) else '',
                               'Relative abundance (%)': row.get('rel_abundance', np.nan), 'Notes': row['notes'] if isinstance(row.get('notes'), str) else '',
                               'Curation': row['curation'] if isinstance(row.get('curation'), str) else ''})
    annotation = pd.DataFrame(annotation)
    if len(annotation) and not annotation['Curation'].astype(bool).any():
        annotation = annotation.drop(columns = 'Curation')
    # Per feature of the batch its abundance in every run, and over the runs that show it its variance and outliers; with groups, each group's runs side by
    # side and those statistics per group, as the spread among replicates is what tells how well a group agrees
    quantification = pd.DataFrame()
    # (features excluded in curation are left out, as their rows of the runs are)
    features = features[~features['excluded'].astype(bool)] if features is not None and 'excluded' in features.columns else features
    if features is not None and len(features):
        run_cols = [r for r in runs if r in features.columns]
        sets = {g: [r for r in run_cols if groups.get(r) == g] for g in dict.fromkeys(groups[r] for r in run_cols if groups.get(r))} if groups else {}
        sets = sets or {'': run_cols}
        run_cols = [r for members in sets.values() for r in members] + [r for r in run_cols if not any(r in members for members in sets.values())]
        shown = features[run_cols].astype(float).reset_index(drop = True)
        shown = shown.where(shown > 0)
        stats = {}
        for g, members in sets.items():
            part, prefix = shown[members], f'{g}: ' if g else ''
            logs = np.log10(part)
            center, spread = logs.median(axis = 1), 1.4826 * logs.sub(logs.median(axis = 1), axis = 0).abs().median(axis = 1)
            stats |= {f'{prefix}Runs detected': part.count(axis = 1).values, f'{prefix}Mean (%)': part.mean(axis = 1).values, f'{prefix}SD (%)': part.std(axis = 1).values,
                      f'{prefix}CV (%)': (part.std(axis = 1) / part.mean(axis = 1) * 100).values,
                      f'{prefix}Outlier runs': [', '.join(c for c in members if n >= 5 and d > 0 and np.isfinite(x[c]) and abs(x[c] - m) > 3.5 * d)
                                                for (_, x), n, m, d in zip(logs.iterrows(), part.count(axis = 1), center, spread)]}
        quantification = pd.concat([pd.DataFrame({
            'Structure': features['top1_pred'].fillna('').values, 'Composition': [format_composition(c, 'names') if isinstance(c, dict) else '' for c in features['composition']],
            'm/z': features['m/z'].values, 'Charge': features['charge'].values, 'RT (min)': features['RT'].values,
            'Flag': features['flag'].fillna('').values if 'flag' in features.columns else '', **stats}), shown], axis = 1)
    report = {'glycopost': glycopost, 'annotation': annotation, 'quantification': quantification}
    if filepath:
        write_mirage(report, filepath, title = title, runs = len(runs), software = f'CandyCrunch {__version__}')
    return report


def write_mirage(report, filepath, title = 'Glycomics results', runs = 1, software = 'CandyCrunch'):
    """writes the report of mirage_report as an .xlsx workbook: About, GlycoPOST (the values of its MIRAGE presets), Annotation, and Quantification\n
   | Arguments:
   | :-
   | report (dict): what mirage_report returns
   | filepath (string): .xlsx file to write
   | title (string): title of the report; default:'Glycomics results'
   | runs (int): number of runs; default:1
   | software (string): the software and version that made the results; default:'CandyCrunch'
   """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    head, line = PatternFill('solid', fgColor = 'DCE6F0'), Border(bottom = Side(style = 'thin', color = '8EA9C8'))
    formats = {'RT (min)': '0.00', 'Theoretical m/z': '0.0000', 'Mass error (ppm)': '0.0', 'Confidence': '0.00',
               'Relative abundance (%)': '0.00', 'm/z': '0.0000', 'Mean (%)': '0.00', 'SD (%)': '0.00', 'CV (%)': '0.0'}
    # Widths in characters: these columns as wide as their longest entry up to the width given, the rest as wide as their header
    fitted = {'Value': 90, 'Field': 34, 'Section': 40, 'Preset': 22, 'Structure': 60, 'Composition': 30, 'Diagnostic ions': 50, 'Notes': 40, 'Run': 30,
              'Structure features': 24, 'Glycan class': 24, 'Outlier runs': 40, 'Curation': 30, 'Flag': 20}
    wrapped = ('Value', 'Structure', 'Diagnostic ions', 'Notes', 'Outlier runs')
    quantified = len(report['quantification']) > 0
    grouped = any(str(c).endswith(': Mean (%)') for c in report['quantification'].columns)
    wb = Workbook()
    ws = wb.active
    ws.title = 'About'
    text = [(title, 14), ('', 0),
            (f'{len(report["annotation"])} glycan peaks of {runs} run{"s" if runs != 1 else ""} by {software}, reported as MIRAGE 2025 asks glycomics mass '
             'spectrometry data to be reported (Lisacek et al. 2025, Mol Cell Proteomics, doi:10.1016/j.mcpro.2025.101473).', 0), ('', 0), ('GlycoPOST', 12),
            ('In a GlycoPOST project of type Glycomics MS 2025, this workbook is the identification results file: its Annotation sheet holds the glycomic '
             'annotation (retention time, precursor m/z and charge, mass data, glycans, and their structure features)' + (
                 ', its Quantification sheet the data variance and outliers' if quantified else '') +
             ". The GlycoPOST sheet holds the values of the submission form's MIRAGE presets (Sample preparation, Liquid chromatography, Peak list generation, "
             'Glycomic search, Glycomic annotation, Quantification) that the runs and their settings give, each under the preset, section, and field GlycoPOST '
             "names it by; the samples' origin, their preparation before release, and the LC column and gradient come from the lab's protocol.", 0),
            ('', 0), ('Sheets', 12),
            ('GlycoPOST: preset, section, field, and value for the submission form; several entries of one dropdown field are separated by semicolons.', 0),
            ('Annotation: one row per glycan peak of every run, with its retention time, the m/z of its (de)protonated ion and its charge (the monoisotopic m/z '
             'where the survey scans merge the isotopes of a multiply charged ion), the adduct observed where the ion was another, the theoretical m/z, the mass '
             'error of the precursor as measured (ppm), the MS level of its evidence (MS1 for a peak known from its survey scans alone), fragmentation type, ion mode, number of MS2 spectra, '
             'structure (IUPAC-condensed) or composition, glycan class, GlyTouCan ID, structure features (composition, topology with residues at open positions, '
             'topology with linkages partly defined, or fully defined structure), calibrated confidence, diagnostic ions (the fragments that place each residue '
             "that could sit elsewhere), relative abundance in % of the run's glycan signal, and notes.", 0)]
    if quantified:
        text.append(('Quantification: one row per glycan feature of the batch (a structure, or a composition without one, at one retention time across the runs), '
                     "its abundance in every run in % of the run's glycan signal, " + ('and per group of runs (as Compare groups gives them) the number of its runs that '
                     'show it and over those runs ' if grouped else 'the number of runs that show it, and over those runs ') + 'its mean, standard deviation, '
                     'coefficient of variation, and outlier runs (log abundance more than 3.5 robust standard deviations from the median, with at least 5 runs).', 0))
    for i, (t, size) in enumerate(text, 1):
        cell = ws.cell(row = i, column = 1, value = t)
        cell.alignment = Alignment(wrap_text = True, vertical = 'top')
        if size:
            cell.font = Font(bold = True, size = size)
        ws.row_dimensions[i].height = 1.5 * size if size else 15 * max(1, -(-len(t) // 160))
    ws.column_dimensions['A'].width = 150
    for name, key, first in (('GlycoPOST', 'glycopost', 0), ('Annotation', 'annotation', 3), ('Quantification', 'quantification', 2)):
        df = report[key]
        if key == 'quantification' and not quantified:
            continue
        ws = wb.create_sheet(name)
        # (a group's statistics are formatted as those over all runs, Mean (%) of group: Mean (%), and headed on two lines, the group above; a header shares its
        # cell with the filter button, about 2 characters wide)
        heads = {c: str(c).rsplit(': ', 1) for c in df.columns}
        kinds = {c: h[-1] for c, h in heads.items()}
        width = {c: min(fitted[kinds[c]], max([max(map(len, heads[c])) + 2, *(len(str(v)) for v in df[c] if isinstance(v, str))]) + 2) if kinds[c] in fitted else
                 max(9, min(max(map(len, heads[c])) + 4, 22)) for c in df.columns}
        for j, c in enumerate(df.columns, 1):
            cell = ws.cell(row = 1, column = j, value = '\n'.join(heads[c]))
            cell.font, cell.fill, cell.border, cell.alignment = Font(bold = True), head, line, Alignment(wrap_text = True, vertical = 'bottom')
            ws.column_dimensions[get_column_letter(j)].width = width[c]
        # (the header row as high as its tallest header)
        ws.row_dimensions[1].height = 15 * max([sum(-(-(len(t) + 2) // max(width[c] - 1, 1)) for t in heads[c]) for c in df.columns] or [1])
        for i, row in enumerate(df.itertuples(index = False), 2):
            for j, (c, v) in enumerate(zip(df.columns, row), 1):
                cell = ws.cell(row = i, column = j, value = None if isinstance(v, float) and np.isnan(v) else v.item() if isinstance(v, np.generic) else v)
                cell.number_format = formats.get(kinds[c], '0.00' if isinstance(v, float) else 'General')
                cell.alignment = Alignment(wrap_text = kinds[c] in wrapped, vertical = 'center')
            # (rows as high as their wrapped text, as Excel sizes a row to its text only when it edits it)
            lines = max([-(-len(v) // max(width[c] - 2, 1)) for c, v in zip(df.columns, row) if kinds[c] in wrapped and isinstance(v, str)] or [1])
            if lines > 1:
                ws.row_dimensions[i].height = 15 * lines
        ws.freeze_panes = ws.cell(row = 2, column = first + 1)
        if len(df):
            ws.auto_filter.ref = f'A1:{get_column_letter(len(df.columns))}{len(df) + 1}'
    wb.save(filepath)
