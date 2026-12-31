import os
import re
import struct
import zipfile
import numpy as np
import pandas as pd
import pytest
from glycowork.motif.tokenization import composition_to_mass, get_ion_mzs, PROTON_MASS
import candycrunch
import candycrunch.prediction
from candycrunch import cli
from candycrunch.reporting import glycan_report

# name: (structure, composition, charge, RT, height at amount 1, flag); STD is spiked into every sample at one amount, LINKED comes with it at a constant
# ratio (as the core 1 disaccharide with Jin's standard), MIXED has such a background too but is also the samples' own (60 x amount^1.5: notable only in the
# samples richest in glycans, as Gal(b1-3)GalNAc in the colon set), and
# the others follow the sample's glycan amount
GLYCANS = {'G1': ('Neu5Ac(a2-3)Gal(b1-3)GalNAc', {'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}, -1, 13.6, 4e4, ''),
           'G2': ('GlcNAc(b1-3)[Neu5Ac(a2-6)]GalNAc', {'HexNAc': 2, 'Neu5Ac': 1}, -1, 12.0, 8e4, ''),
           'G3': ('Gal(b1-3)[GlcNAc(b1-6)]GalNAc', {'Hex': 1, 'HexNAc': 2}, -1, 11.4, 2e4, ''),
           'G4': ('Fuc(a1-2)Gal(b1-3)GalNAc', {'Hex': 1, 'HexNAc': 1, 'dHex': 1}, -1, 21.1, 1e4, ''),
           'GLC': ('Glc(a1-4)Glc(a1-4)Glc', {'Hex': 3}, -1, 12.8, 1e4, 'glucose oligomer'),
           'STD': ('Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc', {'Hex': 5, 'HexNAc': 3, 'Neu5Ac': 2}, -2, 17.1, 5e4, ''),
           'LINKED': ('Gal(b1-3)GalNAc', {'Hex': 1, 'HexNAc': 1}, -1, 8.5, 5e3, ''),
           'MIXED': ('Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', {'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}, -1, 11.4, 4e3, ''),
           'COMP': (None, {'Hex': 2, 'HexNAc': 3, 'dHex': 2, 'Neu5Ac': 1, 'S': 1}, -2, 15.5, 1.5e4, '')}
AMOUNTS = dict(zip([f'run{k}' for k in range(1, 9)], np.logspace(-1, 1.5, 8)))


def ion(c, z):
    return (composition_to_mass(c, modification = 'reduced') + z * PROTON_MASS) / abs(z)


def height(name, run):
    rng = np.random.default_rng(int(run[3:]) * 10 + list(GLYCANS).index(name))
    base = GLYCANS[name][4] * (1 if name in ('STD', 'LINKED', 'MIXED') else AMOUNTS[run]) + (60 * AMOUNTS[run] ** 1.5 if name == 'MIXED' else 0)
    return base * rng.lognormal(0, 0.1)


def survey_scans(run):
    """ion-trap-like survey scans (one every 0.02 min): each glycan a Gaussian peak in time (sigma 0.06 min) with its first isotopes, on a low noise floor;
    run2's survey scans miss LINKED, which the batch still reports there (a run where the report cannot measure the ion keeps none of it)"""
    rng = np.random.default_rng(int(run[3:]))
    rts = np.arange(0, 30, 0.02)
    mzs, ints, offsets = [], [], [0]
    for t in rts:
        scan = {round(m, 2): v for m, v in zip(rng.uniform(380, 1200, 60), rng.uniform(20, 60, 60))}
        for name, (_, comp, z, rt, _, _) in GLYCANS.items():
            h = height(name, run) * np.exp(-(t - rt) ** 2 / (2 * 0.06 ** 2)) * (name != 'LINKED' or run != 'run2')
            if h > 1:
                for k, share in enumerate((1, 0.6, 0.25)):
                    scan[round(ion(comp, z) + k * 1.00336 / abs(z), 4)] = scan.get(round(ion(comp, z) + k * 1.00336 / abs(z), 4), 0) + h * share
        keys = sorted(scan)
        mzs.extend(keys)
        ints.extend(scan[k] for k in keys)
        offsets.append(len(mzs))
    return rts, np.array(mzs), np.array(ints), np.array(offsets)


def batch():
    """wrap_inference_batch-like output: per run its rows (% of the run's signal), and the feature table"""
    runs = {}
    for run in AMOUNTS:
        rows = [(ion(comp, z), s, 0.9, comp, z, rt + 0.05 * int(run[3:]) % 3, height(name, run), None, '')
                for name, (s, comp, z, rt, _, _) in GLYCANS.items() if name not in ('G4',) or AMOUNTS[run] > 1]
        t = pd.DataFrame(rows, columns = ['m/z', 'top1_pred', 'confidence', 'composition', 'charge', 'RT', 'rel_abundance', 'adduct', 'notes']).set_index('m/z')
        t['rel_abundance'] = t['rel_abundance'] / t['rel_abundance'].sum() * 100
        runs[run] = t
    features = pd.DataFrame([{'top1_pred': s, 'm/z': ion(comp, z) - 0.3 / abs(z), 'RT': rt, 'charge': z, 'composition': comp, 'GlyTouCan_ID': None,
                              'n_files_ms2': len(AMOUNTS), 'flag': flag} for name, (s, comp, z, rt, _, flag) in GLYCANS.items()])
    for run, t in runs.items():
        features[run] = [t.loc[[s == x if isinstance(s, str) else pd.isna(x) for x in t['top1_pred']], 'rel_abundance'].sum() or np.nan for s in features['top1_pred']]
        features[f'evidence_{run}'] = 'ms2'
    return features, runs


def test_glycan_report(tmp_path, monkeypatch):
    features, runs = batch()

    def load(path, extract_ms1 = False):
        # three MS2 spectra of the standard, and the run's survey scans
        df = pd.DataFrame({'m/z': [ion(GLYCANS['STD'][1], -2) - 0.3] * 3, 'RT': [17.0, 17.1, 17.2]})
        df.attrs = {'ms1': survey_scans(os.path.basename(path)[:-3]), 'detected_ms1_trap': 'linear'}
        return df

    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', load)
    path = tmp_path / 'report.xlsx'
    report = glycan_report(features, runs, str(path), spectra_filepaths = [str(tmp_path / f'{r}.cc') for r in AMOUNTS], standards = ['H5N3A2'],
                           sample_names = {r: r.replace('run', 'S') for r in AMOUNTS}, title = 'Test', settings = {'glycan class': 'O'})
    glycans, samples = report['glycans'], [f'S{k}' for k in range(1, 9)]
    # The profile: the glycans, also the one known by its composition alone, not the standard, the ion that only comes with it, or the glucose oligomer;
    # every sample sums to 100
    assert set(glycans['Structure']) == {GLYCANS[g][0] for g in ('G1', 'G2', 'G3', 'G4', 'MIXED')} | {''}
    assert glycans.loc[glycans['Structure'] == '', 'Composition'].tolist() == ['Hex2HexNAc3Neu5Ac1S1dHex2']
    assert np.allclose(glycans[samples].fillna(0).sum(), 100)
    assert glycans.loc[glycans['Structure'] == GLYCANS['G2'][0], 'Composition'].item() == 'HexNAc2Neu5Ac1' and 'Composition (short)' not in glycans.columns
    notes = dict(zip(report['peaks']['Structure'], report['peaks']['Note']))
    assert notes[GLYCANS['STD'][0]].startswith('Internal standard') and notes[GLYCANS['LINKED'][0]].startswith('Comes with internal standard')
    assert notes[GLYCANS['GLC'][0]].startswith('Glucose oligomer') and notes[GLYCANS['G1'][0]] == ''
    # A glycan with the standard's background keeps only what rises clearly above it (the ratio scatters ~15% here, so 1.6-fold in S7 does not): nothing
    # in the samples with little glycan, its own share in the richest
    assert notes[GLYCANS['MIXED'][0]].startswith('Background of internal standard')
    mixed = glycans.set_index('Structure').loc[GLYCANS['MIXED'][0], samples]
    assert mixed[samples[:5]].isna().all() and mixed['S8'] > 0
    # (the share of MIXED's own signal that S8 keeps: its profile value over the batch's value of it, both as shares of the run's profile signal)
    profile = [GLYCANS[g][0] for g in ('G1', 'G2', 'G3', 'G4', 'MIXED')]
    batch_share = features.loc[features['top1_pred'] == GLYCANS['MIXED'][0], 'run8'].item() / features.loc[features['top1_pred'].isin(profile) | features['top1_pred'].isna(), 'run8'].sum()
    kept = mixed['S8'] / 100 * (1 - batch_share) / (batch_share * (1 - mixed['S8'] / 100))
    assert abs(kept - 60 * AMOUNTS['run8'] ** 1.5 / (4e3 + 60 * AMOUNTS['run8'] ** 1.5)) < 0.15
    # The glycan amount relative to the standard follows the samples' amounts
    amount = report['samples'].set_index('Sample')['Glycan signal / standard']
    assert np.corrcoef(np.log(amount[samples]), np.log(list(AMOUNTS.values())))[0, 1] > 0.98
    assert (report['samples']['H5N3A2: MS2 spectra'] == 3).all()
    # glycowork's motifs per sample: core 3 is the abundance of the glycans carrying it, and the glycans name their motifs
    motifs = report['motifs'].set_index('Motif')
    core3 = glycans[glycans['Motifs'].str.contains('Oglycan_core3')][samples].fillna(0).sum()
    assert np.allclose(motifs.loc['Oglycan_core3', samples], core3) and {'Oglycan_core1', 'Oglycan_core2'} <= set(motifs.index)
    # the glycan known by its composition alone carries its monosaccharides, which the Motifs sheet counts (its dHex as Fuc, where glycowork merges the two rows)
    carried = set(glycans.loc[glycans['Structure'] == '', 'Motifs'].item().split(', '))
    assert {'Neu5Ac', 'S'} <= carried and carried & {'Fuc', 'dHex'} and 'S' in motifs.index
    # at glycowork's default feature set: its named motifs and the monosaccharides and disaccharides ('exhaustive')
    from glycowork.glycan_data.loader import motif_list
    assert set(motifs.index) - set(motif_list['motif_name'])
    # The workbook, with a drawing per glycan
    from openpyxl import load_workbook
    wb = load_workbook(path)
    assert wb.sheetnames == ['About', 'Glycans', 'Motifs', 'Samples', 'Peaks']
    about = ' '.join(str(c.value) for c in wb['About']['A'])
    assert 'Ions that come with the standard' in about
    # What the runs tell of their acquisition fills in the settings the caller left out: the ion mode by the charges, the analyzer by the spectra read
    assert 'glycan class O; ion mode negative; mass analyzer linear ion trap (MS1).' in about
    # The standard's columns of the samples sheet in their formats, its header row as high as its longest header
    header = {c.value: c.column for c in wb['Samples'][1]}
    assert wb['Samples'].cell(row = 2, column = header['H5N3A2: RT (min)']).number_format == '0.00' and wb['Samples'].row_dimensions[1].height >= 45
    # Every glycans row as high as its drawing and the lines of its motifs
    ws = wb['Glycans']
    j = next(c.column for c in ws[1] if c.value == 'Motifs')
    width = ws.column_dimensions[ws.cell(row = 1, column = j).column_letter].width
    assert all(ws.row_dimensions[i].height >= 15 * len(ws.cell(row = i, column = j).value) / (1.1 * width) for i in range(2, ws.max_row + 1))
    # The version of the CandyCrunch that wrote it, whatever the caller lists
    assert f'CandyCrunch {candycrunch.__version__};' in ' '.join(str(c.value) for c in wb['About']['A'])
    # Rows by mass, isomers by retention time, in both tables
    order = list(zip(glycans['Mass'], [float(x.split(', ')[0]) for x in glycans['RT (min)']]))
    assert order == sorted(order) and glycans['Mass'].notna().all()
    peaks = report['peaks']
    assert list(zip(peaks['Mass'], peaks['RT (min)'])) == sorted(zip(peaks['Mass'], peaks['RT (min)']))
    # One scale for every drawing: a monosaccharide is the same size in every row (the size shown is the drawing's extent in the sheet; openpyxl reads back
    # each picture at its own size)
    with zipfile.ZipFile(path) as z:
        targets = {re.search(r'Id="([^"]+)"', x).group(1): re.search(r'Target="[./]*(?:xl/)?([^"]+)"', x).group(1)
                   for x in re.findall(r'<Relationship [^>]+>', z.read('xl/drawings/_rels/drawing1.xml.rels').decode())}
        shown = re.findall(r'<(?:xdr:)?ext cx="(\d+)" cy="\d+"\s*/>.*?r:embed="(rId\d+)"', z.read('xl/drawings/drawing1.xml').decode(), re.S)
        # (glycowork shows each picture at a quarter of its PNG, to the nearest pixel)
        scales = {round(int(cx) / 9525 / struct.unpack('>II', z.read('xl/' + targets[r])[16:24])[0], 2) for cx, r in shown}
        # (each with glycowork's vector twin for Excel 2016+)
        svgs = sum(n.endswith('.svg') for n in z.namelist())
    assert len(shown) == len(glycans) and len(scales) == 1 and svgs == len(glycans)


def test_glycan_report_drifted_run(tmp_path, monkeypatch):
    # The feature table's RTs are on the batch's reference clock: a run whose RTs lie 3 min later (beyond the 1-min search windows) is searched at its own
    # RTs, so its standard, its candidates' apexes, and the profile come out as without the drift
    reports = []
    for drift in (0.0, 3.0):
        features, runs = batch()
        runs['run8']['RT'] += drift
        features.attrs.update(rt_drift = {'run8': (-drift, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0)}, rt_reference = 'run1')

        def load(path, extract_ms1 = False, drift = drift):
            run = os.path.basename(path)[:-3]
            shift = drift if run == 'run8' else 0.0
            rts, mzs, ints, offsets = survey_scans(run)
            df = pd.DataFrame({'m/z': [ion(GLYCANS['STD'][1], -2) - 0.3] * 3, 'RT': [17.0 + shift, 17.1 + shift, 17.2 + shift]})
            df.attrs = {'ms1': (rts + shift, mzs, ints, offsets), 'detected_ms1_trap': 'linear'}
            return df

        monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', load)
        reports.append(glycan_report(features, runs, None, spectra_filepaths = [str(tmp_path / f'{r}.cc') for r in AMOUNTS], standards = ['H5N3A2']))
    pd.testing.assert_frame_equal(reports[0]['glycans'], reports[1]['glycans'])
    samples, shifted = reports[0]['samples'].set_index('Sample'), reports[1]['samples'].set_index('Sample')
    assert abs(shifted.loc['run8', 'H5N3A2: RT (min)'] - samples.loc['run8', 'H5N3A2: RT (min)'] - 3) < 0.03
    pd.testing.assert_frame_equal(samples.drop(columns = 'H5N3A2: RT (min)'), shifted.drop(columns = 'H5N3A2: RT (min)'))
    # The About names the sample whose clock the feature RTs are on
    from openpyxl import load_workbook
    from candycrunch.reporting import write_report
    write_report(reports[1], str(tmp_path / 'drifted.xlsx'), drawings = False)
    about = ' '.join(str(c.value) for c in load_workbook(str(tmp_path / 'drifted.xlsx'))['About']['A'])
    assert 'Retention times of the Glycans and Peaks sheets are on the clock of run1' in about and 'the Samples sheet gives' in about


def test_glycan_report_evidence(tmp_path, monkeypatch):
    """each glycan's diagnostic ions come from the spectrum of its best confidence, and link to that spectrum, annotated, in the Spectra sheet"""
    features, runs = batch()
    support = {GLYCANS['G2'][0]: '1/2 residues supported: Neu5Ac(a2-6) on reducing-end GalNAc (513.2 Y1b)', GLYCANS['G3'][0]: '0/1 residues supported',
               GLYCANS['G1'][0]: '0/1 residues supported; Neu5Ac linkage reads a2-3 ([M-H-Neu5Ac]- 384.2 at 41%)'}
    with_spectra = {}
    for k, (run, t) in enumerate(runs.items(), 1):
        # (G2's confidence is highest in run5, where its diagnostic ion is; elsewhere its rows name none)
        t = t.assign(num_spectra = 2, predictions = [[(s, 0.9)] if isinstance(s, str) else [] for s in t['top1_pred']],
                     confidence = [0.95 if s == GLYCANS['G2'][0] and run == 'run5' else 0.6 if isinstance(s, str) else np.nan for s in t['top1_pred']],
                     supported_by = [(support.get(s, '') if run == 'run5' or s != GLYCANS['G2'][0] else '0/2 residues supported') if isinstance(s, str) else '' for s in t['top1_pred']])
        t.attrs['fragment_tolerance'] = (0.5, None)
        # spectra with the losses of a Hex, a HexNAc, and a Neu5Ac from the singly charged precursor
        peaks = [{round(m * abs(z) + (abs(z) - 1) * PROTON_MASS - loss, 2): v for loss, v in ((0, 30), (162.05, 100), (203.08, 60), (291.1, 80))} for m, z in zip(t.index, t['charge'])]
        with_spectra[run] = (t, peaks)
    path = tmp_path / 'report.xlsx'
    report = glycan_report(features, with_spectra, str(path), sample_names = {r: r.replace('run', 'S') for r in AMOUNTS})
    glycans, spectra = report['glycans'], report['spectra']
    diagnostic = dict(zip(glycans['Structure'], glycans['Diagnostic ions']))
    # the residues placed and the readings, without the count of residues; a glycan without either has none
    assert diagnostic[GLYCANS['G2'][0]] == 'Neu5Ac(a2-6) on reducing-end GalNAc (513.2 Y1b)' and diagnostic[GLYCANS['G3'][0]] == ''
    assert diagnostic[GLYCANS['G1'][0]] == 'Neu5Ac linkage reads a2-3 ([M-H-Neu5Ac]- 384.2 at 41%)' and diagnostic[''] == ''
    # every glycan has its spectrum, in the order of the glycans sheet; G2's from the sample of its best confidence; the composition by its name
    assert list(spectra['_glycan']) == list(range(len(glycans)))
    assert spectra.set_index('Glycan').loc[GLYCANS['G2'][0], 'Sample'] == 'S5' and 'Hex2HexNAc3Neu5Ac1S1dHex2' in set(spectra['Glycan'])
    from openpyxl import load_workbook
    wb = load_workbook(path)
    assert wb.sheetnames == ['About', 'Glycans', 'Motifs', 'Samples', 'Peaks', 'Spectra'] and 'Spectra: for every glycan' in ' '.join(str(c.value) for c in wb['About']['A'])
    # each glycan's diagnostic ions (or, without them, 'Annotated spectrum') link to the row of its own spectrum
    ws, sheet = wb['Glycans'], wb['Spectra']
    header = {c.value: c.column for c in ws[1]}
    for i in range(2, ws.max_row + 1):
        cell = ws.cell(row = i, column = header['Diagnostic ions'])
        target = sheet[cell.hyperlink.location.split('!')[1]].row
        assert sheet.cell(row = target, column = 1).value == (ws.cell(row = i, column = header['Structure']).value or ws.cell(row = i, column = header['Composition']).value)
        assert cell.value == (glycans['Diagnostic ions'].iat[i - 2] or 'Annotated spectrum')
    # one picture per spectrum, each with its vector twin
    with zipfile.ZipFile(path) as z:
        rels = [n for n in z.namelist() if re.fullmatch(r'xl/drawings/_rels/drawing\d+\.xml\.rels', n)]
        pictures = {n: z.read(n).decode().count('.png"') for n in rels}
        twins = {n: z.read(n).decode().count('.svg"') for n in rels}
    assert sorted(pictures.values()) == [len(glycans)] * 2 and twins == pictures
    # a row excluded in curation is evidence of nothing: G2 then takes another run's row, which names no diagnostic ion
    with_spectra['run5'][0]['excluded'] = [s == GLYCANS['G2'][0] for s in with_spectra['run5'][0]['top1_pred']]
    report = glycan_report(features, with_spectra, sample_names = {r: r.replace('run', 'S') for r in AMOUNTS})
    assert report['spectra'].set_index('Glycan').loc[GLYCANS['G2'][0], 'Sample'] != 'S5'
    assert report['glycans'].set_index('Structure').loc[GLYCANS['G2'][0], 'Diagnostic ions'] == ''
    # the spectra are annotated and drawn with the sialic acids as derivatized, each with the diagnostic ions its peaks give
    from candycrunch import analysis
    drawn, given, plot, ions = [], [], analysis.plot_annotated_spectrum, analysis.supporting_ions
    monkeypatch.setattr(analysis, 'plot_annotated_spectrum', lambda *args, **kwargs: drawn.append(kwargs['diagnostic']) or plot(*args, **kwargs))
    monkeypatch.setattr(analysis, 'supporting_ions', lambda *args, **kwargs: given.append(kwargs['sialic_derivatization']) or ions(*args, **kwargs))
    for sialic in (None, ('methylamide', 'methylamide')):
        drawn.clear()
        given.clear()
        report = glycan_report(features, with_spectra, str(path), sialic_derivatization = sialic)
        assert all(a['kwargs'].get('sialic_derivatization') == sialic for a in report['spectra']['_annotation'])
        assert [d is None for d in drawn] == ['(' not in a['structure'] for a in report['spectra']['_annotation']] and any(drawn) and set(given) == {sialic}


def test_glycan_report_without_standard():
    features, runs = batch()
    report = glycan_report(features, runs, standards = None, drawings = False)
    # Without a standard everything but the flagged glycan is in the profile, and the samples sheet has no amounts
    assert len(report['glycans']) == 8 and 'Glycan signal / standard' not in report['samples'].columns
    # A glycan measured as an adduct ion has that ion's theoretical m/z in the profile, the others that of their deprotonated ion
    formate = get_ion_mzs(composition_to_mass(GLYCANS['G4'][1], modification = 'reduced'), max_charge = -1, adducts = ['Formate'])['[M+Formate]-']
    features.loc[features['top1_pred'] == GLYCANS['G4'][0], 'm/z'] = formate + 0.2
    theoretical = glycan_report(features, runs, standards = None, drawings = False)['glycans'].set_index('Structure')['m/z (theoretical)']
    assert np.isclose(theoretical[GLYCANS['G4'][0]], formate) and np.isclose(theoretical[GLYCANS['G1'][0]], ion(GLYCANS['G1'][1], -1))
    # A batch without a glycan peak in any run (wrap_inference_batch's feature table without columns) has no profile to report
    with pytest.raises(ValueError, match = 'no glycan profile'):
        glycan_report(pd.DataFrame(), {run: table.iloc[:0] for run, table in runs.items()})


def test_glycan_report_standard_needs_survey_scans(tmp_path, monkeypatch):
    # .mgf files hold MS2 spectra only, so there are no survey scans to measure the standard in
    features, runs = batch()
    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', lambda path, extract_ms1 = False: pd.DataFrame({'m/z': [500.0], 'RT': [17.0]}))
    with pytest.raises(ValueError, match = 'survey scans'):
        glycan_report(features, runs, spectra_filepaths = [str(tmp_path / f'{r}.mgf') for r in AMOUNTS], standards = ['H5N3A2'], drawings = False)


def test_mirage_report(tmp_path):
    from candycrunch.reporting import mirage_report
    features, runs = batch()
    for t in runs.values():
        t['num_spectra'], t['ppm_error'] = 3, 2.5
    runs['run1']['excluded'] = [k == 0 for k in range(len(runs['run1']))]
    path = str(tmp_path / 'mirage.xlsx')
    features.attrs['rt_reference'] = 'run1'
    report = mirage_report(runs, path, features = features, settings = {'glycan_class': 'O'}, files = ['C:/runs/a.raw', tmp_path / 'b.mzML'])
    with pd.ExcelFile(path) as workbook:
        assert workbook.sheet_names == ['About', 'GlycoPOST', 'Annotation', 'Quantification']
    # Every glycan peak but the one excluded in curation, with its theoretical m/z, the mass error as measured, and its structure features
    annotation = report['annotation']
    assert len(annotation) == sum(len(t) for t in runs.values()) - 1 and (annotation['MS level'] == 'MS2').all() and (annotation['Mass error (ppm)'] == 2.5).all()
    assert np.allclose(annotation['Theoretical m/z'], annotation['m/z']) and set(annotation['Ion mode']) == {'Negative'}
    features_of = annotation.drop_duplicates('Composition').set_index('Composition')['Structure features']
    assert features_of['Hex2HexNAc3Neu5Ac1S1dHex2'] == 'Composition' and features_of['Hex1HexNAc2'] == 'Fully defined structure'
    # GlycoPOST's preset fields as its form names them, and the quantification across runs
    fields = report['glycopost'].set_index('Field')['Value']
    assert fields['Format'] == 'mzml, raw' and fields['Precursor-ion mass tolerance'].startswith('300 ppm') and fields['Ion mode'] == 'Negative'
    assert "the Quantification sheet's retention times on the clock of run1" in fields['Parameters'] and 'Retention time alignment' in fields['Strategy']
    # Runs the batch could not align (no drift) are not said to be aligned
    features.attrs.update(rt_drift = {}, rt_reference = None)
    fields = mirage_report(runs, None, features = features, settings = {'glycan_class': 'O'})['glycopost'].set_index('Field')['Value']
    assert 'aligned' not in fields['Parameters'] and 'clock' not in fields['Parameters'] and 'Retention time alignment' not in fields['Strategy']
    quantification = report['quantification'].set_index('Structure')
    assert quantification.loc[GLYCANS['G4'][0], 'Runs detected'] == 5 and quantification.loc[GLYCANS['GLC'][0], 'Flag'] == 'glucose oligomer'
    assert np.isclose(quantification.loc[GLYCANS['G1'][0], 'CV (%)'], quantification.loc[GLYCANS['G1'][0], list(runs)].std() / quantification.loc[GLYCANS['G1'][0], list(runs)].mean() * 100)
    # With groups (as Compare groups gives them), each group's statistics over its own runs and its runs side by side, runs without a group left out of
    # them; the workbook heads a group's statistics on two lines, the group above
    groups = {r: 'high' if k % 2 else 'low' for k, r in enumerate(runs) if k < 6}
    grouped = mirage_report(runs, str(tmp_path / 'grouped.xlsx'), features = features, settings = {'glycan_class': 'O'}, groups = groups)
    low, quantification = [r for r in runs if groups.get(r) == 'low'], grouped['quantification']
    assert list(quantification.columns[-len(runs):]) == low + [r for r in runs if groups.get(r) == 'high'] + [r for r in runs if r not in groups]
    assert 'CV (%)' not in quantification.columns and (quantification['high: Runs detected'] <= 3).all()
    g1 = quantification.set_index('Structure').loc[GLYCANS['G1'][0]]
    assert np.isclose(g1['low: CV (%)'], g1[low].std() / g1[low].mean() * 100)
    assert 'of each group' in grouped['glycopost'].set_index('Field')['Value']['Evaluation method']
    from openpyxl import load_workbook
    sheet = load_workbook(tmp_path / 'grouped.xlsx')['Quantification']
    assert sheet.cell(row = 1, column = list(quantification.columns).index('low: CV (%)') + 1).value == 'low\nCV (%)'
    # MALDI-TOF MS spectra: no chromatography, precursor, or fragment settings, and q-values in place of confidences
    maldi = {r: t.assign(q_value = 0.01, num_spectra = 0, RT = 0.0) for r, t in runs.items()}
    fields = mirage_report(maldi, None, settings = {'glycan_class': 'N', 'max_charge': 1})['glycopost'].set_index('Field')['Value']
    assert not set(fields.index) & {'Separation Mode', 'Glycan fragmentation', 'Precursor-ion mass tolerance', 'Fragment-ion mass tolerance'}
    assert fields['MS level'] == 'MS1' and 'MALDI-TOF' in fields['Identification strategy'] and 'q-value' in fields['Thresholding and filtering']
    assert (mirage_report(maldi, None, settings = {'glycan_class': 'N', 'max_charge': 1})['annotation']['q-value'] == 0.01).all() and 'q-value' not in report['annotation'].columns
    # ... beside LC runs, both are described
    both = mirage_report({**runs, 'plate': maldi['run1']}, None, settings = {'glycan_class': 'N'})['glycopost'].set_index('Field')['Value']
    assert 'Separation Mode' in both.index and all('MALDI-TOF' in both[f] for f in ('Identification strategy', 'Parameters', 'Customizations', 'Thresholding and filtering'))
    assert 'survey scans' in both['Parameters'] and 'deep learning model' in both['Identification strategy'] and 'chromatographic peak' in both['Customizations']
    prepared = mirage_report(runs, None, settings = {'glycan_class': 'N', 'sialic_derivatization': ('methylamide', 'methylamide')})['glycopost'].set_index('Field')['Value']
    assert prepared['Type of modification'].endswith('Sialic acid methylamidation')
    # A glycan added from a transition list (in the run, or to its results afterward) is named among the search's parameters
    from candycrunch.prediction import TRANSITION_NOTE
    others = lambda report: ' '.join(report['glycopost'].query("Field == 'Any other relevant parameters'")['Value'])
    assert 'transition list' not in others(report)
    runs['run2'] = runs['run2'].assign(notes = [TRANSITION_NOTE] + [''] * (len(runs['run2']) - 1))
    assert 'transition list' in others(mirage_report(runs, str(tmp_path / 'listed.xlsx'), settings = {'glycan_class': 'O'}))


def test_read_standard():
    from candycrunch.reporting import read_standard
    assert read_standard('H5N3A2') == {'composition': {'Hex': 5, 'HexNAc': 3, 'Neu5Ac': 2}, 'charge': None, 'rt': None}
    assert read_standard('Hex5HexNAc3Neu5Ac2, -2, 17.1') == {'composition': {'Hex': 5, 'HexNAc': 3, 'Neu5Ac': 2}, 'charge': -2, 'rt': 17.1}
    assert read_standard('H5N3A2,,17.1')['rt'] == 17.1
    with pytest.raises(ValueError, match = 'expected a composition'):
        read_standard('H5N3A2,two')


def test_cli_report_options(tmp_path, capsys):
    a, b, c, d = str(tmp_path / 'a.mzML'), str(tmp_path / 'b.mzML'), str(tmp_path / 'c.mgf'), str(tmp_path / 'd.mgf')
    for path in (a, b, c, d):
        open(path, 'w').close()
    # the options are checked before any run: a report needs a batch and an .xlsx, a standard needs a report and a composition
    for files, argv, message in (([a], ['--report', str(tmp_path / 'r.xlsx')], 'needs several files'), ([a, b], ['--report', str(tmp_path / 'r.csv')], 'has to end with .xlsx'),
                                 ([a, b], ['--internal_standard', 'H5N3A2'], 'goes with --report'),
                                 ([a], ['--mirage', str(tmp_path / 'm.csv')], '--mirage has to end with .xlsx'), ([a], ['--mirage', str(tmp_path / 'no' / 'm.xlsx')], 'the folder of --mirage'),
                                 ([a, b], ['--report', str(tmp_path / 'r.xlsx'), '--internal_standard', 'H5N3A2,two'], 'expected a composition'),
                                 ([c, d], ['--report', str(tmp_path / 'r.xlsx'), '--internal_standard', 'H5N3A2'], 'which .mgf files and .xlsx spectra tables do not hold')):
        with pytest.raises(SystemExit):
            cli.main(['--spectra_filepath', *files, '--glycan_class', 'O', '--output', str(tmp_path / 'out.csv')] + argv)
        assert message in capsys.readouterr().err
    # a report it cannot write (open in Excel, read-only) ends the run before it starts, not after
    locked = tmp_path / 'locked.xlsx'
    locked.touch()
    os.chmod(locked, 0o444)
    with pytest.raises(SystemExit):
        cli.main(['--spectra_filepath', a, '--glycan_class', 'O', '--output', str(tmp_path / 'out.csv'), '--mirage', str(locked)])
    assert '--mirage' in capsys.readouterr().err and not os.path.exists(tmp_path / 'out.csv')
    os.chmod(locked, 0o644)
