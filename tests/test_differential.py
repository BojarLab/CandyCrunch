import io
import os
import pickle
import time
import numpy as np
import pandas as pd
import pytest
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from candycrunch.differential import abundance_table, compare_groups

GLYCANS = ['Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc',
           'GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Neu5Ac(a2-6)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc',
           'Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'GalNAc(a1-3)[Fuc(a1-2)]Gal(b1-3)GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc',
           'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc']


def feature_table(runs, effects, seed = 0):
    """A wrap_inference_batch-like feature table: one feature per structure (the first twice, as two isomer groups of the same top1), one without a
    structure, abundances in % per run with lognormal noise, effects = {run: factor of the first structure}"""
    rng = np.random.default_rng(seed)
    structures = [GLYCANS[0]] + GLYCANS + [None]
    compositions = [{'Hex': 1, 'HexNAc': 1}] * 2 + [None] * (len(GLYCANS) - 1) + [{'Hex': 2, 'HexNAc': 2, 'dHex': 1}]
    base = rng.lognormal(1.5, 0.6, len(structures))
    values = {run: base * rng.lognormal(0, 0.12, len(structures)) for run in runs}
    for run, factor in effects.items():
        values[run][:2] *= factor
    df = pd.DataFrame({'top1_pred': structures, 'composition': [c if c else {'Hex': 1} for c in compositions], 'm/z': np.arange(len(structures)) * 50 + 384.15,
                       'RT': np.linspace(10, 40, len(structures)), 'charge': -1, 'n_files_ms2': len(runs)})
    for run in runs:
        df[run] = values[run] / values[run].sum() * 100
        df[f'evidence_{run}'] = 'strong'
    # a feature not found in one run
    df.loc[5, runs[0]] = np.nan
    return df


def test_abundance_table():
    runs = ['a1', 'a2', 'b1', 'b2']
    df = feature_table(runs, {})
    table, counts = abundance_table(df, runs)
    # the two features of one structure summed, the composition-only feature kept by its composition, structures first, missing as 0
    assert table['glycan'].tolist().count(GLYCANS[0]) == 1 and counts[GLYCANS[0]] == 2
    assert table['glycan'].iloc[-1] == 'Hex2HexNAc2dHex1' and table.shape == (len(GLYCANS) + 1, 5)
    assert np.isclose(table.set_index('glycan').loc[GLYCANS[0], 'a1'], df.loc[:1, 'a1'].sum()) and (table.iloc[:, 1:] >= 0).all().all()
    # motifs only count structures; excluded features are left out
    assert 'Hex2HexNAc2dHex1' not in abundance_table(df, runs, motifs = True)[0]['glycan'].tolist()
    assert GLYCANS[3] not in abundance_table(df.assign(excluded = df['top1_pred'] == GLYCANS[3]), runs)[0]['glycan'].tolist()
    # flagged features (wrap_inference_batch) are left out unless taken in, all of them or those all of whose flags are named
    flagged = df.assign(flag = ['other class' if g == GLYCANS[3] else 'peeling product; other class' if g == GLYCANS[4] else '' for g in df['top1_pred']])
    assert not {GLYCANS[3], GLYCANS[4]} & set(abundance_table(flagged, runs)[0]['glycan'])
    assert {GLYCANS[3], GLYCANS[4]} <= set(abundance_table(flagged, runs, include_flagged = True)[0]['glycan'])
    taken = set(abundance_table(flagged, runs, include_flagged = ['other class'])[0]['glycan'])
    assert GLYCANS[3] in taken and GLYCANS[4] not in taken


def test_compare_two_groups():
    runs = ['ctrl_1', 'ctrl_2', 'ctrl_3', 'ctrl_4', 'tumor_1', 'tumor_2', 'tumor_3', 'tumor_4']
    df = feature_table(runs, {run: 4 for run in runs[4:]})
    result = compare_groups(df, {run: run.split('_')[0] for run in runs})
    table = result['table'].set_index('Glycan')
    assert result['groups'] == ['ctrl', 'tumor'] and not result['paired'] and 't-test' in result['test']
    # the planted 4-fold increase is found, in the direction of the second group over the first
    assert table.loc[GLYCANS[0], 'significant'] and table.loc[GLYCANS[0], 'Log2FC'] > 1
    assert table.loc[GLYCANS[0], 'Mean in tumor'] > 2 * table.loc[GLYCANS[0], 'Mean in ctrl'] and table.loc[GLYCANS[0], 'Features'] == 2
    assert np.allclose(result['values'].sum(), 100)
    # paired by subject, the second group ordered by the first's subjects
    pairs = {run: f'patient {run[-1]}' for run in runs}
    paired = compare_groups(df, {run: run.split('_')[0] for run in runs}, pairs = {**pairs, 'tumor_1': 'patient 2', 'tumor_2': 'patient 1'})
    assert paired['paired'] and paired['members']['tumor'][:2] == ['tumor_2', 'tumor_1'] and 'paired' in paired['test']
    motifs = compare_groups(df, {run: run.split('_')[0] for run in runs}, motifs = True)
    assert motifs['motifs'] and 'Features' not in motifs['table'].columns and len(motifs['table']) > 5
    # a covariate (two non-secretor-like runs per group, one glycan sixteen-fold lower in them): the groups are compared within it
    status = {run: 'non' if run[-1] in '12' else 'sec' for run in runs}
    df_c = df.copy()
    df_c.loc[df_c['top1_pred'] == GLYCANS[3], [run for run in runs if status[run] == 'non']] /= 16
    adjusted = compare_groups(df_c, {run: run.split('_')[0] for run in runs}, covariates = status)
    assert adjusted['covariates'] == {'covariate': status} and 'with covariates' in adjusted['test'] and adjusted['table'].set_index('Glycan').loc[GLYCANS[0], 'significant']
    # typed into a table, numbers arrive as text and are a slope; several covariates come by name
    ages = {run: str(40 + 3 * k) for k, run in enumerate(runs)}
    assert 'with covariates' in compare_groups(df, {run: run.split('_')[0] for run in runs}, covariates = {'age': ages, 'status': status})['test']


def test_compare_groups_absent_in_a_group():
    runs = ['ctrl_1', 'ctrl_2', 'ctrl_3', 'tumor_1', 'tumor_2', 'tumor_3']
    df = feature_table(runs, {})
    df.loc[8, runs[:3]] = np.nan
    df.loc[9, runs[3:]] = np.nan
    result = compare_groups(df, {run: run.split('_')[0] for run in runs})
    table = result['table'].set_index('Glycan')
    # glycans missing from a whole group are tested on their detection (3/3 against 0/3); their floor used to enter the log-ratio reference and made
    # the glycans found in every run significant
    assert np.allclose(table.loc[[GLYCANS[7], GLYCANS[8]], 'p-val'], 0.1) and not table.drop([GLYCANS[7], GLYCANS[8]])['significant'].any()
    assert table.loc[GLYCANS[7], 'Found in'] == 'ctrl 0/3, tumor 3/3' and table.loc[GLYCANS[7], 'Mean in tumor'] > 0


def test_compare_groups_run_without_signal():
    runs = ['a1', 'a2', 'a3', 'b1', 'b2', 'b3']
    df = feature_table(runs, {})
    without = compare_groups(df, {run: run[0] for run in runs if run != 'a3'})
    df['a3'] = np.nan
    result = compare_groups(df, {run: run[0] for run in runs})
    # its shares would be 0/0: the run is left out as if it had no group
    assert result['left_out'] == ['a3'] and result['members']['a'] == ['a1', 'a2'] and 'a3' in result['log']
    assert result['table'].equals(without['table'])
    paired = compare_groups(df, {run: run[0] for run in runs}, pairs = {run: run[1] for run in runs})
    assert paired['left_out'] == ['a3', 'b3'] and paired['members'] == {'a': ['a1', 'a2'], 'b': ['b1', 'b2']}
    with pytest.raises(ValueError, match = 'a has one'):
        compare_groups(df, {'a2': 'a', 'a3': 'a', 'b1': 'b', 'b2': 'b'})
    # runs without a structure have no motifs to count, which the error then names
    with pytest.raises(ValueError, match = 'glycan structures.*a has none, b has none'):
        compare_groups(df.assign(top1_pred = None), {run: run[0] for run in runs}, motifs = True)


def test_compare_three_groups_and_errors():
    runs = [f'{g}{k}' for g in 'abc' for k in range(3)]
    df = feature_table(runs, {'c0': 5, 'c1': 5, 'c2': 5})
    result = compare_groups(df, {run: run[0] for run in runs})
    table = result['table'].set_index('Glycan')
    assert result['groups'] == ['a', 'b', 'c'] and 'ANOVA' in result['test'] and table.loc[GLYCANS[0], 'significant']
    # Tukey's tests for the significant glycans
    posthoc = result['posthoc'][GLYCANS[0]]
    assert len(posthoc) == 3 and posthoc.set_index(['group1', 'group2']).loc[('a', 'c'), 'reject']
    # and each pair of groups by the two-group test, as comparing only their runs gives it
    assert list(result['pairwise']) == [('a', 'b'), ('a', 'c'), ('b', 'c')] and not compare_groups(df, {run: run[0] for run in runs[:6]})['pairwise']
    assert result['pairwise'][('a', 'c')]['table'].equals(compare_groups(df, {run: run[0] for run in runs if run[0] != 'b'})['table'])
    # runs without a group are left out
    assert sum(map(len, compare_groups(df, {**{run: run[0] for run in runs}, 'a0': ''})['members'].values())) == 8
    with pytest.raises(ValueError, match = 'two groups'):
        compare_groups(df, {run: 'all' for run in runs})
    with pytest.raises(ValueError, match = 'at least two runs'):
        compare_groups(df, {'a0': 'a', 'a1': 'a', 'b0': 'b'})
    with pytest.raises(ValueError, match = 'Pairs only work'):
        compare_groups(df, {run: run[0] for run in runs}, pairs = {run: run[1] for run in runs})
    with pytest.raises(ValueError, match = 'every pair'):
        compare_groups(df, {'a0': 'a', 'a1': 'a', 'b0': 'b', 'b1': 'b'}, pairs = {'a0': '1', 'a1': '2', 'b0': '1'})
    # with a covariate, three or more groups are compared by ANCOVA; every compared run needs a value, and pairs refuse covariates
    assert 'ANCOVA' in compare_groups(df, {run: run[0] for run in runs}, covariates = {run: 'x' if run[1] == '0' else 'y' for run in runs})['test']
    with pytest.raises(ValueError, match = 'Give every compared run a value'):
        compare_groups(df, {run: run[0] for run in runs}, covariates = {'a0': 'x'})
    with pytest.raises(ValueError, match = 'Pairs and covariates'):
        compare_groups(df, {'a0': 'a', 'a1': 'a', 'b0': 'b', 'b1': 'b'}, pairs = {'a0': '1', 'a1': '2', 'b0': '1', 'b1': '2'},
                       covariates = {'a0': 'x', 'a1': 'y', 'b0': 'x', 'b1': 'y'})


def test_gui_compare_groups(tmp_path, monkeypatch):
    QtWidgets = pytest.importorskip('PySide6.QtWidgets')
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from candycrunch import gui
    runs = ['1_ctrl_R1', '2_ctrl_R2', '3_ctrl_R3', '4_tumor_R1', '5_tumor_R2', '6_tumor_R3']
    features = feature_table(runs, {run: 4 for run in runs[3:]}).assign(curation = '', excluded = False)
    features['_top1'] = features['top1_pred']
    session = {'experiments': [{'name': 'Experiment 1', 'files': [f'{run}.mzML' for run in runs], 'settings': dict(gui.DEFAULTS),
                                'tables': {run: (pd.DataFrame(), []) for run in runs}, 'features': features},
                               # too few runs to compare
                               {'name': 'Pilot', 'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (pd.DataFrame(), [])}, 'features': None}]}
    tab = gui.CompareTab(gui.GlycanImages())
    changes = []
    tab.changed.connect(lambda: changes.append(1))
    tab.set_session(session)
    assert tab.experiments.count() == 1 and tab.runs.rowCount() == 6 and not tab.go.isEnabled()
    tab.guess_groups()
    assert [tab.runs.item(r, 1).text() for r in range(6)] == ['ctrl'] * 3 + ['tumor'] * 3 and tab.go.isEnabled() and changes
    assert session['experiments'][0]['comparison']['groups'] == {run: run.split('_')[1] for run in runs}
    tab.run()
    start = time.time()
    while tab.busy is not None and time.time() - start < 120:
        app.processEvents()
        time.sleep(0.05)
    result = session['experiments'][0]['comparison']['result']
    assert result is not None and tab.model.rowCount() == len(result['table']) and 'differ significantly' in tab.summary.text()
    # the most significant glycans are drawn as SNFG glyphs beside their points
    assert [a for a in tab.volcano.figure.axes[0].artists if a['kind'] == 'text' and a.get('glyph')]
    # Export saves the volcano plot as drawn in any format viscose writes, or edits it in viscose's figure editor first; a right click on it does the same
    import viscose as vc
    from viscose.qt import FigureEditor
    from candycrunch.differential import save_volcano
    assert [a.text() for a in tab.export.menu().actions() if a.text()] == ['Save comparison…', 'Save volcano plot…', 'Edit volcano plot…', 'Save volcano plot (glycowork)…']
    tab.save_plot(str(tmp_path / 'volcano.eps'))
    assert (tmp_path / 'volcano.eps').read_bytes().startswith(b'%!PS')
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args: (str(tmp_path / 'hover'), 'SVG with hover text (*.svg)'))
    tab.save_plot()
    assert 'data-h' in (tmp_path / 'hover.svg').read_text(encoding = 'utf-8')

    def edit(figure, parent, done):
        editor = FigureEditor(figure)
        editor.change('title', 'Edited volcano')
        return editor.figure

    monkeypatch.setattr(gui, 'edit_figure', edit)
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args: (str(tmp_path / 'edited.pdf'), 'PDF (*.pdf)'))
    tab.save_plot(edit = True)
    assert vc.open(str(tmp_path / 'edited.pdf'))._title == 'Edited volcano'
    monkeypatch.setattr(gui, 'edit_figure', lambda figure, parent, done: None)
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args: (str(tmp_path / 'closed.pdf'), 'PDF (*.pdf)'))
    tab.save_plot(edit = True)
    assert not (tmp_path / 'closed.pdf').exists()
    assert tab.volcano.save(str(tmp_path / 'right.tif')) and (tmp_path / 'right.tif').read_bytes()[:4] in (b'II*\x00', b'MM\x00*')
    save_volcano(result, str(tmp_path / 'glycowork.svg'), interactive = True)
    assert 'data-h' in (tmp_path / 'glycowork.svg').read_text(encoding = 'utf-8')
    tab.tabs.setCurrentWidget(tab.by_group)
    tab.select_row(0)
    assert not tab.tabs.isTabVisible(2) and tab.row == 0
    # saved results with the comparison open with the restricted unpickler
    payload = pickle.loads(pickle.dumps(session))
    reopened = gui._SessionUnpickler(io.BytesIO(pickle.dumps(session))).load()
    assert reopened['experiments'][0]['comparison']['result']['table'].equals(payload['experiments'][0]['comparison']['result']['table'])
    # curation after the comparison is pointed out
    assert not tab.stale(result)
    features.loc[3, 'excluded'] = True
    assert tab.stale(result)
    # new results of the same runs keep their groups
    tab.set_session({'experiments': [{k: v for k, v in session['experiments'][0].items() if k != 'comparison'}]})
    assert tab.groups()[0] == {run: run.split('_')[1] for run in runs} and tab.result is None
    # a covariate given for some runs only holds the comparison back; given for all, the plan says it is adjusted, and new results keep it
    tab.runs.item(0, 3).setText('non')
    assert not tab.go.isEnabled() and 'covariate value' in tab.plan.text()
    for r in range(1, 6):
        tab.runs.item(r, 3).setText('non' if r == 3 else 'sec')
    assert tab.go.isEnabled() and 'Adjusted for the covariate' in tab.plan.text()
    covariates = tab.groups()[2]
    tab.set_session({'experiments': [{k: v for k, v in tab.session['experiments'][0].items() if k != 'comparison'}]})
    assert tab.groups()[2] == covariates
    tab.shutdown()


def test_gui_compare_three_groups():
    QtWidgets = pytest.importorskip('PySide6.QtWidgets')
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from candycrunch import gui
    runs = [f'{g}{k}' for g in 'abc' for k in range(3)]
    features = feature_table(runs, {'c0': 5, 'c1': 5, 'c2': 5}).assign(curation = '', excluded = False)
    features['_top1'] = features['top1_pred']
    session = {'experiments': [{'name': 'Experiment 1', 'files': [f'{run}.mzML' for run in runs], 'settings': dict(gui.DEFAULTS),
                                'tables': {run: (pd.DataFrame(), []) for run in runs}, 'features': features}]}
    tab = gui.CompareTab(gui.GlycanImages())
    tab.set_session(session)
    result = compare_groups(features, {run: run[0] for run in runs})
    # Tukey's table sorts its group columns by their text (QTableWidgetItem's own comparison, called from the override, recursed until the stack overflowed)
    tab.show_result(result)
    tab.select_row(result['table']['Glycan'].tolist().index(GLYCANS[0]))
    assert tab.tabs.isTabVisible(2) and tab.posthoc.rowCount() == 3 and tab.posthoc.item(0, 0).text() in 'abc'
    # the volcano plot shows the ANOVA, or a pair of groups chosen above it, with the glycan selected ringed
    assert [tab.pair.itemText(i) for i in range(tab.pair.count())] == ['All groups (ANOVA)', 'b vs a', 'c vs a', 'c vs b'] and not tab.glycowork_volcano.isEnabled()
    tab.pair.setCurrentIndex(2)
    assert tab.shown() is result['pairwise'][('a', 'c')] and tab.glycowork_volcano.isEnabled() and len(tab.volcano.canvas.rings) == 1
    tab.shutdown()


def test_diagnostic_bins_of_two_glycans(tmp_path, capsys):
    # analysis.py's binned-spectrum statistics with glycowork's: a peak only one glycan's spectra have is the bin found, at its m/z and with its side's sign
    from candycrunch.analysis import follow_sigs, get_averaged_spectra, get_sig_bins
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        spectrum = rng.random(2048) * (rng.random(2048) < 0.05)
        spectrum[100 + 50 * (i % 2)] += 1
        rows.append({'Prediction': GLYCANS[i % 2], 'Confidence': rng.random(), 'binned_intensities': list(spectrum / spectrum.sum()), 'mz_remainder': [0.0] * 2048})
    df = pd.DataFrame(rows)
    mz = lambda k: 39.714 + (3000 - 39.714) / 2047 * k
    found = get_sig_bins(df, GLYCANS[:2], controls = True)
    assert 'glycan length' in capsys.readouterr().out
    assert [(m, p < 1e-20, d > 0) for m, p, d in found] == [(pytest.approx(mz(150)), True, False), (pytest.approx(mz(100)), True, True)]
    mean = get_averaged_spectra(df, GLYCANS[:2], conf_analysis = True, filepath = tmp_path / 'mean.png')
    assert all([int(np.argmax(v)) for v in bracket.values()] == [100, 150] for bracket in mean.values()) and len(mean) == 4
    effects = follow_sigs(df, GLYCANS[:2], filepath = tmp_path / 'effects.png')
    assert [round(m, 2) for m in effects] == [round(mz(100), 2), round(mz(150), 2)]
    assert min(effects[mz(100)]) == 0 < max(effects[mz(100)]) and max(effects[mz(150)]) == 0 > min(effects[mz(150)])
    assert sorted(os.listdir(tmp_path)) == ['effects.png', 'mean_0-0.3.png', 'mean_0.3-0.6.png', 'mean_0.6-0.9.png', 'mean_0.9-1.0.png']
