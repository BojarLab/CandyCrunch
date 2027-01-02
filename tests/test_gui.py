import inspect
import os
import pandas as pd
import pytest
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
QtWidgets = pytest.importorskip('PySide6.QtWidgets')


@pytest.fixture(scope = 'module')
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_gui_pyside_keeps_none_alive(app):
    """PySide6 6.12.0 drops a reference to None in every call of a method returning None; on Python 3.11, where None is not immortal, a few thousand calls
    kill the interpreter (none_dealloc), so the gui extra leaves such a release out there"""
    import sys
    edit = QtWidgets.QLineEdit()
    before = sys.getrefcount(None)
    for _ in range(1000):
        edit.setText('x')
    assert sys.getrefcount(None) > before - 100, 'this PySide6 drops a reference to None in every call returning None: leave it out of the gui extra for Python < 3.12'


def test_gui_settings_match_wrap_inference(app):
    from candycrunch import gui
    from candycrunch.prediction import wrap_inference, wrap_inference_batch
    panel = gui.SettingsPanel()
    values = panel.values()
    params = inspect.signature(wrap_inference).parameters
    # Every setting the app sends must be an argument of wrap_inference(_batch) (the worker turns model_file into model and glycans), and the app's
    # defaults must be the library's
    assert set(values) - set(gui.BATCH_KEYS) - {'model_file', 'database_file'} <= set(params)
    assert set(gui.BATCH_KEYS) <= set(inspect.signature(wrap_inference_batch).parameters)
    assert {k: v for k, v in values.items() if k in params and params[k].default is not inspect.Parameter.empty} == {
        k: params[k].default for k in values if k in params and params[k].default is not inspect.Parameter.empty}
    panel.set_values({**values, 'max_charge': 2, 'modification': 'custom', 'mass_tag': 100.5})
    assert panel.values()['max_charge'] == 2 and panel.values()['mass_tag'] == 100.5
    # the sialic acid derivatization is no combo text: None stays None, as wrap_inference's default
    panel.set_values({**values, 'sialic_derivatization': 'EEA'})
    assert panel.values()['sialic_derivatization'] == 'EEA'
    # (a pair of products comes back from saved settings as a list)
    panel.set_values({**values, 'sialic_derivatization': ['methylamide', 'methylamide']})
    assert panel.values()['sialic_derivatization'] == ('methylamide', 'methylamide')
    panel.set_values(values)
    assert panel.values()['sialic_derivatization'] is None
    # the fragment tolerance: automatic (None), or the user's in Da or ppm
    assert (values['fragment_tolerance'], values['fragment_ppm']) == (None, None)
    panel.set_values({**values, 'fragment_ppm': 25.0})
    assert (panel.values()['fragment_tolerance'], panel.values()['fragment_ppm']) == (None, 25.0) and panel.fragment_unit.currentData() == 'ppm'
    panel.set_values({**values, 'fragment_tolerance': 0.02})
    assert (panel.values()['fragment_tolerance'], panel.values()['fragment_ppm']) == (0.02, None)
    panel.set_values(values)
    assert panel.fragment_unit.currentData() is None


def test_gui_main_adduct(app):
    from candycrunch import gui
    panel = gui.SettingsPanel()
    assert (panel.values()['adducts'], panel.values()['run_anion']) == (None, None) and panel.advanced_toggle.text() == 'Advanced settings' and not panel.reset.isEnabled()
    gui._set_combo(panel.adducts, 'HCO3-')
    assert (panel.values()['adducts'], panel.values()['run_anion']) == (None, 'HCO3-') and panel.advanced_toggle.text() == 'Advanced settings (HCO3-)' and panel.reset.isEnabled()
    # An ion of one mode is no choice in the other
    gui._set_combo(panel.mode, 'positive')
    assert panel.adducts.currentData() is None and panel.adducts.findData('HCO3-') < 0 and panel.advanced_toggle.text() == 'Advanced settings'
    gui._set_combo(panel.adducts, 'Na+')
    assert (panel.values()['adducts'], panel.values()['run_anion']) == ('Na+', None)
    # From a session, also of an earlier version, and back
    settings = panel.values()
    panel.set_values(gui.DEFAULTS)
    assert panel.adducts.currentData() is None and panel.mode.currentData() == 'negative'
    panel.set_values(settings)
    assert panel.adducts.currentData() == 'Na+'
    panel.set_values({**settings, 'adducts': ['Li+'], 'run_anion': None})
    assert panel.values()['adducts'] == 'Li+'
    panel.set_values({**panel.values(), 'max_charge': -3, 'adducts': None, 'run_anion': 'Formate'})
    assert panel.values()['run_anion'] == 'Formate'


def test_gui_glycan_database(app, tmp_path, monkeypatch):
    from candycrunch import gui
    panel = gui.SettingsPanel()
    assert panel.values()['glycan_database'] is None and not panel.advanced_form.isRowVisible(panel.database_note)
    path = tmp_path / 'mine.txt'
    path.write_text('Gal(b1-3)GalNAc\nH5N4F1\n')
    monkeypatch.setattr(gui.QFileDialog, 'getOpenFileName', lambda *args, **kwargs: (str(path), ''))
    gui._set_combo(panel.database, 'only')
    panel.load_database()
    values = panel.values()
    assert (values['glycan_database'], values['database_mode'], values['database_file']) == (['Gal(b1-3)GalNAc', 'Hex5HexNAc4dHex1'], 'only', 'mine.txt')
    assert panel.database_note.text() == 'mine.txt: 1 structure, 1 composition' and panel.advanced_form.isRowVisible(panel.database_note) and panel.reset.isEnabled()
    # Kept with the experiment and the session; the worker sends the file's name nowhere
    panel.set_values(gui.DEFAULTS)
    assert panel.values()['glycan_database'] is None and panel.database.currentData() is None
    panel.set_values(values)
    assert panel.values() == values
    gui._set_combo(panel.database, 'add')
    assert panel.values()['database_mode'] == 'add' and panel.values()['glycan_database'] == values['glycan_database']
    # A list that cannot be read is named, and glycowork's database stays
    warned = []
    monkeypatch.setattr(gui.QMessageBox, 'warning', lambda *args: warned.append(args[2]))
    path.write_text('notaglycan\n')
    panel.set_values(gui.DEFAULTS)
    gui._set_combo(panel.database, 'only')
    panel.load_database()
    assert 'notaglycan' in warned[0] and panel.values()['glycan_database'] is None and panel.database.currentData() is None


def test_gui_main_window(app, tmp_path, monkeypatch):
    """The window as the app opens it (MainWindow, which no test built before) with its own worker process: the example run of the start page is
    predicted and shown, saved, listed as recent and opened again, a run canceled, and closing the window keeps its layout and ends the worker; its settings go to a
    file of the test's own, and it sends no usage session or crash report"""
    import sys
    import threading
    import time
    from PySide6.QtCore import QEventLoop, QSettings
    from candycrunch import gui
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / 'settings'))
    monkeypatch.setattr(gui, 'REPORT_DSN', '')
    # (the window takes over both exception hooks, which monkeypatch puts back)
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    monkeypatch.setattr(threading, 'excepthook', threading.excepthook)
    shown, path = [], tmp_path / 'example.candycrunch'
    for kind in ('information', 'warning', 'critical'):
        monkeypatch.setattr(gui.QMessageBox, kind, lambda *args, kind = kind: shown.append((kind, args[2])))
    monkeypatch.setattr(gui.QMessageBox, 'question', lambda *args: gui.QMessageBox.Yes if 'Quit' in args[2] else gui.QMessageBox.Discard)
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args, **kwargs: (str(path), ''))
    window = gui.MainWindow([])
    try:
        assert window.store.fileName().startswith(tmp_path.as_posix())
        window.welcome_text.linkActivated.emit('example')
        window.run()
        deadline = time.time() + 300
        while (window.run_pending or window.runner.busy) and time.time() < deadline:
            app.processEvents(QEventLoop.AllEvents, 100)
        peaks = window.results.proxy.rowCount()
        assert window.status_text.text().startswith('Finished in') and peaks > 0 and window.pages.currentWidget() is window.results and window.save_action.isEnabled()
        assert window.save_session() and path.exists() and 'example – CandyCrunch' in window.windowTitle() and window.recent_results() == [str(path)]
        window.open_session(str(path))
        assert window.results.proxy.rowCount() == peaks and window.session_path == str(path) and not [text for kind, text in shown if kind == 'critical']
        # Cancel ends the worker mid-run and starts another, the results shown staying
        first = window.runner.process
        window.run()
        window.cancel()
        assert window.status_text.text() == 'Run canceled' and not first.is_alive() and window.runner.process.is_alive() and window.pages.currentWidget() is window.results
    finally:
        window.close()
        QSettings.setDefaultFormat(QSettings.NativeFormat)
    assert not window.runner.process.is_alive() and window.store.value('geometry') is not None and 'glycan_class' in window.store.value('settings')


def test_gui_add_glycans(app, tmp_path, monkeypatch):
    """Add glycans… quantifies a transition list into the results shown (fill_transitions, in a thread): rescaled abundances and new rows with their
    curation columns, curation done meanwhile kept, the feature table's new cells and features, and what each run gave"""
    import time
    import numpy as np
    from PySide6.QtCore import QEventLoop
    import candycrunch.prediction
    from candycrunch import gui
    files = [str(tmp_path / f'{r}.mzML') for r in ('a', 'b')]
    for f in files:
        open(f, 'w').close()
    tables = {r: (pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'predictions': [[('Gal(b1-3)GalNAc', 0.9)]], 'composition': [{'Hex': 1, 'HexNAc': 1}], 'num_spectra': [3],
                                'charge': [-1], 'RT': [11.0], 'rel_abundance': [100.0], 'evidence': ['strong'], 'notes': [''], 'ppm_error': [10.0], 'GlyTouCan_ID': ['']},
                               index = pd.Index([384.15], name = 'm/z')), [{204.09: 50.0}]) for r in ('a', 'b')}
    features = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'm/z': [384.15], 'RT': [11.0], 'charge': [-1], 'composition': [{'Hex': 1, 'HexNAc': 1}], 'GlyTouCan_ID': [''],
                             'n_files_ms2': [2], 'a': [100.0], 'b': [100.0], 'evidence_a': ['ms2'], 'evidence_b': ['ms2']})
    view = gui.ResultsView(gui.GlycanImages())
    # (run b's results hold no abundances, as an .mgf run's, and come back as they were)
    tables['b'] = (tables['b'][0].drop(columns = 'rel_abundance'), tables['b'][1])
    view.set_results({'files': files, 'settings': {**gui.DEFAULTS, 'glycan_class': 'O'}, 'tables': tables, 'features': features})
    seen = []

    def fill(tables, entries, filepaths, features = None, **settings):
        # run a gains sialyl-T at a quarter of its signal, which fills a new feature
        seen.append((entries, filepaths, settings['glycan_class']))
        table, spectra = tables['a']
        table = pd.concat([table.assign(rel_abundance = 80.0), pd.DataFrame({'m/z': [675.25], 'top1_pred': [np.nan], 'composition': [{'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}],
                                                                            'num_spectra': [0], 'charge': [-1], 'RT': [12.0], 'rel_abundance': [20.0],
                                                                            'notes': [f'{candycrunch.prediction.TRANSITION_NOTE} (sialyl-T)']})], ignore_index = True)
        features = pd.concat([features.assign(a = 80.0), pd.DataFrame({'m/z': [675.25], 'RT': [12.0], 'charge': [-1], 'composition': [{'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}],
                                                                       'n_files_ms2': [0], 'a': [20.0], 'evidence_a': ['ms1_only'], 'flag': ['']})], ignore_index = True)
        return {'a': (table, spectra + [None]), 'b': tables['b']}, features, ['a: 1 quantified from the survey scans, 0 reported already.', 'b: 0 quantified']

    path = tmp_path / 'known.csv'
    path.write_text('Molecule Name,Explicit Retention Time\nH1N1A1,12.0\n')
    monkeypatch.setattr(gui.QFileDialog, 'getOpenFileName', lambda *args, **kwargs: (str(path), ''))
    monkeypatch.setattr(candycrunch.prediction, 'fill_transitions', fill)
    shown = []
    monkeypatch.setattr(gui.QMessageBox, 'information', lambda parent, title, text: shown.append(text))
    monkeypatch.setattr(gui.QMessageBox, 'critical', lambda parent, title, text: shown.append(text))
    view.fill_glycans()
    assert not view.add_glycans.isEnabled()
    # (curation, and run b integrated again, while the runs are read)
    view.payload['tables']['a'][0].loc[0, 'curation'] = 'checked'
    view.payload['tables']['a'][0].attrs, view.payload['features'].attrs = {'activation': 'CID', 'uncurated': {0: {}}}, {'rt_drift': {}, 'uncurated': {0: {}}}
    view.payload['features'].loc[0, 'b'] = 90.0
    end = time.time() + 120
    while not shown and time.time() < end:
        app.processEvents(QEventLoop.AllEvents, 50)
    table, spectra = view.payload['tables']['a']
    assert seen[0][0][0]['glycan'] == {'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1} and seen[0][1:] == (files, 'O') and view.add_glycans.isEnabled() and view.dirty
    assert list(table['rel_abundance']) == [80.0, 20.0] and list(table['curation']) == ['checked', ''] and list(table['excluded']) == [False, False] and spectra == [{204.09: 50.0}, None]
    feats = view.payload['features']
    assert list(feats['a']) == [80.0, 20.0] and list(feats['curation']) == ['', ''] and feats['evidence_a'].iloc[1] == 'ms1_only' and shown[0].startswith('a: 1 quantified')
    assert 'rel_abundance' not in view.payload['tables']['b'][0].columns and feats['b'].iloc[0] == 90.0
    assert table.attrs == {'activation': 'CID', 'uncurated': {0: {}}} and feats.attrs == {'rt_drift': {}, 'uncurated': {0: {}}}
    # a list that cannot be read is named, and nothing runs
    warned = []
    monkeypatch.setattr(gui.QMessageBox, 'warning', lambda parent, title, text: warned.append(text))
    path.write_text('Molecule Name,Explicit Retention Time\nnotaglycan,5.0\n')
    view.fill_glycans()
    assert 'notaglycan' in warned[0] and len(seen) == 1

def test_gui_add_glycans_to_empty_runs(app, monkeypatch):
    """Add glycans… into runs and a feature table without rows (a batch of survey scans only): the new rows and features as they are, numbers kept numbers,
    without pandas' FutureWarning on concatenating onto an empty table"""
    import warnings
    from candycrunch import gui
    columns = ['top1_pred', 'confidence', 'predictions', 'composition', 'num_spectra', 'charge', 'RT', 'abundance', 'rel_abundance', 'notes', 'GlyTouCan_ID']
    features = pd.DataFrame(columns = ['top1_pred', 'm/z', 'RT', 'charge', 'composition', 'GlyTouCan_ID', 'n_files_ms2', 'flag', 'a', 'b', 'evidence_a', 'evidence_b'])
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': ['a.mzML', 'b.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {r: (pd.DataFrame(columns = columns, index = pd.Index([], name = 'm/z')), []) for r in 'ab'},
                      'features': features})
    row = pd.DataFrame({'m/z': [384.15], 'top1_pred': ['Gal(b1-3)GalNAc'], 'confidence': [float('nan')], 'predictions': [[]], 'composition': [{'Hex': 1, 'HexNAc': 1}],
                        'num_spectra': [0], 'charge': [-1], 'RT': [11.0], 'abundance': [5000.0], 'rel_abundance': [100.0], 'notes': ['MS1 only'], 'GlyTouCan_ID': ['']})
    new = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'm/z': [384.15], 'RT': [11.0], 'charge': [-1], 'composition': [{'Hex': 1, 'HexNAc': 1}], 'GlyTouCan_ID': [''],
                        'n_files_ms2': [0], 'flag': [''], 'a': [100.0], 'b': [100.0], 'evidence_a': ['ms1_only'], 'evidence_b': ['ms1_only']})
    monkeypatch.setattr(gui.QMessageBox, 'information', lambda *args: None)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        view.add_filled(view.payload, ({r: (row, [None]) for r in 'ab'}, new, ['a: 1 quantified', 'b: 1 quantified']), '')
    table, spectra = view.payload['tables']['a']
    feats = view.payload['features']
    assert view.dirty and len(table) == 1 and spectra == [None] and table['charge'].dtype.kind == 'i' and table['RT'].dtype.kind == 'f' and list(table['curation']) == ['']
    assert len(feats) == 1 and feats['a'].dtype.kind == 'f' and feats['evidence_a'].iloc[0] == 'ms1_only' and view.dataset.findData(gui.FEATURES) >= 0


def test_gui_sorts_by_mass_and_compare_names(app):
    from candycrunch import gui
    from PySide6.QtCore import Qt
    # Opened, a table is sorted by mass: the [M-2H]2- of a glycan stands beside its [M-H]-, isomers by RT, as by m/z they were far apart
    comps = [{'Hex': 4, 'HexNAc': 3, 'Neu5Ac': 1, 'dHex': 1}, {'Hex': 5, 'HexNAc': 2}, {'Hex': 4, 'HexNAc': 3, 'Neu5Ac': 1, 'dHex': 1}, {'Hex': 2, 'HexNAc': 2, 'dHex': 1},
             {'Hex': 5, 'HexNAc': 2}]
    features = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'] * 5, 'm/z': [1714.6, 1235.4, 856.3, 895.3, 1235.4], 'RT': [49.11, 43.68, 52.93, 43.34, 36.77],
                             'charge': [-1, -1, -2, -1, -1], 'composition': comps, 'GlyTouCan_ID': [''] * 5, 'n_files_ms2': [2] * 5, 'a': [20.0] * 5, 'b': [20.0] * 5,
                             'evidence_a': ['ms2'] * 5, 'evidence_b': ['ms2'] * 5})
    tables = {r: (pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'predictions': [[('Gal(b1-3)GalNAc', 0.9)]], 'composition': [{'Hex': 1, 'HexNAc': 1}], 'num_spectra': [3],
                                'charge': [-1], 'RT': [11.0], 'rel_abundance': [100.0], 'evidence': ['strong'], 'notes': [''], 'ppm_error': [10.0], 'GlyTouCan_ID': ['']},
                               index = pd.Index([384.15], name = 'm/z')), [{204.09: 50.0}]) for r in ('a', 'b')}
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': ['a.mzML', 'b.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': tables, 'features': features})
    order = [view.proxy.mapToSource(view.proxy.index(i, 0)).row() for i in range(view.proxy.rowCount())]
    assert view.model.columns[view.table.horizontalHeader().sortIndicatorSection()]['title'] == 'Formula' and order == [3, 4, 1, 0, 2]
    # Long run names keep their distinguishing end in view, and the groups pane has no maximum width
    tab = gui.CompareTab(gui.GlycanImages())
    assert tab.runs.textElideMode() == Qt.ElideMiddle and [s for s in tab.findChildren(gui.QSplitter) if s.orientation() == Qt.Horizontal][0].widget(0).maximumWidth() > 10000


def test_gui_fits_laptop_screens(app, tmp_path, monkeypatch):
    import time
    from candycrunch import gui
    # The spectrum tabs may be narrower than all spectrum controls in one row (on the native platform the window's minimum went from 1381 to 897 px, which
    # fits half of a 1920 px wide screen); the spectrum controls take a second row where one has no room, and give it up again
    view = gui.ResultsView(gui.GlycanImages())
    assert view.tabs.minimumSizeHint().width() < view.spectrum.controls.sizeHint().width(), view.tabs.minimumSizeHint().width()
    panel = gui.SpectrumPanel()
    panel.resize(panel.minimumSizeHint().width(), 400)
    panel.show()
    app.processEvents()
    assert panel.more_row.indexOf(panel.more) >= 0
    panel.resize(1400, 400)
    app.processEvents()
    assert panel.controls.indexOf(panel.more) >= 0
    # also where a widget shown later, such as a feature's run, takes the row's room, which squeezed the settings until the next resize
    late = QtWidgets.QPushButton('x' * 200)
    panel.controls.insertWidget(1, late)
    app.processEvents()
    assert panel.more_row.indexOf(panel.more) >= 0
    late.deleteLater()
    # The fragment table as CSV, one row per fragment
    panel.annotate('Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', [510.19, 715.27, 990.0], [30.0, 100.0, 20.0], -1, 2.0156, 'underivatized')
    end = time.time() + 120
    while not panel.fragment_records and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args: (str(tmp_path / 'fragments'), 'CSV (*.csv)'))
    panel.export_fragments()
    table = pd.read_csv(tmp_path / 'fragments.csv', encoding = 'utf-8-sig')
    assert list(table.columns) == ['Observed m/z', 'Relative intensity (%)', 'Fragment', 'Rank', 'Theoretical m/z', 'Error (Da)', 'Error (ppm)', 'z'] and len(table) == len(panel.fragment_records) > 0
    # each peak's fragment first, then the other candidates of its mass
    assert (table['Rank'] == 1).sum() == table['Observed m/z'].nunique()
    assert 510.19 in table['Observed m/z'].tolist() and not table['Fragment'].str.contains('<').any()
    # A click on a column's title sorts the peaks by it, each with its other candidates under it, and what is copied and saved follows; Rel. int. starts from
    # the most intense
    assert panel.export.isEnabled() and '▲' in panel.fragments.toPlainText()
    panel.fragments.anchorClicked.emit(gui.QUrl('1'))
    intensities = [r['Relative intensity (%)'] for r in panel.fragment_records if r['Rank'] == 1]
    assert intensities == sorted(intensities, reverse = True) and len(intensities) == table['Observed m/z'].nunique() > 1 and panel.fragment_records[0]['Rank'] == 1
    assert all(r['Rank'] == 1 or r['Observed m/z'] == p['Observed m/z'] for p, r in zip(panel.fragment_records, panel.fragment_records[1:]))
    panel.fragments.anchorClicked.emit(gui.QUrl('1'))
    assert [r['Relative intensity (%)'] for r in panel.fragment_records if r['Rank'] == 1] == sorted(intensities)
    panel.show_message('')
    assert panel.fragment_frame().empty and not panel.export.isEnabled()


def test_gui_dark_mode(app):
    import time
    from candycrunch import gui
    light = (app.palette(), app.styleSheet())
    try:
        gui._set_theme(app, True)
        assert gui.THEME['name'] == 'dark' and gui.MUTED == gui.THEMES['dark']['muted'] and gui._themed(gui.PALETTE) == gui.PALETTE + '-dark'
        assert app.palette().color(gui.QPalette.Base).name() == gui.THEMES['dark']['base'] and app.styleSheet() == gui.STYLE.format(**gui.THEMES['dark'])
        # drawings on the dark page are stickers on a transparent background, cached apart from the light ones
        images = gui.GlycanImages()
        assert images.dark
        end = time.time() + 60
        while images.get('Gal(b1-3)GalNAc', compact = False) is None and time.time() < end:
            app.processEvents()
            time.sleep(0.05)
        image = images.get('Gal(b1-3)GalNAc', compact = False)
        assert not image.isNull() and image.hasAlphaChannel() and image.pixelColor(0, 0).alpha() == 0
        # with the sticker's white cut around the symbols
        assert any(image.pixelColor(x, y).alpha() == 255 and image.pixelColor(x, y).lightnessF() > 0.97 for x in range(0, image.width(), 3) for y in range(0, image.height(), 3))
        images.set_dark(False)
        assert images.get('Gal(b1-3)GalNAc', compact = False) is not image
        # a spectrum is drawn dark on screen
        panel = gui.SpectrumPanel()
        panel.annotate('Gal(b1-3)GalNAc', [204.09, 384.15], [10.0, 100.0], -1, 2.0156, 'underivatized')
        assert panel.request['palette'] == gui.PALETTE + '-dark'
    finally:
        gui._set_theme(app, False)
    assert gui.THEME['name'] == 'light' and gui.MUTED == '#857a90' and gui._themed(gui.PALETTE) == gui.PALETTE
    assert app.styleSheet() == gui.STYLE.format(**gui.THEMES['light'])


def test_gui_long_choices_keep_forms_narrow(app):
    from candycrunch import gui
    # A combo as wide as its longest choice widens its form beyond its view, which cuts off the form's right edge (combo arrows, buttons, Restore defaults)
    for form in (gui.SettingsPanel(), gui.CrumbsTab(gui.GlycanImages())):
        for box in form.findChildren(QtWidgets.QComboBox):
            if max((len(box.itemText(i)) for i in range(box.count())), default = 0) > 24:
                assert box.sizeAdjustPolicy() == QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon, box.itemText(0)


def test_gui_combo_lists_drop_down_within_the_screen(app):
    from candycrunch import gui
    # Fusion opened a long list as a popup as tall as the screen with the current item on the box, its first items above the screen's top edge
    gui._set_theme(app, False)
    previous = app.style().name()
    app.setStyle('Fusion')
    box = QtWidgets.QComboBox()
    box.addItems([str(i) for i in range(40)])
    box.setCurrentIndex(39)
    box.showPopup()
    screen, shown, bar = box.screen().availableGeometry(), box.view().window().geometry(), box.view().verticalScrollBar()
    assert screen.contains(shown) and shown.height() < screen.height() / 2 and bar.maximum() > 0
    box.hidePopup()
    # Such a list is only as wide as its box: clicked open, it is as wide as its longest choice
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    guard = gui._WheelGuard()
    app.installEventFilter(guard)
    box.addItem('Oxidative release (glycolic acid on Ser, lactic acid on Thr)')
    box.setFixedWidth(120)
    box.show()
    QTest.mouseClick(box, Qt.LeftButton)
    assert box.view().isVisible() and box.view().viewport().width() >= box.view().sizeHintForColumn(0) > 120
    box.hidePopup()
    box.hide()
    app.removeEventFilter(guard)
    app.setStyle(previous)


def test_gui_wheel_scrolls_past_settings(app):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtTest import QTest
    from candycrunch import gui
    assert '_WheelGuard' in inspect.getsource(gui.main)
    guard = gui._WheelGuard()
    app.installEventFilter(guard)
    panel = gui.SettingsPanel()
    panel.resize(340, 240)
    panel.show()
    app.processEvents()
    bar = panel.verticalScrollBar()
    for box, value in ((panel.inputs['glycan_class'], panel.inputs['glycan_class'].currentIndex), (panel.charge, panel.charge.value)):
        panel.ensureWidgetVisible(box)
        app.processEvents()
        before, position = value(), bar.value()
        QTest.wheelEvent(panel.windowHandle(), QPointF(box.mapTo(panel, box.rect().center())), QPoint(0, -120))
        assert value() == before and bar.value() > position
    panel.hide()
    app.removeEventFilter(guard)


def test_gui_setting_names_show_their_tooltips(app):
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QToolTip, QFormLayout, QCheckBox
    from candycrunch import gui
    guard, panel = gui._WheelGuard(), gui.SettingsPanel()
    panel.advanced_toggle.setChecked(True)
    panel.show()
    tip = lambda widget: guard.eventFilter(widget, QHelpEvent(QEvent.ToolTip, QPoint(5, 5), widget.mapToGlobal(QPoint(5, 5))))
    # A setting's name shows the tooltip of its box (testers hovered the names, which showed nothing), a long one wrapped, a short one of a box as Qt shows it
    label = panel.advanced_form.labelForField(panel.inputs['crumbs_thresh'])
    assert tip(label) and QToolTip.text().startswith('<p>') and 'fragment score' in QToolTip.text()
    assert tip(panel.inputs['crumbs_thresh']) and not tip(panel.charge)
    assert tip(panel.sample_form.labelForField(panel.charge)) and 'precursor charge' in QToolTip.text()
    # and every named setting and every checkbox has one
    for form in (panel.sample_form, panel.advanced_form):
        for row in range(form.rowCount()):
            label, field = form.itemAt(row, QFormLayout.LabelRole), form.itemAt(row, QFormLayout.FieldRole) or form.itemAt(row, QFormLayout.SpanningRole)
            widget = field.widget() if field is not None else None
            if widget is not None and (isinstance(widget, QCheckBox) or label is not None and label.widget().text()):
                assert widget.toolTip(), label.widget().text() if label is not None else widget.text()
    panel.hide()
    QToolTip.hideText()


def test_gui_chromatogram_click_shows_its_peak(app):
    from types import SimpleNamespace
    from candycrunch import gui
    import numpy as np
    # One ion's chromatogram with three peaks: isomers reported at 11 and 12 min, and a peak at 13 min that no row reports
    times = np.arange(10, 14, 0.02, dtype = np.float32)
    trace = sum(h * np.exp(-0.5 * ((times - c) / 0.08) ** 2) for c, h in ((11.0, 3e5), (12.0, 1e5), (13.0, 5e4))).astype(np.float32)

    def record(apex):
        left, right = int(np.searchsorted(times, apex - 0.3)), int(np.searchsorted(times, apex + 0.3))
        return [{'mz': 530.2, 'charge': 1, 'rt': apex, 'times': times, 'trace': trace, 'left': left, 'apex': int(np.searchsorted(times, apex)), 'right': right,
                 'baseline': 0.0, 'area': 1e5, 'others': [], 'scale': 1.0, 'windows': [(530.2 - 0.25 + i, 530.2 + 0.25 + i) for i in range(4)],
                 'scan': (np.array([530.2, 531.2]), np.array([3e5, 1.5e5]))}]

    structures, composition = ['Fuc(a1-2)Gal(b1-3)GalNAc', 'Gal(b1-3)[Fuc(a1-6)]GalNAc'], {'Hex': 1, 'HexNAc': 1, 'dHex': 1}
    table = lambda xic: (pd.DataFrame({'top1_pred': structures, 'predictions': [[(s, 0.8)] for s in structures], 'composition': [composition] * 2, 'num_spectra': [5, 3],
                                       'charge': [-1, -1], 'RT': [11.0, 12.0], 'rel_abundance': [75.0, 25.0], 'evidence': ['ms2', 'ms2'], 'notes': ['', ''],
                                       'ppm_error': [2.0, 3.0], 'GlyTouCan_ID': ['', '']}, index = pd.Index([530.2, 530.2], name = 'm/z')).assign(**({'xic': xic} if xic else {})),
                         [{384.15: 100.0}, {384.15: 80.0}])
    features = pd.DataFrame({'top1_pred': structures, 'm/z': [530.2, 530.2], 'RT': [11.0, 12.0], 'charge': [-1, -1], 'composition': [composition] * 2, 'GlyTouCan_ID': ['', ''],
                             'n_files_ms2': [2, 2], 'a': [75.0, 25.0], 'b': [75.0, 25.0], 'evidence_a': ['ms2', 'ms2'], 'evidence_b': ['ms2', 'ms2']})
    view, messages = gui.ResultsView(gui.GlycanImages()), []
    view.resize(1200, 800)
    view.show()
    view.status.connect(messages.append)
    view.set_results({'files': ['a.mzML', 'b.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': table([record(11.0), record(12.0)]), 'b': table(None)}, 'features': features})
    view.tabs.setCurrentWidget(view.quant)
    view.dataset.setCurrentIndex(view.dataset.findData('a'))
    view.select_row(0)
    assert view.quant_source == ('a', 0) and 'click another peak' in view.quant.summary.text()
    # A click on the chromatogram, at its RT in the chromatogram's axes, shows the row of the peak clicked
    canvas = view.quant.chart.canvas
    canvas.grab()
    canvas.figure.layout()
    x, y = canvas.figure.axes[0].page(12.03, 5e4)
    view.quant.pick(SimpleNamespace(x = x, y = y))
    assert view.row == 1 and view.quant_source == ('a', 1)
    # A press beside the chromatogram, on the survey scan, reads no time
    shown, (x0, y0, w, h) = len(messages), canvas.figure.axes[1].rect
    view.quant.pick(SimpleNamespace(x = x0 + w / 2, y = y0 + h / 2))
    assert view.row == 1 and view.quant_source == ('a', 1) and len(messages) == shown
    # The peak shown says so, and a peak that no row reports is named in the status line
    view.quant.picked.emit(0, 11.98)
    assert view.row == 1 and 'the one shown' in messages[-1]
    view.quant.picked.emit(0, 13.0)
    assert view.row == 1 and 'No glycan peak of a' in messages[-1] and '13.00' in messages[-1]
    # In the feature table it shows the peak's feature, with Quantification still on the run clicked
    view.dataset.setCurrentIndex(view.dataset.findData(gui.FEATURES))
    view.select_row(int(np.flatnonzero(view.frame['top1_pred'] == structures[0])[0]))
    assert view.quant_source == ('a', 0)
    view.quant.picked.emit(0, 12.0)
    assert view.frame['top1_pred'].iat[view.row] == structures[1] and view.quant_source == ('a', 1)
    # The chromatogram marks the ion's other peak in the table, and a folded glycan with a free reducing end is named and shown by a click on its ion
    drawn = lambda: [o['text'] for o in view.quant.draw(gui.vc.Figure(6.4, 3.0, gui.PALETTE)).display_list() if o.get('kind') == 'text']
    assert np.allclose(view.quant.others, [[11.0]]) and 'Other reported peaks' in drawn()
    view.quant.show(record(11.0) + [{**record(12.0)[0], 'mz': 528.18, 'end': 'free'}], 75.0)
    assert 'free reducing end' in view.quant.ion.itemText(1) and 'free reducing end' in view.quant.summary.text() and 'Other reported peaks' not in drawn()
    view.quant.summary.linkActivated.emit('1')
    assert view.quant.ion.currentIndex() == 1 and any('528.18' in x for x in drawn())
    view.hide()



def test_gui_runs_tab(app):
    """The Runs tab of a batch: per run its glycan peaks, MS1-only peaks, MS2 spectra, median confidence and ppm error, summed signal, and RT shift, with a
    run far from the others in red; a click on a run shows its table, curation counts at once, and a single run has no such tab"""
    import numpy as np
    from candycrunch import gui

    def table(n, spectra, ppm, signal):
        df = pd.DataFrame({'m/z': 384.15 + np.arange(n), 'top1_pred': ['Gal(b1-3)GalNAc'] * n, 'predictions': [[('Gal(b1-3)GalNAc', 0.9)]] * n,
                           'composition': [{'Hex': 1, 'HexNAc': 1}] * n, 'num_spectra': [spectra] * (n - 1) + [0], 'charge': [-1] * n, 'RT': 10.0 + np.arange(n),
                           'rel_abundance': [100 / n] * n, 'abundance': [signal / n] * n, 'confidence': [0.8] * (n - 1) + [np.nan], 'ppm_error': [ppm] * n,
                           'evidence': ['ms2'] * (n - 1) + ['ms1_only'], 'notes': [''] * n, 'GlyTouCan_ID': [''] * n})
        return df, [{204.09: 50.0}] * (n - 1) + [None]

    tables = {'a': table(20, 5, 2.0, 1e8), 'b': table(21, 5, 2.5, 1.2e8), 'c': table(19, 5, 1.5, 0.9e8), 'd': table(8, 2, 30.0, 1e7)}
    features = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'm/z': [384.15], 'RT': [10.0], 'charge': [-1], 'composition': [{'Hex': 1, 'HexNAc': 1}],
                             'GlyTouCan_ID': [''], 'n_files_ms2': [4], **{r: [5.0] for r in tables}})
    # (b, c, and d elute 0.5, 1, and 1.5 min later than a, the run they were aligned to)
    features.attrs.update(rt_reference = 'a', rt_drift = {r: (-0.5 * k, 0.0, 0.0, 10.0, 30.0, 0, 0.1) for k, r in enumerate('bcd', 1)})
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': [f'{r}.mzML' for r in tables], 'settings': dict(gui.DEFAULTS), 'tables': tables, 'features': features})
    runs = view.run_table
    assert view.tabs.isTabVisible(view.tabs.indexOf(runs)) and all(runs.horizontalHeaderItem(c).toolTip() for c in range(runs.columnCount()))
    cells = [[runs.item(r, c).text() for c in range(runs.columnCount())] for r in range(runs.rowCount())]
    assert cells[0] == ['a', '20', '1', '95', '0.80', '+2.0', '1.00 \u00d7 10\u2078', '+0.0'] and [row[-1] for row in cells[1:]] == ['+0.5', '+1.0', '+1.5']
    # d has fewer peaks and spectra, a mass error and a signal far from the others; equal confidences are never far
    assert {(r, c) for r in range(runs.rowCount()) for c in range(runs.columnCount()) if runs.item(r, c).font().bold()} == {(3, 1), (3, 3), (3, 5), (3, 6)}
    assert 'robust standard deviations' in runs.item(3, 1).toolTip()
    # The run names keep room to tell the runs apart in a pane too narrow for every column, and take what is left in a wide one
    view.tabs.setCurrentWidget(runs)
    view.show()
    for width in (view.minimumSizeHint().width(), 2400):
        view.resize(width, 700)
        for _ in range(10):
            app.processEvents()
        assert runs.columnWidth(0) >= 130 and (width < 2400 or runs.horizontalScrollBar().maximum() == 0 and runs.columnWidth(0) > 300)
    view.hide()
    # A click on a run shows its table, and a peak excluded there leaves its count
    runs.cellClicked.emit(3, 0)
    assert view.dataset.currentData() == 'd'
    view.select_row(0)
    view.toggle_excluded()
    assert runs.item(3, 1).text() == '7'
    view.set_results({'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': table(20, 5, 2.0, 1e8)}, 'features': None})
    assert not view.tabs.isTabVisible(view.tabs.indexOf(runs))


def test_gui_results_curation(app, tmp_path, monkeypatch):
    from candycrunch import gui
    df = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc'],
                       'predictions': [[('Gal(b1-3)GalNAc', 0.9), ('Gal(b1-4)GlcNAc', 0.05)], [('Fuc(a1-2)Gal(b1-3)GalNAc', 0.8)]],
                       'composition': [{'Hex': 1, 'HexNAc': 1}, {'Hex': 1, 'HexNAc': 1, 'dHex': 1}], 'num_spectra': [3, 5], 'charge': [-1, -1],
                       'RT': [14.3, 26.8], 'rel_abundance': [40.0, 60.0], 'evidence': ['strong', 'strong'], 'notes': ['', ''],
                       'ppm_error': [10.0, 20.0], 'GlyTouCan_ID': ['', '']}, index = pd.Index([384.15, 530.2], name = 'm/z'))
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (df, [{204.09: 10.0, 384.15: 100.0}, {}])}, 'features': None})
    assert view.model.rowCount() == 2
    view.filter('dHex')
    assert view.proxy.rowCount() == 1
    view.filter('')
    view.select_row(0)
    # A hovered supporting peak must leave the glycan map's selection marker alone
    view.spectrum.support_hovered.emit(('Gal(b1-3)GalNAc', (0,), None))
    view.show_row(1)
    view.show_row(0)
    view.curate('Gal(b1-4)GlcNAc', 'reassigned')
    # Enter structure… refuses one whose parentheses do not pair up, which glycowork before 1.12.2 hands back unchanged ('Gal(b1-4' went into the table and its exports)
    warned = []
    monkeypatch.setattr(gui.QInputDialog, 'getText', lambda *args, **kwargs: ('Gal(b1-4', True))
    monkeypatch.setattr(gui.QMessageBox, 'warning', lambda parent, title, text: warned.append(text))
    monkeypatch.setattr(gui.QMessageBox, 'question', lambda *args: gui.QMessageBox.Yes)
    view.enter_structure()
    assert view.frame['top1_pred'].iat[0] == 'Gal(b1-4)GlcNAc' and warned and ('do not pair up' in warned[0] or 'Mismatching parentheses' in warned[0]), warned
    view.select_row(1)
    view.toggle_excluded()
    out = view.export_frame(view.current_frame())
    assert out['top1_pred'].tolist() == ['Gal(b1-4)GlcNAc'] and out['curation'].tolist() == ['reassigned']
    # the reduced (alditol) Hex1HexNAc1 of the default reducing end, after its composition
    assert out['formula'].tolist() == ['C14H27NO11'] and list(out.columns).index('formula') == list(out.columns).index('composition') + 1
    # compositions as the table shows them (names by default); View > Compositions as switches table, detail pane, and exports together, the choice kept in
    # QSettings: of a test organization, in an INI file of its own, so that the user's settings stay as they are
    from PySide6.QtCore import QSettings
    assert out['composition'].tolist() == ['Hex1HexNAc1']
    names = app.organizationName(), app.applicationName()
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path))
    app.setOrganizationName('CandyCrunchTest')
    app.setApplicationName('CandyCrunchTest')
    try:
        menu = gui.QMenu()
        for style, table, detail in (('letters', ['H1N1', 'H1N1F1'], 'H1N1F1'), ('names', ['Hex1HexNAc1', 'Hex1HexNAc1dHex1'], 'Hex1HexNAc1dHex1')):
            gui._composition_menu(menu, view.set_composition_style)
            next(a for a in menu.actions() if a.data() == style).trigger()
            gui._composition_menu(menu, view.set_composition_style)
            assert [a.data() for a in menu.actions() if a.isChecked()] == [style] and QSettings().value('composition_format') == style
            assert next(c for c in view.model.columns if c['title'] == 'Composition')['text'] == table and view.composition.text() == detail
            assert view.export_frame(view.current_frame())['composition'].tolist() == table[:1]
        # the filter finds a composition in either notation
        view.filter('H1N1F1')
        assert view.proxy.rowCount() == 1
        view.filter('')
    finally:
        gui.DISPLAY['composition'] = 'names'
        app.setOrganizationName(names[0])
        app.setApplicationName(names[1])
        QSettings.setDefaultFormat(QSettings.NativeFormat)
    assert gui.format_composition({'Hex': 5, 'HexNAc': 4, 'dHex': 1, 'Neu5Ac': 2}, 'letters') == 'H5N4F1A2'
    assert gui.format_composition({'Hex': 5, 'HexNAc': 4, 'Neu5Ac_a2-6': 1, 'Neu5Ac_a2-3': 1}, 'names') == 'H5N4E1L1'


def test_gui_ms3(app):
    from candycrunch import gui
    df = pd.DataFrame({'top1_pred': ['Fuc(a1-2)Gal(b1-3)GalNAc'], 'predictions': [[('Fuc(a1-2)Gal(b1-3)GalNAc', 0.8)]],
                       'composition': [{'Hex': 1, 'HexNAc': 1, 'dHex': 1}],
                       'num_spectra': [5], 'charge': [-1], 'RT': [26.8], 'rel_abundance': [100.0],
                       'evidence': ['strong'], 'notes': [''], 'ppm_error': [20.0],
                       'GlyTouCan_ID': [''], 'ms3': [
            [(384.15, {204.09: 10.0, 222.1: 50.0}), (384.2, {222.0: 30.0}), (325.1, {163.06: 5.0})]]},
                      index = pd.Index([530.2], name = 'm/z'))
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results(
        {'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (df, [{384.15: 100.0, 325.1: 40.0}])},
         'features': None})
    view.select_row(0)
    # MS3 spectra are pooled per isolated fragment, merging peaks within half the mass tolerance
    assert [(round(p, 3), len(peaks), n) for p, peaks, n in view.ms3_groups] == [(325.1, 1, 1), (384.175, 2, 2)]
    assert view.tabs.isTabVisible(view.tabs.indexOf(view.ms3_tab))
    view.open_ms3(1)
    assert view.tabs.currentWidget() is view.ms3_tab and view.ms3_panel.request['kwargs']['ms3_precursor'] == \
           view.ms3_groups[1][0]
    assert 'ms3' not in view.export_frame(view.current_frame()).columns


def test_gui_survey_scans_only(app, tmp_path, monkeypatch):
    """A run of survey scans only (full-MS profiling) has no MS2 to predict from, so its empty results open, the message saying why, and Add glycans…
    quantifies a transition list's glycans in them, as the transitions setting of wrap_inference does (test_transitions_without_ms2)"""
    import re
    import sys
    import threading
    import time
    from pathlib import Path
    from PySide6.QtCore import QEventLoop, QSettings
    from candycrunch import gui
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / 'settings'))
    monkeypatch.setattr(gui, 'REPORT_DSN', '')
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    monkeypatch.setattr(threading, 'excepthook', threading.excepthook)
    shown = []
    for kind in ('information', 'warning', 'critical'):
        monkeypatch.setattr(gui.QMessageBox, kind, lambda *args, kind = kind: shown.append((kind, args[2])))
    monkeypatch.setattr(gui.QMessageBox, 'question', lambda *args: gui.QMessageBox.Yes if 'Quit' in args[2] else gui.QMessageBox.Discard)
    # GPST000029's survey scans, as a full-MS profiling run gives them
    text = (Path(__file__).parents[1] / 'packaging' / 'self_test.mzML').read_text(encoding = 'utf-8')
    blocks = re.findall(r'<spectrum .*?</spectrum>', text, re.S)
    path, listed = tmp_path / 'survey.mzML', tmp_path / 'transitions.csv'
    path.write_text(text[:text.index(blocks[0])] + ''.join(b for b in blocks if re.search(r'accession="MS:1000511"[^>]*value="1"', b)) +
                    text[text.index(blocks[-1]) + len(blocks[-1]):], encoding = 'utf-8')
    listed.write_text('Molecule Name,Explicit Retention Time\nFuc(a1-2)Gal(b1-3)GalNAc,26.72\nFuc(a1-2)Gal(b1-3)[GlcNAc(b1-6)]GalNAc,27.6\n', encoding = 'utf-8')
    monkeypatch.setattr(gui.QFileDialog, 'getOpenFileName', lambda *args, **kwargs: (str(listed), ''))
    window = gui.MainWindow([])
    try:
        window.settings.add_paths([str(path)], detect = False)
        window.run()
        deadline = time.time() + 300
        while (window.run_pending or window.runner.busy) and time.time() < deadline:
            app.processEvents(QEventLoop.AllEvents, 100)
        assert window.pages.currentWidget() is window.results and window.results.proxy.rowCount() == 0 and window.results.add_glycans.isEnabled()
        assert shown == [('information', "CandyCrunch found no glycan peaks, as survey.mzML has no MS2 spectra. Glycans you know are in the samples are quantified from "
                                         "their survey scans with Add glycans… and a transition list.")]
        window.results.fill_glycans()
        deadline = time.time() + 120
        while not window.results.add_glycans.isEnabled() and time.time() < deadline:
            app.processEvents(QEventLoop.AllEvents, 100)
        app.processEvents()
        table = window.results.payload['tables']['survey'][0]
        # (the run with its MS2 spectra integrates them to 42,096 and 11,184)
        assert window.results.proxy.rowCount() == 2 and list(table['top1_pred']) == ['Fuc(a1-2)Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)[GlcNAc(b1-6)]GalNAc']
        assert table['abundance'].round(-2).tolist() == [42100, 11200] and window.results.dirty
    finally:
        window.close()
        QSettings.setDefaultFormat(QSettings.NativeFormat)


def test_gui_quantification(app):
    import re
    from candycrunch import gui
    import numpy as np
    times = np.arange(10, 14, 0.05, dtype = np.float32)
    def record(mz, z, apex, height):
        trace = (height * np.exp(-0.5 * ((times - apex) / 0.1) ** 2)).astype(np.float32)
        left, right = int(np.searchsorted(times, apex - 0.4)), int(np.searchsorted(times, apex + 0.4))
        return {'mz': mz, 'charge': z, 'rt': apex, 'times': times, 'trace': trace, 'left': left, 'apex': int(np.searchsorted(times, apex)), 'right': right,
                'baseline': 0.0, 'area': float(np.sum((trace[left + 1:right + 1] + trace[left:right]) * np.diff(times[left:right + 1])) / 2), 'others': [], 'scale': 1.0,
                'windows': [(mz - 0.25 + i / z, mz + 0.25 + i / z) for i in range(4)], 'scan': (np.array([mz, mz + 1 / z]), np.array([height, height / 2]))}
    # Run a: the first peak sums two integrations (its ion and a charge state folded into it); run b has no record (an older session)
    xic = [[record(530.2, 1, 12.0, 3e5), record(264.6, 2, 12.0, 1e5)], [record(384.15, 1, 11.0, 1e5)]]
    raw = [sum(d['area'] for d in x) for x in xic]
    tables = {}
    for run, values in (('a', [r / sum(raw) * 100 for r in raw]), ('b', [70.0, 30.0])):
        tables[run] = (pd.DataFrame({'top1_pred': ['Fuc(a1-2)Gal(b1-3)GalNAc', 'Gal(b1-3)GalNAc'], 'predictions': [[('Fuc(a1-2)Gal(b1-3)GalNAc', 0.8)], [('Gal(b1-3)GalNAc', 0.9)]],
                                     'composition': [{'Hex': 1, 'HexNAc': 1, 'dHex': 1}, {'Hex': 1, 'HexNAc': 1}], 'num_spectra': [5, 3], 'charge': [-1, -1], 'RT': [12.0, 11.0],
                                     'rel_abundance': values, 'evidence': ['strong', 'strong'], 'notes': ['', ''], 'ppm_error': [20.0, 10.0], 'GlyTouCan_ID': ['', '']},
                                    index = pd.Index([530.2, 384.15], name = 'm/z')).assign(**({'xic': xic} if run == 'a' else {})), [{384.15: 100.0}, {204.09: 50.0}])
    features = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc'], 'm/z': [384.15, 530.2], 'RT': [11.0, 12.0], 'charge': [-1, -1],
                             'composition': [{'Hex': 1, 'HexNAc': 1}, {'Hex': 1, 'HexNAc': 1, 'dHex': 1}], 'GlyTouCan_ID': ['', ''], 'n_files_ms2': [2, 2],
                             'a': [tables['a'][0]['rel_abundance'].iat[1], tables['a'][0]['rel_abundance'].iat[0]], 'b': [30.0, 70.0],
                             'evidence_a': ['strong', 'strong'], 'evidence_b': ['strong', 'ms1_only']})
    features.attrs.update(rt_drift = {'b': (0.0, 0.0, 0.0, 10.0, 13.0, 0.0, 0.1)}, rt_reference = 'a')
    view = gui.ResultsView(gui.GlycanImages())
    view.resize(1200, 800)
    view.show()
    view.set_results({'files': ['a.mzML', 'b.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': tables, 'features': features})
    view.tabs.setCurrentWidget(view.quant)
    view.select_row(view.proxy.mapToSource(view.proxy.index(1, 0)).row())
    # A feature's integration in every run with it, MS1 signal only too; the run whose spectrum is shown comes first
    assert view.frame['top1_pred'].iat[view.row] == 'Fuc(a1-2)Gal(b1-3)GalNAc'
    assert [view.quant.run.itemText(i) for i in range(view.quant.run.count())] == ['a', 'b (MS1 signal only)'] and view.quant_source == ('a', 0)
    assert view.quant.ion.count() == 2 and view.quant.ion.isVisibleTo(view.quant) and '75%' in view.quant.summary.text()
    # A short chart (108 pt, as a short pane gives) keeps its axis names and titles on the page, on screen and in its files (fixed fractions ran the names off its
    # foot and the titles off its head)
    view.quant.window().resize(view.minimumSizeHint())
    for _ in range(10):
        app.processEvents()
    assert view.quant.chart.canvas.height() >= 150 and view.quant.stack.geometry().bottom() < view.quant.stack.parentWidget().height()
    view.resize(1200, 800)
    figure = view.quant.draw(gui.vc.Figure(6.4, 1.5, gui.PALETTE))
    texts = [o for o in figure.display_list() if o.get('kind') == 'text']
    names = [o for o in texts if o['text'] in ('Retention time (min)', 'm/z (shaded: summed)')]
    titles = [o for o in texts if o['text'].startswith(('Extracted ion chromatogram', 'Survey scan'))]
    assert len(names) == 2 and all(o['ctm'][5] + o['y'] > 0 for o in names), [(o['ctm'][5], o['y']) for o in names]
    assert titles and all(o['ctm'][5] + o['y'] + 0.72 * o['size'] < figure.height for o in titles), [(o['ctm'][5] + o['y'], figure.height) for o in titles]
    # and its legend, inside the chromatogram, names what the axes hold rather than running over the tick labels
    legend = [o for o in texts if o['text'] in ('Integrated', 'Baseline', 'Peak RT', "CandyCrunch's range") or re.match(r'(m/z \d|z = )', o['text'])]
    assert legend and all(o['ctm'][5] + o['y'] - 0.2 * o['size'] > figure.axes[0].rect[1] for o in legend), [(o['text'], o['ctm'][5] + o['y'], figure.axes[0].rect[1]) for o in legend]
    a, before = tables['a'][0], tables['a'][0]['rel_abundance'].copy()
    # Half the peak's range: the run's abundances stay percentages, and the feature table's column of the run follows
    view.quant.select(0, 11.6, 12.0)
    assert np.isclose(a['rel_abundance'].sum(), 100) and a['rel_abundance'].iat[0] < before.iat[0] and np.isclose(features['a'].sum(), 100)
    assert np.isclose(features.loc[features['top1_pred'] == 'Fuc(a1-2)Gal(b1-3)GalNAc', 'a'].iat[0], a['rel_abundance'].iat[0])
    assert a['curation'].iat[0] == 'area edited' and features['curation'].iat[1] == 'area edited' and view.quant.automatic.isVisibleTo(view.quant) and view.dirty
    assert 'xic' not in view.export_frame(a).columns
    # A structure assigned keeps the note; CandyCrunch's range again restores every value
    view.curate('Fuc(a1-2)Gal(b1-4)GlcNAc', 'reassigned')
    assert a['curation'].iat[0] == 'reassigned; area edited'
    view.quant.automatic.click()
    assert np.allclose(a['rel_abundance'], before) and a['curation'].iat[0] == 'reassigned' and 'auto' not in a['xic'].iat[0][0]
    # Results without records (older sessions) and runs without survey scans say why there is nothing to show
    view.quant.run.setCurrentIndex(1)
    assert 'earlier CandyCrunch' in view.quant.message.text()
    view.quant.show([], 50.0)
    assert 'survey scans' in view.quant.message.text()
    # The glycan map's chromatogram sums every integrated peak, so its area is the run's summed area (but the ramps from zero into each range), and the
    # selected peak is ringed on it too
    view.dataset.setCurrentIndex(view.dataset.findData('a'))
    top, grid, total = view.map_chromatogram
    assert np.isclose((getattr(np, 'trapezoid', None) or np.trapz)(total, grid), sum(raw), rtol = 1e-3)
    view.tabs.setCurrentWidget(view.map)
    assert len(view.map.canvas.rings) == 2 and view.map.canvas.rings[1][0] is top
    # A run without records (run b) has none, and the feature table draws the runs that have one
    view.dataset.setCurrentIndex(view.dataset.findData('b'))
    assert view.map_chromatogram is None and len(view.map.canvas.rings) == 1
    # A dark window's map is saved as a file draws it, on a light page with the light page's grays (its points without a confidence), the window's unchanged
    fills = lambda figure: sorted(tuple(round(v * 255) for v in o['fill_rgb']) for o in figure.display_list() if o.get('fill_rgb'))
    light = fills(view.map.figure)
    gui._set_theme(app, True)
    view.map.set_palette(gui._themed(view.map.palette))
    view.draw_map()
    shown, points, saved = view.map.figure, view.map_points, view.map.export()
    assert fills(saved) == light != fills(shown) and view.map.figure is shown and view.map_points is points and points.ax in shown.axes
    gui._set_theme(app, False)
    view.map.set_palette(gui._themed(view.map.palette))
    view.dataset.setCurrentIndex(view.dataset.findData(gui.FEATURES))
    assert "at its own retention times; the map's features on the clock of a" in ' '.join(getattr(ax, 'title_text', None) or '' for ax in view.map.figure.axes)
    # The chromatogram over the map shares its time axis, the two plots lined up whatever the map's color bar takes
    view.map.figure.layout()
    top, ax = view.map.figure.axes
    assert top.get_xlim() == ax.get_xlim() and (top.rect[0], top.rect[2]) == (ax.rect[0], ax.rect[2]) and top.rect[3] < ax.rect[3]
    # An integration edited in a run's own table reaches the feature that sums the row with another of its glycan (here its second charge state), and the
    # feature stays linked to both rows
    xic = [[record(530.2, 1, 12.0, 3e5)], [record(264.6, 2, 12.05, 1e5)], [record(384.15, 1, 11.0, 1e5)]]
    shares = [x[0]['area'] / sum(y[0]['area'] for y in xic) * 100 for x in xic]
    rows = pd.DataFrame({'top1_pred': ['Fuc(a1-2)Gal(b1-3)GalNAc'] * 2 + ['Gal(b1-3)GalNAc'], 'predictions': [[('Fuc(a1-2)Gal(b1-3)GalNAc', 0.8)]] * 2 + [[('Gal(b1-3)GalNAc', 0.9)]],
                         'composition': [{'Hex': 1, 'HexNAc': 1, 'dHex': 1}] * 2 + [{'Hex': 1, 'HexNAc': 1}], 'num_spectra': [5, 2, 3], 'charge': [-1, -2, -1],
                         'RT': [12.0, 12.05, 11.0], 'rel_abundance': shares, 'evidence': ['strong'] * 3, 'notes': [''] * 3, 'ppm_error': [20.0, 15.0, 10.0],
                         'GlyTouCan_ID': [''] * 3, 'xic': xic}, index = pd.Index([530.2, 264.6, 384.15], name = 'm/z'))
    summed = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc'], 'm/z': [384.15, 530.2], 'RT': [11.0, 12.0], 'charge': [-1, -1],
                           'composition': [{'Hex': 1, 'HexNAc': 1}, {'Hex': 1, 'HexNAc': 1, 'dHex': 1}], 'GlyTouCan_ID': ['', ''], 'n_files_ms2': [1, 1],
                           'a': [shares[2], shares[0] + shares[1]], 'evidence_a': ['strong', 'strong']})
    one = gui.ResultsView(gui.GlycanImages())
    one.resize(1200, 800)
    one.show()
    one.set_results({'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (rows, [{384.15: 100.0}] * 3)}, 'features': summed})
    one.dataset.setCurrentIndex(one.dataset.findData('a'))
    one.tabs.setCurrentWidget(one.quant)
    one.select_row(1)
    one.quant.select(0, 11.9, 12.05)
    rows = one.payload['tables']['a'][0]
    assert rows['rel_abundance'].iat[1] < shares[1] and np.isclose(summed['a'].iat[1], rows['rel_abundance'].iloc[:2].sum()) and np.isclose(summed['a'].sum(), 100)
    assert one.feature_rows(1) == {'a': [0, 1]} and summed['curation'].iat[1] == 'area edited'


def test_gui_experiments(app):
    from candycrunch import gui
    panel = gui.SettingsPanel()
    panel.add_paths([os.path.abspath(f'{name}.mzML') for name in ('a', 'b', 'c')])
    gui._set_combo(panel.inputs['glycan_class'], 'O')
    panel.move_runs([panel.files.topLevelItem(0).child(2)], panel.add_experiment(panel.values()))
    gui._set_combo(panel.inputs['glycan_class'], 'N')
    # Every experiment keeps its own settings, and only its own runs are harmonized
    assert [(name, len(files), settings['glycan_class']) for name, files, settings in panel.experiments()] == [('Experiment 1', 2, 'O'), ('Experiment 2', 1, 'N')]
    panel.files.setCurrentItem(panel.files.topLevelItem(0))
    assert panel.inputs['glycan_class'].currentData() == 'O' and panel.batch.isVisibleTo(panel)
    # Moving the last run out of an experiment removes it
    panel.move_runs([panel.files.topLevelItem(1).child(0)], panel.files.topLevelItem(0))
    assert [name for name, _, _ in panel.experiments()] == ['Experiment 1'] and len(panel.paths()) == 3


def test_gui_run_folders_from_add_files(app, tmp_path):
    from PySide6.QtCore import QSettings, QTimer
    from candycrunch import gui
    for inner in ('a.d/analysis.tdf', 'b.D/AcqData/MSScan.bin', 'c.raw/_FUNC001.DAT', 'plain/x.mzML'):
        (tmp_path / inner).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / inner).write_bytes(b'')
    # A file or folder inside a .d or Waters .raw folder is that run, once
    panel = gui.SettingsPanel()
    panel.add_paths([str(tmp_path / x) for x in ('a.d/analysis.tdf', 'b.D/AcqData', 'b.D/AcqData/MSScan.bin', 'c.raw/_FUNC001.DAT')], detect = False)
    assert sorted(map(os.path.basename, panel.paths())) == ['a.d', 'b.D', 'c.raw']
    # One run in several formats is added once, from its vendor file, whether picked together or found in a folder (a folder named as a run stays)
    for name in ('d.raw', 'd.mzML', 'plain/e.mzML', 'plain/e.raw', 'plain/e.mgf', 'plain.mzML'):
        (tmp_path / name).write_bytes(b'')
    panel.add_paths([str(tmp_path / x) for x in ('d.mzML', 'd.raw', 'plain', 'plain.mzML')], detect = False)
    assert sorted(map(os.path.basename, panel.paths())) == ['a.d', 'b.D', 'c.raw', 'd.raw', 'e.raw', 'plain.mzML', 'x.mzML']
    # Add files… opens beside a run folder it was left in, passes through other folders, and takes a run folder it is opened into as that run
    window, added, seen = QtWidgets.QMainWindow(), [], []
    window.store, window.add_runs = QSettings(str(tmp_path / 'settings.ini'), QSettings.IniFormat), added.extend
    window.store.setValue('folder', str(tmp_path / 'b.D' / 'AcqData'))

    def browse():
        # Entered as a double-click enters a folder (setDirectory does not tell)
        dialog = next(w for w in app.topLevelWidgets() if isinstance(w, QtWidgets.QFileDialog) and w.isVisible())
        seen.append(os.path.normpath(dialog.directory().absolutePath()))
        dialog.directoryEntered.emit(str(tmp_path / 'plain'))
        seen.append(dialog.isVisible())
        dialog.directoryEntered.emit(str(tmp_path / 'a.d'))
        QTimer.singleShot(2000, dialog.reject)

    QTimer.singleShot(200, browse)
    gui.MainWindow.choose_files(window)
    assert seen == [str(tmp_path), True] and added == [str(tmp_path / 'a.d')] and os.path.normpath(window.store.value('folder')) == str(tmp_path)
    assert window.statusBar().currentMessage().startswith('a.d added')


def test_gui_maldi(app, tmp_path):
    import queue
    from candycrunch import gui
    # A folder that holds Bruker flex spectra is one run, its .t2d files are runs, and a fid is its spectrum's; other apps' run lists take none of them
    for inner in ('plate/0_A1/1/1SRef/fid', 'plate/0_A1/1/1SRef/acqus', 'sciex/a.t2d', 'sciex/notes.txt', 'peaks.csv'):
        (tmp_path / inner).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / inner).write_bytes(b'##$POLARI= 0 \n')
    panel = gui.SettingsPanel()
    panel.add_paths([str(tmp_path / x) for x in ('plate', 'sciex', 'peaks.csv')], detect = False)
    assert [os.path.basename(p) for p in panel.paths()] == ['plate', 'a.t2d', 'peaks.csv']
    assert gui.run_paths([str(tmp_path / 'plate/0_A1/1/1SRef/fid')], ('.t2d',)) == [str(tmp_path / 'plate' / '0_A1' / '1' / '1SRef')] and gui.run_paths([str(tmp_path / 'plate')]) == []
    results = queue.Queue()
    gui._detect_run(str(tmp_path / 'plate'), results)
    assert results.get()[1] == {'mode': 'negative', 'trap': 'other', 'lc': 'infusion'}
    # (an ion trap's .d folder is an LC run, whose file tells nothing here)
    (tmp_path / 'trap.d').mkdir()
    (tmp_path / 'trap.d' / 'Analysis.yep').write_bytes(b'')
    gui._detect_run(str(tmp_path / 'trap.d'), results)
    assert results.get()[1] == {}
    # Its table has q-values and each spectrum's shares instead of retention times, and its map the abundances over m/z
    table = pd.DataFrame({'top1_pred': [None] * 2, 'predictions': [[]] * 2, 'composition': [{'Hex': 5, 'HexNAc': 2}, {'Hex': 5, 'HexNAc': 4}], 'num_spectra': [0, 0], 'charge': [1, 1], 'RT': [0.0, 0.0],
                          'abundance': [3e4, 7e4], 'rel_abundance': [30.0, 70.0], 'rel_abundance_A1': [20.0, 80.0], 'q_value': [0.0, 0.01], 'notes': ['', ''], 'ppm_error': [3.0, 4.0], 'GlyTouCan_ID': ['', ''],
                          'adduct': ['Na+'] * 2}, index = pd.Index([1257.42, 1663.58], name = 'm/z'))
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': [str(tmp_path / 'plate')], 'settings': dict(gui.DEFAULTS), 'tables': {'plate': (table, [None, None])}, 'features': None})
    titles = [c['title'] for c in view.model.columns]
    assert 'RT' not in titles and {'q', 'A1'} <= set(titles)
    view.select_row(1)
    assert 'Peak area' in view.facts.text() and 'min' not in view.facts.text()
    view.draw_map()
    assert (view.map_points.ax.xlabel, view.map_points.ax.ylabel) == ('m/z', 'Relative abundance (%)')
    # ... or its spectrum counts, in a run without retention times and intensities (an .mgf of m/z alone)
    view.set_results({'files': ['a.mgf'], 'settings': dict(gui.DEFAULTS), 'features': None,
                      'tables': {'a': (table.drop(columns = ['abundance', 'rel_abundance', 'rel_abundance_A1', 'q_value']).assign(num_spectra = [3, 1]), [{204.09: 1.0}] * 2)}})
    view.draw_map()
    assert view.map_points.ax.ylabel == 'MS2 spectra'


def test_gui_glycan_class_list(app):
    from candycrunch import gui
    panel = gui.SettingsPanel()
    # N- and O-glycans measured together are one choice, sent to wrap_inference as a list; lists from sessions come back in any order
    panel.set_values({**panel.values(), 'glycan_class': ['O', 'N']})
    assert panel.inputs['glycan_class'].currentData() == 'N+O' and panel.values()['glycan_class'] == ['N', 'O']
    # A list the combo does not offer becomes a choice of its own, and a list of one class is that class
    panel.set_values({**panel.values(), 'glycan_class': ['free', 'O']})
    assert panel.values()['glycan_class'] == ['O', 'free'] and panel.inputs['glycan_class'].currentText() == 'O-glycans and Free oligosaccharides (e.g., milk)'
    panel.set_values({**panel.values(), 'glycan_class': ['lipid']})
    assert panel.values()['glycan_class'] == 'lipid'
    panel.add_paths([os.path.abspath('a.mzML')], detect = False)
    panel.set_values({**panel.values(), 'glycan_class': ['N', 'O']})
    assert panel.experiments()[0][2]['glycan_class'] == ['N', 'O']


def test_gui_supporting_ions(app):
    import time
    from candycrunch import gui
    panel = gui.SpectrumPanel()
    panel.annotate('Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', [510.19, 715.27], [30.0, 100.0], -1, 2.0156, 'underivatized',
                   candidates = ['Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc'])
    end = time.time() + 120
    while 'Supported by' not in panel.fragments.toPlainText() and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    # The supporting peaks sit above the fragment table, which is kept, and their count goes into the summary line
    text = panel.fragments.toPlainText()
    assert 'Fuc(a1-2) on Gal(b1-4)GlcNAc' in text and '510.19' in text and 'vs Fuc(a1-2)Gal(b1-3)' in text and 'Observed m/z' in text, panel.message.text() or panel.summary.text()
    assert 'residues placed by diagnostic fragments' in panel.summary.text()


def test_gui_spectrum_in_a_short_pane(app):
    import time
    from candycrunch import gui
    # A title too wide for one line at 12 points takes 9 and stays on the page (two lines at 12 points ran off its top), and a pane under 300 px high, as in a
    # laptop's window, shows none, as a long one ran over the fragment cartoons; a pane far shorter than the spectrum was laid out for scrolls rather than
    # squeezing its axis name off the foot
    g = 'GlcNAc(b1-2)Man(a1-3/6)[Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    panel = gui.SpectrumPanel()

    def titles(height):
        panel.resize(637, height)
        panel.show()
        panel.annotate(g, [204.09, 366.14, 528.19, 690.24, 731.27, 893.32, 1055.37], [40.0, 100.0, 60.0, 30.0, 50.0, 20.0, 10.0], 1, None, 'underivatized')
        end = time.time() + 120
        while (panel.drawn is None or panel.drawn[0]['key'] != panel.request['key']) and time.time() < end:
            app.processEvents()
            time.sleep(0.05)
        figure = panel.canvas.figure
        return figure.height, [o for o in figure.display_list() if o.get('kind') == 'text' and o['size'] >= 9 and o['ctm'][5] + o['y'] > figure.axes[0].rect[1] + figure.axes[0].rect[3]]

    height, found = titles(420)
    assert found and all(o['size'] == 9 and o['ctm'][5] + o['y'] + 0.72 * o['size'] < height for o in found), [(o['text'], o['size'], o['ctm'][5] + o['y'], height) for o in found]
    assert titles(300)[1] == [] and panel.canvas.figure.axes[0].cartoon_boxes
    panel.resize(637, 200)
    for _ in range(10):
        app.processEvents()
    assert panel.canvas.height() >= 190 and panel.scroll.verticalScrollBar().maximum() > 0
    panel.close()


def test_gui_details_fit_their_pane(app):
    from PySide6.QtCore import Qt
    from candycrunch import gui
    # In a pane as narrow as its buttons, every detail of a peak is in view or scrolls into it: none is cut off at the right or, by the candidate list's
    # share of the height, at the foot
    terms = [('Diagnostic peaks', '2/3 residues supported: Gal(b1-4) on GlcNAc(b1-2)Man(a1-6)Man (1038.4 C4a, 1565.5 C5a)', 0.5), ('Structure from', 'the model', -0.01)]
    runs = {f'20260620_glycans_of_a_cell_line_transfected_with_a_long_name_Replicate{n}': (pd.DataFrame({
        'top1_pred': ['Fuc(a1-2)Gal(b1-3)GalNAc'], 'predictions': [[('Fuc(a1-2)Gal(b1-3)GalNAc', 0.8), ('Gal(b1-3)[Fuc(a1-6)]GalNAc', 0.1)]],
        'composition': [{'Hex': 1, 'HexNAc': 1, 'dHex': 1}], 'num_spectra': [5], 'charge': [-1], 'RT': [26.8], 'rel_abundance': [100.0], 'confidence': [0.6],
        'confidence_terms': [terms], 'ppm_error': [20.0], 'notes': ['']}, index = pd.Index([530.2], name = 'm/z')), [{384.15: 100.0}]) for n in (1, 2)}
    features = pd.DataFrame({'m/z': [530.2], 'RT': [26.8], 'charge': [-1], 'composition': [{'Hex': 1, 'HexNAc': 1, 'dHex': 1}], 'top1_pred': ['Fuc(a1-2)Gal(b1-3)GalNAc'],
                             'n_files_ms2': [2], **{run: [50.0] for run in runs}})
    view = gui.ResultsView(gui.GlycanImages())
    view.resize(view.minimumSizeHint().width(), 700)
    view.show()
    view.set_results({'files': [f'{run}.mzML' for run in runs], 'settings': dict(gui.DEFAULTS), 'tables': runs, 'features': features})
    titles = [view.model.headerData(k, Qt.Horizontal) for k in range(view.model.columnCount())]
    assert 'Replicate1' in titles and 'Replicate2' in titles and not any(run in titles for run in runs)
    view.dataset.setCurrentIndex(1)
    view.select_row(0)
    narrow = view.splitter.widget(1)
    for sizes in ([1, 1000], [500, 300], [1, 1000]):
        narrow.setSizes(sizes)
        for _ in range(10):
            app.processEvents()
        assert view.info_scroll.widget().width() <= view.info_scroll.viewport().width()
        assert view.facts.height() >= view.facts.heightForWidth(view.facts.width()) and view.alternatives.height() >= view.alternatives.sizeHintForRow(0)
        assert view.structure.height() >= view.structure.document().size().height() * view.structure.fontMetrics().lineSpacing()
    view.close()


def test_gui_window_fits_small_screens(app, tmp_path, monkeypatch):
    """The first window fits its screen, and nothing shown later widens the window or takes a tab's main button out of view: a long run name in the progress and
    status lines, the log, and the forms' further rows; View > Runs and settings gives the results the whole width, and added runs bring their list back"""
    import sys
    import threading
    from PySide6.QtCore import QSettings
    from candycrunch import gui
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / 'settings'))
    monkeypatch.setattr(gui, 'REPORT_DSN', '')
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    monkeypatch.setattr(threading, 'excepthook', threading.excepthook)
    monkeypatch.setattr(gui.InferenceRunner, 'start', lambda self: setattr(self, 'process', None))
    monkeypatch.setattr(gui.InferenceRunner, 'shutdown', lambda self: None)
    window = gui.MainWindow([])
    try:
        window.show()
        app.processEvents()
        room = window.screen().availableGeometry()
        assert window.width() <= room.width() and window.height() <= room.height() and (window.isMaximized() or room.width() >= 1600 and room.height() >= 950)
        width, name = window.minimumSizeHint().width(), 'Predicting structures (' + 'a_long_run_name_' * 20 + '.raw)'
        window.stage_label.setText(name)
        window.status_text.setText(name)
        assert window.stage_label.text() == window.status_text.toolTip() == name
        window.crumbs.modification.setCurrentIndex(window.crumbs.modification.findData('custom'))
        for k in range(window.tabs.count()):
            window.tabs.setCurrentIndex(k)
            app.processEvents()
            assert window.minimumSizeHint().width() == width, window.tabs.tabText(k)
        for tab in (window.crumbs, window.compare, window.split):
            form = tab.findChild(gui.FormArea)
            assert not form.isAncestorOf(getattr(tab, 'go', window.run_button)) and tab.minimumSizeHint().height() < form.widget().minimumSizeHint().height()
        window.tabs.setCurrentIndex(0)
        assert window.settings.isVisible() and window.settings.file_hint.isVisible()
        window.settings_action.trigger()
        app.processEvents()
        assert not window.settings.isVisible() and window.minimumSizeHint().width() < width
        window.add_runs([gui.EXAMPLE_RUN])
        assert window.settings.isVisible() and not window.settings.file_hint.isVisible()
    finally:
        window.results.dirty = False
        window.close()


def test_gui_support_hover(app):
    import time
    from candycrunch import gui
    from candycrunch.gui import ChartEvent
    panel, hovered = gui.SpectrumPanel(), []
    panel.support_hovered.connect(hovered.append)
    g = 'Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc'
    panel.annotate(g, [510.19, 715.27], [30.0, 100.0], -1, 2.0156, 'underivatized')
    end = time.time() + 120
    while not panel.hover_targets and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    # The mouse on the lilac marker of the B3 ion highlights its residues (Fuc, Gal, GlcNAc of the 6-arm) and the cleaved GlcNAc(b1-6) bond, and moving
    # off it clears the highlight
    assert panel.hover_targets, panel.message.text() or panel.summary.text()
    artist = panel.hover_targets[0][0]
    k = list(artist.x).index(510.19)
    x, y = artist.ax.page(artist.x[k], artist.y[k])
    panel.hover(ChartEvent(x, y))
    panel.hover(ChartEvent(1, 1))
    assert hovered == [(g, (0, 1, 2), 2), None]
    panel.hover(ChartEvent(x, y))
    gui.QApplication.sendEvent(panel.canvas, gui.QEvent(gui.QEvent.Leave))
    assert hovered[2:] == [(g, (0, 1, 2), 2), None]
    # The drawing with that highlight renders
    images = gui.GlycanImages()
    while images.get(g, compact = False, highlight = ((0, 1, 2), 2)) is None and time.time() < end:
        time.sleep(0.05)
    assert not images.get(g, compact = False, highlight = ((0, 1, 2), 2)).isNull()


def test_gui_label_tooltip_and_reset(app, monkeypatch):
    import time
    from candycrunch import gui
    from candycrunch.gui import ChartEvent
    # Restore defaults is only enabled while a setting differs from its default, and keeps the glycan class
    settings = gui.SettingsPanel()
    assert not settings.reset.isEnabled()
    settings.inputs['glycan_class'].setCurrentIndex(1)
    settings.inputs['ppm_thresh'].setValue(100)
    assert settings.reset.isEnabled()
    settings.reset.click()
    assert not settings.reset.isEnabled() and settings.values()['glycan_class'] == 'N' and settings.values()['ppm_thresh'] == gui.DEFAULTS['ppm_thresh']
    # Hovering a fragment label shows the observed and theoretical m/z of its peak
    panel, shown, end = gui.SpectrumPanel(), [], time.time() + 120
    panel.annotate('Fuc(a1-2)Gal(b1-3)GalNAc', [384.15, 325.1, 222.1, 530.2], [100.0, 40.0, 30.0, 80.0], -1, None, 'underivatized')
    while not panel.label_targets and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    monkeypatch.setattr(gui.QToolTip, 'showText', lambda pos, text, *args: shown.append(text))
    assert panel.label_targets, panel.message.text() or panel.summary.text()
    text = next(t for t, _ in panel.label_targets if t.xy[0] == 384.15)
    px, py = text.ax.page(*text.xy)
    panel.hover(ChartEvent(px + (text.box[0] + text.box[2]) / 2, py + (text.box[1] + text.box[3]) / 2))
    assert 'Observed m/z <b>384.1500</b>' in shown[-1] and 'theoretical m/z <b>384.1511</b>' in shown[-1]


def test_gui_cartoon_clicks(app, monkeypatch):
    import time
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QCursor
    from PySide6.QtTest import QTest
    from candycrunch import gui
    from candycrunch.gui import ChartEvent, LabelTarget
    # A short panel with fragments at every mass: not every cartoon fits, and the room above the axes is lower than a large cartoon
    g = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    mzs, ints = [200.0 + 3.0 * k for k in range(500)], [10.0 + 90.0 * (k % 7) / 6 for k in range(500)]
    panel, tips = gui.SpectrumPanel(), []
    panel.resize(800, 300)
    panel.show()
    monkeypatch.setattr(gui.QToolTip, 'showText', lambda pos, text, *args: tips.append(text))

    def drawn():
        end = time.time() + 120
        while (panel.drawn is None or panel.drawn[0]['key'] != panel.request['key']) and time.time() < end:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert panel.drawn is not None and panel.drawn[0]['key'] == panel.request['key'], panel.message.text()
        return {b['fragment']: b['xy'] for b in panel.canvas.figure.axes[0].cartoon_boxes}

    def spot(target):
        px, py = target.ax.page(*target.xy)
        py = target.ax.rect[1] + target.xy[1] * target.ax.rect[3] if target.fraction else py
        return px + (target.box[0] + target.box[2]) / 2, py + (target.box[1] + target.box[3]) / 2

    def click(target):
        x, y = panel.canvas.to_widget(*spot(target))
        QTest.mouseClick(panel.canvas, Qt.LeftButton, Qt.NoModifier, QPoint(round(x), round(y)))

    panel.annotate(g, mzs, ints, -1, None, 'underivatized')
    base = drawn()
    ax = panel.canvas.figure.axes[0]
    labels, fragments = list(ax.peak_labels), dict(ax.cartoon_fragments)
    left_out = {f: next(label for label in labels if label['xy'][0] == mz) for mz, (f, on) in fragments.items() if not on and any(label['xy'][0] == mz for label in labels)}
    assert base and len(left_out) >= 5
    # A name whose cartoon is left out draws it, whatever the room, nothing else comes up, and only its neighbors make way for it
    for frag, label in list(left_out.items())[:5]:
        panel.annotate(g, mzs, ints, -1, None, 'underivatized')
        drawn()
        click(LabelTarget(panel.canvas.figure.axes[0], label))
        shown = drawn()
        assert frag in shown and set(shown) - set(base) == {frag}
        assert sum(f in shown and shown[f] == pytest.approx(xy) for f, xy in base.items()) >= len(base) / 2
    # A cartoon says what it stands for with a hand cursor, a click on it hides it, nothing comes up in its place, and the others stay put
    panel.annotate(g, mzs, ints, -1, None, 'underivatized')
    drawn()
    box = panel.canvas.figure.axes[0].cartoon_boxes[0]
    target = LabelTarget(panel.canvas.figure.axes[0], box)
    panel.hover(ChartEvent(*spot(target)))
    assert 'Observed m/z' in tips[-1] and tips[-1].endswith('Click to hide this cartoon') and panel.canvas.cursor().shape() == Qt.PointingHandCursor
    click(target)
    shown = drawn()
    assert set(shown) == set(base) - {box['fragment']} and all(shown[f] == pytest.approx(base[f]) for f in shown)
    # Its name brings it back, and the click after that, on the cartoon, hides it again
    label = next(label for label in labels if fragments.get(label['xy'][0], (None,))[0] == box['fragment'])
    click(LabelTarget(panel.canvas.figure.axes[0], label))
    shown = drawn()
    assert set(shown) == set(base)
    click(LabelTarget(panel.canvas.figure.axes[0], next(b for b in panel.canvas.figure.axes[0].cartoon_boxes if b['fragment'] == box['fragment'])))
    assert box['fragment'] not in drawn()
    # Reset brings the first picture back
    panel.reset_cartoons()
    assert drawn() == base and not panel.toggles
    # A view zoomed into stays through a click, with Home still going back to the whole spectrum, and the zoom's history
    lo, hi = panel.canvas.figure.axes[0].get_xlim()
    center = LabelTarget(panel.canvas.figure.axes[0], box)
    x, y = spot(center)
    panel.zoom(ChartEvent(x, panel.canvas.figure.axes[0].rect[1] + 10, 1, 2.0))
    zoomed, toolbar = panel.canvas.figure.axes[0].get_xlim(), panel.toolbar
    assert zoomed[1] - zoomed[0] < hi - lo
    visible = next(b for b in panel.canvas.figure.axes[0].cartoon_boxes if zoomed[0] < b['xy'][0] < zoomed[1])
    click(LabelTarget(panel.canvas.figure.axes[0], visible))
    assert visible['fragment'] not in drawn() and panel.toolbar is not toolbar
    assert panel.canvas.figure.axes[0].get_xlim() == zoomed
    panel.toolbar.home()
    assert panel.canvas.figure.axes[0].get_xlim() == (lo, hi)
    # In pan mode a click pans: the tooltip does not offer one, and the cursor stays the toolbar's
    panel.reset_cartoons()
    drawn()
    panel.toolbar.pan.setChecked(True)
    target = LabelTarget(panel.canvas.figure.axes[0], panel.canvas.figure.axes[0].cartoon_boxes[0])
    panel.hover(ChartEvent(*spot(target)))
    assert 'Click' not in tips[-1] and panel.canvas.cursor().shape() == Qt.SizeAllCursor
    panel.toolbar.pan.setChecked(False)
    # A spectrum changed under a resting mouse gives it the cursor of what is there now
    monkeypatch.setattr(panel, 'isActiveWindow', lambda: True)
    panel.hover(ChartEvent(1, 1))
    assert panel.canvas.cursor().shape() == Qt.ArrowCursor
    x, y = panel.canvas.to_widget(*spot(target))
    QCursor.setPos(panel.canvas.mapToGlobal(QPoint(round(x), round(y))))
    panel.hover_again()
    assert panel.canvas.cursor().shape() == Qt.PointingHandCursor


def test_gui_label_clicks(app, monkeypatch):
    import time
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from glycowork.motif.tokenization import PROTON_MASS
    from candycrunch import gui
    from candycrunch.analysis import AA_masses
    seq = 'VQPFNVTQGK'
    b = [sum(AA_masses[x] for x in seq[:i]) + PROTON_MASS for i in (2, 3, 4)]
    y1 = sum(AA_masses[x] for x in seq) + 18.010565 + 203.079373 + PROTON_MASS
    hcd = {204.0867: 100.0, 186.0761: 40.0, 366.1395: 60.0, b[0]: 40.0, b[1]: 30.0, b[2]: 20.0, y1: 3.0}
    panel, tips = gui.SpectrumPanel(), []
    panel.resize(900, 500)
    panel.show()
    monkeypatch.setattr(gui.QToolTip, 'showText', lambda pos, text, *args: tips.append(text))

    def drawn():
        end = time.time() + 120
        while (panel.drawn is None or panel.drawn[0]['key'] != panel.request['key']) and time.time() < end:
            app.processEvents()
            time.sleep(0.01)
        ax = panel.canvas.figure.axes[0]
        return {(-1 if label['xy'][1] < 0 else 1) * label['xy'][0]: (label['text'], label['box']) for label in ax.peak_labels + ax.mirror_labels} | {
            box['peaks'][0]: (box['fragment'], box['xy']) for box in ax.cartoon_boxes}

    def spot(target):
        px, py = target.ax.page(*target.xy)
        py = target.ax.rect[1] + target.xy[1] * target.ax.rect[3] if target.fraction else py
        return px + (target.box[0] + target.box[2]) / 2, py + (target.box[1] + target.box[3]) / 2

    def click(target):
        # apart in time, as two quick clicks on one spot are a double click
        QTest.qWait(app.styleHints().mouseDoubleClickInterval() + 50)
        x, y = panel.canvas.to_widget(*spot(target))
        QTest.mouseClick(panel.canvas, Qt.LeftButton, Qt.NoModifier, QPoint(round(x), round(y)))

    panel.annotate('VQPFN*H3N4F1*VTQGK', list(hcd), list(hcd.values()), 2, None, 'underivatized', fragmentation_method = 'HCD',
                   mirror = {'mzs': list(hcd), 'intensities': list(hcd.values()), 'kwargs': {'fragmentation_method': 'HCD'}})
    base = drawn()
    # Every label of either spectrum and every cartoon says that a click hides it
    assert {mz for _, [(_, _, mzs)] in panel.label_targets for mz in mzs} == set(base) == panel.named and y1 not in base
    assert all(tip.endswith(('Click to hide this label', 'Click to hide this cartoon')) for _, [(_, tip, _)] in panel.label_targets)
    for mz in (b[1], -b[0], 204.0867):
        find = lambda: next(target for target, [(_, _, mzs)] in panel.label_targets if mzs == (mz,))
        click(find())
        # It goes alone, the rest stays where it was, and a click on the place it left brings it back
        assert drawn() == {k: v for k, v in base.items() if k != mz} and panel.toggles == {mz: False}
        panel.hover(gui.ChartEvent(*spot(find())))
        assert tips[-1].endswith('Click to show its label') and panel.canvas.cursor().shape() == Qt.PointingHandCursor
        click(find())
        assert drawn() == base and panel.toggles == {}
    # A peak too small for a label gets one by a click on its stick, which another click takes away, and a reset puts all back
    stick = lambda mz: next(target for target, [(_, _, mzs)] in panel.stick_targets if mzs == (mz,))
    click(stick(y1))
    assert {k: v for k, v in drawn().items() if k != y1} == base and y1 in panel.named
    click(stick(y1))
    assert drawn() == base and panel.toggles == {}
    click(stick(b[2]))
    assert b[2] not in drawn() and panel.toggles
    panel.reset_cartoons()
    assert drawn() == base and not panel.toggles


def test_gui_ms3_hover_and_menu(app, monkeypatch):
    import time
    from candycrunch import gui
    from candycrunch.gui import ChartEvent
    df = pd.DataFrame({'top1_pred': ['Fuc(a1-2)Gal(b1-3)GalNAc', 'Gal(b1-3)GalNAc'], 'predictions': [[('Fuc(a1-2)Gal(b1-3)GalNAc', 0.8)], [('Gal(b1-3)GalNAc', 0.9)]],
                       'composition': [{'Hex': 1, 'HexNAc': 1, 'dHex': 1}, {'Hex': 1, 'HexNAc': 1}], 'num_spectra': [5, 3], 'charge': [-1, -1], 'RT': [26.8, 14.0],
                       'rel_abundance': [60.0, 40.0], 'evidence': ['strong', 'strong'], 'notes': ['', ''], 'ppm_error': [20.0, 5.0], 'GlyTouCan_ID': ['', ''],
                       'ms3': [[(384.15, {204.09: 10.0, 222.1: 50.0}), (384.2, {222.0: 30.0})], []]}, index = pd.Index([530.2, 384.15], name = 'm/z'))
    view = gui.ResultsView(gui.GlycanImages())
    view.resize(1400, 900)
    view.show()
    view.set_results({'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (df, [{384.15: 100.0, 325.1: 40.0}, {204.09: 100.0}])}, 'features': None})
    view.select_row(0)
    panel, shown, end = view.spectrum, [], time.time() + 120
    while not panel.hover_targets and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    # Hovering the MS3 marker names the isolated fragment and what clicking does, with a hand cursor that goes away off the marker
    monkeypatch.setattr(gui.QToolTip, 'showText', lambda pos, text, *args: shown.append(text))
    assert panel.hover_targets, panel.message.text() or panel.summary.text()
    artist = panel.canvas.figure.ms3_artists[0]
    x, y = artist.ax.page(artist.x[0], artist.y[0])
    panel.hover(ChartEvent(x, y))
    assert 'isolated for MS3: 2 spectra' in shown[-1] and panel.canvas.cursor().shape() == gui.Qt.PointingHandCursor
    panel.hover(ChartEvent(x + 300, y + 300))
    assert panel.canvas.cursor().shape() == gui.Qt.ArrowCursor
    opened, toggled = [], []
    panel.ms3_clicked.connect(opened.append)
    monkeypatch.setattr(panel, 'toggle_cartoon', toggled.append)
    panel.press(ChartEvent(x, y))
    assert opened == [0] and not toggled
    label = next((t for t, _ in panel.label_targets if t.xy[0] == artist.x[0]), None)
    if label is not None:
        px, py = label.ax.page(*label.xy)
        panel.press(ChartEvent(px + (label.box[0] + label.box[2]) / 2, py + label.box[1] - 1))
        assert opened == [0] and len(toggled) == 1
    monkeypatch.undo()
    monkeypatch.setattr(gui.QToolTip, 'showText', lambda pos, text, *args: shown.append(text))
    # Open in CandyCrumbs from the MS3 tab sends the MS3 spectrum shown with its precursor, from the MS2 tab the MS2 spectrum
    sent, tab = [], gui.CrumbsTab(gui.GlycanImages())
    view.open_in_crumbs.connect(sent.append)
    view.open_ms3(0)
    view.send_to_crumbs()
    assert sent[-1]['ms3_precursor'] == view.ms3_groups[0][0] and sent[-1]['peaks'] == view.ms3_groups[0][1]
    tab.load(sent[-1])
    assert abs(tab.spectrum.request['kwargs']['ms3_precursor'] - view.ms3_groups[0][0]) < 1e-4
    view.tabs.setCurrentIndex(0)
    view.send_to_crumbs()
    tab.load(sent[-1])
    assert sent[-1]['ms3_precursor'] is None and 'ms3_precursor' not in tab.spectrum.request['kwargs']
    # Right-clicking a row that is not selected selects it, so the menu acts on it
    monkeypatch.setattr(gui, 'QMenu', type('Menu', (), {'__init__': lambda self, *args: None, 'addAction': lambda self, *args: None, 'exec': lambda self, *args: None}))
    proxy_row = next(i for i in range(view.proxy.rowCount()) if view.proxy.mapToSource(view.proxy.index(i, 0)).row() == 1)
    view.context_menu(view.table.visualRect(view.proxy.index(proxy_row, 2)).center())
    assert view.row == 1


def test_gui_example_run(app):
    from candycrunch import gui
    panel = gui.SettingsPanel()
    gui._set_combo(panel.inputs['glycan_class'], 'N')
    panel.add_example()
    panel.add_example()
    # The bundled example is added once, as an experiment of its own with O-glycan defaults
    assert [(name, files, settings['glycan_class']) for name, files, settings in panel.experiments()] == [
        ('Example', [gui.EXAMPLE_RUN], 'O')]
    assert panel.experiments()[0][2] == {**panel.values(), 'glycan_class': 'O'}
    assert {'m/z', 'peak_d', 'RT', 'precursor_charge', 'intensity', 'mode', 'trap'} <= set(
        pd.read_excel(gui.EXAMPLE_RUN).columns)


def test_gui_filter_refresh_and_pasted_peaks(app):
    from candycrunch import gui
    df = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc'], 'predictions': [[('Gal(b1-3)GalNAc', 0.9)], [('Fuc(a1-2)Gal(b1-3)GalNAc', 0.8)]],
                       'composition': [{'Hex': 1, 'HexNAc': 1}, {'Hex': 1, 'HexNAc': 1, 'dHex': 1}], 'num_spectra': [3, 5], 'charge': [-1, -1], 'RT': [14.3, 26.8],
                       'rel_abundance': [40.0, 60.0], 'evidence': ['strong', 'strong'], 'notes': ['', ''], 'ppm_error': [10.0, 20.0], 'GlyTouCan_ID': ['', '']},
                      index = pd.Index([384.15, 530.2], name = 'm/z'))
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (df, [{204.09: 10.0}, {384.15: 100.0}])}, 'features': None})
    view.select_row(0)
    # A filter that hides every peak leaves none in the detail pane for Exclude to act on; the first match is shown once peaks match again
    view.search.setText('no such glycan')
    view.toggle_excluded()
    assert view.row is None and not view.frame['excluded'].any() and view.search.text() == 'no such glycan'
    view.search.setText('dHex')
    assert view.row == 1
    # A refresh after curation keeps column widths set by hand
    view.table.setColumnWidth(1, 300)
    view.toggle_excluded()
    assert view.table.columnWidth(1) == 300 and view.frame['excluded'].tolist() == [False, True]
    # Lines that start with text (headers, the fields of a pasted mgf spectrum) are no peaks
    tab = gui.CrumbsTab(gui.GlycanImages())
    tab.structure.setText('Fuc(a1-2)Gal(b1-3)GalNAc')
    tab.peaks.setPlainText('BEGIN IONS\nTITLE=run.1234.1234.2\nPEPMASS=530.19 120000\nCHARGE=1-\nm/z\tintensity\n384.15\t100\n325,12;20\nEND IONS')
    tab.annotate()
    assert tab.spectrum.request['mzs'] == [325.12, 384.15] and tab.spectrum.request['intensities'] == [20.0, 100.0]
    # The tolerance and fragment types are in the form, not above the spectrum, and a changed setting annotates again with the whole form
    assert tab.isAncestorOf(tab.spectrum.tolerance) and not tab.spectrum.isAncestorOf(tab.spectrum.tolerance) and not tab.spectrum.isAncestorOf(tab.spectrum.fragment_types)
    gui._set_combo(tab.charge, -2)
    tab.spectrum.tolerance.setValue(0.2)
    app.processEvents()
    assert tab.spectrum.request['charge'] == -2 and tab.spectrum.request['tolerance'] == 0.2


def test_gui_crumbs_peak_table(app):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QKeySequence
    from PySide6.QtTest import QTest
    from candycrunch import gui
    # The peaks are a table: a click on a column's title sorts it (Intensity from the most intense first), Ctrl+V puts a pasted list in place of its peaks,
    # Ctrl+C copies the selected ones and Delete removes them, a peak typed into the empty last row is added, and the annotation takes the peaks in m/z order
    tab = gui.CrumbsTab(gui.GlycanImages())
    tab.resize(1200, 800)
    tab.show()
    app.processEvents()
    table, model = tab.peaks, tab.peaks.model()
    gui.QApplication.clipboard().setText('m/z\tintensity\n384.15\t100\n204.09\t40\n530,19\t60\n')
    QTest.keySequence(table, QKeySequence.Paste)
    assert model.rows == [[204.09, 40.0], [384.15, 100.0], [530.19, 60.0]]
    header = table.horizontalHeader()
    title = QPoint(header.sectionViewportPosition(1) + 10, header.height() // 2)
    QTest.mouseClick(header.viewport(), Qt.LeftButton, Qt.NoModifier, title)
    assert [row[1] for row in model.rows] == [100.0, 60.0, 40.0]
    QTest.mouseClick(header.viewport(), Qt.LeftButton, Qt.NoModifier, title)
    assert [row[1] for row in model.rows] == [40.0, 60.0, 100.0]
    table.selectRow(0)
    QTest.keySequence(table, QKeySequence.Copy)
    assert gui.QApplication.clipboard().text() == '204.0900\t40'
    QTest.keyClick(table, Qt.Key_Delete)
    assert [row[0] for row in model.rows] == [530.19, 384.15]
    assert model.setData(model.index(2, 0), '1038,5') and model.rows[-1] == [1038.5, 100.0] and model.rowCount() == 4
    tab.structure.setText('Gal(b1-3)GalNAc')
    tab.annotate()
    assert tab.spectrum.request['mzs'] == [384.15, 530.19, 1038.5] and tab.peaks.toPlainText().splitlines()[0] == '384.1500\t100'
    # A peak still being typed counts on Ctrl+Return, which leaves its editor open
    table.setCurrentIndex(model.index(model.rowCount() - 1, 0))
    table.edit(table.currentIndex())
    QTest.keyClicks(table.indexWidget(table.currentIndex()), '204.09')
    tab.annotate()
    assert tab.spectrum.request['mzs'] == [204.09, 384.15, 530.19, 1038.5]
    assert not model.setData(model.index(0, 0), 'nan') and not model.setData(model.index(0, 1), 'inf')


def test_gui_crumbs_log(app):
    import time
    from candycrunch import gui
    # An annotation of the CandyCrumbs tab goes to the log once, with what it was made with and its summary; drawn again (a resized panel), it is not written again
    tab, logged = gui.CrumbsTab(gui.GlycanImages()), []
    tab.log.connect(logged.append)
    tab.structure.setText('Fuc(a1-2)Gal(b1-3)GalNAc')
    tab.peaks.setPlainText('384.15\t100\n325.12\t20')
    tab.annotate()
    end = time.time() + 120
    while not logged and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    assert len(logged) == 1 and logged[0].startswith('CandyCrumbs tab: Fuc(a1-2)Gal(b1-3)GalNAc on 2 peaks (charge -1, ') and 'peaks annotated' in logged[0], logged
    tab.spectrum.resubmit()
    app.processEvents()
    assert len(logged) == 1


def test_gui_save_image(app, tmp_path, monkeypatch):
    import time
    from candycrunch import gui
    from candycrunch.analysis import plot_annotated_spectrum
    g, mzs, ints = 'Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', [510.19, 715.27, 990.0], [30.0, 100.0, 20.0]
    panel = gui.SpectrumPanel()
    panel.annotate(g, mzs, ints, -1, 2.0156, 'underivatized')
    end = time.time() + 120
    while not panel.save.isEnabled() and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    # Drawn again at print size (12 inches at 300 dpi), with the file type of the chosen filter when the name has none
    assert panel.save.isEnabled(), panel.message.text() or panel.summary.text()
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args: (str(tmp_path / 'spectrum'), 'PNG image, 300 dpi (*.png)'))
    panel.save_image()
    assert gui.QImage(str(tmp_path / 'spectrum.png')).width() > 3000
    # Edited in viscose's figure editor first: the file holds what the editor gives back, and nothing is written when it is closed
    import viscose as vc
    from viscose.qt import FigureEditor

    def edit(figure, parent, done):
        editor = FigureEditor(figure)
        editor.change('title', 'Edited spectrum')
        return editor.figure

    monkeypatch.setattr(gui, 'edit_figure', edit)
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args: (str(tmp_path / 'edited.pdf'), 'PDF (*.pdf)'))
    panel.save_image(edit = True)
    assert vc.open(str(tmp_path / 'edited.pdf'))._title == 'Edited spectrum'
    monkeypatch.setattr(gui, 'edit_figure', lambda figure, parent, done: None)
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args: (str(tmp_path / 'closed.pdf'), 'PDF (*.pdf)'))
    panel.save_image(edit = True)
    assert not (tmp_path / 'closed.pdf').exists()
    # Its labels give the observed m/z of annotated peaks, and an unannotated peak gets its m/z in gray
    _, ax = plot_annotated_spectrum(g, mzs, ints, charge = -1, mass_tag = 2.0156, mz_labels = True)
    texts = [label['text'] for label in ax.peak_labels]
    assert any(t.startswith('510.19 ') for t in texts) and '990.00' in texts


def test_gui_session_files(app):
    import io
    import pickle
    import numpy as np
    import candycrunch.prediction as cp
    from candycrunch import gui
    # Saved results open as they were saved, with the pickle protocols of Python 3.12 and 3.14 (which pickles numpy arrays differently): a real run's
    # tables and spectra, curated, plus an MS1 record of numpy arrays
    df, spectra = cp.wrap_inference(gui.EXAMPLE_RUN, 'O', spectra = True)
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'experiments': [{'name': 'Example', 'files': [gui.EXAMPLE_RUN], 'settings': dict(gui.DEFAULTS), 'tables': {'example': (df, spectra)},
                                       'features': None}], 'elapsed': 1.0, 'finished': '2026-10-26 10:00'})
    view.select_row(0)
    view.curate('Gal(b1-4)GlcNAc', 'reassigned')
    table = view.payload['tables']['example'][0]
    table['xic'] = [[{'times': np.arange(10, 11, 0.5, dtype = np.float32), 'trace': np.ones(2, np.float32), 'area': np.float64(1.0),
                      'scan': (np.array([530.2]), np.array([1.0]))}]] * len(table)
    for protocol in (4, 5):
        data = pickle.dumps(view.session, protocol)
        assert pickle.dumps(gui._SessionUnpickler(io.BytesIO(data)).load()) == pickle.dumps(pickle.loads(data))

    class Code:
        def __reduce__(self):
            return os.system, ('echo opened',)

    # Anything else a pickle names is refused before it can run
    with pytest.raises(pickle.UnpicklingError, match = 'system, which is no part of CandyCrunch results'):
        gui._SessionUnpickler(io.BytesIO(pickle.dumps({'experiments': [], 'code': Code()}))).load()


def test_gui_unreduced_and_detection(app, tmp_path):
    import multiprocessing as mp
    import time
    from candycrunch import gui
    panel = gui.SettingsPanel()
    # The pipeline takes a free reducing end as a custom label without mass, and settings saved that way (also as mass 0) show as unreduced
    gui._set_combo(panel.inputs['modification'], 'unreduced')
    assert (panel.values()['modification'], panel.values()['mass_tag']) == ('custom', None) and not panel.sample_form.isRowVisible(panel.inputs['mass_tag'])
    panel.set_values({**panel.values(), 'mass_tag': 0.0})
    assert panel.inputs['modification'].currentData() == 'unreduced'
    results = mp.get_context('spawn').Queue()
    gui._detect_run(gui.EXAMPLE_RUN, results)
    path, found, charges, n_ms2 = results.get(timeout = 10)
    assert found == {'mode': 'negative', 'trap': 'linear', 'glycan_class': 'O'} and max(charges) == 2 and n_ms2 == 275
    # Agilent MassHunter's own .mgf export names the ion mode in its titles only, and its Q-TOF by them
    (tmp_path / 'export.mgf').write_text('BEGIN IONS\nTITLE=run.d, MS/MS of 548.2237 2+ at 9.48 mins\nCHARGE=2\nRTINSECONDS=568.8\nPEPMASS=548.2237\n204.0867 500\nEND IONS\n')
    gui._detect_run(str(tmp_path / 'export.mgf'), results)
    assert {k: v for k, v in results.get(timeout = 10)[1].items() if k in ('mode', 'trap')} == {'mode': 'positive', 'trap': 'other'}
    # Found settings are set where the user has not changed them since adding the run (here the chromatography)
    experiment = panel.add_experiment({**panel.values(), 'glycan_class': 'N', 'max_charge': 4, 'lc': 'C18'})
    experiment.detecting = (path, {**experiment.settings, 'lc': 'PGC'}, time.time())
    panel.detections.put((path, {**found, 'lc': 'PGC'}, charges, n_ms2))
    end = time.time() + 10
    while panel.waiting() and time.time() < end:
        panel.receive_detections()
        time.sleep(0.05)
    assert (experiment.settings['glycan_class'], experiment.settings['max_charge'], experiment.settings['lc']) == ('O', -3, 'C18') and 'O-glycans' in experiment.note
    experiment = panel.add_experiment({**panel.values(), 'max_charge': -3})
    experiment.detecting = (path, dict(experiment.settings), time.time())
    panel.detections.put((path, {'mode': 'negative'}, {2: 300, 4: 60, 6: 70}, 1000))
    end = time.time() + 10
    while panel.waiting() and time.time() < end:
        panel.receive_detections()
        time.sleep(0.05)
    assert experiment.settings['max_charge'] == -3


def test_gui_reports(app, monkeypatch):
    import json
    import threading
    from http.server import HTTPServer, BaseHTTPRequestHandler
    from candycrunch import gui
    posts = []
    class Sentry(BaseHTTPRequestHandler):
        def do_POST(self):
            posts.append((self.path, self.headers['X-Sentry-Auth'], self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200)
            self.end_headers()
        def log_message(self, *args):
            pass
    server = HTTPServer(('127.0.0.1', 0), Sentry)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    monkeypatch.setattr(gui, 'REPORT_DSN', f'http://key@127.0.0.1:{server.server_port}/7')
    home = os.path.expanduser('~')
    try:
        try:
            {}['run']
        except KeyError as error:
            raise ValueError(os.path.join(home, 'run.raw')) from error
    except ValueError as error:
        values = gui._exception_values(error)
    # The cause comes first, and frames name their file, never the folder it sits in
    assert [v['type'] for v in values] == ['KeyError', 'ValueError'] and values[-1]['stacktrace']['frames'][-1]['filename'] == 'test_gui.py'
    event = {'event_id': 'a' * 32, 'level': 'error', 'exception': {'values': values}}
    assert gui._send_report(event, {'log.txt': f'Reading {home}{os.sep}run.raw\nDone', 'empty.txt': ''})
    gui._send_session({'sid': 's', 'started': '2026-10-16T05:00:00Z', 'status': 'exited', 'errors': 1, 'attrs': {'release': 'candycrunch@1.0.0'}}).join(10)
    # A data file goes as bytes, untouched
    assert gui._send_report({'event_id': 'b' * 32}, {'peak_data.cc': b'\x00\x01cc'})
    server.shutdown()
    server.server_close()
    # A session update is an envelope of one 'session' item, stamped with the time it is sent
    header, item, payload = posts[1][2].split(b'\n')
    assert 'event_id' not in json.loads(header) and json.loads(item)['type'] == 'session' and json.loads(payload)['status'] == 'exited' and 'timestamp' in json.loads(payload)
    assert b'"content_type": "application/octet-stream"' in posts[2][2] and posts[2][2].endswith(b'\x00\x01cc')
    path, auth, body = posts[0]
    assert path == '/api/7/envelope/' and 'sentry_key=key' in auth
    header, rest = body.split(b'\n', 1)
    items = []
    while rest:
        item, rest = rest.split(b'\n', 1)
        item = json.loads(item)
        items.append((item, rest[:item['length']]))
        rest = rest[item['length'] + 1:]
    assert json.loads(header)['event_id'] == 'a' * 32 and [(i['type'], i.get('filename')) for i, _ in items] == [('event', None), ('attachment', 'log.txt')]
    # Paths in the home folder are shortened to ~, also inside the JSON
    assert home.encode() not in body and json.loads(items[0][1])['exception']['values'][-1]['value'] == os.path.join('~', 'run.raw')
    assert items[1][1].decode() == f'Reading ~{os.sep}run.raw\nDone'
    # A bug report needs a description before it can be sent
    dialog = gui.ReportDialog(None, event, {'log.txt': 'Done'})
    box = dialog.findChild(QtWidgets.QDialogButtonBox)
    send = next(b for b in box.buttons() if box.buttonRole(b) == QtWidgets.QDialogButtonBox.AcceptRole)
    assert not send.isEnabled()
    dialog.text.setPlainText('The spectrum is empty')
    assert send.isEnabled() and dialog.automatic.isHidden()
    # A Windows home with a non-ASCII user name, in an error message that quotes the path (repr), still loses the user name inside the JSON
    windows_home = 'C:\\Users\\J\u00fcrgen'
    monkeypatch.setattr(os.path, 'expanduser', lambda path: windows_home if path == '~' else path)
    try:
        raise PermissionError(13, 'Permission denied', windows_home + '\\run_output.xlsx')
    except PermissionError as error:
        values = gui._exception_values(error)
    assert 'rgen' not in gui._scrub(json.dumps({'exception': {'values': values}})) and 'rgen' not in gui._scrub(values[-1]['value'])


def test_gui_main_window_reports(app, tmp_path, monkeypatch):
    """What the window does when something goes wrong, with nothing leaving the computer: an error its exception hook catches is sent at once as a crash
    report where the user chose that, once per kind of error and without the names of the runs; offered in the report form where they did not choose;
    only told in the status bar where they declined; a report that cannot be sent opens as a GitHub issue, the home folder shortened to ~. Release
    health counts the errors, ends a window that never closed as crashed, and ends this window's session when it closes"""
    import json
    import os
    import shutil
    import sys
    import threading
    import time
    from types import SimpleNamespace
    from PySide6.QtCore import QEventLoop, QSettings
    from candycrunch import gui
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / 'settings'))
    monkeypatch.setattr(gui, 'REPORT_DSN', 'https://key@sentry.invalid/1')
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    monkeypatch.setattr(threading, 'excepthook', threading.excepthook)
    sessions, reports, forms, opened, shown, told = [], [], [], [], [], []
    monkeypatch.setattr(gui, '_send_session', lambda update: sessions.append(update) or SimpleNamespace(join = lambda timeout = None: None))
    monkeypatch.setattr(gui, '_send_report', lambda event, files = None: reports.append((event, files)) or False)
    monkeypatch.setattr(gui.QDesktopServices, 'openUrl', lambda url: opened.append(url.toString()))
    monkeypatch.setattr(gui.QMessageBox, 'information', lambda *args: shown.append(args[2]))
    run = tmp_path / 'patient_042.xlsx'
    shutil.copy(gui.EXAMPLE_RUN, run)
    store = QSettings()
    store.setValue('sessions/1', json.dumps([{'sid': 'a', 'did': 'b', 'init': True, 'status': 'ok', 'errors': 2, 'attrs': {}}, time.time()]))
    store.setValue('crash_reports', 'always')
    del store
    window = gui.MainWindow([], ended = {1: True})
    try:
        # (the run without its settings check, a process the test would not wait for)
        window.settings.add_paths([str(run)], detect = False)
        assert [s['status'] for s in sessions] == ['crashed', 'ok'] and sessions[0]['errors'] == 3 and sessions[1]['init'] and window.store.value('sessions/1') is None
        for _ in range(2):
            try:
                {}['top1_pred']
            except KeyError:
                sys.excepthook(*sys.exc_info())
            deadline = time.time() + 10
            while not reports and time.time() < deadline:
                app.processEvents(QEventLoop.AllEvents, 50)
            app.processEvents(QEventLoop.AllEvents, 50)
            told.append(window.statusBar().currentMessage())
        event, files = reports[0]
        assert len(reports) == 1 and event['exception']['values'][-1]['type'] == 'KeyError' and event['extra']['runs'][0]['files'][0].startswith('.xlsx, ')
        assert 'patient_042' not in json.dumps(event) and 'Traceback' in files['log.txt'] and window.session['errors'] == 2
        assert 'A crash report was sent' in told[0] and told[1].startswith("Something went wrong (KeyError: 'top1_pred')") and 'crash report' not in told[1]
        # asked where the user did not choose, told where they declined
        monkeypatch.setattr(window, 'open_report', lambda *args, **kwargs: forms.append(args))
        for choice, error in (('', ValueError), ('never', TypeError)):
            window.store.setValue('crash_reports', choice)
            try:
                raise error('no glycan peaks')
            except error:
                sys.excepthook(*sys.exc_info())
            app.processEvents(QEventLoop.AllEvents, 50)
        assert len(forms) == 1 and forms[0][0] == 'ValueError: no glycan peaks' and len(reports) == 1 and window.statusBar().currentMessage().startswith('Something went wrong')
        # unsent, it opens as a GitHub issue, the full report on the clipboard
        home = os.path.expanduser('~')
        window.report_sent(False, (event, {'log.txt': f'Reading {home}{os.sep}patient_042.mzML'}, None))
        assert opened[0].startswith(gui.ISSUES_URL) and 'KeyError' in opened[0] and shown and home not in app.clipboard().text() and '~' in app.clipboard().text()
    finally:
        window.close()
        QSettings.setDefaultFormat(QSettings.NativeFormat)
    assert sessions[-1]['status'] == 'exited' and sessions[-1]['errors'] == 4 and not window.runner.process.is_alive()


def test_gui_models_and_misprediction_report(app, tmp_path, monkeypatch):
    import importlib.util
    import json
    import sys
    import time
    import torch
    from candycrunch import gui
    from candycrunch.model import CandyCrunch_CNN2
    import numpy as np
    import candycrunch.prediction as cp
    from candycrunch.prediction import glycans, comp_vector_order, MODEL_KWARGS
    # Weights saved with their own vocabulary are a model; weights that do not fit the built-in vocabulary, or a file of anything else, are refused with why
    make = lambda n: CandyCrunch_CNN2(2048, num_classes = n, input_precursor_dim = len(comp_vector_order), **MODEL_KWARGS).state_dict()
    torch.save({'state_dict': make(len(glycans) + 1), 'glycans': glycans + ['Gal(b1-3)GalNAc6S']}, tmp_path / 'tuned.pt')
    torch.save(make(3), tmp_path / 'small.pt')
    (tmp_path / 'notes.pt').write_text('not a model')
    assert gui._check_model(str(tmp_path / 'tuned.pt')) == len(glycans) + 1
    for name, reason in (('small.pt', 'no CandyCrunch model'), ('notes.pt', 'no PyTorch weights file')):
        with pytest.raises(ValueError, match = reason):
            gui._load_model(str(tmp_path / name))
    # The same without PyTorch, as in the built app, where the model runs on ONNX Runtime
    if importlib.util.find_spec('onnxruntime'):
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, 'torch', None)
            assert gui._check_model(str(tmp_path / 'tuned.pt')) == len(glycans) + 1
            assert type(gui._load_model(str(tmp_path / 'tuned.pt'))[0]).__name__ == 'CandyCrunchCNN'
            for name, reason in (('small.pt', 'no CandyCrunch model'), ('notes.pt', 'no PyTorch weights file')):
                with pytest.raises(ValueError, match = reason):
                    gui._load_model(str(tmp_path / name))
    # Importing checks the file in a process of its own, then copies it into the model folder and chooses it; a session's model that no longer exists
    # falls back to the built-in one
    panel = gui.SettingsPanel()
    panel.model_dir = str(tmp_path / 'models')
    monkeypatch.setattr(gui.QFileDialog, 'getOpenFileName', lambda *args, **kwargs: (str(tmp_path / 'tuned.pt'), ''))
    for _ in range(2):
        panel.import_model()
        end = time.time() + 120
        while not panel.import_model_button.isEnabled() and time.time() < end:
            app.processEvents()
            time.sleep(0.05)
    assert panel.values()['model_file'] == os.path.join(str(tmp_path / 'models'), 'tuned_2.pt') and os.path.exists(panel.values()['model_file'])
    # The model choice is an advanced setting, opened by an import so the chosen model is in view
    assert panel.reset.isEnabled() and panel.advanced.isAncestorOf(panel.model) and panel.advanced_toggle.isChecked()
    panel.set_values({**panel.values(), 'model_file': str(tmp_path / 'gone.pt')})
    assert panel.values()['model_file'] is None
    # A misprediction report holds the peak shown (with the structure the user assigned as the likely right one), but not the run's name
    df = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'predictions': [[('Gal(b1-3)GalNAc', 0.9), ('Gal(b1-4)GlcNAc', 0.05)]],
                       'composition': [{'Hex': 1, 'HexNAc': 1}], 'num_spectra': [3], 'charge': [-1], 'RT': [14.3], 'rel_abundance': [100.0],
                       'evidence': ['strong'], 'notes': [''], 'ppm_error': [10.0], 'GlyTouCan_ID': ['']}, index = pd.Index([384.15], name = 'm/z'))
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': ['/data/patient_17.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'patient_17': (df, [{204.09: 10.0, 384.15: 100.0}])},
                      'features': None})
    view.select_row(0)
    assert view.report_button.isEnabled()
    view.curate('Gal(b1-4)GlcNAc', 'reassigned')
    reports = []
    view.report_peak.connect(reports.append)
    view.report_button.click()
    peak = reports[0]
    assert peak['predicted'] == 'Gal(b1-3)GalNAc' and peak['peak']['top1_pred'] == 'Gal(b1-4)GlcNAc' and peak['ms2'] == {204.09: 10.0, 384.15: 100.0}
    assert peak['run_format'] == '.mzml' and 'patient_17' not in json.dumps(peak, default = str)
    # The run's file and its table of peaks stay out of the report itself; with the user's consent, the peak's surroundings are cut out of the file
    assert view.report_data['path'] == '/data/patient_17.mzML' and view.report_data['charge'] == -1 and 'Gal(b1-4)GlcNAc' in view.report_data['table']
    (tmp_path / 'peak.cc').write_bytes(gui._extract_peak_data(gui.EXAMPLE_RUN, 530.29, -1, 26.76))
    with np.load(tmp_path / 'peak.cc') as file:
        meta = json.loads(file['meta'].tobytes())
    spectra = cp.load_spectra_filepath(str(tmp_path / 'peak.cc'))
    assert meta['source'] == 'run.xlsx' and meta['region']['run_ms2'] == 275 and 0 < len(spectra) < 275 and (abs(spectra['RT'] - 26.76) <= 3).all()
    dialog = gui.ReportDialog(None, {'event_id': 'a' * 32}, {'misprediction.json': json.dumps(peak, default = str)}, peak = peak)
    box = dialog.findChild(QtWidgets.QDialogButtonBox)
    send = next(b for b in box.buttons() if box.buttonRole(b) == QtWidgets.QDialogButtonBox.AcceptRole)
    assert not send.isEnabled() and dialog.correct.text() == 'Gal(b1-4)GlcNAc' and dialog.include_data.isChecked()
    gui._set_combo(dialog.problem, 'structure')
    assert send.isEnabled()


def test_gui_main_window_edges(app, tmp_path, monkeypatch):
    """The window where a run or its results go wrong: a run stopped by the user's error (a file it cannot read) is told in a message box, any other
    error (the worker gone) offered as a crash report; results dropped on the window with a file it cannot read are opened and the file passed over;
    results that cannot be read or written are told and change nothing; dark mode draws the results again"""
    import os
    import shutil
    import sys
    import threading
    from PySide6.QtCore import QMimeData, QPointF, QSettings, QUrl, Qt
    from PySide6.QtGui import QDropEvent
    from candycrunch import gui
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / 'settings'))
    monkeypatch.setattr(gui, 'REPORT_DSN', '')
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    monkeypatch.setattr(threading, 'excepthook', threading.excepthook)
    shown, reported = [], []
    for kind in ('information', 'warning', 'critical'):
        monkeypatch.setattr(gui.QMessageBox, kind, lambda *args, kind = kind: shown.append((kind, args[2])))
    monkeypatch.setattr(gui.QMessageBox, 'question', lambda *args: gui.QMessageBox.Yes if 'Quit' in args[2] else gui.QMessageBox.Discard)
    window = gui.MainWindow([])
    monkeypatch.setattr(window, 'report_error', lambda *args, **kwargs: reported.append((args, kwargs)))
    try:
        window.runner.report = {'values': [{'type': 'ValueError', 'value': 'x.mzML is not a complete mzML file', 'stacktrace': {'frames': []}}]}
        window.failed('Traceback (most recent call last):\nValueError: x.mzML is not a complete mzML file\n')
        assert shown == [('warning', 'x.mzML is not a complete mzML file')] and window.status_text.text().startswith('CandyCrunch stopped') and not reported
        window.runner.report = {'files': {'worker_crash.txt': 'Exit code -9'}}
        window.failed('The prediction process stopped unexpectedly, most likely because it ran out of memory.')
        assert reported == [(('The prediction process stopped unexpectedly, most likely because it ran out of memory.', None, {'worker_crash.txt': 'Exit code -9'}),
                             {'box': True})]
        path, run, other = tmp_path / 'saved.candycrunch', tmp_path / 'run.xlsx', tmp_path / 'notes.pdf'
        shutil.copy(gui.EXAMPLE_RUN, run)
        other.write_bytes(b'%PDF')
        table = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'predictions': [[('Gal(b1-3)GalNAc', 0.9)]], 'composition': [{'Hex': 1, 'HexNAc': 1}], 'num_spectra': [3],
                              'charge': [-1], 'RT': [11.0], 'rel_abundance': [100.0]}, index = pd.Index([384.15], name = 'm/z'))
        with open(path, 'wb') as file:
            gui._SessionPickler(file).dump({'experiments': [{'name': 'Experiment 1', 'files': [str(run)], 'settings': dict(gui.DEFAULTS), 'tables': {'run': (table, [{}])},
                                                             'features': None}], 'finished': '2026-12-20 03:40'})
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path)), QUrl.fromLocalFile(str(other))])
        window.dropEvent(QDropEvent(QPointF(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
        assert os.path.normpath(window.session_path) == str(path) and window.results.proxy.rowCount() == 1 and window.settings.paths() == [str(run)]
        assert window.statusBar().currentMessage().startswith('No new runs added')
        (tmp_path / 'bad.candycrunch').write_bytes(b'not results')
        window.open_session(str(tmp_path / 'bad.candycrunch'))
        assert shown[-1][0] == 'critical' and 'bad.candycrunch' in shown[-1][1] and os.path.normpath(window.session_path) == str(path)
        monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args, **kwargs: (str(tmp_path / 'missing' / 'x.candycrunch'), ''))
        assert not window.save_session(True) and shown[-1][0] == 'critical' and os.path.normpath(window.session_path) == str(path)
        window.set_theme(True)
        assert gui.THEME['name'] == 'dark' and window.store.value('theme') == 'dark' and window.results.proxy.rowCount() == 1
    finally:
        window.set_theme(False)
        window.close()
        QSettings.setDefaultFormat(QSettings.NativeFormat)
    assert gui.THEME['name'] == 'light' and not window.runner.process.is_alive()


def test_gui_progress_wrappers(monkeypatch):
    # The app's worker runs the pipeline through the progress wrappers _install_progress puts around prediction.py: a run through them must still predict
    # (get_topk's own batching once failed on a wrapped loader, which only the built app's self-test caught) and count get_topk's batches
    import queue
    from candycrunch import gui
    import candycrunch.prediction as cp
    # The wrappers stay on the module for the rest of the process; restoring its attributes keeps them out of later tests
    for name, value in vars(cp).copy().items():
        if not name.startswith('__'):
            monkeypatch.setattr(cp, name, value)
    monkeypatch.setattr(cp, '_progress_installed', False, raising = False)
    messages = queue.Queue()
    gui._install_progress(messages, gui.STAGE_WEIGHTS, 1)
    df = cp.wrap_inference(gui.EXAMPLE_RUN, 'O')
    stage, progress = None, []
    while not messages.empty():
        kind, payload = messages.get()
        stage = payload[0] if kind == 'stage' else stage
        if kind == 'progress' and stage == 'get_topk':
            progress.append(payload[1])
    # Each get_topk call reports its start; only counted batches move it on
    assert df['top1_pred'].notna().any() and progress and max(progress) > progress[0]


def test_gui_row_state_and_exclusion(app):
    from candycrunch import gui
    table = pd.DataFrame({'top1_pred': ['Fuc(a1-2)Gal(b1-3)GalNAc', 'Gal(b1-3)GalNAc'], 'predictions': [[('Fuc(a1-2)Gal(b1-3)GalNAc', 0.8)], [('Gal(b1-3)GalNAc', 0.8)]],
                          'composition': [{'Hex': 1, 'HexNAc': 1, 'dHex': 1}, {'Hex': 1, 'HexNAc': 1}], 'num_spectra': [5, 3], 'charge': [-1, -1], 'RT': [12.0, 11.0],
                          'rel_abundance': [70.0, 30.0], 'notes': ['', ''], 'ppm_error': [20.0, 10.0], 'GlyTouCan_ID': ['', ''], 'ms3': [[(384.15, {204.09: 10.0})], []]},
                         index = pd.Index([530.2, 384.15], name = 'm/z'))
    features = pd.DataFrame({'top1_pred': ['Fuc(a1-2)Gal(b1-3)GalNAc', 'Gal(b1-3)GalNAc'], 'm/z': [530.2, 700.0], 'RT': [12.0, 20.0], 'charge': [-1, -1],
                             'composition': [{'Hex': 1, 'HexNAc': 1, 'dHex': 1}, {'Hex': 1, 'HexNAc': 1}], 'GlyTouCan_ID': ['', ''], 'n_files_ms2': [1, 0], 'a': [70.0, 30.0],
                             'evidence_a': ['ms2', 'ms1_only']})
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (table, [{384.15: 100.0}, {204.09: 50.0}])}, 'features': features})
    view.select_row(0)
    assert view.source == ('a', 0) and view.ms3_groups and view.tabs.isTabVisible(view.tabs.indexOf(view.ms3_tab))
    # What the tolerance of the spectrum shown is goes with it to CandyCrumbs
    sent = []
    view.open_in_crumbs.connect(sent.append)
    view.spectrum.set_tolerance(15.0, 'ppm')
    view.send_to_crumbs()
    assert sent[-1]['tolerance'] == (15.0, 'ppm')
    # A feature's exclusion reaches the run's row it was matched to
    view.toggle_excluded()
    assert bool(features['excluded'].iat[0]) and bool(view.payload['tables']['a'][0]['excluded'].iat[0])
    view.toggle_excluded()
    assert not bool(view.payload['tables']['a'][0]['excluded'].iat[0])
    # A feature with MS1 signal only leaves no MS3 of the row before it, and without a row Quantification lets go of its peak
    view.select_row(1)
    assert view.source is None and view.ms3_groups == [] and not view.tabs.isTabVisible(view.tabs.indexOf(view.ms3_tab))
    view.select_row(0)
    view.select_row(None)
    assert view.quant_source is None and view.map.canvas.rings == []


def test_gui_feature_curation_filter_and_crumbs_peaks(app):
    from candycrunch import gui
    row = lambda spectrum: pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'predictions': [[('Gal(b1-3)GalNAc', 0.9), ('Gal(b1-4)GlcNAc', 0.05)]],
                                         'composition': [{'Hex': 1, 'HexNAc': 1}], 'num_spectra': [3 if spectrum else 0], 'charge': [-1], 'RT': [11.0],
                                         'rel_abundance': [100.0], 'notes': [''], 'ppm_error': [10.0], 'GlyTouCan_ID': ['']}, index = pd.Index([384.15], name = 'm/z'))
    features = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'm/z': [384.15], 'RT': [11.0], 'charge': [-1], 'composition': [{'Hex': 1, 'HexNAc': 1}], 'GlyTouCan_ID': [''],
                             'n_files_ms2': [1], 'a': [100.0], 'b': [100.0], 'evidence_a': ['ms2'], 'evidence_b': ['ms1_only']})
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': ['a.mzML', 'b.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (row(True), [{204.09: 0.04, 384.15: 0.73}]), 'b': (row(False), [{}])},
                      'features': features})
    # A feature's structure reaches the row of a run with MS1 signal only (gap filled) too, as its exclusion does
    view.select_row(0)
    view.curate('Gal(b1-4)GlcNAc', 'reassigned')
    assert [view.payload['tables'][r][0]['top1_pred'].iat[0] for r in ('a', 'b')] == ['Gal(b1-4)GlcNAc'] * 2
    # The filter finds a composition by its shorthand
    view.filter('H1N1')
    assert view.proxy.rowCount() == 1
    view.filter('')
    # A feature sums what a run holds of its glycan: an exclusion reaches all of those rows, also one named as another isomer, and no other row of the composition
    two = pd.concat([row(True), row(True), row(True)]).assign(top1_pred = ['Gal(b1-3)GalNAc', 'Gal(b1-4)GlcNAc', 'Gal(b1-3)GalNAc'], RT = [11.0, 11.3, 25.0], rel_abundance = [60.0, 30.0, 10.0])
    summed = gui.ResultsView(gui.GlycanImages())
    summed.set_results({'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (two, [{204.09: 1.0}] * 3)}, 'features': features.drop(columns = ['b', 'evidence_b']).assign(a = 90.0)})
    summed.select_row(0)
    summed.toggle_excluded()
    assert summed.payload['tables']['a'][0]['excluded'].tolist() == [True, True, False]
    # A structure assigned to it reaches them as well, and the pipeline's own, taken back, gives each row its own back
    summed.curate('Fuc(a1-2)Gal(b1-3)GalNAc', 'reassigned')
    table = summed.payload['tables']['a'][0]
    assert table['top1_pred'].tolist() == ['Fuc(a1-2)Gal(b1-3)GalNAc'] * 2 + ['Gal(b1-3)GalNAc'] and table['curation'].tolist() == ['reassigned'] * 2 + ['']
    summed.curate('Gal(b1-3)GalNAc', 'reassigned')
    assert table['top1_pred'].tolist() == ['Gal(b1-3)GalNAc', 'Gal(b1-4)GlcNAc', 'Gal(b1-3)GalNAc'] and table['curation'].tolist() == [''] * 3
    # The rows are matched by amounts on the feature table's scale (beside runs with abundances, spectrum counts are there in percent), of one reducing end
    counts = pd.concat([row(True)] * 3).assign(RT = [11.4, 11.1, 31.0], num_spectra = [19, 1, 2]).drop(columns = 'rel_abundance')
    mixed = gui.ResultsView(gui.GlycanImages())
    mixed.set_results({'files': ['a.mzML', 'b.mgf'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (row(True), [{204.09: 1.0}]), 'b': (counts, [{204.09: 1.0}] * 3)},
                       'features': features.assign(b = 100 * 19 / 22, evidence_b = 'ms2')})
    assert mixed.feature_rows(0) == {'a': [0], 'b': [0]}
    ends = two.assign(top1_pred = 'Gal(b1-3)GalNAc', RT = [11.0, 11.2, 11.3], rel_abundance = [20.0, 15.0, 10.0], reducing_end = ['free', 'ethyl glycoside', 'free'])
    split = gui.ResultsView(gui.GlycanImages())
    split.set_results({'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': {'a': (ends, [{204.09: 1.0}] * 3)},
                       'features': pd.concat([features.drop(columns = ['b', 'evidence_b'])] * 2, ignore_index = True).assign(a = [30.0, 15.0], reducing_end = ['free', 'ethyl glycoside'])})
    assert split.feature_rows(0) == {'a': [0, 2]} and split.feature_rows(1) == {'a': [1]}
    # Open in CandyCrumbs writes intensities as they are, also those below 1
    sent = []
    view.open_in_crumbs.connect(sent.append)
    view.send_to_crumbs()
    crumbs = gui.CrumbsTab(gui.GlycanImages())
    crumbs.load(sent[-1])
    assert [float(line.split('\t')[1]) for line in crumbs.peaks.toPlainText().splitlines()] == [0.04, 0.73]


def test_gui_exd_runs_annotate_with_their_activation(app, monkeypatch):
    from candycrunch import gui
    table = pd.DataFrame({'top1_pred': ['Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)[Fuc(a1-3)]Glc'], 'predictions': [[('Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)[Fuc(a1-3)]Glc', 0.9)]],
                          'composition': [{'Hex': 3, 'HexNAc': 1, 'dHex': 1}], 'num_spectra': [3], 'charge': [1], 'RT': [30.0], 'rel_abundance': [100.0], 'notes': [''],
                          'ppm_error': [0.5], 'GlyTouCan_ID': [''], 'adduct': ['[M+Na]+']}, index = pd.Index([1117.58], name = 'm/z'))
    settings = dict(gui.DEFAULTS, glycan_class = 'free', modification = 'reduced_D', sample_prep = 'permethylated', max_charge = 1)
    for activation, method in (('EED', 'EED'), ('CID', None), (None, None)):
        table.attrs = {'activation': activation}
        view = gui.ResultsView(gui.GlycanImages())
        calls = []
        monkeypatch.setattr(view.spectrum, 'annotate', lambda *args, **kwargs: calls.append(kwargs))
        view.set_results({'files': ['a.mzXML'], 'settings': settings, 'tables': {'a': (table.copy(), [{268.1155: 50.0, 1117.58: 100.0}])}, 'features': None})
        view.select_row(0)
        # an electron-activated run's spectrum is annotated with its method, others as before
        assert calls[-1].get('fragmentation_method') == method, activation
        sent = []
        view.open_in_crumbs.connect(sent.append)
        view.send_to_crumbs()
        crumbs = gui.CrumbsTab(gui.GlycanImages())
        crumbs.fragmentation.setCurrentIndex(crumbs.fragmentation.findData('UVPD'))
        crumbs.load(sent[-1])
        assert crumbs.fragmentation.currentData() == method, activation
    # Automatic fragment types: a permethylated glycan's cross-rings are left out in CID, kept in ExD
    panel = gui.SpectrumPanel()
    assert panel.make_request('Gal(b1-4)Glc', [100.0], [1.0], 1, 2.0, 'permethylated')['kwargs']['disable_A_cross_rings'] is True
    assert 'disable_A_cross_rings' not in panel.make_request('Gal(b1-4)Glc', [100.0], [1.0], 1, 2.0, 'permethylated', fragmentation_method = 'EED')['kwargs']


def test_gui_export_all(app, tmp_path, monkeypatch):
    """Save all tables… of a batch writes its feature table and a table per run next to it, as candycrunch_predict does: excluded rows left out, a formula
    after each composition, and the curation column only where something was curated"""
    from candycrunch import gui
    tables = {r: (pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc', 'Gal(b1-4)GlcNAc'], 'predictions': [[('Gal(b1-3)GalNAc', 0.9)], [('Gal(b1-4)GlcNAc', 0.9)]],
                                'composition': [{'Hex': 1, 'HexNAc': 1}] * 2, 'num_spectra': [3, 2], 'charge': [-1, -1], 'RT': [11.0, 14.0], 'rel_abundance': [60.0, 40.0],
                                'notes': ['', ''], 'ppm_error': [1.0, 1.0], 'GlyTouCan_ID': ['', '']}, index = pd.Index([384.15, 384.15], name = 'm/z')),
                  [{204.09: 50.0}, {204.09: 40.0}]) for r in ('a', 'b')}
    features = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc', 'Gal(b1-4)GlcNAc'], 'm/z': [384.15, 384.15], 'RT': [11.0, 14.0], 'charge': [-1, -1],
                             'composition': [{'Hex': 1, 'HexNAc': 1}] * 2, 'GlyTouCan_ID': ['', ''], 'n_files_ms2': [2, 2], 'a': [60.0, 40.0], 'b': [60.0, 40.0],
                             'evidence_a': ['ms2', 'ms2'], 'evidence_b': ['ms2', 'ms2']})
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': ['a.mzML', 'b.mzML'], 'settings': dict(gui.DEFAULTS), 'tables': tables, 'features': features})
    view.payload['tables']['b'][0].loc[1, 'excluded'] = True
    view.payload['tables']['a'][0].loc[0, 'curation'] = 'checked'
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args, **kwargs: (str(tmp_path / 'all.csv'), gui.EXCEL[0]))
    view.export_all()
    written, a, b = (pd.read_csv(tmp_path / f'all{suffix}.csv') for suffix in ('', '_a', '_b'))
    assert len(written) == 2 and list(written['composition']) == list(a['composition']) and list(written.columns).index('formula') == list(written.columns).index('composition') + 1
    assert len(a) == 2 and list(a['curation'].fillna('')) == ['checked', ''] and len(b) == 1 and 'curation' not in b.columns and 'excluded' not in a.columns


def test_gui_crumbs_settings_and_filtered_export(app, tmp_path, monkeypatch):
    from candycrunch import gui
    table = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc', 'Gal(b1-4)GlcNAc'], 'predictions': [[('Gal(b1-3)GalNAc', 0.9), ('Gal(b1-4)GlcNAc', 0.05)], [('Gal(b1-4)GlcNAc', 0.9)]],
                          'composition': [{'Hex': 1, 'HexNAc': 1}] * 2, 'num_spectra': [3, 2], 'charge': [1, 1], 'RT': [11.0, 14.0], 'rel_abundance': [60.0, 40.0],
                          'notes': ['', ''], 'ppm_error': [1.0, 1.0], 'GlyTouCan_ID': ['', ''], 'adduct': [None, None]}, index = pd.Index([386.17, 386.17], name = 'm/z'))
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': ['a.mzML'], 'settings': dict(gui.DEFAULTS, trap = 'orbitrap'), 'tables': {'a': (table, [{204.09: 40.0, 386.17: 100.0}, {204.09: 30.0, 386.17: 100.0}])},
                      'features': None})
    # Open in CandyCrumbs annotates as the results' spectrum does: fragments of a protonated precursor carry no metal cation, with its competing structures and analyzer
    view.select_row(0)
    sent = []
    view.open_in_crumbs.connect(sent.append)
    view.send_to_crumbs()
    crumbs = gui.CrumbsTab(gui.GlycanImages())
    calls = []
    monkeypatch.setattr(crumbs.spectrum, 'annotate', lambda *args, **kwargs: calls.append(kwargs))
    crumbs.load(sent[-1])
    assert crumbs.carrier.currentData() is False and calls[-1]['metal_cations'] is False
    assert calls[-1]['candidates'] == ['Gal(b1-4)GlcNAc'] and calls[-1]['ion_trap'] is False
    # peaks of another spectrum are annotated without that spectrum's competing structures
    crumbs.peaks.setPlainText('204.09	10')
    crumbs.annotate()
    assert 'candidates' not in calls[-1] and calls[-1]['metal_cations'] is False
    # Save this table writes the rows a filter shows, in the format of the name typed
    view.filter('GlcNAc')
    assert view.proxy.rowCount() == 1
    path = str(tmp_path / 'shown.csv')
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args, **kwargs: (path, gui.EXCEL[0]))
    view.export_table()
    assert list(pd.read_csv(path)['top1_pred']) == ['Gal(b1-4)GlcNAc']
    view.filter('')
    view.export_table()
    assert len(pd.read_csv(path)) == 2


def test_gui_compare_export(app, tmp_path, monkeypatch):
    """Save comparison… writes the comparison of three groups with its post-hoc tests, each pair's two-group test, the abundances compared and the groups:
    as sheets of one workbook, or as .csv files beside each other"""
    import numpy as np
    from candycrunch import gui
    from candycrunch.differential import compare_groups
    rng = np.random.default_rng(0)
    glycans = ['Gal(b1-3)GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc', 'GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc']
    runs = {f'{g}{k}': rng.uniform(5, 30, len(glycans)) * ([1, 3, 1, 1, 1] if g == 'b' else 1) for g in 'abc' for k in range(3)}
    features = pd.DataFrame({'top1_pred': glycans, 'm/z': np.linspace(384.15, 749.3, 5), 'RT': np.linspace(10, 20, 5), 'charge': [-1] * 5, 'composition': [{'Hex': 1}] * 5,
                             **runs, **{f'evidence_{r}': ['ms2'] * 5 for r in runs}})
    tab = gui.CompareTab(gui.GlycanImages())
    tab.result = compare_groups(features, {r: r[0] for r in runs})
    for name, filter_ in (('cmp.xlsx', gui.EXCEL[0]), ('cmp.csv', gui.CSV[0])):
        monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *args, **kwargs: (str(tmp_path / name), filter_))
        tab.export_results()
    with pd.ExcelFile(tmp_path / 'cmp.xlsx') as workbook:
        assert workbook.sheet_names == ['Comparison', 'Post-hoc tests', 'b vs a', 'c vs a', 'c vs b', 'Abundances (%)', 'Groups']
        assert len(pd.read_excel(workbook, 'Groups')) == 9
    assert sorted(os.listdir(tmp_path)) == ['cmp.csv', 'cmp.xlsx', 'cmp_b_vs_a.csv', 'cmp_c_vs_a.csv', 'cmp_c_vs_b.csv', 'cmp_posthoc.csv']
    assert len(pd.read_csv(tmp_path / 'cmp.csv')) == 5


def test_gui_spectrum_palette(app):
    # A panel draws its spectra in the palette it is given, as an app with a palette of its own shows them, and CandyCrunch's own panels in candy
    import time
    from candycrunch import gui
    g, mzs, ints = 'Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', [510.19, 715.27, 990.0], [30.0, 100.0, 20.0]
    for palette in ('lumen', None):
        panel = gui.SpectrumPanel(palette = palette) if palette else gui.SpectrumPanel()
        panel.annotate(g, mzs, ints, -1, 2.0156, 'underivatized')
        end = time.time() + 120
        while panel.drawn is None and time.time() < end:
            app.processEvents()
            time.sleep(0.05)
        assert panel.drawn is not None and panel.canvas.figure.pal.name == (palette or gui.PALETTE)


def test_gui_annotation_process(app):
    # Annotations and their drawings come from the annotation process (a daemon, which ends with the window's process) exactly as the panel's thread makes
    # them, in a palette only the window's process has registered
    import dataclasses
    import io
    import pickle
    import time
    from candycrunch import gui
    from candycrunch.utils import vc
    vc.register_palette(dataclasses.replace(vc.get_palette('lumen'), name = 'window-only'))
    panel = gui.SpectrumPanel(palette = 'window-only')
    panel.annotate('Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', [510.19, 715.27, 990.0], [30.0, 100.0, 20.0], -1, 2.0156, 'underivatized',
                   candidates = ['Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc'])
    end = time.time() + 120
    while panel.drawn is None and time.time() < end:
        app.processEvents()
        time.sleep(0.05)
    assert panel.drawn is not None and gui._ANNOTATION.process.is_alive() and gui._ANNOTATION.process.daemon
    request, hit_dict, support = panel.drawn[0], panel.drawn[1], panel.cache[panel.drawn[0]['key']]['support']
    assert hit_dict == gui._annotation_step('hits', request) and support == gui._annotation_step('support', request) and support['residues']
    figure = panel.canvas.figure
    local, index, _ = gui._annotation_step('draw', {**request, 'hit_dict': hit_dict, 'diagnostic': figure.diagnostic, 'mirror': None})
    gui._support_markers(local.axes[index], request['structure'], support, request['ion_trap'])
    assert figure.pal.name == 'window-only' and figure.to_svg() == local.to_svg()
    # A figure goes through the process's pickler whole, its axes' scale functions included
    data = io.BytesIO()
    gui._FigurePickler(data).dump(local)
    assert pickle.loads(data.getvalue()).to_svg() == local.to_svg()


def test_gui_whats_new(app, tmp_path, monkeypatch):
    # What's new comes from the GitHub releases' notes: once at the first start of a newer version, before an update, and from the Help menu
    import io
    import json
    from types import SimpleNamespace
    from PySide6.QtCore import QSettings, QTimer
    from candycrunch import gui
    releases = [{'tag_name': 'v1.0.3', 'draft': True, 'published_at': None, 'body': 'not out'},
                {'tag_name': 'v1.0.1', 'draft': False, 'published_at': '2026-11-26T13:43:22Z', 'body': '- Fixed a crash'},
                {'tag_name': 'v1.0.2', 'draft': False, 'published_at': '2026-12-03T09:00:00Z', 'body': '## General\r\n\r\n- Changelogs in the app'},
                {'tag_name': 'v1.0.0', 'draft': False, 'published_at': '2026-11-25T10:43:06Z', 'body': '- CandyCrunch-GUI'}]
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        if url == 'offline':
            raise OSError('no network')
        return io.BytesIO(json.dumps(releases).encode())

    monkeypatch.setattr(gui.urllib.request, 'urlopen', urlopen)
    notes = gui._release_notes('1.0.2', '1.0.0')
    assert notes.index('### CandyCrunch 1.0.2') < notes.index('### CandyCrunch 1.0.1') and '1.0.0' not in notes and 'not out' not in notes
    assert '*December 3, 2026*\n\n**General**\n\n- Changelogs in the app' in notes
    assert gui._release_notes('1.0.2').count('### ') == 1 and gui._release_notes('1.0.4', '1.0.0') == '' and gui._release_notes('1.0.2', '0').count('### ') == 3
    # A first start records its version; an update shows the notes since the version last shown, once; without network they wait
    monkeypatch.setattr(gui, '__version__', '1.0.2')
    monkeypatch.setattr(gui, 'threading', SimpleNamespace(Thread = lambda target, daemon: SimpleNamespace(start = target)))
    shown = []
    calls.clear()
    window = SimpleNamespace(store = QSettings(str(tmp_path / 'settings.ini'), QSettings.IniFormat), notes_dialog = lambda heading, notes, install = False: shown.append((heading, notes)) or True)
    window.notes_ready = SimpleNamespace(emit = lambda notes, asked: gui.MainWindow.show_notes(window, notes, asked))
    gui.MainWindow.whats_new(window)
    assert window.store.value('notes_seen') == '1.0.2' and not calls and not shown
    window.store.setValue('notes_seen', '1.0.0')
    gui.MainWindow.whats_new(window)
    gui.MainWindow.whats_new(window)
    assert len(shown) == 1 and shown[0][0] == 'CandyCrunch is updated to 1.0.2' and shown[0][1] == notes and window.store.value('notes_seen') == '1.0.2'
    # An update from a version that kept no record shows this version's notes
    window.store.remove('notes_seen')
    window.store.setValue('geometry', b'used')
    gui.MainWindow.whats_new(window)
    assert shown[1][1] == gui._release_notes('1.0.2')
    window.store.setValue('notes_seen', '1.0.1')
    monkeypatch.setattr(gui.urllib.request, 'urlopen', lambda url, timeout: urlopen('offline', timeout))
    gui.MainWindow.whats_new(window)
    assert len(shown) == 2 and window.store.value('notes_seen') == '1.0.1'
    monkeypatch.setattr(gui.urllib.request, 'urlopen', urlopen)
    gui.MainWindow.whats_new(window, asked = True)
    assert shown[2] == ('This is CandyCrunch 1.0.2', gui._release_notes('1.0.2', '0')) and window.store.value('notes_seen') == '1.0.1'
    # Update shows what's new first: Later keeps the version, Update now downloads and counts the notes as shown
    window.update_ready, window.update_notes, window.update_button = False, ('1.0.3', 'notes'), QtWidgets.QPushButton()
    window.notes_dialog = lambda heading, notes, install = False: shown.append((heading, install)) and False
    gui.MainWindow.install_update(window)
    assert shown[3] == ('CandyCrunch 1.0.3 is out (this is 1.0.2)', True) and window.update_button.isEnabled() and window.store.value('notes_seen') == '1.0.1'
    monkeypatch.setattr(gui, 'threading', SimpleNamespace(Thread = lambda target, daemon: SimpleNamespace(start = lambda: None)))
    window.notes_dialog = lambda heading, notes, install = False: True
    gui.MainWindow.install_update(window)
    assert window.store.value('notes_seen') == '1.0.3' and window.update_notes is None and window.update_button.text() == 'Downloading update…'
    # The dialog: the notes as rich text, Update now accepting
    parent, seen = QtWidgets.QMainWindow(), []

    def answer():
        dialog = next(w for w in app.topLevelWidgets() if isinstance(w, QtWidgets.QDialog) and w.isVisible())
        seen.append(dialog.findChild(QtWidgets.QTextBrowser).toPlainText())
        next(b for b in dialog.findChildren(QtWidgets.QPushButton) if b.text() == 'Update now').click()

    QTimer.singleShot(200, answer)
    assert gui.MainWindow.notes_dialog(parent, 'CandyCrunch 1.0.2 is out (this is 1.0.1)', notes, install = True)
    assert seen[0].startswith('CandyCrunch 1.0.2\nDecember 3, 2026\nGeneral\nChangelogs in the app') and '#' not in seen[0]


def test_gui_velopack_update(app, monkeypatch):
    # The app Velopack installed asks it for a newer release, downloads only what changed while the button shows the progress, and once its window has
    # closed Velopack puts the new version in place; a failed download offers a retry, and an app Velopack did not install says how it is updated
    from types import SimpleNamespace
    from candycrunch import gui
    applied, found, checked, progress, downloaded, told = [], [], [], [], [], []

    class Manager:
        def check_for_updates(self):
            return SimpleNamespace(TargetFullRelease = SimpleNamespace(Version = '1.0.7')) if newer else None

        def download_updates(self, update, callback):
            if offline:
                raise OSError('no network')
            callback(50)
            callback(100)

        def wait_exit_then_apply_updates(self, update):
            applied.append(update.TargetFullRelease.Version)

    monkeypatch.setattr(gui, 'threading', SimpleNamespace(Thread = lambda target, daemon: SimpleNamespace(start = target)))
    monkeypatch.setattr(gui, '_release_notes', lambda upto, after = None: '')
    monkeypatch.setattr(gui, '__version__', '1.0.6')
    monkeypatch.setattr(gui.QMessageBox, 'information', lambda parent, title, text: told.append(text))
    for newer, offline in ((True, False), (True, True), (False, False)):
        window = SimpleNamespace(updates = Manager(), update_info = None, update_ready = False, update_notes = None, update_button = QtWidgets.QPushButton(),
                                 update_found = SimpleNamespace(emit = found.append), update_checked = SimpleNamespace(emit = checked.append),
                                 update_progress = SimpleNamespace(emit = progress.append), update_downloaded = SimpleNamespace(emit = downloaded.append), close = lambda: closing)
        gui.MainWindow.check_update(window, announce = True)
        if not newer:
            assert checked[-1] == 'CandyCrunch 1.0.6 is the newest version.' and window.update_info is None
            continue
        assert found[-1] == '1.0.7' and window.update_notes == ('1.0.7', '') and checked[-1].startswith('CandyCrunch 1.0.7 is out (this is 1.0.6)')
        gui.MainWindow.install_update(window)
        assert window.update_button.text() == 'Downloading update…' and not window.update_button.isEnabled()
        assert downloaded[-1] is window.update_ready is (not offline)
        assert offline or progress[-2:] == [50, 100]
        for closing in (False, True):
            gui.MainWindow.install_update(window)
        # applied only once the window closed, and never without the download
        assert applied == ['1.0.7']
    # Run from its Python package (or a build folder), the app has no updater
    window.updates = None
    gui.MainWindow.check_update(window, announce = True)
    assert 'pip install --upgrade' in told[-1]


def test_gui_report(app, tmp_path, monkeypatch):
    """Export > Save batch report… writes glycan_report of the batch in a thread, with the app's names of its settings; a standard has to read as a
    composition and needs the runs' files"""
    import openpyxl
    from PySide6.QtCore import QEventLoop
    from PySide6.QtWidgets import QLineEdit
    from candycrunch import gui
    from tests.test_reporting import batch
    features, runs = batch()
    tables = {r: (t.assign(predictions = [[(s, 0.9)] if isinstance(s, str) else [] for s in t['top1_pred']]), [{204.09: 50.0, 290.09: 100.0}] * len(t)) for r, t in runs.items()}
    view = gui.ResultsView(gui.GlycanImages())
    view.set_results({'files': [str(tmp_path / f'{r}.mzML') for r in runs], 'settings': {**gui.DEFAULTS, 'glycan_class': 'O'}, 'tables': tables, 'features': features})
    # one entry per thing saved, its format chosen in the save dialog
    assert [a.text() for a in view.export_menu.actions() if a.text()] == ['Save this table…', 'Save all tables…', 'Save batch report…', 'Save MIRAGE report…', 'Save fragment table…']
    # a standard that is no composition, then one whose runs' files are gone, then none
    typed, warned, done = ['H5N3A2,two', 'H5N3A2', ''], [], []

    class Filled(gui.QDialog):
        def exec(self):
            title, standard = self.findChildren(QLineEdit)
            title.setText('Test report')
            standard.setText(typed.pop(0))
            return gui.QDialog.Accepted

    monkeypatch.setattr(gui, 'QDialog', Filled)
    monkeypatch.setattr(gui.QMessageBox, 'warning', lambda parent, title, text: warned.append(text))
    monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *a, **k: (str(tmp_path / 'report.xlsx'), ''))
    view.exported.connect(lambda path, error: done.append((path, error)))
    # (QSettings of a test organization, in an INI file of its own, so that the user's settings stay as they are)
    from PySide6.QtCore import QSettings
    names = app.organizationName(), app.applicationName()
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path))
    app.setOrganizationName('CandyCrunchTest')
    app.setApplicationName('CandyCrunchTest')
    try:
        view.export_report()
        assert not typed and 'expected a composition' in warned[0] and 'not where they were' in warned[1] and QSettings().value('report_title') == 'Test report'
        while not done:
            app.processEvents(QEventLoop.AllEvents, 50)
        # Export > Save MIRAGE report… writes mirage_report of the batch in a thread too, with the statistics per group of Compare groups
        monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda *a, **k: (str(tmp_path / 'mirage.xlsx'), ''))
        view.payload['comparison'] = {'groups': {r: 'low' if k < 4 else 'high' for k, r in enumerate(runs)}, 'pairs': {}, 'options': {}, 'result': None}
        view.export_mirage()
        while len(done) < 2:
            app.processEvents(QEventLoop.AllEvents, 50)
    finally:
        app.setOrganizationName(names[0])
        app.setApplicationName(names[1])
        QSettings.setDefaultFormat(QSettings.NativeFormat)
    assert done == [(str(tmp_path / 'report.xlsx'), ''), (str(tmp_path / 'mirage.xlsx'), '')]
    mirage = pd.read_excel(tmp_path / 'mirage.xlsx', sheet_name = None)
    assert list(mirage) == ['About', 'GlycoPOST', 'Annotation', 'Quantification'] and len(mirage['Annotation']) == sum(len(t) for t, _ in tables.values())
    assert (mirage['Annotation']['m/z'] > 300).all() and len(mirage['Quantification']) == len(features)
    assert {'low\nCV (%)', 'high\nCV (%)'} <= set(mirage['Quantification'].columns) and 'CV (%)' not in mirage['Quantification'].columns
    wb = openpyxl.load_workbook(tmp_path / 'report.xlsx')
    about = ' '.join(str(c.value) for c in wb['About']['A'])
    assert 'Spectra' in wb.sheetnames and about.startswith('Test report')
    assert 'glycan class O-glycans; reducing end reduced (alditol); sample preparation underivatized; LC PGC;' in about
    # (the app keeps each run's m/z as a column, which the spectra's precursors are read from)
    header = [c.value for c in wb['Spectra'][1]]
    assert all(row[header.index('Precursor m/z')] > 300 for row in wb['Spectra'].iter_rows(min_row = 2, values_only = True))
    # the results shown stay as they were: the report annotates copies, with the tolerance the app annotates spectra at
    assert all('fragment_tolerance' not in t.attrs for t, _ in tables.values())


def test_gui_save_as(app, monkeypatch):
    """One save dialog for every format of a table: the file type chosen sets the format, a name typed with another type's suffix overrides it, a name
    without one gets the type's"""
    from candycrunch import gui
    formats = [gui.EXCEL, gui.SNFG_EXCEL, gui.CSV]
    for typed, chosen, expected in (('t', gui.CSV[0], ('t.csv', 'csv')), ('t', gui.SNFG_EXCEL[0], ('t.xlsx', 'snfg')), ('t.csv', gui.EXCEL[0], ('t.csv', 'csv')),
                                    ('t.xlsx', gui.CSV[0], ('t.xlsx', 'xlsx')), ('t.xlsx', gui.SNFG_EXCEL[0], ('t.xlsx', 'snfg')), ('', '', (None, None))):
        offered = []
        monkeypatch.setattr(gui.QFileDialog, 'getSaveFileName', lambda parent, title, start, filters, typed = typed, chosen = chosen: (offered.append((start, filters)), (typed, chosen))[1])
        assert gui._save_as(None, 'Save this table', 'features', formats) == expected
        # (Excel first, under the stem given)
        assert offered[0][0].endswith('features.xlsx') and offered[0][1] == 'Excel (*.xlsx);;Excel with SNFG drawings (*.xlsx);;CSV (*.csv)'