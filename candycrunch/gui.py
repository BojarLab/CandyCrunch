"""CandyCrunch desktop app: run CandyCrunch on LC-MS/MS files, inspect and curate its predictions, and annotate spectra with CandyCrumbs"""
import ast
import contextlib
import faulthandler
import gc
import glob
import gzip
import html
import importlib.util
import io
import itertools
import json
import linecache
import multiprocessing as mp
import os
import pickle
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
try:
    from PySide6.QtCore import Qt, QObject, Signal, QTimer, QSettings, QAbstractTableModel, QModelIndex, QSortFilterProxyModel, QRectF, QSize, QUrl, QStringListModel, \
        QStandardPaths, QEvent
    from PySide6.QtGui import QTextOption, QColor, QDesktopServices, QFont, QIcon, QImage, QKeySequence, QPainter, QPalette, QPixmap, \
        QShortcut, QFontDatabase, QCursor
    from PySide6.QtWidgets import (QApplication, QMainWindow, QDialog, QDialogButtonBox, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout, QLabel, QPushButton,
                                   QToolButton, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QLineEdit, QPlainTextEdit, QTextBrowser, QListWidget,
                                   QListWidgetItem, QTreeWidget, QTreeWidgetItem, QTableView, QAbstractItemView, QSplitter, QStackedWidget, QTabWidget, QScrollArea,
                                   QFrame, QFileDialog, QMessageBox, QInputDialog, QDockWidget, QProgressBar, QStyledItemDelegate, QStyleOptionViewItem,
                                   QStyle, QStyleOptionComboBox, QMenu, QCompleter, QSizePolicy, QToolTip, QTableWidget, QTableWidgetItem, QHeaderView)
except ImportError as error:
    message = 'The CandyCrunch app needs PySide6, which comes with: pip install "candycrunch[gui]"'
    if sys.stderr is None and sys.platform == 'win32':
        # candycrunch_gui runs pythonw.exe, which has no console, so the error would go nowhere and the app would just not start
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, 'CandyCrunch', 0x10)
    raise ImportError(message) from error
from candycrunch import __version__, references
from candycrunch.utils import PALETTE, acidic_count, format_composition, one_file_per_run, read_glycan_database, read_transition_list, rt_drift, run_labels, vc, write_excel
from viscose.qt import DPI, Canvas, ChartEvent, ChartView, Target, Toolbar, edit as edit_figure, save_dialog

# Python 3.14.0 to 3.14.4 collect cycles incrementally, and a collection that starts in one of the window's threads while it works (GlycanImages, Annotator)
# can crash the process inside the collector (an access violation); 3.14.5 brought back the generational collector. There, a thread of its own collects at
# the usual threshold instead, the young objects only and now and then all of them, as an increment (gc.collect(1)) reads the stacks of all threads and crashed
# from this thread, too. A full collection takes up to 1 s in a large session, hence every 500th
if (3, 14) <= sys.version_info[:3] < (3, 14, 5) and gc.isenabled():
    def _collect_cycles():
        while True:
            time.sleep(0.05)
            if gc.get_count()[0] > gc.get_threshold()[0]:
                gc.collect(2 if gc.get_count()[1] >= 500 else 0)

    gc.disable()
    threading.Thread(target = _collect_cycles, daemon = True, name = 'cycle collector').start()

# Defaults and constants are read from prediction.py's source, so the app always offers the library's own defaults without importing torch. Only the
# statements read are parsed: the whole module took 0.15 s at every start of the window, the worker, and each of its pool processes
with open(importlib.util.find_spec('candycrunch.prediction').origin, encoding = 'utf-8') as _source:
    _lines = _source.read().splitlines(keepends = True)
# A line at column 0 starts a top-level statement, or lies in a bracket or string of one, whose lines up to it then do not parse
_starts = [n for n, line in enumerate(_lines) if line[:1] not in ' \t\r\n'] + [len(_lines)]


def _statement(head):
    """The last top-level statement of prediction.py whose first line starts with head (the one in effect), parsed from its own lines"""
    start = [k for k, n in enumerate(_starts[:-1]) if _lines[n].startswith(head)][-1]
    for end in _starts[start + 1:]:
        with contextlib.suppress(SyntaxError):
            return ast.parse(''.join(_lines[_starts[start]:end])).body[0]


_batch_def = _statement('def wrap_inference_batch(')
# model_file is the app's own setting (an imported model, None for the built-in one), which the worker turns into wrap_inference's model and glycans;
# database_file names the file glycan_database was read from
DEFAULTS = {'intra_cat_thresh': 1.0, 'model_file': None, 'database_file': None}
for _arg, _default in zip(_batch_def.args.args[-len(_batch_def.args.defaults):], _batch_def.args.defaults):
    try:
        DEFAULTS[_arg.arg] = ast.literal_eval(_default)
    except ValueError:
        pass
_constants = {name: _statement(f'{name} =').value for name in ('MZ_REF', 'comp_vector_order', 'MODEL_KWARGS', 'ANALYZER_TRAPS', 'MZXML_ANALYZER_TRAPS', 'MZDATA_ANALYZER_TRAPS')}
MZ_REF = ast.literal_eval(_constants['MZ_REF'])
# The shipped model's composition vector and settings, which an imported model (fine-tuned from it) shares
COMP_VECTOR_ORDER, MODEL_KWARGS = ast.literal_eval(_constants['comp_vector_order']), ast.literal_eval(_constants['MODEL_KWARGS'])
FILTER_CHOICES = sorted(set(COMP_VECTOR_ORDER) | DEFAULTS['filter_out'] | {'Ac', 'HexN', 'Me', 'PCho', 'PEtN'}, key = str.lower)
ANALYZER_TRAPS, MZXML_ANALYZER_TRAPS = ast.literal_eval(_constants['ANALYZER_TRAPS']), ast.literal_eval(_constants['MZXML_ANALYZER_TRAPS'])
MZDATA_ANALYZER_TRAPS = ast.literal_eval(_constants['MZDATA_ANALYZER_TRAPS'])
# What a run's name may say about its settings; a setting is only taken from the name if it names exactly one of its choices
NAME_HINTS = {'glycan_class': {'N': r'n-?glycans?|ng|n(?![a-z0-9])', 'O': r'o-?glycans?|og|o(?![a-z0-9])|mucins?', 'lipid': r'gsls?|glycosphingolipids?|glycolipids?|gangliosides?',
                               'free': r'milk|hmos?'},
              'modification': {'reduced': r'(?<!non-)reduced|alditols?', 'unreduced': r'un-?reduced|non-?reduced', '2AB': r'2-?ab', '2AA': r'2-?aa', 'procainamide': r'procainamide',
                               'RFMS': r'rapi-?fluor\w*|rfms', 'InstantPC': r'instant-?pc',
                               'PA': r'pa-?label\w*|pyridylamin\w*|2-?aminopyridin\w*', 'benzyl': r'benzyl\w*|bn-?galnac|cora',
                               'glycolate+lactate': r'bleach\w*|hypochlorit\w*|ca-?clo|oxidative\w*'},
              'sample_prep': {'permethylated': r'(?<!deutero-)permethyl\w*', 'deuteropermethylated': r'deutero-?permethyl\w*', 'peracetylated': r'(?<!deutero-)peracetyl\w*'}, 'lc': {'PGC': r'pgc', 'C18': r'c18', 'other': r'hilic', 'infusion': r'(?:direct-?)?infusions?|infused'}}
BATCH_KEYS = ('intra_cat_thresh', 'top_n_isomers', 'n_jobs')
FEATURES = '\x00features'
GLYCAN_CLASSES = [('O-glycans', 'O'), ('N-glycans', 'N'), ('Free oligosaccharides (e.g., milk)', 'free'), ('Glycolipid glycans', 'lipid'),
                  ('N- and O-glycans (same run)', 'N+O')]
# Classes measured together are one combo choice, their names joined by '+' in this order; wrap_inference takes them as a list
CLASS_ORDER = ['N', 'O', 'free', 'lipid']
# 'unreduced' exists only in the app: wrap_inference takes a free reducing end as a custom label without mass (its reducing end check calls that 'unreduced');
# reducing ends side by side are one choice, joined by '+' (wrap_inference takes them as a list, the first being the run's own)
REDUCING_ENDS = [('Reduced (alditol)', 'reduced'), ('Unreduced (free reducing end)', 'unreduced'), ('2-AB', '2AB'), ('2-AA', '2AA'), ('Procainamide', 'procainamide'),
                 ('RapiFluor-MS', 'RFMS'), ('InstantPC', 'InstantPC'), ('PA (2-aminopyridine)', 'PA'), ('Reduced with NaBD4 (alditol-d1)', 'reduced_D'), ('APTS', 'APTS'), ('Aminoxy TMT', 'aminoxyTMT'),
                 ('Girard P', 'GirardP'), ('Benzyl glycoside (e.g., CORA)', 'benzyl'), ('Oxidative release (glycolic acid on Ser, lactic acid on Thr)', 'glycolate+lactate'),
                 ('Other label (enter its mass)', 'custom')]
SAMPLE_PREPS = [('Underivatized', 'underivatized'), ('Permethylated', 'permethylated'), ('Deuteropermethylated (CD3)', 'deuteropermethylated'), ('Peracetylated', 'peracetylated')]
# Linkage-specific sialic acid derivatizations of underivatized samples, as wrap_inference's sialic_derivatization
SIALIC_DERIVATIZATIONS = [('None', None), ('Ethyl esterification (EE)', 'EE'), ('Ethyl esterification + amidation (EEA)', 'EEA'), ('Methyl esterification (ME)', 'ME'),
                          ('Dimethylamidation (DMA)', 'DMA'), ('Methylamidation', ('methylamide', 'methylamide')), ('SALSA', 'SALSA'), ('Glycoqueuing, aniline (GQ)', 'GQ'), ('Glycoqueuing, d5/d0-aniline (GQ-d5)', 'GQ-d5')]
SIALIC_TIP = 'Linkage-specific sialic acid derivatization: precursor masses then tell a2-6 from a2-3/8/9 sialic acids, and fragments carry the derivatized sialic acids'
# The main adduct of a run, by ion mode: a cation carries the charge of its precursors in place of protons (wrap_inference's adducts), an anion is its mobile phase's (run_anion)
MAIN_ADDUCTS = {'positive': [('Automatic', None), ('Na+', 'Na+'), ('K+', 'K+'), ('NH4+', 'NH4+'), ('Li+', 'Li+')],
                'negative': [('Automatic', None), ('HCO3-', 'HCO3-'), ('Formate', 'Formate'), ('Acetate', 'Acetate')]}
MAIN_ADDUCT_TIPS = {'positive': 'Automatic suits most runs: protons first, then Na+, K+, and NH4+, and with orbitrap survey scans Ca2+ and Mg2+. Choose an ion only if it carries the charge in place of protons, e.g., Li+ with lithium acetate or Na+ in a '
                                'sodiated run: precursors are then read as [M+Li]+, [M+2Li]2+, ... first, and their fragments carry it. Back to Automatic when CandyCrunch restarts',
                    'negative': 'Automatic suits most runs: acetate, formate, and HCO3- are all considered, and with survey scans the anion that neutral glycans show counts for abundances. '
                                'Choose the anion of your mobile phase (e.g., HCO3- with ammonium bicarbonate) to read it before the other anions and to count its adduct ions for abundances. '
                                'Back to Automatic when CandyCrunch restarts'}
LCS = [('PGC', 'PGC'), ('C18', 'C18'), ('Other', 'other'), ('Direct infusion (no LC)', 'infusion')]
TRAPS = [('Linear ion trap', 'linear'), ('Orbitrap', 'orbitrap'), ('Bruker amaZon', 'amazon'), ('Other', 'other')]
FRAGMENT_TYPES = [('Automatic', None), ('Glycosidic only', 'glycosidic'), ('All cross-rings', 'cross_rings')]
TAXONOMY_LEVELS = ['Species', 'Genus', 'Family', 'Order', 'Class', 'Phylum', 'Kingdom', 'Domain']
FRAGMENTATIONS = [('Any', None), ('CID', 'CID'), ('HCD', 'HCD'), ('ETD', 'ETD'), ('ECD', 'ECD'), ('EThcD', 'EThcD'), ('ETciD', 'ETciD'), ('EED', 'EED'),
                  ('EDD', 'EDD'), ('NETD', 'NETD'), ('UVPD', 'UVPD')]
SPECTRA_SUFFIXES = ('.raw', '.wiff', '.d', '.mzml', '.mzxml', '.mzdata', '.mzdata.xml', '.mgf', '.cc', '.mzml.gz', '.mzxml.gz', '.mzdata.gz', '.mzdata.xml.gz', '.mgf.gz')
# MALDI-TOF spectra beside mzML and mzXML: SCIEX .t2d and text files of m/z and intensity (a Bruker flex folder is told by the fid files in it)
MALDI_SUFFIXES = ('.t2d', '.txt', '.xy', '.csv', '.tsv')
# What can be wrong with a peak's prediction, for misprediction reports from the spectrum view; the value tags the report
MISPREDICTIONS = [('Choose what is wrong…', None), ('Wrong structure (the composition is right)', 'structure'), ('Wrong composition', 'composition'),
                  ('No structure, though it is a glycan', 'missing'), ('Not a glycan (noise, contaminant, adduct, or isotope)', 'not_glycan'),
                  ('Wrong charge state', 'charge'), ('Two peaks merged, or one peak split', 'peak_boundaries'), ('Wrong fragment annotation', 'annotation'),
                  ('Something else', 'other')]
# extract_spectra xlsx of 4.5 min (25-29.5) of a pig gastric mucin O-glycan run (GPST000029, as packaging/self_test.mzML): 275 MS2 spectra, ~20 glycan peaks
EXAMPLE_RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'example_PGM_O-glycans.xlsx')
# Crash and bug reports go to the CandyCrunch project on Sentry (its DSN, from Settings > Client Keys: public by design, it can only submit reports);
# without one, or if sending fails, a report opens as a prefilled GitHub issue instead
REPORT_DSN = 'https://5ecf60f667f420d84bd6b3c8c4b437bd@o4512244953776128.ingest.de.sentry.io/4512244961837136'
ISSUES_URL = 'https://github.com/BojarLab/CandyCrunch/issues/new'
# The Windows and macOS apps are installed and updated by Velopack from the GitHub releases of this repository, which download only what changed
UPDATE_SOURCE = 'https://github.com/BojarLab/CandyCrunch'
# Where the Inno Setup installer of earlier CandyCrunch versions registered its installation, which the Velopack installation takes the place of
INNO_UNINSTALL_KEY = r'Software\Microsoft\Windows\CurrentVersion\Uninstall\{4E1A620D-4376-4048-8BAC-5FA02B8EE921}_is1'
# Runs that offer "Open with CandyCrunch" in Windows Explorer
RUN_EXTENSIONS = ('.raw', '.wiff', '.mzML', '.mzXML', '.mzdata', '.mgf')
# faulthandler writes native crashes and fatal Python errors of the window and the worker here; a process that ends cleanly removes its file
CRASH_FILE = os.path.join(tempfile.gettempdir(), 'CandyCrunch-crash-{}-{}.txt')
# faulthandler also logs the COM errors (0x8001....) that Windows and Qt raise and handle themselves (RPC_E_CANTCALLOUT_ININPUTSYNCCALL when a window
# opens); they are no crash, so a crash file holding only those belongs to a process that was ended, not one that crashed
COM_NOISE = re.compile(r'Windows fatal exception: code 0x8001[0-9a-f]{4}\n.*?(?=Windows fatal exception: |Fatal Python error: |\Z)', re.S)
# What the worker reports while wrap_inference(_batch) runs, keyed by the prediction.py function that starts each step
STAGES = {'load_spectra_filepath': 'Reading {}', 'condense_dataframe': 'Grouping spectra into chromatographic peaks',
          'assign_candidate_structures': 'Matching precursor compositions', 'assign_annotation_scores_pooled': 'Scoring fragment evidence',
          'get_topk': 'Predicting structures', 'assign_categories': 'Harmonizing isomer groups across files', 'augment_predictions': 'Adding biosynthetic and database candidates',
          'finalise_predictions': 'Quantifying and finalizing'}
# Share of a file's run time per step, measured on the test datasets with 2 CPU cores (model inference ~45%, fragment scoring ~40%, more for
# N-glycans); after each single-file run the app blends in the shares measured on this computer, so its time estimates adapt to the machine
STAGE_WEIGHTS = {'load_spectra_filepath': 0.06, 'condense_dataframe': 0.04, 'assign_candidate_structures': 0.01,
                 'assign_annotation_scores_pooled': 0.37, 'get_topk': 0.45, 'augment_predictions': 0.05,
                 'finalise_predictions': 0.02}
# Share of a batch's time spent on harmonizing, augmenting and finalizing after every file has been predicted
TAIL_WEIGHT = 0.06
# Per process: where progress goes and where each step starts within a file, read by the wrappers _install_progress puts around prediction.py
_PROGRESS = {}
INK, MUTED, LILAC, LILAC_LIGHT, WASH, CANDY = '#2a2133', '#857a90', '#8c5bb5', '#e6d9f1', '#f6f2f9', '#c8243f'
# The window's colors, light or dark (View > Dark mode); _set_theme puts the theme's into the names above, which HTML reads as it is written, and into
# THEME. The dark theme is built on candy's dark version (viscose's Palette.dark): its page is the base of tables and the page of charts and spectra
THEMES = {'light': {'ink': INK, 'muted': MUTED, 'lilac': LILAC, 'lilac_light': LILAC_LIGHT, 'wash': WASH, 'candy': CANDY, 'base': '#ffffff', 'alternate': '#fbf9fc',
                    'button': '#efe8f4', 'highlight': LILAC, 'link': '#7a3fa8', 'tip': '#ffffff', 'run': CANDY, 'run_hover': '#a91c34', 'run_disabled': '#e5b8c1',
                    'line': '#ddd0e8', 'line_soft': '#eee6f3', 'grid': '#f0e9f5', 'handle': '#e9e0f0', 'bar': '#d9c6ea', 'bar_ms1': '#f1e9f7'},
          'dark': {'ink': '#ebdff8', 'muted': '#ada1b8', 'lilac': '#c396ed', 'lilac_light': '#45365a', 'wash': '#1d1922', 'candy': '#fd8a8d', 'base': '#151219',
                   'alternate': '#1a161f', 'button': '#2b2532', 'highlight': '#7a4fa3', 'link': '#c396ed', 'tip': '#2b2532', 'run': CANDY, 'run_hover': '#a91c34',
                   'run_disabled': '#4a2630', 'line': '#3a3243', 'line_soft': '#2c2633', 'grid': '#2a2430', 'handle': '#2a2430', 'bar': '#634a85', 'bar_ms1': '#2b2334'}}
THEME = dict(THEMES['light'], name = 'light')
# How the app writes compositions in its tables, detail pane, copies, and exports (View > Compositions as; QSettings 'composition_format')
DISPLAY = {'composition': 'names'}
# Grays charts take beside their palette's colors, and their counterparts on a dark page (_gray)
DARK_GRAYS = {'#cccccc': '#4f4857', '#dddddd': '#3a3441', '#b8b0c0': '#6e6578'}
# glycowork's modules import each other in a cycle, so two threads importing them at once (the drawing, annotation, and taxonomy threads all
# start with an import) can hit Python's import deadlock detection, which killed the drawing thread or failed the first annotation
IMPORT_LOCK = threading.Lock()
# What's new dates its releases in English whatever the system's language (strftime's %B follows the locale Qt sets on Linux)
MONTHS = ('January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December')
# A combo box's list drops down below it with a scrollbar (combobox-popup 0): Fusion opened a long list as a popup as tall as the screen with the current item
# on the box, which put the first items above the screen's top edge with no scrollbar to reach them
STYLE = """
QComboBox {{ combobox-popup: 0; }}
QWidget#settings {{ background: {wash}; }}
QLabel[role="heading"] {{ font-weight: 600; color: {ink}; padding-top: 8px; }}
QLabel[role="hint"] {{ color: {muted}; }}
QLabel#title {{ font-size: 28pt; font-weight: 300; color: {lilac}; }}
QLabel#stage {{ font-size: 12pt; color: {ink}; }}
QPushButton#run {{ background: {run}; color: white; border: none; border-radius: 4px; padding: 8px 18px; font-weight: 600; }}
QPushButton#run:hover {{ background: {run_hover}; }}
QPushButton#run:disabled {{ background: {run_disabled}; }}
QPushButton#update {{ background: {run}; color: white; border: none; border-radius: 4px; padding: 3px 12px; margin: 1px 4px; font-weight: 600; }}
QPushButton#update:hover {{ background: {run_hover}; }}
QPushButton#update:disabled {{ background: {run_disabled}; color: {ink}; }}
QHeaderView::section {{ background: {wash}; border: none; border-bottom: 1px solid {line}; border-right: 1px solid {line_soft}; padding: 4px 6px; font-weight: 600; }}
QTableView {{ gridline-color: {grid}; selection-background-color: {lilac_light}; selection-color: {ink}; }}
QListWidget {{ selection-background-color: {lilac_light}; selection-color: {ink}; }}
QSplitter::handle {{ background: {handle}; }}
QTabWidget::pane {{ border-top: 1px solid {line}; }}
"""


def _saved_dark(store):
    """Whether the window is dark: as chosen last under View > Dark mode, else as the system is"""
    saved = store.value('theme')
    if saved in THEMES:
        return saved == 'dark'
    hints = QApplication.styleHints()
    return hasattr(hints, 'colorScheme') and hints.colorScheme() == Qt.ColorScheme.Dark


def _set_theme(app, dark):
    """Puts the light or dark theme into the app's palette and style sheet, and its colors into the names the window's HTML reads"""
    global INK, MUTED, LILAC, LILAC_LIGHT, WASH, CANDY
    THEME.clear()
    THEME.update(THEMES['dark' if dark else 'light'], name = 'dark' if dark else 'light')
    INK, MUTED, LILAC, LILAC_LIGHT, WASH, CANDY = (THEME[k] for k in ('ink', 'muted', 'lilac', 'lilac_light', 'wash', 'candy'))
    # The title bar and the system's dialogs follow (Qt 6.8 and later)
    if hasattr(app.styleHints(), 'setColorScheme'):
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark if dark else Qt.ColorScheme.Light)
    palette = QPalette()
    for role, key in ((QPalette.Window, 'wash'), (QPalette.Base, 'base'), (QPalette.AlternateBase, 'alternate'), (QPalette.Text, 'ink'), (QPalette.WindowText, 'ink'),
                      (QPalette.ButtonText, 'ink'), (QPalette.Button, 'button'), (QPalette.Highlight, 'highlight'), (QPalette.ToolTipBase, 'tip'),
                      (QPalette.ToolTipText, 'ink'), (QPalette.Link, 'link'), (QPalette.PlaceholderText, 'muted')):
        palette.setColor(role, QColor(THEME[key]))
    palette.setColor(QPalette.HighlightedText, QColor('#ffffff'))
    for role in (QPalette.ButtonText, QPalette.WindowText, QPalette.Text):
        palette.setColor(QPalette.Disabled, role, QColor(MUTED))
    app.setPalette(palette)
    app.setStyleSheet(STYLE.format(**THEME))


def _themed(palette):
    """A viscose palette's name in the window's theme: its dark version (name-dark) while the window is dark"""
    light = palette[:-5] if isinstance(palette, str) and palette.endswith('-dark') else palette
    return f'{light}-dark' if THEME['name'] == 'dark' and isinstance(light, str) else light


def _gray(ax, color):
    """A gray of the light page, or its counterpart where the axes are on a dark page"""
    return DARK_GRAYS[color] if ax.pal.is_dark else color


def _scrub(text):
    """Shortens paths in the user's home folder (which hold the user name) to ~, also as Qt writes them on Windows, with the backslashes doubled as in
    error messages (repr), and each of those as escaped in JSON"""
    home = os.path.expanduser('~')
    variants = {home, home.replace('\\', '/'), home.replace('\\', '\\\\')}
    for variant in sorted(variants | {json.dumps(v)[1:-1] for v in variants}, key = len, reverse = True):
        text = text.replace(variant, '~')
    return text


def _exception_values(error):
    """An exception and those it was raised from or during, oldest first, in Sentry's format; frames name the module and file, not the folder"""
    values, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        frames = [{'module': str(frame.f_globals.get('__name__', '?')), 'filename': os.path.basename(frame.f_code.co_filename), 'function': frame.f_code.co_name,
                   'lineno': lineno, 'context_line': linecache.getline(frame.f_code.co_filename, lineno).strip() or None,
                   'in_app': str(frame.f_globals.get('__name__', '')).startswith('candycrunch')} for frame, lineno in traceback.walk_tb(error.__traceback__)]
        values.insert(0, {'type': type(error).__qualname__, 'module': type(error).__module__, 'value': str(error), 'stacktrace': {'frames': frames}})
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return values


def _post_envelope(header, items):
    """Posts a Sentry envelope, its header and items as (item header, payload bytes); True if Sentry took it"""
    if not REPORT_DSN:
        return False
    dsn = urllib.parse.urlsplit(REPORT_DSN)
    prefix, project = dsn.path.rstrip('/').rsplit('/', 1)
    body = json.dumps(header).encode() + b''.join(b'\n' + json.dumps({**item, 'length': len(payload)}).encode() + b'\n' + payload for item, payload in items)
    request = urllib.request.Request(f'{dsn.scheme}://{dsn.netloc.rsplit("@", 1)[-1]}{prefix}/api/{project}/envelope/', data = body, headers = {
        'Content-Type': 'application/x-sentry-envelope', 'X-Sentry-Auth': f'Sentry sentry_version=7, sentry_client=candycrunch-app, sentry_key={dsn.username}'})
    try:
        # A report with the data around a peak can be a few MB, which takes a while on a slow connection
        with urllib.request.urlopen(request, timeout = max(20, len(body) / 50000)) as response:
            return response.status == 200
    except Exception:
        return False


def _send_report(event, files = None):
    """Posts a Sentry event (an error, or a bug report as type 'feedback') and attachments ({file name: text, or bytes for binary files}) as one envelope; True if Sentry took it"""
    items = [({'type': event.get('type', 'event')}, _scrub(json.dumps(event, default = str)).encode())]
    # Text is scrubbed of the home folder; bytes (the .cc of a misprediction's surroundings) go as they are
    items += [({'type': 'attachment', 'filename': name, 'content_type': 'application/octet-stream' if isinstance(data, bytes) else 'text/plain'},
               data if isinstance(data, bytes) else _scrub(data).encode()) for name, data in (files or {}).items() if data]
    return _post_envelope({'event_id': event['event_id'], 'sent_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, items)


def _send_session(update):
    """Release health on Sentry: one session update (release, start, status, error count; nothing about the user or their runs), stamped with the time
    and posted in a background thread, which is returned"""
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    thread = threading.Thread(target = _post_envelope, args = ({'sent_at': now}, [({'type': 'session'}, json.dumps({**update, 'timestamp': now}).encode())]), daemon = True)
    thread.start()
    return thread


def _version_key(version):
    """A version's numbers (1.0.2 of v1.0.2 or 1.0.2.dev3), to compare versions without the packaging package, which a pip install may lack"""
    found = re.match(r'\D*(\d+(?:\.\d+)*)', version or '')
    return tuple(int(n) for n in found.group(1).split('.')) if found else ()


def _release_notes(upto, after = None):
    """What's new: the notes of CandyCrunch's GitHub releases after version `after` up to `upto`, newest first, as Markdown with a heading and date per
    release; without `after` only upto's own, and '' while upto has no release. Raises OSError without network"""
    with urllib.request.urlopen('https://api.github.com/repos/BojarLab/CandyCrunch/releases?per_page=100', timeout = 10) as response:
        releases = sorted((r for r in json.load(response) if not r['draft'] and r['published_at']), key = lambda r: _version_key(r['tag_name']), reverse = True)
    top, notes = _version_key(upto), []
    for release in releases:
        version = _version_key(release['tag_name'])
        if version <= top and (version > _version_key(after) if after else version == top):
            year, month, day = map(int, release['published_at'][:10].split('-'))
            # A release's own headings (older notes have them) become bold lines under its heading
            body = re.sub(r'^#{1,6}[ \t]+(.+?)[ \t#]*$', r'**\1**', (release['body'] or '').replace('\r\n', '\n').strip(), flags = re.M)
            notes.append(f'### CandyCrunch {release["tag_name"].lstrip("v")}\n\n*{MONTHS[month - 1]} {day}, {year}*\n\n{body}')
    return '\n\n'.join(notes) if any(_version_key(r['tag_name']) == top for r in releases) else ''


def _load_model(path):
    """An imported CandyCrunch model: weights saved with their own vocabulary ({'state_dict': ..., 'glycans': [...]}, as the fine-tuning cell saves them)
    or bare weights for the built-in vocabulary; read with weights_only, so a model file from elsewhere cannot run code. Returns (model, glycans); without
    PyTorch (the built app) the model runs on ONNX Runtime"""
    from candycrunch.inference import CandyCrunchCNN, load_weights
    try:
        import torch
        from candycrunch.model import CandyCrunch_CNN2
    except ImportError:
        torch = None
    try:
        state = torch.load(path, map_location = 'cpu', weights_only = True) if torch is not None else load_weights(path)
    except Exception as error:
        raise ValueError(f'{os.path.basename(path)} is no PyTorch weights file, or holds code, which CandyCrunch does not load ({type(error).__name__})') from error
    if not isinstance(state, dict):
        raise ValueError(f'{os.path.basename(path)} holds no model weights')
    glycans = state.get('glycans')
    if glycans is None:
        with open(os.path.join(os.path.dirname(importlib.util.find_spec('candycrunch').origin), 'glycans.pkl'), 'rb') as file:
            glycans = pickle.load(file)
    try:
        # PyTorch with a GPU, else ONNX Runtime where it is installed, as the shipped model (prediction.default_model)
        if torch is not None and (torch.cuda.is_available() or importlib.util.find_spec('onnxruntime') is None):
            model = CandyCrunch_CNN2(2048, num_classes = len(glycans), input_precursor_dim = len(COMP_VECTOR_ORDER), **MODEL_KWARGS)
            model.load_state_dict({k.replace('module.', ''): v for k, v in state.get('state_dict', state).items()})
            return model.to('cuda:0' if torch.cuda.is_available() else 'cpu').eval(), list(glycans)
        model = CandyCrunchCNN(state.get('state_dict', state), top_k = MODEL_KWARGS['classifier_top_k'])
        # One empty input checks the weights against the architecture and the vocabulary
        n = model(np.zeros((1, 2, 2048), np.float32), np.zeros((1, len(COMP_VECTOR_ORDER)), np.float32), np.zeros(1, np.int64), np.zeros((1, 1), np.float32),
                  *[np.zeros(1, np.int64)] * 4).shape[1]
        if n != len(glycans):
            raise ValueError(f'it predicts {n}')
    except Exception as error:
        raise ValueError(f'{os.path.basename(path)} is no CandyCrunch model for {len(glycans)} structures: {" ".join(str(error).split())[:300]}') from error
    return model, list(glycans)


def _check_model(path):
    """Loads a model file in a process of its own (the window never imports torch): the number of structures it predicts, or why it cannot be used"""
    return len(_load_model(path)[1])


def _restore_arrow(data):
    """pyarrow's own unpickling of an array (pandas 3 text columns with pyarrow installed), checked: it takes a file's offsets and lengths as they are,
    so a crafted file could make pandas read outside the array's memory"""
    from pyarrow.lib import _restore_array
    array = _restore_array(data)
    array.validate(full = True)
    return array


# What saved results are made of, as pandas 2.2-3 and NumPy 1-2 pickle them with protocols 4 (Python 3.12) and 5 (3.14): frames, indexes, blocks,
# arrays, dtypes and scalars, and pandas 3 text columns (numpy- or pyarrow-backed)
SESSION_GLOBALS = {('builtins', 'slice'), ('builtins', 'bytearray'), ('numpy', 'dtype'), ('numpy', 'ndarray'),
                   ('numpy._core.multiarray', '_reconstruct'), ('numpy._core.multiarray', 'scalar'), ('numpy._core.numeric', '_frombuffer'),
                   ('numpy.core.multiarray', '_reconstruct'), ('numpy.core.multiarray', 'scalar'), ('numpy.core.numeric', '_frombuffer'),
                   ('pandas.core.frame', 'DataFrame'), ('pandas.core.indexes.base', 'Index'), ('pandas.core.indexes.range', 'RangeIndex'),
                   ('pandas', 'DataFrame'), ('pandas', 'Index'), ('pandas', 'RangeIndex'), ('pandas', 'StringDtype'),
                   ('pandas.core.indexes.base', '_new_Index'), ('pandas.core.internals.managers', 'BlockManager'),
                   ('pandas._libs.internals', '_unpickle_block'), ('pandas._libs.arrays', '__pyx_unpickle_NDArrayBacked'),
                   ('pandas.arrays', 'StringArray'), ('pandas.arrays', 'ArrowStringArray'), ('pyarrow.lib', 'type_for_alias'), ('pyarrow.lib', 'py_buffer')}


class _SessionUnpickler(pickle.Unpickler):
    """Reads saved results with nothing but SESSION_GLOBALS allowed (as weights_only does for models): pickle calls whatever a file names, so results
    from someone else naming anything else (os.system) would run code when opened by a double-click"""

    def find_class(self, module, name):
        if (module, name) == ('pyarrow.lib', '_restore_array'):
            return _restore_arrow
        if (module, name) not in SESSION_GLOBALS:
            raise pickle.UnpicklingError(f'it names {module}.{name}, which is no part of CandyCrunch results: a file like this could run code on this '
                                         'computer, so it was not opened')
        return super().find_class(module, name)


class _SessionPickler(pickle.Pickler):
    """Saves results with pandas 3's text columns in pandas' own string storage: pyarrow-backed ones (pandas 3 takes pyarrow wherever it is installed)
    would open only where pyarrow is installed too"""

    def reducer_override(self, obj):
        if isinstance(obj, pd.arrays.ArrowStringArray):
            return pd.array(obj.to_numpy(), dtype = pd.StringDtype('python', obj.dtype.na_value)).__reduce_ex__(pickle.DEFAULT_PROTOCOL)
        return NotImplemented


def _extract_peak_data(path, mz, charge, rt):
    """Runs in a process of its own (it imports the pipeline and reads the whole run again): the bytes of a .cc of a peak's surroundings for a
    misprediction report (extract_spectra with region: survey scans within REGION_RT min, the MS2/MS3 spectra of its ion at every charge state there)"""
    from candycrunch.prediction import extract_spectra
    with tempfile.TemporaryDirectory() as folder:
        with open(extract_spectra(path, os.path.join(folder, 'peak.cc'), 'cc', region = (mz, charge, rt)), 'rb') as file:
            return file.read()


def _worker_main(jobs, messages, warm_up = False):
    """Runs CandyCrunch in its own process: the window stays responsive, a run is canceled by ending the process, and the model loads once for all runs"""
    class Pipe(io.TextIOBase):
        def write(self, text):
            messages.put(('log', text))
            return len(text)
    sys.stdout = sys.stderr = Pipe()
    # If this process dies, the window reads the traceback of the native crash or fatal Python error from this file; only the failing thread's, as
    # faulthandler reads the other threads' frames while they run, which can crash the process itself
    with contextlib.suppress(OSError):
        faulthandler.enable(open(CRASH_FILE.format('worker', os.getpid()), 'w'), all_threads = False)
    try:
        import candycrunch.prediction as cp
    except Exception as error:
        messages.put(('fatal', (traceback.format_exc(), _exception_values(error))))
        return
    if warm_up and jobs.empty() and os.path.exists(EXAMPLE_RUN):
        # A silent run on the example does the lazy imports, cache filling and first model passes that would otherwise slow down the first real run
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                cp.wrap_inference(EXAMPLE_RUN, 'O')
        except Exception:
            pass
    messages.put(('ready', None))
    # Imported models, loaded once per worker
    parent, models = mp.parent_process(), {}
    while True:
        try:
            job = jobs.get(timeout = 1)
        except queue.Empty:
            if parent is not None and not parent.is_alive():
                return
            continue
        if job is None:
            return
        experiments, weights = job
        results, failures = [], []
        # Experiments one after the other, each with its own settings; only the runs of one experiment are harmonized into a feature table. One that fails
        # (a damaged file) is reported with the results of the others, which it used to take down with it
        for name, files, settings in experiments:
            try:
                _install_progress(messages, weights, len(files))
                kwargs = {k: v for k, v in settings.items() if k not in BATCH_KEYS + ('model_file', 'database_file')}
                if settings.get('model_file'):
                    if settings['model_file'] not in models:
                        models[settings['model_file']] = _load_model(settings['model_file'])
                    kwargs['model'], kwargs['glycans'] = models[settings['model_file']]
                if len(files) == 1:
                    # n_jobs processes score fragments and find supporting peaks, the pure-Python half of a run (the model already uses every core)
                    df, spectra = cp.wrap_inference(files[0], spectra = True, n_jobs = settings['n_jobs'], **kwargs)
                    tables, features = {run_labels(files)[0]: (df, spectra)}, None
                else:
                    features, tables = cp.wrap_inference_batch(files, spectra = True, **kwargs, **{k: settings[k] for k in BATCH_KEYS})
                # The results take the settings the run was processed with where its checks overrode those given (reducing end, glycan class, ...), which
                # the app annotates spectra and computes formulas with and reports name
                overrides = (df if len(files) == 1 else features).attrs.get('overrides', {})
                results.append({'name': name, 'files': files, 'settings': {**settings, **overrides}, 'tables': tables, 'features': features})
            except Exception as error:
                failures.append((name, traceback.format_exc(), _exception_values(error)))
        if results:
            messages.put(('result', {'experiments': results, 'finished': time.strftime('%Y-%m-%d %H:%M'), **({'failed': failures} if failures else {})}))
        else:
            messages.put(('error', failures[-1][1:]))


def _install_progress(messages, weights, n_files):
    """Wraps the prediction.py steps named in STAGES (wrap_inference looks them up as module globals at call time) and the loops inside the
    slow ones, in the worker and in wrap_inference_batch's pool processes, so that every process reports its step and how far through its file it is"""
    import candycrunch.prediction as cp
    # In a batch, augmenting and finalizing come after harmonization (the 'tail'), so a file's own share ends with the prediction
    order = [name for name in STAGE_WEIGHTS if n_files == 1 or name not in ('augment_predictions', 'finalise_predictions')]
    total = sum(weights[name] for name in order)
    _PROGRESS.update(messages = messages, weights = weights, n_files = n_files, key = None, stage = None, value = -1.0, time = 0.0, tail = 0,
                     done = 0, todo = 0, shares = {name: weights[name] / total for name in order},
                     starts = dict(zip(order, itertools.accumulate([0.0] + [weights[name] / total for name in order]))))
    if getattr(cp, '_progress_installed', False):
        return
    cp._progress_installed = True
    def report(value, force = False):
        p = _PROGRESS
        if force or value - p['value'] > 0.004 or time.time() - p['time'] > 0.5:
            p['value'], p['time'] = value, time.time()
            p['messages'].put(('progress', (p['key'], min(value, 1.0))))
    def advance(done):
        p = _PROGRESS
        p['done'] += done
        if p['todo'] and p['stage'] in p['shares'] and p['key'] != 'tail':
            report(p['starts'][p['stage']] + p['shares'][p['stage']] * min(p['done'] / p['todo'], 1.0))
    class Counted:
        """get_topk's model, counting batches (get_topk makes its own batches from a plain loader, so wrapping the loader would not see them)"""
        def __init__(self, model):
            self.model = model
        def __call__(self, *inputs, **kwargs):
            out = self.model(*inputs, **kwargs)
            advance(1)
            return out

        def __getattr__(self, name):
            # The model's other attributes (encode, and onnx, by which get_topk tells an ONNX model)
            return getattr(self.model, name)

    def staged(func, name):
        def run(*args, **kwargs):
            p = _PROGRESS
            if p['stage'] == 'get_topk' and name in ('assign_candidate_structures', 'assign_annotation_scores_pooled'):
                # After the prediction, wrap_inference matches and scores the run's structures at other reducing ends: part of that step, not a new one
                return func(*args, **kwargs)
            p['messages'].put(('stage', (name, STAGES[name].format(os.path.basename(str(args[0]))) if '{}' in STAGES[name] else STAGES[name])))
            if name == 'load_spectra_filepath' and p['key'] != 'tail':
                p['key'], p['value'] = os.path.normcase(os.path.abspath(str(args[0]))), -1.0
            elif name == 'assign_categories':
                p['key'], p['value'] = 'tail', -1.0
            p['stage'], p['done'], p['todo'] = name, 0, 0
            if p['key'] == 'tail':
                # Harmonization, then augmenting and finalizing every file
                report(p['tail'] / (1 + 2 * p['n_files']), True)
                p['tail'] += 1
            elif name in p['starts']:
                report(p['starts'][name], True)
            if name == 'assign_annotation_scores_pooled':
                p['todo'] = args[0]['candidate_structure'].nunique()
            elif name == 'get_topk':
                p['todo'] = len(args[0])
                args = (args[0], Counted(args[1])) + args[2:]
            return func(*args, **kwargs)
        return run
    for name in STAGES:
        setattr(cp, name, staged(getattr(cp, name), name))
    real_jobs = cp.run_jobs

    def run_jobs(jobs, n_jobs = 1):
        """run_jobs, counting the CandyCrumbs calls of fragment scoring; the step's todo counts candidate structures, i.e., MS2 calls (the extra calls
        for MS3 spectra are not counted). Wrapping CandyCrumbs itself would send an unpicklable function to the n_jobs processes, so with them the
        calls go out in chunks"""
        if _PROGRESS['stage'] != 'assign_annotation_scores_pooled':
            return real_jobs(jobs, n_jobs)
        results, size = [], 1 if n_jobs <= 1 else 16 * n_jobs
        for start in range(0, len(jobs), size):
            results += real_jobs(jobs[start:start + size], n_jobs)
            advance(sum(job[2].get('ms3_precursor') is None for job in jobs[start:start + size]))
        return results

    cp.run_jobs = run_jobs
    real_read_mzml = cp.read_mzml
    def read_mzml(filepath, *args, **kwargs):
        """read_mzml, counting spectra against the count in the mzML header"""
        with open(filepath, 'rb') as f:
            count = re.search(rb'<spectrumList[^>]*\scount="(\d+)"', f.read(1 << 20))
        _PROGRESS['todo'] = int(count.group(1)) if count else 0
        for n, spectrum in enumerate(real_read_mzml(filepath, *args, **kwargs), 1):
            yield spectrum
            if n % 100 == 0:
                advance(100)
    cp.read_mzml = read_mzml
    def pool(max_workers = None, initializer = None, initargs = ()):
        # Spawned on every platform; each pool process installs the same wrappers and reports through the same queue
        p = _PROGRESS
        return ProcessPoolExecutor(max_workers = max_workers, mp_context = mp.get_context('spawn'), initializer = _pool_initializer,
                                   initargs = (p['messages'], p['weights'], p['n_files'], initializer, initargs))
    cp.ProcessPoolExecutor = pool


def _pool_initializer(messages, weights, n_files, initializer, initargs):
    if initializer is not None:
        initializer(*initargs)
    _install_progress(messages, weights, n_files)
    # Cancel and quit end the worker; without this its pool processes would finish their file unseen and then wait forever
    parent = mp.parent_process()
    threading.Thread(target = lambda: (parent.join(), os._exit(1)), daemon = True).start()


def _run_folder(path):
    """The Bruker or Agilent .d or Waters .raw folder that path is or lies in (analysis.tdf, AcqData, _FUNC001.DAT), or the folder of the MALDI-TOF spectrum
    (Bruker flex) whose fid or acqus file path is, else None"""
    path = os.path.normpath(path)
    if os.path.basename(path).lower() in ('fid', 'acqus') and os.path.isfile(path):
        return os.path.dirname(path)
    return next((p for p in (path, os.path.dirname(path), os.path.dirname(os.path.dirname(path))) if p.lower().endswith(('.d', '.raw')) and os.path.isdir(p)), None)


def run_paths(paths, suffixes = SPECTRA_SUFFIXES):
    """The runs that files and folders dropped or chosen in an app stand for, as absolute paths in their order: a file or folder inside a .d or Waters .raw folder
    (analysis.tdf, AcqData) is that run, any other folder adds the runs it holds (not the ._ files of metadata macOS writes beside every file it copies to a drive
    or share), a run given in several files is taken once (its .cc, else its vendor file rather than a copy converted from it), and only files ending in suffixes
    are kept; with .t2d among suffixes, a folder's .t2d files are runs too, and a folder without runs that holds MALDI-TOF spectra (Bruker flex, a fid up to five
    folders below it, among the first 100 folders of each level) is one run; MaillardMorsels' app adds its runs with it too"""
    runs, maldi = [], '.t2d' in suffixes
    for path in one_file_per_run([_run_folder(p) or p for p in map(os.path.normpath, paths)]):
        folder = os.path.isdir(path) and not path.lower().endswith(('.d', '.raw'))
        found = [os.path.join(path, x) for x in sorted(os.listdir(path)) if x.lower().endswith(SPECTRA_SUFFIXES + ('.t2d',) * maldi) and not x.startswith('._')] if folder else [path]
        # (every folder five levels down took 20 s of a home folder added by mistake, in the window's thread)
        level = [path] if maldi and folder and not found else []
        for _ in range(6):
            if any(os.path.isfile(os.path.join(x, 'fid')) for x in level):
                runs.append(os.path.abspath(path))
                break
            level = list(itertools.islice((os.path.normpath(inner) for x in level for inner in glob.iglob(os.path.join(glob.escape(x), '*', ''))), 100))
        runs += [os.path.abspath(file) for file in one_file_per_run(found) if file.lower().endswith(suffixes)]
    return list(dict.fromkeys(runs))


def choose_runs(parent, title, folder, name_filter):
    """A file dialog for runs that also takes .d and Waters .raw runs, which are folders a file dialog opens instead of choosing: opening one (or a folder in it)
    chooses it and the run folders selected with it. It opens beside a run folder it is given; returns the paths chosen and whether they are run folders the
    dialog was opened into (of several folders selected, Windows opens the first and tells of no other); MaillardMorsels' app adds its runs with it too"""
    folder = os.path.dirname(run) if (run := _run_folder(folder)) else folder
    dialog = QFileDialog(parent, title, folder, name_filter)
    dialog.setFileMode(QFileDialog.ExistingFiles)
    runs = []

    def open_run(entered):
        if not runs and (run := _run_folder(entered)):
            runs.extend(dict.fromkeys([run] + [r for r in map(_run_folder, dialog.selectedFiles()) if r]))
            QTimer.singleShot(0, dialog.reject)

    dialog.directoryEntered.connect(open_run)
    chosen = dialog.exec()
    return (runs, True) if runs else (dialog.selectedFiles() if chosen else [], False)


def _detect_run(path, results):
    """Runs in a process of its own, as reading a large file takes seconds: what a run's file says about its settings, as the pipeline reads it (ion mode, MS2
    analyzer, how many MS2 spectra carry each precursor charge, and how many MS2 spectra there are), and what its name says (NAME_HINTS); puts (path, found,
    charges, number of MS2 spectra) on results"""
    # (a gzipped .mzML, .mzXML or .mgf is read as it is unpacked)
    gz = path.lower().endswith('.gz')
    found, charges, n_ms2, ext = {}, {}, 0, os.path.splitext(os.path.normpath(path)[:-3] if gz else os.path.normpath(path))[1].lower()
    try:
        if ext in ('.mzml', '.mzxml', '.mzdata', '.xml', '.mgf'):
            # Only tags and their attributes are read, never the binary data, in chunks cut after a tag (mgf: a line); the first chunk holds the instruments
            mode_re, filter_re, charge_re, ms2_re = [re.compile(x) if x else None for x in {
                '.mzml': (rb'"MS:10001(29|30)"', rb'"MS:1000512"[^>]*?value="(ITMS|FTMS)[^"]* ms2 ', rb'"MS:1000041"[^>]*?value="(\d+)"', rb'"MS:1000511"[^>]*?value="2"'),
                '.mzxml': (rb'polarity="([+-])"', rb'filterLine="(ITMS|FTMS)[^"]* ms2 ', rb'precursorCharge="(\d+)"', rb'msLevel="2"'),
                '.mzdata': (rb'name="Polarity" value="(Positive|Negative)', None, rb'name="ChargeState" value="(\d+)"', rb'<spectrumInstrument msLevel="2"'),
                '.mgf': (rb'(?m)^(?:CHARGE=\d+|TITLE=.*\.d, MS/MS of [\d.]+ \d+)([+-])', None, rb'(?m)^CHARGE=(\d+)', rb'(?m)^BEGIN IONS')}['.mzdata' if ext == '.xml' else ext]]
            cut, tail, header = b'\n' if ext == '.mgf' else b'>', b'', None
            with (gzip.open if gz else open)(path, 'rb') as file:
                while True:
                    chunk = file.read(1 << 24)
                    text = tail + chunk
                    end = text.rfind(cut) + 1 if chunk else len(text)
                    text, tail, header = text[:end], text[end:], text if header is None else header
                    if 'mode' not in found and (match := mode_re.search(text)):
                        found['mode'] = {b'29': 'negative', b'30': 'positive', b'-': 'negative', b'+': 'positive', b'Negative': 'negative', b'Positive': 'positive'}[match.group(1)]
                    if 'trap' not in found and filter_re and (match := filter_re.search(text)):
                        found['trap'] = {b'ITMS': 'linear', b'FTMS': 'orbitrap'}[match.group(1)]
                    for z in charge_re.findall(text):
                        charges[int(z)] = charges.get(int(z), 0) + 1
                    n_ms2 += len(ms2_re.findall(text))
                    if not chunk:
                        break
            # Without a Thermo filter string, the analyzer (or Bruker amaZon model) of the instrument configuration
            if 'trap' not in found and ext == '.mzml':
                found['trap'] = next((t for a, t in ANALYZER_TRAPS.items() if a.encode() in header), None)
            elif 'trap' not in found and ext == '.mzxml':
                instrument = b' '.join(re.findall(rb'<(?:msModel|msMassAnalyzer)[^>]*value="([^"]*)"', header)).decode(errors = 'replace').lower()
                found['trap'] = next((t for a, t in MZXML_ANALYZER_TRAPS.items() if a in instrument), None)
            elif 'trap' not in found and ext in ('.mzdata', '.xml'):
                # The analyzer terms of an mzData file, their names and values in lower-case letters only, as the loader reads them
                analyzers = re.sub(rb'[^a-z]', b'', b''.join(re.findall(rb'(?:name|value)="([^"]*)"', b''.join(re.findall(rb'(?s)<analyzer>(.*?)</analyzer>', header)))).lower()).decode()
                found['trap'] = next((t for a, t in MZDATA_ANALYZER_TRAPS.items() if a in analyzers), None)
            elif 'trap' not in found and ext == '.mgf' and (b'NativeID:"scanId=' in header or b'.d, MS/MS of ' in header):
                # Agilent MassHunter native IDs (in msconvert's titles) or its own export's titles: a Q-TOF, read as TOF by the loader
                found['trap'] = 'other'
        elif ext == '.xlsx':
            # Files written by extract_spectra carry the ion mode and analyzer of their raw file
            df = pd.read_excel(path, usecols = lambda c: c in ('mode', 'trap', 'precursor_charge'))
            found.update({k: df[k].dropna().iloc[0] for k in ('mode', 'trap') if k in df.columns and df[k].notna().any()})
            charges = {int(z): int(n) for z, n in df['precursor_charge'].dropna().abs().value_counts().items()} if 'precursor_charge' in df.columns else {}
            n_ms2 = len(df)
        elif ext == '.cc':
            # extract_spectra's binary files carry the ion mode and analyzer in their JSON header, and precursor charges as a column of byte planes
            with np.load(path) as f:
                meta, n_ms2 = json.loads(f['meta'].tobytes()), f['peak_n'].shape[-1]
                found.update(mode = meta['attrs'].get('detected_mode'), trap = meta['attrs'].get('detected_trap'))
                key = f"col{meta['columns'].index('precursor_charge')}" if 'precursor_charge' in meta['columns'] else None
                if key in f.files:
                    z = np.abs(np.ascontiguousarray(f[key].T).view(meta['dtypes'][key]).ravel().astype(float))
                    charges = {int(c): int(k) for c, k in zip(*np.unique(z[~np.isnan(z)], return_counts = True))}
        elif ext == '.raw' and os.path.isdir(path):
            from candycrunch.utils import read_waters
            # A Waters .raw folder: its MS/MS scans with a DDA set mass, from the scan index and statistics; MassLynx stores no charge states
            ms2 = [s for s in read_waters(path, peaks = False) if s['precursor']]
            n_ms2 = len(ms2)
            found.update(mode = ('negative' if ms2[0]['polarity'] == '-' else 'positive') if ms2 else None, trap = 'other')
        elif ext == '.raw':
            from candycrunch.utils import read_raw_scan_table
            table = read_raw_scan_table(path)
            ms2 = [i for i, level in enumerate(table['ms_level']) if level == 2]
            n_ms2 = len(ms2)
            if ms2:
                found.update(mode = {'-': 'negative', '+': 'positive'}.get(table['polarity'][ms2[0]]), trap = {'ITMS': 'linear', 'FTMS': 'orbitrap'}.get(table['analyzer'][ms2[0]]))
            for i in ms2:
                if table['charge'][i]:
                    charges[int(table['charge'][i])] = charges.get(int(table['charge'][i]), 0) + 1
        elif ext == '.d' and os.path.exists(os.path.join(path, 'analysis.tdf')):
            import pathlib
            import sqlite3
            db = sqlite3.connect(pathlib.Path(path, 'analysis.tdf').resolve().as_uri() + '?mode=ro', uri = True)
            try:
                polarity = db.execute('SELECT Polarity FROM Frames WHERE Polarity IS NOT NULL LIMIT 1').fetchone()
                # (without PASEF, FrameMsMsInfo lists the precursor of each MS2 frame)
                for table, charge in (('Precursors', 'Charge'), ('FrameMsMsInfo', 'PrecursorCharge')):
                    if not n_ms2 and db.execute('SELECT 1 FROM sqlite_master WHERE name = ?', (table,)).fetchone():
                        charges = dict(db.execute(f'SELECT {charge}, COUNT(*) FROM {table} WHERE {charge} > 0 GROUP BY {charge}').fetchall())
                        n_ms2 = db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
            finally:
                db.close()
            found.update(mode = {'+': 'positive', '-': 'negative'}.get(polarity[0] if polarity else None), trap = 'other')
        elif ext == '.wiff':
            from candycrunch.utils import read_compound_file
            # SCIEX IDA: per cycle and dependent scan a 32-byte slot whose float64 m/z is 0 where no precursor was chosen; no charge states, and the ion
            # mode is not decoded
            dde = read_compound_file(path).get('SampleSubtree/Sample1/DDERealTimeData', b'')
            n_ms2 = int((np.frombuffer(dde[32:len(dde) - (len(dde) - 32) % 32], '<f8')[::4] > 0).sum()) if len(dde) > 32 else 0
            found.update(trap = 'other')
        elif ext == '.d' and (os.path.exists(os.path.join(path, 'analysis.baf')) or os.path.exists(os.path.join(path, 'analysis.tsf'))):
            from candycrunch.utils import read_baf, read_tsf
            # Bruker Q-TOF runs and timsTOF runs without ion mobility: their MS/MS headers
            ms2 = [s for s in (read_baf if os.path.exists(os.path.join(path, 'analysis.baf')) else read_tsf)(path, peaks = False) if s['ms_level'] == 2 and s['precursor']]
            for s in ms2:
                if s['precursor']['charge']:
                    charges[s['precursor']['charge']] = charges.get(s['precursor']['charge'], 0) + 1
            n_ms2 = len(ms2)
            found.update(mode = ('negative' if ms2[0]['polarity'] == '-' else 'positive') if ms2 else None, trap = 'other')
        elif ext == '.d' and os.path.exists(os.path.join(path, 'AcqData', 'MSScan.bin')):
            from candycrunch.utils import read_masshunter_scans
            scans = read_masshunter_scans(path)
            ms2 = scans[scans['level'] == 2]
            charges, n_ms2 = {int(z): int(k) for z, k in zip(*np.unique(ms2['charge'][ms2['charge'] > 0], return_counts = True))}, len(ms2)
            found.update(mode = ('negative' if scans['polarity'][0] == 1 else 'positive') if len(scans) else None, trap = 'other')
        elif ext in MALDI_SUFFIXES or ext not in ('.d', '.raw') and os.path.isdir(path):
            # MALDI-TOF spectra, whose ion mode only a flex folder states (not the .d folder of an ion trap, which none of the above reads)
            acqus = next(glob.iglob(os.path.join(glob.escape(path), '**', 'acqus'), recursive = True), None)
            polarity = re.search(rb'##\$POLARI= *([01])', open(acqus, 'rb').read()) if acqus else None
            found.update(mode = {b'1': 'positive', b'0': 'negative'}[polarity.group(1)] if polarity else None, trap = 'other', lc = 'infusion')
        if ext in ('.mzml', '.mzxml') and not gz:
            from candycrunch.utils import untimed_export
            # (an export of MALDI-TOF spectra has no time axis)
            if untimed_export(path):
                found.update(trap = 'other', lc = 'infusion')
    except Exception:
        # An unreadable file is reported when it is run; here it only tells nothing
        pass
    name = os.path.basename(os.path.normpath(path)).lower()
    for key, choices in NAME_HINTS.items():
        named = [value for value, pattern in choices.items() if re.search(rf'(?<![a-z0-9])(?:{pattern})(?![a-z])', name)]
        if len(named) == 1:
            found[key] = named[0]
    results.put((path, {k: v for k, v in found.items() if v is not None}, charges, n_ms2))


class InferenceRunner(QObject):
    """Owns the worker process and relays its messages as signals"""
    ready, stage, progress, log, finished, failed = Signal(), Signal(object), Signal(object), Signal(str), Signal(object), Signal(str)

    def __init__(self):
        super().__init__()
        self.context, self.busy, self.dead, self.warm_up, self.report = mp.get_context('spawn'), False, False, True, None
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.poll)
        self.start()

    def start(self):
        # Not a daemon: wrap_inference_batch(n_jobs > 1) starts processes of its own, which daemons may not
        self.jobs, self.messages = self.context.Queue(), self.context.Queue()
        self.process = self.context.Process(target = _worker_main, args = (self.jobs, self.messages, self.warm_up), name = 'CandyCrunch worker')
        self.process.start()
        # Only the first worker warms up: after Cancel or a crash, the user is waiting to run again
        self.warm_up = False
        self.timer.start()

    def submit(self, experiments, weights):
        """experiments: (name, files, settings) per experiment"""
        self.busy = True
        self.jobs.put((experiments, weights))

    def cancel(self):
        self.process.terminate()
        self.process.join(5)
        self.forget()
        self.busy = False
        self.start()

    def shutdown(self):
        self.timer.stop()
        if self.process.is_alive():
            self.jobs.put(None)
            self.process.join(1.5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(1)
        self.forget()

    def forget(self):
        """Removes the crash file of a worker that has ended"""
        with contextlib.suppress(OSError):
            os.remove(CRASH_FILE.format('worker', self.process.pid))

    def poll(self):
        while True:
            try:
                kind, content = self.messages.get_nowait()
            except (queue.Empty, EOFError, OSError):
                break
            if kind == 'ready':
                self.ready.emit()
            elif kind == 'stage':
                self.stage.emit(content)
            elif kind == 'progress':
                self.progress.emit(content)
            elif kind == 'log':
                self.log.emit(content)
            elif kind == 'result':
                self.busy = False
                self.finished.emit(content)
            elif kind in ('error', 'fatal'):
                (text, values), self.busy, self.dead = content, False, kind == 'fatal'
                self.report = {'values': values}
                self.failed.emit(text)
        if not self.process.is_alive() and not self.dead:
            self.timer.stop()
            if self.busy:
                self.busy = False
                try:
                    with open(CRASH_FILE.format('worker', self.process.pid), encoding = 'utf-8', errors = 'replace') as file:
                        dump = COM_NOISE.sub('', file.read())[-100000:]
                except OSError:
                    dump = ''
                self.report = {'files': {'worker_crash.txt': f'Exit code {self.process.exitcode}\n{dump}'}}
                self.failed.emit('The prediction process stopped unexpectedly, most likely because it ran out of memory. Close other programs or lower Parallel processes, then run again.')
            self.forget()
            self.start()


class GlycanImages(QObject):
    """SNFG drawings from GlycoDraw, rendered in a background thread and cached: compact ones for tables and lists, ones with linkages for the detail view"""
    ready = Signal(object)

    def __init__(self):
        super().__init__()
        # A cache per theme (set_dark), as drawings on the dark page are GlycoDraw's die-cut stickers
        self.caches, self.dark = {False: {}, True: {}}, THEME['name'] == 'dark'
        self.images, self.pending, self.requests, self.order, self.large = self.caches[self.dark], set(), queue.PriorityQueue(), itertools.count(), []
        threading.Thread(target = self.render_loop, daemon = True).start()

    def set_dark(self, dark):
        """Gives the drawings of the light or the dark theme from now on; those of the other stay cached"""
        self.dark, self.images = dark, self.caches[dark]

    def get(self, glycan, compact = True, urgent = False, highlight = None):
        """Returns the QImage (null if GlycoDraw cannot draw it), or None while it is still being rendered; highlight: (residue indices to keep in full
        color while the rest is faded, index of the residue whose linkage to mark), e.g., the fragment of a supporting peak and its cleaved bond"""
        if not isinstance(glycan, str) or not glycan:
            return QImage()
        key = (glycan, compact) + ((highlight,) if highlight else ())
        # One lookup, as the drawing thread may evict the key between a membership test and the read
        image = self.images.get(key)
        if image is not None:
            return image
        if (self.dark, key) not in self.pending or urgent:
            self.pending.add((self.dark, key))
            self.requests.put((0 if urgent else 1, next(self.order), (self.dark, key)))
        return None

    def render_loop(self):
        try:
            with IMPORT_LOCK:
                from glycowork.motif.draw import GlycoDraw
                from glycorender.render import convert_svg_to_png
        except ImportError:
            # Without the drawing stack every structure is shown as text
            GlycoDraw = convert_svg_to_png = None
        while True:
            dark, key = self.requests.get()[2]
            if key in self.caches[dark]:
                continue
            try:
                # A hover highlight fades everything but the fragment and marks the cleaved bond in red, on the plain drawing's canvas, so nothing moves
                highlight = {'highlight_residues': list(key[2][0]), 'highlight_linkages': [key[2][1]] if key[2][1] is not None else None} if len(key) > 2 else {}
                # Compact drawings are shown at up to 0.4 px per SVG unit (tables, candidate lists), so 0.8 stays sharp on 2x screens at a sixth of the memory
                # glycorender cuts a sticker out as it renders; GlycoDraw leaves the cut its room
                sticker = {'sticker': True} if dark else {}
                image = QImage.fromData(convert_svg_to_png(GlycoDraw(key[0], compact = key[1], suppress = True, **highlight, **sticker).as_svg(), None, return_bytes = True,
                                                           scale = 0.8 if key[1] else 2, **sticker))
            except Exception:
                image = QImage()
            self.caches[dark][key] = image
            if len(key) > 2 or not key[1]:
                # Drawings with linkages (detail view, previews, hover highlights) take 1.5 MB on average and up to 4 MB, so only the newest 60 are kept:
                # all of them held 360 MB once every peak of five runs had been looked at
                self.large.append((dark, key))
                if len(self.large) > 60:
                    old = self.large.pop(0)
                    self.caches[old[0]].pop(old[1], None)
                    self.pending.discard(old)
            if dark != self.dark:
                continue
            try:
                self.ready.emit(key)
            except RuntimeError:
                # Deleted while this drew (a closed results view, a test ending): nobody waits for drawings any more
                return


def _neu5ac_readings(support, ion_trap):
    """The linkage of a lone Neu5Ac, read from how intense [M-H-Neu5Ac]- is (ion-trap CID only): no colors of its own, a peak that reads a2-3 gets the
    lilac marker if the structure says a2-3 and the red one if it says a2-6; a reading of a2-6 is a missing peak, so it is only listed. Gives the readings and their text, by residue"""
    read = {id(e): e['linkage'] for e in support['residues'] if e.get('linkage') and ion_trap}
    linkage = {k: f'{v[0]:.2f} ' * (v[2] == 'a2-3') + f'[M-H-Neu5Ac]<sup>-</sup> at {v[1]:.0%} of the base peak: {v[2]}' for k, v in read.items()}
    return read, linkage


def _support_markers(ax, structure, support, ion_trap):
    """Marks the peaks that support a residue's placement (lilac) or fit another placement instead (red); gives the (target, what hovering it shows) of each set"""
    from candycrunch.analysis import domon_costello_to_html, glycan_to_glycangraph
    read, linkage = _neu5ac_readings(support, ion_trap)
    # Each marker carries what hovering it shows: the supported residues' fragment and cleaved bond in the drawing (lilac) and a tooltip naming
    # the fragment; added once per cached figure
    points, markers = {'support': {}, 'against': {}}, []
    for e in support['residues']:
        for s in e['support']:
            points['support'].setdefault(s[0], [s[1], (structure, s[5], s[6]), f'{s[0]:.2f}: {domon_costello_to_html(list(s[2]))} = {s[3]}<br>rules out'])[2] += f'<br>{", ".join(s[4])}'
        for a in e['against']:
            points['against'].setdefault(a[0], [a[1], None, f'{a[0]:.2f}: {domon_costello_to_html(list(a[2]))} = {a[3]}<br>fits'])[2] += f'<br>{a[4]}'
    for e in support['residues']:
        if id(e) in read and read[id(e)][2] == 'a2-3':
            residues = range(len(glycan_to_glycangraph(structure)) // 2 + 1)
            points['support' if read[id(e)][3] else 'against'].setdefault(read[id(e)][0], [read[id(e)][1], (structure, tuple(i for i in residues if i != e['residue']), e['residue']), f'{linkage[id(e)]}<br>15% or more reads a2-3 (ion-trap CID)'])
    for color, side in (('a1', 'support'), ('b1', 'against')):
        if points[side]:
            xs, ys = list(points[side]), [v[0] * 100 + 3 for v in points[side].values()]
            ax.scatter(xs, ys, marker = 'v', s = 45, color = color, edge = ('paper', 0.6), z = 7)
            markers.append((Target(ax, xs, ys), [(*v[1:], None) for v in points[side].values()]))
    return markers


def _spectrum_axes(figure, cartoons, peptide = False, mirror = False, title = True):
    """Axes for plot_annotated_spectrum, with margins in inches; with cartoons, the title sits at 1.4 axes heights above the bottom, so the axes top leaves room for it.
    A glycopeptide's peptide ladder gets a band of its own above them, as plot_annotated_spectrum lays out a figure of its own (inset, it covered the tallest peaks).
    With a mirror the axes hold two spectra, so the cartoons get a band of the 0.8 inch they take rather than 0.4 axes heights. title: whether the spectrum gets one.
    Gives (axes, ladder axes or None)"""
    width, height = figure.width / 72, figure.height / 72
    room = 1 - (0.95 if title else 0.67) / height
    ladder = 0.22 * room if peptide else 0
    left = room - ladder - (0.04 if peptide else 0)
    ax = figure.add_axes([0.65 / width, 0.55 / height, 1 - 0.85 / width, (left - 0.8 / height if mirror else left / 1.4) if cartoons else left])
    return ax, figure.add_axes([0.65 / width, 0.55 / height + room - ladder, 1 - 0.85 / width, ladder]) if peptide else None


def _annotation_step(kind, request):
    """One step of a spectrum's annotation: 'hits', CandyCrumbs of the deisotoped spectrum; 'mirror', that of the mirrored spectrum; 'support', the
    supporting_ions of the structure; 'draw', plot_annotated_spectrum with those, as (figure, index of its spectrum's axes, None). Runs in the annotation
    process (_annotation_main), else in the panel's thread"""
    with IMPORT_LOCK:
        from candycrunch.analysis import plot_annotated_spectrum, supporting_ions, resolve_spectrum_input, spectrum_hits
        # the fragment glyphs import these themselves
        import glycowork.motif.draw, glycorender.render
    glycopeptide = bool(resolve_spectrum_input(request['structure'])[0])
    if kind == 'draw':
        figure = vc.Figure(*request['figsize'], request['palette'])
        # A pane under 300 px high shows no title: it names the structure, as what is beside the spectrum does, and a long one ran over the fragment cartoons
        titled = request['figsize'][1] >= 3
        ax, ladder = _spectrum_axes(figure, request['cartoons'], glycopeptide, request['mirror'] is not None, titled)
        _, ax = plot_annotated_spectrum(request['structure'], request['mzs'], request['intensities'], mass_threshold = request['tolerance'], charge = request['charge'],
                                        mass_tag = request['mass_tag'], sample_prep = request['sample_prep'], ax = ax, ladder_ax = ladder, draw_glycans = request['cartoons'],
                                        hit_dict = request['hit_dict'], diagnostic = request['diagnostic'], cartoons = request['toggles'], label_fontsize = 7,
                                        mirror = request['mirror'], title = None if titled else '', **request['kwargs'])
        # Save image… draws the spectrum again with the same diagnostic peaks and mirror
        figure.diagnostic, figure.mirror = request['diagnostic'], request['mirror']
        return figure, figure.axes.index(ax), None
    if kind == 'support':
        try:
            return supporting_ions(request['structure'], dict(zip(request['mzs'], request['intensities'])), charge = request['charge'], candidates = request['candidates'],
                                   mass_tag = request['mass_tag'], sample_prep = request['sample_prep'], sialic_derivatization = request['kwargs'].get('sialic_derivatization'))
        except Exception:
            return {'residues': [], 'candidates': []}
    # The mirrored spectrum (e.g., the EThcD scan an HCD scan triggered) is annotated as the spectrum is, deisotoped, at its own tolerance and with its own settings;
    # each peak's other candidate fragments within tolerance follow the one drawn, for the fragment table
    spectrum = request['mirror'] if kind == 'mirror' else request
    return spectrum_hits(request['structure'], dict(zip(spectrum['mzs'], spectrum['intensities'])), spectrum['charge'], spectrum['tolerance'],
                         mass_threshold_ppm = spectrum['ppm'], mass_tag = request['mass_tag'], sample_prep = request['sample_prep'], alternatives = 4,
                         **(request['kwargs'] | (spectrum['kwargs'] if kind == 'mirror' else {})))


def _viscose_warp(scale, inverse):
    return vc.axes.WARPS[scale][inverse]


class _FigurePickler(pickle.Pickler):
    """Pickles what the annotation process returns, figures included, whose axes keep their scale's functions from viscose's WARPS"""

    def reducer_override(self, obj):
        for scale, pair in vc.axes.WARPS.items():
            for inverse, function in enumerate(pair):
                if obj is function:
                    return _viscose_warp, (scale, inverse)
        return NotImplemented


def _annotation_main(connection):
    """The annotation process: the steps of every spectrum panel's annotations, received as (kind, request) and answered, pickled, with ('ok', result),
    ('error', exception), or ('local', None) for a result that does not pickle. In the window's process their pure Python held the GIL, which each of the
    hundreds of calls from Qt into Python that a step through a table makes (data(), delegates, signals) waited for: a step took 150-230 ms beside an
    annotation, up to 3 s"""
    # Ends with the window, also where the window is killed while an annotation runs
    parent = mp.parent_process()
    threading.Thread(target = lambda: (parent.join(), os._exit(1)), daemon = True).start()
    # The imports and caches of a first annotation, done while the window starts rather than at its first spectrum
    with contextlib.suppress(Exception):
        _annotation_step('hits', {'structure': 'Gal(b1-4)Glc', 'mzs': [161.05, 179.06, 341.11], 'intensities': [1.0, 1.0, 1.0], 'charge': -1, 'mass_tag': None,
                                  'sample_prep': 'underivatized', 'tolerance': 0.5, 'ppm': None, 'kwargs': {}})
    # A palette given as an object is used as one object for all its figures, as in the window's process, where viscose keeps what it works out for a
    # palette by the object
    palettes = {}
    while True:
        try:
            kind, request = connection.recv()
        except (EOFError, OSError):
            return
        try:
            if kind == 'draw':
                palette, named = request['palette']
                # A palette by name is used by its name, as in the window, under the definition the window has for it (which its app may have registered)
                if named is not None and vc.palettes.get(named.name) != named:
                    vc.register_palette(named)
                request['palette'] = palette if isinstance(palette, str) else palettes.setdefault(pickle.dumps(palette), palette)
            reply = ('ok', _annotation_step(kind, request))
        except Exception as error:
            reply = ('error', error)
        data = io.BytesIO()
        try:
            _FigurePickler(data).dump(reply)
        except Exception:
            data = io.BytesIO()
            _FigurePickler(data).dump(('local', None))
        try:
            connection.send_bytes(data.getvalue())
        except OSError:
            return


class _AnnotationProcess:
    """The one annotation process that all spectrum panels share (_annotation_main), started with the first panel and kept for the next spectra. A step it
    cannot take runs in the panel's thread, as all of them did before: its request or result does not pickle, or the process could not start or ended"""

    def __init__(self):
        self.lock, self.process, self.connection, self.failures = threading.Lock(), None, None, 0

    def run(self, kind, request):
        with self.lock:
            try:
                if self.process is None:
                    # One that ended twice (killed, or stopped by antivirus software) is not started again; its panels annotate in their threads
                    if self.failures > 1:
                        raise OSError('no annotation process')
                    context = mp.get_context('spawn')
                    self.connection, child = context.Pipe()
                    # A daemon, so that it ends when the window's process exits; it also watches that process (_annotation_main)
                    self.process = context.Process(target = _annotation_main, args = (child,), daemon = True, name = 'CandyCrunch annotation')
                    self.process.start()
                    child.close()
                if kind is None:
                    return None
                # A palette by name goes with the window's definition of it (of 'candy' for 'candy-dark'); waiting for the answer holds no GIL
                sent, palette = {k: v for k, v in request.items() if k not in ('key', 'palette')}, request.get('palette')
                named = vc.palettes.get(palette, vc.palettes.get(palette[:-5])) if isinstance(palette, str) else None
                self.connection.send((kind, sent | {'palette': (palette, named)} if kind == 'draw' else sent))
                data = self.connection.recv_bytes()
                status, result = pickle.loads(data)
                if kind == 'draw' and status == 'ok':
                    # With a second copy of the figure, for the panel's thread to lay out (Annotator.loop)
                    result = result[:2] + (pickle.loads(data)[1][0],)
            except (EOFError, OSError):
                if self.process is not None and not self.process.is_alive():
                    self.process, self.failures = None, self.failures + 1
                status = 'local'
            except Exception:
                # (a request that does not pickle, which is never sent)
                status = 'local'
        if kind is None:
            return None
        if status == 'local':
            return _annotation_step(kind, request)
        if status == 'error':
            raise result
        return result


_ANNOTATION = _AnnotationProcess()


class Annotator(QObject):
    """Runs CandyCrumbs, supporting_ions and plot_annotated_spectrum from a background thread, in the annotation process; only the newest request is worked
    on, so scrolling through a table never queues up stale spectra, and while idle it draws the spectra likely shown next (prefetch), which the panel then
    shows at once"""
    done = Signal(int, object, object, object, str)
    prefetched = Signal(str, object, object, object)

    def __init__(self):
        super().__init__()
        self.request, self.ahead, self.wake, self.lock, self.counter, self.handled, self.results = None, [], threading.Event(), threading.Lock(), 0, 0, {}
        threading.Thread(target = self.loop, daemon = True).start()

    def submit(self, request, ahead = ()):
        """request: None only cancels the current work (the panel shows a spectrum it already has); ahead: requests to draw while idle"""
        with self.lock:
            self.counter += 1
            self.request, self.ahead = (self.counter, request), list(ahead)
        self.wake.set()
        return self.counter

    def loop(self):
        # The annotation process starts with the first panel, so that its imports are done before the first spectrum is asked for
        with contextlib.suppress(Exception):
            _ANNOTATION.run(None, None)
        rested = True
        while True:
            self.wake.wait()
            self.wake.clear()
            while True:
                with self.lock:
                    request_id, request = self.request
                    prefetch = request_id == self.handled
                    if prefetch and not self.ahead:
                        break
                    if prefetch and rested:
                        request = self.ahead.pop(0)
                    self.handled = request_id
                if prefetch and not rested:
                    # Spectra ahead wait until the one just shown is on screen: drawn in parallel, they slowed down its drawing in the window
                    rested = True
                    self.wake.wait(0.3)
                    continue
                rested = prefetch
                if request is None:
                    continue
                stale = lambda: self.request[0] != request_id
                try:
                    # CandyCrumbs can take long, so its results (and those of supporting_ions) are kept for the last spectra, which are drawn again at another
                    # panel size, or after a prefetch was cut short
                    key = repr([request[k] for k in ('structure', 'mzs', 'intensities', 'charge', 'mass_tag', 'sample_prep', 'tolerance', 'ppm')] + sorted(request['kwargs'].items()))
                    if len(self.results) > 200:
                        self.results.clear()
                    if key not in self.results:
                        self.results[key] = _ANNOTATION.run('hits', request)
                    hit_dict = self.results[key]
                    # Drawing a spectrum nobody waits for any more only delays the newer one
                    if stale():
                        continue
                    # The peaks supporting each residue of a structure (not of a composition, glycopeptide, or MS3 spectrum) are found before drawing (up to a
                    # second for large glycans), so the spectrum labels them whatever their intensity and draws their fragments first
                    support = None
                    if isinstance(request['structure'], str) and '(' in request['structure'] and '*' not in request['structure'] and request['kwargs'].get('ms3_precursor') is None:
                        support_key = key + repr(request['candidates'])
                        if support_key not in self.results:
                            self.results[support_key] = _ANNOTATION.run('support', request)
                        support = self.results[support_key]
                        if stale():
                            continue
                    diagnostic = sorted({s[0] for e in support['residues'] for s in e['support']} | {s[0] for c in support['candidates'] for s in c['support']} |
                                        {e['linkage'][0] for e in support['residues'] if request['ion_trap'] and e.get('linkage') and e['linkage'][2] == 'a2-3'} |
                                        ({support['bisect'][0]} if request['ion_trap'] and support.get('bisect') and support['bisect'][2] == 'bisected' else set())) if support else None
                    mirror, m = None, request.get('mirror')
                    if m:
                        mirror_key = key + repr(sorted((k, v) for k, v in m.items() if k != 'title'))
                        if mirror_key not in self.results:
                            self.results[mirror_key] = _ANNOTATION.run('mirror', request)
                        mirror = {'mzs': m['mzs'], 'intensities': m['intensities'], 'charge': m['charge'], 'hit_dict': self.results[mirror_key], 'title': m.get('title')}
                        if stale():
                            continue
                    figure, index, spare = _ANNOTATION.run('draw', {**request, 'hit_dict': hit_dict, 'diagnostic': diagnostic, 'mirror': mirror})
                    ax = figure.axes[index]
                    if spare is not None:
                        # A figure drawn in the annotation process has its glyphs and text measured here, on a copy, so that the window's first paint finds
                        # them cached, as for a figure drawn in this thread; the figure shown is laid out by the window alone, as viscose makes its colors
                        # legible anew at each layout
                        with contextlib.suppress(Exception):
                            spare.display_list()
                    if request['ms3']:
                        # A triangle under every peak that was isolated for MS3, clickable like the stick of that peak
                        mzs, ints = np.array(request['mzs']), np.array(request['intensities'])
                        near = [int(np.argmin(np.abs(mzs - p))) for p in request['ms3']]
                        hit = [abs(mzs[k] - p) <= request['tolerance'] for k, p in zip(near, request['ms3'])]
                        xs = [mzs[k] if h else p for k, h, p in zip(near, hit, request['ms3'])]
                        ax.scatter(xs, [0] * len(xs), marker = '^', s = 70, color = 'b1', edge = ('paper', 0.8), z = 6)
                        figure.ms3_artists = (Target(ax, xs, [0] * len(xs), radius = 6.0),
                                              Target(ax, xs, [ints[k] / (ints.max() or 1) * 100 if h else 0 for k, h in zip(near, hit)], stick = True))
                    if support and (support['residues'] or support['candidates']):
                        # Each marker carries what hovering it shows
                        figure.support_markers = _support_markers(ax, request['structure'], support, request['ion_trap'])
                    if prefetch:
                        self.prefetched.emit(request['key'], figure, hit_dict, support)
                    else:
                        self.done.emit(request_id, figure, hit_dict, support, '')
                except Exception as error:
                    try:
                        if not prefetch:
                            self.done.emit(request_id, None, None, None, f'{type(error).__name__}: {error}')
                    except RuntimeError:
                        # The panel was deleted while this ran (an emit raised 'Signal source has been deleted'), so nobody waits for the result
                        return


def _combo(items):
    box = ElidedComboBox()
    for label, value in items:
        box.addItem(label, value)
    return box


def _spin(low, high, step, decimals = 0, suffix = ''):
    box = QSpinBox() if decimals == 0 else QDoubleSpinBox()
    if decimals:
        box.setDecimals(decimals)
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    return box


def _label(text, role = 'heading'):
    label = QLabel(text)
    label.setProperty('role', role)
    label.setWordWrap(role == 'hint')
    # Else the style sheet's padding indents a heading from the form below it
    label.setIndent(0)
    return label


class ElidedLabel(QLabel):
    """Text shortened with an ellipsis where it has too little room, with the whole text as its tooltip: one line in its middle, more lines at their end; as a plain
    label, a line with a long run name made the window as wide as itself"""

    def __init__(self, text = '', lines = 1):
        super().__init__(text)
        self.lines = lines
        self.setWordWrap(lines > 1)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def minimumSizeHint(self):
        return QSize(1, self.fontMetrics().lineSpacing())

    def heightForWidth(self, width):
        return min(super().heightForWidth(width), self.lines * self.fontMetrics().lineSpacing())

    def paintEvent(self, event):
        painter, place = QPainter(self), self.contentsRect()
        # (a line that breaks before a long word is not full)
        room = self.lines * place.width() - 60 * (self.lines - 1)
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideMiddle if self.lines == 1 else Qt.ElideRight, room)
        flags = self.alignment().value | (Qt.TextWordWrap.value if self.lines > 1 else 0)
        self.style().drawItemText(painter, place, flags, self.palette(), self.isEnabled(), text, self.foregroundRole())
        painter.end()


class ElidedComboBox(QComboBox):
    """A combo box whose text is shortened with an ellipsis where the box is too narrow for it, which Qt just cuts off; middle: in its middle, for run names, which
    share their start and differ at their end"""

    def __init__(self, middle = False):
        super().__init__()
        self.elide = Qt.ElideMiddle if middle else Qt.ElideRight

    def paintEvent(self, event):
        painter, option = QPainter(self), QStyleOptionComboBox()
        self.initStyleOption(option)
        painter.setPen(self.palette().color(QPalette.Text))
        self.style().drawComplexControl(QStyle.CC_ComboBox, option, painter, self)
        room = self.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, self).width() - 4
        option.currentText = self.fontMetrics().elidedText(option.currentText, self.elide, room)
        self.style().drawControl(QStyle.CE_ComboBoxLabel, option, painter, self)
        painter.end()


class FormArea(QScrollArea):
    """A form that scrolls up and down where the window is too short for it, and is never narrower than its contents, which grow with the system's text size"""

    def __init__(self, body = None):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumWidth(330)
        if body is not None:
            self.setWidget(body)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.LayoutRequest and watched is self.widget():
            self.setMinimumWidth(max(330, watched.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()))
        return super().eventFilter(watched, event)


def _form_pane(form, *buttons):
    """A FormArea above its buttons, the first the widest, which stay in view wherever the form is scrolled to"""
    pane, foot = QWidget(), QWidget()
    foot.setObjectName('settings')
    row = QHBoxLayout(foot)
    row.setContentsMargins(14, 8, 14, 12)
    for n, button in enumerate(buttons):
        row.addWidget(button, int(n == 0))
    layout = QVBoxLayout(pane)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(form, 1)
    layout.addWidget(foot)
    return pane


def _set_combo(box, value):
    index = box.findData(value)
    if index >= 0:
        box.setCurrentIndex(index)


def _fmt(value, decimals):
    return '' if value is None or (isinstance(value, float) and np.isnan(value)) else f'{value:.{decimals}f}'


def _number_column(title, values, decimals, tip = None):
    raw = [None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v) for v in values]
    return {'title': title, 'kind': 'number', 'raw': raw, 'text': [_fmt(v, decimals) for v in raw], 'tip': tip}


def _confidence_html(confidence, terms, wide = True):
    """How a row's confidence is built (its confidence_terms), as HTML: a typical reported peak, then how far each term moves the log-odds; wide: whether the
    terms' names have a column of their own"""
    if not isinstance(terms, (list, tuple)) or not terms or confidence is None or pd.isna(confidence):
        return None
    rows = ''.join((f'<tr><td style="color:{MUTED}; padding-right:8px; white-space:nowrap">{html.escape(label)}</td><td style="padding-right:8px">{html.escape(value)}</td>' if wide else
                    f'<tr><td style="padding-right:8px"><span style="color:{MUTED}">{html.escape(label)}:</span> {html.escape(value)}</td>') +
                   f'<td align="right" style="color:{LILAC if c > 0.05 else CANDY if c < -0.05 else MUTED}; white-space:nowrap">{c:+.2f}</td></tr>' for label, value, c in terms)
    return (f'<p>Confidence {confidence:.2f}: the probability that the structure is the glycan of this peak, as written. From a typical reported peak, '
            f'each term moves its log-odds up (+) or down (-):</p><table cellspacing="0" cellpadding="1">{rows}</table>')


def _references_html(exact, related):
    """The references of a structure as HTML: each with what it reports, then those of the same structure with its linkages specified differently"""
    header = ''.join(f'<td style="color:{MUTED}; padding-right:16px">{title}</td>' for title in ('Reference', 'Species', 'Tissue or cell', 'Disease'))
    return ''.join(f'<p>{title} ({len(refs)})</p><table cellspacing="0" cellpadding="2"><tr>{header}</tr>' + ''.join(
        f'<tr><td style="padding-right:16px; white-space:nowrap"><a href="{html.escape(r["url"])}">{html.escape(r["label"])}</a></td>' + ''.join(
            f'<td style="padding-right:16px">{html.escape(r[kind])}</td>' for kind in ('species', 'tissues', 'diseases')) + '</tr>' for r in refs) + '</table>'
                   for title, refs in (('References in glycowork', exact), ('Same structure, linkages specified differently, in glycowork', related)) if refs)


def _short_runs(runs):
    """Each run by what tells it from the others: 10 Replicate2 for 10_NGlycan_StandardTransfection_Lysis treated_Replicate2 and its replicates"""
    parts = [re.split(r'[_\s]+', str(run)) for run in runs]
    shared = set.intersection(*map(set, parts)) if parts else set()
    short = {run: ' '.join(p for p in words if p not in shared) or run for run, words in zip(runs, parts)}
    return short if len(set(short.values())) == len(short) else {run: run for run in runs}


def _row_settings(settings, table, r):
    """The run's settings with the reducing end of row r where the run has several side by side (its column reducing_end, as wrap_inference names them)"""
    ends, end = settings.get('modification'), table['reducing_end'].iat[r] if 'reducing_end' in table.columns else None
    ends = ends.split('+') if isinstance(ends, str) else ends
    if isinstance(ends, (list, tuple)) and len(ends) > 1 and isinstance(end, str) and (end in ends or end == 'free'):
        return {**settings, 'modification': 'custom' if end == 'free' else end, 'mass_tag': None}
    return settings


def _mass_tag(settings):
    """The reducing-end mass CandyCrumbs takes, built as crumbs_mass_dict (prediction.py): on a derivatized glycan with the label's derivatized groups"""
    with IMPORT_LOCK:
        from glycowork.motif.tokenization import modification_formula_dict, calculate_adduct_mass, composition_to_mass
    modification, sample_prep = settings.get('modification'), settings.get('sample_prep', 'underivatized')
    # (of reducing ends side by side, the run's own)
    modification = modification.split('+')[0] if isinstance(modification, str) else modification[0] if isinstance(modification, (list, tuple)) else modification
    if modification not in modification_formula_dict:
        label = 0
    elif sample_prep == 'underivatized' or modification == 'reduced':
        label = calculate_adduct_mass(modification_formula_dict[modification])
    else:
        label = composition_to_mass({}, sample_prep = sample_prep, modification = modification) - composition_to_mass({}, sample_prep = sample_prep)
    return label + (settings.get('mass_tag') or 0)


def _formula(composition, settings):
    """Elemental formula of a row's neutral glycan as measured (reducing end, derivatization, and sialic acid derivatization included), from which Skyline or
    MZmine compute its ions with any adduct; empty for a label known only by its mass"""
    modification = settings.get('modification')
    modification = modification.split('+')[0] if isinstance(modification, str) else modification[0] if isinstance(modification, (list, tuple)) else modification
    if not isinstance(composition, dict) or not composition or (modification == 'custom' and settings.get('mass_tag')):
        return ''
    with IMPORT_LOCK:
        from glycowork.motif.tokenization import get_formula
    try:
        return get_formula(composition, settings.get('sample_prep', 'underivatized'), modification = None if modification in ('custom', 'unreduced') else modification,
                           sialic_derivatization = settings.get('sialic_derivatization'))
    except Exception:
        return ''


def _composition(composition):
    with IMPORT_LOCK:
        return format_composition(composition) if isinstance(composition, dict) and composition else ''


def _shown_composition(composition):
    """A composition in the notation the user chose (View > Compositions as), as the tables, the detail pane, copies, and exports write it; drawings and
    CandyCrumbs take _composition's names"""
    with IMPORT_LOCK:
        return format_composition(composition, DISPLAY['composition']) if isinstance(composition, dict) and composition else ''


def _composition_menu(menu, choose):
    """Fills menu with the notations of compositions, the one in use checked; choose takes the one picked (View > Compositions as, and the right-click
    menu of the Composition column's header)"""
    menu.clear()
    for style, text in (('names', 'Names: Hex5HexNAc4dHex1'), ('letters', 'One-letter codes: H5N4F1 (A Neu5Ac, G Neu5Gc, S sulfate)')):
        action = menu.addAction(text, lambda *_, style = style: choose(style))
        action.setCheckable(True)
        action.setChecked(style == DISPLAY['composition'])
        action.setData(style)


# What a table is saved as: the save dialog's file types (the first the default), as (filter, kind for ResultsView.write, suffix)
EXCEL, SNFG_EXCEL, CSV = ('Excel (*.xlsx)', 'xlsx', '.xlsx'), ('Excel with SNFG drawings (*.xlsx)', 'snfg', '.xlsx'), ('CSV (*.csv)', 'csv', '.csv')


def _save_as(parent, title, stem, formats):
    """A save dialog with formats as its file types, one menu entry for every format; gives (path, kind), the kind of the file type chosen unless the
    name typed ends in another type's suffix, and (None, None) when cancelled"""
    path, chosen = QFileDialog.getSaveFileName(parent, title, os.path.join(QSettings().value('folder', os.path.expanduser('~')), stem + formats[0][2]),
                                               ';;'.join(f for f, _, _ in formats))
    if not path:
        return None, None
    kind, suffix = next(((k, s) for f, k, s in formats if f == chosen), formats[0][1:])
    typed = os.path.splitext(path)[1].lower()
    if not typed:
        path += suffix
    elif typed != suffix:
        kind = next((k for _, k, s in formats if s == typed), kind)
    return path, kind


def _draw_in_background(owner, write, path):
    """Runs write, an export that draws every glycan of a table into Excel, in a thread: on the window's thread it froze the window for seconds to minutes
    (116 N-glycans 7-10 s, 90 glycans of a comparison 5 s), long enough for Windows to call it not responding; owner's exported signal then gives the path
    and the error, if any"""
    # openpyxl is imported here first, whole: two exports importing it at once in two threads (a report writing while a table is saved) both failed with
    # "cannot import name 'Workbook' from partially initialized module"
    with IMPORT_LOCK:
        import openpyxl  # noqa: F401

    def work():
        try:
            write()
            error = ''
        except Exception as e:
            error = str(e) or type(e).__name__
        with contextlib.suppress(RuntimeError):
            owner.exported.emit(path, error)

    threading.Thread(target = work, daemon = True).start()


class TableModel(QAbstractTableModel):
    """Read-only view of one result table, column by column as ResultsView lays them out; curation lives in the dataframe's own columns"""
    BAR_ROLE, IMAGE_ROLE = Qt.UserRole + 1, Qt.UserRole + 2

    def __init__(self, images):
        super().__init__()
        self.images, self.df, self.columns, self.search, self.marks, self.drawn = images, pd.DataFrame(), [], [], [], {}
        images.ready.connect(self.image_ready)

    def set_table(self, df, columns):
        self.beginResetModel()
        self.df, self.columns = df, columns
        # (a column's 'search' adds what the filter also finds it by)
        self.search = [' '.join(str(c.get('search', c['text'])[r]).lower() for c in columns) for r in range(len(df))]
        # data() is asked for every role of every cell it sizes and paints, so the excluded and curated flags are not looked up in the dataframe each time
        self.marks = [(bool(e), bool(c)) for e, c in zip(df['excluded'], df['curation'])]
        # The cells that show each compact drawing, which alone are painted again once it is rendered: a whole column changed for every drawing made the proxy
        # check all its rows each time (15 ms a drawing at 3,000 rows, 95 ms sorted by structure)
        self.drawn = {}
        for c, column in enumerate(columns):
            if column['kind'] == 'structure':
                for r, glycan in enumerate(column.get('image', column['raw'])):
                    if isinstance(glycan, str):
                        self.drawn.setdefault(glycan, []).append((r, c))
        self.endResetModel()

    def rowCount(self, parent = QModelIndex()):
        return 0 if parent.isValid() else len(self.df)

    def columnCount(self, parent = QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role = Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self.columns[section].get('head', self.columns[section]['title'])
        if orientation == Qt.Horizontal and role == Qt.ToolTipRole:
            return self.columns[section].get('tip')
        return None

    def data(self, index, role = Qt.DisplayRole):
        column, row = self.columns[index.column()], index.row()
        if role == Qt.ItemDataRole.DisplayRole:
            return column['text'][row]
        if role == Qt.ItemDataRole.UserRole:
            return column['raw'][row]
        if role == self.BAR_ROLE:
            # (the default list was built on every call, as long as the row number)
            return column['bar'][row] if 'bar' in column else None
        if role == self.IMAGE_ROLE:
            return column.get('image', column['raw'])[row]
        if role == Qt.ItemDataRole.ToolTipRole:
            return column.get('tips', column['text'])[row] or None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return int((Qt.AlignmentFlag.AlignRight if column['kind'] in ('number', 'bar') else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
        excluded, curated = self.marks[row]
        if role == Qt.ItemDataRole.ForegroundRole and excluded:
            return QColor(MUTED)
        if role == Qt.ItemDataRole.FontRole and (excluded or curated):
            font = QFont()
            font.setStrikeOut(excluded)
            font.setItalic(curated)
            return font
        return None

    def image_ready(self, key):
        for r, c in self.drawn.get(key[0], []) if key[1:] == (True,) else []:
            self.dataChanged.emit(self.index(r, c), self.index(r, c), [Qt.DisplayRole])


class TableProxy(QSortFilterProxyModel):
    """Sorts on raw values (empty cells last in ascending order) and filters on the text of every column"""

    def __init__(self):
        super().__init__()
        self.needle = ''
        self.setSortRole(Qt.UserRole)

    def set_needle(self, text):
        # Qt 6.9 replaced invalidateFilter with beginFilterChange/endFilterChange
        modern = hasattr(self, 'beginFilterChange')
        if modern:
            self.beginFilterChange()
        self.needle = text.strip().lower()
        if modern:
            self.endFilterChange()
        else:
            self.invalidateFilter()

    def filterAcceptsRow(self, row, parent):
        return not self.needle or all(word in self.sourceModel().search[row] for word in self.needle.split())

    def lessThan(self, left, right):
        # The raw values straight from the source model: going through data() cost two Python calls per comparison
        column = self.sourceModel().columns[left.column()]
        raw = column.get('sort', column['raw'])
        a, b = raw[left.row()], raw[right.row()]
        if a is None or b is None:
            # Empty cells go last in either order (Qt sorts in descending order with the arguments swapped)
            return (a is None) != (b is None) and (a is None) == (self.sortOrder() == Qt.SortOrder.DescendingOrder)
        try:
            return a < b
        except TypeError:
            return str(a) < str(b)


class StructureDelegate(QStyledItemDelegate):
    """Paints the SNFG drawing of a cell's structure, or its text until the drawing is ready (or if GlycoDraw cannot draw it)"""

    def __init__(self, images, parent):
        super().__init__(parent)
        self.images, self.shown = images, {}

    def paint(self, painter, option, index):
        image = self.images.get(index.data(TableModel.IMAGE_ROLE))
        if image is None or image.isNull():
            return super().paint(painter, option, index)
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ''
        opt.widget.style().drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        rect = opt.rect.adjusted(6, 4, -6, -4)
        scale = min(rect.width() / image.width(), rect.height() / image.height(), 0.5)
        # Shrunk to its size on this screen by Qt's area-averaging scaler and kept per size: drawn shrunk, the painter's bilinear filter skipped pixels
        # beyond half size (the 0.8 px per SVG unit of the drawings to 0.4 on a screen without scaling), which made thin strokes grainy
        ratio = painter.device().devicePixelRatioF()
        size = QSize(round(image.width() * scale * ratio), round(image.height() * scale * ratio))
        key = (index.data(TableModel.IMAGE_ROLE), size.width(), size.height())
        if key not in self.shown:
            if len(self.shown) > 2000:
                self.shown.clear()
            self.shown[key] = image if size == image.size() else image.scaled(size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        painter.save()
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        if opt.font.strikeOut():
            painter.setOpacity(0.3)
        painter.drawImage(QRectF(rect.x(), rect.y() + (rect.height() - image.height() * scale) / 2, image.width() * scale, image.height() * scale), self.shown[key])
        painter.restore()


class BarDelegate(QStyledItemDelegate):
    """Abundance as a bar behind the number; pale where the abundance only comes from MS1 gap filling"""

    def paint(self, painter, option, index):
        bar = index.data(TableModel.BAR_ROLE)
        if bar is None or bar[0] <= 0:
            return super().paint(painter, option, index)
        # The cell's background, then the bar, then the number: drawn over the bar, the selection (of the bar's own color) hid the selected row's bar
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        text, opt.text = opt.text, ''
        opt.widget.style().drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        rect = option.rect.adjusted(3, 6, -3, -6)
        painter.save()
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(THEME['bar_ms1'] if bar[1] else THEME['bar']))
        painter.drawRoundedRect(QRectF(rect.x(), rect.y(), max(2.0, rect.width() * min(bar[0], 1.0)), rect.height()), 2, 2)
        painter.restore()
        opt.text, opt.state = text, opt.state & ~QStyle.State_Selected
        opt.features &= ~QStyleOptionViewItem.Alternate
        opt.widget.style().drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)


class LabelTarget:
    """A peak's label or a fragment's cartoon as plot_annotated_spectrum placed it (ax.peak_labels, ax.cartoon_boxes), which answers the mouse while it is shown; pad takes in
    the margin that place_peak_label keeps free around each label, as a label is only a few pixels wide"""

    def __init__(self, ax, label, pad = 1.5):
        self.ax, self.xy, self.box, self.fraction, self.pad = ax, label['xy'], label['box'], label.get('y_fraction', False), pad

    def contains(self, event):
        (x_lo, x_hi), (y_lo, y_hi) = sorted(self.ax.xlim), sorted(self.ax.ylim)
        if not x_lo <= self.xy[0] <= x_hi or not (self.fraction or y_lo <= self.xy[1] <= y_hi):
            return False, {}
        px, py = self.ax.page(*self.xy)
        py = self.ax.rect[1] + self.xy[1] * self.ax.rect[3] if self.fraction else py
        return bool(px + self.box[0] - self.pad <= event.x <= px + self.box[2] + self.pad and py + self.box[1] - self.pad <= event.y <= py + self.box[3] + self.pad), {}


class SpectrumPanel(QWidget):
    """Annotated MS2 (or MS3) spectrum (plot_annotated_spectrum) plus a fragment table; shared by the results view and the CandyCrumbs tab"""
    ms3_clicked = Signal(int)
    # (structure, fragment residues, residue of the cleaved linkage) while the mouse is on a supporting peak's marker, None when it leaves it
    support_hovered = Signal(object)
    # (request, summary) once a spectrum is drawn, also from the cache, and (request, the error) where CandyCrumbs could not annotate it
    annotated = Signal(object, str)

    def __init__(self, palette = PALETTE, settings = True):
        """settings: whether the tolerance and fragment types sit in the panel's row of controls and annotate again when changed; False leaves both to the
        owner (the CandyCrumbs tab's form)"""
        super().__init__()
        self.annotator, self.request, self.latest, self.canvas, self.toolbar, self.drawn = Annotator(), None, 0, None, None, None
        self.palette = palette
        self.spec, self.ahead, self.cache = None, [], {}
        self.annotator.done.connect(self.show_figure)
        self.annotator.prefetched.connect(self.store)
        self.fragment_html, self.hover_targets, self.label_targets, self.stick_targets, self.hovered, self.toggles, self.named = '', [], [], [], None, {}, set()
        # The fragment table's peaks per spectrum shown, the supporting peaks listed above it, and the column it is sorted by (its index, whether descending)
        self.fragment_sections, self.support_html, self.fragment_sort = [], '', (0, False)
        self.controls = QHBoxLayout()
        self.controls.setContentsMargins(6, 4, 6, 0)
        # Wrapped onto a second line where the panel is narrower than the summary, which on one line ran off its right edge; what is left is in its tooltip
        self.summary = ElidedLabel(lines = 2)
        self.summary.setProperty('role', 'hint')
        # Ignored: the summary's length changes with every annotation, and as a minimum width it resized the panel, which re-annotated it, endlessly
        self.summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
        self.tolerance = _spin(0.001, 2.0, 0.05, 3)
        self.tolerance.setValue(DEFAULTS['ppm_thresh'] * MZ_REF / 1e6)
        self.tolerance.setToolTip('Maximum difference between an observed peak and a theoretical fragment mass')
        # A flat window for ion-trap MS2, ppm of each theoretical fragment m/z for accurate MS2 (orbitrap), whose errors scale with m/z
        self.unit = _combo([('Da', 'Da'), ('ppm', 'ppm')])
        self.unit.setToolTip('Unit of the tolerance: a flat window in Da, or ppm of each theoretical fragment m/z (accurate MS2, e.g., orbitrap). Switching converts the value at m/z 1000')
        self.cartoons = QCheckBox('Cartoons')
        self.cartoons.setChecked(True)
        self.cartoons.setToolTip('Draws the SNFG cartoons of fragments above their peaks. Click a fragment\'s name to draw or hide its cartoon, or a cartoon to hide it; right-click the spectrum to reset them')
        self.fragment_types = _combo(FRAGMENT_TYPES)
        self.fragment_types.setToolTip('Fragment types to annotate with. Automatic: glycosidic fragments (B, C, Y, Z, also internal ones) for permethylated glycans, whose '
                                       'cross-ring readings matched no more peaks than in m/z-shifted spectra (CID and HCD of protonated ions); otherwise also X '
                                       'cross-rings, and A cross-rings in negative mode and of the reducing end of metal-adducted unreduced glycans in positive mode; '
                                       'with electron-based or UV activation (EED, EDD, ECD, ETD, ..., from the file or the CandyCrumbs tab) every A and X cross-ring. '
                                       'All cross-rings: every A and X cross-ring, e.g., for sodiated permethylated glycans at high collision energy or in MSn')
        # The figure on screen is laid out for the panel, so saving it gave a small picture with cramped labels; this draws it again at print size
        self.save = QPushButton('Save image…')
        self.save.setToolTip('Saves this annotated spectrum at print size (12 inches wide) as PNG (300 dpi), SVG, or PDF, with the m/z of every labeled peak; '
                             'right-click the spectrum to copy it as an image instead')
        self.save.setEnabled(False)
        self.save.clicked.connect(self.save_image)
        self.controls.addStretch(1)
        if settings:
            self.controls.addWidget(QLabel('Tolerance'))
            self.controls.addWidget(self.tolerance)
            self.controls.addWidget(self.unit)
        # The fragment settings follow the tolerance where the row has room for them and take a row of their own where it has not (resizeEvent): in one row
        # they kept the window at least 1381 px wide, wider than a laptop screen at 125% or 150% scaling
        self.more = QWidget()
        more = QHBoxLayout(self.more)
        more.setContentsMargins(0, 0, 0, 0)
        if settings:
            more.addWidget(QLabel('Fragments'))
            more.addWidget(self.fragment_types)
            more.addWidget(self.cartoons)
        # Never a minimum width of the row it is in; the panel is at least as wide as these controls on their own (the strut of its layout)
        self.more.setMinimumWidth(1)
        self.more_row = QHBoxLayout()
        self.more_row.setContentsMargins(6, 0, 6, 0)
        self.more_row.addStretch(1)
        self.controls.addWidget(self.more)
        self.message = _label('', 'hint')
        self.message.setAlignment(Qt.AlignCenter)
        self.message.setMargin(12)
        self.holder = QWidget()
        self.holder_layout = QVBoxLayout(self.holder)
        self.holder_layout.setContentsMargins(0, 0, 0, 0)
        # The spectrum is laid out at least 270 px tall and shown at the pane's height; a pane far shorter (the window at its minimum height) squeezed its
        # axis name off the foot, so below 70% of that it scrolls
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.holder)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.message)
        self.stack.addWidget(self.scroll)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addStrut(self.more.sizeHint().width() + 12)
        layout.addLayout(self.controls)
        layout.addLayout(self.more_row)
        self.summary.setContentsMargins(10, 0, 6, 0)
        # Next to the summary rather than the controls: there it made the window's minimum width 141 px wider once a spectrum was shown
        self.summary_row = QHBoxLayout()
        self.summary_row.setContentsMargins(6, 0, 6, 0)
        self.summary_row.addWidget(self.summary, 1)
        # The CandyCrumbs tab has its settings in its form, so the cartoons need no row of their own there
        if not settings:
            self.summary_row.addWidget(self.cartoons)
        self.summary_row.addWidget(self.save)
        layout.addLayout(self.summary_row)
        layout.addWidget(self.stack, 1)
        self.fragments = QTextBrowser()
        self.fragments.setMinimumHeight(48)
        self.fragments.setOpenLinks(False)
        # A column's title is a link that sorts the table by it
        self.fragments.anchorClicked.connect(self.sort_fragments)
        # The fragment table's rows (fragment_frame), for Copy table and Save table… in its right-click menu and Save table… above it
        self.fragment_records = []
        self.fragments.setContextMenuPolicy(Qt.CustomContextMenu)
        self.fragments.customContextMenuRequested.connect(self.fragments_menu)
        # Saving the table was only in right-click menus, where people did not find it; the Fragments tab (fragment_page) shows it as the spectrum shows Save image…
        self.export = QPushButton('Save table…')
        self.export.setToolTip('Saves this fragment table as Excel or CSV, its rows in the order shown; right-click the table to copy it instead')
        self.export.setEnabled(False)
        self.export.clicked.connect(self.export_fragments)
        self.fragment_page = QWidget()
        page = QVBoxLayout(self.fragment_page)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(2)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(6, 4, 6, 0)
        buttons.addStretch(1)
        buttons.addWidget(self.export)
        page.addLayout(buttons)
        page.addWidget(self.fragments, 1)
        self.unit.currentIndexChanged.connect(lambda: self.set_tolerance(self.tolerance.value() * (1000 if self.unit.currentData() == 'ppm' else 1e-3), self.unit.currentData()))
        if settings:
            self.tolerance.valueChanged.connect(self.resubmit)
            self.unit.currentIndexChanged.connect(self.resubmit)
            self.fragment_types.currentIndexChanged.connect(self.resubmit)
        self.cartoons.toggled.connect(self.resubmit)
        # Labels and cartoons are placed for one figure size, so a resized panel gets a freshly laid out spectrum once resizing stops
        self.relayout = QTimer(self)
        self.relayout.setSingleShot(True)
        self.relayout.setInterval(400)
        self.relayout.timeout.connect(self.resubmit)

    def set_tolerance(self, value, unit):
        """Shows value in unit ('Da' or 'ppm') in the tolerance box, without annotating again"""
        self.tolerance.blockSignals(True)
        self.unit.blockSignals(True)
        self.unit.setCurrentIndex(self.unit.findData(unit))
        self.tolerance.setDecimals(3 if unit == 'Da' else 1)
        self.tolerance.setRange(*((0.001, 2.0) if unit == 'Da' else (1.0, 2000.0)))
        self.tolerance.setSingleStep(0.05 if unit == 'Da' else 1.0)
        self.tolerance.setValue(value)
        self.tolerance.blockSignals(False)
        self.unit.blockSignals(False)

    def annotate(self, *args, prefetch = (), **kwargs):
        """args and kwargs as make_request takes them; prefetch: (args, kwargs) of the spectra likely shown next (e.g., the neighboring table rows),
        which are drawn ahead while the panel is idle and then appear at once"""
        self.spec, self.ahead, self.toggles = (args, kwargs), list(prefetch), {}
        self.resubmit()

    def make_request(self, structure, mzs, intensities, charge, mass_tag, sample_prep, ms3 = (), candidates = (), toggles = None, ion_trap = False, mirror = None, figsize = None, **kwargs):
        """ms3: (m/z, number of MS3 spectra) of the peaks isolated for MS3, which get a clickable marker that emits ms3_clicked with their index;
        candidates: competing structures whose distinguishing peaks are listed; ion_trap: whether the MS2 spectra are ion-trap CID, the only data the linkage
        reading of a lone Neu5Ac (supporting_ions) was measured on; mirror: a second spectrum of the same precursor drawn below the axis and annotated with the same
        structure, e.g., the EThcD or ETD scan an HCD scan triggered, as a dict of 'mzs', 'intensities', and optionally 'charge', 'tolerance' and 'unit' ('Da' or
        'ppm'; default: the panel's), 'kwargs' (its CandyCrumbs settings, e.g., {'fragmentation_method': 'EThcD'}), and 'title'; the request is drawn for the
        panel's current settings, and its current size unless figsize, in inches, is given"""
        size = self.stack.size()
        choice = self.fragment_types.currentData()
        from candycrunch.analysis import RADICAL_METHODS
        if choice == 'glycosidic' or (choice is None and sample_prep in ('permethylated', 'deuteropermethylated') and kwargs.get('fragmentation_method') not in RADICAL_METHODS):
            kwargs = {'disable_X_cross_rings': True, 'disable_A_cross_rings': True} | kwargs
        elif choice == 'cross_rings':
            kwargs = {'disable_X_cross_rings': False, 'disable_A_cross_rings': False} | kwargs
        # With a ppm tolerance, 'tolerance' is its Da value at m/z 1000, the flat window of deisotoping and of the MS3 markers
        ppm = self.tolerance.value() if self.unit.currentData() == 'ppm' else None
        request = {'structure': structure, 'mzs': [float(x) for x in mzs], 'intensities': [float(x) for x in intensities], 'charge': int(charge),
                   'mass_tag': mass_tag, 'sample_prep': sample_prep, 'ms3': [float(p) for p, _ in ms3], 'ms3_spectra': [int(n) for _, n in ms3],
                   'candidates': list(candidates), 'kwargs': kwargs, 'tolerance': self.tolerance.value() if ppm is None else ppm * 1e-3, 'ppm': ppm,
                   'cartoons': self.cartoons.isChecked(), 'toggles': dict(toggles or {}), 'ion_trap': bool(ion_trap),
                   'figsize': figsize or (max(size.width(), 360) / 100, max(size.height(), 270) / 100), 'mirror': None, 'palette': _themed(self.palette)}
        if mirror is not None:
            # its tolerance as the spectrum's: a Da window, or ppm with its Da value at m/z 1000 for deisotoping
            unit, value = mirror.get('unit', self.unit.currentData()), mirror.get('tolerance', self.tolerance.value())
            request['mirror'] = {'mzs': [float(x) for x in mirror['mzs']], 'intensities': [float(x) for x in mirror['intensities']], 'charge': int(mirror.get('charge', charge)),
                                 'tolerance': value * 1e-3 if unit == 'ppm' else value, 'ppm': value if unit == 'ppm' else None, 'kwargs': dict(mirror.get('kwargs', {})),
                                 'title': mirror.get('title')}
        request['key'] = repr(sorted((k, list(v.items()) if k == 'toggles' else sorted(v.items()) if isinstance(v, dict) else v) for k, v in request.items()))
        return request

    def resubmit(self, keep_size = False):
        """keep_size: at the size the spectrum shown was drawn at, which may be some pixels off the panel's since, so that toggling an annotation moves no other"""
        if self.spec is None:
            return
        self.request = self.make_request(*self.spec[0], toggles = self.toggles, figsize = self.drawn[0]['figsize'] if keep_size and self.drawn is not None else None, **self.spec[1])
        ahead = [r for r in (self.make_request(*a, **k) for a, k in self.ahead) if r['key'] not in self.cache and r['key'] != self.request['key']]
        if self.request['key'] in self.cache:
            # Drawn before or ahead: shown at once, and the annotation thread drops whatever it was doing for the new neighbors
            entry = self.cache[self.request['key']]
            self.latest = self.annotator.submit(None, ahead)
            self.show_figure(self.latest, entry['figure'], entry['hit_dict'], entry['support'], '')
        else:
            self.latest = self.annotator.submit(dict(self.request), ahead)
            # A toggled cartoon recomputes nothing and is there at once, so the summary does not flash for it
            if self.drawn is None or any(self.drawn[0][k] != v for k, v in self.request.items() if k not in ('toggles', 'key')):
                self.summary.setText(f'Annotating with CandyCrumbs: {self.request["structure"]}')

    def place_controls(self):
        """The fragment settings stay next to the tolerance only where all controls fit at their natural widths"""
        spacing = self.controls.spacing()
        needed = sum(item.sizeHint().width() + spacing for item in (self.controls.itemAt(i) for i in range(self.controls.count())) if item.widget() is not self.more and not item.isEmpty())
        row = self.controls if self.width() >= needed + self.more.sizeHint().width() + 12 else self.more_row
        if row.indexOf(self.more) < 0:
            (self.more_row if row is self.controls else self.controls).removeWidget(self.more)
            row.addWidget(self.more)

    def resizeEvent(self, event):
        self.place_controls()
        super().resizeEvent(event)
        if self.request is not None and abs(event.size().height() - event.oldSize().height()) + abs(event.size().width() - event.oldSize().width()) > 40:
            self.relayout.start()

    def event(self, event):
        if event.type() == QEvent.LayoutRequest:
            self.place_controls()
        # Moved to a screen of another pixel ratio, the spectrum is drawn again, as its cartoons were rendered for the old one
        if event.type() == QEvent.DevicePixelRatioChange and self.request is not None:
            self.relayout.start()
        return super().event(event)

    def show_message(self, text):
        self.request, self.spec, self.hover_targets, self.label_targets, self.stick_targets, self.drawn = None, None, [], [], [], None
        self.fragment_records = []
        self.save.setEnabled(False)
        self.export.setEnabled(False)
        self.clear_highlight()
        self.latest = self.annotator.counter + 1
        self.message.setText(text)
        self.stack.setCurrentWidget(self.message)
        self.summary.setText('')
        self.fragments.setHtml(f'<p style="color:{MUTED}">{text}</p>')
        if self.toolbar is not None:
            self.toolbar.hide()

    def store(self, key, figure, hit_dict, support):
        """Keeps the last 12 spectra drawn (current, earlier, or ahead), with their canvas and toolbar once shown, so returning to one or moving on to a
        prefetched one shows it at once"""
        if key not in self.cache:
            self.cache[key] = {'figure': figure, 'hit_dict': hit_dict, 'support': support, 'canvas': None, 'toolbar': None}
        self.cache[key] = self.cache.pop(key)
        while len(self.cache) > 12:
            old = self.cache.pop(next(iter(self.cache)))
            if old['canvas'] is not None and old['canvas'] is not self.canvas:
                old['canvas'].deleteLater()
                old['toolbar'].deleteLater()

    def show_figure(self, request_id, figure, hit_dict, support, error):
        if request_id != self.latest:
            return
        if error:
            # Nothing of the spectrum shown before stays: its fragment table, or Save image…, which would save that spectrum
            self.drawn, self.fragment_records = None, []
            self.save.setEnabled(False)
            self.export.setEnabled(False)
            self.fragments.setHtml(f'<p style="color:{MUTED}">CandyCrumbs could not annotate this spectrum with {self.request["structure"]}</p>')
            self.message.setText(f'CandyCrumbs could not annotate this spectrum with {self.request["structure"]}. Check its notation: IUPAC-condensed, a composition such as Hex3HexNAc2, or a glycopeptide.\n\n{error}')
            if self.toolbar is not None:
                self.toolbar.hide()
            self.stack.setCurrentWidget(self.message)
            self.summary.setText('')
            self.annotated.emit(self.request, f'could not annotate: {error}')
            return
        self.store(self.request['key'], figure, hit_dict, support)
        entry = self.cache[self.request['key']]
        kept = self.toolbar if self.drawn is not None and self.toolbar is not entry['toolbar'] and all(self.drawn[0][k] == self.request[k] for k in ('mzs', 'intensities')) else None
        # The spectrum shown before stays hidden with its canvas while it is cached
        for widget, layout in ((self.canvas, self.holder_layout), (self.toolbar, self.summary_row)):
            if widget is not None:
                widget.hide()
                layout.removeWidget(widget)
        if self.canvas is not None and all(e['canvas'] is not self.canvas for e in self.cache.values()):
            self.canvas.deleteLater()
            self.toolbar.deleteLater()
        if entry['canvas'] is None:
            entry['canvas'] = Canvas(figure)
            # While panning or zooming, the canvas sends no presses, so clicks never count as picks
            entry['canvas'].pressed.connect(self.press)
            entry['canvas'].moved.connect(self.hover)
            entry['canvas'].left.connect(self.clear_highlight)
            entry['canvas'].scrolled.connect(self.zoom)
            entry['canvas'].setContextMenuPolicy(Qt.CustomContextMenu)
            entry['canvas'].customContextMenuRequested.connect(self.canvas_menu)
            entry['toolbar'] = Toolbar(entry['canvas'], self)
            # Squeezed by the controls next to it, it would hide pan and zoom behind an overflow arrow
            entry['toolbar'].setMinimumWidth(entry['toolbar'].sizeHint().width())
        self.canvas, self.toolbar, self.hover_targets, self.stick_targets = entry['canvas'], entry['toolbar'], [], []
        # The same peaks drawn again (a cartoon toggled, another tolerance or candidate, a resized panel) stay at the view they were left at
        if kept is not None:
            self.toolbar.pan.setChecked(kept.pan.isChecked())
            self.toolbar.zoom.setChecked(kept.zoom.isChecked())
            if kept.views:
                self.toolbar.views = list(kept.views)
                self.toolbar.apply(kept.position)
        self.clear_highlight()
        self.drawn = (dict(self.request), hit_dict, getattr(figure, 'diagnostic', None), getattr(figure, 'mirror', None))
        self.save.setEnabled(True)
        self.summary_row.insertWidget(0, self.toolbar)
        self.holder_layout.addWidget(self.canvas)
        self.canvas.setMinimumHeight(190)
        self.toolbar.show()
        self.canvas.show()
        self.stack.setCurrentWidget(self.scroll)
        peaks = dict(zip(self.request['mzs'], self.request['intensities']))
        total = sum(peaks.values()) or 1
        hits = {mz: hit for mz, hit in hit_dict.items() if hit}
        self.summary.setText(f'{len(hits)} of {len(peaks)} peaks annotated, {sum(peaks.get(mz, 0) for mz in hits) / total:.0%} of the ion current' + (
            f'; \u25b2 marks the {len(self.request["ms3"])} peak{"s" if len(self.request["ms3"]) != 1 else ""} with MS3 spectra, click one to annotate them' if self.request['ms3'] else ''))
        if self.request['kwargs'].get('ms3_precursor') is not None and not hits:
            self.summary.setText(f'm/z {self.request["kwargs"]["ms3_precursor"]:.2f} is no fragment of {self.request["structure"]}, so none of its MS3 peaks can be annotated')
        mirror = getattr(figure, 'mirror', None)
        if mirror is not None:
            mirror_peaks = dict(zip(mirror['mzs'], mirror['intensities']))
            mirror_hits = {mz: hit for mz, hit in mirror['hit_dict'].items() if hit}
            self.summary.setText(self.summary.text() + f'; mirrored {mirror.get("title") or "spectrum"}: {len(mirror_hits)} of {len(mirror_peaks)} peaks annotated, '
                                 f'{sum(mirror_peaks.get(mz, 0) for mz in mirror_hits) / (sum(mirror_peaks.values()) or 1):.0%} of the ion current')
        from candycrunch.analysis import domon_costello_to_html, PROTON_MASS
        if getattr(figure, 'ms3_artists', None):
            # Hovering a peak isolated for MS3 (its marker or the peak itself) names its fragment and says what clicking does
            tips = []
            for k, (x, p, n) in enumerate(zip(figure.ms3_artists[0].x, self.request['ms3'], self.request['ms3_spectra'])):
                names = hits[x]['Domon-Costello nomenclatures'][0] if x in hits else []
                flat = [y for sub in names for y in sub] if names and isinstance(names[0], list) else list(names)
                tips.append((None, f'<b>m/z {p:.2f}</b>' + (f' ({domon_costello_to_html(flat)})' if flat else '') + f' was isolated for MS3: {n} spectr{"um" if n == 1 else "a"}'
                             f'<br>Click to show {"it" if n == 1 else "them"}, pooled and annotated as fragments of this fragment, in the MS3 tab', k))
            self.hover_targets.append((figure.ms3_artists[0], tips))
            self.stick_targets.append((figure.ms3_artists[1], tips))

        def fragment_rows(found, peak_d, spectrum = None):
            """The fragment table's rows of a spectrum's annotated peaks, a group per peak of its HTML rows and records (fragment_frame; spectrum: which one,
            where a mirror is shown), so that sorting keeps a peak's other candidates under it, and the tooltip of each peak"""
            groups, tips, base = [], {}, max(peak_d.values()) or 1
            for mz in sorted(found):
                hit, rows, records = found[mz], [], []
                for n, (names, theo, z) in enumerate(zip(hit['Domon-Costello nomenclatures'], hit['Theoretical fragment masses'], hit['Fragment charges'])):
                    # CandyCrumbs gives a multiply charged fragment as its singly charged mass, so it is turned into the m/z it is observed at
                    theo = (theo + np.sign(z) * (abs(z) - 1) * PROTON_MASS) / abs(z)
                    flat = [x for sub in names for x in sub] if names and isinstance(names[0], list) else list(names)
                    # the fragment drawn, then in gray the other candidates within tolerance, most likely first
                    first, style = (f'<td>{mz:.4f}</td><td align="right">{peak_d.get(mz, 0) / base * 100:.1f}</td>', '') if n == 0 else ('<td></td><td></td>', f' style="color:{MUTED}"')
                    rows.append(f'<tr{style}>{first}<td>{domon_costello_to_html(flat)}</td><td>{theo:.4f}</td><td align="right">{mz - theo:+.3f}</td>'
                                f'<td align="right">{(mz - theo) / theo * 1e6:+.1f}</td><td align="right">{z}</td></tr>')
                    records.append({'Spectrum': spectrum, 'Observed m/z': round(mz, 4), 'Relative intensity (%)': round(peak_d.get(mz, 0) / base * 100, 1),
                                    'Fragment': html.unescape(re.sub(r'<[^>]+>', '', domon_costello_to_html(flat))), 'Rank': n + 1, 'Theoretical m/z': round(theo, 4),
                                    'Error (Da)': round(mz - theo, 4), 'Error (ppm)': round((mz - theo) / theo * 1e6, 1), 'z': z})
                    tips[mz] = tips.get(mz, f'Observed m/z <b>{mz:.4f}</b>') + (f'<br>{domon_costello_to_html(flat)}: theoretical m/z <b>{theo:.4f}</b> (error {mz - theo:+.4f} Da' +
                                                                                (f', z = {z}' if abs(z) > 1 else '') + ')' if n == 0 else
                                                                                f'<br><span style="color:{MUTED}">or {domon_costello_to_html(flat)}: {theo:.4f}' +
                                                                                (f', z = {z}' if abs(z) > 1 else '') + '</span>')
                if records:
                    groups.append((rows, records))
            return groups, tips

        groups, tips = fragment_rows(hits, peaks, 'upper' if mirror is not None else None)
        # a mirrored spectrum's rows follow under a row naming it
        mirror_groups, mirror_tips = fragment_rows(mirror_hits, mirror_peaks, f'mirrored: {mirror.get("title") or "second spectrum"}') if mirror is not None else ([], {})
        self.fragment_sections = [(None, groups)] + ([(f'<tr style="background:{WASH}"><td colspan="7"><b>Mirrored: {html.escape(mirror.get("title") or "second spectrum")}</b></td></tr>', mirror_groups)]
                                                     if mirror is not None else [])
        self.support_html = ''
        self.show_fragments()
        # Hovering a fragment label shows the observed and theoretical m/z of its peak, and hovering a cartoon that of the peaks it stands for. A click toggles what it is on: a
        # structure's cartoon, by itself or by its peak's label, or else the annotation of a peak (toggle_labels), a composition's cartoon being one
        ax = figure.axes[0]
        names = {mz for box in ax.cartoon_boxes if box['names'] for mz in box['peaks']}
        fragments = {} if any(box['names'] for box in ax.cartoon_boxes) else getattr(ax, 'cartoon_fragments', {})
        self.named = {label['xy'][0] for label in ax.peak_labels} | names | {-label['xy'][0] for label in getattr(ax, 'mirror_labels', [])}
        self.label_targets = [(LabelTarget(ax, label), [(None, tips[mz] + (f'<br>Click to {"hide" if fragments[mz][1] else "draw"} its cartoon' if mz in fragments else '<br>Click to hide this label'),
                                                         fragments[mz][0] if mz in fragments else (mz,))])
                              for label in ax.peak_labels if (mz := label['xy'][0]) in tips]
        self.label_targets += [(LabelTarget(ax, label), [(None, mirror_tips[mz] + '<br>Click to hide this label', (-mz,))])
                               for label in getattr(ax, 'mirror_labels', []) if (mz := label['xy'][0]) in mirror_tips]
        self.label_targets += [(LabelTarget(ax, box), [(None, '<br>'.join([tips[mz] for mz in box['peaks'] if mz in tips] + ['Click to hide this cartoon']),
                                                        tuple(box['peaks']) if box['names'] else box['fragment'])]) for box in ax.cartoon_boxes]
        # An annotation hidden by a click kept its room, so a second click there brings it back
        for label in getattr(ax, 'hidden_labels', []):
            mzs = tuple(label['peaks']) if 'peaks' in label else (label['xy'][0] * (-1 if label['xy'][1] < 0 else 1),)
            self.label_targets.append((LabelTarget(ax, label), [(None, '<br>'.join([(mirror_tips if mz < 0 else tips).get(abs(mz), '') for mz in mzs] + ['Click to show its label']), mzs)]))
        # The stick of an annotated peak too, named or not (below the label threshold, or hidden by a click): the shorter ones first, as a taller one can be met above them
        zero, top, lower = float(ax.page(0.0, 0.0)[1]), max(peaks.values()) or 1, max(mirror_peaks.values()) or 1 if mirror is not None else 1
        sticks = [(mz, 100 * peaks[mz] / top, tip) for mz, tip in tips.items()] + [(-mz, -100 * mirror_peaks[mz] / lower, tip) for mz, tip in mirror_tips.items()]
        for mz, height, tip in sorted(sticks, key = lambda stick: abs(stick[1])):
            rise = float(ax.page(abs(mz), height)[1]) - zero
            self.stick_targets.append((LabelTarget(ax, {'xy': (abs(mz), height), 'box': (-1.0, min(0.0, -rise), 1.0, max(0.0, -rise))}),
                                       [(None, f'{tip}<br>Click to {"hide" if mz in self.named else "show"} its label', (mz,))]))
        self.show_support(support)
        self.annotated.emit(self.request, self.summary.text())
        # Once laid out; the press that asked for this spectrum took the tooltip away, and a new canvas has no cursor yet
        QTimer.singleShot(0, self.hover_again)

    def save_image(self, clipboard = False, edit = False):
        """Draws the spectrum shown again at print size, with the m/z of every labeled peak, in any format viscose writes (PNG at 300 dpi, PDF, SVG with or
        without hover text, TIFF, EPS, PowerPoint); clipboard: as a 300 dpi image
        on the clipboard instead; edit: changed in viscose's figure editor first, then saved as it gives it back"""
        if self.drawn is None:
            return
        request, hit_dict, diagnostic, mirror = self.drawn
        # a mirror takes the room of a second spectrum below the axis
        figure = vc.Figure(12.0, (6.0 if request['cartoons'] else 4.6) + (2.6 if mirror is not None else 0.0), self.palette)
        with IMPORT_LOCK:
            from candycrunch.analysis import plot_annotated_spectrum, resolve_spectrum_input
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ax, ladder = _spectrum_axes(figure, request['cartoons'], bool(resolve_spectrum_input(request['structure'])[0]), mirror is not None)
            plot_annotated_spectrum(request['structure'], request['mzs'], request['intensities'], mass_threshold = request['tolerance'], charge = request['charge'],
                                    mass_tag = request['mass_tag'], sample_prep = request['sample_prep'], ax = ax, ladder_ax = ladder, draw_glycans = request['cartoons'],
                                    hit_dict = hit_dict, mz_labels = True, label_fontsize = 7, diagnostic = diagnostic, cartoons = request['toggles'],
                                    mirror = mirror, **request['kwargs'])
            if clipboard:
                QApplication.clipboard().setImage(QImage.fromData(figure.to_png(300)))
                QToolTip.showText(QCursor.pos(), 'Spectrum copied as an image', self.canvas)
                return
        except Exception as error:
            QMessageBox.critical(self, 'Save image', f'Could not copy the spectrum:\n{error}' if clipboard else f'Could not draw the spectrum:\n{error}')
            return
        finally:
            QApplication.restoreOverrideCursor()
        figure = edit_figure(figure, self, 'Save…') if edit else figure
        if figure is None:
            return
        path, how = save_dialog(self, 'Save annotated spectrum', os.path.join(QSettings().value('folder', os.path.expanduser('~')), 'annotated_spectrum.png'))
        if not path:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            figure.save(path, **how)
        except Exception as error:
            QMessageBox.critical(self, 'Save image', f'Could not write {path}:\n{error}')
        finally:
            QApplication.restoreOverrideCursor()

    def canvas_menu(self, position):
        """Right-click on the spectrum: copy it as an image (at print size), save it, edit it in viscose's figure editor and save that, or show all of it again
        after zooming"""
        # In pan mode the right button zooms
        if self.toolbar.mode or self.drawn is None:
            return
        menu = QMenu(self)
        menu.addAction('Copy image', lambda: self.save_image(clipboard = True))
        menu.addAction('Save image…', lambda: self.save_image())
        menu.addAction('Edit image…', lambda: self.save_image(edit = True))
        menu.addAction('Save fragment table…', self.export_fragments)
        menu.addAction('Show the whole spectrum', self.toolbar.home)
        if self.toggles:
            menu.addAction('Reset annotations', self.reset_cartoons)
        menu.exec(self.canvas.mapToGlobal(position))

    def reset_cartoons(self):
        self.toggles = {}
        self.resubmit(keep_size = True)

    def sort_fragments(self, url):
        """A click on a column's title (its link, the column's index) sorts the fragment table by it, a second click the other way round; relative intensity
        starts from the most intense peak, the other columns from the smallest value"""
        column = int(url.toString())
        self.fragment_sort = (column, not self.fragment_sort[1] if column == self.fragment_sort[0] else column == 1)
        self.show_fragments()

    def show_fragments(self):
        """The fragment table under the supporting peaks, where those are listed: each spectrum's annotated peaks with their other candidates under them, sorted
        by the column of fragment_sort, whose title has an arrow; fragment_records, which Copy table and Save table… take, in the same order"""
        column, descending = self.fragment_sort
        columns = [('Observed m/z', 'left', 'Observed m/z'), ('Rel. int. (%)', 'right', 'Relative intensity (%)'), ('Fragment', 'left', 'Fragment'),
                   ('Theoretical m/z', 'left', 'Theoretical m/z'), ('Error (Da)', 'right', 'Error (Da)'), ('Error (ppm)', 'right', 'Error (ppm)'), ('z', 'right', 'z')]
        rows, self.fragment_records = [], []
        for title, groups in self.fragment_sections:
            rows += [title] if title else []
            for group_rows, records in sorted(groups, key = lambda group: group[1][0][columns[column][2]], reverse = descending):
                rows += group_rows
                self.fragment_records += records
        heads = ''.join(f'<th align="{align}"><a href="{i}" style="color:{INK}; text-decoration:none">{name}{(" ▼" if descending else " ▲") if i == column else ""}</a></th>'
                        for i, (name, align, _) in enumerate(columns))
        self.fragment_html = f'<table cellspacing="0" cellpadding="3" width="100%"><tr style="background:{WASH}">{heads}</tr>{"".join(rows)}</table>'
        self.fragments.setHtml(self.support_html + self.fragment_html)
        self.export.setEnabled(bool(self.fragment_records))

    def fragment_frame(self):
        """The fragment table shown, a row per fragment of an annotated peak; its Spectrum column only where a mirrored spectrum is shown"""
        frame = pd.DataFrame(self.fragment_records, columns = ['Spectrum', 'Observed m/z', 'Relative intensity (%)', 'Fragment', 'Rank', 'Theoretical m/z', 'Error (Da)', 'Error (ppm)', 'z'])
        return frame.drop(columns = 'Spectrum') if frame['Spectrum'].isna().all() else frame

    def fragments_menu(self, position):
        """Right-click on the fragment table: the text box's own actions, and the whole table copied (tab-separated, pastes into a spreadsheet) or exported"""
        menu = self.fragments.createStandardContextMenu()
        menu.addSeparator()
        menu.addAction('Copy table', lambda: QApplication.clipboard().setText(self.fragment_frame().to_csv(sep = '\t', index = False))).setEnabled(bool(self.fragment_records))
        menu.addAction('Save table…', self.export_fragments).setEnabled(bool(self.fragment_records))
        menu.exec(self.fragments.viewport().mapToGlobal(position))

    def export_fragments(self):
        """Writes the fragment table as CSV (UTF-8 with BOM, so Excel reads the Greek letters of fragment names) or Excel"""
        if not self.fragment_records:
            return
        path, kind = _save_as(self, 'Save fragment table', 'fragments', [EXCEL, CSV])
        if not path:
            return
        try:
            if kind == 'xlsx':
                write_excel(self.fragment_frame(), path)
            else:
                self.fragment_frame().to_csv(path, index = False, encoding = 'utf-8-sig')
        except Exception as error:
            QMessageBox.critical(self, 'Export', f'Could not write {path}:\n{error}')

    def show_support(self, support):
        """Marks the peaks that support a residue's placement (lilac) or fit another placement instead (red) and lists them above the fragment table"""
        if not support or not (support['residues'] or support['candidates']):
            return
        from candycrunch.analysis import domon_costello_to_html
        tested = [e for e in support['residues'] if e['support'] or e['open']]
        partly = sum(bool(e['support'] and e['open']) for e in tested)
        read, linkage = _neu5ac_readings(support, self.request['ion_trap'])
        self.summary.setText(self.summary.text() + f'; {sum(bool(e["support"]) and not e["open"] for e in tested)} of {len(tested)} residue{"s" if len(tested) != 1 else ""} placed by diagnostic fragments' + (f', {partly} narrowed down' if partly else '') +
                             ''.join(f'; Neu5Ac linkage reads {v[2]}' + ('' if v[3] else ', not as shown') for v in read.values()) +
                             (f"; D ion reads {support['bisect'][2]}" + ('' if support['bisect'][3] else ', not as shown') if self.request['ion_trap'] and support.get('bisect') else ''))
        self.summary.setToolTip(self.summary.text())
        self.hover_targets += getattr(self.canvas.figure, 'support_markers', [])
        rows = [f'<tr><td>{e["name"]}</td><td>{"<br>".join([f"{s[0]:.2f} {domon_costello_to_html(list(s[2]))} = {s[3]}" for s in e["support"][:3]] + [linkage.get(id(e))] * (id(e) in read and read[id(e)][3])) or "none"}</td>'
                f'<td>{", ".join(e["open"][:3]) + (", ..." if len(e["open"]) > 3 else "")}</td>'
                f'<td style="color:{CANDY}">{"<br>".join([f"{a[0]:.2f} fits {a[4]}" for a in e["against"][:2]] + [linkage.get(id(e))] * (id(e) in read and not read[id(e)][3]))}</td></tr>'
                for e in tested + [e for e in support['residues'] if id(e) in read and e not in tested]]
        rows += [f'<tr><td>vs {c["structure"]}</td><td>{"<br>".join(f"{s[0]:.2f} {domon_costello_to_html(list(s[2]))}" for s in c["support"][:3]) or "none"}</td><td></td>'
                 f'<td style="color:{CANDY}">{"<br>".join(f"{a[0]:.2f} {domon_costello_to_html(list(a[2]))}" for a in c["against"][:3])}</td></tr>' for c in support['candidates']]
        self.support_html = (f'<p><b>Supported by</b> <span style="color:{MUTED}">(intense peaks of a single glycosidic cleavage that no other placement of the residue, '
                             f'or the other candidate, can form with up to two cleavages; marked lilac in the spectrum, peaks that fit only the alternative in red'
                             f'{"; the linkage of a lone Neu5Ac from how intense [M-H-Neu5Ac]<sup>-</sup> is, 15% of the base peak or more for a2-3 in ion-trap CID" if read else ""}'
                             f'{"; a bisecting GlcNAc from D-18 against Harvey&#39;s D ion (the 6-arm with the core Man), 80% of the two or more in ion-trap CID" if self.request["ion_trap"] and support.get("bisect") else ""})'
                             f'</span></p><table cellspacing="0" cellpadding="3" width="100%"><tr style="background:{WASH}"><th align="left">Residue</th>'
                             f'<th align="left">Supporting peaks</th><th align="left">Not told apart from</th><th align="left">Peaks against</th></tr>{"".join(rows)}'
                             f'</table><br>')
        self.fragments.setHtml(self.support_html + self.fragment_html)

    def zoom(self, event):
        """The mouse wheel zooms into m/z around the pointer and out again; the toolbar's Home and Back return as from its own zoom"""
        ax = self.canvas.figure.axes[0]
        if not (ax.rect[0] <= event.x <= ax.rect[0] + ax.rect[2] and ax.rect[1] <= event.y <= ax.rect[1] + ax.rect[3]):
            return
        self.toolbar.begin()
        lo, hi = ax.get_xlim()
        factor, x = 0.8 ** event.step, float(ax.data(event.x, event.y)[0])
        ax.set_xlim(x - (x - lo) * factor, x + (hi - x) * factor)
        self.canvas.draw_idle()
        self.toolbar.push_current()
        self.hover(event)

    def at_mouse(self, event):
        """What the mouse is on, as (highlight in the SNFG drawing, tooltip, what a click acts on: the index of an MS3 peak, the fragment of a structure's cartoon, or the m/z of
        the peaks whose label to toggle), which hovering and clicking share, so that a click does what the tooltip and the cursor said"""
        # Newest first, so support markers win over the MS3 triangles; labels and cartoons (no 'ind') next, and the sticks that reach up into their labels last
        for artist, meta in list(reversed(self.hover_targets)) + self.label_targets + self.stick_targets:
            hit, info = artist.contains(event)
            if hit:
                return meta[info.get('ind', [0])[0]]
        return None, '', None

    def press(self, event):
        action = self.at_mouse(event)[2] if event.button == 1 else None
        if isinstance(action, int):
            self.ms3_clicked.emit(action)
        elif isinstance(action, tuple):
            self.toggle_labels(action)
        elif action is not None:
            self.toggle_cartoon(action)

    def toggle_labels(self, mzs):
        """Hides the label of a peak (mzs: its m/z, negative in the mirror; those of all its peaks for a composition's cartoon, which stands in place of their labels) if it is
        shown, else shows it, whatever the peak's intensity; the rest of the picture stays as it is"""
        shown = any(mz in self.named for mz in mzs)
        for mz in mzs:
            # a second click goes back to what the spectrum shows by itself
            if self.toggles.get(mz) is shown:
                del self.toggles[mz]
            else:
                self.toggles[mz] = not shown
        self.resubmit(keep_size = True)

    def toggle_cartoon(self, frag_iupac):
        """Hides a fragment's cartoon if it is drawn, else draws it (every peak of one fragment shares its cartoon). The rest of the picture is settled by that: the cartoons drawn
        stay where they are, and those left out for want of room stay out, so that a click changes only what it was on"""
        ax = self.canvas.figure.axes[0]
        shown = {box['fragment']: box['xy'] for box in ax.cartoon_boxes}
        labels = {mz: on for mz, on in self.toggles.items() if not isinstance(mz, str)}
        self.toggles = labels | {f: False for f in [f for f, _ in ax.cartoon_fragments.values()] + [f for f in self.toggles if isinstance(f, str)] if f not in shown} | shown
        self.toggles.pop(frag_iupac)
        self.toggles[frag_iupac] = frag_iupac not in shown
        self.resubmit(keep_size = True)

    def clear_highlight(self):
        if self.hovered is not None:
            self.hovered = None
            self.support_hovered.emit(None)

    def hover_again(self):
        """Cursor, tooltip, and highlight of a spectrum that changed under a resting mouse"""
        position = self.canvas.mapFromGlobal(QCursor.pos())
        if self.canvas.isVisible() and self.isActiveWindow() and self.canvas.rect().contains(position):
            self.hover(ChartEvent(position.x() * 72 / DPI, self.canvas.figure.height - position.y() * 72 / DPI))

    def hover(self, event):
        """Shows the fragment of the supporting (or contradicting) peak under the mouse as a tooltip, and its supported part in the SNFG drawing; over a peak isolated for MS3, a
        fragment label, or a cartoon, what clicking it does, with a hand cursor"""
        highlight, tip, action = self.at_mouse(event)
        # While panning or zooming, the toolbar sets its own cursor, and clicks do neither of what the tooltips say
        if self.toolbar.mode:
            tip = tip.split('<br>Click')[0]
        else:
            self.canvas.setCursor(Qt.PointingHandCursor if action is not None else Qt.ArrowCursor)
        if tip:
            QToolTip.showText(QCursor.pos(), tip, self.canvas)
        elif self.hovered is not None or QToolTip.isVisible():
            QToolTip.hideText()
        if highlight != self.hovered:
            self.hovered = highlight
            self.support_hovered.emit(highlight)


class QuantPanel(QWidget):
    """How a peak's abundance was integrated from the survey scans: per integration it sums (its own ion and the rows folded into it), the extracted ion
    chromatogram of the isotope envelope with the range integrated, and the survey scan at its apex with the m/z windows summed. Dragging across the
    chromatogram integrates another range"""
    # (integration, (left, right) as indices into its trace, or None for the pipeline's own range)
    edited = Signal(int, object)
    # (integration, retention time clicked on its chromatogram)
    picked = Signal(int, float)

    def __init__(self):
        super().__init__()
        self.records = []
        controls = QHBoxLayout()
        controls.setContentsMargins(6, 4, 6, 0)
        self.run, self.ion = ElidedComboBox(middle = True), QComboBox()
        self.run.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.run.setMinimumContentsLength(24)
        self.run.setToolTip('Run whose integration of this feature is shown')
        self.run.setMinimumWidth(80)
        # (as wide as its entries: sized at its first show, before it had any, it cut them to 'm/z 12')
        self.ion.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.ion.setMinimumWidth(80)
        self.ion.setToolTip('The peak\'s abundance sums these integrations: its own ion and the rows folded into it (other charge states, adducts, and the glycan with a '
                            'free reducing end)')
        self.automatic = QPushButton('Automatic range')
        self.automatic.setToolTip('Integrate the range CandyCrunch chose again')
        controls.addWidget(self.run)
        controls.addWidget(self.ion)
        controls.addStretch(1)
        controls.addWidget(self.automatic)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        self.summary.setContentsMargins(10, 0, 6, 0)
        self.summary.setToolTip('Area: the isotope envelope (M to M+3) above its baseline (dashed) over the range, by the trapezoid rule, plus the other charge states '
                                'and, in a run whose neutral glycans show them, the adduct ions of its mobile phase\'s anion (e.g., [M+HCO3-H]2-), whose traces follow it '
                                'there (r >= 0.9, shown in the chart). Each isotope\'s m/z window is the m/z spread the run\'s own survey scans show, at most the mass '
                                'tolerance; where that spread reaches a fifth of the isotope spacing (multiply charged ions in ion-trap survey scans), the windows touch. '
                                'Factor: its share of a peak that several rows landed on, divided by the share of its molecules within M to M+3, so the abundance is that '
                                'of the whole molecule. Part: its share of the abundance, which sums every row folded into this peak. Free reducing end: the same glycan '
                                'without its label or reduction, which counts for it; it elutes at another time, often as two peaks (its alpha and beta anomers)')
        self.message = _label('', 'hint')
        self.message.setAlignment(Qt.AlignCenter)
        self.message.setMargin(12)
        self.chart = ChartView(palette = PALETTE)
        # a right click saves or edits the chart, in any format viscose writes, drawn again on a light page (in a dark window, its grays were the dark page's)
        self.chart.file = lambda: os.path.join(QSettings().value('folder', os.path.expanduser('~')), 'integration.png')
        self.chart.export = lambda: self.draw(vc.Figure(self.chart.figure.width / 72, self.chart.figure.height / 72, PALETTE))
        self.stack = QStackedWidget()
        self.stack.addWidget(self.message)
        self.stack.addWidget(self.chart)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(controls)
        page = QWidget()
        body = QVBoxLayout(page)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(2)
        body.addWidget(self.summary)
        # (Ignored and a strut: at the chart's own preferred height, the page scrolled where the chart fits)
        self.stack.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Ignored)
        chart = QHBoxLayout()
        chart.addStrut(150)
        chart.addWidget(self.stack)
        body.addLayout(chart, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(page)
        layout.addWidget(scroll, 1)
        self.ion.currentIndexChanged.connect(lambda: self.draw())
        self.summary.linkActivated.connect(lambda link: self.ion.setCurrentIndex(int(link)))
        self.automatic.clicked.connect(lambda: self.edited.emit(self.ion.currentIndex(), None))
        # (a click without a drag on the chromatogram, whose first axes it is)
        self.chart.canvas.pressed.connect(self.pick)
        # The margins are points at the size drawn: the summary's rows set the chart's height after it is drawn, which stretched them into empty bands
        self.chart.canvas.resized.connect(lambda: self.draw())

    def show_message(self, text):
        self.records = []
        self.summary.clear()
        self.ion.setVisible(False)
        self.automatic.setVisible(False)
        self.message.setText(text)
        self.stack.setCurrentWidget(self.message)

    def show(self, records, abundance, keep = 0, sign = 1, others = None, maldi = False):
        # others: per integration the RTs of the other peaks in its chromatogram that the run reports
        if not isinstance(records, list):
            self.show_message('These results were made by an earlier CandyCrunch, which kept no record of how it integrated the peaks; predict the run again to see it')
            return
        if not records:
            self.show_message('Abundances are the areas of the glycans in the MALDI-TOF MS spectra, which have no chromatogram to show' if maldi else
                              'Not integrated from survey scans: this run has none (e.g., an .xlsx or .mgf file), so abundances are the precursor intensities of the '
                              'MS2 spectra')
            return
        self.records, self.sign, self.others = records, sign, others or [[] for _ in records]
        ends = [f', {d["end"]} reducing end' if d.get('end') == 'free' else f', {d["end"]}' if d.get('end') else '' for d in records]
        self.ion.blockSignals(True)
        self.ion.clear()
        for d, end in zip(records, ends):
            self.ion.addItem(f'm/z {d["mz"]:.4f}, z = {d["charge"] * sign}{end}, {d["rt"]:.2f} min' + (' (edited)' if 'auto' in d else ''))
        self.ion.setCurrentIndex(keep if 0 <= keep < len(records) else 0)
        self.ion.blockSignals(False)
        self.ion.setVisible(len(records) > 1)
        # Each integration's raw area (its own ion plus the charge states added) times its factor is its part of the abundance
        parts = [(d['area'] + sum(o['area'] for o in d['others'])) * d['scale'] for d in records]
        cell = 'style="padding-right:12px; white-space:nowrap"'
        rows = [f'<tr><td style="color:{MUTED}; padding-right:12px">' + f'</td><td style="color:{MUTED}; padding-right:12px">'.join(
            ('Ion', 'Range', 'Area', 'Other ions added', 'Factor', 'Part')) + '</td></tr>']
        for k, (d, end, part) in enumerate(zip(records, ends, parts)):
            times = d['times']
            span = f'{times[d["left"]]:.2f}-{times[d["right"]]:.2f} min' if d['left'] >= 0 else 'not integrated (too few survey scans)'
            added = ', '.join(f'{o.get("ion") or "z = " + str(o["charge"] * sign)}: {o["area"]:.3g}' for o in d['others'] if o['added']) or 'none'
            # (non-breaking inside the ion only, so that a named reducing end wraps instead of widening the panel)
            ion = f'm/z {d["mz"]:.4f}, z = {d["charge"] * sign}'.replace(' ', '&nbsp;').replace('/', '/&#8288;')
            rows.append(f'<tr><td style="padding-right:12px">{f"""<a href="{k}">{ion}</a>""" if len(records) > 1 else ion}{end}</td><td {cell}>{span}{" (edited)" if "auto" in d else ""}</td><td {cell}>{d["area"]:.3g}</td>'
                        f'<td style="padding-right:12px">{added}</td><td {cell}>{d["scale"]:.3f}</td><td {cell}>{part / (sum(parts) or 1):.0%}</td></tr>')
        # (a small peak's abundance with two significant digits, as 0.00% read as nothing found)
        self.summary.setText((f'Abundance {abundance:.2f}% of the run, from ' if isinstance(abundance, float) and abundance >= 0.01 else f'Abundance {abundance:.2g}% of '
                              'the run, from ' if isinstance(abundance, float) and abundance > 0 else 'From ') +
                             f'{"these integrations; click an ion to show its chromatogram, drag across it" if len(records) > 1 else "this integration; drag across the chromatogram"} to '
                             f'integrate another range, or click another peak{" (&#9660;: in the table)" if any(self.others) else ""} to show its row'
                             '<table cellspacing="0" cellpadding="1">' + ''.join(rows) + '</table>')
        self.stack.setCurrentWidget(self.chart)
        self.draw()

    def draw(self, figure = None):
        """Draws the integration chosen in the window, or into figure (a file's); gives the figure"""
        k = self.ion.currentIndex()
        if not 0 <= k < len(self.records):
            return
        d = self.records[k]
        self.automatic.setVisible('auto' in d)
        figure = self.chart.new_figure() if figure is None else figure
        # In points on the left, below, and above, as ticks with a power of ten, the axis names, and the titles take the same room in a narrow or short window
        # (fixed fractions ran the axis names off the foot of a short chart and the titles' tops off its head, on screen and in its saved files)
        left, bottom = 58 / figure.width, 34 / figure.height
        top = min(0.9, max(1 - 17 / figure.height, bottom + 0.2))
        ax, scan_ax = figure.add_axes([left, bottom, 0.62 - left, top - bottom]), figure.add_axes([0.71, bottom, 0.27, top - bottom])
        times, trace, left, right = d['times'], d['trace'], d['left'], d['right']
        # The legend sits inside the chromatogram, one row each; on a page under 170 pt it ran over the tick labels, so there it names as many as the axes
        # hold, the traces first (the dashed baseline and the shaded range are the summary's area, which its tooltip explains)
        reported = np.array([t for t in self.others[k] if len(times) and times[0] <= t <= times[-1]])
        marks = (['Baseline', 'Integrated'] if left >= 0 else []) + (['CandyCrunch\'s range'] if 'auto' in d and d['auto'][0] >= 0 else []) + ['Peak RT'] + (
            ['Other reported peaks'] if len(reported) else [])
        rows = len(marks) + 1 + len(d['others']) if figure.height >= 170 else int(((top - bottom) * figure.height - 6) // (16 * figure.pal.spacing))
        named = lambda name: None if name in marks[:len(marks) + 1 + len(d['others']) - rows] else name
        if left >= 0:
            ax.fill_between(times[left:right + 1], np.maximum(trace[left:right + 1], d['baseline']), d['baseline'], color = 'a1', alpha = 0.35, label = named('Integrated'))
            ax.hlines(d['baseline'], times[left], times[right], color = 'muted', dash = (3.0, 1.3), lw = 0.8, label = named('Baseline'))
        if 'auto' in d and d['auto'][0] >= 0:
            ax.axvline(times[d['auto'][0]], color = 'muted', dash = (0.8, 1.3), label = named('CandyCrunch\'s range'))
            ax.axvline(times[d['auto'][1]], color = 'muted', dash = (0.8, 1.3))
        ax.plot(times, trace, color = 'ink', lw = 1, label = f'm/z {d["mz"]:.4f}, z = {d["charge"] * self.sign}')
        for o in d['others']:
            ax.plot(times, o['trace'], color = 'a1' if o['added'] else _gray(ax, '#b8b0c0'), dash = None if o['added'] else (3.0, 1.3), lw = 0.8,
                    label = f'{o.get("ion") or "z = " + str(o["charge"] * self.sign)} (m/z {o["mz"]:.2f}): ' + ('added' if o['added'] else 'not added') + (f', r {o["r"]:.2f}' if o['r'] is not None else ', flat'))
        ax.axvline(d['rt'], color = 'b1', dash = (0.8, 1.3), label = named('Peak RT'))
        if len(reported):
            ax.scatter(reported, np.interp(reported, times, trace) + 0.05 * trace.max(), s = 22, color = 'b1', marker = 'v', label = named('Other reported peaks'))
        ax.set_xlim(times[0], times[-1]) if len(times) > 1 else None
        ax.set_xlabel('Retention time (min)')
        ax.set_ylabel('Intensity')
        ax.set_title(f'Extracted ion chromatogram, M to M+{len(d["windows"]) - 1}' if d['windows'] else 'Extracted ion chromatogram', size = 8)
        ax.legend('upper right')
        if d['scan'] is not None:
            mzs, ints = d['scan']
            # Each isotope window in a shade of its own and named, as windows that touch (multiply charged ions in ion-trap survey scans) read as one band
            for n, (lo, hi) in enumerate(d['windows']):
                scan_ax.axvspan(lo, hi, color = 'a1', alpha = 0.12 if n % 2 else 0.25)
                scan_ax.annotate('M' if n == 0 else f'M+{n}', ((lo + hi) / 2, 1.0), offset = (0.0, -4.0), size = 7, color = 'muted', ha = 'center', va = 'top', halo = 0.0,
                                 y_fraction = True)
            scan_ax.vlines(mzs, 0, ints, color = 'ink', lw = 0.8)
            spacing = 1.00335 / d['charge']
            scan_ax.set_xlim(d['windows'][0][0] - 1.5 * spacing, d['windows'][-1][1] + 1.5 * spacing)
            scan_ax.set_ylim(0, max(ints.max(initial = 0), 1) * 1.2)
            scan_ax.set_title(f'{"Survey scan" if figure.width >= 380 else "Scan"} at {times[d["apex"]]:.2f} min', size = 8)
        scan_ax.set_xlabel('m/z (shaded: summed)')
        self.chart.canvas.span = lambda lo, hi: self.select(k, lo, hi)
        self.chart.canvas.draw_idle()
        return figure

    def pick(self, at):
        # Only a click on the chromatogram reads a time: the canvas also passes on presses on the survey scan beside it, a tick label, or a title
        k = self.ion.currentIndex()
        if 0 <= k < len(self.records) and self.chart.canvas.figure.axes:
            ax = self.chart.canvas.figure.axes[0]
            x0, y0, w, h = ax.rect
            if x0 <= at.x <= x0 + w and y0 <= at.y <= y0 + h:
                self.picked.emit(k, float(ax.data(at.x, at.y)[0]))

    def select(self, k, lo, hi):
        times = self.records[k]['times']
        left, right = int(np.searchsorted(times, lo)), int(np.searchsorted(times, hi, side = 'right')) - 1
        # A click without a drag selects no range
        if right - left >= 1:
            self.edited.emit(k, (left, right))


class _WheelGuard(QObject):
    """Installed on the application: the wheel over a combo or spin box scrolls what they sit in and never changes their value, which changed settings unnoticed while
    scrolling past them; their open lists (widgets of their own), arrows, clicks, and typing work as before. A combo's list opens as wide as its longest choice. A
    setting's name shows the tooltip of its box, and a long tooltip wraps"""

    def eventFilter(self, watched, event):
        # A list that drops down (combobox-popup 0) is only as wide as its box, which cut long choices and run names short; set before a click or key opens it
        if event.type() in (QEvent.MouseButtonPress, QEvent.KeyPress) and isinstance(watched, QComboBox):
            view = watched.view()
            view.setMinimumWidth(view.sizeHintForColumn(0) + 2 * view.frameWidth() + (view.verticalScrollBar().sizeHint().width() if watched.count() > watched.maxVisibleItems() else 0))
        if event.type() == QEvent.Wheel and isinstance(watched, (QComboBox, QSpinBox, QDoubleSpinBox)):
            # Ignored and filtered: Qt then offers the event to the parent widgets, up to the scroll area
            event.ignore()
            return True
        # People hover a setting's name, which QFormLayout makes a label with the box as its buddy, and plain text runs on in one line up to the screen's width
        if event.type() == QEvent.ToolTip and isinstance(watched, QWidget):
            buddy = watched.buddy() if isinstance(watched, QLabel) and not watched.toolTip() else None
            tip = buddy.toolTip() if buddy is not None else watched.toolTip()
            rich = tip.lstrip().startswith('<')
            if tip and (buddy is not None or len(tip) > 100 and not rich):
                QToolTip.showText(event.globalPos(), tip if rich else f'<p>{html.escape(tip)}</p>', watched)
                return True
        return False


class SettingsPanel(FormArea):
    """Input files and every wrap_inference / wrap_inference_batch setting"""
    files_changed = Signal()
    # Every settings check of a run just added (_detect_run) has answered or was given up
    detections_done = Signal()
    # (model file, number of structures it predicts, why it cannot be used), from the process that checked an imported model
    model_checked = Signal(str, object, str)

    def __init__(self):
        super().__init__()
        body = QWidget()
        body.setObjectName('settings')
        layout = QVBoxLayout(body)
        layout.setContentsMargins(14, 8, 14, 14)
        layout.addWidget(_label('LC-MS/MS runs'))
        # Experiments (top level, each carrying its own settings as .settings) with their runs; only runs of one experiment are harmonized
        self.files, self.shown = QTreeWidget(), None
        self.files.setHeaderHidden(True)
        self.files.setRootIsDecorated(False)
        self.files.setTextElideMode(Qt.ElideMiddle)
        self.files.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.files.setContextMenuPolicy(Qt.CustomContextMenu)
        # As high as its runs, from 110 to 240 px: at its default height the empty list pushed Advanced settings out of view in a 720 px high window
        self.files.setFixedHeight(110)
        self.files.setToolTip('Runs of one experiment are predicted together and harmonized into one feature table; experiments are predicted and reported '
                              'separately, each with its own settings. Double-click an experiment to rename it, right-click runs to move them')
        layout.addWidget(self.files)
        buttons = QGridLayout()
        self.add_files, self.add_folder, self.experiment_button, self.remove = QPushButton('Add files…'), QPushButton('Add folder…'), QPushButton('New experiment'), QPushButton('Remove')
        self.experiment_button.setToolTip('Starts a new experiment with its own settings and moves the selected runs into it, for samples that must not be compared with the others')
        for n, button in enumerate((self.add_files, self.add_folder, self.experiment_button, self.remove)):
            buttons.addWidget(button, n // 2, n % 2)
        layout.addLayout(buttons)
        # In the empty run list: below it, it kept the last settings out of view in a laptop's window; the formats in full are its tooltip
        self.file_hint = _label('Thermo, Waters, SCIEX, Bruker, or Agilent raw data, mzML, mzXML, mzData, mgf, MALDI-TOF .t2d or text, or CandyCrunch .cc or .xlsx. Drop files or folders anywhere here.', 'hint')
        self.file_hint.setToolTip('Thermo .raw, Waters .raw folders, SCIEX .wiff (with its .wiff.scan), Bruker (timsTOF, Q-TOF, ion trap) or Agilent MassHunter .d, mzML, mzXML, mzData, mgf, '
                                  'MALDI-TOF spectra (Bruker flex folders, .t2d, or text), or a CandyCrunch .cc or .xlsx')
        self.file_hint.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        empty = QVBoxLayout(self.files.viewport())
        empty.setContentsMargins(6, 4, 6, 4)
        empty.addWidget(self.file_hint)
        self.inputs = {}
        self.sample_heading = _label('Sample')
        layout.addWidget(self.sample_heading)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.inputs['glycan_class'] = _combo(GLYCAN_CLASSES)
        self.inputs['glycan_class'].setToolTip('Glycan class of the samples. N- and O-glycans measured in one run: candidate compositions and structures come from '
                                               'both classes, and only structures of other classes need the cross-class model probability')
        self.mode = _combo([('Negative', 'negative'), ('Positive', 'positive')])
        self.mode.setToolTip('Overridden by the polarity stored in the file (.raw, mzML, mzXML, other vendor formats, and CandyCrunch .cc or .xlsx)')
        self.charge = _spin(1, 8, 1)
        self.charge.setToolTip('Highest absolute precursor charge considered for composition matching')
        self.inputs['modification'] = _combo(REDUCING_ENDS)
        self.inputs['modification'].setToolTip('How the glycans\' reducing end was prepared: reduced to the alditol, left free, or labeled. It sets the masses of the '
                                               'precursors and of the fragments that keep the reducing end; a run name that says it (e.g., 2AB) sets it when the run is added')
        self.inputs['mass_tag'] = _spin(-1000, 3000, 1, 4, ' Da')
        self.inputs['mass_tag'].setToolTip('Mass the reducing-end label adds to the free glycan')
        self.inputs['sample_prep'] = _combo(SAMPLE_PREPS)
        self.inputs['sample_prep'].setToolTip('Derivatization of the whole glycan, which sets the masses of its precursors and fragments')
        self.sialic = _combo(SIALIC_DERIVATIZATIONS)
        self.sialic.setToolTip(SIALIC_TIP)
        self.adducts = QComboBox()
        self.fill_main_adducts()
        # As wide as their longest choice, these made the panel wider than its view, which cut off its right edge (the hint, combo arrows, Restore defaults)
        for box in (self.inputs['glycan_class'], self.inputs['modification'], self.inputs['sample_prep'], self.sialic, self.adducts):
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.inputs['lc'] = _combo(LCS)
        self.inputs['lc'].setToolTip('Separation before MS, which the model takes as an input with the retention time (Other: e.g., HILIC). Direct infusion: no '
                                     'retention times, so the spectra of each precursor are pooled into one peak, quantified by precursor intensities')
        self.inputs['trap'] = _combo(TRAPS)
        self.inputs['trap'].setToolTip('The analyzer that records the fragment spectra (MS2), e.g., Linear ion trap for orbitrap MS1 with ion-trap MS2. The survey scan (MS1) analyzer is not a setting; it is '
                                       'read from the file. Overridden by the instrument stored in the file (.raw, mzML, mzXML, other vendor formats, and CandyCrunch .cc or .xlsx)')
        # Imported models are copies in the app's data folder, so they stay available wherever their file was; each experiment keeps its model
        self.model_dir = os.path.join(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation), 'models')
        self.model = _combo([('Built-in', None)] + [(os.path.splitext(os.path.basename(p))[0], p) for p in
                                                                   sorted(glob.glob(os.path.join(self.model_dir, '*.pt')), key = str.lower)])
        self.model.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.model.setToolTip('Model that predicts the structures. Import… adds a CandyCrunch model file (.pt): weights for the built-in vocabulary, or '
                              'weights saved with their own vocabulary ({"state_dict": ..., "glycans": [...]})')
        self.import_model_button = QPushButton('Import…')
        self.import_model_button.setToolTip('Adds a CandyCrunch model file (.pt) to the models to choose from')
        form.addRow('Glycans', self.inputs['glycan_class'])
        form.addRow('Ion mode', self.mode)
        form.addRow('Max. charge', self.charge)
        form.addRow('Reducing end', self.inputs['modification'])
        form.addRow('Tag mass', self.inputs['mass_tag'])
        form.addRow('Derivatization', self.inputs['sample_prep'])
        form.addRow('Sialic acid linkage', self.sialic)
        form.addRow('Chromatography', self.inputs['lc'])
        form.addRow('MS2 mass analyzer', self.inputs['trap'])
        layout.addLayout(form)
        self.sample_form = form
        # What the first run of the experiment shown set (_detect_run)
        self.detected = _label('', 'hint')
        self.detected.hide()
        layout.addWidget(self.detected)
        self.detections, self.detect_timer = mp.get_context('spawn').Queue(), QTimer(self)
        self.detect_timer.setInterval(200)
        self.detect_timer.timeout.connect(self.receive_detections)
        self.batch = QWidget()
        batch_layout = QVBoxLayout(self.batch)
        batch_layout.setContentsMargins(0, 0, 0, 0)
        batch_layout.addWidget(_label('Across runs'))
        form = QFormLayout()
        self.inputs['intra_cat_thresh'] = _spin(0.05, 10, 0.25, 2, ' min')
        self.inputs['intra_cat_thresh'].setToolTip('How far (in minutes) the retention time of a structure may drift between runs and still count as the same peak')
        self.inputs['top_n_isomers'] = _spin(1, 50, 1)
        self.inputs['top_n_isomers'].setToolTip('Isomer groups kept per composition in each run')
        self.inputs['n_jobs'] = _spin(1, max(1, os.cpu_count() or 1), 1)
        self.inputs['n_jobs'].setToolTip('Runs processed in parallel, and processes for fragment scoring and supporting peaks within a run; each needs its own memory')
        form.addRow('RT tolerance', self.inputs['intra_cat_thresh'])
        form.addRow('Isomers per composition', self.inputs['top_n_isomers'])
        batch_layout.addLayout(form)
        layout.addWidget(self.batch)
        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText('Advanced settings')
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.RightArrow)
        self.advanced_toggle.setAutoRaise(True)
        # Outside the advanced settings, so it is in view whatever is expanded; enabled whenever a setting differs from its default
        self.reset = QPushButton('Restore defaults')
        self.reset.setToolTip('Sets every setting of this experiment back to the CandyCrunch default, except the glycan class')
        toggle_row = QHBoxLayout()
        toggle_row.addWidget(self.advanced_toggle)
        toggle_row.addStretch(1)
        toggle_row.addWidget(self.reset)
        layout.addLayout(toggle_row)
        self.advanced = QWidget()
        form = QFormLayout(self.advanced)
        form.setContentsMargins(0, 0, 0, 0)
        self.inputs['rt_min'] = _spin(0, 1000, 1, 2, ' min')
        self.inputs['rt_max'] = _spin(0, 1000, 1, 2, ' min')
        self.inputs['rt_max'].setSpecialValueText('end of run')
        self.inputs['rt_min'].setToolTip('Spectra before this retention time are left out; at 0, runs longer than 25 min skip their first 2 min')
        self.inputs['rt_max'].setToolTip('Spectra after this retention time are left out; at end of run, in runs longer than 40 min, rows in the last 10% need a peak of their own over a low background')
        self.inputs['rt_diff'] = _spin(0.05, 10, 0.25, 2, ' min')
        self.inputs['rt_diff'].setToolTip('Maximum retention time difference to a peak apex that is still grouped with that peak')
        self.inputs['ppm_thresh'] = _spin(1, 5000, 10, 0, ' ppm')
        # One tolerance for precursors and ion-trap fragments: as a flat window of its value at m/z 1600, as the pipeline turns it into Da (MZ_REF)
        self.inputs['ppm_thresh'].valueChanged.connect(lambda v: self.inputs['ppm_thresh'].setToolTip(
            f'Precursors (MS1): the limit of the ppm error filter, and a flat {v * MZ_REF / 1e6:.2f} Da window (its value at m/z {MZ_REF}) for grouping spectra and matching compositions; '
            f'with orbitrap or TOF survey scans, the run\'s own narrower ppm window applies within it. Fragments (MS2): the same {v * MZ_REF / 1e6:.2f} Da window for ion-trap MS2; '
            f'orbitrap MS2 are annotated at 15 ppm and other MS2 (e.g., TOF) at 0.05 Da, unless Fragment tolerance sets another'))
        # Automatic: the MS2 analyzer's fragment tolerance; else the user's, in Da or ppm
        self.fragment_unit = _combo([('Automatic', None), ('Da', 'Da'), ('ppm', 'ppm')])
        self.fragment_unit.setToolTip('Fragments (MS2) are matched within this. Automatic: by the MS2 analyzer, orbitrap within 0.02 Da and 15 ppm, other MS2 (e.g., TOF) at 0.05 Da, and '
                                      'ion traps at the mass tolerance above')
        self.fragment_unit.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.fragment_value = _spin(0.001, 1000, 0.01, 3)
        # (3 decimals for Da, 1 for ppm, which keeps the box narrow)
        self.fragment_unit.currentIndexChanged.connect(lambda: (self.fragment_value.setDecimals(1 if self.fragment_unit.currentData() == 'ppm' else 3),
                                                                self.fragment_value.setMinimum(0.1 if self.fragment_unit.currentData() == 'ppm' else 0.001)))
        self.fragment_unit.currentIndexChanged.connect(lambda: (self.advanced_form.setRowVisible(self.fragment_value, self.fragment_unit.currentData() is not None), self.fragment_value.setValue(
            {'Da': 0.02, 'ppm': 20.0}.get(self.fragment_unit.currentData(), self.fragment_value.value())), self.fragment_value.setSuffix(f' {self.fragment_unit.currentData()}')))
        self.inputs['pred_thresh'] = _spin(0, 1, 0.005, 3)
        self.inputs['pred_thresh'].setToolTip('Minimum probability the model gives a structure among the isomers of its composition (not the calibrated '
                                              'confidence reported per peak)')
        self.inputs['crumbs_thresh'] = _spin(0, 100, 1, 1)
        self.inputs['crumbs_thresh'].setToolTip('A peak is only kept if its fragment score exceeds this (2 lower for files with orbitrap or TOF survey scans). The fragment score sums, over the '
                                                '15 most intense deisotoped fragment peaks, how many fragments of a structure of the precursor\'s composition each one matches '
                                                '(up to two cleavages): fragment evidence that the peak is that glycan, independent of the model')
        self.inputs['extra_thresh'] = _spin(0, 1, 0.05, 2)
        self.inputs['extra_thresh'].setToolTip('Model probability from which structures of another glycan class are allowed')
        self.inputs['frag_num'] = _spin(1, 1000, 10)
        self.inputs['frag_num'].setToolTip('Number of top fragments reported per spectrum')
        self.inputs['supplement'] = QCheckBox('Impute biosynthetic intermediates')
        self.inputs['supplement'].setToolTip('Builds the biosynthetic network of the run\'s glycans and assigns its intermediates missing from the results to the spectra '
                                             'they fit')
        self.inputs['experimental'] = QCheckBox('Search databases for unexplained peaks')
        self.inputs['experimental'].setToolTip('Peaks the model leaves without a structure get the database glycans of their mass (of the taxon below) as candidates')
        self.inputs['get_missing'] = QCheckBox('Keep peaks without a structure')
        self.inputs['get_missing'].setToolTip('Also reports peaks whose mass fits a glycan composition but that have no structure, by their composition')
        self.inputs['taxonomy_level'] = QComboBox()
        self.inputs['taxonomy_level'].addItems(TAXONOMY_LEVELS)
        self.inputs['taxonomy_level'].setToolTip('Taxonomic level of the taxon below, whose glycans supply candidate compositions and database structures')
        self.inputs['taxonomy_filter'] = QLineEdit()
        self.inputs['taxonomy_filter'].setToolTip('Only glycans of this taxon, at the taxonomic level above (e.g., Mammalia for Class, Homo_sapiens for Species), supply candidate compositions and database structures')
        self.taxa = QCompleter([])
        self.taxa.setCaseSensitivity(Qt.CaseInsensitive)
        self.taxa.setFilterMode(Qt.MatchContains)
        self.inputs['taxonomy_filter'].setCompleter(self.taxa)
        # The user's own glycan database, read when loaded (read_glycan_database) and kept with the experiment and the session as its glycans, so that it
        # needs its file only once; never in QSettings, as it describes these samples
        self.database = _combo([("glycowork's", None), ('Mine only', 'only'), ("glycowork's and mine", 'add')])
        self.database.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.database.setToolTip('Where candidate structures and compositions come from. Mine: a list of yours (.txt, .csv, .tsv, or .xlsx, one glycan per line or row: '
                                 'structures as IUPAC-condensed, WURCS, GlycoCT, or GlyTouCan IDs, and compositions such as H5N4F1), in place of glycowork\'s database '
                                 '(only your glycans are reported) or beside it. Structures the model does not know are found by their fragments')
        self.database_button = QPushButton('Load list…')
        self.database_button.setToolTip('Reads a list of glycans: a .txt file with one per line, or a .csv, .tsv, or .xlsx file with one per row')
        self.database_note = _label('', 'hint')
        self.database_glycans, self.database_file = None, None
        form.addRow('RT from', self.inputs['rt_min'])
        form.addRow('RT until', self.inputs['rt_max'])
        form.addRow('Peak width', self.inputs['rt_diff'])
        form.addRow('Mass tolerance', self.inputs['ppm_thresh'])
        form.addRow('Fragment tolerance', self.fragment_unit)
        form.addRow('', self.fragment_value)
        form.addRow('Main adduct', self.adducts)
        form.addRow('Min. model probability', self.inputs['pred_thresh'])
        form.addRow('Fragment score above', self.inputs['crumbs_thresh'])
        form.addRow('Cross-class model probability', self.inputs['extra_thresh'])
        form.addRow('Top fragments', self.inputs['frag_num'])
        form.addRow('Parallel processes', self.inputs['n_jobs'])
        form.addRow(self.inputs['supplement'])
        form.addRow(self.inputs['experimental'])
        form.addRow(self.inputs['get_missing'])
        form.addRow('Taxonomic level', self.inputs['taxonomy_level'])
        form.addRow('Taxon', self.inputs['taxonomy_filter'])
        # (the note on a row of its own, as beside the labels it widened the panel past its pane)
        form.addRow('Glycan database', self.database)
        form.addRow('', self.database_button)
        form.addRow(self.database_note)
        self.advanced_form = form
        grid = QGridLayout()
        self.filter_boxes = {}
        for n, name in enumerate(FILTER_CHOICES):
            self.filter_boxes[name] = QCheckBox(name)
            grid.addWidget(self.filter_boxes[name], n // 3, n % 3)
        form.addRow(_label('Ignore compositions containing', 'hint'))
        form.addRow(grid)
        form.addRow('Model', self.model)
        form.addRow('', self.import_model_button)
        self.advanced.setVisible(False)
        layout.addWidget(self.advanced)
        layout.addStretch(1)
        self.setWidget(body)
        # Opened, the advanced settings scroll into view (they opened below the window's edge, so nothing seemed to happen)
        self.advanced_toggle.toggled.connect(lambda on: (self.advanced.setVisible(on), self.advanced_toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow),
                                                         on and QTimer.singleShot(0, lambda: self.verticalScrollBar().setValue(self.advanced_toggle.y() - 8))))
        self.inputs['modification'].currentIndexChanged.connect(lambda: self.sample_form.setRowVisible(self.inputs['mass_tag'], self.inputs['modification'].currentData() == 'custom'))
        self.reset.clicked.connect(lambda: self.set_values(DEFAULTS))
        self.mode.currentIndexChanged.connect(self.fill_main_adducts)
        self.adducts.currentIndexChanged.connect(lambda: self.advanced_toggle.setText(f'Advanced settings ({self.adducts.currentData()})' if self.adducts.currentData() else 'Advanced settings'))
        self.import_model_button.clicked.connect(self.import_model)
        self.database.activated.connect(lambda: self.database.currentData() and not self.database_glycans and self.load_database())
        self.database.currentIndexChanged.connect(lambda: [self.advanced_form.setRowVisible(w, self.database.currentData() is not None) for w in (self.database_button, self.database_note)])
        self.database_button.clicked.connect(self.load_database)
        self.model_checked.connect(self.model_imported)
        self.remove.clicked.connect(self.remove_selected)
        self.experiment_button.clicked.connect(lambda: self.move_runs([item for item in self.files.selectedItems() if item.parent() is not None],
                                                                      self.add_experiment(self.values()), rename = True))
        # Only while the run list has focus, else Delete in any other widget would remove the selected runs
        QShortcut(QKeySequence.Delete, self.files, self.remove_selected).setContext(Qt.WidgetShortcut)
        self.files.currentItemChanged.connect(lambda: self.show_experiment(self.current_experiment()))
        self.files.itemChanged.connect(self.rename_experiment)
        self.files.customContextMenuRequested.connect(self.files_menu)
        self.files_changed.connect(lambda: self.show_experiment(self.current_experiment()))
        self.files_changed.connect(lambda: self.file_hint.setVisible(self.files.topLevelItemCount() == 0))
        self.files_changed.connect(lambda: self.files.setFixedHeight(min(240, max(110, 6 + max(self.files.sizeHintForRow(0), self.files.fontMetrics().height() + 4) * sum(
            self.files.topLevelItem(i).childCount() + 1 for i in range(self.files.topLevelItemCount()))))))
        for widget in list(self.inputs.values()) + list(self.filter_boxes.values()) + [self.mode, self.charge, self.sialic, self.adducts, self.model, self.database,
                                                                                    self.fragment_unit, self.fragment_value]:
            getattr(widget, {QComboBox: 'currentIndexChanged', ElidedComboBox: 'currentIndexChanged', QCheckBox: 'toggled', QLineEdit: 'textChanged'}.get(type(widget), 'valueChanged')).connect(
                lambda *_: self.reset.setEnabled(any(v != DEFAULTS.get(k, v) for k, v in self.values().items())))
        self.set_values(DEFAULTS)
        self.batch.setVisible(False)

    def current_experiment(self):
        """The experiment of the current item, else the last one"""
        item = self.files.currentItem() or self.files.topLevelItem(self.files.topLevelItemCount() - 1)
        return item if item is None or item.parent() is None else item.parent()

    def add_experiment(self, settings, name = None):
        names = {self.files.topLevelItem(i).text(0) for i in range(self.files.topLevelItemCount())}
        item = QTreeWidgetItem([name or next(f'Experiment {n}' for n in itertools.count(1) if f'Experiment {n}' not in names)])
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        item.settings = settings
        self.files.addTopLevelItem(item)
        item.setExpanded(True)
        return item

    def show_experiment(self, item):
        """Keeps the panel's values with the experiment they were shown for, then shows the settings of item"""
        if self.shown is not None and self.files.indexOfTopLevelItem(self.shown) >= 0:
            self.shown.settings = self.values()
        self.shown = item
        if item is not None:
            self.set_values(item.settings)
        self.sample_heading.setText('Sample' if item is None else f'Sample: {item.text(0)}')
        self.batch.setVisible(item is not None and item.childCount() > 1)
        self.detected.setText(getattr(item, 'note', ''))
        self.detected.setVisible(bool(self.detected.text()))

    def rename_experiment(self, item):
        if item.parent() is not None:
            return
        others = {self.files.topLevelItem(i).text(0) for i in range(self.files.topLevelItemCount()) if self.files.topLevelItem(i) is not item}
        name = item.text(0).strip() or 'Experiment'
        name = next(x for x in itertools.chain([name], (f'{name} {n}' for n in itertools.count(2))) if x not in others)
        if name != item.text(0):
            item.setText(0, name)
        elif item is self.shown:
            self.sample_heading.setText(f'Sample: {name}')

    def move_runs(self, runs, experiment, rename = False):
        """Moves runs into experiment and shows it; experiments they leave empty are removed"""
        sources = [run.parent() for run in runs]
        for run in runs:
            run.parent().takeChild(run.parent().indexOfChild(run))
            experiment.addChild(run)
        self.files.setCurrentItem(experiment)
        for source in sources:
            if source is not experiment and not source.childCount() and self.files.indexOfTopLevelItem(source) >= 0:
                self.files.takeTopLevelItem(self.files.indexOfTopLevelItem(source))
        self.files_changed.emit()
        if rename:
            self.files.editItem(experiment, 0)

    def files_menu(self, position):
        runs = [item for item in self.files.selectedItems() if item.parent() is not None]
        if not runs:
            return
        menu = QMenu(self)
        for i in range(self.files.topLevelItemCount()):
            if all(run.parent() is self.files.topLevelItem(i) for run in runs):
                continue
            menu.addAction(f'Move to {self.files.topLevelItem(i).text(0)}',
                           lambda experiment = self.files.topLevelItem(i): self.move_runs(runs, experiment))
        menu.addAction('Move to a new experiment',
                       lambda: self.move_runs(runs, self.add_experiment(self.values()), rename = True))
        menu.exec(self.files.viewport().mapToGlobal(position))

    def select_experiment(self, name):
        found = self.files.findItems(name, Qt.MatchExactly)
        if found and found[0] is not self.current_experiment():
            self.files.setCurrentItem(found[0])

    def set_experiments(self, experiments):
        """Shows the experiments of saved results: their runs and the settings they were predicted with"""
        self.shown = None
        self.files.blockSignals(True)
        self.files.clear()
        self.files.blockSignals(False)
        for experiment in experiments:
            self.files.setCurrentItem(self.add_experiment(dict(experiment['settings']), experiment['name']))
            self.add_paths(experiment['files'], detect = False)
        self.files.setCurrentItem(self.files.topLevelItem(0))

    def add_paths(self, paths, detect = True):
        """Adds runs to the current experiment, or to a new one with the settings shown; detect: whether the first run of an experiment without runs sets
        what its file and name tell about the experiment's settings"""
        existing, target = set(self.paths()), self.current_experiment()
        empty = target is None or not target.childCount()
        # The runs the files and folders stand for (run_paths), of which those not in the list yet are added
        for file in run_paths(paths, SPECTRA_SUFFIXES + MALDI_SUFFIXES + ('.xlsx',)):
            if file not in existing:
                existing.add(file)
                if target is None:
                    target = self.add_experiment(self.values())
                item = QTreeWidgetItem([os.path.basename(file)])
                item.setData(0, Qt.UserRole, file)
                item.setToolTip(0, file)
                target.addChild(item)
        if target is not None and target is not self.current_experiment():
            self.files.setCurrentItem(target)
        self.files_changed.emit()
        path = target.child(0).data(0, Qt.UserRole) if detect and empty and target is not None and target.childCount() else None
        if path is not None and os.path.exists(path):
            # Read in a process of its own (seconds for a large file); a setting changed in the meantime is kept
            target.detecting = (path, self.values() if target is self.shown else dict(target.settings), time.time())
            mp.get_context('spawn').Process(target = _detect_run, args = (path, self.detections), daemon = True, name = 'CandyCrunch file check').start()
            # Until it answers, the note says that the run is being read (it gave no sign before, and a run started meanwhile used the old settings)
            target.note = f'Reading {os.path.basename(path)} for its ion mode, MS2 mass analyzer, and charge states…'
            if target is self.shown:
                self.detected.setText(target.note)
                self.detected.show()
            self.detect_timer.start()

    def receive_detections(self):
        """Sets what the first run of an experiment tells (_detect_run) on the experiment's settings the user has not changed since adding it: the ion mode,
        the analyzer, the highest precursor charge of at least 8% of all MS2 spectra (never below the default), and what the run's name names. Instrument
        charge calls on non-glycan ions spread thin over high charges: Bruker ion traps put 3-6 on 1-6% of the MS2 spectra of GSL glycan runs (z 1-2),
        while runs of glycans at z 4 have them on 11-15%"""
        while True:
            try:
                path, found, charges, n_ms2 = self.detections.get_nowait()
            except (queue.Empty, EOFError, OSError):
                break
            experiment = next((e for e in self.waiting() if e.detecting[0] == path), None)
            if experiment is None:
                continue
            before, current = experiment.detecting[1], self.values() if experiment is self.shown else dict(experiment.settings)
            del experiment.detecting
            mode = found.pop('mode', None)
            top = max([z for z, n in charges.items() if n >= max(3, 0.08 * n_ms2)] or [0])
            if mode or top:
                found['max_charge'] = (max(abs(DEFAULTS['max_charge']), min(top, 8)) if top else abs(current['max_charge'])) * (
                    -1 if (mode or ('negative' if current['max_charge'] < 0 else 'positive')) == 'negative' else 1)
            if found.get('modification') == 'unreduced':
                found.update(modification = 'custom', mass_tag = None)
            changed = {k: v for k, v in found.items() if current.get(k) == before.get(k) and current.get(k) != v}
            if experiment is self.shown:
                self.set_values({**current, **changed})
            else:
                experiment.settings = {**current, **changed}
            told = [f'{"negative" if v < 0 else "positive"} ions up to charge {abs(v)}' if k == 'max_charge' else
                    self.inputs[k].itemText(self.inputs[k].findData('unreduced' if k == 'modification' and v == 'custom' else v)) + (' MS2' if k == 'trap' else '') for k, v in changed.items() if k != 'mass_tag']
            experiment.note = f'Set from {os.path.basename(path)}: {", ".join(told)}' if told else ''
            if experiment is self.shown:
                self.detected.setText(experiment.note)
                self.detected.setVisible(bool(experiment.note))
        # A check whose process died never answers; after 2 min it is given up, so that a run waiting for it (MainWindow.run) starts
        for experiment in self.waiting():
            if time.time() - experiment.detecting[2] > 120:
                del experiment.detecting
                experiment.note = ''
                if experiment is self.shown:
                    self.detected.hide()
        if not self.waiting():
            self.detect_timer.stop()
            self.detections_done.emit()

    def waiting(self):
        """Experiments whose first run is still being read for its settings (add_paths)"""
        return [e for e in map(self.files.topLevelItem, range(self.files.topLevelItemCount())) if hasattr(e, 'detecting')]

    def add_example(self):
        """Adds the bundled example run once, as an experiment of its own with the default settings for its O-glycans"""
        if EXAMPLE_RUN not in self.paths():
            self.files.setCurrentItem(self.add_experiment({'glycan_class': 'O'}, 'Example'))
            self.add_paths([EXAMPLE_RUN])

    def import_model(self):
        """Checks a model file in a process of its own (the window never imports torch, which takes a few seconds), then adds it (model_imported)"""
        path, _ = QFileDialog.getOpenFileName(self, 'Import a CandyCrunch model', '', 'CandyCrunch models (*.pt *.pth);;All files (*)')
        if not path:
            return
        self.import_model_button.setEnabled(False)
        self.import_model_button.setText('Checking…')
        self.checker = ProcessPoolExecutor(1, mp_context = mp.get_context('spawn'))
        self.checker.submit(_check_model, path).add_done_callback(
            lambda future: self.model_checked.emit(path, None if future.exception() else future.result(), str(future.exception() or '')))

    def model_imported(self, path, structures, error):
        """Copies a checked model file into the app's model folder (under a new name if one is taken) and makes it the shown experiment's model"""
        self.checker.shutdown(wait = False)
        self.import_model_button.setEnabled(True)
        self.import_model_button.setText('Import…')
        if error:
            QMessageBox.warning(self, 'CandyCrunch', f'This model cannot be used: {error}')
            return
        stem, n = os.path.splitext(os.path.basename(path))[0], 1
        target = os.path.join(self.model_dir, f'{stem}.pt')
        while os.path.exists(target):
            n += 1
            target = os.path.join(self.model_dir, f'{stem}_{n}.pt')
        try:
            os.makedirs(self.model_dir, exist_ok = True)
            shutil.copyfile(path, target)
        except OSError as error:
            QMessageBox.warning(self, 'CandyCrunch', f'Could not copy the model into {self.model_dir}:\n{error}')
            return
        self.model.addItem(os.path.splitext(os.path.basename(target))[0], target)
        self.model.setItemData(self.model.count() - 1, f'{structures} structures; {target}', Qt.ToolTipRole)
        _set_combo(self.model, target)
        # The model choice is the last advanced setting: they open, and the panel scrolls down to it, so the imported model is seen to be chosen
        # (after the scroll to the top of the advanced settings that opening them queues)
        self.advanced_toggle.setChecked(True)
        QTimer.singleShot(0, lambda: self.ensureWidgetVisible(self.model))

    def load_database(self):
        """Reads a list of glycans as the experiment's own glycan database; a list that cannot be read is named in a message, and with none loaded the
        database is glycowork's again"""
        path, _ = QFileDialog.getOpenFileName(self, 'Load a glycan database', QSettings().value('folder', os.path.expanduser('~')),
                                              'Glycan lists (*.txt *.csv *.tsv *.xlsx);;All files (*)')
        if path:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                with IMPORT_LOCK:
                    glycans = read_glycan_database(path)
            except Exception as error:
                QMessageBox.warning(self, 'CandyCrunch', f'This list cannot be used: {error}')
                glycans = None
            finally:
                QApplication.restoreOverrideCursor()
            if glycans:
                # (compositions as text, which the session's JSON keeps and read_glycan_database reads back)
                self.set_database([format_composition(g) for g in glycans], os.path.basename(path), self.database.currentData() or DEFAULTS['database_mode'])
        if not self.database_glycans:
            self.database.setCurrentIndex(0)

    def set_database(self, glycans, file, mode):
        """Shows an experiment's own glycan database (None: glycowork's)"""
        self.database_glycans, self.database_file = glycans or None, file if glycans else None
        _set_combo(self.database, mode if glycans else None)
        for widget in (self.database_button, self.database_note):
            self.advanced_form.setRowVisible(widget, bool(glycans))
        # (a composition as format_composition writes it: Hex5HexNAc4dHex1)
        structures = sum('(' in g or not g[-1].isdigit() for g in glycans or [])
        compositions = len(glycans or []) - structures
        # (a long file name elided in the middle, as a word longer than the pane widens it)
        name = file if not file or len(file) <= 36 else f'{file[:17]}…{file[-18:]}'
        self.database_note.setText(f"{name or 'List'}: {structures} structure{'s' * (structures != 1)}, {compositions} composition{'s' * (compositions != 1)}" if glycans else 'No list loaded')
        self.database_note.setToolTip('\n'.join((glycans or [])[:40]) + ('\n…' if glycans and len(glycans) > 40 else ''))
        self.reset.setEnabled(any(v != DEFAULTS.get(k, v) for k, v in self.values().items()))

    def remove_selected(self):
        for item in self.files.selectedItems():
            if item.parent() is None:
                self.files.takeTopLevelItem(self.files.indexOfTopLevelItem(item))
            else:
                item.parent().removeChild(item)
        self.files_changed.emit()

    def experiments(self):
        """(name, paths, settings) of every experiment with runs, with the panel's values kept for the experiment they are shown for"""
        if self.shown is not None and self.files.indexOfTopLevelItem(self.shown) >= 0:
            self.shown.settings = self.values()
        items = [self.files.topLevelItem(i) for i in range(self.files.topLevelItemCount())]
        return [(e.text(0), [e.child(j).data(0, Qt.UserRole) for j in range(e.childCount())], e.settings) for e in items if e.childCount()]

    def paths(self):
        return [path for _, paths, _ in self.experiments() for path in paths]

    def fill_main_adducts(self):
        self.adducts.clear()
        for label, value in MAIN_ADDUCTS[self.mode.currentData()]:
            self.adducts.addItem(label, value)
        self.adducts.setToolTip(MAIN_ADDUCT_TIPS[self.mode.currentData()])

    def values(self):
        values = {}
        for key, widget in self.inputs.items():
            if isinstance(widget, QComboBox):
                values[key] = widget.currentData() if widget.currentData() is not None else widget.currentText()
            elif isinstance(widget, QCheckBox):
                values[key] = widget.isChecked()
            elif isinstance(widget, QLineEdit):
                values[key] = widget.text().strip()
            else:
                values[key] = widget.value()
        values['max_charge'] = self.charge.value() * (-1 if self.mode.currentData() == 'negative' else 1)
        values['filter_out'] = {name for name, box in self.filter_boxes.items() if box.isChecked()}
        values['modification'], values['mass_tag'] = ('custom', None) if values['modification'] == 'unreduced' else (values['modification'], values['mass_tag'] if values['modification'] == 'custom' else None)
        values['sialic_derivatization'] = self.sialic.currentData()
        values['fragment_tolerance'], values['fragment_ppm'] = {'Da': (self.fragment_value.value(), None), 'ppm': (None, self.fragment_value.value())}.get(
            self.fragment_unit.currentData(), (None, None))
        values['adducts'], values['run_anion'] = (None, self.adducts.currentData()) if self.mode.currentData() == 'negative' else (self.adducts.currentData(), None)
        values['model_file'] = self.model.currentData()
        mode = self.database.currentData()
        values['glycan_database'], values['database_mode'] = (list(self.database_glycans), mode) if mode and self.database_glycans else (None, DEFAULTS['database_mode'])
        values['database_file'] = self.database_file if values['glycan_database'] else None
        # Classes measured together, and reducing ends side by side, go to wrap_inference as a list
        if '+' in values['glycan_class']:
            values['glycan_class'] = values['glycan_class'].split('+')
        if '+' in values['modification']:
            values['modification'] = values['modification'].split('+')
        return values

    def set_values(self, values):
        # A list of classes the combo does not offer (from a session, or settings made outside the app) becomes a choice of its own; a list of one class is that class
        choice = values.get('glycan_class')
        if choice is not None:
            choice = choice if isinstance(choice, str) else '+'.join(sorted(set(choice), key = CLASS_ORDER.index))
            values = {**values, 'glycan_class': choice}
            if self.inputs['glycan_class'].findData(choice) < 0:
                names = {value: label for label, value in GLYCAN_CLASSES}
                self.inputs['glycan_class'].addItem(' and '.join(names[c] for c in choice.split('+')), choice)
        if isinstance(values.get('modification'), (list, tuple)):
            values = {**values, 'modification': '+'.join(values['modification'])}
        for key, widget in self.inputs.items():
            value = values.get(key, DEFAULTS.get(key))
            if value is None:
                continue
            if isinstance(widget, QComboBox):
                _set_combo(widget, value) if widget.findData(value) >= 0 else widget.setCurrentText(str(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QLineEdit):
                widget.setText(str(value))
            else:
                widget.setValue(value)
        charge = values.get('max_charge', DEFAULTS['max_charge'])
        _set_combo(self.mode, 'negative' if charge < 0 else 'positive')
        self.charge.setValue(abs(charge))
        for name, box in self.filter_boxes.items():
            box.setChecked(name in set(values.get('filter_out', DEFAULTS['filter_out'])))
        # A custom label without mass (as earlier versions saved a free reducing end) is shown as unreduced
        if values.get('modification') == 'custom' and not values.get('mass_tag'):
            _set_combo(self.inputs['modification'], 'unreduced')
        self.sample_form.setRowVisible(self.inputs['mass_tag'], self.inputs['modification'].currentData() == 'custom')
        # (a pair of products comes back from saved settings as a list, and Qt finds no pair by its content)
        sialic = values.get('sialic_derivatization')
        self.sialic.setCurrentIndex(next((i for i, (_, v) in enumerate(SIALIC_DERIVATIZATIONS) if v == (tuple(sialic) if isinstance(sialic, list) else sialic)), 0))
        unit = 'ppm' if values.get('fragment_ppm') else 'Da' if values.get('fragment_tolerance') else None
        _set_combo(self.fragment_unit, unit)
        self.advanced_form.setRowVisible(self.fragment_value, unit is not None)
        if unit is not None:
            self.fragment_value.setValue(values['fragment_ppm' if unit == 'ppm' else 'fragment_tolerance'])
        adducts = values.get('run_anion') or values.get('adducts')
        self.adducts.setCurrentIndex(max(self.adducts.findData(adducts if isinstance(adducts, str) or not adducts else adducts[0]), 0) if adducts else 0)
        # A model from a session or the last run that is not in the list is added if its file still exists, else the built-in model is shown
        model = values.get('model_file')
        if model and self.model.findData(model) < 0 and os.path.exists(model):
            self.model.addItem(os.path.splitext(os.path.basename(model))[0], model)
        self.model.setCurrentIndex(max(self.model.findData(model), 0) if model else 0)
        self.set_database(values.get('glycan_database'), values.get('database_file'), values.get('database_mode', DEFAULTS['database_mode']))


class ResultsView(QWidget):
    """Result tables with SNFG drawings, a detail pane for the selected glycan peak, its annotated MS2 spectrum, a glycan map, and curation"""
    # The Runs tab of a batch: its columns and their tooltips
    RUNS = {'Run': 'Click a run to show its table',
            'Peaks': 'Glycan peaks of the run (excluded ones left out); red: far from the other runs',
            'MS1 only': 'Peaks found by their MS1 signal alone, at the m/z and retention time of a glycan that other runs show by MS2',
            'Spectra': 'MS2 spectra pooled into its glycan peaks; red: far from the other runs',
            'Confidence': 'Median confidence of its glycan structures; red: far from the other runs',
            'ppm': 'Median precursor mass error (ppm) of its peaks with MS2; red: far from the other runs, a mass calibration that was off',
            'Signal': 'Summed MS1 signal of its glycan peaks (integrated isotope envelopes; precursor intensities without survey scans), how much glycan the run '
                      'shows; red: far from the other runs, such as a failed injection or a sample of another amount',
            'RT shift': 'Median minutes by which its glycans elute later (+) or earlier (-) than in the run the others were aligned to, which the alignment took out'}
    open_in_crumbs = Signal(object)
    status = Signal(str)
    experiment_shown = Signal(str)
    # What a misprediction report sends about the peak shown (peak_report)
    report_peak = Signal(object)
    # dirty was set or cleared
    curation_changed = Signal()
    # (path, error or '') of an export drawn in the background (_draw_in_background)
    exported = Signal(str, str)
    # (experiment, what fill_transitions returned, error or '') of Add glycans…
    glycans_added = Signal(object, object, str)

    def __init__(self, images):
        super().__init__()
        self.images, self.payload, self.frame, self.row, self.source, self.glytoucan = images, None, None, None, None, None
        self.alternative, self.ms3_groups, self.ms3_args, self.support_highlight, self.dirty, self.drawing_of = None, [], None, None, False, None
        self.quant_source = None
        top = QHBoxLayout()
        top.setContentsMargins(8, 6, 8, 4)
        # About 16 and 24 characters wide, not as wide as their longest name: run names of 50 characters squeezed the filter box next to them to a few pixels
        # in a 1280 px window; their lists still show every name in full, and the run shown is the tooltip
        self.experiment, self.dataset = ElidedComboBox(middle = True), ElidedComboBox(middle = True)
        for box, length in ((self.experiment, 16), (self.dataset, 24)):
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(length)
            box.setMinimumWidth(90)
        self.experiment.setToolTip('Experiments are predicted and harmonized separately')
        self.dataset.currentTextChanged.connect(self.dataset.setToolTip)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Filter by structure, composition, m/z, GlyTouCan ID, or notes')
        self.search.setToolTip(self.search.placeholderText())
        self.search.setMinimumWidth(110)
        self.search.setClearButtonEnabled(True)
        self.counter = _label('', 'hint')
        # Glycans the user knows are in the samples but the results lack (in some runs of a batch, or all), quantified from the runs' survey scans
        self.add_glycans = QPushButton('Add glycans…')
        self.add_glycans.setToolTip("Quantify glycans you know are in the samples but the results lack, from the runs' survey scans: a transition list (.csv, .tsv, "
                                    'or .xlsx; a Skyline transition list works) with a glycan (structure or composition, e.g., H5N4F1) or a precursor m/z with '
                                    'its charge, a retention time in minutes, and optionally an RT window (default 1 min)')
        self.add_glycans.clicked.connect(self.fill_glycans)
        self.glycans_added.connect(self.add_filled)
        self.export = QPushButton('Export')
        self.export_menu = QMenu(self)
        self.export.setMenu(self.export_menu)
        # its last action, the fragment table, only while a spectrum is annotated
        self.export_menu.aboutToShow.connect(lambda: self.export_menu.actions() and self.export_menu.actions()[-1].setEnabled(bool(self.spectrum.fragment_records)))
        top.addWidget(self.experiment)
        top.addWidget(self.dataset)
        top.addWidget(self.search, 1)
        top.addWidget(self.counter)
        top.addWidget(self.add_glycans)
        top.addWidget(self.export)
        self.model, self.proxy = TableModel(images), TableProxy()
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(58)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setHighlightSections(False)
        # Column widths from 200 rows (Qt's default 1000): the same widths, and a table of 3,000 rows opens in half the time
        self.table.horizontalHeader().setResizeContentsPrecision(200)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        # A right click on the Composition column's header switches the notation, as View > Compositions as does
        self.table.horizontalHeader().setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.horizontalHeader().customContextMenuRequested.connect(self.header_menu)
        self.structure_delegate, self.bar_delegate = StructureDelegate(images, self.table), BarDelegate(self.table)
        # Only while the table has focus, so Ctrl+C in the structure box still copies its text
        QShortcut(QKeySequence.Copy, self.table, self.copy_rows).setContext(Qt.WidgetShortcut)
        # Delete excludes the selected peak or includes it again, so a table can be curated from the keyboard
        QShortcut(QKeySequence.Delete, self.table, self.toggle_excluded).setContext(Qt.WidgetShortcut)
        # Ctrl+F (Cmd+F) goes to the filter box, its text selected to type over
        QShortcut(QKeySequence.Find, self, lambda: (self.search.setFocus(), self.search.selectAll()))
        # Detail pane: drawing, facts, alternatives, and curation of the selected peak
        info = QWidget()
        info_layout = QVBoxLayout(info)
        info_layout.setContentsMargins(10, 8, 10, 8)
        self.drawing = QLabel()
        self.drawing.setAlignment(Qt.AlignCenter)
        self.drawing.setMinimumHeight(90)
        # Its width comes from the pane, never from the drawing shown (a wide drawing widened the pane's content beyond its view, which cut it off)
        self.drawing.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        # A read-only text box rather than a label: IUPAC strings have no spaces to wrap at, and copying must give the plain string
        self.structure = QPlainTextEdit()
        self.structure.setReadOnly(True)
        self.structure.setFrameShape(QFrame.NoFrame)
        self.structure.setWordWrapMode(QTextOption.WrapAnywhere)
        self.structure.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.structure.viewport().setAutoFillBackground(False)
        self.structure.document().documentLayout().documentSizeChanged.connect(
            lambda size: self.structure.setFixedHeight(int(size.height() * self.structure.fontMetrics().lineSpacing()) + 10))
        self.composition = QLabel()
        self.composition.setStyleSheet('font-weight: 600')
        self.facts = QLabel()
        self.facts.linkActivated.connect(self.open_fact_link)
        self.facts.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.facts.setWordWrap(True)
        self.alternatives = QListWidget()
        self.alternatives.setIconSize(QSize(170, 40))
        # As high as its candidates, more where the pane has room: with a vertical policy of Ignored, the details above it lost its height at their foot
        self.alternatives.setSizeAdjustPolicy(QListWidget.AdjustToContents)
        self.alternatives.setToolTip('Click a candidate to annotate the spectrum with it; double-click to assign it to this peak')
        actions = QGridLayout()
        self.assign, self.custom, self.exclude, self.crumbs = QPushButton('Assign candidate'), QPushButton('Enter structure…'), QPushButton('Exclude'), QPushButton('Open in CandyCrumbs')
        self.assign.setToolTip('Make the selected candidate this peak\'s structure in the table and its exports')
        self.custom.setToolTip('Assign a structure that is not among the candidates')
        self.exclude.setToolTip(f'Leave this peak out of exports ({QKeySequence(QKeySequence.Delete).toString(QKeySequence.NativeText)} in the table)')
        self.crumbs.setToolTip('Annotate this spectrum with any structure or setting in the CandyCrumbs tab (from the MS3 tab: the MS3 spectrum shown)')
        actions.addWidget(self.assign, 0, 0)
        actions.addWidget(self.custom, 0, 1)
        actions.addWidget(self.exclude, 1, 0)
        actions.addWidget(self.crumbs, 1, 1)
        # With the other actions on this peak: in the spectrum controls it left the chart's toolbar too little room, which hid pan and zoom
        self.report_button = QPushButton('Report misprediction…')
        self.report_button.setToolTip('Sends this peak (its MS2 and MS3 spectra, CandyCrunch\'s predictions and scores, and the settings) to the CandyCrunch '
                                      'developers, with what is wrong about it, so that CandyCrunch can learn from it')
        self.report_button.setEnabled(False)
        actions.addWidget(self.report_button, 2, 0, 1, 2)
        info_layout.addWidget(self.drawing)
        info_layout.addWidget(self.structure)
        info_layout.addWidget(self.composition)
        info_layout.addWidget(self.facts)
        info_layout.addWidget(_label('Candidates'))
        info_layout.addWidget(self.alternatives, 1)
        self.info_scroll = QScrollArea()
        self.info_scroll.setWidgetResizable(True)
        self.info_scroll.setFrameShape(QFrame.NoFrame)
        self.info_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.info_scroll.setWidget(info)
        self.info_scroll.installEventFilter(self)
        # The curation buttons stay in view below the details, which scroll if they must (inside them, the buttons were out of view at 1440 x 900)
        actions.setContentsMargins(10, 0, 10, 8)
        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.addWidget(self.info_scroll, 1)
        details_layout.addLayout(actions)
        self.spectrum = SpectrumPanel()
        self.spectrum_file = ElidedComboBox(middle = True)
        self.spectrum_file.setToolTip('Run whose MS2 spectrum is shown for this feature')
        # About 16 characters wide, not its longest run name (the list shows them in full): 50-character names made the window at least 1430 px wide
        self.spectrum_file.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.spectrum_file.setMinimumContentsLength(16)
        self.spectrum_file.setMinimumWidth(90)
        self.spectrum.controls.insertWidget(1, self.spectrum_file)
        QWidget.setTabOrder(self.spectrum_file, self.spectrum.tolerance)
        # MS3 spectra of the selected peak, pooled per isolated MS2 fragment, annotated as fragments of that fragment
        self.ms3_panel, self.ms3_fragment, self.ms3_tab = SpectrumPanel(), ElidedComboBox(), QSplitter(Qt.Vertical)
        self.ms3_fragment.setToolTip('MS2 fragment whose MS3 spectra are shown (pooled)')
        self.ms3_fragment.setMinimumWidth(90)
        self.ms3_panel.controls.insertWidget(1, self.ms3_fragment)
        QWidget.setTabOrder(self.ms3_fragment, self.ms3_panel.tolerance)
        self.ms3_tab.addWidget(self.ms3_panel)
        self.ms3_tab.addWidget(self.ms3_panel.fragment_page)
        self.ms3_tab.setSizes([320, 120])
        self.map, self.across, self.quant = ChartView(palette = PALETTE), ChartView(palette = PALETTE), QuantPanel()
        # a right click saves or edits either chart, in any format viscose writes; the map drawn again on a light page (in a dark window, its grays were the
        # dark page's)
        self.map.file, self.across.file = lambda: os.path.join(QSettings().value('folder', os.path.expanduser('~')), 'glycan_map.png'), lambda: os.path.join(QSettings().value('folder', os.path.expanduser('~')), 'across_runs.png')
        self.map.export = lambda: self.draw_map(vc.Figure(self.map.figure.width / 72, self.map.figure.height / 72, PALETTE))
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.spectrum, 'MS2 spectrum')
        self.tabs.addTab(self.spectrum.fragment_page, 'Fragments')
        self.tabs.addTab(self.ms3_tab, 'MS3 spectrum')
        self.tabs.setTabVisible(2, False)
        self.tabs.addTab(self.quant, 'Quantification')
        self.tabs.addTab(self.map, 'Glycan map')
        self.tabs.addTab(self.across, 'Across runs')
        # A batch's runs side by side, so that a run far from the others (a failed injection, mass calibration or chromatography that was off) shows before
        # its glycans are compared
        self.run_table = QTableWidget(0, len(self.RUNS))
        self.run_table.setHorizontalHeaderLabels(list(self.RUNS))
        for k, tip in enumerate(self.RUNS.values()):
            self.run_table.horizontalHeaderItem(k).setToolTip(tip)
        self.run_table.verticalHeader().setVisible(False)
        self.run_table.horizontalHeader().setHighlightSections(False)
        # (the numbers as wide as they need, and the run names the rest, shortened in their middle where the pane is narrow: fit_runs)
        self.run_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.run_table.installEventFilter(self)
        self.run_table.setTextElideMode(Qt.ElideMiddle)
        self.run_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.run_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.run_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.run_table.setAlternatingRowColors(True)
        self.run_table.setWordWrap(False)
        self.run_table.cellClicked.connect(lambda r, _: _set_combo(self.dataset, self.run_table.item(r, 0).text()))
        self.tabs.addTab(self.run_table, 'Runs')
        self.references = QTextBrowser()
        self.references.setOpenExternalLinks(True)
        self.tabs.addTab(self.references, 'References')
        bottom = QSplitter(Qt.Horizontal)
        bottom.addWidget(details)
        bottom.addWidget(self.tabs)
        bottom.setStretchFactor(1, 1)
        bottom.setSizes([380, 900])
        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.addWidget(self.table)
        self.splitter.addWidget(bottom)
        self.splitter.setSizes([360, 460])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.splitter, 1)
        self.experiment.currentIndexChanged.connect(self.show_experiment)
        self.dataset.currentIndexChanged.connect(lambda: self.show_dataset())
        self.search.textChanged.connect(self.filter)
        # A filter that hides every peak empties the detail pane, which kept showing the hidden peak (Exclude and Assign acted on it, and cleared the
        # filter); once peaks match again, the first one is shown
        self.search.textChanged.connect(lambda: self.table.selectionModel().hasSelection() or self.select_row(
            self.proxy.mapToSource(self.proxy.index(0, 0)).row() if self.proxy.rowCount() else None))
        self.table.selectionModel().selectionChanged.connect(self.selection_changed)
        self.table.customContextMenuRequested.connect(self.context_menu)
        # A candidate chosen by click or arrow key is annotated, and Assign candidate assigns it; without one chosen, Assign candidate is disabled (it did
        # nothing, and after arrow keys it assigned a candidate other than the one the spectrum showed)
        self.assign.setEnabled(False)
        self.alternatives.currentItemChanged.connect(lambda item: (self.assign.setEnabled(item is not None), item is not None and self.pick_alternative(item)))
        self.alternatives.itemDoubleClicked.connect(lambda item: self.curate(item.data(Qt.UserRole), 'reassigned'))
        self.assign.clicked.connect(lambda: self.alternatives.currentItem() and self.curate(self.alternatives.currentItem().data(Qt.UserRole), 'reassigned'))
        self.custom.clicked.connect(self.enter_structure)
        self.exclude.clicked.connect(self.toggle_excluded)
        self.crumbs.clicked.connect(self.send_to_crumbs)
        self.report_button.clicked.connect(lambda: self.report_peak.emit(self.peak_report()))
        self.spectrum_file.currentIndexChanged.connect(self.show_source)
        self.spectrum.ms3_clicked.connect(self.open_ms3)
        self.spectrum.support_hovered.connect(lambda highlight: (setattr(self, 'support_highlight', highlight), self.row is not None and self.update_drawing()))
        self.ms3_fragment.currentIndexChanged.connect(self.annotate_ms3)
        self.tabs.currentChanged.connect(lambda: self.tabs.currentWidget() is self.ms3_tab and self.annotate_ms3())
        self.tabs.currentChanged.connect(lambda: self.row is not None and self.tabs.currentWidget() in (self.map, self.across) and self.draw_selection())
        self.tabs.currentChanged.connect(lambda: self.row is not None and self.tabs.currentWidget() is self.quant and self.show_quant())
        self.quant.run.currentIndexChanged.connect(self.show_quant)
        self.quant.edited.connect(self.integrate)
        self.quant.picked.connect(self.go_to_peak)
        self.exported.connect(lambda path, error: QMessageBox.critical(self, 'Export', f'Could not write {path}:\n{error}') if error else self.status.emit(f'Exported {os.path.basename(path)}'))
        self.map_points, self.map_chromatogram = None, None
        self.map.canvas.pressed.connect(self.map_pressed)
        self.curation_changed.connect(self.show_runs)
        images.ready.connect(self.image_ready)

    @property
    def dirty(self):
        """Whether the results hold curation (structures, exclusions, integrations) that is not saved yet"""
        return self._dirty

    @dirty.setter
    def dirty(self, value):
        self._dirty = value
        self.curation_changed.emit()

    def set_results(self, session):
        """Takes a worker result or a saved session (older ones hold a single experiment); tables are kept with m/z as a column and get the curation columns once"""
        if 'experiments' not in session:
            session = {'experiments': [{'name': 'Experiment 1', **{k: session[k] for k in ('files', 'settings', 'tables', 'features')}}],
                       **{k: v for k, v in session.items() if k not in ('files', 'settings', 'tables', 'features')}}
        for experiment in session['experiments']:
            for label, (df, spectra) in experiment['tables'].items():
                df = df.reset_index() if df.index.name == 'm/z' else df
                # _top1 keeps the pipeline's structure, which ties a feature to its per-run rows however either of them is curated
                for column, empty in (('curation', ''), ('excluded', False), ('_top1', df.get('top1_pred'))):
                    if column not in df.columns:
                        df[column] = empty
                experiment['tables'][label] = (df, list(spectra) + [None] * (len(df) - len(spectra)))
            if experiment['features'] is not None:
                for column, empty in (('curation', ''), ('excluded', False), ('_top1', experiment['features'].get('top1_pred'))):
                    if column not in experiment['features'].columns:
                        experiment['features'][column] = empty
        self.session, self.dirty, self.linked = session, False, (None, {})
        self.experiment.blockSignals(True)
        self.experiment.clear()
        self.experiment.addItems([experiment['name'] for experiment in session['experiments']])
        self.experiment.blockSignals(False)
        self.experiment.setVisible(self.experiment.count() > 1)
        self.show_experiment()

    def show_experiment(self):
        """self.payload is the experiment shown: its files, settings, tables, and feature table"""
        payload = self.payload = self.session['experiments'][max(self.experiment.currentIndex(), 0)]
        # Orbitrap MS2 are annotated at 15 ppm, as their fragment errors scale with m/z. In GPST000548 (Q Exactive HF, fragments at -2 ppm median) it labeled
        # as many real fragments (labels minus those of m/z-shifted decoy spectra) as the pipeline's 0.02 Da, which CandyCrumbs applies to the singly charged
        # mass (0.01 m/z at z = 2), and 10% more with the peaks moved to -9 ppm (calibration offsets seen in orbitrap runs), where 0.01 Da or 10 ppm lost 30-50%
        # and 20 ppm added mostly decoy labels. TOF MS2 (fragments 10-40 ppm off) keep 0.05 Da until audited, ion traps the precursor window until audited
        # (or the fragment tolerance set for the experiment)
        settings = payload['settings']
        tolerance = ((settings['fragment_ppm'], 'ppm') if settings.get('fragment_ppm') else (settings['fragment_tolerance'], 'Da') if settings.get('fragment_tolerance') else
                     {'orbitrap': (15.0, 'ppm'), 'other': (0.05, 'Da')}.get(settings.get('trap'), (settings.get('ppm_thresh', DEFAULTS['ppm_thresh']) * MZ_REF / 1e6, 'Da')))
        for panel in (self.spectrum, self.ms3_panel):
            panel.set_tolerance(*tolerance)
        self.dataset.blockSignals(True)
        self.dataset.clear()
        if payload['features'] is not None and not payload['features'].empty:
            self.dataset.addItem(f'All {len(payload["tables"])} runs (feature table)', FEATURES)
        for label in payload['tables']:
            self.dataset.addItem(label, label)
        self.dataset.blockSignals(False)
        self.dataset.setVisible(self.dataset.count() > 1)
        batch = payload['features'] is not None and not payload['features'].empty
        self.tabs.setTabVisible(self.tabs.indexOf(self.run_table), batch)
        if not batch and self.tabs.currentWidget() is self.run_table:
            self.tabs.setCurrentIndex(0)
        self.show_runs()
        self.export_menu.clear()
        self.export_menu.addAction('Save this table…', self.export_table)
        if payload['features'] is not None:
            self.export_menu.addAction('Save all tables…', self.export_all)
        if batch:
            self.export_menu.addAction('Save batch report…', self.export_report)
        self.export_menu.addAction('Save MIRAGE report…', self.export_mirage)
        self.export_menu.addSeparator()
        self.export_menu.addAction('Save fragment table…', self.spectrum.export_fragments)
        self.show_dataset()
        self.experiment_shown.emit(payload['name'])

    def show_runs(self):
        """The Runs tab of a batch: per run its glycan peaks (excluded ones left out), those with MS1 signal only, MS2 spectra, median confidence and precursor
        mass error, summed glycan signal, and retention time shift against the run the others were aligned to; a value far from the other runs' is red"""
        features = (self.payload or {}).get('features')
        if features is None or features.empty:
            return
        with IMPORT_LOCK:
            from candycrunch.utils import acidic_count, rt_drift
        drift, reference, rows = features.attrs.get('rt_drift') or {}, features.attrs.get('rt_reference'), []
        for run, (df, _) in self.payload['tables'].items():
            df = df[~df['excluded'].astype(bool)]
            spectra = df['num_spectra'].fillna(0) if 'num_spectra' in df.columns else pd.Series(0, index = df.index)
            shift = (-float(np.median(rt_drift(drift[run], df['RT'], [acidic_count(c) for c in df['composition']]))) if run in drift and len(df) else
                     0.0 if run == reference else np.nan)
            rows.append([run, len(df), int((spectra == 0).sum()), int(spectra.sum()), df['confidence'].median() if 'confidence' in df.columns and df['confidence'].notna().any() else np.nan,
                         df.loc[spectra > 0, 'ppm_error'].median() if 'ppm_error' in df.columns else np.nan,
                         df['abundance'].sum(min_count = 1) if 'abundance' in df.columns else np.nan, shift])
        table = pd.DataFrame(rows, columns = list(self.RUNS))
        # Far from the other runs: from 4 runs on, more than 3.5 robust standard deviations from the batch's median (the signal on a log scale), and by more
        # than matters (a quarter of the median peaks or spectra, 0.1 of confidence, 5 ppm, twofold signal)
        far = {}
        for column, least in (('Peaks', None), ('Spectra', None), ('Confidence', 0.1), ('ppm', 5.0), ('Signal', 1.0)):
            x = table[column].astype(float)
            x = np.log2(x.where(x > 0)) if column == 'Signal' else x
            if x.count() < 4:
                far[column] = pd.Series(False, index = table.index)
                continue
            off = (x - x.median()).abs()
            far[column] = (off > 3.5 * 1.4826 * off.median()) & (off > (0.25 * x.median() if least is None else least))
        powers = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')
        self.run_table.setRowCount(len(table))
        for r, row in table.iterrows():
            for c, (column, value) in enumerate(row.items()):
                if c == 0:
                    text = value
                elif pd.isna(value):
                    text = ''
                elif column == 'Signal':
                    mantissa, power = f'{value:.2e}'.split('e')
                    text = f'{mantissa} × 10{str(int(power)).translate(powers)}'
                else:
                    text = f'{value:.2f}' if column == 'Confidence' else f'{value:+.1f}' if column in ('ppm', 'RT shift') else f'{value:,.0f}'
                item = QTableWidgetItem(text)
                item.setTextAlignment((Qt.AlignLeft if c == 0 else Qt.AlignRight) | Qt.AlignVCenter)
                item.setToolTip(f'{value} (click to show its table)' if c == 0 else '')
                if column in far and far[column][r]:
                    item.setForeground(QColor(THEME['candy']))
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    item.setToolTip('Far from the other runs: more than 3.5 robust standard deviations from their median')
                self.run_table.setItem(r, c, item)
        self.fit_runs()

    def fit_runs(self):
        """Gives the run names the room the numbers leave, but at least enough to tell the runs apart; the table then scrolls sideways"""
        header = self.run_table.horizontalHeader()
        rest = sum(max(self.run_table.sizeHintForColumn(k), header.sectionSizeHint(k)) for k in range(1, header.count()))
        narrow = self.run_table.maximumViewportSize().width() - rest < 130
        header.setSectionResizeMode(0, QHeaderView.Fixed if narrow else QHeaderView.Stretch)
        if narrow:
            header.resizeSection(0, 130)

    def current_frame(self):
        label = self.dataset.currentData()
        return self.payload['features'] if label == FEATURES else self.payload['tables'][label][0]

    def show_dataset(self, keep_row = None):
        label = self.dataset.currentData()
        if label is None:
            return
        df = self.current_frame()
        self.frame, self.row = df, None
        self.tabs.setTabVisible(self.tabs.indexOf(self.across), label == FEATURES)
        if label != FEATURES and self.tabs.currentWidget() is self.across:
            self.tabs.setCurrentIndex(0)
        with IMPORT_LOCK:
            from candycrunch.utils import mz_order
            from glycowork.motif.tokenization import calculate_adduct_mass
            from glycowork.motif.processing import canonicalize_composition
        structures = list(df['top1_pred'])
        compositions, shown = [_composition(c) for c in df['composition']], [_shown_composition(c) for c in df['composition']]
        # The filter finds a composition by its names and by its one-letter codes (H5N4F1A2), whichever notation the table shows
        shorthands = [canonicalize_composition(c, as_string = True) if isinstance(c, dict) and c else '' for c in df['composition']]
        notes_tip = ('Notes from the pipeline, adducts, and your curation. Same structure as the peaks at ...: a structure elutes as one peak, so all but one of '
                     'these rows are likely isomers whose spectra the model reads alike; their composition holds, and their confidence is lower. MS1 signal only: '
                     'found in this run by its m/z and retention time, its structure from the MS2 spectra of the runs named. Possible in-source fragment: an ion '
                     'that co-elutes with a larger glycan it is a fragment of, likely formed in the ion source. Features noted not compared are left out of group '
                     'comparisons')
        formulas = self.formulas(df)
        # Sorted by formula, the glycans go by their mass and the rows of one glycan (its charge states, adducts, and isomers) by RT; rows without a formula go last
        masses = {f: calculate_adduct_mass(f) for f in set(formulas) if f}
        by_mass = np.empty(len(df), dtype = int)
        by_mass[np.lexsort((df['RT'].to_numpy(dtype = float), [masses.get(f, np.inf) for f in formulas]))] = np.arange(len(df))
        columns = [{'title': 'Structure', 'kind': 'structure', 'raw': [s if isinstance(s, str) else None for s in structures],
                    'text': [s if isinstance(s, str) else '' for s in structures], 'image': [s if isinstance(s, str) else c or None for s, c in zip(structures, compositions)]},
                   {'title': 'Composition', 'kind': 'text', 'raw': [re.sub(r'\d+', lambda m: m.group().zfill(4), c) for c in shown], 'text': shown,
                    'search': [f'{c} {s}' for c, s in zip(compositions, shorthands)],
                    'tip': 'Monosaccharide composition; right-click here, or use View > Compositions as, to write it by names (Hex5HexNAc4dHex1) or by one-letter '
                    'codes (H5N4F1), in the tables and in exports'},
                   {'title': 'Formula', 'kind': 'text', 'raw': formulas, 'text': formulas, 'sort': [int(k) if f else None for k, f in zip(by_mass, formulas)],
                    'tip': 'Elemental formula of the neutral glycan as measured (reducing end and derivatization included), e.g., to extract its ions with any adduct '
                    'in Skyline or MZmine. Sorts by mass, then RT, so that a glycan\'s charge states, adducts, and isomers, and its isobars, stand together'},
                   # sorted by m/z, the rows of one ion (a composition and charge, whose m/z differ by noise) go by RT
                   dict(_number_column('m/z', df['m/z'], 4), sort = mz_order(df['m/z'], df['RT'], df['charge'].values, df['composition'].tolist()).tolist()),
                   _number_column('z', df['charge'], 0, 'Precursor charge')] + ([_number_column('RT', df['RT'], 2, 'Retention time (min)')] if self.timed(df) else [])
        if label == FEATURES:
            columns.append(_number_column('MS2 runs', df['n_files_ms2'], 0, 'Runs in which this feature has MS2 evidence'))
            short = _short_runs(list(self.payload['tables']))
            for run in self.payload['tables']:
                if run in df.columns:
                    column = _number_column(run, df[run], 2, f'Relative abundance in {run}: % of the summed abundance of the glycans this run reports (MS1 peak '
                                                             'areas, else precursor intensities). A pale bar: the run has MS1 signal of this glycan but no MS2 '
                                                             'spectrum of it, so it was found by its m/z and retention time')
                    evidence = list(df.get(f'evidence_{run}', [None] * len(df)))
                    top = max([v for v in column['raw'] if v is not None] or [1]) or 1
                    column['head'] = self.fontMetrics().elidedText(short[run], Qt.ElideMiddle, 120)
                    column.update(kind = 'bar', bar = [None if v is None else (v / top, e == 'ms1_only') for v, e in zip(column['raw'], evidence)],
                                  tips = [f'{t}% of the glycan signal in {run}' + ('; MS1 signal only, found by m/z and retention time (no MS2 spectrum in this run)'
                                                                                    if e == 'ms1_only' else '; with MS2 spectra in this run' if e == 'ms2' else '') if t else ''
                                          for t, e in zip(column['text'], evidence)])
                    columns.append(column)
            notes = ['; '.join(x for x in (f'not compared: {f}' if isinstance(f, str) and f else '', c) if isinstance(x, str) and x)
                     for f, c in zip(df.get('flag', [''] * len(df)), df['curation'])]
        else:
            abundance = 'rel_abundance' if 'rel_abundance' in df.columns else 'num_spectra'
            column = _number_column('Abundance' if abundance == 'rel_abundance' else 'Spectra', df[abundance], 2 if abundance == 'rel_abundance' else 0,
                                    'Relative abundance (%), from MS1 peak areas where the file has MS1 scans, else from precursor intensities; a pale bar: '
                                    'MS1 signal only, no MS2 spectrum')
            top = max([v for v in column['raw'] if v is not None] or [1]) or 1
            column.update(kind = 'bar', bar = [None if v is None else (v / top, n == 0) for v, n in zip(column['raw'], df['num_spectra'])])
            columns.append(column)
            if 'q_value' in df.columns:
                columns.append(_number_column('q', df['q_value'], 3, 'q-value of the glycan in the MALDI-TOF MS spectra: the share of false ones among those found at least as well, '
                                                                     'judged by masses no glycan has'))
            short = _short_runs([c.removeprefix('rel_abundance_') for c in df.columns if c.startswith('rel_abundance_')])
            columns += [_number_column(spectrum, df[f'rel_abundance_{spectrum}'], 2, f'Relative abundance (%) in the MS spectrum {spectrum} alone') |
                        {'head': self.fontMetrics().elidedText(name, Qt.ElideMiddle, 120)} for spectrum, name in short.items()]
            confidence = list(df.get('confidence', [None] * len(df)))
            column = _number_column('Confidence', confidence, 2, 'Probability that the structure shown is the glycan of the peak, as written (calibrated on '
                                                                 'curated test sets: of peaks at 0.8, about 8 in 10 have exactly this structure, and from 0.5 a '
                                                                 'structure is more likely right than wrong; none for a structure assigned by hand); hover a cell for '
                                                                 'what it weighs: the model, the fragments, diagnostic peaks, isomer peaks, and more')
            column['tips'] = [_confidence_html(c, t) for c, t in zip(confidence, df.get('confidence_terms', [None] * len(df)))]
            columns.append(column)
            columns.append(_number_column('Spectra', df['num_spectra'], 0, 'MS2 spectra pooled into this peak'))
            if 'ms3' in df.columns:
                columns.append(_number_column('MS3', [len({round(p) for p, _ in x}) if isinstance(x, list) and x else None for x in df['ms3']], 0,
                                              'MS2 fragments of this peak with MS3 spectra'))
            columns.append(_number_column('ppm', df.get('ppm_error', [None] * len(df)), 0, 'Precursor mass error'))
            notes = ['; '.join(str(x) for x in (n, f'adduct {a}' if isinstance(a, str) and a else '', c) if isinstance(x, str) and x)
                     for n, a, c in zip(df.get('notes', [''] * len(df)), df.get('adduct', [''] * len(df)), df['curation'])]
        ids = [g if isinstance(g, str) else '' for g in df.get('GlyTouCan_ID', [''] * len(df))]
        columns.append({'title': 'GlyTouCan', 'kind': 'text', 'raw': ids, 'text': ids})
        columns.append({'title': 'Notes', 'kind': 'text', 'raw': notes, 'text': notes, 'tip': notes_tip})
        sort_column, sort_order = self.table.horizontalHeader().sortIndicatorSection(), self.table.horizontalHeader().sortIndicatorOrder()
        sort_title = self.model.columns[sort_column]['title'] if 0 <= sort_column < len(self.model.columns) else None
        self.model.set_table(df, columns)
        for c, column in enumerate(columns):
            self.table.setItemDelegateForColumn(c, self.structure_delegate if column['kind'] == 'structure' else self.bar_delegate if column['kind'] == 'bar' else None)
        # A refresh after curation keeps the columns as they are, also as resized by hand; measuring them again took ~90% of its time
        if keep_row is None:
            self.table.resizeColumnsToContents()
            self.table.setColumnWidth(0, 250)
            for c, column in enumerate(columns):
                if column['kind'] == 'bar':
                    self.table.setColumnWidth(c, max(90, self.table.columnWidth(c)))
                elif column['title'] == 'Composition':
                    self.table.setColumnWidth(c, min(self.table.columnWidth(c), 210))
            # Another run or the feature table keeps the sort chosen before if it has that column (every switch sorted again), else by mass (the formula),
            # where the ions of a glycan stand together (by m/z, its [M-H]- and [M-2H]2- were far apart), or by m/z where no row has a formula
            titles = [c['title'] for c in columns]
            self.table.sortByColumn(titles.index(sort_title), sort_order) if sort_title in titles else self.table.sortByColumn(titles.index('Formula' if any(formulas) else 'm/z'), Qt.AscendingOrder)
        else:
            self.table.sortByColumn(sort_column, sort_order)
        self.filter(self.search.text())
        self.draw_map()
        self.select_row(keep_row if keep_row is not None else (self.proxy.mapToSource(self.proxy.index(0, 0)).row() if self.proxy.rowCount() else None))

    def filter(self, text):
        self.proxy.set_needle(text)
        shown, total = self.proxy.rowCount(), self.model.rowCount()
        excluded = sum(e for e, _ in self.model.marks)
        # Excluded peaks are left out of every export, so how many there are stays in view
        self.counter.setText((f'{total} glycan peak{"s" if total != 1 else ""}' if shown == total else f'{shown} of {total} glycan peak{"s" if total != 1 else ""}') + (f', {excluded} excluded' if excluded else ''))

    def select_row(self, row):
        if row is None:
            # An empty table (a run without glycan peaks) leaves nothing of the previous table's peak in the detail pane
            self.row, self.source, self.alternative, self.ms3_groups = None, None, None, []
            for button in (self.report_button, self.custom, self.exclude, self.crumbs):
                button.setEnabled(False)
            for widget in (self.structure, self.composition, self.facts, self.references, self.drawing, self.alternatives, self.ms3_fragment):
                widget.clear()
            self.spectrum_file.setVisible(False)
            if self.tabs.currentWidget() is self.ms3_tab:
                self.tabs.setCurrentIndex(0)
            self.tabs.setTabVisible(self.tabs.indexOf(self.ms3_tab), False)
            # A filter that matches nothing is told apart from a run without glycan peaks
            self.spectrum.show_message('No glycan peaks match the filter' if self.model.rowCount() else 'No glycan peaks to show')
            self.quant_source = None
            self.quant.show_message('No glycan peaks match the filter' if self.model.rowCount() else 'No glycan peaks to show')
            self.map.canvas.rings = []
            self.map.canvas.update()
            return
        index = self.proxy.mapFromSource(self.model.index(row, 0))
        if not index.isValid():
            self.search.clear()
            index = self.proxy.mapFromSource(self.model.index(row, 0))
        self.table.selectRow(index.row())
        self.table.scrollTo(index)

    def selection_changed(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.show_row(self.proxy.mapToSource(rows[0]).row())

    def feature_rows(self, row):
        """Per run with feature row (MS2 or MS1 signal), its rows of the run's table, the nearest first. The feature table keeps no link to them and sums
        what a run holds of the glycan (charge states and neighboring m/z clusters, also under another isomer's name), so they are the rows of its composition
        (without one, of its m/z) and reducing end, those of its structure and nearest in RT first, that add up to its abundance in the run, else the one row
        of that abundance, else the nearest; the run's RTs with its drift added, as the feature's RT is on the clock of the run the batch aligned the others
        to"""
        df = self.payload['features']
        if self.linked[0] is not df:
            self.linked = (df, {})
        if row in self.linked[1]:
            return self.linked[1][row]
        rows, drifts, structure, composition = {}, df.attrs.get('rt_drift', {}), df['_top1'].iat[row], df['composition'].iat[row]
        for run, (table, _) in self.payload['tables'].items():
            evidence = df[f'evidence_{run}'].iat[row] if f'evidence_{run}' in df.columns else None
            if not isinstance(evidence, str) or table.empty:
                continue
            named = (table['_top1'] == structure) if isinstance(structure, str) else table['_top1'].isna()
            near = table[[c == composition for c in table['composition']] if isinstance(composition, dict) else named & ((table['m/z'] - df['m/z'].iat[row]).abs() < 1)]
            if 'reducing_end' in df.columns and 'reducing_end' in near.columns:
                end = df['reducing_end'].iat[row]
                near = near[near['reducing_end'] == end if isinstance(end, str) else near['reducing_end'].isna()]
            rts = near['RT'] + (rt_drift(drifts[run], near['RT'].values, [acidic_count(c) for c in near['composition']]) if run in drifts and len(near) else 0)
            order = ((rts - df['RT'].iat[row]).abs() + ~named[near.index]).sort_values(kind = 'stable').index.tolist()
            # (beside runs with abundances, one without them has its spectrum counts in the feature table in percent)
            amount, part = df[run].iat[row], near['rel_abundance'] if 'rel_abundance' in near.columns else near['num_spectra'] * (
                100 / max(table['num_spectra'].sum(), 1) if any('rel_abundance' in t.columns for t, _ in self.payload['tables'].values()) else 1)
            found, left = [], amount
            for i in order if amount > 0 else []:
                if part[i] <= left + 1e-6 * amount:
                    found.append(i)
                    left -= part[i]
            if order:
                rows[run] = found if found and left <= 1e-6 * amount else [i for i in order if np.isclose(part[i], amount, rtol = 1e-6, atol = 0)][:1] or order[:1]
        self.linked[1][row] = rows
        return rows

    def matched_rows(self, row):
        """Per run with feature row, the nearest of its rows there (feature_rows), whose spectrum and integration are shown for it"""
        return {run: rows[0] for run, rows in self.feature_rows(row).items()}

    def feature_of(self, run, i):
        """The feature that row i of a run's table is part of (feature_rows), else None"""
        composition = self.payload['tables'][run][0]['composition'].iat[i]
        return next((f for f, c in enumerate(self.payload['features']['composition']) if (c == composition if isinstance(composition, dict) else not isinstance(c, dict)) and
                     i in self.feature_rows(f).get(run, [])), None)

    def show_row(self, row):
        self.row, self.alternative, self.support_highlight = row, None, None
        df = self.frame
        if self.dataset.currentData() == FEATURES:
            self.spectrum_file.blockSignals(True)
            self.spectrum_file.clear()
            best = None
            for run, r in self.matched_rows(row).items():
                if df[f'evidence_{run}'].iat[row] == 'ms1_only':
                    continue
                self.spectrum_file.addItem(run, (run, r))
                value = df[run].iat[row] if run in df.columns else 0
                if best is None or (value or 0) > best[0]:
                    best = (value or 0, self.spectrum_file.count() - 1)
            if best is not None:
                self.spectrum_file.setCurrentIndex(best[1])
            self.spectrum_file.blockSignals(False)
            self.spectrum_file.setVisible(True)
        else:
            self.spectrum_file.setVisible(False)
        self.update_detail()
        self.show_source()
        self.draw_selection()
        if self.quant.isVisible():
            self.show_quant()

    def update_detail(self):
        df, row = self.frame, self.row
        structure = df['top1_pred'].iat[row]
        self.structure.setPlainText(structure if isinstance(structure, str) else 'No structure assigned')
        self.composition.setText(_shown_composition(df['composition'].iat[row]))
        self.update_drawing()
        facts = [('m/z', _fmt(df['m/z'].iat[row], 4)), ('Charge', _fmt(df['charge'].iat[row], 0)), ('RT', f'{_fmt(df["RT"].iat[row], 2)} min' if self.timed(df) else '')]
        if self.dataset.currentData() == FEATURES:
            facts.append(('MS2 runs', f'{df["n_files_ms2"].iat[row]} of {len(self.payload["tables"])}'))
        else:
            # the absolute abundance is the MS1 peak area where the row was integrated, else the precursor intensity; the scans are the file's, the first 3
            # here without the fields every scan of the run shares (a SCIEX run's sample and period), all of them copied by the link
            absolute = df['abundance'].iat[row] if 'abundance' in df.columns else None
            xic = df['xic'].iat[row] if 'xic' in df.columns else None
            if getattr(self, 'shared_scans', (None,))[0] is not df:
                ids = [str(s) for x in df['scans'] if isinstance(x, list) for s in x] if 'scans' in df.columns else []
                self.shared_scans = (df, set.intersection(*(set(t for t in s.split() if '=' in t) for s in ids)) if len(ids) > 1 else set())
            shared = self.shared_scans[1]
            scans = [' '.join(t for t in str(s).split() if t not in shared) for s in df['scans'].iat[row]] if 'scans' in df.columns and isinstance(df['scans'].iat[row], list) else []
            facts += [('Abundance', f'{_fmt(df["rel_abundance"].iat[row], 2)}%' if 'rel_abundance' in df.columns else ''),
                      ('Peak area' if isinstance(xic, list) and xic or 'q_value' in df.columns else 'Intensity', f'{absolute:,.0f}' if isinstance(absolute, (int, float)) and np.isfinite(absolute) else ''),
                      ('Confidence', _fmt(df['confidence'].iat[row], 2) if 'confidence' in df.columns else ''),
                      ('Spectra', str(df['num_spectra'].iat[row])), ('ppm error', _fmt(df['ppm_error'].iat[row], 1) if 'ppm_error' in df.columns else ''),
                      ('Scans', ', '.join(scans[:3]) + (f', … <a href="scans">copy all {len(scans)}</a>' if len(scans) > 3 else '')),
                      ('Notes', df['notes'].iat[row] if 'notes' in df.columns and isinstance(df['notes'].iat[row], str) else '')]
        glytoucan = df['GlyTouCan_ID'].iat[row] if 'GlyTouCan_ID' in df.columns else ''
        if isinstance(glytoucan, str) and glytoucan:
            facts.append(('GlyTouCan', f'<a href="https://glytoucan.org/Structures/Glycans/{glytoucan}">{glytoucan}</a>'))
        # What glycowork's database cites for the structure, with or without a GlyTouCan ID; from when it is read (MainWindow.load_taxa), so that selecting a
        # peak never waits for it
        known = isinstance(structure, str) and references.INDEX is not None
        exact, related = references.glycan_references(structure) if known else ([], [])
        if exact or related:
            facts.append(('References', f'<a href="references">{len(exact)}{f" + {len(related)}" if related else ""}</a>'))
        self.references.setHtml(_references_html(exact, related) or (f'<p style="color:{MUTED}">No references in glycowork for this structure</p>' if known else ''))
        if df['curation'].iat[row]:
            facts.append(('Curation', df['curation'].iat[row]))
        self.shown_facts = [(k, v) for k, v in facts if v], (df['confidence'].iat[row], df['confidence_terms'].iat[row]) if 'confidence_terms' in df.columns else (None, None)
        self.lay_out_facts()
        self.exclude.setText('Include again' if df['excluded'].iat[row] else 'Exclude')

    def lay_out_facts(self):
        """Shows the details in as many columns as the pane has room for, and below them how the confidence of a run's row is built"""
        facts, confidence = self.shown_facts
        room = self.info_scroll.width() - self.info_scroll.verticalScrollBar().sizeHint().width() - 20
        for paired, wide in ((True, True), (True, False), (False, False)):
            rows, pending = [], []
            for k, v in facts:
                # Short facts pair up in two columns; notes and the like get a row of their own
                if not paired or len(str(v)) > 20 and not str(v).startswith('<a'):
                    rows.append(f'<tr><td style="color:{MUTED}; padding-right:8px">{k}</td><td colspan="3">{v}</td></tr>')
                else:
                    pending.append(f'<td style="color:{MUTED}; padding-right:8px; white-space:nowrap">{k}</td><td style="padding-right:12px; white-space:nowrap">{v}</td>')
                    if len(pending) == 2:
                        rows.append(f'<tr>{"".join(pending)}</tr>')
                        pending = []
            rows += [f'<tr>{pending[0]}</tr>'] if pending else []
            text = '<table cellspacing="0" cellpadding="1">' + ''.join(rows) + '</table>' + (_confidence_html(*confidence, wide) or '')
            # (a structure has no place where a line may break, so in the narrowest layout one is allowed after each linkage)
            self.facts.setText(text if paired else re.sub(r'(?<=[)\]])(?=[\w\[])', '&#8203;', text))
            if self.facts.minimumSizeHint().width() <= room:
                break

    def open_fact_link(self, link):
        if link == 'references':
            self.tabs.setCurrentWidget(self.references)
        elif link == 'scans':
            scans = self.frame['scans'].iat[self.row]
            QApplication.clipboard().setText('\n'.join(map(str, scans)))
            self.status.emit(f'Copied the {len(scans)} scans of this peak')
        else:
            QDesktopServices.openUrl(QUrl(link))

    def eventFilter(self, watched, event):
        # The drawing and the details are fitted to their pane's width, so they are fitted again whenever that changes (a moved splitter or a resized window)
        if watched is self.info_scroll and event.type() == QEvent.Resize and event.size().width() != event.oldSize().width() and self.row is not None:
            self.update_drawing()
            self.lay_out_facts()
        if isinstance(watched, QTableWidget) and event.type() in (QEvent.Resize, QEvent.Show):
            self.fit_runs()
        return super().eventFilter(watched, event)

    def update_drawing(self):
        structure = self.alternative or self.frame['top1_pred'].iat[self.row]
        structure = self.drawing_of = structure if isinstance(structure, str) else _composition(self.frame['composition'].iat[self.row]) or None
        # While a supporting peak is hovered, its fragment and cleaved bond are highlighted; the plain drawing stays until that version is rendered (or
        # if the installed glycowork cannot draw it)
        image = self.images.get(structure, compact = False, urgent = True, highlight = self.support_highlight[1:]) if self.support_highlight and self.support_highlight[0] == structure else None
        image = image if image is not None and not image.isNull() else self.images.get(structure, compact = False, urgent = True)
        if image is None:
            self.drawing.setText('Drawing…')
        elif image.isNull():
            self.drawing.clear()
        else:
            # At most its natural size, the pane's width and 150 px high, and the label at least as high as the drawing: the label kept 90 px, so it cut off
            # the top and bottom of every drawing taller than that (most N-glycans)
            ratio = self.devicePixelRatioF()
            box = QSize(min(int(image.width() * 0.3), max(120, self.info_scroll.width() - self.info_scroll.verticalScrollBar().sizeHint().width() - 30)), 150)
            pixmap = QPixmap.fromImage(image.scaled(box * ratio, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            pixmap.setDevicePixelRatio(ratio)
            self.drawing.setMinimumHeight(max(90, round(pixmap.height() / ratio)))
            self.drawing.setPixmap(pixmap)

    def show_source(self):
        """Candidates and spectrum of the selected per-run row (for a feature: of the run picked in the spectrum combobox)"""
        if self.row is None:
            return
        if self.dataset.currentData() == FEATURES:
            self.source = self.spectrum_file.currentData()
        else:
            self.source = (self.dataset.currentData(), self.row)
        # Without a peak (an empty table) the curation buttons are disabled, and without an MS2 spectrum (a feature with MS1 signal only) Open in CandyCrumbs
        # too, as they did nothing when clicked
        self.custom.setEnabled(True)
        self.exclude.setEnabled(True)
        for button in (self.report_button, self.crumbs):
            button.setEnabled(self.source is not None)
        self.alternatives.clear()
        if self.source is None:
            self.ms3_groups = []
            self.ms3_fragment.clear()
            if self.tabs.currentWidget() is self.ms3_tab:
                self.tabs.setCurrentIndex(0)
            self.tabs.setTabVisible(self.tabs.indexOf(self.ms3_tab), False)
            self.spectrum.show_message('This feature has MS2 evidence in no run, only MS1 signal')
            return
        table = self.payload['tables'][self.source[0]][0]
        preds = table['predictions'].iat[self.source[1]]
        for structure, score in (preds if isinstance(preds, (list, tuple)) else []):
            item = QListWidgetItem(f'{score:.3f}')
            item.setData(Qt.UserRole, structure)
            item.setToolTip(structure)
            self.alternatives.addItem(item)
        self.update_alternative_icons()
        self.annotate()

    def show_quant(self):
        """The integrations the shown peak's abundance sums (for a feature: in the run picked, at first the run of the spectrum shown)"""
        if self.row is None:
            return
        if self.dataset.currentData() == FEATURES:
            picked = self.quant.run.currentData() if self.quant.run.count() else None
            matched = self.matched_rows(self.row)
            self.quant.run.blockSignals(True)
            self.quant.run.clear()
            for run, r in matched.items():
                self.quant.run.addItem(run + (' (MS1 signal only)' if self.frame[f'evidence_{run}'].iat[self.row] == 'ms1_only' else ''), (run, r))
            target = picked if picked in matched.items() else self.spectrum_file.currentData()
            self.quant.run.setCurrentIndex(next((i for i in range(self.quant.run.count()) if self.quant.run.itemData(i) == target), 0))
            self.quant.run.blockSignals(False)
            self.quant.run.setVisible(True)
            source = self.quant.run.currentData()
        else:
            self.quant.run.setVisible(False)
            source = (self.dataset.currentData(), self.row)
        # The integration shown stays when the same peak is shown again (after an edit)
        keep, self.quant_source = self.quant.ion.currentIndex() if source == self.quant_source else 0, source
        if source is None:
            self.quant.show_message('This feature was found in no run')
            return
        table = self.payload['tables'][source[0]][0]
        records = table['xic'].iat[source[1]] if 'xic' in table.columns else None
        shown = [d['times'][d['apex']] if d['apex'] >= 0 else d['rt'] for d in records] if isinstance(records, list) else []
        self.quant.show(records, float(table['rel_abundance'].iat[source[1]]) if 'rel_abundance' in table.columns else None, keep, -1 if table['charge'].iat[source[1]] < 0 else 1,
                        [sorted({rt for _, rt in self.reported_peaks(table, d) if abs(rt - t) > 0.05}) for d, t in zip(records, shown)] if shown else None, 'q_value' in table.columns)

    def reported_peaks(self, table, d):
        """(row, RT of its peak) of every row of a run's table that integrated the ion of integration d: as its own or added to it (charge states, adducts)"""
        found = []
        for i, records in enumerate(table['xic']):
            for x in records if isinstance(records, list) else []:
                if any(z == d['charge'] and abs(mz - d['mz']) < 0.005 for mz, z in [(x['mz'], x['charge'])] + [(o['mz'], o['charge']) for o in x['others'] if o['added']]):
                    found.append((i, float(x['times'][x['apex']] if x['apex'] >= 0 else x['rt'])))
        return found

    def go_to_peak(self, k, t):
        """A click at t on the chromatogram of integration k of the peak shown: the row of its run that reports the ion of that chromatogram nearest to t, if
        the trace stays above its baseline in between, without a valley below 0.7 of the lower of the two (the same peak); in the feature table that row's
        feature, else the run's table"""
        run, r = self.quant_source
        table = self.payload['tables'][run][0]
        d = table['xic'].iat[r][k]
        times, baseline = d['times'].astype(float), d['baseline']
        smooth = np.convolve(d['trace'].astype(float), np.ones(3) / 3, mode = 'same')
        floor = baseline + 0.05 * (smooth.max() - baseline)
        found = []
        for i, rt in self.reported_peaks(table, d):
            span = smooth[np.searchsorted(times, min(t, rt)):np.searchsorted(times, max(t, rt)) + 1] - baseline
            if len(span) < 3 or span.min() > max(floor - baseline, 0.7 * min(span[0], span[-1])):
                found.append((abs(rt - t), i, rt))
        if not found:
            self.status.emit(f'No glycan peak of {run} is reported at m/z {d["mz"]:.4f} near {t:.2f} min')
            return
        _, i, rt = min(found)
        if i == r:
            self.status.emit(f'The peak at {rt:.2f} min is the one shown')
            return
        if self.dataset.currentData() == FEATURES:
            feature = self.feature_of(run, i)
            if feature is not None:
                self.select_row(int(feature))
                # (Quantification stays on the run clicked, not the run of the feature's spectrum)
                n = next((n for n in range(self.quant.run.count()) if self.quant.run.itemData(n) == (run, i)), None)
                if n is not None:
                    self.quant.run.setCurrentIndex(n)
                return
            self.dataset.setCurrentIndex(self.dataset.findData(run))
        self.select_row(i)

    def integrate(self, k, span):
        """Integration k of the peak shown over span (indices into its trace; None: CandyCrunch's own range): the run's abundances stay percentages of its
        summed areas, and its column of the feature table, which sums them per feature, follows"""
        run, r = self.quant_source
        table, features = self.payload['tables'][run][0], self.payload['features']
        raw = lambda records: sum((d['area'] + sum(o['area'] for o in d['others'])) * d['scale'] for d in records)
        # The run's summed area, from a row whose abundance is known (every row's abundance is its area as a percentage of it)
        total = next((raw(x) / a * 100 for x, a in zip(table['xic'], table['rel_abundance']) if isinstance(x, list) and x and a > 0 and raw(x) > 0), None)
        if total is None:
            return
        records, d = table['xic'].iat[r], table['xic'].iat[r][k]
        auto = d.get('auto', (d['left'], d['right'], d['area'], [o['area'] for o in d['others']]))
        if span is None:
            new = {key: v for key, v in d.items() if key != 'auto'} | {'left': auto[0], 'right': auto[1], 'area': auto[2],
                                                                        'others': [{**o, 'area': a} for o, a in zip(d['others'], auto[3])]}
        else:
            # As the pipeline integrates: the raw trace above its baseline, by the trapezoid rule; charge states it added count over the same range
            times, trapezoid = d['times'][span[0]:span[1] + 1].astype(float), getattr(np, 'trapezoid', None) or np.trapz
            area = lambda trace, baseline: float(trapezoid(np.clip(trace[span[0]:span[1] + 1].astype(float) - baseline, 0, None), times))
            new = d | {'left': span[0], 'right': span[1], 'area': area(d['trace'], d['baseline']), 'auto': auto,
                       'others': [{**o, 'area': area(o['trace'], o['baseline']) if o['added'] else 0.0} for o in d['others']]}
        records = records[:k] + [new] + records[k + 1:]
        before, after = raw(table['xic'].iat[r]), raw(records)
        # (the row's feature is looked up before the run's abundances move, as a feature is linked to the rows that add up to its abundance)
        feature = (self.row if self.dataset.currentData() == FEATURES else self.feature_of(run, r)) if features is not None and run in features.columns else None
        table.at[table.index[r], 'xic'] = records
        scale = total / (total + after - before)
        table['rel_abundance'] = table['rel_abundance'] * scale
        table.loc[table.index[r], 'rel_abundance'] = after / (total + after - before) * 100
        if 'abundance' in table.columns:
            table.loc[table.index[r], 'abundance'] = table['abundance'].iat[r] + after - before
        if features is not None and run in features.columns:
            features[run] = features[run] * scale
            if feature is not None:
                features.loc[features.index[feature], run] += (after - before) / (total + after - before) * 100
        # 'area edited' in the curation column while any integration of the row (of a feature: of its rows in any run) is not CandyCrunch's own
        edited = lambda pairs: any('auto' in x for t, i in pairs if 'xic' in t.columns and isinstance(t['xic'].iat[i], list) for x in t['xic'].iat[i])
        for df, i, pairs in [(table, r, [(table, r)])] + ([(features, feature, [(self.payload['tables'][a][0], b) for a, rows in self.feature_rows(feature).items() for b in rows])]
                                                         if feature is not None else []):
            notes = [n for n in str(df['curation'].iat[i]).split('; ') if n and n != 'area edited']
            df.loc[df.index[i], 'curation'] = '; '.join(notes + (['area edited'] if edited(pairs) else []))
        self.dirty = True
        self.status.emit(f'Integrated m/z {d["mz"]:.4f} over {new["times"][new["left"]]:.2f}-{new["times"][new["right"]]:.2f} min' if span else
                         f'Integrated m/z {d["mz"]:.4f} over CandyCrunch\'s range again')
        self.refresh()

    def peak_report(self):
        """What a misprediction report sends about the peak shown: its row (for a feature also the feature's, without the other runs' values), its MS2 and
        MS3 spectra, the structure the pipeline gave it and the one shown, and the experiment's settings; not the run's name"""
        table, spectra = self.payload['tables'][self.source[0]]
        r, run = self.source[1], dict(zip(run_labels(self.payload['files']) if len(self.payload['files']) > 1 else list(self.payload['tables'])[:1], self.payload['files'])).get(self.source[0])
        report = {'peak': {k: v for k, v in table.iloc[r].items() if k not in ('ms3', 'xic', 'excluded', '_top1')}, 'predicted': table['_top1'].iat[r],
                  'shown': self.alternative or table['top1_pred'].iat[r], 'ms2': spectra[r], 'ms3': table['ms3'].iat[r] if 'ms3' in table.columns else None,
                  'run_format': os.path.splitext(run)[1].lower() if run is not None else None,
                  'settings': {k: sorted(v) if isinstance(v, set) else v for k, v in self.payload['settings'].items()}, 'tolerance': self.spectrum.tolerance.value(),
                  'tolerance_unit': self.spectrum.unit.currentData()}
        if self.dataset.currentData() == FEATURES:
            report['feature'] = {k: v for k, v in self.frame.iloc[self.row].items() if k not in self.payload['tables'] and not k.startswith('evidence_') and k not in ('excluded', '_top1')}
        # What the report can add if the user agrees, kept out of the report itself as the path names the run: the run's file (to cut out the peak's
        # surroundings) and its table of peaks without spectra
        charge = table['charge'].iat[r]
        self.report_data = {'path': run, 'mz': float(table['m/z'].iat[r]), 'rt': float(table['RT'].iat[r]),
                            'charge': int(charge) if pd.notna(charge) else -1 if self.payload['settings'].get('max_charge', -3) < 0 else 1,
                            'table': table.drop(columns = [c for c in ('ms3', 'xic', 'confidence_terms', 'excluded', '_top1') if c in table.columns]).to_csv(index = False)}
        return report

    def update_alternative_icons(self):
        for i in range(self.alternatives.count()):
            item = self.alternatives.item(i)
            image = self.images.get(item.data(Qt.UserRole), urgent = True)
            if image is not None and not image.isNull():
                item.setIcon(QIcon(QPixmap.fromImage(image)))
            elif image is not None:
                item.setText(f'{item.text().split()[0]}  {item.data(Qt.UserRole)}')

    def spectrum_args(self, r, structure = None):
        """Structure (structure, else the row's top1_pred, else its composition), MS3 groups, and SpectrumPanel.annotate arguments (None without a spectrum
        or anything to annotate it with) of row r of the per-run table shown in the spectrum"""
        table, spectra = self.payload['tables'][self.source[0]]
        peaks, settings = spectra[r], _row_settings(self.payload['settings'], table, r)
        structure = structure or table['top1_pred'].iat[r]
        if not isinstance(structure, str):
            structure = _composition(table['composition'].iat[r]) or None
        # MS3 spectra pooled per isolated MS2 fragment (rounded to 1 m/z, as the pipeline scores them), merging peaks within half the mass tolerance
        ms3, groups, ms3_groups = table['ms3'].iat[r] if 'ms3' in table.columns else None, {}, []
        for p, spectrum in ms3 if isinstance(ms3, list) and isinstance(peaks, dict) and peaks and structure else []:
            groups.setdefault(round(p), []).append((p, spectrum))
        for _, members in sorted(groups.items()):
            pairs, pooled, group = sorted((m, i) for _, spectrum in members for m, i in spectrum.items()), {}, []
            for m, i in pairs + [(np.inf, 0)]:
                if group and m - group[0][0] > settings['ppm_thresh'] * MZ_REF / 2e6:
                    ms, ints = zip(*group)
                    pooled[float(np.average(ms, weights = ints)) if sum(ints) else float(np.mean(ms))] = float(sum(ints))
                    group = []
                group.append((m, i))
            if pooled:
                ms3_groups.append((float(np.median([p for p, _ in members])), pooled, len(members)))
        if not isinstance(peaks, dict) or not peaks or structure is None:
            return structure, ms3_groups, None
        preds = table['predictions'].iat[r]
        from candycrunch.analysis import precursor_metals, RADICAL_METHODS
        return structure, ms3_groups, ((structure, list(peaks.keys()), list(peaks.values()), int(table['charge'].iat[r]), _mass_tag(settings), settings['sample_prep']),
                                       dict(ms3 = [(p, n) for p, _, n in ms3_groups], candidates = [p[0] for p in preds if p[0] != structure] if isinstance(preds, (list, tuple)) else [],
                                            sialic_derivatization = settings.get('sialic_derivatization'), ion_trap = settings.get('trap') in ('linear', 'amazon'),
                                            metal_cations = 'adduct' not in table.columns or (precursor_metals([a]) if isinstance(a := table['adduct'].iat[r], str) else False),
                                            **({'fragmentation_method': table.attrs['activation']} if table.attrs.get('activation') in RADICAL_METHODS else {})))

    def annotate(self):
        table, spectra = self.payload['tables'][self.source[0]]
        r = self.source[1]
        structure, self.ms3_groups, args = self.spectrum_args(r, self.alternative)
        self.ms3_args = (structure, int(table['charge'].iat[r]))
        self.ms3_fragment.blockSignals(True)
        self.ms3_fragment.clear()
        for p, _, n in self.ms3_groups:
            self.ms3_fragment.addItem(f'm/z {p:.2f}, {n} spectr{"um" if n == 1 else "a"}')
        self.ms3_fragment.blockSignals(False)
        if not self.ms3_groups and self.tabs.currentWidget() is self.ms3_tab:
            self.tabs.setCurrentIndex(0)
        self.tabs.setTabVisible(self.tabs.indexOf(self.ms3_tab), bool(self.ms3_groups))
        if not isinstance(spectra[r], dict) or not spectra[r]:
            self.spectrum.show_message('No MS2 spectrum: this peak was only found by its MS1 signal')
        elif structure is None:
            self.spectrum.show_message('Neither a structure nor a composition to annotate this spectrum with')
        else:
            # The rows below and above in the table (as sorted and filtered) are drawn ahead, so stepping through it shows each spectrum at once
            ahead, index = [], self.proxy.mapFromSource(self.model.index(r, 0))
            for step in ((1, -1, 2) if self.dataset.currentData() != FEATURES and index.isValid() else ()):
                if 0 <= index.row() + step < self.proxy.rowCount():
                    ahead.append(self.spectrum_args(self.proxy.mapToSource(self.proxy.index(index.row() + step, 0)).row())[2])
            self.spectrum.annotate(*args[0], prefetch = [a for a in ahead if a is not None], **args[1])
            if self.tabs.currentWidget() is self.ms3_tab:
                self.annotate_ms3()

    def open_ms3(self, index):
        # One click picks both the marker and the invisible stick over the peak; the second pick would annotate the same MS3 spectra again
        if self.tabs.currentWidget() is self.ms3_tab and self.ms3_fragment.currentIndex() == index:
            return
        self.ms3_fragment.blockSignals(True)
        self.ms3_fragment.setCurrentIndex(index)
        self.ms3_fragment.blockSignals(False)
        if self.tabs.currentWidget() is self.ms3_tab:
            self.annotate_ms3()
        else:
            self.tabs.setCurrentWidget(self.ms3_tab)

    def annotate_ms3(self):
        if 0 <= self.ms3_fragment.currentIndex() < len(self.ms3_groups):
            p, peaks, _ = self.ms3_groups[self.ms3_fragment.currentIndex()]
            settings = _row_settings(self.payload['settings'], self.payload['tables'][self.source[0]][0], self.source[1])
            # As the pipeline scores MS3: without X cross-rings, which explain random MS3 peaks as often as real ones (MS3 cleavage counting)
            self.ms3_panel.annotate(self.ms3_args[0], list(peaks.keys()), list(peaks.values()), self.ms3_args[1], _mass_tag(settings),
                                    settings['sample_prep'], ms3_precursor = p, disable_X_cross_rings = True,
                                    sialic_derivatization = settings.get('sialic_derivatization'))

    def pick_alternative(self, item):
        self.alternative, self.support_highlight = item.data(Qt.UserRole), None
        self.update_drawing()
        self.annotate()

    def image_ready(self, key):
        if self.row is None or self.frame is None:
            return
        if key[1] is False and key[0] == self.drawing_of:
            self.update_drawing()
        if key[1] is True and any(self.alternatives.item(i).data(Qt.UserRole) == key[0] for i in range(self.alternatives.count())):
            self.update_alternative_icons()

    def timed(self, df):
        """Whether the rows of a table have retention times, which those of MALDI-TOF spectra (all at RT 0) do not"""
        return df.empty or bool((df['RT'] != 0).any())

    def map_place(self, df):
        """Where the glycan map has a table's rows: RT and m/z, or m/z and abundance (of a feature table, the mean over its runs; spectrum counts
        where a run has no abundances) without retention times"""
        runs = [run for run in self.payload['tables'] if run in df.columns]
        return (df['RT'], df['m/z']) if self.timed(df) else (df['m/z'], (df[runs].mean(axis = 1) if runs else df.get('rel_abundance', df['num_spectra'])).fillna(0))

    def draw_map(self, figure = None):
        """Draws the glycan map in the window, or into figure (a file's); gives the figure"""
        shown = figure is None
        df, figure = self.frame, self.map.new_figure() if shown else figure
        features = self.dataset.currentData() == FEATURES

        def chromatogram(table):
            # A run's glycan chromatogram: every row's integrated MS1 peak (its isotope envelope above baseline over its range, with the charge states and
            # adduct ions added to it), scaled to its part of the abundance and summed over the run's survey scans, so a row's share of the area is its
            # abundance; rows excluded by curation are left out, and a run without survey scans has none
            excluded = table['excluded'].astype(bool) if 'excluded' in table.columns else [False] * len(table)
            records = [d for x, e in zip(table['xic'] if 'xic' in table.columns else [], excluded) if isinstance(x, list) and not e for d in x if 0 <= d['left'] < d['right']]
            if not records:
                return None
            trapezoid, grid = getattr(np, 'trapezoid', None) or np.trapz, np.unique(np.concatenate([d['times'] for d in records])).astype(float)
            total = np.zeros(len(grid))
            for d in records:
                span = slice(d['left'], d['right'] + 1)
                times = d['times'][span].astype(float)
                shape = np.clip(d['trace'][span] - d['baseline'], 0, None) + sum(np.clip(o['trace'][span] - o['baseline'], 0, None) for o in d['others'] if o['added'])
                area = trapezoid(shape, times)
                if area > 0:
                    total += np.interp(grid, times, shape * (d['area'] + sum(o['area'] for o in d['others'])) * d['scale'] / area, left = 0, right = 0)
            return grid, total

        runs = [(run, table) for run, (table, _) in self.payload['tables'].items()] if features else [(None, df)]
        traces = [(run, *c) for run, c in ((run, chromatogram(table)) for run, table in runs) if c is not None]
        # Laid out as a file is: each label takes exactly its room, and the chromatogram over the map shares its time axis, the two plots lined up
        # whatever the map's color bar takes (fixed fractions ran long names and a narrow window's labels off the page)
        top = figure.add_subplot(2, 1, 1, height_ratios = [1, 2]) if traces else None
        ax = figure.add_subplot(2, 1, 2, sharex = top) if traces else figure.add_subplot()
        if features:
            color, color_label = df['n_files_ms2'].astype(float).values, 'Runs with MS2'
            size = df[[run for run in self.payload['tables'] if run in df.columns]].fillna(0).mean(axis = 1).values
        else:
            color, color_label = np.array(df.get('confidence', [np.nan] * len(df)), dtype = float), 'Confidence'
            size = (df['rel_abundance'] if 'rel_abundance' in df.columns else df['num_spectra']).astype(float).values
        size = 12 + 380 * np.sqrt(np.nan_to_num(size) / (np.nanmax(size, initial = 0) or 1))
        known = ~np.isnan(color)
        x, y = (v.to_numpy(dtype = float) for v in self.map_place(df))
        if not self.timed(df):
            ax.vlines(x, 0, y, color = 'muted', lw = 0.8)
        ax.scatter(x[~known], y[~known], s = size[~known], color = _gray(ax, '#cccccc'), edge = ('paper', 0.5))
        if known.any():
            ax.scatter(x[known], y[known], s = size[known], c = color[known], edge = ('paper', 0.5), alpha = 0.9)
            # A number of runs: whole numbers only (it was labeled 1.2, 1.4, ..., or 0.925 to 1.075 when every feature had MS2 in one run)
            ax.colorbar(color_label, integer = self.dataset.currentData() == FEATURES)
        points, chromatogram = Target(ax, x, y, radius = 4.0), None
        ax.set_xlabel('Retention time (min)' if self.timed(df) else 'm/z')
        weighed = any('rel_abundance' in t.columns for t, _ in self.payload['tables'].values()) if features else 'rel_abundance' in df.columns
        ax.set_ylabel('m/z' if self.timed(df) else 'Relative abundance (%)' if weighed else 'MS2 spectra')
        if traces:
            # Above the map on its time axis. A feature table's runs at their own retention times (before alignment), where their drift shows, each scaled to
            # its highest point, as runs differ in loading and spray (one run 10x another's left it flat); up to four told apart by shade and named. The title
            # names the run whose clock the features' RTs are on (the batch aligned the others to it), a long name elided in the middle
            named, short = len(traces) <= 4, _short_runs(list(self.payload['tables']))
            reference = self.payload['features'].attrs.get('rt_reference') if features else None
            reference = short.get(reference, reference)
            reference = f'{reference[:29]}…{reference[-30:]}' if reference and len(reference) > 60 else reference
            for (run, grid, total), shade in zip(traces, ['a1', 'b1', 'a3', 'b3'] if named else ['a2'] * len(traces)):
                if features:
                    top.plot(grid, total / (total.max() or 1) * 100, color = shade, lw = 0.8, alpha = 1.0 if named else 0.5, label = short[run] if named else None)
                else:
                    top.fill_between(grid, total, 0.0, color = 'a1', alpha = 0.35)
                    top.plot(grid, total, color = 'ink', lw = 0.8)
            rts = np.concatenate([df['RT'].to_numpy(dtype = float)] + [grid[total > 0] for _, grid, total in traces])
            lo, hi = np.nanmin(rts), np.nanmax(rts)
            pad = 0.02 * (hi - lo) or 0.5
            ax.set_xlim(lo - pad, hi + pad)
            top.set_ylim(0.0, 108.0 if features else max(total.max() for _, _, total in traces) * 1.08 or 1.0)
            top.set_ylabel('% of run maximum' if features else 'Intensity')
            top.set_title(('Glycan chromatogram of each run, at its own retention times' + (f"; the map's features on the clock of {reference}" if reference else '')) if features else
                          'Glycan chromatogram: the integrated peaks of all glycans, summed', size = 8)
            if features and named:
                top.legend('right')
            if not features:
                chromatogram = (top, traces[0][1], traces[0][2])
        if shown:
            self.map_points, self.map_chromatogram = points, chromatogram
            self.map.canvas.draw_idle()
        return figure

    def map_pressed(self, event):
        hit, info = self.map_points.contains(event) if self.map_points is not None else (False, None)
        if hit:
            self.select_row(info['ind'][0])

    def draw_selection(self):
        df, row = self.frame, self.row
        # A ring the canvas paints over the map's kept image, so selecting another peak draws nothing again (a full draw of the map took 0.2-0.5 s on every row
        # change), and one on the run's chromatogram where the peak stands
        rings = [(self.map_points.ax, *(float(v.iat[row]) for v in self.map_place(df)))]
        if self.map_chromatogram is not None:
            top, grid, total = self.map_chromatogram
            rings.append((top, df['RT'].iat[row], float(np.interp(df['RT'].iat[row], grid, total))))
        self.map.canvas.rings = rings
        self.map.canvas.update()
        if self.dataset.currentData() != FEATURES or not self.across.isVisible():
            return
        figure = self.across.new_figure()
        ax = figure.add_subplot()
        runs = [run for run in self.payload['tables'] if run in df.columns]
        values = [0 if pd.isna(df[run].iat[row]) else df[run].iat[row] for run in runs]
        evidence = [df[f'evidence_{run}'].iat[row] if f'evidence_{run}' in df.columns else None for run in runs]
        ax.barh(range(len(runs)), values, height = 0.6, color = ['a1' if e != 'ms1_only' else 'a3' for e in evidence])
        for k, (e, value) in enumerate(zip(evidence, values)):
            ax.annotate(f'{value:.2f}' if isinstance(e, str) else 'not found', (value, k), offset = (4, 0), size = 7, color = 'ink' if isinstance(e, str) else 'muted', halo = 0.0)
        # (7.5 pt letters are about 4 pt wide)
        ax.set_yticks(range(len(runs)), runs if 4 * max(map(len, runs), default = 0) < 0.35 * figure.width else list(_short_runs(runs).values()))
        ax.invert_yaxis()
        ax.set_xlabel('Relative abundance (%); pale: MS1 signal only')
        self.across.canvas.draw_idle()

    def refresh(self):
        self.show_dataset(keep_row = self.row)

    def curate(self, structure, how):
        if self.row is None or not isinstance(structure, str):
            return
        if self.glytoucan is None:
            with open(os.path.join(os.path.dirname(__file__), 'glytoucan_mapping.pkl'), 'rb') as file:
                self.glytoucan = pickle.load(file)
        if structure not in self.glytoucan:
            with IMPORT_LOCK:
                from glycowork.motif.processing import glytoucan_to_glycan
            # A structure outside CandyCrunch's vocabulary (entered by hand) gets the ID glycowork's database has for it, or for its alditol
            ids = glytoucan_to_glycan([structure, f'{structure}-ol'], revert = True, verbose = False)
            self.glytoucan[structure] = next((i for g, i in zip((structure, f'{structure}-ol'), ids) if i != g), '')
        # A feature's structure also goes to the per-run rows it was matched to, so their tables, exports, and the spectrum shown agree with it; also to those
        # with MS1 signal only (gap filled), as its exclusion does, which kept the old structure in their run's table
        targets = [(self.frame, self.row)] + ([(self.payload['tables'][run][0], r) for run, rows in self.feature_rows(self.row).items() for r in rows]
                                             if self.dataset.currentData() == FEATURES else [])
        assigned, undone = structure, structure == self.frame['_top1'].iat[self.row]
        for df, row in targets:
            # (the pipeline's own structure of a feature gives each of its rows its own back, which can be another isomer or none)
            structure = df['_top1'].iat[row] if undone else assigned
            # (a table without any structure, such as one of a transition list's compositions only, holds its structure column as numbers)
            if df['top1_pred'].dtype.kind == 'f':
                df['top1_pred'] = df['top1_pred'].astype(object)
            # The pipeline's supporting peaks and confidence were those of the old structure; one assigned by hand has none (the spectrum panel shows its
            # supporting peaks), and the pipeline's own structure assigned again gets them back and is no curation
            columns = [c for c in ('supported_by', 'confidence', 'confidence_terms', 'flag', 'GlyTouCan_ID') if c in df.columns]
            pipeline, back = df.attrs.setdefault('uncurated', {}).setdefault(int(row), {c: df[c].iat[row] for c in columns}), undone or structure == df['_top1'].iat[row]
            # (an edited integration stays noted)
            df.loc[df.index[row], ['top1_pred', 'curation']] = [structure, '; '.join([how] * (not back) + (['area edited'] if 'area edited' in str(df['curation'].iat[row]).split('; ') else []))]
            for column in columns:
                df.at[df.index[row], column] = pipeline.get(column, np.nan) if back else np.nan
            if 'GlyTouCan_ID' in df.columns:
                df.loc[df.index[row], 'GlyTouCan_ID'] = self.glytoucan.get(structure, pipeline.get('GlyTouCan_ID', '') if back else '')
        self.dirty = True
        self.status.emit(f'Assigned {assigned}')
        self.refresh()

    def enter_structure(self):
        if self.row is None:
            return
        current = self.frame['top1_pred'].iat[self.row]
        text, ok = QInputDialog.getText(self, 'Enter structure', 'Structure in IUPAC-condensed nomenclature:', text = current if isinstance(current, str) else '')
        if not ok or not text.strip():
            return
        with IMPORT_LOCK:
            from glycowork.motif.processing import canonicalize_iupac
            from glycowork.motif.tokenization import glycan_to_composition
        try:
            structure = canonicalize_iupac(text.strip())
            # glycowork hands a structure with an unclosed or a stray parenthesis back unchanged ('Gal(b1-3'), which went into the table, its exports, and the
            # spectrum's annotation
            if structure.count('(') != structure.count(')') or structure.count('[') != structure.count(']') or structure.endswith((')', ']')):
                raise ValueError('its parentheses or brackets do not pair up')
            # Like the pipeline's structures, reduced glycans go without -ol, since the experiment's reducing end already says so
            structure = structure[:-3] if structure.endswith('-ol') and self.payload['settings'].get('modification') in ('reduced', 'reduced_D') else structure
            composition = glycan_to_composition(structure)
        except Exception as error:
            QMessageBox.warning(self, 'Enter structure', f'glycowork cannot read this structure:\n{error}')
            return
        expected = self.frame['composition'].iat[self.row]
        if isinstance(expected, dict) and expected and composition != expected:
            answer = QMessageBox.question(self, 'Enter structure', f'{structure} is {_shown_composition(composition)}, but this peak was matched to '
                                          f'{_shown_composition(expected)}. Assign it anyway?')
            if answer != QMessageBox.Yes:
                return
        self.curate(structure, 'entered by hand')

    def toggle_excluded(self):
        if self.row is not None:
            df = self.frame
            excluded = not df['excluded'].iat[self.row]
            # A feature's exclusion also goes to the per-run rows it was matched to, as its structure does
            targets = [(df, self.row)] + ([(self.payload['tables'][run][0], r) for run, rows in self.feature_rows(self.row).items() for r in rows] if self.dataset.currentData() == FEATURES else [])
            for frame, row in targets:
                frame.loc[frame.index[row], 'excluded'] = excluded
            self.dirty = True
            self.refresh()

    def context_menu(self, position):
        index = self.table.indexAt(position)
        if not index.isValid():
            return
        # The actions work on self.row, so the right-clicked row is selected first (they used to act on the previously selected row)
        self.select_row(self.proxy.mapToSource(index).row())
        menu = QMenu(self)
        menu.addAction('Copy row', self.copy_rows)
        # The IUPAC string alone, as glycowork and databases take it
        structure = self.frame['top1_pred'].iat[self.row]
        menu.addAction('Copy structure' if isinstance(structure, str) else 'Copy composition', lambda: QApplication.clipboard().setText(
            structure if isinstance(structure, str) else _shown_composition(self.frame['composition'].iat[self.row])))
        menu.addAction(('Include again' if self.frame['excluded'].iat[self.row] else 'Exclude') + '\t' +
                       QKeySequence(QKeySequence.Delete).toString(QKeySequence.NativeText), self.toggle_excluded)
        menu.addAction('Enter structure…', self.enter_structure)
        if self.source is not None:
            menu.addAction('Open in CandyCrumbs', self.send_to_crumbs)
            menu.addAction('Report misprediction…', self.report_button.click)
        menu.exec(self.table.viewport().mapToGlobal(position))

    def copy_rows(self):
        if self.row is None:
            return
        header = '\t'.join(c['title'] for c in self.model.columns)
        QApplication.clipboard().setText(header + '\n' + '\t'.join(str(c['text'][self.row]) for c in self.model.columns))

    def send_to_crumbs(self):
        if self.row is None or self.source is None:
            return
        table, spectra = self.payload['tables'][self.source[0]]
        r = self.source[1]
        structure = self.alternative or table['top1_pred'].iat[r]
        # From the MS3 tab, the MS3 spectra shown go, with the MS2 fragment they were isolated from
        ms3 = self.ms3_groups[self.ms3_fragment.currentIndex()] if self.tabs.currentWidget() is self.ms3_tab and 0 <= self.ms3_fragment.currentIndex() < len(self.ms3_groups) else None
        panel = self.ms3_panel if ms3 else self.spectrum
        # The settings the results' spectrum annotates with: the charge carrier of the peak's ion, and for its MS2 spectrum the competing structures and the analyzer
        annotation = (self.spectrum_args(r, self.alternative)[2] or (None, {}))[1]
        extra = {'metal_cations': annotation.get('metal_cations', True), 'fragmentation_method': annotation.get('fragmentation_method')} | (
            {} if ms3 else {k: annotation[k] for k in ('candidates', 'ion_trap') if k in annotation})
        self.open_in_crumbs.emit(extra | {'structure': structure if isinstance(structure, str) else _composition(table['composition'].iat[r]),
                                  'peaks': ms3[1] if ms3 else spectra[r] or {}, 'charge': int(table['charge'].iat[r]), 'settings': _row_settings(self.payload['settings'], table, r),
                                  'ms3_precursor': ms3[0] if ms3 else None, 'tolerance': (panel.tolerance.value(), panel.unit.currentData())})

    def formulas(self, df):
        """Each row's formula (_formula) with its experiment's settings, and its own reducing end where the runs have several side by side"""
        return [_formula(c, _row_settings(self.payload['settings'], df, r)) for r, c in enumerate(df['composition'])]

    def set_composition_style(self, style):
        """View > Compositions as, or the Composition header's menu: the notation of compositions in every table, the detail pane, copies, and exports, kept
        for the next start"""
        DISPLAY['composition'] = style
        QSettings().setValue('composition_format', style)
        if self.payload is not None:
            self.show_dataset(keep_row = self.row)

    def header_menu(self, position):
        header = self.table.horizontalHeader()
        section = header.logicalIndexAt(position)
        if 0 <= section < len(self.model.columns) and self.model.columns[section]['title'] == 'Composition':
            menu = QMenu(self)
            _composition_menu(menu, self.set_composition_style)
            menu.exec(header.mapToGlobal(position))

    def export_frame(self, df):
        """What gets written: curated rows as edited, excluded rows dropped, the curation column only if anything was curated, compositions as the tables
        show them, a formula after the composition"""
        out = df.drop(columns = ['ms3', 'xic', 'confidence_terms', '_top1'], errors = 'ignore')
        out.insert(out.columns.get_loc('composition') + 1, 'formula', self.formulas(df))
        out['composition'] = [_shown_composition(c) for c in out['composition']]
        out = out[~out['excluded'].astype(bool)].drop(columns = 'excluded')
        with IMPORT_LOCK:
            references.reference_index()
        return references.add_references(out.drop(columns = ['curation']) if not out['curation'].astype(bool).any() else out)

    def write(self, df, path, kind):
        if kind == 'snfg':
            with IMPORT_LOCK:
                from glycowork.motif.draw import plot_glycans_excel
            plot_glycans_excel(df, path, glycan_col_num = 'top1_pred')
        elif path.lower().endswith('.csv'):
            df.to_csv(path, index = False)
        else:
            write_excel(df.map(lambda v: str(v) if isinstance(v, (list, tuple, dict, set)) else v), path)

    def export_table(self):
        label = self.dataset.currentData()
        path, kind = _save_as(self, 'Save this table', 'features' if label == FEATURES else label, [EXCEL, SNFG_EXCEL, CSV])
        # The table as shown: with a filter typed, its rows (it wrote every row), in the order shown
        frame, shown = self.current_frame(), self.proxy.rowCount()
        if shown < self.model.rowCount():
            frame = frame.iloc[[self.proxy.mapToSource(self.proxy.index(i, 0)).row() for i in range(shown)]]
        if path and kind == 'snfg':
            self.status.emit('Drawing the glycans into the export…')
            frame = self.export_frame(frame)
            _draw_in_background(self, lambda: self.write(frame, path, kind), path)
        elif path:
            self.status.emit('Exporting…')
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.write(self.export_frame(frame), path, kind)
                self.status.emit(f'Exported {os.path.basename(path)}' + (f' ({shown} of {self.model.rowCount()} glycan peaks, as filtered)' if shown < self.model.rowCount() else ''))
            except Exception as error:
                QMessageBox.critical(self, 'Export', f'Could not write {path}:\n{error}')
            finally:
                QApplication.restoreOverrideCursor()

    def export_all(self):
        """Same file layout as candycrunch_predict: the feature table, then <name>_<run> per run"""
        path, kind = _save_as(self, 'Save all tables', 'candycrunch', [EXCEL, CSV])
        if not path:
            return
        stem, suffix = os.path.splitext(path)[0], '.csv' if kind == 'csv' else '.xlsx'
        self.status.emit('Exporting…')
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.write(self.export_frame(self.payload['features']), stem + suffix, suffix)
            runs = [(run, table) for run, (table, _) in self.payload['tables'].items() if not table.empty]
            for run, table in runs:
                self.write(self.export_frame(table), f'{stem}_{run}{suffix}', suffix)
            self.status.emit(f'Exported {len(runs) + 1} tables next to {os.path.basename(path)}')
        except Exception as error:
            QMessageBox.critical(self, 'Export', f'Could not write {path}:\n{error}')
        finally:
            QApplication.restoreOverrideCursor()

    def export_report(self):
        """glycan_report of the experiment's batch: the glycan profile of every sample, motifs, sample checks, every peak, and each glycan's evidence with its
        annotated spectrum, as one workbook for the people whose samples it measured; written in a thread, as it reads the runs again for a standard and
        annotates a spectrum per glycan (Karl_cc's 42 runs: about a minute)"""
        payload, settings = self.payload, self.payload['settings']
        dialog = QDialog(self)
        dialog.setWindowTitle('Batch report')
        form = QFormLayout(dialog)
        title, standard = QLineEdit(QSettings().value('report_title', 'Glycan profiles')), QLineEdit()
        standard.setPlaceholderText('None, or e.g. H5N3A2 or H5N3A2,-2,17.1')
        standard.setToolTip("Internal standards spiked into every sample (measured in the runs' MS1 survey scans, which .mgf files and .xlsx spectra tables do not hold), separated by spaces, each a composition, optionally with its charge and RT in minutes; the first is the reference of every sample's glycan amount")
        form.addRow('Title', title)
        form.addRow('Internal standard', standard)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        dialog.setMinimumWidth(460)
        while True:
            if dialog.exec() != QDialog.Accepted:
                return
            with IMPORT_LOCK:
                from candycrunch.reporting import read_standard
            try:
                standards = [read_standard(x) for x in standard.text().split()]
            except ValueError as error:
                QMessageBox.warning(self, 'Batch report', str(error))
                continue
            # (a standard is measured in the runs' survey scans, which the results do not keep)
            missing = [f for f in payload['files'] if not os.path.exists(f)] if standards else []
            if missing:
                QMessageBox.warning(self, 'Batch report', f'The internal standard is measured in the runs\' files, and {len(missing)} of them are not where they were, e.g. {missing[0]}')
                continue
            break
        QSettings().setValue('report_title', title.text().strip() or 'Glycan profiles')
        path, _ = _save_as(self, 'Save batch report', 'report', [EXCEL])
        if not path:
            return
        # The settings by the names the app gives them; the report adds what the runs tell (ion mode, mass analyzers, activation)
        named = lambda choices, value: next((label for label, v in choices if v == value), str(value))
        # (a first word with capitals inside, as RapiFluor-MS or InstantPC, keeps its case)
        lower = lambda text: text[0].lower() + text[1:] if len(text) > 1 and text[1].islower() and text.split(' ')[0][1:].islower() else text
        classes, ends = settings.get('glycan_class', 'O'), settings.get('modification', 'reduced')
        ends = '+'.join(ends) if isinstance(ends, (list, tuple)) else ends
        end = (lower(named(REDUCING_ENDS, 'unreduced')) if not settings.get('mass_tag') else f"label of {settings['mass_tag']} Da") if ends == 'custom' else lower(named(REDUCING_ENDS, ends))
        shown = {'glycan class': ' and '.join(named(GLYCAN_CLASSES, c) for c in ([classes] if isinstance(classes, str) else classes)), 'reducing end': end,
                 'sample preparation': lower(named(SAMPLE_PREPS, settings.get('sample_prep', 'underivatized'))), 'LC': lower(named(LCS, settings.get('lc', 'PGC')))}
        # Copies, as curation may go on while the report is written; a table of results made before the batch kept each run's fragment tolerance takes the
        # tolerance the spectra here are annotated at
        trap = settings.get('trap')
        tolerance = {'orbitrap': (0.02, 15.0), 'other': (0.05, None)}.get(trap, (settings.get('ppm_thresh', DEFAULTS['ppm_thresh']) * MZ_REF / 1e6, None))
        tables = {}
        for run, (table, spectra) in payload['tables'].items():
            table = table.copy()
            table.attrs.setdefault('fragment_tolerance', tolerance)
            tables[run] = (table, spectra)
        features = payload['features'].copy()

        def write():
            with IMPORT_LOCK:
                from candycrunch.reporting import glycan_report
                import candycrunch.prediction, candycrunch.analysis, candycrunch.differential, glycowork.motif.annotate, glycowork.motif.draw
            glycan_report(features, tables, path, spectra_filepaths = payload['files'], standards = standards, modification = settings.get('modification', 'reduced'),
                          sample_prep = settings.get('sample_prep', 'underivatized'), title = title.text().strip() or 'Glycan profiles', settings = shown,
                          mass_tag = settings.get('mass_tag'), sialic_derivatization = settings.get('sialic_derivatization'))

        self.status.emit(f'Writing the report of {len(tables)} runs, with an annotated spectrum per glycan…')
        _draw_in_background(self, write, path)

    def export_mirage(self):
        """mirage_report of the experiment: its settings and glycan peaks (and, for a batch, its quantification across runs) as MIRAGE asks glycomics MS data
        to be reported, for GlycoPOST and other MIRAGE repositories; copies, as curation may go on while it is written"""
        path, _ = _save_as(self, 'Save MIRAGE report', 'mirage', [EXCEL])
        if not path:
            return
        payload = self.payload
        tables = {run: table.copy() for run, (table, _) in payload['tables'].items()}
        features = None if payload['features'] is None else payload['features'].copy()
        # (the groups of Compare groups, over whose runs the quantification's statistics are computed separately)
        groups = dict((payload.get('comparison') or {}).get('groups') or {})

        def write():
            with IMPORT_LOCK:
                from candycrunch.reporting import mirage_report
                import candycrunch.prediction
            mirage_report(tables, path, features = features, settings = payload['settings'], files = payload['files'], title = payload['name'], groups = groups or None)

        self.status.emit('Writing the MIRAGE report…')
        _draw_in_background(self, write, path)

    def fill_glycans(self):
        """Add glycans…: the glycans of a transition list that the experiment's results lack, quantified from its runs' survey scans (fill_transitions) in a
        thread, as MS1-only rows of each run and cells of the feature table"""
        path, _ = QFileDialog.getOpenFileName(self, 'Add glycans from a transition list', QSettings().value('folder', os.path.expanduser('~')),
                                              'Transition lists (*.csv *.tsv *.txt *.xlsx);;All files (*)')
        if not path:
            return
        payload = self.payload
        try:
            with IMPORT_LOCK:
                entries = read_transition_list(path)
        except Exception as error:
            QMessageBox.warning(self, 'Add glycans', f'This list cannot be used: {error}')
            return
        # (the results do not keep the survey scans)
        missing = [f for f in payload['files'] if not os.path.exists(f)]
        if missing:
            QMessageBox.warning(self, 'Add glycans', f"The glycans are quantified from the runs' files, and {len(missing)} of them are not where they were, e.g. {missing[0]}")
            return
        tables = {run: (table.copy(), spectra) for run, (table, spectra) in payload['tables'].items()}
        features = None if payload['features'] is None else payload['features'].copy()
        self.add_glycans.setEnabled(False)
        self.status.emit(f'Quantifying {len(entries)} glycans in {len(tables)} run{"s" * (len(tables) != 1)} from the survey scans…')

        def work():
            try:
                with IMPORT_LOCK:
                    from candycrunch.prediction import fill_transitions
                result, error = fill_transitions(tables, entries, payload['files'], features = features, **payload['settings']), ''
            except Exception as e:
                result, error = None, str(e) or type(e).__name__
            with contextlib.suppress(RuntimeError):
                self.glycans_added.emit(payload, result, error)

        threading.Thread(target = work, daemon = True).start()

    def add_filled(self, payload, result, error):
        """Takes what Add glycans… quantified into the experiment: the tables as they are now (curated meanwhile, perhaps) with the abundances rescaled and the
        new rows after them, curation columns and all"""
        self.add_glycans.setEnabled(True)
        if error:
            QMessageBox.critical(self, 'Add glycans', f'The glycans could not be quantified:\n{error}')
            return
        tables, features, messages = result
        added, filled = 0, set()
        for run, (df, spectra) in tables.items():
            live, live_spectra = payload['tables'][run]
            # (a run given back as it was, nothing added and nothing rescaled, stays as it is, in the feature table too: it may hold no abundances, as an
            # .mgf run's results, or have been integrated again meanwhile)
            if len(df) == len(live):
                continue
            filled.add(run)
            new = df.iloc[len(live):].assign(curation = '', excluded = False, _top1 = lambda x: x['top1_pred'])
            live = live.assign(rel_abundance = df['rel_abundance'].values[:len(live)])
            table = new[live.columns].reset_index(drop = True) if live.empty else pd.concat([live, new[live.columns]], ignore_index = True)
            # (concat keeps attrs only where both tables have the same, which curation meanwhile changes)
            table.attrs = {**df.attrs, **live.attrs}
            payload['tables'][run] = (table, list(live_spectra) + [None] * len(new))
            added += len(new)
        if features is not None and 'top1_pred' in features.columns:
            live = payload['features']
            # (only each run's abundances and evidence: the rest may have been curated meanwhile)
            changed = [c for c in features.columns if c in live.columns and (c in filled or c.removeprefix('evidence_') in filled)]
            live = live.assign(**{c: features[c].values[:len(live)] for c in changed})
            new = features.iloc[len(live):].assign(curation = '', excluded = False, _top1 = lambda x: x['top1_pred'])
            payload['features'] = new.reindex(columns = live.columns).reset_index(drop = True) if live.empty else pd.concat([live, new.reindex(columns = live.columns)], ignore_index = True)
            payload['features'].attrs = {**features.attrs, **live.attrs}
        if added:
            self.dirty = True
            if payload is self.payload:
                label = self.dataset.currentData()
                self.show_experiment()
                self.dataset.setCurrentIndex(max(self.dataset.findData(label), 0))
        self.status.emit(f'Added {added} glycan peak{"s" * (added != 1)} from the transition list')
        QMessageBox.information(self, 'Add glycans', '\n'.join(messages))


def _parse_peaks(text):
    """The peaks of a pasted peak list, [m/z] or [m/z, intensity] per line. Columns are split at tabs or semicolons, else at spaces, else at commas (CSV).
    Within a column, a comma is a decimal comma where its line has no '.' (Excel or CSV in comma-decimal locales: 1234,5678<Tab>100, also space-separated) and
    a thousands separator where it has one (Excel's 1,250,000 gave 1, and 1,204.0874 m/z 1), the later of a point and a comma is the decimal mark (1.250,5), and
    spaces within a tab-separated column separate thousands (1 250 000). Lines that start with text are no peaks (headers, and the TITLE=, PEPMASS=, CHARGE=
    lines of a pasted mgf spectrum, whose numbers became peaks)"""
    peaks = []
    for line in text.splitlines():
        line = line.strip()
        if not re.match(r'\.?\d', line):
            continue
        numbers = []
        for field in re.split(r'[\t;]+', line) if re.search(r'[\t;]', line) else re.split(r'\s+', line) if re.search(r'\s', line) else line.split(','):
            field = re.sub(r'\s', '', field).strip(',')
            mark = ',' if field.rfind(',') > field.rfind('.') and ('.' not in line or '.' in field) else '.'
            numbers += [float(x) for x in re.findall(r'\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', field.replace('.' if mark == ',' else ',', '').replace(',', '.'))]
        peaks.append(numbers[:2])
    return [p for p in peaks if p and p[0] > 0]


class PeakModel(QAbstractTableModel):
    """The CandyCrumbs tab's peaks, [m/z, intensity] per row (rows), and an empty last row into which a peak is typed"""

    def __init__(self):
        super().__init__()
        self.rows = []

    def set(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent = QModelIndex()):
        return 0 if parent.isValid() else len(self.rows) + 1

    def columnCount(self, parent = QModelIndex()):
        return 0 if parent.isValid() else 2

    def headerData(self, section, orientation, role = Qt.DisplayRole):
        if orientation != Qt.Horizontal:
            return None
        if role == Qt.DisplayRole:
            return ('m/z', 'Intensity')[section]
        # The first click on Intensity sorts from the most intense peak, on m/z from the lowest
        if role == Qt.InitialSortOrderRole:
            return (Qt.AscendingOrder, Qt.DescendingOrder)[section].value
        return None

    def data(self, index, role = Qt.DisplayRole):
        if index.row() == len(self.rows):
            return None
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if role in (Qt.DisplayRole, Qt.EditRole):
            value = self.rows[index.row()][index.column()]
            return f'{value:.4f}' if index.column() == 0 else f'{value:.6g}'
        return None

    def flags(self, index):
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable

    def setData(self, index, value, role = Qt.EditRole):
        """A typed number, with a decimal point or comma; an m/z typed into the empty last row adds a peak of intensity 100, as a pasted peak without one gets"""
        text = str(value).strip()
        try:
            number = float(text.replace(',', '') if '.' in text else text.replace(',', '.'))
        except ValueError:
            return False
        if not np.isfinite(number) or number < 0 or (number == 0 and index.column() == 0) or (index.row() == len(self.rows) and index.column() == 1):
            return False
        if index.row() == len(self.rows):
            self.beginInsertRows(QModelIndex(), len(self.rows) + 1, len(self.rows) + 1)
            self.rows.append([number, 100.0])
            self.endInsertRows()
            self.dataChanged.emit(self.index(index.row(), 0), self.index(index.row(), 1))
            return True
        self.rows[index.row()][index.column()] = number
        self.dataChanged.emit(index, index)
        return True

    def sort(self, column, order = Qt.AscendingOrder):
        """By m/z (column 0) or intensity (1), ties in their order before; the empty row stays last, and selected peaks stay selected"""
        self.layoutAboutToBeChanged.emit()
        moved = sorted(range(len(self.rows)), key = lambda i: self.rows[i][column], reverse = order == Qt.DescendingOrder)
        position = {old: new for new, old in enumerate(moved)}
        self.rows = [self.rows[i] for i in moved]
        old = self.persistentIndexList()
        self.changePersistentIndexList(old, [self.index(position.get(i.row(), i.row()), i.column()) for i in old])
        self.layoutChanged.emit()


class PeakTable(QTableView):
    """The CandyCrumbs tab's peaks as a table, in place of a text box that could not be sorted: a click on m/z or Intensity sorts it (Intensity from the most
    intense peak first), Ctrl+V puts a pasted peak list (_parse_peaks) in place of its peaks, Ctrl+C copies the selected peaks and Delete removes them, and a
    peak is typed into the empty last row. setPlainText and toPlainText as the text box had them, toPlainText in m/z order whatever the table shows"""

    def __init__(self):
        super().__init__()
        self.setModel(PeakModel())
        self.verticalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed | QAbstractItemView.AnyKeyPressed)
        self.setSortingEnabled(True)
        self.sortByColumn(0, Qt.AscendingOrder)
        self.setToolTip('Click m/z or Intensity to sort the peaks. Ctrl+V puts a pasted peak list in place of these peaks (m/z, then intensity if you have it, '
                        'columns separated by tabs, commas, or spaces, as copied from Excel or a spectrum viewer); Ctrl+C copies the selected peaks, Delete '
                        'removes them, and a peak is typed into the empty last row')

    def setPlainText(self, text):
        self.model().set([numbers + [100.0] * (len(numbers) == 1) for numbers in _parse_peaks(text)])
        header = self.horizontalHeader()
        self.sortByColumn(header.sortIndicatorSection(), header.sortIndicatorOrder())

    def toPlainText(self):
        return '\n'.join(f'{mz:.4f}\t{intensity:.6g}' for mz, intensity in sorted(self.model().rows))

    def keyPressEvent(self, event):
        rows = sorted({index.row() for index in self.selectionModel().selectedRows()} - {len(self.model().rows)})
        if event.matches(QKeySequence.Paste) and _parse_peaks(QApplication.clipboard().text()):
            self.setPlainText(QApplication.clipboard().text())
        elif event.matches(QKeySequence.Copy) and rows:
            QApplication.clipboard().setText('\n'.join(f'{self.model().rows[r][0]:.4f}\t{self.model().rows[r][1]:.6g}' for r in rows))
        elif event.key() in (Qt.Key_Delete, Qt.Key_Backspace) and rows and self.state() != QAbstractItemView.EditingState:
            self.model().set([row for i, row in enumerate(self.model().rows) if i not in rows])
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        # How to fill it, below its empty row, while it holds no peaks (the text box's placeholder)
        if not self.model().rows:
            painter = QPainter(self.viewport())
            painter.setPen(self.palette().placeholderText().color())
            painter.drawText(self.viewport().rect().adjusted(6, self.rowHeight(0) + 6, -6, -6), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
                             'Paste a peak list here (Ctrl+V): m/z, then intensity if you have it, columns separated by tabs, commas, or spaces, so pasting '
                             'straight from Excel or a spectrum viewer works. Or type a peak into the empty row.')
            painter.end()


class CrumbsTab(QWidget):
    """Stand-alone CandyCrumbs: annotate any peak list with any glycan, composition, or glycopeptide"""
    log = Signal(str)

    def __init__(self, images):
        super().__init__()
        self.images = images
        form_widget = QWidget()
        form_widget.setObjectName('settings')
        layout = QVBoxLayout(form_widget)
        layout.setContentsMargins(14, 8, 14, 14)
        layout.addWidget(_label('Structure'))
        self.structure = QLineEdit()
        self.structure.setPlaceholderText('Fuc(a1-2)Gal(b1-3)GalNAc, a composition, or a glycopeptide')
        layout.addWidget(self.structure)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(70)
        layout.addWidget(self.preview)
        layout.addWidget(_label('Peaks'))
        self.peaks = PeakTable()
        self.peaks.setMinimumHeight(150)
        layout.addWidget(self.peaks, 1)
        form = QFormLayout()
        # Up to 8 as in the Predict tab; glycopeptides often carry 5+ and more
        self.charge = _combo([(f'{z:+d}', z) for z in [*range(-1, -9, -1), *range(1, 9)]])
        self.modification = _combo(REDUCING_ENDS + [('Glycolic acid (on Ser)', 'glycolate'), ('Lactic acid (on Thr)', 'lactate')])
        self.mass_tag = _spin(-1000, 3000, 1, 4, ' Da')
        self.sample_prep = _combo(SAMPLE_PREPS)
        self.sialic = _combo(SIALIC_DERIVATIZATIONS)
        self.sialic.setToolTip(SIALIC_TIP)
        self.cleavages = _spin(1, 4, 1)
        self.cleavages.setValue(3)
        self.cleavages.setToolTip('Maximum number of concurrent cleavages per fragment')
        self.fragmentation = _combo(FRAGMENTATIONS)
        self.fragmentation.setToolTip('Restricts peptide backbone ion types for glycopeptides (not EED/EDD/NETD/UVPD); every method but CID/HCD also '
                                      'annotates free-glycan fragments one or two hydrogen atoms off (odd-electron, hydrogen-shifted ions), keeps their '
                                      'cross-rings, and lets a fragment keeping the precursor\'s metal cation have two cleavages. Open in CandyCrumbs sets it to the '
                                      'run\'s activation where the file names one (Bruker mzXML of CompassXport names none)')
        self.ms3_precursor = _spin(0, 5000, 1, 4, ' m/z')
        self.ms3_precursor.setSpecialValueText('None (MS2 spectrum)')
        self.ms3_precursor.setToolTip('For an MS3 spectrum: m/z of the MS2 fragment that was isolated, so its peaks are only annotated as fragments of that '
                                      'fragment (glycan structures only)')
        # metal_cations of CandyCrumbs, as the results' spectrum takes it from the peak's adduct: fragments of a protonated precursor carry no metal cation
        self.carrier = _combo([('Protons, Na+, or K+', True), ('Protons', False), ('Li+', {'+Li'})])
        self.carrier.setToolTip('What carries the positive charge of the precursor: fragments of a protonated precursor carry no metal cation, so Protons keeps '
                                'Na+ and K+ fragments out of the annotation; Open in CandyCrumbs sets it from the peak')
        # As wide as their longest choice, these made the form wider than its limit, which cut off its right edge
        for box in (self.modification, self.sample_prep, self.sialic):
            box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.addRow('Precursor charge', self.charge)
        form.addRow('Reducing end', self.modification)
        form.addRow('Tag mass', self.mass_tag)
        form.addRow('Derivatization', self.sample_prep)
        form.addRow('Sialic acid linkage', self.sialic)
        # The tolerance and fragment types set the annotation as the settings here do, so they are in this form rather than above the spectrum
        self.spectrum = SpectrumPanel(settings = False)
        tolerance = QWidget()
        tolerance.setToolTip(self.spectrum.tolerance.toolTip())
        row = QHBoxLayout(tolerance)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.spectrum.tolerance, 1)
        row.addWidget(self.spectrum.unit)
        form.addRow('Fragment tolerance', tolerance)
        form.addRow('Fragment types', self.spectrum.fragment_types)
        form.addRow('Max. cleavages', self.cleavages)
        form.addRow('Fragmentation', self.fragmentation)
        form.addRow('MS3 precursor', self.ms3_precursor)
        form.addRow('Charge carrier', self.carrier)
        layout.addLayout(form)
        self.go = QPushButton('Annotate spectrum')
        self.go.setObjectName('run')
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(self.spectrum, 'Annotated spectrum')
        tabs.addTab(self.spectrum.fragment_page, 'Fragments')
        splitter = QSplitter(Qt.Horizontal)
        pane = _form_pane(FormArea(form_widget), self.go)
        pane.setMaximumWidth(420)
        splitter.addWidget(pane)
        splitter.addWidget(tabs)
        splitter.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(splitter)
        self.spectrum.show_message('Enter a structure and a peak list, then annotate the spectrum')
        form.setRowVisible(self.mass_tag, False)
        form.setRowVisible(self.carrier, False)
        self.charge.currentIndexChanged.connect(lambda: form.setRowVisible(self.carrier, self.charge.currentData() > 0))
        # A spectrum from the results: (structure, peak list, competing structures and whether it is ion-trap CID), which the results' spectrum annotates with
        # as long as structure and peaks stay as loaded
        self.loaded = None
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(350)
        self.debounce.timeout.connect(self.update_preview)
        self.structure.textChanged.connect(self.debounce.start)
        self.structure.returnPressed.connect(self.annotate)
        self.modification.currentIndexChanged.connect(lambda: form.setRowVisible(self.mass_tag, self.modification.currentData() == 'custom'))
        self.go.clicked.connect(self.annotate)
        # Once a spectrum is annotated, a changed setting annotates it again, as the tolerance and fragment types did above the spectrum, so the spectrum never
        # shows other settings than the form; through a timer, so that load, which sets them all and then annotates, annotates once
        self.again = QTimer(self)
        self.again.setSingleShot(True)
        self.again.setInterval(0)
        self.again.timeout.connect(self.annotate)
        for box in (self.charge, self.modification, self.sample_prep, self.sialic, self.fragmentation, self.carrier, self.spectrum.unit, self.spectrum.fragment_types):
            box.currentIndexChanged.connect(lambda: self.spectrum.spec is not None and self.again.start())
        for box in (self.mass_tag, self.cleavages, self.ms3_precursor, self.spectrum.tolerance):
            box.valueChanged.connect(lambda: self.spectrum.spec is not None and self.again.start())
        # Ctrl+Enter annotates from anywhere in the tab, also from the peak list, where Enter starts a new line
        QShortcut(QKeySequence('Ctrl+Return'), self, self.annotate).setContext(Qt.WidgetWithChildrenShortcut)
        self.go.setToolTip(f'Annotates the peaks with the structure ({QKeySequence("Ctrl+Return").toString(QKeySequence.NativeText)})')
        images.ready.connect(lambda key: key[:2] == (self.structure.text().strip(), False) and self.update_preview())
        self.support_highlight = None
        self.spectrum.support_hovered.connect(lambda highlight: (setattr(self, 'support_highlight', highlight), self.update_preview()))
        # The inputs of the annotation last written to the log
        self.logged = None
        self.spectrum.annotated.connect(self.log_annotation)

    def log_annotation(self, request, summary):
        """Writes an annotation to the log (View > Log): what it was made with, as CandyCrumbs takes it, and the summary shown above the spectrum; once per
        input, as a resized panel or a toggled cartoon draws it again"""
        inputs = {k: v for k, v in request.items() if k not in ('figsize', 'cartoons', 'toggles', 'palette', 'key')}
        if inputs == self.logged:
            return
        self.logged = inputs
        settings = ([f'charge {request["charge"]:+d}', request['sample_prep']] + ([f'mass tag {request["mass_tag"]:.4f} Da'] if request['mass_tag'] else []) +
                    [f'tolerance {request["ppm"]:g} ppm' if request['ppm'] is not None else f'tolerance {request["tolerance"]:g} Da'] + [f'{k} = {v}' for k, v in request['kwargs'].items()])
        self.log.emit(f'CandyCrumbs tab: {request["structure"]} on {len(request["mzs"])} peaks ({", ".join(settings)}): {summary}\n')

    def update_preview(self):
        text = self.structure.text().strip()
        # While a supporting peak is hovered, its fragment and cleaved bond are highlighted; the plain drawing stays until that version is rendered (or
        # if the installed glycowork cannot draw it)
        image = self.images.get(text, compact = False, urgent = True, highlight = self.support_highlight[1:]) if self.support_highlight and self.support_highlight[0] == text else None
        image = image if image is not None and not image.isNull() else self.images.get(text, compact = False, urgent = True) if text and '*' not in text else QImage()
        if image is None:
            self.preview.setText('Drawing…')
        elif not text or '*' in text:
            self.preview.clear()
        elif image.isNull():
            self.preview.setText('GlycoDraw cannot draw this; CandyCrumbs may still read it')
        else:
            # As in the results' detail drawing: at most its natural size, the panel's width and 150 px high, and the label as high as the drawing
            ratio = self.devicePixelRatioF()
            pixmap = QPixmap.fromImage(image.scaled(QSize(min(int(image.width() * 0.3), self.preview.width() - 10), 150) * ratio, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            pixmap.setDevicePixelRatio(ratio)
            self.preview.setMinimumHeight(max(70, round(pixmap.height() / ratio)))
            self.preview.setPixmap(pixmap)

    def load(self, request):
        settings = request['settings']
        self.structure.setText(request['structure'] or '')
        # Intensities to six significant digits: one decimal turned those of runs whose intensities are small numbers (below 1 in some readers' runs) into
        # 0.0 or moved them by percents, so the tab annotated another spectrum than the one shown in the results
        self.peaks.setPlainText('\n'.join(f'{mz:.4f}\t{intensity:.6g}' for mz, intensity in sorted(request['peaks'].items())))
        _set_combo(self.charge, request['charge'])
        modification = settings.get('modification')
        modification = '+'.join(modification) if isinstance(modification, (list, tuple)) else modification
        _set_combo(self.modification, 'unreduced' if modification == 'custom' and not settings.get('mass_tag') else modification)
        self.mass_tag.setValue(settings.get('mass_tag') or 0)
        _set_combo(self.sample_prep, settings.get('sample_prep'))
        sialic = settings.get('sialic_derivatization')
        self.sialic.setCurrentIndex(next((i for i, (_, v) in enumerate(SIALIC_DERIVATIZATIONS) if v == (tuple(sialic) if isinstance(sialic, list) else sialic)), 0))
        self.ms3_precursor.setValue(request.get('ms3_precursor') or 0)
        metals = request.get('metal_cations', True)
        self.carrier.setCurrentIndex(0 if metals is True else 2 if metals and '+Li' in metals else 1)
        # (Any where the run names no electron-based or UV activation)
        _set_combo(self.fragmentation, request.get('fragmentation_method'))
        self.spectrum.set_tolerance(*request['tolerance'])
        self.loaded = (self.structure.text().strip(), self.peaks.toPlainText(), {'candidates': request.get('candidates', []), 'ion_trap': request.get('ion_trap', False)})
        self.annotate()

    def annotate(self):
        # A number typed into a spin box counts once the box loses focus or takes Enter (no keyboard tracking), which Ctrl+Return does not do
        if isinstance(QApplication.focusWidget(), (QSpinBox, QDoubleSpinBox)):
            QApplication.focusWidget().interpretText()
        # and a peak being typed into the peak table once its editor commits it (Return, Tab, or focus loss), which Ctrl+Return does not do either
        editor = self.peaks.indexWidget(self.peaks.currentIndex())
        if editor is not None and self.peaks.state() == QAbstractItemView.EditingState:
            self.peaks.commitData(editor)
        # (after the spin box line, whose new value asks for an annotation too) this one reads every setting changed since the last
        self.again.stop()
        peaks = sorted(self.peaks.model().rows)
        structure = self.structure.text().strip()
        if not structure or not peaks:
            self.spectrum.show_message('Enter a structure and at least one peak')
            return
        if '*' not in structure:
            with IMPORT_LOCK:
                from glycowork.motif.processing import canonicalize_iupac, is_composition
            # CandyCrumbs reads IUPAC-condensed only and annotated nothing in a structure written otherwise (Galb1-3GalNAc, Neu5Aca2-3Galb1-3GalNAc), which the
            # drawing, through glycowork, still showed; it gets the structure as glycowork reads it, which the box then shows
            if not is_composition(structure):
                with contextlib.suppress(Exception):
                    structure = canonicalize_iupac(structure)
                if structure != self.structure.text().strip():
                    self.structure.setText(structure)
                with IMPORT_LOCK:
                    from glycowork.motif.tokenization import glycan_to_mass
                try:
                    glycan_to_mass(structure)
                except ValueError as error:
                    self.spectrum.show_message(str(error).split(';')[0])
                    return
        settings = {'modification': self.modification.currentData(), 'mass_tag': self.mass_tag.value() if self.modification.currentData() == 'custom' else None,
                    'sample_prep': self.sample_prep.currentData()}
        kwargs = {'max_cleavages': self.cleavages.value()}
        if self.fragmentation.currentData():
            kwargs['fragmentation_method'] = self.fragmentation.currentData()
        if self.sialic.currentData():
            kwargs['sialic_derivatization'] = self.sialic.currentData()
        if self.ms3_precursor.value():
            # X cross-rings within the isolated fragment explain random MS3 peaks as often as real ones
            kwargs.update(ms3_precursor = self.ms3_precursor.value(), disable_X_cross_rings = True)
        if self.charge.currentData() > 0:
            kwargs['metal_cations'] = self.carrier.currentData()
        if self.loaded and self.loaded[:2] == (structure, self.peaks.toPlainText()):
            kwargs.update(self.loaded[2])
        self.spectrum.annotate(structure, [p[0] for p in peaks], [p[1] for p in peaks],
                               self.charge.currentData(), _mass_tag(settings), self.sample_prep.currentData(), **kwargs)


class _SortItem(QTableWidgetItem):
    """A table cell shown as text and sorted by its value, where it has one"""

    def __init__(self, text, value = None):
        super().__init__(text)
        self.value = value

    def __lt__(self, other):
        # PySide6 sends QTableWidgetItem.__lt__ back to this override, so super() recursed until the stack overflowed
        return self.value < other.value if self.value is not None and other.value is not None else self.text() < other.text()


class CompareTab(QWidget):
    """Differential abundance between groups of runs of one experiment: glycowork's differential expression (two groups) or ANOVA (three or more) on its
    feature table, run in a process of its own; the groups and the last comparison are kept with the experiment, so they are saved with the results"""
    done = Signal(object, object, object)
    # The groups or the comparison changed, so the results need saving
    changed = Signal()
    status = Signal(str)
    log = Signal(str)
    # (path, error or '') of an export drawn in the background (_draw_in_background)
    exported = Signal(str, str)
    # How glycowork's result columns are shown: title, decimals ('p' for p-values) and tooltip; other columns are shown under their own names
    COLUMNS = {'Mean abundance': ('Mean (imputed)', 2, 'Mean relative abundance (%) over the compared runs, with missing values imputed as tested'),
               'Log2FC': ('Log2FC', 2, None), 'F statistic': ('F', 2, 'F statistic of the one-way ANOVA (variance-moderated)'),
               'Effect size': ('Effect size', 2, None), 'p-val': ('p', 'p', 'p-value of the test'),
               'corr p-val': ('q', 'p', 'p-value corrected for multiple testing (Benjamini-Hochberg); significant below the sample-size-adjusted alpha'),
               'corr Levene p-val': ('Variance p', 'p', "Corrected p-value of Levene's test: low where the groups differ in their spread"),
               'Equivalence p-val': ('Equivalence p', 'p', 'Corrected p-value of the equivalence test (TOST): low where the groups are the same within a '
                                                         'small effect, for features the test does not find different'),
               'Residual p-val': ('Residual p', 'p', 'p-value of the part of this motif not explained by the more specific motifs it contains'),
               'Redistribution p-val': ('Redistribution p', 'p', 'p-value of a shift among the more specific motifs this motif contains'),
               'Residual effect size': ('Residual effect', 2, 'Effect size of the part of this motif not explained by the more specific motifs it contains'),
               'Explained by': ('Explained by', None, 'More specific motifs this motif contains, with their effect sizes'),
               'Found in': ('Found in', None, 'Runs of each group in which this was found; one missing from every run of a group is tested on its detection '
                                             "(Fisher's exact test), as its log-ratio there is no measurement"),
               'Features': ('Features', 0, 'Features of the feature table with this structure (or composition), summed')}

    def __init__(self, images):
        super().__init__()
        self.session, self.experiment, self.result, self.pool, self.row, self.busy = None, None, None, None, None, None
        self.absent, self.volcano_rows = np.zeros(0, bool), {}
        form_widget = QWidget()
        form_widget.setObjectName('settings')
        layout = QVBoxLayout(form_widget)
        layout.setContentsMargins(14, 8, 14, 14)
        layout.addWidget(_label('Experiment'))
        self.experiments = QComboBox()
        self.experiments.setToolTip('Only runs harmonized together, in one experiment, share a feature table and can be compared')
        layout.addWidget(self.experiments)
        layout.addWidget(_label('Groups'))
        layout.addWidget(_label('Give each run its group (such as control or treated); runs without a group are left out, and the first group is the '
                                'reference. For a paired comparison of two groups (the same subjects in both), give both runs of a subject the same pair. '
                                'To compare the groups within a variable that also changes the glycome (such as secretor status, sex, age, or batch), give '
                                'every run its value as covariate.', 'hint'))
        self.runs = QTableWidget(0, 4)
        self.runs.setHorizontalHeaderLabels(['Run', 'Group', 'Pair', 'Covariate'])
        self.runs.verticalHeader().setVisible(False)
        self.runs.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.runs.horizontalHeader().setHighlightSections(False)
        self.runs.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.runs.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed | QAbstractItemView.AnyKeyPressed)
        self.runs.setWordWrap(False)
        # Run names of one experiment share their start and differ at their end (replicate, plate position), so a name too long is shortened in its middle
        self.runs.setTextElideMode(Qt.ElideMiddle)
        self.runs.setMinimumHeight(150)
        layout.addWidget(self.runs, 1)
        buttons = QHBoxLayout()
        self.set_group, self.set_covariate, self.guess = QPushButton('Set group…'), QPushButton('Set covariate…'), QPushButton('Guess from run names')
        self.set_group.setToolTip('Gives the selected runs one group')
        self.set_covariate.setToolTip('Gives the selected runs one covariate value (such as non-secretor); numbers (such as ages) are a slope, anything else a '
                                      'factor')
        self.guess.setToolTip('Groups runs whose names differ only in a leading number or a trailing replicate number (ctrl_1, ctrl_2, tumor_1, ...)')
        buttons.addWidget(self.set_group)
        buttons.addWidget(self.set_covariate)
        buttons.addWidget(self.guess)
        layout.addLayout(buttons)
        layout.addWidget(_label('Comparison'))
        form = QFormLayout()
        self.level = _combo([('Glycans', False), ('Motifs', True)])
        self.level.setToolTip('Glycans: each structure (or, without one, composition); motifs: glycowork\'s known motifs and its exhaustive monosaccharide and '
                              'linkage features, counted on the features with a structure')
        self.transform = _combo([('Automatic', None), ('CLR', 'CLR'), ('ALR', 'ALR')])
        self.transform.setToolTip('Log-ratio transform of the relative abundances, which removes their compositional bias: centered (CLR, with a scale model) '
                                  'or additive against the most stable glycan (ALR); automatic is ALR for more than 50 N-glycans, else CLR')
        self.min_samples = _spin(0, 100, 5, suffix = '% of runs')
        self.min_samples.setValue(10)
        self.min_samples.setToolTip('Share of all runs compared, over every group, that a glycan must be found in to be tested; rarer ones are left out of the test '
                                    'and its multiple-testing correction. A glycan missing from every run of a group is tested on its detection, so with two groups of '
                                    'equal size 50% still tests a glycan that one whole group shows. The default, 10%, tests nearly every glycan')
        self.impute = QCheckBox('Impute missing values')
        self.impute.setChecked(True)
        self.impute.setToolTip('Recommended: replaces abundances of 0 by glycowork\'s biosynthetic imputation from related glycans of the same run, instead of a '
                               'pseudocount. A glycan missing from every run of a group is tested on its detection either way')
        form.addRow('Compare', self.level)
        form.addRow('Transform', self.transform)
        form.addRow('Found in at least', self.min_samples)
        form.addRow('', self.impute)
        self.flagged = QCheckBox('Include flagged features')
        self.flagged.setToolTip('Features the pipeline flags as in-source fragments, peeling products, glucose oligomers, or glycans outside the run\'s glycan '
                                'classes are left out of the comparison unless this is checked; they stay in the feature table')
        form.addRow('', self.flagged)
        layout.addLayout(form)
        self.plan = _label('', 'hint')
        layout.addWidget(self.plan)
        self.go = QPushButton('Compare groups')
        self.go.setObjectName('run')
        top = QHBoxLayout()
        top.setContentsMargins(8, 6, 8, 4)
        self.summary = _label('', 'hint')
        self.summary.setTextFormat(Qt.RichText)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Filter by glycan, motif, or composition')
        QShortcut(QKeySequence.Find, self, lambda: (self.search.setFocus(), self.search.selectAll()))
        self.search.setClearButtonEnabled(True)
        self.export = QPushButton('Export')
        self.export.setMenu(QMenu(self))
        top.addWidget(self.search, 1)
        top.addWidget(self.export)
        self.model, self.proxy = TableModel(images), TableProxy()
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(58)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setHighlightSections(False)
        # Column widths from 200 rows (Qt's default 1000): the same widths, and a table of 3,000 rows opens in half the time
        self.table.horizontalHeader().setResizeContentsPrecision(200)
        self.table.setItemDelegateForColumn(0, StructureDelegate(images, self.table))
        self.volcano, self.by_group, self.posthoc = ChartView(palette = PALETTE), ChartView(palette = PALETTE), QTableWidget(0, 6)
        # a right click saves or edits either chart, in any format viscose writes, the volcano plot as Export draws it
        self.volcano.export, self.volcano.file = self.volcano_figure, lambda: os.path.join(QSettings().value('folder', os.path.expanduser('~')), 'volcano.png')
        self.by_group.file = lambda: os.path.join(QSettings().value('folder', os.path.expanduser('~')), 'by_group.png')
        self.posthoc.setHorizontalHeaderLabels(['Group', 'vs group', 'Difference', 'p (adjusted)', '95% interval', 'Significant'])
        self.posthoc.verticalHeader().setVisible(False)
        self.posthoc.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.posthoc.horizontalHeader().setStretchLastSection(True)
        self.posthoc.horizontalHeaderItem(2).setToolTip('Mean of the second group minus the mean of the first, on the transformed abundances')
        self.posthoc_note = _label('', 'hint')
        posthoc = QWidget()
        posthoc_layout = QVBoxLayout(posthoc)
        posthoc_layout.addWidget(self.posthoc_note)
        posthoc_layout.addWidget(self.posthoc, 1)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        # With three or more groups the volcano plot shows the ANOVA, or one pair of groups by the two-group test
        self.pair = QComboBox()
        self.pair.setToolTip('The groups the volcano plot compares: all of them (ANOVA effect size), or two of them (log2 fold change, by the two-group test of their runs)')
        # (as wide as its choices, down to 110 px, so that it does not widen the tab)
        self.pair.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.pair.setMinimumWidth(110)
        self.pair_row = QWidget()
        pair_layout = QHBoxLayout(self.pair_row)
        pair_layout.setContentsMargins(8, 4, 8, 0)
        pair_layout.addWidget(self.pair)
        pair_layout.addStretch(1)
        volcano = QWidget()
        volcano_layout = QVBoxLayout(volcano)
        volcano_layout.setContentsMargins(0, 0, 0, 0)
        volcano_layout.setSpacing(0)
        volcano_layout.addWidget(self.pair_row)
        volcano_layout.addWidget(self.volcano, 1)
        self.tabs.addTab(volcano, 'Volcano plot')
        self.tabs.addTab(self.by_group, 'By group')
        self.tabs.addTab(posthoc, 'Post-hoc tests')
        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.addWidget(self.table)
        self.splitter.addWidget(self.tabs)
        self.splitter.setSizes([380, 420])
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        summary_row = QHBoxLayout()
        summary_row.setContentsMargins(10, 8, 10, 0)
        summary_row.addWidget(self.summary, 1)
        right_layout.addLayout(summary_row)
        right_layout.addLayout(top)
        right_layout.addWidget(self.splitter, 1)
        # The groups pane starts 460 px wide and can be dragged wider, to read long run names in full
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(_form_pane(FormArea(form_widget), self.go))
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([460, 1000])
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(splitter)
        self.experiments.currentIndexChanged.connect(self.show_experiment)
        self.runs.itemChanged.connect(self.store_groups)
        self.level.currentIndexChanged.connect(self.update_plan)
        self.set_group.clicked.connect(lambda: self.set_selected(1))
        self.set_covariate.clicked.connect(lambda: self.set_selected(3))
        self.guess.clicked.connect(self.guess_groups)
        self.go.clicked.connect(self.run)
        self.done.connect(self.finished)
        self.exported.connect(lambda path, error: QMessageBox.critical(self, 'Export', f'Could not write {path}:\n{error}') if error else self.status.emit(f'Exported {os.path.basename(path)}'))
        self.search.textChanged.connect(self.proxy.set_needle)
        self.table.selectionModel().selectionChanged.connect(self.selection_changed)
        self.volcano.canvas.pressed.connect(self.volcano_pressed)
        self.redraw = QTimer(self)
        self.redraw.setSingleShot(True)
        self.redraw.setInterval(250)
        self.redraw.timeout.connect(lambda: self.result is not None and (self.draw_volcano(self.volcano.new_figure()), self.draw_selection()))
        self.volcano.canvas.resized.connect(lambda: self.result is not None and self.redraw.start())
        self.tabs.currentChanged.connect(lambda: self.row is not None and self.draw_selection())
        self.pair.currentIndexChanged.connect(lambda: self.result is not None and (self.draw_volcano(self.volcano.new_figure()), self.draw_selection(),
                                                                                   self.glycowork_volcano.setEnabled(len(self.shown()['groups']) == 2)))
        self.set_session(None)

    def set_session(self, session):
        """The experiments of new or opened results that can be compared: those with a feature table of at least four runs. New results of runs that
        had groups (the same experiment run again, with other settings) keep them"""
        earlier = {(e['name'], run): (c['groups'].get(run, ''), c['pairs'].get(run, ''), c.get('covariates', {}).get(run, ''))
                   for e in (self.session or {}).get('experiments', []) if (c := e.get('comparison')) for run in c['groups']}
        for experiment in (session or {}).get('experiments', []):
            kept = {run: earlier[(experiment['name'], run)] for run in experiment['tables'] if (experiment['name'], run) in earlier}
            if 'comparison' not in experiment and kept:
                experiment['comparison'] = {'groups': {run: g for run, (g, _, _) in kept.items()}, 'pairs': {run: p for run, (_, p, _) in kept.items() if p},
                                            'covariates': {run: v for run, (_, _, v) in kept.items() if v}, 'options': {}, 'result': None}
        self.session, self.experiment = session, None
        experiments = [e for e in (session or {}).get('experiments', []) if e.get('features') is not None and len(self.run_names(e)) >= 4]
        self.experiments.blockSignals(True)
        self.experiments.clear()
        for experiment in experiments:
            self.experiments.addItem(experiment['name'], id(experiment))
        self.experiments.blockSignals(False)
        self.experiments.setEnabled(len(experiments) > 1)
        self.show_experiment()

    def run_names(self, experiment):
        return [run for run in experiment['tables'] if run in experiment['features'].columns]

    def current(self):
        return next((e for e in (self.session or {}).get('experiments', []) if id(e) == self.experiments.currentData()), None)

    def show_experiment(self):
        self.experiment = experiment = self.current()
        for widget in (self.runs, self.set_group, self.set_covariate, self.guess, self.level, self.transform, self.min_samples, self.impute, self.flagged):
            widget.setEnabled(experiment is not None)
        self.runs.blockSignals(True)
        self.runs.setRowCount(0)
        if experiment is None:
            self.runs.blockSignals(False)
            self.update_plan()
            self.show_result(None, 'Comparing groups of runs needs at least four runs predicted together: put the runs of every group into one experiment '
                                   'on the Predict tab (its runs are harmonized onto one feature table) and run CandyCrunch.' if self.session else
                             'Run CandyCrunch on the runs of every group in one experiment, or open such results, to compare the groups.')
            return
        comparison = experiment.setdefault('comparison', {'groups': {}, 'pairs': {}, 'options': {}, 'result': None})
        for run in self.run_names(experiment):
            row = self.runs.rowCount()
            self.runs.insertRow(row)
            name = QTableWidgetItem(run)
            name.setFlags(name.flags() & ~Qt.ItemIsEditable)
            name.setToolTip(run)
            self.runs.setItem(row, 0, name)
            self.runs.setItem(row, 1, QTableWidgetItem(comparison['groups'].get(run, '')))
            self.runs.setItem(row, 2, QTableWidgetItem(comparison['pairs'].get(run, '')))
            self.runs.setItem(row, 3, QTableWidgetItem(comparison.get('covariates', {}).get(run, '')))  # sessions saved before covariates have none
        self.runs.blockSignals(False)
        self.runs.resizeColumnsToContents()
        self.runs.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        options = comparison['options']
        _set_combo(self.level, options.get('motifs', False))
        _set_combo(self.transform, options.get('transform'))
        self.min_samples.setValue(round(100 * options.get('min_samples', 0.1)))
        self.impute.setChecked(options.get('impute', True))
        self.flagged.setChecked(options.get('include_flagged', False))
        self.update_plan()
        self.show_result(comparison['result'])

    def groups(self):
        """{run: group}, {run: pair} and {run: covariate} as the run list holds them (blank cells left out)"""
        cells = [[(self.runs.item(r, c).text().strip() if self.runs.item(r, c) else '') for c in range(4)] for r in range(self.runs.rowCount())]
        return {run: g for run, g, _, _ in cells if g}, {run: p for run, g, p, _ in cells if g and p}, {run: v for run, g, _, v in cells if g and v}

    def store_groups(self):
        if self.experiment is not None:
            comparison = self.experiment['comparison']
            comparison['groups'], comparison['pairs'], comparison['covariates'] = self.groups()
            self.changed.emit()
            self.update_plan()

    def set_selected(self, column):
        """Gives the selected runs one group (column 1) or one covariate value (column 3)"""
        rows = sorted({index.row() for index in self.runs.selectionModel().selectedRows()})
        what = 'group' if column == 1 else 'covariate'
        if not rows:
            self.status.emit(f'Select the runs to give a {what} first')
            return
        names = list(dict.fromkeys(self.groups()[0 if column == 1 else 2].values()))
        text, ok = QInputDialog.getItem(self, f'Set {what}', f'{what.capitalize()} of the {len(rows)} selected run{"s" if len(rows) > 1 else ""}'
                                        f'{" (empty: leave them out)" if column == 1 else ""}:', names, 0, True)
        if ok:
            self.runs.blockSignals(True)
            for r in rows:
                self.runs.item(r, column).setText(text.strip())
            self.runs.blockSignals(False)
            self.store_groups()

    def guess_groups(self):
        """Groups runs by their names without a leading number (sample index, date) and trailing replicate numbers, if that gives two or more groups of
        two or more runs and every run a group"""
        names = [self.runs.item(r, 0).text() for r in range(self.runs.rowCount())]
        stems = [re.sub(r'(?:[\s._-]+(?:rep(?:licate)?|r|tech|bio)?[\s._-]*\d+|\d+)+$', '', re.sub(r'^\d+[\s._-]+', '', name), flags = re.IGNORECASE) or name
                 for name in names]
        counts = {s: stems.count(s) for s in stems}
        if len(counts) < 2 or len(counts) == len(names) or min(counts.values()) < 2:
            self.status.emit('The run names do not tell the groups apart; give each run its group')
            return
        self.runs.blockSignals(True)
        for r, stem in enumerate(stems):
            self.runs.item(r, 1).setText(stem)
        self.runs.blockSignals(False)
        self.store_groups()
        self.status.emit(f'Guessed {len(counts)} groups from the run names; check them')

    def options(self):
        return {'motifs': self.level.currentData(), 'transform': self.transform.currentData(), 'min_samples': self.min_samples.value() / 100,
                'impute': self.impute.isChecked(), 'include_flagged': self.flagged.isChecked()}

    def update_plan(self):
        """Says which test the groups make for, or what they are missing"""
        groups, pairs, covariates = self.groups() if self.experiment is not None else ({}, {}, {})
        members = {}
        for run, g in groups.items():
            members.setdefault(g, []).append(run)
        sizes, test = ', '.join(f'{html.escape(g)} ({len(m)})' for g, m in members.items()), 'paired' if pairs else "Welch's"
        # a covariate needs a value for every run compared, and a paired test none
        unset = len(groups) - len(covariates) if covariates else 0
        adjusted = f' Adjusted for the covariate ({len(set(covariates.values()))} values).' if covariates else ''
        # How the abundances compared were normalized, which the transform's choice alone did not say
        basis = ' Each run\'s abundances are shares of its summed glycan signal (MS1 peak areas, else precursor intensities), log-ratio transformed.'
        ready = len(members) >= 2 and min(len(m) for m in members.values()) >= 2 and not (pairs and len(members) > 2) and not unset and not (pairs and covariates)
        if self.experiment is None:
            text = ''
        elif len(members) < 2 or min(len(m) for m in members.values()) < 2:
            text = 'Give at least two groups of at least two runs each.' + (f' Now: {sizes}.' if sizes else '')
        elif unset:
            text = f'Give every run with a group its covariate value, or clear the covariate: {unset} run{"s have" if unset > 1 else " has"} none.'
        elif pairs and covariates:
            text = 'Pairs and covariates do not go together (a paired test already compares each subject with itself): clear one of them.'
        elif len(members) == 2:
            text = (f'{sizes}: {"linear-model" if covariates else test} t-test of each {"motif" if self.level.currentData() else "glycan"} (variance-moderated), with Benjamini-Hochberg correction; '
                    f'fold changes are {html.escape(list(members)[1])} over {html.escape(list(members)[0])}.{basis}{adjusted}')
        else:
            text = (f"{sizes}: {'ANCOVA' if covariates else 'one-way ANOVA'} of each {'motif' if self.level.currentData() else 'glycan'} (variance-moderated), with Benjamini-Hochberg correction and "
                    f"Tukey's post-hoc tests." + (' Pairs only work for two groups: clear them.' if pairs else basis + adjusted))
        self.plan.setText(text)
        self.go.setEnabled(self.busy is None and ready)

    def run(self):
        experiment = self.experiment
        if experiment is None or self.busy is not None:
            return
        groups, pairs, covariates = self.groups()
        experiment['comparison']['options'] = options = self.options()
        runs = [run for run in self.run_names(experiment) if run in groups]
        columns = [c for c in ('top1_pred', 'composition', 'excluded', 'flag') if c in experiment['features'].columns] + runs
        if self.pool is None or getattr(self.pool, '_broken', False):
            # One process for every comparison of the session, so glycowork is imported once; the window stays responsive while it runs
            self.pool = ProcessPoolExecutor(1, mp_context = mp.get_context('spawn'))
        from candycrunch.differential import compare_groups
        self.busy = experiment
        self.go.setEnabled(False)
        self.go.setText('Comparing…')
        self.status.emit('Comparing groups with glycowork…')
        future = self.pool.submit(compare_groups, experiment['features'][columns].copy(), {run: groups[run] for run in runs}, pairs, **options,
                                  covariates = {run: covariates[run] for run in runs if run in covariates} or None)
        future.add_done_callback(lambda future: future.cancelled() or self.done.emit(experiment, None if future.exception() else future.result(), future.exception()))

    def finished(self, experiment, result, error):
        self.busy = None
        self.go.setText('Compare groups')
        if error is not None:
            if not isinstance(error, ValueError):
                # A crashed process cannot take the next comparison
                self.shutdown()
            self.update_plan()
            QMessageBox.warning(self, 'Compare groups', f'The comparison did not run:\n{error}')
            return
        experiment['comparison']['result'] = result
        if result['log'].strip():
            self.log.emit(result['log'])
        if any(e is experiment for e in (self.session or {}).get('experiments', [])):
            self.changed.emit()
        self.update_plan()
        if experiment is self.experiment:
            self.show_result(result)
        self.status.emit('Compared ' + ' and '.join(result['groups']) if len(result['groups']) == 2 else f'Compared {len(result["groups"])} groups')

    def shutdown(self):
        if self.pool is not None:
            pool, self.pool = self.pool, None
            for process in list(getattr(pool, '_processes', {}).values()):
                process.terminate()
            pool.shutdown(wait = False, cancel_futures = True)

    def stale(self, result):
        """Whether the feature table was curated (structures assigned, features excluded) since the comparison"""
        from candycrunch.differential import abundance_table
        with IMPORT_LOCK:
            table, _ = abundance_table(self.experiment['features'], list(result['input'].columns[1:]), motifs = result['motifs'],
                                      include_flagged = result.get('include_flagged', False))
        return not table.equals(result['input'])

    def showEvent(self, event):
        # curation on the Predict tab may have changed the feature table since the comparison was shown
        super().showEvent(event)
        if self.experiment is not None and self.experiment['comparison']['result'] is not None:
            self.show_result(self.experiment['comparison']['result'], keep_row = self.row)

    def show_result(self, result, message = None, keep_row = None):
        self.result, self.row = result, None
        menu = self.export.menu()
        menu.clear()
        self.export.setEnabled(result is not None)
        self.tabs.setTabVisible(2, result is not None and len(result['groups']) > 2)
        pair = self.pair.currentData()
        self.pair.blockSignals(True)
        self.pair.clear()
        if result is not None and result.get('pairwise'):
            self.pair.addItem('All groups (ANOVA)', None)
            for a, b in result['pairwise']:
                self.pair.addItem(f'{b} vs {a}', f'{b} vs {a}')
            self.pair.setCurrentIndex(max(self.pair.findData(pair), 0) if pair is not None else 0)
        self.pair.blockSignals(False)
        self.pair_row.setVisible(self.pair.count() > 1)
        if result is None:
            self.summary.setText(html.escape(message or 'Give the runs their groups, then compare them.'))
            self.model.set_table(pd.DataFrame({'excluded': [], 'curation': []}), [])
            for chart in (self.volcano, self.by_group):
                chart.new_figure()
            return
        df = result['table'].assign(excluded = False, curation = '')
        two = len(result['groups']) == 2
        significant = int(df['significant'].sum())
        what = 'motifs' if result['motifs'] else 'glycans'
        groups = ' vs '.join(f'{html.escape(g)} ({len(result["members"][g])})' for g in result['groups'])
        stale = ' <b>The feature table was curated since: compare again to include the changes.</b>' if self.stale(result) else ''
        # missing from every run of a group: glycowork tests these on their detection
        present = result['values'].fillna(0) > 0
        self.absent = ~np.logical_and.reduce([present[result['members'][g]].any(axis = 1).to_numpy() for g in result['groups']])
        absent = (f" {int(self.absent.sum())} {what} missing from every run of a group are tested on their detection (Fisher's exact test)."
                  if self.absent.any() else '')
        left_out = f' Left out, without glycan signal: {html.escape(", ".join(result["left_out"]))}.' if result.get('left_out') else ''
        self.summary.setText(f'{groups}: {result["test"]}, {result["transform"]}-transformed, alpha = {result["alpha"]:.3f} (adjusted for {sum(map(len, result["members"].values()))} '
                             f'runs). <b>{significant} of {len(df)} {what}</b> differ significantly.{absent}{left_out}{stale}')
        labels = df['Glycan'].tolist()
        columns = [{'title': 'Motif' if result['motifs'] else 'Glycan', 'kind': 'structure', 'raw': labels, 'text': labels, 'image': labels}]
        for g in result['groups']:
            columns.append(_number_column(f'{g} (%)', df[f'Mean in {g}'], 2, f'Mean relative abundance (%) in {g}, as measured (before imputation)'))
        tips = {'Log2FC': f'Log2 fold change of {result["groups"][1]} over {result["groups"][0]}, on the transformed abundances' if two else None,
                'Effect size': "Cohen's d, on the transformed abundances" if two else 'Omega squared: the share of the variance the groups explain'}
        for name in [c for c in df.columns if c not in ('Glycan', 'significant', 'excluded', 'curation') and not c.startswith('Mean in ')]:
            title, decimals, tip = self.COLUMNS.get(name, (name, 2 if pd.api.types.is_numeric_dtype(df[name]) else None, None))
            if decimals is None:
                texts = [v if isinstance(v, str) else '' for v in df[name]]
                columns.append({'title': title, 'kind': 'text', 'raw': texts, 'text': texts, 'tip': tip})
            else:
                column = _number_column(title, df[name], 2 if decimals == 'p' else decimals, tips.get(name) or tip)
                if decimals == 'p':
                    column['text'] = ['' if v is None else f'{v:.2g}' for v in column['raw']]
                columns.append(column)
            if name == ('Log2FC' if two else 'F statistic'):
                texts = ['yes' if s else '' for s in df['significant']]
                columns.append({'title': 'Significant', 'kind': 'text', 'raw': texts, 'text': texts, 'tip': f'Corrected p-value below alpha = {result["alpha"]:.3f}'})
        self.model.set_table(df, columns)
        if keep_row is None:
            self.table.resizeColumnsToContents()
            self.table.setColumnWidth(0, 250)
            self.table.sortByColumn([c['title'] for c in columns].index('q'), Qt.AscendingOrder)
        else:
            self.table.sortByColumn(self.table.horizontalHeader().sortIndicatorSection(), self.table.horizontalHeader().sortIndicatorOrder())
        self.proxy.set_needle(self.search.text())
        menu.addAction('Save comparison…', self.export_results)
        menu.addSeparator()
        menu.addAction('Save volcano plot…', self.save_plot)
        menu.addAction('Edit volcano plot…', lambda: self.save_plot(edit = True))
        self.glycowork_volcano = menu.addAction('Save volcano plot (glycowork)…', self.save_volcano)
        self.glycowork_volcano.setVisible(two or self.pair.count() > 1)
        self.glycowork_volcano.setEnabled(len(self.shown()['groups']) == 2)
        self.draw_volcano(self.volcano.new_figure())
        self.select_row(keep_row if keep_row is not None and keep_row < len(df) else (self.proxy.mapToSource(self.proxy.index(0, 0)).row() if len(df) else None))

    def select_row(self, row):
        if row is None:
            self.row = None
            return
        index = self.proxy.mapFromSource(self.model.index(row, 0))
        if not index.isValid():
            self.search.clear()
            index = self.proxy.mapFromSource(self.model.index(row, 0))
        self.table.selectRow(index.row())
        self.table.scrollTo(index)

    def selection_changed(self):
        rows = self.table.selectionModel().selectedRows()
        if rows and self.result is not None:
            self.row = self.proxy.mapToSource(rows[0]).row()
            self.draw_selection()

    def shown(self):
        """The comparison the volcano plot shows: the result, or with three or more groups the two-group test of the pair chosen"""
        return {f'{b} vs {a}': r for (a, b), r in self.result.get('pairwise', {}).items()}.get(self.pair.currentData(), self.result)

    def volcano_axes(self):
        """x, y, colors, the two-group flag, the features missing from every run of a group, and the row of the result table of each point of the volcano
        plot: fold change (two groups) or effect size (ANOVA) against the corrected p-value. The log2 fold change of one missing from every run of a group is
        that of glycowork's floor (some 20), so it is drawn at the edge of the others"""
        result = self.shown()
        df, two = result['table'], len(result['groups']) == 2
        present = result['values'].fillna(0) > 0
        absent = ~np.logical_and.reduce([present[result['members'][g]].any(axis = 1).to_numpy() for g in result['groups']]) if result is not self.result else self.absent
        x = df['Log2FC' if two else 'Effect size'].astype(float).values
        if two and absent.any():
            edge = 1.15 * np.abs(x[~absent]).max(initial = 1)
            x = np.where(absent, np.sign(x) * edge, x)
        q = df['corr p-val'].astype(float).values
        # an underflowed 0 at the smallest p-value above it
        y = -np.log10(np.clip(q, q[q > 0].min() if (q > 0).any() else 1e-300, None))
        colors = np.where(df['significant'].values.astype(bool), np.where(x > 0, 'b1', 'a1') if two else 'a1', '#cccccc')
        # a pair's glycans as rows of the table shown (-1: one the comparison of all groups did not test)
        index = {g: i for i, g in enumerate(self.result['table']['Glycan'])}
        rows = np.arange(len(df)) if result is self.result else np.array([index.get(g, -1) for g in df['Glycan']], dtype = int)
        return x, y, colors, two, absent, rows

    def volcano_pressed(self, event):
        for target, rows in self.volcano_rows.items():
            hit, info = target.contains(event)
            if hit and rows[info['ind'][0]] >= 0:
                self.select_row(int(rows[info['ind'][0]]))
                return

    def draw_volcano(self, figure, small = True):
        ax = figure.add_subplot()
        x, y, colors, two, absent, table_rows = self.volcano_axes()
        colors = np.where(colors == '#cccccc', _gray(ax, '#cccccc'), colors)
        # those tested on detection as triangles pointing to the group they were found in
        rows_at = {}
        for rows, marker in ((~absent, 'o'), (absent & (x > 0), '>'), (absent & (x <= 0), '<')):
            if rows.any():
                ax.scatter(x[rows], y[rows], s = 34 if marker != 'o' else 28, hue = colors[rows], colors = {c: c for c in set(colors[rows])}, marker = marker if two else 'D' if marker != 'o' else 'o',
                           edge = ('paper', 0.5), legend = None)
                rows_at[Target(ax, x[rows], y[rows], radius = 4.0)] = table_rows[rows]
        if absent.any():
            ax.text(0.0, 1.03, f'{"Triangles at the edges" if two else "Diamonds"}: missing from every run of a group, tested on detection', axes_fraction = True,
                    va = 'bottom', size = 7, color = 'muted')
        ax.axhline(-np.log10(self.shown()['alpha']), color = 'muted', dash = (3.0, 1.3))
        if two:
            ax.axvline(0, color = _gray(ax, '#dddddd'), dash = None)
            a, b = self.shown()['groups']
            ax.set_xlabel(f'Log2 fold change, {b} over {a}')
        else:
            ax.set_xlabel('Effect size (omega squared)')
        ax.set_ylabel('-log10 corrected p-value')
        self.add_cartoons(ax, self.shown()['table'], x, y)
        if small:
            # The selection marker is a ring the canvas paints over the plot, as on the glycan map
            self.volcano_ax = ax
            self.volcano_rows = rows_at
            self.volcano.canvas.draw_idle()

    def add_cartoons(self, ax, df, x, y):
        """SNFG drawings of the most significant glycans or motifs (up to 15; GlycoDraw draws named motifs, not those defined by a glyco-regex) as vector glyphs,
        which viscose places each at the free spot nearest its point, clear of the points and of each other, with a leader where it stands apart, as glycowork's
        volcano does; one GlycoDraw cannot draw is left out"""
        bottom, top = ax.get_ylim()
        # room above the most significant points
        ax.set_ylim(bottom, top + 0.25 * (top - bottom))
        for i in [i for i in np.argsort(-y, kind = 'stable') if df['significant'].iat[i]][:15]:
            # 7.2 pt per symbol, the size the compact drawings had here, so that they compare as the glycans do
            if vc.text.glyph('fragment', df['Glycan'].iat[i]) is not None:
                ax.annotate(df['Glycan'].iat[i], (x[i], y[i]), size = 7.2, glyph = 'fragment', spread = True)

    def draw_selection(self):
        if self.row is None or self.result is None:
            return
        x, y, _, _, _, rows = self.volcano_axes()
        self.volcano.canvas.rings = [(self.volcano_ax, x[k], y[k]) for k in np.flatnonzero(rows == self.row)]
        self.volcano.canvas.update()
        label = self.result['table']['Glycan'].iat[self.row]
        if self.by_group.isVisible():
            figure = self.by_group.new_figure()
            ax = figure.add_subplot()
            values = self.result['values'].loc[label] if label in self.result['values'].index else None
            # Every run over its group's box, spread so that close values lie apart, and named by its run
            ax.boxplot({g: [0.0 if values is None or pd.isna(values.get(run)) else float(values.get(run)) for run in self.result['members'][g]]
                        for g in self.result['groups']}, names = [list(self.result['members'][g]) for g in self.result['groups']], points = True)
            # Tukey's significant pairs over their groups, as the table under the plot lists them
            posthoc = self.result['posthoc'].get(label) if len(self.result['groups']) > 2 else None
            if posthoc is not None:
                for a, b, p in posthoc.loc[posthoc['reject'].astype(bool), ['group1', 'group2', 'p-adj']].itertuples(index = False):
                    ax.bracket(str(a), str(b), float(p))
            ax.set_ylabel(f'{"Motif" if self.result["motifs"] else "Relative"} abundance (%), as measured')
            ax.set_title(label if len(label) < 90 else label[:87] + '…', size = 8)
            self.by_group.canvas.draw_idle()
        if len(self.result['groups']) > 2:
            table = self.result['posthoc'].get(label)
            self.posthoc.setRowCount(0 if table is None else len(table))
            self.posthoc_note.setText(f"Tukey's honestly significant difference tests of {label}, on the transformed abundances" if table is not None else
                                      f"Tukey's tests are run for the {'motifs' if self.result['motifs'] else 'glycans'} the ANOVA finds significant (with at least two runs measured in each group).")
            self.posthoc.setSortingEnabled(False)
            rows = [] if table is None else table[['group1', 'group2', 'meandiff', 'p-adj', 'lower', 'upper', 'reject']].itertuples(index = False)
            for r, (a, b, difference, p, lower, upper, reject) in enumerate(rows):
                for c, (text, value) in enumerate(((str(a), None), (str(b), None), (f'{difference:.2f}', difference), (f'{p:.2g}', p), (f'{lower:.2f} to {upper:.2f}', lower), ('yes' if reject else '', None))):
                    self.posthoc.setItem(r, c, _SortItem(text, value))
            self.posthoc.setSortingEnabled(True)
            self.posthoc.resizeColumnsToContents()

    def export_results(self):
        result = self.result
        path, kind = _save_as(self, 'Save comparison', '_vs_'.join(re.sub(r'[^\w.-]+', '_', g) for g in result['groups']), [EXCEL, SNFG_EXCEL, CSV])
        if not path:
            return
        posthoc = pd.concat([table.assign(Glycan = glycan) for glycan, table in result['posthoc'].items()], ignore_index = True) if result['posthoc'] else None
        # each pair of three or more groups by the two-group test, as the volcano plot shows it
        pairwise = {f'{b} vs {a}': r['table'] for (a, b), r in result.get('pairwise', {}).items()}
        if kind == 'snfg':
            with IMPORT_LOCK:
                from glycowork.motif.draw import plot_glycans_excel
            self.status.emit('Drawing the glycans into the export…')
            _draw_in_background(self, lambda: plot_glycans_excel(result['table'].copy(), path, glycan_col_num = 'Glycan'), path)
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if kind == 'csv':
                result['table'].to_csv(path, index = False)
                if posthoc is not None:
                    posthoc.to_csv(os.path.splitext(path)[0] + '_posthoc.csv', index = False)
                for name, table in pairwise.items():
                    table.to_csv(os.path.splitext(path)[0] + '_' + re.sub(r'[^\w.-]+', '_', name) + '.csv', index = False)
            else:
                # with the post-hoc tests and the abundances compared, so the numbers can be followed up
                with pd.ExcelWriter(path, engine = 'openpyxl') as writer:
                    write_excel(result['table'], writer, 'Comparison')
                    if posthoc is not None:
                        write_excel(posthoc, writer, 'Post-hoc tests')
                    # (a sheet name holds up to 31 characters, none of []:*?/\)
                    for k, (name, table) in enumerate(pairwise.items(), 1):
                        sheet = re.sub(r'[][:*?/\\]', '_', name)[:31]
                        write_excel(table, writer, sheet if sheet not in writer.sheets else f'{sheet[:29 - len(str(k))]} {k}')
                    write_excel(result['values'].rename_axis('Motif' if result['motifs'] else 'Glycan'), writer, 'Abundances (%)', index = True)
                    covariates = result.get('covariates', {})  # comparisons saved before covariates have none
                    write_excel(pd.DataFrame([(run, g, *(v.get(run) for v in covariates.values())) for g, runs in result['members'].items() for run in runs],
                                             columns = ['Run', 'Group', *covariates]), writer, 'Groups')
            self.status.emit(f'Exported {os.path.basename(path)}')
        except Exception as error:
            QMessageBox.critical(self, 'Export', f'Could not write {path}:\n{error}')
        finally:
            QApplication.restoreOverrideCursor()

    def volcano_figure(self):
        """The volcano plot drawn as a file draws it, at the size the Compare tab shows it"""
        figure = vc.Figure(self.volcano.figure.width / 72, self.volcano.figure.height / 72, PALETTE)
        self.draw_volcano(figure, small = False)
        return figure

    def save_plot(self, path = None, edit = False):
        """The volcano plot in any format viscose writes (PNG, PDF, SVG with or without hover text, TIFF, EPS, PowerPoint), drawn as the Compare tab shows
        it; edit: changed in viscose's figure editor first, then saved as it gives it back"""
        figure, how = self.volcano_figure(), {}
        figure = edit_figure(figure, self, 'Save…') if edit else figure
        if figure is not None and path is None:
            path, how = save_dialog(self, 'Save volcano plot', self.volcano.file())
        if figure is not None and path:
            try:
                figure.save(path, **how)
            except Exception as error:
                QMessageBox.critical(self, 'Export', f'Could not write {path}:\n{error}')

    def save_volcano(self):
        path, how = save_dialog(self, 'Save volcano plot (glycowork)', os.path.join(QSettings().value('folder', os.path.expanduser('~')), 'volcano.svg'))
        if not path:
            return
        from candycrunch.differential import save_volcano
        if self.pool is None or getattr(self.pool, '_broken', False):
            self.pool = ProcessPoolExecutor(1, mp_context = mp.get_context('spawn'))
        self.status.emit('Drawing the volcano plot…')
        self.pool.submit(save_volcano, self.shown(), path, how.get('interactive', False)).add_done_callback(
            lambda future: self.status.emit(f'Could not save the volcano plot: {future.exception()}' if future.exception() else f'Saved {os.path.basename(path)}'))


class ReportDialog(QDialog):
    """The report form, for bug reports, given an error, crash reports, and given a peak (ResultsView.peak_report), misprediction reports: what happened in the
    user's words, an address for a reply, and everything that would be sent, readable before sending"""

    def __init__(self, parent, event, files, summary = None, peak = None):
        super().__init__(parent)
        self.setWindowTitle('Send a crash report' if summary else 'Report a misprediction' if peak else 'Report a bug')
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        layout.addWidget(_label('CandyCrunch ran into an error' if summary else 'What is wrong with the prediction for this peak?' if peak else
                                'Report a bug or suggest an improvement'))
        if summary:
            error = _label(summary, 'hint')
            error.setTextInteractionFlags(Qt.TextSelectableByMouse)
            layout.addWidget(error)
        if peak:
            self.problem, self.correct = _combo(MISPREDICTIONS), QLineEdit()
            # A structure the user already assigned to this peak is the likely answer
            self.correct.setText(peak['peak'].get('top1_pred') if peak['peak'].get('curation') and isinstance(peak['peak'].get('top1_pred'), str) else '')
            self.correct.setPlaceholderText('The right structure or composition, if you know it (e.g., Neu5Ac(a2-3)Gal(b1-3)GalNAc or Hex1HexNAc1Neu5Ac1)')
            layout.addWidget(self.problem)
            layout.addWidget(self.correct)
            self.include_data = QCheckBox('Include the full peak')
            self.include_data.setChecked(True)
            self.include_data.setToolTip('Sending the full information for this peak. This lets the developers rerun '
                                         'CandyCrunch on exactly this peak; without it, they only have the pooled MS2 spectrum')
            layout.addWidget(self.include_data)
        self.text, self.email = QPlainTextEdit(), QLineEdit()
        self.text.setPlaceholderText('What were you doing when it happened? (optional)' if summary else
                                     'Anything else that helps, e.g., which fragments point to the right structure (optional)' if peak else
                                     'What went wrong, and what did you expect instead? Or what would you like CandyCrunch to do?')
        self.text.setMaximumHeight(140)
        self.email.setPlaceholderText('Your email address, if you would like a reply (optional)')
        layout.addWidget(self.text)
        layout.addWidget(self.email)
        layout.addWidget(_label('The report holds this peak: its MS2 and MS3 spectra, CandyCrunch\'s predictions and scores for it, and the settings of its '
                                'experiment, plus the log of this session and the versions of CandyCrunch, its packages, and your operating system; not the '
                                'name of the run or any other peak. Paths in your home folder are shortened to ~.' if peak else
                                f'The report holds {"the error and where in CandyCrunch it happened, " if summary else ""}the log of this session, the settings and '
                                'file types of your runs, and the versions of CandyCrunch, its packages, and your operating system, but none of your data. Paths '
                                'in your home folder are shortened to ~.', 'hint'))
        details = QPlainTextEdit(_scrub(json.dumps(event, indent = 1, default = str) + ''.join(f'\n\n{name}:\n{text}' for name, text in files.items() if text)))
        details.setReadOnly(True)
        details.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        details.setMinimumHeight(240)
        details.hide()
        toggle = QToolButton()
        toggle.setText('Show what is sent')
        toggle.setCheckable(True)
        toggle.toggled.connect(lambda shown: (details.setVisible(shown), toggle.setText('Hide what is sent' if shown else 'Show what is sent'), self.fit(320 if shown else 0)))
        layout.addWidget(toggle, 0, Qt.AlignLeft)
        layout.addWidget(details, 1)
        # Only a report Sentry can take can go out without asking
        self.automatic = QCheckBox('Do this automatically from now on')
        self.automatic.setVisible(bool(summary and REPORT_DSN))
        layout.addWidget(self.automatic)
        buttons = QDialogButtonBox()
        send = buttons.addButton('Send report' if summary else 'Send', QDialogButtonBox.AcceptRole)
        buttons.addButton("Don't send" if summary else 'Cancel', QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        # A misprediction report needs what is wrong, a bug report a description
        if peak:
            send.setEnabled(False)
            self.problem.currentIndexChanged.connect(lambda: send.setEnabled(self.problem.currentData() is not None))
        elif not summary:
            send.setEnabled(False)
            self.text.textChanged.connect(lambda: send.setEnabled(bool(self.text.toPlainText().strip())))
        layout.addWidget(buttons)
        # Styled first, so that the wrapped hint text is measured in the font it is shown in
        self.ensurePolished()
        self.fit(0, 720)

    def fit(self, extra, width = None):
        """Sizes the dialog to the height its wrapped text needs at its width, plus extra for the details, within the screen. Qt's own first size and
        adjustSize took the layout's minimum height (566 px at the 560 px minimum width), less than the word-wrapped hints need, so Windows made the
        window taller than asked and Qt warned 'QWindowsWindow::setGeometry: Unable to set geometry'"""
        width = width or self.width()
        screen = (self.parentWidget() or self).screen().availableGeometry()
        self.resize(min(width, screen.width()), min(max(self.heightForWidth(width), self.minimumSizeHint().height()) + extra, int(0.9 * screen.height())))


class MainWindow(QMainWindow):
    taxa_ready = Signal(object)
    references_ready = Signal()
    update_found = Signal(str)
    update_checked = Signal(str)
    update_progress = Signal(int)
    update_downloaded = Signal(bool)
    notes_ready = Signal(object, bool)
    error_caught = Signal(str, object)
    report_done = Signal(bool, object)

    def __init__(self, paths, crashes = (), ended = {}):
        super().__init__()
        self.store = QSettings()
        self.setWindowTitle('CandyCrunch[*]')
        self.setAcceptDrops(True)
        self.images, self.runner, self.started, self.stage_text = GlycanImages(), InferenceRunner(), None, ''
        self.first_report, self.fraction, self.run_pending, self.session_path = None, 0.0, False, None
        self.settings = SettingsPanel()
        self.run_button, self.cancel_button = QPushButton('Run CandyCrunch'), QPushButton('Cancel')
        self.run_button.setObjectName('run')
        self.cancel_button.setEnabled(False)
        left = _form_pane(self.settings, self.run_button, self.cancel_button)
        welcome = QWidget()
        welcome_layout = QVBoxLayout(welcome)
        welcome_layout.addStretch(2)
        self.emblem = QLabel()
        self.emblem.setAlignment(Qt.AlignCenter)
        title = QLabel('CandyCrunch')
        title.setObjectName('title')
        title.setAlignment(Qt.AlignCenter)
        self.welcome = ('Glycan structures from LC-MS/MS runs. Add runs on the left (or drop them anywhere here), check the sample settings, and press Run '
                        'CandyCrunch. No data at hand? <a href="example">Add the example run</a>.')
        self.welcome_text = _label(self.welcome, 'hint')
        # The example run, or results opened or saved lately (show_recent)
        self.welcome_text.linkActivated.connect(lambda link: self.settings.add_example() if link == 'example' else self.open_session(urllib.parse.unquote(link)))
        self.welcome_text.setAlignment(Qt.AlignCenter)
        self.welcome_text.setFixedWidth(460)
        self.welcome_text.setMinimumHeight(self.welcome_text.heightForWidth(460))
        self.stage_label = ElidedLabel()
        self.stage_label.setObjectName('stage')
        self.stage_label.setAlignment(Qt.AlignCenter)
        self.big_progress = QProgressBar()
        self.big_progress.setFixedWidth(460)
        self.big_progress.setTextVisible(False)
        self.big_progress.hide()
        for widget in (self.emblem, title, self.welcome_text, self.stage_label, self.big_progress):
            welcome_layout.addWidget(widget, 0, Qt.AlignHCenter)
        welcome_layout.addStretch(3)
        self.results = ResultsView(self.images)
        self.pages = QStackedWidget()
        self.pages.addWidget(welcome)
        self.pages.addWidget(self.results)
        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(left)
        self.split.addWidget(self.pages)
        self.split.setStretchFactor(1, 1)
        self.split.setCollapsible(0, False)
        self.split.setSizes([360, 1100])
        self.crumbs, self.compare = CrumbsTab(self.images), CompareTab(self.images)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.split, 'Predict')
        self.tabs.addTab(self.compare, 'Compare groups')
        self.tabs.addTab(self.crumbs, 'CandyCrumbs')
        self.setCentralWidget(self.tabs)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.log.setMaximumBlockCount(20000)
        self.log_dock = QDockWidget('Log', self)
        self.log_dock.setObjectName('log')
        self.log_dock.setWidget(self.log)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.log_dock)
        self.resizeDocks([self.log_dock], [130], Qt.Vertical)
        self.log_dock.hide()
        self.status_text, self.elapsed = ElidedLabel('Loading the CandyCrunch model…'), QLabel()
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setMaximumHeight(14)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.statusBar().addWidget(self.status_text, 1)
        self.statusBar().addPermanentWidget(self.elapsed)
        self.statusBar().addPermanentWidget(self.progress)
        # A newer version is offered by a filled button at the right end of the menu bar, where the eye goes for menus (as a flat link at the right end of
        # the status bar it went unseen); a native menu bar (macOS) shows no widgets, so there it stays in the status bar
        self.update_button, self.update_info, self.update_ready, self.update_notes = QPushButton(), None, False, None
        self.update_button.setObjectName('update')
        self.update_button.setCursor(Qt.PointingHandCursor)
        self.update_button.hide()
        if self.menuBar().isNativeMenuBar():
            self.statusBar().addPermanentWidget(self.update_button)
        else:
            self.menuBar().setCornerWidget(self.update_button, Qt.TopRightCorner)
        # Velopack's update manager where Velopack installed the app (not a build folder or the Python package)
        self.updates = None
        if getattr(sys, 'frozen', False) and sys.platform in ('win32', 'darwin'):
            with contextlib.suppress(Exception):
                import velopack
                self.updates = velopack.UpdateManager(velopack.GithubSource(UPDATE_SOURCE))
        if self.updates and sys.platform == 'win32':
            threading.Thread(target = _remove_inno_install, daemon = True).start()
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self.tick)
        file_menu = self.menuBar().addMenu('&File')
        file_menu.addAction('Add files…', self.choose_files, QKeySequence.Open)
        file_menu.addAction('Add folder…', self.choose_folder)
        file_menu.addAction('Add example run', lambda: (self.settings.add_example(), self.tabs.setCurrentWidget(self.split)))
        file_menu.addAction('Import model…', self.settings.import_model)
        file_menu.addSeparator()
        # Through the button, which is disabled while a run goes on (or waits for a run's settings check), from any tab to the Predict tab's progress
        file_menu.addAction('Run CandyCrunch', lambda: (self.tabs.setCurrentWidget(self.split), self.run_button.click()), QKeySequence('Ctrl+R'))
        self.run_button.setToolTip(f'Predicts the glycan structures of every run in the list ({QKeySequence("Ctrl+R").toString(QKeySequence.NativeText)})')
        file_menu.addSeparator()
        file_menu.addAction('Open results…', self.open_session)
        self.recent_menu = file_menu.addMenu('Open recent results')
        self.recent_menu.setToolTipsVisible(True)
        self.show_recent()
        # Save writes to the file the results came from or were last saved to, asking only for new results; Save as always asks
        self.save_action = file_menu.addAction('Save results', lambda: self.save_session(), QKeySequence.Save)
        self.save_as_action = file_menu.addAction('Save results as…', lambda: self.save_session(True), QKeySequence('Ctrl+Shift+S'))
        for action in (self.save_action, self.save_as_action):
            action.setEnabled(False)
        file_menu.addSeparator()
        file_menu.addAction('Quit', self.close, QKeySequence('Ctrl+Q'))
        view_menu = self.menuBar().addMenu('&View')
        # Hidden, the results have the window's whole width, e.g., on a laptop
        self.settings_action = view_menu.addAction('Runs and settings', QKeySequence('Ctrl+B'))
        self.settings_action.setCheckable(True)
        self.settings_action.setChecked(True)
        self.settings_action.toggled.connect(left.setVisible)
        view_menu.addAction(self.log_dock.toggleViewAction())
        self.dark_action = view_menu.addAction('Dark mode')
        self.dark_action.setCheckable(True)
        self.dark_action.setChecked(THEME['name'] == 'dark')
        self.dark_action.toggled.connect(self.set_theme)
        # Names, or one-letter codes as the user's other tools may write compositions (e.g., Skyline lists in H5N4F1); kept for the next start
        DISPLAY['composition'] = 'letters' if self.store.value('composition_format') == 'letters' else 'names'
        compositions = view_menu.addMenu('Compositions as')
        compositions.aboutToShow.connect(lambda: _composition_menu(compositions, self.results.set_composition_style))
        help_menu = self.menuBar().addMenu('&Help')
        help_menu.addAction('CandyCrunch on GitHub', lambda: QDesktopServices.openUrl(QUrl('https://github.com/BojarLab/CandyCrunch')))
        help_menu.addAction('Report a bug…', lambda: self.open_report())
        # triggered, not toggled: Don't send with 'Do this automatically' unticks it and must not reset the choice to asking
        self.auto_action = help_menu.addAction('Send crash reports automatically')
        self.auto_action.setCheckable(True)
        self.auto_action.setChecked(self.store.value('crash_reports', '') == 'always')
        self.auto_action.setVisible(bool(REPORT_DSN))
        self.auto_action.triggered.connect(lambda on: self.store.setValue('crash_reports', 'always' if on else ''))
        # Release health has its own switch, at first on unless crash reports were declined for good (which used to switch it off); off ends this
        # window's session there and then without a word to Sentry, on starts one with the next window
        self.usage_action = help_menu.addAction('Send anonymous usage statistics')
        self.usage_action.setCheckable(True)
        self.usage_action.setChecked(self.store.value('usage_stats', self.store.value('crash_reports', '') != 'never', type = bool))
        self.usage_action.setVisible(bool(REPORT_DSN))
        self.usage_action.toggled.connect(lambda on: (self.store.setValue('usage_stats', on), on or self.store.remove(f'sessions/{os.getpid()}'),
                                                      setattr(self, 'session', self.session if on else None)))
        # What reports, usage statistics and the update check send, which Velopack's Setup does not show before installing (Inno's, up to 1.0.5, did)
        help_menu.addAction('Privacy', lambda: QDesktopServices.openUrl(QUrl('https://github.com/BojarLab/CandyCrunch/blob/main/packaging/privacy.txt')))
        help_menu.addSeparator()
        help_menu.addAction("What's new", lambda: self.whats_new(asked = True))
        help_menu.addAction('Check for updates…', lambda: self.check_update(announce = True))
        help_menu.addAction('About CandyCrunch', self.about)
        self.settings.add_files.clicked.connect(self.choose_files)
        self.settings.add_folder.clicked.connect(self.choose_folder)
        self.run_button.clicked.connect(self.run)
        self.settings.detections_done.connect(self.run_waiting)
        self.cancel_button.clicked.connect(self.cancel)
        self.runner.ready.connect(lambda: self.runner.busy or not self.status_text.text().startswith('Loading') or self.status_text.setText('Ready'))
        self.runner.stage.connect(self.show_stage)
        self.runner.progress.connect(self.show_progress)
        self.runner.log.connect(self.append_log)
        self.runner.finished.connect(self.finished)
        self.runner.failed.connect(self.failed)
        self.results.status.connect(lambda text: self.statusBar().showMessage(text, 6000))
        self.results.curation_changed.connect(self.update_title)
        self.results.experiment_shown.connect(self.settings.select_experiment)
        self.results.report_peak.connect(lambda peak: self.open_report(peak = peak))
        self.results.open_in_crumbs.connect(lambda request: (self.tabs.setCurrentWidget(self.crumbs), self.crumbs.load(request)))
        self.compare.changed.connect(lambda: setattr(self.results, 'dirty', True))
        self.compare.status.connect(lambda text: self.statusBar().showMessage(text, 6000))
        self.compare.log.connect(self.append_log)
        self.crumbs.log.connect(self.append_log)
        self.settings.inputs['taxonomy_level'].currentTextChanged.connect(self.load_taxa)
        self.taxa_ready.connect(lambda taxa: self.settings.taxa.setModel(QStringListModel(taxa, self.settings.taxa)))
        self.references_ready.connect(lambda: self.results.row is not None and self.results.update_detail())
        self.images.ready.connect(self.image_ready)
        self.update_button.clicked.connect(self.install_update)
        self.update_found.connect(lambda tag: (self.update_button.setText(f'Update to CandyCrunch {tag}'), self.update_button.show()))
        self.update_button.setToolTip("Shows what's new, then downloads the update")
        self.notes_ready.connect(self.show_notes)
        self.update_checked.connect(lambda text: QMessageBox.information(self, 'Check for updates', text))
        self.update_progress.connect(lambda percent: self.update_button.setText(f'Downloading update… {percent}%'))
        self.update_downloaded.connect(lambda ok: (self.update_button.setEnabled(True), self.update_button.setText(
            'Install update and restart' if ok else 'Download failed, retry')))
        self.error_caught.connect(self.caught_error, Qt.QueuedConnection)
        self.report_done.connect(self.report_sent)
        # Errors in the window and its threads went nowhere, as the app has no console; now they go to the log and become crash reports
        previous, previous_thread, self.reported, self.reporting = sys.excepthook, threading.excepthook, set(), False

        def hook(kind, error, tb):
            if issubclass(kind, Exception):
                with contextlib.suppress(RuntimeError):
                    self.error_caught.emit(''.join(traceback.format_exception(kind, error, tb)), _exception_values(error))
            if sys.stderr is not None:
                previous(kind, error, tb)

        def thread_hook(args):
            if args.exc_value is not None and issubclass(args.exc_type, Exception):
                with contextlib.suppress(RuntimeError):
                    self.error_caught.emit(''.join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)), _exception_values(args.exc_value))
            if sys.stderr is not None:
                previous_thread(args)

        sys.excepthook, threading.excepthook = hook, thread_hook
        # Release health on Sentry (crash-free sessions and users, adoption per release): a session per window, kept in the settings under the window's
        # process ID until it closes; one still there from a window that never closed (ended, from main) ends as crashed (its crash file has a trace) or
        # abnormal (killed, power cut). None while Help > Send anonymous usage statistics is off
        self.session = None
        if REPORT_DSN and self.usage_action.isChecked():
            self.store.beginGroup('sessions')
            for pid in self.store.childKeys():
                stored, started = json.loads(self.store.value(pid))
                if int(pid) in ended:
                    _send_session({**stored, 'init': False, 'status': 'crashed' if ended[int(pid)] else 'abnormal', 'errors': stored['errors'] + ended[int(pid)]})
                if int(pid) in ended or time.time() - started > 5 * 86400:
                    self.store.remove(pid)
            self.store.endGroup()
            if not self.store.value('install_id'):
                self.store.setValue('install_id', uuid.uuid4().hex)
            self.session, self.session_start = {'sid': str(uuid.uuid4()), 'did': self.store.value('install_id'), 'init': True, 'status': 'ok', 'errors': 0,
                                                'started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                                'attrs': {'release': f'candycrunch@{__version__}',
                                                          'environment': 'app' if getattr(sys, 'frozen', False) else 'package'}}, time.time()
            self.store.setValue(f'sessions/{os.getpid()}', json.dumps([self.session, self.session_start]))
            _send_session(self.session)
        if crashes:
            QTimer.singleShot(0, lambda: self.report_error('CandyCrunch closed unexpectedly the last time it ran', files = {'window_crash.txt': '\n\n'.join(crashes)}))
        self.images.get('Fuc(a1-2)Gal(b1-3)GalNAc', compact = False, urgent = True)
        if self.store.value('settings'):
            stored = json.loads(self.store.value('settings'))
            stored.pop('adducts', None)
            # Settings stored before only changed ones were kept hold every default of their release, and filter_out's was this set until bddfc58
            if set(stored.get('filter_out', ())) == {'Ac', 'HexA', 'HexN', 'Kdn', 'Me', 'PCho', 'PEtN', 'Pen'}:
                del stored['filter_out']
            self.settings.set_values({**DEFAULTS, **stored, 'filter_out': set(stored.get('filter_out', DEFAULTS['filter_out']))})
        # The panes as the user left them: settings and results, table and details, details and spectrum, MS3 spectrum and fragments, CandyCrumbs
        # form and spectrum, comparison table and plots (restoreState only holds the log dock, so every start reset them)
        self.splitters = (self.split, self.results.splitter, self.results.splitter.widget(1), self.results.ms3_tab, self.crumbs.findChild(QSplitter),
                          self.compare.splitter, self.compare.findChild(QSplitter))
        if self.store.value('geometry'):
            self.restoreGeometry(self.store.value('geometry'))
            self.restoreState(self.store.value('state'))
            for splitter, state in zip(self.splitters, self.store.value('splitters') or []):
                splitter.restoreState(state)
        else:
            # The first window fills a laptop's screen, and takes 85% of a larger one
            room = self.screen().availableGeometry()
            self.resize(min(2200, room.width() * 85 // 100), min(1300, room.height() * 85 // 100))
            self.move(room.center() - self.rect().center())
            if room.width() < 1600 or room.height() < 950:
                self.setWindowState(Qt.WindowMaximized)
            if room.width() < 1500:
                self.split.setSizes([330, 1000])
                self.results.splitter.widget(1).setSizes([300, 900])
        sessions = [p for p in paths if p.lower().endswith('.candycrunch')]
        self.settings.add_paths([p for p in paths if p not in sessions and os.path.exists(p)])
        if sessions:
            self.open_session(sessions[0])
        self.load_taxa()
        self.check_update()
        self.whats_new()
        if THEME['name'] == 'dark':
            self.retheme()

    def set_theme(self, dark):
        """View > Dark mode: the window's colors, kept for the next start, and everything drawn in them drawn again"""
        self.store.setValue('theme', 'dark' if dark else 'light')
        _set_theme(QApplication.instance(), dark)
        self.images.set_dark(dark)
        self.retheme()

    def retheme(self):
        """Draws again in the theme what was drawn in the other: charts and spectra in their palette's dark or light version, glycan drawings (stickers on
        the dark page), and the HTML of tables, details, and fragment tables"""
        for view in self.findChildren(ChartView):
            view.set_palette(_themed(view.palette))
        for panel in self.findChildren(SpectrumPanel):
            panel.resubmit()
        if self.results.payload is not None:
            self.results.show_dataset(keep_row = self.results.row)
        compare = self.compare
        if compare.experiment is not None and compare.experiment['comparison']['result'] is not None:
            compare.show_result(compare.experiment['comparison']['result'], keep_row = compare.row)
        self.crumbs.update_preview()
        # the welcome page's drawing, which image_ready shows once drawn
        self.images.get('Fuc(a1-2)Gal(b1-3)GalNAc', compact = False, urgent = True)

    def check_update(self, announce = False):
        """The Windows and macOS apps offer the newest GitHub release that Velopack can update them to, without network access simply nothing;
        announce: asked from the Help menu, so the answer comes also without a newer release, and other installs are told how they are updated"""
        running = __version__
        if self.updates is None:
            if announce:
                QMessageBox.information(self, 'Check for updates', f'This is CandyCrunch {running}. ' + (
                    'The newest release is on <a href="https://github.com/BojarLab/CandyCrunch/releases/latest">GitHub</a>.' if getattr(sys, 'frozen', False) else
                    'It runs from its Python package, which <code>pip install --upgrade "candycrunch[gui]"</code> updates.'))
            return

        def check():
            try:
                update = self.updates.check_for_updates()
                if update:
                    self.update_info, tag = update, update.TargetFullRelease.Version
                    # What's new since this version, shown when Update is clicked (none without them: the update installs as before)
                    with contextlib.suppress(Exception):
                        self.update_notes = (tag, _release_notes(tag, running))
                    self.update_found.emit(tag)
                    if announce:
                        self.update_checked.emit(f"CandyCrunch {tag} is out (this is {running}): the Update button shows what's new and installs it.")
                elif announce:
                    self.update_checked.emit(f'CandyCrunch {running} is the newest version.')
            except Exception:
                if announce:
                    self.update_checked.emit(f'This is CandyCrunch {running}. GitHub could not be reached to look for a newer version.')

        threading.Thread(target = check, daemon = True).start()

    def whats_new(self, asked = False):
        """What's new: once, at the first start of a version newer than the one whose notes were shown last (QSettings 'notes_seen'), the notes of every
        release since that one (only this version's after an update from a version that kept no record); asked from the Help menu, every release's up to
        this one. A first install only records its version, and notes GitHub does not give (no network, or this version not released yet) wait for the
        next start"""
        seen = self.store.value('notes_seen')
        if not asked:
            if seen and _version_key(seen) >= _version_key(__version__):
                return
            # A first start: no window was ever closed, so nothing was used before
            if seen is None and self.store.value('geometry') is None:
                self.store.setValue('notes_seen', __version__)
                return

        def fetch():
            try:
                notes = _release_notes(__version__, '0' if asked else seen)
            except Exception:
                notes = None
            self.notes_ready.emit(notes, asked)

        threading.Thread(target = fetch, daemon = True).start()

    def show_notes(self, notes, asked):
        """Shows what whats_new found: after an update once, recorded as shown; asked, also why there is nothing to show"""
        if not asked:
            if notes:
                self.store.setValue('notes_seen', __version__)
                self.notes_dialog(f'CandyCrunch is updated to {__version__}', notes)
        elif notes:
            self.notes_dialog(f'This is CandyCrunch {__version__}', notes)
        else:
            QMessageBox.information(self, "What's new", f'GitHub could not be reached for the release notes of CandyCrunch {__version__}.' if notes is None else
                                    f'CandyCrunch {__version__} has no release notes on GitHub yet.')

    def notes_dialog(self, heading, notes, install = False):
        """The release notes (Markdown) under a heading, links opening in the browser; before an update with Update now and Later, which returns whether
        Update now was clicked"""
        dialog = QDialog(self)
        dialog.setWindowTitle("What's new in CandyCrunch")
        layout = QVBoxLayout(dialog)
        layout.addWidget(_label(heading))
        text = QTextBrowser()
        text.setOpenExternalLinks(True)
        text.setMarkdown(notes)
        layout.addWidget(text, 1)
        buttons = QDialogButtonBox()
        if install:
            buttons.addButton('Update now', QDialogButtonBox.AcceptRole).setDefault(True)
            buttons.addButton('Later', QDialogButtonBox.RejectRole)
        else:
            buttons.addButton(QDialogButtonBox.Close)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.resize(640, 480)
        return dialog.exec() == QDialog.Accepted

    def caught_error(self, text, values):
        self.append_log(text)
        self.report_error(text.strip().splitlines()[-1], values)

    def report_event(self, level, values = None, summary = None):
        """A Sentry event, an error (values from _exception_values) or a message, with where it happened: versions, computer, and the run list"""
        from importlib.metadata import version, PackageNotFoundError
        versions = {}
        for package in ('candycrunch', 'glycowork', 'glycorender', 'torch', 'onnxruntime', 'numpy', 'pandas', 'PySide6'):
            with contextlib.suppress(PackageNotFoundError):
                versions[package] = version(package)
        memory = None
        with contextlib.suppress(Exception):
            if sys.platform == 'win32':
                import ctypes
                class Status(ctypes.Structure):
                    # MEMORYSTATUSEX
                    _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong), ('total', ctypes.c_ulonglong)] + [
                        (f'other{i}', ctypes.c_ulonglong) for i in range(6)]

                status = Status(length = ctypes.sizeof(Status))
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
                memory = status.total
            else:
                memory = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        runs = [{'experiment': name,
                 'files': [os.path.splitext(p)[1].lower() + (f', {os.path.getsize(p) / 1e6:.0f} MB' if os.path.isfile(p) else '') for p in paths],
                 'settings': {k: sorted(v) if isinstance(v, set) else v for k, v in settings.items()}} for name, paths, settings in
                self.settings.experiments()]
        event = {'event_id': uuid.uuid4().hex, 'timestamp': time.time(), 'platform': 'python', 'level': level,
                 'release': f'candycrunch@{versions.get("candycrunch")}',
                 'environment': 'app' if getattr(sys, 'frozen', False) else 'package', 'tags': {'tab': self.tabs.tabText(self.tabs.currentIndex())},
                 'contexts': {'os': {'name': platform.system(), 'version': platform.release(), 'build': platform.version()},
                              'runtime': {'name': 'CPython', 'version': platform.python_version()},
                              'device': {'arch': platform.machine(), 'processor_count': os.cpu_count(), 'memory_size': memory}},
                 'extra': {'versions': versions, 'runs': runs, 'running': self.runner.busy}}
        if values:
            event['exception'] = {'values': values}
        elif summary:
            event['message'] = summary
        return event

    def report_error(self, summary, values = None, files = None, box = False):
        """An error the user did not cause on purpose: sent right away if they chose automatic crash reports, else offered, each kind of error once per
        session; box: tell the user about the error in a message box (a failed run), else in the status bar"""
        if self.session:
            self.session['errors'] += 1
            self.store.setValue(f'sessions/{os.getpid()}', json.dumps([self.session, self.session_start]))
        signature = (values[-1]['type'], *[(f['module'], f['lineno']) for f in values[-1]['stacktrace']['frames'][-3:]]) if values else summary
        choice, new = self.store.value('crash_reports', ''), signature not in self.reported
        self.reported.add(signature)
        note = ''
        if new and choice == 'always' and REPORT_DSN:
            self.send_report(self.report_event('error', values, summary), {**(files or {}), 'log.txt': self.log.toPlainText()[-300000:]})
            note = 'A crash report was sent to the CandyCrunch developers.'
        elif new and choice != 'never' and not self.reporting:
            self.open_report(summary, values, files)
            return
        if box:
            QMessageBox.critical(self, 'CandyCrunch', f'{summary}\n\n{note}'.strip())
        else:
            self.statusBar().showMessage(f'Something went wrong ({summary}). {note} Details are in the log (View > Log).'.replace('  ', ' '), 10000)

    def open_report(self, summary = None, values = None, files = None, peak = None):
        """The report form: a bug report (Help > Report a bug), for an error (summary) the offer to send a crash report, or for a peak of the results (peak,
        from ResultsView.peak_report) a misprediction report"""
        event = self.report_event('error', values, summary) if summary else None
        files = {**({'misprediction.json': json.dumps(peak, indent = 1, default = lambda x: x.item() if isinstance(x, np.generic) else str(x))} if peak else {}), **(files or {}), 'log.txt': self.log.toPlainText()[-300000:]}
        # A bug report is user feedback; with a crash report, a description goes with the error as feedback on it
        feedback = self.report_event('info')
        feedback['type'] = 'feedback'
        dialog, self.reporting = ReportDialog(self, event or feedback, files, summary, peak), True
        accepted, self.reporting = dialog.exec() == QDialog.Accepted, False
        message, email = dialog.text.toPlainText().strip(), dialog.email.text().strip()
        include = peak is not None and dialog.include_data.isChecked()
        if summary and dialog.automatic.isChecked():
            self.store.setValue('crash_reports', 'always' if accepted else 'never')
            self.auto_action.setChecked(accepted)
        dialog.deleteLater()
        if not accepted:
            return
        if peak:
            # Tagged, so that mispredictions can be filtered and grouped by what is wrong; the first line is also the GitHub issue's title
            feedback['tags'].update(report = 'misprediction', problem = dialog.problem.currentData())
            row, predicted = peak['peak'], peak['predicted']
            message = '\n'.join(filter(None, [f'Misprediction: {dialog.problem.currentText()} (m/z {_fmt(row.get("m/z"), 4)}, z = {_fmt(row.get("charge"), 0)}, RT '
                                               f'{_fmt(row.get("RT"), 2)} min)', f'CandyCrunch: {predicted if isinstance(predicted, str) else "no structure"}',
                                               dialog.correct.text().strip() and f'Correct: {dialog.correct.text().strip()}', message]))
        feedback['contexts']['feedback'] = {k: v for k, v in {'message': message, 'contact_email': email, 'source': 'app',
                                                              'associated_event_id': event and event['event_id']}.items() if v}
        if include:
            data = self.results.report_data
            files['run_peaks.csv'] = data['table']
            if data['path'] and os.path.exists(data['path']):
                # The peak's surroundings are cut out of the run file in a process of its own (it reads the whole run again, seconds to a minute); the
                # report goes once that is done
                def work():
                    try:
                        with ProcessPoolExecutor(1, mp_context = mp.get_context('spawn')) as pool:
                            files['peak_data.cc'] = pool.submit(_extract_peak_data, data['path'], data['mz'], data['charge'], data['rt']).result()
                    except Exception as error:
                        files['peak_data_error.txt'] = f'{type(error).__name__}: {error}'
                    self.send_report(event, files, feedback, quiet = False)

                threading.Thread(target = work, daemon = True).start()
                self.statusBar().showMessage('Cutting the data around the peak out of the run; the report is sent when that is done', 15000)
                return
            files['peak_data_error.txt'] = 'The run file is no longer where it was analyzed, so the data around the peak could not be included'
        self.send_report(event, files, feedback if message else None, quiet = False)

    def send_report(self, event, files, feedback = None, quiet = True):
        """Sends in the background; one the user sent by hand that cannot be sent opens as a GitHub issue instead (report_sent)"""

        def work():
            # The files go with the error, or with a bug report, which has none
            ok = (event is None or _send_report(event, files)) and (feedback is None or _send_report(feedback, None if event else files))
            self.report_done.emit(ok, None if quiet else (event, files, feedback))

        threading.Thread(target = work, daemon = True).start()

    def report_sent(self, ok, report):
        if report is None:
            return
        if ok:
            self.statusBar().showMessage('Report sent. Thank you!', 6000)
            return
        event, files, feedback = report
        # The issue form gets what fits into a link, the clipboard everything; the email address stays out, as issues are public
        error = '\n'.join(''.join(
            f'  File "{f["filename"]}", line {f["lineno"]}, in {f["function"]}\n' + (f'    {f["context_line"]}\n' if f['context_line'] else '')
            for f in value['stacktrace']['frames']) + f'{value["type"]}: {value["value"]}' for value in
                          (event or {}).get('exception', {}).get('values', []))
        source = event or feedback
        body = _scrub('\n\n'.join(filter(None, [feedback and feedback['contexts']['feedback']['message'], event and event.get('message'),
                                                error and f'```\n{error}\n```',
                                                'Versions: ' + ', '.join(f'{k} {v}' for k, v in source['extra']['versions'].items()) +
                                                f'; {source["contexts"]["os"]["name"]} {source["contexts"]["os"]["version"]}'])))
        # A data file (the .cc of a misprediction's surroundings) cannot go into a link or the clipboard: it is saved for the user to attach to the issue
        saved = []
        for name, data in files.items():
            if isinstance(data, bytes):
                folder = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
                os.makedirs(folder, exist_ok = True)
                saved.append(os.path.join(folder, f'CandyCrunch_report_{name}'))
                with open(saved[-1], 'wb') as file:
                    file.write(data)
        body += _scrub(''.join(f'\n\nPlease attach {path} to this issue.' for path in saved))
        full = body + _scrub(''.join(f'\n\n{name}:\n```\n{text}\n```' for name, text in files.items() if isinstance(text, str) and text))
        title = (event.get('message') or f'{event["exception"]["values"][-1]["type"]}: {event["exception"]["values"][-1]["value"]}') if event else body.splitlines()[0]
        QApplication.clipboard().setText(full)
        QDesktopServices.openUrl(QUrl(f'{ISSUES_URL}?{urllib.parse.urlencode({"title": title[:120], "body": body[:6000]})}'))
        QMessageBox.information(self, 'CandyCrunch',
                                'The report could not be sent from here, so it opens as a GitHub issue in your browser instead (public once '
                                'you submit it; it needs a GitHub account). The full report, with the log, is on the clipboard to paste into the issue.')

    def load_taxa(self):
        level = self.settings.inputs['taxonomy_level'].currentText()
        def work():
            with IMPORT_LOCK:
                from glycowork.glycan_data.loader import df_glycan
                # Imported here only so the first spectrum annotation does not wait for it
                import candycrunch.analysis  # noqa: F401
            self.taxa_ready.emit(sorted({t for taxa in df_glycan[level] for t in (taxa if isinstance(taxa, list) else [taxa]) if isinstance(t, str)}))
            references.reference_index()
            self.references_ready.emit()
        threading.Thread(target = work, daemon = True).start()

    def image_ready(self, key):
        image = self.images.images.get(key)
        if image is None or image.isNull():
            return
        if key == ('Fuc(a1-2)Gal(b1-3)GalNAc', False):
            pixmap = QPixmap.fromImage(image)
            pixmap.setDevicePixelRatio(2.8)
            self.emblem.setPixmap(pixmap)

    def add_runs(self, paths):
        """Adds files and folders as runs and says so if none of them was a new run: files CandyCrunch cannot read (e.g., .pdf), runs already in the
        list, and folders without runs (a folder's .xlsx are not taken, as CandyCrunch writes its results next to the runs as .xlsx) were passed over
        without a word by Add files and Add folder"""
        count = len(self.settings.paths())
        self.settings.add_paths(paths)
        self.settings_action.setChecked(self.settings_action.isChecked() or bool(paths))
        if paths and len(self.settings.paths()) == count:
            self.statusBar().showMessage('No new runs added: they are in the list already, or CandyCrunch cannot read them (.xlsx files are added one by one, not by folder)', 10000)

    def choose_files(self):
        paths, opened = choose_runs(self, 'Add LC-MS/MS runs', self.store.value('folder', os.path.expanduser('~')),
                                    'Spectra (*.raw *.RAW *.wiff *.mzML *.mzXML *.mzdata *.mzdata.xml *.mgf *.cc *.xlsx *.mzML.gz *.mzXML.gz *.mzdata.gz *.mzdata.xml.gz *.mgf.gz);;'
                                    'MALDI-TOF spectra (fid *.t2d *.mzML *.mzXML *.txt *.xy *.csv *.tsv);;All files (*)')
        if opened:
            self.statusBar().showMessage(f'{os.path.basename(paths[0])} added. Add folder… adds every .d or Waters .raw run of a folder at once, as does dropping them here', 10000)
        if paths:
            self.store.setValue('folder', os.path.dirname(paths[0]))
            self.add_runs(paths)

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, 'Add a folder of runs, a .d folder, or a Waters .raw folder', self.store.value('folder', os.path.expanduser('~')))
        if path:
            self.store.setValue('folder', os.path.dirname(run) if (run := _run_folder(path)) else path)
            self.add_runs([path])

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        sessions = [p for p in paths if p.lower().endswith('.candycrunch')]
        if sessions:
            self.open_session(sessions[0])
        self.add_runs([p for p in paths if p not in sessions])
        self.tabs.setCurrentWidget(self.split)

    def run_waiting(self):
        """Starts the run asked for while a run's settings check was still reading it"""
        if self.run_pending:
            self.run_pending = False
            self.cancel_button.setEnabled(False)
            self.run_button.setText('Run CandyCrunch')
            self.run_button.setEnabled(True)
            self.run()

    def run(self):
        # A number typed into a spin box counts once the box loses focus or takes Enter (no keyboard tracking), which Ctrl+R does not do: it ran with the value before
        if isinstance(QApplication.focusWidget(), (QSpinBox, QDoubleSpinBox)):
            QApplication.focusWidget().interpretText()
        # The settings check of a run just added (SettingsPanel.add_paths) can still change its experiment's settings, so the run waits for it
        if self.settings.waiting():
            self.run_pending = True
            self.run_button.setEnabled(False)
            self.cancel_button.setEnabled(True)
            self.run_button.setText('Reading the run settings…')
            return
        # The results shown are replaced once this run is done
        if not self.keep_curation():
            return
        experiments = self.settings.experiments()
        if not experiments:
            self.statusBar().showMessage('Add at least one LC-MS/MS run first', 6000)
            return
        if self.runner.dead:
            QMessageBox.critical(self, 'CandyCrunch', 'The CandyCrunch model could not be loaded, so nothing can be predicted; the error is in the log (View > Log).')
            return
        files = [file for _, paths, _ in experiments for file in paths]
        missing = [path for path in files if not os.path.exists(path)]
        if missing:
            QMessageBox.warning(self, 'CandyCrunch', 'These runs are no longer where they were added (moved, renamed, or on another computer); remove them and '
                                'add them again:\n\n' + '\n'.join(missing))
            return
        # An RT range that ends where it starts leaves every spectrum out ('RT until' at 0 is the end of the run)
        inverted = [name for name, _, values in experiments if values.get('rt_max') and values.get('rt_min', 0) >= values['rt_max']]
        if inverted:
            QMessageBox.warning(self, 'CandyCrunch', f"'RT from' has to be before 'RT until' in the settings of {', '.join(inverted)}.")
            return
        settings = self.settings.values()
        # Only the settings that differ from the defaults, so that a later release's defaults reach those left at theirs; the main adduct describes these runs, not the next ones
        self.store.setValue('settings', json.dumps({k: sorted(v) if k == 'filter_out' else v for k, v in settings.items() if k not in ('adducts', 'run_anion', 'glycan_database', 'database_mode', 'database_file') and (k not in DEFAULTS or v != DEFAULTS[k])}))
        self.weights = {**STAGE_WEIGHTS, **json.loads(self.store.value('stage_weights', '{}'))}
        self.runner.submit(experiments, self.weights)
        self.started, self.stage_text = time.time(), 'Waiting for the CandyCrunch model to load' if self.status_text.text().startswith('Loading') else 'Starting'
        # Progress per file (keyed like the worker keys them, weighted by file size as runs of different length go through in parallel) and of a
        # batch's harmonization; the time estimate starts with the first progress report
        self.file_progress, self.fraction, self.first_report, self.stage_times = dict.fromkeys(map(os.path.normcase, files), 0.0), 0.0, None, []
        # Experiments run one after the other, so a batch's harmonization belongs to the experiment of the latest file that reported
        self.groups, self.tail_progress, self.active = [[os.path.normcase(f) for f in paths] for _, paths, _ in experiments], [0.0] * len(experiments), 0
        # A .d or Waters .raw folder counts with the size of its files, also those in subfolders (Agilent's AcqData), a .wiff file with its .wiff.scan
        self.file_sizes = {os.path.normcase(f): max(sum(os.path.getsize(os.path.join(d, x)) for d, _, xs in os.walk(f) for x in xs) if os.path.isdir(f) else
                                                    os.path.getsize(f) + (os.path.getsize(f + '.scan') if os.path.exists(f + '.scan') else 0), 1)
                           if os.path.exists(f) else 1 for f in files}
        self.history = {}
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        for bar in (self.progress, self.big_progress):
            bar.setRange(0, 0)
            bar.show()
        self.clock.start()
        # A long run would otherwise end with the computer asleep: Windows stays awake while this thread asks it to, macOS while caffeinate runs
        if sys.platform == 'win32':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        elif sys.platform == 'darwin' and shutil.which('caffeinate'):
            self.awake = subprocess.Popen(['caffeinate', '-i', '-w', str(os.getpid())])
        self.log.clear()
        self.welcome_text.hide()
        # The progress lives on the start page, so earlier results make way for it until this run is done
        self.pages.setCurrentIndex(0)
        self.append_log(f'Running CandyCrunch on {len(files)} file{"s" if len(files) > 1 else ""} in {len(experiments)} experiment{"s" if len(experiments) > 1 else ""}\n')
        self.tick()

    def tick(self):
        seconds = int(time.time() - self.started)
        self.elapsed.setText(f'{seconds // 60}:{seconds % 60:02d}')
        text = self.stage_text
        if self.first_report is not None:
            text += f' ({self.fraction:.0%})'
            # Time left at the pace of the last 30 s, overall and per run: runs going through in parallel finish with the slowest of them, and a
            # run's pace changes with how many cores it shares, so recent pace beats the average since the start
            now, lefts = time.time(), []
            for series in self.history.values():
                # The pace of the 30 s up to the latest report, counted down since. Measured up to now instead, a step reporting nothing within it
                # shrank the window's progress while its length stayed 30 s, so the estimate rose to many minutes right before the end
                last = series[-1]
                old = next((t, v) for t, v in series if last[0] - t <= 30)
                if last[1] < 1 and last[1] - old[1] > 0.01 and last[0] - old[0] > 3:
                    lefts.append((1 - last[1]) * (last[0] - old[0]) / (last[1] - old[1]) - (now - last[0]))
            # The first steps go faster than the prediction that dominates, so the estimate waits until the prediction is under way. The last steps
            # report no progress within them and take seconds (xlsx) to minutes (MS1 quantification), so they get none
            last_steps = self.stage_times and self.stage_times[-1][0] in ('assign_categories', 'augment_predictions', 'finalise_predictions')
            if now - self.first_report[0] > 10 and self.fraction > 0.1 and lefts and max(lefts) > 0 and not last_steps:
                left = max(lefts)
                text += f', about {max(10, round(left / 10) * 10)} s left' if left < 175 else f', about {round(left / 60)} min left'
        self.status_text.setText(text)
        self.stage_label.setText(text)
        self.update_title()

    def update_title(self):
        """The results' file, marked * while their curation is not saved, and a run's progress, seen in the taskbar while the window is minimized or behind
        others"""
        name = f'{os.path.splitext(os.path.basename(self.session_path))[0]} – ' if self.session_path else ''
        progress = f' ({self.fraction:.0%})' if self.first_report is not None and self.clock.isActive() else ''
        self.setWindowTitle(f'{name}CandyCrunch{progress}[*]')
        self.setWindowModified(self.results.dirty)

    def show_stage(self, update):
        name, self.stage_text = update
        self.stage_times.append((name, time.time()))
        self.append_log(f'[{self.elapsed.text() or "0:00"}] {self.stage_text}\n')
        self.tick()

    def show_progress(self, update):
        key, value = update
        if key == 'tail':
            self.file_progress.update(dict.fromkeys(self.groups[self.active], 1.0))
            self.tail_progress[self.active] = value
        elif key in self.file_progress:
            self.active = next(n for n, group in enumerate(self.groups) if key in group)
            self.file_progress[key] = value
            # The reducing-end and glycan-class checks run a file's steps again, which starts its progress over: the pace before does not count
            if value < self.history.get(key, [(0, 0.0)])[-1][1]:
                self.history[key] = []
            self.history.setdefault(key, []).append((time.time(), value))
        # Every experiment counts by the size of its files, of which a batch spends TAIL_WEIGHT on harmonization
        done = sum(sum(self.file_progress[k] * self.file_sizes[k] for k in group) if len(group) == 1 else
                   sum(((1 - TAIL_WEIGHT) * self.file_progress[k] + TAIL_WEIGHT * tail) * self.file_sizes[k] for k in group) for group, tail in zip(self.groups, self.tail_progress))
        self.fraction = max(self.fraction, done / sum(self.file_sizes.values()))
        self.history.setdefault('all', []).append((time.time(), self.fraction))
        if self.first_report is None:
            self.first_report = (time.time(), self.fraction)
        for bar in (self.progress, self.big_progress):
            bar.setRange(0, 1000)
            bar.setValue(int(self.fraction * 1000))
        self.tick()

    def append_log(self, text):
        cursor = self.log.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(text)
        self.log.setTextCursor(cursor)

    def stop(self, message):
        self.clock.stop()
        if sys.platform == 'win32':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        elif getattr(self, 'awake', None) is not None:
            self.awake.terminate()
            self.awake = None
        self.progress.hide()
        self.big_progress.hide()
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.stage_label.setText('')
        self.welcome_text.show()
        self.elapsed.setText('')
        self.update_title()
        self.status_text.setText(message)
        if self.results.payload is not None:
            self.pages.setCurrentWidget(self.results)

    def finished(self, payload):
        # Experiments that stopped with an error (the worker keeps the others' results), told as a failed run is
        failures = payload.pop('failed', [])
        seconds = int(time.time() - self.started)
        # A single file shows how this computer splits its time over the steps; blending that in makes the next estimate fit the machine
        steps = [(name, t) for name, t in self.stage_times if name in STAGE_WEIGHTS]
        if len(self.file_progress) == 1 and steps:
            measured = {}
            for (name, start), end in zip(steps, [t for _, t in steps[1:]] + [time.time()]):
                measured[name] = measured.get(name, 0) + end - start
            scale = sum(self.weights[name] for name in measured) / (sum(measured.values()) or 1)
            self.store.setValue('stage_weights', json.dumps({name: 0.5 * self.weights[name] + 0.5 * measured[name] * scale if name in measured else self.weights[name]
                                                             for name in STAGE_WEIGHTS}))
        peaks, runs = sum(len(df) for e in payload['experiments'] for df, _ in e['tables'].values()), sum(len(e['tables']) for e in payload['experiments'])
        anions = sorted({df.attrs['run_anion'] for e in payload['experiments'] for df, _ in e['tables'].values() if df.attrs.get('run_anion')})
        self.stop(f'Finished in {seconds // 60}:{seconds % 60:02d}: {peaks} glycan peak{"s" if peaks != 1 else ""} in {runs} run{"s" if runs > 1 else ""}{"; " + ", ".join(anions) + " adducts counted" if anions else ""}')
        self.append_log(self.status_text.text() + '\n')
        for name, text, values in failures:
            self.status_text.setText(f'{self.status_text.text()}; {name} stopped with an error, details are in the log')
            self.append_log(f'{name} stopped with an error:\n{text}')
            self.log_dock.show()
            if values and values[-1].get('type') in ('ValueError', 'FileNotFoundError'):
                QMessageBox.warning(self, 'CandyCrunch', f'{name}: {values[-1]["value"]}')
            else:
                self.report_error(text.strip().splitlines()[-1], values, box = True)
        # Runs of survey scans only (full-MS profiling) have no MS2 to predict from, but Add glycans… quantifies a transition list's glycans in their empty
        # results, as the transitions setting of wrap_inference does (which says so of a run without MS2 that has survey scans, not of an .mgf)
        surveys = [line.removeprefix('WARNING: ').split(' has no MS2 spectra')[0] for line in self.log.toPlainText().splitlines() if 'quantified from its survey scans with a transition list' in line]
        if not peaks and not surveys:
            QApplication.alert(self)
            QMessageBox.information(self, 'CandyCrunch', 'CandyCrunch found no glycan peaks. Check the glycan class, ion mode, and reducing end, '
                                    'or open the log (View > Log) for details.')
            return
        if not peaks:
            QMessageBox.information(self, 'CandyCrunch', f'CandyCrunch found no glycan peaks, as {", ".join(surveys)} {"has" if len(surveys) == 1 else "have"} no MS2 spectra. Glycans '
                                    "you know are in the samples are quantified from their survey scans with Add glycans… and a transition list.")
        self.results.set_results(payload)
        self.compare.set_session(self.results.session)
        self.session_path = None
        self.update_title()
        self.pages.setCurrentWidget(self.results)
        self.save_action.setEnabled(True)
        self.save_as_action.setEnabled(True)
        # wrap_inference(_batch) processes files as another glycan class or with another reducing end or derivatization if their predictions or spectra say so,
        # which the user has to know
        notes = [line.removeprefix('WARNING: ') for line in self.log.toPlainText().splitlines() if 'the glycan class' in line or 'the reducing end' in line or 'the main adduct set' in line
                 or 'the derivatization' in line or 'hardly any' in line]
        if notes:
            QMessageBox.warning(self, 'CandyCrunch', '\n\n'.join(notes))
        QApplication.alert(self)

    def failed(self, text):
        QApplication.alert(self)
        self.stop('CandyCrunch stopped with an error; details are in the log')
        self.append_log(text)
        self.log_dock.show()
        report = self.runner.report or {}
        if report.get('values') and report['values'][-1].get('type') in ('ValueError', 'FileNotFoundError'):
            QMessageBox.warning(self, 'CandyCrunch', report['values'][-1]['value'])
            return
        self.report_error(text.strip().splitlines()[-1], report.get('values'), report.get('files'), box = True)

    def cancel(self):
        if self.run_pending:
            self.run_pending = False
            self.run_button.setText('Run CandyCrunch')
            self.run_button.setEnabled(True)
            self.cancel_button.setEnabled(False)
            return
        self.runner.cancel()
        self.stop('Run canceled')
        self.append_log('Run canceled\n')

    def save_session(self, choose = False):
        """Saves the results to the file they were opened from or last saved to; asks where for new results, or with choose (Save as…)"""
        path = self.session_path
        if choose or not path:
            # Offered where these results were opened from or last saved, else named after their first run: every save offered results.candycrunch in the
            # runs' folder, so saving other results meant renaming them or overwriting the earlier ones
            first = run_labels(self.results.session['experiments'][0]['files'][:1])[0]
            path, _ = QFileDialog.getSaveFileName(self, 'Save results', self.session_path or os.path.join(self.store.value('folder', os.path.expanduser('~')),
                                                                                                         f'{first}.candycrunch'), 'CandyCrunch results (*.candycrunch)')
        if not path:
            return False
        try:
            # Written next to it first: a failed write (a full disk) would leave a truncated file in place of the results saved before
            with open(path + '.part', 'wb') as file:
                _SessionPickler(file).dump(self.results.session)
            os.replace(path + '.part', path)
        except OSError as error:
            # A folder without write access or a full disk is no crash; returning False keeps the window (and the curation) open
            with contextlib.suppress(OSError):
                os.remove(path + '.part')
            QMessageBox.critical(self, 'Save results', f'Could not write {path}:\n{error}')
            return False
        self.results.dirty, self.session_path = False, path
        self.remember(path)
        self.update_title()
        self.statusBar().showMessage(f'Saved {os.path.basename(path)}', 6000)
        return True

    def recent_results(self):
        """Results files opened or saved lately, newest first, that still exist"""
        return [path for path in json.loads(self.store.value('recent', '[]')) if os.path.exists(path)]

    def remember(self, path):
        path = os.path.abspath(path)
        self.store.setValue('recent', json.dumps([path] + [p for p in self.recent_results() if os.path.normcase(p) != os.path.normcase(path)][:7]))
        self.show_recent()

    def show_recent(self):
        """Lists the recent results in File > Open recent results, and the newest four on the start page, so the day's work is a click away"""
        recent = self.recent_results()
        self.recent_menu.clear()
        for path in recent:
            self.recent_menu.addAction(os.path.basename(path), lambda checked = False, path = path: self.open_session(path)).setToolTip(path)
        self.recent_menu.setEnabled(bool(recent))
        links = ' · '.join(f'<a href="{urllib.parse.quote(path)}">{html.escape(os.path.splitext(os.path.basename(path))[0])}</a>' for path in recent[:4])
        self.welcome_text.setText(self.welcome + (f'<br><br>Recent results: {links}' if links else ''))
        self.welcome_text.setMinimumHeight(self.welcome_text.heightForWidth(460))

    def keep_curation(self, closing = False):
        """Offers to save curated results before a run or other results replace them or the app closes, and on closing also results never saved (closing
        the window after a run of many files lost its results without a word); False if the user cancels"""
        unsaved = closing and self.results.payload is not None and self.session_path is None
        if not self.results.dirty and not unsaved:
            return True
        answer = QMessageBox.question(self, 'CandyCrunch', 'Your curation of the current results is not saved yet. Save it first?' if self.results.dirty else
                                      'These results are not saved yet. Save them before closing?', QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return self.save_session() if answer == QMessageBox.Save else answer == QMessageBox.Discard

    def open_session(self, path = None):
        if self.runner.busy or self.run_pending:
            # Opening would replace the run list while results of the runs it held are still to come
            self.statusBar().showMessage('Wait for the run to finish or cancel it before opening results', 6000)
            return
        if not self.keep_curation():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, 'Open results', self.store.value('folder', os.path.expanduser('~')), 'CandyCrunch results (*.candycrunch)')
        if not path:
            return
        try:
            with open(path, 'rb') as file:
                payload = _SessionUnpickler(file).load()
        except Exception as error:
            # (pandas before 3 cannot read the text columns pandas 3 saves: 2.2 fails on their dtype, 2.3 names every value of the column)
            newer = int(pd.__version__.split('.')[0]) < 3 and 'StringDtype' in str(error)
            QMessageBox.critical(self, 'Open results', f'{os.path.basename(path)} was saved with a newer pandas; update pandas or open it with the installation that saved it.' if newer else f'Could not read {path}:\n{error}')
            return
        self.results.set_results(payload)
        self.compare.set_session(self.results.session)
        self.session_path = path
        self.remember(path)
        self.update_title()
        self.settings.set_experiments(self.results.session['experiments'])
        self.pages.setCurrentWidget(self.results)
        self.save_action.setEnabled(True)
        self.save_as_action.setEnabled(True)
        self.tabs.setCurrentWidget(self.split)
        self.status_text.setText(f'{os.path.basename(path)}: results from {payload.get("finished", "an earlier run")}')

    def install_update(self):
        if self.update_ready:
            # Closing first releases the app's files (and asks if a run is still going); once this process has ended, Velopack puts the new version in
            # place and starts it (on macOS asking for an administrator's password where the app's folder takes no new version)
            if self.close():
                self.updates.wait_exit_then_apply_updates(self.update_info)
            return
        # What's new first; taken, the notes count as shown, so the new version does not show them again at its first start
        if self.update_notes and self.update_notes[1]:
            if not self.notes_dialog(f'CandyCrunch {self.update_notes[0]} is out (this is {__version__})', self.update_notes[1], install = True):
                return
            self.store.setValue('notes_seen', self.update_notes[0])
            self.update_notes = None
        self.update_button.setEnabled(False)
        self.update_button.setText('Downloading update…')

        def work():
            # Velopack downloads only the changes since this version (the whole new version where that is smaller), checks them, and keeps them ready
            try:
                self.updates.download_updates(self.update_info, self.update_progress.emit)
                self.update_ready = True
            except Exception:
                pass
            self.update_downloaded.emit(self.update_ready)
        threading.Thread(target = work, daemon = True).start()

    def about(self):
        QMessageBox.about(self, 'About CandyCrunch', f'<h3>CandyCrunch {__version__}</h3><p>Predicting glycan structure from LC-MS/MS data.</p>'
                          '<p>Urban J, Jin C, Thomsson KA, Karlsson NG, Ives CM, Fadda E, Bojar D. Predicting glycan structure from tandem mass spectrometry via deep '
                          'learning. <i>Nature Methods</i> 21, 1206-1215 (2024). <a href="https://doi.org/10.1038/s41592-024-02314-6">doi:10.1038/s41592-024-02314-6</a></p><p><a href="https://github.com/BojarLab/CandyCrunch">github.com/BojarLab/CandyCrunch</a></p>')

    def closeEvent(self, event):
        if self.runner.busy and QMessageBox.question(self, 'CandyCrunch', 'A run is still going. Quit anyway?') != QMessageBox.Yes:
            event.ignore()
            return
        if not self.keep_curation(closing = True):
            event.ignore()
            return
        self.store.setValue('geometry', self.saveGeometry())
        self.store.setValue('state', self.saveState())
        self.store.setValue('splitters', [splitter.saveState() for splitter in self.splitters])
        self.runner.shutdown()
        self.compare.shutdown()
        if self.session:
            # Waits a little for the session's end to reach Sentry, as the process ends right after; nothing counts for the session after this
            session, self.session = self.session, None
            self.store.remove(f'sessions/{os.getpid()}')
            _send_session({**session, 'init': False, 'status': 'exited', 'duration': time.time() - self.session_start}).join(3)
        event.accept()


def _file_types(register = True):
    """Windows: saved results (.candycrunch) open in the app on double-click and runs offer Open with CandyCrunch, for the user who installed it, as the
    Inno Setup installer did; Velopack runs this after installing and after updating, and with register = False before uninstalling"""
    import ctypes
    import winreg
    classes, command = r'Software\Classes', f'"{sys.executable}" "%1"'
    if register:
        for name, value in (('.candycrunch', 'CandyCrunch.Results'), ('CandyCrunch.Results', 'CandyCrunch results'), (r'CandyCrunch.Results\DefaultIcon', f'{sys.executable},0'),
                            (r'CandyCrunch.Results\shell\open\command', command), ('CandyCrunch.Spectra', 'LC-MS/MS run'), (r'CandyCrunch.Spectra\shell\open\command', command)):
            winreg.SetValue(winreg.HKEY_CURRENT_USER, rf'{classes}\{name}', winreg.REG_SZ, value)
        for extension in RUN_EXTENSIONS:
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf'{classes}\{extension}\OpenWithProgids') as key:
                winreg.SetValueEx(key, 'CandyCrunch.Spectra', 0, winreg.REG_SZ, '')
    else:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, classes, 0, winreg.KEY_ALL_ACCESS) as key:
            for name in ('CandyCrunch.Results', 'CandyCrunch.Spectra'):
                ctypes.windll.advapi32.RegDeleteTreeW(ctypes.c_void_p(key.handle), name)
        for name, value in [('.candycrunch', '')] + [(rf'{extension}\OpenWithProgids', 'CandyCrunch.Spectra') for extension in RUN_EXTENSIONS]:
            with contextlib.suppress(OSError), winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf'{classes}\{name}', 0, winreg.KEY_SET_VALUE) as key:
                winreg.DeleteValue(key, value)
    # Explorer reads the file types again
    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)


def _remove_inno_install():
    """The Velopack installation takes the place of the Inno Setup installation of an earlier CandyCrunch: one for this user goes with its folder and
    uninstall entry (its shortcuts and file types had the names of this installation's, which replaced them); one for all users through its own
    uninstaller, once, as that asks for administrator rights"""
    import winreg
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(root, INNO_UNINSTALL_KEY) as key:
                folder, uninstaller = winreg.QueryValueEx(key, 'InstallLocation')[0], winreg.QueryValueEx(key, 'UninstallString')[0].strip('"')
        except OSError:
            continue
        if not (os.path.isabs(folder) and os.path.isfile(os.path.join(folder, 'unins000.exe'))):
            continue
        if root == winreg.HKEY_CURRENT_USER:
            shutil.rmtree(folder, ignore_errors = True)
            if not os.path.exists(folder):
                winreg.DeleteKey(root, INNO_UNINSTALL_KEY)
        elif not QSettings().value('inno_uninstall_started', False, type = bool):
            QSettings().setValue('inno_uninstall_started', True)
            os.startfile(uninstaller, arguments = '/SILENT /SUPPRESSMSGBOXES /NORESTART')


def _app_bundle():
    """The folder of the macOS app this process runs from (CandyCrunch.app/Contents/MacOS/CandyCrunch is sys.executable)"""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))))


def _moved_to_applications():
    """The macOS app started from its disk image (mounted under /Volumes, or translocated by Gatekeeper) offers to copy itself into Applications and
    start from there, as otherwise every start opens the disk image again; True once the copy is in place and starts after this process ends"""
    bundle = _app_bundle()
    if not (bundle.endswith('.app') and (bundle.startswith('/Volumes/') or '/AppTranslocation/' in bundle)):
        return False
    if QMessageBox.question(None, 'CandyCrunch', 'CandyCrunch is running from its disk image. Move it into your Applications folder and start it from there?') != QMessageBox.Yes:
        return False
    for folder in ('/Applications', os.path.expanduser('~/Applications')):
        target, part = os.path.join(folder, 'CandyCrunch.app'), os.path.join(folder, '.CandyCrunch.app.part')
        try:
            os.makedirs(folder, exist_ok = True)
            shutil.rmtree(part, ignore_errors = True)
            subprocess.run(['ditto', bundle, part], check = True, capture_output = True)
            if os.path.exists(target):
                shutil.rmtree(target)
            os.rename(part, target)
            break
        except (OSError, subprocess.CalledProcessError):
            shutil.rmtree(part, ignore_errors = True)
    else:
        QMessageBox.warning(None, 'CandyCrunch', 'CandyCrunch could not be copied into Applications. Drag it from its disk image onto the Applications folder beside it.')
        return False
    # Once this process has ended, the disk image is ejected and the copy started
    volume = '/'.join(bundle.split('/')[:3]) if bundle.startswith('/Volumes/') else ''
    subprocess.Popen(['/bin/sh', '-c', 'while kill -0 "$1" 2>/dev/null; do sleep 0.2; done; [ -z "$2" ] || hdiutil detach -quiet "$2"; open "$3"', 'sh',
                      str(os.getpid()), volume, target], start_new_session = True, stdin = subprocess.DEVNULL, stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
    return True


def main():
    mp.freeze_support()
    if getattr(sys, 'frozen', False) and sys.platform in ('win32', 'darwin'):
        import velopack
        # Velopack starts the app with arguments of its own when it installs, updates, or uninstalls it, which it handles here before exiting
        hooks = velopack.App()
        if sys.platform == 'win32':
            hooks = hooks.on_after_install_fast_callback(lambda version: _file_types()).on_after_update_fast_callback(lambda version: _file_types())
            hooks = hooks.on_before_uninstall_fast_callback(lambda version: _file_types(False))
        hooks.run()
    if sys.platform == 'win32':
        import ctypes
        # Without its own app ID, Windows groups the window under python.exe and shows Python's taskbar icon
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('BojarLab.CandyCrunch')
    app = QApplication(sys.argv)
    app.setOrganizationName('BojarLab')
    app.setApplicationName('CandyCrunch')
    app.setStyle('Fusion')
    _set_theme(app, _saved_dark(QSettings()))
    app.installEventFilter(_WheelGuard(app))
    app.setWindowIcon(QIcon(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'candycrunch_icon.png')))
    if sys.argv[1:2] == ['--self-test']:
        # For the app build: --self-test CLASS FILE [FILE ...] predicts the files (several in parallel) without a window and exits with 0 only if
        # that found glycan peaks
        files = [os.path.abspath(arg) for arg in sys.argv[3:]]
        panel, runner, outcome, log = SettingsPanel(), InferenceRunner(), [], []
        panel.set_values({**DEFAULTS, 'glycan_class': sys.argv[2], 'n_jobs': len(files)})
        runner.log.connect(log.append)
        runner.finished.connect(lambda payload: (outcome.append(sum(len(df) for e in payload['experiments'] for df, _ in e['tables'].values())), app.quit()))
        runner.failed.connect(lambda text: (log.append(text), app.quit()))
        runner.submit([('Self-test', files, panel.values())], STAGE_WEIGHTS)
        app.exec()
        runner.shutdown()
        with open('candycrunch_self_test.log', 'w', encoding = 'utf-8') as file:
            file.write(''.join(log) + f'\nGlycan peaks found: {outcome[0] if outcome else 0}\nExample run bundled: {os.path.exists(EXAMPLE_RUN)}\n')
        sys.exit(0 if outcome and outcome[0] > 0 and os.path.exists(EXAMPLE_RUN) else 1)
    if getattr(sys, 'frozen', False) and sys.platform == 'darwin' and _moved_to_applications():
        sys.exit(0)
    # A window crash file that can be removed belongs to an earlier session that did not end cleanly (one in use is a running CandyCrunch's), and is
    # offered as a crash report; worker files are removed by their window, or here once a day old
    crashes, ended = [], {}
    for path in glob.glob(CRASH_FILE.format('*', '*')):
        own = '-window-' in os.path.basename(path)
        with contextlib.suppress(OSError):
            if own or time.time() - os.path.getmtime(path) > 86400:
                with open(path, encoding = 'utf-8', errors = 'replace') as file:
                    text = COM_NOISE.sub('', file.read())
                os.remove(path)
                if own:
                    # The window of that process never closed; faulthandler wrote a trace if it crashed
                    ended[int(os.path.splitext(os.path.basename(path))[0].rsplit('-', 1)[1])] = bool(text.strip())
                if own and text.strip():
                    crashes.append(text[-100000:])
    crash_file = open(CRASH_FILE.format('window', os.getpid()), 'w')
    # Only the failing thread: faulthandler reads the other threads' frames while they run, which can crash the window itself
    faulthandler.enable(crash_file, all_threads = False)
    window = MainWindow([os.path.abspath(p) for p in sys.argv[1:]], crashes, ended)
    window.show()
    code = app.exec()
    faulthandler.disable()
    crash_file.close()
    with contextlib.suppress(OSError):
        os.remove(crash_file.name)
    sys.exit(code)


if __name__ == '__main__':
    main()
