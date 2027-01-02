import pytest
import os
import base64
import pathlib
import sqlite3
import struct
import zipfile
import zlib
import hashlib
import inspect
import json
import re
from tabulate import tabulate
import numpy as np
from collections import Counter, defaultdict

from candycrunch.prediction import *
import candycrunch.utils
from glycowork.glycan_data.loader import df_glycan
from glycowork.motif.graph import compare_glycans, get_possible_topologies, graph_to_string, categorical_node_match_wildcard, build_wildcard_cache, PTM_REGEX, IS_LINKAGE, _glycan_graph, _component, _components, _roots, _sl, _tree_embeddings
from glycowork.motif.annotate import get_glycan_similarity, annotate_dataset, LINKAGE_NODE_PATTERN
from itertools import permutations, product
from functools import lru_cache
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cosine
from scipy.stats import exponnorm, spearmanr
from glycowork.motif.processing import canonicalize_iupac, canonicalize_composition
import time
import random
import torch

BASE_DIR = pathlib.Path(__file__).parent.parent  # Go up one level from the test file
# CC_TEST_DATA_DIR: an alternate data folder (e.g., hardlinks with regenerated .xlsx), for measuring regenerated inputs
TEST_DATA_DIR = pathlib.Path(os.environ["CC_TEST_DATA_DIR"]) if os.environ.get("CC_TEST_DATA_DIR") else BASE_DIR / "tests" / "data"
TEST_DICTS = [
    {'name':'milk','args': {'glycan_class':'free'}, 'mass_threshold':0.5, 'RT_threshold':1},
    {'name':'GPST000350','args': {'glycan_class':'O'},'test_files':[x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000350/") if 'O.' in x]},
    {'name':'GPST000350','args': {'glycan_class':'N'},'test_files':[x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000350/") if 'N' in x]},
    {'name':'GPST000017','args': {'glycan_class':'O'}, 'test_files':[x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000017/") if 'PGMb' not in x if 'JC' in x]},
    {'name':'GPST000029','args': {'glycan_class':'O'}},
    {'name':'PMC8950484_CHO','args': {'glycan_class':'O'}},
    {'name':'GPST000307','args': {'glycan_class':'O'}},
    {'name':'GPST000487','args': {'glycan_class':['N', 'O']},'test_files':os.listdir(f"{TEST_DATA_DIR}/GPST000487/")},
    # Four O-glycan and four N-glycan replicate runs (Bruker HCT) share one folder; 'folder' names it, 'name' the ground truth (df_mz_<name>.csv)
    {'name':'GPST000169_O','folder':'GPST000169','args': {'glycan_class':'O'},'test_files':[x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000169/") if 'OGlycan' in x]},
    {'name': 'GPST000169_N', 'folder': 'GPST000169', 'args': {'glycan_class': 'N'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000169/") if 'NGlycan' in x]},
    # Brain glycosphingolipid, N-glycan, and O-glycan runs (Thermo LTQ .raw, and their extract_spectra .xlsx) share one folder, one ground truth per glycan class
    {'name': 'GPST000374_GSL', 'folder': 'GPST000374', 'args': {'glycan_class': 'lipid'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000374/") if '_GSL_' in x]},
    {'name': 'GPST000374_N', 'folder': 'GPST000374', 'args': {'glycan_class': 'N'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000374/") if '_NG_' in x]},
    {'name': 'GPST000374_O', 'folder': 'GPST000374', 'args': {'glycan_class': 'O'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000374/") if '_OG_' in x]},
    # RNase B N-glycans with a free reducing end (a 'custom' label without mass), positive mode; the .raw runs with --input-format mzml, the .xlsx otherwise
    {'name': 'GPST000134', 'args': {'glycan_class': 'N', 'modification': 'custom', 'max_charge': 3},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000134/") if 'glycans_1' in x]},
    # N-glycans with Neu5Gc (Thermo LTQ Velos .raw, ion-trap MS1 and MS2 at ~1000x lower intensities), one run; the .raw runs with --input-format mzml, the .xlsx otherwise
    {'name': 'GPST000596', 'args': {'glycan_class': 'N'}},
    # Human serum N-glycans of the septic shock study (Thermo LTQ Velos .raw, ion-trap MS1 and MS2 at low intensities, header charges), one run; the .raw runs
    # with --input-format mzml, the .xlsx otherwise
    {'name': 'GPST000503', 'args': {'glycan_class': 'N'}},
    # O-glycans from slide-fixed tissue (Bruker amaZon speed .d, read from its Analysis.yep); the .d runs with --input-format mzml, the .xlsx otherwise
    {'name': 'GPST000316', 'args': {'glycan_class': 'O'}},
    # Adipose-derived stem cell N- and O-glycans (Agilent LC/MSD Trap XCT Ultra II .D, a Bruker-built ion trap read from its Analysis.yep), one run each; the .D runs with --input-format mzml, the .xlsx otherwise
    {'name': 'GPST000153_N', 'folder': 'GPST000153', 'args': {'glycan_class': 'N'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000153/") if 'ADSC_Passage3_NG' in x]},
    {'name': 'GPST000153_O', 'folder': 'GPST000153', 'args': {'glycan_class': 'O'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000153/") if 'ADSC_Passage4_OG' in x]},
    # Milk oligosaccharides up to Hex8HexNAc6dHex4, the larger ones as [M-2H]2- (Thermo LTQ .raw, ion-trap MS1 and MS2), one run; the .raw runs with
    # --input-format mzml, the .xlsx otherwise
    {'name': 'GPST000556', 'args': {'glycan_class': 'free'}},
    # Bruker ion-trap N-glycans (mzXML, its extract_spectra .xlsx otherwise); the dot in the file name makes the GT run column end at '-35C-0'
    {'name': 'GPST000302', 'args': {'glycan_class': 'N'}},
    # Permethylated reduced human serum N-glycans (Mechref lab, C18, Q Exactive HF, positive HCD; .raw with --input-format mzml, its .xlsx otherwise);
    # trisialylated glycans are mostly [M+4H]4+, so max_charge 4
    {'name': 'GPST000548', 'args': {'glycan_class': 'N', 'sample_prep': 'permethylated', 'max_charge': 4, 'lc': 'C18'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000548/") if 'Serum_control' in x]},
    # Permethylated reduced rat serum N-glycans with Neu5Gc (Mechref lab, C18, Q Exactive HF, positive HCD), the DDA run; .raw with --input-format mzml, its
    # .xlsx otherwise
    {'name': 'GPST000403', 'args': {'glycan_class': 'N', 'sample_prep': 'permethylated', 'max_charge': 4, 'lc': 'C18'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000403/") if 'Rat_Glyphosate' in x]},
    # The PRM run of the same sample (30 scheduled targets, no survey scans, so no precursor intensities; every target sits on the 13C peak of its ion, those
    # of z = 3 isolate [M+2H+NH4]3+ ions); ground truth from the DDA one (RT 2.2-3.7 min later), each row backed by its PRM MS2
    {'name': 'GPST000403_PRM', 'folder': 'GPST000403', 'args': {'glycan_class': 'N', 'sample_prep': 'permethylated', 'max_charge': 4, 'lc': 'C18'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000403/") if x.startswith('PRM_')]},
    # N-glycans of carcinoembryonic antigen (human, Merck preparation; Bruker amaZon speed ETD, msconvert profile mzML with MS1, its extract_spectra .xlsx otherwise)
    {'name': 'GPST000054', 'args': {'glycan_class': 'N'}, 'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000054/") if x.startswith('CEA_Human_Merk')]},
    # Glycosphingolipid glycans of SW1116 colorectal cancer cells with a GT1b spike (Bruker HCT, profile mzXML, its extract_spectra .xlsx otherwise)
    {'name': 'GPST000239', 'args': {'glycan_class': 'lipid'}, 'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000239/") if 'SW1116' in x]},
    # Permethylated reduced human milk O-glycans and free oligosaccharides (Mechref lab, MGC column, Thermo orbitrap MS1 with ion-trap CID MS2, positive),
    # one run each from one folder with one open-peak ground truth per run (.raw with --input-format mzml, its .xlsx otherwise); rt_min 21 as the gradient
    # starts at ~21 min (earlier MS2 are re-triggered targets), Homo_sapiens as Mammalia let the database fallback fill Neu5Gc compositions; the GSL run of
    # the project is not a test, as its MS2 hold 1-2 peaks and its ground truth would be lactose alone
    {'name': 'GPST000461_O', 'folder': 'GPST000461', 'args': {'glycan_class': 'O', 'sample_prep': 'permethylated', 'rt_min': 21, 'taxonomy_level': 'Species', 'taxonomy_filter': 'Homo_sapiens'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000461/") if x.startswith('MilkOglycan')]},
    {'name': 'GPST000461_free', 'folder': 'GPST000461', 'args': {'glycan_class': 'free', 'sample_prep': 'permethylated', 'rt_min': 21, 'taxonomy_level': 'Species', 'taxonomy_filter': 'Homo_sapiens'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000461/") if x.startswith('MilkOligos')]},
    # Tear-film N-glycans (unreduced, a 'custom' label without mass) and reduced O-glycans of the hawk/caiman/sea turtle project, sample Ana_05 (Lebrilla lab,
    # PGC chip, Agilent Q-TOF CID, positive), one run each as Agilent mgf (MS2 only) with its extract_spectra .xlsx; open-peak ground truths audited from the
    # runs' MassHunter compound lists
    {'name': 'GPST000570_N', 'folder': 'GPST000570', 'args': {'glycan_class': 'N', 'modification': 'custom', 'max_charge': 3},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000570/") if x.startswith('Ana_05_N-gly') and x.endswith('.xlsx')]},
    {'name': 'GPST000570_O', 'folder': 'GPST000570', 'args': {'glycan_class': 'O', 'max_charge': 3},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000570/") if x.startswith('Ana_05_O-gly') and x.endswith('.xlsx')]},
    # 178 N-glycan standards (Thermo ion-trap CID, orbitrap survey scans, negative, free reducing ends, infused): each standard's target-precursor MS2 as a
    # synthetic LC peak, isomers in different RT slots, over two files; ground truth from the GlyTouCan records
    {'name': 'GPST000578', 'args': {'glycan_class': 'N', 'modification': 'custom', 'lc': 'other'}},
    # Trisialylated N-glycans of chicken colon labeled with 2-aminopyridine (PA), Table S1's DEAE fraction 8 on ODS (C18),
    # Thermo LTQ .raw (ion-trap MS1 and CID MS2, positive, mostly [M+3H]3+), one run (.raw with --input-format mzml, its .xlsx otherwise); Aves as the sample is chicken
    {'name': 'GPST000237', 'args': {'glycan_class': 'N', 'modification': 'PA', 'lc': 'C18', 'max_charge': 3, 'taxonomy_level': 'Class',
                                    'taxonomy_filter': 'Aves'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000237/") if x.startswith('chicken_colon_fr5_exp2')]},
    # Human plasma N-glycans labeled with 2-aminobenzamide (NIBRT, HILIC, Thermo orbitrap MS1 and HCD MS2, negative), one pooled run (.raw with --input-format
    # mzml, its .xlsx otherwise); ground truth audited from the published identification table
    {'name': 'GPST000651', 'args': {'glycan_class': 'N', 'modification': '2AB', 'lc': 'other'},
     'test_files': [x for x in os.listdir(f"{TEST_DATA_DIR}/GPST000651/") if x.startswith('Plasma pooled sample')]},
    # Mouse hippocampus cell-membrane N-glycans with free reducing ends (Lebrilla lab, PGC chip, Agilent Q-TOF CID, positive), one run as MassHunter
    # mzData (.mzdata.xml with --input-format mzml, its .xlsx otherwise); ground truth audited from the run's MassHunter compound list, in-source fragments out
    {'name': 'GPST000097', 'args': {'glycan_class': 'N', 'modification': 'custom', 'max_charge': 3}},
    # Human colon organoid O-glycans (Thermo LTQ, ion-trap MS1 and CID MS2, negative, reduced, PGC), one run (.raw with --input-format mzml, its .xlsx
    # otherwise); ground truth audited from the facility's per-run report
    {'name': 'GPST000463', 'args': {'glycan_class': 'O'}},
]
# timsTOF Pro serum N-glycans (negative, reduced, PGC, DDA-PASEF .d with --input-format mzml, its extract_spectra .xlsx otherwise) live in tests/untracked,
# which git does not track, so the set is only added where its (preliminary, open-peak) ground truth is present; 'folder' is relative to TEST_DATA_DIR
UNTRACKED_DIR = BASE_DIR / "tests" / "untracked"
if os.path.exists(UNTRACKED_DIR / 'df_mz_timsTOF_serum.csv'):
    TEST_DICTS.append({'name': 'timsTOF_serum', 'folder': '../untracked', 'args': {'glycan_class': 'N'},
                       'test_files': [x for x in os.listdir(UNTRACKED_DIR) if x.startswith('20260831_TIMS_SC_NG') and x.lower().endswith(('.d', '.xlsx'))]})
# Pooled human urine N-glycans labeled with 2-aminopyridine (PA), DEAE fraction A1 sub-run 1, fraction 8 after aminolysis-SALSA (a2-6 isopropylamide, a2-3/8
# methylamide), Thermo LTQ (ion-trap MS1 and CID MS2, positive), one run (.raw with --input-format mzml, its .xlsx otherwise); in tests/untracked like timsTOF_serum
if os.path.exists(UNTRACKED_DIR / 'GPST000750' / 'df_mz_GPST000750.csv'):
    TEST_DICTS.append({'name': 'GPST000750', 'folder': '../untracked/GPST000750',
                       'args': {'glycan_class': 'N', 'modification': 'PA', 'lc': 'C18', 'max_charge': 3, 'sialic_derivatization': 'SALSA'}})
# Misprediction reports from the app (fetched from Sentry by the misprediction cell into tests/untracked/mispredictions): one set per report, the .cc of
# the peak's surroundings and an .xlsx made from it (older reports: the pooled MS2 spectrum as a one-spectrum .xlsx)
if os.path.exists(UNTRACKED_DIR / 'mispredictions' / 'index.json'):
    with open(UNTRACKED_DIR / 'mispredictions' / 'index.json', encoding = 'utf-8') as file:
        # JSON has no sets, wrap_inference takes filter_out as one
        TEST_DICTS.extend({**d, 'folder': '../untracked/mispredictions', 'args': {k: set(v) if k == 'filter_out' else v for k, v in d['args'].items()}} for d in json.load(file))
# Spectra files with MS1 (lower-case, Thermo writes .RAW too), Bruker .d folders and mzData, run by --input-format mzml
MS1_FORMATS = ('.mzml', '.mzxml', '.mzdata', '.mzdata.xml', '.raw', '.d', '.cc')
AVG_THRESHOLD = 0.05
MASS_TOLERANCE = 0.5
RT_TOLERANCE = 1.0
# Each batch set: glycan class and its runs as (ground truth name, folder, file); runs sharing a ground truth are replicates, scored together by their mean
BATCH_SETS = {'pgm': ('O', [('GPST000029', 'GPST000029', 'CA_PGMLAD_OG_051017.mzML'), ('GPST000017', 'GPST000017', 'JC_141128PGMa.mzML')]),
              'GPST000169_O': ('O', [('GPST000169_O', 'GPST000169', x) for x in sorted(os.listdir(f"{TEST_DATA_DIR}/GPST000169/")) if 'OGlycan' in x and x.endswith('.mzXML')]),
              'GPST000169_N': ('N', [('GPST000169_N', 'GPST000169', x) for x in sorted(os.listdir(f"{TEST_DATA_DIR}/GPST000169/")) if 'NGlycan' in x and x.endswith('.mzXML')])}
# Batch F1 on rows with MS2 evidence was 0.701-0.720 (GPST000029) and 0.705-0.713 (GPST000017) over seeds 0-2; the mean over the four replicates
# 0.646 (GPST000169_O) and 0.741 (GPST000169_N) at seed 0
BATCH_F1_THRESHOLDS = {'GPST000029': 0.65, 'GPST000017': 0.65, 'GPST000169_O': 0.59, 'GPST000169_N': 0.69}
# Quantification against the abundances the authors published for a run: ground truth name: (folder, run file, column of the published abundances (of the
# 'given' rows), column whose rows the authors quantified as one (Mechref's compositions) or None)
QUANT_SETS = {'GPST000374_N': ('GPST000374', '20230623_SD_NG_SSSMuG_2.raw', '20230623_SD_NG_SSSMuG_2', None),
              'GPST000374_O': ('GPST000374', '20230625_SD_OG_SSSMuG_3.raw', '20230625_SD_OG_SSSMuG_3', None),
              'GPST000374_GSL': ('GPST000374', '20230622_SD_GSL_SSSMuG_5.raw', '20230622_SD_GSL_SSSMuG_5', None),
              'GPST000596': ('GPST000596', '20240402_PVelos_KC_NG_PLT008_K2.raw', '20240402_PVelos_KC_NG_PLT008_K2', None),
              'GPST000556': ('GPST000556', 'JC_231121MN16.raw', 'JC_231121MN16', None),
              'GPST000239': ('GPST000239', '52-GSL glycans -SW1116 - technical replicate 2.mzXML', '52-GSL glycans -SW1116 - technical replicate 2', None),
              'GPST000548': ('GPST000548', 'Serum_control_1.raw', 'Serum_control_1', 'source_code'),
              'GPST000403': ('GPST000403', 'Rat_Glyphosate_Serum_Glycomics_SR1_100.raw', 'source_abundance', 'source_code')}
# Loading a .raw or mzXML takes 10-60 s, quantifying its ground truth about a second, so the MS1 of each run is kept here, keyed by file and loader code
QUANT_CACHE = pathlib.Path.home() / '.cache' / 'candycrunch_tests'


def match_spectra(array1, array2, mass_threshold = MASS_TOLERANCE, rt_threshold = RT_TOLERANCE, array1_alt = None, array2_alt = None):
    # One-to-one assignment minimizing the summed normalized m/z and RT distances (as GlycoGauntlet's evaluator): a greedy pass in ground-truth
    # order let a peak take the row of its neighboring isomer, and the result depended on how the ground truth was sorted
    array1_alt = array1 if array1_alt is None else array1_alt
    array2_alt = array2 if array2_alt is None else array2_alt
    # fmin, so a row without a charge (NaN singly charged equivalent) still matches on its m/z
    mass_diffs = np.fmin(np.abs(array1[:, None, 0] - array2[None, :, 0]), np.abs(array1_alt[:, None, 0] - array2_alt[None, :, 0]))
    rt_diffs = np.abs(array1[:, None, 1] - array2[None, :, 1])
    feasible = (mass_diffs <= mass_threshold) & (rt_diffs <= rt_threshold)
    rows, cols = linear_sum_assignment(np.where(feasible, mass_diffs / mass_threshold + rt_diffs / rt_threshold, 1e6))
    return [(i, j) for i, j in zip(rows, cols) if feasible[i, j]]


def add_pred_column(df_in, col_name, matches, pred_df, rt_col):
  df_in = df_in.copy()
  df_in[col_name] = None
  df_in['in_ground_truth'] = True
  for gt_idx,pred_idx in matches:
    df_in.at[gt_idx,col_name] = pred_df.iloc[pred_idx,:]['top1_pred']
  extra_preds = pred_df[~(pred_df.index.isin([x[1] for x in matches]))][['m/z','RT','top1_pred']].rename(columns={'m/z':'Mass','top1_pred':col_name,'RT':rt_col})
  extra_preds['in_ground_truth'] = False
  extra_preds['glycan'] = None
  df_in = pd.concat([df_in,extra_preds]).sort_values(['Mass',rt_col])
  return df_in


# A ground truth with floating parts is scored against every placement of its parts up to this many placements, past it against those a beam keeps
FLOATING_LIMIT = 100000
FLOATING_BEAM = 16
FLOATING_PART = re.compile(r'\{[^{}]*\}')


@lru_cache(maxsize = 4096)
def labels_fit(a, b):
    # Whether compare_glycans could match two node labels, as written or PTM-wildcarded (never stricter than its own match, so it only prunes)
    wa, wb = (x if IS_LINKAGE(x) else PTM_REGEX.sub('O', x) for x in (a, b))
    match = categorical_node_match_wildcard('string_labels', 'unknown', build_wildcard_cache({a, b, wa, wb}), 'termini', 'flexible')
    return any(match({'string_labels': x}, {'string_labels': y}) or match({'string_labels': y}, {'string_labels': x}) for x, y in ((a, b), (wa, wb)))


def place_next(placed, limit = None):
    # One more floating part placed in every way, as get_possible_topologies places it (placements without one left are kept as they are); None as soon
    # as there are more than limit
    out = {}
    for p in placed:
        out.update(dict.fromkeys([graph_to_string(x) for x in get_possible_topologies(p, exhaustive = True)] if '{' in p else [p]))
        if limit is not None and len(out) > limit:
            return None
    return list(out)


@lru_cache(maxsize = 64)
def floating_topologies(glycan, limit = None):
    # Every placement of a glycan's floating parts: get_possible_topologies places one part per call, so it runs until none is left (a GT with two placed
    # none of them before, and no prediction could match it exactly); a glycan without floating parts is its own only placement. None once a step holds
    # more than limit placements
    placed = [glycan]
    while placed is not None and any('{' in p for p in placed):
        placed = place_next(placed, limit)
    return placed


@lru_cache(maxsize = 1)
def parts_take_parts():
    # Whether get_possible_topologies also places a floating part on another floating part (glycowork from 2026-11-14 on), not only on the main part
    return any(t.startswith('{Fuc') for t in get_possible_topologies('{Fuc(a1-3)}{Gal(b1-4)GlcNAc(b1-2)}Man(a1-3)Man', exhaustive = True))


@lru_cache(maxsize = 4096)
def modified_labels(label, taken, modification):
    # The labels get_possible_topologies gives a residue labelled label, whose children take the positions taken, when it places the floating modification
    # there (none if it may not; None if the question cannot be asked): asked on a residue with such children, so the positions they take count as they do
    # on the glycan
    children = [f'Glc(b1-{x})' for x in sorted(taken)]
    probe = (children[0] if children else '') + ''.join(f'[{c}]' for c in children[1:]) + label
    out = set()
    try:
        for t in get_possible_topologies('{' + modification + '}' + probe, exhaustive = True):
            g = _glycan_graph(t)
            out.add(dict(zip(g, _sl(g)))[next(n for n in g if not g.pred[n])])
    except Exception:
        return None
    return tuple(sorted(out - {label}))


@lru_cache(maxsize = 64)
def placements_over(glycan, limit):
    # Whether a step of floating_topologies(glycan) holds more than limit placements, decided without writing them out (False: not shown, they have to be
    # counted). The first floating part is placed, as get_possible_topologies places it, on every residue of the main part (and, with parts_take_parts, of
    # every other floating part, whose place in the order the merged part keeps) but those whose children take every position the part may take, a
    # modification on every residue with the labels modified_labels gives it, on light copies of the glycan whose residues carry a hash of the subtree
    # below them (label, and the sum over children of a hash of child and linkage); a placement is keyed by its main part's hash and its floating parts' in
    # order, as its string is, so the number of keys a step reaches is never above its number of placements (a collision only merges two). Not for anchored
    # parts
    if '^' in glycan:
        return False
    g = _glycan_graph(glycan)
    label = dict(zip(g, _sl(g)))
    parts = [c for c in sorted(_components(g), key = min) if 0 not in c]
    mask, ids = 0xFFFFFFFFFFFFFFFF, {}
    ident = lambda s: ids[s] if s in ids else ids.setdefault(s, int.from_bytes(hashlib.blake2b(s.encode(), digest_size = 8).digest(), 'little'))
    # splitmix64's finalizer: Python's tuple hash summed over siblings let two children swap their linkages unnoticed

    def mix(z):
        z = (z + 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    edge = lambda h, link: mix(mix(h) ^ link)
    node = lambda label, total: mix(label ^ mix(total))

    def key(h, part_hashes):
        # a placement's key: its main part's hash, then each floating part's in order (a modification by its label)
        for x in part_hashes:
            h = mix(h ^ x)
        return h

    def tree(n, parent, link, out):
        # residues at and below residue n into out, each as (label, linkage to its parent, parent's index, positions its children take, sum of its children's
        # edge hashes, hash, written label); returns n's hash
        i = len(out)
        out.append(None)
        total = sum(edge(tree(c, i, l, out), ident(label[l])) for l in g.succ[n] for c in g.succ[l]) & mask
        out[i] = (ident(label[n]), 0 if link is None else ident(label[link]), parent, frozenset(label[l].split('-')[-1] for l in g.succ[n]), total, node(ident(label[n]), total), label[n])
        return out[i][5]

    def change(residues, i, bit, position, new_label):
        # the root hash of residues (a tree, its root first) with the floating part bit hung on residue i, or residue i relabelled new_label, and a function
        # that builds the new residues
        r = residues[i]
        total = (r[4] + edge(bit[0][5], bit[0][1])) & mask if new_label is None else r[4]
        h = node(r[0] if new_label is None else ident(new_label), total)
        chain, j = [(i, total, h)], i
        while residues[j][2] != -1:
            p = residues[j][2]
            total = (residues[p][4] - edge(residues[j][5], residues[j][1]) + edge(h, residues[j][1])) & mask
            h = node(residues[p][0], total)
            chain.append((p, total, h))
            j = p

        def build():
            out = list(residues)
            for j, total, hj in chain:
                x = out[j]
                out[j] = (x[0], x[1], x[2], x[3] | {position} if j == i and new_label is None else x[3], total, hj, x[6])
            if new_label is not None:
                out[i] = (ident(new_label),) + out[i][1:6] + (new_label,)
                return tuple(out)
            return tuple(out) + tuple((x[0], x[1], i if x[2] == -1 else len(residues) + x[2], x[3], x[4], x[5], x[6]) for x in bit)

        return h, build

    core, floating = [], []
    tree(next(n for n in g if 0 in _component(g, n) and not g.pred[n]), -1, None, core)
    for part in parts:
        top = next(n for n in part if not g.pred[n])
        residues = []
        if len(part) > 1:
            tree(g.succ[top][0], -1, top, residues)
        floating.append((label[top] if len(part) == 1 else label[top].split('-')[-1], tuple(residues)))
    part_hash = lambda x: edge(x[1][0][5], x[1][0][1]) if x[1] else ident(x[0])
    states = {key(core[0][5], [part_hash(x) for x in floating]): (tuple(core), tuple(floating))}
    for _ in parts:
        new = {}
        for main, floating in states.values():
            (position, bit), rest = floating[0], list(floating[1:])
            options = set(position.split('/'))
            digits = all(o.isdigit() for o in options)
            rest_hashes = [part_hash(x) for x in rest]
            for q, residues in [(None, main)] + ([(q, x[1]) for q, x in enumerate(rest) if x[1]] if parts_take_parts() else []):
                for i, r in enumerate(residues):
                    labels = [None] if bit else modified_labels(r[6], r[3], position)
                    if labels is None:
                        return False
                    for new_label in labels:
                        if bit and digits and options <= r[3]:
                            continue
                        h, build = change(residues, i, bit, position, new_label)
                        k = key(h, rest_hashes) if q is None else key(main[0][5], rest_hashes[:q] + [edge(h, residues[0][1])] + rest_hashes[q + 1:])
                        if k not in new:
                            new[k] = (build(), tuple(rest)) if q is None else (main, tuple(rest[:q] + [(rest[q][0], build())] + rest[q + 1:]))
                            if len(new) > limit:
                                return True
        states = new
    return False


@lru_cache(maxsize = 16384)
def label_could_fit(label, target, mods):
    # labels_fit for a residue that may still take some of the floating modifications mods (get_possible_topologies appends one to the residue's label)
    return any(labels_fit(label + m, target) for m in {''.join(m) for k in range(len(mods) + 1) for m in permutations(mods, k)})


@lru_cache(maxsize = 4096)
def floating_match(glycan, pred):
    # Whether a placement of the floating parts is the prediction (compare_glycans), without listing every placement: the parts are placed one at a time as
    # floating_topologies places them, and a placement is kept only while its main part still embeds into the prediction at its root, and each of its
    # floating parts somewhere in it (a part placed on another floating part leaves the main part as it was), under a label match looser than
    # compare_glycans' (as compare_glycans(subsumes = True) prunes), which every part of a placement that is the prediction does; a residue matches as it is
    # or with the floating modifications not yet placed
    if '{' in pred or '^' in pred:
        return any(compare_glycans(p, pred) for p in floating_topologies(glycan))
    target = _glycan_graph(pred)
    root = _roots(target)[0]
    placed = [glycan]
    while placed and any('{' in p for p in placed):
        kept = []
        for p in place_next(placed):
            g = _glycan_graph(p)
            mods = tuple(sorted(label for n, label in zip(g, _sl(g)) if n and not g.pred[n] and not g.succ[n]))
            fits = lambda d1, d2: label_could_fit(d2['string_labels'], d1['string_labels'], mods)
            hits = _tree_embeddings(target, g.subgraph(_component(g, 0)), fits)
            if (hits is None or any(e for v, e in zip(target, hits) if v == root)) and all((h := _tree_embeddings(target, g.subgraph(c), fits)) is None or any(h)
                                                                                           for c in _components(g) if 0 not in c and len(c) > 1):
                kept.append(p)
        placed = kept
    return any(compare_glycans(p, pred) for p in placed)


def common_size(glycan, target):
    # Nodes of the largest subtree of a placement's main part that sits on the prediction root on root, children on distinct children, labels as labels_fit
    g = _glycan_graph(glycan)
    part, memo = g.subgraph(_component(g, 0)), {}

    def size(u, v):
        if (u, v) not in memo:
            memo[u, v] = 0
            if labels_fit(part.nodes[u]['string_labels'], target.nodes[v]['string_labels']):
                kids, tkids = list(part.succ[u]), list(target.succ[v])
                w = np.array([[size(a, b) for b in tkids] for a in kids]) if kids and tkids else np.zeros((0, 0))
                memo[u, v] = 1 + (int(w[linear_sum_assignment(-w)].sum()) if w.size else 0)
        return memo[u, v]

    return size(_roots(part)[0], _roots(target)[0])


def beam_topologies(glycan, pred, width):
    # Placements of the floating parts, when there are too many to score them all, kept a few at a time: after each part, the width placements whose main
    # part shares the largest subtree with the prediction and the width whose main part alone is most similar to it among the 8 * width of the largest
    # subtrees (first placed first on ties); every placement of the last part is kept
    target = _glycan_graph(pred)
    placed = [glycan]
    while any('{' in p for p in placed):
        placed = place_next(placed)
        if len(placed) > width and any('{' in p for p in placed):
            common = [common_size(p, target) for p in placed]
            order = sorted(range(len(placed)), key = lambda i: -common[i])
            sims = {i: best_similarity([FLOATING_PART.sub('', placed[i])], pred) for i in order[:8 * width]}
            placed = [placed[i] for i in sorted(set(sorted(sims, key = lambda i: -sims[i])[:width]) | set(order[:width]))]
    return placed


def best_similarity(placed, pred):
    # get_glycan_similarity of the prediction to its best placement. The pair's 'exhaustive' and 'terminal' columns merge the linkage variants seen in both
    # glycans but read nothing of a placement beyond its signature, so they are annotated once per signature; with them fixed, Cauchy-Schwarz bounds the
    # cosine whatever the 'known' counts k (k . k_pred <= |k| |k_pred|), and the 'known' counts (of each glycan alone) are annotated only for the signatures
    # whose bound beats the best placement so far. The counts are integers, so their cosine over the same columns is get_glycan_similarity's to the last bit
    pred_known = annotate_dataset([pred], feature_set = ['known'])
    known2 = float((pred_known.values[0].astype(float) ** 2).sum())
    groups = {}
    for p in placed:
        # a placement's signature, all that those columns read of it: its labels, its disaccharides (as residue, linkage, and parent labels), and its
        # terminal residues with their linkages (every leaf with its parent's label)
        g = _glycan_graph(p)
        label = dict(zip(g, _sl(g)))
        paths = Counter((label[c], label[n], label[u]) for n in g if LINKAGE_NODE_PATTERN.match(label[n]) for u in g.pred[n] for c in g.succ[n])
        leaves = Counter((label[n], label[u]) for n in g if not g.succ[n] for u in g.pred[n])
        groups.setdefault((tuple(sorted(Counter(label.values()).items())), tuple(sorted(paths.items())), tuple(sorted(leaves.items()))), []).append(p)
    bounded = []
    for ps in groups.values():
        pair = annotate_dataset([ps[0], pred], feature_set = ['exhaustive', 'terminal']).values.astype(float)
        e1, e2, norm2 = float(pair[0] @ pair[1]), float(pair[0] @ pair[0]), known2 + float(pair[1] @ pair[1])
        bounded.append((np.sqrt((known2 + (e1 * e1 / e2 if e2 else 0)) / norm2) if norm2 else 1.0, pair, ps))
    best = None
    for bound, pair, ps in sorted(bounded, key = lambda x: -x[0]):
        if best is not None and bound + 1e-9 < best:
            break
        counts = annotate_dataset(ps, feature_set = ['known'])
        pred_counts = pred_known.reindex(columns = counts.columns, fill_value = 0).values[0]
        for c in counts.values.astype(np.int16):
            sim = 1 - cosine(np.concatenate([c, pair[0]]), np.concatenate([pred_counts, pair[1]]))
            best = sim if best is None or sim > best else best
    return best


@lru_cache(maxsize = 4096)
def floating_similarity(glycan, pred):
    # get_glycan_similarity of the prediction to the best placement of a ground truth with floating parts, 1.0 for a placement that is the prediction. Up to
    # FLOATING_LIMIT placements the best of all of them; past it (the count grows as positions ** parts) the best of those beam_topologies keeps, a lower
    # bound of it. placements_over tells most glycans past the limit without counting their placements
    if floating_match(glycan, pred):
        return 1.0
    placed = None if placements_over(glycan, FLOATING_LIMIT) else floating_topologies(glycan, FLOATING_LIMIT)
    if placed == []:
        raise ValueError(f'{glycan}: no placement of its floating parts')
    return best_similarity(placed if placed is not None else beam_topologies(glycan, pred, FLOATING_BEAM), pred)


def evaluate_predictions(predictions, gt, rt_col, mass_thresh, RT_thresh, verbose = False):
  # Same rules as GlycoGauntlet's evaluator: rows without a structure are no predictions, structures are canonicalized, and both sides are also
  # compared as singly charged equivalents (a ground truth without a charge column counts as singly charged)
  predictions = predictions.reset_index()
  predictions = predictions[predictions['top1_pred'].notna()].reset_index(drop = True)
  if len(predictions)==0:
    print('empty preds')
    return 0, 0, 0, 0, 0, 0, 0, 0, 0
  predictions['top1_pred'] = predictions['top1_pred'].map({g: canonicalize_iupac(g) for g in predictions['top1_pred'].unique()})
  # a blank charge (e.g. an open mapping-file row whose ion is unknown) counts as singly charged, as a ground truth without the column
  gt_charges = np.nan_to_num(gt['charge'].values.astype(float), nan = -1) if 'charge' in gt.columns else np.full(len(gt), -1)
  pairs = predictions[['m/z', 'RT']].round(2).values
  pairs_converted = np.column_stack([predictions['m/z'] * predictions['charge'].abs() - (predictions['charge'] - np.sign(predictions['charge'])) * PROTON_MASS, predictions['RT']]).round(2)
  gt_pairs = gt[['Mass', rt_col]].round(2).values
  gt_pairs_converted = np.column_stack([gt['Mass'].values * np.abs(gt_charges) - (gt_charges - np.sign(gt_charges)) * PROTON_MASS, gt[rt_col].values]).round(2)
  matched_pairs = match_spectra(gt_pairs, pairs, mass_threshold = mass_thresh, rt_threshold = RT_thresh, array1_alt = gt_pairs_converted, array2_alt = pairs_converted)
  merge_df = gt[['Mass', rt_col, 'glycan']].reset_index(drop = True)
  new_md = add_pred_column(merge_df,'batch_pred', matched_pairs, predictions, rt_col)
  similarity_scores = []
  for gt_glycan, pred_glycan in zip(new_md['glycan'],new_md['batch_pred']):
    if not (isinstance(gt_glycan, str) and isinstance(pred_glycan, str)):
      similarity_scores.append(0.0)
      continue
    if '{' in gt_glycan:
      # a prediction written with the same floating parts is the GT itself
      similarity_scores.append(1.0 if compare_glycans(gt_glycan, pred_glycan) else floating_similarity(gt_glycan, pred_glycan))
    elif compare_glycans(gt_glycan, pred_glycan):
      similarity_scores.append(1.0)
    else:
      similarity_scores.append(get_glycan_similarity(gt_glycan, pred_glycan))
  new_md['similarity_score'] = similarity_scores
  unevaluable = len(np.where((new_md['in_ground_truth'])&(new_md['glycan'].isnull())&(new_md['batch_pred'].notnull()))[0])
  fp = len(np.where((~new_md['in_ground_truth'])&(new_md['batch_pred'].notnull()))[0])
  tp = new_md[new_md['glycan'].notnull()]['similarity_score'].sum() + 0.5 * unevaluable
  empty_glycan_not_predicted = len(np.where((new_md['in_ground_truth'])&(new_md['glycan'].isnull())&(new_md['batch_pred'].isnull()))[0])
  # A ground-truth peak without a structure weighs half either way: a hit is 0.5 TP, a miss 0.5 FN (a miss used to be a full FN against 0.5 TP for a hit)
  fn = (new_md[new_md['glycan'].notnull()]['similarity_score'].apply(lambda x: 1-x)).sum() + 0.5 * empty_glycan_not_predicted
  peaks_not_picked = len(np.where((new_md['in_ground_truth'])&(new_md['batch_pred'].isnull()))[0])
  incorrect_predictions = len(
      np.where((new_md['glycan'].notnull()) & (new_md['batch_pred'].notnull()) & (new_md['similarity_score'] < 1.0))[0])
  if verbose:
      np_rows = new_md[(new_md['in_ground_truth']) & (new_md['batch_pred'].isnull())]
      if len(np_rows) > 0:
          print('\n--- NotPicked (ground-truth m/z with no prediction) ---')
          print(tabulate(np_rows[['Mass', rt_col, 'glycan']].values, headers = ['Mass', 'RT', 'correct_glycan'],
                         tablefmt = 'grid'))
      wrong_rows = new_md[
          (new_md['glycan'].notnull()) & (new_md['batch_pred'].notnull()) & (new_md['similarity_score'] < 1.0)]
      if len(wrong_rows) > 0:
          print('\n--- Wrong (predicted, similarity < 1.0) ---')
          print(tabulate(wrong_rows[['Mass', rt_col, 'batch_pred', 'glycan', 'similarity_score']].round(
              {'similarity_score': 3}).values, headers = ['Mass', 'RT', 'predicted', 'correct_glycan', 'sim'],
                         tablefmt = 'grid'))
      fp_rows = new_md[(~new_md['in_ground_truth']) & (new_md['batch_pred'].notnull())]
      if len(fp_rows) > 0:
          print('\n--- FP (prediction not in ground truth) ---')
          print(tabulate(fp_rows[['Mass', rt_col, 'batch_pred']].values, headers = ['Mass', 'RT', 'predicted'],
                         tablefmt = 'grid'))
  Precision = tp / (tp + fp + 1e-8)
  Recall = tp / (tp + fn + 1e-8)
  F1_score = 2 * (Precision * Recall) / (Precision + Recall + 1e-8)
  return F1_score, Precision, Recall, peaks_not_picked, incorrect_predictions, tp, fp, fn, unevaluable

def posthoc_process_df(df_in, posthoc_params):
    for arg in posthoc_params:
        df_arg = arg.split('posthoc_')[1]
        if 'lowerthan' in arg:
            df_arg = df_arg.split('lowerthan_')[1]
            df_in = df_in[(df_in[df_arg] < posthoc_params[arg])]
        else:
            df_in = df_in[(df_in[df_arg] > posthoc_params[arg])]
    return df_in

extra_param_dict = {
        'test_dict': TEST_DICTS,
        'supplement': [True],
        'experimental': [True]
    }

test_params = [
    dict(zip(extra_param_dict, combo))
    for combo in product(*extra_param_dict.values())
]


def pytest_generate_tests(metafunc):
    # With --input-format both, the .xlsx and the MS1 files (.mzML/.mzXML/.raw) of a dataset are separate tests, so pytest-xdist can run them in parallel;
    # their scores were already logged and regression-checked per format
    if metafunc.function.__name__ == 'test_candycrunch_accuracy':
        input_format = metafunc.config.getoption('--input-format')
        groups = ['xlsx', 'mzml'] if input_format == 'both' else [input_format]
        metafunc.parametrize('test_params, file_group', [(p, g) for p in test_params for g in groups],
                             ids = [f"{p['test_dict']['name']}-{'+'.join(glycan_classes(p['test_dict']['args']['glycan_class']))}-{g}" for p in test_params for g in groups])


def test_candycrunch_accuracy(test_params, file_group, result_collector, input_format, verbose):
    if result_collector.param_names is None:
        result_collector.param_names = {k: k for k in list(extra_param_dict.keys()) + ['format']}
    test_outputs = []
    test_dict = test_params['test_dict']
    folder = test_dict.get('folder', test_dict['name'])
    test_files = test_dict.get('test_files')
    if test_files is None:
        test_files = os.listdir(f"{TEST_DATA_DIR}/{folder}")
    test_files = [x for x in test_files if 'df_mz' not in x if not x.startswith(".")]
    # mzXML and Thermo .raw files count as mzML (raw spectra with MS1), so they never enter an xlsx run
    if file_group == "xlsx":
        test_files = [x for x in test_files if not x.lower().endswith(MS1_FORMATS)]
    else:
        mzml = [x for x in test_files if x.lower().endswith(MS1_FORMATS)]
        # mzml alone falls back to the xlsx of a dataset without an MS1 file; with both, its xlsx test already runs it
        test_files = mzml if mzml or input_format == "both" else test_files
    if not test_files:
        pytest.skip(f"no test file for {test_dict['name']} {test_dict['args']}")
    scores_by_key = defaultdict(list)
    for filename in test_files:
        inference_params = {k: v for k,v in test_params.items() if 'posthoc' not in k if k not in ('test_dict', 'format')}
        posthoc_params = {k: v for k,v in test_params.items() if 'posthoc' in k}
        print(filename)
        print(inference_params|posthoc_params)
        # Seeded, so a score only moves with the code: unseeded, test-time augmentation alone moved milk by 0.04 between runs
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        start_time = time.time()
        preds_out = wrap_inference(f"{TEST_DATA_DIR}/{folder}/{filename}",**test_dict['args'],
                                **inference_params)
        end_time = time.time()  # End timing
        execution_time = end_time - start_time
        print(f"\nTest execution time: {execution_time:.2f} seconds")  # Print execution time
        preds_out = posthoc_process_df(preds_out,posthoc_params)
        loaded_gt = pd.read_csv(f"{TEST_DATA_DIR}/{folder}/df_mz_{test_dict['name']}.csv")
        col_name = filename.split(".")[0]
        rt_col_name = 'RT' if 'RT' in loaded_gt.columns else col_name+'_RT'
        eval_scores = evaluate_predictions(preds_out, loaded_gt[loaded_gt[col_name] > 0], rt_col_name, MASS_TOLERANCE, RT_TOLERANCE, verbose = verbose)
        print('True Positives',eval_scores[-4])
        print('False Positives',eval_scores[-3])
        print('Unevaluable',eval_scores[-1])
        print('False Negatives',eval_scores[-2])
        print('incorrect_preds',eval_scores[4])
        print('peaks_not_picked',eval_scores[-6])
        test_outputs.append(eval_scores)
        # .raw gets a format of its own, so its scores keep their own baseline in the results log
        file_format = 'raw' if filename.lower().endswith('.raw') else 'mzML' if filename.lower().endswith(MS1_FORMATS) else 'xlsx'
        print(f'file_score:{eval_scores[0]} ({file_format})')
        test_params['format'] = file_format
        result_collector.add_result(test_params, eval_scores[0], eval_scores)
        param_key = tuple(
            test_params[key] if key != 'test_dict' else test_params['test_dict']['name']
            for key in test_params
        )
        scores_by_key[param_key].append(eval_scores[0])
    # The baseline is a dataset's mean F1 over its files, so the regression check takes that mean (replicates differ by more than its 0.04 tolerance)
    for param_key, scores in scores_by_key.items():
        result_collector.check_performance(test_dict['name'], param_key, np.mean(scores), loaded_gt)
    print("Adding results to collector")  # Debug print
    if test_outputs:
        print(f'avg_score:{np.mean([x[0] for x in test_outputs])}')
        assert np.mean([x[0] for x in test_outputs]) > AVG_THRESHOLD


@pytest.mark.parametrize("batch_set", list(BATCH_SETS))
def test_candycrunch_batch(batch_set, result_collector, verbose):
    if result_collector.param_names is None:
        result_collector.param_names = {k: k for k in list(extra_param_dict.keys()) + ['format']}
    glycan_class, runs = BATCH_SETS[batch_set]
    if not runs or not all(os.path.exists(f"{TEST_DATA_DIR}/{folder}/{file}") for _, folder, file in runs):
        pytest.skip(f"{batch_set}: not every run has its mzML/mzXML")
    labels = [os.path.splitext(file)[0] for _, _, file in runs]
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    combined, outputs = wrap_inference_batch([f"{TEST_DATA_DIR}/{folder}/{file}" for _, folder, file in runs], glycan_class, intra_cat_thresh = 1.0,
                                             spectra = True)
    assert list(outputs) == labels
    scores, gts = defaultdict(list), {}
    for (name, folder, _), label in zip(runs, labels):
        df_out, spectra_out = outputs[label]
        gaps = (df_out['evidence'] == 'ms1_only').values
        # Spectra stay aligned with the rows, MS1-only gap rows included
        assert len(spectra_out) == len(df_out)
        assert all(s is None for s, g in zip(spectra_out, gaps) if g)
        # Gap rows share the MS2 rows' abundance scale, so they cannot dominate a file
        assert abs(df_out['rel_abundance'].sum() - 100) < 1e-6
        assert df_out.loc[gaps, 'rel_abundance'].sum() < 50
        gts[name] = gt = pd.read_csv(f"{TEST_DATA_DIR}/{folder}/df_mz_{name}.csv")
        eval_scores = evaluate_predictions(df_out[~gaps].copy(), gt[gt[label] > 0],
                                           'RT' if 'RT' in gt.columns else label + '_RT', MASS_TOLERANCE, RT_TOLERANCE,
                                           verbose = verbose)
        print(f'{label} batch F1 (rows with MS2 evidence): {eval_scores[0]:.3f}, MS1-only gap rows: {gaps.sum()}')
        # Report like the per-file tests, so batch scores reach the summary tables, the results log and the regression check
        result_collector.add_result({'test_dict': {'name': f'{name}_batch'}, 'supplement': True, 'experimental': True,
                                     'format': 'mzML'}, eval_scores[0], eval_scores)
        scores[name].append(eval_scores[0])
    for name, name_scores in scores.items():
        result_collector.check_performance(f'{name}_batch', (f'{name}_batch', True, True, 'mzML'), np.mean(name_scores), gts[name])
        assert np.mean(name_scores) > BATCH_F1_THRESHOLDS.get(name, AVG_THRESHOLD)
    # Feature table: one row per isomer group with per-file abundances and evidence
    assert {'top1_pred', 'm/z', 'RT', 'n_files_ms2', 'flag'}.issubset(combined.columns)
    # A glycan a file reports by its composition alone, with MS2, is a feature too
    compositions = list(combined['composition'])
    assert all(c in compositions for label in labels for c, top, evidence in zip(outputs[label][0]['composition'], outputs[label][0]['top1_pred'], outputs[label][0]['evidence'])
               if top is None and evidence == 'ms2' and isinstance(c, dict) and c)
    assert all(label in combined.columns and f'evidence_{label}' in combined.columns for label in labels)
    assert (combined['n_files_ms2'] > 0).all()
    # The file whose clock the feature RTs are on, which has no drift of its own
    reference = combined.attrs['rt_reference']
    assert reference in labels and reference not in combined.attrs['rt_drift'] if combined.attrs['rt_drift'] else reference is None


def test_reducing_end_check(capsys):
    # The example run (reduced PGM O-glycans) set to unreduced or 2-AB-labeled glycans: the reducing end check finds the reduced reducing end and
    # takes it over, so the run gives the glycans of the reduced run (without the check, almost none are predicted)
    example = str(BASE_DIR / 'candycrunch' / 'example_PGM_O-glycans.xlsx')
    outs = {m: wrap_inference(example, 'O', modification = m) for m in ['reduced', 'custom', '2AB']}
    assert capsys.readouterr().out.count("Overriding the reducing end to 'reduced'") == 2
    reduced = set(outs['reduced']['top1_pred'].dropna())
    assert len(reduced) >= 15 and all(len(set(outs[m]['top1_pred'].dropna()) & reduced) >= 0.8 * len(reduced) for m in ['custom', '2AB'])


def test_mode_override(capsys):
    # A run of the other ion mode than max_charge asks for: the checks and passes after the override run in the file's mode, so it warns once (it did for
    # every reducing end the check tried) and gives the same table; permethylated glycans asked for in positive mode on a negative run drop their default
    # Na+ (it raised that Na+ cannot carry the charge)
    example = str(BASE_DIR / 'candycrunch' / 'example_PGM_O-glycans.xlsx')
    overridden = wrap_inference(example, 'O', max_charge = 3, modification = '2AB')
    assert capsys.readouterr().out.count('Overriding to negative mode') == 1
    # (a list of one reducing end is that reducing end)
    assert overridden.equals(wrap_inference(example, 'O', modification = ['2AB']))
    wrap_inference(example, 'O', sample_prep = 'permethylated', max_charge = 3)
    assert RUN_ADDUCTS.get() == ()


def test_filter_out_is_airtight():
    # A residue the user ignores stays out of every route to a structure, also the no-prediction rescue and impute
    df = wrap_inference(str(BASE_DIR / 'candycrunch' / 'example_PGM_O-glycans.xlsx'), 'O', filter_out = {'HexA', 'Neu5Ac'})
    assert not any('Neu5Ac' in p[0] for preds in df['predictions'] for p in (preds or []))


def test_glycan_database(tmp_path):
    # The user's own glycan database: read in every notation from .txt, .csv (its named column) and .xlsx, an entry that is no glycan named, also by the CLI
    # before it runs. In place of glycowork's database, only its glycans are reported, the model's structures included; a structure the model does not
    # know is a row by its fragments (the example's H type 1 core 1 at 530.29 as Fuc(a1-4)), and a glycan it lacks is none (Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc)
    from candycrunch import cli
    from candycrunch.utils import read_glycan_database
    entries = ['Fuc(a1-4)Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)[GlcNAc(b1-6)]GalNAc', 'H5', "{'Hex': 5}", 'G00055MO', '# a comment', '']
    (tmp_path / 'mine.txt').write_text('\n'.join(entries))
    pd.DataFrame({'Glycan': entries[:3]}).to_csv(tmp_path / 'mine.csv', index = False)
    pd.DataFrame({'x': entries[:3]}).to_excel(tmp_path / 'mine.xlsx', index = False, header = False)
    expected = ['Fuc(a1-4)Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)[GlcNAc(b1-6)]GalNAc', {'Hex': 5}]
    assert read_glycan_database(tmp_path / 'mine.txt') == expected + ['Gal(b1-4)GlcNAc']
    assert read_glycan_database(str(tmp_path / 'mine.csv')) == read_glycan_database(str(tmp_path / 'mine.xlsx')) == expected
    with pytest.raises(ValueError, match = 'notaglycan'):
        read_glycan_database(['Gal(b1-4)GlcNAc', 'notaglycan'])
    example = str(BASE_DIR / 'candycrunch' / 'example_PGM_O-glycans.xlsx')
    with pytest.raises(SystemExit):
        cli.main(['--spectra_filepath', example, '--glycan_class', 'O', '--glycan_database', str(tmp_path / 'mine.txt'), 'notaglycan', '--output', str(tmp_path / 'out.csv')])
    assert not (tmp_path / 'out.csv').exists()
    df = wrap_inference(example, 'O', glycan_database = tmp_path / 'mine.txt')
    reported_as = listed_glycans(read_glycan_database(tmp_path / 'mine.txt'))[2]
    assert len(df) and all(reported_as(g) == [g] for g in df['top1_pred'])
    assert df.loc[np.abs(df.index.values - 530.29) < 0.01, 'top1_pred'].tolist() == ['Fuc(a1-4)Gal(b1-3)GalNAc']
    assert (np.abs(df.index.values - 733.39) < 0.01).any() and not (np.abs(df.index.values - 895.47) < 0.05).any()
    # Beside glycowork's database, the model's structure of the peak stands
    df = wrap_inference(example, 'O', glycan_database = tmp_path / 'mine.txt', database_mode = 'add')
    assert df.loc[np.abs(df.index.values - 530.29) < 0.01, 'top1_pred'].tolist() == ['Fuc(a1-2)Gal(b1-3)GalNAc'] and (np.abs(df.index.values - 895.47) < 0.05).any()


def test_cli_value_checks(tmp_path, capsys):
    from candycrunch import cli
    # values that leave no spectrum, crash, or report nothing end the run before it starts, saying what is wrong
    a, b = str(tmp_path / 'a.mzML'), str(tmp_path / 'b.mzML')
    for path in (a, b):
        open(path, 'w').close()
    for argv, message in ((['--rt_min', '30', '--rt_max', '10'], '--rt_min (30) has to be below --rt_max (10)'), (['--rt_max', '-1'], '--rt_min (0) has to be below'),
                          (['--rt_diff', '0'], '--rt_diff has to be above 0'), (['--top_n_isomers', '0'], '--top_n_isomers has to be at least 1')):
        with pytest.raises(SystemExit):
            cli.main(['--spectra_filepath', a, b, '--glycan_class', 'O', '--output', str(tmp_path / 'out.csv')] + argv)
        assert message in capsys.readouterr().err


def test_search_options_keep_the_checks(tmp_path):
    # Without imputation and database search a run only loses what those two add: domain_filter still runs, so a [M+HCO3]- three times stronger than its [M-H]- is
    # never listed at its own m/z, and its spectra count for the row of their glycan nearest in RT. That holds also where the model names none of them: spectra
    # without a structure kept (get_missing), the adduct of the fucosylated glycan reads as the formate adduct of the composition with a Hex for its Fuc
    example = str(BASE_DIR / 'candycrunch' / 'example_PGM_O-glycans.xlsx')
    off = {'supplement': False, 'experimental': False}
    with_search, without = wrap_inference(example, 'O'), wrap_inference(example, 'O', **off)
    assert 'adduct' in without.columns
    assert {stringify_dict(c) for c in without['composition']} <= {stringify_dict(c) for c in with_search['composition']}
    # (glucose oligomers are read as such only at their [M-H]-)
    single = without[(without['charge'] == -1) & ~without['top1_pred'].str.startswith('Glc(a1-4)Glc', na = False)]
    mz, rt = single['num_spectra'].idxmax(), single.loc[single['num_spectra'].idxmax(), 'RT']
    spectra = pd.read_excel(example)
    plain = spectra[(np.abs(spectra['m/z'] - mz) < 0.3) & (np.abs(spectra['RT'] - rt) < 1)]
    shift = mass_dict['HCO3-'] + PROTON_MASS
    adduct = plain.assign(**{'m/z': plain['m/z'] + shift, 'intensity': plain['intensity'] * 3, 'scan': plain['scan'] + 1000000})
    path = tmp_path / 'adduct.xlsx'
    pd.concat([spectra, adduct], ignore_index = True).sort_values('RT').to_excel(path, index = False)
    out = wrap_inference(str(path), 'O', **off)
    assert (np.abs(out.index.values - mz) < 0.1).any() and not (np.abs(out.index.values - mz - shift) < 0.1).any()
    kept, out = wrap_inference(example, 'O', get_missing = True, **off), wrap_inference(str(path), 'O', get_missing = True, **off)
    assert not (np.abs(out.index.values - mz - shift) < 0.1).any()
    # (each isomer within the minute gets the adduct spectra of its own peak; before, the first one in RT got all of them)
    at_peak = lambda df: df.loc[(np.abs(df.index.values - mz) < 0.1) & (np.abs(df['RT'].values - rt) < 0.1), 'num_spectra'].sum()
    assert at_peak(out) - at_peak(kept) == ((adduct['RT'] - rt).abs() < 0.5).sum()


def test_cli_end_to_end(tmp_path):
    # The packaged self-test run (GPST000029, O-glycans) through the CLI: one file with its spectra, SNFG drawings and a MIRAGE report, then a batch of two
    # copies with its feature table, a table per run, compositions as names, a report and a MIRAGE report
    from candycrunch import cli
    run = BASE_DIR / 'packaging' / 'self_test.mzML'
    cli.main(['--spectra_filepath', str(run), '--glycan_class', 'O', '--output', str(tmp_path / 'one.xlsx'), '--spectra', 'True', '--plot_glycans', 'True',
              '--mirage', str(tmp_path / 'one_mirage.xlsx')])
    one = pd.read_excel(tmp_path / 'one.xlsx')
    assert len(one) and {'m/z', 'top1_pred', 'peak_d', 'references'} <= set(one.columns) and 'xic' not in one.columns
    for name in ('a', 'b'):
        (tmp_path / f'{name}.mzML').write_bytes(run.read_bytes())
    cli.main(['--spectra_filepath', str(tmp_path / 'a.mzML'), str(tmp_path / 'b.mzML'), '--glycan_class', 'O', '--output', str(tmp_path / 'batch.csv'),
              '--report', str(tmp_path / 'report.xlsx'), '--mirage', str(tmp_path / 'batch_mirage.xlsx'), '--composition_format', 'names'])
    batch, run_a = pd.read_csv(tmp_path / 'batch.csv'), pd.read_csv(tmp_path / 'batch_a.csv')
    assert len(batch) and {'a', 'b', 'evidence_a', 'references'} <= set(batch.columns) and not batch['composition'].str.contains('{').any()
    # (the report takes the batch's spectra, which the tables written keep only with --spectra)
    assert len(run_a) and 'peak_d' not in run_a.columns
    for path, sheets in (('one_mirage.xlsx', ['About', 'GlycoPOST', 'Annotation']), ('batch_mirage.xlsx', ['About', 'GlycoPOST', 'Annotation', 'Quantification']),
                         ('report.xlsx', ['About', 'Glycans', 'Motifs', 'Samples', 'Peaks', 'Spectra'])):
        with pd.ExcelFile(tmp_path / path) as workbook:
            assert workbook.sheet_names == sheets, path


def test_onnx_model_matches_torch():
    # The built app runs the weights of model.py's CandyCrunch_CNN2 on ONNX Runtime: same logits as PyTorch, also for a norm scale below zero (which cannot
    # be folded into the convolution after it), and the same predictions for the example run
    pytest.importorskip('onnxruntime')
    from candycrunch.inference import CandyCrunchCNN, load_weights
    from candycrunch.model import CandyCrunch_CNN2
    weights = load_weights(BASE_DIR / 'candycrunch' / 'candycrunch.pt')
    rng = np.random.default_rng(0)
    mz = np.zeros((8, 2, 2048), np.float32)
    for row in mz:
        peaks = rng.choice(2048, 40, replace = False)
        row[:, peaks] = rng.random((2, 40))
    inputs = (mz, rng.random((8, len(comp_vector_order))).astype(np.float32), rng.integers(0, 3, 8), rng.random((8, 1)).astype(np.float32), *rng.integers(0, 3, (4, 8)))
    for state in (weights, {**weights, 'res_block.4.ln2.weight': -weights['res_block.4.ln2.weight']}):
        model = CandyCrunch_CNN2(2048, num_classes = len(glycans), input_precursor_dim = len(comp_vector_order), **MODEL_KWARGS)
        model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
        with torch.inference_mode():
            logits = model.eval()(*[torch.from_numpy(x if x.ndim > 1 else x[:, None]) for x in inputs]).numpy()
        assert np.abs(CandyCrunchCNN(state)(*inputs) - logits).max() < 1e-3
    # Against PyTorch explicitly: the default model is the ONNX one where there is no GPU
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    example = str(BASE_DIR / 'candycrunch' / 'example_PGM_O-glycans.xlsx')
    onnx, default = wrap_inference(example, 'O', model = CandyCrunchCNN(weights)), wrap_inference(example, 'O', model = model.to('cuda:0' if torch.cuda.is_available() else 'cpu'))
    assert onnx.index.equals(default.index) and onnx['top1_pred'].equals(default['top1_pred'])


def test_fill_transitions_custom_label():
    # Add glycans in a run of a custom label or a free reducing end (modification 'custom', as the app stores unreduced runs) quantifies as wrap_inference does,
    # the label by mass_tag alone: a label of the alditol's 2.01565 Da finds the reduced glycan 'reduced' finds, also as the first of several reducing ends
    run = str(BASE_DIR / 'packaging' / 'self_test.mzML')
    df, spectra = wrap_inference(run, 'O', spectra = True)
    keep = (df['top1_pred'] != 'Fuc(a1-2)Gal(b1-3)[GlcNAc(b1-6)]GalNAc').values
    tables, entries = {'run': (df[keep], [s for s, k in zip(spectra, keep) if k])}, [{'glycan': 'Fuc(a1-2)Gal(b1-3)[GlcNAc(b1-6)]GalNAc', 'RT': 27.6}]
    added = [fill_transitions(tables, entries, [run], modification = m, mass_tag = t)[0]['run'][0].iloc[keep.sum():]
             for m, t in (('reduced', None), ('custom', 2.01565), (['custom', 'reduced'], 2.01565))]
    assert len(added[0]) == 1 and all(list(a.index) == list(added[0].index) and np.allclose(a['abundance'], added[0]['abundance']) for a in added)


def test_xic_quantification():
    # Two isomers 0.6 min apart (4:1) and a doubly charged ion, with isotope envelopes, on a 5 s MS1 cycle: each gets its own peak area
    rts, sigma, envelope = np.arange(0, 20, 0.08), 0.08, np.array([0.6, 0.3, 0.08, 0.02])
    peaks = [(600.2, 1, 8.0, 4e5), (600.2, 1, 8.6, 1e5), (850.3, 2, 12.0, 2e5)]
    scans = [sorted((mz + i * 1.003355 / z, h * p * np.exp(-0.5 * ((rt - apex) / sigma) ** 2)) for mz, z, apex, h in peaks for i, p in enumerate(envelope)) for rt in rts]
    ms1 = (rts, np.array([m for scan in scans for m, _ in scan], dtype = np.float32), np.array([i for scan in scans for _, i in scan], dtype = np.float32),
           np.arange(len(rts) + 1, dtype = np.int64) * len(scans[0]))
    areas = extract_xic_areas(ms1, [p[0] for p in peaks], [8.05, 8.55, 12.1], charges = [p[1] for p in peaks], weights = [4, 1, 2])
    truth = np.array([p[3] for p in peaks]) * sigma * np.sqrt(2 * np.pi)
    assert np.allclose(areas, truth, rtol = 0.05)
    # The record of each integration (what the app shows) gives its area back, on its own peak, and asking for it changes no area
    details = []
    assert np.array_equal(extract_xic_areas(ms1, [p[0] for p in peaks], [8.05, 8.55, 12.1], charges = [p[1] for p in peaks], weights = [4, 1, 2], details = details), areas)
    assert np.allclose([(d['area'] + sum(o['area'] for o in d['others'])) * d['scale'] for d in details], areas)
    assert [round(float(d['times'][d['apex']]), 1) for d in details] == [8.0, 8.6, 12.0] and all(d['left'] < d['apex'] < d['right'] for d in details)
    # A flat-topped peak (an overloaded column) with ripple of a few percent is integrated from flank to flank, and a clear valley still splits it from its isomer
    flat = 1e6 * (1 + 0.05 * np.cos(rts * 2 * np.pi / 0.32)) * np.minimum(np.exp(-0.5 * ((rts - 10) / 0.25) ** 2) * 4, 1) + 5e5 * np.exp(-0.5 * ((rts - 12) / 0.1) ** 2)
    ms1 = (rts, np.full(len(rts), 700.2, dtype = np.float32), flat.astype(np.float32), np.arange(len(rts) + 1, dtype = np.int64))
    assert np.allclose(extract_xic_areas(ms1, [700.2, 700.2], [10.0, 12.0], isotopes = 0), [flat[rts < 11].sum() * 0.08, flat[rts > 11].sum() * 0.08], rtol = 0.05)
    # A structure without an elemental formula of its own (floating parts) is weighed by its composition's, as its isomer with one is, not by the isotope share of a
    # side product that sums its monoisotopic peak alone
    known, floating = [f'{p}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc' for p in ('Neu5Ac(a2-3)', '{Neu5Ac(a2-3/6)}')]
    details = []
    extract_xic_areas(ms1, [966.35, 965.858, 966.35], [10.0] * 3, charges = [2] * 3, isotopes = [3, 0, 3], glycans = [None, known, floating], mz_calibration = (0.0, 0.003), details = details)
    whole = isotope_distribution(get_formula(get_comp(known)), 4).sum()
    assert np.allclose([d['scale'] for d in details], [1 / whole, 1 / isotope_distribution(get_formula(get_comp(known)), 1).sum(), 1 / whole], rtol = 1e-3)


def test_xic_pulled_mass():
    # In a full orbitrap trap a strong ion's M and M+1 pull each other together, M by 12 ppm at the top of its peak: the area holds the top too
    rts = np.arange(0, 20, 0.02)
    peak = np.exp(-0.5 * ((rts - 10) / 0.1) ** 2)
    area = lambda mzs, ints: extract_xic_areas((rts, np.column_stack(mzs).ravel(), np.column_stack(ints).ravel(), np.arange(len(rts) + 1, dtype = np.int64) * len(mzs)),
                                               [900.4], [10.05], isotopes = 1, mz_calibration = (0.0, 0.003))[0] / (0.1 * np.sqrt(2 * np.pi))
    flat = np.ones(len(rts))
    pulled = [900.4 * (1 + 1.2e-5 * peak), (900.4 + ISOTOPE_SPACING) * (1 - 6e-6 * peak)]
    assert np.isclose(area(pulled, [6e5 * peak, 4e5 * peak]), 1e6, rtol = 0.02)
    # An ion 12 ppm above a weak glycan is none of its signal, neither where the scan holds far stronger ions nor where it has no M+1 of its own there
    weak = [900.4 * flat, 900.4 * (1 + 1.2e-5) * flat, (900.4 + ISOTOPE_SPACING) * flat, (900.4 + ISOTOPE_SPACING) * (1 + 1.2e-5) * flat, 1500.0 * flat]
    assert np.isclose(area(weak, [6e3 * peak, 6e4 * peak, 4e3 * peak, 4e4 * peak, 1e6 * flat]), 1e4, rtol = 0.02)
    assert np.isclose(area(weak[:3], [6e3 * peak, 6e4 * peak, 4e3 * peak]), 1e4, rtol = 0.02)
    # The envelope at the apex holds the pulled M as well, and a weak glycan's nothing of its neighbor
    dotp = lambda mzs, ints: envelope_dotp((rts, np.column_stack(mzs).ravel(), np.column_stack(ints).ravel(), np.arange(len(rts) + 1, dtype = np.int64) * len(mzs)), 900.4, 1, 10.0, [0.6, 0.4])
    assert dotp(pulled, [6e5 * peak, 4e5 * peak]) > 0.99 and dotp(weak, [6e3 * peak, 6e4 * peak, 4e3 * peak, 4e4 * peak, 1e6 * flat]) > 0.99


def test_transfer_features():
    # Match between runs: accurate survey scans every 0.02 min holding sialyl-T at 12 min and T at 8 min with their isotope envelopes
    # on a noise floor. Each is found near its predicted RT with its whole envelope's area, not where the prediction is 0.2 min off (apex_tolerance 0.15), a
    # composition the run lacks is not found, and no m/z-shifted decoy passes
    ion = lambda comp: composition_to_mass(comp, modification = 'reduced') - PROTON_MASS
    glycans = [({'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}, 12.0, 2e6), ({'Hex': 1, 'HexNAc': 1}, 8.0, 1e6), ({'Hex': 2, 'HexNAc': 2}, 10.0, 0.0)]
    rng, rts, scans = np.random.default_rng(0), np.arange(0, 20, 0.02), []
    for t in rts:
        scan = list(zip(rng.uniform(300, 1200, 40), rng.uniform(100, 500, 40)))
        for comp, apex, height in glycans[:2]:
            envelope = isotope_distribution(get_formula(comp), 4)
            scan += [(ion(comp) + k * ISOTOPE_SPACING, height * p / envelope.max() * np.exp(-0.5 * ((t - apex) / 0.06) ** 2)) for k, p in enumerate(envelope)]
        scans.append(sorted(scan))
    ms1 = (rts, np.array([m for s in scans for m, _ in s]), np.array([x for s in scans for _, x in s]), np.cumsum([0] + [len(s) for s in scans]).astype(np.int64))
    mzs, formulas = [ion(c) for c, _, _ in glycans], [get_formula(c) for c, _, _ in glycans]
    hit = transfer_features(ms1, mzs, [12.05, 7.92, 10.0], [1, 1, 1], formulas, mz_calibration = (0.0, 0.003), decoys = 5)
    truth = [h * isotope_distribution(f, 4).sum() / isotope_distribution(f, 4).max() * 0.06 * np.sqrt(2 * np.pi) for (_, _, h), f in zip(glycans[:2], formulas)]
    assert list(hit['accepted']) == [True, True, False] and np.allclose(hit['apex'][:2], [12.0, 8.0], atol = 0.02) and hit['decoy_rate'] == 0
    assert np.allclose(hit['area'][:2], truth, rtol = 0.02) and hit['area'][2] == 0 and (hit['dotp'][:2] > 0.99).all()
    assert list(transfer_features(ms1, mzs[:2], [12.2, 8.0], [1, 1], formulas[:2], mz_calibration = (0.0, 0.003))['accepted']) == [False, True]


def test_mass_dic_of_other_settings(monkeypatch):
    # A mass_dic given holds the masses of the settings given: runs whose spectra show permethylated glycans instead of underivatized ones make their own
    glycan = 'Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    mz = composition_to_mass(glycan_to_composition(glycan), sample_prep = 'permethylated') + mass_dict['Na+']
    loaded = pd.DataFrame({'m/z': [mz] * 3, 'peak_d': [{316.137: 100.0, 463.215: 80.0, 690.342: 60.0, 894.442: 90.0}] * 3, 'RT': [20.0, 20.05, 20.1], 'precursor_charge': 1.0, 'intensity': [1e5, 3e5, 1e5]})
    loaded.attrs.update(detected_mode = 'positive', detected_ms1_trap = 'orbitrap', detected_trap = 'orbitrap')
    taken, augment = [], candycrunch.prediction.augment_predictions
    monkeypatch.setattr(candycrunch.prediction, 'augment_predictions', lambda *args, **kwargs: taken.append(args[11]) or augment(*args, **kwargs))
    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', lambda path, extract_ms1 = False: loaded.copy())
    monkeypatch.setattr(candycrunch.prediction, 'spectra_sample_prep', lambda *args: 'permethylated')
    monkeypatch.setattr(candycrunch.prediction, 'check_reducing_end', lambda *args, **kwargs: None)
    settings = dict(modification = 'custom', max_charge = 2, trap = 'orbitrap', model = lambda inputs: [[(glycan, 0.9)] for _ in range(len(inputs))])
    given = {composition_to_mass(glycan_to_composition(glycan)): [glycan]}
    df = wrap_inference('a.mzML', 'N', mass_dic = given, **settings)
    features = wrap_inference_batch(['a.mzML', 'b.mzML'], 'N', 1.0, mass_dic = given, **settings)[0]
    assert df.attrs['overrides'] == features.attrs['overrides'] == {'sample_prep': 'permethylated'} and len(taken) == 3 and not any(m is given for m in taken)


def test_transitions_without_ms2(tmp_path, capsys):
    # A run of survey scans only (GPST000029's, as a full-MS profiling run gives them) has no glycan peaks of its own, so it is the rows of its transition
    # list, integrated as the run with its MS2 spectra integrates them, in the columns of any other run's results; Add glycans (fill_transitions) gives its
    # empty results the same rows, and a batch of such runs makes them its features
    text = (BASE_DIR / 'packaging' / 'self_test.mzML').read_text(encoding = 'utf-8')
    blocks = re.findall(r'<spectrum .*?</spectrum>', text, re.S)
    path = tmp_path / 'survey.mzML'
    path.write_text(text[:text.index(blocks[0])] + ''.join(b for b in blocks if re.search(r'accession="MS:1000511"[^>]*value="1"', b)) +
                    text[text.index(blocks[-1]) + len(blocks[-1]):], encoding = 'utf-8')
    entries = [{'glycan': 'Fuc(a1-2)Gal(b1-3)GalNAc', 'RT': 26.72}, {'glycan': 'Fuc(a1-2)Gal(b1-3)[GlcNAc(b1-6)]GalNAc', 'RT': 27.6}]
    df, spectra = wrap_inference(str(path), 'O', transitions = entries, spectra = True)
    assert 'with a transition list' not in capsys.readouterr().out
    assert list(df['top1_pred']) == [e['glycan'] for e in entries] and spectra == [None, None] and np.isclose(df['rel_abundance'].sum(), 100)
    # (the run with its MS2 spectra integrates them to 42,096 and 11,184)
    assert np.allclose(df['abundance'], [42096, 11184], rtol = 0.01) and 'peak_d' not in df.columns and {'notes', 'xic', 'confidence_terms'} <= set(df.columns)
    empty, none = wrap_inference(str(path), 'O', spectra = True)
    assert 'quantified from its survey scans with a transition list' in capsys.readouterr().out
    (tmp_path / 'empty.mgf').write_text('')
    assert wrap_inference(str(tmp_path / 'empty.mgf'), 'O').empty and 'transition list' not in capsys.readouterr().out
    assert empty.empty and none == [] and list(empty.columns) == list(df.columns)
    filled = fill_transitions({'survey': (empty, none)}, entries, [str(path)])[0]['survey'][0]
    assert list(filled.index) == list(df.index) and np.allclose(filled['rel_abundance'], df['rel_abundance'])
    # a batch of such runs is the features of its transition list
    (tmp_path / 'other.mzML').write_bytes(path.read_bytes())
    features, tables = wrap_inference_batch([str(path), str(tmp_path / 'other.mzML')], 'O', 1.0, transitions = entries)
    assert sorted(features['top1_pred']) == sorted(df['top1_pred']) and (features[['evidence_survey', 'evidence_other']] == 'ms1_only').all().all()
    assert np.allclose(features.set_index('top1_pred').loc[df['top1_pred'], 'other'], df['rel_abundance']) and list(tables['survey'].index) == list(df.index)
    # each run with its own file when a file left out (truncated) renames runs whose files share a name, and with the run's anion when glycans are added
    for folder in ('A', 'B'):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / 'survey.mzML').write_bytes(path.read_bytes())
    (tmp_path / 'cut.mzML').write_bytes(path.read_bytes()[:5000])
    features, tables = wrap_inference_batch([str(tmp_path / x) for x in ('cut.mzML', 'A/survey.mzML', 'B/survey.mzML')], 'O', 1.0, transitions = entries)
    assert len(tables) == 2 and all(list(table['top1_pred']) == list(df['top1_pred']) for table in tables.values())
    # (and such a batch without its transition list, to which Add glycans… adds them)
    files = [str(tmp_path / x) for x in ('A/survey.mzML', 'B/survey.mzML')]
    features, tables = wrap_inference_batch(files, 'O', 1.0, spectra = True)
    assert features.empty and all(list(table.columns) == list(df.columns) for table, _ in tables.values())
    tables, features, _ = fill_transitions(tables, entries, files, features = features)
    assert sorted(features['top1_pred']) == sorted(df['top1_pred']) and all(len(table) == 2 for table, _ in tables.values())
    acetate = wrap_inference(str(path), 'O', transitions = entries, run_anion = 'Acetate')
    added = fill_transitions({'survey': wrap_inference(str(path), 'O', transitions = entries[:1], run_anion = 'Acetate', spectra = True)}, entries[1:], [str(path)])[0]['survey'][0]
    assert np.allclose(added['abundance'], acetate['abundance'])
    # a run whose MS2 spectra give no glycan peak (its first one alone) is the rows of its transition list too, in the same columns and with the settings its checks overrode
    first = next(b for b in blocks if not re.search(r'accession="MS:1000511"[^>]*value="1"', b))
    (tmp_path / 'one.mzML').write_text(text[:text.index(blocks[0])] + ''.join(b for b in blocks if b is first or re.search(r'accession="MS:1000511"[^>]*value="1"', b)) +
                                       text[text.index(blocks[-1]) + len(blocks[-1]):], encoding = 'utf-8')
    capsys.readouterr()
    one = wrap_inference(str(tmp_path / 'one.mzML'), 'O', transitions = entries, spectra = True)[0]
    assert 'gave a glycan peak' in capsys.readouterr().out and list(one['top1_pred']) == list(df['top1_pred']) and list(one.columns) == list(df.columns) and one.attrs['overrides'] == {}


def test_isomer_groups_follow_ms1_peaks():
    # Four runs that resolve four isomer peaks within the RT tolerance, each fragmented on one of the first two: two groups, not one of both peaks
    tops = np.array([11.80, 12.10, 12.50, 12.90])
    peak = lambda k, shift = 0.0: (tops[k] + shift, np.delete(tops, k) + shift)
    rows = lambda rts, peaks: pd.DataFrame({'mass_label': 759.285, 'condition_label': list('abcd')[:len(rts)], 'RT': rts, 'rel_abundance': 1e6, 'predictions': [[('X', 0.9)]] * len(rts),
                                            'ms1_peaks': peaks})
    groups = lambda df: sorted(''.join(x) for _, x in assign_categories(df, 1.0).groupby('category_label')['condition_label'])
    rts = [11.91, 12.07, 11.80, 12.12]
    assert groups(rows(rts, [peak(0), peak(1), peak(0), peak(1)])) == ['ac', 'bd']
    # (without accurate survey scans, by RT alone)
    assert groups(rows(rts, [None] * 4)) == ['abcd'] and groups(rows(rts, None).drop(columns = 'ms1_peaks')) == ['abcd']
    # One peak stays one group where the clocks of the runs are 0.1 min apart, and where no other run shows a second peak
    assert groups(rows([11.80, 11.90, 11.75, 11.85], [peak(0), peak(0, 0.1), peak(0, -0.05), peak(0, 0.05)])) == ['abcd']
    assert groups(rows([11.80, 12.10], [(11.80, np.zeros(0)), (12.10, np.zeros(0))])) == ['ab']
    # Runs that show one of the two peaks only join the group of that peak, as the peaks are known from the runs that resolve them
    alone = [(11.80, np.zeros(0)), (12.10, np.zeros(0))]
    assert groups(rows([11.80, 12.10, 11.80, 12.10], [peak(0), peak(1), *alone])) == ['ac', 'bd'] and groups(rows([11.80, 12.10, 11.80, 12.10], [*alone, peak(0), peak(1)])) == ['ac', 'bd']
    # A run whose peak lies between the two joins one of the groups and does not bring them together
    assert sorted(len(x) for x in groups(rows([11.80, 11.95, 12.10], [peak(0), (11.95, np.zeros(0)), peak(1)]))) == [1, 2]
    # What some runs show holds for the others if a fifth of all runs there resolve both peaks: 3 of 12 part the rest, 2 of 12 only themselves
    for n in (2, 3):
        peaks = [(11.80, np.array([12.0])), *[(12.00, np.array([11.8]))] * (n - 1), *[(11.80, np.zeros(0)), (12.00, np.zeros(0))] * 6][:12]
        apart = rows_apart(peaks, list('abcdefghijkl'))
        assert apart[0, 1] and bool(apart[10, 11]) == (n == 3)


def test_isomer_groups_put_glycans_before_side_products():
    # Four runs of one glycan, two of them with a side product of it nearer the middle and read as another isomer: the glycan stays one group
    rows = pd.DataFrame({'mass_label': 675.195, 'condition_label': list('abcdcd'), 'RT': [22.30, 22.32, 22.40, 22.42, 22.36, 22.36], 'rel_abundance': [1e5] * 4 + [1.2e4] * 2,
                         'predictions': [[('X', 1.0)]] * 4 + [[('Y', 0.9)]] * 2, 're_offset': [0.0] * 4 + [-2.016] * 2})
    groups = lambda df: sorted(''.join(x) for _, x in assign_categories(df, 1.0).query('re_offset == 0').groupby('category_label')['condition_label'])
    assert groups(rows) == ['abcd'] and groups(rows[:4]) == ['abcd']
    # (in runs that show the glycan only as its side product, that one stands for the run)
    assert assign_categories(rows.iloc[[0, 1, 4, 5]], 1.0)['category_label'].nunique() == 1


def test_fit_rt_drift_to_peaks():
    # 12 masses of two isomers 0.4-1.2 min apart, the later one the larger: a run 0.5 min early, also from a wrong start, against one run or several that show half of the masses each
    masses, early = np.repeat(np.arange(12) * 50.0 + 700, 2), np.linspace(8, 30, 12)
    rts, shares, acidic = np.c_[early, early + np.tile([0.4, 0.8, 1.2], 4)].ravel(), np.tile([0.2, 0.8], 12), np.repeat(np.tile([0.0, 1.0], 6), 2)
    reference, wrong = (masses, rts, shares), (-0.9, 0.0, 0.0, 8.0, 31.0, 1.0, 0.4)
    shift = lambda model: candycrunch.utils.rt_drift(model, np.array([10.0, 25.0]), np.zeros(2))
    for start in (None, wrong):
        assert np.allclose(shift(fit_rt_drift_to_peaks((masses, rts - 0.5, shares, acidic), [reference], start)), 0.5, atol = 0.03)
        # (no drift is found as such, so it takes the place of a wrong start)
        assert np.allclose(shift(fit_rt_drift_to_peaks((masses, rts, shares, acidic), [reference], start)), 0, atol = 0.03)
    halves = [tuple(x[:12] for x in reference), tuple(x[12:] for x in reference)]
    assert np.allclose(shift(fit_rt_drift_to_peaks((masses, rts - 0.5, shares, acidic), halves, wrong)), 0.5, atol = 0.03)
    # A drift that grows with retention time
    assert np.allclose(shift(fit_rt_drift_to_peaks((masses, rts - 0.3 - 0.02 * rts, shares, acidic), [reference])), [0.5, 0.8], atol = 0.05)
    # The start stays with fewer than five shared masses, and where the peaks agree under no drift
    assert fit_rt_drift_to_peaks(tuple(x[:8] for x in (masses, rts - 0.5, shares, acidic)), [reference], wrong) == wrong
    assert fit_rt_drift_to_peaks((masses, np.random.default_rng(0).uniform(8, 30, 24), shares, acidic), [reference]) is None


def test_transition_list(tmp_path, monkeypatch):
    # A Skyline-style list reads by its column names; a glycan alone, an m/z with its charge, and RT windows
    path = tmp_path / 'transitions.csv'
    path.write_text('Precursor Name,Composition,Precursor m/z,Precursor Charge,Explicit Retention Time,Explicit Retention Time Window\n'
                    'sialyl-T,H1N1A1,,,12.0,\nT,Hex1HexNAc1,,,8.0,0.5\ncore 2,H2N2,,,15.0,\nshifted,,676.25,1,12.0,\n')
    entries = candycrunch.utils.read_transition_list(str(path))
    assert [e['name'] for e in entries] == ['sialyl-T', 'T', 'core 2', 'shifted'] and [e['rt_window'] for e in entries] == [1.0, 0.5, 1.0, 1.0]
    assert entries[0]['glycan'] == {'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1} and entries[3]['glycan'] is None
    with pytest.raises(ValueError, match = 'core 2'):
        candycrunch.utils.read_transition_list([{'name': 'T', 'glycan': 'H1N1', 'rt': 8.0}, {'name': 'core 2', 'glycan': 'H2N2', 'rt': None}])
    # Accurate survey scans (one every 0.02 min) holding sialyl-T at 12 min and T at 8 min, each with its isotope envelope, on a noise floor
    ion = lambda comp: composition_to_mass(comp, modification = 'reduced') - PROTON_MASS
    glycans = [({'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}, 12.0, 2e6), ({'Hex': 1, 'HexNAc': 1}, 8.0, 1e6)]
    rng, rts, scans = np.random.default_rng(0), np.arange(0, 20, 0.02), []
    for t in rts:
        scan = list(zip(rng.uniform(300, 1200, 40), rng.uniform(100, 500, 40)))
        for comp, apex, height in glycans:
            envelope = isotope_distribution(get_formula(comp), 4)
            scan += [(ion(comp) + k * ISOTOPE_SPACING, height * p / envelope.max() * np.exp(-0.5 * ((t - apex) / 0.06) ** 2)) for k, p in enumerate(envelope)]
        scans.append(sorted(scan))
    ms1 = (rts, np.array([m for s in scans for m, _ in s]), np.array([x for s in scans for _, x in s]), np.cumsum([0] + [len(s) for s in scans]).astype(np.int64))
    entries[3]['mz'] = ion(glycans[0][0]) + ISOTOPE_SPACING
    # The run reports T; sialyl-T is quantified as a row of its own, core 2 has no peak, and the m/z on sialyl-T's 13C peak (a lighter ion's isotope) none
    df_out = pd.DataFrame({'m/z': [ion(glycans[1][0])], 'composition': [glycans[1][0]], 'charge': [-1], 'RT': [8.0]}).set_index('m/z')
    rows, reported, missed = quantify_transitions(df_out, entries, ms1, 'negative', accurate_ms1 = True, mz_calibration = (0.0, 0.003))
    assert reported == ['T'] and missed == ['core 2', 'shifted'] and len(rows) == 1
    row = rows.iloc[0]
    assert abs(rows.index[0] - ion(glycans[0][0])) < 1e-6 and row['charge'] == -1 and abs(row['RT'] - 12.0) <= 0.02 and row['num_spectra'] == 0
    assert row['notes'] == f'{TRANSITION_NOTE} (sialyl-T)' and np.isclose(row['rel_abundance'], 2e6 / isotope_distribution(get_formula(glycans[0][0]), 4).max()
                                                                         * isotope_distribution(get_formula(glycans[0][0]), 4).sum() * 0.06 * np.sqrt(2 * np.pi), rtol = 0.1)
    # After the run (fill_transitions): the run's file read again for its survey scans, sialyl-T added on the scale of the run's MS1 integrations (T's 5e6 is
    # 100%; its area as above but for the m/z window, which is the run's calibration here), the glycans still summing to 100%, and in the feature table the empty cell of sialyl-T's feature 0.4 min off filled
    spectra_file = pd.DataFrame({'RT': [8.0], 'm/z': [ion(glycans[1][0])]})
    spectra_file.attrs = {'ms1': ms1, 'detected_ms1_trap': 'orbitrap'}
    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', lambda path, extract_ms1 = False: spectra_file.copy())
    table = df_out.assign(rel_abundance = 100.0, num_spectra = 4, notes = '', xic = [[{'area': 5e6, 'others': [], 'scale': 1.0}]])
    features = pd.DataFrame({'top1_pred': [None, None], 'm/z': [ion(glycans[1][0]), ion(glycans[0][0])], 'RT': [8.0, 12.4], 'charge': [-1, -1],
                             'composition': [glycans[1][0], glycans[0][0]], 'run': [100.0, np.nan], 'evidence_run': ['ms2', None]})
    tables, features, messages = fill_transitions({'run': (table, [{204.09: 1.0}])}, entries[:3], ['run.mzML'], features = features)
    filled, spectra = tables['run']
    assert len(filled) == 2 and spectra == [{204.09: 1.0}, None] and filled['notes'].iloc[1] == f'{TRANSITION_NOTE} (sialyl-T)' and np.isclose(filled['rel_abundance'].sum(), 100)
    assert np.isclose(filled['rel_abundance'].iloc[1] / filled['rel_abundance'].iloc[0], row['rel_abundance'] / 5e6, rtol = 1e-3)
    assert np.allclose(features['run'], filled['rel_abundance']) and list(features['evidence_run']) == ['ms2', 'ms1_only'] and len(features) == 2
    assert messages == ['run: 1 quantified from the survey scans, 1 reported already; no peak within its window: core 2.']
    # A batch's feature RTs are on its reference clock, which this run's RTs trail by 2 min: sialyl-T at 12.0 fills the feature at 14.4 there, or, where the
    # table has none, is a feature of its own at 14.0; the table keeps its drifts
    drift = {'run': (2.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0)}
    for kept in (2, 1):
        drifted = pd.DataFrame({'top1_pred': [None, None], 'm/z': [ion(glycans[1][0]), ion(glycans[0][0])], 'RT': [10.0, 14.4], 'charge': [-1, -1],
                                'composition': [glycans[1][0], glycans[0][0]], 'run': [100.0, np.nan], 'evidence_run': ['ms2', None]}).iloc[:kept]
        drifted.attrs['rt_drift'] = drift
        features = fill_transitions({'run': (table.assign(top1_pred = None, GlyTouCan_ID = ''), [{204.09: 1.0}])}, entries[:3], ['run.mzML'], features = drifted)[1]
        assert len(features) == 2 and features['run'].notna().all() and features.attrs['rt_drift'] == drift
        assert abs(features['RT'].iloc[1] - (14.4 if kept == 2 else 14.0)) <= 0.02
    # Two isomers of one composition listed without names (so of one name), 0.6 min apart, which the run elutes 0.35 min later, nearer the second's list RT:
    # each is a row of its own entry and a feature of its own
    twin, scans = {'Hex': 5, 'HexNAc': 4}, []
    envelope = isotope_distribution(get_formula(twin), 4)
    for t in rts:
        height = 1e6 * np.exp(-0.5 * ((t - 10.35) / 0.06) ** 2) + 2e6 * np.exp(-0.5 * ((t - 10.95) / 0.06) ** 2)
        scans.append(sorted(list(zip(rng.uniform(300, 1200, 40), rng.uniform(100, 500, 40))) + [(ion(twin) + k * ISOTOPE_SPACING, height * p / envelope.max()) for k, p in enumerate(envelope)]))
    spectra_file.attrs['ms1'] = (rts, np.array([m for s in scans for m, _ in s]), np.array([x for s in scans for _, x in s]), np.cumsum([0] + [len(s) for s in scans]).astype(np.int64))
    pair = candycrunch.utils.read_transition_list([{'glycan': 'H5N4', 'RT': 10.0}, {'glycan': 'H5N4', 'RT': 10.6}])
    rows = quantify_transitions(df_out, pair, spectra_file.attrs['ms1'], 'negative', accurate_ms1 = True, mz_calibration = (0.0, 0.003))[0]
    assert np.allclose(rows['RT'], [10.34, 10.94], atol = 0.02) and rows.attrs['entries'] == [0, 1]
    single = pd.DataFrame({'top1_pred': [None], 'm/z': [ion(glycans[1][0])], 'RT': [8.0], 'charge': [-1], 'composition': [glycans[1][0]], 'run': [100.0], 'evidence_run': ['ms2']})
    features = fill_transitions({'run': (table.assign(top1_pred = None, GlyTouCan_ID = ''), [{204.09: 1.0}])}, pair, ['run.mzML'], features = single)[1]
    assert len(features) == 3 and np.allclose(sorted(features['RT'].iloc[1:]), [10.34, 10.94], atol = 0.02) and features['run'].notna().all()


def test_fill_transitions_without_survey_scans(tmp_path):
    # Results of a run without survey scans (an .mgf: no abundances, empty MS1 integrations) gain nothing, and the message says why
    path = tmp_path / 'list.csv'
    path.write_text('Molecule Name,Explicit Retention Time\nH1N1A1,12.0\n')
    table = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc'], 'composition': [{'Hex': 1, 'HexNAc': 1}], 'charge': [-1], 'RT': [8.0], 'num_spectra': [1], 'xic': [[]]}, index = pd.Index([384.15], name = 'm/z'))
    tables, features, messages = fill_transitions({'run': (table, [{204.09: 1.0}])}, str(path), ['run.mgf'])
    assert tables['run'][0] is table and features is None and messages[0].endswith('so nothing was added.')


def test_quantification_synthetic(result_collector):
    # Peaks of known area injected into the survey scans of packaging/self_test.mzML (GPST000029, ion-trap MS1, RT 25-29.5 min), over its real background:
    # per seed 20 single peaks, 6 isomer pairs 0.25-1 min apart and 6 doubly charged glycans with 20-60% of their signal as [M-H]-, each with a tailing peak,
    # its isotope envelope (merged pairwise for z = 2, as in an ion trap), m/z jitter and intensity noise, quantified as finalise_predictions does. The score
    # is the share of peaks within 20% of their injected area (isotopes M..M+3, as measured), tracked like F1
    if result_collector.param_names is None:
        result_collector.param_names = {k: k for k in list(extra_param_dict.keys()) + ['format']}
    rts, mzs, ints, offsets = load_spectra_filepath(str(BASE_DIR / 'packaging' / 'self_test.mzML'), extract_ms1 = True).attrs['ms1']
    base = np.median([ints[offsets[i]:offsets[i + 1]].max() for i in range(len(rts))])
    tol, designs, errors = 300 * MZ_REF / 1e6, [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        # (neutral mass, charge, share of the singly charged ion, apex, area, sigma, tau)
        design = [(rng.uniform(500, 1800), 1, 1.0, rng.uniform(25.5, 29), base * 10 ** rng.uniform(-2.5, 0.5), rng.uniform(0.06, 0.15), rng.uniform(0, 0.15)) for _ in range(20)]
        for _ in range(6):
            m, apex, area = rng.uniform(500, 1800), rng.uniform(25.5, 28), base * 10 ** rng.uniform(-2, 0.5)
            design += [(m, 1, 1.0, apex, area, 0.08, 0.08), (m, 1, 1.0, apex + rng.uniform(0.25, 1.0), area * rng.uniform(0.15, 1), 0.08, 0.08)]
        design += [(rng.uniform(1200, 2800), 2, rng.uniform(0.2, 0.6), rng.uniform(25.5, 29), base * 10 ** rng.uniform(-2, 0.5), rng.uniform(0.06, 0.15), rng.uniform(0, 0.15)) for _ in range(6)]
        design = pd.DataFrame(design, columns = ['mass', 'charge', 'z1_share', 'apex', 'area', 'sigma', 'tau'])
        added, truth = [[] for _ in rts], np.zeros(len(design))
        for k, (m, z, share, apex, area, sigma, tau) in enumerate(design.itertuples(index = False)):
            envelope = np.exp(-4.4e-4 * m) * (4.4e-4 * m) ** np.arange(5) / np.array([1, 1, 2, 6, 24])
            for zz, frac in ([(1, 1.0)] if z == 1 else [(2, 1 - share), (1, share)]):
                profile = area * frac * exponnorm.pdf(rts, tau / sigma, loc = apex, scale = sigma)
                truth[k] += np.sum((profile[1:] + profile[:-1]) * np.diff(rts)) / 2 * envelope[:4].sum()
                for i in np.flatnonzero(profile > 1e-3 * profile.max()):
                    peaks = [((m - zz * PROTON_MASS) / zz + j * ISOTOPE_SPACING / zz, profile[i] * p * rng.lognormal(0, 0.15)) for j, p in enumerate(envelope)]
                    peaks = peaks if zz == 1 else [((a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1]) for a, b in zip(peaks[0::2], peaks[1::2])] + [peaks[4]]
                    added[i] += [(mz + rng.normal(0, 0.06), x) for mz, x in peaks]
        scans = [sorted(list(zip(mzs[offsets[i]:offsets[i + 1]], ints[offsets[i]:offsets[i + 1]])) + added[i]) for i in range(len(rts))]
        ms1 = (rts, np.array([m for s in scans for m, _ in s], dtype = np.float32), np.array([x for s in scans for _, x in s], dtype = np.float32),
               np.cumsum([0] + [len(s) for s in scans]).astype(np.int64))
        # MS2 near the apex, noisy precursor intensities as weights, every other charge state the neutral mass allows
        target_mzs, ms2_rts = ((design['mass'] - design['charge'] * PROTON_MASS) / design['charge']).values, design['apex'].values + rng.uniform(-0.1, 0.1, len(design))
        measured = extract_xic_areas(ms1, target_mzs, ms2_rts, charges = design['charge'].values, mz_tolerance = tol,
                                     mz_calibration = ms1_mz_calibration(ms1, target_mzs, ms2_rts, design['charge'].values, mz_tolerance = tol),
                                     weights = design['area'].values * rng.lognormal(0, 0.2, len(design)), mode = 'negative',
                                     other_charges = [[x for x in (1, 2) if x != z and m >= {1: 0, 2: 900}[x]] for m, z in zip(design['mass'], design['charge'])])
        designs.append(design)
        errors.append(np.abs(np.log2(np.maximum(measured, 1e-9) / truth)))
    errors = np.concatenate(errors)
    score = float(np.mean(errors <= np.log2(1.2)))
    groups = {g: float(np.mean(np.concatenate([e[sl] for e in np.split(errors, 3)]) <= np.log2(1.2))) for g, sl in [('single', slice(0, 20)), ('isomer pairs', slice(20, 32)), ('z = 2', slice(32, 38))]}
    print(f'synthetic quantification: {score:.3f} within 20% (' + ', '.join(f'{g} {v:.2f}' for g, v in groups.items()) + f'), median |log2 error| {np.median(errors):.3f}')
    result_collector.add_result({'test_dict': {'name': 'synthetic_quant'}, 'supplement': True, 'experimental': True, 'format': 'quant'}, score)
    result_collector.check_performance('synthetic_quant', ('synthetic_quant', True, True, 'quant'), score, pd.concat(designs))
    assert score > 0.6


def test_anion_adduct_quantification():
    # A neutral glycan's [M+HCO3-H]2- follows its [M-2H]2- and counts for its abundance, whichever got MS2, so a row that read it as the formate adduct of the
    # composition with a Hex for its Fuc goes; [M+2HCO3]2- counts as well, and a sialylated glycan shows none
    assert [i[2] for i in anion_adduct_ions([2, 1], 'HCO3-')] == ['[M+HCO3-H]2-', '[M+2HCO3]2-', '[M+HCO3]-'] and [i[2] for i in anion_adduct_ions([3], 'Formate')] == ['[M+Formate-2H]3-', '[M+2Formate-H]3-', '[M+3Formate]3-']
    fucosylated = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
    sialylated = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    isobar = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    m_fuc, m_sia = [composition_to_mass(get_comp(g), modification = 'reduced') for g in (fucosylated, sialylated)]
    bicarbonate = mass_dict['HCO3-'] + PROTON_MASS
    ion = lambda m, n: (m + n * bicarbonate - 2 * PROTON_MASS) / 2
    rts = np.arange(10, 30, 0.05)
    shape = lambda apex: np.exp(-0.5 * ((rts - apex) / 0.12) ** 2)
    peaks = [(ion(m_fuc, 0), 4e6 * shape(20)), (ion(m_fuc, 1), 2e6 * shape(20)), (ion(m_fuc, 2), 1e6 * shape(20)), (ion(m_sia, 0), 8e6 * shape(22))]
    scans = [sorted((mz + j * ISOTOPE_SPACING / 2, trace[i] * 0.5 ** j) for mz, trace in peaks for j in range(4)) for i in range(len(rts))]
    ms1 = (rts, np.array([m for scan in scans for m, _ in scan], dtype = np.float32), np.array([x for scan in scans for _, x in scan], dtype = np.float32),
           np.cumsum([0] + [len(scan) for scan in scans]).astype(np.int64))
    row = lambda mz, g, rt, adduct: {'m/z': mz, 'predictions': [(g, 0.9)], 'composition': get_comp(g), 'num_spectra': 5, 'charge': -2, 'RT': rt, 'rel_abundance': 1e6, 'top_fragments': [731.0, 1113.0],
                                     'peak_d': {731.0: 100.0, 1113.0: 50.0}, 'annotation_score': 12.0, 'evidence': 'strong', 'adduct': adduct, 'top1_pred': g}
    rows = pd.DataFrame([row(ion(m_fuc, 0), fucosylated, 20.0, None), row(ion(m_sia, 0), sialylated, 22.0, None), row(ion(m_fuc, 1), isobar, 20.0, 'Formate')]).set_index('m/z')
    out, _ = finalise_predictions(rows, False, 'negative', 'reduced', None, 300, 1.0, glycan_class = 'N', ms1 = ms1, accurate_ms1 = True, xic_details = True)
    assert out.attrs['run_anion'] == 'HCO3-' and sorted(out['top1_pred']) == sorted([fucosylated, sialylated])
    fuc = out[out['top1_pred'] == fucosylated].iloc[0]
    assert {o['ion'] for d in fuc['xic'] for o in d['others'] if o['ion']} == {'[M+HCO3-H]2-', '[M+2HCO3]2-'}
    # The summed envelopes of both glycans have the same width: 4 + 2 + 1 against 8
    assert abs(fuc['rel_abundance'] / out['rel_abundance'].sum() - 7 / 15) < 0.03
    # Without the anion, as in a run whose neutral glycans do not show it, only its own ion counts
    out, _ = finalise_predictions(rows.drop(rows.index[2]), False, 'negative', 'reduced', None, 300, 1.0, glycan_class = 'N', ms1 = ms1, accurate_ms1 = True, run_anion = False)
    assert abs(out[out['top1_pred'] == fucosylated]['rel_abundance'].iat[0] / out['rel_abundance'].sum() - 4 / 12) < 0.03


def test_two_analyzers_with_tof():
    # A file of orbitrap and TOF MS2 spectra is processed with those of one analyzer, here the TOF ones (more spectra, no structure in either), which are
    # trap 'other' as in a file of TOF spectra alone, with TOF's fragment tolerance (they went in as trap 'tof', with ion-trap tolerances)
    rng = np.random.default_rng(0)
    df = pd.DataFrame([{'m/z': 384.15 + (i % 4) * 162.05, 'peak_d': {float(m): float(v) for m, v in zip(np.sort(rng.uniform(100, 380, 30)), rng.uniform(1, 100, 30))},
                        'RT': 10 + i * 0.1, 'precursor_charge': 1, 'analyzer': 'orbitrap' if i % 3 == 0 else 'tof'} for i in range(40)])
    df.attrs['name'] = 'mixed.mzML'
    assert wrap_inference(df, 'O', max_charge = -1, trap = 'orbitrap').attrs['overrides'].get('trap') == 'other'


def test_glycan_class_values():
    # A glycan class the model does not know is named before the file is read (it was taken for a taxon without glycans of that class)
    for glycan_class in ('o', ['N', 'X'], []):
        with pytest.raises(ValueError, match = 'Unknown glycan_class'):
            wrap_inference('spectra.mzML', glycan_class)
    with pytest.raises(ValueError, match = "Unknown glycan_class 'o'"):
        wrap_inference_batch(['a.mzML', 'b.mzML'], 'o', 1.0)


def test_setting_values():
    # lc, trap, and taxonomy_level in any case are the values they name ('pgc' ran as lc 'other', 'Orbitrap' with ion-trap tolerances, 'class' failed with
    # KeyError 'class'); any other lc runs as 'other', trap 'TOF' is 'other', and another analyzer or taxonomy level is named before a file is read
    assert setting_values('pgc', 'Orbitrap', 'class') == ('PGC', 'orbitrap', 'Class')
    assert setting_values('HILIC', 'TOF', 'SPECIES') == ('HILIC', 'other', 'Species')
    with pytest.raises(ValueError, match = "Unknown trap 'Q-TOF'"):
        wrap_inference('spectra.mzML', 'O', trap = 'Q-TOF')
    with pytest.raises(ValueError, match = "Unknown taxonomy_level 'clade'"):
        wrap_inference_batch(['a.mzML', 'b.mzML'], 'O', 1.0, taxonomy_level = 'clade')


def test_main_adduct(capsys):
    from candycrunch.prediction import RUN_ADDUCTS, RUN_ANION, get_adduct_list, report_main_adduct
    RUN_ANION.set('HCO3-')
    assert get_adduct_list('negative') == ['HCO3-', 'Acetate', 'Formate'] and get_adduct_list('positive') == ['Na+', 'K+', 'NH4+']
    RUN_ANION.set(None)
    assert get_adduct_list('negative') == ['Acetate', 'Formate', 'HCO3-']
    with pytest.raises(ValueError, match = 'run_anion'):
        wrap_inference('spectra.mzML', 'N', run_anion = 'Na+')
    RUN_ANION.set(None)
    RUN_ADDUCTS.set(('Na+',))
    report_main_adduct('run', [pd.DataFrame({'adduct': ['[M+Na]+', '[M+2Na]2+', None]})])
    assert 'Na+ as main adduct: 2 of 3 peak(s)' in capsys.readouterr().out
    report_main_adduct('run', [pd.DataFrame({'adduct': [None, '[M+K+H]2+']})])
    assert 'the main adduct set' in capsys.readouterr().out
    # An anion's report needs what MS1 integrated
    RUN_ADDUCTS.set(())
    RUN_ANION.set('HCO3-')
    table = pd.DataFrame({'xic': [[{'others': [{'ion': '[M+HCO3-H]2-'}]}], [{'others': []}]]})
    report_main_adduct('run', [table])
    assert capsys.readouterr().out == ''
    table.attrs['run_anion'] = 'HCO3-'
    report_main_adduct('run', [table])
    assert 'HCO3- as main adduct: 1 of 2 peak(s)' in capsys.readouterr().out
    RUN_ANION.set(None)


@pytest.mark.parametrize("quant_set", list(QUANT_SETS))
def test_quantification_published(quant_set, result_collector):
    # The abundances of a run's ground-truth peaks as the pipeline quantifies a row (calibration, envelope over its own peak, co-eluting charge states no other
    # row reports), against the abundances its authors published; no model, so it tracks quantification alone. The score is the correlation of the log
    # shares (a peak quantified as 0 at half the smallest measured share), tracked like F1
    if result_collector.param_names is None:
        result_collector.param_names = {k: k for k in list(extra_param_dict.keys()) + ['format']}
    folder, run, column, by = QUANT_SETS[quant_set]
    path = TEST_DATA_DIR / folder / run
    if not path.exists():
        pytest.skip(f"{quant_set}: no {run}")
    key = hashlib.sha1((run + str(path.stat().st_size) + str(int(path.stat().st_mtime)) + pathlib.Path(candycrunch.utils.__file__).read_text() + ''.join(
        inspect.getsource(f) for f in (load_spectra_filepath, process_mzML_stack, process_mzXML_stack, process_raw_stack, refine_precursor_mz))).encode()).hexdigest()[:16]
    cache = QUANT_CACHE / f'{path.stem}_{key}.npz'
    if not cache.exists():
        df = load_spectra_filepath(str(path), extract_ms1 = True)
        cache.parent.mkdir(parents = True, exist_ok = True)
        with open(cache.with_suffix('.tmp'), 'wb') as file:
            np.savez(file, *df.attrs['ms1'], mode = df.attrs.get('detected_mode') or 'negative', ms1_trap = str(df.attrs.get('detected_ms1_trap')))
        os.replace(cache.with_suffix('.tmp'), cache)
    with np.load(cache) as file:
        ms1, mode, accurate = (file['arr_0'], file['arr_1'], file['arr_2'], file['arr_3']), str(file['mode']), str(file['ms1_trap']) in ('orbitrap', 'tof')
    loaded_gt = pd.read_csv(TEST_DATA_DIR / folder / f'df_mz_{quant_set}.csv')
    gt = loaded_gt.assign(**{column: pd.to_numeric(loaded_gt[column], errors = 'coerce')})
    gt = gt[(gt['source'] == 'given') & (gt[column] > 0)].reset_index(drop = True)
    zs, rts = np.abs(gt['charge'].values).astype(int), gt['RT'].values
    comps = [frozenset((canonicalize_composition(c) if isinstance(c, str) and c else get_comp(g) if isinstance(g, str) and g else {}).items()) or None
             for g, c in zip(gt['glycan'], gt['composition'] if 'composition' in gt.columns else [None] * len(gt))]
    neutral = (gt['Mass'].values - (-1 if mode == 'negative' else 1) * PROTON_MASS) * zs
    other_charges = [[] if comps[i] is None else [z for z in range(1, zs.max() + 1) if z != zs[i] and neutral[i] >= {1: 0, 2: 900, 3: 1500}.get(z, 3500)
                      and not any(comps[j] == comps[i] and zs[j] == z and abs(rts[j] - rts[i]) < 1 for j in range(len(gt)))] for i in range(len(gt))]
    tol = 300 * MZ_REF / 1e6
    sample_prep = next((d['args'].get('sample_prep', 'underivatized') for d in TEST_DICTS if d['name'] == quant_set), 'underivatized')
    gt['measured'] = extract_xic_areas(ms1, gt['Mass'].values, rts, charges = zs, mz_tolerance = tol, sample_prep = sample_prep, mode = mode,
                                       mz_calibration = ms1_mz_calibration(ms1, gt['Mass'].values, rts, zs, mz_tolerance = tol, accurate = accurate),
                                       glycans = [g if isinstance(g, str) and g else None for g in gt['glycan']], other_charges = other_charges)
    if by:
        gt = gt.groupby(by).agg(measured = ('measured', 'sum'), **{column: (column, 'first')}).reset_index()
    measured, published = gt['measured'].values / gt['measured'].sum(), gt[column].values / gt[column].sum()
    floored = np.maximum(measured, measured[measured > 0].min() / 2)
    log_ratio = np.log2(floored / published)
    score = float(np.corrcoef(np.log2(floored), np.log2(published))[0, 1])
    print(f'{quant_set} quantification ({len(gt)} {"compositions" if by else "peaks"}): r of log shares {score:.3f}, Spearman {spearmanr(measured, published)[0]:.3f}, '
          f'{np.mean(np.abs(log_ratio) <= 1):.2f} within 2x, median |log2 ratio| {np.median(np.abs(log_ratio)):.3f}, {(measured == 0).sum()} not found')
    result_collector.add_result({'test_dict': {'name': f'{quant_set}_quant'}, 'supplement': True, 'experimental': True, 'format': 'quant'}, score)
    result_collector.check_performance(f'{quant_set}_quant', (f'{quant_set}_quant', True, True, 'quant'), score, loaded_gt)
    assert score > 0.5


def test_calibrated_confidence():
    from candycrunch.confidence import calibrated_confidence, CONFIDENCE_GROUPS, CONFIDENCE_TERMS
    # every term of the model is shown, in one group
    assert sorted(sum((names for _, names in CONFIDENCE_GROUPS), [])) == sorted(CONFIDENCE_TERMS)
    # Rows as finalise_predictions builds them: a structure the model is sure of, the same one with the model torn between two isomers, a database
    # structure with a weak annotation, and a peak without a structure
    df = pd.DataFrame({'top1_pred': ['Gal(b1-3)GalNAc', 'Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc', np.nan],
                       'predictions': [[('Gal(b1-3)GalNAc', 0.95), ('Gal(b1-4)GalNAc', 0.05)], [('Gal(b1-3)GalNAc', 0.5), ('Gal(b1-4)GalNAc', 0.5)], [], []],
                       'annotation_score': [40.0, 40.0, 5.0, np.nan], 'charge': [-1] * 4, 'evidence': ['strong', 'strong', 'weak', None], 'supported_by': [''] * 4,
                       'notes': [''] * 4, 'GlyTouCan_ID': ['G00031MO', 'G00031MO', '', ''],
                       'composition': [{'Hex': 1, 'HexNAc': 1}, {'Hex': 1, 'HexNAc': 1}, {'Hex': 1, 'HexNAc': 1, 'dHex': 1}, {}], 'rel_abundance': [30.0, 30.0, 30.0, 0.0]})
    confidence, terms = calibrated_confidence(df)
    assert confidence[0] > confidence[1] and np.isnan(confidence[3]) and terms[3] == []
    # each structure's breakdown is the typical reported peak and one line per group, whose log-odds add up to its confidence
    for c, t in zip(confidence[:3], terms[:3]):
        assert [label for label, _, _ in t] == ['Typical reported peak'] + [label for label, _ in CONFIDENCE_GROUPS]
        assert abs(1 / (1 + np.exp(-sum(x for _, _, x in t))) - c) < 0.003
    # the model's line gives the database structure, which it never scored, less than the structure it is sure of (it gave it +0.34, more than that one)
    model = [dict((label, x) for label, _, x in t)['CandyCrunch model'] for t in terms[:3]]
    assert model[2] < 0 < model[0]
    # the optional columns (fragments, evidence, notes, GlyTouCan, abundances) can be missing
    assert np.isfinite(calibrated_confidence(df[['top1_pred', 'predictions', 'charge', 'composition']])[0][:3]).all()


def test_uncalibrated_run(capsys):
    # A Q-TOF run that reads 40 ppm low is corrected by that (Man5 is no Hex2HexNAc4S1, 12 ppm from its m/z as read), and one 5 ppm low stays as it is
    df_use = create_struct_maps(df_glycan, ['N'], phylo_level = 'Class', phylo_filter = 'Mammalia')[1]
    comps = [glycan_to_composition(g) for g in ('Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', *df_use['glycan'].drop_duplicates().iloc[::40])]
    comps = list({stringify_dict(c): c for c in comps}.values())[:60]
    theo = np.array([composition_to_mass(c, modification = 'procainamide') for c in comps]) + PROTON_MASS

    def run(offset):
        loaded = pd.DataFrame({'m/z': theo * (1 + offset * 1e-6), 'peak_d': [{300.0: 1.0, 441.27: 2.0, 700.3: 0.5}] * len(theo), 'RT': np.linspace(5, 60, len(theo)), 'precursor_charge': 1.0})
        loaded.attrs.update(detected_mode = 'positive', detected_ms1_trap = 'tof')
        return candycrunch.prediction.wrap_inference('run.mzML', 'N', modification = 'procainamide', max_charge = 3, trap = 'other', return_inputs = True, _loaded = loaded)

    inputs = run(-40)
    assert '40 ppm too low' in capsys.readouterr().out
    man5 = inputs[np.abs(inputs.index.values.astype(float) - theo[0]) < 0.01]
    assert len(man5) and stringify_dict(comps[0]) in {stringify_dict(c) for c in man5['composition']}
    inputs = run(-5)
    assert 'ppm too' not in capsys.readouterr().out and np.abs(inputs.index.values.astype(float) / theo[0] - 1 + 5e-6).min() < 1e-6


def test_offset_under_wrong_reducing_end(monkeypatch, capsys):
    # The chance fits of a wrong reducing end can pile up away from 0 (29 ppm in a run that reads right): the run that starts over with the right one gets its
    # spectra as read, not moved by that offset, and so does the first file of a batch, on which the reducing end is checked
    glycans = ['Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']
    structures = {stringify_dict(glycan_to_composition(g)): g for g in glycans}
    theo = np.array([composition_to_mass(glycan_to_composition(g), modification = 'procainamide') for g in glycans]) + PROTON_MASS
    peaks = {m: 100.0 - i for i, m in enumerate([441.2708, 644.3502, 806.403, 968.4558, 1130.5086, 204.0867, 366.1395])}
    loaded = pd.DataFrame({'m/z': np.repeat(theo, 3), 'peak_d': [peaks] * 6, 'RT': [20.0, 20.05, 20.1, 30.0, 30.05, 30.1], 'precursor_charge': 1.0, 'intensity': [1e5, 3e5, 1e5] * 2})
    loaded.attrs.update(detected_mode = 'positive', detected_ms1_trap = 'tof', detected_trap = 'other')

    def check(path, glycan_class, args, loaded = None, condensed = None, **kwargs):
        wrap_inference(path, glycan_class, **{**args, '_return_intermediate': True}, _loaded = loaded, _top_clusters = 100, _condensed = condensed)
        return ('procainamide', None)

    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', lambda path, extract_ms1 = False: loaded.copy())
    monkeypatch.setattr(candycrunch.prediction, 'run_offset', lambda mzs, charges, neutral, multiplier: 0.0 if np.isclose(neutral + PROTON_MASS, theo[0], atol = 1e-3).any() else 30.0)
    monkeypatch.setattr(candycrunch.prediction, 'check_reducing_end', check)
    settings = dict(modification = '2AB', max_charge = 3, trap = 'other',
                    model = lambda inputs: [[(structures[k], 0.9)] if (k := stringify_dict(c)) in structures else [] for c in inputs['composition']])
    df = wrap_inference('a.mzML', 'N', **settings)
    said = capsys.readouterr().out
    assert said.index('30 ppm too high') < said.index("That correction of a.mzML's m/z was measured with the settings given")
    features, tables = wrap_inference_batch(['a.mzML', 'b.mzML'], 'N', 1.0, **settings)
    assert df.attrs['overrides'] == {'modification': 'procainamide', 'mass_tag': None} and features.attrs['overrides'] == df.attrs['overrides']
    assert all(len(t) == 2 and np.allclose(t.index.values, theo, rtol = 1e-6, atol = 0) for t in (df, *tables.values()))


def test_precursor_refinement():
    # Three survey scans: a jittering z = 1 isotope envelope at 600.2 and a precursor at 700.2 with an unrelated weak peak 1 Da below it
    jitter, scale = [-0.02, 0.02, 0.0], [0.9, 1.0, 1.1]
    scans = [[(600.2 + d, 1000 * f), (601.2 + d, 300 * f), (602.2 + d, 60 * f), (699.2, 100), (700.2, 1000)] for d, f in zip(jitter, scale)]
    ms1 = (np.array([10.0, 10.05, 10.1]), np.array([m for scan in scans for m, _ in scan], dtype = np.float32),
           np.array([i for scan in scans for _, i in scan], dtype = np.float32), np.arange(4, dtype = np.int64) * 5)
    mono = np.average([600.18, 600.22, 600.2], weights = [900, 1000, 1100])
    out, drop = refine_precursor_mz(ms1, [600.31, 601.25, 601.25, 700.3], [10.06, 10.07, 10.08, 10.06], [1, 1, 1, 1], [True, True, False, True])
    # The trigger moves onto the averaged monoisotopic centroid, an M+1 trigger is walked down and dropped as its monoisotopic precursor was
    # fragmented itself, a header charge state is trusted, and an unrelated lighter peak is not mistaken for the monoisotopic one
    assert np.allclose(out[:2], mono, atol = 1e-3) and out[2] == 601.25 and abs(out[3] - 700.2) < 1e-3
    assert list(drop) == [False, True, False, False]


def test_transitions_of_uncalibrated_run(monkeypatch, capsys):
    # The results of a run that reads 40 ppm low name that offset, by which its survey scans are corrected when Add glycans reads its file again: a glycan without
    # MS2 spectra is found there as in a run that reads right (none was)
    glycans = ['Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
               'Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']
    comps = [glycan_to_composition(g) for g in glycans]
    structures, scale = {stringify_dict(c): g for c, g in zip(comps, glycans)}, 1 - 40e-6
    theo = np.array([composition_to_mass(c, modification = 'procainamide') for c in comps]) + PROTON_MASS
    rts, envelopes = np.arange(15, 45, 0.02), [isotope_distribution(get_formula(c, modification = 'procainamide'), 4) for c in comps]
    scans = [[(m + k * ISOTOPE_SPACING, 1e6 * p * np.exp(-0.5 * ((t - apex) / 0.1) ** 2) + 1) for m, apex, e in sorted(zip(theo, (20, 30, 25), envelopes), key = lambda x: x[0]) for k, p in enumerate(e)] for t in rts]
    peaks = {m * scale: 100.0 - i for i, m in enumerate([441.2708, 644.3502, 806.403, 968.4558, 1130.5086, 204.0867, 366.1395])}
    loaded = pd.DataFrame({'m/z': np.repeat(theo[:2], 3) * scale, 'peak_d': [peaks] * 6, 'RT': [19.95, 20.0, 20.05, 29.95, 30.0, 30.05], 'precursor_charge': 1.0, 'intensity': [1e5, 3e5, 1e5] * 2})
    loaded.attrs.update(detected_mode = 'positive', detected_ms1_trap = 'tof', detected_trap = 'other', survey_recalibrated = True,
                        ms1 = (rts, np.array([m for s in scans for m, _ in s]) * scale, np.array([y for s in scans for _, y in s]), np.arange(len(rts) + 1, dtype = np.int64) * len(scans[0])))
    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', lambda path, extract_ms1 = False: loaded.copy())
    monkeypatch.setattr(candycrunch.prediction, 'run_offset', lambda *args: -40.0)
    monkeypatch.setattr(candycrunch.prediction, 'check_reducing_end', lambda *args, **kwargs: None)
    settings = dict(modification = 'procainamide', max_charge = 1, trap = 'other', spectra = True,
                    model = lambda inputs: [[(structures[k], 0.9)] if (k := stringify_dict(c)) in structures else [] for c in inputs['composition']])
    entry = [{'name': 'M6', 'glycan': glycans[2], 'mz': None, 'charge': None, 'rt': 25.0, 'rt_window': 1.0}]
    tables = wrap_inference_batch(['a.mzML', 'b.mzML'], 'N', 1.0, **settings)[1]
    said = capsys.readouterr().out
    assert all(f'{name} reads its m/z 40 ppm too low' in said for name in ('a', 'b'))
    for table in (wrap_inference('a.mzML', 'N', **settings), *tables.values()):
        assert table[0].attrs['mz_offset'] == -40 and np.allclose(table[0].index.values, theo[:2], rtol = 5e-6, atol = 0)
        filled = fill_transitions({'a': table}, entry, ['a.mzML'], max_charge = 1, modification = 'procainamide')[0]['a'][0]
        assert len(filled) == 3 and abs(filled.index[-1] - theo[2]) < 1e-3 and abs(filled['RT'].iloc[-1] - 25) <= 0.03


def test_label_run_mapping_rules(monkeypatch):
    # label_run on inputs as wrap_inference(return_inputs = True) gives them: mapping RTs taken 1.3 min early in another run are shifted onto the run by
    # its 5 compositions listed once, and a mapping row without RT labels only its composition's most intense inputs above crumbs_thresh, as many as the
    # mapping has rows of that composition
    import training.pipeline_labels as pl
    comps = [{'Hex': 3, 'HexNAc': 2}, {'Hex': 5, 'HexNAc': 2}, {'Hex': 6, 'HexNAc': 2}, {'Hex': 7, 'HexNAc': 2}, {'Hex': 8, 'HexNAc': 2},
             {'Hex': 5, 'HexNAc': 4, 'Neu5Ac': 1}]
    glycans = ['Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']
    sia = ['Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
           'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']
    mzs = [911.33, 1235.43, 698.24, 779.27, 860.29, 965.84]
    # Each high-mannose glycan at RT 20 + k; four inputs of the sialylated composition: two isomer peaks, a more intense one failing crumbs_thresh, a weak third
    rows = [(mzs[k], 20.0 + k, 1e5, 5, comps[k], 12.0) for k in range(5)] + [(965.84, 30.0, 4e5, 6, comps[5], 15.0), (965.84, 31.0, 3e5, 4, comps[5], 14.0),
                                                                            (965.85, 35.0, 9e5, 2, comps[5], 2.0), (965.84, 33.0, 1e4, 1, comps[5], 9.0)]
    inputs = pd.DataFrame({'spec_id': range(len(rows)), 'RT': [r[1] for r in rows], 'intensity': [r[2] for r in rows], 'peak_d': [{500.0: 1.0}] * len(rows),
                           'rt_range': [(r[1], r[1]) for r in rows], 'num_spectra': [r[3] for r in rows], 'composition': [r[4] for r in rows],
                           'charge': [1, 1, 2, 2, 2, 2, 2, 2, 2], 'annotation_score': [r[5] for r in rows], 'binned_intensities': [np.eye(1, 2048, 300).ravel()] * len(rows),
                           'mz_remainder': [np.zeros(2048)] * len(rows), 'RT2': [r[1] / 35 for r in rows], 'glycan_type': 1,
                           'compositional_vector': [np.zeros(12)] * len(rows)}, index = pd.Index([r[0] for r in rows], name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'linear', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    monkeypatch.setattr(pl, 'wrap_inference', lambda *args, **kwargs: inputs.copy())
    monkeypatch.setattr(pl, 'load_spectra_filepath', lambda *args, **kwargs: pd.DataFrame({'activation': ['CID']}))
    mapping = pd.DataFrame({'Mass': mzs[:5] + [965.84, 965.84], 'RT': [18.7 + k for k in range(5)] + [np.nan, np.nan], 'glycan': glycans + sia})
    labelled, unlabelled = pl.label_run('run.cc', mapping, 'N')
    assert np.isclose(labelled.attrs['rt_shift'], 1.3) and np.array_equal(labelled['model_input'].iloc[0], np.array([[300], [1], [0]], dtype = np.float32))
    assert labelled['spec_id'].tolist() == [0, 1, 2, 3, 4, 5, 6] and len(unlabelled) == 2
    # The sialylated composition's two kept inputs, 1 min apart on PGC, split its two RT-less rows by elution order: a2-6 first
    assert labelled['glycan_candidates'].iloc[5:].tolist() == [[sia[1]], [sia[0]]] and labelled['glycan_match_status'].iloc[5] == 'unique'
    # Where each label came from, and every mapping row labeled
    assert labelled.attrs['rt_alignment'] == 'median' and labelled.attrs['rt_anchors'] == 5
    assert labelled['label_source'].tolist() == ['rt_median'] * 5 + ['no_rt'] * 2 and np.allclose(labelled['rt_error'].iloc[:5], 0, atol = 1e-6)
    assert [r['status'] for r in labelled.attrs['map_rows']] == ['labelled'] * 7 and [r['labels'] for r in labelled.attrs['map_rows']][5:] == [2, 0]
    # each row's RT on the run's axis as the labels used it, for ground truths built from the mapping (RT-less rows stay without)
    assert np.allclose([r['run_rt'] for r in labelled.attrs['map_rows']], [20.0 + k for k in range(5)] + [np.nan] * 2, equal_nan = True)
    # Mapping RTs of another gradient (the 5 anchors disagree): the rows count as RT-less, so each composition's strongest passing input is labeled
    shuffled = mapping.assign(RT = [22.7, 18.7, 25.7, 19.7, 30.7, np.nan, np.nan])
    labelled, unlabelled = pl.label_run('run.cc', shuffled, 'N')
    assert labelled.attrs['rt_shift'] == 0.0 and labelled['spec_id'].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert labelled.attrs['rt_alignment'] == 'dropped' and labelled['label_source'].tolist() == ['rt_dropped'] * 5 + ['no_rt'] * 2
    # What became of mapping rows that label nothing: no input at their mass, inputs of another composition there, their composition outside the RT window
    extra = pd.DataFrame({'Mass': [1500.0, 911.33, 698.24], 'RT': [20.0, 20.0, 40.0], 'glycan': [glycans[4], glycans[1], glycans[2]]})
    labelled, unlabelled = pl.label_run('run.cc', pd.concat([mapping.assign(RT = mapping['RT'] + 1.3), extra], ignore_index = True), 'N')
    assert [r['status'] for r in labelled.attrs['map_rows']] == ['labelled'] * 7 + ['no_input_at_mass', 'other_composition', 'outside_rt']
    assert labelled.attrs['rt_alignment'] == 'none' and labelled['spec_id'].tolist() == [0, 1, 2, 3, 4, 5, 6]


def test_label_inputs_accurate_ms1():
    # With accurate survey scans an input takes a mapping row only within ppm_tolerance of its Mass or of its first two 13C peaks at the input's charge, a Mass
    # with fewer decimals within half its last one: 720.3207 (another ion, 655 ppm off N3H3 [M+2Na]2+ 719.8493) is only labeled at 0.5 m/z, the 13C pick
    # of N4H5S2 [M+3Na]3+ is, and so is an input 29 ppm off a Mass given as 1031.5
    import training.pipeline_labels as pl
    comps = [{'Hex': 5, 'HexNAc': 2}, {'Hex': 3, 'HexNAc': 3}, {'Hex': 5, 'HexNAc': 4, 'Neu5Ac': 2}, {'Hex': 4, 'HexNAc': 4, 'dHex': 1}]
    glycans = ['Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']
    mzs, masses, charges = [801.3864, 720.3207, 946.1202 + 1.003355 / 3 + 3e-4, 1031.53], [801.3859, 719.8493, 946.1202, 1031.5], [2, 2, 3, 2]
    inputs = pd.DataFrame({'spec_id': range(4), 'RT': [10.0, 11.0, 12.0, 13.0], 'intensity': 1e5, 'peak_d': [{500.0: 1.0}] * 4, 'rt_range': [(r, r) for r in range(10, 14)],
                           'num_spectra': 3, 'composition': comps, 'charge': charges, 'annotation_score': 12.0, 'model_input': [np.zeros((3, 1), np.float32)] * 4,
                           'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 4}, index = pd.Index(mzs, name = 'm/z'))
    inputs.attrs.update(mode = 'positive', trap = 'other', lc = 'C18', modification = None, mass_tag = None, sample_prep = 'permethylated', ms1_trap = 'tof', accurate_ms1 = True)
    mapping = pd.DataFrame({'Mass': masses, 'RT': [10.0, 11.0, 12.0, 13.0], 'glycan': glycans})
    labelled, unlabelled = pl.label_inputs(inputs, mapping)
    assert sorted(labelled['spec_id']) == [0, 2, 3] and [r['status'] for r in labelled.attrs['map_rows']] == ['labelled', 'no_input_at_mass', 'labelled', 'labelled']
    assert labelled['mz_error'].tolist() == pytest.approx([0.0005, 1.003355 / 3 + 3e-4, 0.03])
    # Without accurate survey scans every input within 0.5 m/z of a Mass takes its row
    inputs.attrs['accurate_ms1'] = False
    labelled, _ = pl.label_inputs(inputs, mapping)
    assert sorted(labelled['spec_id']) == [0, 1, 2, 3]


def test_label_inputs_accurate_precursors():
    # Precursors accurate without accurate survey scans (a peak list exported without them): with at least 10 labeled inputs at their row's own ion, 90% of
    # them within ppm_tolerance of it, the run is labeled as with accurate survey scans, so an ion 0.2 m/z from a row of its composition keeps no label; it
    # keeps one in an ion trap, and where the precursors lie 0.1 m/z off their rows
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_mass
    glycans = ['Glc(a1-4)' * k + 'Glc' for k in range(2, 13)]
    masses = [round(glycan_to_mass(g) + 1.007276, 4) for g in glycans]
    rts = [10.0 + k for k in range(11)] + [10.2]
    inputs = pd.DataFrame({'spec_id': range(12), 'RT': rts, 'intensity': 1e5, 'peak_d': [{300.0: 1.0}] * 12, 'rt_range': [(r, r) for r in rts], 'num_spectra': 3,
                           'composition': [{'Hex': k + 1} for k in range(2, 13)] + [{'Hex': 3}], 'charge': 1, 'annotation_score': 12.0,
                           'model_input': [np.zeros((3, 1), np.float32)] * 12, 'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 12},
                          index = pd.Index(masses + [masses[0] + 0.2], name = 'm/z'))
    inputs.attrs.update(mode = 'positive', trap = 'other', lc = 'PGC', modification = None, mass_tag = None, sample_prep = 'underivatized', ms1_trap = None, accurate_ms1 = False)
    mapping = pd.DataFrame({'Mass': masses, 'RT': rts[:11], 'glycan': glycans})
    assert sorted(pl.label_inputs(inputs, mapping)[0]['spec_id']) == list(range(11))
    inputs.attrs['trap'] = 'linear'
    assert sorted(pl.label_inputs(inputs, mapping)[0]['spec_id']) == list(range(12))
    inputs.attrs['trap'] = 'other'
    inputs.index = pd.Index([m + 0.1 for m in masses] + [masses[0] + 0.3], name = 'm/z')
    assert sorted(pl.label_inputs(inputs, mapping)[0]['spec_id']) == list(range(12))


def test_label_inputs_own_times():
    # RTs read in the run itself, in a mapping without an RT column of the run: another isomer of each composition, 0.2-0.8 min later and more intense, would shift
    # the mapping by half a minute, off the peaks its rows sit on
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_mass
    glycans = ['Glc(a1-4)' * k + 'Glc' for k in range(2, 13)]
    masses = [round(glycan_to_mass(g) + 1.007276, 4) for g in glycans]
    own = [10.0 + 2 * k for k in range(11)]
    rts = own + [t + d for t, d in zip(own, (0.2, 0.65, 0.5, 0.35, 0.8, 0.44, 0.56, 0.3, 0.7, 0.25, 0.75))]
    inputs = pd.DataFrame({'spec_id': range(22), 'RT': rts, 'intensity': [1e5] * 11 + [1e6] * 11, 'peak_d': [{300.0: 1.0}] * 22, 'rt_range': [(r, r) for r in rts], 'num_spectra': 3,
                           'composition': [{'Hex': k + 1} for k in range(2, 13)] * 2, 'charge': 1, 'annotation_score': 12.0, 'model_input': [np.zeros((3, 1), np.float32)] * 22,
                           'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 22}, index = pd.Index(masses * 2, name = 'm/z'))
    inputs.attrs.update(mode = 'positive', trap = 'other', lc = 'PGC', modification = None, mass_tag = None, sample_prep = 'underivatized', ms1_trap = 'orbitrap', accurate_ms1 = True)
    mapping = pd.DataFrame({'Mass': masses, 'RT': own, 'glycan': glycans})
    labelled, _ = pl.label_inputs(inputs, mapping)
    assert labelled.attrs['rt_shift'] == 0 and labelled.attrs['rt_alignment'] == 'none' and set(range(11)) <= set(labelled['spec_id'])
    # The same mapping read on another gradient, half a minute early, is shifted as before
    labelled, _ = pl.label_inputs(inputs.iloc[:11], mapping.assign(RT = mapping['RT'] - 0.5))
    assert np.isclose(labelled.attrs['rt_shift'], 0.5) and len(labelled) == 11


def test_label_inputs_adduct_ions():
    # A row with RT also labels its glycan's adduct ions as wrap_inference reads them, within the RT window and at its composition: the formate ion 0.2 min
    # from the [M-H]- row, not the one 4 min away, and not for a row whose map names its carrier (its Mass is no deprotonated ion); in positive mode [M+Na+H]2+
    import training.pipeline_labels as pl
    from candycrunch.prediction import glycan_to_mass, get_ion_mzs
    glycan = 'Fuc(a1-2)Gal(b1-4)Glc'
    ions = get_ion_mzs(glycan_to_mass(glycan), max_charge = -1, adducts = ['Formate'])
    mzs = [ions['[M-H]-'], ions['[M+Formate]-'], ions['[M+Formate]-']]
    inputs = pd.DataFrame({'spec_id': range(3), 'RT': [10.0, 10.2, 14.0], 'intensity': 1e5, 'peak_d': [{300.0: 1.0}] * 3, 'rt_range': [(r, r) for r in (10.0, 10.2, 14.0)],
                           'num_spectra': 3, 'composition': [{'Hex': 2, 'dHex': 1}] * 3, 'charge': 1, 'annotation_score': 12.0, 'model_input': [np.zeros((3, 1), np.float32)] * 3,
                           'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 3}, index = pd.Index(mzs, name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'orbitrap', lc = 'HILIC', modification = None, mass_tag = None, sample_prep = 'underivatized', ms1_trap = 'orbitrap', accurate_ms1 = True)
    mapping = pd.DataFrame({'Mass': [round(ions['[M-H]-'], 4)], 'RT': [10.0], 'glycan': [glycan]})
    labelled, unlabelled = pl.label_inputs(inputs, mapping)
    assert labelled['spec_id'].tolist() == [0, 1] and labelled['glycan'].tolist() == [glycan] * 2 and unlabelled['spec_id'].tolist() == [2]
    assert [r['status'] for r in labelled.attrs['map_rows']] == ['labelled'] and labelled.attrs['map_rows'][0]['labels'] == 2
    labelled, _ = pl.label_inputs(inputs, mapping.assign(adduct = 'Na+'))
    assert labelled['spec_id'].tolist() == [0]
    ions = get_ion_mzs(glycan_to_mass(glycan), max_charge = 2, adducts = ['Na+'])
    pos = inputs.iloc[:2].set_axis(pd.Index([ions['[M+2H]2+'], ions['[M+Na+H]2+']], name = 'm/z')).assign(charge = 2)
    pos.attrs = dict(inputs.attrs, mode = 'positive')
    labelled, _ = pl.label_inputs(pos, mapping.assign(Mass = round(ions['[M+2H]2+'], 4)))
    assert labelled['spec_id'].tolist() == [0, 1]
    # The divalent cations are read in a run with a calibration, which its inputs carry: an ion 15 ppm below [M+Ca]2+ (32 ppm below [M+K+H]2+) labels with it
    # and not without, whatever run the process read last
    from candycrunch.prediction import RUN_CENTER
    calcium = get_ion_mzs(glycan_to_mass(glycan), max_charge = 2, adducts = ['Ca2+'])['[M+Ca]2+'] * (1 - 15e-6)
    pos = pos.set_axis(pd.Index([ions['[M+2H]2+'], calcium], name = 'm/z'))
    for carried, ambient, expected in ((1.5, None, [0, 1]), (None, 1.5, [0])):
        pos.attrs = dict(inputs.attrs, mode = 'positive', run_center = carried)
        RUN_CENTER.set(ambient)
        assert pl.label_inputs(pos, mapping.assign(Mass = round(ions['[M+2H]2+'], 4)))[0]['spec_id'].tolist() == expected
    RUN_CENTER.set(None)


def test_label_inputs_open_rows():
    # A mapping row without structure but with Mass and RT (an isomer the mapping leaves at composition level) keeps the inputs nearer it than any
    # structured row of their mass: the input 0.7 min from the structured row and 0.1 min from the open row stays unlabelled, and a structured row whose
    # only input sits nearer an open row says so
    import training.pipeline_labels as pl
    comps = [{'Hex': 1, 'HexNAc': 2}, {'Hex': 1, 'HexNAc': 2}, {'Hex': 2, 'HexNAc': 2}]
    glycans = ['Gal(b1-3)[GlcNAc(b1-6)]GalNAc', 'Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc']
    mzs = [587.2305, 587.2305, 749.2833]
    inputs = pd.DataFrame({'spec_id': range(3), 'RT': [10.0, 10.7, 12.6], 'intensity': 1e5, 'peak_d': [{500.0: 1.0}] * 3, 'rt_range': [(r, r) for r in (10.0, 10.7, 12.6)],
                           'num_spectra': 3, 'composition': comps, 'charge': [1, 1, 1], 'annotation_score': 12.0, 'model_input': [np.zeros((3, 1), np.float32)] * 3,
                           'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 3}, index = pd.Index(mzs, name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'other', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    mapping = pd.DataFrame({'Mass': [587.2305, 587.2305, 749.2833, 749.2833], 'RT': [10.0, 10.8, 12.0, 12.5], 'glycan': [glycans[0], np.nan, glycans[1], np.nan]})
    labelled, unlabelled = pl.label_inputs(inputs, mapping)
    assert labelled['spec_id'].tolist() == [0] and len(unlabelled) == 2
    assert [r['status'] for r in labelled.attrs['map_rows']] == ['labelled', 'no_structure', 'open_row_nearer', 'no_structure']


def test_label_inputs_open_row_ions():
    # A row without structure also keeps the inputs at its other charge states and adduct ions: of two isomers 0.8 min apart, the second left open, the
    # [M+Na]+ spectrum at the structured peak is labelled, and the [M+Na]+ and [M+2H]2+ spectra at the open peak are not
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_mass, get_ion_mzs
    glycan = 'Fuc(a1-2)Gal(b1-4)Glc'
    ions = get_ion_mzs(glycan_to_mass(glycan), max_charge = 2, adducts = ['Na+'])
    mzs, rts = [ions['[M+H]+'], ions['[M+Na]+'], ions['[M+Na]+'], ions['[M+2H]2+']], [10.0, 10.1, 10.7, 10.7]
    inputs = pd.DataFrame({'spec_id': range(4), 'RT': rts, 'intensity': 1e5, 'peak_d': [{300.0: 1.0}] * 4, 'rt_range': [(r, r) for r in rts], 'num_spectra': 3,
                           'composition': [{'Hex': 2, 'dHex': 1}] * 4, 'charge': [1, 1, 1, 2], 'annotation_score': 12.0, 'model_input': [np.zeros((3, 1), np.float32)] * 4,
                           'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 4}, index = pd.Index(mzs, name = 'm/z'))
    inputs.attrs.update(mode = 'positive', trap = 'orbitrap', lc = 'C18', modification = None, mass_tag = None, sample_prep = 'underivatized', ms1_trap = 'orbitrap', accurate_ms1 = True)
    mapping = pd.DataFrame({'Mass': [round(ions['[M+H]+'], 4)] * 2, 'RT': [10.0, 10.8], 'glycan': [glycan, np.nan]})
    labelled, unlabelled = pl.label_inputs(inputs, mapping)
    assert labelled['spec_id'].tolist() == [0, 1] and labelled['glycan'].tolist() == [glycan] * 2 and unlabelled['spec_id'].tolist() == [2, 3]
    assert [r['status'] for r in labelled.attrs['map_rows']] == ['labelled', 'no_structure']
    # (without the open row they are the structured row's ions)
    assert pl.label_inputs(inputs, mapping.iloc[:1])[0]['spec_id'].tolist() == [0, 1, 2, 3]


def test_label_inputs_isobaric_rows():
    # Two compositions of the same mass (Hex + Neu5Ac is HexNAc + Kdn) are read from one peak, and each row keeps the inputs nearer it: the [M+Na]+ spectrum
    # on the tail of the first glycan's peak, whose fragments only pass under the second composition, is not the second glycan's 0.7 min later, and a row whose
    # inputs all sit nearer the other composition's row says so
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_mass, get_ion_mzs
    glycans = ['Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'GlcNAc(b1-3)[Kdn(a2-6)]GalNAc']
    comps = [{'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}, {'HexNAc': 2, 'Kdn': 1}]
    ions = get_ion_mzs(glycan_to_mass(glycans[0]), max_charge = 1, adducts = ['Na+'])
    mzs, rts = [ions['[M+H]+']] * 2 + [ions['[M+Na]+']] * 2 + [ions['[M+H]+']] * 2, [30.25, 30.25, 30.4, 30.4, 31.1, 31.1]
    inputs = pd.DataFrame({'spec_id': [0, 0, 1, 1, 2, 2], 'RT': rts, 'intensity': 1e5, 'peak_d': [{300.0: 1.0}] * 6, 'rt_range': [(r, r) for r in rts], 'num_spectra': 3,
                           'composition': comps * 3, 'charge': 1, 'annotation_score': [12.0, 5.0, 3.0, 4.0, 5.0, 12.0], 'model_input': [np.zeros((3, 1), np.float32)] * 6,
                           'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 6}, index = pd.Index(mzs, name = 'm/z'))
    inputs.attrs.update(mode = 'positive', trap = 'orbitrap', lc = 'C18', modification = None, mass_tag = None, sample_prep = 'underivatized', ms1_trap = 'orbitrap', accurate_ms1 = True)
    mapping = pd.DataFrame({'Mass': [round(ions['[M+H]+'], 4)] * 2, 'RT': [30.25, 31.13], 'glycan': glycans})
    labelled, unlabelled = pl.label_inputs(inputs, mapping)
    assert labelled['spec_id'].tolist() == [0, 2] and labelled['glycan'].tolist() == glycans and unlabelled['spec_id'].tolist() == [1]
    assert [r['status'] for r in labelled.attrs['map_rows']] == ['labelled', 'labelled']
    labelled, _ = pl.label_inputs(inputs.iloc[:4], mapping)
    assert labelled['spec_id'].tolist() == [0] and [r['status'] for r in labelled.attrs['map_rows']] == ['labelled', 'isobar_nearer']


def test_label_inputs_precursor_only():
    # An input without a peak more than 5 m/z from its precursor holds the isolated precursor alone and labels nothing, though a row with RT labels inputs
    # below crumbs_thresh: of two isomers' rows only the one whose input holds fragments is labelled, the other says why not
    import training.pipeline_labels as pl
    glycans = ['Gal(b1-3)[GlcNAc(b1-6)]GalNAc', 'Gal(b1-4)GlcNAc(b1-6)GalNAc']
    peaks = [{587.23: 100.0, 588.24: 20.0, 584.9: 3.0}, {384.15: 100.0, 425.18: 50.0, 587.23: 10.0}]
    inputs = pd.DataFrame({'spec_id': range(2), 'RT': [10.0, 12.0], 'intensity': 1e5, 'peak_d': peaks, 'rt_range': [(10.0, 10.0), (12.0, 12.0)], 'num_spectra': 3,
                           'composition': [{'Hex': 1, 'HexNAc': 2}] * 2, 'charge': [1, 1], 'annotation_score': 0.0, 'model_input': [np.zeros((3, 1), np.float32)] * 2,
                           'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 2}, index = pd.Index([587.2305, 587.2305], name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'other', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    mapping = pd.DataFrame({'Mass': [587.2305, 587.2305], 'RT': [10.0, 12.0], 'glycan': glycans})
    labelled, unlabelled = pl.label_inputs(inputs, mapping)
    assert labelled['spec_id'].tolist() == [1] and labelled['glycan'].tolist() == [glycans[1]] and len(unlabelled) == 1
    assert [r['status'] for r in labelled.attrs['map_rows']] == ['precursor_only', 'labelled']


def test_label_inputs_own_rt():
    # Mapping RTs read in the run itself (rt_own, from a map's RT_<run> column) are never dropped: each composition's strongest input sits 3-20 min from
    # its row (another peak of it), which scatters the anchors past the drop rule, yet the weak inputs 0.2 min from the rows are the mapped peaks
    import training.pipeline_labels as pl
    glycans = ['Gal(b1-4)GlcNAc', 'Gal(b1-4)Glc', 'GlcNAc(b1-4)GlcNAc', 'Fuc(a1-2)Gal(b1-4)Glc', 'Gal(b1-4)Gal(b1-4)Glc', 'Neu5Ac(a2-3)Gal(b1-4)Glc']
    comps = [{'Hex': 1, 'HexNAc': 1}, {'Hex': 2}, {'HexNAc': 2}, {'Hex': 2, 'dHex': 1}, {'Hex': 3}, {'Hex': 2, 'Neu5Ac': 1}]
    masses, rts, off = [100.0 * (k + 1) for k in range(6)], [10.0 * (k + 1) for k in range(6)], [3.0, -5.0, 8.0, -12.0, 15.0, 20.0]
    inputs = pd.DataFrame({'spec_id': range(12), 'RT': [t + 0.2 for t in rts] + [t + o for t, o in zip(rts, off)], 'intensity': [1e4] * 6 + [1e6] * 6,
                           'peak_d': [{50.0: 1.0}] * 12, 'rt_range': [(0.0, 0.0)] * 12, 'num_spectra': 3, 'composition': comps * 2, 'charge': 1,
                           'annotation_score': 12.0, 'model_input': [np.zeros((3, 1), np.float32)] * 12, 'RT2': 0.3, 'glycan_type': 1,
                           'compositional_vector': [np.zeros(12)] * 12}, index = pd.Index(masses * 2, name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'other', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    mapping = pd.DataFrame({'Mass': masses, 'RT': rts, 'glycan': glycans})
    labelled, _ = pl.label_inputs(inputs, mapping)
    assert labelled.attrs['rt_alignment'] == 'dropped' and sorted(labelled['spec_id']) == list(range(6, 12))
    labelled, _ = pl.label_inputs(inputs, mapping.assign(rt_own = True))
    assert labelled.attrs['rt_alignment'] == 'none' and sorted(labelled['spec_id']) == list(range(6)) and (labelled['rt_error'].abs() < 0.3).all()

def test_label_inputs_drift_terms():
    # The anchors of a run's drift as one run gave them: the neutral ones within 0.1 min of the median offset, three Neu5Gc ones too, while three Neu5Ac
    # ones (their composition's strongest input another peak) sit 0.6-1.6 min later. The robust fit takes an acid term of +0.7 min from those three, which
    # moves every sialylated row off its peak; it brings no more anchors closer than it pushes away, so it is left out and every row sits within 0.05 min
    # of the median shift. A row with rt_own neither anchors nor moves, and each row's RT on the run is recorded (run_rt)
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_composition
    rts = [15.97, 17.5, 20.18, 22.02, 20.5, 18.0, 18.26, 17.83, 20.0, 15.22, 19.45, 19.08, 20.69, 19.57, 17.7, 19.88, 21.22, 18.05, 17.87, 22.96, 23.04, 22.22,
           24.42, 23.53, 24.86]
    offsets = [-0.093, -0.095, -0.041, -0.102, -0.082, -0.072, -0.092, -0.059, -0.042, -0.076, -0.183, -0.096, -0.022, -0.05, -0.096, -0.106, -0.036, -0.058,
               -0.079, -0.099, 0.63, -0.106, 1.069, -0.064, 1.561]
    acid = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 2]
    # Linear chains of distinct compositions: lactosamine units, extra galactoses and a fucose on a reducing-end glucose
    chains = [(f, m, h) for f in (0, 1) for m in range(5) for h in range(3) if m + h > 0]
    chain = lambda f, m, h: ('Fuc(a1-2)' if f else '') + 'Gal(b1-4)GlcNAc(b1-3)' * m + 'Gal(b1-4)' * h + 'Glc'
    sialic = iter(['Neu5Gc(a2-3)', 'Neu5Gc(a2-3)', 'Neu5Gc(a2-3)', 'Neu5Ac(a2-3)', 'Neu5Ac(a2-3)', 'Neu5Ac(a2-8)Neu5Ac(a2-3)'])
    glycans = [chain(*chains[k]) if n == 0 else next(sialic) + chain(0, *chains[k][1:]) for k, n in enumerate(acid)]
    # A Neu5Gc composition the map lists as two isomers (no anchor), and a neutral row read in the run itself at 30.0
    glycans += ['Neu5Gc(a2-3)' + chain(0, 4, 2), 'Neu5Gc(a2-6)' + chain(0, 4, 2), chain(1, 4, 2)]
    map_rts = rts + [21.0, 23.0, 30.0]
    run_rts = [t + o for t, o in zip(rts, offsets)] + [21.0 - 0.08, 23.0 - 0.08, 30.0]
    masses = [300.0 + 37 * k for k in range(len(glycans))]
    masses[26] = masses[25]
    comps = [glycan_to_composition(g) for g in glycans]
    inputs = pd.DataFrame({'spec_id': range(len(glycans)), 'RT': run_rts, 'intensity': 1e5, 'peak_d': [{50.0: 1.0}] * len(glycans), 'rt_range': [(t, t) for t in run_rts],
                           'num_spectra': 3, 'composition': comps, 'charge': 1, 'annotation_score': 12.0, 'model_input': [np.zeros((3, 1), np.float32)] * len(glycans),
                           'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * len(glycans)}, index = pd.Index(masses, name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'linear', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    mapping = pd.DataFrame({'Mass': masses, 'RT': map_rts, 'glycan': glycans, 'rt_own': [False] * 27 + [True]})
    labelled, _ = pl.label_inputs(inputs, mapping)
    assert labelled.attrs['rt_anchors'] == 25 and abs(labelled.attrs['rt_shift'] - np.median(offsets)) < 0.05
    run_rt = [r['run_rt'] for r in labelled.attrs['map_rows']]
    assert np.allclose(run_rt[:27], np.array(map_rts[:27]) + np.median(offsets), atol = 0.05) and run_rt[27] == 30.0
    # (the Neu5Ac inputs 1.1 and 1.6 min after their rows are other peaks; the Neu5Gc isomer and the own row are labeled at their peaks)
    assert sorted(labelled['spec_id']) == [k for k in range(len(glycans)) if k not in (22, 24)]
    assert (labelled.set_index('spec_id').loc[[25, 26, 27], 'rt_error'].abs() < 0.01).all()


def test_label_inputs_past_anchors():
    # Twelve anchors from 10 to 32 min drift by 1 - 0.1 x RT; a row 13 min past the last one (no anchor: its composition has an isomer row) is held at
    # the drift of 32 min, -2.2, while its peak sits 0.8 min earlier, still inside rt_window: it is labeled there, and its run_rt is that peak, not the
    # held RT (rows inside the anchors' range keep the drift)
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_composition
    chain = lambda m, h: 'Gal(b1-4)GlcNAc(b1-3)' * m + 'Gal(b1-4)' * h + 'Glc'
    glycans = [chain(m, h) for m in range(2, 5) for h in range(4)] + ['Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc', 'Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)Glc']
    map_rts = [10.0 + 2 * k for k in range(12)] + [20.5, 45.0]
    run_rts = [t + 1 - 0.1 * t for t in map_rts[:13]] + [45.0 - 2.2 - 0.8]
    masses = [300.0 + 37 * k for k in range(13)] + [300.0 + 37 * 12]
    inputs = pd.DataFrame({'spec_id': range(len(glycans)), 'RT': run_rts, 'intensity': 1e5, 'peak_d': [{50.0: 1.0}] * len(glycans), 'rt_range': [(t, t) for t in run_rts],
                           'num_spectra': 3, 'composition': [glycan_to_composition(g) for g in glycans], 'charge': 1, 'annotation_score': 12.0,
                           'model_input': [np.zeros((3, 1), np.float32)] * len(glycans), 'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * len(glycans)},
                          index = pd.Index(masses, name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'linear', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    labelled, _ = pl.label_inputs(inputs, pd.DataFrame({'Mass': masses, 'RT': map_rts, 'glycan': glycans}))
    assert labelled.attrs['rt_alignment'] == 'model' and labelled.attrs['rt_anchors'] == 12
    assert labelled.set_index('spec_id').loc[13, 'glycan'] == glycans[13]
    run_rt = [r['run_rt'] for r in labelled.attrs['map_rows']]
    assert np.allclose(run_rt[:13], run_rts[:13], atol = 0.01) and abs(run_rt[13] - run_rts[13]) < 1e-9


def test_label_inputs_own_anchors():
    # A run whose map rows carry its own RTs (RT_<run>, rt_own) for all but two rows, each 0.6 min after the map's RT (map_rt), as are the peaks of the
    # other two. The two rows' inputs alone are too few to anchor a shift (they stay at their map RT); with each own row anchoring by its own RT minus
    # its map RT, they move 0.6 min onto their peaks, while the own rows keep their RTs
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_composition
    chain = lambda m, h: 'Gal(b1-4)GlcNAc(b1-3)' * m + 'Gal(b1-4)' * h + 'Glc'
    glycans = [chain(m, h) for m in range(2, 5) for h in range(3)]
    map_rts = [10.0 + 2 * k for k in range(9)]
    run_rts = [t + 0.6 for t in map_rts]
    masses = [300.0 + 37 * k for k in range(9)]
    own = [True] * 7 + [False] * 2
    inputs = pd.DataFrame({'spec_id': range(9), 'RT': run_rts, 'intensity': 1e5, 'peak_d': [{50.0: 1.0}] * 9, 'rt_range': [(t, t) for t in run_rts], 'num_spectra': 3,
                           'composition': [glycan_to_composition(g) for g in glycans], 'charge': 1, 'annotation_score': 12.0,
                           'model_input': [np.zeros((3, 1), np.float32)] * 9, 'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 9},
                          index = pd.Index(masses, name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'linear', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    mapping = pd.DataFrame({'Mass': masses, 'RT': [r if o else t for r, t, o in zip(run_rts, map_rts, own)], 'glycan': glycans, 'rt_own': own})
    labelled, _ = pl.label_inputs(inputs, mapping)
    assert labelled.attrs['rt_alignment'] == 'none' and labelled.attrs['rt_anchors'] == 2
    assert np.allclose([r['run_rt'] for r in labelled.attrs['map_rows']], run_rts[:7] + map_rts[7:])
    labelled, _ = pl.label_inputs(inputs, mapping.assign(map_rt = map_rts))
    assert labelled.attrs['rt_alignment'] == 'median' and labelled.attrs['rt_anchors'] == 9 and abs(labelled.attrs['rt_shift'] - 0.6) < 1e-9
    assert np.allclose([r['run_rt'] for r in labelled.attrs['map_rows']], run_rts) and sorted(labelled['spec_id']) == list(range(9))


def test_label_inputs_own_anchors_acid_drift():
    # A run whose sialylated glycans elute 1.2 min later per Neu5Ac against the map than its neutral ones: its own rows (RT_<run>) anchor a drift with an
    # acid term, but three trisialylated ones sit at their map RT (carried over from another run), and the map's other two rows anchor by their inputs.
    # The whole-map check judges each own row against the drift, not the anchors' median: the mono- and disialylated rows count as placed and the three off
    # the drift do not, so the drift stays and the disialylated row without an own RT is labeled on its peak (by the median, the three counted and the
    # sialylated ones did not, the map went to the median and that row sat 2.4 min before its peak)
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_composition
    chain = lambda m, h: 'Gal(b1-4)GlcNAc(b1-3)' * m + 'Gal(b1-4)' * h + 'Glc'
    neutral = [chain(m, h) for m in range(1, 4) for h in range(3)]
    glycans = neutral[:8] + ['Neu5Ac(a2-3)' + g for g in neutral[:3]] + ['Neu5Ac(a2-8)Neu5Ac(a2-3)' + g for g in neutral[:4]]
    glycans += ['Neu5Ac(a2-8)Neu5Ac(a2-8)Neu5Ac(a2-3)' + g for g in neutral[:3]] + [neutral[8], 'Neu5Ac(a2-8)Neu5Ac(a2-3)' + neutral[4]]
    acid = [0] * 8 + [1] * 3 + [2] * 4 + [3] * 3 + [0, 2]
    jitter = [0.04, -0.06, 0.08, -0.02, 0.06, -0.08, 0.02, -0.04, 0.05, -0.05, 0.03, -0.03, 0.07, -0.07, 0.04, 0.0, 0.0, 0.0, 0.01, -0.01]
    map_rts = [10.0 + 0.25 * k for k in range(20)]
    run_rts = [t + j + (1.2 * a if a < 3 else 0.0) for t, j, a in zip(map_rts, jitter, acid)]
    masses = [300.0 + 37 * k for k in range(20)]
    own = [True] * 18 + [False] * 2
    inputs = pd.DataFrame({'spec_id': [0, 1], 'RT': run_rts[18:], 'intensity': 1e5, 'peak_d': [{50.0: 1.0}] * 2, 'rt_range': [(t, t) for t in run_rts[18:]],
                           'num_spectra': 3, 'composition': [glycan_to_composition(g) for g in glycans[18:]], 'charge': 1, 'annotation_score': 12.0,
                           'model_input': [np.zeros((3, 1), np.float32)] * 2, 'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 2},
                          index = pd.Index(masses[18:], name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'linear', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    mapping = pd.DataFrame({'Mass': masses, 'RT': [r if o else t for r, t, o in zip(run_rts, map_rts, own)], 'map_rt': map_rts, 'glycan': glycans, 'rt_own': own})
    labelled, _ = pl.label_inputs(inputs, mapping)
    assert labelled.attrs['rt_alignment'] == 'model' and labelled.attrs['rt_anchors'] == 20
    assert sorted(labelled['spec_id']) == [0, 1] and (labelled['rt_error'].abs() < 0.1).all()
    assert np.allclose([r['run_rt'] for r in labelled.attrs['map_rows']][:18], run_rts[:18])


def test_label_inputs_own_anchors_per_map():
    # A run reading an N-glycan map and an O-glycan map whose RTs come from different reference runs: the N map's own rows (RT_<run>) sit 0.9 min before
    # their map RT, the O map's two own rows on theirs. Five anchors give one median, -0.88, which put the O map's a2-6 / a2-3 isomer pair 0.9 min early,
    # so the a2-6 isomer's peak was labeled with the a2-3 isomer; each map's own anchors set its own intercept, and both isomers are labeled on their peaks
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_composition
    chain = lambda m, h: 'Gal(b1-4)GlcNAc(b1-3)' * m + 'Gal(b1-4)' * h + 'Glc'
    glycans = [chain(m, 1) for m in range(1, 4)] + ['Gal(b1-3)GalNAc', 'GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc']
    map_rts = [18.0, 19.5, 21.0, 10.0, 11.0, 12.6, 13.4]
    run_rts = [17.08, 18.6, 20.12, 10.03, 10.97, 12.62, 13.38]
    masses = [700.0, 1065.0, 1430.0, 384.15, 587.23, 675.25, 675.25]
    own = [True] * 5 + [False] * 2
    inputs = pd.DataFrame({'spec_id': [0, 1], 'RT': run_rts[5:], 'intensity': 1e5, 'peak_d': [{50.0: 1.0}] * 2, 'rt_range': [(t, t) for t in run_rts[5:]],
                           'num_spectra': 3, 'composition': [glycan_to_composition(g) for g in glycans[5:]], 'charge': 1, 'annotation_score': 12.0,
                           'model_input': [np.zeros((3, 1), np.float32)] * 2, 'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 2},
                          index = pd.Index(masses[5:], name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'linear', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    mapping = pd.DataFrame({'Mass': masses, 'RT': [r if o else t for r, t, o in zip(run_rts, map_rts, own)], 'map_rt': map_rts, 'glycan': glycans, 'rt_own': own,
                            'map_file': ['N.csv'] * 3 + ['O.csv'] * 4})
    labelled, _ = pl.label_inputs(inputs, mapping)
    assert list(labelled.sort_values('spec_id')['glycan']) == [pl.canonicalize_iupac(g) for g in glycans[5:]] and (labelled['rt_error'].abs() < 0.1).all()
    assert labelled.attrs['rt_alignment'] == 'model' and labelled.attrs['rt_anchors'] == 5
    assert np.allclose([r['run_rt'] for r in labelled.attrs['map_rows']][5:], run_rts[5:], atol = 0.1)


def test_label_inputs_map_intercepts():
    # A run reading two maps whose RTs come from different reference runs elutes 0.2 min after one map's RTs (7 anchors) and 2.5 min after the other's
    # (5 anchors). One shift (the median of the 7 agreeing anchors) leaves the second map's rows 2.3 min off their peaks; an intercept per map (>= 5
    # anchors each) puts every row within 0.1 min of its input
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_composition
    chain = lambda f, m, h: ('Fuc(a1-2)' if f else '') + 'Gal(b1-4)GlcNAc(b1-3)' * m + 'Gal(b1-4)' * h + 'Glc'
    glycans = [chain(f, m, h) for f in (0, 1) for m in range(3) for h in (1, 2)]
    map_rts = [20.0 + 0.4 * k for k in range(12)]
    offsets = [0.2, 0.24, 0.17, 0.25, 0.15, 0.22, 0.18, 2.5, 2.54, 2.46, 2.52, 2.48]
    run_rts = [t + o for t, o in zip(map_rts, offsets)]
    masses = [300.0 + 37 * k for k in range(12)]
    inputs = pd.DataFrame({'spec_id': range(12), 'RT': run_rts, 'intensity': 1e5, 'peak_d': [{50.0: 1.0}] * 12, 'rt_range': [(t, t) for t in run_rts], 'num_spectra': 3,
                           'composition': [glycan_to_composition(g) for g in glycans], 'charge': 1, 'annotation_score': 12.0,
                           'model_input': [np.zeros((3, 1), np.float32)] * 12, 'RT2': 0.3, 'glycan_type': 1, 'compositional_vector': [np.zeros(12)] * 12},
                          index = pd.Index(masses, name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'linear', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    mapping = pd.DataFrame({'Mass': masses, 'RT': map_rts, 'glycan': glycans})
    labelled, _ = pl.label_inputs(inputs, mapping)
    assert labelled.attrs['rt_alignment'] == 'median' and sorted(labelled['spec_id']) == list(range(7))
    labelled, _ = pl.label_inputs(inputs, mapping.assign(map_file = ['a.csv'] * 7 + ['b.csv'] * 5))
    assert labelled.attrs['rt_alignment'] == 'model' and sorted(labelled['spec_id']) == list(range(12)) and (labelled['rt_error'].abs() < 0.1).all()


def test_label_inputs_whole_map_check():
    # Five compositions the map lists once anchor the shift, but each one's strongest input is an isomer the map does not list, 2.4-2.6 min after the
    # mapped peak (a weak input sits on the row): their median moves the map 2.5 min, where the four compositions it lists as two isomers have no input
    # within 1 min. Without a shift 13 rows have a passing input of their composition within the window against 5 with it, so the map stays where it is
    # and the rows are labeled on their peaks
    import training.pipeline_labels as pl
    from glycowork.motif.tokenization import glycan_to_composition
    chain = lambda m, h, link: 'Gal(b1-4)GlcNAc(b1-3)' * m + f'Gal(b1-{link})' * h + 'Glc'
    glycans = [chain(m, 1, 4) for m in range(5)] + [chain(m, 2, link) for m in range(4) for link in (4, 3)]
    masses = [300.0 + 37 * k for k in range(5)] + [600.0 + 37 * (k // 2) for k in range(8)]
    map_rts = [10.0, 14.0, 18.0, 22.0, 26.0, 12.0, 13.0, 16.0, 17.0, 20.0, 21.0, 24.0, 25.0]
    run_rts = [t + o for t, o in zip(map_rts, [2.4, 2.5, 2.6, 2.5, 2.45])] + map_rts
    n = len(run_rts)
    inputs = pd.DataFrame({'spec_id': range(n), 'RT': run_rts, 'intensity': [1e6] * 5 + [1e4] * 5 + [1e5] * 8, 'peak_d': [{50.0: 1.0}] * n,
                           'rt_range': [(t, t) for t in run_rts], 'num_spectra': 3, 'composition': [glycan_to_composition(g) for g in glycans[:5] + glycans], 'charge': 1,
                           'annotation_score': 12.0, 'model_input': [np.zeros((3, 1), np.float32)] * n, 'RT2': 0.3, 'glycan_type': 1,
                           'compositional_vector': [np.zeros(12)] * n}, index = pd.Index(masses[:5] + masses, name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'linear', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized')
    labelled, _ = pl.label_inputs(inputs, pd.DataFrame({'Mass': masses, 'RT': map_rts, 'glycan': glycans}))
    assert labelled.attrs['rt_alignment'] == 'none' and labelled.attrs['rt_shift'] == 0.0 and labelled.attrs['rt_anchors'] == 5
    assert sorted(labelled['spec_id']) == list(range(5, n)) and (labelled['rt_error'].abs() < 0.01).all()


def test_member_spectra_repool(monkeypatch):
    # The member spectra run_inputs keeps of a pooled input re-pool to the input the model got: their summed binned intensities, normalized, and the mean
    # of their m/z remainders over every member (one without a peak in the binned range counts too)
    import training.pipeline_labels as pl
    df = pd.DataFrame({'m/z': [900.3, 900.31, 900.29], 'RT': [10.0, 10.1, 10.2], 'intensity': [1e5, 2e5, 5e4],
                       'peak_d': [{204.087: 100.0, 366.14: 50.0}, {204.09: 80.0, 528.19: 20.0, 2990.0: 1.0}, {3500.0: 10.0}]})
    pooled = condense_dataframe(df.copy())
    monkeypatch.setattr(pl, 'wrap_inference', lambda *args, **kwargs: pooled.assign(spec_id = range(len(pooled))))
    monkeypatch.setattr(pl, 'load_spectra_filepath', lambda *args, **kwargs: df)
    row = pl.run_inputs('run.cc', 'N').iloc[0]
    b, r = np.zeros(2048), np.zeros(2048)
    for m in row['member_inputs']:
        b[m[0].astype(int)] += m[1]
        r[m[0].astype(int)] += m[2]
    pb, pr = np.zeros(2048), np.zeros(2048)
    pb[row['model_input'][0].astype(int)], pr[row['model_input'][0].astype(int)] = row['model_input'][1], row['model_input'][2]
    assert len(row['member_inputs']) == 3 and np.allclose(b / b.sum(), pb, atol = 1e-6) and np.allclose(r / 3, pr, atol = 1e-5)
    assert np.allclose(row['member_rts'], [10.0, 10.1, 10.2]) and 'binned_intensities' not in row.index and 'member_peaks' not in row.index


def test_label_run_rivals_and_settings(monkeypatch):
    # A labeled spectrum keeps its other candidate compositions (negatives for a composition-level loss, rival_mapped where the mapping lists them there
    # too) and the run's activation and survey scan analyzer
    import training.pipeline_labels as pl
    comps = [{'Hex': 3, 'HexNAc': 2}, {'Hex': 2, 'HexNAc': 2, 'dHex': 1}]
    inputs = pd.DataFrame({'spec_id': [0, 0], 'RT': [20.0, 20.0], 'intensity': [1e5, 1e5], 'peak_d': [{500.0: 1.0}] * 2, 'rt_range': [(20.0, 20.0)] * 2,
                           'num_spectra': [3, 3], 'composition': comps, 'charge': [1, 1], 'annotation_score': [12.0, 5.0],
                           'binned_intensities': [np.eye(1, 2048, 300).ravel()] * 2, 'mz_remainder': [np.zeros(2048)] * 2, 'RT2': [0.5] * 2, 'glycan_type': 1,
                           'compositional_vector': [np.ones(12), np.zeros(12)]}, index = pd.Index([911.33, 911.35], name = 'm/z'))
    inputs.attrs.update(mode = 'negative', trap = 'orbitrap', lc = 'PGC', modification = 'reduced', mass_tag = None, sample_prep = 'underivatized',
                        activation = 'HCD', ms1_trap = 'orbitrap')
    monkeypatch.setattr(pl, 'wrap_inference', lambda *args, **kwargs: inputs.copy())
    monkeypatch.setattr(pl, 'load_spectra_filepath', lambda *args, **kwargs: pd.DataFrame({'activation': ['HCD']}))
    mapping = pd.DataFrame({'Mass': [911.33], 'RT': [20.0], 'glycan': ['Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']})
    labelled, unlabelled = pl.label_run('run.cc', mapping, 'N')
    assert len(labelled) == 1 and unlabelled.empty and labelled['activation'].iloc[0] == 'HCD' and labelled['ms1_trap'].iloc[0] == 'orbitrap'
    assert labelled['rival_compositions'].iloc[0] == [stringify_dict(comps[1])] and labelled['rival_scores'].iloc[0] == [5.0]
    assert labelled['rival_mapped'].iloc[0] == [False] and np.array_equal(labelled['rival_vectors'].iloc[0][0], np.zeros(12))


def test_run_inputs_activation_split(monkeypatch):
    # A run with CID and HCD scans of its precursors gives the inputs of each activation's spectra, their pooled spectra numbered apart; a run of one
    # activation goes to wrap_inference whole
    import training.pipeline_labels as pl
    loaded = pd.DataFrame({'m/z': [900.3, 900.3, 911.3], 'RT': [10.0, 10.0, 12.0], 'activation': ['CID', 'HCD', 'CID']})
    calls = []

    def wrap(path, glycan_class, _loaded = None, **kwargs):
        calls.append(_loaded['activation'].tolist())
        out = pd.DataFrame({'spec_id': range(len(_loaded)), 'binned_intensities': [np.eye(1, 2048, 300).ravel()] * len(_loaded),
                            'mz_remainder': [np.zeros(2048)] * len(_loaded)}, index = pd.Index(_loaded['m/z'].values, name = 'm/z'))
        out.attrs.update(mode = 'negative', activation = _loaded['activation'].iloc[0])
        return out

    monkeypatch.setattr(pl, 'wrap_inference', wrap)
    monkeypatch.setattr(pl, 'load_spectra_filepath', lambda *args, **kwargs: loaded)
    inputs = pl.run_inputs('run.cc', 'N')
    assert calls == [['CID', 'CID'], ['HCD']] and inputs['activation'].tolist() == ['CID', 'CID', 'HCD'] and inputs['spec_id'].tolist() == [0, 1, 2]
    assert inputs.attrs['mode'] == 'negative' and inputs.attrs['activation'] is None
    calls.clear()
    monkeypatch.setattr(pl, 'load_spectra_filepath', lambda *args, **kwargs: loaded.assign(activation = 'CID'))
    inputs = pl.run_inputs('run.cc', 'N')
    assert calls == [['CID'] * 3] and 'activation' not in inputs.columns and inputs.attrs['activation'] == 'CID'


def test_carriers_of_one_mass():
    # [M+K]+ of a glycan with a dHex weighs what [M+Na]+ of the one with a Hex in its place does (0.02 Da): in a run of both carriers both are candidates, but for a
    # precursor whose MS spectrum lacks the first glycan's [M+Na]+
    comp_map, df_use, topo_map = create_struct_maps(df_glycan, ['N'], phylo_level = 'Class', phylo_filter = 'Mammalia')
    with_dhex, with_hex = ({'Hex': 4, 'HexNAc': 2, 'dHex': 1}, {'Hex': 5, 'HexNAc': 2})
    sodium, potassium = mass_dict['Na+'], mass_dict['K+']
    mz = composition_to_mass(with_hex, modification = '2AB') + sodium
    survey = lambda *peaks: (np.zeros(1), np.array([m for m, _ in peaks], dtype = np.float32), np.array([i for _, i in peaks], dtype = np.float32), np.array([0, len(peaks)]))
    found = lambda survey: {stringify_dict(c) for c in assign_candidate_structures(pd.DataFrame({'m/z': [mz], 'peak_d': [{300.0: 1.0, 900.0: 0.5}]}), df_use, comp_map, topo_map, 0.48, 'positive', 0,
                                                                                   modification = '2AB', max_charge = 3, adducts = ['K+', 'Na+'], survey = survey)['composition'] if isinstance(c, dict)}
    both, partner = {stringify_dict(with_dhex), stringify_dict(with_hex)}, mz + sodium - potassium
    assert both <= found(None) and both <= found(survey((mz, 10.0), (partner, 200.0))) and both <= found(survey((partner, 200.0)))
    alone = found(survey((mz, 200.0), (partner, 1.0)))
    assert stringify_dict(with_hex) in alone and stringify_dict(with_dhex) not in alone


def test_charge_carrier_candidates():
    # A sodiated permethylated run (free reducing end, adducts Na+) with accurate survey scans (ms1_ppm): every charge is carried by Na+, so Man5 [M+2Na]2+ 801.3864 is no
    # Hex1HexNAc1Neu5Ac3 [M+Na+H]2+ (8 ppm off) and FM3 [M+2Na]2+ 684.3261 no Hex6HexNAc2dHex1P1 [M+Na+2H]3+ (0.33 Da off), the matches tried first before;
    # and a match within ms1_ppm replaces an in-class one further off: Hex5HexNAc2Neu5Ac1 [M+Na+H]2+ 970.9818 is no Hex5HexNAc3P1 [M+2Na]2+ (43 ppm off)
    comp_map, df_use, topo_map = create_struct_maps(df_glycan, ['N'], filter_out = {'HexA'}, phylo_level = 'Class', phylo_filter = 'Mammalia')
    peaks = {300.0: 1.0, 1500.0: 0.5}
    candidates = lambda ms1_ppm: assign_candidate_structures(pd.DataFrame({'m/z': [801.3864, 684.3261, 970.9818], 'peak_d': [peaks] * 3}), df_use, comp_map, topo_map,
                                                             0.5, 'positive', 0, modification = None, sample_prep = 'permethylated', max_charge = 4, ms1_ppm = ms1_ppm,
                                                             adducts = ['Na+'])
    out = candidates(20)
    found = {(s, stringify_dict(c), z) for s, c, z in zip(out['spec_id'], out['composition'], out['charge'])}
    assert (0, 'Hex5HexNAc2', 2) in found and (1, 'Hex3HexNAc2dHex1', 2) in found and (2, 'Hex5HexNAc2Neu5Ac1', 2) in found
    assert not {f for f in found if f[1] in ('Hex1HexNAc1Neu5Ac3', 'Hex6HexNAc2dHex1P1', 'Hex5HexNAc3P1')}
    # Without accurate survey scans the first match within 0.5 Da stays
    out = candidates(None)
    assert 'Hex5HexNAc3P1' in {stringify_dict(c) for s, c in zip(out['spec_id'], out['composition']) if s == 2}
    # A native O-methyl is one of a permethylated glycan's methyls: the methylated twin of a database composition weighs the same and yields to it, a methylated
    # composition without a twin stays; deuteropermethylated, a native methyl is 3.019 lighter than the label's, and the twin keeps its own m/z
    comps = [{'Hex': 5, 'HexNAc': 4, 'dHex': 1}, {'Hex': 5, 'HexNAc': 4, 'dHex': 1, 'Me': 1}, {'Hex': 3, 'HexNAc': 2, 'Me': 1}]
    pool = pd.DataFrame({'comp_str': [stringify_dict(c) for c in comps], 'Composition': comps})
    structures = dict(zip(pool['comp_str'], ['Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
                                             'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)ManOMe(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
                                             'Man(a1-3)[ManOMe(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']))
    named = lambda c, prep: {stringify_dict(x) for x in assign_candidate_structures(pd.DataFrame({'m/z': [composition_to_mass(c, sample_prep = prep) / 2 + PROTON_MASS], 'peak_d': [peaks]}),
                                                                                    pool, structures, {}, 0.5, 'positive', 0, modification = None, sample_prep = prep, max_charge = 4, ms1_ppm = 20)['composition'] if x}
    assert named(comps[0], 'permethylated') == {'Hex5HexNAc4dHex1'} and named(comps[2], 'permethylated') == {'Hex3HexNAc2Me1'}
    assert named(comps[1], 'deuteropermethylated') == {'Hex5HexNAc4Me1dHex1'}


def test_divalent_ion_mzs():
    # A divalent cation takes the place of two protons, whatever glycowork's get_ion_mzs makes of it (before 1.13.0 one charge, [M+Ca2+H]2+): the ion's name, its
    # m/z, the least mass that carries its charge, and every other ion as glycowork gives it
    masses = np.array([800.0, 1234.433])
    ions = get_ion_mzs(masses, max_charge = 4, adducts = ['Na+', 'Ca2+', 'Mg2+'], min_mass = {2: 900, 3: 1500})
    assert [i for i in ions if 'Ca' in i] == ['[M+Ca-H]+', '[M+Ca]2+', '[M+Ca+H]3+', '[M+Ca+2H]4+'] and '[M+Mg]2+' in ions
    assert np.allclose(ions['[M+Ca-H]+'], masses + mass_dict['Ca2+'] - PROTON_MASS) and np.allclose(ions['[M+Ca]2+'], [np.nan, (masses[1] + mass_dict['Ca2+']) / 2], equal_nan = True)
    assert np.isnan(ions['[M+Ca+H]3+']).all() and np.allclose(ions['[M+Ca+2H]4+'], (masses + mass_dict['Ca2+'] + 2 * PROTON_MASS) / 4)
    assert abs(mass_dict['Ca2+'] - (39.962591 - 2 * ELECTRON_MASS)) < 1e-5 and abs(mass_dict['Mg2+'] - (23.985042 - 2 * ELECTRON_MASS)) < 1e-5
    assert get_ion_mzs(1234.433, max_charge = -2, adducts = 'Ca2+')['[M+Ca-3H]-'] == pytest.approx(1234.433 + mass_dict['Ca2+'] - 3 * PROTON_MASS)
    sodium = glycowork_get_ion_mzs(1234.433, max_charge = 3, adducts = ['Na+'])
    assert {k: v for k, v in get_ion_mzs(1234.433, max_charge = 3, adducts = ['Na+', 'Ca2+']).items() if 'Ca' not in k} == sodium


def test_divalent_cations():
    # Orbitrap survey scans tell a glycan's [M+Ca]2+ from its [M+K+H]2+, 4.5 mDa above, at the run's calibration (here +2 ppm): it is named by its own cation and
    # counts for its glycan, whose rows the run's narrow calibration keeps, while a K+ ion stays one. Without them both read as K+
    glycans = ['Man(a1-3)[Man(a1-6)]Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-3)[Man(a1-6)]Man(a1-6)[Man(a1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc']
    ion = lambda g, carrier: (composition_to_mass(get_comp(g)) + {'H': 2 * PROTON_MASS, 'Ca': mass_dict['Ca2+'], 'K': mass_dict['K+'] + PROTON_MASS}[carrier]) / 2 * (1 + 2e-6)
    kwargs = dict(mode = 'positive', modification = None, permitted_charges = [2])

    def reads(center):
        RUN_CENTER.set(center)
        return [mass_check(ion(glycans[0], c), glycans[0], **kwargs)[0] / ion(glycans[0], c) * 1e6 - 1e6 for c in ('H', 'Ca', 'K')]

    assert np.allclose(contextvars.copy_context().run(reads, 2.0), -2, atol = 0.1)
    assert np.allclose(contextvars.copy_context().run(reads, None), [-2, 5, -2], atol = 0.1)
    row = lambda g, c, rt, n: {'m/z': ion(g, c), 'predictions': [(g, 0.9)], 'composition': get_comp(g), 'num_spectra': n, 'charge': 2, 'RT': rt, 'rel_abundance': 1e6, 'top_fragments': [366.14, 528.19],
                               'peak_d': {366.14: 100.0, 528.19: 50.0}, 'annotation_score': 12.0, 'evidence': 'strong', 'top1_pred': g, 'adduct': {'H': None, 'Ca': 'Ca2+', 'K': 'K+'}[c]}
    rows = pd.DataFrame([row(glycans[0], 'H', 20.0, 5), row(glycans[0], 'Ca', 20.0, 8), row(glycans[1], 'H', 25.0, 5), row(glycans[1], 'K', 25.0, 3)]).set_index('m/z')
    rows.attrs['precursor_calibration'] = (2.0, 2.0)

    def finalised(center):
        RUN_CENTER.set(center)
        return finalise_predictions(rows.copy(), False, 'positive', None, None, 300, 1.0, glycan_class = 'N', accurate_ms1 = True, ms1_ppm_floor = 3.0)[0]

    out = contextvars.copy_context().run(finalised, 2.0)
    assert dict(zip(out['top1_pred'], out['num_spectra'])) == dict(zip(glycans, (13, 8)))


def test_hexose_ladder_candidates(tmp_path):
    # Reduced glucose oligomers sit 0.05 Da from sulfated core 2 O-glycans (Hex4 667.23 / Hex1HexNAc2S1 667.18, Hex5 829.28 / Hex2HexNAc2S1 829.24): a spectrum
    # whose base peak is the 2,4A ion next to the reducing end (383 for Hex4, 545 for Hex5) with the next one (221, 383) among its top fragments is the 1-4 linked
    # chain, as the only candidate, also where the run's classes have the Hex composition (O); the sulfated core 2 (base peak M - Gal, 282 GlcNAc-6S) keeps its
    # composition, and so does a Hex4 spectrum without the ladder
    maps = create_struct_maps(df_glycan, ['N', 'O'], filter_out = {'HexA'}, phylo_level = 'Kingdom', phylo_filter = 'Animalia')
    spectra = [(667.28, {383.12: 100.0, 425.1: 20.0, 221.07: 18.0, 487.1: 15.0}), (829.35, {545.2: 100.0, 383.1: 30.0, 487.1: 12.0, 587.2: 10.0}),
               (667.26, {505.2: 100.0, 282.0: 10.0, 506.2: 12.0, 487.1: 5.0}), (667.27, {505.2: 100.0, 383.1: 40.0, 221.1: 30.0})]
    out = assign_candidate_structures(pd.DataFrame({'m/z': [m for m, _ in spectra], 'peak_d': [p for _, p in spectra]}), maps[1], maps[0], maps[2], 0.5, 'negative', 0)
    found = {s: {(stringify_dict(c), g, x) for k, c, g, x in zip(out['spec_id'], out['composition'], out['candidate_structure'], out['cross_class']) if k == s}
             for s in range(len(spectra))}
    assert found[0] == {('Hex4', 'Glc(a1-4)Glc(a1-4)Glc(a1-4)Glc', True)} and found[1] == {('Hex5', 'Glc(a1-4)Glc(a1-4)Glc(a1-4)Glc(a1-4)Glc', True)}
    assert out.loc[out['spec_id'] < 2, 'hexose_ladder'].all() and not out.loc[out['spec_id'] >= 2, 'hexose_ladder'].any()
    assert 'Hex1HexNAc2S1' in {c for c, _, _ in found[2]} and 'Hex1HexNAc2S1' in {c for c, _, _ in found[3]}
    # Hex10 flies as [M-2H]2-, its base peak and series at half their m/z: the chain with accurate survey scans, not on an ion trap's m/z
    rung = pd.DataFrame({'m/z': [819.2707], 'peak_d': [{677.22: 100.0, 596.19: 40.0, 1031.3: 20.0}]})
    out = assign_candidate_structures(rung.copy(), maps[1], maps[0], maps[2], 0.5, 'negative', 0, ms1_ppm = 20)
    assert out['hexose_ladder'].all() and {stringify_dict(c) for c in out['composition']} == {'Hex10'} and set(out['charge']) == {2}
    assert not assign_candidate_structures(rung.copy(), maps[1], maps[0], maps[2], 0.5, 'negative', 0)['hexose_ladder'].any()
    # the chains tell no glycan class, in a batch as in a run: O-glycan runs with a ladder (here its rungs alone, Hex4 to Hex8) are not made free glycans
    rungs = [(n * 162.0528 + 19.019, {n * 162.0528 - 265.091: 100.0, n * 162.0528 - 427.141: 30.0, **{k * 162.0528 + 17.0033: 12.0 - k for k in range(2, n)}}) for n in range(4, 9)]
    for name in ('a.mgf', 'b.mgf'):
        (tmp_path / name).write_text(''.join(f'BEGIN IONS\nTITLE=run.{i}.{i}.1\nRTINSECONDS={600 + 180 * (i // 4) + 3 * (i % 4)}\nPEPMASS={rungs[i // 4][0]:.4f} 1000\nCHARGE=1-\n' +
                                             ''.join(f'{m:.4f} {x}\n' for m, x in sorted(rungs[i // 4][1].items())) + 'END IONS\n' for i in range(20)))
    features, _ = wrap_inference_batch([str(tmp_path / 'a.mgf'), str(tmp_path / 'b.mgf')], 'O', 1.0)
    assert 'glycan_class' not in features.attrs['overrides'] and sum(set(c) == {'Hex'} for c in features['composition']) >= 4


def test_disodiated_precursor():
    # [M+H+2Na]3+ of a neutral N-glycan with a free reducing end lies 2 ppm from [M+3H]3+ of a tetrasialylated one: where the survey scans show the neutral
    # glycan's ions with fewer sodium ions below it (disodiated), it is not the sialylated one's and has no composition, while [M+2Na]2+ is the neutral glycan's
    comp_map, df_use, topo_map = create_struct_map(df_glycan, 'N')
    neutral, sialylated = {'Hex': 8, 'HexNAc': 7, 'dHex': 1}, {'Hex': 7, 'HexNAc': 3, 'Neu5Ac': 4}
    mzs = {z: composition_to_mass(neutral, modification = None) / z + PROTON_MASS + 2 * (mass_dict['Na+'] - PROTON_MASS) / z for z in (2, 3)}
    assert abs(composition_to_mass(sialylated, modification = None) / 3 + PROTON_MASS - mzs[3]) / mzs[3] * 1e6 < 5
    for z, disodiated, reads in ((3, True, (False, False)), (3, False, (False, True)), (2, True, (True, False)), (2, False, (False, True))):
        df = pd.DataFrame({'m/z': [mzs[z]], 'RT': [20.0], 'peak_d': [{366.1: 1.0, 1282.0: 0.5}], 'precursor_charge': [z], 'disodiated': [disodiated]})
        out = assign_candidate_structures(df, df_use, comp_map, topo_map, 0.5, 'positive', 0, modification = None, max_charge = 3, ms1_ppm = 20)
        comps = {stringify_dict(c) for c in out['composition'] if isinstance(c, dict)}
        assert (stringify_dict(neutral) in comps, stringify_dict(sialylated) in comps) == reads and np.allclose(out['m/z'], mzs[z], atol = 1e-6)


def test_settled_linkages():
    # An open sialic acid linkage is set where the row's own candidates agree on it, each for itself, and stays open where they do not or where there are none
    two = 'Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    sia = lambda a, b: two.replace('a2-3/6', a, 1).replace('a2-3/6', b)
    assert settled_linkages(two, [(two, 0.8)]) == two and settled_linkages(two, []) == two
    assert compare_glycans(settled_linkages(two, [(two, 0.8), (sia('a2-6', 'a2-6'), 0.05), (sia('a2-3', 'a2-3'), 0.01)]), sia('a2-6', 'a2-6'))
    assert settled_linkages(two, [(sia('a2-6', 'a2-6'), 0.05), (sia('a2-3', 'a2-3'), 0.05)]) == two
    one_open = settled_linkages(two, [(sia('a2-6', 'a2-6'), 0.05), (sia('a2-6', 'a2-3'), 0.05)])
    assert one_open.count('a2-3/6') == 1 and one_open.count('a2-6)') == 1
    # All other linkages stay as open as they are
    others = 'Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc(b1-2)Man(a1-3/6)[Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3/6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    settled = settled_linkages(others, [(others, 0.5), ('Fuc(a1-3)[Gal(b1-4)]GlcNAc(b1-2)Man(a1-6)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 0.4)])
    assert 'a2-3)' in settled and 'a1-3/4' in settled and 'b1-3/4' in settled and settled.count('a1-3/6') == 2
    # Reported rows: the open structure stays a prediction, and a run on the user's glycan list alone only reports listed ones
    hedge = 'Neu5Ac(a2-3/6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    a26 = hedge.replace('a2-3/6', 'a2-6')
    row = lambda g, rt, isomers: {'m/z': (composition_to_mass(get_comp(g), modification = 'reduced') - 2 * PROTON_MASS) / 2, 'predictions': [(g, 0.8)], 'composition': get_comp(g), 'num_spectra': 9,
                                  'charge': -2, 'RT': rt, 'rel_abundance': 1e6, 'top_fragments': [731.0], 'peak_d': {731.0: 100.0, 1113.0: 50.0}, 'annotation_score': 12.0, 'evidence': 'strong',
                                  'adduct': None, 'top1_pred': g, 'isomers': isomers}
    named = lambda rows, **kwargs: finalise_predictions(pd.DataFrame(rows).set_index('m/z'), True, 'negative', 'reduced', None, 300, 1.0, glycan_class = 'N', **kwargs)[0].sort_values('RT')
    out = named([row(hedge, 20.0, [(hedge, 0.8), (a26, 0.1)]), row(hedge, 25.0, [(hedge, 0.8)])])
    assert list(out['top1_pred']) == [a26, hedge] and [g for g, _ in out['predictions'].iloc[0]] == [a26, hedge] and 'isomers' not in out.columns
    assert named([row(hedge, 20.0, [(hedge, 0.8), (a26, 0.1)])], allowed = lambda g: [hedge])['top1_pred'].iloc[0] == hedge
    # (a row without a structure stays one, also where a derivatization reads the sialic acid linkages off the mass, whose composition a set linkage has to fit)
    comp = {'Hex': 5, 'HexNAc': 4, 'Neu5Ac_a2-3': 1}
    derivatized = lambda g, rt, isomers: dict(row(hedge, rt, isomers), composition = comp, top1_pred = g, predictions = [(g, 0.8)] if g else [], **{
        'm/z': (composition_to_mass(comp, modification = 'reduced', sialic_derivatization = 'EEA') - 2 * PROTON_MASS) / 2})
    out = named([derivatized(hedge, 20.0, [(hedge, 0.8), (a26, 0.1)]), derivatized(None, 25.0, [])], sialic_derivatization = 'EEA')
    assert not (out['top1_pred'] == a26).any()


def test_isotope_support_and_fragment_ratio():
    disialyl = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    monosialyl = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    asialo = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    wrong_charge = 'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-4)]Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc'
    on_13c = 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    ion = lambda g, z: (composition_to_mass(get_comp(g), modification = 'reduced') - z * PROTON_MASS) / z
    rts = np.arange(10, 30, 0.05)
    shape = lambda apex: np.exp(-0.5 * ((rts - apex) / 0.12) ** 2)
    envelope = lambda g: isotope_distribution(get_formula(get_comp(g)))
    peaks = [(ion(disialyl, 2), 1e7 * shape(20), envelope(disialyl)), (ion(monosialyl, 2), 2e6 * shape(20), envelope(monosialyl)), (ion(asialo, 2), 5e4 * shape(20), envelope(asialo)),
             (ion(wrong_charge, 3), 3e6 * shape(20.8), envelope(wrong_charge)), (ion(on_13c, 2) - ISOTOPE_SPACING / 2, 4e6 * shape(21.6), envelope(on_13c))]
    scans = [sorted((mz + j * ISOTOPE_SPACING / 2, trace[i] * dist[j] / dist[0]) for mz, trace, dist in peaks for j in range(4)) for i in range(len(rts))]
    ms1 = (rts, np.array([m for scan in scans for m, _ in scan], dtype = np.float32), np.array([x for scan in scans for _, x in scan], dtype = np.float32),
           np.cumsum([0] + [len(scan) for scan in scans]).astype(np.int64))
    row = lambda g, z, rt, n: {'m/z': ion(g, z), 'predictions': [(g, 0.9)], 'composition': get_comp(g), 'num_spectra': n, 'charge': -z, 'RT': rt, 'rel_abundance': 1e6, 'top_fragments': [731.0, 1113.0],
                               'peak_d': {731.0: 100.0, 1113.0: 50.0}, 'annotation_score': 12.0, 'evidence': 'strong', 'adduct': None, 'top1_pred': g}
    rows = pd.DataFrame([row(disialyl, 2, 20.0, 20), row(monosialyl, 2, 20.0, 15), row(asialo, 2, 20.0, 5), row(wrong_charge, 3, 20.8, 2), row(on_13c, 2, 21.6, 1)]).set_index('m/z')
    out, _ = finalise_predictions(rows, False, 'negative', 'reduced', None, 300, 1.0, glycan_class = 'N', ms1 = ms1, accurate_ms1 = True, run_anion = False)
    in_source = in_source_rows(out, True)
    assert sorted(out['top1_pred'][~in_source]) == sorted([disialyl, monosialyl])
    assert list(out['top1_pred'][in_source]) == [asialo] and out['notes'][in_source].iloc[0].startswith('Possible in-source fragment of ' + monosialyl)


@pytest.mark.parametrize('modification, group, name', [('reduced', 'NH3-O', 'glycosylaminitol'), (None, 'NH-O', 'free glycosylamine')])
def test_glycosylaminitol_without_its_glycan(modification, group, name):
    sialylated = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    fucosylated = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
    weak = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    offset = composition_to_mass(get_comp(weak), adduct = group) - composition_to_mass(get_comp(weak), modification = modification)
    assert abs(offset + 0.984016) < 1e-4
    mz = lambda g: (composition_to_mass(get_comp(g), modification = modification) - 2 * PROTON_MASS) / 2
    row = lambda g, rt, n, ab, side: {'m/z': mz(g), 'predictions': [(g, 0.9)], 'composition': get_comp(g), 'num_spectra': n, 'charge': -2, 'RT': rt, 'rel_abundance': ab, 'top_fragments': [731.0, 1113.0],
                                      'peak_d': {731.0: 100.0, 1113.0: 50.0}, 'annotation_score': 12.0, 'evidence': 'side product' if side else 'strong', 'adduct': None, 'top1_pred': g,
                                      're_offset': offset if side else 0.0, 'reducing_end': name if side else None}
    rows = pd.DataFrame([row(sialylated, 20.0, 10, 4e6, False), row(sialylated, 21.0, 4, 1e6, True), row(fucosylated, 22.0, 8, 2e6, True), row(fucosylated, 23.0, 4, 1e6, True), row(weak, 24.0, 5, 3e6, True)]).set_index('m/z')
    out, _ = finalise_predictions(rows, False, 'negative', modification, None, 300, 1.0, glycan_class = 'N')
    assert sorted(out['top1_pred']) == sorted([sialylated, fucosylated])
    own, side = out[out['top1_pred'] == sialylated].iloc[0], out[out['top1_pred'] == fucosylated].iloc[0]
    assert own['num_spectra'] == 14 and side['num_spectra'] == 12 and side['RT'] == 22.0 and side['reducing_end'] == name
    assert abs(out.index[out['top1_pred'] == fucosylated][0] - (mz(fucosylated) + offset / 2)) < 1e-3
    # A glycan with two peaks of 10+ spectra 4 min apart, a third with fewer between them: a free glycosylamine is a row at both (isomers that have not hydrolyzed), a
    # glycosylaminitol at the stronger
    rows = pd.DataFrame([row(sialylated, 20.0, 10, 4e6, False), row(fucosylated, 22.0, 12, 2e6, True), row(fucosylated, 24.0, 4, 5e5, True), row(fucosylated, 26.0, 11, 1e6, True)]).set_index('m/z')
    out, _ = finalise_predictions(rows, False, 'negative', modification, None, 300, 1.0, glycan_class = 'N')
    peaks = out[out['top1_pred'] == fucosylated]
    assert sorted(peaks['RT']) == ([22.0, 26.0] if modification is None else [22.0]) and peaks['num_spectra'].sum() == 27
    # A side product named as a weak isomer 3.5 min away counts for the strong isomer 1 min away where it outweighs the weak one (accurate survey scans),
    # else for its namesake
    isomer = sialylated.replace('Neu5Ac(a2-3)', 'Neu5Ac(a2-6)')
    for amount, accurate, counts in ((1e6, True, {sialylated: 14, isomer: 6}), (5e4, True, {sialylated: 10, isomer: 10}), (1e6, False, {sialylated: 10, isomer: 10})):
        rows = pd.DataFrame([row(sialylated, 20.0, 10, 4e6, False), row(isomer, 24.5, 6, 1e5, False), row(isomer, 21.0, 4, amount, True)]).set_index('m/z')
        out, _ = finalise_predictions(rows, False, 'negative', modification, None, 300, 1.0, glycan_class = 'N', accurate_ms1 = accurate)
        assert dict(zip(out['top1_pred'], out['num_spectra'])) == counts


def test_annotation_score_glycosylamine_twins():
    # Man9 with a free reducing end that coelutes with its glycosylamine (HCD, accurate MS2): most fragments have a weaker peak 0.984 Da (0.492 m/z at z = 2)
    # below them, which must not rename them
    man9 = 'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    peaks = {144.0662: 8711, 145.0503: 307575, 146.0536: 15238, 162.0769: 95970, 163.0283: 7509, 163.0609: 1299691, 163.0931: 9828, 164.0643: 68550, 165.0655: 7182, 203.1045: 5077, 204.0876: 400011, 205.0909: 28557, 324.1304: 6004, 325.1141: 446670, 326.1171: 49909, 327.1197: 7479, 365.1571: 37042, 366.141: 210082, 367.1441: 31532, 368.1436: 2225, 527.2111: 57635, 527.7013: 2894, 528.1954: 109418, 529.1976: 19326, 530.2043: 3897, 536.708: 38772, 537.2005: 158573, 537.7025: 59712, 538.2024: 14627, 617.7343: 44186, 618.2285: 116904, 618.7291: 52248, 619.2302: 10566, 689.264: 69814, 690.2519: 64188, 691.2516: 16499, 1013.3705: 92894, 1014.3639: 73881, 1015.3635: 21529, 1072.4077: 42167, 1073.3937: 159545, 1074.3977: 57683, 1075.3992: 11169, 1175.421: 62414, 1176.4155: 64492, 1177.4133: 21768, 1234.452: 22167, 1235.4475: 118553, 1235.7151: 1953, 1236.4491: 54344, 1237.4403: 13847, 1337.4788: 71625, 1338.4752: 49192, 1339.4719: 13775, 1396.5201: 25477, 1397.5002: 150553, 1398.5013: 83359, 1399.5013: 18567}
    rows = pd.DataFrame({'m/z': [942.3314], 'candidate_structure': [man9], 'composition': [get_comp(man9)], 'charge': [2.0], 'peak_d': [peaks], 'spec_id': [1], 'num_spectra': [1]})
    score = lambda peak_d: assign_annotation_scores_pooled(rows.assign(peak_d = [peak_d]), 1, None, 0.5, modification = None, fragment_tolerance = 0.02, fragment_ppm = 15)['annotation_score'].iloc[0]
    assert score(peaks) >= 30
    # Five of the 15 strongest fragments with such a twin, one short of the bound: the spectrum is read as it is
    few = {m: i for m, i in peaks.items() if m not in (144.0662, 162.0769, 203.1045, 324.1304, 365.1571, 527.2111)}
    assert score(few) < 30


def test_mass_cut_of_an_ion_trap_peak():
    # Without accurate survey scans, a named peak whose most intense spectrum reads above the run's mass cut stays if at least half of its spectra (three or more) read under it
    glycans = ['Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-3)[Man(a1-6)]Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc', 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc', 'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']
    for spread, evidence, accurate, stays in (((10, 40, 60, 90, 200), 'strong', False, True), ((10, 170, 180, 190, 200), 'strong', False, False), ((60, 90, 200), 'strong', False, False),
                                              ((10, 40, 60, 90, 200), 'weak', False, False), ((-10, -40, -60, -90, -200), 'strong', False, False), ((10, 40, 60, 90, 200), 'strong', True, False)):
        mz = [(composition_to_mass(get_comp(g), modification = 'reduced') - 2 * PROTON_MASS) / 2 for g in glycans]
        readings = [[20.0, 25.0, 30.0 + i] for i in range(5)] + [spread]
        rows = pd.DataFrame([{'m/z': m * (1 + max(ppm, key = abs) * 1e-6), 'predictions': [(g, 0.9)], 'composition': get_comp(g), 'num_spectra': len(ppm), 'charge': -2, 'RT': 20.0 + i, 'rel_abundance': 1e6, 'top_fragments': [366.14, 528.19],
                              'peak_d': {366.14: 100.0, 528.19: 50.0}, 'annotation_score': 8.0, 'evidence': evidence if g == glycans[-1] else 'strong', 'adduct': None, 'top1_pred': g, 'member_readings': tuple(m * (1 + p * 1e-6) for p in ppm)}
                             for i, (g, m, ppm) in enumerate(zip(glycans, mz, readings))]).set_index('m/z')
        out, _ = finalise_predictions(rows, False, 'negative', 'reduced', None, 300, 1.0, glycan_class = 'N', accurate_ms1 = accurate)
        assert (glycans[-1] in set(out['top1_pred'])) == stays and set(glycans[:-1]) <= set(out['top1_pred'])


def test_mass_cut_without_a_window():
    # Too few rows to center a window on: accurate survey scans still read no glycan more than 20 ppm off the run's calibration
    glycans = ['Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-3)[Man(a1-6)]Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']
    rows = pd.DataFrame([{'m/z': (composition_to_mass(get_comp(g), modification = 'reduced') + 2 * PROTON_MASS) / 2 * (1 + ppm * 1e-6), 'predictions': [(g, 0.9)], 'composition': get_comp(g), 'num_spectra': 3,
                          'charge': 2, 'RT': rt, 'rel_abundance': 1e6, 'top_fragments': [366.14, 528.19], 'peak_d': {366.14: 100.0, 528.19: 50.0}, 'annotation_score': 12.0, 'evidence': 'strong',
                          'adduct': None, 'top1_pred': g} for g, ppm, rt in zip(glycans, (-3.0, 16.0, 60.0), (20.0, 25.0, 30.0))]).set_index('m/z')
    for calibration, accurate, kept in (((1.0, 15.0), True, 2), ((1.0, 15.0), False, 3), (None, True, 3)):
        given = rows.copy()
        given.attrs['precursor_calibration'] = calibration
        out, _ = finalise_predictions(given, False, 'positive', 'reduced', None, 300, 1.0, glycan_class = 'N', accurate_ms1 = accurate)
        assert sorted(out['top1_pred']) == sorted(glycans[:kept])


def test_outlier_scale_from_the_window():
    # The peaks that count as major outside the retention time window are measured on the most abundant row inside it, not on an outlier (a contaminant in the wash)
    glycans = ['Gal(b1-3)GalNAc', 'Gal(b1-3)[GlcNAc(b1-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc', 'Fuc(a1-2)Gal(b1-3)GalNAc', 'Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc',
               'Neu5Ac(a2-3)Gal(b1-3)[GlcNAc(b1-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc']
    rows = pd.DataFrame([{'m/z': composition_to_mass(get_comp(g), modification = 'reduced') - PROTON_MASS, 'predictions': [(g, 0.9)], 'composition': get_comp(g), 'num_spectra': 5, 'charge': -1, 'RT': rt,
                          'rel_abundance': ab, 'top_fragments': [204.09, 222.1], 'peak_d': {204.09: 100.0, 222.1: 50.0}, 'annotation_score': 12.0, 'evidence': 'strong', 'adduct': None, 'top1_pred': g}
                         for g, rt, ab in zip(glycans, (10.0, 20.0, 20.5, 21.0, 21.5, 22.0, 22.5, 45.0), (3e5, 1e6, 1e6, 1e6, 1e6, 1e6, 1e6, 4e7))]).set_index('m/z')
    kept = lambda given: set(finalise_predictions(given.copy(), False, 'negative', 'reduced', None, 300, 1.0, glycan_class = 'O')[0]['top1_pred'])
    assert kept(rows.iloc[:-1]) == set(glycans[:-1]) and kept(rows) == set(glycans)
    assert glycans[0] not in kept(rows.assign(rel_abundance = [5e4, *rows['rel_abundance'].iloc[1:]]))


def test_reported_structure_follows_the_network():
    # An O-glycan that holds the run's smaller glycans, its precursors, is reported in place of the model's first choice where the biosynthetic ranking puts it well above that one
    model, network = 'Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)Gal(b1-3)GalNAc'
    smaller = ['GlcNAc(b1-3)Gal(b1-3)GalNAc', 'Gal(b1-4)GlcNAc(b1-3)Gal(b1-3)GalNAc']
    for n, reported in ((2, network), (1, model)):
        names = smaller[:n] + [model]
        rows = pd.DataFrame([{'m/z': composition_to_mass(get_comp(g), modification = 'reduced') - PROTON_MASS, 'predictions': [(model, 0.3), (network, 0.28)] if g == model else [(g, 0.9)],
                              'composition': get_comp(g), 'num_spectra': 5, 'charge': -1, 'RT': 20.0 + i, 'rel_abundance': 1e6, 'top_fragments': [204.09, 222.1], 'peak_d': {204.09: 100.0, 222.1: 50.0},
                              'annotation_score': 12.0, 'evidence': 'strong', 'adduct': None, 'top1_pred': g} for i, g in enumerate(names)]).set_index('m/z')
        out, _ = finalise_predictions(rows, False, 'negative', 'reduced', None, 300, 1.0, glycan_class = 'O')
        assert sorted(out['top1_pred']) == sorted(smaller[:n] + [reported])


def test_separating_ions_lead_the_predictions():
    # The isomer that the separating ions of an ion-trap spectrum name is reported and leads the row's predictions, with the weight of the candidate that led them
    branched, linear = 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc'
    names = ['Gal(b1-3)GalNAc', 'Gal(b1-3)[GlcNAc(b1-6)]GalNAc', branched]
    rows = pd.DataFrame([{'m/z': composition_to_mass(get_comp(g), modification = 'reduced') - PROTON_MASS, 'predictions': [(branched, 0.6), (linear, 0.3)] if g == branched else [(g, 0.9)],
                          'composition': get_comp(g), 'num_spectra': 5, 'charge': -1, 'RT': 20.0 + i, 'rel_abundance': 1e6, 'top_fragments': [204.09, 222.1],
                          'peak_d': {290.13: 68.1, 291.13: 5.9, 384.17: 2.9, 631.28: 1.2} if g == branched else {204.09: 100.0, 222.1: 50.0},
                          'annotation_score': 12.0, 'evidence': 'strong', 'adduct': None, 'top1_pred': g} for i, g in enumerate(names)]).set_index('m/z')
    for ion_trap, first, second in ((True, linear, branched), (False, branched, linear)):
        out, _ = finalise_predictions(rows.copy(), False, 'negative', 'reduced', None, 300, 1.0, glycan_class = 'O', ion_trap = ion_trap)
        row = out[out['top1_pred'] == first].iloc[0]
        assert [p[0] for p in row['predictions']] == [first, second] and row['predictions'][0][1] > row['predictions'][1][1]


def test_glucose_oligomer_notes():
    # A glucose oligomer gets its own note, whatever the run's class, instead of the other-class note; a sulfated core 2 O-glycan in an N+O run and
    # a galacto-oligosaccharide in a free-glycan run get none, and a galacto-oligosaccharide in an N run keeps the other-class note
    rows = ['Glc(a1-4)Glc(a1-4)Glc(a1-4)Glc', 'Gal(b1-3)[GlcNAc6S(b1-6)]GalNAc', 'Glc(a1-4)Glc(a1-4)Glc(a1-4)Glc(a1-4)Glc', 'Gal(a1-4)Gal(b1-4)Glc']
    df = pd.DataFrame({'top1_pred': rows, 'RT': [16.9, 13.2, 19.0, 13.8], 'charge': [-1] * 4, 'rel_abundance': [10.0, 5.0, 4.0, 3.0]},
                      index = pd.Index([667.23, 667.19, 829.28, 505.18], name = 'm/z'))
    notes = flag_coeluting_substructures(df.copy(), ['N', 'O'])['notes'].tolist()
    assert notes[0] == ('Glucose oligomer (Glc4, a hexose ladder): likely from glycogen, starch, or dextrins in the sample or reagents, not a glycan of its '
                        'glycoconjugates') and notes[2].startswith('Glucose oligomer (Glc5') and 'by structure' not in notes[0] + notes[2]
    assert notes[1] == '' and 'by structure, in an N-glycan or an O-glycan run' in notes[3]
    notes = flag_coeluting_substructures(df.copy(), 'free')['notes'].tolist()
    assert notes[0].startswith('Glucose oligomer (Glc4') and notes[3] == ''


def test_mixed_charge_carrier_candidates():
    # A procainamide run that fragments [M+2H+K]3+ and [M+H+NH4]2+ beside [M+3H]3+ (adducts K+ and NH4+) with accurate survey scans: a precursor keeps every
    # reading within ms1_ppm for the annotation scores, so protonated Hex5HexNAc4dHex1Neu5Ac2 is no longer only Hex4HexNAc4Neu5Ac3 [M+2H+NH4]3+, and
    # Hex5HexNAc4dHex3 [M+H+NH4]2+ no longer only Hex4HexNAc4Neu5Ac1dHex2 [M+2H]2+; the K+ ions keep their reading
    comp_map, df_use, topo_map = create_struct_maps(df_glycan, ['N'], filter_out = {'HexA'}, phylo_level = 'Class', phylo_filter = 'Mammalia')
    mass = lambda c: composition_to_mass(c, modification = 'procainamide')
    sialylated, fucosylated = {'Hex': 5, 'HexNAc': 4, 'dHex': 1, 'Neu5Ac': 2}, {'Hex': 5, 'HexNAc': 4, 'dHex': 3}
    ions = [(sialylated, (mass(sialylated) + 3 * PROTON_MASS) / 3, 3), (sialylated, (mass(sialylated) + 2 * PROTON_MASS + mass_dict['K+']) / 3, 3),
            (fucosylated, (mass(fucosylated) + PROTON_MASS + mass_dict['NH4+']) / 2, 2)]
    candidates = lambda ms1_ppm: assign_candidate_structures(pd.DataFrame({'m/z': [mz * (1 + 10e-6) for _, mz, _ in ions], 'peak_d': [{300.0: 1.0, 1500.0: 0.5}] * 3}),
                                                             df_use, comp_map, topo_map, 0.5, 'positive', 0, modification = 'procainamide', max_charge = 3,
                                                             ms1_ppm = ms1_ppm, adducts = ['K+', 'NH4+'])
    out = candidates(20)
    found = {(s, stringify_dict(c), z) for s, c, z in zip(out['spec_id'], out['composition'], out['charge'])}
    assert all((k, stringify_dict(c), z) in found for k, (c, _, z) in enumerate(ions))
    # Without accurate survey scans the first reading stays
    out = candidates(None)
    assert (0, stringify_dict(sialylated), 3) not in {(s, stringify_dict(c), z) for s, c, z in zip(out['spec_id'], out['composition'], out['charge'])}


def test_ms1_peak_regrouping():
    # Unreduced anomers 1 min apart (1:3) fragmented on their flanks only, and a broad peak (sigma 1 min) whose MS2 every 1.2 min differ: with accurate survey
    # scans each anomer is a cluster at its MS1 apex, and the broad peak one cluster at its apex. Far from the anomers, a small peak of their m/z fragmented
    # once is a cluster of its own, and a weak one (below 1% of the anomers) fragmented three times is left out instead of joining them
    rts = np.arange(0, 60, 0.01)
    peaks = [(900.3, 10.0, 0.1, 1e5), (900.3, 11.0, 0.1, 3e5), (1100.4, 15.0, 1.0, 2e5), (900.3, 30.0, 0.1, 2e4), (900.3, 50.0, 0.1, 2e3)]
    trace = lambda mz, t: sum(h * np.exp(-0.5 * ((t - apex) / w) ** 2) for m, apex, w, h in peaks if m == mz) + 1
    ms1 = (rts, np.repeat([[900.3, 1100.4]], len(rts), axis = 0).ravel().astype(np.float32),
           np.array([[trace(900.3, t), trace(1100.4, t)] for t in rts]).ravel().astype(np.float32), np.arange(len(rts) + 1, dtype = np.int64) * 2)
    spectra = [(900.3, t) for t in (9.95, 10.1, 10.9, 11.05, 30.0, 49.95, 50.0, 50.05)] + [(1100.4, t) for t in (12.6, 13.8, 15.0, 16.2, 17.4)]
    df = pd.DataFrame({'m/z': [m for m, _ in spectra], 'RT': [t for _, t in spectra], 'intensity': [trace(m, t) for m, t in spectra],
                       'peak_d': [{204.087: 100.0, 366.14: 50.0, 1000.0 + 37 * k: 80.0} for k in range(len(spectra))]})
    out = condense_dataframe(df.copy(), mz_ppm = 20, ms1 = ms1).sort_values('RT')
    assert np.allclose(out['RT'], [10.0, 11.0, 15.0, 30.0], atol = 0.02) and out['num_spectra'].tolist() == [2, 2, 5, 1]
    # Without survey scans the anomers stay one cluster, the broad peak five, and the small peaks one each
    assert len(condense_dataframe(df.copy(), mz_ppm = 20)) == 8
    # Where the clusters are not regrouped (regroup_span), the cluster that chained both anomers is still split at the valley of their MS1 trace, each part at
    # its MS1 apex; the broad peak (five clusters) and the small peaks stay as they were
    out = condense_dataframe(df.copy(), mz_ppm = 20, ms1 = ms1, regroup_span = 10).sort_values('RT')
    low = out[out['m/z'] < 1000]
    assert np.allclose(low['RT'], [10.0, 11.0, 30.0, 50.0], atol = 0.02) and low['num_spectra'].tolist() == [2, 2, 1, 3] and (out['m/z'] > 1000).sum() == 5


def test_one_ms1_peak():
    # Two retention times lie on one MS1 peak of an ion unless a valley below 0.7 of the lower maximum lies between them
    rts = np.arange(0, 20, 0.05)
    gauss = lambda c, h: h * np.exp(-(rts - c) ** 2 / (2 * 0.1 ** 2))
    for second, apart in ((0.0, False), (3e5, True)):
        # one peak at 10 min, where a row at its foot climbs to its maximum, or a second a third as high 0.6 min later, with a valley between them
        ms1 = (rts, np.full(len(rts), 500.0), gauss(10, 1e6) + gauss(10.6, second) + 1e3, np.arange(len(rts) + 1))
        assert one_ms1_peak(ms1, 500.0, 9.95, 10.12) and one_ms1_peak(ms1, 500.0, 10.0, 10.6) != apart
    # fewer than 5 survey scans: taken as one peak
    assert one_ms1_peak((rts[:3], np.full(3, 500.0), np.ones(3), np.arange(4)), 500.0, 0.0, 0.1)


def test_heavy_isolation():
    # A run whose window passed the 13C peak of its singly charged precursors alone: a fragment comes at its own m/z and one isotope spacing up, in the ratio of the carbons lost and kept
    mz = composition_to_mass({'Hex': 5, 'HexNAc': 2}) + PROTON_MASS
    fragments = {mz: 5.0, mz - 18.0106: 100.0, mz - 162.0528: 40.0, mz - 221.0899: 80.0, mz - 545.1955: 30.0}
    heavy = {m + k * ISOTOPE_SPACING: v * share for m, v in fragments.items() for k, share in ((0, 1 - m / mz), (1, m / mz)) if share > 0}
    out = heavy_isolation([heavy] * 60 + [{500.0: 1.0}], np.full(61, mz), np.array([1.0] * 30 + [np.nan] * 30 + [2.0]), 'underivatized')
    assert np.allclose(list(out[0]), sorted(fragments), atol = 0.01) and np.allclose(list(out[0].values()), [fragments[m] for m in sorted(fragments)])
    # Multiply charged precursors stay as they are, and a spectrum of the monoisotopic ion as well
    assert out[60] == {500.0: 1.0}
    assert heavy_isolation([heavy] * 60 + [fragments], np.full(61, mz), np.ones(61), 'underivatized')[60] is fragments
    # The run is told by the precursor and the loss together: the loss may stand up in fewer spectra (32 of 60 here), but not in few (25)
    for n, told in ((32, True), (25, False)):
        out = heavy_isolation([heavy] * n + [{**fragments, mz + ISOTOPE_SPACING: 50.0}] * (60 - n), np.full(60, mz), np.ones(60), 'underivatized')
        assert (out is not None) == told
    # What is left of the precursor stands at its 13C peak also where resonant excitation used up the monoisotopic one, whose fragments are where they belong
    left = {**fragments, mz + ISOTOPE_SPACING: 5.0}
    left.pop(mz)
    assert heavy_isolation([left] * 60, np.full(60, mz), np.ones(60), 'underivatized') is None


def test_condense_isotope_apex():
    # GPST000315 IL_VB_NG_260717 Man7 [M-2H]2- 779.27 (precursor m/z, RT and intensity as loaded from its .cc): the ion trap re-triggered on the merged 13C
    # centroid 779.80-779.93, once at the apex, and the cluster is reported at its strongest monoisotopic spectrum; a spectrum 0.4 below an apex with a tenth
    # of its intensity is another ion, and a peak of zero intensity in every spectrum of a cluster is left out instead of stopping the run
    spectra = [(779.274, 32.777, 4224), (779.927, 32.798, 4152), (779.275, 32.847, 7899), (779.922, 32.878, 8025), (779.386, 32.948, 12896),
               (779.919, 32.959, 13263), (779.435, 33.050, 20655), (779.470, 33.153, 22386), (779.804, 33.164, 22616), (779.479, 33.256, 18707),
               (779.275, 33.358, 12072), (779.466, 33.503, 4898), (1100.0, 40.0, 1000), (1100.4, 40.05, 10000), (1100.42, 40.1, 9000)]
    df = pd.DataFrame({'m/z': [m for m, _, _ in spectra], 'RT': [t for _, t, _ in spectra], 'intensity': [float(i) for _, _, i in spectra],
                       'peak_d': [{698.3: 100.0, 596.2: 50.0, 1438.6: 30.0} if m < 800 else {500.0: 10.0, 300.0: 0.0} for m, _, _ in spectra]})
    out = condense_dataframe(df.copy(), mz_diff = 0.48).sort_values('RT')
    assert np.allclose(out['m/z'], [779.470, 1100.4]) and out['num_spectra'].tolist() == [12, 3]
    assert all(300.0 not in p for p in out['peak_d'])


def test_domain_filter_sulfate_on_nonreducing_end():
    # 3- or 6-sulfated core 1, read by an ion trap: its B and C ions (241.00, 259.01) hold the sulfate and no whole glycan of the run's reducing end has their mass,
    # so they counted for nothing; without an ion that keeps the sulfate the structure is still emptied
    glycan = 'Gal3/6S(b1-3)GalNAc'
    comp = glycan_to_composition(glycan)
    mz = composition_to_mass(comp, modification = 'reduced') - PROTON_MASS
    for peaks, kept in (({241.02: 100.0, 259.05: 40.0, 222.11: 20.0, 204.06: 10.0, 403.02: 5.0}, True), ({222.11: 100.0, 204.06: 40.0, 403.02: 20.0, 161.05: 5.0}, False)):
        df = pd.DataFrame({'m/z': [mz], 'RT': [17.4], 'charge': [-1], 'precursor_charge': [-1], 'composition': [comp], 'predictions': [[(glycan, 0.9)]], 'peak_d': [peaks],
                           'top_fragments': [sorted(peaks, key = peaks.get, reverse = True)]}).set_index('m/z')
        assert bool(domain_filter(df, 'O', mass_tolerance = 0.5)['predictions'].iloc[0]) == kept


def test_domain_filter_sialic_share():
    # Accurate MS2 of a large [M-2H]2- whose precursor stays mostly whole: its Neu5Ac ion, 4% of the precursor, is a third of the most intense fragment and
    # confirms the sialic acid; at 0.4% of the precursor and 3% of the most intense fragment it does not
    glycan = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc'
    comp = glycan_to_composition(glycan)
    mz = composition_to_mass(comp, modification = 'reduced') / 2 - PROTON_MASS
    for sialic, kept in ((4.3, True), (0.4, False)):
        peaks = {mz: 100.0, mz + 0.5017: 39.0, mz - 172.0677: 13.0, 708.2568: 12.0, 343.1246: 7.0, 290.0881: sialic}
        df = pd.DataFrame({'m/z': [mz], 'RT': [79.94], 'charge': [-2], 'precursor_charge': [-2], 'composition': [comp], 'predictions': [[(glycan, 0.99)]], 'peak_d': [peaks],
                           'top_fragments': [sorted(peaks, key = peaks.get, reverse = True)]}).set_index('m/z')
        out = domain_filter(df, 'lipid', mass_tolerance = 0.5, trust_header_charge = True, fragment_tolerance = 0.02)
        assert bool(out['predictions'].iloc[0]) == kept


def test_condense_baseline_spectra():
    # A run that fragments the same precursor in every cycle: nine cycles of the elution among 190 of the baseline at 1.5% of the apex, whose spectra hold
    # a background ion. The baseline stays in the cluster's count, span, and scans, and out of its pooled spectrum and the spectra it lists as pooled.
    # Pooled as before: two tail spectra at 3% of an apex (a hundredth of its signal), 60 tail spectra in every cycle that look like their peak, and 20
    # baseline spectra fragmented every 0.1 min
    shape = np.array([0.2, 0.5, 0.8, 1.0, 0.9, 0.6, 0.4, 0.2, 0.1])
    rts = np.round(np.arange(0.05, 2.04, 0.01), 2)
    elution = (rts >= 1.0) & (rts < 1.09)
    ints = np.full(len(rts), 1.5e4)
    ints[elution] = 1e6 * shape
    df = pd.DataFrame({'m/z': [876.296] * 199 + [1200.5] * 11 + [1500.7] * 69 + [1700.9] * 29,
                       'RT': rts.tolist() + [5 + 0.01 * i for i in range(11)] + [8 + 0.01 * i for i in range(69)] + [11.5 + 0.01 * i for i in range(9)] + [10.6 + 0.1 * i for i in range(9)] + [11.6 + 0.1 * i for i in range(11)],
                       'intensity': ints.tolist() + (1e6 * shape).tolist() + [3e4] * 2 + (1e6 * shape).tolist() + [3e4] * 60 + (1e6 * shape).tolist() + [4e4] * 20,
                       'peak_d': [{204.087: 100.0 * i / 1e6, 366.14: 50.0 * i / 1e6} if e else {204.087: 1.5, 226.951: 30.0} for i, e in zip(ints, elution)]
                                 + [{528.19: 100.0 * s, 690.24: 40.0 * s} for s in shape] + [{528.19: 3.0, 241.0: 1.0}] * 2
                                 + [{657.23: 100.0 * s, 819.29: 40.0 * s} for s in shape] + [{657.23: 3.0, 819.29: 1.2}] * 60
                                 + [{731.27: 100.0 * s, 893.32: 40.0 * s} for s in shape] + [{731.27: 1.5, 226.951: 30.0}] * 20})
    df['scan'] = range(len(df))
    out = condense_dataframe(df.copy()).sort_values('RT')
    assert out['num_spectra'].tolist() == [199, 11, 69, 29] and out['rt_range'].iloc[0] == (0.05, 2.03) and len(out['member_scans'].iloc[0]) == 199
    assert sorted(round(m, 2) for m in out['peak_d'].iloc[0]) == [204.09, 366.14] and np.allclose(out['member_rts'].iloc[0], rts[elution])
    assert len(out['member_peaks'].iloc[0]) == 9 and len(out['member_mzs'].iloc[0]) == 199
    assert [len(p) for p in out['member_peaks'].iloc[1:]] == [11, 69, 29] and any(abs(m - 241.0) < 0.01 for m in out['peak_d'].iloc[1])
    assert any(abs(m - 226.951) < 0.01 for m in out['peak_d'].iloc[3])

def test_centroid_gaussian():
    # Profile spectra get pymzml's 3-point Gaussian fit: a Gaussian's centre and height come back, a maximum at position 0 or 1, beside a point of no
    # intensity or between spacings more than tenfold apart is no centroid, and an empty spectrum gives none
    centroid = candycrunch.utils.centroid_gaussian
    x = np.arange(499.5, 701.0, 0.01)
    y = 1000 * np.exp(-(x - 500.253) ** 2 / (2 * 0.02 ** 2)) + 400 * np.exp(-(x - 700.417) ** 2 / (2 * 0.03 ** 2))
    assert np.allclose(centroid(x, y), [[500.253, 1000], [700.417, 400]], atol = 1e-4)
    assert len(centroid([1.0, 1.01, 1.02, 1.03, 1.04], [1, 2, 10, 5, 1])) == 1 and len(centroid([1.0, 1.01, 1.02, 1.03], [1, 10, 5, 2])) == 0
    assert len(centroid([1.0, 1.01, 1.02, 1.03, 1.04], [1, 0, 10, 5, 1])) == len(centroid([1.0, 1.01, 1.02, 1.5, 1.6], [1, 2, 10, 5, 1])) == 0
    assert centroid([], []).shape == (0, 2)


def test_ion_trap_header_charge():
    # One LTQ survey scan and four doubly charged precursors whose MS2 headers carry the instrument's charge and "monoisotopic" m/z (GPST000374): the survey
    # merges M and M+1 of 1160.93 into one centroid 0.28 below the header's 13C pick, resolves 864.30 0.5 below the header 864.79, and shows 1111.90 and
    # 1059.39, whose headers are right, with their merged or resolved 13C peaks above them
    scan = [(864.23, 194), (864.80, 354), (1059.38, 3209), (1060.06, 4720), (1111.90, 923), (1112.43, 948), (1161.19, 5161), (1161.95, 1499)]
    ms1 = (np.array([20.0]), np.array([m for m, _ in scan], dtype = np.float32), np.array([i for _, i in scan], dtype = np.float32),
           np.array([0, len(scan)], dtype = np.int64))
    out, drop = refine_precursor_mz(ms1, [1161.47, 864.79, 1111.94, 1059.40], [20.05] * 4, [0] * 4, [True] * 4, charges = [2, 2, 2, 2])
    assert np.allclose(out, [1161.47 - 1.003355 / 2, 864.79 - 1.003355 / 2, 1111.94, 1059.40]) and not drop.any()


def test_bruker_mzxml(tmp_path):
    # Bruker HCT profile scans (msconvert mzXML): a doubly charged envelope at 965.844 whose monoisotopic top dips in the middle, and a singly charged
    # peak at 675.36 with a noise shoulder 0.6 m/z above it; MS2 headers give the isolation window center (966.20 at charge 2, 675.81 and 675.42 at
    # charge 1)
    grid = np.arange(600, 1000, 0.03125)
    def profile(peaks):
        ints = sum(h * np.exp(-0.5 * ((grid - mz) / 0.05) ** 2) for mz, h in peaks)
        return np.where(ints < 1, 0, ints)
    survey = [(965.79, 6e5), (965.9, 6e5), (965.844 + 1.003355 / 2, 9e5), (965.844 + 1.003355, 5.4e5), (675.36, 2e6), (675.97, 5e3)]
    def scan(num, level, rt, ints, precursor = ''):
        data = base64.b64encode(np.stack([grid, ints], axis = 1).astype('>f8').tobytes()).decode()
        return (f'<scan num="{num}" msLevel="{level}" centroided="0" polarity="-" retentionTime="PT{rt}S" msInstrumentID="1">{precursor}'
                f'<peaks precision="64" byteOrder="network" compressionType="none" contentType="m/z-int">{data}</peaks></scan>')
    fragments = profile([(675.3, 1e4), (800.3, 3e4), (900.4, 2e4)])
    path = tmp_path / 'hct.mzXML'
    path.write_text('<?xml version="1.0"?><mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2"><msRun><msInstrument msInstrumentID="1">'
                    '<msManufacturer category="msManufacturer" value="Bruker Daltonics"/><msModel category="msModel" value="Bruker Daltonics HCT Series"/>'
                    '<msMassAnalyzer category="msMassAnalyzer" value="radial ejection linear ion trap"/></msInstrument>' +
                    scan(1, 1, 3000, profile(survey)) +
                    scan(2, 2, 3002, fragments, '<precursorMz precursorIntensity="0" precursorCharge="2" activationMethod="CID">966.204528808594</precursorMz>') +
                    scan(3, 2, 3004, fragments, '<precursorMz precursorIntensity="0" precursorCharge="1" activationMethod="CID">675.813842773438</precursorMz>') +
                    scan(4, 2, 3006, fragments, '<precursorMz precursorIntensity="0" precursorCharge="1" activationMethod="CID">675.418823242188</precursorMz>') +
                    '</msRun></mzXML>')
    df = process_mzXML_stack(str(path), intensity = True, extract_ms1 = True)
    _, ms1_mzs, _, _ = df.attrs['ms1']
    # One centroid per isotope (the Gaussian fit made two of the dipping top), and the noise shoulder stays apart
    assert np.sum(np.abs(ms1_mzs - 965.85) < 0.3) == 1 and np.sum(np.abs(ms1_mzs - 966.35) < 0.2) == 1 and np.sum(np.abs(ms1_mzs - 675.97) < 0.1) == 1
    # Every precursor moves onto its monoisotopic centroid (the nearest centroid to 675.81 is the shoulder), keeps its header charge, and none is
    # dropped as isotope-triggered, as a Bruker isolation window always holds the whole envelope
    assert np.allclose(df['m/z'], [965.844, 675.36, 675.36], atol = 0.02) and df['precursor_charge'].tolist()[0] == 2
    assert df.attrs['detected_trap'] == 'amazon' and df.attrs['detected_mode'] == 'negative'
    # The scans' details: analyzer and polarity, nothing the file does not state, the header m/z as the shift refinement applied
    assert df['analyzer'].tolist() == ['amazon'] * 3 and df['polarity'].tolist() == ['-'] * 3 and df['collision_energy'].isna().all()
    assert np.allclose(df['m/z'] + df['header_shift'], [966.204528808594, 675.813842773438, 675.418823242188])


def test_run_activation_in_tables(tmp_path):
    # A run's table names its fragmentation (most frequent activation) and fragment tolerance (the analyzer's, or the user's), alone and in a batch, as
    # the app annotates its spectra with them; each row its MS2 scans (as many as its spectra) and its absolute abundance, of which rel_abundance is a share
    run = BASE_DIR / 'packaging' / 'self_test.mzML'
    df = wrap_inference(str(run), 'O')
    ratio = df['abundance'] / df['rel_abundance']
    assert df.attrs['activation'] == 'CID' and all(isinstance(s, list) and len(s) == n for s, n in zip(df['scans'], df['num_spectra'])) and np.allclose(ratio, ratio.iloc[0])
    assert wrap_inference(str(run), 'O', fragment_tolerance = 0.3).attrs['fragment_tolerance'] == (0.3, None)
    for name in ('a.mzML', 'b.mzML'):
        (tmp_path / name).write_bytes(run.read_bytes())
    _, tables = wrap_inference_batch([str(tmp_path / 'a.mzML'), str(tmp_path / 'b.mzML')], 'O', intra_cat_thresh = 1.0, fragment_ppm = 300)
    assert [t.attrs['activation'] for t in tables.values()] == ['CID', 'CID'] and [t.attrs['fragment_tolerance'] for t in tables.values()] == [(1.5, 300)] * 2
    assert all(all(len(s) == n for s, n in zip(t['scans'], t['num_spectra'])) and 'abundance' in t.columns for t in tables.values())


def test_mzxml_without_ms2_or_rt(tmp_path):
    # Runs without MS2 spectra (full-MS profiling, MSn files of MS3 and higher stages only) load as an empty table, which extract_spectra refuses
    # with its own error; the reader of chromatography runs asks for their retention times, which MALDI spectra (test_maldi_readers) do not have
    data = base64.b64encode(np.array([[500.0, 10.0], [600.0, 20.0]]).astype('>f8').tobytes()).decode()
    def write(name, scans):
        path = tmp_path / name
        path.write_text('<?xml version="1.0"?><mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2"><msRun>' + ''.join(
            f'<scan num="{num}" msLevel="{level}" centroided="1" polarity="+"{rt}>{precursor}<peaks precision="64" byteOrder="network" '
            f'compressionType="none" contentType="m/z-int">{data}</peaks></scan>' for num, level, rt, precursor in scans) + '</msRun></mzXML>')
        return str(path)
    ms3 = '<precursorMz precursorIntensity="0" precursorScanNum="1">600.0</precursorMz>'
    path = write('ms1_ms3.mzXML', [(1, 1, ' retentionTime="PT60S"', ''), (2, 3, ' retentionTime="PT61S"', ms3)])
    df = process_mzXML_stack(path, intensity = True, extract_ms1 = True)
    assert df.empty and set(SPECTRUM_DETAILS) <= set(df.columns) and len(df.attrs['ms1'][0]) == 1
    with pytest.raises(ValueError, match = 'has no MS2 spectra'):
        extract_spectra(path, str(tmp_path / 'ms1_ms3.xlsx'))
    path = write('maldi.mzXML', [(1, 2, '', '<precursorMz precursorIntensity="0">1288.6</precursorMz>')])
    with pytest.raises(ValueError, match = 'has no retentionTime'):
        process_mzXML_stack(path)


def test_maldi_readers(tmp_path):
    # MALDI-TOF spectra have no time axis: a Bruker flex folder (fid and acqus), a SCIEX .t2d, the text and mzXML exports of either; their MS spectra are kept as
    # survey scans at RT 0 with their peaks picked, their MS/MS spectra as singly charged rows at RT 0
    rng = np.random.default_rng(0)
    peaks = {1257.42: 8000.0, 1258.42: 5000.0, 1485.53: 20000.0, 1663.58: 3000.0}

    def profile(mzs, peaks, width = 0.1, background = 500.0, noise = 20.0):
        # peaks on a baseline that falls with m/z, as the matrix gives it
        return sum(h * np.exp(-0.5 * ((mzs - mz) / width) ** 2) for mz, h in peaks.items()) + background * np.exp(-mzs / 1000) * 3 + rng.normal(0, noise, len(mzs))

    def strongest(mzs, ints, k = 4):
        return np.sort(np.asarray(mzs)[np.argsort(-np.asarray(ints), kind = 'stable')[:k]])

    def read(path, **kwargs):
        df = load_spectra_filepath(str(path), extract_ms1 = True, **kwargs)
        assert df.attrs['maldi'] and df.attrs['no_rt'] and (df['RT'] == 0).all() and df.attrs['detected_trap'] == 'other'
        rts, mzs, ints, offsets = df.attrs['ms1']
        assert (rts == 0).all() and len(rts) == len(df.attrs['spectra'])
        return df, [(mzs[a:b], ints[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]
    grid = np.sqrt(np.arange(800, 2000, 0.02)[[0, -1]])
    grid = np.arange(grid[0], grid[1], 0.0003) ** 2
    ints = np.round(profile(grid, peaks))
    found = centroid_maldi(grid, ints)
    assert np.allclose(strongest(*found.T), list(peaks), atol = 0.02)
    # areas are proportional to the peaks above the baseline, which is no peak itself (at 3 noise widths, a few of the 50,000 points' maxima are); the points lie
    # ever further apart, with the square root of m/z, so fewer of them fall on a peak of the same width
    areas = {mz: found[np.abs(found[:, 0] - mz).argmin(), 1] / h * np.sqrt(mz / 1485.53) for mz, h in peaks.items()}
    assert np.ptp(list(areas.values())) < 0.1 * areas[1485.53] and np.sort(found[:, 1])[-5] < 0.1 * found[:, 1].max()
    assert len(centroid_maldi(grid, np.zeros(len(grid)))) == 0 and len(centroid_maldi([1.0, 2.0], [3.0, 4.0])) == 2
    # counts written without the points that have none
    counts = rng.poisson(profile(grid, {mz: h / 500 for mz, h in peaks.items()}, background = 0.2, noise = 0).clip(0)).astype(float)
    assert np.allclose(strongest(*centroid_maldi(grid[counts > 0], counts[counts > 0]).T), list(peaks), atol = 0.05)
    # a flex folder: a sample with an MS spectrum of either calibrator and a LIFT spectrum
    delay, step, n = 36770.0, 0.2, 110000
    times = delay + step * np.arange(n)

    def flex(folder, calibration, mzs, peaks, extra = '', **kwargs):
        folder.mkdir(parents = True)
        np.round(profile(mzs, peaks, **kwargs)).astype('<i4').tofile(folder / 'fid')
        (folder / 'acqus').write_text('##TITLE=  XMASS Parameter file\n##$BYTORDA= 0 \n##$DELAY= 36770 \n##$DW= 0.2 \n##$ML1= 750000 \n##$ML2= 300 \n##$ML3= 0 \n##$POLARI= 0 \n'
                                      f'##$NTBCal= <V3.0CCalibrator 10 1 0 0 \n V1.0CHPCData  Order 0 {calibration} > \n{extra}##END= \n')
    s = (times - 300) / np.sqrt(1e12 / 750000)
    flex(tmp_path / 'plate' / '0_A2' / '1' / '1SRef', f'V3.0CTOFCalibrationConstants {delay} {step} 300 750000 0 2 V3.0CTOFCalibrationConstants 0 0 0 0 0 -1', s ** 2, peaks)
    for _ in range(20):
        s = (times - 240 + 0.3 * s ** 2 - 0.002 * s ** 3) / np.sqrt(1e12 / 740000)
    flex(tmp_path / 'plate' / '0_A10' / '1' / '1SRef', f'V1.0CTOF2CalibrationConstants {delay} {step} 240 740000 -0.3 0.002 0.5 2', s ** 2 - 0.5, peaks)
    lift = [-478.6, 868.8, 0.88, -0.1675, 0.00758, -0.000174, 1.6e-06]
    s = np.linspace(8.4, 36.7, n)
    flight = np.polynomial.Polynomial(lift)(s) + 2000.0
    lift_times = 9000 + 0.4 * np.arange(n)
    # (its polynomial holds between 8.4 and 36.7, the square roots of m/z 70 and 1347; the reference mass' polynomial before it is not the precursor's)
    lifted = np.interp(lift_times[(lift_times > flight[0]) & (lift_times < flight[-1])], flight, s) ** 2
    numbers = ' '.join(map(str, lift))
    flex(tmp_path / 'plate' / '0_A2' / '1' / '1135.4500.LIFT' / '1SRef', f'V1.0CLift2CalibrationConstants V3.0CTOFCalibrationConstants {lift_times[lift_times > flight[0]][0]} 0.4 0 0 0 2 9 '
         f'V1.0CCalibPolynomial V1.0VectorDouble 7 -425.3 847.1 4.0 -0.45 0.02 -0.0005 5.2e-06  757.39 8.37 27.5  0 1990.0 2000.0 1135.45 V1.0CCalibPolynomial V1.0VectorDouble 7 {numbers}  '
         f'1135.45 8.4 36.7  0 0 V1.0CLift2CalibrationConstants', lifted, {300.16: 9000.0, 446.21: 7000.0, 503.23: 3000.0, 989.39: 12000.0, 1135.45: 9000.0}, extra = '##$Parent= 1135.45 \n', width = 0.05)
    df, survey = read(tmp_path / 'plate')
    assert df.attrs['spectra'] == ['0_A2/1/1SRef', '0_A10/1/1SRef'] and df.attrs['detected_mode'] == 'negative'
    assert all(np.allclose(strongest(*x), list(peaks), atol = 0.02) for x in survey)
    # the LIFT spectrum has its precursor's calibration, and the precursor itself is no fragment
    assert df['m/z'].tolist() == [1135.45] and df['precursor_charge'].tolist() == [1] and df['scan'].tolist() == ['0_A2/1/1135.4500.LIFT/1SRef'] and len(df['peak_d'][0]) <= 100
    assert np.allclose(np.sort(list(df['peak_d'][0])[:4]), [300.16, 446.21, 503.23, 989.39], atol = 0.03) and max(df['peak_d'][0]) < 1134
    # the same from a zip of the folder, one spectrum's folder, its fid, and a .cc
    with zipfile.ZipFile(tmp_path / 'plate.zip', 'w') as archive:
        for path in sorted((tmp_path / 'plate').rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(tmp_path))
        archive.writestr('__MACOSX/plate/0_A2/1/1SRef/._fid', b'')
    zipped, again = read(tmp_path / 'plate.zip')
    assert zipped['peak_d'].tolist() == df['peak_d'].tolist() and all(np.array_equal(a[0], b[0]) for a, b in zip(survey, again))
    single = tmp_path / 'plate' / '0_A2' / '1' / '1SRef'
    assert all(np.array_equal(read(path)[1][0][0], survey[0][0]) for path in (single, single / 'fid')) and read(single)[0].attrs['spectra'] == ['1SRef']
    (tmp_path / 'plate').rename(tmp_path / 'plate 1.5')
    written = extract_spectra(str(tmp_path / 'plate 1.5'), file_format = 'cc')
    assert written == str(tmp_path / 'plate 1.5.cc')
    stored, again = read(written)
    assert stored['peak_d'].tolist() == df['peak_d'].tolist() and stored.attrs['spectra'] == df.attrs['spectra'] and np.array_equal(again[1][0], survey[1][0])
    # a .t2d, whose flight times bend with m/z, and, in an MS/MS spectrum, with the precursor
    for name, precursor in (('ms.t2d', 0.0), ('msms.T2D', 1700.0)):
        a, b = 2.6e-7, 2e-5 if not precursor else 0.012
        bend = b / np.sqrt(precursor) if precursor else b
        s = np.linspace(28, 45, n)
        flight = 100 + (s - bend * s ** 2) / np.sqrt(a)
        grid_t = np.linspace(flight[0], flight[-1], n)
        packed = zlib.compress(profile(np.interp(grid_t, flight, s) ** 2, peaks).astype('<f4').tobytes())
        header = bytearray(0x1e4)
        header[:8] = b'\xf1\xb6\xa4\x00\x34\x12\x5a\xa5'
        struct.pack_into('<2I2d', header, 0xc8, n, len(packed), grid_t[0], grid_t[1] - grid_t[0])
        struct.pack_into('<4d', header, 0x10c, 100, a, b, precursor)
        (tmp_path / name).write_bytes(bytes(header) + packed)
        df, survey = read(tmp_path / name)
        assert np.allclose(strongest(*survey[0]) if not precursor else np.sort(list(df['peak_d'][0])[:4]), list(peaks), atol = 0.02) and df['m/z'].tolist() == [1700.0] * bool(precursor)
    for size in (5000, 100):
        (tmp_path / 'short.t2d').write_bytes((tmp_path / 'ms.t2d').read_bytes()[:size])
        with pytest.raises(ValueError, match = 'cut short'):
            load_spectra_filepath(str(tmp_path / 'short.t2d'))
    # text: a profile without header lines, a table of several spectra, a peak list that names its columns, and a decimal comma
    np.savetxt(tmp_path / 'a.xy', np.stack([grid, ints], axis = 1), fmt = ['%.4f', '%d'])
    df, survey = read(tmp_path / 'a.xy')
    assert df.empty and df.attrs['spectra'] == ['a'] and np.allclose(strongest(*survey[0]), list(peaks), atol = 0.02)
    (tmp_path / 'b.csv').write_text('m/z,Control,Treated\n' + ''.join(f'{m:.4f},{i:.0f},{2 * i:.0f}\n' for m, i in zip(grid, ints)))
    df, survey = read(tmp_path / 'b.csv')
    assert df.attrs['spectra'] == ['Control', 'Treated'] and all(np.allclose(strongest(*x), list(peaks), atol = 0.02) for x in survey)
    (tmp_path / 'c.txt').write_text('Spectrum: F:\\plate\\1SRef\n\nm/z\ttime\tIntens.\tSN\n1257,42\t30940,1\t730,2\t24,5\n1485,53\t33960\t987\t40\n', encoding = 'latin-1')
    df, survey = read(tmp_path / 'c.txt')
    assert np.allclose(survey[0], [[1257.42, 1485.53], [730.2, 987.0]])
    (tmp_path / 'd.txt').write_text('1257. 730.\n1485.53 987\n1663.58 .5\n')
    assert np.allclose(read(tmp_path / 'd.txt')[1][0], [[1257.0, 1485.53, 1663.58], [730.0, 987.0, 0.5]])
    # (a decimal comma also counts where the first row has whole numbers)
    (tmp_path / 'i.txt').write_text('m/z\tIntens.\n1257\t730\n1485,53\t987,5\n')
    assert np.allclose(read(tmp_path / 'i.txt')[1][0], [[1257.0, 1485.53], [730.0, 987.5]])
    # the text export of a LIFT spectrum, named for its precursor as flexAnalysis and Bruker's own folders name it
    for psd_name in ('HMO-2-LIFT1700.txt', '1700.0_LIFT.txt'):
        (tmp_path / psd_name).write_bytes((tmp_path / 'a.xy').read_bytes())
        psd = read(tmp_path / psd_name)[0]
        assert psd['m/z'].tolist() == [1700.0] and np.allclose(np.sort(list(psd['peak_d'][0])[:4]), list(peaks), atol = 0.02), psd_name
    # a text export named .raw, as other MALDI software writes a profile, is no Thermo file, while a zero-filled download still is one
    (tmp_path / 'a_profile.raw').write_bytes((tmp_path / 'a.xy').read_bytes())
    assert np.allclose(read(tmp_path / 'a_profile.raw')[1][0], read(tmp_path / 'a.xy')[1][0])
    (tmp_path / 'cut.raw').write_bytes(bytes(4096))
    with pytest.raises(ValueError, match = 'damaged or incomplete Thermo'):
        load_spectra_filepath(str(tmp_path / 'cut.raw'))
    # a last column without a value, intensities in percent beside the intensities, and numbered peaks
    for name, text in (('e.txt', 'm/z\ttime\tIntens.\tSN\tComment\n1257.42\t30940\t730\t24\n1485.53\t33960\t987\t40\n'), ('f.csv', 'm/z,Intensity,Intensity (%)\n1257.42,730,74\n1485.53,987,100\n'),
                       ('g.txt', '#\tm/z\tIntens.\tSN\n1\t1257.42\t730\t24\n2\t1485.53\t987\t40\n'), ('h.txt', '# m/z intensity\n1257.42 730\n1485.53 987\n')):
        (tmp_path / name).write_text(text)
        listed = [(s['m/z array'].tolist(), s['intensity array'].tolist()) for s in candycrunch.utils.read_spectrum_text(str(tmp_path / name))]
        assert listed == [([1257.42, 1485.53], [730.0, 987.0])], name
    # an NMR spectrum lies in an fid and an acqus as well
    flex(tmp_path / 'nmr', '', grid, peaks)
    (tmp_path / 'nmr' / 'acqus').write_text('##TITLE= Parameter file, TopSpin\n##$BYTORDA= 0 \n##$TD= 65536 \n##$SFO1= 600.13 \n##END= \n')
    with pytest.raises(ValueError, match = 'no MALDI-TOF spectrum'):
        load_spectra_filepath(str(tmp_path / 'nmr'))
    (tmp_path / 'notes.txt').write_text('no spectrum\n')
    with pytest.raises(ValueError, match = 'no columns of m/z and intensities'):
        load_spectra_filepath(str(tmp_path / 'notes.txt'))
    # mzXML as CompassXport writes it: time 0, neither profile nor centroids stated, and a LIFT spectrum's precursor only in its source path; without any time, too
    fragments = {300.16: 9000.0, 446.21: 7000.0, 503.23: 3000.0, 989.39: 12000.0}
    small = np.arange(np.sqrt(200), np.sqrt(1140), 0.0003) ** 2

    def mzxml(name, level, mzs, ints, time = ' retentionTime="PT0.00000000S"', source = '', model = 'Bruker Daltonics ultraFlex TOF/TOF'):
        data = base64.b64encode(np.stack([mzs, ints], axis = 1).astype('>f8').tobytes()).decode()
        (tmp_path / name).write_text(f'<?xml version="1.0"?><mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_2.1"><msRun><parentFile fileName="C:/data/0_A2/1/{source}1SRef/fid" '
                                     f'fileType="RAWData"/><msInstrument><msModel category="msModel" value="{model}"/></msInstrument><scan num="1" msLevel="{level}" polarity="+"{time}><peaks '
                                     f'precision="64" byteOrder="network" pairOrder="m/z-int">{data}</peaks></scan></msRun></mzXML>')
        return tmp_path / name
    df, survey = read(mzxml('ms.mzXML', 1, grid, ints))
    assert df.attrs['detected_mode'] == 'positive' and np.allclose(strongest(*survey[0]), list(peaks), atol = 0.02)
    assert np.array_equal(read(mzxml('untimed.mzXML', 1, grid, ints, time = '', model = ''))[1][0][0], survey[0][0])
    path = mzxml('msms.mzXML', 2, small, np.round(profile(small, {m - 0.2: i for m, i in fragments.items()}, width = 0.05)), source = '1135.4500.LIFT/')
    df, survey = read(path)
    assert df['m/z'].tolist() == [1135.45] and not survey and np.allclose(np.sort(list(df['peak_d'][0])[:4]), np.array(list(fragments)) - 0.2, atol = 0.03)
    # fragments 0.2 m/z off, as LIFT spectra give them, are annotated
    out = wrap_inference(str(path), 'N', modification = 'PA', max_charge = 1)
    assert len(out) == 1 and out['composition'].iat[0] == {'Hex': 3, 'HexNAc': 2, 'dHex': 1}
    # a time axis is still asked of electrospray files
    with pytest.raises(ValueError, match = 'has no retentionTime'):
        load_spectra_filepath(str(mzxml('esi.mzXML', 1, grid, ints, time = '', model = 'ESI-TOF')))


def test_maldi_quantification(tmp_path, capsys, monkeypatch):
    # The MS spectra of a MALDI-TOF file are its glycan composition table: sodium adducts of N-glycans with a free reducing end, in amounts of our choosing, on a
    # falling baseline, 150 ppm off, beside matrix peaks between the glycans' masses
    rng = np.random.default_rng(0)
    names = ['H3N2F1', 'H5N2', 'H6N2', 'H7N2', 'H8N2', 'H9N2', 'H3N3', 'H3N3F1', 'H4N3', 'H4N3F1', 'H5N3', 'H5N3F1', 'H3N4', 'H3N4F1', 'H4N4', 'H4N4F1', 'H5N4', 'H5N4F1', 'H3N5F1', 'H4N5F1',
             'H5N5', 'H5N5F1', 'H6N5', 'H6N5F1', 'H5N4F2', 'H7N6', 'H7N6F1']
    comps = [dict(zip(('Hex', 'HexNAc', 'dHex'), map(int, re.fullmatch(r'H(\d+)N(\d+)(?:F(\d+))?', n).groups(default = '0')))) for n in names]
    comps = [{k: v for k, v in c.items() if v} for c in comps]
    masses = np.array([composition_to_mass(c) + mass_dict['Na+'] for c in comps])
    amounts = {name: np.exp(rng.normal(0, 1, len(comps))) for name in ('Control', 'Treated')}
    grid = np.arange(np.sqrt(850), np.sqrt(2650), 0.0004) ** 2

    def spectrum(amounts, masses = masses):
        ions = [(mz * (1 + 150e-6) + k * 1.00286, 4000 * a * x) for mz, a in zip(masses, amounts) for k, x in enumerate(isotope_distribution({'C': int(mz * 0.0378), 'H': int(mz * 0.063), 'O': int(mz * 0.028)}, peaks = 6))]
        ions += [(np.floor(mz) + (0.5 + 0.0005 * mz) % 1, 800.0) for mz in rng.uniform(860, 2600, 15)]
        ints = 300 * np.exp(-grid / 1000) + rng.normal(0, 8, len(grid))
        for mz, height in ions:
            a, b = np.searchsorted(grid, [mz - 0.6, mz + 0.6])
            # (the points lie ever further apart, with the square root of m/z, as the peaks widen)
            ints[a:b] += height * np.exp(-0.5 * ((grid[a:b] - mz) / (0.1 * np.sqrt(mz / 1500))) ** 2)
        return ints.clip(0).round()

    def write(name, columns):
        np.savetxt(tmp_path / name, np.column_stack([grid] + list(columns.values())), fmt = ['%.4f'] + ['%d'] * len(columns), delimiter = ',', header = ','.join(['m/z'] + list(columns)), comments = '')
        return str(tmp_path / name)

    def shares(df, column):
        return {format_composition(c, 'letters'): x for c, x in zip(df['composition'], df[column]) if x > 0}
    path = write('plate.csv', {name: spectrum(a) for name, a in amounts.items()})
    df, peaks = wrap_inference(path, 'N', modification = 'custom', max_charge = 1, spectra = True)
    said = capsys.readouterr().out
    assert "in 2 of 2 MS spectra, as [M+Na]+ ions" in said and 'WARNING' not in said and 'Overriding' not in said
    assert peaks == [None] * len(df) and df['top1_pred'].isna().all() and (df['num_spectra'] == 0).all() and (df['adduct'] == 'Na+').all() and (df['q_value'] <= 0.05).all()
    assert abs(df['rel_abundance'].sum() - 100) < 1e-6 and df['notes'].str.startswith('MS signal only').all() and (df['ppm_error'] < 20).all()
    for name, a in amounts.items():
        found = shares(df, f'rel_abundance_{name}')
        assert abs(sum(found.values()) - 100) < 1e-6 and sum(x for n, x in found.items() if n not in names) < 3
        assert len(set(names) & set(found)) >= 25 and all(abs(found.get(n, 0) - x) < 0.15 * x + 0.5 for n, x in zip(names, a / a.sum() * 100))
    # settings that do not fit (the defaults: a reduced glycan in negative mode; the file does not state its ion mode) give way to those its masses show
    again = wrap_inference(path, 'N')
    said = capsys.readouterr().out
    assert "Overriding the reducing end to 'unreduced' and the ion mode to positive" in said
    assert again.attrs['overrides'] == {'trap': 'other', 'modification': 'custom', 'mass_tag': None, 'max_charge': 3}
    assert np.allclose(again['rel_abundance'], df['rel_abundance'])
    # masses that no glycan has are no glycans
    assert len(wrap_inference(write('other.csv', {'x': spectrum(amounts['Control'], masses + rng.uniform(-8, 8, len(masses)))}), 'N', modification = 'custom', max_charge = 1)) < 5
    assert 'hardly any peak' in capsys.readouterr().out
    # and a spectrum copied without its acqus is none, which the run says in terms of MALDI-TOF
    (tmp_path / 'bare' / '1SRef').mkdir(parents = True)
    (tmp_path / 'bare' / '1SRef' / 'fid').write_bytes(bytes(400))
    assert wrap_inference(str(tmp_path / 'bare'), 'N', modification = 'custom', max_charge = 1).empty and 'no MALDI-TOF spectrum with peaks' in capsys.readouterr().out
    # the user's own list alone, from the command line
    from candycrunch import cli
    cli.main(['--spectra_filepath', path, '--glycan_class', 'N', '--modification', 'unreduced', '--max_charge', '1', '--glycan_database', 'H5N2', 'H5N4F1', 'H5N4', '--composition_format', 'letters',
              '--output', str(tmp_path / 'own.csv')])
    own = pd.read_csv(tmp_path / 'own.csv')
    assert sorted(own['composition']) == ['H5N2', 'H5N4', 'H5N4F1'] and own['rel_abundance_Control'].notna().all()
    # a batch whose MS/MS spectra are files of their own: the glycan they name has its amounts from the MS spectra, whose charge carrier its precursor is read with
    lost = {146.058: 20000, 162.053: 12000, 203.079: 14000, 365.132: 7000, 367.148: 26000, 570.227: 12000, 511.19: 5000}
    data = base64.b64encode(np.array([[1809.75 - loss, i] for loss, i in sorted(lost.items(), reverse = True)]).astype('>f8').tobytes()).decode()
    (tmp_path / 'msms.mzXML').write_text('<?xml version="1.0"?><mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_2.1"><msRun><parentFile fileName="C:/data/0_A2/1/1809.7500.LIFT/1SRef/fid" '
                                         'fileType="RAWData"/><msInstrument><msModel category="msModel" value="Bruker Daltonics ultraFlex TOF/TOF"/></msInstrument><scan num="1" msLevel="2" polarity="+" '
                                         f'retentionTime="PT0.00000000S"><peaks precision="64" byteOrder="network" pairOrder="m/z-int">{data}</peaks></scan></msRun></mzXML>')
    features, tables = wrap_inference_batch([str(tmp_path / 'msms.mzXML'), path], 'N', 1.0, modification = 'custom', max_charge = 1)
    at = [format_composition(c, 'letters') for c in features['composition']].index('H5N4F1')
    named = features.iloc[at]
    assert len(tables['msms']) == 1 and named['top1_pred'].endswith('GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc') and named[['n_files_ms2', 'evidence_msms', 'evidence_plate']].tolist() == [1, 'ms2', 'ms1_only']
    assert abs(named['plate'] - shares(df, 'rel_abundance')['H5N4F1']) < 1e-6 and (features['n_files_ms2'] == 0).sum() == len(features) - 1 == len(df) - 1
    assert np.allclose(np.sort(features['plate']), np.sort(df['rel_abundance'])) and (tables['plate']['evidence'] == 'ms1_only').all()
    # (its rows as in a batch of plates alone, with their charge carrier and notes)
    assert (tables['plate']['adduct'] == 'Na+').all() and tables['plate']['notes'].str.startswith('MS signal only').all()
    # (a list of the user's own beside the database adds to it, as in a run of the plate alone)
    beside = dict(modification = 'custom', max_charge = 1, glycan_database = ['H5N2', 'H5N4F1', 'H5N4'], database_mode = 'add')
    features, tables = wrap_inference_batch([str(tmp_path / 'msms.mzXML'), path], 'N', 1.0, **beside)
    assert len(tables['msms']) == 1 and sorted(shares(features, 'plate')) == sorted(shares(wrap_inference(path, 'N', **beside), 'rel_abundance')) and len(features) > 3
    # with the defaults, the plate, which states no ion mode, is read in the mode its own spectra show, whatever the MS/MS file before it states
    capsys.readouterr()
    features, _ = wrap_inference_batch([str(tmp_path / 'msms.mzXML'), path], 'N', 1.0)
    assert 'left out' not in capsys.readouterr().out and np.allclose(np.sort(features['plate']), np.sort(df['rel_abundance']))
    # (on its own, the MS/MS file has no MS spectra to show its charge carrier, and the run says how to name it, as does a batch of such files)
    assert wrap_inference(str(tmp_path / 'msms.mzXML'), 'N', modification = 'custom', max_charge = 1).empty and '--adducts Na+' in capsys.readouterr().out
    assert wrap_inference_batch([str(tmp_path / 'msms.mzXML')], 'N', 1.0, modification = 'custom', max_charge = 1)[0].empty and '--adducts Na+' in capsys.readouterr().out
    # (a run with MS/MS spectra that starts over keeps its MS spectra, here for a class its glycans are of)
    several = (tmp_path / 'msms.mzXML').read_text()
    scan = several[several.index('<scan'):several.index('</msRun>')]
    peaks = base64.b64encode(np.stack([grid, spectrum(amounts['Control'])], axis = 1).astype('>f8').tobytes()).decode()
    (tmp_path / 'one.mzXML').write_text(several.replace(scan, f'<scan num="1" msLevel="1" polarity="+" retentionTime="PT0.00000000S"><peaks precision="64" byteOrder="network" pairOrder="m/z-int">{peaks}</peaks></scan>'
                                                       + scan.replace('num="1"', 'num="2"')))
    switched, check = [], candycrunch.prediction.check_reducing_end
    monkeypatch.setattr(candycrunch.prediction, 'check_reducing_end', lambda *args, **kwargs: switched.append(1) or ('custom', None))
    kept = wrap_inference(str(tmp_path / 'one.mzXML'), 'N', modification = 'reduced', max_charge = 1)
    monkeypatch.setattr(candycrunch.prediction, 'check_reducing_end', check)
    assert len(kept) >= 25 and kept['rel_abundance'].notna().all()
    # a taxon without glycans of the other class has none to compare
    assert check_maldi_settings((candycrunch.prediction.load_spectra_filepath(path, extract_ms1 = True).attrs['ms1'], ['Control', 'Treated']), ({tuple(sorted(c.items())): 5 for c in comps}, None), 'plate',
                                rivals = {'O': {}}, modification = None) == {'adducts': ['Na+']}
    # with the wrong glycan class, N- and O-glycans together choose the reducing end, and a warning names the class
    capsys.readouterr()
    assert wrap_inference(path, 'O').attrs['overrides']['modification'] == 'custom'
    assert 'fit N-glycans at least twice as well' in capsys.readouterr().out
    # a peak list that numbers its peaks and gives several values for each is one spectrum
    peaks = centroid_maldi(grid, spectrum(amounts['Control']))
    pd.DataFrame({'Index': range(1, len(peaks) + 1), 'Centroid Mass': peaks[:, 0].round(4), 'Height': (peaks[:, 1] / 10).round(1), 'Area': peaks[:, 1].round(1), 'S/N Ratio': 9.0}).to_csv(tmp_path / 'list.csv', index = False)
    listed = wrap_inference(str(tmp_path / 'list.csv'), 'N', modification = 'custom', max_charge = 1)
    assert not [c for c in listed.columns if c.startswith('rel_abundance_')] and len(set(names) & set(shares(listed, 'rel_abundance'))) >= 25

    def mzxml(name, scans):
        # (each scan its polarity and a spectrum)
        body = ''.join(f'<scan num="{k + 1}" msLevel="1" polarity="{sign}" retentionTime="PT0.00000000S"><peaks precision="64" byteOrder="network" pairOrder="m/z-int">'
                       f'{base64.b64encode(np.stack([grid, ints], axis = 1).astype(">f8").tobytes()).decode()}</peaks></scan>' for k, (sign, ints) in enumerate(scans))
        (tmp_path / name).write_text('<?xml version="1.0"?><mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_2.1"><msRun><parentFile fileName="C:/data/0_A2/1/1SRef/fid" fileType="RAWData"/>'
                                     f'<msInstrument><msModel category="msModel" value="Bruker Daltonics ultraFlex TOF/TOF"/></msInstrument>{body}</msRun></mzXML>')
        return str(tmp_path / name)
    # a file of both ion modes gives the spectra of the one asked for, and files of both in one batch keep their own
    positive, negative = spectrum(amounts['Control']), spectrum(amounts['Treated'], masses - mass_dict['Na+'] - PROTON_MASS)
    both = mzxml('both.mzXML', [('+', positive), ('-', negative)])
    for charge, amount in ((1, amounts['Control']), (-1, amounts['Treated'])):
        found = shares(wrap_inference(both, 'N', modification = 'custom', max_charge = charge), 'rel_abundance')
        assert len(set(names) & set(found)) >= 25 and all(abs(found.get(n, 0) - x) < 0.15 * x + 0.5 for n, x in zip(names, amount / amount.sum() * 100)) and 'both ion modes' in capsys.readouterr().out
    features, tables = wrap_inference_batch([mzxml('neg.mzXML', [('-', negative)]), mzxml('pos.mzXML', [('+', positive)])], 'N', 1.0, modification = 'custom', max_charge = 1)
    assert len(tables['neg']) >= 25 and len(tables['pos']) >= 25 and tables['neg']['adduct'].isna().all() and (tables['pos']['adduct'] == 'Na+').all()
    # a transition list needs retention times, which these files do not have (one file, here as a string, is a batch of one)
    features, _ = wrap_inference_batch(path, 'N', 1.0, modification = 'custom', max_charge = 1, transitions = [{'name': 'x', 'composition': {'Hex': 5, 'HexNAc': 4}, 'RT': 10.0}])
    assert 'give its glycans as glycan_database' in capsys.readouterr().out and np.allclose(np.sort(features['plate']), np.sort(df['rel_abundance']))
    # a batch without any glycan has the columns of one with glycans, and a folder of spectra keeps its whole name
    blank = [write(f'blank {k}.csv', {'x': 300 * np.exp(-grid / 1000)}) for k in range(2)]
    features, _ = wrap_inference_batch(blank, 'N', 1.0, modification = 'custom', max_charge = 1)
    assert features.empty and set(features.columns) >= {'top1_pred', 'm/z', 'RT', 'composition', 'blank 0', 'blank 1', 'evidence_blank 0'}
    (tmp_path / 'patient 1.5').mkdir()
    assert candycrunch.utils.run_labels([str(tmp_path / 'patient 1.5'), 'runs/a.b.mzML']) == ['patient 1.5', 'a.b']
    # and two such folders are two runs, also under a path with capitals on a file system that tells them from small letters
    (tmp_path / 'Plate' / 'Patient 1.5').mkdir(parents = True)
    (tmp_path / 'Plate' / 'Patient 1.6').mkdir()
    assert len(candycrunch.utils.one_file_per_run([str(tmp_path / 'Plate' / name) for name in ('Patient 1.5', 'Patient 1.6')])) == 2


def test_maldi_divalent_carrier(tmp_path, capsys):
    # A calcium ion carries one charge by taking a proton's place besides, [M+Ca-H]+, not [M+Ca]+
    rng = np.random.default_rng(0)
    comps = [{'Hex': h, 'HexNAc': n, 'dHex': f} for h, n in ((3, 2), (5, 2), (6, 2), (3, 3), (4, 3), (5, 3), (3, 4), (4, 4), (5, 4), (3, 5), (4, 5), (5, 5), (6, 5), (7, 6)) for f in (0, 1)]
    comps = [{k: v for k, v in c.items() if v} for c in comps]
    masses = np.array([composition_to_mass(c) for c in comps]) + mass_dict['Ca2+'] - PROTON_MASS
    peaks = [(m + k * 1.0029, 1e4 * a * y) for c, m, a in zip(comps, masses, np.exp(rng.normal(0, 0.5, len(comps)))) for k, y in enumerate(isotope_distribution(get_formula(c), 5))]
    mzs, areas = map(np.array, zip(*sorted(peaks + list(zip(rng.uniform(900, 2600, 400), rng.uniform(5, 15, 400))))))
    rows, _ = candycrunch.prediction.quantify_maldi([(mzs, areas)], [tuple(sorted(c.items())) for c in comps], adducts = ['Ca2+'])
    assert len(rows) == len(comps) and np.allclose(np.sort(rows.index.values), np.sort(masses), atol = 0.01)
    # and a run names that ion
    np.savetxt(tmp_path / 'ca.txt', np.stack([mzs, areas], axis = 1), fmt = '%.4f')
    wrap_inference(str(tmp_path / 'ca.txt'), 'N', modification = 'custom', max_charge = 1, adducts = ['Ca2+'])
    assert 'as [M+Ca-H]+ ions' in capsys.readouterr().out


def test_wrap_inference_refuses_dia_runs():
    # A data-independent run's window centers name none of the precursors fragmented together, so it ran to an empty result that read as wrong settings
    spectra = pd.DataFrame({'m/z': [550.0], 'RT': [10.0], 'peak_d': [{204.09: 100.0}]})
    spectra.attrs.update(name = 'dia.raw', acquisition = 'DIA')
    with pytest.raises(ValueError, match = 'dia.raw is a data-independent'):
        wrap_inference(spectra, 'N')


def test_exactive_mzxml(tmp_path):
    # msconvert writes a Q Exactive's mzXML without filter lines and names only its quadrupole as analyzer; the model names the orbitrap, so the survey
    # scans count as accurate MS1 (read as an unknown analyzer, candidates were matched at 0.5 Da, where [M+H]+ readings took the [M+NH4]+ ions)
    data = base64.b64encode(np.array([[500.0, 10.0], [797.3034, 2e6]]).astype('>f8').tobytes()).decode()
    path = tmp_path / 'qe.mzXML'
    path.write_text('<?xml version="1.0"?><mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2"><msRun><msInstrument msInstrumentID="1">'
                    '<msManufacturer category="msManufacturer" value="Thermo Scientific"/><msModel category="msModel" value="Q Exactive Plus"/>'
                    '<msMassAnalyzer category="msMassAnalyzer" value="quadrupole"/></msInstrument>' + ''.join(
                        f'<scan num="{num}" msLevel="{level}" centroided="1" polarity="+" retentionTime="PT{rt}S" msInstrumentID="1">{precursor}<peaks '
                        f'precision="64" byteOrder="network" compressionType="none" contentType="m/z-int">{data}</peaks></scan>' for num, level, rt, precursor in
                        [(1, 1, 600, ''), (2, 2, 601, '<precursorMz precursorIntensity="2e6" activationMethod="HCD">797.3034</precursorMz>')]) + '</msRun></mzXML>')
    df = process_mzXML_stack(str(path), intensity = True, extract_ms1 = True)
    assert df.attrs['detected_trap'] == df.attrs['detected_ms1_trap'] == 'orbitrap' and df['analyzer'].tolist() == ['orbitrap']


def test_bruker_ion_trap_mzml(tmp_path):
    # The scans of test_bruker_mzxml as msconvert writes a Bruker ion trap .d to mzML: profiles, the HCT series model with the amaZon named in a userParam,
    # and the isolation window center as selected ion m/z, also with a charge state; mzML and mzXML of one run give the same spectra and precursors
    grid = np.arange(600, 1000, 0.03125)
    def profile(peaks):
        ints = sum(h * np.exp(-0.5 * ((grid - mz) / 0.05) ** 2) for mz, h in peaks)
        return np.where(ints < 1, 0, ints)
    def cv(acc, value = ''):
        return f'<cvParam cvRef="MS" accession="{acc}" name="" value="{value}"/>'
    def spectrum(i, level, rt, ints, precursor = None, charge = None):
        arrays = ''.join(f'<binaryDataArray encodedLength="0">{cv("MS:1000523")}{cv("MS:1000576")}{cv(acc)}<binary>'
                         f'{base64.b64encode(values.astype("<f8").tobytes()).decode()}</binary></binaryDataArray>' for acc, values in (('MS:1000514', grid), ('MS:1000515', ints)))
        prec = (f'<precursorList count="1"><precursor><isolationWindow>{cv("MS:1000827", precursor)}</isolationWindow><selectedIonList count="1"><selectedIon>'
                f'{cv("MS:1000744", precursor)}{cv("MS:1000041", charge)}</selectedIon></selectedIonList><activation>{cv("MS:1000133")}</activation></precursor>'
                f'</precursorList>') if precursor else ''
        return (f'<spectrum index="{i}" id="scan={i + 1}" defaultArrayLength="{len(grid)}">{cv("MS:1000511", level)}{cv("MS:1000129")}{cv("MS:1000128")}'
                f'<scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}" unitName="second"/></scan></scanList>'
                f'{prec}<binaryDataArrayList count="2">{arrays}</binaryDataArrayList></spectrum>')
    survey = [(965.79, 6e5), (965.9, 6e5), (965.844 + 1.003355 / 2, 9e5), (965.844 + 1.003355, 5.4e5), (675.36, 2e6), (675.97, 5e3)]
    fragments = profile([(675.3, 1e4), (800.3, 3e4), (900.4, 2e4)])
    spectra = [spectrum(0, 1, 3000, profile(survey)), spectrum(1, 2, 3002, fragments, 966.204528808594, 2), spectrum(2, 2, 3004, fragments, 675.813842773438, 1),
               spectrum(3, 2, 3006, fragments, 675.418823242188, 1)]
    path = tmp_path / 'amazon.mzML'
    path.write_text('<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><referenceableParamGroupList count="1">'
                    f'<referenceableParamGroup id="CommonInstrumentParams">{cv("MS:1000697")}<userParam name="instrument model" value="amaZon speed ETD"/>'
                    '</referenceableParamGroup></referenceableParamGroupList><instrumentConfigurationList count="1"><instrumentConfiguration id="IC1">'
                    f'<referenceableParamGroupRef ref="CommonInstrumentParams"/><componentList count="1"><analyzer order="2">{cv("MS:1000083")}</analyzer></componentList>'
                    f'</instrumentConfiguration></instrumentConfigurationList><run id="r"><spectrumList count="4">{"".join(spectra)}</spectrumList></run></mzML>')
    df = process_mzML_stack(str(path), intensity = True, extract_ms1 = True)
    _, ms1_mzs, _, _ = df.attrs['ms1']
    # One centroid per isotope (the Gaussian fit made two of the dipping top), and the noise shoulder stays apart, as in test_bruker_mzxml
    assert np.sum(np.abs(ms1_mzs - 965.85) < 0.3) == 1 and np.sum(np.abs(ms1_mzs - 966.35) < 0.2) == 1 and np.sum(np.abs(ms1_mzs - 675.97) < 0.1) == 1
    # Every precursor moves onto its monoisotopic centroid, also the charged one, and keeps its header charge
    assert np.allclose(df['m/z'], [965.844, 675.36, 675.36], atol = 0.02) and df['precursor_charge'].tolist()[0] == 2
    assert df.attrs['detected_trap'] == df.attrs['detected_ms1_trap'] == 'amazon' and df.attrs['detected_mode'] == 'negative'


@pytest.mark.parametrize('model', ['amaZon speed', 'HCTultra', 'LC/MSD Trap XCT ultra II'])
def test_bruker_yep(tmp_path, model):
    # A Bruker ion trap .d folder (amaZon): Analysis.yep pages of zlib records, a spectrum header (type 316) and a line spectrum (type 315, kind 2000) per
    # spectrum, and the parameter definitions; MS2 headers give the isolation target (966.20 for a [M-2H]2- at 965.844) and the trigger charge. HCT files
    # (pwiz's Sample_1-A,1_01_985.d) put 80 bytes with an A0 BF signature before the block chain and start it with an A1 BF block; Agilent's LC/MSD Trap XCT
    # (GPST000153) starts it with A1 BF blocks of types 10, 11 and 12 and has no type 2 block
    hct, xct = model.startswith('HCT'), model.startswith('LC/MSD')
    def record(kind, number, spectrum, body):
        packed = zlib.compress(body)
        key = (31, 0, 0, spectrum, 2000 if spectrum else 1000, 11)
        return struct.pack('<4s5I6I', b'\xfa\x0b\xdb\xdb', len(packed), 3, kind, number, 3, *key) + packed + bytes(16) + b'   '
    def spectrum(number, ticks, peaks, precursor = None, charge = 0):
        params = struct.pack('<5I', 2, 0x6b, 1, 0x403, charge)
        header = struct.pack('<ifIff3f5I', ticks, sum(i for _, i in peaks), number, 100, 2000, 0, max(i for _, i in peaks), 0, ticks, 0, 3,
                             0 if precursor is None else 4, 20)
        header = header if precursor is None else header[:48] + struct.pack('<f', precursor) + header[48:]
        start = (struct.pack('<HIH48x', 56, 10, 0xbfa1) + struct.pack('<HIH24x', 32, 11, 0xbfa1) + struct.pack('<HIH12x', 20, 12, 0xbfa1) if xct else
                 struct.pack('<HIH4x', 12, 2, 0xbfa1 if hct else 0xbfa2))
        body = ((bytes(20) + struct.pack('<HH', 4, 0xbfa0) + bytes(56) if hct or xct else b'') + start +
                struct.pack('<HIH', 8 + len(params), 8, 0xbfa0) + params + np.array(peaks, dtype = '<f4').tobytes())
        return record(316, 2 * number, number, header) + record(315, 2 * number + 1, number, body)
    definitions = b''.join(struct.pack('<II', pid, 2) + b"\x1d'\xab\xbf" + struct.pack('<I', len(name) + 1) + name + b'\x00' for pid, name in
                           [(0x6b, b'iIonNeg'), (0x403, b'iTrgChrgAto02')]) + b"\x1d'\xab\xbf" + struct.pack('<I', len(model) + 1) + model.encode() + b'\x00'
    survey = [(675.36, 2e6), (965.844, 6e5), (965.844 + 1.003355 / 2, 9e5), (965.844 + 1.003355, 5.4e5), (966.47, 4e3)]
    fragments = [(290.09, 1e4), (675.3, 1e4), (800.3, 3e4)]
    records = (record(315, 1, 0, definitions) + spectrum(1, 2812500, survey) + spectrum(2, 2813000, fragments, 966.2045, 2) +
               spectrum(3, 2813500, fragments, 675.8138, 1))
    folder = tmp_path / 'run.d'
    folder.mkdir()
    (folder / 'Analysis.yep').write_bytes(b'Yellop1.1\x00' + bytes(8) + b'\xfa\x0b\x00\xee' + struct.pack('<I', 24 + len(records)) + bytes(20) + records)
    df = load_spectra_filepath(str(folder), extract_ms1 = True)
    # Both precursors move onto their monoisotopic centroids; Bruker's trigger charge 2 is kept, its charge 1 counts as undetermined
    assert np.allclose(df['m/z'], [965.844, 675.36], atol = 0.01)
    assert df['precursor_charge'].tolist()[0] == 2 and np.isnan(df['precursor_charge'].tolist()[1])
    # RT ticks are 64 us, and the MS2 peaks are the line spectrum's
    assert np.allclose(df['RT'], np.array([2813000, 2813500]) * 64e-6 / 60)
    assert len(df['peak_d'][0]) == 3 and max(df['peak_d'][0], key = df['peak_d'][0].get) == pytest.approx(800.3)
    assert df.attrs['detected_trap'] == 'amazon' and df.attrs['detected_mode'] == 'negative' and len(df.attrs['ms1'][0]) == 1
    assert df['analyzer'].tolist() == [df.attrs['detected_trap']] * 2 and df['polarity'].tolist() == ['-'] * 2 and df['isolation_width'].isna().all()


def test_bruker_baf(tmp_path):
    # A Bruker Q-TOF .d folder (otofControl): analysis.baf blocks (length, type with the A0 BF signature, header length) with the parameter definitions
    # (3001: entries with their number and short name at byte 20), the method's values (2001: a set of (number, 8-byte value) records), and per spectrum a
    # header (2002: number, RT in ms; sub-blocks with its values, precursor list and TOF calibration), a profile (1001, not read) and a line spectrum (1002:
    # float64 positions on the digitizer's time axis, float32 intensities). The spectra's C1 is the method's times 1 + e (temperature compensation)
    delay, timebase, c0, c1, c2, c4, e = 17312.0, 0.2, 312.48, 155567.06, 9.18e-05, -0.00143, -1.2e-06
    names = {'Mode_IonPolarity': 0, 'Mode_ScanBegin': 1213, 'Collision_Energy_Act': 1480, 'MSMS_IsolationMass_Act': 1521, 'MSMS_PreCursorChargeState': 1538,
             'Quadrupole_IsolationResolution_Act': 1449, 'Calibration_Tof2CalC1': 1149, 'TOF_DeviceTempGradient1': 1284}

    def block(kind, header, body = b''):
        return struct.pack('<3I', 12 + len(header) + len(body), 0xbfa00000 | kind, 12 + len(header)) + header + body

    def records(values):
        return b''.join(struct.pack('<H', k) + (struct.pack('<q', v) if isinstance(v, int) else struct.pack('<d', v)) for k, v in values.items())

    def line_spectrum(number, peaks, gradient):
        # Positions from the method's C1 and m/z times 1 + e or, where the instrument compensates with its own temperature gradient, the spectrum's C1
        cal, f = (c1 * (1 + e), 1) if gradient else (c1, 1 + e)
        positions = np.array([(c0 + np.sqrt(1e12 / cal * (m * f + c4)) + c2 * m * f - delay) / timebase for m, _ in peaks], dtype = '<f8')
        n = len(peaks)
        return block(0x1002, struct.pack('<4I', number, number, 3, n) + bytes(24), struct.pack('<4I', n, 40, 40 + 8 * n, 40 + 12 * n) + bytes(24) +
                     positions.tobytes() + np.array([i for _, i in peaks], dtype = '<f4').tobytes() + np.ones(n, dtype = '<f4').tobytes())

    definitions = b''.join(struct.pack('<2HBBH6H', 20 + len(name) + 1, number, 5, 1, 0, 20, 0, 0, 0, 0, 0) + name.encode() + b'\x00' for name, number in names.items())
    survey = [(675.36, 2e6), (965.844, 9e5), (965.844 + 1.003355 / 2, 6e5), (965.844 + 1.003355, 3e5), (966.47, 4e3)]
    fragments = [(290.09, 1e4), (675.3, 1e4), (800.3, 3e4), (965.85, 5e4), (966.35, 4e4)]

    def run(gradient):
        # The method's values, with TOF_DeviceTempGradient1 (ppm/C) where the instrument compensates C1 itself
        method = {0: 1, 1213: 50.0, 1149: c1, **({1284: gradient} if gradient else {})}
        data = block(0x3001, b'', definitions) + block(0x2001, bytes(8), block(0x000d, struct.pack('<2I', len(method), 0x200), records(method)))
        for number, rt, precursor, charge, peaks in [(1, 150000, None, 0, survey), (2, 150600, 965.844, 2, fragments), (3, 151200, 675.3605, 1, fragments)]:
            values = {1480: 25.0, 1449: 4.0} if precursor else {1480: 7.0}
            values.update({1521: precursor, 1538: charge} if precursor else {})
            subs = (block(0x0001, struct.pack('<I', len(values)), records(values)) +
                    block(0x0005, struct.pack('<I', 1 if precursor else 0), struct.pack('<f', precursor) if precursor else b'') +
                    block(0x0006, struct.pack('<I', 10), struct.pack('<7d3I2d', delay, timebase, c0, c1 * (1 + e), c2, 0.0, c4, 3, 68, 2, 26.1, 25.6) + bytes(24)))
            data += (block(0x2002, struct.pack('<5I', 1, number, 3, rt, 0) + struct.pack('<If', 0x200, -1.0), subs) + block(0x1001, bytes(32)) +
                     line_spectrum(number, peaks, gradient))
        return data

    folder = tmp_path / 'run.d'
    folder.mkdir()
    data = run(0)
    (folder / 'analysis.baf').write_bytes(data)
    df = load_spectra_filepath(str(folder), extract_ms1 = True)
    # Both precursors move onto their monoisotopic survey centroids; Bruker's charge 2 is kept, its charge 1 counts as undetermined
    assert np.allclose(df['m/z'], [965.844, 675.36], atol = 1e-4)
    assert df['precursor_charge'].tolist()[0] == 2 and np.isnan(df['precursor_charge'].tolist()[1])
    # The line positions give back the m/z through the TOF calibration and the temperature factor; the doubly charged precursor's envelope is no fragment
    assert sorted(df['peak_d'][0]) == pytest.approx([290.09, 675.3, 800.3], abs = 1e-6) and len(df['peak_d'][1]) == 5
    assert np.allclose(df['RT'], [2.51, 2.52]) and df['scan'].tolist() == [2, 3] and df['collision_energy'].tolist() == [25.0, 25.0]
    assert df['isolation_width'].tolist() == [4.0, 4.0] and df['scan_low'].tolist() == [50.0, 50.0]
    assert df.attrs['detected_trap'] == 'other' and df.attrs['detected_ms1_trap'] == 'tof' and df.attrs['detected_mode'] == 'negative'
    assert df['analyzer'].tolist() == ['tof'] * 2 and df['polarity'].tolist() == ['-'] * 2 and df['activation'].tolist() == ['HCD'] * 2
    assert len(df.attrs['ms1'][0]) == 1 and df.attrs['ms1'][1][0] == pytest.approx(675.36, abs = 1e-4)
    # An instrument compensating C1 with its own temperature gradient (a compact) used the spectrum's C1 as it is
    (folder / 'analysis.baf').write_bytes(run(45.0))
    df = load_spectra_filepath(str(folder))
    assert np.allclose(df['m/z'], [965.844, 675.36], atol = 1e-4) and sorted(df['peak_d'][0]) == pytest.approx([290.09, 675.3, 800.3], abs = 1e-6)
    # A run stored as profile spectra only is refused with a hint
    (folder / 'analysis.baf').write_bytes(data.replace(struct.pack('<I', 0xbfa01002), struct.pack('<I', 0xbfa01003)))
    with pytest.raises(ValueError, match = 'profile spectra only'):
        load_spectra_filepath(str(folder))


def test_bruker_tsf(tmp_path, monkeypatch):
    # A timsTOF .d without ion mobility (timsTOF fleX, ESI): analysis.tsf (SQLite: Frames, FrameMsMsInfo, MzCalibration, GlobalMetadata) and per frame in
    # analysis.tsf_bin its byte size, the size of its zstd block, then the block of float64 line positions on the digitizer's time axis and float32
    # intensities. Survey frames are MsMsType 0, MS/MS frames are listed with their trigger mass, isolation width, charge and collision energy
    try:
        from compression.zstd import compress
    except ImportError:
        from zstandard import compress
    timebase, delay, c0, c1, c2, c4, dc1, t1_ref = 0.125, 31272.375, 278.333, 156145.33, -0.00065, 0.0, 20.0, 25.75

    def position(mz, t1):
        mz = mz * (1 + dc1 * 1e-6 * (t1 - t1_ref))
        return (c0 + np.sqrt(1e12 / c1 * (mz + c4)) + c2 * mz - delay) / timebase

    survey = [(675.36, 2e6), (965.844, 9e5), (965.844 + 1.003355 / 2, 6e5), (965.844 + 1.003355, 3e5), (966.47, 4e3)]
    fragments = [(290.09, 1e4), (675.3, 1e4), (800.3, 3e4), (965.85, 5e4), (966.35, 4e4)]
    # Frame 1 survey, 2 and 3 MS/MS of 965.84 (charge 2) and 675.36 (charge 1) with trigger masses at their monoisotopic survey lines, 4 an MS/MS frame
    # without lines
    rows = [(1, 150.0, 0, survey, 26.1), (2, 150.6, 2, fragments, 26.3), (3, 151.2, 2, fragments, 26.3), (4, 151.8, 2, [], 26.3)]
    msms = [(2, 1, 965.8441, 3.0, 2, -25.0), (3, 1, 675.3605, 1.0, 1, -20.0), (4, 1, 500.0, 1.0, None, -20.0)]

    def write(folder, metadata, maldi = False):
        folder.mkdir()
        data, frames = b'', []
        for frame, time, kind, peaks, t1 in rows:
            block = compress(np.array([position(m, t1) for m, _ in peaks], '<f8').tobytes() + np.array([i for _, i in peaks], '<f4').tobytes())
            frames.append((frame, time, '-', 1, kind, len(data), len(peaks), 1, t1, 24.0))
            data += struct.pack('<2I', 8 + len(block), len(block)) + block
        (folder / 'analysis.tsf_bin').write_bytes(data)
        db = sqlite3.connect(folder / 'analysis.tsf')
        db.execute('CREATE TABLE GlobalMetadata (Key TEXT, Value TEXT)')
        db.executemany('INSERT INTO GlobalMetadata VALUES (?, ?)', metadata.items())
        db.execute('CREATE TABLE Frames (Id INTEGER, Time REAL, Polarity TEXT, ScanMode INTEGER, MsMsType INTEGER, TimsId INTEGER, NumPeaks INTEGER, MzCalibration INTEGER, T1 REAL, T2 REAL)')
        db.executemany('INSERT INTO Frames VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)', frames)
        db.execute('CREATE TABLE MzCalibration (Id INTEGER, ModelType INTEGER, DigitizerTimebase REAL, DigitizerDelay REAL, T1 REAL, T2 REAL, dC1 REAL, dC2 REAL, C0, C1, C2, C3, C4)')
        db.execute('INSERT INTO MzCalibration VALUES (1, 1, ?, ?, ?, 24.0, ?, 0.0, ?, ?, ?, 0.0, ?)', (timebase, delay, t1_ref, dc1, c0, c1, c2, c4))
        db.execute('CREATE TABLE FrameMsMsInfo (Frame INTEGER, Parent INTEGER, TriggerMass REAL, IsolationWidth REAL, PrecursorCharge INTEGER, CollisionEnergy REAL)')
        db.executemany('INSERT INTO FrameMsMsInfo VALUES (?, ?, ?, ?, ?, ?)', msms)
        if maldi:
            db.execute('CREATE TABLE MaldiFrameInfo (Frame INTEGER, Chip INTEGER, SpotName TEXT)')
            db.execute("INSERT INTO MaldiFrameInfo VALUES (1, 0, 'A1')")
        db.commit()
        db.close()
        return str(folder)

    metadata = {'TimsCompressionType': '3', 'HasLineSpectra': '1', 'HasProfileSpectra': '0', 'MzAcqRangeLower': '150.000000'}
    run = write(tmp_path / 'run.d', metadata)
    df = load_spectra_filepath(run, extract_ms1 = True)
    # Both precursors move onto their monoisotopic survey lines; the empty MS/MS frame gives no row
    assert np.allclose(df['m/z'], [965.844, 675.36], atol = 1e-4)
    # Bruker writes no charge where it determined none, so its charge 1 is kept
    assert df['precursor_charge'].tolist() == [2, 1]
    # The line positions give back the m/z through the TOF calibration and the frame's temperature correction; the charge 2 precursor's envelope is no fragment
    assert sorted(df['peak_d'][0]) == pytest.approx([290.09, 675.3, 800.3], abs = 1e-6) and len(df['peak_d'][1]) == 5
    assert np.allclose(df['RT'], [2.51, 2.52]) and df['scan'].tolist() == [2, 3] and df['collision_energy'].tolist() == [25.0, 20.0]
    assert df['isolation_width'].tolist() == [3.0, 1.0] and df['scan_low'].tolist() == [150.0, 150.0]
    assert df.attrs['detected_trap'] == 'other' and df.attrs['detected_ms1_trap'] == 'tof' and df.attrs['detected_mode'] == 'negative'
    assert df['polarity'].tolist() == ['-'] * 2 and df['activation'].tolist() == ['HCD'] * 2
    assert len(df.attrs['ms1'][0]) == 1 and df.attrs['ms1'][1][0] == pytest.approx(675.36, abs = 1e-4) and len(df.attrs['ms1'][1]) == 5
    # Survey frames keep their TIMS_MS1_PEAKS most intense lines
    monkeypatch.setattr(candycrunch.utils, 'TIMS_MS1_PEAKS', 4)
    assert load_spectra_filepath(run, extract_ms1 = True).attrs['ms1'][1].tolist() == pytest.approx([675.36, 965.844, 966.3457, 966.8474], abs = 1e-3)
    # Headers only (the app's run detection) need no analysis.tsf_bin
    os.remove(os.path.join(run, 'analysis.tsf_bin'))
    assert [s['precursor'] for s in candycrunch.utils.read_tsf(run, peaks = False)][1] == {'mz': 965.8441, 'charge': 2}
    # Profile-only and MALDI runs are refused with a hint
    with pytest.raises(ValueError, match = 'profile spectra only'):
        load_spectra_filepath(write(tmp_path / 'profile.d', {**metadata, 'HasLineSpectra': '0', 'HasProfileSpectra': '1'}))
    with pytest.raises(ValueError, match = 'MALDI'):
        load_spectra_filepath(write(tmp_path / 'maldi.d', metadata, maldi = True))


def test_waters_raw(tmp_path):
    # A Waters MassLynx .raw folder (Fast DDA): _FUNCTNS.INF (a 416-byte record per function: scan type, ionization mode, centroid and lock mass bits; mass
    # range at 160), per function an .IDX (30-byte or older 22-byte records: points, bit 30 for calibrated m/z, TIC, RT, offset), an .STS (parameter
    # definitions, then a record per scan) and a .DAT of 12-byte centroids or 8-byte continuum points (intensity and m/z as mantissa and exponent); the
    # continuum MS/MS function is stored uncalibrated and takes the header's calibration, a polynomial in sqrt(m/z) (here sqrt(m/z) = c0 + c1 sqrt(stored))
    cal = [4e-3, 0.9998, 0.0, 0.0, 0.0, 0.0]
    folder = tmp_path / 'run.raw'
    folder.mkdir()

    def pack(value, bits, shift):
        e = int(np.floor(np.log2(value))) + 1 if value else 0
        return round(value * 2.0 ** (bits - e)) | e << shift if value else 0

    def function(k, head, scans, width, size, sts):
        data, index = b'', b''
        for rt, peaks in scans:
            info = len(peaks) | (1 << 30 if width == 12 else 0)
            index += struct.pack('<2I2f6sQ', 0, info, 0.0, rt, b'', len(data)) if size == 30 else struct.pack('<2I2f6s', len(data), info, 0.0, rt, b'')
            data += b''.join(struct.pack('<2I', pack(i, 21, 22), pack(m, 27, 27)) + bytes(width - 8) for m, i in peaks)
        defs = b''.join(struct.pack('<3H', number, 3, at) + name.ljust(26, b'\x00') + struct.pack('<H', 4) + bytes(14)
                        for number, at, name in [(62, 0, b'Collision Energy'), (77, 4, b'Set Mass')])
        stats = struct.pack('<4H', 32 + len(defs), 1, 8, 2) + bytes(24) + defs + b''.join(struct.pack('<2f', ce, mass) for ce, mass in sts)
        for suffix, content in (('IDX', index), ('DAT', data), ('STS', stats)):
            (folder / f'_FUNC{k:03d}.{suffix}').write_bytes(content)
        return struct.pack('<H', head) + bytes(158) + struct.pack('<f', 50.0) + bytes(124) + struct.pack('<f', 2000.0) + bytes(124)

    # Survey scan (function 1, ES-: ionization mode 9, centroided): a 3+ glycan at 965.844 and a 1+ one at 675.36
    survey = [(675.36, 2e6), (965.844, 9e5), (965.844 + 1.003355 / 3, 1e6), (965.844 + 2 * 1.003355 / 3, 6e5), (1200.5, 3e4)]
    # MS/MS (function 2, continuum): each fragment a peak of points evenly spaced in sqrt(m/z), as on the TOF grid, flanked by zeros
    fragments = [290.09, 512.2, 800.3]
    profile = [(((np.sqrt(f) + 2.2e-4 * k - cal[0]) / cal[1]) ** 2, h) for f in fragments for k, h in zip(range(-3, 4), [0, 20, 70, 100, 70, 20, 0])]
    # The DDA set masses sit above the survey centroids: on the 13C peak of the 3+ ion, and 0.06 above the 1+ one; function 3 is the lock mass reference
    (folder / '_FUNCTNS.INF').write_bytes(function(1, 18 | 9 << 5 | 0x400, [(10.0, survey)], 12, 30, [(4.0, 0.0)]) +
                                          function(2, 16 | 9 << 5, [(10.01, profile), (10.02, profile)], 8, 22, [(25.0, 965.844 + 1.003355 / 3 + 0.03), (20.0, 675.42)]) +
                                          function(3, 18 | 9 << 5 | 0x400 | 0x8000, [(10.015, [(554.2615, 5e4)])], 12, 30, [(4.0, 0.0)]))
    (folder / '_HEADER.TXT').write_text('\n'.join(f'$$ Cal Function {k}: ' + ','.join(map(str, cal)) + ',T1' for k in (1, 2, 3)))
    assert [s['scan'] for s in candycrunch.utils.read_waters(str(folder), peaks = False)] == ['function=1 process=0 scan=1', 'function=2 process=0 scan=1',
                                                                                             'function=2 process=0 scan=2']
    df = load_spectra_filepath(str(folder), extract_ms1 = True)
    # The 3+ precursor walks down its isotopes from the 13C peak and takes the walk's charge, the 1+ one is found 0.06 below its set mass; MassLynx stores no
    # charge states
    assert np.allclose(df['m/z'], [965.844, 675.36], atol = 1e-4) and df['precursor_charge'].iloc[0] == 3 and pd.isna(df['precursor_charge'].iloc[1])
    # Continuum points are calibrated and centroided (calibrated centroids are not calibrated again); the lock mass function is no survey scan
    assert sorted(df['peak_d'][0]) == pytest.approx(fragments, abs = 1e-3) and list(df['peak_d'][0].values()) == pytest.approx([280] * 3)
    assert len(df.attrs['ms1'][0]) == 1 and not np.any(np.abs(df.attrs['ms1'][1] - 554.2615) < 0.01) and df.attrs['ms1'][1][0] == pytest.approx(675.36, abs = 1e-4)
    assert df['scan'].tolist() == ['function=2 process=0 scan=1', 'function=2 process=0 scan=2'] and np.allclose(df['RT'], [10.01, 10.02])
    assert df['collision_energy'].tolist() == [25.0, 20.0] and df['scan_low'].tolist() == [50.0, 50.0] and df['polarity'].tolist() == ['-'] * 2
    assert df.attrs['detected_mode'] == 'negative' and df.attrs['detected_trap'] == 'other' and df.attrs['detected_ms1_trap'] == 'tof'
    # Ion mobility (HDMS) runs keep their spectra in .cdt files, which are not read
    (folder / '_func002.cdt').write_bytes(b'')
    with pytest.raises(ValueError, match = 'ion mobility'):
        load_spectra_filepath(str(folder))


def test_agilent_masshunter(tmp_path):
    # An Agilent MassHunter .d folder: AcqData/MSScan.bin (header with the offset of the first record at byte 88, one 284-byte record per scan),
    # MSTS.xml (number of scans), MSMassCal.bin (per scan: a count, A, t0, polynomial step) and MSPeak.bin (per scan: float64 flight times, then
    # float32 abundances); m/z = (A (t - t0))^2 minus the polynomial step (here c t, ValueUseFlags 2 in DefaultMassCal.xml). MS2 records give the isolation
    # target and MassHunter's charge state
    from candycrunch.utils import MASSHUNTER_SCAN
    a, t0, c = 0.000572794, 1024.818, -2e-8
    survey = [(675.36, 2e6), (965.844, 9e5), (965.844 + 1.003355 / 2, 6e5), (965.844 + 1.003355, 3e5), (966.47, 4e3)]
    fragments = [(290.09, 1e4), (675.3, 1e4), (800.3, 3e4), (965.85, 5e4), (966.35, 4e4)]
    scans = [(1, 2.5, 1, survey, 0.0, 0), (2, 2.51, 2, fragments, 965.846, 2), (3, 2.52, 2, fragments, 675.3605, 1)]
    records, peaks, calibration = np.zeros(len(scans), dtype = MASSHUNTER_SCAN), bytes(68), bytes(72)
    for k, (scan, rt, level, spectrum, mz, charge) in enumerate(scans):
        records[k] = (scan, rt, level, 0, 10.0 * (level - 1), mz, charge, len(calibration), 2, len(peaks), len(spectrum), 1)
        calibration += struct.pack('<i5d', 5, a, t0, 19996.0, 92106.0, c)
        times = np.array([np.sqrt(m) / a + t0 for m, _ in spectrum])
        for _ in range(3):
            times = np.sqrt(np.array([m for m, _ in spectrum]) + c * times) / a + t0
        peaks += times.astype('<f8').tobytes() + np.array([i for _, i in spectrum], dtype = '<f4').tobytes()
    folder = tmp_path / 'run.d'
    (folder / 'AcqData').mkdir(parents = True)
    (folder / 'AcqData' / 'MSScan.bin').write_bytes(bytes(88) + struct.pack('<i', 228) + bytes(136) + records.tobytes())
    (folder / 'AcqData' / 'MSTS.xml').write_text(f'<TimeSegments><TimeSegment><NumOfScans>{len(scans)}</NumOfScans></TimeSegment></TimeSegments>')
    (folder / 'AcqData' / 'MSMassCal.bin').write_bytes(calibration)
    (folder / 'AcqData' / 'DefaultMassCal.xml').write_text('<DefaultCalibration DefaultCalibrationID="1"><Step Number="2"><CalibrationFormula>Polynomial'
                                                           '</CalibrationFormula><ValueUseFlags>2</ValueUseFlags></Step></DefaultCalibration>')
    (folder / 'AcqData' / 'MSPeak.bin').write_bytes(peaks)
    # The third scan as from a time segment stored as centroids only: its centroid block comes first, then an empty profile block
    index = bytearray(records.tobytes())
    index[2 * 284 + 156:2 * 284 + 220], index[2 * 284 + 220:2 * 284 + 284] = index[2 * 284 + 220:2 * 284 + 284], struct.pack('<i', 1) + bytes(60)
    (folder / 'AcqData' / 'MSScan.bin').write_bytes(bytes(88) + struct.pack('<i', 228) + bytes(136) + bytes(index))
    df = load_spectra_filepath(str(folder), extract_ms1 = True)
    # Both precursors move onto their monoisotopic survey centroids; MassHunter's charge 2 is kept, its charge 1 counts as undetermined
    assert np.allclose(df['m/z'], [965.844, 675.36], atol = 1e-4)
    assert df['precursor_charge'].tolist()[0] == 2 and np.isnan(df['precursor_charge'].tolist()[1])
    # The doubly charged precursor's envelope is no fragment (without a charge state the envelope is not known, as in Q-TOF mzML); flight times give back the m/z
    assert sorted(df['peak_d'][0]) == pytest.approx([290.09, 675.3, 800.3], abs = 1e-6) and len(df['peak_d'][1]) == 5
    assert df['RT'].tolist() == [2.51, 2.52] and df['scan'].tolist() == [2, 3] and df['collision_energy'].tolist() == [10.0, 10.0]
    assert df.attrs['detected_trap'] == 'other' and df.attrs['detected_ms1_trap'] == 'tof' and df.attrs['detected_mode'] == 'positive'
    assert df['analyzer'].tolist() == ['tof'] * 2 and df['polarity'].tolist() == ['+'] * 2 and df['activation'].tolist() == ['HCD'] * 2
    assert len(df.attrs['ms1'][0]) == 1 and df.attrs['ms1'][1][0] == pytest.approx(675.36, abs = 1e-4)
    # A scan stored as a profile only (no centroid block) is skipped; a run whose survey scans are all profiles is refused
    index[2 * 284 + 156:2 * 284 + 160] = struct.pack('<i', 1)
    (folder / 'AcqData' / 'MSScan.bin').write_bytes(bytes(88) + struct.pack('<i', 228) + bytes(136) + bytes(index))
    assert load_spectra_filepath(str(folder))['scan'].tolist() == [2]
    index[220:224] = struct.pack('<i', 1)
    (folder / 'AcqData' / 'MSScan.bin').write_bytes(bytes(88) + struct.pack('<i', 228) + bytes(136) + bytes(index))
    with pytest.raises(ValueError, match = 'profile spectra only'):
        load_spectra_filepath(str(folder))
    # A run stored as profile spectra only is refused with a hint
    (folder / 'AcqData' / 'MSPeak.bin').unlink()
    with pytest.raises(ValueError, match = 'profile spectra only'):
        load_spectra_filepath(str(folder))


def test_sciex_wiff(tmp_path):
    # A SCIEX .wiff (OLE compound file, version 3 here: streams below 4096 bytes in the root's mini stream) with the streams read_wiff takes: per experiment
    # ExperimentHeaderEx (bins summed per point at 56, mass range at 66), and of Sample1 the scan index Idx, the IDA slots DDERealTimeData, TDCInfo (TOF bin in
    # ns) and TOFCalibrationData (default and per-scan A, t0); the .wiff.scan beside it holds each spectrum as a run-length byte code of its TOF profile
    from candycrunch.utils import WIFF_SCAN, read_compound_file

    def compound_file(streams):
        # Small streams in 64-byte mini sectors of the mini stream, the others, the mini stream, the mini FAT, the directory and the FAT in 512-byte sectors
        sectors, fat, ministream, minifat = [], [], b'', []

        def place(data, table, size):
            first = len(table)
            n = max(1, -(-len(data) // size))
            table += list(range(first + 1, first + n)) + [0xFFFFFFFE]
            return first, data.ljust(n * size, b'\0')

        entries = [['Root Entry', 5, -1, -1, -1, 0, 0]]
        for path, data in streams.items():
            parent = 0
            for k, name in enumerate(path.split('/')):
                child = next((i for i, e in enumerate(entries) if e[0] == name and e[7:] == [parent]), None)
                if child is None:
                    child = len(entries)
                    entries.append([name, 2 if k == len(path.split('/')) - 1 else 1, -1, -1, -1, 0, 0, parent])
                    # Siblings as a chain of right links under their parent's child link
                    last = entries[parent][4]
                    while last != -1 and entries[last][3] != -1:
                        last = entries[last][3]
                    entries[last if last != -1 else parent][3 if last != -1 else 4] = child
                parent = child
            if len(data) < 4096:
                start, block = place(data, minifat, 64)
                ministream += block
            else:
                start, block = place(data, fat, 512)
                sectors.append(block)
            entries[parent][5:7] = [start, len(data)]
        entries[0][5:7] = list(place(ministream, fat, 512)[:1]) + [len(ministream)]
        sectors.append(ministream.ljust(-(-len(ministream) // 512) * 512, b'\0'))
        first_minifat, block = place(np.array(minifat, '<u4').tobytes(), fat, 512)
        sectors.append(block)
        directory = b''.join(e[0].encode('utf-16-le').ljust(64, b'\0') + struct.pack('<HBB3i16x4x16x', 2 * len(e[0]) + 2, e[1], 1, *e[2:5]) +
                             struct.pack('<IQ', *e[5:7]) for e in entries)
        first_dir, block = place(directory, fat, 512)
        sectors.append(block)
        n_fat = -(-(len(fat) + 1) * 4 // 512)
        fat += [0xFFFFFFFD] * n_fat
        sectors.append(np.array(fat, '<u4').tobytes().ljust(n_fat * 512, b'\xff'))
        header = (b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1' + bytes(16) + struct.pack('<5H6x', 0x3E, 3, 0xFFFE, 9, 6) +
                  struct.pack('<9I', 0, n_fat, first_dir, 0, 4096, first_minifat, -(-len(minifat) * 4 // 512), 0xFFFFFFFE, 0) +
                  struct.pack('<109I', *range(len(fat) - n_fat, len(fat)), *[0xFFFFFFFF] * (109 - n_fat)))
        return header + b''.join(sectors)

    def spectrum(first, summed, peaks):
        # Each peak as five points around the stored point nearest its m/z (point k at TOF bin first + summed (k + 1)), coded as intensities (below 7C, or
        # 7C/7D/7E + 1/2/4 bytes) and gaps of empty points (80-FB, or FC/FD/FE + 1/2/4 bytes), FF at the end and FF padding to 4 bytes; gives the m/z of
        # the peaks' central points
        code, pos, centres = bytearray(), 0, []
        for mz, heights in sorted(peaks):
            centre = round(((np.sqrt(mz) / a + t0) / bin_ns - first) / summed - 1)
            centres.append((a * ((first + summed * (centre + 1)) * bin_ns - t0)) ** 2)
            for step, value in zip(range(centre - 2, centre + 3), heights):
                gap = step - pos
                code += b'' if not gap else bytes([0x80 + gap]) if gap < 0x7C else b'\xfc' + bytes([gap]) if gap < 256 else b'\xfd' + struct.pack('<H', gap) if gap < 65536 else b'\xfe' + struct.pack('<I', gap)
                code += bytes([value]) if value < 0x7C else b'\x7c' + bytes([value]) if value < 256 else b'\x7d' + struct.pack('<H', value) if value < 65536 else b'\x7e' + struct.pack('<I', value)
                pos = step + 1
        block = b'\xff' * 4 + struct.pack('<I', first) + b'\0' + code + b'\xff'
        return block + b'\xff' * (-len(block) % 4), centres

    a, t0, bin_ns = 0.000702096, 0.04, 0.0251173474
    envelope = [(965.844, (300, 9000, 31869, 9000, 300)), (965.844 + 1.003355 / 2, (200, 6000, 21000, 6000, 200)), (965.844 + 1.003355, (50, 1500, 5000, 1500, 50)),
                (675.36, (100, 2000, 70000, 2000, 100))]
    fragments = [(290.09, (30, 200, 300, 200, 30)), (800.3, (40, 255, 700, 255, 40)), (1500.7, (5, 50, 124, 50, 5))]
    # Two cycles of a survey scan and two dependent scans: the first dependent scan of each cycle fragmented a precursor, the second found none (no data)
    rows = [(1000.0, 1389000, 4, envelope), (1150.0, 400000, 8, fragments), (1300.0, None, 8, None), (1600.0, 1389100, 4, envelope),
            (1750.0, 400100, 8, fragments), (1900.0, None, 8, None)]
    scan_file, index, centres = bytearray(44), np.zeros(len(rows), WIFF_SCAN), []
    for k, (rt, first, summed, peaks) in enumerate(rows):
        block, mzs = spectrum(first, summed, peaks) if peaks else (b'', [])
        centres.append(mzs)
        index[k] = (len(scan_file) - 44, len(block), rt, 0, 0, 0)
        scan_file += block
    slots = np.zeros((2, 2, 4))
    slots[0, 0, [0, 2]], slots[1, 0, [0, 2]] = (965.846, 31869), (675.3605, 70000)
    calibration = struct.pack('<2dI', a, t0, 0) + struct.pack('<I', len(rows)) + b''.join(struct.pack('<2dI', a, t0, 0) for _ in rows)
    streams = {f'MethodSubtree/Method1/DeviceMethod0/Period0/Experiment{e}/ExperimentHeaderEx': bytes(56) + struct.pack('<I6x2d4x', 8 if e else 4, 50.0 if e else 600.0, 2000.0)
               for e in range(3)}
    streams.update({'SampleSubtree/Sample1/Idx': bytes(32) + index.tobytes(), 'SampleSubtree/Sample1/DDERealTimeData': bytes(32) + slots.tobytes(),
                    'SampleSubtree/Sample1/TDCInfo': bytes(32) + struct.pack('<d', bin_ns) + bytes(32), 'SampleSubtree/Sample1/TOFCalibrationData': bytes(32) + calibration,
                    # A stream above the mini stream cutoff, read from regular sectors
                    'SampleSubtree/Sample1/Log': bytes(range(256)) * 20,
                    # The IDA method, with the charge states it selects precursors of (uint16 at bytes 48 and 50)
                    'MethodSubtree/Method1/DeviceMethod0/DDE/DataDependant': bytes(48) + struct.pack('<2H', 2, 4)})
    path = tmp_path / 'run.wiff'
    path.write_bytes(compound_file(streams))
    assert read_compound_file(str(path)) == streams
    (tmp_path / 'run.wiff.scan').write_bytes(bytes(scan_file))
    for default_only in (False, True):
        if default_only:
            # Without per-scan records every scan takes the default calibration
            streams['SampleSubtree/Sample1/TOFCalibrationData'] = bytes(32) + calibration[:20] + struct.pack('<I', 0)
            path.write_bytes(compound_file(streams))
        df = load_spectra_filepath(str(path), extract_ms1 = True)
        # Both precursors move onto their survey centroids, a few mDa from the IDA m/z; SCIEX stores no charge states, so the first takes the one of IDA's
        # whose isotope spacing chains its envelope, the second, without isotopes, none
        assert np.allclose(df['m/z'], [centres[0][1], centres[3][0]], atol = 1e-5) and df['precursor_charge'].tolist()[0] == 2
        assert df['precursor_charge'].isna().tolist() == [False, True]
        assert [sorted(d) for d in df['peak_d']] == [pytest.approx(centres[1], abs = 1e-5), pytest.approx(centres[4], abs = 1e-5)]
        assert df['intensity'].tolist() == [31869, 70000] and df['RT'].tolist() == pytest.approx([1150.0 / 60000, 1750.0 / 60000])
        assert df['scan'].tolist() == ['sample=1 period=1 cycle=1 experiment=2', 'sample=1 period=1 cycle=2 experiment=2'] and df['scan_low'].tolist() == [50.0, 50.0]
        assert df.attrs['detected_trap'] == 'other' and df.attrs['detected_ms1_trap'] == 'tof' and df.attrs['detected_mode'] is None
        assert df['analyzer'].tolist() == ['tof'] * 2 and df['activation'].tolist() == ['HCD'] * 2
        rts, mzs, ints, offsets = df.attrs['ms1']
        assert len(rts) == 2 and np.allclose(mzs[:offsets[1]], centres[0], atol = 1e-4) and ints[:offsets[1]].tolist() == [74200, 50469, 33400, 8100]
    # A ZenoTOF's electron-activated experiment is ECD, and EThcD (EAciD) where its IDA method sets the collision energy by the precursor (byte 82)
    streams['MethodSubtree/Method1/DeviceMethod0/Period0/Experiment1/ExperimentTOFEx'] = 'EAD Simultaneous Trapping'.encode('utf-16-le')
    for dynamic, activation in ((0, 'ECD'), (1, 'EThcD')):
        streams['MethodSubtree/Method1/DeviceMethod0/DDE/DataDependantExEx'] = bytes(82) + bytes([dynamic])
        path.write_bytes(compound_file(streams))
        assert load_spectra_filepath(str(path))['activation'].tolist() == [activation] * 2
    # A run stopped within a cycle: the index ends with a survey scan and one dependent scan, the IDA slots with that scan's slot
    index = np.concatenate([index, np.zeros(2, WIFF_SCAN)]).astype(WIFF_SCAN)
    for k, (rt, first, summed, peaks) in enumerate([(2200.0, 1389200, 4, envelope), (2350.0, 400200, 8, fragments)]):
        block, mzs = spectrum(first, summed, peaks)
        centres.append(mzs)
        index[len(rows) + k] = (len(scan_file) - 44, len(block), rt, 0, 0, 0)
        scan_file += block
    streams['SampleSubtree/Sample1/Idx'] = bytes(32) + index.tobytes()
    streams['SampleSubtree/Sample1/DDERealTimeData'] = bytes(32) + slots.tobytes() + struct.pack('<4d', 965.846, 0, 31869, 0)
    path.write_bytes(compound_file(streams))
    (tmp_path / 'run.wiff.scan').write_bytes(bytes(scan_file))
    df = load_spectra_filepath(str(path))
    assert df['scan'].tolist() == [f'sample=1 period=1 cycle={c} experiment=2' for c in (1, 2, 3)] and df['m/z'].tolist()[2] == pytest.approx(centres[6][1], abs = 1e-4)
    # The spectra live in the .wiff.scan, which has to come with the .wiff
    (tmp_path / 'run.wiff.scan').unlink()
    with pytest.raises(ValueError, match = 'wiff.scan beside it'):
        load_spectra_filepath(str(path))
    # A SCIEX OS .wiff2 is an encrypted database
    (tmp_path / 'run.wiff2').write_bytes(bytes(4096))
    with pytest.raises(ValueError, match = 'encrypted'):
        load_spectra_filepath(str(tmp_path / 'run.wiff2'))


def test_tims_scans(tmp_path):
    # msconvert writes a timsTOF run, unless asked to combine ion mobility scans, as one spectrum per scan (native ID frame=f scan=s), each at its
    # frame's retention time. Each frame becomes one survey scan and each precursor's scans one MS2 spectrum, centroided on the TOF grid; taken one
    # by one, the scans of a frame were survey scans at one retention time, which crashed the XIC smoothing (OverflowError: cannot convert float
    # infinity to integer), and Bruker's charge 1 counted as undetermined
    def cv(acc, value = ''):
        return f'<cvParam cvRef="MS" accession="{acc}" name="" value="{value}"/>'
    def spectrum(i, frame, scan, level, rt, peaks, precursor = None):
        arrays = ''.join(f'<binaryDataArray encodedLength="0">{cv("MS:1000523")}{cv("MS:1000576")}{cv(acc)}<binary>'
                         f'{base64.b64encode(np.array(values, dtype = "<f8").tobytes()).decode()}</binary></binaryDataArray>'
                         for acc, values in (('MS:1000514', [m for m, _ in peaks]), ('MS:1000515', [x for _, x in peaks])))
        prec = (f'<precursorList count="1"><precursor><selectedIonList count="1"><selectedIon>{cv("MS:1000744", precursor)}{cv("MS:1000041", 1)}'
                f'</selectedIon></selectedIonList><activation>{cv("MS:1000133")}</activation></precursor></precursorList>') if precursor else ''
        return (f'<spectrum index="{i}" id="frame={frame} scan={scan}" defaultArrayLength="{len(peaks)}">{cv("MS:1000511", level)}{cv("MS:1000130")}'
                f'{cv("MS:1000127")}<scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}" '
                f'unitName="second"/></scan></scanList>{prec}<binaryDataArrayList count="2">{arrays}</binaryDataArrayList></spectrum>')
    # Peaks on the TOF grid (equal steps in sqrt(m/z)), five bins each, spread over three ion mobility scans
    def tof_peaks(mzs, height):
        bins = [round((np.sqrt(mz) - 10) / 7.8e-5) for mz in mzs]
        return [[((10 + 7.8e-5 * (b + d)) ** 2, height * w / 3) for b in bins for d, w in zip(range(-2, 3), (1, 3, 5, 3, 1))] for _ in range(3)]
    spectra, frame = [], 0
    for rt, height in zip(np.arange(600, 615, 1.1), np.exp(-0.5 * ((np.arange(600, 615, 1.1) - 607) / 3) ** 2) * 1e4):
        frame += 1
        spectra += [(frame, s + 1, 1, rt, peaks) for s, peaks in enumerate(tof_peaks([384.1529, 385.1562], height))]
        frame += 1
        spectra += [(frame, s + 10, 2, rt + 0.1, peaks, 384.1529) for s, peaks in enumerate(tof_peaks([204.0867, 366.1395], 100))]
    path = tmp_path / 'tims.mzML'
    path.write_text(f'<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="r"><spectrumList count="{len(spectra)}">' +
                    ''.join(spectrum(i, *x) for i, x in enumerate(spectra)) + '</spectrumList></run></mzML>')
    df = process_mzML_stack(str(path), intensity = True, extract_ms1 = True)
    rts, mzs, ints, offsets = df.attrs['ms1']
    assert len(df) == len(rts) == 14 and len(set(rts)) == 14 and df['precursor_charge'].tolist() == [1] * 14
    # One centroid per peak, carrying the signal of all its bins and scans
    assert np.allclose(mzs[offsets[6]:offsets[7]], [384.1529, 385.1562], atol = 2e-4) and np.isclose(ints[offsets[6]:offsets[7]].sum(), 2 * 13 * 1e4 * np.exp(-0.5 * (606.6 - 607) ** 2 / 9), rtol = 1e-3)
    assert np.allclose(sorted(df['peak_d'][0]), [204.0867, 366.1395], atol = 2e-4) and np.allclose(df['m/z'], 384.1529)
    area = extract_xic_areas(df.attrs['ms1'], [384.1529], [10.1], [1])
    assert np.isfinite(area).all() and area[0] > 0


def test_peptide_share():
    # Spectra with immonium and y1 ions are of peptides; those of amines alone are not, and neither are oxonium ions
    def share(ions, n = 60, trap = 'orbitrap'):
        df = pd.DataFrame({'peak_d': [{**{300.0 + 7.3 * i: 10.0 + i for i in range(60)}, **(dict.fromkeys(ions, 100.0) if k < n / 2 else {})} for k in range(n)]})
        df.attrs['detected_trap'] = trap
        return peptide_share(df)

    assert share((86.0964, 129.1022, 120.0808)) == share((70.0651, 86.0964, 175.1190)) == 0.5
    assert share((70.0651, 86.0964, 129.1022)) == share((86.0964, 120.0808)) == share((138.0550, 204.0867, 366.1395)) == share((86.0964, 129.1022, 120.0850)) == 0
    assert share((86.0964, 129.1022, 120.0808), trap = 'linear') == share((86.0964, 129.1022, 120.0808), n = 40) == 0


def test_spectra_sample_prep():
    # The derivatization a run's accurate positive-mode MS2 show: permethylated oxonium ions (HexNAc 260.149, HexHexNAc 464.249) or underivatized ones
    # (HexNAc 204.087, 186.076, 138.055), among the 50 most intense peaks of at least 10% of the spectra and five times as many as the other's
    rng = np.random.default_rng(0)

    def run(ions, n = 60, trap = 'orbitrap', share = 0.5):
        spectra = [{**{float(m): float(i) for m, i in zip(rng.uniform(300, 1500, 80), rng.uniform(1, 50, 80))}, **({m: 100.0 for m in ions} if k < share * n else {})} for k in range(n)]
        df = pd.DataFrame({'peak_d': spectra})
        df.attrs['detected_trap'] = trap
        return spectra_sample_prep(df)

    assert run((260.1492, 464.2490)) == 'permethylated' and run((204.0867, 186.0761, 138.0550)) == 'underivatized'
    # not told: ion-trap MS2, fewer than 50 spectra, ions in under 10% of them, or both kinds alike
    assert run((260.1492,), trap = 'linear') is None and run((260.1492,), n = 40) is None and run((260.1492,), share = 0.05) is None
    assert run((260.1492, 204.0867)) is None


def test_spectra_reducing_end():
    # The reducing end a run's accurate positive-mode MS2 name: its reducing-end residue and that residue with Fuc, HexNAc, or Hex beside it (or Hex and Hex2) among
    # the 50 most intense peaks of at least 1% of the spectra, twice as often as any other reducing end's
    rng = np.random.default_rng(0)

    def run(ends, residues = ('HexNAc', 'HexNAc2'), n = 60, trap = 'orbitrap', share = 0.1, sample_prep = 'underivatized', given = None):
        masses = {'HexNAc': 203.07937, 'HexNAc2': 406.15874, 'HexNAcdHex': 349.13728, 'Hex': 162.05282, 'Hex2': 324.10565}
        if sample_prep == 'permethylated':
            # (the residues with their methyls and one on the reducing end's oxygen, and in reduced ones two more hydrogens and a methyl)
            masses = {'HexNAc': 259.14197, 'HexNAcdHex': 433.23118, 'reduced': 16.0313}
        ions = [(masses.get(end, 0) if sample_prep == 'permethylated' else {**modification_mass_dict, 'sixplex': 301.2317, 'light': 134.0844, 'heavy': 140.1045}.get(end, 0)) + masses[r] + 18.01056 + 1.00728 for end in ends for r in residues]
        spectra = [{**{float(m): float(i) for m, i in zip(rng.uniform(700, 1500, 80), rng.uniform(1, 50, 80))}, **({m: 100.0 for m in ions} if k < share * n else {})} for k in range(n)]
        df = pd.DataFrame({'peak_d': spectra})
        df.attrs['detected_trap'] = trap
        return spectra_reducing_end(df, sample_prep, given = given)

    for end in ('reduced', '2AA', '2AB', 'procainamide', 'PA', 'APTS', 'aminoxyTMT', 'GirardP', 'RFMS', 'InstantPC', 'sixplex'):
        named = ('custom', 301.2317) if end == 'sixplex' else (end, None)
        assert run((end,)) == named and run((end,), ('HexNAc', 'HexNAcdHex')) == named and run((end,), ('Hex', 'Hex2')) == named
    for end, named in (('reduced', ('reduced', None)), ('unreduced', ('custom', None))):
        assert run((end,), ('HexNAc',), sample_prep = 'permethylated') == run((end,), ('HexNAcdHex',), sample_prep = 'permethylated') == named
    assert run(('reduced', 'unreduced'), ('HexNAc',), sample_prep = 'permethylated') is None
    # not told: the residue without a neighbor, unreduced glycans, ion-trap MS2, fewer than 50 spectra, or two reducing ends alike
    assert run(('2AB',), ('HexNAc',)) is None and run(('unreduced',)) is None and run(('2AB',), trap = 'linear') is None and run(('2AB',), n = 40) is None
    assert run(('2AB', 'PA')) is None
    # ... or two spectra, as a blank can hold by chance
    assert run(('2AB',), n = 79, share = 0.02) is None
    # a run's own reducing end that is none of those listed stands against a trace of one of them
    benzyl = composition_to_mass({'HexNAc': 1}, modification = 'benzyl') + 1.00728
    spectra = pd.DataFrame({'peak_d': [{**{700.0 + 10 * k: 1.0 for k in range(5)}, **({benzyl: 90.0, benzyl + 162.05282: 80.0} if k % 2 else {}), **({224.1129: 50.0, 370.1708: 50.0} if k < 6 else {})} for k in range(200)]})
    spectra.attrs['detected_trap'] = 'orbitrap'
    assert spectra_reducing_end(spectra) == ('reduced', None) and spectra_reducing_end(spectra, given = ('benzyl', None)) == ('benzyl', None)
    assert run(('2AB',), given = ('benzyl', None)) == ('2AB', None)
    # the light and the heavy form of one label share a run
    assert run(('light',)) == ('custom', 134.0844) and run(('light', 'heavy', 'heavy')) in (('custom', 134.0844), ('custom', 140.1045)) and run(('light', '2AA')) is None


def test_batch_keeps_run_calibration(monkeypatch):
    # The calibration center a file's run was read with reaches the batch's later steps, which tell a calcium ion from a potassium one by it

    def run(path, **kwargs):
        out = pd.DataFrame({'predictions': []})
        out.attrs.update(mode = 'positive', accurate_ms1 = True, run_center = 3.9)
        return out

    monkeypatch.setattr(candycrunch.prediction, 'wrap_inference', run)
    assert candycrunch.prediction._batch_inference_file('run.raw', None, {})[0].attrs['run_center'] == 3.9


def test_batch_rows_keep_their_rt_spans():
    # Positive-mode rows reach finalise_predictions with their clusters' RT spans in a batch as in a run of its own: it merges the (de)protonated rows under one
    # dominant metal-adduct peak by them
    path = str(BASE_DIR / 'packaging' / 'self_test.mzML')
    for max_charge, kept in ((3, True), (-2, False)):
        loaded = load_spectra_filepath(path, extract_ms1 = True)
        loaded.attrs['detected_mode'] = 'positive' if max_charge > 0 else 'negative'
        rows = wrap_inference(path, 'O', max_charge = max_charge, _loaded = loaded, _return_intermediate = True)
        assert len(rows) and ('rt_range' in rows.columns) == kept


def test_batch_normalizes_over_in_source_rows_alone(monkeypatch):
    # A file whose rows are all in-source fragments has shares of their own signal in a batch as in a run of its own, not raw areas as shares
    monkeypatch.setattr(candycrunch.prediction, 'in_source_rows', lambda df, accurate: np.ones(len(df), dtype = bool))
    path = str(BASE_DIR / 'packaging' / 'self_test.mzML')
    own, batch = wrap_inference(path, 'O'), wrap_inference_batch([path], 'O', 1.0)[1]['self_test']
    assert len(own) and abs(own['rel_abundance'].sum() - 100) < 0.01 and abs(batch['rel_abundance'].sum() - 100) < 0.01 and np.allclose(own['abundance'], batch['abundance'])


@pytest.mark.parametrize('strong_run_has_it', [True, False])
def test_batch_anion_follows_the_neutral_signal(monkeypatch, strong_run_has_it):
    # Runs of one mobile phase share their anion, which only neutral glycans show: one run of neutral glycans tells more than two of sialylated samples with a
    # trace of them, whether it shows bicarbonate adducts or none. (By the median of the runs' shares, the two traces decided)
    glycans = ['Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc']
    comps = [glycan_to_composition(g) for g in glycans]
    structures, apexes = {stringify_dict(c): g for c, g in zip(comps, glycans)}, [20.0, 24.0, 28.0]
    masses = np.array([composition_to_mass(c, modification = 'reduced') for c in comps])
    rts = np.arange(15, 33, 0.02)
    peaks = {731.24: 100.0, 1113.38: 80.0, 424.17: 60.0, 586.22: 40.0, 748.28: 30.0}

    def load(path, extract_ms1 = False):
        strong = 'strong' in path
        amounts = [1e7, 1e7, 1e5] if strong else [1e4, 1e4, 1e7]
        ions = [((m - 2 * PROTON_MASS) / 2, t, a) for m, t, a in zip(masses, apexes, amounts)]
        if strong == strong_run_has_it:
            ions += [((m + mass_dict['HCO3-'] - PROTON_MASS) / 2, t, 0.5 * a) for m, t, a in zip(masses[:2], apexes, amounts)]
        ions = sorted((mz + k * ISOTOPE_SPACING / 2, t, a * 0.5 ** k) for mz, t, a in ions for k in range(4))
        mzs, tops, heights = (np.array(x) for x in zip(*ions))
        out = pd.DataFrame({'m/z': np.repeat((masses - 2 * PROTON_MASS) / 2, 3), 'peak_d': [peaks] * 9, 'RT': (np.array(apexes)[:, None] + [-0.05, 0.0, 0.05]).ravel(),
                            'precursor_charge': 2.0, 'intensity': np.repeat(amounts, 3)})
        out.attrs.update(detected_mode = 'negative', detected_ms1_trap = 'orbitrap', detected_trap = 'other',
                         ms1 = (rts, np.tile(mzs, len(rts)), (heights * np.exp(-0.5 * ((rts[:, None] - tops) / 0.1) ** 2) + 1).ravel(), np.arange(len(rts) + 1, dtype = np.int64) * len(mzs)))
        return out

    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', load)
    monkeypatch.setattr(candycrunch.prediction, 'check_reducing_end', lambda *args, **kwargs: None)
    tables = wrap_inference_batch(['trace1.mzML', 'strong.mzML', 'trace2.mzML'], 'N', 1.0, max_charge = -2, trap = 'other',
                                  model = lambda inputs: [[(structures[k], 0.9)] if (k := stringify_dict(c)) in structures else [] for c in inputs['composition']])[1]
    assert {t.attrs['run_anion'] for t in tables.values()} == {'HCO3-' if strong_run_has_it else False}


def test_batch_checks_skip_a_blank(monkeypatch):
    # A blank that comes first by name tells nothing of the batch's glycans: the derivatization of the sialic acids is read from the first file that holds glycans
    # (of the first three), and all files are processed with it, whatever their order
    seen, noise = [], {round(700.5 + 3 * i, 1): 10.0 for i in range(30)}

    def load(path, extract_ms1 = False):
        # (the spectra of 'few' that hold a glycan's ions are 14% of those of its ion mode, and 7% of all)
        glycan = {204.0867: 60.0, 366.1395: 90.0, **({} if 'plain' in path else {305.1343: 80.0, 670.2665: 70.0})}
        out = pd.DataFrame({'m/z': np.linspace(700, 900, 100), 'RT': np.linspace(5, 30, 100), 'peak_d': [{**noise, **(glycan if 'sample' in path or 'plain' in path or 'few' in path and k % 16 == 1 else {})} for k in range(100)]})
        out.attrs.update(detected_trap = 'orbitrap', detected_mode = 'positive', ms1 = None)
        if 'both' in path:
            # (a run that switches its polarity, whose first spectrum is a negative one)
            out['polarity'] = ['-', '+'] * 50
            out.attrs['detected_mode'] = 'negative'
        return out

    def run(path, ms1_path, kwargs):
        seen.append((os.path.basename(path), kwargs['sialic_derivatization']))
        return ValueError('read')

    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', load)
    monkeypatch.setattr(candycrunch.prediction, 'check_reducing_end', lambda *args, **kwargs: None)
    monkeypatch.setattr(candycrunch.prediction, '_batch_inference_file', run)
    for files in (['blank_1.raw', 'sample_1.raw'], ['sample_1.raw', 'wash.raw'], ['blank_1.raw', 'blank_2.raw', 'sample_1.raw'], ['blank_both.raw', 'sample_1.raw'], ['few_both.raw', 'plain.raw']):
        seen.clear()
        with pytest.raises(ValueError, match = 'read'):
            wrap_inference_batch(files, 'N', 1.0, max_charge = 3, modification = '2AB', trap = 'orbitrap')
        assert seen == [(f, ('methylamide', 'methylamide')) for f in files]


def test_batch_steps_take_what_a_run_gives_them(monkeypatch):
    # A batch augments and finalizes its files' rows itself, with what each file's run hands over: every setting, survey scan, and calibration these steps get in a
    # run of the file alone, they get in a batch of it, and the rows are the same. (The delayed rows of a batch were judged without its survey scans)
    load, calls = candycrunch.prediction.load_spectra_filepath, defaultdict(list)
    ions = [composition_to_mass({'Hex': n, 'HexNAc': m, 'dHex': 1}, modification = 'reduced') - PROTON_MASS for n, m in ((1, 1), (1, 2), (2, 2))]

    def accurate(path, extract_ms1 = False):
        out = load(path, extract_ms1 = extract_ms1)
        # (an ion-trap run in the place of an orbitrap one, which reads its glycans' masses exactly)
        out.attrs['detected_ms1_trap'], out['precursor_charge'] = 'orbitrap', 1.0
        out['m/z'] = [next((ion for ion in ions if abs(ion - mz) < 0.6), mz) for mz in out['m/z']]
        return out

    def recorded(name, step):

        def run(*args, **kwargs):
            bound = inspect.signature(step).bind(*args, **kwargs)
            bound.apply_defaults()
            calls[name].append({k: v for k, v in bound.arguments.items() if k not in ('df_out', 'df_use', 'mass_dic')})
            return step(*args, **kwargs)

        return run

    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', accurate)
    for name in ('augment_predictions', 'finalise_predictions'):
        monkeypatch.setattr(candycrunch.prediction, name, recorded(name, getattr(candycrunch.prediction, name)))
    path = str(BASE_DIR / 'packaging' / 'self_test.mzML')
    tables = wrap_inference(path, 'O'), wrap_inference_batch([path], 'O', 1.0)[1]['self_test']
    for name, (own, batch) in calls.items():
        assert own.keys() == batch.keys()
        for k in own:
            same = all(np.array_equal(a, b) for a, b in zip(own[k], batch[k], strict = True)) if k in ('ms1', 'calibration') and own[k] is not None and batch[k] is not None else own[k] == batch[k]
            assert same, (name, k)
    assert calls['augment_predictions'][0]['ms1'] is not None and calls['augment_predictions'][0]['calibration'] is not None
    assert list(tables[0]['top1_pred']) == list(tables[1]['top1_pred']) and np.allclose(tables[0]['rel_abundance'], tables[1]['rel_abundance'])


@pytest.mark.parametrize('ends, carrier', [(['reduced'], 'Na+'), (['glycolate', 'lactate'], None)])
def test_gaps_of_adduct_ions(monkeypatch, ends, carrier):
    # Glycans that the files show only as [M+Na]+ are reported at the m/z of [M+H]+, where the gap search looked for them: a file without spectra of two gets them
    # from the peaks of their [M+Na]+. Those of a run of two reducing ends get their end and, as the rows with spectra, the area of both charge states
    glycans = ['Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']
    comps, own = [glycan_to_composition(g) for g in glycans], [ends[i % len(ends)] for i in range(len(glycans))]
    structures, apexes = {stringify_dict(c): g for c, g in zip(comps, glycans)}, np.linspace(20, 35, len(glycans))
    neutral = np.array([composition_to_mass(c, modification = e) for c, e in zip(comps, own)])
    # (one glycan of the run of two reducing ends is seen doubly charged alone: the highest charge of a run's rows is the highest one summed)
    charge = mass_dict[carrier] if carrier else PROTON_MASS
    zs = np.array([1] * 4 + [1 if carrier else 2, 1])
    theo = neutral / zs + charge
    rts, envelopes = np.arange(15, 40, 0.02), [isotope_distribution(get_formula(c, modification = e), 4) for c, e in zip(comps, own)]
    ions = sorted((m / z + charge + k * ISOTOPE_SPACING / z, apex, p) for m, apex, e in zip(neutral, apexes, envelopes) for z in (1, 2) for k, p in enumerate(e))
    mzs, tops, parts = (np.array(x) for x in zip(*ions))

    def load(path, extract_ms1 = False):
        out = pd.DataFrame({'m/z': np.repeat(theo, 3), 'peak_d': [{m + charge - d: 100.0 - i for i, d in enumerate([203.0794, 162.0528, 221.0899, 324.1056, 365.1322])} for m in np.repeat(neutral, 3)],
                            'RT': (apexes[:, None] + [-0.05, 0.0, 0.05]).ravel(), 'precursor_charge': np.repeat(zs, 3).astype(float), 'intensity': [1e5, 3e5, 1e5] * len(theo)})
        if 'b' in path[0]:
            out = out.iloc[6:].reset_index(drop = True)
        out.attrs.update(detected_mode = 'positive', detected_ms1_trap = 'orbitrap', detected_trap = 'other',
                         ms1 = (rts, np.tile(mzs, len(rts)), (1e6 * parts * np.exp(-0.5 * ((rts[:, None] - tops) / 0.1) ** 2) + 1).ravel(), np.arange(len(rts) + 1, dtype = np.int64) * len(mzs)))
        return out

    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', load)
    tables = wrap_inference_batch(['a.mzML', 'b.mzML'], 'N', 1.0, modification = ends if len(ends) > 1 else ends[0], adducts = [carrier] if carrier else None, max_charge = 1 if carrier else 2, trap = 'other',
                                  model = lambda inputs: [[(structures[k], 0.9)] if (k := stringify_dict(c)) in structures else [] for c in inputs['composition']])[1]
    row, given = tables['b'][tables['b']['num_spectra'] == 0].sort_index(), tables['a'][tables['a']['RT'] < 24].sort_index()
    assert len(row) == 2 and list(row['top1_pred']) == list(given['top1_pred']) and np.allclose(row.index, neutral[:2] + PROTON_MASS, atol = 0.01)
    named, names = ('adduct', ['[M+Na]+'] * 2) if carrier else ('reducing_end', ends)
    assert list(row[named]) == list(given[named]) == names and np.allclose(row['abundance'], given['abundance'], rtol = 0.02)


def test_blank_gaps_take_the_batch_calibration(monkeypatch):
    # A blank without a glycan row of its own has no m/z calibration, and its accurate survey scans were searched within half an m/z: ions 0.3 m/z above the
    # samples' glycans became glycans of the blank. At the calibration of the other files it holds the one glycan that was carried over
    glycans = ['Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Man(a1-2)Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']
    comps = [glycan_to_composition(g) for g in glycans]
    structures, apexes = {stringify_dict(c): g for c, g in zip(comps, glycans)}, np.linspace(20, 35, len(glycans))
    theo = np.array([composition_to_mass(c, modification = 'procainamide') for c in comps]) + PROTON_MASS
    rts, envelopes = np.arange(15, 40, 0.02), [isotope_distribution(get_formula(c, modification = 'procainamide'), 4) for c in comps]
    peaks = {m: 100.0 - i for i, m in enumerate([441.2708, 644.3502, 806.403, 968.4558, 1130.5086, 204.0867, 366.1395])}

    def load(path, extract_ms1 = False):
        blank = 'blank' in path
        shifts = np.r_[0.0, np.full(len(glycans) - 1, 0.3)] if blank else np.zeros(len(glycans))
        ions = sorted((m + s + k * ISOTOPE_SPACING, apex, p) for m, s, apex, e in zip(theo, shifts, apexes, envelopes) for k, p in enumerate(e))
        mzs, tops, parts = (np.array(x) for x in zip(*ions))
        out = pd.DataFrame({'m/z': np.repeat(theo, 3), 'peak_d': [peaks] * 3 * len(theo), 'RT': (apexes[:, None] + [-0.05, 0.0, 0.05]).ravel(), 'precursor_charge': 1.0, 'intensity': [1e5, 3e5, 1e5] * len(theo)})
        if blank:
            out = out.iloc[:3].assign(**{'m/z': 612.4, 'peak_d': [{150.1: 5.0, 300.2: 3.0}] * 3})
        out.attrs.update(detected_mode = 'positive', detected_ms1_trap = 'orbitrap', detected_trap = 'other',
                         ms1 = (rts, np.tile(mzs, len(rts)), (1e6 * parts * np.exp(-0.5 * ((rts[:, None] - tops) / 0.1) ** 2) + 1).ravel(), np.arange(len(rts) + 1, dtype = np.int64) * len(mzs)))
        return out

    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', load)
    monkeypatch.setattr(candycrunch.prediction, 'check_reducing_end', lambda *args, **kwargs: None)
    tables = wrap_inference_batch(['blank.mzML', 'a.mzML', 'b.mzML'], 'N', 1.0, modification = 'procainamide', max_charge = 1, trap = 'other',
                                  model = lambda inputs: [[(structures[k], 0.9)] if (k := stringify_dict(c)) in structures else [] for c in inputs['composition']])[1]
    assert len(tables['a']) == len(tables['b']) == len(glycans) and list(tables['blank']['top1_pred']) == list(tables['a']['top1_pred'].iloc[:1])


def test_isomer_cap_counts_reported_peaks():
    # The isomers of a batch's file are capped as the peaks it reports, by their areas: the kept rows are a run's of its own, with their spectra and areas, less the
    # weaker isomers of an m/z. (The cap ran on clusters: a peak split into two took two places, and the signal of a cut cluster went to another isomer or was lost)
    path = str(BASE_DIR / 'packaging' / 'self_test.mzML')
    own = wrap_inference(path, 'O')
    for top_n in (1, 2, 50):
        capped = wrap_inference_batch([path], 'O', 1.0, top_n_isomers = top_n)[1]['self_test']
        keys = list(zip(own.index, own['RT']))
        at = [keys.index(k) for k in zip(capped.index, capped['RT'])]
        assert list(capped['num_spectra']) == list(own['num_spectra'].iloc[at]) and np.allclose(capped['abundance'], own['abundance'].iloc[at])
        cut = own.drop(columns = 'predictions').iloc[[i for i in range(len(own)) if i not in at]]
        assert (len(cut) > 0) == (top_n == 1) and cut['top1_pred'].notna().all()
        for mz, area in zip(cut.index, cut['abundance']):
            same = np.abs(capped.index.values - mz) < 0.5
            assert (capped['abundance'].values[same] >= area).sum() >= top_n


def test_batch_maxima_take_the_file_calibration(monkeypatch):
    # The MS1 maxima that tell a batch's isomers apart are read at the m/z calibration of the file over all its charge states, as its areas are
    seen, areas, load = [], candycrunch.prediction.extract_xic_areas, candycrunch.prediction.load_spectra_filepath

    def accurate(path, extract_ms1 = False):
        out = load(path, extract_ms1 = extract_ms1)
        out.attrs['detected_ms1_trap'] = 'orbitrap'
        return out

    def recorded(*args, **kwargs):
        seen.append(kwargs.get('mz_calibration'))
        return areas(*args, **kwargs)

    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', accurate)
    monkeypatch.setattr(candycrunch.prediction, 'extract_xic_areas', recorded)
    monkeypatch.setattr(candycrunch.prediction, 'ms1_mz_calibration', lambda *args, accurate = False, **kwargs: (0.01, 0.123) if accurate else (0.02, 0.456))
    wrap_inference_batch([str(BASE_DIR / 'packaging' / 'self_test.mzML')], 'O', 1.0)
    assert seen and set(seen) == {(0.01, 0.123)}


def test_reducing_end_check_reads_survey_scans(monkeypatch):
    # The check of a batch's first file judges the reducing end given with the file's survey scans, as a run of its own does: 25 rows leave it alone, where the
    # 19 of the file without them had the reducing ends compared and switched
    seen, given = [], {'modification': '2AB', 'mass_tag': None, 'sample_prep': 'underivatized', 'max_charge': 3, 'adducts': None, 'trap': 'linear'}

    def run(path, glycan_class, modification = None, _loaded = None, _top_clusters = None, few = False, **kwargs):
        seen.append((modification, _top_clusters, 'ms1' in _loaded.attrs))
        n = (5 if few else 25) if 'ms1' in _loaded.attrs else 0 if few else 19
        return pd.DataFrame({'evidence': ['strong'] * n, 'composition': [{'Hex': 5, 'HexNAc': 2 + k % 5} for k in range(n)], 'RT': np.arange(n, dtype = float)}, index = np.arange(n, dtype = float))

    monkeypatch.setattr(candycrunch.prediction, 'wrap_inference', run)
    loaded = pd.DataFrame({'peak_d': [{200.0: 1.0}]})
    loaded.attrs.update(detected_trap = 'linear', ms1 = (np.zeros(1), np.zeros(1), np.zeros(1), np.array([0, 1])))
    assert check_reducing_end('run.raw', 'N', given, loaded = loaded) is None and seen == [('2AB', 100, True)]
    # (the other reducing ends are compared without them, and the file keeps them)
    seen.clear()
    assert check_reducing_end('run.raw', 'N', {**given, 'few': True}, loaded = loaded) is None
    assert len(seen) == 8 and [end for end, _, survey in seen if survey] == ['2AB'] and 'ms1' in loaded.attrs


def test_fragment_traces_take_the_run_spread(monkeypatch):
    # The half-width of the traces that tell an in-source fragment is that of the calibration the run's areas were read with where the survey scans are accurate
    # (every charge state counts there); ion-trap survey scans leave it to the singly charged rows
    path, seen, flag = str(BASE_DIR / 'packaging' / 'self_test.mzML'), [], candycrunch.prediction.flag_coeluting_substructures

    def recorded(df, *args, **kwargs):
        seen.append(kwargs['half_width'])
        return flag(df, *args, **kwargs)

    monkeypatch.setattr(candycrunch.prediction, 'flag_coeluting_substructures', recorded)
    monkeypatch.setattr(candycrunch.prediction, 'ms1_mz_calibration', lambda *args, **kwargs: (0.0, 0.123))
    for trap, expected in (('orbitrap', 0.123), ('linear', None)):
        seen.clear()
        loaded = load_spectra_filepath(path, extract_ms1 = True)
        loaded.attrs['detected_ms1_trap'] = trap
        wrap_inference(path, 'O', _loaded = loaded)
        assert seen and all(given == expected for given in seen)


def test_other_class_pass_reads_survey_scans(monkeypatch):
    # The pass of a single run for the other glycan class gets the run's survey scans, as that of a batch does (it clustered the run's precursors without them)
    glycans = ['Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
               'Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc', 'Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc']
    comps = [glycan_to_composition(g) for g in glycans]
    structures = {stringify_dict(c): g for c, g in zip(comps, glycans)}
    theo = np.array([composition_to_mass(c, modification = 'reduced') for c in comps]) - PROTON_MASS
    rts, apexes = np.arange(15, 40, 0.02), [20, 25, 30, 35]
    ions = sorted((m + k * ISOTOPE_SPACING, apex, p) for m, apex, c in zip(theo, apexes, comps) for k, p in enumerate(isotope_distribution(get_formula(c, modification = 'reduced'), 4)))
    mzs, tops, parts = (np.array(x) for x in zip(*ions))
    out = pd.DataFrame({'m/z': np.repeat(theo, 3), 'peak_d': [{m - d: 100.0 - i for i, d in enumerate([18.0106, 162.0528, 180.0634, 291.0954, 453.1482]) if m > d} for m in np.repeat(theo, 3)],
                        'RT': (np.array(apexes)[:, None] + [-0.05, 0.0, 0.05]).ravel(), 'precursor_charge': 1.0, 'intensity': [1e5, 3e5, 1e5] * 4})
    out.attrs.update(detected_mode = 'negative', detected_ms1_trap = 'orbitrap', detected_trap = 'other',
                     ms1 = (rts, np.tile(mzs, len(rts)), (1e6 * parts * np.exp(-0.5 * ((rts[:, None] - tops) / 0.1) ** 2) + 1).ravel(), np.arange(len(rts) + 1, dtype = np.int64) * len(mzs)))
    passes, run = [], candycrunch.prediction.wrap_inference

    def recorded(*args, **kwargs):
        if '_pair' in kwargs:
            passes.append(kwargs['_loaded'].attrs.get('ms1') is not None)
        return run(*args, **kwargs)

    monkeypatch.setattr(candycrunch.prediction, 'load_spectra_filepath', lambda path, extract_ms1 = False: out.copy())
    monkeypatch.setattr(candycrunch.prediction, 'wrap_inference', recorded)
    run('a.mzML', 'N', trap = 'other', max_charge = -1, model = lambda inputs: [[(structures[k], 0.9)] if (k := stringify_dict(c)) in structures else [] for c in inputs['composition']])
    assert passes and all(passes)


def test_domain_filter_singly_charged_sialic_loss():
    # Accurate MS2 of a labeled, singly protonated N-glycan without any ion of its sialic acid: the loss of Neu5Ac confirms it, the loss of another 291.14 Da does not
    glycan = 'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    comp = glycan_to_composition(glycan)
    mz = composition_to_mass(comp, modification = 'procainamide') + PROTON_MASS
    for lost, kept in ((291.0954, True), (291.1400, False)):
        peaks = {mz - lost: 100.0, mz - lost - 162.0528: 20.0, mz - lost - 365.1322: 18.0, 441.2708: 30.0, 644.3502: 14.0, mz: 10.0}
        df = pd.DataFrame({'m/z': [mz], 'RT': [26.0], 'charge': [1], 'precursor_charge': [1], 'composition': [comp], 'predictions': [[(glycan, 0.99)]], 'peak_d': [peaks],
                           'top_fragments': [sorted(peaks, key = peaks.get, reverse = True)]}).set_index('m/z')
        out = domain_filter(df, 'N', mode = 'positive', modification = 'procainamide', max_charge = 3, mass_tolerance = 0.5, trust_header_charge = True, fragment_tolerance = 0.02)
        assert bool(out['predictions'].iloc[0]) == kept


def test_spectra_label_masses():
    # A label without a name is told by its mass: the lighter ion of a pair a HexNAc or a core fucose apart that no unlabeled glycan explains is HexNAc and the label
    rng = np.random.default_rng(0)

    def run(ions, n = 100, trap = 'orbitrap', share = 0.1):
        spectra = [{**{float(m): float(i) for m, i in zip(rng.uniform(900, 1500, 80), rng.uniform(1, 50, 80))}, **({m + 1.00728: 100.0 for m in ions} if k < share * n else {})} for k in range(n)]
        df = pd.DataFrame({'peak_d': spectra})
        df.attrs['detected_trap'] = trap
        return [tag for tag, _ in spectra_label_masses(df)]

    y = lambda label, *residues: [label + 203.07937 + 18.01056 + r for r in (0, *residues)]
    assert run(y(218.1056, 203.07937)) == run(y(218.1056, 146.05791)) == [218.1056]
    # (its larger Y ions and its isotope peaks are no other label)
    assert run(y(218.1056, 203.07937, 365.13219, 568.21156) + [x + 1.00335 for x in y(218.1056, 203.07937)]) == [218.1056]
    # not told: the lighter ion alone, unlabeled and reduced glycans, B ions with their isotope peaks, ion-trap MS2, and too few spectra
    assert run(y(218.1056)) == run(y(0, 203.07937)) == run(y(2.01565, 146.05791, 203.07937)) == run([365.13219, 366.13554, 568.21156, 569.21491]) == []
    assert run(y(218.1056, 203.07937), trap = 'linear') == run(y(218.1056, 203.07937), n = 40) == run(y(218.1056, 203.07937), share = 0.02) == []
    # nor two polysiloxanes that lie a Fuc apart (299.0617 and 445.1200), their isotope peaks, or two fragments of a glycan that hold Fe3+ (581.1044 and 784.1837)
    assert run([298.0544, 444.1127]) == run([299.0549, 445.1132]) == run([580.0971, 783.1764]) == []
    # nor a pair in fewer than twice the spectra that hold the pair of the free glycan, as in an unlabeled run; a few free glycans beside labeled ones do not matter
    for free, told in ((5, []), (2, [(218.1056, 0.08)])):
        df = pd.DataFrame({'peak_d': [{900.0 + 7 * k: 1.0, **({m + 1.00728: 100.0 for m in y(0 if k < free else 218.1056, 203.07937)} if k < free + 8 else {})} for k in range(100)]})
        df.attrs['detected_trap'] = 'orbitrap'
        assert spectra_label_masses(df) == told
    # where 3% of the spectra or more hold its ions, the reducing end check takes it over as it is, and a listed label by its name, also as an uncalibrated run reads it
    for tag, named in ((218.1056, ('custom', 218.1056)), (219.1735, ('procainamide', None)), (219.155, ('procainamide', None)), (690.4433, None)):
        df = pd.DataFrame({'peak_d': [{204.0867: 90.0, **({m + 1.00728: 100.0 for m in y(tag, 203.07937)} if k < 10 else {}), **{900.0 + 7 * k: 1.0}} for k in range(100)]})
        df.attrs['detected_trap'] = 'orbitrap'
        assert check_reducing_end('run.raw', 'N', {'modification': 'reduced', 'mass_tag': None, 'sample_prep': 'underivatized', 'max_charge': 3, 'adducts': None, 'trap': 'orbitrap'}, loaded = df,
                                  n_top = (30, 20), n_chosen = (60, 30)) == named


def test_domain_filter_coisolated_sialic_acid():
    # Accurate MS2 of a biantennary [M+2H]2+ with the Neu5Ac ion less water of a co-isolated glycan among its 5 strongest fragments: the asialo reading stays where
    # the glycan's own loss of HexNAc shows at 5% of the base peak or more, and not at 2%, without it, or without an accurate precursor
    glycan = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    comp = glycan_to_composition(glycan)
    mass = composition_to_mass(comp, modification = 'reduced')
    mz = mass / 2 + PROTON_MASS
    for own, accurate, kept in ((20.0, True, True), (2.0, True, False), (0.0, True, False), (20.0, False, False)):
        peaks = {366.1395: 100.0, 204.0867: 60.0, 274.0921: 30.0, 138.0550: 20.0, 528.1923: 15.0, **({mass + PROTON_MASS - 203.0794: own} if own else {})}
        df = pd.DataFrame({'m/z': [mz], 'RT': [20.0], 'charge': [2], 'precursor_charge': [2], 'composition': [comp], 'predictions': [[(glycan, 0.99)]], 'peak_d': [peaks],
                           'top_fragments': [sorted(peaks, key = peaks.get, reverse = True)]}).set_index('m/z')
        out = domain_filter(df, 'N', mode = 'positive', max_charge = 3, mass_tolerance = 0.5, trust_header_charge = accurate, fragment_tolerance = 0.02)
        assert bool(out['predictions'].iloc[0]) == kept


def test_spectra_sialic_derivatization():
    # The derivatization of the sialic acids a run's accurate positive-mode MS2 name by their B ions, alone and with Hex-HexNAc, in at least 1% of the spectra
    rng = np.random.default_rng(0)
    ions = {'none': (292.1027, 657.2349), 'methylamide': (305.1343, 670.2665), 'amide': (291.1187, 656.2509), 'ethyl ester': (320.1340, 685.2662), 'isopropylamide': (333.1656, 698.2978)}

    def run(*products, n = 100, trap = 'orbitrap', share = 0.03, sizes = 2):
        spectra = [{**{float(m): float(i) for m, i in zip(rng.uniform(700, 1500, 80), rng.uniform(1, 50, 80))}, **({m: 100.0 for p in products for m in ions[p][:sizes]} if k < share * n else {})}
                   for k in range(n)]
        df = pd.DataFrame({'peak_d': spectra})
        df.attrs['detected_trap'] = trap
        return spectra_sialic_derivatization(df)

    assert run('methylamide') == run('methylamide', 'none') == ('methylamide', 'methylamide') and run('amide') == run('amide', 'ethyl ester') == 'EEA'
    # not told: underivatized sialic acids, the smaller ion alone, SALSA's two amides, two spectra, ion-trap MS2, or fewer than 50 spectra
    assert run('methylamide', share = 0.02) is None and run('none') is None and run('methylamide', sizes = 1) is None and run('methylamide', 'isopropylamide') is None
    assert run('methylamide', trap = 'linear') is None and run('methylamide', n = 40, share = 0.5) is None


def test_tof_precursors():
    # One timsTOF survey frame: a z = 2 isotope envelope at 1111.392 and an unrelated z = 1 peak at 1000.0. Bruker's monoisotopic pick on the 13C peak walks
    # down, the other picks keep their m/z, no spectrum is dropped (the PASEF isolation window holds the whole envelope), and the intensity is the isotope
    # envelope M..M+3 within 20 ppm, not the window around it
    peaks = [(1000.0, 500), (1111.392, 100), (1111.892, 98), (1112.393, 50), (1112.895, 18)]
    ms1 = (np.array([10.0]), np.array([m for m, _ in peaks], dtype = np.float32), np.array([i for _, i in peaks], dtype = np.float32), np.array([0, 5]))
    # Picks a few ppm off their survey centroid (Bruker's per-mobility-feature m/z) move onto it
    out, drop, intensities = refine_tof_precursors(ms1, [1111.3935, 1111.892, 1000.003], [10.0, 10.0, 10.0], [0, 0, 0], [2, 2, 1])
    assert abs(out[0] - 1111.392) < 1e-3 and abs(out[1] - 1111.392) < 1e-3 and abs(out[2] - 1000.0) < 1e-4 and not drop.any()
    assert np.allclose(intensities, [266, 266, 500])


def test_tdf_frames(tmp_path):
    # A DDA-PASEF .d with one survey frame and one PASEF frame, written as compression type 2 (zstd) and as type 1 (LZF per scan, as literal runs and one
    # overlapping back reference): survey peaks come back at the m/z of their TOF index, summed over scans, and the precursor's MS2 spectrum sums only its
    # own scans (2-5; the peak in scan 8 belongs to another precursor). Both precursors are charge 1 in the header and lie on the z = 2 line of 1/K0
    # against m/z, which 20 precursors of each charge without spectra set: the first takes charge 2, as the survey frame shows its M+1 half a unit
    # above, the second keeps charge 1 without it
    try:
        from compression.zstd import compress
    except ImportError:
        from zstandard import compress
    def tof(mz):
        return round((300 + np.sqrt(1e12 / 157000 * mz) - 24864) / 0.2)
    def mz(tof):
        return (tof * 0.2 + 24864 - 300) ** 2 * 157000 / 1e12
    # (a peak over two neighboring TOF bins at 1500 gives the grid its bin width, which keeps the precursor's M+1 apart from its M)
    survey = {3: [(tof(1000.0), 500), (tof(1500.0), 20), (tof(1500.0) + 1, 20)], 5: [(tof(1111.392), 100), (tof(1111.392 + 1.00336 / 2), 80)], 6: [(tof(1111.392), 50)]}
    pasef = {2: [(tof(500.0), 40)], 3: [(tof(600.0), 100), (tof(600.0) + 1, 100), (tof(600.0) + 2, 100)], 4: [(tof(500.0), 60), (tof(700.0), 30)],
             8: [(tof(800.0), 1000)]}
    outputs = []
    for compression in ('2', '1'):
        folder = tmp_path / f'type{compression}.d'
        folder.mkdir()
        frames, tims_ids = b'', []
        for scans in (survey, pasef):
            tims_ids.append(len(frames))
            if compression == '2':
                values = [10] + [2 * len(scans.get(s, [])) for s in range(9)]
                for s in range(10):
                    last = -1
                    for t, i in scans.get(s, []):
                        values += [t - last, i]
                        last = t
                data = compress(np.array(values, '<u4').view(np.uint8).reshape(-1, 4).T.tobytes())
                frames += struct.pack('<2I', 8 + len(data), 10) + data
                continue
            blocks = []
            for s in range(10):
                raw, last = [], 0
                for t, i in scans.get(s, []):
                    raw += ([last - t] if t > last else []) + [i]
                    last = t + 1
                raw = np.array(raw, '<i4').tobytes()
                if s == 3 and scans is pasef:
                    # The three equal intensities of PASEF scan 3: the skip and the first as literals, then 8 bytes copied from 4 bytes back
                    blocks.append(bytes([7]) + raw[:8] + bytes([0xc0, 3]))
                else:
                    blocks.append(b''.join(bytes([len(raw[k:k + 32]) - 1]) + raw[k:k + 32] for k in range(0, len(raw), 32)))
            offsets = np.cumsum([8 + 44] + [len(b) for b in blocks])
            frames += struct.pack('<2I', offsets[-1], 10) + np.array(offsets, '<u4').tobytes() + b''.join(blocks)
        (folder / 'analysis.tdf_bin').write_bytes(frames)
        db = sqlite3.connect(folder / 'analysis.tdf')
        db.execute('CREATE TABLE GlobalMetadata (Key TEXT, Value TEXT)')
        db.execute("INSERT INTO GlobalMetadata VALUES ('TimsCompressionType', ?)", (compression,))
        db.executemany('INSERT INTO GlobalMetadata VALUES (?, ?)', [('OneOverK0AcqRangeLower', '0.6'), ('OneOverK0AcqRangeUpper', '1.6')])
        db.execute('CREATE TABLE Frames (Id INTEGER, Time REAL, Polarity TEXT, MsMsType INTEGER, TimsId INTEGER, NumPeaks INTEGER, MzCalibration INTEGER, T1 REAL, T2 REAL, NumScans INTEGER)')
        db.executemany('INSERT INTO Frames VALUES (?, ?, ?, ?, ?, ?, 1, 25.0, 25.0, 10)', [(1, 600.0, '-', 0, tims_ids[0], 6), (2, 600.1, '-', 8, tims_ids[1], 7)])
        db.execute('CREATE TABLE MzCalibration (Id INTEGER, ModelType INTEGER, DigitizerTimebase REAL, DigitizerDelay REAL, T1 REAL, T2 REAL, dC1 REAL, dC2 REAL, C0 REAL, C1 REAL, C2 REAL, C3 REAL, C4 REAL)')
        db.execute('INSERT INTO MzCalibration VALUES (1, 1, 0.2, 24864, 25.0, 25.0, 0, 0, 300, 157000, 0, 0, 0)')
        db.execute('CREATE TABLE Precursors (Id INTEGER, LargestPeakMz REAL, MonoisotopicMz REAL, Charge INTEGER, Intensity REAL, Parent INTEGER, ScanNumber REAL)')
        db.execute('INSERT INTO Precursors VALUES (1, ?, ?, 1, 100, 1, 4.0)', (mz(tof(1111.392)), mz(tof(1111.392))))
        db.execute('INSERT INTO Precursors VALUES (2, ?, ?, 1, 100, 1, ?)', (mz(tof(1000.0)), mz(tof(1000.0)), (1.6 - 1.2 - 0.00046 * (1000.0 - 1111.392)) * 10))
        # the lines: 1/K0 = 1.2 + 0.00046 (m/z - 1111.392) for z = 2 and 0.6 + 0.00065 m/z for z = 1, each precursor 0.005 off them
        db.executemany('INSERT INTO Precursors VALUES (?, ?, ?, ?, 100, 1, ?)', [(3 + 2 * k + z - 1, m, m, z, (1.6 - k0 - 0.005 * (-1) ** k) * 10) for k in range(20)
                                                                               for z, m, k0 in ((1, 400 + 50 * k, 0.6 + 0.00065 * (400 + 50 * k)),
                                                                                                (2, 600 + 50 * k, 1.2 + 0.00046 * (600 + 50 * k - 1111.392)))])
        db.execute('CREATE TABLE PasefFrameMsMsInfo (Frame INTEGER, ScanNumBegin INTEGER, ScanNumEnd INTEGER, Precursor INTEGER, IsolationMz REAL, IsolationWidth REAL)')
        db.executemany('INSERT INTO PasefFrameMsMsInfo VALUES (2, ?, ?, ?, ?, 3.0)', [(2, 6, 1, 1111.4), (7, 9, 2, 1000.0)])
        db.commit()
        db.close()
        outputs.append(process_tdf_stack(str(folder), intensity = True, extract_ms1 = True))
    for df in outputs:
        _, ms1_mzs, ms1_ints, _ = df.attrs['ms1']
        assert np.allclose(ms1_mzs, [mz(tof(1000.0)), mz(tof(1111.392)), mz(tof(1111.392 + 1.00336 / 2)), (mz(tof(1500.0)) + mz(tof(1500.0) + 1)) / 2], rtol = 1e-7)
        assert np.allclose(ms1_ints, [500, 150, 80, 40])
        assert len(df) == 2 and abs(df['m/z'][0] - mz(tof(1111.392))) < 1e-4 and df['precursor_charge'].tolist() == [2, 1] and abs(df['RT'][0] - 10.0) < 1e-9
        # scan 4 of 10 on the acquired range 1.6 (scan 0) to 0.6
        assert abs(df['ion_mobility'][0] - 1.2) < 1e-12
        peaks = sorted(df['peak_d'][0].items())
        assert np.allclose([m for m, _ in peaks], [mz(tof(500.0)), mz(tof(600.0) + 1), mz(tof(700.0))], rtol = 1e-6) and np.allclose([i for _, i in peaks], [100, 300, 30])
    assert outputs[0]['peak_d'][0] == outputs[1]['peak_d'][0]
    # Details from the PASEF table and frames; this file has no collision energy column and no acquisition range
    assert outputs[0][['analyzer', 'polarity', 'isolation_width']].values.tolist() == [['tof', '-', 3.0]] * 2 and outputs[0][['collision_energy', 'scan_low']].isna().all(axis = None)
    # Without PASEF (auto MS/MS, MRM), an MS2 frame is one precursor's over all its mobility scans
    db = sqlite3.connect(folder / 'analysis.tdf')
    db.execute('DELETE FROM Precursors')
    db.execute('UPDATE Frames SET MsMsType = 2 WHERE Id = 2')
    db.execute('CREATE TABLE FrameMsMsInfo (Frame INTEGER, Parent INTEGER, TriggerMass REAL, IsolationWidth REAL, PrecursorCharge INTEGER, CollisionEnergy REAL)')
    db.execute('INSERT INTO FrameMsMsInfo VALUES (2, 1, ?, 2.0, 2, -40.0)', (mz(tof(1111.392)),))
    db.commit()
    db.close()
    df = process_tdf_stack(str(folder), intensity = True, extract_ms1 = True)
    assert len(df) == 1 and abs(df['m/z'][0] - mz(tof(1111.392))) < 1e-4 and df['precursor_charge'][0] == 2 and df['collision_energy'][0] == 40.0
    assert np.allclose(sorted(df['peak_d'][0]), [mz(tof(500.0)), mz(tof(600.0) + 1), mz(tof(700.0)), mz(tof(800.0))], rtol = 1e-6)
    # An MRM target is typed (to one or two decimals) and moves onto the strongest survey ion from 0.05 m/z below to 0.1 above it; another one stays
    for typed, found in ((1111.3, mz(tof(1111.392))), (1111.41, mz(tof(1111.392))), (1111.45, 1111.45), (1111.6, 1111.6)):
        db = sqlite3.connect(folder / 'analysis.tdf')
        db.execute('UPDATE FrameMsMsInfo SET TriggerMass = ?, PrecursorCharge = NULL', (typed,))
        db.commit()
        db.close()
        assert abs(process_tdf_stack(str(folder))['m/z'][0] - found) < 1e-4


def test_thermo_raw(tmp_path):
    # A version 66 Thermo .raw file with an ion-trap profile survey scan (a peak at 1000.0 on Thermo's axis, stored one bin lower) and two centroided MS2
    # scans, one with an undetermined precursor (isolation m/z and no charge) and one with the instrument's monoisotopic m/z, charge and master scan;
    # their scan events differ in size, and the trailer extra header sits behind the error log
    def text(s):
        return struct.pack('<I', len(s)) + s.encode('utf-16-le')
    def event(level, mode, reactions):
        preamble = bytearray(136)
        preamble[4:7] = bytes([0, mode, level])
        return (bytes(preamble) + struct.pack('<I', len(reactions)) + b''.join(struct.pack('<3dI28x', mz, 2.0, energy, code << 1) for mz, energy, code in reactions)
                + struct.pack('<I2dI3I', 1, 150.0, 2000.0, 0, 0, 0, 0))
    profile = struct.pack('<2d2I2I5f', 100.0, 0.1, 1, 0, 8997, 5, 10, 50, 100, 50, 10)
    centroids = [[(400.1, 50.0), (600.2, 100.0)], [(300.0, 20.0)]]
    packets = [struct.pack('<4I24x', 1, len(profile) // 4, 0, 0) + profile] + [struct.pack('<4I24x', 1, 0, 1 + 2 * len(c), 0) + struct.pack('<I', len(c))
                                                                                  + b''.join(struct.pack('<2f', *p) for p in c) for c in centroids]
    events = event(1, 1, []) + event(2, 0, [(1000.0, 35.0, 0)]) + event(2, 0, [(1000.5, 30.0, 5)])
    header = struct.pack('<I', 3) + b''.join(struct.pack('<2I', kind, 0) + text(label) for kind, label in [(11, 'Monoisotopic M/Z:'), (6, 'Charge State:'), (8, 'Master Scan Number:')])
    trailer = struct.pack('<dhi', 0, 0, 0) + struct.pack('<dhi', 0, 0, 1) + struct.pack('<dhi', 1000.02, 2, 1)
    start = 1356 + 64 + 32 * 4 + 24 + 4
    run_header, data = start + 824 + 32, start + 824 + 32 + 7464
    index = data + sum(len(p) for p in packets)
    errors = index + 3 * 88
    events_addr = errors + 4 + len(header)
    params = events_addr + 4 + len(events)
    head = bytearray(1356)
    head[0:18], head[36:40] = b'\x01\xa1' + 'Finnigan'.encode('utf-16-le'), struct.pack('<I', 66)
    info = bytearray(824)
    info[28:32] = struct.pack('<I', 1)
    rh = bytearray(7464)
    rh[8:24] = struct.pack('<4I', 1, 3, 0, 0)
    rh[7376:7380] = struct.pack('<I', 3)
    rh[7408:7464] = struct.pack('<7Q', index, data, 0, errors, 0, events_addr, params)
    entries = b''
    for rt, packet in zip([10.0, 10.01, 10.02], np.cumsum([0] + [len(p) for p in packets[:-1]])):
        entry = bytearray(88)
        entry[24:32], entry[72:80] = struct.pack('<d', rt), struct.pack('<Q', int(packet))
        entries += bytes(entry)
    path = tmp_path / 'run.raw'
    path.write_bytes(bytes(head) + bytes(64) + text('') * 16 + bytes(4) + text('') * 15 + bytes(24) + text('') + bytes(info) + struct.pack('<Q24x', run_header)
                     + bytes(rh) + b''.join(packets) + entries + bytes(4) + header + bytes(4) + events + trailer)
    table = candycrunch.utils.read_raw_scan_table(str(path))
    assert table['ms_level'] == [1, 2, 2] and table['filter_string'] == ['', '1000.0000@cid35.00', '1000.5000@hcd30.00']
    assert table['precursor_mz'] == [None, 1000.0, 1000.02] and table['charge'] == [None, None, 2] and table['master_scan'] == [None, 1, 1]
    assert table['scan_range'] == [(150.0, 2000.0)] * 3 and table['isolation_width'] == [None, 2.0, 2.0]
    # A zero-filled copy, one cut before its run header and one cut before its scan index
    raw = path.read_bytes()
    for i, broken in enumerate([bytes(len(raw)), raw[:run_header], raw[:index]]):
        (tmp_path / f'broken{i}.raw').write_bytes(broken)
        with pytest.raises(ValueError, match = 'damaged or incomplete'):
            candycrunch.utils.read_raw_scan_table(str(tmp_path / f'broken{i}.raw'))
    df = process_raw_stack(str(path), intensity = True, extract_ms1 = True)
    _, ms1_mzs, ms1_ints, _ = df.attrs['ms1']
    assert np.allclose(ms1_mzs, [1000.0]) and np.allclose(ms1_ints, [220])
    assert df.attrs['detected_mode'] == 'negative' and df.attrs['detected_trap'] == df.attrs['detected_ms1_trap'] == 'linear'
    assert np.allclose(df['m/z'], [1000.0, 1000.02]) and pd.isna(df['precursor_charge'][0]) and df['precursor_charge'][1] == 2
    assert list(df['scan']) == [2, 3] and list(df['activation']) == ['CID', 'HCD'] and np.allclose(df['intensity'], [220, 220]) and np.allclose(df['RT'], [10.01, 10.02])
    assert np.allclose(list(df['peak_d'][0]), [600.2, 400.1]) and list(df['peak_d'][0].values()) == [100, 50]
    assert df['analyzer'].tolist() == ['linear'] * 2 and df['polarity'].tolist() == ['-'] * 2 and df['collision_energy'].tolist() == [35.0, 30.0]
    assert df['scan_low'].tolist() == [150.0] * 2 and df['header_shift'].tolist() == [0.0, 0.0]
    # The same run uploaded as a zip archive reads the same; a zip of several runs names them
    with zipfile.ZipFile(tmp_path / 'run.raw.zip', 'w') as archive:
        archive.write(path, 'run.raw')
    zipped = load_spectra_filepath(str(tmp_path / 'run.raw.zip'), extract_ms1 = True)
    assert zipped.drop(columns = 'peak_d').equals(df.drop(columns = 'peak_d')) and zipped['peak_d'].tolist() == df['peak_d'].tolist()
    with zipfile.ZipFile(tmp_path / 'runs.zip', 'w') as archive:
        archive.write(path, 'a.raw')
        archive.write(path, 'b.raw')
    with pytest.raises(ValueError, match = 'holds 2 runs'):
        load_spectra_filepath(str(tmp_path / 'runs.zip'))


def test_tof_scan_shifts():
    # A TOF survey scan whose mass axis sits 10 ppm off its neighbors is measured against the same ions in the 8 scans on either side; the others stay at 0
    rng = np.random.default_rng(0)
    ions, ints = np.sort(rng.uniform(500, 2000, 40)), rng.uniform(1e4, 1e6, 40)
    off = np.zeros(30)
    off[15] = 10.0
    mzs = np.concatenate([ions * (1 + o * 1e-6) for o in off])
    ms1 = (np.arange(30) * 0.05, mzs, np.tile(ints, 30), np.arange(31) * 40)
    shift = tof_scan_shifts(ms1)
    assert abs(shift[15] - 10) < 0.1 and np.abs(np.delete(shift, 15)).max() < 0.1
    # a scan of fewer than 10 ions keeps 0
    few = (ms1[0], np.concatenate([mzs[:15 * 40], mzs[15 * 40:15 * 40 + 5], mzs[16 * 40:]]), np.concatenate([ms1[2][:15 * 40], ms1[2][15 * 40:15 * 40 + 5], ms1[2][16 * 40:]]),
           np.concatenate([np.arange(16) * 40, np.arange(16, 31) * 40 - 35]))
    assert tof_scan_shifts(few)[15] == 0


def test_qtof_mzml(tmp_path):
    # A Waters Q-TOF DDA run as msconvert writes it (pwiz's ATEHLSTLSEK_LM_684.3469.raw): the generic Waters model without analyzers, native IDs
    # function=f process=0 scan=s, survey scans in function 1, the lockmass function 3 written as MS1 scans between them and the MS2 spectra (function 2),
    # and the set mass as precursor m/z without a charge state; a SCIEX-style MS2 spectrum names the TOF analyzer, a charge state and the isolation window
    def cv(acc, value = ''):
        return f'<cvParam cvRef="MS" accession="{acc}" name="" value="{value}"/>'
    def spectrum(i, native, level, rt, peaks, precursor = None, charge = None, ic = 'IC1'):
        arrays = ''.join(f'<binaryDataArray encodedLength="0">{cv("MS:1000523")}{cv("MS:1000576")}{cv(acc)}<binary>'
                         f'{base64.b64encode(np.array(values, dtype = "<f8").tobytes()).decode()}</binary></binaryDataArray>'
                         for acc, values in (('MS:1000514', [m for m, _ in peaks]), ('MS:1000515', [x for _, x in peaks])))
        prec = (f'<precursorList count="1"><precursor><isolationWindow>{cv("MS:1000827", precursor)}{cv("MS:1000828", 0.7)}{cv("MS:1000829", 0.7)}</isolationWindow>'
                f'<selectedIonList count="1"><selectedIon>{cv("MS:1000744", precursor)}{cv("MS:1000041", charge) if charge else ""}</selectedIon></selectedIonList>'
                f'<activation>{cv("MS:1000422")}</activation></precursor></precursorList>') if precursor else ''
        return (f'<spectrum index="{i}" id="{native}" defaultArrayLength="{len(peaks)}">{cv("MS:1000511", level)}{cv("MS:1000130")}{cv("MS:1000127")}'
                f'<scanList count="1"><scan instrumentConfigurationRef="{ic}"><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}" '
                f'unitName="minute"/></scan></scanList>{prec}<binaryDataArrayList count="2">{arrays}</binaryDataArrayList></spectrum>')
    rng = np.random.default_rng(0)
    survey = [(500.2, 2e5), (608.3163, 8e5), (608.8172, 4.8e5), (609.319, 1.8e5), (609.82, 5e4)]
    envelope = [(608.3163, 9e4), (608.8172, 5e4), (609.319, 2e4)]
    fragments = [(float(m), 1e4 * (k + 1)) for k, m in enumerate(np.linspace(200, 1100, 20))] + [(float(m), float(i)) for m, i in zip(rng.uniform(100, 1200, 300), rng.uniform(5, 30, 300))]
    spectra = [spectrum(0, 'function=3 process=0 scan=1', 1, 22.39, [(556.2771, 5e4)]), spectrum(1, 'function=1 process=0 scan=1', 1, 22.40, survey),
               spectrum(2, 'function=3 process=0 scan=2', 1, 22.41, [(556.2771, 5e4), (608.3156, 633)]),
               spectrum(3, 'function=2 process=0 scan=1', 2, 22.42, fragments + envelope, 608.321),
               spectrum(4, 'function=2 process=0 scan=2', 2, 22.43, fragments + envelope, 608.3245, 2, 'IC2')]
    path = tmp_path / 'qtof.mzML'
    path.write_text('<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><instrumentConfigurationList count="2">'
                    f'<instrumentConfiguration id="IC1">{cv("MS:1000126")}</instrumentConfiguration><instrumentConfiguration id="IC2">{cv("MS:1000121")}'
                    f'<componentList count="2"><analyzer order="2">{cv("MS:1000081")}</analyzer><analyzer order="3">{cv("MS:1000084")}</analyzer></componentList>'
                    f'</instrumentConfiguration></instrumentConfigurationList><run id="r"><spectrumList count="5">{"".join(spectra)}</spectrumList></run></mzML>')
    df = process_mzML_stack(str(path), intensity = True, extract_ms1 = True)
    # The lockmass scans are no survey scans: the precursors (8 ppm and 14 ppm off) move onto the function 1 centroid and take its intensities
    assert len(df.attrs['ms1'][0]) == 1 and np.allclose(df['m/z'], 608.3163, atol = 1e-4) and np.allclose(df['intensity'], 1.51e6)
    # TOF MS2 keep their 100 most intense peaks, and the unfragmented envelope of a precursor with a charge state goes
    assert [len(p) for p in df['peak_d']] == [100, 100] and not any(608.2 < m < 609.5 for m in df['peak_d'][1])
    assert df.attrs['detected_trap'] == 'other' and df.attrs['detected_ms1_trap'] == 'tof' and df.attrs['tof_peaks'] == 100
    # tof_peaks None keeps them all, most intense first, of which the default's 100 are the first; a .cc keeps them all and is read as the raw file is
    whole = process_mzML_stack(str(path), intensity = True, extract_ms1 = True, tof_peaks = None)
    assert [len(p) for p in whole['peak_d']] == [321, 320] and whole.attrs['tof_peaks'] is None
    assert all(list(w.items())[:100] == list(p.items()) and list(w.values()) == sorted(w.values(), reverse = True) for w, p in zip(whole['peak_d'], df['peak_d']))
    extract_spectra(str(path), str(tmp_path / 'qtof.cc'), 'cc')
    raw, cc = load_spectra_filepath(str(path)), load_spectra_filepath(str(tmp_path / 'qtof.cc'))
    assert [list(p.items()) for p in cc['peak_d']] == [list(p.items()) for p in raw['peak_d']] and cc.attrs['tof_peaks'] == 100
    kept = load_spectra_filepath(str(tmp_path / 'qtof.cc'), tof_peaks = None, peak_arrays = True)
    assert [m.tolist() for m in kept['peak_mz']] == [list(p) for p in whole['peak_d']] and kept.attrs['tof_peaks'] is None
    assert [m.tolist() for m in load_spectra_filepath(str(tmp_path / 'qtof.cc'), tof_peaks = 30, peak_arrays = True)['peak_mz']] == [list(p)[:30] for p in whole['peak_d']]


def test_tof_profile(tmp_path, monkeypatch):
    # A TOF profile as the instrument software writes it: ion counts on the digitizer grid, ragged at the top of a peak, and a lone point beside a gap. Read
    # from mzML and mzXML it is one centroid per peak at its summed signal; the Gaussian fit of other analyzers makes several centroids of the ragged peak and
    # reads the lone point as itself, not as the apex of a peak hidden in the gap; a survey scan keeps its most intense centroids
    counts = [10, 149, 96, 4232, 1732, 5975, 6948, 7470, 10384, 10079, 14654, 17892, 18822, 20873, 7841, 10023, 5533, 4222, 3144, 5035, 1743, 1174, 6]
    mzs = np.concatenate([(np.sqrt(876.2591) + 4.9e-5 * np.arange(len(counts))) ** 2, [940.8049, 940.8530, 940.8560, 940.8710]])
    ints = np.array(counts + [11, 1, 8571, 11], dtype = float)
    def cv(acc, value = ''):
        return f'<cvParam cvRef="MS" accession="{acc}" name="" value="{value}"/>'
    def mzml(analyzer, level = 2):
        arrays = ''.join(f'<binaryDataArray encodedLength="0">{cv("MS:1000523")}{cv("MS:1000576")}{cv(acc)}<binary>{base64.b64encode(values.astype("<f8").tobytes()).decode()}'
                         f'</binary></binaryDataArray>' for acc, values in (('MS:1000514', mzs), ('MS:1000515', ints)))
        path = tmp_path / f'{analyzer[3:]}_{level}.mzML'
        path.write_text('<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><instrumentConfigurationList count="1">'
                        f'<instrumentConfiguration id="IC1"><componentList count="1"><analyzer order="2">{cv(analyzer)}</analyzer></componentList></instrumentConfiguration>'
                        f'</instrumentConfigurationList><run id="r"><spectrumList count="1"><spectrum index="0" id="scan=1" defaultArrayLength="{len(mzs)}">{cv("MS:1000511", level)}'
                        f'{cv("MS:1000130")}{cv("MS:1000128")}<scanList count="1"><scan instrumentConfigurationRef="IC1"><cvParam cvRef="MS" accession="MS:1000016" name="" '
                        f'value="1" unitName="minute"/></scan></scanList><binaryDataArrayList count="2">{arrays}</binaryDataArrayList></spectrum></spectrumList></run></mzML>')
        return next(candycrunch.utils.read_mzml(str(path), centroid_levels = (1, 2)))['peaks']
    tof = mzml('MS:1000084')
    assert len(tof) == 4 and np.isclose(tof[0, 1], sum(counts)) and np.isclose(tof[0, 0], np.average(mzs[:len(counts)], weights = counts))
    assert np.allclose(tof[1:], [[940.8049, 11], [940.8560, 8572], [940.8710, 11]], atol = 1e-4)
    monkeypatch.setattr(candycrunch.utils, 'TIMS_MS1_PEAKS', 2)
    assert np.allclose(mzml('MS:1000084', 1), tof[[0, 2]])
    orbitrap = mzml('MS:1000484')
    assert np.sum(np.abs(orbitrap[:, 0] - 876.3) < 0.1) > 1 and np.allclose(orbitrap[-1], [940.8560, 8571]) and orbitrap[:, 1].max() <= 2 * ints.max()
    path = tmp_path / 'tof.mzXML'
    path.write_text('<?xml version="1.0"?><mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2"><msRun><msInstrument msInstrumentID="1">'
                    '<msModel category="msModel" value="ZenoTOF 7600"/><msMassAnalyzer category="msMassAnalyzer" value="quadrupole"/></msInstrument>'
                    '<scan num="1" msLevel="2" centroided="0" polarity="+" retentionTime="PT60S" msInstrumentID="1"><peaks precision="64" byteOrder="network" '
                    f'compressionType="none" contentType="m/z-int">{base64.b64encode(np.stack([mzs, ints], axis = 1).astype(">f8").tobytes()).decode()}</peaks></scan></msRun></mzXML>')
    scan = next(candycrunch.utils.read_mzxml(str(path), centroid_levels = (2,)))
    assert np.allclose(scan['m/z array'], tof[:, 0]) and np.allclose(scan['intensity array'], tof[:, 1])


def test_agilent_mgf(tmp_path):
    # An Agilent MassHunter Q-TOF run as msconvert writes its mgf (GPST000570): native IDs scanId=, no survey scans, and precursor intensities from the
    # moment DDA triggered, which are dropped; without intensities, two stretches of spectra 0.65 min apart (anomers of an unreduced N-glycan) are two clusters
    path = tmp_path / 'run.mgf'
    path.write_text(''.join(f'BEGIN IONS\nTITLE=run.{i}.{i}. File:"run.d", NativeID:"scanId={i}"\nRTINSECONDS={rt * 60}\nPEPMASS=642.9155 {2e4 + i}\nCHARGE=3+\n'
                            '204.0867 500\n366.1395 300\n528.1923 100\nEND IONS\n' for i, rt in enumerate([15.28, 15.39, 16.04, 16.16])))
    df = load_spectra_filepath(str(path))
    assert df.attrs['detected_trap'] == 'other' and df.attrs['detected_ms1_trap'] == 'tof' and df['intensity'].isna().all()
    # without SCANS, the title gives the scan (msconvert leaves the charge empty where it has none), and the run where one MGF merges several (TPP-style titles)
    assert df['scan'].tolist() == [0, 1, 2, 3] and 'source_run' not in df
    merged = tmp_path / 'merged.mgf'
    merged.write_text(''.join(f'BEGIN IONS\nTITLE=0{1 + i % 2}_fraction.{100 + i}.{100 + i}.3 (intensity=1)\nRTINSECONDS=600\nPEPMASS=642.9155\nCHARGE=3+\n204.0867 500\nEND IONS\n'
                          for i in range(4)))
    loaded = load_spectra_filepath(str(merged))
    assert loaded['scan'].tolist() == [100, 101, 102, 103] and loaded['source_run'].tolist() == ['01_fraction', '02_fraction'] * 2
    # wrap_inference sets missing intensities to 0 before condensing
    assert condense_dataframe(df.assign(intensity = 0))['num_spectra'].tolist() == [2, 2]
    # MassHunter's own export names the run, the charge, and the ion mode in its titles; its precursors are the targets' m/z, which the neighbors of the next check judge
    path.write_text(''.join(f'BEGIN IONS\nTITLE=run.d, MS/MS of 548.2237{i} {z} at {8 + i / 10} mins\nCHARGE={z[0] if z != "0" else 1}\nRTINSECONDS={480 + 6 * i}\nPEPMASS=548.2237{i}\n'
                            '204.0867 500\n366.1395 300\nEND IONS\n' for i, z in enumerate(['1+', '0', '2+', '3+'])))
    df = load_spectra_filepath(str(path))
    assert df.attrs == {'detected_trap': 'other', 'detected_mode': 'positive'} and df['precursor_charge'].tolist()[2:] == [2, 3]
    # (and, in a file without RTINSECONDS, the time)
    path.write_text(re.sub(r'RTINSECONDS=.*\n', '', path.read_text()))
    assert np.allclose(load_spectra_filepath(str(path))['RT'], [8.0, 8.1, 8.2, 8.3])
    # Other titles do not name the survey scans' analyzer, but accurate precursor m/z lie within a few ppm when an ion is fragmented again, those of ion traps do not
    rng = np.random.default_rng(0)
    for spread, trap in ((2e-6, 'tof'), (1e-4, None)):
        path.write_text(''.join(f'BEGIN IONS\nTITLE=run.{i}.{i}.2\nRTINSECONDS={600 + i}\nPEPMASS={(600 + i // 15 * 20) * (1 + rng.normal(0, spread)):.5f}\nCHARGE=2-\n204.0867 500\nEND IONS\n' for i in range(300)))
        assert load_spectra_filepath(str(path)).attrs.get('detected_ms1_trap') == trap


def test_mzdata(tmp_path):
    # An Agilent MassHunter Q-TOF run as MzDataExport writes it (GPST000097): mzData 1.05 without a namespace, PSI terms with names, peak-detected spectra
    # as base64 of 64-bit m/z and 32-bit intensities, the isolation target as precursor m/z with a charge state for some precursors (1 for others)

    def cv(acc, name, value):
        return f'<cvParam cvLabel="psi" accession="{acc}" name="{name}" value="{value}" />'

    def spectrum(i, level, rt, peaks, precursor = None, charge = None, endian = 'little'):
        arrays = ''.join(f'<{kind}><data precision="{bits}" endian="{endian}" length="{len(values)}">{base64.b64encode(np.array(values, dtype = (">" if endian == "big" else "<") + dtype).tobytes()).decode()}'
                         f'</data></{kind}>' for kind, bits, dtype, values in (('mzArrayBinary', 64, 'f8', [m for m, _ in peaks]), ('intenArrayBinary', 32, 'f4', [x for _, x in peaks])))
        prec = (f'<precursorList count="1"><precursor msLevel="2" spectrumRef="1"><ionSelection>{cv("PSI:1000040", "MassToChargeRatio", precursor)}'
                f'{cv("PSI:1000041", "ChargeState", charge) if charge else ""}</ionSelection><activation>{cv("PSI:1000044", "FragmentationMode", "CID")}'
                f'{cv("PSI:1000045", "CollisionEnergy", 20.5)}</activation></precursor></precursorList>') if precursor else ''
        return (f'<spectrum id="{i}"><spectrumDesc><spectrumSettings><acqSpecification spectrumType="discrete" methodOfCombination="average" count="1">'
                f'<acquisition acqNumber="{1000 + i}" /></acqSpecification><spectrumInstrument msLevel="{level}">{cv("PSI:1000036", "ScanMode", "Scan")}'
                f'{cv("PSI:1000037", "Polarity", "Positive")}{cv("PSI:1000038", "TimeInMinutes", rt)}</spectrumInstrument></spectrumSettings>{prec}</spectrumDesc>'
                f'{arrays}</spectrum>')

    rng = np.random.default_rng(0)
    survey = [(500.2, 2e5), (608.3163, 8e5), (608.8180, 4.8e5), (609.3197, 1.8e5), (609.82, 5e4), (1001.353, 3e5), (1002.356, 1.5e5)]
    envelope = [(608.3163, 9e4), (608.8180, 5e4), (609.3197, 2e4)]
    fragments = [(float(m), 1e4 * (k + 1)) for k, m in enumerate(np.linspace(200, 590, 20))] + [(float(m), float(x)) for m, x in zip(rng.uniform(100, 1200, 300), rng.uniform(5, 30, 300))]
    small = [(204.0867, 900.0), (366.1395, 500.0), (528.1923, 300.0), (1001.35, 50.0)]
    text = ('<?xml version="1.0" encoding="utf-8"?><mzData version="1.05" accessionNumber="psi-ms:100"><description><instrument><analyzerList count="1"><analyzer>'
            f'{cv("PSI:1000010", "AnalyzerType", "QuadrupoleTimeOfFlight")}</analyzer></analyzerList></instrument></description><spectrumList count="4">'
            f'{spectrum(1, 1, 22.40, survey)}{spectrum(2, 2, 22.42, fragments + envelope, 608.321, 2)}{spectrum(3, 2, 22.43, small, 1001.36, 1)}'
            f'{spectrum(4, 2, 22.44, small, 1001.36, endian = "big")}</spectrumList></mzData>')
    path = tmp_path / 'run.mzdata.xml'
    path.write_text(text)
    df = load_spectra_filepath(str(path), extract_ms1 = True)
    # The isolation targets (8 and 7 ppm off) move onto their survey centroids and, without a header intensity, take the survey centroids around them
    assert np.allclose(df['m/z'], [608.3163, 1001.353, 1001.353], atol = 1e-4) and np.allclose(df['intensity'], [1.51e6, 4.5e5, 4.5e5])
    assert df['precursor_charge'].tolist()[0] == 2 and np.isnan(df['precursor_charge'].tolist()[1:]).all()
    # TOF MS2 keep their 100 most intense peaks, and the unfragmented envelope of a precursor with a charge state goes; big-endian arrays read the same
    assert len(df['peak_d'][0]) == 100 and not any(608.2 < m < 609.5 for m in df['peak_d'][0]) and df['peak_d'][1] == df['peak_d'][2] == dict(small)
    assert df['scan'].tolist() == [2, 3, 4] and df['RT'].tolist() == [22.42, 22.43, 22.44] and df['collision_energy'].tolist() == [20.5] * 3
    assert df['activation'].tolist() == ['HCD'] * 3 and df['analyzer'].tolist() == ['tof'] * 3 and df['polarity'].tolist() == ['+'] * 3
    assert df.attrs['detected_mode'] == 'positive' and df.attrs['detected_trap'] == 'other' and df.attrs['detected_ms1_trap'] == 'tof' and len(df.attrs['ms1'][0]) == 1
    # A .cc keeps it all; an .mzdata file reads the same, a cut-short download says so, and an .xml that is no mzData is no spectra file
    assert load_spectra_filepath(extract_spectra(path, tmp_path / 'run.cc'))['m/z'].tolist() == df['m/z'].tolist()
    (tmp_path / 'run.mzdata').write_text(text)
    assert load_spectra_filepath(str(tmp_path / 'run.mzdata'))['m/z'].tolist() == df['m/z'].tolist()
    (tmp_path / 'cut.mzdata.xml').write_text(text[:len(text) // 2])
    with pytest.raises(ValueError, match = 'not a complete mzData file'):
        load_spectra_filepath(str(tmp_path / 'cut.mzdata.xml'))
    (tmp_path / 'other.xml').write_text('<?xml version="1.0"?><config/>')
    with pytest.raises(ValueError):
        load_spectra_filepath(str(tmp_path / 'other.xml'))


def test_spectra_scan_activation(tmp_path):
    # A glycoproteomics run alternates HCD and EThcD (ETD + supplemental beam-type CID) scans of one precursor; both are kept apart by scan
    # number and activation, which a search engine's identification and CandyCrumbs' fragmentation_method need
    def cv(acc, name, value = ''):
        return f'<cvParam cvRef="MS" accession="{acc}" name="{name}" value="{value}"/>'
    def spectrum(i, native_id, level, rt, activation = ()):
        arrays = ''.join(f'<binaryDataArray encodedLength="0">{cv("MS:1000523", "64-bit float")}{cv("MS:1000576", "no compression")}{cv(acc, name)}'
                         f'<binary>{base64.b64encode(np.array(values, dtype = "<f8").tobytes()).decode()}</binary></binaryDataArray>'
                         for acc, name, values in (('MS:1000514', 'm/z array', [204.0867, 1189.512, 1392.591]), ('MS:1000515', 'intensity array', [100.0, 50.0, 80.0])))
        precursor = (f'<precursorList count="1"><precursor><selectedIonList count="1"><selectedIon>{cv("MS:1000744", "selected ion m/z", 878.69)}'
                     f'{cv("MS:1000041", "charge state", 3)}</selectedIon></selectedIonList><activation>{"".join(cv(a, "") for a in activation)}</activation>'
                     '</precursor></precursorList>') if level == 2 else ''
        return (f'<spectrum index="{i}" id="{native_id}" defaultArrayLength="3">{cv("MS:1000511", "ms level", level)}'
                f'{cv("MS:1000130", "positive scan")}<scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}" '
                f'unitName="minute"/></scan></scanList>{precursor}'
                f'<binaryDataArrayList count="2">{arrays}</binaryDataArrayList></spectrum>')
    def write(name, spectra):
        path = tmp_path / name
        path.write_text(f'<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="r"><spectrumList count="{len(spectra)}">' +
                        ''.join(spectrum(i, *x) for i, x in enumerate(spectra)) + '</spectrumList></run></mzML>')
        return str(path)
    thermo = write('thermo.mzML', [(f'controllerType=0 controllerNumber=1 scan={i + 1}', *x) for i, x in
                                   enumerate([(1, 10.0), (2, 10.01, ['MS:1000422']), (2, 10.02, ['MS:1000598', 'MS:1002678'])])])
    df = load_spectra_filepath(thermo)
    assert df['scan'].tolist() == [2, 3] and df['activation'].tolist() == ['HCD', 'EThcD']
    assert df.attrs['detected_mode'] == 'positive' and df['precursor_charge'].tolist() == [3, 3]
    # Both survive the .xlsx export that wrap_inference reads directly
    df_xlsx = load_spectra_filepath(extract_spectra(thermo))
    assert df_xlsx['scan'].tolist() == [2, 3] and df_xlsx['activation'].tolist() == ['HCD', 'EThcD']
    # SCIEX native IDs have no scan= number and repeat their experiment number every cycle, so the whole ID identifies a spectrum; EAD gives
    # c/z ions like ECD, and ETciD and low-energy CID have terms of their own
    sciex = write('sciex.mzML', [(f'sample=1 period=1 cycle={c} experiment={e}', *x) for c, e, x in
                                 [(1, 1, (1, 10.0)), (1, 2, (2, 10.01, ['MS:1003294'])), (2, 2, (2, 10.02, ['MS:1000433'])), (3, 2, (2, 10.03, ['MS:1003182']))]])
    df = load_spectra_filepath(sciex)
    assert df['scan'].tolist() == [f'sample=1 period=1 cycle={c} experiment=2' for c in (1, 2, 3)]
    assert df['activation'].tolist() == ['ECD', 'CID', 'ETciD']
    # Text scan IDs travel in the .cc export's JSON header
    assert load_spectra_filepath(extract_spectra(sciex, file_format = 'cc'))['scan'].tolist() == df['scan'].tolist()
    # MGF scan numbers are integers as in mzML
    mgf_path = tmp_path / 'glycopeptides.mgf'
    mgf_path.write_text('BEGIN IONS\nTITLE=s1\nPEPMASS=878.69 1000\nCHARGE=3+\nRTINSECONDS=600\nSCANS=1234\n204.0867 100\n1189.512 50\nEND IONS\n')
    assert load_spectra_filepath(str(mgf_path))['scan'].tolist() == [1234]


def test_electron_capture_activation(tmp_path):
    # An activation cell added to the instrument (an Omnitrap, an ExD cell) has its host record its scans as HCD at the few volts that carry the ions through; electron
    # capture leaves the charge-reduced precursor in many of them, so a run whose low-energy scans hold it reads them as ECD, while HCD at its usual energies, or at
    # a low energy without it (UVPD, EID, the lowest energy of a ramp), stays HCD
    def cv(acc, name, value = ''):
        return f'<cvParam cvRef="MS" accession="{acc}" name="{name}" value="{value}"/>'
    precursor_mz, charge = 878.69, 3
    reduced = (precursor_mz * charge + ELECTRON_MASS) / 2
    def spectrum(i, rt, energy = None, peaks = ((204.0867, 100.0), (1189.512, 50.0), (1392.591, 80.0))):
        arrays = ''.join(f'<binaryDataArray encodedLength="0">{cv("MS:1000523", "64-bit float")}{cv("MS:1000576", "no compression")}{cv(acc, name)}'
                         f'<binary>{base64.b64encode(np.array(values, dtype = "<f8").tobytes()).decode()}</binary></binaryDataArray>'
                         for acc, name, values in (('MS:1000514', 'm/z array', [m for m, _ in peaks]), ('MS:1000515', 'intensity array', [x for _, x in peaks])))
        precursor = (f'<precursorList count="1"><precursor><selectedIonList count="1"><selectedIon>{cv("MS:1000744", "selected ion m/z", precursor_mz)}'
                     f'{cv("MS:1000041", "charge state", charge)}</selectedIon></selectedIonList><activation>{cv("MS:1000422", "")}{cv("MS:1000045", "collision energy", energy)}'
                     '</activation></precursor></precursorList>') if energy is not None else ''
        return (f'<spectrum index="{i}" id="controllerType=0 controllerNumber=1 scan={i + 1}" defaultArrayLength="{len(peaks)}">'
                f'{cv("MS:1000511", "ms level", 1 if energy is None else 2)}{cv("MS:1000130", "positive scan")}<scanList count="1"><scan><cvParam cvRef="MS" '
                f'accession="MS:1000016" name="scan start time" value="{rt}" unitName="minute"/></scan></scanList>{precursor}'
                f'<binaryDataArrayList count="2">{arrays}</binaryDataArrayList></spectrum>')
    def write(name, energy, held):
        # a survey scan, then 20 MS2 scans of the precursor, the first held of them with its charge-reduced form ([M+3H]2+., the second one hydrogen atom heavier)
        scans = [spectrum(0, 10.0)] + [spectrum(i + 1, 10.0 + 0.01 * (i + 1), energy, ((204.0867, 100.0), (1189.512, 50.0), (1392.591, 80.0)) +
                                                 (((reduced + HYDROGEN_MASS / 2 * (i == 1), 10.0),) if i < held else ())) for i in range(20)]
        path = tmp_path / name
        path.write_text(f'<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="r"><spectrumList count="{len(scans)}">' +
                        ''.join(scans) + '</spectrumList></run></mzML>')
        return str(path)
    ecd = write('ecd.mzML', 3.0, 4)
    df = load_spectra_filepath(ecd)
    assert len(df) == 20 and df['activation'].eq('ECD').all() and df['collision_energy'].isna().all()
    # The .cc export keeps what was read
    assert load_spectra_filepath(extract_spectra(ecd, file_format = 'cc'))['activation'].eq('ECD').all()
    # HCD at its usual energy keeps its activation whatever its peaks, and so does a low energy whose scans hold no charge-reduced precursor
    assert load_spectra_filepath(write('hcd.mzML', 30.0, 4))['activation'].eq('HCD').all()
    df = load_spectra_filepath(write('low.mzML', 3.0, 0))
    assert df['activation'].eq('HCD').all() and df['collision_energy'].eq(3.0).all()
    # The share is counted on scans of charge 2+: one of 21 holding it is below ELECTRON_CAPTURE_SHARE, two are not; peak arrays read as peak dictionaries
    table = lambda held: pd.DataFrame({'m/z': [precursor_mz] * 21, 'peak_mz': [np.array([204.0867, reduced][:1 + (i < held)]) for i in range(21)],
                                       'peak_int': [np.array([100.0, 10.0][:1 + (i < held)]) for i in range(21)], 'precursor_charge': [charge] * 21,
                                       'activation': ['HCD'] * 21, 'collision_energy': [3.0] * 21, 'polarity': ['+'] * 21})
    assert electron_capture_activation(table(1))['activation'].eq('HCD').all()
    assert electron_capture_activation(table(2))['activation'].eq('ECD').all()


def test_ms3_spectra(tmp_path):
    # Thermo DDA isolates the base peak of an MS2 spectrum for MS3; the MS3 precursors are listed latest stage first, each referencing its parent
    # scan, so MS3 spectra end up with their MS2 spectrum (in .xlsx exports, too), and files without MS3 get no column
    def cv(acc, name, value = ''):
        return f'<cvParam cvRef="MS" accession="{acc}" name="{name}" value="{value}"/>'

    def spectrum(i, level, rt, peaks, precursors = ()):
        arrays = ''.join(
            f'<binaryDataArray encodedLength="0">{cv("MS:1000523", "64-bit float")}{cv("MS:1000576", "no compression")}{cv(acc, name)}'
            f'<binary>{base64.b64encode(np.array(values, dtype = "<f8").tobytes()).decode()}</binary></binaryDataArray>'
            for acc, name, values in (('MS:1000514', 'm/z array', [m for m, _ in peaks]),
                                      ('MS:1000515', 'intensity array', [x for _, x in peaks])))
        precursor = ''.join(
            f'<precursor spectrumRef="scan={ref}"><selectedIonList count="1"><selectedIon>{cv("MS:1000744", "selected ion m/z", mz)}'
            f'</selectedIon></selectedIonList><activation>{cv("MS:1000133", "")}</activation></precursor>' for ref, mz
            in precursors)
        return (
            f'<spectrum index="{i}" id="scan={i + 1}" defaultArrayLength="{len(peaks)}">{cv("MS:1000511", "ms level", level)}{cv("MS:1000129", "negative scan")}'
            f'<scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}" unitName="minute"/></scan></scanList>'
            f'{"<precursorList>" + precursor + "</precursorList>" if precursors else ""}<binaryDataArrayList count="2">{arrays}</binaryDataArrayList></spectrum>')

    def write(name, spectra):
        path = tmp_path / name
        path.write_text(
            f'<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="r"><spectrumList count="{len(spectra)}">' +
            ''.join(spectrum(i, *x) for i, x in enumerate(spectra)) + '</spectrumList></run></mzML>')
        return str(path)

    ms1, ms2 = (1, 10.0, [(675.25, 1e5), (676.25, 3e4)]), [(290.09, 100.0), (384.15, 40.0)]
    path = write('ms3.mzML', [ms1, (2, 10.01, ms2, [(1, 675.25)]), (2, 10.02, ms2, [(1, 675.25)]),
                              (3, 10.03, [(272.08, 20.0), (170.05, 10.0)], [(2, 290.09), (1, 675.25)])])
    df = load_spectra_filepath(path)
    assert [[(p, list(d)) for p, d in x] for x in df['ms3']] == [[(290.09, [272.08, 170.05])], []]
    assert load_spectra_filepath(extract_spectra(path))['ms3'].tolist() == df['ms3'].tolist()
    # The .cc export keeps every column, the MS3 spectra and the survey scans as loaded (survey scan intensities to 0.02%)
    full, cc = load_spectra_filepath(path, extract_ms1 = True), load_spectra_filepath(extract_spectra(path, file_format = 'cc'), extract_ms1 = True)
    assert cc.drop(columns = ['peak_d', 'ms3']).equals(full.drop(columns = ['peak_d', 'ms3'])) and cc.attrs['detected_mode'] == full.attrs['detected_mode'] == 'negative'
    assert cc['peak_d'].tolist() == full['peak_d'].tolist() and cc['ms3'].tolist() == full['ms3'].tolist()
    assert all(np.array_equal(cc.attrs['ms1'][i], full.attrs['ms1'][i]) for i in (0, 1, 3)) and np.allclose(cc.attrs['ms1'][2], full.attrs['ms1'][2], rtol = 3e-4, atol = 0)
    assert 'ms3' not in load_spectra_filepath(write('ms2.mzML', [ms1, (2, 10.01, ms2, [(1, 675.25)])])).columns


def test_spectra_readers(tmp_path):
    # MS-Numpress arrays (encoded with the reference implementation, pynumpress), mzXML scans nested in their MS1 scan (yielded by scan
    # number, so the MS1 scan comes first), and the mgf CHARGE and PEPMASS formats
    def cv(acc, value = ''):
        return f'<cvParam cvRef="MS" accession="{acc}" name="" value="{value}"/>'
    def spectrum(i, level, arrays):
        return (f'<spectrum index="{i}" id="scan={i + 1}" defaultArrayLength="4">{cv("MS:1000511", level)}<scanList count="1"><scan>'
                f'<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="600" unitName="second"/></scan></scanList>'
                f'<binaryDataArrayList count="2">' + ''.join(f'<binaryDataArray encodedLength="0">{cv(comp)}{cv(acc)}<binary>{data}</binary></binaryDataArray>'
                                                            for acc, comp, data in arrays) + '</binaryDataArrayList></spectrum>')
    path = tmp_path / 'numpress.mzML'
    path.write_text('<?xml version="1.0" encoding="utf-8"?><mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0"><run id="r"><spectrumList count="2">' +
                    spectrum(0, 1, [('MS:1000514', 'MS:1002312', 'QVBZ7oAAAADmUyQ0rGuLXYBHSuj3'), ('MS:1000515', 'MS:1002313', 'ZGYjYFcw')]) +
                    spectrum(1, 2, [('MS:1000514', 'MS:1002746', 'eJxzDIh818DAwPAsWMVkTXZ3bIO714vvAFVHCNk='), ('MS:1000515', 'MS:1002314', 'QMu8AAAAAAD//xjawfPlTA==')]) +
                    '</spectrumList></run></mzML>')
    ms1, ms2 = read_mzml(str(path))
    assert ms1['ms_level'] == 1 and ms1['rt'] == 10.0 and ms1['precursor'] is None
    assert np.allclose(ms1['peaks'], [[204.0867, 100], [366.1395, 50], [528.1923, 80], [1189.512, 3]], rtol = 1e-9)
    assert np.array_equal(ms2['peaks'][:, 0], ms1['peaks'][:, 0]) and np.allclose(ms2['peaks'][:, 1], ms1['peaks'][:, 1], rtol = 1e-4)
    path = tmp_path / 'nested.mzXML'
    path.write_text('<?xml version="1.0"?><mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2"><msRun>'
                    '<scan num="1" msLevel="1" retentionTime="PT600.5S" polarity="-"><peaks precision="32" byteOrder="network" compressionType="zlib">'
                    'eJxz0bjA4H44gMFFU4DB7VUCAwApEgSk</peaks><scan num="2" msLevel="2" retentionTime="PT601S"><precursorMz precursorScanNum="1" '
                    'precursorCharge="2" activationMethod="CID">675.25</precursorMz><peaks precision="32" byteOrder="network" compressionType="none">'
                    'Q5ELhULIAABDwBMzQiAAAA==</peaks></scan></scan></msRun></mzXML>')
    scans = list(read_mzxml(str(path)))
    assert [s['num'] for s in scans] == ['1', '2'] and scans[0]['retentionTime'] == 600.5 / 60
    assert scans[1]['precursorMz'] == [{'precursorScanNum': '1', 'precursorCharge': 2, 'activationMethod': 'CID', 'precursorMz': 675.25}]
    assert scans[0]['m/z array'].tolist() == [675.25, 676.25] and scans[1]['intensity array'].tolist() == [100.0, 40.0]
    path = tmp_path / 'charges.mgf'
    path.write_text('CHARGE=2+\nBEGIN IONS\nPEPMASS=675.25\nRTINSECONDS=600\n290.09 100\nEND IONS\nBEGIN IONS\nPEPMASS=675.25 1e5 3-\nRTINSECONDS=601\n'
                    '290.09 100 1+\nEND IONS\nBEGIN IONS\nPEPMASS=675.25\nCHARGE=2+ and 3+\n# a comment\nRTINSECONDS=602\nEND IONS\n')
    params = [s['params'] for s in read_mgf(str(path))]
    assert [p['charge'] for p in params] == [[2], [-3], [2, 3]] and [p['pepmass'] for p in params] == [(675.25, None), (675.25, 1e5), (675.25, None)]


def test_inputs_of_other_writers(tmp_path):
    # A run as other tools write it reads as the run itself: gzipped (msconvert --gzip), without mzML 1.1's namespace (whose ion mode, analyzer and charges
    # were lost), stored with msconvert's truncation and zlib; delta or linear predictions are refused, not read as numbers
    import gzip

    def mzml(ns = ' xmlns="http://psi.hupo.org/ms/mzml"', compression = 'MS:1000574'):
        def arrays(mzs, ints):
            return ''.join(f'<binaryDataArray encodedLength="0"><cvParam cvRef="MS" accession="{acc}" name="" value=""/><cvParam cvRef="MS" accession="MS:1000523" '
                           f'name="" value=""/><cvParam cvRef="MS" accession="{compression}" name="" value=""/><binary>'
                           f'{base64.b64encode(zlib.compress(np.array(v, "<f8").tobytes())).decode()}</binary></binaryDataArray>' for acc, v in (('MS:1000514', mzs), ('MS:1000515', ints)))

        def spectrum(i, level, rt, filt, mzs, ints, precursor = ''):
            return (f'<spectrum index="{i}" id="controllerType=0 controllerNumber=1 scan={i + 1}" defaultArrayLength="{len(mzs)}"><cvParam cvRef="MS" accession="MS:1000511" '
                    f'name="ms level" value="{level}"/><cvParam cvRef="MS" accession="MS:1000129" name="negative scan" value=""/><cvParam cvRef="MS" accession="MS:1000127" '
                    f'name="centroid spectrum" value=""/><scanList count="1"><scan><cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt}" '
                    f'unitName="second"/><cvParam cvRef="MS" accession="MS:1000512" name="filter string" value="{filt}"/></scan></scanList>{precursor}'
                    f'<binaryDataArrayList count="2">{arrays(mzs, ints)}</binaryDataArrayList></spectrum>')
        precursor = ('<precursorList count="1"><precursor spectrumRef="controllerType=0 controllerNumber=1 scan=1"><selectedIonList count="1"><selectedIon>'
                     '<cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="675.25"/><cvParam cvRef="MS" accession="MS:1000041" name="charge state" '
                     'value="2"/></selectedIon></selectedIonList><activation><cvParam cvRef="MS" accession="MS:1000133" name="" value=""/></activation></precursor></precursorList>')
        return (f'<?xml version="1.0" encoding="utf-8"?><mzML{ns} version="1.1.0"><run id="r"><spectrumList count="2">' +
                spectrum(0, 1, 600, 'ITMS - p ESI Full ms [400.00-2000.00]', [675.25, 675.75, 676.25], [100.0, 60.0, 20.0]) +
                spectrum(1, 2, 601, 'ITMS - c ESI d Full ms2 675.25@cid35.00 [175.00-1365.00]', [290.09, 384.15, 675.25], [100.0, 40.0, 10.0], precursor) +
                '</spectrumList></run></mzML>')

    (tmp_path / 'run.mzML').write_text(mzml())
    ref = load_spectra_filepath(str(tmp_path / 'run.mzML'), extract_ms1 = True)
    assert ref.attrs['detected_mode'] == 'negative' and ref.attrs['detected_trap'] == 'linear' and ref['precursor_charge'].tolist() == [2]
    (tmp_path / 'gz.mzML.gz').write_bytes(gzip.compress(mzml().encode()))
    (tmp_path / 'nons.mzML').write_text(mzml(ns = ''))
    (tmp_path / 'trunc.mzML').write_text(mzml(compression = 'MS:1003088'))
    for name in ('gz.mzML.gz', 'nons.mzML', 'trunc.mzML'):
        df = load_spectra_filepath(str(tmp_path / name), extract_ms1 = True)
        assert df.drop(columns = 'peak_d').equals(ref.drop(columns = 'peak_d')) and df['peak_d'].tolist() == ref['peak_d'].tolist(), name
        assert {k: v for k, v in df.attrs.items() if k != 'ms1'} == {k: v for k, v in ref.attrs.items() if k != 'ms1'}, name
    (tmp_path / 'delta.mzML').write_text(mzml(compression = 'MS:1003089'))
    with pytest.raises(ValueError, match = 'prediction'):
        load_spectra_filepath(str(tmp_path / 'delta.mzML'))
    (tmp_path / 'short.mzML.gz').write_bytes(gzip.compress(mzml().encode())[:200])
    with pytest.raises(ValueError, match = 'not a complete gzip file'):
        load_spectra_filepath(str(tmp_path / 'short.mzML.gz'))
    # mgf retention times without RTINSECONDS: RTINMINUTES, Mascot Distiller's elution span, a time in minutes in the title (Bruker DataAnalysis); spectra
    # without one, or with a time every title repeats (part of a name), are one time point, which wrap_inference processes as a direct infusion, and some
    # spectra with a time beside others without one are an error
    titles = ['RTINMINUTES={}', 'TITLE=File: run.wiff, Elution from: {} to {} period: 0', 'TITLE=Cmpd 1, +MSn(675.2500), {:.2f} min']
    for k, title in enumerate(titles):
        (tmp_path / f'rt{k}.mgf').write_text(''.join(f'BEGIN IONS\n{title.format(rt, rt)}\nPEPMASS=675.25\nCHARGE=2-\n290.09 100\nEND IONS\n' for rt in (10.0, 10.5)))
        assert np.allclose(load_spectra_filepath(str(tmp_path / f'rt{k}.mgf'))['RT'], [10.0, 10.5]), title
    (tmp_path / 'gz.mgf.gz').write_bytes(gzip.compress((tmp_path / 'rt0.mgf').read_bytes()))
    assert load_spectra_filepath(str(tmp_path / 'gz.mgf.gz')).equals(load_spectra_filepath(str(tmp_path / 'rt0.mgf')))
    (tmp_path / 'named.mgf').write_text('BEGIN IONS\nTITLE=glycans 5 min gradient\nPEPMASS=675.25\n290.09 100\nEND IONS\n' * 2)
    (tmp_path / 'none.mgf').write_text('BEGIN IONS\nTITLE=run.1.1.2\nPEPMASS=675.25\n290.09 100\nEND IONS\n')
    for name in ('named.mgf', 'none.mgf'):
        df = load_spectra_filepath(str(tmp_path / name))
        assert df.attrs['no_rt'] and (df['RT'] == 0).all(), name
    (tmp_path / 'mixed.mgf').write_text((tmp_path / 'rt0.mgf').read_text() + (tmp_path / 'none.mgf').read_text())
    with pytest.raises(ValueError, match = 'no retention time'):
        load_spectra_filepath(str(tmp_path / 'mixed.mgf'))


def test_early_spectra():
    # A fast gradient elutes its first glycans in the first 2 min, which only runs over 25 min skip as their injection peak; rt_min and rt_max still select
    df = pd.DataFrame({'RT': [0.4, 1.7, 12.0, 23.0]})
    assert list(filter_rts(df, 0, 0)['RT']) == list(filter_rts(df, None, None)['RT']) == [0.4, 1.7, 12.0, 23.0]
    assert list(filter_rts(df, 1, 20)['RT']) == [1.7, 12.0] and list(filter_rts(df * 2, 0, 0)['RT']) == [3.4, 24.0, 46.0]


def test_direct_infusion(tmp_path):
    # Spectra without retention times (a direct infusion, as many exports write it) are one time point: a glycan's spectra, in any order and with the
    # spray's fluctuating precursor intensities, are one row at RT 0; chosen as lc = 'infusion', the spectra of a run with times pool the same way, at
    # the middle of the acquisition
    df = load_spectra_filepath(str(BASE_DIR / 'examples' / 'JC_171002Y1_extracted_spectra.xlsx'))
    mz = 1040.35
    spectra = df[np.abs(df['reducing_mass'] - mz) < 0.05].head(8)
    for name, rts in (('infusion.mgf', [None] * 8), ('timed.mgf', [0.5 + 0.3 * k for k in range(8)])):
        with open(tmp_path / name, 'w') as f:
            for k, (m, peaks, intensity, rt) in enumerate(zip(spectra['reducing_mass'], spectra['peak_d'], [9e5, 2e5, 8e5, 1e5, 9e5, 3e5, 7e5, 1e5], rts)):
                f.write(f'BEGIN IONS\nTITLE=scan {k}\n' + (f'RTINSECONDS={60 * rt}\n' if rt is not None else '') + f'PEPMASS={m} {intensity}\nCHARGE=1-\n' +
                        ''.join(f'{a} {b}\n' for a, b in peaks.items()) + 'END IONS\n')
    out = wrap_inference(str(tmp_path / 'infusion.mgf'), glycan_class = 'O')
    rows = out[np.abs(out.index.values - mz) < 0.5]
    assert len(rows) == 1 and rows['num_spectra'].iat[0] == len(spectra) and (out['RT'] == 0).all()
    timed = wrap_inference(str(tmp_path / 'timed.mgf'), glycan_class = 'O', lc = 'infusion')
    rows = timed[np.abs(timed.index.values - mz) < 0.5]
    assert len(rows) == 1 and rows['num_spectra'].iat[0] == len(spectra) and np.allclose(timed['RT'], 1.55)


def test_mass_spec_helpers_from_glycopeptide_search():
    from candycrunch.analysis import add_qvalues, has_ion, intensity_share, match_peaks
    from candycrunch.prediction import averaged_precursor_mz, coeluting_lighter_ion, ion_trace, pair_spectra
    peaks = {204.0867: 100.0, 366.1395: 50.0, 500.0: 10.0}
    assert has_ion(peaks, [204.087]) and not has_ion(peaks, [290.09]) and not has_ion({}, [204.087]) and not has_ion(peaks, [500.0], top_n_peaks = 2)
    neutral = 500.0 - 1.007276
    assert np.isclose(intensity_share(peaks, neutral, 2), 10 / 160)
    # Compiled where numba is installed, and the same by numpy: 1+ and 2+ of two ions, the closest peak, the lower at equal distance
    spec = np.array([100.0, 200.0, 300.0])
    hit, best = match_peaks(np.array([200.0, 250.0]), spec, 1.0, False)
    assert hit.tolist() == [True, False] and best[0] == 1
    hit, best = match_peaks(np.array([200.0, 399.0]), spec, 2.0, False, charges = [1, 2])
    assert hit.shape == (4,) and hit[0] and best[0] == 1
    # an ion a caller masks as NaN, or an infinite one, matches nothing, compiled and by numpy
    import candycrunch.analysis as cca
    compiled = cca._MATCH_COMPILED[:]
    for path in ([None], compiled):
        cca._MATCH_COMPILED[:] = path
        assert match_peaks(np.array([np.nan, 200.0, np.inf]), spec, 1.0, False)[0].tolist() == [False, True, False]
    cca._MATCH_COMPILED[:] = compiled
    # A target at the top, a decoy, then two targets: decoys / targets at or above each score, made monotone
    q = add_qvalues(pd.DataFrame({'score': [1.0, 3.0, 2.0, 4.0], 'is_decoy': [False, True, False, False]}))
    assert q['score'].tolist() == [4.0, 3.0, 2.0, 1.0] and q['q_value'].tolist() == [0.0, 1 / 3, 1 / 3, 1 / 3]
    # Survey scans with an ion at m/z 500 and its lighter partner, both over ten scans, and an isotope envelope
    rts, mzs, ints, offsets = np.arange(20) / 10.0, [], [], [0]
    for k in range(20):
        height = np.exp(-((k - 10) / 3.0) ** 2) * 1000
        mzs.extend([491.5, 500.0, 500.5017, 501.0033])
        ints.extend([height / 2, height, height * 0.6, height * 0.2])
        offsets.append(offsets[-1] + 4)
    ms1 = (rts, np.array(mzs), np.array(ints), np.array(offsets))
    trace = ion_trace(ms1, 500.0, 1.0)
    assert len(trace) > 5 and trace.max() == 1000
    assert coeluting_lighter_ion(ms1, 500.0, 2, 1.0, 17.0) and not coeluting_lighter_ion(ms1, 500.0, 2, 1.0, 40.0)
    assert np.isclose(averaged_precursor_mz(ms1, 1.0, 500.0, 2), 500.0, atol = 0.01) and np.isclose(averaged_precursor_mz(ms1, 1.0, 500.5017, 2), 500.0, atol = 0.01)
    # Its sums are compiled where numba is installed, and the same by numpy and from a store of lists: an envelope, a lone peak, and no peak, over 13, 5, and 1 survey scans
    import candycrunch.prediction as ccp
    asked = [(m, k) for m in (500.0, 500.5017, 491.5, 700.0) for k in (6, 2, 0)]
    read, compiled = [averaged_precursor_mz(ms1, 1.0, m, 2, k) for m, k in asked], ccp._AVERAGED_COMPILED[:]
    ccp._AVERAGED_COMPILED[:] = [None]
    assert read == [averaged_precursor_mz(ms1, 1.0, m, 2, k) for m, k in asked]
    ccp._AVERAGED_COMPILED[:] = compiled
    assert read == [averaged_precursor_mz((rts, mzs, ints, offsets), 1.0, m, 2, k) for m, k in asked] and read[9:] == [700.0] * 3
    # The envelope at 500.0 (2+) is a reading whose M sits there: one isotope step heavier (M at 500.5017) loses, and so does one a step lighter, whose M finds no peak
    from candycrunch.prediction import envelope_reading
    shape = [1.0, 0.6, 0.2, 0.05]
    assert envelope_reading(ms1, 500.0, 2, 1.0, shape, shape) == 'lighter'
    assert envelope_reading(ms1, 500.0 - 0.5017, 2, 1.0, shape, shape) == 'heavier'
    assert envelope_reading(ms1, 900.0, 2, 1.0, shape, shape) is None
    # A precursor at 500.0 (2+) isolated in 2 m/z with a 3+ envelope at 500.3 and a lone peak: the 3+ envelope is the one other precursor, with its share of the window
    from candycrunch.prediction import isolation_window_precursors
    peaks = sorted([(500.0, 1000.0), (500.5017, 600.0), (501.0033, 200.0), (500.3, 400.0), (500.6345, 300.0), (500.969, 100.0), (499.7, 50.0), (502.5, 900.0), (502.8345, 500.0)])
    scan = (np.array([1.0]), np.array([m for m, _ in peaks]), np.array([i for _, i in peaks]), np.array([0, len(peaks)]))
    found = isolation_window_precursors(scan, 1.05, 500.0, 2, 2.0, min_share = 0.05)
    assert len(found) == 1 and found[0][1] == 3 and np.isclose(found[0][0], 500.3, atol = 0.001) and np.isclose(found[0][2], 0.5)
    assert isolation_window_precursors(scan, 1.05, 500.0, 2, 2.0, min_share = 0.6) == [] and isolation_window_precursors(scan, 1.05, 700.0, 2, 2.0) == []
    # the precursor's own envelope 15 ppm off, as an averaged m/z can lie off a scan's peaks, is read as the precursor again, not as another one
    shifted = sorted(peaks + [(500.0075, 500.0), (500.5092, 300.0)])
    scan = (np.array([1.0]), np.array([m for m, _ in shifted]), np.array([i for _, i in shifted]), np.array([0, len(shifted)]))
    assert [z for _, z, _ in isolation_window_precursors(scan, 1.05, 500.0, 2, 2.0, min_share = 0.05)] == [3]
    # An EThcD scan pairs with the HCD scan that triggered it, not across charges or too many scans
    df = pd.DataFrame({'scan': [1, 2, 3, 4, 50], 'm/z': [500.0, 500.001, 700.0, 700.0, 700.0], 'precursor_charge': [2, 2, 3, 3, 3], 'activation': ['HCD', 'EThcD', 'HCD', 'CID', 'EThcD'],
                       'analyzer': ['orbitrap'] * 5, 'peak_d': [{1.0: 1.0}, {2.0: 2.0}, {3.0: 3.0}, {3.5: 3.5}, {4.0: 4.0}]})
    paired = pair_spectra(df).set_index('scan')
    assert paired.index.tolist() == [1, 3] and paired.loc[1, 'paired_peak_d'] == {2.0: 2.0} and paired.loc[1, 'paired_activation'] == 'EThcD' and pd.isna(paired.loc[3, 'paired_peak_d'])
    assert paired.loc[1, 'paired_scan'] == 2 and pd.isna(paired.loc[3, 'paired_scan'])
    # A run of EThcD scans alone keeps them as its spectra, unpaired
    paired = pair_spectra(df[df['activation'].eq('EThcD')]).set_index('scan')
    assert paired.index.tolist() == [2, 50] and paired['paired_peak_d'].isna().all() and paired.loc[2, 'peak_d'] == {2.0: 2.0}
    # A method that acquires each precursor's electron-activated scan before its HCD scan pairs each HCD scan with the nearest one before it
    df = pd.DataFrame({'scan': [1, 2, 3, 4, 5], 'm/z': [500.0, 700.0, 500.001, 700.0, 500.0], 'precursor_charge': [2, 3, 2, 3, 2],
                       'activation': ['ETciD', 'ETciD', 'HCD', 'HCD', 'ETciD'], 'analyzer': ['orbitrap'] * 5,
                       'peak_d': [{1.0: 1.0}, {2.0: 2.0}, {3.0: 3.0}, {4.0: 4.0}, {5.0: 5.0}]})
    paired = pair_spectra(df).set_index('scan')
    assert paired.index.tolist() == [3, 4] and paired.loc[3, 'paired_scan'] == 1 and paired.loc[4, 'paired_scan'] == 2 and paired.loc[3, 'paired_peak_d'] == {1.0: 1.0}
    # A precursor fragmented by HCD at two collision energies is one row, its scan at the higher energy, with its scan at the lower one beside it; another charge pairs with nothing
    df = pd.DataFrame({'scan': [1, 2, 3, 4, 5], 'm/z': [500.0, 700.0, 500.001, 700.0, 900.0], 'precursor_charge': [2, 3, 2, 2, 2], 'activation': ['HCD'] * 5,
                       'analyzer': ['orbitrap'] * 5, 'collision_energy': [33.0, 33.0, 20.0, 20.0, 33.0],
                       'peak_d': [{1.0: 1.0}, {2.0: 2.0}, {3.0: 3.0}, {4.0: 4.0}, {5.0: 5.0}]})
    paired = pair_spectra(df).set_index('scan')
    assert paired.index.tolist() == [1, 2, 4, 5] and paired.loc[1, 'stepped_scan'] == 3 and paired.loc[1, 'stepped_peak_d'] == {3.0: 3.0}
    assert paired.loc[1, 'stepped_collision_energy'] == 20.0 and paired.loc[[2, 4, 5], 'stepped_scan'].isna().all()
    # A run of one energy keeps every scan
    assert pair_spectra(df.assign(collision_energy = 33.0))['stepped_scan'].isna().all()
    # A precursor fragmented at three energies is its highest-energy scan with its lowest beside it, and its middle-energy scan a row of its own
    df = pd.DataFrame({'scan': [1, 2, 3, 4], 'm/z': [500.0, 500.001, 500.0, 700.0], 'precursor_charge': [2, 2, 2, 2], 'activation': ['HCD'] * 4, 'analyzer': ['orbitrap'] * 4,
                       'collision_energy': [20.0, 30.0, 35.0, 35.0], 'peak_d': [{1.0: 1.0}, {2.0: 2.0}, {3.0: 3.0}, {4.0: 4.0}]})
    paired = pair_spectra(df).set_index('scan')
    assert paired.index.tolist() == [2, 3, 4] and paired.loc[3, 'stepped_scan'] == 1 and paired.loc[3, 'stepped_collision_energy'] == 20.0
    assert paired.loc[[2, 4], 'stepped_scan'].isna().all()
    # A precursor fragmented three times within a minute is one averaged spectrum, at the columns of its most intense spectrum: a fragment all three hold keeps its mean, one
    # that one spectrum holds a third of its scaled intensity; another charge, a later elution, and another collision energy stay apart
    from candycrunch.prediction import consensus_spectra
    df = pd.DataFrame({'scan': [1, 2, 3, 4, 5, 6], 'm/z': [500.0, 500.002, 499.999, 500.0, 500.0, 500.0], 'precursor_charge': [2, 2, 2, 3, 2, 2],
                       'RT': [10.0, 10.4, 10.9, 10.2, 13.0, 10.1], 'activation': ['HCD'] * 6, 'analyzer': ['orbitrap'] * 6, 'collision_energy': [30.0] * 5 + [20.0],
                       'intensity': [1.0, 3.0, 2.0, 1.0, 1.0, 1.0],
                       'peak_d': [{204.0867: 100.0, 300.0: 50.0}, {204.0868: 200.0, 400.0: 200.0}, {204.0866: 50.0}, {204.0867: 1.0}, {204.0867: 1.0}, {204.0867: 1.0}]})
    found = consensus_spectra(df)
    assert len(found) == 1 and found['consensus_scans'].iat[0] == '1;2;3' and found['scan'].iat[0] == 2 and np.isclose(found['m/z'].iat[0], 500.0)
    assert np.isclose(found['RT'].iat[0], 10.4)
    peaks = found['peak_d'].iat[0]
    near = lambda mz: peaks[min(peaks, key = lambda m: abs(m - mz))]
    assert len(peaks) == 3 and np.isclose(near(204.0867), 350 / 3) and np.isclose(near(300.0), 350 / 18) and np.isclose(near(400.0), 350 / 9)
    assert consensus_spectra(df.iloc[3:]).empty
    # a fragment several spectra hold sums them as numpy sums an array, whether fewer than 8 (added one by one) or more
    for n in (3, 9):
        mz, w = 204.0867 + np.arange(n) * 1e-4, 1 + np.arange(n) / 10
        many = pd.DataFrame({'scan': range(1, n + 1), 'm/z': [500.0] * n, 'precursor_charge': [2] * n, 'RT': 10.0 + np.arange(n) / 100, 'activation': ['HCD'] * n,
                             'analyzer': ['orbitrap'] * n, 'peak_d': [{float(m): float(i), 600.0: 10.0} for m, i in zip(mz, w)]})
        scaled = w / 10.0
        assert list(consensus_spectra(many)['peak_d'].iat[0].items()) == [(float((mz * scaled).sum() / scaled.sum()), float(scaled.sum() / n * 10.0)), (600.0, 10.0)]
    # the runs of a merged MGF (source_run) stay apart, and spectra without scan numbers (an MGF whose titles name none) pair and average in the file's order
    assert consensus_spectra(df.assign(source_run = ['a', 'b'] * 3))['consensus_scans'].tolist() == ['1;3']
    unnumbered = df.assign(scan = None)
    paired, unpaired = pair_spectra(df), pair_spectra(unnumbered)
    assert unpaired['peak_d'].tolist() == paired['peak_d'].tolist() and unpaired['scan'].isna().all() and consensus_spectra(unnumbered)['consensus_scans'].tolist() == ['']
    # a frame of peak arrays (load_spectra_filepath's peak_arrays) pairs and averages as its peak dictionaries do, its peaks as arrays
    as_arrays = lambda frame: frame.assign(peak_mz = [np.array(list(p)) for p in frame['peak_d']], peak_int = [np.array(list(p.values())) for p in frame['peak_d']]).drop(columns = 'peak_d')
    as_dicts = lambda frame, pre = '': [dict(zip(m, i)) if isinstance(m, np.ndarray) else m for m, i in zip(frame[f'{pre}peak_mz'], frame[f'{pre}peak_int'])]
    assert as_dicts(consensus_spectra(as_arrays(df))) == found['peak_d'].tolist()
    pairs = pd.DataFrame({'scan': [1, 2, 3, 4], 'm/z': [500.0, 500.001, 500.0, 500.001], 'precursor_charge': [2] * 4, 'RT': [10.0, 10.01, 10.2, 10.21],
                          'activation': ['HCD', 'EThcD'] * 2, 'analyzer': ['orbitrap'] * 4, 'peak_d': [{1.0: 1.0}, {2.0: 2.0}, {1.0: 3.0}, {2.0: 4.0}]})
    paired, paired_arrays = pair_spectra(pairs), pair_spectra(as_arrays(pairs))
    assert as_dicts(paired_arrays, 'paired_') == paired['paired_peak_d'].tolist() and as_dicts(consensus_spectra(paired_arrays), 'paired_') == consensus_spectra(paired)['paired_peak_d'].tolist()
    stepped = pair_spectra(as_arrays(pairs.assign(activation = 'HCD', collision_energy = [30.0, 20.0] * 2)))
    assert as_dicts(stepped, 'stepped_') == [{2.0: 2.0}, {2.0: 4.0}] and pd.isna(consensus_spectra(stepped.assign(stepped_peak_mz = [np.nan, stepped['stepped_peak_mz'].iat[1]]))['stepped_peak_mz'].iat[0])


def test_core_fucose_ratio():
    from candycrunch.analysis import CORE_FUCOSE_RATIO, core_fucose_ratio
    from glycowork.motif.tokenization import composition_to_mass, PROTON_MASS
    peptide = 1000.0
    hexnac, fucose = composition_to_mass({'HexNAc': 1}) - composition_to_mass({}), composition_to_mass({'dHex': 1}) - composition_to_mass({})
    y1, y1f = peptide + hexnac + PROTON_MASS, peptide + hexnac + fucose + PROTON_MASS
    # Core fucose: Y1F carries most of the Y1 ion, here at 1+ and 2+ of a 3+ precursor
    core = {204.0867: 100.0, y1: 20.0, y1f: 30.0, (y1f + PROTON_MASS) / 2: 10.0}
    assert np.isclose(core_fucose_ratio(core, peptide, 3), 40 / 60) and core_fucose_ratio(core, peptide, 3) > CORE_FUCOSE_RATIO
    # Antennal fucose migrated onto a small part of it; a 2+ precursor reads 1+ fragments only
    antennal = {204.0867: 100.0, y1: 40.0, y1f: 1.0, (y1f + PROTON_MASS) / 2: 50.0}
    assert np.isclose(core_fucose_ratio(antennal, peptide, 2), 1 / 41) and core_fucose_ratio(antennal, peptide, 2) < CORE_FUCOSE_RATIO
    # Too little of the Y1 ion to tell, and no spectrum
    assert core_fucose_ratio({204.0867: 100.0, y1: 1.0}, peptide, 2) is None and core_fucose_ratio({}, peptide, 2) is None


def test_bisecting_ratio():
    from candycrunch.analysis import BISECTING_RATIO, bisecting_ratio
    from glycowork.motif.tokenization import composition_to_mass, PROTON_MASS
    peptide = 1000.0
    hexnac, hexose, fucose = (composition_to_mass({name: 1}) - composition_to_mass({}) for name in ('HexNAc', 'Hex', 'dHex'))
    core, core_f = peptide + 2 * hexnac + hexose + PROTON_MASS, peptide + 2 * hexnac + hexose + fucose + PROTON_MASS
    bisected, bisected_f = core + hexnac, core_f + hexnac
    # a bisecting GlcNAc on a core-fucosylated glycan: its Y ion beside the core's, here at 1+ and 2+ of a 3+ precursor
    spectrum = {204.0867: 100.0, core_f: 30.0, bisected_f: 15.0, (bisected_f + PROTON_MASS) / 2: 5.0}
    assert np.isclose(bisecting_ratio(spectrum, peptide, 3), 20 / 50) and bisecting_ratio(spectrum, peptide, 3) > BISECTING_RATIO
    # none: an antenna's GlcNAc comes with a second Hex, which no HexNAc3Hex1 ion holds; a 2+ precursor reads 1+ fragments only
    none = {204.0867: 100.0, core: 30.0, core + hexnac + hexose: 20.0, (bisected + PROTON_MASS) / 2: 40.0}
    assert bisecting_ratio(none, peptide, 2) == 0.0 and bisecting_ratio(none, peptide, 3) > BISECTING_RATIO
    # too little of the core Y ions to tell, and no spectrum
    assert bisecting_ratio({204.0867: 100.0, core: 1.0}, peptide, 2) is None and bisecting_ratio({}, peptide, 2) is None


def test_antenna_fucose_ratio():
    from candycrunch.analysis import ANTENNA_FUCOSE_RATIO, OXONIUM_IONS, antenna_fucose_ratio
    lacnac, fucosylated = OXONIUM_IONS['HexHexNAc'], OXONIUM_IONS['HexHexNAcdHex']
    assert np.isclose(lacnac, 366.1395, atol = 1e-3) and np.isclose(fucosylated, 512.1974, atol = 1e-3)
    # Antennal fucose: the fucosylated B ion holds a large part of the LacNAc B ion
    antennal = {204.0867: 100.0, lacnac: 60.0, fucosylated: 15.0}
    assert np.isclose(antenna_fucose_ratio(antennal), 15 / 75) and antenna_fucose_ratio(antennal) >= ANTENNA_FUCOSE_RATIO
    # A core fucose migrated onto a small part of it
    core = {204.0867: 100.0, lacnac: 40.0, fucosylated: 1.0}
    assert antenna_fucose_ratio(core) < ANTENNA_FUCOSE_RATIO
    # Too little of either B ion to tell, and no spectrum
    assert antenna_fucose_ratio({204.0867: 100.0, lacnac: 1.0}) is None and antenna_fucose_ratio({}) is None


def test_alpha_gal_ratio():
    from candycrunch.analysis import OXONIUM_IONS, alpha_gal_ratio
    lacnac, galactosylated = OXONIUM_IONS['HexHexNAc'], OXONIUM_IONS['Hex2HexNAc']
    assert np.isclose(lacnac, 366.1395, atol = 1e-3) and np.isclose(galactosylated, 528.1923, atol = 1e-3)
    # alpha-Gal: the Gal-Gal-GlcNAc B ion holds a large part of the LacNAc B ions
    epitope = {204.0867: 100.0, lacnac: 30.0, galactosylated: 15.0}
    assert np.isclose(alpha_gal_ratio(epitope), 15 / 45)
    # a complex glycan's Gal-GlcNAc-Man arm fragment: a small part
    arm = {204.0867: 100.0, lacnac: 60.0, galactosylated: 3.0}
    assert np.isclose(alpha_gal_ratio(arm), 3 / 63)
    # Too little of either B ion to tell, and no spectrum
    assert alpha_gal_ratio({204.0867: 100.0, lacnac: 1.0}) is None and alpha_gal_ratio({}) is None


def test_fit_sialic_linkages():
    # Sialic acid linkages read off the composition of a linkage-specific derivatization (Neu5Ac_a2-6 amidated or esterified, Neu5Ac_a2-3 lactonized)
    g = 'Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Neu5Ac(a2-?)Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    comp, mix = {'Hex': 5, 'HexNAc': 4}, {'Hex': 5, 'HexNAc': 4, 'Neu5Ac_a2-6': 1, 'Neu5Ac_a2-3': 1}
    six, three = g.replace('a2-?', 'a2-6'), g.replace('a2-?', 'a2-3')
    # all of one kind: set, but a lactone stays open (a2-3, a2-8 or a2-9), except for scoring
    assert fit_sialic_linkages(g, {**comp, 'Neu5Ac_a2-6': 2}) == six and fit_sialic_linkages(g, {**comp, 'Neu5Ac_a2-3': 2}) == g
    assert fit_sialic_linkages(g, {**comp, 'Neu5Ac_a2-3': 2}, scoring = True) == three
    # stated linkages the composition contradicts are replaced, all of them by one kind, by a2-3/6 for a mix
    assert fit_sialic_linkages(six, {**comp, 'Neu5Ac_a2-3': 2}) == three and fit_sialic_linkages(six, mix) == g.replace('a2-?', 'a2-3/6')
    # unknown ones of a mix stay open, but for scoring, which sets the a2-6 first, in written order
    assert fit_sialic_linkages(g, mix) == g and fit_sialic_linkages(g, mix, scoring = True) == g.replace('a2-?', 'a2-6', 1).replace('a2-?', 'a2-3')
    # a composition without linkages leaves the structure as it is; more sialic acids than the structure has give None
    assert fit_sialic_linkages(g, {**comp, 'Neu5Ac': 2}) == g and fit_sialic_linkages(g, {**comp, 'Neu5Ac_a2-6': 3}) is None


def test_sialic_linkage_share():
    from candycrunch.analysis import ALPHA23_SIALIC_SHARE, OXONIUM_IONS, sialic_linkage_share
    hexnac, lacnac, dehydrated, neuac = (OXONIUM_IONS[k] for k in ('HexNAc', 'HexHexNAc', 'Neu5Ac-H2O', 'Neu5Ac'))
    assert np.isclose(dehydrated, 274.0921, atol = 1e-3) and np.isclose(neuac, 292.1027, atol = 1e-3)
    # alpha2-3: the Neu5Ac ions carry much of the oxonium signal
    alpha23 = {hexnac: 100.0, lacnac: 60.0, dehydrated: 70.0, neuac: 50.0, 1000.0: 5.0}
    assert np.isclose(sialic_linkage_share(alpha23), 120 / 280) and sialic_linkage_share(alpha23) > ALPHA23_SIALIC_SHARE
    # alpha2-6: little of it
    alpha26 = {hexnac: 100.0, lacnac: 90.0, dehydrated: 30.0, neuac: 15.0}
    assert sialic_linkage_share(alpha26) < ALPHA23_SIALIC_SHARE
    # Too little of the four ions to tell, and no spectrum
    assert sialic_linkage_share({1500.0: 100.0, hexnac: 1.0}) is None and sialic_linkage_share({}) is None


def test_glcnac_galnac_oxonium_ratio():
    from candycrunch.analysis import GALNAC_OXONIUM_RATIO, GLCNAC_OXONIUM_RATIO, OXONIUM_IONS, hexnac_oxonium_ratio
    m126, m138, m144, m168 = (OXONIUM_IONS[k] for k in ('HexNAc-C2H4O2-H2O', 'HexNAc-CH2O-2H2O', 'HexNAc-C2H4O2', 'HexNAc-2H2O'))
    # GlcNAc's ring fragments favor 138 and 168, GalNAc's 126 and 144; between the thresholds neither is called
    assert GALNAC_OXONIUM_RATIO < GLCNAC_OXONIUM_RATIO
    assert hexnac_oxonium_ratio({m126: 10.0, m138: 30.0, m144: 10.0, m168: 20.0}) > GLCNAC_OXONIUM_RATIO
    assert hexnac_oxonium_ratio({m126: 40.0, m138: 10.0, m144: 30.0, m168: 15.0}) < GALNAC_OXONIUM_RATIO


def test_reporter_residues():
    from candycrunch.analysis import OXONIUM_IONS, mono_attributes
    from glycowork.motif.tokenization import composition_to_mass
    # azidoacetyl residues derivatize as their parents (the azide has no H), aminoacetyl ones also cap the glycyl amine (three methyls, a trimethylammonium, one acetyl)
    for res, base, extra in [('HexNAz', 'HexNAc', (0, 0)), ('HexNGly', 'HexNAc', (3, 1)), ('Neu5Az', 'Neu5Ac', (0, 0)), ('Neu5Gly', 'Neu5Ac', (3, 1))]:
        assert abs(mono_attributes[res]['mass'][res] - composition_to_mass({res: 1}) + 18.0105647) < 1e-4
        assert (mono_attributes[res]['permethylated'][res], mono_attributes[res]['peracetylated'][res]) == (mono_attributes[base]['permethylated'][base] + extra[0], mono_attributes[base]['peracetylated'][base] + extra[1])
    # the DTT-reduced reporter ions of fed PC-3 cells: HexNGly 219.0975, Neu5Gly 307.1136
    assert abs(OXONIUM_IONS['HexNGly'] - 219.0975) < 1e-3 and abs(OXONIUM_IONS['Neu5Gly'] - 307.1136) < 1e-3 and abs(OXONIUM_IONS['HexNAz'] - 245.0880) < 1e-3


def test_cc_survey_scans(tmp_path, monkeypatch):
    # A .cc leaves out the survey scans past the last MS2 and its margin, and keeps a run of survey scans alone, whose .cc reads back without spectra
    ms1 = (np.arange(20.0), np.full(20, 500.0, dtype = np.float32), np.full(20, 1000.0, dtype = np.float32), np.arange(21, dtype = np.int64))
    run = pd.DataFrame({'m/z': [500.0], 'peak_d': [{100.0: 1.0}], 'RT': [5.0], 'precursor_charge': [1.0], 'intensity': [1.0], 'scan': [1]})
    run.attrs.update(ms1 = ms1, detected_mode = 'negative')
    survey_only = run.iloc[:0].copy()
    survey_only.attrs.update(ms1 = ms1, detected_mode = None)
    source = tmp_path / 'run.mgf'
    source.write_text('')
    for loaded, scans, spectra in ((run, 9, 1), (survey_only, 20, 0)):
        with monkeypatch.context() as patch:
            patch.setattr('candycrunch.prediction.load_spectra_filepath', lambda *args, **kwargs: loaded)
            cc = extract_spectra(str(source), str(tmp_path / 'run.cc'), 'cc')
        back = load_spectra_filepath(cc, extract_ms1 = True)
        assert len(back) == spectra and len(back.attrs['ms1'][0]) == scans and back.attrs['ms1'][3][-1] == scans
        # read as peak arrays, the same peaks, and none for the run of survey scans alone
        arrays = load_spectra_filepath(cc, peak_arrays = True)
        assert len(arrays) == spectra and [dict(zip(m.tolist(), i.tolist())) for m, i in zip(arrays['peak_mz'], arrays['peak_int'])] == back['peak_d'].tolist()


def test_rescore_psms():
    from candycrunch.analysis import _qvalues_of, add_qvalues, rescore_psms
    rng = np.random.default_rng(0)
    # q-values in the order given, as add_qvalues gives them, tied scores included
    scores, decoy = np.round(rng.normal(size = 300), 1), rng.random(300) < 0.3
    q = add_qvalues(pd.DataFrame({'score': scores, 'is_decoy': decoy, 'row': np.arange(300)})).sort_values('row')['q_value'].to_numpy()
    assert np.array_equal(_qvalues_of(scores, decoy), q)
    # 1,500 true targets, 1,500 false targets, and 1,500 decoys: two features carry the signal, the third is noise; the model finds what neither feature finds alone
    X = np.vstack([rng.normal([2.0, 2.0, 0.0], 1.0, (1500, 3)), rng.normal(0.0, 1.0, (3000, 3))])
    decoy = np.r_[np.zeros(3000, dtype = bool), np.ones(1500, dtype = bool)]
    targets = lambda v: int(((_qvalues_of(v, decoy) <= 0.01) & ~decoy).sum())
    details = []
    learned = rescore_psms(X, decoy, details = details)
    assert targets(learned) > 1.5 * max(targets(X[:, 0]), targets(X[:, 1])) and len(details) == 3 and all(d['kept'] for d in details)
    assert all(abs(d['weights'][2]) < 0.25 * min(d['weights'][:2]) for d in details)
    # a feature true targets carry less of (missing evidence): without signs the model rewards its absence, with signs its weight stays at 0 and the targets found are those without it
    missing = np.r_[rng.normal(-1.0, 1.0, 1500), rng.normal(0.0, 1.0, 3000)]
    free, signed = [], []
    rescore_psms(np.c_[X, missing], decoy, details = free)
    assert targets(rescore_psms(np.c_[X, missing], decoy, details = signed, signs = [1, 1, 0, 1])) == targets(learned)
    assert all(d['weights'][3] < 0 for d in free) and all(d['weights'][3] == 0 for d in signed)
    # too few decoys to learn from
    assert rescore_psms(X[:3050], decoy[:3050]) is None
    # the folds' models trained side by side give the same scores, bit for bit
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as pool:
        assert np.array_equal(rescore_psms(X, decoy, pool_map = pool.map), learned)
    # held hits (a new kind of candidate) train nothing: the other hits' scores do not depend on their features, and without held hits the scores are as before
    held = np.zeros(len(X), dtype = bool)
    held[::9] = True
    assert np.array_equal(rescore_psms(X, decoy, held = np.zeros(len(X), dtype = bool)), learned)
    with_held = rescore_psms(X, decoy, held = held)
    assert np.array_equal(with_held[~held], rescore_psms(X[~held], decoy[~held]))
    noise = X.copy()
    noise[held] = rng.normal(5.0, 3.0, (int(held.sum()), 3))
    assert np.array_equal(rescore_psms(noise, decoy, held = held)[~held], with_held[~held])
    # held true targets score like the true targets that trained
    assert abs(np.median(with_held[held[:1500].nonzero()[0]]) - np.median(with_held[:1500][~held[:1500]])) < 0.5
    # a share held by the 100 weakest true targets, by none of the targets at 1% by the score, and by one decoy far out on it: free of bounds a small weight lifts that decoy
    # past most true targets into the 1%; with signs the share is bounded at what the confident targets hold, and the decoy stays with the decoys
    combined = X[:, 0] + X[:, 1]
    share = np.zeros(len(X))
    share[np.argsort(combined[:1500])[:100]] = rng.uniform(0.5, 1.0, 100)
    share[3000] = 30.0
    unbounded = rescore_psms(np.c_[combined, share], decoy, signs = [0, 0])
    bounded = rescore_psms(np.c_[combined, share], decoy, signs = [1, 1])
    assert _qvalues_of(unbounded, decoy)[3000] <= 0.01 and (unbounded[3000] > unbounded[:1500]).mean() > 0.5
    assert _qvalues_of(bounded, decoy)[3000] > 0.1 and targets(bounded) >= targets(unbounded)
    # folds dealt by keys (one per spectrum, e.g., run and scan): one hit added in front re-deals every fold by row position and swaps targets at 1%; by keys, every other hit
    # keeps its fold, its score moves only by what one hit more changes in its folds' models, the targets at 1% stay, and the row order does not matter
    keys = [('run', scan) for scan in range(len(X))]
    found = lambda v: set(np.flatnonzero((_qvalues_of(v, decoy) <= 0.01) & ~decoy))
    added, with_added = np.r_[[[0.5, 0.3, -0.2]], X], np.r_[False, decoy]
    moved = rescore_psms(added, with_added)[1:]
    assert np.abs(moved - learned).max() > 0.1 and found(moved) != found(learned)
    by_key = rescore_psms(X, decoy, keys = keys)
    kept = rescore_psms(added, with_added, keys = [('run', len(X))] + keys)[1:]
    assert np.abs(kept - by_key).max() < 1e-4 and found(kept) == found(by_key)
    order = rng.permutation(len(X))
    shuffled = np.empty(len(X))
    shuffled[order] = rescore_psms(X[order], decoy[order], keys = [keys[i] for i in order])
    assert np.allclose(shuffled, by_key, rtol = 0, atol = 1e-9)


def test_library_edge_cases(tmp_path):
    from candycrunch.analysis import add_qvalues, intensity_share
    # Tied scores share their decoys, an empty spectrum has no share, and the last survey scan counts
    assert add_qvalues(pd.DataFrame({'score': [5, 5, 4], 'is_decoy': [False, True, False]}))['q_value'].tolist() == [0.5, 0.5, 0.5]
    assert intensity_share({}, 1000.0, 2) == 0.0
    ms1 = (np.array([1.0, 2.0]), np.array([500.0, 500.0]), np.array([10.0, 20.0], dtype = np.float32), np.array([0, 1, 2]))
    assert ion_trace(ms1, 500.0, 1.5, 5.0).tolist() == [10.0, 20.0]
    # Of two neighboring single-precision m/z only the one within the window counts, where the window's end rounds to the other
    below = np.float32(500.005)
    above = np.nextafter(below, np.float32(501.0))
    end = lambda share: float(below) + share * (float(above) - float(below))
    pair = lambda *heights: (np.array([1.0]), np.array([below, above]), np.array(heights, dtype = np.float32), np.array([0, 2]))
    assert ion_trace(pair(10.0, 20.0), end(0.6) / (1 + 1e-5), 1.0, 0.5, 10.0).tolist() == [10.0]
    assert ion_trace(pair(20.0, 10.0), end(0.4) / (1 - 1e-5), 1.0, 0.5, 10.0).tolist() == [10.0]
    with pytest.raises(FileNotFoundError, match = 'does not exist'):
        load_spectra_filepath(str(tmp_path / 'missing.d'))
    for name, error in (('table.pdf', 'not a file type'), ('table.csv', 'no columns of m/z and intensities')):
        (tmp_path / name).write_text('a,b')
        with pytest.raises(ValueError, match = error):
            load_spectra_filepath(str(tmp_path / name))
    with pytest.raises(ValueError, match = 'file_format'):
        extract_spectra(str(tmp_path / 'table.csv'), file_format = 'csv')
    with pytest.raises(ValueError, match = 'no files'):
        wrap_inference_batch([], 'N', 3)
    # Rows are told apart by position, also when they share an m/z label
    rows = pd.DataFrame({'predictions': [[('Gal(b1-3)GalNAc', 0.9)], [('Gal(b1-3)GalNAc', 0.1)]], 'top1_pred': ['Gal(b1-3)GalNAc'] * 2, 'RT': [15.0, 30.0],
                         'num_spectra': [1, 1], 'rel_abundance': [5.0, 1.0], 'charge': [-1, -1]}, index = pd.Index([1040.37, 1040.37], name = 'm/z'))
    assert filter_delayed_rts(rows, 0.5)['RT'].tolist() == [15.0]
    charges = pd.concat([rows.assign(RT = [15.0, 40.0], rel_abundance = [100.0, 5.0]),
                         rows.iloc[[0]].assign(charge = -2, rel_abundance = 20.0).set_axis(pd.Index([520.0], name = 'm/z'))])
    combined = combine_charge_states(charges)
    assert combined.sort_values('RT')['rel_abundance'].tolist() == [120.0, 5.0] and combined.index.tolist() == sorted(combined.index)


def test_tof_tof_precursors():
    # A TOF/TOF instrument selects each precursor by itself: fragment-backed glycans keep their rows up to 0.7 Da off, although three others of the run read 0.06 Da
    # low, those without that backing are cut, and other runs keep nothing beyond mass_tolerance
    glycans = ['Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
               'Man(a1-3)Man(a1-6)[Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc',
               'Man(a1-2)Man(a1-3)[Man(a1-2)Man(a1-6)]Man(a1-6)[Man(a1-2)Man(a1-3)]Man(b1-4)GlcNAc(b1-4)GlcNAc']
    rows = pd.DataFrame([{'m/z': composition_to_mass(get_comp(g), modification = 'PA') + PROTON_MASS + off, 'predictions': [(g, 0.01)], 'composition': get_comp(g), 'num_spectra': 1, 'charge': 1,
                          'RT': 0.0, 'rel_abundance': 1.0, 'top_fragments': [300.1, 503.2], 'peak_d': {300.1: 100.0, 503.2: 50.0}, 'annotation_score': score, 'evidence': 'composition', 'adduct': None,
                          'top1_pred': g} for g, off, score in zip(glycans, (-0.06, -0.06, -0.06, 0.18, 0.6), (12.0, 12.0, 12.0, 20.0, 20.0))]).set_index('m/z')
    for tof_tof, score, kept in ((True, 20.0, 5), (True, 9.0, 3), (False, 20.0, 4)):
        given = rows.assign(annotation_score = [12.0, 12.0, 12.0, score, score])
        given.attrs['tof_tof'] = tof_tof
        out, _ = finalise_predictions(given, False, 'positive', 'PA', None, 300, 1.0, glycan_class = 'N', mass_tolerance = 0.48)
        assert sorted(out['top1_pred']) == sorted(glycans[:kept])


def test_maldi_derivatized_sialic_acids():
    # A MALDI-TOF/TOF spectrum of a tetraantennary glycan whose a2-3 Neu5Ac lost water and whose a2-6 Neu5Ac would be ethyl esters gives its composition's structure
    peaks = {171.7: 844, 217.34: 447, 229.48: 1225, 402.37: 329, 3114.62: 882, 3115.97: 773, 3264.22: 427, 3265.41: 781, 3269.3: 699, 3271.77: 815, 3394.91: 7163, 3401.04: 1017, 3402.94: 2545,
             3407.46: 3651, 3414.12: 1071, 3415.81: 2040, 3419.92: 929, 3421.02: 625, 3422.93: 5802, 3749.96: 370}
    loaded = pd.DataFrame({'m/z': [3752.0], 'peak_d': [peaks], 'RT': [0.0], 'polarity': ['+']})
    loaded.attrs.update(maldi = True, no_rt = True, detected_mode = 'positive', detected_trap = 'other')
    out = candycrunch.prediction.wrap_inference('run.cc', 'N', modification = '2AB', max_charge = 3, trap = 'other', lc = 'other', sialic_derivatization = 'EE', adducts = ['K+', 'Na+'], _loaded = loaded)
    assert out['composition'].tolist() == [{'Hex': 7, 'HexNAc': 6, 'Neu5Ac_a2-3': 4, 'dHex': 1}] and out['top1_pred'].iloc[0].count('Neu5Ac(a2-3)') == 4


def test_side_product_isotope_row():
    # An ion-trap PA run: the glycosylamine of a glycan (2.016 Da below it, 14 spectra at 39.0 min) gives a PA reading on its own M+2 (2 spectra at 38.9), which
    # folds with it into the glycan's row at 42.7; one spacing below (a glycosylaminitol) is no such isotope, and its glycan's row there stays
    glycan = 'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
    mz = (composition_to_mass(get_comp(glycan), modification = 'PA') + 2 * PROTON_MASS) / 2
    row = lambda rt, n, ab, offset, end: {'m/z': mz, 'predictions': [(glycan, 0.9)], 'composition': get_comp(glycan), 'num_spectra': n, 'charge': 2, 'RT': rt,
                                          'rel_abundance': ab, 'top_fragments': [1865.8, 698.3], 'peak_d': {1865.8: 100.0, 698.3: 50.0}, 'annotation_score': 25.0,
                                          'evidence': 'side product' if offset else 'strong', 'adduct': None, 'top1_pred': glycan, 're_offset': offset, 'reducing_end': end}
    for offset, end, rows in [(-calculate_adduct_mass('H2'), 'glycosylamine', 1), (calculate_adduct_mass('NH3-O'), 'glycosylaminitol', 2)]:
        df = pd.DataFrame([row(42.7, 22, 3e6, 0.0, None), row(38.9, 2, 1e5, 0.0, None), row(39.0, 14, 2e6, offset, end)]).set_index('m/z')
        out, _ = finalise_predictions(df, False, 'positive', 'PA', None, 300, 1.0, glycan_class = 'N')
        assert sorted(out['num_spectra']) == ([38] if rows == 1 else [16, 22])


def test_in_source_fragment_of_either_antenna():
    # FA2G2 at a tenth of a triantennary sialylated glycan, at its RT: an in-source fragment whichever antenna the parent's structure carries the Neu5Ac on
    # (losing the sialylated antenna of its 3-arm leaves an isomer of FA2G2), while A2G2, two cleavages away (the antenna and the core Fuc), is not one
    fa2g2 = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
    a2g2 = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    for parent in ['Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
                   'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)[Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc']:
        df = pd.DataFrame({'top1_pred': [parent, fa2g2, a2g2], 'RT': [42.74, 42.76, 42.75], 'charge': [2, 1, 1], 'rel_abundance': [80.0, 8.0, 8.0]},
                          index = pd.Index([1282.0, 1865.8, 1719.7], name = 'm/z'))
        notes = flag_coeluting_substructures(df, 'N')['notes'].tolist()
        assert notes[1].startswith(f'Possible in-source fragment of {parent}') and 'in-source' not in notes[2]


def test_deuteroperacetylated_precursors():
    # A deuteroperacetylated glycan is weighed without its sulfates (lost in the source, an O-sulfate from a site it kept free of an acetyl) and explains a
    # precursor with none to all of its uronic acids as lactones (63.04 less each; a 2-O-sulfated iduronic acid closes none)
    assert abs(composition_to_mass({'HexA': 2, 'HexN': 2, 'S': 2}, sample_prep = 'deuteroperacetylated') - 1232.5651) < 1e-3
    assert abs(glycan_to_mass('GlcNS6S(a1-4)GlcA(b1-4)GlcNS(a1-4)GlcA', sample_prep = 'deuteroperacetylated') - 1187.5357) < 1e-3
    for glycan, tag, mz, states in (('GlcNAc(a1-4)GlcA(b1-4)GlcNAc(a1-4)GlcA', 185.087366, 1412.6221, 3), ('IdoA2S(a1-4)GlcNS6S(a1-4)IdoA2S(a1-4)GlcNS6S', None, 1053.4548, 1)):
        assert [bool(mass_check(mz - k * 63.039961, glycan, mode = 'positive', modification = None, sample_prep = 'deuteroperacetylated', mass_tag = tag,
                                mass_tolerance = 0.05)) for k in range(4)] == [k < states for k in range(4)]