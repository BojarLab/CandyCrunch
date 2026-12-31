import ast
import bisect
import contextvars
import copy
import gzip
import hashlib
import importlib.util
import inspect
import os
import random
import re
import pickle
import pathlib
import shutil
import sqlite3
import struct
import tempfile
import traceback
import zipfile
import zlib
from collections import Counter, defaultdict
from itertools import chain, combinations_with_replacement, groupby, islice, product
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
# df_glycan is read where it is used, as importing it loads it (1.2 s and 430 MB), which a process that only reads spectra or runs CandyCrumbs never needs
import glycowork.glycan_data.loader as glycan_loader
from glycowork.glycan_data.loader import stringify_dict, unwrap
from glycowork.motif.graph import subgraph_isomorphism, glycan_to_nxGraph, compare_glycans, graph_to_string, get_possible_topologies
from glycowork.motif.processing import enforce_class, canonicalize_iupac, get_class, is_composition
from glycowork.motif.annotate import get_molecular_properties
from glycowork.motif.tokenization import (composition_to_mass as glycowork_composition_to_mass, get_ion_mzs as glycowork_get_ion_mzs,
                                          glycan_to_composition, PROTON_MASS, HYDROGEN_MASS, ELECTRON_MASS,
                                          glycan_to_mass as glycowork_glycan_to_mass, modification_formula_dict, calculate_adduct_mass, get_formula,
                                          mz_to_composition, structure_to_basic, mass_dict as glycowork_mass_dict, SIALIC_KEYS,
                                          sialic_linkage_splits, resolve_sialic_linkages, _carboxyl_sites)
from candycrunch.inference import CandyCrunchCNN, load_weights, set_num_threads, transform_mz, transform_rt
from candycrunch.analysis import CandyCrumbs, PEPTIDE_ION_TYPES, DEUTERATED_PREPS, supporting_ions, run_jobs, deisotope_ms2, precursor_metals, is_metal_cut, ranked_peaks
from candycrunch.confidence import calibrated_confidence
# (rt_drift, acidic_count and ACIDIC_RESIDUES live in utils, which the app and the reports import without this module; scripts import them from here too)
from candycrunch.utils import read_mzml, read_mzxml, read_mzdata, read_mgf, read_raw_scan_table, read_raw_packet, read_masshunter, read_wiff, read_baf, read_tsf, read_waters, read_flex, read_t2d, read_spectrum_text, untimed_export, centroid_ion_trap, centroid_tof, centroid_maldi, mz_order, read_glycan_database, read_transition_list, run_labels, format_composition, rt_drift, acidic_count, write_excel, ACIDIC_RESIDUES, TIMS_MS1_PEAKS, TIMS_MS2_PEAKS

this_dir = os.path.dirname(__file__)
with open(os.path.join(this_dir, 'glycans.pkl'), 'rb') as f:
    glycans = pickle.load(f)
with open(os.path.join(this_dir, 'glytoucan_mapping.pkl'), 'rb') as f:
    glytoucan_mapping = pickle.load(f)
# The shipped model, CandyCrunch_CNN2 with these settings; its weights are stored as float16 (git's file size limit) and run as float32
sdict = os.path.join(this_dir, 'candycrunch.pt')
bin_num = 2048
temperature = 1.15
comp_vector_order = ['Ac', 'dHex', 'Hex', 'HexA', 'HexNAc', 'Kdn', 'Neu5Ac', 'Neu5Gc', 'P', 'Pen', 'S']
MODEL_KWARGS = {'hidden_dim': 1024, 'norm_type': 'layer', 'activation': 'leaky_relu', 'encoder_activation': 'leaky_relu', 'se': False, 'se_reduction': 8,
                'classifier_moe': True, 'classifier_num_experts': 10, 'classifier_top_k': 4, 'classifier_expert_hidden_dim': None, 'classifier_shared_expert': True}

# PyTorch and the default model are loaded at the first prediction: a process that only reads spectra or runs CandyCrumbs, such as each pool process
# run_jobs starts from a script importing this module, held them for nothing (about 3 s and 640 MB each). torch is None until tried, False without PyTorch
torch, device = None, 'cpu'


def _torch():
    """PyTorch, imported at its first use, with device the GPU if there is one; None without it (the built app ships without PyTorch and runs the model on
    ONNX Runtime, inference.py)"""
    global torch, device
    if torch is None:
        try:
            import torch as module
        except ImportError:
            module = False
        torch, device = module, ('cuda:0' if module and module.cuda.is_available() else 'cpu')
    return torch or None


def _gpu_build():
    """Whether the installed PyTorch is built for a GPU (CUDA and ROCm builds ship c10_cuda / c10_hip), told from its files without importing it"""
    spec = importlib.util.find_spec('torch')
    folder = os.path.join(spec.submodule_search_locations[0], 'lib') if spec and spec.submodule_search_locations else ''
    return os.path.isdir(folder) and any(f.startswith(('c10_cuda', 'libc10_cuda', 'c10_hip', 'libc10_hip')) for f in os.listdir(folder))


def _default_on_torch():
    """Whether the shipped model runs on PyTorch: with a GPU, or where onnxruntime is missing; a CPU-only PyTorch (PyPI's on Windows and macOS) can use no
    GPU, so it is not imported only to ask (seconds and hundreds of MB)"""
    onnx = importlib.util.find_spec('onnxruntime') is not None
    return (not onnx or _gpu_build()) and _torch() is not None and (device != 'cpu' or not onnx)


def _pool_threads(n, on_torch):
    """Initializer of a pool process: its threads for ONNX Runtime, and for PyTorch where the model runs on it"""
    set_num_threads(n)
    if on_torch:
        _torch().set_num_threads(n)


def default_model():
    """The shipped CandyCrunch model, made at its first use and then kept as the module's candycrunch: on PyTorch with a GPU; without one on ONNX Runtime,
    whose encoder runs 1.5x faster than PyTorch's on the CPU, and on PyTorch only where onnxruntime is missing (Intel Macs, which have no current wheel)"""
    global candycrunch
    if 'candycrunch' not in globals():
        if _default_on_torch():
            from candycrunch.model import CandyCrunch_CNN2
            model = CandyCrunch_CNN2(bin_num, num_classes = len(glycans), input_precursor_dim = len(comp_vector_order), **MODEL_KWARGS).to(device)
            model.load_state_dict({k.replace('module.', ''): v for k, v in torch.load(sdict, map_location = device, weights_only = True).items()})
            candycrunch = model.eval()
        else:
            candycrunch = CandyCrunchCNN(load_weights(sdict), top_k = MODEL_KWARGS['classifier_top_k'])
    return candycrunch


def __getattr__(name):
    # candycrunch.prediction.candycrunch, read from outside before the first prediction, makes the default model
    if name == 'candycrunch':
        return default_model()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


# Composition masses, kept across calls by the composition's monosaccharides and counts (with their types) in order, the order glycowork adds them up in,
# and the settings: a run weighs the same compositions many times over
_COMP_MASSES = {}
# What the ions of a deuteroperacetylated glycan weigh less than its molecule: every sulfate, which leaves in the source (its hydroxyl stays without acetyl, the
# nitrogen of an N-sulfate has its acetyl), and an acetic acid-d3 per uronic acid that closed a lactone in place of taking an acetyl
SULFATE_MASS, LACTONE_MASS = calculate_adduct_mass('SO3'), calculate_adduct_mass('C2HD3O2')


def composition_to_mass(comp, *args, **kwargs):
    """glycowork's composition_to_mass, kept across calls; a deuteroperacetylated composition weighs what its ions do, without its sulfates (SULFATE_MASS)"""
    try:
        key = (tuple((k, v, type(v)) for k, v in comp.items()), args, tuple(kwargs.items()))
        mass = _COMP_MASSES.get(key)
    except (AttributeError, TypeError):  # a composition string, or settings that cannot be a key: weighed as they come
        return glycowork_composition_to_mass(comp, *args, **kwargs)
    if mass is None:
        # (cleared when full, so a long session or batch does not grow it without end)
        if len(_COMP_MASSES) > 100000:
            _COMP_MASSES.clear()
        mass = _COMP_MASSES[key] = glycowork_composition_to_mass(comp, *args, **kwargs) - (comp.get('S', 0) * SULFATE_MASS if kwargs.get('sample_prep') == 'deuteroperacetylated' else 0)
    return mass


def glycan_to_mass(glycan, *args, **kwargs):
    """glycowork's glycan_to_mass; a deuteroperacetylated glycan weighs what its ions do, without its sulfates (SULFATE_MASS)"""
    return glycowork_glycan_to_mass(glycan, *args, **kwargs) - (glycan_to_composition(glycan).get('S', 0) * SULFATE_MASS if kwargs.get('sample_prep') == 'deuteroperacetylated' else 0)


_trapezoid = getattr(np, 'trapezoid', None) or np.trapz

NEGATIVE_ADDUCTS = ['Acetate', 'Formate', 'HCO3-']
# Trap setting for the PSI-MS instrument model and mass analyzer terms of an mzML instrument configuration, checked in this order: 'amazon' is every 3D
# (Paul) ion trap, whose spectra differ from those of linear traps (Bruker amaZon, HCT and esquire series, which msconvert also writes for amaZon runs
# with a linear trap analyzer, Agilent's Bruker-built 6300 series, and the 'quadrupole ion trap' analyzer)
ANALYZER_TRAPS = {'MS:1001542': 'amazon', 'MS:1001546': 'amazon', 'MS:1002300': 'amazon', 'MS:1002301': 'amazon', 'MS:1003466': 'amazon',
                  'MS:1001545': 'amazon', 'MS:1000697': 'amazon', 'MS:1000160': 'amazon', 'MS:1000161': 'amazon', 'MS:1000698': 'amazon',
                  'MS:1000699': 'amazon', 'MS:1000700': 'amazon', 'MS:1001533': 'amazon', 'MS:1000156': 'amazon', 'MS:1000157': 'amazon',
                  'MS:1003461': 'amazon', 'MS:1000473': 'amazon', 'MS:1000474': 'amazon', 'MS:1000475': 'amazon', 'MS:1000476': 'amazon',
                  'MS:1000484': 'orbitrap', 'MS:1000079': 'orbitrap', 'MS:1000078': 'linear', 'MS:1000083': 'linear',
                  'MS:1000082': 'amazon', 'MS:1000264': 'linear', 'MS:1000084': 'other', 'MS:1000126': 'other'}
# Time-of-flight analyzers (Q-TOF, IT-TOF); msconvert writes Waters instruments as the generic Waters model without analyzers, and the Waters instruments
# acquiring MS/MS with survey scans are Q-TOFs
TOF_TERMS = {'MS:1000084', 'MS:1000126'}
# The same for the msModel and msMassAnalyzer names of an mzXML msInstrument (lower-case), checked in this order; msconvert names only the first
# analyzer of a (Q) Exactive (quadrupole) and writes no filter lines, so its model stands for the orbitrap
MZXML_ANALYZER_TRAPS = {'amazon': 'amazon', 'hct': 'amazon', 'esquire': 'amazon', 'xct': 'amazon', 'msd trap': 'amazon', 'quadrupole ion trap': 'amazon',
                        'orbitrap': 'orbitrap', 'exactive': 'orbitrap', 'fourier transform': 'orbitrap', 'ft-icr': 'orbitrap', 'ion trap': 'linear',
                        'time-of-flight': 'other', 'tof': 'other'}
# The same for the analyzer types of an mzData file (its terms' names and values in lower-case letters only, e.g., quadrupoletimeofflight), in this order
MZDATA_ANALYZER_TRAPS = {'orbitrap': 'orbitrap', 'fouriertransform': 'orbitrap', 'cyclotron': 'orbitrap', 'timeofflight': 'other', 'tof': 'other',
                         'quadrupoleiontrap': 'amazon', 'paul': 'amazon', 'trap': 'linear'}
# glycowork's masses with those of Ca2+ and Mg2+, which reached it in 1.13.0; get_ion_mzs below gives their ions, as glycowork's reads every adduct as singly charged
# before (not added to glycowork's own table, where its function would take them for that). Both go once the floor gets there
mass_dict = {'Ca2+': 39.961494, 'Mg2+': 23.983945} | glycowork_mass_dict
POSITIVE_ADDUCTS = ['Na+', 'K+', 'NH4+']
# Divalent cations and the usual one of their nominal mass: [M+Ca]2+ lies 4.5 mDa below [M+K+H]2+, and [M+Mg]2+ 6.3 mDa below [M+Na+H]2+, which only accurate
# survey scans tell apart (RUN_CENTER); in orbitrap runs the ion there is calcium's far more often than potassium's
DIVALENT_ADDUCTS = {'Ca2+': 'K+', 'Mg2+': 'Na+'}
# What the spectra readers (.raw, mzML, mzXML, timsTOF and ion trap .d) record of each MS2 spectrum besides what the pipeline uses (for training data and
# audits, kept in .cc files), each as far as its files hold it (else None): its analyzer (as the trap setting names it, 'tof' for time-of-flight),
# polarity ('+'/'-'), collision energy, isolation width, the lower end of its scan range (an ion trap's low-mass cutoff) and how far refinement from
# the survey scans moved its precursor (header m/z less m/z). Constant columns and the
# mostly zero shift cost a .cc next to nothing; the scan range's upper end (+0.07%) and the header m/z itself (+0.15%) were left out
SPECTRUM_DETAILS = ['analyzer', 'polarity', 'collision_energy', 'isolation_width', 'scan_low', 'header_shift']
MZ_REF = 1600  # reference m/z used internally to turn the user's single ppm tolerance into the flat-Da window for binning/fragments; corresponds to ~0.5 Da at 300ppm
ISOTOPE_SPACING = 1.003355  # 13C - 12C
# Whether Python's sum adds floats with compensation (from 3.12), which numpy versions of it have to follow to be bitwise identical
COMPENSATED_SUM = sum([1e16, 1.0, -1e16]) == 1.0
# Label mass a reducing-end modification adds (H2 for reduction, label minus O for reductive amination)
modification_mass_dict = {k: calculate_adduct_mass(v) for k, v in modification_formula_dict.items()}
# The mass_tag CandyCrumbs takes for a modification: on a derivatized glycan the label plus what glycowork derivatizes at that reducing end beyond the one group of a
# free end that CandyCrumbs counts (a ring opening's C5-OH, a label's own acid and amides; one fewer for a benzyl glycoside, which keeps its ring), so reducing-end
# fragments weigh what composition_to_mass gives the precursor; an alditol (reduced) CandyCrumbs knows by its 2 H and derivatizes itself
crumbs_mass_dict = {(k, prep): v if prep == 'underivatized' or k == 'reduced' else composition_to_mass({}, sample_prep = prep, modification = k) - composition_to_mass({}, sample_prep = prep)
                    for k, v in modification_mass_dict.items() for prep in ('underivatized', 'permethylated', 'deuteropermethylated', 'peracetylated')}
# (a deuteroperacetylated glycan holds a deuterated acetyl wherever a peracetylated one holds an acetyl: three deuterium for three hydrogen in each)
crumbs_mass_dict |= {(k, 'deuteroperacetylated'): crumbs_mass_dict[(k, 'peracetylated')] + round((crumbs_mass_dict[(k, 'peracetylated')] - v) / calculate_adduct_mass('C2H2O')) * calculate_adduct_mass('D3-H3')
                     for k, v in modification_mass_dict.items()}
# Natural abundances of each element's isotopes at +0, +1, +2, ... Da, for the share of a glycan's molecules within the integrated isotope peaks
ISOTOPE_ABUNDANCES = {'C': [0.9893, 0.0107], 'H': [0.999885, 0.000115], 'N': [0.99636, 0.00364], 'O': [0.99757, 0.00038, 0.00205],
                      'S': [0.9499, 0.0075, 0.0425, 0, 0.0001], 'P': [1.0]}
# extract_xic_areas' elemental formula of each structure (None without one) and isotope share of each (glycan, sample_prep, isotopes): every file of a
# batch, and every call within a run, weighs the same glycans
_FORMULAS, _ISOTOPE_SHARES = {}, {}


# The ions that carry the charge of the run's precursors in place of protons, from wrap_inference's / wrap_inference_batch's adducts (e.g., Li+ with lithium
# salts in the mobile phase); the steps they run take their adducts from get_adduct_list
RUN_ADDUCTS = contextvars.ContextVar('RUN_ADDUCTS', default = ())
# The anion of the run's mobile phase, from wrap_inference's / wrap_inference_batch's run_anion
RUN_ANION = contextvars.ContextVar('RUN_ANION', default = None)
# The ppm error a run with accurate survey scans reads its precursors with (its calibration), None for a run without: with it, the divalent cations are read too
RUN_CENTER = contextvars.ContextVar('RUN_CENTER', default = None)
# How far (Da) a TOF/TOF instrument reads the precursor it selects off its glycan: within the 0.48 Da of other survey scans, 9 of 157 MALDI spectra of known
# glycans did not have their composition among the candidates, within 0.7 Da all did, and no more wrong ones scored best
TOF_TOF_TOLERANCE = 0.7


def get_adduct_list(mode, adducts = None):
    # The run's own charge carriers first, then a known mobile phase's anion, then the mode's usual adducts
    usual = [*([RUN_ANION.get()] if RUN_ANION.get() else []), *NEGATIVE_ADDUCTS] if mode == 'negative' else [*POSITIVE_ADDUCTS, *(DIVALENT_ADDUCTS if RUN_CENTER.get() is not None else [])]
    return list(dict.fromkeys([*(RUN_ADDUCTS.get() if adducts is None else adducts), *usual]))


def carrier_mass(adduct):
    # what an adduct adds to its ion of charge z beside z - 1 protons (999: not in glycowork's adduct table); a divalent cation takes the place of two, [M+Ca+H]3+
    return mass_dict.get(adduct, 999) - (PROTON_MASS if adduct.endswith('2+') else 0)


def get_ion_mzs(mass, max_charge = -2, adducts = None, min_mass = None):
    """glycowork's get_ion_mzs, with the ions of divalent cations also before glycowork 1.13.0"""
    adducts = [adducts] if isinstance(adducts, str) else adducts or []
    ions = glycowork_get_ion_mzs(mass, max_charge = max_charge, adducts = [a for a in adducts if not a.endswith('2+')], min_mass = min_mass)
    for adduct in [a for a in adducts if a.endswith('2+')]:
        # A divalent cation takes the place of two protons ([M+Ca-H]+, [M+Ca]2+, [M+Ca+H]3+): its ions are the protonated ones of a mass heavier by the difference
        shift = mass_dict[adduct] - 2 * PROTON_MASS
        heavier = glycowork_get_ion_mzs(np.asarray(mass) + shift, max_charge = max_charge, min_mass = {z: m + shift for z, m in (min_mass or {}).items()})
        for z, (ion, mz) in enumerate(heavier.items(), 1):
            protons = re.sub('(?<=[+-])1H', 'H', f'{(z if max_charge > 0 else -z) - 2:+d}H').replace('+0H', '')
            ions[f"[M+{adduct[:-2]}{protons}]{ion.rsplit(']', 1)[1]}"] = mz
    return ions


def unactivated(filter_string):
    # Some Thermo methods acquire dependent zoom scans as MS/MS events without activation (e.g., 899.40@cid0.00): the isolated precursor's isotopes, no
    # fragments
    stage = re.findall(r'([\d.]+)((?:@[a-z]+[\d.]+)+)', filter_string or '')
    return bool(stage) and not any(float(e) for e in re.findall(r'@[a-z]+([\d.]+)', stage[-1][1]))


# The averagine envelope of averaged_precursor_mz per carbon count
_AVERAGINE = {}


def averaged_precursor_mz(ms1, rt, mz, charge, averaged = 6, isotope_spacing = ISOTOPE_SPACING):
    """the monoisotopic m/z of a peptide-like precursor from its survey scans, after Monocle (Rad et al. 2021): the scans around it summed, the offset of -3 to +1 isotope steps whose
    envelope best fits a peptide averagine (5% better than the lighter offsets before it), and the intensity-weighted m/z there\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | rt (float): retention time of the precursor
    | mz (float): its m/z as the instrument reported it
    | charge (int): its charge
    | averaged (int): survey scans summed on either side; default:6
    | isotope_spacing (float): spacing of the isotopes; default:ISOTOPE_SPACING\n
    | Returns:
    | :-
    | Returns the refined m/z
    """
    rts, mzs, ints, offsets = ms1
    center = max(int(np.searchsorted(rts, rt)) - 1, 0)
    steps = np.arange(-4, 8)
    # every isotope step's window in a scan at once
    targets = mz + steps * isotope_spacing / charge
    lows, highs = targets * (1 - 1e-5), targets * (1 + 1e-5)
    total, weighted = np.zeros(len(steps)), np.zeros(len(steps))
    for scan in range(max(center - averaged, 0), min(center + averaged + 1, len(rts))):
        scan_mz, scan_int = mzs[offsets[scan]:offsets[scan + 1]], ints[offsets[scan]:offsets[scan + 1]]
        lo, hi = np.searchsorted(scan_mz, lows), np.searchsorted(scan_mz, highs, side = 'right')
        for j in np.flatnonzero(hi > lo):
            k = lo[j] + int(np.argmax(scan_int[lo[j]:hi[j]]))
            total[j] += scan_int[k]
            weighted[j] += scan_mz[k] * scan_int[k]
    # the averagine envelope of a precursor this heavy, kept per carbon count, as scipy's binom.pmf costs as much as the rest of the call
    carbons = int((mz - PROTON_MASS) * charge / 111 * 5.1)
    if carbons not in _AVERAGINE:
        from scipy.stats import binom
        _AVERAGINE[carbons] = np.concatenate([[0.0], binom.pmf(np.arange(6), carbons, 0.011)])
    expected = _AVERAGINE[carbons]
    best, offset = -1.0, 0
    for step in (-3, -2, -1, 0, 1):
        j = step + 4
        observed = np.concatenate([[total[j - 1]], total[j:j + 6]])
        if observed.sum() > 0:
            fit = float(observed.dot(expected) / (np.linalg.norm(observed) * np.linalg.norm(expected)))
            if fit > best * 1.05:
                best, offset = fit, step
    j = offset + 4
    return weighted[j] / total[j] if total[j] > 0 else mz + offset * isotope_spacing / charge


def refine_precursor_mz(ms1, mzs, rts, scans, refine, mz_tolerance = 0.3, isotope_tolerance = 0.25, min_explained = 0.7, charges = None, isolation_mz = False,
                        max_lighter = None, walk_charges = (1, 2), survey_scans = 0, charge_from_walk = False):
    """moves precursor m/z values the instrument never refined onto the monoisotopic centroid of their survey scan\n
   | Arguments:
   | :-
   | ms1 (tuple): flat MS1 store (rts, mzs, intensities, offsets), as built by process_mzML_stack
   | mzs (list): precursor m/z values from the MS2 headers
   | rts (list): retention time of each MS2 spectrum
   | scans (list): index of the survey (MS1) scan preceding each MS2 spectrum, -1 if there was none
   | refine (list): whether to refine each precursor m/z; True where the header has no charge state, as the instrument then never determined the monoisotopic peak
   | mz_tolerance (float): maximum distance between the trigger m/z and a survey-scan centroid; default:0.3
   | isotope_tolerance (float): tolerance for locating lighter isotope peaks; default:0.25
   | min_explained (float): share of a peak's intensity that the isotope envelope of a lighter peak has to explain for the peak to count as its isotope; default:0.7
   | charges (list): header charge state of each spectrum (None if undetermined); with isolation_mz its isotope spacing alone is walked, else the header m/z is the
   |                 instrument's own monoisotopic pick, which only moves one isotope spacing down if the survey scan shows it was the 13C peak; default:None (the
   |                 spacings of walk_charges)
   | isolation_mz (bool): whether the header m/z is the isolation window center (Bruker) instead of a peak; the strongest centroid within mz_tolerance is then
   |                      the trigger (with a TOF tolerance, Bruker's timsTOF monoisotopic pick itself), and no spectrum is dropped, as every isolation window
   |                      holds the whole envelope; default:False
   | max_lighter (float): a lighter peak only counts as the monoisotopic peak if it is at most this many times as intense as the trigger peak; default:None (any)
   | walk_charges (tuple): the charges whose isotope spacings a precursor without a charge state walks, in this order; default:(1, 2)
   | survey_scans (int): with header charges and not isolation_mz, the survey scans on either side of the trigger scan read as it is, which must
   |                     agree on a walk by half their trigger signal; default:0 (the trigger scan alone)
   | charge_from_walk (bool): whether a precursor without a charge state takes the charge (2 or more) whose isotope spacing it walked down, written into
   |                          charges; default:False\n
   | Returns:
   | :-
   | (1) a list of refined precursor m/z values
   | (2) a boolean array marking spectra triggered on an isotope peak whose monoisotopic precursor was fragmented itself within a minute
   """
    ms1_rts, ms1_mzs, ms1_ints, ms1_offsets = ms1
    out, walked = list(mzs), [False] * len(mzs)
    # Isotope envelope relative to the monoisotopic peak, for an average glycan of a given neutral mass (elemental composition per Da of a
    # complex glycan); cached per 10 Da
    props = get_molecular_properties(['Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'])
    per_da = {el: int(n or 1) / props['exact_mass'].iloc[0] for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', props['molecular_formula'].iloc[0])}
    envelopes = {}
    def envelope(mass):
        if int(mass // 10) not in envelopes:
            dist = np.array([1.0])
            for el, per in per_da.items():
                for _ in range(round(per * (mass // 10) * 10)):
                    dist = np.convolve(dist, ISOTOPE_ABUNDANCES.get(el, [1.0]))[:4]
            envelopes[int(mass // 10)] = dist / dist[0]
        return envelopes[int(mass // 10)]
    for i, (mz, s, r) in enumerate(zip(mzs, scans, refine)):
        if not r or s < 0:
            continue
        scan_mzs, scan_ints = ms1_mzs[ms1_offsets[s]:ms1_offsets[s + 1]], ms1_ints[ms1_offsets[s]:ms1_offsets[s + 1]]
        near = np.where(np.abs(scan_mzs - mz) <= mz_tolerance)[0]
        if not len(near):
            continue
        if charges is not None and charges[i] and not isolation_mz:
            # A Thermo ion trap's own monoisotopic pick of a multiply charged precursor is often its 13C peak: the survey scan then merges the
            # monoisotopic and 13C peaks into one centroid below the header m/z, or resolves the monoisotopic peak one isotope spacing below it
            c = near[np.argmax(scan_ints[near])]
            lighter = np.where((np.abs(scan_mzs - (mz - ISOTOPE_SPACING / charges[i])) <= 0.2) & (np.arange(len(scan_mzs)) != c))[0]
            # A weak survey scan holds noise centroids and other ions at a quarter of the trigger peak one spacing below it by chance (walks of [M-2H]2-
            # N-glycans onto peaks 26-49% of them in single scans, absent from the scans around), so with survey_scans each scan around the trigger is read as
            # the trigger scan is (the strongest centroid within mz_tolerance of the header 0.15 below it, or a peak within 0.2 of one spacing below the
            # header at a quarter of that centroid), and the precursor walks if the scans that read so hold at least half of their summed trigger signal
            votes = total = 0.0
            for t in (range(max(s - survey_scans, 0), min(s + survey_scans + 1, len(ms1_rts))) if survey_scans else [s]):
                t_mzs, t_ints = ms1_mzs[ms1_offsets[t]:ms1_offsets[t + 1]], ms1_ints[ms1_offsets[t]:ms1_offsets[t + 1]]
                w = np.flatnonzero(np.abs(t_mzs - mz) <= mz_tolerance)
                if len(w):
                    top = w[np.argmax(t_ints[w])]
                    low = np.flatnonzero((np.abs(t_mzs - (mz - ISOTOPE_SPACING / charges[i])) <= 0.2) & (np.arange(len(t_mzs)) != top))
                    total += float(t_ints[top])
                    votes += float(t_ints[top]) if t_mzs[top] - mz <= -0.15 or (len(low) and t_ints[low].max() >= 0.25 * t_ints[top]) else 0.0
            if (scan_mzs[c] - mz <= -0.15 or (len(lighter) and scan_ints[lighter].max() >= 0.25 * scan_ints[c])) and votes >= total / 2:
                out[i], walked[i] = mz - ISOTOPE_SPACING / charges[i], True
            continue
        # Bruker isolation window centers sit up to 0.5 m/z above the monoisotopic peak, so the nearest centroid there was often a noise shoulder
        k = near[np.argmax(scan_ints[near])] if isolation_mz else np.argmin(np.abs(scan_mzs - mz))
        mono = k
        # DDA often triggers on a heavier isotope once the monoisotopic peak is excluded, so step down to the lightest peak (at the spacing of the
        # header charge, else of walk_charges in turn) whose isotope envelope explains this peak, unless that peak itself is explained as an isotope of an even lighter one
        for z in ((charges[i],) if charges is not None and charges[i] else walk_charges):
            chain = [k]
            for j in range(1, 4):
                near = np.where(np.abs(scan_mzs - (scan_mzs[k] - j * ISOTOPE_SPACING / z)) <= isotope_tolerance)[0]
                if not len(near):
                    break
                chain.append(near[np.argmax(scan_ints[near])])
            for j in range(len(chain) - 1, 0, -1):
                below = np.where(np.abs(scan_mzs - (scan_mzs[chain[j]] - ISOTOPE_SPACING / z)) <= isotope_tolerance)[0]
                below = below[np.argmax(scan_ints[below])] if len(below) else None
                if (scan_ints[chain[j]] * envelope(scan_mzs[chain[j]] * z)[j] >= min_explained * scan_ints[k] and (max_lighter is None or scan_ints[chain[j]] <= max_lighter * scan_ints[k]) and
                        (below is None or scan_ints[below] * envelope(scan_mzs[below] * z)[1] < min_explained * scan_ints[chain[j]])):
                    mono = chain[j]
                    break
            if mono != k:
                break
        walked[i] = mono != k
        # On TOF tolerances a walk at the spacing of z >= 2 is that envelope's charge, which a charge-less spectrum otherwise lacks (as the apex of its
        # ion's cluster it left the cluster without the charge its other spectra carry, and the cluster was lost)
        if charge_from_walk and walked[i] and z > 1 and not charges[i]:
            charges[i] = z
        # Ion-trap centroids jitter between scans, so average the monoisotopic centroid over the neighboring survey scans, within the isotope tolerance (an
        # orbitrap or TOF neighbor's nearest centroid up to 0.2 away is often another ion: walked glycopeptide precursors moved by up to 120 ppm)
        pos, wts = [], []
        for t in range(max(s - 1, 0), min(s + 2, len(ms1_rts))):
            t_mzs, t_ints = ms1_mzs[ms1_offsets[t]:ms1_offsets[t + 1]], ms1_ints[ms1_offsets[t]:ms1_offsets[t + 1]]
            dist = np.abs(t_mzs - scan_mzs[mono])
            if len(t_mzs) and dist.min() <= min(0.2, isotope_tolerance):
                c = dist.argmin()
                pos.append(t_mzs[c])
                wts.append(t_ints[c])
        out[i] = float(np.average(pos, weights = wts)) if sum(wts) > 0 else float(scan_mzs[mono])
    # An isotope-triggered MS2 repeats its monoisotopic precursor's fragmentation with partly 13C-shifted fragments; if that precursor was
    # fragmented itself within a minute, the isotope spectrum only blurs the cluster (and can become its apex), so it is dropped
    out_arr, walked, rts = np.array(out), np.array(walked), np.asarray(rts, dtype = float)
    drop = np.array([w and not isolation_mz and bool(np.any(~walked & (np.abs(out_arr - m) < mz_tolerance) & (np.abs(rts - rt) <= 1.0))) for m, rt, w in
                     zip(out_arr, rts, walked)], dtype = bool)
    return out, drop


def refine_tof_precursors(ms1, mzs, rts, scans, charges):
    """precursor m/z and intensities of timsTOF spectra (.d folders and their mzML), from their TOF survey frames\n
   | Arguments:
   | :-
   | ms1 (tuple): flat MS1 store (rts, mzs, intensities, offsets), as built by process_mzML_stack
   | mzs (list): precursor m/z values (Bruker's monoisotopic m/z where it has a charge state)
   | rts (list): retention time of each MS2 spectrum
   | scans (list): index of each MS2 spectrum's survey frame, -1 if there was none
   | charges (list): Bruker's charge state of each precursor (None if undetermined); one walked down its isotopes without one takes the walk's charge\n
   | Returns:
   | :-
   | (1) a list of precursor m/z values
   | (2) a boolean array marking spectra triggered on an isotope peak whose monoisotopic precursor was fragmented itself within a minute
   | (3) a list of precursor intensities
   """
    # Bruker's monoisotopic m/z is a 13C peak for about one precursor in eight, one to three spacings too high, which the survey frame shows as a lighter
    # peak whose isotope envelope explains it: the walk of refine_precursor_mz at the header charge with TOF tolerances (as for Bruker HCT headers, as the
    # 3-4 Da PASEF isolation window holds the whole envelope, so no spectrum is dropped), and every other precursor keeps Bruker's m/z
    refined, drop = refine_precursor_mz(ms1, mzs, rts, scans, [True] * len(mzs), mz_tolerance = 0.02, isotope_tolerance = 0.02, charges = charges,
                                        isolation_mz = True, walk_charges = (1, 2, 3), charge_from_walk = True)
    out = [r if not z or abs(r - m) > ISOTOPE_SPACING / z / 2 else m for r, m, z in zip(refined, mzs, charges)]
    # The intensity is the precursor's isotope envelope (M to M+3, within 20 ppm) in its survey frame: Bruker's per-precursor intensity belongs to one
    # ion mobility feature, so precursors of one peak picked at different mobilities from one frame differ up to 20-fold, which split chromatographic peaks
    intensities = []
    for k, (mz, z, s) in enumerate(zip(out, charges, scans)):
        scan_mzs, scan_ints = ms1[1][ms1[3][s]:ms1[3][s + 1]], ms1[2][ms1[3][s]:ms1[3][s + 1]]
        if s < 0:
            intensities.append(np.nan)
        elif z:
            # Bruker's m/z is that of one ion mobility feature (robust SD 2.4 ppm against the compositions of the timsTOF serum ground truth), the survey
            # frame's centroid, summed over mobility, that of the whole precursor (1.6 ppm), as finalise_predictions' accurate-MS1 window expects
            near = np.flatnonzero(np.abs(scan_mzs - mz) <= 2e-5 * mz)
            if len(near):
                out[k] = mz = float(scan_mzs[near[np.argmax(scan_ints[near])]])
            targets = mz + np.arange(4) * ISOTOPE_SPACING / z
            lo, hi = np.searchsorted(scan_mzs, targets * (1 - 2e-5)), np.searchsorted(scan_mzs, targets * (1 + 2e-5))
            intensities.append(float(sum(scan_ints[a:b].sum() for a, b in zip(lo, hi))))
        else:
            intensities.append(float(scan_ints[(scan_mzs >= mz - 1.5) & (scan_mzs < mz + 1.5)].sum()))
    return out, drop, intensities


def process_mzML_stack(filepath, num_peaks = 1000,
                       ms_level = 2, intensity = False, extract_ms1 = False, tof_peaks = TIMS_MS2_PEAKS):
    """function extracting all MS/MS spectra from .mzML file\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the .mzML file
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | tof_peaks (int or None): the most intense centroids an MS2 spectrum of a TOF instrument keeps, most intense first (None: up to num_peaks); default:TIMS_MS2_PEAKS
   | ms_level (int): which MS^n level to extract; default:2
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra with m/z, peak dictionary, retention time, charge, intensity if True, scan (the scan= number of the native
   | spectrum ID, else the whole ID), and activation ('CID', 'HCD', 'ETD', 'ECD', 'EThcD', 'ETciD', the fragmentation_method values of CandyCrumbs,
   | with EAD as 'ECD' for its c/z ions; None if not stated), the SPECTRUM_DETAILS, and, if the file has MS3 spectra, ms3 (a list of (MS3 precursor m/z,
   | peak dictionary) tuples per MS2 spectrum); attrs detected_mode, detected_trap (MS2 analyzer), and detected_ms1_trap (survey scan analyzer)
   """
    highest_i_dict = {}
    rts, intensities, mzs, charges, scans, activations, details = [], [], [], [], [], [], []
    detected_mode, detected_trap, detected_ms1_trap = None, None, None
    ms1_rts, ms1_mzs, ms1_ints, ms1_scans, refine, thermo = [], [], [], [], [], []
    ms3s, row_of, tims = [], {}, False
    # Survey scans are centroided too: precursor refinement and XIC quantification work on centroids, and profile points of msconvert files (zero
    # intensities included) crashed the refinement or walked it along a peak's flank
    for spectrum in read_mzml(filepath, centroid_levels = (1, ms_level, ms_level + 1)):
        # The file's own namespace (none, or mzML 1.0's, in files of other writers): with mzML 1.1's taken for granted, such files lost their ion mode,
        # analyzer and charge states without a word
        ns = spectrum['element'].tag[:-len('spectrum')]
        if spectrum['rt'] is None and spectrum['ms_level'] in (1, ms_level):
            raise ValueError(f"{os.path.basename(filepath)} has no scan start time for spectrum {spectrum['element'].get('id', '')}; "
                             f"CandyCrunch needs retention times")
        if spectrum['ms_level'] == ms_level + 1 and spectrum['precursor'] and mzs:
            # An MS3 spectrum fragments one fragment of an MS2 spectrum; its precursors are listed latest stage first, each referencing its
            # parent scan by native ID (else, as in old converters, it belongs to the latest MS2 spectrum)
            ref = next(spectrum['element'].iter(f'{ns}precursor')).get('spectrumRef')
            row = row_of.get(ref, len(mzs) - 1 if ref is None else None)
            peaks = spectrum['peaks']
            if row is not None and len(peaks):
                ms3s[row].append((spectrum['precursor']['mz'], dict(sorted(((float(m), float(i)) for m, i in peaks[peaks[:, 1].argsort(kind = 'stable')][-num_peaks:]),
                                                                           key = lambda x: x[1], reverse = True))))
        if spectrum['ms_level'] == 1:
            # The survey scan analyzer sets how far the precursor m/z can be trusted (an orbitrap MS1 pins the composition by accurate mass); the
            # Thermo filter string names it, else the analyzer of the scan's instrument configuration
            if detected_ms1_trap is None:
                filt = next((cv.get('value', '') for cv in spectrum['element'].iter(f'{ns}cvParam') if cv.get('accession') == 'MS:1000512'), '')
                detected_ms1_trap = {'ITMS': 'linear', 'FTMS': 'orbitrap'}.get(filt[:4]) or ('tof' if spectrum['ion_mobility'] or spectrum['instrument'] & TOF_TERMS else
                                                                                       next((t for a, t in ANALYZER_TRAPS.items() if a in spectrum['instrument']), None))
                tims = spectrum['ion_mobility']
            # Waters runs interleave their lockmass function (the last one) with the survey scans (function 1), and msconvert writes its reference scans as
            # MS1 spectra, which then gave the MS2 spectra after them their survey scan
            if (waters := re.search(r'\bfunction=(\d+)', spectrum['element'].get('id', ''))) and waters.group(1) != '1':
                continue
            peaks_raw = spectrum['peaks']
            if len(peaks_raw) > 0:
                ms1_rts.append(spectrum['rt'])
                # (sorted by m/z, which mzML does not require and the survey scans' readers bisect)
                peaks_raw = peaks_raw[np.argsort(peaks_raw[:, 0], kind = 'stable')]
                # float32 halves the memory of MS1 data and still resolves ~0.2 mDa at m/z 2000
                ms1_mzs.append(peaks_raw[:, 0].astype(np.float32))
                ms1_ints.append(peaks_raw[:, 1].astype(np.float32))
        if spectrum['ms_level'] == ms_level:
            if detected_mode is None or detected_trap is None:
                for cv in spectrum['element'].iter(f'{ns}cvParam'):
                    acc = cv.get('accession', '')
                    if acc == 'MS:1000129':
                        detected_mode = 'negative'
                    elif acc == 'MS:1000130':
                        detected_mode = 'positive'
                    elif acc == 'MS:1000512':
                        filt = cv.get('value', '')
                        if filt.startswith('ITMS'):
                            detected_trap = 'linear'
                        elif filt.startswith('FTMS'):
                            detected_trap = 'orbitrap'
                # Without a Thermo filter string, the analyzer (or Bruker amaZon model) of the scan's instrument configuration; analyzer terms are
                # never params of the spectrum itself
                if detected_trap is None:
                    detected_trap = next((t for a, t in ANALYZER_TRAPS.items() if a in spectrum['instrument']), None)
            peaks = spectrum['peaks']
            tof = spectrum['ion_mobility'] or bool(spectrum['instrument'] & TOF_TERMS)
            if tof and spectrum['precursor']:
                # As in process_tdf_stack: the unfragmented precursor envelope of a beam-type CID spectrum (PASEF or any other Q-TOF) is not a fragment
                window = {cv.get('accession'): float(cv.get('value')) for cv in spectrum['element'].iter(f'{ns}cvParam')
                          if cv.get('accession') in ('MS:1000827', 'MS:1000828', 'MS:1000829')}
                iso_mz, charge = window.get('MS:1000827', spectrum['precursor']['mz']), spectrum['precursor'].get('charge')
                upper = max(iso_mz + window.get('MS:1000829', 0), spectrum['precursor']['mz'] + 6 * ISOTOPE_SPACING / abs(charge) + 0.05 if charge else 0)
                peaks = peaks[(peaks[:, 0] < iso_mz - window.get('MS:1000828', 0)) | (peaks[:, 0] > upper)]
            # dict(zip()) over the two columns is the same dict as dict() over the rows, without a row view per peak (~2.5x faster)
            # TOF MS2 spectra hold hundreds to thousands of centroids, mostly single ions, against the 10-50 peaks of the ion trap spectra the model was
            # trained on; their 100 most intense peaks gave more glycans, with fewer false ones, on timsTOF data (TIMS_MS2_PEAKS, the default tof_peaks). They
            # are kept most intense first, as every TOF reader keeps them, so that the first tof_peaks of a .cc holding more are the reader's
            ordered = peaks[peaks[:, 1].argsort(kind = 'stable')]
            mz_i_dict = dict(zip(*(ordered[-min(num_peaks, tof_peaks or num_peaks):][::-1] if tof else ordered[-num_peaks:]).T))
            if mz_i_dict:
                if not spectrum['precursor'] or unactivated(next((cv.get('value', '') for cv in spectrum['element'].iter(f'{ns}cvParam')
                                                                   if cv.get('accession') == 'MS:1000512'), '')):
                    continue
                # The native ID keys the spectra, as scan numbers are not unique for non-Thermo native IDs (SCIEX cycle=1 experiment=2 and
                # cycle=2 experiment=2 both give 2)
                native_id = spectrum['element'].get('id', '')
                key = f"{native_id}_{len(mzs)}_{spectrum['precursor']['mz']}"
                highest_i_dict[key] = mz_i_dict
                row_of[native_id] = len(mzs)
                ms3s.append([])
                mzs.append(float(key.split('_')[-1]))
                rts.append(spectrum['rt'])
                # Search engines identify glycopeptide spectra by scan number, and HCD and EThcD scans of one precursor alternate in
                # glycoproteomics runs; the scan= number of the native ID, else the native ID itself
                scans.append(int(m.group(1)) if (m := re.search(r'\bscan=(\d+)', native_id)) else native_id)
                # EThcD/ETciD are written as their own terms or as ETD plus a (supplemental) beam-type or resonance collisional activation
                params = {cv.get('accession', ''): cv.get('value') for cv in spectrum['element'].iter(f'{ns}cvParam')}
                terms = set(params)
                etd, hcd, cid = 'MS:1000598' in terms, {'MS:1000422', 'MS:1002481', 'MS:1002678'}, {'MS:1000133', 'MS:1000433', 'MS:1002679'}
                activations.append('EThcD' if 'MS:1002631' in terms or (etd and terms & hcd) else
                                   'ETciD' if 'MS:1003182' in terms or (etd and terms & cid) else 'ETD' if etd else
                                   'ECD' if terms & {'MS:1000250', 'MS:1003294'} else 'HCD' if terms & hcd else 'CID' if terms & cid else None)
                # SPECTRUM_DETAILS: analyzer by filter string or instrument configuration, collision energy, isolation window offsets, scan window lower limit;
                # header_shift holds the header m/z until refinement
                number = lambda *accessions: sum(float(params[a]) for a in accessions) if all(params.get(a) for a in accessions) else None
                details.append(({'ITMS': 'linear', 'FTMS': 'orbitrap'}.get((params.get('MS:1000512') or '')[:4]) or ('tof' if tof else next(
                    (t for a, t in ANALYZER_TRAPS.items() if a in spectrum['instrument']), None)), '-' if 'MS:1000129' in terms else '+' if 'MS:1000130' in terms else None,
                                number('MS:1000045'), number('MS:1000828', 'MS:1000829'), number('MS:1000501'), mzs[-1]))
                raw_charge = spectrum['precursor'].get('charge', None)
                # Some vendor software defaults to charge=1 when undetermined, but Thermo files (filter string) only carry a charge state the
                # instrument determined from resolved isotopes (orbitrap survey or zoom scans), so their charge 1 is kept, as is the one of timsTOF
                # files (Bruker only writes a charge with a monoisotopic m/z it determined from the TOF survey frame)
                if raw_charge is not None and (not int(raw_charge) or abs(int(raw_charge)) == 1 and 'MS:1000512' not in terms and not spectrum['ion_mobility']):
                    raw_charge = None
                # Without a determined charge state the instrument never determined the monoisotopic peak (Bruker's charge 1 precursors are the
                # isolation m/z, e.g., 384.39 for the T antigen at 384.16), so its trigger m/z gets refined from MS1
                ms1_scans.append(len(ms1_rts) - 1)
                refine.append(raw_charge is None)
                charges.append(abs(int(raw_charge)) if raw_charge is not None else None)
                thermo.append('MS:1000512' in terms)
                if intensity:
                    inty = spectrum['precursor'].get('i', np.nan)
                    # Files without precursor intensities (Bruker) get the summed centroids within 1.5 m/z of the precursor in the preceding survey
                    # scan, as ThermoRawFileParser computes it; without them, a peak's representative spectrum and abundances were arbitrary
                    if not inty > 0 and ms1_mzs:
                        inty = float(ms1_ints[-1][(ms1_mzs[-1] >= mzs[-1] - 1.5) & (ms1_mzs[-1] < mzs[-1] + 1.5)].sum())
                    intensities.append(inty)
    # Sort the highest_i_dict by values
    for key in highest_i_dict.keys():
        highest_i_dict[key] = dict(sorted(highest_i_dict[key].items(), key = lambda x: x[1], reverse = True))
    df_out = pd.DataFrame({
        'm/z': mzs,
        'peak_d': list(highest_i_dict.values()),
        'RT': rts,
        'precursor_charge': charges,
    })
    if intensity:
        df_out['intensity'] = intensities
    df_out['scan'], df_out['activation'] = scans, activations
    # Column by column, so that a run without MS2 spectra (full-MS profiling, files of MS3 and higher stages only) still has the columns and reaches
    # extract_spectra's error or wrap_inference's warning
    df_out = df_out.assign(**{c: [d[k] for d in details] for k, c in enumerate(SPECTRUM_DETAILS)})
    # Each MS2 spectrum's MS3 spectra as (MS3 precursor m/z, peak dictionary) tuples; files without MS3 get no column
    if any(ms3s):
        df_out['ms3'] = ms3s
    # Flat MS1 store (rts, mzs, intensities, offsets): the peaks of scan i are mzs[offsets[i]:offsets[i + 1]]
    ms1 = (np.array(ms1_rts), np.concatenate(ms1_mzs) if ms1_mzs else np.zeros(0, np.float32),
           np.concatenate(ms1_ints) if ms1_ints else np.zeros(0, np.float32),
           np.concatenate([[0], np.cumsum([len(m) for m in ms1_mzs], dtype = np.int64)]))
    if detected_ms1_trap == 'tof' and tims:
        df_out['m/z'], drop, tof_intensities = refine_tof_precursors(ms1, mzs, rts, ms1_scans, charges)
        df_out['precursor_charge'] = charges
        if intensity:
            df_out['intensity'] = tof_intensities
    elif detected_ms1_trap == 'tof':
        # Other TOF headers give the isolation target (Agilent, Bruker) or the survey peak (SCIEX, Waters), off its recalibrated survey centroid by up to ~30 ppm
        # (Waters' set mass 8 ppm in pwiz's test run), so every precursor moves onto the strongest centroid within 0.05 m/z and walks its isotopes at the
        # header charge with TOF tolerances; one without a charge state walks the 3+ spacing too (resolved at 0.02 m/z, unlike on an ion trap) and takes
        # the walk's charge
        df_out['m/z'], drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [True] * len(mzs), mz_tolerance = 0.05, isotope_tolerance = 0.02, charges = charges,
                                                  isolation_mz = True, walk_charges = (1, 2, 3), charge_from_walk = True)
        df_out['precursor_charge'] = charges
    elif not any(thermo) and detected_ms1_trap in ('linear', 'amazon'):
        # Bruker and Agilent ion traps give the isolation target as precursor m/z, also with a charge state, so every precursor is refined as from their
        # mzXML and .d files
        df_out['m/z'], drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [True] * len(mzs), mz_tolerance = 0.6, min_explained = 0.3, charges = charges,
                                                  isolation_mz = True)
    else:
        # The header charge of a multiply charged precursor comes with a Thermo ion trap's own monoisotopic pick, which is checked against the survey scan
        walk = [c in (2, 3) and t and detected_ms1_trap == 'linear' for c, t in zip(charges, thermo)]
        df_out['m/z'], drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [r or w for r, w in zip(refine, walk)],
                                                  charges = [c if w else None for c, w in zip(charges, walk)], survey_scans = 3)
        if detected_ms1_trap == 'orbitrap':
            # A Thermo orbitrap's own monoisotopic pick of a glycan above ~2000 Da, whose M+1 rivals M, is often its 13C peak (GPST000651: 303 of 1,680
            # precursors, e.g., A2G2S2F 1243.95 for 1243.45, A4G4S4 1827.65 for 1826.65), which then reads as a composition 1-2 Da heavier, sometimes an isobar
            # within a few ppm (Hex7HexNAc6Neu5Ac3dHex2 for the M+1 of Hex7HexNAc6Neu5Ac4), so those precursors walk their isotopes in the survey scan at the
            # header charge with orbitrap tolerances, as timsTOF precursors do, onto a lighter peak at most twice as intense (a much stronger peak 1-2 Da lower is
            # another glycan, whose isotopes the walk took for the trigger in GPST000461); every other precursor keeps the instrument's m/z. Spectra walked onto vs away
            # from a ground-truth composition: GPST000651 75/2, GPST000403 317/5, GPST000548 40/9)
            walked, _ = refine_precursor_mz(ms1, list(df_out['m/z']), rts, ms1_scans, [bool(c) and m * c >= 2000 for m, c in zip(df_out['m/z'], charges)],
                                            mz_tolerance = 0.02, isotope_tolerance = 0.02, charges = charges, isolation_mz = True, max_lighter = 2)
            df_out['m/z'] = [w if c and abs(w - m) > ISOTOPE_SPACING / c / 2 else m for w, m, c in zip(walked, df_out['m/z'], charges)]
    df_out = df_out[~drop].reset_index(drop = True)
    df_out['header_shift'] = df_out['header_shift'] - df_out['m/z']
    df_out.attrs['detected_mode'] = detected_mode
    df_out.attrs['detected_trap'] = detected_trap
    df_out.attrs['detected_ms1_trap'] = detected_ms1_trap
    if 'analyzer' in df_out and df_out['analyzer'].eq('tof').any():
        df_out.attrs['tof_peaks'] = tof_peaks
    if extract_ms1:
        df_out.attrs['ms1'] = ms1
    return df_out


def process_mzXML_stack(filepath, num_peaks = 1000, ms_level = 2, intensity = False, extract_ms1 = False):
    """function extracting all MS/MS spectra from .mzXML file\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the .mzXML file
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | ms_level (int): which MS^n level to extract; default:2
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra with m/z, peak dictionary, retention time, charge, intensity if True, scan number, activation and the
   | SPECTRUM_DETAILS as in process_mzML_stack
    """
    highest_i_dict = {}
    rts, intensities, mzs, charges, scans, activations, details = [], [], [], [], [], [], []
    detected_mode, detected_trap, detected_ms1_trap = None, None, None
    ms1_rts, ms1_mzs, ms1_ints, ms1_scans, refine = [], [], [], [], []
    ms3s, row_of, isolation_mz = [], {}, False
    # Survey and fragment scans are centroided as in process_mzML_stack (Bruker mzXML from msconvert are profiles)
    for spectrum in read_mzxml(filepath, centroid_levels = (1, ms_level, ms_level + 1)):
        if spectrum['msLevel'] == ms_level + 1 and spectrum.get('precursorMz') and len(spectrum['m/z array']) and mzs:
            # As in process_mzML_stack; mzXML names the parent scan as precursorScanNum (nested scans are yielded one by one)
            prec = next((p for p in spectrum['precursorMz'] if int(p.get('precursorScanNum', -1)) in row_of), spectrum['precursorMz'][0])
            row = row_of.get(int(prec.get('precursorScanNum', -1)), len(mzs) - 1 if 'precursorScanNum' not in prec else None)
            if row is not None:
                top_idx = np.argsort(spectrum['intensity array'], kind = 'stable')[::-1][:num_peaks]
                ms3s[row].append((float(prec['precursorMz']), {float(m): float(i) for m, i in zip(spectrum['m/z array'][top_idx],
                                                                                                spectrum['intensity array'][top_idx])}))
        if spectrum['msLevel'] == 1 and len(spectrum['m/z array']):
            # The Thermo filter line names the analyzer, else the scan's msInstrument; a TOF survey scan is accurate MS1 as in process_mzML_stack. Its
            # precursors keep the Bruker refinement below: CompassXport headers have no charge and give a 3+ precursor's 13C peak, which the TOF refinement
            # of process_mzML_stack (z = 1, 2 walk) kept there (GPST000171 F1 0.593 with it, 0.826 without)
            if detected_ms1_trap is None:
                filt = str(spectrum.get('filterLine', ''))
                detected_ms1_trap = {'ITMS': 'linear', 'FTMS': 'orbitrap'}.get(filt[:4]) or {'other': 'tof'}.get(trap := next((t for a, t in MZXML_ANALYZER_TRAPS.items() if a in spectrum['instrument']), None), trap)
            order = np.argsort(spectrum['m/z array'], kind = 'stable')
            ms1_rts.append(float(spectrum['retentionTime']))
            ms1_mzs.append(spectrum['m/z array'][order].astype(np.float32))
            ms1_ints.append(spectrum['intensity array'][order].astype(np.float32))
        if spectrum['msLevel'] == ms_level:
            # mzXML scans carry their polarity and, if converted from Thermo files, the filter line naming the analyzer
            if detected_mode is None and spectrum.get('polarity') in ('+', '-'):
                detected_mode = 'negative' if spectrum['polarity'] == '-' else 'positive'
            if detected_trap is None:
                filt = str(spectrum.get('filterLine', ''))
                detected_trap = {'ITMS': 'linear', 'FTMS': 'orbitrap'}.get(filt[:4]) or next((t for a, t in MZXML_ANALYZER_TRAPS.items() if a in spectrum['instrument']), None)
            mz_array = spectrum['m/z array']
            intensity_array = spectrum['intensity array']
            top_idx = np.argsort(intensity_array, kind = 'stable')[::-1][:num_peaks]
            mz_i_dict = dict(zip(mz_array[top_idx], intensity_array[top_idx]))
            if mz_i_dict and spectrum['precursorMz'] and not unactivated(str(spectrum.get('filterLine', ''))):
                precursor_mz = spectrum['precursorMz'][0]['precursorMz']
                key = f"{spectrum['id']}_{len(mzs)}_{precursor_mz}"
                highest_i_dict[key] = mz_i_dict
                row_of[int(spectrum['num'])] = len(mzs)
                ms3s.append([])
                mzs.append(float(precursor_mz))
                rts.append(spectrum['retentionTime'])
                scans.append(int(spectrum['num']))
                # mzXML names the method itself; ambiguous ones (ETD+SA) stay None
                activations.append({k.upper(): k for k in PEPTIDE_ION_TYPES if k}.get(
                    str(spectrum['precursorMz'][0].get('activationMethod')).upper()))
                # SPECTRUM_DETAILS from the scan's attributes (startMz begins its scan range); header_shift holds the header m/z until refinement
                number = lambda v: float(v) if v not in (None, '') else None
                trap = {'ITMS': 'linear', 'FTMS': 'orbitrap'}.get(str(spectrum.get('filterLine', ''))[:4]) or next((t for a, t in MZXML_ANALYZER_TRAPS.items() if a in spectrum['instrument']), None)
                details.append(({'other': 'tof'}.get(trap, trap), spectrum.get('polarity') if spectrum.get('polarity') in ('+', '-') else None,
                                number(spectrum.get('collisionEnergy')), number(spectrum['precursorMz'][0].get('windowWideness')), number(spectrum.get('startMz')), mzs[-1]))
                raw_charge = spectrum['precursorMz'][0].get('precursorCharge', None)
                # As in process_mzML_stack, a charge 1 is only kept from Thermo files (filter line), and precursors without one are refined
                if raw_charge is not None and (not int(raw_charge) or abs(int(raw_charge)) == 1 and 'filterLine' not in spectrum):
                    raw_charge = None
                # Bruker headers give the isolation window center also for the charge states they determine (966.2 for a [M-2H]2- at 965.84), so
                # every precursor of a file without filter lines is refined, walking the isotopes at its header charge
                isolation_mz = isolation_mz or 'filterLine' not in spectrum
                ms1_scans.append(len(ms1_rts) - 1)
                # Thermo headers of multiply charged precursors are checked against an ion-trap survey scan as in process_raw_stack
                refine.append(raw_charge is None or 'filterLine' not in spectrum or (abs(int(raw_charge)) in (2, 3) and detected_ms1_trap == 'linear'))
                charges.append(abs(int(raw_charge)) if raw_charge is not None else None)
                if intensity:
                    inty = spectrum['precursorMz'][0].get('precursorIntensity') or np.nan
                    # As in process_mzML_stack, missing precursor intensities come from the preceding survey scan
                    if not inty > 0 and ms1_mzs:
                        inty = float(ms1_ints[-1][(ms1_mzs[-1] >= mzs[-1] - 1.5) & (ms1_mzs[-1] < mzs[-1] + 1.5)].sum())
                    intensities.append(inty)
    # Sort the highest_i_dict by values
    for key in highest_i_dict.keys():
        highest_i_dict[key] = dict(sorted(highest_i_dict[key].items(), key = lambda x: x[1], reverse = True))
    df_out = pd.DataFrame({
        'm/z': mzs,
        'peak_d': list(highest_i_dict.values()),
        'RT': rts,
        'precursor_charge': charges,
    })
    if intensity:
        df_out['intensity'] = intensities
    df_out['scan'], df_out['activation'] = scans, activations
    if any(ms3s):
        df_out['ms3'] = ms3s
    # Same flat MS1 store and precursor refinement as process_mzML_stack
    ms1 = (np.array(ms1_rts), np.concatenate(ms1_mzs) if ms1_mzs else np.zeros(0, np.float32),
           np.concatenate(ms1_ints) if ms1_ints else np.zeros(0, np.float32),
           np.concatenate([[0], np.cumsum([len(m) for m in ms1_mzs], dtype = np.int64)]))
    df_out = df_out.assign(**{c: [d[k] for d in details] for k, c in enumerate(SPECTRUM_DETAILS)})
    # Bruker survey scans often show M+1 above the envelope of an average glycan (M+1/M 0.74-1.1 for a 1933 Da [M-2H]2-), so a lighter isotope explaining
    # 30% of the trigger peak counts (precursors within 0.1 m/z of their GT glycan: 84% at 70%, 93% at 50%, 97% at 30%)
    df_out['m/z'], drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, refine, mz_tolerance = 0.6 if isolation_mz else 0.3,
                                              min_explained = 0.3 if isolation_mz else 0.7, charges = charges, isolation_mz = isolation_mz,
                                              survey_scans = 3 if detected_ms1_trap == 'linear' else 0)
    if detected_ms1_trap == 'orbitrap' and not isolation_mz:
        # Thermo orbitrap monoisotopic picks of glycans above ~2000 Da walk their isotopes as in process_mzML_stack (mzXML of Thermo runs, e.g. RawConverter's,
        # keep the instrument's pick: PXD036704's A2G2S2 [M+3H]3+ at its apex read 929.82 for 929.48)
        walked, _ = refine_precursor_mz(ms1, list(df_out['m/z']), rts, ms1_scans, [bool(c) and m * c >= 2000 for m, c in zip(df_out['m/z'], charges)],
                                        mz_tolerance = 0.02, isotope_tolerance = 0.02, charges = charges, isolation_mz = True, max_lighter = 2)
        df_out['m/z'] = [w if c and abs(w - m) > ISOTOPE_SPACING / c / 2 else m for w, m, c in zip(walked, df_out['m/z'], charges)]
    df_out = df_out[~drop].reset_index(drop = True)
    df_out['header_shift'] = df_out['header_shift'] - df_out['m/z']
    df_out.attrs['detected_mode'] = detected_mode
    df_out.attrs['detected_trap'] = detected_trap
    df_out.attrs['detected_ms1_trap'] = detected_ms1_trap
    if extract_ms1:
        df_out.attrs['ms1'] = ms1
    return df_out


def process_raw_stack(filepath, num_peaks = 1000, ms_level = 2, intensity = False, extract_ms1 = False, peak_arrays = False):
    """function extracting all MS/MS spectra from a Thermo .raw file\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the .raw file
   | num_peaks (int): max number of peaks to extract from spectrum (a data-independent run keeps all of them); default:1000
   | ms_level (int): which MS^n level to extract; default:2
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False
   | peak_arrays (bool): whether each spectrum's peaks are two arrays (columns peak_mz and peak_int, in the order of its peak dictionary) instead of a peak
   |                     dictionary (peak_d), which takes ~87 bytes a peak (15 GB for the 184 million of a 17-min Astral DIA run); default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra with m/z, peak dictionary, retention time, charge, intensity if True, scan number, activation and the
   | SPECTRUM_DETAILS as in process_mzML_stack; precursor m/z, charge and intensity follow ThermoRawFileParser, which converted the mzML files CandyCrunch
   | was validated on; a data-independent run (attrs acquisition 'DIA') keeps each window's center as precursor m/z, every MS2 scan and every peak
   """
    table = read_raw_scan_table(filepath)
    # Data-independent acquisition (DIA) isolates a fixed set of windows that tile the m/z range, over and over (an Astral nGlycoDIA run: 235 windows of 3 m/z
    # 3 m/z apart, each ~590 times in 17 min; Fusion glycan DIA: 100 m/z windows centered every 50, with the method's charge state on every scan), unlike PRM,
    # whose fixed targets lie farther apart than its windows are wide (31 targets 16.5 m/z apart, 1.6 m/z windows). Its precursor m/z is the window's center,
    # which refinement would move onto a survey centroid, and each scan holds the whole window: none is an isotope trigger to drop, and no peak is cut to
    # num_peaks (47% of an Astral run's scans hold more than 1,000)
    headers = [(round(m, 4), w) for m, w, level in zip(table['precursor_mz'], table['isolation_width'], table['ms_level']) if level == ms_level and m]
    centers = sorted({m for m, _ in headers})
    dia = (len(headers) >= 500 and 1 < len(centers) <= 0.05 * len(headers) and
           np.median(np.diff(centers)) <= 1.05 * np.median([w or 0 for _, w in headers]))
    # m/z and intensities as float32 where that is exact, as a .cc stores them
    narrow = lambda x: x.astype(np.float32) if np.array_equal(x.astype(np.float32), x) else x
    peak_mz_arrays, peak_int_arrays = [], []
    # Survey scans past the last MS2 and REGION_RT cannot quantify any peak: many methods go on to wash the column with fast ion-trap survey scans, which held 84% of
    # the MS1 peaks of an orbitrap run (a run without MS2 keeps them all)
    last_ms2 = max((rt for rt, level in zip(table['retention_time'], table['ms_level']) if level == ms_level), default = None)
    peak_ds, rts, intensities, mzs, charges, scans, activations, details, real_energies = [], [], [], [], [], [], [], [], []
    detected_mode, detected_trap, detected_ms1_trap = None, None, None
    ms1_rts, ms1_mzs, ms1_ints, ms1_scans, refine, ms1_index = [], [], [], [], [], {}
    # One handle for the packets of every scan (opening the file per scan took a quarter of the reading time)
    ms3s, isolations, packets = [], [], open(filepath, 'rb')
    ms2_masters = {scan: master for scan, level, master in zip(table['scan'], table['ms_level'], table['master_scan']) if level == ms_level}
    for i, scan in enumerate(table['scan']):
        if table['ms_level'][i] not in (1, ms_level, ms_level + 1) or (table['ms_level'][i] == 1 and last_ms2 is not None and table['retention_time'][i] > last_ms2 + REGION_RT):
            continue
        # Electron-transfer fragment spectra lose the centroids Thermo's own centroid stream leaves out (ThermoRawFileParser's query too): FT side lobes beside
        # intense peaks and recurring ghosts, such as m/z 181.56 at up to the base peak of many EThcD scans, which CandyCrumbs read
        # as a Neu5Gc oxonium ion 2+ (the Byonic glycan told from its isobar Neu5Gc + Fuc in deisotoped EThcD spectra 0.285 -> 0.320). Leaving them out of every
        # MS2 cost GPST000403 and GPST000651 F1 0.018 and 0.016, and no glycan .raw file has electron-transfer scans
        peak_mzs, peak_ints, profile = read_raw_packet(packets, table['packet'][i], drop_flagged = '@etd' in (table['filter_string'][i] or ''))
        # Ion-trap profile scans come without centroids. Like Thermo's centroider, which made the centroids of mzML files from such runs, profile
        # points below 1 are dropped, the profile is split at the lowest point between maxima and neighboring centroids closer than 0.5 m/z are
        # merged, each carrying the summed signal of its share of the profile at its intensity-weighted m/z. The stored profile axis sits one bin
        # below Thermo's, which centroid_ion_trap expects; orbitrap scans always come with centroids
        if profile:
            if table['scan_mode'][i] != 'profile' or table['analyzer'][i] == 'FTMS':
                continue
            peak_mzs, peak_ints = centroid_ion_trap(peak_mzs + (np.median(np.diff(peak_mzs)) if len(peak_mzs) > 1 else 0), peak_ints).T
        if not len(peak_mzs):
            continue
        if table['ms_level'][i] == 1:
            detected_ms1_trap = detected_ms1_trap or {'ITMS': 'linear', 'FTMS': 'orbitrap'}.get(table['analyzer'][i])
            order = np.argsort(peak_mzs, kind = 'stable')
            ms1_index[scan] = len(ms1_rts)
            ms1_rts.append(table['retention_time'][i])
            ms1_mzs.append(peak_mzs[order].astype(np.float32))
            ms1_ints.append(peak_ints[order].astype(np.float32))
            continue
        filt = table['filter_string'][i] or ''
        # The filter string ends with this stage's isolation m/z and activation(s), e.g. 1022.47@etd50.00@hcd25.00
        stage = re.findall(r'([\d.]+)((?:@[a-z]+[\d.]+)+)', filt)
        if table['ms_level'][i] == ms_level + 1:
            # An MS3 scan (e.g., ms3 492.99@cid35.00 394.92@cid35.00) fragments a fragment of the latest MS2 scan isolating its first m/z
            row = next((r for r, iso in reversed(isolations) if len(stage) > 1 and abs(iso - float(stage[-2][0])) < 0.011), None)
            if row is not None:
                top = np.argsort(-peak_ints, kind = 'stable')[:num_peaks]
                ms3s[row].append((float(stage[-1][0]), dict(zip(peak_mzs[top].tolist(), peak_ints[top].tolist()))))
            continue
        precursor_mz = table['precursor_mz'][i]
        if not precursor_mz:
            continue
        # precursor_mz is the instrument's monoisotopic m/z where it determined one; like ThermoRawFileParser, the isolation m/z replaces it if a
        # firmware bug put it outside the isolation window
        iso, half = float(stage[-1][0]) if stage else precursor_mz, (table['isolation_width'][i] or 0) / 2
        if not ((iso - 3 <= precursor_mz <= iso + 2.5) if half <= 2 else (iso - half <= precursor_mz <= iso + half)):
            precursor_mz = iso
        if unactivated(filt):
            continue
        if detected_mode is None:
            detected_mode = 'negative' if table['polarity'][i] == '-' else 'positive'
            # The Astral's MS2 are accurate to a few ppm, as a Q-TOF's ('other')
            detected_trap = {'ITMS': 'linear', 'FTMS': 'orbitrap', 'ASTMS': 'other'}.get(table['analyzer'][i])
        top = np.argsort(-peak_ints, kind = 'stable')[:None if dia else num_peaks]
        if peak_arrays:
            peak_mz_arrays.append(narrow(peak_mzs[top]))
            peak_int_arrays.append(narrow(peak_ints[top]))
        else:
            peak_ds.append(dict(zip(peak_mzs[top].tolist(), peak_ints[top].tolist())))
        isolations.append((len(mzs), iso))
        ms3s.append([])
        mzs.append(precursor_mz)
        rts.append(table['retention_time'][i])
        scans.append(scan)
        methods = re.findall(r'@([a-z]+)', stage[-1][1]) if stage else []
        etd = 'etd' in methods
        # Supplemental activation without a named method (ETD + sa) is ambiguous, as in process_mzXML_stack
        activations.append('EThcD' if etd and 'hcd' in methods else 'ETciD' if etd and 'cid' in methods else None if etd and ' sa ' in filt else
                           'ETD' if etd else 'ECD' if 'ecd' in methods else 'HCD' if 'hcd' in methods else 'CID' if 'cid' in methods else None)
        # SPECTRUM_DETAILS; the collision energy is the stage's collisional one (an EThcD stage's supplemental HCD); header_shift holds the header m/z
        # until refinement
        energy = re.findall(r'@(?:cid|hcd)([\d.]+)', stage[-1][1]) if stage else []
        details.append(({'ITMS': 'linear', 'FTMS': 'orbitrap'}.get(table['analyzer'][i], 'other'), table['polarity'][i], float(energy[0]) if energy else None,
                        table['isolation_width'][i], (table['scan_range'][i] or (None,))[0], precursor_mz))
        real_energies.append(table['RealEnergy'][i])
        raw_charge = table['charge'][i]
        ms1_scans.append(len(ms1_rts) - 1)
        refine.append(raw_charge is None)
        # The trailer only carries a charge state the instrument determined (else 0, read as None), so a charge 1 is kept as in process_mzML_stack
        charges.append(raw_charge)
        if intensity:
            # ThermoRawFileParser's precursor intensity: summed centroids within 1.5 m/z of the isolation m/z in the trailer's master scan (tribrids
            # acquire MS2 in parallel with the next survey scan), else in the preceding survey scan; LTQ trailers only carry a 'Master Index:', no scan
            # a product-triggered scan (EThcD of a glycopeptide whose HCD scan showed oxonium ions) has that MS2 scan as its master, whose master is the survey scan
            master = table['master_scan'][i]
            while master not in ms1_index and master in ms2_masters:
                master = ms2_masters[master]
            s = ms1_index.get(master, len(ms1_rts) - 1)
            intensities.append(
                float(ms1_ints[s][(ms1_mzs[s] >= iso - 1.5) & (ms1_mzs[s] < iso + 1.5)].sum()) if s >= 0 else np.nan)
    packets.close()
    df_out = pd.DataFrame({
        'm/z': mzs,
        **({'peak_mz': peak_mz_arrays, 'peak_int': peak_int_arrays} if peak_arrays else {'peak_d': peak_ds}),
        'RT': rts,
        'precursor_charge': charges,
        'RealEnergy': real_energies,
    })
    if intensity:
        df_out['intensity'] = intensities
    df_out['scan'], df_out['activation'] = scans, activations
    if any(ms3s):
        df_out['ms3'] = ms3s
    # Same flat MS1 store and precursor refinement as process_mzML_stack
    ms1 = (np.array(ms1_rts), np.concatenate(ms1_mzs) if ms1_mzs else np.zeros(0, np.float32),
           np.concatenate(ms1_ints) if ms1_ints else np.zeros(0, np.float32),
           np.concatenate([[0], np.cumsum([len(m) for m in ms1_mzs], dtype = np.int64)]))
    df_out = df_out.assign(**{c: [d[k] for d in details] for k, c in enumerate(SPECTRUM_DETAILS)})
    if dia:
        drop = np.zeros(len(mzs), dtype = bool)
    else:
        # The header charge of a multiply charged precursor comes with an ion trap's own monoisotopic pick, which is checked against the survey scan
        walk = [c in (2, 3) and detected_ms1_trap == 'linear' for c in charges]
        df_out['m/z'], drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [r or w for r, w in zip(refine, walk)],
                                                  charges = [c if w else None for c, w in zip(charges, walk)], survey_scans = 3)
        if detected_ms1_trap == 'orbitrap':
            # Thermo orbitrap monoisotopic picks of glycans above ~2000 Da walk their isotopes as in process_mzML_stack
            walked, _ = refine_precursor_mz(ms1, list(df_out['m/z']), rts, ms1_scans, [bool(c) and m * c >= 2000 for m, c in zip(df_out['m/z'], charges)],
                                            mz_tolerance = 0.02, isotope_tolerance = 0.02, charges = charges, isolation_mz = True, max_lighter = 2)
            df_out['m/z'] = [w if c and abs(w - m) > ISOTOPE_SPACING / c / 2 else m for w, m, c in zip(walked, df_out['m/z'], charges)]
    df_out = df_out[~drop].reset_index(drop = True)
    df_out['header_shift'] = df_out['header_shift'] - df_out['m/z']
    df_out.attrs['detected_mode'] = detected_mode
    df_out.attrs['detected_trap'] = detected_trap
    df_out.attrs['detected_ms1_trap'] = detected_ms1_trap
    if dia:
        df_out.attrs['acquisition'] = 'DIA'
    if extract_ms1:
        df_out.attrs['ms1'] = ms1
    return df_out


def process_maldi_stack(filepath, num_peaks = 1000, intensity = False, extract_ms1 = False, tof_peaks = TIMS_MS2_PEAKS):
    """function extracting the spectra of MALDI-TOF files, which have no time axis\n
   | Arguments:
   | :-
   | filepath (string): absolute path to a Bruker flex folder (one spectrum's, or any folder above several), a SCIEX .t2d file, a text file of m/z and
   |                    intensities (.txt, .xy, .csv, .tsv; one named for a LIFT precursor, as flexAnalysis exports a PSD spectrum, holds that
   |                    precursor's fragment spectrum), or an .mzML or .mzXML export of either instrument
   | num_peaks (int): max number of peaks to extract from an MS/MS spectrum; default:1000
   | tof_peaks (int or None): the most intense centroids an MS/MS spectrum keeps, most intense first (None: up to num_peaks); default:TIMS_MS2_PEAKS
   | intensity (bool): whether to give the MS/MS spectra a precursor ion intensity, which no such file states (nan); default:False
   | extract_ms1 (bool): whether to keep the MS spectra, as survey scans at RT 0; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of the MS/MS spectra as process_mzML_stack does (scan: a spectrum's name, else its number in the file), all at RT 0 and singly charged
   | unless stated otherwise; attrs maldi and no_rt (True), detected_mode, detected_trap ('other', a TOF), spectra (the names of the MS spectra, the file's where
   | they have none), polarities ('+', '-', or None for each of them), and ms1 (their peaks above the baseline with their areas, one survey scan each)
   """
    from scipy.ndimage import minimum_filter1d
    ext, name = os.path.splitext(filepath)[1].lower(), os.path.splitext(os.path.basename(os.path.normpath(filepath)))[0]
    if os.path.isdir(filepath):
        spectra = read_flex(filepath)
    elif ext == '.t2d':
        spectra = [read_t2d(filepath)]
    elif ext == '.mzxml':
        # CompassXport leaves out a LIFT spectrum's precursor, which its source path names (.../1647.7334.LIFT/1SRef/fid)
        spectra = ({'name': '', 'ms_level': s['msLevel'], 'polarity': s.get('polarity'), 'm/z array': s['m/z array'], 'intensity array': s['intensity array'], 'centroided': s.get('centroided') == '1',
                    'precursor': s['precursorMz'][0]['precursorMz'] if s['precursorMz'] else float(m.group(1)) if (m := re.search(r'[/\\](\d+(?:\.\d+)?)\.LIFT', s['parent'] or '')) else None,
                    'charge': s['precursorMz'][0].get('precursorCharge') if s['precursorMz'] else None} for s in read_mzxml(filepath))
    elif ext == '.mzml':
        spectra = ({'name': '', 'ms_level': s['ms_level'] or 1, 'polarity': '-' if 'MS:1000129' in terms else '+' if 'MS:1000130' in terms else None, 'm/z array': s['peaks'][:, 0],
                    'intensity array': s['peaks'][:, 1], 'centroided': 'MS:1000127' in terms, 'precursor': (s['precursor'] or {}).get('mz'), 'charge': (s['precursor'] or {}).get('charge')}
                   for s in read_mzml(filepath) for terms in [{cv.get('accession') for cv in s['element'].iter()}])
    else:
        # flexAnalysis writes a LIFT spectrum to a text file named for the precursor the operator set (HMO-2-LIFT2162.txt, 1135.4500.LIFT.txt), the only
        # precursor such an export holds; without it its fragments would read as a survey scan. Such a name carries fewer decimals than Bruker's own
        # LIFT folders, so the precursor is as nominal as the name is
        lift = re.search(r'(?i)(?:^|[^A-Za-z])LIFT[_.-]?(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)[_.-]?LIFT(?![A-Za-z\d])', name)
        spectra = (dict(s, ms_level = 2, precursor = float(lift.group(1) or lift.group(2))) for s in read_spectrum_text(filepath)) if lift else read_spectrum_text(filepath)
    rows, names, polarities, ms1_mzs, ms1_ints, detected_mode = [], [], [], [], [], None
    for n, s in enumerate(spectra, start = 1):
        detected_mode = detected_mode or {'+': 'positive', '-': 'negative'}.get(s['polarity'])
        peaks = np.stack([s['m/z array'], s['intensity array']], axis = 1).astype(np.float64)
        peaks = peaks[np.argsort(peaks[:, 0], kind = 'stable')]
        # Few exports say whether they hold a profile or picked peaks. The points of a profile are close, and evenly spaced in flight time, i.e., in sqrt(m/z)
        steps = np.diff(np.unique(peaks[:, 0]))
        if not s.get('centroided') and len(steps) > 1000 and np.median(steps) < 0.25:
            even = np.diff(np.sqrt(np.unique(peaks[:, 0])))
            even = even / minimum_filter1d(even, 101)
            if np.mean(np.abs(even - np.round(even)) < 0.15) > 0.5:
                peaks = centroid_maldi(peaks[:, 0], peaks[:, 1])
        if s['ms_level'] == 1 and len(peaks):
            names.append(s['name'] or name)
            polarities.append(s['polarity'])
            ms1_mzs.append(peaks[:, 0].astype(np.float32))
            ms1_ints.append(peaks[:, 1].astype(np.float32))
        elif s['ms_level'] == 2 and s['precursor'] and len(peaks):
            # As in the other TOF readers, the unfragmented precursor envelope is not a fragment
            peaks = peaks[peaks[:, 0] < s['precursor'] - 1.5]
            peaks = peaks[np.argsort(-peaks[:, 1], kind = 'stable')][:min(num_peaks, tof_peaks or num_peaks)]
            if len(peaks):
                rows.append([s['precursor'], dict(zip(*peaks.T.tolist())), 0.0, abs(s.get('charge') or 1), np.nan, s['name'] or n, None, 'tof', s['polarity'], None, None, None, 0.0])
    df_out = pd.DataFrame(rows, columns = ['m/z', 'peak_d', 'RT', 'precursor_charge', 'intensity', 'scan', 'activation'] + SPECTRUM_DETAILS)
    if not intensity:
        df_out = df_out.drop(columns = 'intensity')
    # (without detected_ms1_trap, as a MALDI-TOF precursor m/z, off by up to 100s of ppm, pins no composition as an orbitrap's or a Q-TOF's does)
    df_out.attrs.update(maldi = True, no_rt = True, detected_mode = detected_mode, detected_trap = 'other', detected_ms1_trap = None, tof_peaks = tof_peaks, spectra = names, polarities = polarities)
    if extract_ms1:
        df_out.attrs['ms1'] = (np.zeros(len(names)), np.concatenate(ms1_mzs) if names else np.zeros(0, np.float32), np.concatenate(ms1_ints) if names else np.zeros(0, np.float32),
                               np.concatenate([[0], np.cumsum([len(m) for m in ms1_mzs], dtype = np.int64)]))
    return df_out


def process_mzdata_stack(filepath, num_peaks = 1000, intensity = False, extract_ms1 = False, tof_peaks = TIMS_MS2_PEAKS):
    """function extracting all MS/MS spectra from an mzData file (e.g., Agilent MassHunter's MzDataExport of a Q-TOF run)\n
   | Arguments:
   | :-
   | filepath (string): absolute filepath to the mzData file
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | tof_peaks (int or None): the most intense centroids an MS2 spectrum of a TOF instrument keeps, most intense first (None: up to num_peaks); default:TIMS_MS2_PEAKS
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra with m/z, peak dictionary, retention time, charge, intensity if True, scan (the spectrum id), activation and the
   | SPECTRUM_DETAILS as in process_mzML_stack (of them analyzer, polarity, collision energy and header_shift); attrs detected_mode, detected_trap (MS2
   | analyzer), and detected_ms1_trap (survey scan analyzer)
   """
    ms1_rts, ms1_mzs, ms1_ints = [], [], []
    spectra, rts, mzs, charges, scans, activations, ms1_scans, intensities, details = [], [], [], [], [], [], [], [], []
    detected_mode, trap = None, None
    for spectrum in read_mzdata(filepath, centroid_levels = (1, 2)):
        if trap is None:
            # One instrument per file; a Q-TOF's MS2 analyzer is 'other' and its survey scans 'tof', as for Q-TOF mzML
            trap = next((t for a, t in MZDATA_ANALYZER_TRAPS.items() if a in spectrum['instrument']), '')
        peaks = spectrum['peaks']
        if spectrum['ms_level'] == 1 and len(peaks):
            ms1_rts.append(spectrum['rt'])
            peaks = peaks[np.argsort(peaks[:, 0], kind = 'stable')]
            # float32 halves the memory of MS1 data and still resolves ~0.2 mDa at m/z 2000
            ms1_mzs.append(peaks[:, 0].astype(np.float32))
            ms1_ints.append(peaks[:, 1].astype(np.float32))
        elif spectrum['ms_level'] == 2 and spectrum['precursor'] and len(peaks):
            detected_mode = detected_mode or {'+': 'positive', '-': 'negative'}.get(spectrum['polarity'])
            mz, charge = spectrum['precursor']['mz'], spectrum['precursor'].get('charge')
            # Charge 1 counts as undetermined, as in mzML other than Thermo's
            charge = abs(charge) if charge and abs(charge) > 1 else None
            spectra.append(peaks)
            mzs.append(mz)
            rts.append(spectrum['rt'])
            charges.append(charge)
            scans.append(int(spectrum['id']) if str(spectrum['id']).isdigit() else spectrum['id'])
            ms1_scans.append(len(ms1_rts) - 1)
            # A Q-TOF's collision cell is beam-type CID, which the mzML of such runs names as such and the pipeline reads as HCD; mzData calls it CID
            method = (spectrum['activation'] or '').upper()
            activations.append('HCD' if trap == 'other' else method if method in ('CID', 'HCD', 'ETD', 'ECD') else None)
            # SPECTRUM_DETAILS: analyzer, polarity and collision energy (mzData has no isolation window or scan range); header_shift holds the header m/z
            # until refinement
            details.append(('tof' if trap == 'other' else trap or None, spectrum['polarity'], spectrum['collision_energy'], None, None, mz))
            # Without a precursor intensity, the summed survey centroids within 1.5 m/z of the precursor, as for mzML
            inty = spectrum['precursor'].get('i', np.nan)
            intensities.append(inty if inty > 0 or not ms1_mzs else float(ms1_ints[-1][(ms1_mzs[-1] >= mz - 1.5) & (ms1_mzs[-1] < mz + 1.5)].sum()))
    ms1 = (np.array(ms1_rts), np.concatenate(ms1_mzs) if ms1_mzs else np.zeros(0, np.float32),
           np.concatenate(ms1_ints) if ms1_ints else np.zeros(0, np.float32),
           np.concatenate([[0], np.cumsum([len(m) for m in ms1_mzs], dtype = np.int64)]))
    if trap == 'other':
        # The precursor m/z is the isolation target, so every precursor moves onto the strongest survey centroid within 0.05 m/z and walks its isotopes at the
        # header charge with TOF tolerances, as for TOF mzML
        refined, drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [True] * len(mzs), mz_tolerance = 0.05, isotope_tolerance = 0.02, charges = charges,
                                            isolation_mz = True, walk_charges = (1, 2, 3), charge_from_walk = True)
    elif trap == 'linear':
        # Ion traps other than Thermo's give the isolation target too, refined as from their mzML
        refined, drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [True] * len(mzs), mz_tolerance = 0.6, min_explained = 0.3, charges = charges,
                                            isolation_mz = True)
    else:
        refined, drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [c is None for c in charges])
    peak_ds = []
    for peaks, mz, mono, charge in zip(spectra, mzs, refined, charges):
        if trap == 'other' and charge:
            # As for Q-TOF mzML, the unfragmented envelope of a precursor with a charge state is not a fragment; mzData has no isolation window, so it is cut from
            # the monoisotopic peak, which the isolation target often lies above, up to 6 isotopes above the target
            peaks = peaks[(peaks[:, 0] < mono - 0.05) | (peaks[:, 0] > max(mz, mono) + 6 * ISOTOPE_SPACING / charge + 0.05)]
        # TOF MS2 spectra hold over a thousand centroids, mostly single ions, of which the 100 most intense are kept, as for Q-TOF mzML
        n_top, negated = min(num_peaks, tof_peaks or num_peaks) if trap == 'other' else num_peaks, -peaks[:, 1]
        # (of the peaks at or above the n_top-th most intense, in the stable order of all of them, so equal intensities keep their order; with a NaN
        # cut, fewer than n_top peaks have an intensity, and all are sorted)
        if n_top and len(negated) > n_top and not np.isnan(cut := np.partition(negated, n_top - 1)[n_top - 1]):
            near = np.flatnonzero(negated <= cut)
            top = near[np.argsort(negated[near], kind = 'stable')][:n_top]
        else:
            top = np.argsort(negated, kind = 'stable')[:n_top]
        peak_ds.append(dict(zip(peaks[top, 0].tolist(), peaks[top, 1].tolist())))
    df_out = pd.DataFrame({'m/z': refined, 'peak_d': peak_ds, 'RT': rts, 'precursor_charge': charges})
    if intensity:
        df_out['intensity'] = intensities
    df_out['scan'], df_out['activation'] = scans, activations
    df_out = df_out.assign(**{c: [d[k] for d in details] for k, c in enumerate(SPECTRUM_DETAILS)})
    df_out = df_out[~drop].reset_index(drop = True)
    df_out['header_shift'] = df_out['header_shift'] - df_out['m/z']
    df_out.attrs['detected_mode'] = detected_mode
    df_out.attrs['detected_trap'], df_out.attrs['detected_ms1_trap'] = trap or None, 'tof' if trap == 'other' else trap or None
    if trap == 'other':
        df_out.attrs['tof_peaks'] = tof_peaks
    if extract_ms1:
        df_out.attrs['ms1'] = ms1
    return df_out


def process_tdf_stack(filepath, num_peaks = 1000, intensity = False, extract_ms1 = False, tof_peaks = TIMS_MS2_PEAKS):
    """function extracting all MS/MS spectra from a Bruker timsTOF .d folder (DDA-PASEF, with an analysis.tdf)\n
   | Arguments:
   | :-
   | filepath (string): absolute path to the .d folder
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | tof_peaks (int or None): the most intense centroids an MS2 spectrum keeps, most intense first (None: up to num_peaks); default:TIMS_MS2_PEAKS
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra with m/z, peak dictionary, retention time, charge, intensity if True, scan (the precursor's Id), activation,
   | ion_mobility (the precursor's 1/K0 in V s/cm2 where the file records it, else NaN)
   | and the SPECTRUM_DETAILS as in process_mzML_stack, one spectrum per precursor (its PASEF scans summed); survey frames are summed over their ion mobility
   | scans; both are centroided with centroid_tof, on m/z from the file's own TOF calibration (MzCalibration)
   """
    try:
        from compression.zstd import decompress as zstd_decompress
    except ImportError:
        from zstandard import decompress as zstd_decompress
    tdf = os.path.join(filepath, 'analysis.tdf')
    if not os.path.exists(tdf):
        raise ValueError(f"{os.path.basename(os.path.normpath(filepath))} has no analysis.tdf, analysis.tsf, analysis.baf, or Analysis.yep. CandyCrunch reads timsTOF, "
                         f"Q-TOF and ion trap .d folders directly; other Bruker data (e.g., MALDI) has to be converted to mzML or mzXML with msconvert first.")
    # Read-only, so nothing is written next to the data (journal files) and a file the acquisition software still holds open can be read
    db = sqlite3.connect(pathlib.Path(tdf).resolve().as_uri() + '?mode=ro', uri = True)
    try:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        # Without PASEF, each MS2 frame is one precursor's, isolated over all its mobility scans (auto MS/MS and MRM: MsMsType 2, listed in FrameMsMsInfo)
        by_frame = [] if 'FrameMsMsInfo' not in tables else db.execute('SELECT Frame, TriggerMass, PrecursorCharge, Parent, IsolationWidth, CollisionEnergy, NumScans FROM '
                                                                       'FrameMsMsInfo JOIN Frames ON Frames.Id = Frame WHERE MsMsType = 2 ORDER BY Frame').fetchall()
        by_pasef = 'Precursors' in tables and db.execute('SELECT COUNT(*) FROM Precursors').fetchone()[0] > 0
        if not by_pasef and not by_frame:
            raise ValueError(f"{os.path.basename(os.path.normpath(filepath))} has no DDA-PASEF precursors; CandyCrunch needs data-dependent MS2 spectra "
                             f"(data-independent acquisition such as diaPASEF has none).")
        metadata = dict(db.execute('SELECT Key, Value FROM GlobalMetadata').fetchall())
        compression, scan_low = metadata.get('TimsCompressionType'), float(metadata['MzAcqRangeLower']) if metadata.get('MzAcqRangeLower') else None
        if compression not in ('1', '2'):
            raise ValueError(f"{os.path.basename(os.path.normpath(filepath))} stores its frames in a format CandyCrunch does not know (compression type "
                             f"{compression}); convert it to mzML with msconvert first.")
        tims_ids = dict(db.execute('SELECT Id, TimsId FROM Frames').fetchall())
        frames = {i: (t, p, k, c, t1, t2, n) for i, t, p, k, c, t1, t2, n in db.execute('SELECT Id, Time, Polarity, MsMsType, MzCalibration, T1, T2, NumPeaks FROM Frames')}
        calibrations = {row[0]: row[1:] for row in db.execute('SELECT Id, ModelType, DigitizerTimebase, DigitizerDelay, T1, T2, dC1, dC2, C0, C1, C2, C3, C4 FROM MzCalibration')}
        # with each precursor's TIMS scan at its mobility peak, which reads as 1/K0 on a line from the top of the acquired range (scan 0) to its bottom (the frames' last
        # scan), as open readers (timsrust, AlphaTims) read it, since Bruker's own model (TimsCalibration) is not documented
        scan_column = 'ScanNumber' if 'ScanNumber' in {row[1] for row in db.execute('PRAGMA table_info(Precursors)')} else 'NULL'
        precursors = db.execute(f'SELECT Id, LargestPeakMz, MonoisotopicMz, Charge, Intensity, Parent, {scan_column} FROM Precursors').fetchall() if by_pasef else [
            (frame, mz, mz if charge else None, charge, None, parent, None) for frame, mz, charge, parent, _, _, _ in by_frame]
        num_scans = db.execute('SELECT MAX(NumScans) FROM Frames').fetchone()[0] if 'NumScans' in {row[1] for row in db.execute('PRAGMA table_info(Frames)')} else None
        k0_top, k0_bottom = (float(metadata[k]) if metadata.get(k) else None for k in ('OneOverK0AcqRangeUpper', 'OneOverK0AcqRangeLower'))
        # with the collision energy where the table has it
        energy_column = 'CollisionEnergy' if 'CollisionEnergy' in {row[1] for row in db.execute('PRAGMA table_info(PasefFrameMsMsInfo)')} else 'NULL'
        pasef = db.execute(f'SELECT Frame, ScanNumBegin, ScanNumEnd, Precursor, IsolationMz, IsolationWidth, {energy_column} FROM PasefFrameMsMsInfo ORDER BY Frame').fetchall(
            ) if by_pasef else [(frame, 0, scans, frame, mz, width, energy) for frame, mz, _, _, width, energy, scans in by_frame]
    finally:
        db.close()
    if any(cal[0] != 1 or cal[10] for cal in calibrations.values()):
        raise ValueError(f"{os.path.basename(os.path.normpath(filepath))} uses a TOF calibration model CandyCrunch does not know; convert it to mzML with msconvert first.")
    def tof_to_mz(tof, frame_id):
        # Bruker's TOF calibration (model 1, reproduces timsdata to 0.03 ppm): flight time t = C0 + sqrt(1e12 / C1 * (m/z + C4)) + C2 * m/z, in ns from the
        # digitizer index, then a linear temperature correction. Without it (an evenly spaced sqrt(m/z) axis over the acquisition range) m/z were up to 130 ppm low
        _, _, _, cal_id, t1, t2, _ = frames[frame_id]
        _, timebase, delay, t1_ref, t2_ref, dc1, dc2, c0, c1, c2, _, c4 = calibrations[cal_id]
        a, q = np.sqrt(1e12 / c1), np.asarray(tof, dtype = np.float64) * timebase + delay - c0 + c2 * c4
        x = 2 * q / (a + np.sqrt(a * a + 4 * c2 * q))
        return (x * x - c4) / (1 + dc1 * 1e-6 * (t1 - t1_ref) + dc2 * 1e-6 * (t2 - t2_ref))
    polarity = next((p for _, p, _, _, _, _, _ in frames.values() if p), None)
    detected_mode = {'+': 'positive', '-': 'negative'}.get(polarity)

    def read_frame(frame_id):
        # A frame in analysis.tdf_bin is its byte size and number of scans, then (compression type 2) a zstd block of 32-bit values stored as four byte
        # planes: the number of scans, twice the peak count of every scan but the last, and per peak its TOF index step from the previous peak of its scan
        # (the first from -1) and its intensity; or (type 1) the byte offsets of the scans and per scan an LZF block of 32-bit values, each an intensity
        # at the current TOF index (then the next one) if >= 0, else a skip of that many indices. Returns the scans' offsets into the peaks, the peaks'
        # TOF indices and intensities
        tdf_bin.seek(tims_ids[frame_id])
        size, num_scans = struct.unpack('<2I', tdf_bin.read(8))
        blob = tdf_bin.read(size - 8)
        if compression == '2':
            values = np.ascontiguousarray(np.frombuffer(zstd_decompress(blob), np.uint8).reshape(4, -1).T).view('<u4').ravel()
            pairs = values[num_scans:].reshape(-1, 2).astype(np.int64)
            offsets = np.concatenate([[0], np.cumsum(values[1:num_scans] // 2, dtype = np.int64), [len(pairs)]])
            steps = np.concatenate([[0], np.cumsum(pairs[:, 0])])
            return offsets, steps[1:] - np.repeat(steps[offsets[:-1]], np.diff(offsets).astype(np.intp)) - 1, pairs[:, 1].astype(np.float64)
        tofs, ints = [], []
        scan_bytes = np.frombuffer(blob, '<u4', num_scans + 1).astype(np.int64) - 8
        for begin, end in zip(scan_bytes[:-1].tolist(), scan_bytes[1:].tolist()):
            # LZF: a control byte below 32 is followed by that many literal bytes plus one, else it copies (control >> 5) + 2 bytes (7: plus the next
            # byte) from (control & 31) * 256 + the next byte + 1 bytes back, which may overlap the bytes it writes
            out, i = bytearray(), begin
            while i < end:
                c = blob[i]
                if c < 32:
                    out += blob[i + 1:i + c + 2]
                    i += c + 2
                    continue
                length = c >> 5
                if length == 7:
                    i += 1
                    length += blob[i]
                start = len(out) - ((c & 31) << 8) - blob[i + 1] - 1
                i += 2
                if start + length + 2 <= len(out):
                    out += out[start:start + length + 2]
                else:
                    for k in range(start, start + length + 2):
                        out.append(out[k])
            values = np.frombuffer(out, '<i4').astype(np.int64)
            steps = np.where(values < 0, -values, 1)
            tofs.append((np.cumsum(steps) - steps)[values >= 0])
            ints.append(values[values >= 0].astype(np.float64))
        offsets = np.concatenate([[0], np.cumsum([len(t) for t in tofs], dtype = np.int64)])
        return offsets, np.concatenate(tofs) if tofs else np.zeros(0, np.int64), np.concatenate(ints) if ints else np.zeros(0)

    # Frames without peaks are never read
    tdf_bin = open(os.path.join(filepath, 'analysis.tdf_bin'), 'rb')
    ms1_ids = sorted(i for i, f in frames.items() if f[2] == 0)
    ms1_rts, ms1_mzs, ms1_ints = [], [], []
    for i in ms1_ids:
        peaks = np.zeros((0, 2))
        if frames[i][6]:
            _, tof, ints = read_frame(i)
            # Summed per TOF index over the frame's mobility scans (np.unique is 4x faster than a bincount over all ~440k indices, with the same sums)
            tof, inverse = np.unique(tof, return_inverse = True)
            peaks = centroid_tof(tof_to_mz(tof, i), np.bincount(inverse, weights = ints), max_peaks = TIMS_MS1_PEAKS)
        ms1_rts.append(frames[i][0] / 60)
        ms1_mzs.append(peaks[:, 0].astype(np.float32))
        ms1_ints.append(peaks[:, 1].astype(np.float32))
    ms1 = (np.array(ms1_rts), np.concatenate(ms1_mzs) if ms1_mzs else np.zeros(0, np.float32),
           np.concatenate(ms1_ints) if ms1_ints else np.zeros(0, np.float32),
           np.concatenate([[0], np.cumsum([len(m) for m in ms1_mzs], dtype = np.int64)]))
    # Each precursor's MS2 spectrum is the sum of its ion mobility scan ranges in all PASEF frames that selected it
    ms2_tofs, ms2_ints, ms2_frames, isolation = defaultdict(list), defaultdict(list), {}, {}
    for frame_id, group in groupby(pasef, key = lambda x: x[0]):
        if frame_id not in frames or not frames[frame_id][6]:
            continue
        offsets, tofs, ints = read_frame(frame_id)
        for _, begin, end, pid, iso_mz, iso_width, energy in group:
            isolation.setdefault(pid, (iso_mz, iso_width, energy))
            begin, end = offsets[min(begin, len(offsets) - 1)], offsets[min(end, len(offsets) - 1)]
            ms2_tofs[pid].append(tofs[begin:end])
            ms2_ints[pid].append(ints[begin:end])
            ms2_frames.setdefault(pid, frame_id)
    tdf_bin.close()
    # Ions of one charge state lie on one line of 1/K0 against m/z in a run (r 0.95-0.99), the lines of z and z + 1 several times their spread apart, while
    # Bruker's charge state is 1 for some multiply charged glycans (a trisialylated [M-2H]2- 1512.53, a run's most intense trigger, on the z = 2 line and
    # 6 robust SD below the z = 1 line, its survey M+1 half a unit above). Each multiple charge's line is fitted on the run's precursors of that charge
    # (at least 20), refitted without those beyond 3 robust SD, and a charge 1 precursor within 3 robust SD of such a line takes that charge where its
    # survey frames (the parent and its neighbors) show the M+1 of that charge at a fifth of M or more: real singly charged glycans lie 19-24 robust SD
    # off the z = 2 line above m/z 1200, but the lines meet at low m/z, and salt clusters of the void volume lie on the z = 2 line there, their survey
    # M+1 1.003 above. Other charges stay: in glyco-PASEF runs the lines of z = 2-5 overlap (2-4% of precursors nearer another line), and the survey
    # frames do not refute a divisor (z = 4 shows an M+1 at 1 / 2)
    k0 = {p[0]: k0_top - (k0_top - k0_bottom) * p[6] / num_scans for p in precursors if None not in (p[6], num_scans, k0_top, k0_bottom)}
    lines = {}
    for z in {p[3] for p in precursors if p[2] and p[3] and p[3] > 1}:
        x, y = np.array([(p[2], k0[p[0]]) for p in precursors if p[2] and p[3] == z and p[0] in k0], dtype = float).reshape(-1, 2).T
        keep = np.ones(len(x), dtype = bool)
        for _ in range(2):
            if keep.sum() < 20:
                break
            b, a = np.polyfit(x[keep], y[keep], 1)
            r = y - a - b * x
            spread = 1.4826 * np.median(np.abs(r[keep]))
            keep = np.abs(r) <= 3 * spread
        else:
            lines[z] = (a, b, spread)

    def off_line(pid, mz, z):
        return abs(k0[pid] - lines[z][0] - lines[z][1] * mz) / lines[z][2]

    def survey_shows(parent, mz, z):
        s, found = bisect.bisect_right(ms1_ids, parent) - 1, np.zeros(2)
        for k in range(max(s - 1, 0), min(s + 2, len(ms1[0]))) if s >= 0 else ():
            scan_mzs, scan_ints = ms1[1][ms1[3][k]:ms1[3][k + 1]], ms1[2][ms1[3][k]:ms1[3][k + 1]]
            found += [scan_ints[np.abs(scan_mzs - c) <= 2e-5 * c].sum() for c in (mz, mz + ISOTOPE_SPACING / z)]
        return found[0] > 0 and found[1] >= 0.2 * found[0]

    for n, p in enumerate(precursors):
        if p[2] and p[3] == 1 and p[0] in k0:
            other = min((q for q in lines if off_line(p[0], p[2], q) <= 3 and survey_shows(p[5], p[2], q)), key = lambda q: off_line(p[0], p[2], q), default = None)
            if other:
                precursors[n] = p[:3] + (other,) + p[4:]
    peak_ds, rts, mzs, charges, scans, ms1_scans, details, mobilities = [], [], [], [], [], [], [], []
    for pid, largest, mono, charge, _, parent, scan_number in precursors:
        if pid not in ms2_tofs:
            continue
        tof, inverse = np.unique(np.concatenate(ms2_tofs[pid]), return_inverse = True)
        peaks = centroid_tof(tof_to_mz(tof, ms2_frames[pid]), np.bincount(inverse, weights = np.concatenate(ms2_ints[pid])))
        # The unfragmented precursor envelope (and anything else co-isolated) is often the base peak of a PASEF spectrum, while ion trap CID, which
        # the model was trained on, leaves none: peaks inside the isolation window or on the precursor's isotopes above it are not fragments
        iso_mz, iso_width, energy = isolation[pid]
        upper = max(iso_mz + iso_width / 2, (mono + 6 * ISOTOPE_SPACING / charge + 0.05) if mono and charge else 0)
        peaks = peaks[(peaks[:, 0] < iso_mz - iso_width / 2) | (peaks[:, 0] > upper)]
        if not len(peaks):
            continue
        # Bruker only writes a monoisotopic m/z and charge it determined; without them the precursor is its largest isotope peak, which gets refined
        # from the survey frame like other undetermined precursors
        frame_id = parent if parent in frames else ms2_frames[pid]
        order = np.argsort(peaks[:, 1], kind = 'stable')[::-1][:min(num_peaks, tof_peaks or num_peaks)]
        peak_ds.append(dict(zip(peaks[order, 0].tolist(), peaks[order, 1].tolist())))
        mzs.append(float(mono) if mono and charge else float(largest))
        charges.append(int(charge) if mono and charge else None)
        rts.append(frames[frame_id][0] / 60)
        scans.append(pid)
        mobilities.append(k0_top - (k0_top - k0_bottom) * scan_number / num_scans if None not in (scan_number, num_scans, k0_top, k0_bottom) else np.nan)
        ms1_scans.append(bisect.bisect_right(ms1_ids, frame_id) - 1)
        # SPECTRUM_DETAILS (the file gives the collision energy with the polarity's sign); header_shift holds the header m/z until refinement
        details.append(('tof', frames[frame_id][1], abs(energy) if energy is not None else None, iso_width, scan_low, mzs[-1]))
    df_out = pd.DataFrame({'m/z': mzs, 'peak_d': peak_ds, 'RT': rts, 'precursor_charge': charges}).assign(**{c: [d[k] for d in details] for k, c in enumerate(SPECTRUM_DETAILS)})
    # MRM targets are typed, to one or two decimals, as the ion's m/z rounded or cut off there (ions 0.04 m/z below to 0.08 above their targets), or as
    # the middle of its isotope envelope: such a target moves onto the survey ion from 0.05 m/z below to 0.1 above it that is the strongest over the
    # run's survey frames (the centroids within 10 ppm of one of them, summed, as one frame's centroid merges neighbors 0.05 apart), from which the
    # refinement below walks to the monoisotopic peak; without one it stays as typed
    if by_frame and not by_pasef and len(ms1[1]):
        moved = {}
        for target in {m for m in mzs if round(m, 2) == m}:
            near = np.flatnonzero((ms1[1] >= target - 0.05) & (ms1[1] <= target + 0.1))
            if len(near):
                near = near[np.argsort(ms1[1][near], kind = 'stable')]
                near_mzs, summed = ms1[1][near].astype(np.float64), np.concatenate([[0.0], np.cumsum(ms1[2][near], dtype = np.float64)])
                lo, hi = np.searchsorted(near_mzs, near_mzs - 1e-5 * target), np.searchsorted(near_mzs, near_mzs + 1e-5 * target, side = 'right')
                top = np.argmax(summed[hi] - summed[lo])
                ion = near[lo[top]:hi[top]]
                moved[target] = float(np.average(ms1[1][ion], weights = ms1[2][ion]))
        mzs = [moved.get(m, m) for m in mzs]
    df_out['m/z'], drop, intensities = refine_tof_precursors(ms1, mzs, rts, ms1_scans, charges)
    df_out['precursor_charge'] = charges
    if intensity:
        df_out['intensity'] = intensities
    df_out['scan'], df_out['activation'], df_out['ion_mobility'] = scans, ['CID'] * len(df_out), mobilities
    df_out = df_out[~drop].reset_index(drop = True)
    df_out['header_shift'] = df_out['header_shift'] - df_out['m/z']
    df_out.attrs['detected_mode'] = detected_mode
    df_out.attrs['detected_trap'] = 'other'
    df_out.attrs['detected_ms1_trap'] = 'tof'
    df_out.attrs['tof_peaks'] = tof_peaks
    if extract_ms1:
        df_out.attrs['ms1'] = ms1
    return df_out


def process_yep_stack(filepath, num_peaks = 1000, intensity = False, extract_ms1 = False):
    """function extracting all MS/MS spectra from a Bruker ion trap .d folder (esquire, HCT, amaZon; with an Analysis.yep)\n
   | Arguments:
   | :-
   | filepath (string): absolute path to the .d folder
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra with m/z, peak dictionary, retention time, charge, intensity if True, scan number, activation and the
   | SPECTRUM_DETAILS as in process_mzML_stack (of them only analyzer, polarity and header_shift), from the line (centroided) spectra the instrument
   | stores next to its profile spectra
   """
    with open(os.path.join(filepath, 'Analysis.yep'), 'rb') as f:
        data = f.read()
    if not data.startswith(b'Yellop'):
        raise ValueError(f"{os.path.basename(os.path.normpath(filepath))} has no readable Analysis.yep; convert it to mzML or mzXML with msconvert first.")
    # Analysis.yep is a sequence of pages (FA 0B 00 EE, length, 20 more header bytes) of records: FA 0B DB DB (zlib body) or DA DA, body length,
    # padding after the 16-byte trailer, record type, record number, then a 24-byte key whose 4th and 5th fields are the spectrum number and its kind
    # (2000 the line spectrum, 2010 the profile). Type 316 bodies are spectrum headers, type 315 bodies the spectra, and the other type 315 bodies hold
    # the definitions of the acquisition parameters every spectrum lists by number
    headers, bodies, definitions = {}, {}, b''
    p = data.find(b'\xfa\x0b\x00\xee')
    while p >= 0 and data[p:p + 4] == b'\xfa\x0b\x00\xee':
        end, j = p + 4 + struct.unpack_from('<I', data, p + 4)[0], p + 28
        while j + 48 <= end and data[j:j + 2] == b'\xfa\x0b' and data[j + 2:j + 4] in (b'\xdb\xdb', b'\xda\xda'):
            length, padding, record = struct.unpack_from('<3I', data, j + 4)
            key = struct.unpack_from('<6I', data, j + 24)
            if data[j + 2] == 0xdb and record in (315, 316) and key[4] == 2000:
                (headers if record == 316 else bodies)[key[3]] = zlib.decompress(data[j + 48:j + 48 + length])
            elif data[j + 2] == 0xdb and record == 315 and key[4] != 2010:
                definitions += zlib.decompress(data[j + 48:j + 48 + length])
            j += 64 + length + padding
        p = end
    # A parameter definition is its number and type, then its short and long name as strings (marker 1D 27 AB BF, length incl. the final 0)
    param_ids = {}
    for name in (b'iIonNeg', b'iTrgChrgAto02'):
        i = definitions.find(name + b'\x00')
        param_ids[name] = struct.unpack_from('<I', definitions, i - 16)[0] if i >= 16 else None
    ms1_rts, ms1_mzs, ms1_ints = [], [], []
    peak_ds, rts, mzs, charges, scans, ms1_scans, intensities, details = [], [], [], [], [], [], [], []
    detected_mode = None
    for number in sorted(set(headers) & set(bodies)):
        header, body = headers[number], bodies[number]
        # Header: RT in 64 us ticks, TIC, spectrum number, scan range, ..., the size of the precursor list (4 bytes per MS level above 1), then the
        # precursor m/z (Bruker's isolation target, not the monoisotopic peak)
        ms_level = struct.unpack_from('<I', header, 44)[0] // 4 + 1
        rt = struct.unpack_from('<i', header, 0)[0] * 64e-6 / 60
        # The body is a chain of blocks (16-bit length, 32-bit type, 16-bit signature A0-A2 BF; type 8 lists the parameters as number and 4-byte value),
        # and the line spectrum's (m/z, intensity) float32 pairs follow the last block
        # The chain starts with a type 2 block, signed A2 BF in amaZon files and A1 BF in HCT files, whose bodies put 80 bytes with an A0 BF signature before it;
        # Agilent's LC/MSD Trap XCT (a Bruker-built ion trap, GPST000153) starts it with a type 10 block signed A1 BF and has no type 2 block, so it read no spectra
        start, values = re.search(rb'\x02\x00\x00\x00[\xa1\xa2]\xbf', body) or re.search(rb'\x0a\x00\x00\x00\xa1\xbf', body), {}
        j = start.start() - 2 if start else len(body)
        while j + 8 <= len(body):
            size, block, signature = struct.unpack_from('<HIH', body, j)
            if signature not in (0xbfa0, 0xbfa1, 0xbfa2) or size < 8:
                break
            if block == 8:
                values = dict(struct.iter_unpack('<I4s', body[j + 12:j + 12 + 8 * struct.unpack_from('<I', body, j + 8)[0]]))
            j += size
        peaks = np.frombuffer(body[j:j + (len(body) - j) // 8 * 8], dtype = '<f4').reshape(-1, 2)
        if detected_mode is None and param_ids[b'iIonNeg'] in values:
            detected_mode = 'negative' if struct.unpack('<i', values[param_ids[b'iIonNeg']])[0] else 'positive'
        if ms_level == 1:
            ms1_rts.append(rt)
            ms1_mzs.append(peaks[:, 0].astype(np.float32))
            ms1_ints.append(peaks[:, 1].astype(np.float32))
        elif ms_level == 2 and len(peaks):
            order = np.argsort(peaks[:, 1], kind = 'stable')[::-1][:num_peaks]
            peak_ds.append(dict(zip(peaks[order, 0].astype(float).tolist(), peaks[order, 1].astype(float).tolist())))
            mzs.append(float(struct.unpack_from('<f', header, 48)[0]))
            rts.append(rt)
            # Bruker's trigger charge (0: none determined); 1 counts as undetermined as for Bruker mzXML (GPST000316's [M-2H]2- disialyl core 2 had 1)
            charge = struct.unpack('<i', values[param_ids[b'iTrgChrgAto02']])[0] if param_ids[b'iTrgChrgAto02'] in values else 0
            charges.append(charge if charge > 1 else None)
            scans.append(number)
            ms1_scans.append(len(ms1_rts) - 1)
            # SPECTRUM_DETAILS: analyzer and polarity (collision energy, isolation width and scan range are not read from the acquisition parameters);
            # header_shift holds the header m/z until refinement
            details.append(('amazon', ('-' if struct.unpack('<i', values[param_ids[b'iIonNeg']])[0] else '+')
                            if param_ids[b'iIonNeg'] in values else None, None, None, None, mzs[-1]))
            # As for Bruker mzXML, the precursor intensity is the survey scan's centroids around the precursor
            intensities.append(float(ms1_ints[-1][(ms1_mzs[-1] >= mzs[-1] - 1.5) & (ms1_mzs[-1] < mzs[-1] + 1.5)].sum()) if ms1_mzs else np.nan)
    df_out = pd.DataFrame({'m/z': mzs, 'peak_d': peak_ds, 'RT': rts, 'precursor_charge': charges})
    if intensity:
        df_out['intensity'] = intensities
    df_out['scan'], df_out['activation'] = scans, ['CID'] * len(df_out)
    df_out = df_out.assign(**{c: [d[k] for d in details] for k, c in enumerate(SPECTRUM_DETAILS)})
    ms1 = (np.array(ms1_rts), np.concatenate(ms1_mzs) if ms1_mzs else np.zeros(0, np.float32),
           np.concatenate(ms1_ints) if ms1_ints else np.zeros(0, np.float32),
           np.concatenate([[0], np.cumsum([len(m) for m in ms1_mzs], dtype = np.int64)]))
    # The precursor m/z is the isolation target, so every precursor is refined from its survey scan as for Bruker HCT mzXML
    df_out['m/z'], drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [True] * len(mzs), mz_tolerance = 0.6, min_explained = 0.3, charges = charges,
                                              isolation_mz = True)
    df_out = df_out[~drop].reset_index(drop = True)
    df_out['header_shift'] = df_out['header_shift'] - df_out['m/z']
    df_out.attrs['detected_mode'] = detected_mode
    # Every instrument writing an Analysis.yep (esquire, HCT, amaZon, Agilent's LC/MSD Trap) is a 3D ion trap, as for their mzML and mzXML
    df_out.attrs['detected_trap'] = df_out.attrs['detected_ms1_trap'] = 'amazon'
    if extract_ms1:
        df_out.attrs['ms1'] = ms1
    return df_out


def process_masshunter_stack(filepath, num_peaks = 1000, intensity = False, extract_ms1 = False, spectra = None, mz_tolerance = 0.05, walk_charges = (1, 2, 3),
                             charge_1 = False, tof_peaks = TIMS_MS2_PEAKS):
    """function extracting all MS/MS spectra from an Agilent MassHunter .d folder (Q-TOF; AcqData with MSScan.bin and MSPeak.bin)\n
   | Arguments:
   | :-
   | filepath (string): absolute path to the .d folder
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | tof_peaks (int or None): the most intense centroids an MS2 spectrum keeps, most intense first (None: up to num_peaks); default:TIMS_MS2_PEAKS
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False
   | spectra (iterable): the spectra of another Q-TOF reader (dicts as read_masshunter yields them, read_baf's, read_tsf's, read_waters'), to process instead of the folder's; default:None
   | mz_tolerance (float): how far from its header m/z the survey centroid of a precursor may lie; default:0.05
   | walk_charges (tuple): the isotope spacings walked for precursors without a charge state, which take the walk's charge, as in refine_precursor_mz; default:(1, 2, 3)
   | charge_1 (bool): whether a header charge of 1 is one the instrument determined (kept) rather than its default (undetermined); default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra with m/z, peak dictionary, retention time, charge, intensity if True, scan number, activation and the
   | SPECTRUM_DETAILS as in process_mzML_stack (of them analyzer, polarity, collision energy, header_shift, and isolation width and scan window where
   | the reader gives them), from the centroided spectra MassHunter stores next to its profile spectra
   """
    ms1_rts, ms1_mzs, ms1_ints = [], [], []
    peak_ds, rts, mzs, charges, scans, ms1_scans, intensities, details = [], [], [], [], [], [], [], []
    detected_mode = None
    for scan in (read_masshunter(filepath) if spectra is None else spectra):
        detected_mode = detected_mode or ('negative' if scan['polarity'] == '-' else 'positive')
        peaks = scan['peaks']
        if scan['ms_level'] == 1:
            ms1_rts.append(scan['rt'])
            ms1_mzs.append(peaks[:, 0].astype(np.float32))
            ms1_ints.append(peaks[:, 1].astype(np.float32))
        elif scan['ms_level'] == 2 and scan['precursor'] and len(peaks):
            mz, charge = scan['precursor']['mz'], scan['precursor']['charge']
            # Charge 1 counts as undetermined, as Agilent's charge 1 in mzML and Bruker's in mzXML, unless the instrument writes no charge where it determined none
            charge = charge if charge and (charge > 1 or charge_1) else None
            # As for Q-TOF mzML: the unfragmented precursor envelope is not a fragment, and the 100 most intense centroids are kept; with a charge state it is cut
            # from 0.05 below the isolation target, as the monoisotopic peak often lies a few ppm below it
            peaks = peaks[(peaks[:, 0] < mz - (0.05 if charge else 0)) | (peaks[:, 0] > mz + (6 * ISOTOPE_SPACING / charge + 0.05 if charge else 0))]
            top = peaks[np.argsort(peaks[:, 1], kind = 'stable')[::-1][:min(num_peaks, tof_peaks or num_peaks)]]
            peak_ds.append(dict(zip(top[:, 0].tolist(), top[:, 1].tolist())))
            mzs.append(mz)
            rts.append(scan['rt'])
            charges.append(charge)
            scans.append(scan['scan'])
            ms1_scans.append(len(ms1_rts) - 1)
            # SPECTRUM_DETAILS: analyzer, polarity, and collision energy; header_shift holds the header m/z until refinement
            details.append(('tof', scan['polarity'], scan['collision_energy'], scan.get('isolation_width'), scan.get('scan_low'), mz))
            # As for mzML without precursor intensities, the summed survey centroids within 1.5 m/z of the precursor
            intensities.append(float(ms1_ints[-1][(ms1_mzs[-1] >= mz - 1.5) & (ms1_mzs[-1] < mz + 1.5)].sum()) if ms1_mzs else np.nan)
    df_out = pd.DataFrame({'m/z': mzs, 'peak_d': peak_ds, 'RT': rts, 'precursor_charge': charges})
    if intensity:
        df_out['intensity'] = intensities
    # A Q-TOF collision cell is beam-type CID, which the mzML of such runs names as such and the pipeline reads as HCD
    df_out['scan'], df_out['activation'] = scans, ['HCD'] * len(df_out)
    df_out = df_out.assign(**{c: [d[k] for d in details] for k, c in enumerate(SPECTRUM_DETAILS)})
    ms1 = (np.array(ms1_rts), np.concatenate(ms1_mzs) if ms1_mzs else np.zeros(0, np.float32),
           np.concatenate(ms1_ints) if ms1_ints else np.zeros(0, np.float32),
           np.concatenate([[0], np.cumsum([len(m) for m in ms1_mzs], dtype = np.int64)]))
    # The precursor m/z is the isolation target (Waters: the DDA set mass), refined from the survey scan with TOF tolerances as for other TOF mzML
    df_out['m/z'], drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [True] * len(mzs), mz_tolerance = mz_tolerance, isotope_tolerance = 0.02, charges = charges,
                                              isolation_mz = True, walk_charges = walk_charges, charge_from_walk = True)
    df_out['precursor_charge'] = charges
    df_out = df_out[~drop].reset_index(drop = True)
    df_out['header_shift'] = df_out['header_shift'] - df_out['m/z']
    df_out.attrs['detected_mode'] = detected_mode
    # As for Agilent and Bruker Q-TOF mzML: MS2 analyzer 'other', survey scans 'tof'
    df_out.attrs['detected_trap'], df_out.attrs['detected_ms1_trap'] = 'other', 'tof'
    df_out.attrs['tof_peaks'] = tof_peaks
    if extract_ms1:
        df_out.attrs['ms1'] = ms1
    return df_out


def process_baf_stack(filepath, num_peaks = 1000, intensity = False, extract_ms1 = False, tof_peaks = TIMS_MS2_PEAKS):
    """function extracting all MS/MS spectra from a Bruker Q-TOF .d folder (maXis, impact, compact, micrOTOF-Q; with an analysis.baf)\n
   | Arguments:
   | :-
   | filepath (string): absolute path to the .d folder
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | tof_peaks (int or None): the most intense centroids an MS2 spectrum keeps, most intense first (None: up to num_peaks); default:TIMS_MS2_PEAKS
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra as process_masshunter_stack, from the line (centroided) spectra the instrument stores next to its profile spectra
   """
    # Bruker's isolation mass and charge states (1 for undetermined) behave like MassHunter's, so the Q-TOF conventions of that stack hold
    return process_masshunter_stack(filepath, num_peaks = num_peaks, intensity = intensity, extract_ms1 = extract_ms1, spectra = read_baf(filepath), tof_peaks = tof_peaks)


def process_tsf_stack(filepath, num_peaks = 1000, intensity = False, extract_ms1 = False, tof_peaks = TIMS_MS2_PEAKS):
    """function extracting all MS/MS spectra from a Bruker timsTOF .d folder acquired without ion mobility (timsTOF fleX in ESI mode; with an analysis.tsf)\n
   | Arguments:
   | :-
   | filepath (string): absolute path to the .d folder
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | tof_peaks (int or None): the most intense centroids an MS2 spectrum keeps, most intense first (None: up to num_peaks); default:TIMS_MS2_PEAKS
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra as process_masshunter_stack, from the line (centroided) spectra the instrument stores, with the frame number as scan
   """
    # Without ion mobility a timsTOF acquires data-dependent MS/MS as Bruker's Q-TOFs do (a trigger mass on the monoisotopic survey line and, where
    # determined, a charge state per MS/MS frame), so the Q-TOF conventions of the MassHunter stack hold; but as in a timsTOF's analysis.tdf, a charge it
    # did not determine is NULL, so its charge 1 is kept (235 of 239 charge 1 triggers on a singly charged glycan target of a GSL run, 329 of 329 for charge 2)
    return process_masshunter_stack(filepath, num_peaks = num_peaks, intensity = intensity, extract_ms1 = extract_ms1, spectra = read_tsf(filepath), charge_1 = True,
                                    tof_peaks = tof_peaks)


def process_waters_stack(filepath, num_peaks = 1000, intensity = False, extract_ms1 = False, tof_peaks = TIMS_MS2_PEAKS):
    """function extracting all MS/MS spectra from a Waters MassLynx .raw folder (Q-TOF DDA runs, e.g., SYNAPT or Xevo G2 Fast DDA)\n
   | Arguments:
   | :-
   | filepath (string): absolute path to the .raw folder
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | tof_peaks (int or None): the most intense centroids an MS2 spectrum keeps, most intense first (None: up to num_peaks); default:TIMS_MS2_PEAKS
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra as process_masshunter_stack, with msconvert's native IDs ('function=2 process=0 scan=5') as scan
   """
    # The Q-TOF conventions of the MassHunter stack hold, but the DDA set mass, the survey peak MassLynx chose (without a charge state), sits 0.01-0.06 m/z
    # above its survey centroid (real-time peak detection; median 0.03), and glycan runs hold many 3+ precursors, so it is refined within 0.08 m/z and walks
    # the 3+ spacing too: of the expert-assigned MS2 spectra of a SYNAPT XS N-glycan run, 79% got their monoisotopic precursor with 0.05 m/z and z = 1, 2, 96% so
    return process_masshunter_stack(filepath, num_peaks = num_peaks, intensity = intensity, extract_ms1 = extract_ms1, spectra = read_waters(filepath),
                                    mz_tolerance = 0.08, walk_charges = (1, 2, 3), tof_peaks = tof_peaks)


def process_wiff_stack(filepath, num_peaks = 1000, intensity = False, extract_ms1 = False, tof_peaks = TIMS_MS2_PEAKS):
    """function extracting all MS/MS spectra from a SCIEX .wiff file (TripleTOF, QSTAR, or ZenoTOF information-dependent acquisition; its .wiff.scan beside it)\n
   | Arguments:
   | :-
   | filepath (string): absolute path to the .wiff file
   | num_peaks (int): max number of peaks to extract from spectrum; default:1000
   | tof_peaks (int or None): the most intense centroids an MS2 spectrum keeps, most intense first (None: up to num_peaks); default:TIMS_MS2_PEAKS
   | intensity (bool): whether to extract precursor ion intensity from spectra; default:False
   | extract_ms1 (bool): whether to extract MS1 data for XIC area quantification; default:False\n
   | Returns:
   | :-
   | Returns a pandas dataframe of spectra with m/z, peak dictionary, retention time, charge (SCIEX stores none: of the charges IDA selects from, the one
   | whose isotope spacing chains the most survey intensity above the precursor if 2 or more, else a walk's down its isotopes), intensity if True, scan (the native ID
   | msconvert gives the spectrum), activation and the SPECTRUM_DETAILS as in process_mzML_stack (of them analyzer, scan window lower limit and
   | header_shift), from the profile spectra centroided as TOF data
   """
    ms1_rts, ms1_mzs, ms1_ints = [], [], []
    peak_ds, rts, mzs, scans, ms1_scans, intensities, details, activations, charges = [], [], [], [], [], [], [], [], []
    for scan in read_wiff(filepath):
        peaks = scan['peaks']
        if scan['ms_level'] == 1:
            ms1_rts.append(scan['rt'])
            ms1_mzs.append(peaks[:, 0].astype(np.float32))
            ms1_ints.append(peaks[:, 1].astype(np.float32))
        elif len(peaks):
            mz = scan['precursor']['mz']
            # As for Q-TOF mzML: without a charge state the unfragmented precursor envelope is not known, and the 100 most intense centroids are kept
            peaks = peaks[(peaks[:, 0] < mz) | (peaks[:, 0] > mz)]
            top = peaks[np.argsort(peaks[:, 1], kind = 'stable')[::-1][:min(num_peaks, tof_peaks or num_peaks)]]
            peak_ds.append(dict(zip(top[:, 0].tolist(), top[:, 1].tolist())))
            # SCIEX stores no charge state: of the charges IDA selects from, the precursor takes the one whose isotope spacing chains the most intensity upward
            # from its survey centroid (up to four peaks, each within 0.02 of one spacing above the last, as survey centroids drift 5-9 ppm an isotope); 1 stays
            # undetermined, as the walk leaves it. On four ZenoTOF 7600 runs (PXD050173: CID, EAD, EAciD) 95% of the precursors took a charge, that of
            # 95% of the spectra Byonic identified (|log p| >= 2), where the walk alone charged 9%
            charge, best = None, 0.0
            if ms1_mzs and scan['charges']:
                survey_mzs, survey_ints = ms1_mzs[-1], ms1_ints[-1]
                near = np.flatnonzero(np.abs(survey_mzs - mz) <= 0.02)
                for z in (scan['charges'] if len(near) else []):
                    at, total = survey_mzs[near[np.argmin(np.abs(survey_mzs[near] - mz))]], 0.0
                    for _ in range(4):
                        step = np.flatnonzero(np.abs(survey_mzs - at - ISOTOPE_SPACING / z) <= 0.02)
                        if not len(step):
                            break
                        j = step[np.argmin(np.abs(survey_mzs[step] - at - ISOTOPE_SPACING / z))]
                        at, total = survey_mzs[j], total + float(survey_ints[j])
                    if total > best:
                        charge, best = z, total
            charges.append(charge if charge != 1 else None)
            mzs.append(mz)
            rts.append(scan['rt'])
            scans.append(f"sample=1 period=1 cycle={scan['cycle']} experiment={scan['experiment']}")
            activations.append(scan['activation'])
            ms1_scans.append(len(ms1_rts) - 1)
            # SPECTRUM_DETAILS: analyzer and scan window; header_shift holds the header m/z until refinement
            details.append(('tof', None, None, None, scan['scan_low'], mz))
            # The precursor intensity is the survey peak's height IDA chose it by, else the summed survey centroids within 1.5 m/z
            intensities.append(scan['precursor']['i'] if scan['precursor']['i'] > 0 else
                               float(ms1_ints[-1][(ms1_mzs[-1] >= mz - 1.5) & (ms1_mzs[-1] < mz + 1.5)].sum()) if ms1_mzs else np.nan)
    df_out = pd.DataFrame({'m/z': mzs, 'peak_d': peak_ds, 'RT': rts, 'precursor_charge': charges})
    if intensity:
        df_out['intensity'] = intensities
    # A Q-TOF collision cell is beam-type CID, which the mzML of such runs names as such and the pipeline reads as HCD; a ZenoTOF's EAD scans are ECD, its
    # EAciD scans EThcD
    df_out['scan'], df_out['activation'] = scans, activations
    df_out = df_out.assign(**{c: [d[k] for d in details] for k, c in enumerate(SPECTRUM_DETAILS)})
    ms1 = (np.array(ms1_rts), np.concatenate(ms1_mzs) if ms1_mzs else np.zeros(0, np.float32),
           np.concatenate(ms1_ints) if ms1_ints else np.zeros(0, np.float32),
           np.concatenate([[0], np.cumsum([len(m) for m in ms1_mzs], dtype = np.int64)]))
    # SCIEX's precursor m/z is the survey peak IDA fragmented (its centroid here within 0.4 ppm), refined with TOF tolerances as for other TOF mzML
    df_out['m/z'], drop = refine_precursor_mz(ms1, mzs, rts, ms1_scans, [True] * len(mzs), mz_tolerance = 0.05, isotope_tolerance = 0.02,
                                              charges = charges, isolation_mz = True, walk_charges = (1, 2, 3), charge_from_walk = True)
    df_out['precursor_charge'] = charges
    df_out = df_out[~drop].reset_index(drop = True)
    df_out['header_shift'] = df_out['header_shift'] - df_out['m/z']
    # The polarity of a .wiff scan is not decoded (no negative-mode run was at hand), so the ion mode is the one wrap_inference is given
    df_out.attrs['detected_mode'] = None
    # As for SCIEX Q-TOF mzML: MS2 analyzer 'other', survey scans 'tof'
    df_out.attrs['detected_trap'], df_out.attrs['detected_ms1_trap'] = 'other', 'tof'
    df_out.attrs['tof_peaks'] = tof_peaks
    if extract_ms1:
        df_out.attrs['ms1'] = ms1
    return df_out


def average_dicts(dicts, mode = 'mean', round_dp = False):
    """averages a list of dictionaries containing spectra\n
   | Arguments:
   | :-
   | dicts (list): list of dictionaries of form (fragment) m/z : intensity
   | mode (string): whether to average by mean or by max; default:'mean'
   | round_dp (int): if given, m/z values are rounded to this many decimals before averaging, so close peaks pool; default:False\n
   | Returns:
   | :-
   | Returns a single dictionary of form (fragment) m/z : intensity
   """
    result = defaultdict(list)
    for d in dicts:
        for mass, intensity in d.items():
            result[np.round(mass, round_dp) if round_dp else mass].append(intensity)
    return {mass: np.mean(intensities) if mode == 'mean' else max(intensities) for mass, intensities in result.items()}


def bin_intensities(peak_d, frames):
    """sums up intensities for each bin across a spectrum\n
   | Arguments:
   | :-
   | peak_d (dict): dictionary of form (fragment) m/z : intensity
   | frames (list): m/z boundaries separating each bin\n
   | Returns:
   | :-
   | (1) an array of binned intensities
   | (2) an array of the m/z of the most intense peak in each bin minus the bin's lower edge (0 for empty bins)
   """
    num_frames = len(frames)
    binned_intensities = np.zeros(num_frames)
    mz_diff = np.zeros(num_frames)
    mzs = np.array(list(peak_d.keys()), dtype = 'float32')
    intensities = np.array(list(peak_d.values()))
    # Peaks outside the binned range would wrap into the last bin (index -1) with a remainder of about -2960
    in_range = (mzs > frames[0]) & (mzs <= frames[-1])
    mzs, intensities = mzs[in_range], intensities[in_range]
    if not len(mzs):
        return binned_intensities, mz_diff
    bin_indices = np.digitize(mzs, frames, right = True)
    mz_remainder = mzs - frames[bin_indices - 1]
    order = np.argsort(bin_indices, kind = 'stable')
    unique_bins, starts = np.unique(bin_indices[order], return_index = True)
    max_intensities = np.maximum.reduceat(intensities[order], starts)
    mz_remainder = mz_remainder * (intensities == max_intensities[np.searchsorted(unique_bins, bin_indices)])
    summed_intensities = np.add.reduceat(intensities[order], starts)
    max_mz_remainder = np.maximum.reduceat(mz_remainder[order], starts)
    binned_intensities[unique_bins - 1] = summed_intensities
    mz_diff[unique_bins - 1] = max_mz_remainder
    return binned_intensities, mz_diff


def ms1_mz_calibration(ms1, target_mzs, rt_centers, charges, mz_tolerance = 0.5, accurate = False):
    """estimates the MS1 m/z offset and spread from the most intense centroid near each singly charged precursor\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | target_mzs (array-like): (theoretical) precursor m/z values
    | rt_centers (array-like): retention time of each precursor
    | charges (array-like): charge of each precursor; only singly charged ones are used, as low-resolution MS1 merges the isotopes of the others
    | mz_tolerance (float): m/z tolerance within which to look for the centroid; default:0.5
    | accurate (bool): whether survey scans resolve the isotopes of every charge state (orbitrap, timsTOF); with fewer than 5 usable singly charged precursors,
    |                  all precursors then count, each by its most intense centroid within 20 ppm; default:False\n
    | Returns:
    | :-
    | Returns a tuple of (median m/z offset, half-width covering the m/z spread), or (0, mz_tolerance) with fewer than 5 usable precursors
    """
    ms1_rts, ms1_mzs, ms1_ints, ms1_offsets = ms1
    target_mzs, charges = np.asarray(target_mzs, dtype = np.float64), np.abs(np.asarray(charges, dtype = np.float64))
    nearest = np.clip(np.searchsorted(ms1_rts, np.asarray(rt_centers, dtype = np.float64)), 0, len(ms1_rts) - 1)
    # Runs of mostly multiply charged precursors (N-glycans, permethylated glycans in positive mode) fell back to (0, mz_tolerance), whose contiguous isotope
    # windows sum every ion within two m/z above an accurate survey scan's precursor; there, every charge state calibrates, within 20 ppm so no 13C peak counts
    for narrow in ((False, True) if accurate else (False,)):
        offsets = []
        for t in (range(len(target_mzs)) if narrow else np.where(charges <= 1)[0]):
            s0, s1 = ms1_offsets[nearest[t]], ms1_offsets[nearest[t] + 1]
            tol = 2e-5 * target_mzs[t] if narrow else mz_tolerance
            lo, hi = np.searchsorted(ms1_mzs[s0:s1], target_mzs[t] - tol), np.searchsorted(ms1_mzs[s0:s1], target_mzs[t] + tol)
            if hi > lo:
                offsets.append(ms1_mzs[s0 + lo + np.argmax(ms1_ints[s0 + lo:s0 + hi])] - target_mzs[t])
        if len(offsets) >= 5:
            break
    if len(offsets) < 5:
        return 0.0, mz_tolerance
    shift = float(np.median(offsets))
    return shift, min(mz_tolerance, 4 * 1.4826 * float(np.median(np.abs(np.array(offsets) - shift))))


def report_main_adduct(name, tables, lone = False):
    # What the main adduct set for a run explained, per ion: rows read as a charge carrier, peaks whose abundance holds the anion's ions (known only with MS1 and xic details).
    # One that explains none of its peaks is likely not the run's, and the app shows that line to the user
    peaks = sum(len(t) for t in tables)
    counts = {ion: sum(isinstance(a, str) and ion.rstrip('+-') in a for t in tables if 'adduct' in t.columns for a in t['adduct']) for ion in RUN_ADDUCTS.get()}
    if RUN_ANION.get() and any('xic' in t.columns and t.attrs.get('run_anion') for t in tables):
        counts[RUN_ANION.get()] = sum(isinstance(x, list) and any(o['ion'] for d in x for o in d['others']) for t in tables if 'xic' in t.columns for x in t['xic'])
    for ion, n in counts.items() if peaks else ():
        print(f"{name}: {ion} as main adduct: {n} of {peaks} peak(s)." if n else f"WARNING: {name}: none of {peaks} peak(s) shows {ion}, the main adduct set for this run; leaving it unset (Automatic in the app) may suit it better.")
    # (lone: glycan ions were read as adducts, whose rows count only beside the protonated ion of their glycan; where that leaves no peak, the adducts are likely the charge carriers)
    if lone and not peaks:
        print(f"WARNING: {name}: no glycan peak is kept, as the glycan ions were read as adducts (such as [M+Na]+), which count only beside the protonated ion of their glycan. If adduct ions "
              f"carry the charge here, as in most MALDI-TOF spectra, name them (adducts = ['Na+'], --adducts Na+, or the app's Main adduct).")


def anion_adduct_ions(charges, anion):
    """the ions of a glycan that carry an anion adduct: [M+HCO3]-, [M+HCO3-H]2-, [M+2HCO3]2-, [M+HCO3-2H]3-, [M+2HCO3-H]3-, [M+3HCO3]3-, ...\n
    | Arguments:
    | :-
    | charges (list): the charge states of the glycan
    | anion (string): anion of glycowork's adduct table, e.g., 'HCO3-'\n
    | Returns:
    | :-
    | Returns a list of (charge, mass added to the neutral glycan, name), as extract_xic_areas takes them in adduct_ions
    """
    name = anion.rstrip('-')
    return [(z, k * (mass_dict[anion] + PROTON_MASS), f"[M+{k if k > 1 else ''}{name}{'' if k == z else '-H' if z - k == 1 else f'-{z - k}H'}]{z if z > 1 else ''}-")
            for z in charges for k in range(1, z + 1)]


def ion_trace(ms1, mz, rt, half_width = 0.75, ppm = 7.0):
    """an ion's extracted chromatogram around a retention time: the highest peak within its m/z window, per survey scan\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | mz (float): m/z of the ion
    | rt (float): retention time at the trace's center
    | half_width (float): minutes on either side; default:0.75
    | ppm (float): half-width of the m/z window in ppm; default:7.0\n
    | Returns:
    | :-
    | Returns an array with one intensity per survey scan
    """
    rts, mzs, ints, offsets = ms1
    first, last = np.searchsorted(rts, rt - half_width), np.searchsorted(rts, rt + half_width)
    out = np.zeros(max(last - first, 0))
    # The window's lower end and the first value above its upper end, each as the lowest m/z of the scans' precision at or above it: numpy copies a scan it searches in another precision
    window = np.array([mz * (1 - ppm * 1e-6), np.nextafter(mz * (1 + ppm * 1e-6), np.inf)])
    bounds = window.astype(mzs.dtype)
    bounds = np.where(bounds < window, np.nextafter(bounds, np.inf), bounds)
    edges = offsets[first:last + 1].tolist()
    for n in range(len(out)):
        lo, hi = mzs[edges[n]:edges[n + 1]].searchsorted(bounds)
        if hi > lo:
            out[n] = ints[edges[n] + lo:edges[n] + hi].max()
    return out


def isolation_window_precursors(ms1, rt, mz, charge, width, min_share = 0.2, charges = range(2, 9), ppm = 10.0, averaged = 6, isotope_spacing = ISOTOPE_SPACING,
                                center = None):
    """the other precursors an MS2 scan isolated with its own (a chimeric spectrum): the isotope envelopes in its isolation window in the survey scan before it besides the
    precursor's, each with its charge (the most isotope peaks on either side of its strongest peak in the window, a tie to the higher charge), monoisotopic m/z
    (averaged_precursor_mz) and share (its intensity in the window over the precursor's). The window is centered on the precursor's most intense isotope peak, the peak the
    instrument isolated, as a file holds the window's width but not always its center. An envelope read again at another of its peaks (the precursor's own or one found
    before: the same charge, whole isotope steps apart within twice ppm, as averaged_precursor_mz walks down to the monoisotopic peak) is passed over\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | rt (float): retention time of the MS2 scan
    | mz (float): monoisotopic m/z of its precursor
    | charge (int): the precursor's charge
    | width (float): the isolation window's width in m/z
    | center (float): the window's center, for a data-independent window whose mz and charge are None; default:None (center on the precursor's isolated peak)
    | min_share (float): smallest share an envelope must have; default:0.2
    | charges (iterable): the charges an envelope may have; default:2 to 8
    | ppm (float): half-width of a peak's window; default:10.0
    | averaged (int): survey scans summed on either side for the monoisotopic m/z; default:6
    | isotope_spacing (float): spacing of the isotopes; default:ISOTOPE_SPACING\n
    | Returns:
    | :-
    | Returns a list of (monoisotopic m/z, charge, share), the envelope with the strongest peak in the window first
    """
    rts, mzs, ints, offsets = ms1
    s = max(int(np.searchsorted(rts, rt)) - 1, 0)
    scan_mz, scan_int = mzs[offsets[s]:offsets[s + 1]], ints[offsets[s]:offsets[s + 1]]
    used, out = np.zeros(len(scan_mz), dtype = bool), []

    def envelope(mono, z):
        # the scan's peaks of an envelope, from one isotope step below its monoisotopic m/z to ten above
        targets = mono + np.arange(-1, 11) * isotope_spacing / z
        lo, hi = np.searchsorted(scan_mz, targets * (1 - ppm * 1e-6)), np.searchsorted(scan_mz, targets * (1 + ppm * 1e-6), side = 'right')
        mask = np.zeros(len(scan_mz), dtype = bool)
        for a, b in zip(lo, hi):
            mask[a:b] = True
        return mask

    def same(mono, z, seen):
        # one envelope read at another of its peaks: the same charge and a whole number of isotope steps apart, within twice ppm (an averaged m/z lies some ppm off a scan's peaks)
        for other, other_z in seen:
            steps = (mono - other) * z / isotope_spacing
            if z == other_z and abs(steps) <= 11 and abs(mono - other - round(steps) * isotope_spacing / z) <= 2 * ppm * 1e-6 * mono:
                return True
        return False

    if mz is None:
        # a data-independent window: no precursor of its own to centre on or measure against, but the file holds the centre, so take it as given, keep every
        # envelope in the window and express each share against the window's whole intensity
        if center is None:
            raise ValueError("isolation_window_precursors needs either a precursor m/z or, for a DIA window, its center")
        window = (scan_mz >= center - width / 2) & (scan_mz <= center + width / 2)
        total = float(scan_int[window].sum())
        seen = []
    else:
        own = envelope(mz, charge)
        if not own.any():
            return out
        # the isolated peak is the strongest of the precursor's from its monoisotopic one up
        peaks = own & (scan_mz >= mz * (1 - ppm * 1e-6))
        center = scan_mz[peaks][np.argmax(scan_int[peaks])] if peaks.any() else mz
        window = (scan_mz >= center - width / 2) & (scan_mz <= center + width / 2)
        total = float(scan_int[own & window].sum())
        used |= own
        seen = [(mz, charge)]
    if total <= 0:
        return out
    for p in np.flatnonzero(window & ~used)[np.argsort(-scan_int[window & ~used], kind = 'stable')]:
        if used[p]:
            continue
        found = []
        for z in charges:
            steps = 0
            for direction in (1, -1):
                for step in range(1, 4):
                    target = scan_mz[p] + direction * step * isotope_spacing / z
                    k = int(np.searchsorted(scan_mz, target * (1 - ppm * 1e-6)))
                    if k >= len(scan_mz) or scan_mz[k] > target * (1 + ppm * 1e-6):
                        break
                    steps += 1
            found.append((steps, z))
        steps, z = max(found)
        used[p] = True
        if not steps:
            continue
        mono = averaged_precursor_mz(ms1, rt, float(scan_mz[p]), z, averaged, isotope_spacing)
        mask = envelope(mono, z) | envelope(float(scan_mz[p]), z)
        mask[p] = True
        if same(mono, z, seen):
            used |= mask
            continue
        seen.append((mono, z))
        share = float(scan_int[mask & window & ~used].sum() + scan_int[p]) / total
        used |= mask
        if share >= min_share:
            out.append((float(mono), int(z), share))
    return out


def coeluting_lighter_ion(ms1, mz, charge, rt, mass_delta, min_height = 0.02, min_r = 0.8):
    """whether an ion has a partner mass_delta lighter at the same charge that co-elutes with it, as an adduct has its protonated form\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | mz (float): monoisotopic m/z of the ion
    | charge (int): its charge
    | rt (float): its retention time
    | mass_delta (float): how much lighter the partner is, in Da
    | min_height (float): lowest apex of the partner, as a share of the ion's apex; default:0.02
    | min_r (float): lowest correlation of the two traces; default:0.8\n
    | Returns:
    | :-
    | Returns True if such a partner is there
    """
    hit = ion_trace(ms1, mz, rt)
    if len(hit) < 5 or hit.max() <= 0:
        return False
    partner = ion_trace(ms1, mz - mass_delta / charge, rt)
    if partner.max() < min_height * hit.max() or (partner > 0).sum() < 3:
        return False
    return bool(np.corrcoef(hit, partner)[0, 1] >= min_r)


def isotope_distribution(atoms, peaks = 4):
    """abundances of the first isotope peaks of a molecule, M, M+1, ..., from its atoms\n
    | Arguments:
    | :-
    | atoms (dict or string): element counts ({'C': 62, ...}), or an elemental formula such as 'C62H104N4O46'
    | peaks (int): how many peaks, from the monoisotopic one; default:4\n
    | Returns:
    | :-
    | Returns an array of the abundances of M, M+1, ... (not normalized)
    """
    pairs = atoms.items() if isinstance(atoms, dict) else [(el, int(k or 1)) for el, k in re.findall(r'([A-Z][a-z]?)(\d*)', atoms)]
    dist = np.array([1.0])
    for el, k in pairs:
        for _ in range(k):
            dist = np.convolve(dist, ISOTOPE_ABUNDANCES.get(el, [1.0]))[:peaks]
    return dist


def envelope_dotp(ms1, mz, charge, rt, distribution, mz_calibration = None, scans = 2, ppm = 10.0):
    """how well an ion's isotope envelope in the survey scans matches the expected one: its peaks M, M+1, ... within ppm, summed over the survey scans within scans of rt, as a dot
    product with distribution. Separates analytes transferred between runs from m/z-shifted decoys and from analytes absent from the run (on glycopeptides: >= 0.9 kept
    held-out glycopeptide recall at 0.946 and cut decoys 1.5% -> 0.1%, true absences 2.9% -> 0.4%)\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | mz (float): monoisotopic m/z of the ion
    | charge (int): its charge
    | rt (float): retention time to read the envelope at (the apex)
    | distribution (array-like): expected abundances of M, M+1, ... (isotope_distribution)
    | mz_calibration (tuple): (m/z offset, half-width) from ms1_mz_calibration, of which the offset is applied; default:None
    | scans (int): survey scans on either side summed with the nearest one; default:2
    | ppm (float): half-width of each isotope window; default:10.0\n
    | Returns:
    | :-
    | Returns the dot product, 0 without signal
    """
    ms1_rts, ms1_mzs, ms1_ints, ms1_offsets = ms1
    distribution = np.asarray(distribution, dtype = np.float64)
    centers = mz + (mz_calibration[0] if mz_calibration is not None else 0.0) + np.arange(len(distribution)) * ISOTOPE_SPACING / abs(charge or 1)
    found, i = np.zeros(len(distribution)), int(np.argmin(np.abs(ms1_rts - rt)))
    for s in range(max(i - scans, 0), min(i + scans + 1, len(ms1_rts))):
        scan_mzs, scan_ints = ms1_mzs[ms1_offsets[s]:ms1_offsets[s + 1]], ms1_ints[ms1_offsets[s]:ms1_offsets[s + 1]]
        lo, hi = np.searchsorted(scan_mzs, centers * (1 - ppm * 1e-6)), np.searchsorted(scan_mzs, centers * (1 + ppm * 1e-6), side = 'right')
        found += [scan_ints[a:b].sum() for a, b in zip(lo, hi)]
    norm = np.linalg.norm(found) * np.linalg.norm(distribution)
    return float(found @ distribution / norm) if norm > 0 else 0.0


def envelope_reading(ms1, mz, charge, rt, lighter, heavier, steps = 1, scans = 3, ppm = 10.0, margin = 0.05):
    """which of two readings of one precursor, steps isotope steps apart, its survey-scan envelope supports (e.g. Neu5Ac against two dHex, Neu5Gc against Hex + dHex: 1.02 Da):
    the observed peaks from one step below the lighter reading's monoisotopic m/z upwards, summed over the survey scan before rt and scans on either side, against each reading's
    own isotope distribution placed at its monoisotopic peak, as cosines (on glycopeptides: where 449 spectra held two readings one to three sialic acids apart, it
    decided 289 and sided with the retention-time lane in 260 of 262; a reading 1.02 Da lighter that nobody made it rejected in 362 of 376)\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | mz (float): monoisotopic m/z of the lighter reading
    | charge (int): the precursor's charge
    | rt (float): retention time of the MS2 spectrum
    | lighter (array-like): expected abundances of M, M+1, ... of the lighter reading (isotope_distribution); the envelope is read over one more peak than it has
    | heavier (array-like): expected abundances of M, M+1, ... of the heavier reading, whose M lies steps above the lighter one's
    | steps (int): isotope steps between the two readings; default:1
    | scans (int): survey scans on either side of the one before rt; default:3
    | ppm (float): half-width of each isotope window, whose most intense peak counts; default:10.0
    | margin (float): how much better one cosine must be to decide; default:0.05\n
    | Returns:
    | :-
    | Returns 'lighter' or 'heavier', 'tie' when neither is margin better, or None without signal at M to the last peak
    """
    ms1_rts, ms1_mzs, ms1_ints, ms1_offsets = ms1
    lighter, heavier = np.asarray(lighter, dtype = np.float64), np.asarray(heavier, dtype = np.float64)
    width = len(lighter) + 1
    targets = mz + np.arange(-1, width - 1) * ISOTOPE_SPACING / abs(charge or 1)
    found, center = np.zeros(width), max(int(np.searchsorted(ms1_rts, rt)) - 1, 0)
    for s in range(max(center - scans, 0), min(center + scans + 1, len(ms1_rts))):
        scan_mzs, scan_ints = ms1_mzs[ms1_offsets[s]:ms1_offsets[s + 1]], ms1_ints[ms1_offsets[s]:ms1_offsets[s + 1]]
        lo, hi = np.searchsorted(scan_mzs, targets * (1 - ppm * 1e-6)), np.searchsorted(scan_mzs, targets * (1 + ppm * 1e-6), side = 'right')
        for j in np.flatnonzero(hi > lo):
            found[j] += scan_ints[lo[j]:hi[j]].max()
    if found[1:].sum() <= 0:
        return None
    expected_lighter = np.concatenate([[0.0], lighter])
    expected_heavier = np.concatenate([np.zeros(1 + steps), heavier])[:width]
    expected_heavier = np.pad(expected_heavier, (0, width - len(expected_heavier)))
    cosine = lambda e: float(found @ e / (np.linalg.norm(found) * np.linalg.norm(e) + 1e-12))
    a, b = cosine(expected_lighter), cosine(expected_heavier)
    return 'lighter' if a > b + margin else 'heavier' if b > a + margin else 'tie'


def fit_rt_drift(rts, diffs, acidic = None):
    """how a run's retention times drift against another run's, from anchor analytes found once in both (as LaCyTools and GlycReSoft align runs on what they share). On PGC
    it can grow with retention time and with every charged residue (sialic acids, sulfates, phosphates), so with at least 10 anchors it is a + b * RT + c * acidic residues
    (robust least squares; each term only where the anchors span it), else the median difference over at least 3 anchors. Only a consistent drift is fitted: anchors of
    replicate runs scatter by at most ~0.5 min around their median difference, those of runs from different LC set-ups by ~2 min (median absolute deviation)\n
    | Arguments:
    | :-
    | rts (array-like): the anchors' retention times in this run
    | diffs (array-like): the other run's minus this run's retention time, per anchor
    | acidic (array-like): charged residues of each anchor (acidic_count); default:None (none)\n
    | Returns:
    | :-
    | Returns (a, b, c, lowest and highest anchor RT, most acidic residues, median absolute residual) for rt_drift, or None with fewer than 3 anchors or a median absolute
    | deviation above 1 min
    """
    rts, y = np.asarray(rts, dtype = float), np.asarray(diffs, dtype = float)
    n_acid = np.zeros(len(y)) if acidic is None else np.asarray(acidic, dtype = float)
    if len(y) < 3 or np.median(np.abs(y - np.median(y))) > 1:
        return None
    # An anchor beyond Tukey's rejection point (4.685 robust SDs) from the median difference of its acid group (anchors with and without charged residues, each
    # group of at least 3, as sialic acids shift on PGC) is an analyte paired across two of its isomer peaks, not drift: it goes before the terms are chosen and
    # fitted, as such an anchor at the end of the gradient has the leverage to pull the robust fit through itself (two anchors 18 and 21 min off, beside eight
    # within 1.5 min, gave a slope that moved a run's late rows by 20 min, and stretched the anchors' RT span that admits the term)
    acid = n_acid > 0
    center = np.where(acid, np.median(y[acid]) if acid.sum() >= 3 else np.median(y), np.median(y[~acid]) if (~acid).sum() >= 3 else np.median(y))
    inlier = np.abs(y - center) <= 4.685 * (1.4826 * np.median(np.abs(y - center)) + 0.01)
    if inlier.sum() >= 3:
        rts, y, n_acid = rts[inlier], y[inlier], n_acid[inlier]
    use_rt = bool(len(y) >= 10 and np.percentile(rts, 90) - np.percentile(rts, 10) >= 5)
    use_acid = bool(len(y) >= 10 and (n_acid == 0).sum() >= 3 and (n_acid > 0).sum() >= 3)
    beta, resid = np.array([np.median(y)]), y - np.median(y)
    if use_rt or use_acid:
        # Iteratively reweighted least squares from the median, Huber then Tukey's biweight, so a mismatched anchor (often at the end of the gradient, where it pulls
        # hardest) ends up with no weight; the model replaces the median only if its anchors scatter less around it
        X, r = np.column_stack([np.ones(len(y))] + [rts] * use_rt + [n_acid] * use_acid), resid
        for it in range(30):
            u = np.abs(r) / (1.4826 * np.median(np.abs(r)) + 0.01)
            w = np.sqrt(np.clip(1.345 / np.maximum(u, 1e-9), 0, 1) if it < 20 else np.clip(1 - (u / 4.685) ** 2, 0, None) ** 2)
            fit = np.linalg.lstsq(X * w[:, None], y * w, rcond = None)[0]
            r = y - X @ fit
        if np.median(np.abs(r)) < np.median(np.abs(resid)):
            beta, resid = fit, r
        else:
            use_rt = use_acid = False
    coefs = iter(beta[1:])
    return (float(beta[0]), float(next(coefs)) if use_rt else 0.0, float(next(coefs)) if use_acid else 0.0, rts.min(), rts.max(), n_acid.max(),
            float(np.median(np.abs(resid))))


def fit_rt_drift_to_peaks(run, references, start = None, tolerance = 0.15):
    """how a run's retention times drift against other runs, from all peaks of the masses they share instead of a few analytes named alike and found once in both,
    which isomers and anomers pair wrongly (a run of unreduced N-glycans 0.5 min early came out 0.9 min early, another 3 min late). Peaks of one mass match by RT
    and by the share of the mass's abundance each holds, as a shift by the distance between two isomers puts the large peak of one run on the small one of the other\n
    | Arguments:
    | :-
    | run (tuple): the run's peaks as arrays (mass label, RT, share of the mass's abundance, acidic residues)
    | references (list): the peaks of each other run as such a tuple, on one clock; peaks of a mass less than 0.1 min from the next are one, their shares averaged over the runs
    | start (tuple): model of fit_rt_drift to start from, beside no drift and shifts up to 30 min, also with up to 2 min per acidic residue; default:None
    | tolerance (float): SD in minutes of matching peaks' RT difference; default:0.15\n
    | Returns:
    | :-
    | Returns a model of fit_rt_drift for rt_drift: the one under which most peaks lie on their counterpart, if they do for at least 5 masses and 1.2 times as well as
    | the best one for references with their masses mixed up (which 1% of such references pass themselves); else start
    """
    masses, rts, shares, acidic = run
    ref_masses, ref_rts, ref_shares = (np.concatenate([r[k] for r in references]) for k in range(3))
    order = np.lexsort((ref_rts, ref_masses))
    ref_masses, ref_rts, ref_shares = ref_masses[order], ref_rts[order], ref_shares[order] / len(references)
    first = np.r_[True, (np.diff(ref_masses) != 0) | (np.diff(ref_rts) > 0.1)]
    peak = np.cumsum(first) - 1
    pooled = np.bincount(peak, ref_shares)
    ref_masses, ref_rts = ref_masses[first], np.bincount(peak, ref_shares * ref_rts) / np.maximum(pooled, 1e-12)
    if len(np.intersect1d(masses, ref_masses)) < 5:
        return start

    def best_model(ref_masses, start):
        # The model with the best score (each pair of peaks counts by the shares of both and by their distance under the model), its score and the masses it matches
        i, j = np.nonzero(masses[:, None] == ref_masses[None, :])
        x, acid, diffs, weights = rts[i], acidic[i], ref_rts[j] - rts[i], np.sqrt(shares[i] * pooled[j])
        score = lambda model: float((weights * np.exp(-0.5 * ((diffs - rt_drift(model, x, acid)) / tolerance) ** 2)).sum())
        # Shifts of -30 to 30 min in steps of 0.05: the best, the best more than 0.3 min from it, and the best with a drift per acidic residue on top (that of sialylated
        # glycans between two columns or batches can be 1.6 min per residue where neutral glycans move 0.3), which has to win by 5%
        kernel, found = np.exp(-0.5 * (np.arange(-15, 16) * 0.05 / tolerance) ** 2), []
        for c in np.r_[0, np.arange(2, 11) * 0.2, np.arange(-10, -1) * 0.2] if np.ptp(acid) > 0 else (0.0,):
            steps = np.round((diffs - c * acid) / 0.05).astype(int) + 615
            inside = (steps >= 0) & (steps < 1231)
            votes = np.convolve(np.bincount(steps[inside], weights[inside], minlength = 1231), kernel, mode = 'valid')
            found.append((votes.max(), np.argmax(votes), c))
            if c == 0:
                votes[max(found[0][1] - 6, 0):found[0][1] + 7] = -1
                found.append((votes.max(), np.argmax(votes), c))
        starts = [(0.0, 0.0, 1)] + [((k - 600) * 0.05, c, 1 if c == 0 else 1.05) for _, k, c in found[:2] + sorted(found[2:], key = lambda f: -f[0])[:1]]
        best, best_score = None, -1.0
        for origin, margin in ([(start, 1)] if start is not None else []) + [((float(shift), 0.0, float(c), float(rts.min()), float(rts.max()), float(acidic.max()), tolerance), margin)
                                                                            for shift, c, margin in starts]:
            model = origin
            # Each peak's best counterpart in a window narrowing from 1 to 0.2 min, and the drift refitted to these pairs
            for window in np.geomspace(1.0, 0.2, 3):
                left = diffs - rt_drift(model, x, acid)
                value = np.where(np.abs(left) <= window, weights * np.exp(-0.5 * (left / window) ** 2), 0)
                ranked = np.lexsort((-value, i))
                pairs = ranked[np.r_[True, i[ranked][1:] != i[ranked][:-1]]]
                pairs = pairs[value[pairs] > 0]
                fitted = fit_rt_drift(x[pairs], diffs[pairs], acid[pairs]) if len(pairs) >= 5 else None
                if fitted is None:
                    break
                model = fitted
            for candidate in (origin, model):
                if (s := score(candidate) / margin) > best_score + 1e-9:
                    best, best_score = candidate, s
        return best, best_score, len(np.unique(masses[i][(np.abs(diffs - rt_drift(best, x, acid)) <= 2 * tolerance) & (weights >= 0.3)]))

    model, model_score, matched = best_model(ref_masses, start)
    # (each mass with the peaks of the one eluting next, and of the one two before it)
    names, name = np.unique(ref_masses, return_inverse = True)
    by_rt = np.argsort([np.median(ref_rts[name == k]) for k in range(len(names))], kind = 'stable')
    place = np.argsort(by_rt)[name]
    chance = max(best_model(names[by_rt[(place + k) % len(names)]], None)[1] for k in (1, -2))
    return model if matched >= 5 and model_score >= 1.2 * chance else start


def transfer_features(ms1, target_mzs, rt_centers, charges, formulas, apex_tolerance = 0.15, mz_calibration = None, min_dotp = 0.9, isotopes = 3, other_charges = None,
                      mode = 'negative', decoys = 0, seed = 0):
    """finds analytes identified in other runs in this run's survey scans (match between runs): a genuine peak (extract_xic_areas' search_window test) within twice
    apex_tolerance of the predicted RT, its apex within apex_tolerance of it, and an isotope envelope at the apex with an envelope_dotp of at least min_dotp. Measured on
    glycopeptides (held out from runs that identified them, predicted RT from fit_rt_drift and apex_tolerance = 2 x its median absolute residual, between 0.15
    and 0.5 min): injections of one digest recall 0.946, m/z-shifted decoys 0.04%; human serum samples recall 0.679, decoys 0.50%, and areas of transfers in curated peaks r 0.897
    against the curators' Skyline areas\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | target_mzs (array-like): monoisotopic m/z of each analyte
    | rt_centers (array-like): its predicted retention time in this run
    | charges (array-like): its charge
    | formulas (list): its elemental formula (or anything extract_xic_areas' glycans takes as a whole molecule), for the expected envelope and the isotope share of the area
    | apex_tolerance (float): largest distance of the apex from the prediction, in minutes; peaks are searched within twice this; default:0.15
    | mz_calibration (tuple): (m/z offset, half-width) from ms1_mz_calibration; default:None
    | min_dotp (float): lowest envelope_dotp at the apex; default:0.9
    | isotopes (int): isotope peaks summed on top of the monoisotopic one, and compared beyond it; default:3
    | other_charges (list): as in extract_xic_areas; default:None
    | mode (string): ion mode; default:'negative'
    | decoys (int): so many m/z-shifted decoys per analyte (+-3 to 12 Da, at its predicted RT) go through the same test; default:0
    | seed (int): seed of the decoy shifts; default:0\n
    | Returns:
    | :-
    | Returns a dict of arrays 'area', 'apex' (RT), 'dotp', and 'accepted', and with decoys the share of decoys accepted as 'decoy_rate'
    """
    target_mzs, rt_centers = np.asarray(target_mzs, dtype = np.float64), np.asarray(rt_centers, dtype = np.float64)
    charges = np.maximum(np.abs(np.asarray(charges, dtype = np.float64)), 1)
    expected = [isotope_distribution(f, isotopes + 1) for f in formulas]

    def found(mzs):
        areas, apex, _, genuine = extract_xic_areas(ms1, mzs, rt_centers, charges, search_window = 2 * apex_tolerance, isotopes = isotopes, mz_calibration = mz_calibration,
                                                   glycans = list(formulas), other_charges = other_charges, mode = mode)
        dotp = np.array([envelope_dotp(ms1, m, z, t, d, mz_calibration) if g and np.isfinite(t) else 0.0 for m, z, t, d, g in zip(mzs, charges, apex, expected, genuine)])
        return areas, apex, dotp, genuine & (np.abs(apex - rt_centers) <= apex_tolerance) & (dotp >= min_dotp)

    areas, apex, dotp, accepted = found(target_mzs)
    out = {'area': np.where(accepted, areas, 0.0), 'apex': apex, 'dotp': dotp, 'accepted': accepted}
    if decoys and len(target_mzs):
        rng, passed = np.random.default_rng(seed), []
        for _ in range(decoys):
            passed.append(found(target_mzs + rng.uniform(3.0, 12.0, len(target_mzs)) * rng.choice([-1, 1], len(target_mzs)) / charges)[3])
        out['decoy_rate'] = float(np.mean(passed))
    return out


def extract_xic_areas(ms1, target_mzs, rt_centers, charges = None, rt_window = 1.0, mz_tolerance = 0.5, search_window = 0,
                      isotopes = 3, weights = None, mz_calibration = None, glycans = None, sample_prep = 'underivatized', other_charges = None, mode = 'negative',
                      details = None, adduct_ions = None, adduct_peak = False):
    """integrates the MS1 isotope envelope of each precursor over its own chromatographic peak\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | target_mzs (array-like): monoisotopic precursor m/z values to extract XICs for
    | rt_centers (array-like): retention time of each precursor (MS2 or consensus RT)
    | charges (array-like): charge of each precursor, which sets the isotope spacing; default:None (all singly charged)
    | rt_window (float): maximal distance (in minutes) of a peak boundary from the apex; default:1.0
    | mz_tolerance (float): largest m/z half-width of an isotope window; default:0.5
    | search_window (float): if > 0, the apex is the highest point within this many minutes of rt_center and its genuineness is checked (MS1 gap filling), else the apex is reached by climbing uphill from rt_center; default:0
    | isotopes (int or array-like): number of isotope peaks summed on top of the monoisotopic one, for every target or per target; default:3
    | weights (array-like): if given, precursors that land on the same peak (same apex and m/z) split its area in proportion to these instead of each claiming all of it; default:None
    | mz_calibration (tuple): (m/z offset, half-width) from ms1_mz_calibration; default:None (estimated from the targets)
    | glycans (list): if given, each area is divided by the share of the glycan's molecules within the summed isotope peaks (computed from its elemental formula; None entries are interpolated by mass); a composition or an element formula counts as the whole molecule, e.g., a glycopeptide as get_formula('H5N4', peptide = 'EEQYNSTYR'); default:None
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated, for the elemental formula; default:'underivatized'
    | other_charges (list): if given, per target the other charge states of its molecule whose envelopes are added if they co-elute with it (over its peak); default:None
    | mode (string): ion mode, which sets the charge carrier of other_charges; default:'negative'
    | adduct_ions (list): if given, per target the adduct ions of its molecule, as (charge, mass added to the neutral glycan, name), whose envelopes are added if they co-elute with it (over its peak); default:None
    | adduct_peak (bool): with adduct_ions of an anion the run is known to carry, find each target's peak on the sum of its own trace and theirs, and judge each adduct ion against the sum of the others; default:False
    | details (list): if given, one dict per target is appended that shows how its area was integrated: the summed envelope trace ('times', 'trace', from
    |                 rt_window before to rt_window after the scans searched), 'left'/'apex'/'right' as indices into it (-1 if not integrated), 'baseline',
    |                 'area' (before 'scale', the area split and isotope share applied after), the m/z 'windows', the survey scan at the apex ('scan'), and
    |                 'others' (other_charges with their traces, r and whether they were added, and the adduct_ions added, named by 'ion'); default:None\n
    | Returns:
    | :-
    | Returns an array of integrated XIC areas, one per target m/z; with search_window, a tuple of (areas, apex RTs, apex intensities, whether the apex is a genuine peak)
    """
    ms1_rts, ms1_mzs, ms1_ints, ms1_offsets = ms1
    target_mzs = np.asarray(target_mzs, dtype = np.float64)
    rt_centers = np.asarray(rt_centers, dtype = np.float64)
    charges = np.ones(len(target_mzs)) if charges is None else np.maximum(np.abs(np.asarray(charges, dtype = np.float64)), 1)
    isotopes = np.full(len(target_mzs), isotopes, dtype = int) if np.ndim(isotopes) == 0 else np.asarray(isotopes, dtype = int)
    shift, half_width = mz_calibration if mz_calibration is not None else ms1_mz_calibration(ms1, target_mzs, rt_centers, charges, mz_tolerance = mz_tolerance)
    spacing = ISOTOPE_SPACING / charges
    # Where the MS1 m/z spread is a sizeable part of the isotope spacing (e.g., ion traps, which also merge the isotopes of multiply charged ions), the isotope windows touch; otherwise each isotope gets its own narrow window
    widths = np.where(half_width >= 0.2 * spacing, 0.5 * spacing, np.maximum(half_width, 5e-6 * target_mzs))
    # Binary search for RT window boundaries instead of boolean masking all scans per target
    scan_starts = np.searchsorted(ms1_rts, rt_centers - search_window - rt_window)
    scan_ends = np.searchsorted(ms1_rts, rt_centers + search_window + rt_window, side = 'right')
    areas, apex_rts, apex_ints = np.zeros(len(target_mzs)), np.full(len(target_mzs), np.nan), np.zeros(len(target_mzs))
    is_peak, apex_scans = np.zeros(len(target_mzs), dtype = bool), np.full(len(target_mzs), -1)
    # Each survey scan as its m/z values and cumulative intensities, so the intensity within an m/z window is one difference, and the scans as one array of
    # (scan, m/z) in lexicographic order (complex numbers sort by real part, then imaginary part), so a target's windows in all its scans are found by one search:
    # one search per scan took 1.1 million searchsorted calls for the 817 glycopeptide features of two LAMP-1 runs. Only the scans some target reaches are indexed, at 24 bytes per peak
    finite = rt_centers[np.isfinite(rt_centers)]
    lo_scan, hi_scan = (int(np.searchsorted(ms1_rts, finite.min() - search_window - 2 * rt_window)),
                        int(np.searchsorted(ms1_rts, finite.max() + search_window + 2 * rt_window, side = 'right'))) if len(finite) else (0, 0)
    o0, o1 = ms1_offsets[lo_scan], ms1_offsets[hi_scan]
    scan_keys = np.empty(o1 - o0, dtype = np.complex128)
    scan_keys.real = np.repeat(np.arange(hi_scan - lo_scan, dtype = np.float64), np.diff(ms1_offsets[lo_scan:hi_scan + 1]).astype(np.intp))
    scan_keys.imag = ms1_mzs[o0:o1]
    # each scan's cumulative intensities after a 0 of its own, so scan si's window at position p of scan_keys sums from cum[p + si - lo_scan]
    cum = np.zeros(o1 - o0 + hi_scan - lo_scan, dtype = np.float64)
    for si in range(lo_scan, hi_scan):
        p0, p1 = ms1_offsets[si], ms1_offsets[si + 1]
        cum[p0 - o0 + si - lo_scan + 1:p1 - o0 + si - lo_scan + 1] = np.cumsum(ms1_ints[p0:p1], dtype = np.float64)

    def xic(centers, width, s0, s1):
        # the summed intensity within width of each of the centers, in each survey scan from s0 to s1
        scans = np.arange(s0 - lo_scan, s1 - lo_scan)[:, None]
        query = np.empty((len(scans), 2 * len(centers)), dtype = np.complex128)
        query.real, query.imag = scans, np.concatenate([centers + width, centers - width])[None, :]
        pos = np.searchsorted(scan_keys, query) + scans
        return (cum[pos[:, :len(centers)]] - cum[pos[:, len(centers):]]).sum(axis = 1)

    records = [{'mz': float(target_mzs[t]), 'charge': int(charges[t]), 'rt': float(rt_centers[t]), 'times': np.zeros(0, dtype = np.float32), 'trace': np.zeros(0, dtype = np.float32),
                'left': -1, 'apex': -1, 'right': -1, 'baseline': 0.0, 'area': 0.0, 'windows': [], 'scan': None, 'others': []} for t in range(len(target_mzs))] if details is not None else None
    for t in range(len(target_mzs)):
        s0, s1 = scan_starts[t], scan_ends[t]
        if s1 - s0 < 3:
            continue
        rts = ms1_rts[s0:s1]
        ints_arr = xic(target_mzs[t] + shift + spacing[t] * np.arange(isotopes[t] + 1), widths[t], s0, s1)
        neutral = (target_mzs[t] - (-1 if mode == 'negative' else 1) * PROTON_MASS) * charges[t]
        other_ions = []
        for z, added, ion in [(z, 0.0, None) for z in (other_charges[t] if other_charges is not None else [])] + (adduct_ions[t] if adduct_ions is not None else []):
            mz, sp = (neutral + added) / z + (-1 if mode == 'negative' else 1) * PROTON_MASS, ISOTOPE_SPACING / z
            width = 0.5 * sp if half_width >= 0.2 * sp else max(half_width, 5e-6 * mz)
            other_ions.append((z, ion, mz, sp, width, xic(mz + shift + sp * np.arange(isotopes[t] + 1), width, s0, s1)))
        # A glycan that also ionizes as adducts of the run's anion has its peak found on the sum of its own ion and those adduct ions: its own ion can be its
        # weakest (a large neutral N-glycan's [M-2H]2- in ammonium bicarbonate, a third of its [M+2HCO3]2-), near noise in a weak run, where a peak found on it
        # alone lost every adduct ion of the glycan in one replicate and kept them in the other
        own_arr = ints_arr
        if adduct_peak and any(ion is not None for _, ion, _, _, _, _ in other_ions):
            ints_arr = own_arr + np.sum([trace for _, ion, _, _, _, trace in other_ions if ion is not None], axis = 0)
        # Smoothing (sigma of 0.05 min, at least 0.7 scans) only steers apex and boundary finding; the area comes from the raw trace. Survey scans
        # sharing a retention time (one per ion mobility scan) gave a zero median step and an infinite sigma, so only real steps count
        steps = np.diff(rts)
        sigma = max(0.7, 0.05 / np.median(steps[steps > 0])) if (steps > 0).any() else 0.7
        kernel = np.exp(-0.5 * (np.arange(-int(3 * sigma), int(3 * sigma) + 1) / sigma) ** 2)
        smooth = np.convolve(np.pad(ints_arr, len(kernel) // 2, mode = 'edge'), kernel / kernel.sum(), mode = 'valid')
        if search_window:
            candidates = np.where(np.abs(rts - rt_centers[t]) <= search_window)[0]
            if not len(candidates):
                continue
            apex = candidates[np.argmax(ints_arr[candidates])]
            # A genuine peak has its apex inside the search window (not the flank of a neighbor), signal in at least 3 consecutive scans, and 3x the median within rt_window of it
            first, last = apex, apex
            while first > 0 and ints_arr[first - 1] > 0:
                first -= 1
            while last < len(ints_arr) - 1 and ints_arr[last + 1] > 0:
                last += 1
            background = np.median(ints_arr[np.abs(rts - rts[apex]) <= rt_window])
            if widths[t] == 0.5 * spacing[t]:
                # Where the isotope windows touch (ion-trap survey scans), the background is the trace within twice rt_window outside the peak's own extent (down to
                # half its height, or to the valley towards a neighbouring maximum), as finalise_predictions' orphan test reads it there: a peak wider than
                # a minute (PGC, slow survey cycles) raised the median it was measured against itself, so the broad peaks of glycans that other files
                # fragmented stood at 1.5-2.6x and were never filled
                before = np.flatnonzero((smooth[:apex] < 0.5 * smooth[apex]) | (smooth[:apex] > smooth[1:apex + 1]))
                after = apex + 1 + np.flatnonzero((smooth[apex + 1:] < 0.5 * smooth[apex]) | (smooth[apex + 1:] > smooth[apex:-1]))
                outside = (np.abs(rts - rts[apex]) <= 2 * rt_window) & ((np.arange(len(rts)) <= before.max(initial = -1)) | (np.arange(len(rts)) >= after.min(initial = len(rts))))
                background = np.median(ints_arr[outside]) if outside.sum() >= 3 else background
            is_peak[t] = candidates[0] < apex < candidates[-1] and last - first >= 2 and ints_arr[apex] >= 3 * background
            apex_rts[t], apex_ints[t] = rts[apex], ints_arr[apex]
        else:
            apex = np.argmin(np.abs(rts - rt_centers[t]))
        # Climb to the top of the peak the precursor sits on, then walk down both flanks to a valley (splitting co-eluting isomers), 1% of the peak height, or rt_window.
        # On the top 30% of a peak a rise of up to 10% above the lowest point so far is ripple, not a valley, as it cut flat-topped peaks (an overloaded column) short
        while 0 < apex < len(smooth) - 1 and max(smooth[apex - 1], smooth[apex + 1]) > smooth[apex]:
            apex += 1 if smooth[apex + 1] > smooth[apex - 1] else -1
        baseline = np.percentile(ints_arr, 10)
        cut = baseline + 0.01 * (smooth[apex] - baseline)
        left, right, top, low = apex, apex, baseline + 0.7 * (smooth[apex] - baseline), smooth[apex]
        while left > 0 and rts[apex] - rts[left - 1] <= rt_window and (smooth[left - 1] <= smooth[left] or (low >= top and smooth[left - 1] <= 1.1 * low)) and smooth[left] > cut:
            left -= 1
            low = min(low, smooth[left])
        low = smooth[apex]
        while right < len(smooth) - 1 and rts[right + 1] - rts[apex] <= rt_window and (smooth[right + 1] <= smooth[right] or (low >= top and smooth[right + 1] <= 1.1 * low)) and smooth[right] > cut:
            right += 1
            low = min(low, smooth[right])
        own_baseline = np.percentile(own_arr, 10)
        areas[t], apex_scans[t] = _trapezoid(np.clip(own_arr[left:right + 1] - own_baseline, 0, None), rts[left:right + 1]), s0 + apex
        if records is not None:
            # The trace again from rt_window before to rt_window after the scans searched, which shows the neighboring peaks, and the survey scan at the
            # apex around the envelope; indices point into this view
            v0, v1 = np.searchsorted(ms1_rts, rts[0] - rt_window), np.searchsorted(ms1_rts, rts[-1] + rt_window, side = 'right')
            centers = target_mzs[t] + shift + spacing[t] * np.arange(isotopes[t] + 1)
            a0, a1 = ms1_offsets[s0 + apex], ms1_offsets[s0 + apex + 1]
            near = np.abs(ms1_mzs[a0:a1] - centers.mean()) <= (isotopes[t] / 2 + 2) * spacing[t]
            records[t].update(times = ms1_rts[v0:v1].astype(np.float32), trace = xic(centers, widths[t], v0, v1).astype(np.float32), left = int(s0 - v0 + left),
                              apex = int(s0 - v0 + apex), right = int(s0 - v0 + right), baseline = float(own_baseline), area = float(areas[t]),
                              windows = [(float(c - widths[t]), float(c + widths[t])) for c in centers], scan = (ms1_mzs[a0:a1][near], ms1_ints[a0:a1][near]))
        if other_ions and right - left >= 2:
            # The other charge states of the molecule (those no row of the run reports) elute with it: each adds its envelope over the same peak if its
            # trace follows this one (r >= 0.9), as a glycan's charge states share its abundance (N-glycans ionize mostly as [M-2H]2-, also as [M-H]-), and
            # so do its adduct ions, with adduct_peak each judged against the sum of the molecule's other ions, which follows the peak more closely than its weakest ion
            smooth_own = smooth if own_arr is ints_arr else np.convolve(np.pad(own_arr, len(kernel) // 2, mode = 'edge'), kernel / kernel.sum(), mode = 'valid')
            for z, ion, mz, sp, width, trace in other_ions:
                smooth_z = np.convolve(np.pad(trace, len(kernel) // 2, mode = 'edge'), kernel / kernel.sum(), mode = 'valid')
                ref = smooth_own if ion is None or own_arr is ints_arr else smooth - smooth_z
                r = np.corrcoef(smooth_z[left:right + 1], ref[left:right + 1])[0, 1] if np.ptp(smooth_z[left:right + 1]) > 0 and np.ptp(ref[left:right + 1]) > 0 else None
                area = _trapezoid(np.clip(trace[left:right + 1] - np.percentile(trace, 10), 0, None), rts[left:right + 1]) if r is not None and r >= 0.9 else 0.0
                areas[t] += area
                # (of the adduct ions only those added: most of a run's are not there at all)
                if records is not None and (ion is None or area > 0):
                    records[t]['others'].append({'charge': z, 'ion': ion, 'mz': float(mz), 'trace': xic(mz + shift + sp * np.arange(isotopes[t] + 1), width, v0, v1).astype(np.float32),
                                                 'baseline': float(np.percentile(trace, 10)), 'r': None if r is None else float(r), 'added': bool(r is not None and r >= 0.9),
                                                 'area': float(area)})
    # What each raw area is multiplied with: its share of a peak that several targets landed on, then 1 / its isotope share
    scale = np.ones(len(target_mzs))
    if weights is not None:
        weights = np.nan_to_num(np.asarray(weights, dtype = np.float64))
        shared = [np.where((apex_scans == apex_scans[t]) & (charges == charges[t]) & (np.abs(target_mzs - target_mzs[t]) <= widths[t]))[0] if apex_scans[t] >= 0 else [t] for t in range(len(target_mzs))]
        scale = np.array([weights[t] / weights[same].sum() if weights[same].sum() > 0 else 1 / len(same) for t, same in enumerate(shared)])
        areas = areas * scale
    if glycans is not None:
        # Divide by the share of each glycan's molecules within the summed isotope peaks, from its elemental formula plus any derivatization groups; glycans without a formula are interpolated by mass
        # A composition or element formula is weighed whole by glycowork's get_formula (derivatization included), e.g., a glycopeptide as
        # get_formula('H5N4F1', peptide = 'EEQYNSTYR'); structures go through get_molecular_properties and get their derivatization groups below
        whole = {g: get_formula(g, sample_prep = sample_prep) for g in set(glycans) if isinstance(g, str) and (is_composition(g) or re.fullmatch(r'(?:(?:Cl|Br|Na|[CHNOPSKFI])\d*)+', g))}
        if new := [g for g in set(glycans) if isinstance(g, str) and g not in whole and g not in _FORMULAS]:
            props = get_molecular_properties(new)
            # (a structure without one, such as one with floating parts, has the formula of its composition)
            _FORMULAS.update({g: (props['molecular_formula'].get(g) if 'molecular_formula' in props.columns else None) or (get_formula(get_comp(g)) if get_comp(g) else None) for g in new})
        formulas = {g: _FORMULAS[g] for g in set(glycans) if isinstance(g, str) and g not in whole and _FORMULAS[g] is not None} | whole
        unit = {'permethylated': 'CH2', 'deuteropermethylated': 'CH2', 'peracetylated': 'C2H2O', 'deuteroperacetylated': 'C2H2O'}.get(sample_prep)
        share = np.full(len(target_mzs), np.nan)
        for t, g in enumerate(glycans):
            if g not in formulas:
                continue
            if (g, sample_prep, int(isotopes[t])) in _ISOTOPE_SHARES:
                share[t] = _ISOTOPE_SHARES[(g, sample_prep, int(isotopes[t]))]
                continue
            counts = defaultdict(int, {el: int(k or 1) for el, k in re.findall(r'([A-Z][a-z]?)(\d*)', formulas[g])})
            if unit and g not in whole:
                comp = get_comp(g)
                n_units = round((composition_to_mass(comp, sample_prep = DEUTERATED_PREPS.get(sample_prep, sample_prep)) - composition_to_mass(comp)) / calculate_adduct_mass(unit))
                for el, k in re.findall(r'([A-Z][a-z]?)(\d*)', unit):
                    counts[el] += int(k or 1) * n_units
                # a deuterated cap is CD3 for CH3: three H of each cap are D, which adds no heavier isotope worth counting
                if sample_prep in DEUTERATED_PREPS:
                    counts['H'] -= 3 * n_units
            share[t] = _ISOTOPE_SHARES[(g, sample_prep, int(isotopes[t]))] = isotope_distribution(counts, isotopes[t] + 1).sum()
        known = ~np.isnan(share)
        if known.any():
            # (from targets that sum as many isotope peaks: side products sum fewer, a glycosylaminitol's monoisotopic peak alone is a third of its glycan)
            for n in np.unique(isotopes[~known]):
                rows, near = ~known & (isotopes == n), known & (isotopes == n)
                near = near if near.any() else known
                order = np.argsort(target_mzs[near] * charges[near])
                share[rows] = np.interp(target_mzs[rows] * charges[rows], (target_mzs[near] * charges[near])[order], share[near][order])
            areas = areas / share
            scale = scale / share
    if details is not None:
        details.extend({**record, 'scale': float(s)} for record, s in zip(records, scale))
    return (areas, apex_rts, apex_ints, is_peak) if search_window else areas


def process_for_inference(df, glycan_class, mode = 'negative', modification = 'reduced', lc = 'PGC',
                          trap = 'linear', rt_max_default = 30.0, tta_thresh = None, keep_inputs = False, rt_cap = None):
    """processes averaged spectra for them being inputs to CandyCrunch\n
   | Arguments:
   | :-
   | df (dataframe): condensed dataframe from condense_dataframe
   | glycan_class (int or list): 0 = O-linked, 1 = N-linked, 2 = lipid/free, or one such code per row
   | mode (string): mass spectrometry mode, either 'negative' or 'positive'; default: 'negative'
   | modification (string): chemical modification of glycans; options are reduced/reduced_D/2AA/2AB/procainamide/PA/APTS/RFMS/InstantPC/aminoxyTMT/GirardP/benzyl/glycolate/lactate or 'custom'; default:'reduced'
   | lc (string): type of liquid chromatography; options are 'PGC', 'C18', and 'other' (any other value, such as 'infusion', is read as 'other'); default:'PGC'
   | trap (string): mass analyzer of the MS2 spectra (the survey scan analyzer is read from the file); options are 'linear', 'orbitrap', 'amazon', and 'other'; default:'linear'
   | rt_max_default (float): minimum maximum retention time to normalize to; default: 30.0
   | tta_thresh (float): inputs of spectra whose best annotation_score exceeds this get 3 augmented copies, the others one plain copy (column 'tta'); default: None (all get 3)
   | keep_inputs (bool): whether the returned dataframe keeps each row's encoded spectrum, RT and glycan class (binned_intensities, mz_remainder, RT2,
   |                     glycan_type) as the model gets them; default:False
   | rt_cap (float): only spectra before this RT set the maximum RT that RT2 is normalized to (wrap_inference: 0.9 of the last RT of runs over 40 min,
   |                 whose wash would stretch it); default:None\n
   | Returns:
   | :-
   | (1) the model inputs in batches of 256 (3-copy inputs first, then 1-copy inputs, each in input_id order)
   | (2) a preliminary df_out dataframe
   """
    # (on the columns' arrays, the frame built once at the end: as columns of the frame, added and dropped again, the settings, RT2 and the inputs'
    # bookkeeping were most of the time of a frame of few rows, such as one spectrum's candidates)
    n = len(df)
    glycan_type = np.full(n, glycan_class) if np.ndim(glycan_class) == 0 else np.asarray(glycan_class)
    settings = [int(mode == 'negative'), int(np.select([lc == 'PGC', lc == 'C18'], [0, 1], 2)),
                int(np.select([modification == 'reduced', modification == 'permethylated'], [0, 1], 2)),
                int(np.select([trap == 'linear', trap == 'orbitrap', trap == 'amazon'], [0, 1, 2], 3))]
    # Retention time normalization
    rts = df['RT'].to_numpy()
    max_rt = max(max(rts if rt_cap is None else rts[rts < rt_cap], default = 0), rt_max_default)
    rt2 = rts / max_rt
    # Candidate structures of one composition share spectrum and composition vector, i.e., the model input, so every distinct input is
    # predicted once (input_id points each row to its input)
    input_ids = {}
    spec_ids = df['spec_id'].to_numpy()
    ids = np.array([input_ids.setdefault((s, tuple(v), t), len(input_ids)) for s, v, t in zip(spec_ids, df['compositional_vector'], glycan_type)], dtype = np.int64)
    if tta_thresh is None:
        tta_rows = np.ones(n, dtype = bool)
    else:
        # (the best annotation score of each spectrum, NaN skipped, as groupby's max takes it)
        codes, uniques = pd.factorize(spec_ids)
        best = np.full(len(uniques), -np.inf)
        np.fmax.at(best, codes, df['annotation_score'].to_numpy(dtype = float))
        tta_rows = best[codes] > tta_thresh
    # (the first row of each input, in row order, as drop_duplicates keeps them: input_ids numbers the inputs in that order)
    first = np.sort(np.unique(ids, return_index = True)[1])
    # Dataloader generation
    X = [(b, r, v, t, x, *settings) for b, r, v, t, x in zip(df['binned_intensities'].to_numpy()[first].tolist(), df['mz_remainder'].to_numpy()[first].tolist(),
                                                             df['compositional_vector'].to_numpy()[first].tolist(), glycan_type[first].tolist(), rt2[first].tolist())]
    # Test-time augmentation (3 augmented copies, aggregated by max; with CandyCrunch_CNN2 five did no better, two lost O-glycan sets) only where the
    # prediction can reach the output
    tta = tta_rows[first]
    # Each input's copies are augmented from a seed taken from its spectrum (binned intensities and remainders), so the augmentation of an input no
    # longer depends on how many inputs came before it: with one global random stream, a change adding or dropping a single candidate row
    # reshuffled the augmentation of every later input (up to 0.02 F1 per dataset), and comparisons needed several seeds. The global random states are
    # left as they were

    def inputs():
        # The 3 augmented copies of each test-time augmented input, then the plain inputs, made as the batches take them
        for k in [k for k, t in zip(X, tta) if t]:
            # Seeded by the spectrum alone, so a spectrum tested with several compositions gets the same copies (and get_topk encodes them once)
            seed = zlib.crc32(b''.join(np.asarray(v, dtype = np.float32).tobytes() for v in k[:2]))
            random.seed(seed)
            np.random.seed(seed)
            for _ in range(3):
                yield (transform_mz(np.asarray(k[0])), *k[1:4], transform_rt(k[4]), *k[5:])
        yield from (k for k, t in zip(X, tta) if not t)

    state = (random.getstate(), np.random.get_state())
    # Batches as the model takes them: binned intensities and m/z remainders as two channels, composition vector, glycan type, RT, mode, LC, modification, trap
    batches, stream = [], inputs()
    while b := list(islice(stream, 256)):
        batches.append((np.stack([np.asarray([x[0] for x in b], dtype = np.float32), np.asarray([x[1] for x in b], dtype = np.float32)], axis = 1),
                        np.asarray([x[2] for x in b], dtype = np.float32), np.asarray([x[3] for x in b], dtype = np.int64), np.asarray([[x[4]] for x in b], dtype = np.float32),
                        *[np.asarray([x[c] for x in b], dtype = np.int64) for c in range(5, 9)]))
    random.setstate(state[0])
    np.random.set_state(state[1])
    idx_col = 'm/z' if 'm/z' in df.columns else 'reducing_mass'
    drop_cols = ['mode', 'modification', 'trap', 'lc'] + ([] if keep_inputs else ['binned_intensities', 'mz_remainder', 'RT2', 'glycan_type'])
    data = {c: v.to_numpy() for c, v in df.items() if c != idx_col and c not in drop_cols}
    data.update(({'glycan_type': glycan_type, 'RT2': rt2} if keep_inputs else {}) | {'input_id': ids, 'tta': tta_rows})
    return batches, pd.DataFrame(data, index = pd.Index(df[idx_col].to_numpy(), name = idx_col))


def get_topk(batches, model, glycans, k = 25, temp = False, temperature = temperature, encoded = None):
    """returns topk CandyCrunch predictions for the model inputs in batches\n
   | Arguments:
   | :-
   | batches (list): model inputs in batches, from process_for_inference
   | model (PyTorch or CandyCrunchCNN): trained CandyCrunch model
   | glycans (list): full list of glycans used for training CandyCrunch
   | k (int): how many top predictions to provide for each spectrum; default:25
   | temp (bool): whether to calibrate logits by temperature factor; default:False
   | temperature (float or tensor): the temperature factor used to calibrate logits; default:1.15
   | encoded (dict): the spectra's features of earlier calls, kept per model and added to, so that calls on the same spectra (the passes of one run) encode
   |                 each spectrum once; default:None\n
   | Returns:
   | :-
   | (1) a nested list of topk glycans for each spectrum
   | (2) a nested list of associated prediction confidences, for each spectrum
   """
    preds, conf = [], []
    # PyTorch runs every model but the ONNX one (also inside the app's progress counter, which passes its model's attributes on), on the GPU if there is one
    on_torch = not hasattr(model, 'onnx') and _torch() is not None
    if on_torch and temp and not torch.is_tensor(temperature):
        temperature = torch.Tensor([temperature]).to(device)
    # A spectrum's features do not depend on the composition, RT or settings it is tested with (a spectrum makes 2.5-3 inputs): a model that encodes
    # spectra on their own (CandyCrunch_CNN2, the ONNX graph) encodes each distinct spectrum once, in the first batch that holds it, and only its head runs
    # per input
    encode, seen, features = getattr(model, 'encode', None), {}, None
    # (a spectrum's features are the same whichever spectra share its encoder batch; kept by the encoder, as the app wraps the model anew for every call)
    known = {} if encoded is None or encode is None else encoded.setdefault(encode, {})

    def rows_of(spectra, run):
        # The rows of features that hold the batch's spectra, encoding the ones not seen before (by this call or, in known, an earlier one)
        nonlocal features
        keys = [hashlib.sha256(row.tobytes()).digest() for row in spectra]
        new = list(dict.fromkeys(k for k in keys if k not in seen))
        if new:
            first = {k: r for r, k in reversed(list(enumerate(keys)))}
            todo = [k for k in new if k not in known]
            if todo:
                known.update(zip(todo, run(spectra[[first[k] for k in todo]])))
            if features is None:
                n = sum(len(b[0]) for b in batches)
                features = known[new[0]].new_empty((n, len(known[new[0]]))) if on_torch else np.empty((n, len(known[new[0]])), dtype = np.float32)
            for j, k in enumerate(new):
                features[len(seen) + j] = known[k]
                known[k] = features[len(seen) + j]
            seen.update({k: len(seen) + j for j, k in enumerate(new)})
        return [seen[k] for k in keys]

    for batch in batches:
        if on_torch:
            with torch.inference_mode():
                inputs = [torch.from_numpy(x if x.ndim > 1 else x[:, None]).to(device, non_blocking = True) for x in batch[1:]]
                if encode is None:
                    pred = model(torch.from_numpy(batch[0]).to(device, non_blocking = True), *inputs)
                else:
                    rows = rows_of(batch[0], lambda x: encode(torch.from_numpy(x).to(device)))
                    pred = model(None, *inputs, features = features[torch.tensor(rows, device = device)])
                if temp:
                    pred = pred / temperature
                conf_topk, idx_topk = torch.topk(torch.nn.functional.softmax(pred, dim = 1), k, dim = 1)
            idx, top = idx_topk.cpu().numpy(), conf_topk.cpu().numpy()
        else:
            if encode is None:
                pred = model(*batch)
            else:
                rows = rows_of(batch[0], encode)
                pred = model(None, *batch[1:], features = features[rows])
            if temp:
                pred = pred / float(temperature)
            pred = np.exp(pred - pred.max(1, keepdims = True))
            pred /= pred.sum(1, keepdims = True)
            # The k most likely structures, most likely first
            idx = np.argpartition(-pred, k - 1, axis = 1)[:, :k]
            idx = np.take_along_axis(idx, np.argsort(-np.take_along_axis(pred, idx, 1), axis = 1, kind = 'stable'), 1)
            top = np.take_along_axis(pred, idx, 1)
        preds.extend([glycans[i] for i in j] for j in idx)
        conf.extend(top.astype(float).tolist())
    return preds, conf


comp_cache = {}


def get_comp(glycan):
    if glycan not in comp_cache:
        try:
            comp_cache[glycan] = glycan_to_composition(glycan)
        except Exception:
            comp_cache[glycan] = {}
    return comp_cache[glycan]


def plain_composition(comp):
    """Counts the linkage-resolved sialic acids of a composition (Neu5Ac_a2-6, from a linkage-specific derivatization) as plain ones, as the model and the
    structure maps know compositions"""
    out = {}
    for k, v in comp.items():
        base = next((b for b, keys in SIALIC_KEYS.items() if k in keys), k)
        out[base] = out.get(base, 0) + v
    return out


def fit_sialic_linkages(glycan, comp, scoring = False):
    """A structure with the sialic acid linkages of a linkage-resolved composition, as a linkage-specific derivatization reads them off the precursor mass:
    unknown ones are set where the composition decides them (glycowork's resolve_sialic_linkages), and where the structure states other linkages, the
    composition's replace them, all of them if its sialic acids are of one kind, while a mix of a2-6 and a2-3 leaves them open (a2-3/6), as the mass does
    not say which sits where. With scoring (for CandyCrumbs, whose glycosidic fragment masses do not depend on that), every sialic acid gets one: the stated
    ones as far as the composition has them, the rest its a2-6, then its a2-3 ones in written order. None if its sialic acids cannot have these linkages.
    A composition without linkages (a derivatization making the same product of every sialic acid) leaves the structure as it is"""
    if not any(comp.get(k) for keys in SIALIC_KEYS.values() for k in keys):
        return glycan
    resolved = resolve_sialic_linkages(glycan, comp)
    sites = [s for s in _carboxyl_sites(resolved or glycan) if s[0] in SIALIC_KEYS]
    if resolved is not None and (not scoring or all(i is not None for _, i, _, _ in sites)):
        return resolved
    glycan, want = resolved or glycan, {base: [comp.get(k, 0) for k in keys] for base, keys in SIALIC_KEYS.items()}
    if any(len([s for s in sites if s[0] == base]) != sum(n) for base, n in want.items()) or any(span is None for *_, span in sites):
        return None
    new = []
    for base, i, _, (start, end) in sites:
        donor, _, acceptor = glycan[start:end].partition('-')
        lactone = next((o for o in acceptor.split('/') if o and o in '389'), '3')
        if not scoring:
            new.append((start, end, f"{donor}-{lactone if not want[base][0] else '6' if not want[base][1] else '3/6'}"))
        elif i is not None and want[base][i]:
            want[base][i] -= 1
        else:
            new.append((start, end, None, base, lactone, donor))
    if scoring:
        filled = []
        for start, end, _, base, lactone, donor in new:
            kind = not want[base][0]
            want[base][kind] -= 1
            filled.append((start, end, f"{donor}-{lactone if kind else '6'}"))
        new = filled
    for start, end, link in sorted(new, reverse = True):
        glycan = glycan[:start] + link + glycan[end:]
    return glycan


_IONS = {}


def mass_check(mass, glycan, mode = 'negative', modification = 'reduced', sample_prep = 'underivatized', mass_tag = None, double_thresh = 900,
               triple_thresh = 1500, quadruple_thresh = 3500, mass_tolerance = 0.5, permitted_charges = [1, 2, 3, 4], sialic_derivatization = None):
    """determine whether glycan could explain m/z\n
   | Arguments:
   | :-
   | mass (float): observed m/z
   | glycan (string): glycan in IUPAC-condensed nomenclature
   | mode (string): mass spectrometry mode, either 'negative' or 'positive'; default: 'negative'
   | modification (string): chemical modification of glycans; options are reduced/reduced_D/2AA/2AB/procainamide/PA/APTS/RFMS/InstantPC/aminoxyTMT/GirardP/benzyl/glycolate/lactate or 'custom'; default:'reduced'
   | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
   | mass_tag (float): label mass to add when calculating possible m/z (the mass of a 'custom' label); default:None
   | double_thresh (float): mass threshold over which to consider doubly-charged ions; default:900
   | triple_thresh (float): mass threshold over which to consider triply-charged ions; default:1500
   | quadruple_thresh (float): mass threshold over which to consider quadruply-charged ions; default:3500
   | mass_tolerance (float): maximum allowed mass difference to return True; default:0.5
   | permitted_charges (list): charges of ions used to check mass against; default:[1,2,3,4]
   | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization (glycowork's SIALIC_DERIVATIZATIONS); a sialic acid of unknown linkage
   |                                          in glycan may then be either product; default:None\n
   | Returns:
   | :-
   | Returns a list of the ion m/z values of glycan (or of a composition mass) within mass_tolerance of mass (empty if none), or False if its mass cannot be computed
   """
    # The ions of a glycan are the same for every row that asks (a run asks about a few hundred structures thousands of times), so they are kept in _IONS
    try:
        key = (glycan, mode, modification, sample_prep, mass_tag, double_thresh, triple_thresh, quadruple_thresh, max(permitted_charges, default = None),
               sialic_derivatization, RUN_ADDUCTS.get(), RUN_ANION.get(), RUN_CENTER.get() is not None)
        ions = _IONS.get(key)
    except TypeError:
        key, ions = None, None
    if ions is None:
        try:
            if isinstance(glycan, str):
                mz = glycan_to_mass(glycan, sample_prep = sample_prep, modification = modification)
                if sialic_derivatization is not None:
                    # every product its carboxyls can carry, a sialic acid of unknown linkage being either
                    sites = Counter(base if base == 'HexA' or i is None else SIALIC_KEYS[base][i] for base, i, _, _ in _carboxyl_sites(glycan))
                    mz = np.array([mz + composition_to_mass(c, sample_prep = sample_prep, sialic_derivatization = sialic_derivatization) - composition_to_mass(c, sample_prep = sample_prep)
                                   for c in sialic_linkage_splits(sites, sialic_derivatization = sialic_derivatization)])
                if sample_prep == 'deuteroperacetylated':
                    # ... and with none to all of its uronic acids as lactones (a 2-O-sulfated iduronic acid closes none)
                    mz = np.ravel(np.subtract.outer(mz, LACTONE_MASS * np.arange(sum(base == 'HexA' for base, *_ in _carboxyl_sites(glycan)) - glycan.count('IdoA2S') + 1)))
            else:
                mz = glycan + composition_to_mass({}, sample_prep = sample_prep,
                                                  modification = modification) - composition_to_mass({},
                                                                                                     sample_prep = sample_prep)
        except Exception:
            ions = False
        else:
            ions = get_ion_mzs(mz + (mass_tag or 0), max_charge = int(max(permitted_charges)) * (1 if mode == 'positive' else -1),
                               adducts = get_adduct_list(mode), min_mass = {2: double_thresh, 3: triple_thresh, 4: quadruple_thresh})
            # each m/z with the charge its ion's name ends in (e.g., '[M-H]-' or '[M+Acetate-H]2-'), read once instead of at every call
            ions = [(int(ion.rsplit(']', 1)[1][:-1] or 1), m) for ion, ms in ions.items() for m in np.atleast_1d(ms)]
        if key is not None:
            if len(_IONS) > 50000:
                _IONS.clear()
            _IONS[key] = ions
    if ions is False:
        return False
    hits = [m for z, m in ions if z in permitted_charges and abs(mass - m) < mass_tolerance]
    # (nearest first with accurate survey scans, as the ions of a divalent cation and of a usual one with a proton both lie within the tolerance)
    return hits if (center := RUN_CENTER.get()) is None else sorted(hits, key = lambda m: abs(mass - m * (1 + center * 1e-6)))


# Smallest half-width (ppm) of accurate_ms1_window per survey scan analyzer: TOF precursors are less accurate than orbitrap ones (Agilent Q-TOF mgf of GPST000570
# without survey scans to refine them: +-7 ppm; timsTOF after refine_tof_precursors: robust SD 1.6 ppm)
MS1_PPM_FLOORS = {'orbitrap': 3.0, 'tof': 5.0}


def accurate_ms1_window(ppm, scores, ppm_thresh, floor = 3.0, groups = None, prior = None):
    """center and half-width (ppm) of the composition errors of a run with accurate (orbitrap, timsTOF) survey scans: real glycans pile up within a few ppm,
    while matches of other compositions spread over the whole ppm_thresh and swamp a plain median and MAD (permethylated serum on a Q Exactive: 3 robust SD
    of all rows 116 ppm). The center is the densest 4 ppm window, refined to the median of the rows within 5 ppm of it whose fragments back them up best
    (annotation score in their top 10%, at least 20 rows), and the half-width 3 robust SD of those rows, at least floor; None with fewer than 5 rows. With groups (e.g., the
    rows' spectra and compositions), the densest window counts each group once, at its median error: one junk spectrum of GPST000461 gave 8 rows (one
    per candidate structure) at -41.9 ppm, which made it the densest window of its free oligosaccharide run. With prior (center, half-width: the run's
    calibration from every precursor's composition match), the densest window lies within it if any row does: in a run whose real glycans the model
    rarely names, its rows are mostly matches of other compositions, and one family of them (neutral permethylated glycans read as deprotonated ions,
    -37 ppm) made the densest window, so the database fallback lost every real glycan"""
    ok = np.isfinite(ppm) & (np.abs(ppm) <= ppm_thresh)
    ppm, scores = ppm[ok], np.asarray(scores, dtype = float)[ok]
    if len(ppm) < 5:
        return None
    if groups is None:
        s = np.sort(ppm)
    else:
        groups = np.asarray(groups, dtype = object)[ok]
        s = np.sort([np.median(ppm[groups == g]) for g in pd.unique(groups)])
    grid = np.arange(s[0], s[-1] + 0.25, 0.25)
    if prior is not None and (np.abs(s - prior[0]) <= prior[1]).any():
        grid = grid[np.abs(grid - prior[0]) <= prior[1]]
    center = grid[np.argmax(np.searchsorted(s, grid + 2, side = 'right') - np.searchsorted(s, grid - 2))]
    near = np.abs(ppm - center) <= 5
    best = near & (scores >= np.quantile(scores[near], 0.9))
    # From the top 10% of a few dozen rows, center and spread scatter: GPST000578 file 2 got 1.5 +- 3.0 ppm while its glycans lie at -0.1 +- 5.8 ppm, so the
    # database fallback lost every glycan below -1.5 ppm
    if best.sum() < 20:
        best = near & (scores >= np.sort(scores[near])[::-1][min(20, near.sum()) - 1])
    best = best if best.sum() >= 5 else near
    if best.sum() < 5:
        return None
    center = float(np.median(ppm[best]))
    return center, max(3 * 1.4826 * float(np.median(np.abs(ppm[best] - center))), floor)


def run_offset(mzs, charges, neutral, multiplier, span = 60):
    """offset (ppm) of a run with accurate survey scans that was never calibrated, else 0: the densest 4 ppm of its precursors' errors to the ions of the
    compositions (neutral masses) within span, if beyond 10 ppm and at least 3 times as dense as any 4 ppm within 10 ppm of 0 and 5 times the mean, as
    near-isobars pile up away from 0 too (of 170 runs seven passed, from two sets: three 19-20 and four 37-41 ppm low)"""
    errors = [np.zeros(0)]
    # (a precursor without a charge counts at 1 to 3, and one fragmented again and again once)
    for z in {1, 2, 3} | set(np.unique(charges[charges == charges])):
        x = mzs[(charges == z) | ((charges != charges) & (z <= 3))]
        x, theo = x[np.unique(np.round(x, 1), return_index = True)[1]], np.sort((neutral + multiplier * z * PROTON_MASS) / z)
        lo = np.searchsorted(theo, x / (1 + (span + 2) * 1e-6))
        n = np.searchsorted(theo, x / (1 - (span + 2) * 1e-6), side = 'right') - lo
        t = theo[np.repeat(lo - np.cumsum(n) + n, n) + np.arange(n.sum())]
        errors.append((np.repeat(x, n) - t) / t * 1e6)
    errors, grid = np.sort(np.concatenate(errors)), np.arange(-span, span + 0.1, 0.5)
    counts = np.searchsorted(errors, grid + 2, side = 'right') - np.searchsorted(errors, grid - 2)
    at, top = grid[np.argmax(counts)], counts.max()
    if abs(at) <= 10 or top < max(20, 3 * counts[np.abs(grid) <= 10].max(), 5 * len(errors) * 4 / (2 * span + 4)):
        return 0.0
    return float(np.median(errors[np.abs(errors - at) <= 5]))


def median3(x):
    """np.median of each value with its two neighbors (one at the ends), vectorized and bitwise identical to calling np.median on each window"""
    if len(x) < 3:
        return np.full(len(x), x[0] if len(x) == 1 else (x[0] + x[1]) / 2, dtype = float)
    a, b, c = x[:-2], x[1:-1], x[2:]
    return np.concatenate([[(x[0] + x[1]) / 2], np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c)), [(x[-2] + x[-1]) / 2]])


def ms2_vector(peak_ds, max_mz):
    # Square-root intensities of pooled MS2 spectra in 1 Da bins, scaled to unit length; np.bincount adds the peaks in their order, as a loop over them does
    # (as np.add.at did, much slower)
    mzs = np.fromiter(chain.from_iterable(peak_ds), float)
    v = np.bincount(np.rint(np.clip(mzs, 0, max_mz)).astype(np.intp), np.fromiter(chain.from_iterable(spec.values() for spec in peak_ds), float, len(mzs)), int(max_mz) + 1)
    return np.sqrt(v) / (np.linalg.norm(np.sqrt(v)) + 1e-12)


def condense_dataframe(df, mz_diff = 0.5, rt_diff = 1.0, min_mz = 39.714, max_mz = 3000, bin_num = 2048, mz_ppm = None, merged = None, ms1 = None, top_n = None,
                       peak_tol = None, regroup_span = None, single_spectrum_peaks = False, survey = None):
    """groups spectra and combines the clusters into averaged and binned spectra\n
    | Arguments:
    | :-
    | df (dataframe): dataframe from load_spectra_filepath
    | mz_diff (float): mass tolerance for assigning spectra to the same peak; default:0.5
    | rt_diff (float): retention time tolerance (in minutes) for assigning spectra to the same peak; default:1.0
    | min_mz (float): minimal m/z used for binning; don't change; default:39.714
    | max_mz (float): maximal m/z used for binning; don't change; default:3000
    | bin_num (int): number of bins for binning; don't change; default: 2048
    | mz_ppm (float): relative mass tolerance (ppm) for assigning spectra to the same peak, used instead of mz_diff; default:None
    | merged (dict): pooled spectra of clusters and binned spectra, kept by the caller across calls on the same spectra (the reducing end and glycan class
    |                checks condense a file up to 5 times, nearly always into the same clusters); default:None
    | ms1 (tuple): accurate survey scans (rts, mzs, intensities, scan offsets), along whose precursor traces clusters are split and placed; default:None
    | top_n (int): only the top_n most intense clusters (by apex intensity, then number of spectra) are pooled and returned, indexed by their row among all
    |              clusters; default:None (all)
    | peak_tol (float): width (m/z) of the groups in which a cluster's fragment peaks are pooled into one peak; default:None (mz_diff / 2)
    | regroup_span (float): with ms1, only the precursor m/z whose clusters include one spanning more than regroup_span re-trigger intervals are split
    |                       along their MS1 traces, and only in files that fragment a precursor again a minute or more later; the clusters of the other
    |                       precursor m/z are only split where their MS1 trace shows two peaks, each with its own MS2; default:None (all)
    | single_spectrum_peaks (bool): with ms1, a single spectrum on an MS1 maximum of its precursor that is a peak above the background is a cluster of its
    |                               own (DDA that fragments most peaks once or twice); default:False (near another maximum, a cluster needs 2 spectra)
    | survey (tuple): survey scans not used for regrouping (rts, mzs, intensities, scan offsets), e.g., an ion trap's: two clusters at one m/z with a
    |                 stretch without spectra between them that the re-trigger interval excuses are not joined into one peak where their
    |                 precursor's trace falls below a fifth of the smaller apex there; default:None\n
    | Returns:
    | :-
    | Returns a dataframe that has one row per RT-Mass cluster
    """
    # Orbitrap MS2 pool fragments within their own tolerance (peak_tol): at mz_diff / 2 (0.24 Da) a distinct ion 0.15 Da away entered the weighted mass
    # (2-AB Y1 342.166 with a background ion at 342.018 at 4% of it pooled to 342.160, 17 ppm off, so the base peak of 2-AB O-glycans went unannotated).
    # Not TOF MS2, whose peaks of one ion scatter more than its 0.05 Da across the spectra of a cluster (1477.527 split into 1477.521 and 1477.532), nor
    # spectra of ion-trap accuracy read as 'other' (420 of 553 pooled clusters then held two of their 15 strongest peaks within 0.1 m/z, 38 before)
    peak_tol = mz_diff / 2 if peak_tol is None else peak_tol
    # Intensity binning
    step = (max_mz - min_mz) / (bin_num - 1)
    frames = min_mz + step * np.arange(bin_num)
    if 'precursor_charge' not in df.columns:
        df['precursor_charge'] = None
    clusters = []
    # Sort the dataframe by 'reducing_mass'/'m/z' and 'RT'
    idx_col = 'm/z' if 'm/z' in df.columns else 'reducing_mass'
    # (one stable sort of the rounded arrays, the order sort_values gives by the two rounded columns, which no longer go into the caller's frame and out again)
    rounded_all = np.round(df[idx_col].to_numpy(dtype = float) * 2) / 2
    order = np.lexsort((np.round(df['RT'].to_numpy(dtype = float), 1), rounded_all))
    df = df.iloc[order]
    rounded_mz = rounded_all[order]
    # Initialize the first cluster
    mz_arr = df[idx_col].to_numpy()
    rt_arr = df['RT'].to_numpy()
    int_arr = df['intensity'].to_numpy()
    peak_arr = df['peak_d'].to_numpy(dtype = object)
    chg_arr = df['precursor_charge'].to_numpy(dtype = object)
    ms3_arr = df['ms3'].to_numpy(dtype = object) if 'ms3' in df.columns else [[]] * len(df)
    # the scan of each spectrum, by its peak dictionary, which every cluster operation below carries along
    scan_of = dict(zip(map(id, peak_arr), df['scan'].to_numpy(dtype = object))) if 'scan' in df.columns else {}
    clusters.append({
        'm/z': [mz_arr[0]],
        'RT': [rt_arr[0]],
        'intensity': [int_arr[0]],
        'peak_d': [peak_arr[0]],
        'precursor_charge': [chg_arr[0]],
        'ms3': list(ms3_arr[0]),
        'apex_int': int_arr[0],
        'apex_mz': mz_arr[0],
        'apex_rt': rt_arr[0]
    })
    active = list(clusters)
    # Loop through the sorted dataframe starting from the second row
    for r in range(1, len(mz_arr)):
        mz, rt, intensity, peak_d = mz_arr[r], rt_arr[r], int_arr[r], peak_arr[r]
        # Rows come sorted by m/z rounded to 0.5, so a cluster whose reference m/z lies more than mz_diff below this rounding bin can never
        # match again; dropping those keeps the scan from growing with every cluster made so far (the first matching cluster is unchanged)
        if rounded_mz[r] != rounded_mz[r - 1]:
            active = [c for c in active if (c['apex_mz'] if c['apex_int'] > 0 else c['m/z'][-1]) >= rounded_mz[r] - 0.5 - mz_diff]
        found = False
        tol = mz * mz_ppm / 1e6 if mz_ppm else mz_diff
        for cluster in active:
            last_max = cluster['apex_int']
            if last_max > 0:
                last_mz, last_rt = cluster['apex_mz'], cluster['apex_rt']
            else:
                last_mz, last_rt = cluster['m/z'][-1], cluster['RT'][-1]
            if abs(last_mz - mz) <= tol and abs(last_rt - rt) <= rt_diff:
                cluster['m/z'].append(mz)
                cluster['RT'].append(rt)
                cluster['intensity'].append(intensity)
                cluster['peak_d'].append(peak_d)
                cluster['precursor_charge'].append(chg_arr[r])
                cluster['ms3'].extend(ms3_arr[r])
                if intensity > last_max:
                    cluster['apex_int'], cluster['apex_mz'], cluster['apex_rt'] = intensity, mz, rt
                found = True
                break
        if not found:
            clusters.append({
                'm/z': [mz],
                'RT': [rt],
                'intensity': [intensity],
                'peak_d': [peak_d],
                'precursor_charge': [chg_arr[r]],
                'ms3': list(ms3_arr[r]),
                'apex_int': intensity,
                'apex_mz': mz,
                'apex_rt': rt
            })
            active.append(clusters[-1])
    # A cluster at most a tenth as intense as one at the same m/z whose spectra it continues (within 0.25 min, or after its last spectrum within rt_diff:
    # ion traps fragment a fading tail in bursts 0.3-0.8 min apart), with a similar MS2 spectrum (cosine >= 0.75 of square-root intensities in 1 Da
    # bins), is that peak's PGC tail, which can outlast rt_diff from the apex: it joins the peak instead of becoming a glycan peak of its own (co-eluting
    # isomers fragment differently)
    # (with mz_ppm an absolute mz_ppm / 1e6 m/z, i.e., only tails at the apex's own m/z: mz_ppm of the apex m/z, as the chain and peak joins use, lost
    # 0.009 F1 on GPST000403 and 0.002 on GPST000134 and gained nowhere)
    mz_diff_use = mz_ppm / 1e6 if mz_ppm else mz_diff
    merged = {} if merged is None else merged
    # Each cluster's MS2 vector is made once, and again only after it took up more spectra; the same spectra make the same vector in every call on them
    # (kept in merged as its nonzero bins, with the spectra so their ids stay theirs)
    vectors = {}

    def vector(cl):
        if vectors.get(id(cl), (0, None))[0] != len(cl['peak_d']):
            key = ('vector', tuple(map(id, cl['peak_d'])), max_mz)
            if key not in merged:
                v = ms2_vector(cl['peak_d'], max_mz)
                merged[key] = (list(cl['peak_d']), np.flatnonzero(v), v[v != 0])
            v = np.zeros(int(max_mz) + 1)
            v[merged[key][1]] = merged[key][2]
            vectors[id(cl)] = (len(cl['peak_d']), v)
        return vectors[id(cl)][1]

    def merge_tails(clusters):
        if len(clusters) < 2:
            return clusters
        by_apex = sorted(clusters, key = lambda c: -c['apex_int'])
        # Only the clusters before the first one less than ten times as intense (by_apex order) and within mz_diff_use are looked at, found with numpy: looping over
        # every stronger cluster made this quadratic (10 million iterations, 40% of condensing a 16,000-cluster run)
        tenth, by_mz = np.array([c['apex_int'] * 0.1 for c in by_apex]), np.array([c['apex_mz'] for c in by_apex])
        # (tenth falls along by_apex, so the first cluster less than ten times as intense is found by bisection: comparing all of them for every cluster was
        # quadratic again: most of the time condensing a large permethylated orbitrap run took)
        neg_tenth = -tenth
        # (each cluster's candidates from a window of them sorted by m/z, in by_apex order)
        tail_of, mz_order = {}, np.argsort(by_mz, kind = 'stable')
        mz_sorted = by_mz[mz_order]
        # (only clusters whose window holds a cluster before the first one less than ten times as intense are looked at, found for all at once: each
        # window's first cluster in by_apex order, the windows taken in m/z order, along which they only move up)
        n_all = np.searchsorted(neg_tenth, -np.array([c['apex_int'] for c in by_apex]), side = 'right')
        lo_all, hi_all, lowest = (np.empty(len(by_apex), dtype = np.intp) for _ in range(3))
        lo_all[mz_order] = np.searchsorted(mz_sorted, mz_sorted - mz_diff_use - 1e-6)
        hi_all[mz_order] = np.searchsorted(mz_sorted, mz_sorted + mz_diff_use + 1e-6, side = 'right')
        if len(by_apex):
            lowest[mz_order] = np.minimum.reduceat(np.append(mz_order, len(by_apex)), np.column_stack([lo_all[mz_order], hi_all[mz_order]]).ravel())[::2]
        for i in np.flatnonzero(lowest < n_all)[::-1]:
            w = by_apex[i]
            if w['apex_int'] <= 0:
                continue
            n = int(n_all[i])
            near = np.sort(mz_order[lo_all[i]:hi_all[i]])
            for k in near[(near < n) & (np.abs(by_mz[near] - w['apex_mz']) <= mz_diff_use)]:
                c = by_apex[k]
                if np.min(np.abs(np.subtract.outer(c['RT'], w['RT']))) <= 0.25 or 0 < min(w['RT']) - max(c['RT']) <= rt_diff:
                    if vector(c) @ vector(w) >= 0.75:
                        tail_of[id(w)] = c
                        break
        for w in by_apex[::-1]:
            if id(w) in tail_of:
                c = tail_of[id(w)]
                while id(c) in tail_of:
                    c = tail_of[id(c)]
                for key in ('m/z', 'RT', 'intensity', 'peak_d', 'precursor_charge', 'ms3'):
                    c[key].extend(w[key])
        return [c for c in clusters if id(c) not in tail_of]

    clusters = merge_tails(clusters)
    # Two clusters at one m/z are one chromatographic peak if their precursor intensities never drop below 0.7 of the smaller apex (apexes as medians of 3
    # spectra) between their apexes, as a ground-truth peak needs such a valley: a long PGC tail that keeps triggering MS2 becomes clusters rt_diff apart,
    # each only a few times weaker than the one before, so the tenfold rule above catches only its end. Similar MS2 spectra (cosine >= 0.9) also join
    # across a valley down to 0.5, or across gaps of up to 2 min without spectra (else 0.25 min); weakest first, so a cluster that absorbed weaker ones
    # can still join a stronger one
    # Files that fragment a precursor again only after a long dynamic exclusion (every ~1.5 min in GPST000461 and GPST000548) have gaps of that length inside
    # every peak, so there the gap allowed without spectra is 1.2x the file's re-trigger interval (lower quartile of the time between successive spectra of
    # one precursor m/z) if that is a minute or more (0.13-0.5 min in the other test files; GPST000596 at 0.42 lost 0.006 with it)
    order = np.lexsort((rt_arr, np.round(mz_arr / 0.02)))
    gaps = np.diff(rt_arr[order])[np.abs(np.diff(mz_arr[order])) <= 0.02]
    gaps = gaps[gaps > 0.1]
    retrigger = float(np.quantile(gaps, 0.25)) if len(gaps) >= 50 else 0.0
    # rounded up to 0.05 min: the quartile lies in the sparse stretch before the re-trigger peak, where one spectrum more or less moves it by up to 0.006 min, and
    # 1.2x it falls among the re-trigger gaps (GPST000461_O 1.6244 min, 1.6178 with one precursor m/z refined differently, which split clusters all over the file)
    max_gap = float(np.ceil(round(1.2 * retrigger / 0.05, 6))) * 0.05 if retrigger >= 1.0 else 0.25
    # Python's min, max, sorted and division agree with numpy's unless NaN, negative values, or negative zeros are involved
    try:
        ints_f = np.asarray(int_arr, dtype = float)
        plain = not (np.isnan(np.asarray(rt_arr, dtype = float)).any() or np.isnan(ints_f).any() or np.signbit(ints_f).any())
    except (TypeError, ValueError):
        plain = False
    apex_mzs, apex_ints = np.array([c['apex_mz'] for c in clusters]), np.array([max(c['intensity']) for c in clusters])
    # (each cluster's candidates from a window of them sorted by m/z, in cluster order)
    joined, mz_order = set(), np.argsort(apex_mzs, kind = 'stable')
    mz_sorted, tols = apex_mzs[mz_order], apex_mzs * mz_ppm / 1e6 if mz_ppm else mz_diff
    # (a window holding only the cluster itself has nothing to join)
    los, his = np.searchsorted(mz_sorted, apex_mzs - tols - 1e-6).tolist(), np.searchsorted(mz_sorted, apex_mzs + tols + 1e-6, side = 'right').tolist()
    mz_list, int_list, order_list = apex_mzs.tolist(), apex_ints.tolist(), mz_order.tolist()
    for i in np.argsort(apex_ints, kind = 'stable'):
        w = clusters[i]
        if apex_ints[i] <= 0 or his[i] - los[i] < 2:
            continue
        tol = apex_mzs[i] * mz_ppm / 1e6 if mz_ppm else mz_diff
        for j in sorted(k for k in order_list[los[i]:his[i]] if abs(mz_list[k] - mz_list[i]) <= tol and int_list[k] >= int_list[i]):
            c = clusters[j]
            if j == i or j in joined:
                continue
            if plain:
                # the same in plain Python (faster for a few spectra), which gives the same values without NaN and negative values (plain)
                rts, ints = c['RT'] + w['RT'], c['intensity'] + w['intensity']
                order = sorted(range(len(rts)), key = rts.__getitem__)
                rts, ints = [rts[k] for k in order], [float(ints[k]) for k in order]
                sm = [ints[0] if len(ints) == 1 else (ints[0] + ints[1]) / 2] + [max(min(x, y), min(max(x, y), z)) for x, y, z in zip(ints, ints[1:], ints[2:])] + (
                    [(ints[-2] + ints[-1]) / 2] if len(ints) > 1 else [])
                a, b = sorted([max((k for k in range(len(order)) if order[k] < len(c['RT'])), key = sm.__getitem__),
                               max((k for k in range(len(order)) if order[k] >= len(c['RT'])), key = sm.__getitem__)])
                gap = max(rts[k + 1] - rts[k] for k in range(a, b)) if b > a else 0.0
                low, floor = min(ints[a + 1:b]) if b > a + 1 else np.inf, min(sm[a], sm[b])
                # (numpy's division by zero)
                depth = low / floor if floor else np.inf if low else np.nan
            else:
                order = np.argsort(c['RT'] + w['RT'], kind = 'stable')
                rts, ints = np.array(c['RT'] + w['RT'])[order], np.array(c['intensity'] + w['intensity'], dtype = float)[order]
                own = (np.arange(len(order)) < len(c['RT']))[order]
                sm = median3(ints)
                a, b = sorted([np.flatnonzero(own)[np.argmax(sm[own])], np.flatnonzero(~own)[np.argmax(sm[~own])]])
                gap = np.diff(rts[a:b + 1]).max() if b > a else 0.0
                depth = (ints[a + 1:b].min() if b > a + 1 else np.inf) / min(sm[a], sm[b])
            if survey is not None and 0.25 < gap <= max_gap and depth >= 0.5:
                # A stretch without spectra that the run's re-trigger interval excuses (2.5 min in a run re-fragmenting a precursor every 2 min) joins with
                # no test at all, as it hides the valley between two peaks from the precursor intensities, so there the valley is read from the survey
                # scans: ion-trap DDA with long dynamic exclusion fragments isomers 1-2 min apart on their flanks only, and their spectra joined across a
                # gap in which the precursor's trace fell to a few percent. The trace is the signal within mz_diff of the weaker apex's m/z (an ion trap
                # reads a precursor up to 0.3 m/z off its survey centroid), averaged over 7 scans (ion-trap survey traces of weak ions drop out from scan
                # to scan: with 3 scans, or below half instead of a fifth, a weak z = 2 precursor re-fragmented for 30 min fell apart into 30 rows); its
                # apexes are its highest points within 0.25 min of the clusters' apex spectra, its valley the lowest point between the spectra on either
                # side of the gap
                k = max(range(a, b), key = lambda q: rts[q + 1] - rts[q])
                levels = []
                for lo, hi, top in ((np.searchsorted(survey[0], rts[a] - 0.25), np.searchsorted(survey[0], rts[a] + 0.25, side = 'right'), True),
                                    (np.searchsorted(survey[0], rts[b] - 0.25), np.searchsorted(survey[0], rts[b] + 0.25, side = 'right'), True),
                                    (np.searchsorted(survey[0], rts[k], side = 'right'), np.searchsorted(survey[0], rts[k + 1]), False)):
                    # (averaged with 3 scans more on either side, so that the window's edges see their neighbors)
                    q0, q1 = max(lo - 3, 0), min(hi + 3, len(survey[0]))
                    trace = np.convolve([survey[2][survey[3][q]:survey[3][q + 1]][np.abs(survey[1][survey[3][q]:survey[3][q + 1]] - apex_mzs[i]) <= mz_diff].sum()
                                         for q in range(q0, q1)], np.ones(7) / 7, mode = 'same')[lo - q0:hi - q0] if hi > lo else []
                    levels.append((max(trace) if top else min(trace)) if len(trace) else None)
                if None not in levels and levels[2] < 0.2 * min(levels[:2]):
                    continue
            if gap > max(2, max_gap) or depth < 0.5 or (gap > max_gap and depth < 0.7):
                continue
            if depth < 0.7 or gap > max_gap:
                if vector(c) @ vector(w) < 0.9:
                    continue
            for key in ('m/z', 'RT', 'intensity', 'peak_d', 'precursor_charge', 'ms3'):
                c[key].extend(w[key])
            joined.add(i)
            break
    clusters = [c for k, c in enumerate(clusters) if k not in joined]
    # and again on the joined peaks: a tail chained into parts rt_diff apart is a tenth only of the whole peak, which exists only now
    clusters = merge_tails(clusters)
    # The other way round, a cluster whose precursor intensities fall below half the smaller of two maxima (medians of 3 spectra) between them holds two
    # peaks (isomers within rt_diff of each other), each with at least 2 spectra; the MS3 spectra stay with the half holding the apex
    stack, clusters = clusters, []
    while stack:
        c = stack.pop()
        order = np.argsort(c['RT'], kind = 'stable')
        ints = np.array(c['intensity'], dtype = float)[order]
        rts = np.array(c['RT'], dtype = float)[order]
        cut = None
        if len(ints) >= 4 and ints.max() > 0:
            sm = median3(ints)
            top = int(np.argmax(sm))
            for m in sorted(range(len(sm)), key = lambda k: -sm[k]):
                if abs(m - top) < 2 or sm[m] <= 0:
                    continue
                lo, hi = sorted([top, m])
                v = lo + 1 + int(np.argmin(ints[lo + 1:hi]))
                # A valley lasts: the spectra within 0.03 min of it (MS2 every 1-2 s) stay below 0.75 of the smaller maximum, as a single low precursor
                # intensity between high ones is noise
                if ints[v] < 0.5 * min(sm[top], sm[m]) and min(v, len(ints) - v) >= 2 and (ints[np.abs(rts - rts[v]) <= 0.03] < 0.75 * min(sm[top], sm[m])).all():
                    cut = v
                    break
        if cut is None and survey is not None and len(rts) >= 4:
            # Ion-trap DDA fragments isomers 0.3-1 min apart on their flanks (dynamic exclusion), so the precursor intensities of their spectra show no
            # valley and both chain into one cluster. Their survey trace does (as for joins above: the signal within mz_diff of the apex m/z, averaged over
            # 7 scans): where it falls below a fifth of the smaller of its highest points on either side of a stretch between two spectra, each side holding
            # at least 2 spectra, the cluster holds two peaks and is cut there, at the deepest such valley
            q0, q1 = np.searchsorted(survey[0], rts[0] - 0.25), np.searchsorted(survey[0], rts[-1] + 0.25, side = 'right')
            times = survey[0][q0:q1]
            trace = np.convolve([survey[2][survey[3][q]:survey[3][q + 1]][np.abs(survey[1][survey[3][q]:survey[3][q + 1]] - c['apex_mz']) <= mz_diff].sum()
                                 for q in range(q0, q1)], np.ones(7) / 7, mode = 'same') if q1 - q0 >= 7 else []
            # (the valley is the trace's lowest point within the stretch itself: read anywhere between the two maxima, every stretch between them had
            # the same depth and the first won, so the cut fell inside the first peak's spectra and its other spectra were peeled off two at a time)
            depths = {}
            for k in range(2, len(rts) - 1) if len(trace) else ():
                left, right = np.flatnonzero(times <= rts[k - 1]), np.flatnonzero(times >= rts[k])
                between = np.flatnonzero((times >= rts[k - 1]) & (times <= rts[k]))
                if len(left) and len(right) and len(between) and rts[k] > rts[k - 1]:
                    a, b = left[np.argmax(trace[left])], right[np.argmax(trace[right])]
                    if min(trace[a], trace[b]) > 0:
                        depths[k] = trace[between].min() / min(trace[a], trace[b])
            cut = min(depths, key = depths.get) if depths and min(depths.values()) < 0.2 else None
        if cut is None:
            clusters.append(c)
            continue
        for ix in (order[:cut], order[cut:]):
            h = {key: [c[key][x] for x in ix] for key in ('m/z', 'RT', 'intensity', 'peak_d', 'precursor_charge')}
            k = int(np.argmax(h['intensity']))
            h['apex_int'], h['apex_mz'], h['apex_rt'] = h['intensity'][k], h['m/z'][k], h['RT'][k]
            h['ms3'] = c['ms3'] if c['apex_rt'] in h['RT'] else []
            stack.append(h)
    # Without precursor intensities there is no valley to split at, and spectra chain into one cluster as each one only has to lie within rt_diff of the
    # last: a stretch without spectra longer than 0.55 min splits it
    split_clusters = []
    for c in clusters:
        if any(x > 0 for x in c['intensity']):
            split_clusters.append(c)
            continue
        order = np.argsort(c['RT'], kind = 'stable')
        parts = np.split(order, np.flatnonzero(np.diff(np.array(c['RT'], dtype = float)[order]) > 0.55) + 1)
        if len(parts) == 1:
            split_clusters.append(c)
            continue
        largest = max(range(len(parts)), key = lambda k: len(parts[k]))
        for k, ix in enumerate(parts):
            h = {key: [c[key][x] for x in ix] for key in ('m/z', 'RT', 'intensity', 'peak_d', 'precursor_charge')}
            h['apex_int'], h['apex_mz'], h['apex_rt'] = np.nan, h['m/z'][0], h['RT'][0]
            # The MS3 spectra stay with the part holding most MS2 spectra
            h['ms3'] = c['ms3'] if k == largest else []
            split_clusters.append(h)
    clusters = split_clusters
    # With accurate survey scans, the clusters of one precursor m/z (within mz_ppm, else mz_diff) are regrouped by the peaks of its MS1 trace (10 ppm,
    # smoothed with a Gaussian of 0.05 min, at least 0.7 cycles; maxima without a valley below 0.7 of the lower one between them are one peak), and every
    # group is reported at the apex of its MS1 peak: DDA fragments a peak on its flanks (dynamic exclusion), so anomers and isomers 0.3-1.5 min apart
    # chained into one cluster reported between them, while a broad peak that kept triggering MS2 for minutes became a cluster every rt_diff
    if ms1 is not None and len(ms1[0]) > 5:
        rts1, mzs1, ints1, offs1 = ms1
        keys1 = np.repeat(np.arange(len(rts1)) * 1e4, np.diff(offs1).astype(np.intp)) + mzs1.astype(np.float64)
        order1 = np.argsort(keys1, kind = 'stable')
        keys1, cum1, base1 = keys1[order1], np.concatenate([[0], np.cumsum(ints1[order1], dtype = np.float64)]), np.arange(len(rts1)) * 1e4
        clusters.sort(key = lambda c: c['apex_mz'])
        groups, placed = [], []
        # The Gaussian weights of every survey scan's neighbors at the floor width (fast survey scans, the usual case), computed once instead of for each
        # m/z group's window (60% of condensing a run with 11,000 groups); each window takes its rows of them, the very same values
        floor_kernel = None
        for c in clusters:
            # (within 10 ppm, the width of the trace: at mz_ppm a contaminant 16 ppm off a glycan chained into its group)
            if groups and c['apex_mz'] - groups[-1][-1]['apex_mz'] <= (c['apex_mz'] * min(mz_ppm, 10) / 1e6 if mz_ppm else mz_diff):
                groups[-1].append(c)
            else:
                groups.append([c])
        # The positions in key order of the peaks of each whole m/z (one stable sort of 16-bit integers), and where each scan's peaks begin: a group's
        # trace then reads only the peaks of its m/z's whole number in its window's scans. Built where bisecting all keys for every scan of every group's
        # window (log2 of the peak count steps each) takes more steps than there are peaks to sort: in large runs those bisections were the largest part
        # of regrouping, while a run with few groups among many survey peaks bisects faster than it sorts
        spans = np.array([(min(min(c['RT']) for c in group), max(max(c['RT']) for c in group)) for group in groups]).reshape(-1, 2)
        by_whole = None
        if (np.searchsorted(rts1, spans[:, 1] + 2, side = 'right') - np.searchsorted(rts1, spans[:, 0] - 2)).sum() * np.log2(len(keys1)) > len(keys1):
            whole = np.floor(mzs1[order1]).astype(np.uint16)
            by_whole, whole_start = np.argsort(whole, kind = 'stable'), np.concatenate([[0], np.cumsum(np.bincount(whole, minlength = 65536))])
            scan_start = np.append(np.searchsorted(keys1, base1), len(keys1))
        for group in groups:
            # (where DDA re-fragments faster, the precursor intensities sample each peak densely enough for the valley split above: permethylated glycans on
            # C18 tail for minutes, and their tails split along the MS1 trace became rows of their own)
            # Such groups are not regrouped, but a cluster of theirs spanning two MS1 peaks of its precursor with a valley below half the lower one between
            # them is split there, if each part holds its own MS2 (two spectra, or one on a peak above the background) and its peak reaches a tenth of the
            # highest such part's: isomers 0.2-0.5 min apart, which DDA fragments on their flanks so that the precursor intensities of the spectra show no valley
            split_only = regroup_span is not None and (retrigger < 1.0 or max(max(c['RT']) - min(c['RT']) for c in group) <= regroup_span * retrigger)
            rts_g = np.concatenate([c['RT'] for c in group])
            lo, hi = np.searchsorted(rts1, rts_g.min() - 2), np.searchsorted(rts1, rts_g.max() + 2, side = 'right')
            mz0 = float(max(group, key = lambda c: c['apex_int'])['apex_mz'])
            if by_whole is None:
                b = base1[lo:hi]
                trace = cum1[np.searchsorted(keys1, b + mz0 * (1 + 1e-5), side = 'right')] - cum1[np.searchsorted(keys1, b + mz0 * (1 - 1e-5))]
            else:
                # (the peaks searchsorted over all keys counts: of the whole m/z within 1e-4 of the trace's window, in its scans, between their scan's two keys;
                # a scan holding none reads 0, as its two counts are then equal)
                low, high = mz0 * (1 - 1e-5), mz0 * (1 + 1e-5)
                near = by_whole[whole_start[int(low - 1e-4)]:whole_start[int(high + 1e-4) + 1]]
                near = np.sort(near) if int(high + 1e-4) > int(low - 1e-4) else near
                near = near[np.searchsorted(near, scan_start[lo]):np.searchsorted(near, scan_start[hi])]
                scan = np.searchsorted(scan_start, near, side = 'right') - 1
                inside = (keys1[near] >= base1[scan] + low) & (keys1[near] <= base1[scan] + high)
                near, scan = near[inside], scan[inside]
                first = np.flatnonzero(np.diff(scan, prepend = -1))
                trace = np.zeros(hi - lo)
                trace[scan[first] - lo] = cum1[np.append(near[first[1:] - 1], near[-1:]) + 1] - cum1[near[first]]
            if hi - lo < 5 or trace.max() <= 0:
                placed += group
                continue
            # Smoothed in time, not in scans: survey scans came every 0.4 s overall but every 2.4 s around the RNase B high-mannose peaks of GPST000134, where
            # 7 scans (0.05 min at the median cycle) blurred anomers 1 min apart into one peak. Not smoothed at all where survey scans come more than 4 s
            # apart (TOF runs, dense DDA stretches of orbitrap runs) in runs whose DDA fragments each peak once or twice (single_spectrum_peaks): there the
            # valley between isomers 0.3-0.5 min apart spans one or two scans, and a Gaussian of 0.7 scans spread the neighbouring apex over it (a raw
            # valley of 0.12 read as 0.61), so such pairs stayed one row; each part still needs its own spectra on its own peak. Ion-trap MS2, which
            # fragments a precursor's m/z all along its tails, and permethylated tails keep the smoothing: unsmoothed, their tails fell apart into parts
            t = rts1[lo:hi]
            steps = np.diff(t)
            sigma = max(0.05, 0.7 * float(np.median(steps[steps > 0]))) if (steps > 0).any() else 0.05
            half = int(min(200, np.max(np.searchsorted(t, t + 3 * sigma, side = 'right') - np.arange(len(t)))))
            # (each scan's neighbours as windows onto the trace and times padded with their edge values, no index matrix made; the weights of neighbours
            # outside the window are 0)
            padded = np.clip(np.arange(-half, len(t) + half), 0, len(t) - 1)
            if sigma == 0.05:
                if floor_kernel is None:
                    all_idx = np.arange(len(rts1))[:, None] + np.arange(-200, 201)[None, :]
                    floor_kernel = np.exp(-0.5 * ((rts1[np.clip(all_idx, 0, len(rts1) - 1)] - rts1[:, None]) / sigma) ** 2)
                w = floor_kernel[lo:hi, 200 - half:201 + half].copy()
            else:
                w = np.exp(-0.5 * ((sliding_window_view(t[padded], 2 * half + 1) - t[:, None]) / sigma) ** 2)
            edge = min(half, len(t))
            w[:edge][np.arange(2 * half + 1) < half - np.arange(edge)[:, None]] = 0
            w[len(t) - edge:][np.arange(2 * half + 1) > half + np.arange(edge)[::-1, None]] = 0
            smooth = (sliding_window_view(trace[padded], 2 * half + 1) * w).sum(1) / w.sum(1)
            sm = trace if single_spectrum_peaks and (steps > 0).any() and np.median(steps[steps > 0]) > 4 / 60 else smooth
            # Maxima inside the window (one at its edge is the flank of a peak outside it)
            tops = (np.flatnonzero((sm[1:-1] > 0) & (sm[1:-1] > sm[:-2]) & (sm[1:-1] >= sm[2:])) + 1).tolist() or [int(np.argmax(sm))]
            # The first pair of neighboring maxima without such a valley merges, again and again; a merge only changes the pair before it, so the search goes
            # on from there instead of from the first pair (the same merges, in the same order; restarting made noisy traces of long windows quadratic)
            k = 0
            while k < len(tops) - 1:
                if sm[tops[k]:tops[k + 1] + 1].min() >= (0.5 if split_only else 0.7) * min(sm[tops[k]], sm[tops[k + 1]]):
                    tops.pop(k if sm[tops[k]] < sm[tops[k + 1]] else k + 1)
                    k = max(k - 1, 0)
                else:
                    k += 1
            bounds = rts1[[lo + tops[k] + int(np.argmin(sm[tops[k]:tops[k + 1] + 1])) for k in range(len(tops) - 1)]]
            parts = {}
            for c in group:
                part = np.searchsorted(bounds, c['RT'])
                for x, k in enumerate(part):
                    h = parts.setdefault(int(k), {key: [] for key in ('m/z', 'RT', 'intensity', 'peak_d', 'precursor_charge', 'ms3')})
                    for key in ('m/z', 'RT', 'intensity', 'peak_d', 'precursor_charge'):
                        h[key].append(c[key][x])
                    if c['RT'][x] == c['apex_rt']:
                        h['ms3'] += c['ms3']
            # A part needs 2 spectra and 1% of the highest MS1 apex of the group's parts (a2-6 sialyl-T elutes at 3-9% of its a2-3 isomer), else its spectra join the part whose apex is nearest: on
            # GPST000134, whose high-mannose glycans fly as [M+K+H]2+ with in-source fragments at every apex, single spectra on small maxima were rows the
            # ground truth does not hold. Only within rt_diff of that apex, as a group holds every cluster of its m/z over the whole run, and on long
            # gradients whose DDA fragments each precursor again and again, joining at any distance pooled spectra hours apart. Further away, a single
            # spectrum on a maximum of at least 1% (a peak fragmented once) is a part of its own, and the rest (tails and background) is left out.
            # With single_spectrum_peaks, a single spectrum within rt_diff is a part of its own too, as DDA with dynamic exclusion on TOF and orbitrap MS2
            # fragments most peaks once or twice (requiring 2 spectra joined isomers and anomers 0.3-0.7 min apart into their neighbor's row), if its maximum
            # is a peak above the background of its m/z, as the ground-truth audit takes peaks: twice the median of the raw trace within 2 min, or above it
            # with a valley below half its height towards the nearest higher point (without that test, permethylated runs lost a third of their rows to
            # single spectra on noise maxima)
            min_apex = 0.01 * max(sm[tops[j]] for j in parts)

            def is_peak(a):
                med = np.median(trace[np.abs(t - t[a]) <= 2])
                higher = [h for h in (np.flatnonzero(sm[:a] > sm[a])[-1:], a + 1 + np.flatnonzero(sm[a + 1:] > sm[a])[:1]) if len(h)]
                valley = max((sm[min(a, h[0]):max(a, h[0]) + 1].min() / sm[a] for h in higher), default = 0)
                return sm[a] >= 2 * med or (sm[a] >= med and valley < 0.5)

            if split_only:
                for c in group:
                    part = np.searchsorted(bounds, c['RT'])
                    own = sorted(set(part.tolist()))

                    def on_peak(k):
                        # a spectrum within the half-height width of the part's MS1 peak, not only on its far flank; widened by half the re-trigger
                        # interval on either side, as DDA samples a precursor only every re-trigger interval, and a C18 peak narrower than that (half-height
                        # width 0.15 min, re-triggered every 0.26 min) holds its spectra just outside its half height on both flanks (the main isomer of a
                        # resolved pair then counted as no part of its own, and the pair stayed one cluster). The width is read on the smoothed trace
                        # also where the maxima are read on the raw one: with survey scans 4-10 s apart the raw half-height points fall a scan short, and a
                        # spectrum DDA took on the rising flank of the later isomer of a resolved pair (0.3 min before its apex) left that isomer no part
                        a = tops[k]
                        left = np.flatnonzero(smooth[:a] < smooth[a] / 2)[-1:]
                        right = a + 1 + np.flatnonzero(smooth[a + 1:] < smooth[a] / 2)[:1]
                        t0, t1 = t[left[0]] if len(left) else t[0], t[right[0]] if len(right) else t[-1]
                        return any(t0 - retrigger / 2 <= r <= t1 + retrigger / 2 for r, q in zip(c['RT'], part) if q == k)

                    # (a part's peak stands three times over the median of its trace within 2 min, the ground-truth audit's bar for adding a peak: below it, back-to-back maxima of
                    # one broad PGC peak split into rows; and it reaches a tenth of the highest part holding a spectrum on its own peak: a larger isomer 1-2 min
                    # away whose far flank alone the cluster reached set the bar for the isomers it holds, which then stayed one row)
                    peaked = [k for k in own if on_peak(k)]
                    keep = [k for k in peaked if sm[tops[k]] >= 0.1 * max(sm[tops[j]] for j in peaked) and sm[tops[k]] >= 3 * np.median(trace[np.abs(t - t[tops[k]]) <= 2])
                            and ((part == k).sum() >= 2 or (single_spectrum_peaks and is_peak(tops[k])))]
                    if len(keep) < 2:
                        placed.append(c)
                        continue
                    # (spectra of the other parts join the kept part whose peak is nearest)
                    halves = {k: {key: [] for key in ('m/z', 'RT', 'intensity', 'peak_d', 'precursor_charge', 'ms3')} for k in keep}
                    for x, k in enumerate(part):
                        h = halves[min(keep, key = lambda j: abs(rts1[lo + tops[j]] - rts1[lo + tops[k]]))]
                        for key in ('m/z', 'RT', 'intensity', 'peak_d', 'precursor_charge'):
                            h[key].append(c[key][x])
                        if c['RT'][x] == c['apex_rt']:
                            h['ms3'] += c['ms3']
                    for k, h in halves.items():
                        j = int(np.argmax(h['intensity']))
                        h['apex_int'], h['apex_mz'], h['apex_rt'], h['xic_rt'] = h['intensity'][j], h['m/z'][j], h['RT'][j], float(rts1[lo + tops[k]])
                        placed.append(h)
                continue
            keep = [k for k in parts if sm[tops[k]] >= min_apex and (len(parts[k]['RT']) >= 2 or (single_spectrum_peaks and is_peak(tops[k])))] or [max(parts, key = lambda k: sm[tops[k]])]
            dist = {k: min(abs(rts1[lo + tops[j]] - rts1[lo + tops[k]]) for j in keep) for k in parts if k not in keep}
            for k in [k for k in dist if dist[k] <= rt_diff]:
                into = parts[min(keep, key = lambda j: abs(rts1[lo + tops[j]] - rts1[lo + tops[k]]))]
                for key in ('m/z', 'RT', 'intensity', 'peak_d', 'precursor_charge', 'ms3'):
                    into[key] += parts[k][key]
            parts = {k: parts[k] for k in keep + [k for k in dist if dist[k] > rt_diff and len(parts[k]['RT']) == 1 and sm[tops[k]] >= min_apex]}
            for k, h in parts.items():
                j = int(np.argmax(h['intensity']))
                h['apex_int'], h['apex_mz'], h['apex_rt'], h['xic_rt'] = h['intensity'][j], h['m/z'][j], h['RT'][j], float(rts1[lo + tops[k]])
                placed.append(h)
        clusters = placed
    # The reducing end check only looks at the most intense clusters, so only they are pooled (ranked as wrap_inference ranks the rows)
    rows = None
    if top_n is not None:
        ranks = pd.DataFrame([[c['intensity'][np.argmax(c['intensity'])], len(c['RT'])] for c in clusters], columns = ['intensity', 'num_spectra'])
        rows = sorted(ranks.sort_values(['intensity', 'num_spectra'], ascending = False, kind = 'stable').index[:top_n])
        clusters = [clusters[i] for i in rows]
    # A cluster's spectra add up in its pooled spectrum, so those far below its apex count for little, unless there are many: a run that fragments the
    # same precursor in every cycle strings the baseline around a peak into its cluster, hundreds of spectra of background ions that outweigh the few of
    # the elution. Where the spectra below a twentieth of the apex hold a tenth of the cluster's precursor signal, come at least once a second over its
    # span, and mostly do not look like the pooled spectrum of the others (cosine < 0.75, which a tail's spectra reach), they stay out of its pool (and
    # in its count, its span, its scans, and its precursor readings, as the spectra of a tail do). The tails that data-dependent runs fragment again
    # every few seconds to minutes pool as before, as do those of a precursor fragmented in every cycle, which look like its peak
    for cluster in clusters:
        ints = np.nan_to_num(np.array(cluster['intensity'], dtype = float))
        low = ints < 0.05 * ints.max()
        if low.any() and ints[low].sum() >= 0.1 * ints.sum() and low.sum() >= 60 * (max(cluster['RT']) - min(cluster['RT'])) > 0:
            peak = ms2_vector([d for d, off in zip(cluster['peak_d'], low) if not off], max_mz)
            if np.median([ms2_vector([d], max_mz) @ peak for d, off in zip(cluster['peak_d'], low) if off]) < 0.75:
                cluster['all_d'], cluster['peak_d'] = cluster['peak_d'], [d for d, off in zip(cluster['peak_d'], low) if not off]
                cluster['pooled_rt'] = [rt for rt, off in zip(cluster['RT'], low) if not off]
    # Create a condensed dataframe
    condensed_data = []
    # The spectra still to bin, all at once: one stable argsort and reduceat over their peaks by spectrum and bin gives each spectrum the arrays
    # bin_intensities gives it, bitwise (one call per spectrum was ~15% of condensing a large run); peaks of other types than Python floats go through it
    todo = list({id(s): s for c in clusters if (tuple(map(id, c['peak_d'])), peak_tol, min_mz, max_mz, bin_num) not in merged for s in c['peak_d']
                 if ('bin', id(s), min_mz, max_mz, bin_num) not in merged and set(map(type, s)).union(map(type, s.values())) <= {float}}.values())
    # In chunks of 2048 spectra, each kept as its occupied bins (indices, intensities, remainders): an MS2 spectrum fills a median ~190 of the 2048 bins,
    # and the dense arrays of every spectrum took 0.54 GB on GPST000403 (17,606 MS2)
    for first in range(0, len(todo), 2048):
        chunk = todo[first:first + 2048]
        sizes = [len(s) for s in chunk]
        mzs = np.fromiter(chain.from_iterable(chunk), np.float64, sum(sizes)).astype(np.float32)
        ints = np.fromiter(chain.from_iterable(s.values() for s in chunk), np.float64, sum(sizes))
        owner = np.repeat(np.arange(len(chunk)), sizes)
        in_range = (mzs > frames[0]) & (mzs <= frames[-1])
        mzs, ints, owner = mzs[in_range], ints[in_range], owner[in_range]
        owners, nz, binned, remainder = np.zeros(0, dtype = np.intp), np.zeros(0, dtype = np.intp), np.zeros(0), np.zeros(0)
        if len(mzs):
            bins = np.digitize(mzs, frames, right = True)
            keys = owner * (bin_num + 1) + bins
            order = np.argsort(keys, kind = 'stable')
            # (the runs of equal sorted keys, which np.unique found by sorting them again, and each peak's run, which searchsorted found by bisection)
            sorted_keys = keys[order]
            run = np.concatenate([[True], sorted_keys[1:] != sorted_keys[:-1]])
            starts = np.flatnonzero(run)
            unique_keys, of_run = sorted_keys[starts], np.empty(len(keys), dtype = np.intp)
            of_run[order] = np.cumsum(run) - 1
            remainders = (mzs - frames[bins - 1]) * (ints == np.maximum.reduceat(ints[order], starts)[of_run])
            binned, remainder = np.add.reduceat(ints[order], starts), np.maximum.reduceat(remainders[order], starts)
            # (the bins come by spectrum, then bin, the order flatnonzero gave them on each spectrum's dense arrays, which are no longer made; a bin whose
            # intensity and remainder are both zero is not kept)
            occupied = (binned != 0) | (remainder != 0)
            owners, nz, binned, remainder = unique_keys[occupied] // (bin_num + 1), unique_keys[occupied] % (bin_num + 1) - 1, binned[occupied], remainder[occupied]
        cuts = np.searchsorted(owners, np.arange(1, len(chunk)))
        for s, nz_s, b, r in zip(chunk, np.split(nz.astype(np.int16), cuts), np.split(binned, cuts), np.split(remainder, cuts)):
            merged[('bin', id(s), min_mz, max_mz, bin_num)] = (s, nz_s, b, r)
    # The fragment peaks of every cluster still to pool whose peaks are Python floats (as every loader gives them) are grouped across its spectra by
    # mass proximity in numpy, for many clusters at once, bitwise identical to the loop below: a stable argsort is sorted's order, a group starts at the
    # first peak further than peak_tol from the group's first one, a group below 8 peaks adds up its weighted masses left to right and its intensities
    # as sum does (compensated from Python 3.12), a larger one as np.average does. (One cluster at a time, the ~120 numpy calls each took were most of
    # the pooling of a large run; in batches of about a million peaks, which bounds the arrays)
    to_pool = [c for c in clusters if (tuple(map(id, c['peak_d'])), peak_tol, min_mz, max_mz, bin_num) not in merged
               and all(set(map(type, spec)).union(map(type, spec.values())) <= {float} for spec in c['peak_d'])]
    pooled, batches, size = {}, [[]], 0
    for c in to_pool:
        if size >= 2 ** 20:
            batches.append([])
            size = 0
        batches[-1].append(c)
        size += sum(map(len, c['peak_d']))
    for batch in batches:
        counts = np.array([sum(map(len, c['peak_d'])) for c in batch], dtype = np.intp)
        ms = np.fromiter(chain.from_iterable(spec for c in batch for spec in c['peak_d']), float, int(counts.sum()))
        ints = np.fromiter(chain.from_iterable(spec.values() for c in batch for spec in c['peak_d']), float, len(ms))
        owner = np.repeat(np.arange(len(batch)), counts)
        # (a cluster with a NaN m/z goes through the loop below, which sorts as sorted does)
        if np.isnan(ms).any():
            fine = np.bincount(owner[np.isnan(ms)], minlength = len(batch)) == 0
            batch, counts, ms, ints = [c for c, f in zip(batch, fine) if f], counts[fine], ms[fine[owner]], ints[fine[owner]]
            owner = np.repeat(np.arange(len(batch)), counts)
        ends = np.cumsum(counts)
        # Each cluster's peaks sorted by m/z, and for every peak the first one of its cluster further than peak_tol (found by searchsorted, then corrected
        # to the loop's own subtraction)
        order, nxt = np.empty(len(ms), dtype = np.intp), np.empty(len(ms), dtype = np.intp)
        for a, b in zip((ends - counts).tolist(), ends.tolist()):
            o = np.argsort(ms[a:b], kind = 'stable')
            m = ms[a:b][o]
            order[a:b], nxt[a:b] = o + a, np.searchsorted(m, m + peak_tol, side = 'right') + a
        ms, ints, cluster_end = ms[order], ints[order], ends[owner]
        while (fix := (nxt < cluster_end) & (ms[np.minimum(nxt, len(ms) - 1)] - ms <= peak_tol)).any():
            nxt[fix] += 1
        while (fix := ~(ms[nxt - 1] - ms <= peak_tol)).any():
            nxt[fix] -= 1
        # A group starts at every cluster's first peak and at every peak further than peak_tol from the one before it, which no group can span; the
        # chain from a group's first peak needs following only within the stretches between such peaks that are wider than peak_tol, all of them at once
        opens = np.zeros(len(ms), dtype = bool)
        opens[(ends - counts)[counts > 0]] = True
        stretch = np.flatnonzero(opens | ~(np.diff(ms, prepend = -np.inf) <= peak_tol))
        stretch_end = np.append(stretch[1:], len(ms))[:len(stretch)]
        wide = ~(ms[stretch_end - 1] - ms[stretch] <= peak_tol)
        starts, k, end = [stretch], stretch[wide], stretch_end[wide]
        while len(k):
            k = nxt[k]
            inside = k < end
            k, end = k[inside], end[inside]
            starts.append(k)
        bounds = np.append(np.sort(np.concatenate(starts)), len(ms))
        sizes = np.diff(bounds)
        small = sizes < 8
        idx = np.minimum(bounds[:-1][small, None] + np.arange(7), len(ms) - 1)
        valid = np.arange(7) < sizes[small, None]
        prods, weights = np.where(valid, ms[idx] * ints[idx], 0.0), np.where(valid, ints[idx], 0.0)
        num, den, total, comp = (np.zeros(len(idx)) for _ in range(4))
        for c in range(int(sizes[small].max(initial = 0))):
            num = num + prods[:, c]
            den = den + weights[:, c]
            if COMPENSATED_SUM:
                t = total + weights[:, c]
                comp += np.where(np.abs(total) >= np.abs(weights[:, c]), (total - t) + weights[:, c], (weights[:, c] - t) + total)
                total = t
        # A group of zero-intensity peaks is no peak (np.average raised for it)
        keep = np.ones(len(sizes), dtype = bool)
        keep[np.flatnonzero(small)[den == 0]] = False
        keys, values = np.empty(len(sizes)), np.empty(len(sizes))
        keys[small] = num / np.where(den == 0, 1.0, den)
        values[small] = np.where((comp != 0) & np.isfinite(comp), total + comp, total) if COMPENSATED_SUM else den
        # Groups of 8 to 128 peaks at once too, largest first: np.sum adds up eight running sums over blocks of 8, combined pairwise, then the rest one
        # by one, and adds that to 0.0; sum as above. Larger groups one at a time
        mid = np.flatnonzero(~small & (sizes <= 128))
        mid = mid[np.argsort(-sizes[mid], kind = 'stable')]
        first, n = bounds[mid], sizes[mid]
        blocks, rest = n // 8, n % 8
        sums = []
        for x in (ints, ms * ints):
            r = x[first[:, None] + np.arange(8)]
            for k in range(1, int(blocks.max(initial = 0))):
                r[:np.count_nonzero(blocks > k)] += x[first[:np.count_nonzero(blocks > k), None] + 8 * k + np.arange(8)]
            res = ((r[:, 0] + r[:, 1]) + (r[:, 2] + r[:, 3])) + ((r[:, 4] + r[:, 5]) + (r[:, 6] + r[:, 7]))
            for j in range(int(rest.max(initial = 0))):
                res[rest > j] += x[first[rest > j] + 8 * blocks[rest > j] + j]
            sums.append(0.0 + res)
        den, total, comp = sums[0], np.zeros(len(mid)), np.zeros(len(mid))
        for j in range(int(n[0]) if len(n) else 0):
            cnt = np.count_nonzero(n > j)
            w = ints[first[:cnt] + j]
            if COMPENSATED_SUM:
                t = total[:cnt] + w
                comp[:cnt] += np.where(np.abs(total[:cnt]) >= np.abs(w), (total[:cnt] - t) + w, (w - t) + total[:cnt])
                total[:cnt] = t
            else:
                total[:cnt] += w
        keep[mid[den == 0]] = False
        keys[mid] = sums[1] / np.where(den == 0, 1.0, den)
        values[mid] = np.where((comp != 0) & np.isfinite(comp), total + comp, total) if COMPENSATED_SUM else total
        for g in np.flatnonzero(sizes > 128):
            a, b = bounds[g], bounds[g + 1]
            den = ints[a:b].sum()
            if den == 0:
                keep[g] = False
                continue
            keys[g] = (ms[a:b] * ints[a:b]).sum() / den
            values[g] = sum(ints[a:b].tolist())
        # Each cluster's groups by intensity, ties in m/z order, as sorted gives them (one dict made, not two; the two where keys repeat or are NaN)
        group_owner, keys, values = owner[bounds[:-1]][keep], keys[keep], values[keep]
        plain = np.ones(len(batch), dtype = bool)
        plain[group_owner[1:][(group_owner[1:] == group_owner[:-1]) & ~(np.diff(keys) > 0)]] = False
        plain[group_owner[np.isnan(values)]] = False
        cuts = np.cumsum(np.bincount(group_owner, minlength = len(batch))).tolist()
        for c, a, b, p in zip(batch, [0] + cuts[:-1], cuts, plain.tolist()):
            if p:
                o = np.argsort(-values[a:b], kind = 'stable')
                pooled[id(c)] = dict(zip(list(keys[a:b][o]), values[a:b][o].tolist()))
            else:
                pooled[id(c)] = dict(sorted(dict(zip(list(keys[a:b]), values[a:b].tolist())).items(), key = lambda x: x[1], reverse = True))
    for cluster in clusters:
        highest_intensity_index = np.argmax(cluster['intensity'])
        highest_intensity = cluster['intensity'][highest_intensity_index]
        # Without accurate survey scans (mz_ppm), a cluster's charge is the charge most of its spectra carry, not its apex spectrum's alone: an ion trap
        # reads each scan's charge state from an envelope whose isotopes it merges, and a cluster whose apex scan was read wrong took the wrong charge
        # (disialylated [M-2H]2- clusters read as z = 3 in 6 of 44 and 17 of 50 spectra, the apex among them, lost their composition to z = 3 candidates)
        rep_charge = cluster['precursor_charge'][highest_intensity_index]
        votes = Counter(z for z in cluster['precursor_charge'] if z is not None and z == z).most_common(2)
        if not mz_ppm and rep_charge is not None and rep_charge == rep_charge and len(votes) > 1 and votes[0][1] > votes[1][1]:
            rep_charge = votes[0][0]
        if highest_intensity > 0:
            rep_mz = cluster['m/z'][highest_intensity_index]
            mean_rt = cluster['RT'][highest_intensity_index]
            # DDA re-triggers on the 13C peak of a multiply charged precursor once its monoisotopic peak is excluded, and where an ion-trap survey scan
            # merges the isotopes into one centroid as intense as the monoisotopic one, the loader cannot walk it down; such spectra chain into their
            # precursor's cluster, whose apex they can be. A cluster whose spectra 0.3-0.7 m/z below its apex hold at least half the intensity of those above is reported at the strongest of them
            mzs_c, ints_c = np.array(cluster['m/z'], dtype = float), np.array(cluster['intensity'], dtype = float)
            lower = (mzs_c >= rep_mz - 0.7) & (mzs_c <= rep_mz - 0.3)
            if lower.any() and ints_c[lower].sum() >= 0.5 * ints_c[mzs_c > rep_mz - 0.3].sum():
                rep_mz = float(mzs_c[lower][np.argmax(ints_c[lower])])
        else:
            rep_mz = min(cluster['m/z'])
            mean_rt = np.mean(cluster['RT'])
        mean_rt = cluster.get('xic_rt', mean_rt)
        # The row's last columns (one frame made, not four or five columns added): the first and last retention time of the cluster's spectra (whether two
        # clusters are one chromatographic peak), the spectra it pools and their RTs (training data re-pools subsets of them; references, not copies), the
        # m/z and scans of all its spectra, and the MS3 spectra of its spectra
        members = [(min(cluster['RT']), max(cluster['RT'])), list(cluster['peak_d']), list(cluster.get('pooled_rt', cluster['RT'])), list(cluster['m/z']),
                   [scan_of[id(d)] for d in cluster.get('all_d', cluster['peak_d']) if id(d) in scan_of]] + ([cluster['ms3']] if 'ms3' in df.columns else [])
        # The same spectra in the same order pool to the same spectrum (the cached entry keeps them, so their ids stay theirs)
        key = (tuple(map(id, cluster['peak_d'])), peak_tol, min_mz, max_mz, bin_num)
        if key in merged:
            _, peaks, binned_intensities, mz_remainder = merged[key]
            condensed_data.append([rep_mz, mean_rt, highest_intensity, peaks, binned_intensities, mz_remainder, len(cluster['RT']), rep_charge] + members)
            continue
        # Cluster fragment peaks across spectra by mass proximity, then weight-average mass and sum intensity
        if id(cluster) in pooled:
            peaks = pooled[id(cluster)]
        else:
            mi_pairs = sorted([(m, i) for spec in cluster['peak_d'] for m, i in spec.items()], key = lambda x: x[0])
            starts, grp_start = [], None
            for k, (m, _) in enumerate(mi_pairs):
                if grp_start is None or not m - grp_start <= peak_tol:
                    starts.append(k)
                    grp_start = m
            pk = {}
            for a, b in zip(starts, starts[1:] + [len(mi_pairs)]):
                ms, ints = zip(*mi_pairs[a:b])
                # np.average written out for groups below 8 float peaks, which numpy also adds up one by one (bitwise identical)
                if b - a < 8 and all(isinstance(x, float) for x in ms + ints):
                    num = den = 0.0
                    for m, i in zip(ms, ints):
                        num += m * i
                        den += i
                    if den == 0:
                        continue
                    pk[np.float64(num / den)] = sum(ints)
                elif sum(ints) != 0:
                    pk[np.average(ms, weights = ints)] = sum(ints)
            peaks = dict(ranked_peaks(pk))
        # The spectra binned (dense again from their occupied bins) and averaged
        binned_intensities, mz_remainder = np.zeros((len(cluster['peak_d']), bin_num)), np.zeros((len(cluster['peak_d']), bin_num))
        for row, spec in enumerate(cluster['peak_d']):
            k = ('bin', id(spec), min_mz, max_mz, bin_num)
            if k not in merged:
                b, r = bin_intensities(spec, frames)
                nz = np.flatnonzero((b != 0) | (r != 0)).astype(np.int16)
                merged[k] = (spec, nz, b[nz], r[nz])
            nz, b, r = merged[k][1:]
            binned_intensities[row, nz], mz_remainder[row, nz] = b, r
        binned_intensities = np.mean(binned_intensities, axis = 0)
        mz_remainder = np.mean(mz_remainder, axis = 0)
        # Bin intensity normalization
        binned_intensities = binned_intensities / binned_intensities.sum()
        # Read-only, as the tables condensed from these spectra share them (the reducing end and class checks condense a run up to 5 more times)
        binned_intensities.flags.writeable = mz_remainder.flags.writeable = False
        merged[key] = (cluster['peak_d'], peaks, binned_intensities, mz_remainder)
        num_spectra = len(cluster['RT'])
        # Without MS1, the apex precursor intensity is the abundance: it tracks MS1 peak areas far better than summing or integrating
        # the precursor intensities of however many MS2 spectra dynamic exclusion happened to allow
        condensed_data.append(
            [rep_mz, mean_rt, highest_intensity, peaks, binned_intensities, mz_remainder, num_spectra, rep_charge] + members)
    return pd.DataFrame(condensed_data, columns = ['m/z', 'RT', 'intensity', 'peak_d', 'binned_intensities', 'mz_remainder', 'num_spectra', 'precursor_charge',
                                                   'rt_range', 'member_peaks', 'member_rts', 'member_mzs', 'member_scans'] + (['ms3'] if 'ms3' in df.columns else []), index = rows)


_TOPOLOGIES = {}
# create_struct_map of df_glycan per class and settings (indexed like df_glycan): every pass over a file (reducing end and glycan class checks, the
# other-class pass, the other classes' maps with accurate survey scans) and every file with the same settings builds the same map
_STRUCT_MAPS = {}
CLASS_CODES = {'O': 0, 'N': 1, 'free': 2, 'lipid': 2}


def glycan_classes(glycan_class):
    # A run holds one glycan class (a string) or several measured together (a list, e.g., ['N', 'O'] for N- and O-glycans released from one sample)
    classes = [glycan_class] if isinstance(glycan_class, str) else list(dict.fromkeys(glycan_class))
    if not classes or any(c not in CLASS_CODES for c in classes):
        raise ValueError(f"Unknown glycan_class {glycan_class!r}; use 'O', 'N', 'free', or 'lipid', or a list of them for a run of several classes.")
    return classes


LC_TYPES, TRAPS = ('PGC', 'C18', 'other', 'infusion'), ('linear', 'orbitrap', 'amazon', 'other')
TAXONOMY_LEVELS = ('Species', 'Genus', 'Family', 'Order', 'Class', 'Phylum', 'Kingdom', 'Domain')


def setting_values(lc, trap, taxonomy_level):
    # lc, trap, and taxonomy_level as written in any case: 'pgc' ran as lc 'other' (without the PGC steps), 'Orbitrap' with ion-trap tolerances, and 'class'
    # failed with KeyError 'class'. Any other lc runs as 'other' (the training data's 'HILIC'), trap 'tof' is 'other' as the loaders call TOF MS2, and
    # another trap or taxonomy level is named
    if (matched := 'other' if str(trap).lower() == 'tof' else next((x for x in TRAPS if x == str(trap).lower()), None)) is None:
        raise ValueError(f"Unknown trap {trap!r}; use 'linear', 'orbitrap', 'amazon', or 'other' (e.g., TOF).")
    if (level := next((x for x in TAXONOMY_LEVELS if x.lower() == str(taxonomy_level).lower()), None)) is None:
        raise ValueError(f"Unknown taxonomy_level {taxonomy_level!r}; use one of {', '.join(TAXONOMY_LEVELS)}.")
    return next((x for x in LC_TYPES if x.lower() == str(lc).lower()), lc), matched, level


def in_classes(glycan, classes, conf = None, extra_thresh = 0.3):
    # enforce_class for several classes: a structure of any of them, or (with conf) one more likely than extra_thresh
    return any(enforce_class(glycan, c) for c in classes) or (conf is not None and conf > extra_thresh)


def create_struct_maps(df_glycan, classes, filter_out = None, phylo_level = 'Kingdom', phylo_filter = 'Animalia', maps = None):
    # create_struct_map of several classes as one: a composition's candidate structures are those of every class whose database has it (its topologies,
    # else its most common structure), so a spectrum is scored, and goes to the model, as a glycan of each class its composition belongs to
    # (maps: create_struct_map of df_glycan per class, if already made)
    maps = maps or [create_struct_map(df_glycan, c, filter_out = filter_out, phylo_level = phylo_level, phylo_filter = phylo_filter) for c in classes]
    if len(maps) == 1:
        return maps[0]
    comp_map = {k: v for m in maps[::-1] for k, v in m[0].items()}
    topo_map = {k: list(dict.fromkeys(s for m in maps for s in (m[2].get(k) or ([m[0][k]] if k in m[0] else [])))) for k in comp_map}
    return comp_map, pd.concat([m[1] for m in maps]), topo_map


def create_struct_map(df_glycan, glycan_class, filter_out = None, phylo_level = 'Kingdom', phylo_filter = 'Animalia'):
    processed_df_use = df_glycan[df_glycan[phylo_level].apply(lambda x: phylo_filter in x) & (df_glycan['glycan_type'] == glycan_class)]
    if filter_out:
        processed_df_use = processed_df_use.iloc[
            [i for i, x in enumerate(processed_df_use.Composition) if not filter_out.intersection(x)]]
    processed_df_use = processed_df_use.assign(comp_str = [stringify_dict(x) for x in processed_df_use.Composition])
    processed_df_use = processed_df_use.assign(
        ref_counts = processed_df_use.loc[:, 'ref'].map(len) + processed_df_use.loc[:, 'tissue_ref'].map(len) +
                     processed_df_use.loc[:, 'disease_ref'].map(len))
    processed_df_use = processed_df_use[~(processed_df_use['glycan'].str.contains("}"))]
    processed_df_use = processed_df_use.sort_values('ref_counts', ascending = False, kind = 'stable')
    small = np.array([0 < sum(x.values()) < 6 for x in processed_df_use.Composition], dtype = bool)
    # Only the topology map of compositions below 6 residues needs topologies; every run builds these maps (also for the other classes with accurate
    # MS1), so they are kept across calls
    topologies = [_TOPOLOGIES[x] if x in _TOPOLOGIES else _TOPOLOGIES.setdefault(x, structure_to_basic(x)) for x in processed_df_use['glycan'][small]]
    processed_df_use = processed_df_use.assign(
        glycan = [x.replace('-ol', '').replace('1Cer', '') for x in processed_df_use.glycan])
    small_comps = processed_df_use[small].assign(topology = topologies)
    df_use_unq_topos = small_comps.groupby('topology').first().groupby('comp_str').agg(list)
    topology_map = dict(zip(df_use_unq_topos.index, df_use_unq_topos.glycan))
    df_use_unq_comps = processed_df_use.groupby('comp_str').first()
    common_struct_map = dict(zip(df_use_unq_comps.index, df_use_unq_comps.glycan))
    return common_struct_map, processed_df_use, topology_map


def class_struct_maps(classes, filter_out, taxonomy_level, taxonomy_filter):
    # create_struct_map of glycowork's database for each class, made once for the same settings (_STRUCT_MAPS)
    keys = [(id(glycan_loader.df_glycan), c, frozenset(filter_out), taxonomy_level, taxonomy_filter) for c in classes]
    return [_STRUCT_MAPS[k] if k in _STRUCT_MAPS else _STRUCT_MAPS.setdefault(k, create_struct_map(
        glycan_loader.df_glycan, c, filter_out = filter_out, phylo_level = taxonomy_level, phylo_filter = taxonomy_filter)) for c, k in zip(classes, keys)]


def other_class_maps(classes, filter_out, taxonomy_level, taxonomy_filter):
    # the database, composition map, and topology map of the N, O, and free glycans that are not the run's own classes (assign_candidate_structures'
    # cross_class), None if it has them all
    others = [c for c in ['N', 'O', 'free'] if c not in classes]
    if not others:
        return None
    maps = class_struct_maps(others, filter_out, taxonomy_level, taxonomy_filter)
    return (pd.concat([m[1] for m in maps]), {k: v for m in maps[::-1] for k, v in m[0].items()}, {k: v for m in maps[::-1] for k, v in m[2].items()})


def vocabulary_maps(classes, glycans, filter_out):
    # the model's structures of the classes as a database, composition map, and topology map (assign_candidate_structures' vocabulary), None if it has none;
    # kept per vocabulary and class
    maps = []
    for c in classes:
        if (k := ('vocabulary', id(glycans), c, frozenset(filter_out))) not in _STRUCT_MAPS:
            vocab = [g for g in glycans if enforce_class(g, c) and get_comp(g)]
            _STRUCT_MAPS[k] = create_struct_map(pd.DataFrame({'glycan': vocab, 'glycan_type': c, 'Composition': [get_comp(g) for g in vocab], 'Kingdom': [['vocabulary']] * len(vocab),
                                                              'ref': [[]] * len(vocab), 'tissue_ref': [[]] * len(vocab), 'disease_ref': [[]] * len(vocab)}),
                                                c, filter_out = filter_out, phylo_level = 'Kingdom', phylo_filter = 'vocabulary') if vocab else None
        if _STRUCT_MAPS[k] is not None:
            maps.append(_STRUCT_MAPS[k])
    comp_map, database, topo_map = create_struct_maps(None, classes, maps = maps) if maps else (None, None, None)
    return (database, comp_map, topo_map) if maps else None


def structure_classes(classes, databases):
    # the class of each database structure (the first of classes that has it), for the model input of a run of several classes
    struct_class = {}
    for structs in databases:
        for c in classes:
            for g in structs.loc[structs['glycan_type'] == c, 'glycan']:
                struct_class.setdefault(g, c)
    return struct_class


def analyzer_tolerance(trap, other = 0.05):
    # the fragment tolerance (Da) and ppm of an MS2 analyzer, (None, None) for ion traps, whose fragments are matched in the precursor window
    return {'orbitrap': (0.02, 15), 'other': (other, None)}.get(trap, (None, None))


def modification_code(modification, mass_tag, sample_prep):
    # The model knows permethylated spectra by their own modification code (as build_training_pickles encodes them), whatever the reducing end. A free
    # reducing end (custom without mass_tag) is fed as reduced: build_training_pickles codes every reducing end but reduced and permethylated as 2, with
    # the labels, while free and reduced glycans fragment alike (reducing-end ions 2 Da apart); GPST000578 0.887 -> 0.932, GPST000570_N 0.651 -> 0.667
    if sample_prep in ('permethylated', 'deuteropermethylated'):
        return 'permethylated'
    return 'reduced' if modification is None and not mass_tag else modification


def pool_augmented(preds, pred_conf, tta):
    # the model's structures and probabilities per input, as the max over the 3 augmented copies of each test-time augmented input (tta; they come first in
    # the loader), a plain input has one copy
    order = np.concatenate([np.flatnonzero(tta), np.flatnonzero(~tta)])
    sizes = np.where(tta[order], 3, 1)
    preds_in, conf_in = [None] * len(tta), [None] * len(tta)
    for i, start, n in zip(order, np.cumsum(sizes) - sizes, sizes):
        combs = [dict(zip(cp, cc)) for cp, cc in zip(preds[start:start + n], pred_conf[start:start + n])]
        combs = dict(sorted(average_dicts(combs, mode = 'max').items(), key = lambda x: x[1], reverse = True))
        preds_in[i], conf_in[i] = list(combs.keys()), list(combs.values())
    return preds_in, conf_in


def composition_structures(df, classes, pred_thresh, extra_thresh, sialic_derivatization = None):
    """the model's structures (column predictions: (structure, probability) lists) that have their row's composition, and those of them the glycan classes
    allow, each most likely first, and the rows (index) whose hexose ladder is a database structure at pred_thresh"""
    isomers = [[g for g in preds if g[1] > pred_thresh / 10 and get_comp(g[0]) == comp] for preds, comp in zip(df['predictions'], df['composition'])]
    if sialic_derivatization is not None:
        # The composition gives each sialic acid's linkage, which replaces the linkages the model learned from underivatized spectra (it gives the topology)
        isomers = []
        for preds, comp in zip(df['predictions'], df['composition']):
            resolved = [(fit_sialic_linkages(g, comp), c) for g, c in preds if c > pred_thresh / 10 and get_comp(g) == plain_composition(comp)]
            isomers.append([(g, c) for k, (g, c) in enumerate(resolved) if g is not None and g not in [r[0] for r in resolved[:k]]])
    # A cross-class structure needs extra_thresh, unless it is more likely than every in-class isomer of that composition:
    # the class prior may veto a composition's cross-class structures, but should not make the row pick a less likely isomer.
    # A composition of another class only reached the model because no composition of glycan_class explains the spectrum, so it needs no veto
    best_in_class = [max([g[1] for g in preds if g[1] > pred_thresh and in_classes(g[0], classes)], default = 0) for preds in isomers]
    allowed = [[g for g in preds if g[1] > pred_thresh and (in_classes(g[0], classes, g[1], extra_thresh = extra_thresh) or 0 < best_in <= g[1] or xc)]
               for preds, best_in, xc in zip(isomers, best_in_class, df['cross_class'])]
    # A hexose ladder spectrum (assign_candidate_structures) is the 1-4 linked glucose chain its 2,4A ions show: with the model's probability for it if
    # that exceeds pred_thresh, else as a database structure at pred_thresh (the model prefers milk galacto-oligosaccharides of Hex4 and rarely has the
    # longer chains, and the rescue of wrap_inference gave its top prediction of the precursor's mass, the sulfated O-glycan)
    ladder_rows = set()
    for i in np.flatnonzero(df['hexose_ladder'].values.astype(bool)):
        g = df['candidate_structure'].iloc[i]
        if not isinstance(g, str):
            continue
        p = next((c for s, c in df['predictions'].iloc[i] if s == g), 0)
        isomers[i], allowed[i] = [(g, round(max(p, pred_thresh), 4))], [(g, round(max(p, pred_thresh), 4))]
        if p <= pred_thresh:
            ladder_rows.add(df.index[i])
    return isomers, allowed, ladder_rows


def precursor_adducts(comp_mass, mzs, charges, adduct_list, mass_tolerance):
    # the charge carriers other than protons (adduct_list) that precursors of a composition's mass read as, e.g., [M+Na]+, [M+2Na]2+, [M+Cl]-
    spec_masses = mzs * charges
    return [adduct for adduct in adduct_list if
            np.any(np.abs(comp_mass + carrier_mass(adduct) - spec_masses) < mass_tolerance) or
            np.any(np.abs(comp_mass + carrier_mass(adduct) * charges - spec_masses) < mass_tolerance)]


def candidate_crumbs_settings(comp, charge, adducts, modification, mass_tag, sample_prep, sialic_derivatization, fragment_ppm, offset = 0):
    """CandyCrumbs' settings for a candidate structure of a composition at a precursor's (signed) charge with its adducts (precursor_adducts), and whether a
    sulfate or phosphate holds the charge (offset: the mass by which its reducing end differs from the run's)"""
    # A sulfate or phosphate, far more acidic than anything else in a glycan, holds the charge of a negative ion, which then fragments charge-remotely:
    # fragments without it hardly show (a monosulfated disaccharide gives B1 and C1, or Y1 and Z1, never the four annotations crumbs_thresh asks for),
    # and the intact precursor loses small neutrals instead (ketene and C2H4O2 of a reduced HexNAc, water, CO2 of a sialic acid). It loses SO3 (HPO3)
    # only if another acidic group can take the charge (a sialic acid, a further sulfate), so a monosulfated [M-H]- does not (a hexose oligomer read as
    # sulfated core 2, 667, explained its 1% peak at M - 80 so). A phosphorylcholine's phosphodiester does the same, and its own loss is trimethylamine
    fixed_charge = charge < 0 and any(comp.get(k, 0) for k in ('S', 'P', 'PCho'))
    return dict(simplify = False, charge = charge, disable_global_mods = (not adducts or charge < 0) and not fixed_charge, disable_X_cross_rings = True,
                disable_A_cross_rings = charge > 0, max_cleavages = 2, mass_tag = crumbs_mass_dict.get((modification, sample_prep), 0) + (mass_tag or 0) + offset,
                sample_prep = sample_prep, sialic_derivatization = sialic_derivatization, mass_threshold_ppm = fragment_ppm, metal_cations = precursor_metals(adducts)), fixed_charge


# What listed_glycans made of each glycan database of the user's (by its entries)
_LISTED = {}


def listed_glycans(database):
    """a glycan database of the user's (read_glycan_database) as a run takes it: its structures (without -ol, as structure maps and the model write them),
    its compositions (as stringify_dict keys), and reported_as, the database glycans as which a structure is reported: itself if it is one of them or a more
    specific version of one (compare_glycans' subsumes: linkages a listed structure leaves open filled in), or a structure of one of its compositions; the
    listed structures it may be if it leaves open what they do not (linkage hedges, floating parts in some placement, as the model's vocabulary holds them);
    else none. A listed structure with parts of unknown place ({...}, as structure maps leave them out) counts as its composition"""
    key = tuple(map(str, database))
    if key not in _LISTED:
        structures = list(dict.fromkeys(g.replace('-ol', '').replace('1Cer', '') for g in database if isinstance(g, str) and '{' not in g))
        by_comp = defaultdict(list)
        for g in structures:
            by_comp[stringify_dict(get_comp(g))].append(g)
        comps, seen = {stringify_dict(c if isinstance(c, dict) else get_comp(c)) for c in database if isinstance(c, dict) or '{' in c}, {}

        def reported_as(glycan):
            if glycan not in seen:
                plain = glycan.replace('-ol', '').replace('1Cer', '')
                comp = stringify_dict(get_comp(plain))
                if comp in comps or plain in by_comp[comp] or any(compare_glycans(g, plain, subsumes = True) for g in by_comp[comp]):
                    seen[glycan] = [glycan]
                else:
                    try:
                        placed = get_possible_topologies(plain) if '{' in plain else [plain]
                    except Exception:
                        placed = [plain]
                    seen[glycan] = [g for g in by_comp[comp] if compare_glycans(plain, g, subsumes = True) or any(compare_glycans(p, g) for p in placed)]
            return seen[glycan]

        _LISTED[key] = (structures, comps, reported_as)
    return _LISTED[key]


def database_note(database, glycans, only):
    # What a run says of a glycan database of the user's: its structures, how many of them the model does not know (glycans), and its compositions
    structures, comps, _ = listed_glycans(database)
    known = defaultdict(list)
    for g in glycans:
        known[stringify_dict(get_comp(g))].append(g)
    new = sum(not any(compare_glycans(v, g) for v in known[stringify_dict(get_comp(g))]) for g in structures)
    return (f"Glycan database: {len(structures)} structure{'s' * (len(structures) != 1)} ({new} of them unknown to the model, found by their fragments) and "
            f"{len(comps)} composition{'s' * (len(comps) != 1)}, {'in place of' if only else 'beside'} glycowork's database.")


def database_maps(database, classes, maps, only, filter_out, glycans):
    """structure maps (create_struct_maps) of a run with a glycan database of the user's (read_glycan_database): a composition's candidate structures are its
    structures in that database, then those of the run's own maps (maps: composition map, database, topology map), else of the model's vocabulary
    (glycans), else of glycowork's database of any taxon, which score the composition's spectra as they would without the database (with only, wrap_inference
    reports none of them unless the database gives their composition without a structure). With only, the database's compositions are the only ones"""
    structures, comps, _ = listed_glycans(database)
    # What the user excludes stays out; the default HexA does not, as listed glycans with a GlcA are meant
    excluded = set(filter_out) - {'HexA'}
    topo_map = defaultdict(list)
    for g in structures:
        if not excluded.intersection(get_comp(g)):
            topo_map[stringify_dict(get_comp(g))].append(g)
    own_comps, own_frame, own_topo = maps
    for k in list(topo_map) + sorted(comps - set(topo_map)):
        found = own_topo.get(k) or ([own_comps[k]] if k in own_comps else [])
        found = found or [g for g in glycans if stringify_dict(get_comp(g)) == k and any(enforce_class(g, c) for c in classes)][:1]
        found = found or [g.replace('-ol', '').replace('1Cer', '') for g, t in zip(glycan_loader.df_glycan['glycan'], glycan_loader.df_glycan['glycan_type']) if t in classes and
                          stringify_dict(get_comp(g)) == k][:1]
        topo_map[k] += [g for g in found if g not in topo_map[k] and not excluded.intersection(get_comp(g))]
    topo_map = {k: v for k, v in topo_map.items() if v}
    rows = [(g, get_comp(g), next((c for c in classes if enforce_class(g, c)), classes[0])) for v in topo_map.values() for g in v]
    frame = pd.DataFrame(rows, columns = ['glycan', 'Composition', 'glycan_type']).assign(comp_str = [stringify_dict(c) for _, c, _ in rows])
    if only:
        return {k: v[0] for k, v in topo_map.items()}, frame, topo_map
    # Beside the run's own maps, a composition's listed structures come first
    merged_topo = {k: topo_map.get(k) or own_topo.get(k) or [own_comps[k]] for k in set(own_comps) | set(topo_map)}
    return {**own_comps, **{k: v[0] for k, v in topo_map.items()}}, pd.concat([frame, own_frame], ignore_index = True), merged_topo


def complementary_pairs(mz, peaks, charge, tolerance, n = 15):
    """count pairs among the n most intense fragments that add up to the precursor at a charge state: a singly charged B/C ion and the
    (charge - 1)-fold charged rest of the glycan (b + (charge - 1) * y = charge * mz, the charge carriers cancel)"""
    top, whole, tolerance = [float(m) for m, _ in ranked_peaks(peaks, n)], charge * float(mz), charge * tolerance
    return sum(abs(b + (charge - 1) * y - whole) < tolerance for b in top for y in top if y > b)


def assign_candidate_structures(df_in, df_glycan_in, comp_struct_map, topo_struct_map, mass_tolerance, mode, mass_tag,
                                modification = 'reduced', sample_prep = 'underivatized', max_charge = -3, cross_class = None, ms1_ppm = None,
                                sialic_derivatization = None, adducts = (), vocabulary = None, masses = None, survey = None):
    idx_col = 'm/z' if 'm/z' in df_in.columns else 'reducing_mass'
    red_masses = np.array(df_in[idx_col])
    known_charges = [None if pd.isna(c) else int(c) for c in df_in['precursor_charge'].values] if 'precursor_charge' in df_in.columns else [None] * len(red_masses)
    spectra = df_in['peak_d'].tolist()
    tag = mass_tag if mass_tag else 0
    comps_out = [(None, 0)] * len(red_masses)
    # A top 5 fragment heavier than 1.1x the precursor m/z rules out z = 1 (as in domain_filter)
    heavy_frags = [any(m > 1.1 * mz for m in list(peaks)[:5]) for mz, peaks in zip(red_masses, spectra)]
    # The charge states domain_filter rules out, which would empty any prediction: z = 1 with a top 5 fragment above 1.1x the precursor m/z and
    # >= 20% of the base peak, z >= 2 without a top 15 fragment above 1.2x the precursor m/z
    ruled_out = [(any(m > 1.1 * mz and y >= 0.2 * max(peaks.values(), default = 0) for m, y in list(peaks.items())[:5]),
                  not any(m > 1.2 * mz for m in list(peaks)[:15])) for mz, peaks in zip(red_masses, spectra)]
    if ms1_ppm:
        # ... except at an instrument charge state with accurate survey scans, which domain_filter (trust_header_charge) takes as it is
        ruled_out = [(False, False) if kc is not None else out for out, kc in zip(ruled_out, known_charges)]
    # Compositions of the run's glycan class come first. Glycans of other classes do occur (high-mannose and complex N-glycans in O-glycan
    # preparations, O-glycans and glucose oligomers in N-glycan preparations), but their compositions (cross_class: database, composition map,
    # topology map) only fill spectra that no in-class composition explains at a charge state the spectrum allows or, with accurate survey scans
    # (ms1_ppm), within ms1_ppm, so they never compete with an in-class explanation
    pools = [(df_glycan_in, comp_struct_map, topo_struct_map, False)] + ([cross_class + (True,)] if cross_class else [])
    multi = [None] * len(red_masses)
    multi_all = [{} for _ in red_masses]
    alts = [[] for _ in red_masses]
    for pool_df, pool_comp_map, pool_topo_map, fallback in pools:
        # A caller reading one spectrum at a time keeps each database's compositions and masses in masses: they depend only on the run's settings, and
        # making them was most of a single spectrum's time
        if masses is not None and (id(pool_df), fallback) in masses:
            comps_in, comp_masses = masses[(id(pool_df), fallback)]
        else:
            pool_comps = pool_df.groupby('comp_str').first()['Composition']
            comps_in = [x for c, x in pool_comps.items() if not fallback or c not in comp_struct_map]
            if sample_prep == 'permethylated':
                # A native O-methyl is one of a permethylated glycan's methyls, so a natively methylated composition weighs what its unmethylated twin does and
                # makes the same input: where the database holds both, the twin stands for both (the methylated one, first of the two, named every input of the twin)
                comps_in = [x for x in comps_in if 'Me' not in x or stringify_dict({k: v for k, v in x.items() if k != 'Me'}) not in pool_comps.index]
            if sialic_derivatization is not None:  # a linkage-specific derivatization gives each way of linking the sialic acids a mass of its own
                comps_in = [split for x in comps_in for split in sialic_linkage_splits(x, sialic_derivatization = sialic_derivatization)]
            comp_masses = np.array([composition_to_mass(x, mass_value = 'monoisotopic', sample_prep = sample_prep, modification = modification,
                                                        sialic_derivatization = sialic_derivatization) + tag for x in comps_in])
            if sample_prep == 'deuteroperacetylated':
                # each uronic acid may have closed a lactone in place of taking an acetyl, which leaves the molecule lighter by LACTONE_MASS: a composition is a
                # candidate in each such state (its copies, with none to all of its HexA as lactones)
                copies = np.repeat(np.arange(len(comps_in)), [x.get('HexA', 0) + 1 for x in comps_in])
                comp_masses = comp_masses[copies] - LACTONE_MASS * (np.arange(len(copies)) - np.searchsorted(copies, copies))
                comps_in = [comps_in[k] for k in copies]
            if masses is not None:
                masses[(id(pool_df), fallback)] = (comps_in, comp_masses)
        # (shifting the masses by a charge carrier or dividing them by a charge keeps their order, so one sort serves every such scenario; with masses, it and
        # the compositions with their maps are kept too, as they depend only on the run's settings)
        if masses is not None and (key := (id(pool_df), fallback, id(pool_comp_map), id(pool_topo_map), 'order')) in masses:
            by_comp_mass, comps_with_none = masses[key]
        else:
            by_comp_mass = np.argsort(comp_masses, kind = 'stable')
            # (a deuteroperacetylated composition with what its lactones take off its mass, as a fourth entry)
            comps_with_none = [(x, pool_comp_map, pool_topo_map) + ((LACTONE_MASS * round((composition_to_mass(x, mass_value = 'monoisotopic', sample_prep = sample_prep, modification = modification) + tag - m) / LACTONE_MASS),)
                                                                    if sample_prep == 'deuteroperacetylated' else ()) for x, m in zip(comps_in, comp_masses)] + [None]
            if masses is not None:
                masses[key] = (by_comp_mass, comps_with_none)
        # With accurate survey scans, a cross-class composition has to match the precursor m/z within ms1_ppm
        tolerances = ms1_ppm * red_masses / 1e6 if fallback and ms1_ppm else np.full(len(red_masses), mass_tolerance)

        def _match_chunked(candidate_masses, by_mass, rows):
            # The compositions within tolerance of each precursor of rows, in composition order: the test of every precursor against every composition, but
            # only on the compositions in a window (slightly wider than the tolerance) of the sorted masses (by_mass: an order that sorts candidate_masses)
            comps_all, rows = [None] * len(red_masses), np.fromiter(rows, dtype = np.intp)
            sorted_masses, mzs, tols = candidate_masses[by_mass], red_masses[rows], tolerances[rows]
            lo = np.searchsorted(sorted_masses, mzs - tols - 1e-6)
            n = np.searchsorted(sorted_masses, mzs + tols + 1e-6, side = 'right') - lo
            row_idx, comp_idx = np.repeat(rows, n), by_mass[np.repeat(lo - np.cumsum(n) + n, n) + np.arange(n.sum())]
            errors = np.abs(candidate_masses[comp_idx] - red_masses[row_idx])
            hit = np.flatnonzero(errors < tolerances[row_idx])
            if not len(hit):
                return comps_all
            hit = hit[np.lexsort((comp_idx[hit], row_idx[hit]))]
            row_idx, comp_idx = row_idx[hit], comp_idx[hit]
            starts = np.flatnonzero(np.append(True, row_idx[1:] != row_idx[:-1]))
            # Each match keeps its smallest m/z error, which accurate survey scans can hold against it
            for x, y, e in zip(row_idx[starts].tolist(), np.split(comp_idx, starts[1:]), np.minimum.reduceat(errors[hit], starts)):
                comps_all[x] = ([comps_with_none[mc] for mc in y], e)
            return comps_all

        def _update(charge, candidate_masses, by_mass, replace = False, matches = None):
            # Only overwrite where this scenario found a match (matches, if already made), the slot is still empty (or, with replace, holds z = 1 matches
            # that the spectrum rules out and domain_filter would empty; for the fallback, a match that the spectrum rules out or, with accurate survey
            # scans, that misses the precursor m/z by more than ms1_ppm, by an allowed one; with accurate survey scans also in-class, a match that
            # misses it by more than ms1_ppm by one within it: GPST000712's FM3 [M+2Na]2+ 684.326 was Hex6HexNAc2dHex1P1 [M+Na+2H]3+, 0.33 Da off),
            # and any known charge agrees. Only the rows this leaves open are matched at all: whether any match will do there, or only one within ms1_ppm
            rows = {}
            for i, (x, kc, heavy, out, mz) in enumerate(zip(comps_out, known_charges, heavy_frags, ruled_out, red_masses)):
                if kc == charge or (kc is None and charge <= abs(max_charge)):
                    allowed = not out[min(charge, 2) - 1]
                    if not x[0] or (replace and heavy and x[1] == 1) or (fallback and allowed and out[min(x[1], 2) - 1]):
                        rows[i] = charge <= abs(max_charge)
                    elif ms1_ppm and allowed and x[0][1] > ms1_ppm * mz / 1e6:
                        rows[i] = False
            if not rows:
                return comps_out
            matches, updated = _match_chunked(candidate_masses, by_mass, rows) if matches is None else matches, list(comps_out)
            for i, any_match in rows.items():
                if matches[i] and (any_match or matches[i][1] <= ms1_ppm * red_masses[i] / 1e6):
                    updated[i] = (matches[i], charge)
            return updated

        # Try each charge state separately; higher charges produce lower observed m/z for the same neutral mass, so a ruled-out singly charged
        # match must not hide a multiply charged one at the same m/z (e.g., HexNAc1Neu5Ac2 [M-H]- vs. Hex3HexNAc4dHex2 [M-2H]2- at 804.3)
        # With accurate survey scans the instrument's charge state is read from a resolved isotope envelope, so a precursor whose header charge exceeds
        # max_charge (e.g., [M+4H]4+ of a tetrasialylated tetraantennary glycan at max_charge 3) is matched at that charge instead of left without composition,
        # within ms1_ppm, as the flat window would give compositions to the peptides and other highly charged ions of the run
        for charge in range(1, max([abs(max_charge)] + [abs(kc) for kc in known_charges if kc and ms1_ppm]) + 1):
            if mode == 'negative':
                charged_comp_masses = (comp_masses - charge * PROTON_MASS) / charge
            else:
                charged_comp_masses = (comp_masses + charge * PROTON_MASS) / charge
            # (an accurate survey scan's known charge is the only one its row's matches are ever looked up at)
            matches = _match_chunked(charged_comp_masses, by_comp_mass, [i for i, kc in enumerate(known_charges) if kc in (None, charge) or not ms1_ppm]) if charge > 1 and not fallback else None
            comps_out = _update(charge, charged_comp_masses, by_comp_mass, replace = True, matches = matches)
            if matches is not None:
                multi = [x if x is not None else ((y, charge) if y else None) for x, y in zip(multi, matches)]
                for m_all, y in zip(multi_all, matches):
                    if y:
                        m_all[charge] = y
        valid_adducts = [(a, carrier_mass(a)) for a in get_adduct_list(mode, adducts) if a in mass_dict]
        threshold_dict = {2: 900, 3: 1500, 4: 3500}

        def _fill_adducts(slots, ions, carriers = False):
            nonlocal comps_out
            comps_out = slots
            for _, adduct_mass in ions:
                comps_out = _update(1, comp_masses + adduct_mass, by_comp_mass)
            # Multiply-charged adduct ions with protons, then pure multi-adduct ions (e.g., [M + 2Na]_2+, [M + 3Na]_3+), each only filling gaps; the run's own
            # charge carriers (carriers) carry every charge, so their pure ions come first (GPST000712's Man5 [M+2Na]2+ 801.386 was Hex1HexNAc1Neu5Ac3
            # [M+Na+H]2+, 8 ppm off)
            for pure in ((True, False) if carriers else (False, True)):
                for adduct, adduct_mass in ions:
                    if pure and adduct.endswith('2+'):
                        continue
                    for charge in range(2, abs(max_charge) + 1):
                        # (the masked masses and their order depend only on the run's settings, so a caller's masses keeps them too)
                        if masses is not None and (key := (id(pool_df), fallback, pure, adduct_mass, charge, mode)) in masses:
                            charged_adduct_masses, by_mass = masses[key]
                        else:
                            threshold = threshold_dict.get(charge, 9999)
                            if pure:
                                # All charge carriers are the adduct (no protons): m/z = (M + z×adduct) / z
                                charged_adduct_masses = np.where(comp_masses + charge * adduct_mass > threshold, (comp_masses + charge * adduct_mass) / charge, 9999)
                            else:
                                # Mask out compositions too small to realistically form multiply-charged adducts
                                charged_adduct_masses = np.where(comp_masses + adduct_mass > threshold, (comp_masses + adduct_mass + (
                                    charge - 1) * (-PROTON_MASS if mode == 'negative' else PROTON_MASS)) / charge, 9999)
                            by_mass = np.argsort(charged_adduct_masses, kind = 'stable')
                            if masses is not None:
                                masses[key] = (charged_adduct_masses, by_mass)
                        comps_out = _update(charge, charged_adduct_masses, by_mass)
            return comps_out

        # The run's own charge carriers (adducts) explain its precursors first, in-class, and protons and the usual adducts fill what they leave (as a gap fill
        # after them, their chance matches at 0.5 Da would take most of its precursors); the usual adducts only fill what protons leave
        plain = _fill_adducts(comps_out, [a for a in valid_adducts if a[0] not in adducts])
        own = [a for a in valid_adducts if a[0] in adducts]
        if own and not fallback:
            # With accurate survey scans, the reading of each carrier on its own, as the first carrier takes what several explain, with its pure ions
            # ([M+2Na]2+) first and with its ions beside protons ([M+H+NH4]2+) first, as the first form takes what both explain
            singles = [_fill_adducts([(None, 0)] * len(red_masses), [a], carriers = pure) for a in own for pure in (True, False)] if ms1_ppm else []
            mine = _fill_adducts([(None, 0)] * len(red_masses), own, carriers = True)
            comps_out = [o if o[0] and not (ms1_ppm and p[0] and o[0][1] > ms1_ppm * mz / 1e6 >= p[0][1]) else p for o, p, mz in zip(mine, plain, red_masses)]
            # With accurate survey scans, a precursor that several readings (each carrier, protons and the usual adducts) explain within ms1_ppm keeps
            # them all, and the annotation scores decide: runs that fragment metal adducts beside protonated ions (e.g. [M+2H+K]3+ next to [M+3H]3+)
            # have both kinds of precursor, and any one reading first took the other kinds' precursors as ions of other compositions
            if ms1_ppm:
                for i, (c, mz) in enumerate(zip(comps_out, red_masses)):
                    for r in [mine[i], plain[i]] + [s[i] for s in singles]:
                        if c[0] and r[0] and r[0][1] <= ms1_ppm * mz / 1e6 and all((r[0][0], r[1]) != (k[0][0], k[1]) for k in [c] + alts[i]):
                            alts[i].append(r)
            elif len(own) > 1:
                # Without them, a singly charged precursor keeps the reading of each of the run's carriers: [M+K]+ of a glycan with a dHex and [M+Na]+ of the
                # one with a Hex in its place lie 0.02 Da apart, and the carrier listed first took both. The MS spectra of the same MALDI spot (survey) rule out
                # the heavier carrier where they lack the same glycan on the lighter one, of which [M+K]+ made up at most 13% in 133 of 137 such spectra
                merged, lightest = comps_out, min(m for _, m in own)
                readings = [(m - lightest, _fill_adducts([(None, 0)] * len(red_masses), [(a, m)], carriers = True)) for a, m in own]
                comps_out = list(merged)
                for i, mz in enumerate(red_masses):
                    found = [(gap, r[i]) for gap, r in readings if r[i][0] and r[i][1] == 1]
                    if len(found) > 1 and survey is not None:
                        shown = [[ints[np.abs(mzs - x) < 0.15].max(initial = 0) for x in [mz] + [mz - gap for gap, _ in found]] for a, b in zip(survey[3][:-1], survey[3][1:])
                                 for mzs, ints in [(survey[1][a:b], survey[2][a:b])]]
                        found = [f for k, f in enumerate(found, start = 1) if not f[0] or not any(x[0] for x in shown) or any(x[0] and x[k] > 0.05 * x[0] for x in shown)]
                    if found and comps_out[i][1] == 1:
                        comps_out[i] = found[0][1]
                        alts[i].extend(r for k, (_, r) in enumerate(found[1:], start = 1) if all(r[0][0] != x[0][0] for _, x in found[:k]))
        elif own:
            comps_out = _fill_adducts(plain, own, carriers = True)
    # Glucose oligomers in glycan preparations sit, as reduced Hex_n, 0.05 Da from sulfated O-glycans (Hex4 667.23 / Hex1HexNAc2S1 667.18, Hex5
    # 829.29 / Hex2HexNAc2S1 829.24), which ion-trap survey scans do not separate, and the sulfated composition took them. Their 1-4 linkages give a
    # series of 2,4A ions (221, 383, 545, 707 for the reduced oligomers): a singly charged spectrum whose base peak (the unfragmented precursor aside,
    # often the most intense ion of ion-trap spectra of long chains) is the 2,4A ion of the residue next to the reducing end (the precursor minus that
    # residue and C4H6O3) and that has another 2,4A ion of the series among its 10 most intense fragments (the next one, 221 for Hex4, can lie below an
    # ion trap's low-mass cutoff, and in long chains it is often weaker than lower ones)
    # is the oligomer of n >= 4 Hex and keeps only that composition, scored as the 1-4 linked glucose chain (1-4 linked galactose would give the same
    # ions, glucose is the oligomer found in glycan preparations; Hex3 has a single 2,4A ion, which 4-linked lactose-based trisaccharides share)
    ladder = [False] * len(red_masses)
    if mode == 'negative' and sample_prep == 'underivatized':
        hex_end = composition_to_mass({'Hex': 1}, mass_value = 'monoisotopic', modification = modification) + tag
        hex_res = composition_to_mass({'Hex': 2}, mass_value = 'monoisotopic') - composition_to_mass({'Hex': 1}, mass_value = 'monoisotopic')
        for i, (mz, peaks, kc) in enumerate(zip(red_masses, spectra, known_charges)):
            n = round((mz + PROTON_MASS - hex_end) / hex_res) + 1
            if n < 4 or kc not in (None, 1) or not isinstance(peaks, dict) or abs(hex_end + (n - 1) * hex_res - PROTON_MASS - mz) > (ms1_ppm * mz / 1e6 if ms1_ppm else mass_tolerance):
                continue
            top = sorted(((m, v) for m, v in peaks.items() if abs(m - mz) > 1.5), key = lambda x: x[1], reverse = True)[:10]
            a24 = mz - hex_end - calculate_adduct_mass('C4H6O3')
            if top and abs(top[0][0] - a24) < mass_tolerance and any(abs(m - a24 + k * hex_res) < mass_tolerance for m, _ in top[1:] for k in range(1, n - 2)):
                key, chain = stringify_dict({'Hex': n}), '(a1-4)'.join(['Glc'] * n)
                comps_out[i] = (([({'Hex': n}, {key: chain}, {key: [chain]})], 0.0), 1)
                ladder[i] = True
        # Long chains fly as [M-2H]2-, with the same base peak and series at half their m/z. Only with accurate survey scans, as an ion trap's m/z fits many other glycans
        for i, (mz, peaks, kc) in enumerate(zip(red_masses, spectra, known_charges)):
            n = round((2 * mz + 2 * PROTON_MASS - hex_end) / hex_res) + 1
            if not ms1_ppm or ladder[i] or n < 8 or kc not in (None, 2) or not isinstance(peaks, dict) or abs((hex_end + (n - 1) * hex_res - 2 * PROTON_MASS) / 2 - mz) > ms1_ppm * mz / 1e6:
                continue
            top, a24 = ranked_peaks(peaks, 10), mz - (hex_end + calculate_adduct_mass('C4H6O3')) / 2
            if top and abs(top[0][0] - a24) < mass_tolerance and any(abs(m - a24 + hex_res / 2) < mass_tolerance for m, _ in top[1:]):
                key, chain = stringify_dict({'Hex': n}), '(a1-4)'.join(['Glc'] * n)
                comps_out[i] = (([({'Hex': n}, {key: chain}, {key: [chain]})], 0.0), 2)
                ladder[i] = True
    # A spectrum matched as singly charged whose most intense fragments come in pairs half a mass unit apart (domain_filter's sign of a multiply charged
    # precursor) also gets the multiply charged compositions of glycan_class at its m/z, and the annotation scores decide: ion traps read the 13C peak
    # of large [M-2H]2- next to a lighter [M-H]- composition (Hex5HexNAc4Neu5Ac1 965.8 as Hex1HexNAc1Neu5Ac2, Hex6HexNAc5Neu5Ac4 1585.1 as
    # Hex5HexNAc3dHex1), whose singly charged fragments lie above the scan range
    extra = [[m] if m and x[0] and x[1] == 1 and kc is None and (top := ranked_peaks(peaks, 10)) and any(
        0.4 <= q - j <= 0.62 and 0.3 * y <= w <= 1.5 * y for j, y in top[:5] for q, w in top) else [] for m, x, kc, peaks in zip(multi, comps_out, known_charges, spectra)]
    # Without an instrument charge, a multiply charged match also gets the in-class compositions of another multiply charged state at its m/z if more of
    # its 15 most intense fragments pair up into a B/C ion and its complement at that charge, and the annotation scores decide: ion traps do not resolve
    # z = 3 isotopes, so the lower charge, tried first, took every [M+3H]3+ of the trisialylated N-glycans of GPST000237 (Hex7HexNAc6Neu5Ac3dHex1 1157.09 as
    # Hex4HexNAc7dHex1 [M+2H]2+, its 657.2 B ion and the [M+3H-657]2+ complement 1407.0 aside). Such pairs favor z = 3 in 77% of its GT spectra and in
    # 0-2.8% of the z = 2 GT spectra of GPST000153 N, 374 N, 503, 596 and 134; without that condition GPST000153 N lost 0.064, GPST000487 0.026
    extra = [e + [(y, z) for z, y in m_all.items() if z != x[1] and complementary_pairs(mz, peaks, z, 0.75 * mass_tolerance) > complementary_pairs(
        mz, peaks, x[1], 0.75 * mass_tolerance)] if x[0] and x[1] >= 2 and kc is None and x[0][0][0][1] is comp_struct_map else e
             for e, x, m_all, kc, mz, peaks in zip(extra, comps_out, multi_all, known_charges, red_masses, spectra)]
    extra = [e + a if x[0] and not lad else [] for e, a, x, lad in zip(extra, alts, comps_out, ladder)]
    # Without accurate survey scans the instrument's charge state can be one too low: ion traps whose survey scans do not resolve z = 3 isotopes read
    # tetrasialylated [M-3H]3- N-glycans as z = 2, so their compositions were never candidates. A fragment above the precursor m/z carries fewer charges than
    # the precursor, so one whose own isotope peaks lie 1 / q apart (two more peaks, each 0.15-1.5x the one before; the fragment among the 30 most intense at
    # >= 3% of the base peak, and fitting into a precursor of charge q + 1) proves a charge above q: such a spectrum also gets the in-class compositions at
    # charge q + 1, and the annotation scores decide (Hex7HexNAc6Neu5Ac4dHex2 [M-3H]3- 1275.45 read as z = 2, its [M-Neu5Ac2-2H]2- ion 1622.5-1623.5 above it).
    # Its header charge stays a candidate: a z = 2 precursor co-isolated with a z = 3 ion of another glycan shows the same ladder
    if not ms1_ppm:
        for i, (m_all, kc, mz, peaks) in enumerate(zip(multi_all, known_charges, red_masses, spectra)):
            if kc is None or ladder[i] or not isinstance(peaks, dict) or not peaks:
                continue
            base, proved = max(peaks.values()), 0
            for j, y in ranked_peaks(peaks, 30):
                if j <= mz + 0.5 or y < 0.03 * base:
                    continue
                for q in range(abs(max_charge) - 1, abs(kc) - 1, -1):
                    steps, prev = 0, y
                    for k in (1, 2):
                        w = max([v for m, v in peaks.items() if abs(m - j - k * ISOTOPE_SPACING / q) <= 0.08], default = 0)
                        if not 0.15 * prev <= w <= 1.5 * prev:
                            break
                        steps, prev = k, w
                    if steps == 2 and j * q <= mz * (q + 1) + 2:
                        proved = max(proved, q + 1)
                        break
            if proved and proved in m_all and all(z != proved for _, z in extra[i]):
                extra[i].append((m_all[proved], proved))
    # Compositions that no database of the run's taxon holds but the model's vocabulary does (vocabulary: database, composition map and topology map of its
    # structures, learned from labeled runs) join a spectrum only at a charge state that its fragments prove, by at least two pairs of a B/C ion and its
    # complement and more than at the charge it was read at, and where no in-class database composition fits its m/z; the annotation scores decide. The
    # 5-9 HexNAc O-glycans of fish mucins ([M-2H]2- 699-1004 m/z) are in no Mammalia or Animalia database, so their spectra were read as N-glycans at
    # z = 3 or as Ac compositions at z = 1, with 2-7 such pairs at z = 2 and none at their reading. As candidates of every spectrum (any charge, no
    # pairs), such compositions lost in 21 of 100 projects
    if vocabulary is not None:
        if masses is not None and (id(vocabulary[0]), 'vocabulary') in masses:
            v_comps, v_masses = masses[(id(vocabulary[0]), 'vocabulary')]
        else:
            v_comps = [x for c, x in vocabulary[0].groupby('comp_str').first()['Composition'].items() if c not in comp_struct_map]
            v_masses = np.array([composition_to_mass(x, mass_value = 'monoisotopic', sample_prep = sample_prep, modification = modification) + tag for x in v_comps])
            if masses is not None:
                masses[(id(vocabulary[0]), 'vocabulary')] = (v_comps, v_masses)
        for i, (x, m_all, kc, mz, peaks) in enumerate(zip(comps_out, multi_all, known_charges, red_masses, spectra)):
            if ladder[i] or not len(v_comps) or (x[0] and x[0][0][0][1] is not comp_struct_map):
                continue
            read = complementary_pairs(mz, peaks, x[1], 0.75 * mass_tolerance) if x[0] and x[1] >= 2 else 0
            for z in range(2, abs(max_charge) + 1):
                if z == x[1] or z in m_all or kc not in (None, z) or complementary_pairs(mz, peaks, z, 0.75 * mass_tolerance) < max(2, read + 1):
                    continue
                errors = np.abs((v_masses - z * PROTON_MASS if mode == 'negative' else v_masses + z * PROTON_MASS) / z - mz)
                hits = np.flatnonzero(errors < (ms1_ppm * mz / 1e6 if ms1_ppm else mass_tolerance))
                if len(hits):
                    extra[i].append((([(v_comps[k], vocabulary[1], vocabulary[2]) for k in hits], errors[hits].min()), z))
    candidate_data = []
    for x, e in zip(comps_out, extra):
        matched = ([(c, x[1]) for c in x[0][0]] if x[0] else []) + [(c, z) for y, z in e for c in y[0]]
        if not matched:
            candidate_data.append(([None], [None], [None], [0.0]))
        else:
            # Prefer topology-level structures when available; fall back to the most common structure for that composition. With a linkage-specific
            # derivatization, compositions carry their sialic linkages, which the structure is fitted to for CandyCrumbs
            pairs = [(s, comp, z, -sum(lactones)) for (comp, pool_comp_map, pool_topo_map, *lactones), z in matched for s in
                     pool_topo_map.get(stringify_dict(plain_composition(comp)), [pool_comp_map[stringify_dict(plain_composition(comp))]])]
            candidate_data.append(([s if sialic_derivatization is None else fit_sialic_linkages(s, c, scoring = True) for s, c, _, _ in pairs], [c for _, c, _, _ in pairs],
                                   [z for _, _, z, _ in pairs], [o for _, _, _, o in pairs]))
    # One row per candidate, its spectrum's columns repeated (explode's rows and dtypes), made as one frame: the candidates' columns set on the caller's
    # frame, its rows repeated and three columns replaced took most of the time of one spectrum's candidates
    rep = np.repeat(np.arange(len(df_in)), [len(x[0]) for x in candidate_data])
    new = {'candidate_structure': pd.Series([v for x in candidate_data for v in x[0]], dtype = object),
           'composition': pd.Series([v for x in candidate_data for v in x[1]], dtype = object),
           'charge': np.array([v for x in candidate_data for v in x[2]], dtype = float),
           'cross_class': np.array([bool(x[0]) and x[0][0][0][1] is not comp_struct_map for x in comps_out], dtype = bool)[rep],
           'hexose_ladder': np.array(ladder, dtype = bool)[rep]}
    # (re_offset: what a candidate's molecule weighs beside its composition at the run's reducing end, here by the lactones of a deuteroperacetylated glycan)
    if sample_prep == 'deuteroperacetylated':
        new['re_offset'] = np.array([v for x in candidate_data for v in x[3]], dtype = float)
    data = {'spec_id': df_in.index.to_numpy()[rep]}
    for c, v in df_in.items():
        data[c] = new[c] if c in new else v.array.take(rep) if pd.api.types.is_extension_array_dtype(v.dtype) else v.to_numpy()[rep]
    data.update(new)
    # Build a fixed-length composition vector aligned to comp_vector_order for model input
    data['compositional_vector'] = pd.Series([np.array([plain_composition(x).get(m, 0) for m in comp_vector_order]) if x else None for x in new['composition']],
                                             dtype = object)
    # (its arrays are all new, so they need no copy)
    return pd.DataFrame(data, copy = False)


def assign_annotation_scores_pooled(df_in, multiplier, mass_tag, mass_tolerance, modification = 'reduced',
                                    sample_prep = 'underivatized', sialic_derivatization = None, n_jobs = 1, fragment_tolerance = None, fragment_ppm = None, deisotoped = None):
    mode = 'negative' if multiplier == -1 else 'positive'
    # Fragments are matched within mass_tolerance (the precursor tolerance, 0.48 Da at 300 ppm) unless the MS2 is accurate (fragment_tolerance); they are
    # pooled at 0.01 m/z then, as 0.1 m/z rounding alone would be off by up to 0.05. fragment_ppm bounds each match further, pooled at 0.001 m/z (0.005 is
    # already 25 ppm at m/z 200)
    fragment_tolerance = fragment_tolerance or mass_tolerance
    decimals = 3 if fragment_ppm else 2 if fragment_tolerance < 0.1 else 1
    adduct_list = get_adduct_list(mode)
    idx_col = 'm/z' if 'm/z' in df_in.columns else 'reducing_mass'
    # Candidates of another reducing end (re_offset, see wrap_inference) are scored with their own reducing end
    offsets = df_in['re_offset'].values if 're_offset' in df_in.columns else np.zeros(len(df_in))
    # Each structure's rows (by reducing end, in the order the structures first come, as groupby(sort = False).indices) and its first composition (as
    # groupby('candidate_structure').first() takes it), from one pass over the rows: the groupbys were a third of a few rows' scoring outside CandyCrumbs
    groups, comp_map = {}, {}
    for i, (glycan, comp, offset) in enumerate(zip(df_in['candidate_structure'].values, df_in['composition'].values, offsets)):
        if not pd.isna(glycan):
            groups.setdefault((glycan, offset), []).append(i)
            if glycan not in comp_map and not (comp is None or comp != comp):
                comp_map[glycan] = comp
    groups = {k: np.array(v, dtype = np.intp) for k, v in groups.items()}
    charge_vals = np.asarray(df_in['charge'].values, dtype = float)
    mz_vals, peak_vals, spec_ids, n_spectra = df_in[idx_col].values, df_in['peak_d'].values, df_in['spec_id'].values, df_in['num_spectra'].values
    ms3_vals = df_in['ms3'].values if 'ms3' in df_in.columns else None
    scores_out, annotated_out, fragments_out, losses_out, share_out = np.zeros(len(df_in)), np.zeros(len(df_in)), np.zeros(len(df_in)), np.zeros(len(df_in)), np.zeros(len(df_in))
    explained_out = np.zeros(len(df_in))
    # A spectrum is a row of every candidate structure it matched, so its deisotoped fragments (only the 15 kept get rounded) and MS3 spectra are computed
    # once per charge state
    # The deisotoped fragments are kept in deisotoped across calls, keyed by the peak dict (alive as long as the caller's condensed clusters) and what else
    # goes into them: the reducing end check scores the same clusters again for every reducing end, and a pooled orbitrap or TOF spectrum of thousands of
    # peaks takes ~10 ms to deisotope
    rounded_masses, rounded_ms3, structs, jobs = {} if deisotoped is None else deisotoped, {}, [], []
    for (glycan, offset), rows in groups.items():
        grp_charges = charge_vals[rows]
        row_charge = np.nanmax(grp_charges) if not np.all(np.isnan(grp_charges)) else 1.0
        comp_mass = composition_to_mass(comp_map[glycan], sample_prep = sample_prep, modification = modification,
                                        sialic_derivatization = sialic_derivatization) + (mass_tag if mass_tag else 0) + offset
        adducts = precursor_adducts(comp_mass, mz_vals[rows], np.abs(charge_vals[rows]), adduct_list, mass_tolerance)
        crumbs_kwargs, fixed_charge = candidate_crumbs_settings(comp_map[glycan], int(multiplier * abs(row_charge)), adducts, modification, mass_tag, sample_prep,
                                                                sialic_derivatization, fragment_ppm, 0 if sample_prep == 'deuteroperacetylated' else offset)
        spare_acid = acidic_count(comp_map[glycan]) > abs(row_charge)
        # Clusters of at least 20 MS2 spectra name a deisotoped pattern by its most intense peak (relabel), as their pooled noise puts a weak peak 1-3 Da
        # below most fragments, which deisotope_ms2 otherwise takes as their monoisotopic peak (10 or 40 spectra were worse)
        # Peaks above the heaviest fragment a precursor of this charge can give (its singly charged ion, plus a charge-reduced one) are noise or another
        # ion's, and in pooled spectra would otherwise take places among the 15 most intense fragments (Bruker ion-trap MS2 scans up to 2500 m/z carry many).
        # A single spectrum keeps them: there the freed places let chance annotations pass crumbs_thresh (5 of the 6 single spectra it newly passed were
        # in no ground truth)
        # A sparse spectrum is judged by its fragments above 2% of its most intense one: pooled from several spectra, a singly charged precursor carries noise
        # peaks among its 15 most intense fragments, which hid that GM3 (634.22 in GPST000239) or sialyl-Tn (513.31 in GPST000350) show little but the Neu5Ac
        # B ion. Multiply charged ones count all 15, as the floor let junk z = 2 rows through (GPST000487 617.32, GPST000029 1463.81)
        rounded_mass_rows, strong_counts, weights = [], [], []
        for x, n, mz in zip(peak_vals[rows], n_spectra[rows], mz_vals[rows]):
            if (key := (id(x), n == 1, n >= 20, row_charge, mz, decimals)) not in rounded_masses:
                # Nor is anything within 1.5 m/z of the precursor a fragment of any charge: the unfragmented precursor and co-isolated ions, which CandyCrumbs
                # explains as the intact M of every candidate (junk and tail rows passed crumbs_thresh on it)
                fragments = {m: i for m, i in x.items() if (n == 1 or m <= abs(row_charge) * mz + 1.5) and abs(m - mz) > 1.5}
                deiso = list(deisotope_ms2(fragments, int(abs(row_charge)), 0.05, relabel = n >= 20, validate_pattern = decimals == 1).items())[:15]
                # A released glycan with a free reducing end can coelute with its glycosylamine (NH2 for the OH at C1, 0.98402 Da lighter): each fragment then
                # has a weaker twin that far below it, which the isotope search (1.0034 / z within 0.05) takes for the monoisotopic peak, so that every fragment
                # is named 0.984 Da low and CandyCrumbs annotates none. With accurate MS2 and at least 6 of the 15 fragments being such twins, the spectrum is
                # deisotoped again without them (with 3 of 15, rows of permethylated runs changed, where 3 such peaks are common). An intensity bound on every
                # pattern instead (bound_isotope_ratio) changed the 15 fragments of most accurate spectra and let chance annotations pass crumbs_thresh
                if decimals > 1 and len(deiso) == 15:
                    sorted_mz = np.sort(np.fromiter(fragments, dtype = float, count = len(fragments)))
                    twin = lambda m: any(fragments[q] > fragments[m] for c in range(1, int(abs(row_charge)) + 1) for q in sorted_mz[np.searchsorted(sorted_mz, m + 0.978 / c):np.searchsorted(sorted_mz, m + 0.990 / c, side = 'right')].tolist())
                    if sum(m in fragments and twin(m) for m, _ in deiso) >= 6:
                        deiso = list(deisotope_ms2({m: i for m, i in fragments.items() if not twin(m)}, int(abs(row_charge)), 0.05, relabel = n >= 20).items())[:15]
                # (rounded all at once, as np.round does each one)
                rounded = list(np.round(ys, decimals)) if (ys := np.array([y for y, _ in deiso])).dtype == np.float64 else [np.round(y, decimals) for y, _ in deiso]
                rounded_masses[key] = (rounded, len({y for y, (_, i) in zip(rounded, deiso) if abs(row_charge) > 1 or i >= 0.02 * deiso[0][1]}), [i for _, i in deiso])
            rounded_mass_rows.append(rounded_masses[key][0])
            strong_counts.append(rounded_masses[key][1])
            weights.append(rounded_masses[key][2])
        # MS3 spectra (if the file has them) are pooled per isolated MS2 fragment, as CandyCrumbs only explains their peaks with fragments of
        # what that fragment is in this structure
        ms3_rows = [rounded_ms3[key] if (key := (spec, row_charge)) in rounded_ms3 else
                    rounded_ms3.setdefault(key,
                                           [(round(p), p, [np.round(y, decimals) for y in list(deisotope_ms2(x, int(abs(row_charge)), 0.05))[:15]]) for p, x
                                            in ms3])
                    for spec, ms3 in zip(spec_ids[rows], ms3_vals[rows])] if ms3_vals is not None else []
        pools = {None: (None, {x for y in rounded_mass_rows for x in y})}
        for key, p, masses in [x for y in ms3_rows for x in y]:
            pools.setdefault(key, (p, set()))[1].update(masses)
        structs.append((rows, rounded_mass_rows, ms3_rows, list(pools), strong_counts, weights, fixed_charge, spare_acid))
        # each MS3 pool also reads its isolated fragment as an MS2 fragment: an MS3 annotation names that fragment's cleavages too (DC names stay relative to
        # the whole glycan), which are not the MS3 spectrum's own
        for ms3_precursor, unq_rounded_masses in pools.values():
            jobs.append((CandyCrumbs, (glycan, unq_rounded_masses, fragment_tolerance), dict(crumbs_kwargs, ms3_precursor = ms3_precursor)))
            if ms3_precursor is not None:
                jobs.append((CandyCrumbs, (glycan, [ms3_precursor], fragment_tolerance), crumbs_kwargs))
    # Every CandyCrumbs call first, so that n_jobs processes can share them
    results = iter(run_jobs(jobs, n_jobs))
    for rows, rounded_mass_rows, ms3_rows, keys, strong_counts, weights, fixed_charge, spare_acid in structs:
        tester_mass_scores, losses = {}, set()
        for key in keys:
            cc_out = next(results)
            # The isolated fragment's least-cleaved readings, whose cleavages an MS3 annotation inherits (an adduct ion's metal is no cleavage: the
            # sodiated C2 of a high-mannose glycan read as a 2,4X instead)
            parents = [set(a) for a in parent['Domon-Costello nomenclatures']] if key is not None and (parent := next(iter(next(results).values()))) else []
            parents = [a for a in parents if sum(not is_metal_cut(x) for x in a) == min(sum(not is_metal_cut(x) for x in b) for b in parents)]
            # Score each fragment mass by how many non-redundant Domon-Costello annotations it receives: cross-ring (A/X) fragments are only counted
            # alone and global modifications (M_) with one cleavage at most, among the cleavages made in MS3 (every MS3 fragment of a cross-ring MS2
            # fragment named that cross-ring with its own cleavage and went uncounted); the metal of an adduct ion is no modification, as every
            # fragment of a sodiated precursor carried it and none of its cross-ring or internal fragments counted
            for _k, _v in cc_out.items():
                if _v:
                    _filtered = []
                    for ant in _v['Domon-Costello nomenclatures']:
                        if parents:
                            inherited = max((a for a in parents if a <= set(ant)), key = len, default = set())
                            ant = [a for a in ant if a not in inherited]
                            if not ant:
                                continue
                        prefs = [a.split('_')[0][-1] for a in ant if not is_metal_cut(a)]
                        if ('A' in prefs or 'X' in prefs) and len(prefs) > 1:
                            continue
                        if 'M' in prefs and len(prefs) > 2:
                            continue
                        # A fixed-charge candidate's intact-precursor losses and inorganic ions (HSO4-, SO3-) name no composition (any glycan of that mass
                        # loses water or ketene), so they are kept apart from the score that ranks a spectrum's compositions; stacked on a cleavage, they
                        # do not count. A trimethylamine loss is no such loss: only a glycan carrying a phosphorylcholine gives one
                        if fixed_charge and any(a.startswith(('M_', 'I_')) and 'NMe3' not in a for a in ant):
                            if key is None and all(a.startswith(('M_', 'I_')) for a in ant) and (spare_acid or not {'M_SO4', 'M_PO4'} & set(ant)):
                                losses.add(_k)
                            continue
                        _filtered.append(ant)
                    tester_mass_scores[(key, _k)] = len(_filtered)
                else:
                    tester_mass_scores[(key, _k)] = 0
        row_scores = [sum([tester_mass_scores[(None, x)] for x in y]) for y in rounded_mass_rows]
        # A sparse spectrum (a few fragments above the noise) cannot reach crumbs_thresh, so how many of its fragments are annotated counts too
        annotated_out[rows] = [sum(tester_mass_scores[(None, x)] > 0 for x in set(y)) for y in rounded_mass_rows]
        losses_out[rows] = [sum(x in losses and not tester_mass_scores[(None, x)] for x in set(y)) for y in rounded_mass_rows]
        explained_out[rows] = [sum(i for x, i in zip(y, w) if x in losses or tester_mass_scores[(None, x)]) / (sum(w) or 1) for y, w in zip(rounded_mass_rows, weights)]
        fragments_out[rows] = strong_counts
        # A disaccharide gives at most its four glycosidic ions, so its score can hardly pass crumbs_thresh, but its CID spectrum is mostly one of them: the share
        # of the fragment intensity that is annotated, counted only when the most intense fragment is
        share_out[rows] = [sum(i for x, i in zip(y, w) if tester_mass_scores[(None, x)] > 0) / sum(w) if y and tester_mass_scores[(None, y[0])] > 0 else 0
                           for y, w in zip(rounded_mass_rows, weights)]
        # A row's MS3 evidence is the mean score of its MS3 spectra, so it does not grow with how often the instrument repeated them
        if ms3_rows:
            row_scores = [score + (np.mean([sum(tester_mass_scores[(key, x)] for x in masses) for key, _, masses in ms3]) if ms3 else 0)
                          for score, ms3 in zip(row_scores, ms3_rows)]
        scores_out[rows] = row_scores
    # Losses only stand in for the cleavages a fixed-charge ion does not give if, with the cleavages, they explain a good part of its fragment intensity:
    # charge-remote fragmentation leaves few, intense ions, so a spectrum whose strongest fragments are unexplained is another ion's (junk and tails near a
    # sulfated composition's mass passed on chance losses with 20-35% of their fragment intensity explained, the real glycans 40-99%). It is the best of
    # the composition's candidate structures, as which of them a row carries is incidental to the model's reading of it
    keys = list(zip(spec_ids, [stringify_dict(c) if isinstance(c, dict) else '' for c in df_in['composition']]))
    best = {}
    for k, e in zip(keys, explained_out):
        best[k] = max(best.get(k, e), e)
    explained = np.array([best[k] for k in keys], dtype = float)
    losses_out[explained < 0.4] = 0
    # (the five score columns as one block beside the frame)
    scores = pd.DataFrame(np.column_stack([scores_out, annotated_out, fragments_out, losses_out, share_out]), index = df_in.index,
                          columns = ['annotation_score', 'annotated', 'fragments', 'losses', 'annotated_share'])
    return pd.concat([df_in.drop(columns = scores.columns) if 'annotation_score' in df_in.columns else df_in, scores], axis = 1)


def deduplicate_predictions(df, mz_diff = 0.5, rt_diff = 1.0, mz_ppm = None):
    """removes/unifies duplicate predictions\n
   | Arguments:
   | :-
   | df (dataframe): df_out generated within wrap_inference
   | mz_diff (float): mass tolerance for assigning spectra to the same peak; default:0.5
   | rt_diff (float): retention time tolerance (in minutes) for assigning spectra to the same peak; default:1.0
   | mz_ppm (float): relative mass tolerance (ppm) for assigning spectra to the same peak, used instead of mz_diff; default:None\n
   | Returns:
   | :-
   | Returns a deduplicated dataframe
   """
    # Sort by index and 'RT' (the index sort has to be stable to keep the RT order within one m/z)
    df = df.sort_values(by = 'RT').sort_index(kind = 'stable')
    idx_vals = df.index.values
    rt_vals = df['RT'].values
    preds_col = df['predictions'].values
    first_preds = np.array([p[0][0] if p else None for p in preds_col], dtype = object)
    conf_first = np.array([p[0][1] if p else -np.inf for p in preds_col])
    abund = df['rel_abundance'].values if 'rel_abundance' in df.columns else None
    window = idx_vals * mz_ppm / 1e6 if mz_ppm else mz_diff
    lo = np.searchsorted(idx_vals, idx_vals - window, side = 'right')
    hi = np.searchsorted(idx_vals, idx_vals + window, side = 'left')
    # Each row is represented by the row with its top prediction within mz_diff and rt_diff whose confidence times abundance is highest (rows without a
    # prediction by themselves): by confidence alone, a peak 30x weaker but more confident 0.9 min away carried the main peak's abundance at its own RT
    # (timsTOF, A2G2S2 at 12.61 instead of 13.55)
    rank = conf_first.copy()
    if abund is not None:
        has_pred = np.isfinite(conf_first)
        rank[has_pred] = conf_first[has_pred] * (np.nan_to_num(abund[has_pred].astype(float)) + 1e-12)
    reps = np.arange(len(df))
    ranges = df['rt_range'].values if 'rt_range' in df.columns else None
    for k in range(len(df)):
        if first_preds[k] is not None:
            window = np.arange(lo[k], hi[k])
            sel = window[(np.abs(rt_vals[window] - rt_vals[k]) < rt_diff) & (first_preds[window] == first_preds[k])]
            if ranges is not None:
                # Clusters that condense_dataframe kept apart are separate chromatographic peaks (isomers, or anomers of a free reducing end), unless their
                # spectra overlap in RT or their apexes lie within 0.1 min (one peak split by a single dip in precursor intensity)
                sel = sel[[j == k or max(ranges[j][0] - ranges[k][1], ranges[k][0] - ranges[j][1]) <= 0 or abs(rt_vals[j] - rt_vals[k]) <= 0.1 for j in sel]]
            reps[k] = sel[np.argmax(rank[sel])]
    # A row without a prediction one or two isotope spacings above a co-eluting predicted row of the same charge is the 13C peak of that glycan,
    # fragmented on its own (e.g., a header charge kept its precursor from being refined), so it joins that row instead of claiming the peak
    charges = df['charge'].values

    def isotope_rows(k, n):
        # the rows n isotope spacings below row k (within 0.25 m/z), in index order, from the sorted index: testing every row for every row was quadratic
        t = idx_vals[k] - n * ISOTOPE_SPACING / abs(charges[k])
        near = np.arange(np.searchsorted(idx_vals, t - 0.25 - 1e-6), np.searchsorted(idx_vals, t + 0.25 + 1e-6, side = 'right'))
        return near[np.abs(t - idx_vals[near]) <= 0.25]

    for k in np.flatnonzero([p is None for p in first_preds]):
        iso = [j for n in (1, 2) for j in isotope_rows(k, n)
               if first_preds[j] is not None and charges[j] == charges[k] and abs(rt_vals[j] - rt_vals[k]) < rt_diff]
        if iso:
            reps[k] = reps[max(iso, key = lambda j: conf_first[j])]
    # A predicted row one or two isotope spacings above a co-eluting, more abundant predicted row of the same charge, whose MS2 spectrum is the same (cosine
    # >= 0.8 of square-root intensities in 1 Da bins), is that glycan's 13C peak fragmented on its own: an ion trap isolates both, so its fragments are the
    # lighter glycan's, which other rules cannot tell from a glycan 1 Da heavier (Neu5Ac vs dHex2, Neu5Gc vs Hex + dHex); it joins that row
    # (the vectors only of the rows compared, as they come up: orbitrap and TOF spectra hold thousands of peaks)
    vectors, peak_col = {}, df['peak_d'].values if 'peak_d' in df.columns else None
    for k in np.flatnonzero([p is not None for p in first_preds]) if peak_col is not None else []:
        iso = [j for n in (1, 2) for j in isotope_rows(k, n)
               if first_preds[j] is not None and charges[j] == charges[k] and abs(rt_vals[j] - rt_vals[k]) < rt_diff and (abund is None or abund[j] > abund[k])]
        for x in [k] + iso if iso else []:
            if x not in vectors:
                v = defaultdict(float)
                for m, i in (peak_col[x].items() if isinstance(peak_col[x], dict) else []):
                    v[int(round(m))] += i
                # the total once per spectrum, not once per bin (quadratic: ~1 s per call for orbitrap or TOF spectra of thousands of peaks)
                total = sum(v.values()) or 1
                vectors[x] = {b: np.sqrt(i / total) for b, i in v.items()}
        cos = {j: sum(y * vectors[k].get(b, 0) for b, y in vectors[j].items()) for j in iso}
        if cos and max(cos.values()) >= 0.8:
            reps[(reps == k) | (np.arange(len(reps)) == k)] = reps[max(cos, key = cos.get)]
    # A predicted row one or two isotope spacings above a co-eluting, more abundant row of the same charge, whose composition is that row's with a Neu5Ac read as
    # two dHex or a Neu5Gc as Hex + dHex (1.02 Da heavier), is that row's 13C peak read as the heavier isobar, whatever its spectrum (ion-trap MS2 of such z = 2
    # pairs had cosines of 0.65-0.79) or the lighter row's prediction; it joins that row. Accurate survey scans (mz_ppm) tell the two apart by the precursor
    # itself: a 13C pick lies 1.0034 / z above the lighter row, the isobar 1.0204 / z (17 mDa at z = 1, 8.5 at z = 2, 5.7 at z = 3: 6-9 ppm, and both rows
    # read on one calibration), so only a row nearer the 13C position joins; a co-eluting difucosylated glycan beside its sialylated near-isobar (milk
    # oligosaccharides: Hex3HexNAc1dHex2 [M+H]+ 1000.372 and Hex3HexNAc1Neu5Ac1 999.352, 0.4 min apart; PGC N-glycan runs: Hex6HexNAc5Neu5Ac1dHex2 [M-2H]2-
    # at three RTs among the peaks of its disialylated near-isobar, read at that row's ppm) is a glycan of its own, which finalise_predictions' isobar step
    # judges by its peak. Without accurate survey scans a singly charged pair is left to that step too, which judges it by the resolved peaks (the heavy
    # row's peak against what the light glycan's M+1 gives there): folded here, difucosylated O-glycans and milk oligosaccharides co-eluting with their
    # sialylated isobars never reached it. At z >= 2 an ion trap merges the isotopes of the pair, and the fold stays
    comps = df['composition'].values if 'composition' in df.columns else [None] * len(df)
    isobars = ({'dHex': 2, 'Neu5Ac': -1}, {'Hex': 1, 'dHex': 1, 'Neu5Gc': -1})
    for k in np.flatnonzero([p is not None and isinstance(c, dict) for p, c in zip(first_preds, comps)]):
        iso = [j for n in (1, 2) for j in isotope_rows(k, n)
               if isinstance(comps[j], dict) and charges[j] == charges[k] and abs(rt_vals[j] - rt_vals[k]) < rt_diff and (abund is None or abund[j] > abund[k])
               and any(all(comps[k].get(r, 0) - comps[j].get(r, 0) == d.get(r, 0) for r in set(comps[k]) | set(comps[j]) | set(d)) for d in isobars)
               and (abs(charges[k]) > 1 if not mz_ppm else abs(idx_vals[k] - idx_vals[j] - n * ISOTOPE_SPACING / abs(charges[k])) < abs(idx_vals[k] - idx_vals[j] - 1.0204 / abs(charges[k])))]
        if iso:
            # with the rows it represents (its other spectra), which would otherwise keep it as their representative
            reps[(reps == k) | (np.arange(len(reps)) == k)] = reps[iso[0]]
    dedup_df = df.iloc[pd.unique(reps)].copy()
    if abund is not None:
        # A representative carries the abundance of the rows it represents, so a row linking two representatives is not counted twice
        members = defaultdict(list)
        for i, r in enumerate(reps):
            members[r].append(i)
        dedup_df['rel_abundance'] = [np.nansum(abund[members[r]]) for r in pd.unique(reps)]
        dedup_df = dedup_df.astype({'rel_abundance': df['rel_abundance'].dtype})
    return dedup_df


def domain_filter(df_out, glycan_class, mode = 'negative', modification = 'reduced', sample_prep = 'underivatized',
                  max_charge = -3, mass_tolerance = 0.5, filter_out = set(), df_use = None, mass_tag = None, sialic_derivatization = None,
                  trust_header_charge = False, fragment_tolerance = None, fragment_ppm = None):
    """filters out false-positive predictions\n
   | Arguments:
   | :-
   | df_out (dataframe): df_out generated within wrap_inference
   | glycan_class (string or list): glycan class of the run, options are "O", "N", "lipid", "free", or a list of several measured together
   | mode (string): mass spectrometry mode, either 'negative' or 'positive'; default: 'negative'
   | modification (string): chemical modification of glycans; options are reduced/reduced_D/2AA/2AB/procainamide/PA/APTS/RFMS/InstantPC/aminoxyTMT/GirardP/benzyl/glycolate/lactate or 'custom'; default:'reduced'
   | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
   | max_charge (int): maximum signed charge to consider for composition matching etc.; default:-3
   | mass_tolerance (float): the general mass tolerance that is used for composition matching; default:0.5
   | filter_out (set): set of monosaccharide or modification types that is used to filter out compositions (e.g., if you know there is no Pen); default:set()
   | df_use (dataframe): glycan database used to check whether compositions are valid; default: df_glycan
   | mass_tag (float): mass of custom reducing end tag that should be considered if relevant; default:None
   | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization (glycowork's SIALIC_DERIVATIZATIONS), whose products the sialic
   |                                          acid ions and losses carry; default:None
   | trust_header_charge (bool): whether a row's charge is beyond doubt where it equals its precursor_charge column (the instrument's charge state, from
   |                             accurate survey scans), so the fragment size checks of the charge state are skipped; default:False
   | fragment_tolerance (float): fragment mass tolerance of accurate MS2 (orbitrap, TOF), with which the sialic acid ions are weighed by intensity; default:None
   | fragment_ppm (float): relative fragment mass tolerance (ppm), used instead of fragment_tolerance; default:None\n
   | Returns:
   | :-
   | Returns a filtered prediction dataframe
   """
    if df_use is None:
        df_use = glycan_loader.df_glycan
    multiplier = -1 if mode == 'negative' else 1
    # Identify which spectra carry common adducts so downstream checks can account for the mass offset
    adduct_list = get_adduct_list(mode)
    tag = mass_tag if mass_tag else 0
    computed_masses = np.array(
        [composition_to_mass(comp, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) + tag for comp in
         df_out['composition'].values]) + (df_out['re_offset'].values if 're_offset' in df_out.columns else 0)
    # Residue masses of the sample's derivatization; a residue that leaves the glycan (lost as a neutral, or as its ion less the charge carrier) also takes the
    # group capping the bond it left by (CH2 when permethylated, C2H2O when peracetylated), e.g., permethylated Neu5Ac 375.19 (ion 376.20), not 291.10 (292.10).
    # With underivatized masses, sialylated permethylated structures were only kept when some fragment happened to lie within 1 Da of one of them, which held
    # for one charge state of a glycan and not for another (A2G2S2 [M+3H]3+ 929.48 lost, [M+2H]2+ 1393.72 kept)
    if sample_prep == 'underivatized':
        res_mass, cap = mass_dict, 0.0
    else:
        base = composition_to_mass({}, sample_prep = sample_prep)
        res_mass = {r: composition_to_mass({r: 1}, sample_prep = sample_prep) - base for r in ('Hex', 'HexNAc', 'dHex', 'Pen', 'Neu5Ac', 'Neu5Gc', 'Kdn', 'HexA', 'HexN')}
        cap = (base - composition_to_mass({})) / 2
    # A derivatized sialic acid leaves its ion, or is lost, as its a2-6 or its lactone-derived product
    sia_masses = {sia: [res_mass[sia] + cap] if sialic_derivatization is None else [composition_to_mass({k: 1}, sample_prep = sample_prep, sialic_derivatization = sialic_derivatization) -
                                                                                   composition_to_mass({}, sample_prep = sample_prep) + cap for k in SIALIC_KEYS[sia]] for sia in SIALIC_KEYS}
    charges_abs = np.abs(df_out['charge'].values)
    raw_masses = df_out.index.values * charges_abs
    # Candidates were matched by m/z within mass_tolerance, so without accurate survey scans an adduct ion is one within mass_tolerance of the m/z, i.e. |z|
    # times that in mass: with the flat mass window, ion-trap precursors 0.2-0.4 m/z off at z >= 2 ([M+3NH4]3+, [M+Formate-2H]3-, [M+Acetate-H]2-)
    # matched their adduct candidates but lost the label, and the rows went on as plain ions of their compositions at the adduct's m/z, 15-30 m/z from
    # the glycans' own ions. An accurate precursor is never that far off, and at z = 4 a 2 Da window labels chance compositions of a dense permethylated range
    adduct_window = mass_tolerance * (1 if trust_header_charge else charges_abs)
    df_out['adduct'] = None
    for adduct in adduct_list:
        if adduct not in mass_dict:
            continue
        adduct_mass, proton_offset = carrier_mass(adduct), (charges_abs - 1) * PROTON_MASS
        if adduct in DIVALENT_ADDUCTS:
            # A divalent cation's ion where the precursor, at the run's calibration, lies nearer to it than to the usual cation's a few mDa above
            read = raw_masses / (1 + (RUN_CENTER.get() or 0) * 1e-6) - computed_masses - proton_offset
            df_out.loc[(np.abs(read - adduct_mass) < adduct_window) & (np.abs(read - adduct_mass) < np.abs(read - carrier_mass(DIVALENT_ADDUCTS[adduct]))), 'adduct'] = adduct
            continue
        # Singly-charged adduct: mz × |z| = M + adduct
        df_out.loc[np.abs(computed_masses + adduct_mass - raw_masses) < adduct_window, 'adduct'] = adduct
        # Multiply-charged adduct: mz × |z| = M + adduct − (|z|−1)×H in negative mode, + (|z|−1)×H in positive mode
        df_out.loc[(charges_abs > 1) & (
                np.abs(computed_masses + adduct_mass + multiplier * proton_offset - raw_masses) < adduct_window), 'adduct'] = adduct
        # A multiply charged precursor may carry only cations, e.g., [M+2Na]2+ (assign_candidate_structures matches these too)
        df_out.loc[(charges_abs > 1) & (np.abs(
            computed_masses + charges_abs * adduct_mass - raw_masses) < adduct_window), 'adduct'] = adduct
    # In ion-trap CID an anion adduct ([M+Formate]-, [M+HCO3-H]2-, ...) mostly fragments as the glycan, without the (de)protonated ion its neutral loss
    # would give (GPST000578: none of 91 such rows with a model prediction had it among its 10 most intense fragments), so an adduct reading also holds if
    # the (de)protonated ion of its composition co-elutes (within 1 min), which confirms the composition behind it
    keys = [stringify_dict(c) if isinstance(c, dict) else None for c in df_out['composition']]
    plain_rts = defaultdict(list)
    for key, a, rt, preds in zip(keys, df_out['adduct'], df_out['RT'], df_out['predictions']):
        if key and not isinstance(a, str) and len(preds):
            plain_rts[key].append(rt)
    coeluting = [mode == 'negative' and isinstance(a, str) and any(abs(rt - r) <= 1.0 for r in plain_rts.get(key, [])) for key, a, rt in zip(keys, df_out['adduct'], df_out['RT'])]
    new_preds = []
    # (the 100 most intense fragments of each spectrum, as frag_num's default lists them: the checks below do not depend on how many the table shows)
    top_fragments_col = [[round(float(m), 4) for m, _ in ranked_peaks(p, 100)] if isinstance(p, dict) else t
                         for p, t in zip(df_out['peak_d'], df_out['top_fragments'])]
    peak_col = df_out['peak_d'].tolist()
    predictions_col = df_out['predictions'].tolist()
    adduct_col = df_out['adduct'].tolist()
    charge_col = df_out['charge'].tolist()
    index_vals = df_out.index.tolist()
    header_col = df_out['precursor_charge'].tolist() if trust_header_charge and 'precursor_charge' in df_out.columns else [None] * len(df_out)
    double_mass_tolerance = 2 * mass_tolerance
    # Fragment window of the absent-sialic-acid checks: the fragment tolerance of accurate MS2 (None: fragment_ppm of each fragment), else mass_tolerance
    sia_tol = mass_tolerance if fragment_tolerance is None else (None if fragment_ppm else fragment_tolerance)
    has_sulfate = {}
    water = {'permethylated': calculate_adduct_mass('CH4O'), 'deuteropermethylated': calculate_adduct_mass('CD3OH'), 'peracetylated': calculate_adduct_mass('C2H4O2'),
             'deuteroperacetylated': LACTONE_MASS}.get(sample_prep, mass_dict['H2O'])
    # Sialic acid ions as a share of the base peak per spectrum (None where the scan range starts above all of them), for accurate MS2; in negative mode
    # also as C ions (plus water), as milk oligosaccharides there show their sialylated antenna as its C ion (Neu5Ac-Hex-HexNAc 673.23) without any B1
    # (positive-mode oxonium ions are B ions: the C-ion masses only matched noise of TOF spectra)
    accurate_sia = None
    if fragment_tolerance is not None and sialic_derivatization is None:
        ions = {sia: [sm + a + PROTON_MASS * multiplier - w for sm in sia_masses[sia] for a in (0, res_mass['Hex'] + res_mass['HexNAc']) for w in ((0, water, -water) if mode == 'negative' else (0, water))]
                for sia in ('Neu5Ac', 'Neu5Gc')}
        accurate_sia = []
        for pk in peak_col:
            if not isinstance(pk, dict) or not pk:
                accurate_sia.append({})
                continue
            mz_arr, int_arr = np.fromiter(pk.keys(), float, len(pk)), np.fromiter(pk.values(), float, len(pk))
            levels = {}
            for sia, targets in ions.items():
                seen = [t for t in targets if t > mz_arr.min()]
                tol = np.array(seen)[None, :] * fragment_ppm / 1e6 if fragment_ppm else fragment_tolerance
                # (only the peaks within the outermost windows are compared with each target: spectra of thousands of peaks, in every row)
                near = (mz_arr > min(seen) - np.max(tol) - 1e-6) & (mz_arr < max(seen) + np.max(tol) + 1e-6) if seen else None
                hits = int_arr[near][np.any(np.abs(mz_arr[near][:, None] - np.array(seen)[None, :]) < tol, axis = 1)] if seen else []
                levels[sia] = (hits.max() / int_arr.max() if len(hits) else 0.0) if seen else None
            accurate_sia.append(levels)
    # Neu5Ac and Neu5Gc B1 ions (also less H2O) as a share of the base peak per spectrum, for any MS2, matched within the fragment tolerance of accurate MS2,
    # else half the mass tolerance; None where the scan starts above them (an ion at the scan's first m/z, the edge of an ion trap's low-mass cutoff, counts)
    b1_levels = []
    for pk in peak_col:
        levels = {}
        if isinstance(pk, dict) and pk:
            mz_arr, int_arr = np.fromiter(pk.keys(), float, len(pk)), np.fromiter(pk.values(), float, len(pk))
            for sia in ('Neu5Ac', 'Neu5Gc'):
                targets = np.array([sm + PROTON_MASS * multiplier - w for sm in sia_masses[sia] for w in (0, water)])
                tol = (targets * fragment_ppm / 1e6 if fragment_ppm else np.full(len(targets), fragment_tolerance)) if fragment_tolerance is not None else np.full(
                    len(targets), mass_tolerance / 2)
                seen = targets + tol > mz_arr.min()
                near = (mz_arr > (targets - tol).min() - 1e-6) & (mz_arr < (targets + tol).max() + 1e-6)
                hits = int_arr[near][np.any(np.abs(mz_arr[near][:, None] - targets[seen][None, :]) < tol[seen][None, :], axis = 1)]
                levels[sia] = (hits.max() / int_arr.max() if len(hits) else 0.0) if seen.any() else None
        b1_levels.append(levels)
    for k in range(len(df_out)):
        keep = []
        c = abs(charge_col[k])
        addy = (c - 1) * -multiplier * PROTON_MASS
        precursor_mz = index_vals[k]
        assumed_mass = precursor_mz * c + addy
        current_preds = predictions_col[k]
        if len(current_preds) == 0:
            new_preds.append(keep)
            continue
        top_frags = top_fragments_col[k]
        # 15% of the base peak, for the sialylated antenna ions below (once per row, not once per peak, ion, and candidate); 5% with accurate survey scans, whose
        # precursor already tells a Neu5Ac from two dHex: fucosylated tri- and tetraantennary glycans with one Neu5Ac keep Neu5Ac-Hex-HexNAc at 5-8% as their z = 2
        # Y ions dominate, and were emptied at fragment scores up to 28 with 5-10% of their run's signal
        base_floor = (0.05 if trust_header_charge else 0.15) * max(peak_col[k].values()) if isinstance(peak_col[k], dict) and peak_col[k] else None
        float_frags = [j for j in top_frags if isinstance(j, float)]
        adduct_name = adduct_col[k]
        for i, m in enumerate(current_preds):
            m = m[0]
            truth = [True]
            # Diagnostic ions: a sialic acid in the structure must leave its diagnostic fragment (its ion, or the precursor without one or more of its sialic acids)
            for sia in ('Neu5Ac', 'Neu5Gc', 'Kdn'):
                if sia in m:
                    losses = [n * sia_masses[sia][0] for n in range(1, m.count(sia) + 1)] if sialic_derivatization is None else [
                        sum(x) for n in range(1, m.count(sia) + 1) for x in
                        combinations_with_replacement(sia_masses[sia], n)]
                    # A sialylated LacNAc antenna also shows as its B and C ions (Neu5Ac-Hex-HexNAc 655.2 / 673.2), e.g., in ion traps whose low-mass cutoff
                    # hides the sialic acid ion of a large precursor: among the 5 most intense fragments, or anywhere with at least 15% of the base peak
                    # (z = 2 sialylated bi- and triantennary N-glycans, whose doubly charged losses outrank it, carried it at 16-39% of the base peak, ranks 10-33)
                    # A floating sialic acid ({Neu5Ac(a2-6)}Gal(b1-4)GlcNAc...) sits on one of the structure's Gal(b1-4)GlcNAc antennas, which the attached form
                    # cannot match: every floating monosialylated tri- and tetraantennary N-glycan was emptied (GPST000503 1148.41, base peak 835.3, 655.2 at 87%)
                    floating = re.search(r'\{' + sia + r'\(a2-', m) is not None
                    # A branch on the antenna's GlcNAc (the fucose of a sialyl Lewis x) still leaves the acid's LacNAc: the model often writes the composition's
                    # fucose there while the spectrum's B and C ions (655.2, 817.3 as base peak) show the sialylated antenna without it (z = 2 fucosylated
                    # sialylated N-glycans in an ion trap, all emptied); where the fucose sits is the structure ranking's business
                    lacnac = re.search(sia + r'[^()]*\(a2-[^)]*\)Gal\(b1-4\)(\[[^\]]*\])?GlcNAc', m) is not None or (floating and 'Gal(b1-4)GlcNAc' in m)
                    # ... and, on an N-glycan antenna, together with the hexose it sits on (Neu5Ac-Hex-HexNAc-Hex C ion 835.3, the base peak of many z = 2
                    # monosialylated N-glycans in ion traps, whose 290 ion lies below the low-mass cutoff and which lose no sialic acid as a charged fragment):
                    # the antenna Man, or the Gal of a poly-LacNAc chain (Neu5Ac-Gal-GlcNAc-Gal-GlcNAc-Man), which gives the same ion
                    antenna = [res_mass['Hex'] + res_mass['HexNAc']] + ([2 * res_mass['Hex'] + res_mass['HexNAc']] if re.search(
                        sia + r'[^()]*\(a2-[^)]*\)Gal\(b1-4\)(\[[^\]]*\])?GlcNAc\(b1-[^)]*\)(Man|Gal|Glc)', m) or (floating and re.search(r'Gal\(b1-4\)GlcNAc\(b1-[^)]*\)(Man|Gal|Glc)', m)) else [])
                    truth.append(any(
                        any(abs(sm + PROTON_MASS * multiplier - j) < double_mass_tolerance for sm in sia_masses[sia]) or
                        (lacnac and j in float_frags[:5] and any(
                            abs(sm + a + PROTON_MASS * multiplier + w - j) <
                            mass_tolerance / 2 for sm in sia_masses[sia] for a in antenna for w in (0, mass_dict['H2O']))) or
                                     # the precursor less its sialic acids at any charge up to its own: one that leaves as its anion takes a charge along
                                     # (a trisialylated [M-3H]3- shows [M-Neu5Ac-2H]2- as its base peak, its 290 ion below the ion trap's low-mass cutoff)
                                     any(abs((assumed_mass - loss + multiplier * (q - 1) * PROTON_MASS) / q - j) < double_mass_tolerance for loss in losses
                                         for q in range(1, int(c) + 1)) for j
                                     in float_frags) or (lacnac and any(
                        y >= base_floor and abs(sm + a + PROTON_MASS * multiplier + w - j) <
                        mass_tolerance / 2 for j, y in peak_col[k].items() for sm in sia_masses[sia] for a in antenna for w in (0, mass_dict['H2O']))))
            if accurate_sia is not None:
                # Accurate MS2 tells Neu5Ac from Neu5Gc by their own ions (each also less MeOH / H2O, and with Hex + HexNAc of its antenna, observable above the
                # scan's lowest m/z), which the checks above match anywhere within 1 Da: each sialic acid of the structure needs at least 5% of the base peak,
                # and one it lacks must stay below half of it. The exact isobars Neu5Gc + dHex and Neu5Ac + Hex were both kept and the 1 Da window found some
                # fragment for either
                for sia, level in accurate_sia[k].items():
                    if level is not None and ((sia in m and level < 0.05) or (sia not in m and level >= 0.5)):
                        truth.append(False)
            if 'Neu5Gc' in m:
                # A Neu5Gc (Neu5Ac + O) must not leave only a trace of its B1 next to a strong Neu5Ac B1, which the checks above (any peak within 1 Da,
                # or a loss matched by an isotope peak) let through: compositions read as Neu5Gc for a +16 Da species (A2G2S2 + O as
                # Hex5HexNAc4Neu5Ac1Neu5Gc1) or for an isobar (Neu5Gc + dHex for Neu5Ac + Hex) had their Neu5Gc B1 at 0-10% of a Neu5Ac B1 of 10-100% of
                # the base peak, as much as Neu5Ac-only glycans leave at its m/z in ion traps; real Neu5Gc glycans (mouse, rat, bovine, cells grown in
                # Matrigel or serum) at 25% or more, also with one Neu5Gc among four sialic acids. A weak Neu5Ac B1 says nothing (monosialylated
                # N-glycans in ion traps show 1-5% of either), nor do the antenna B ions (a triantennary Neu5Gc glycan in an ion trap: Neu5Ac's at 22%,
                # Neu5Gc's absent)
                ac, gc = b1_levels[k].get('Neu5Ac'), b1_levels[k].get('Neu5Gc')
                truth.append(ac is None or gc is None or ac < 0.1 or gc >= 0.2 * ac)
            # A sialic acid the structure lacks must not leave its ion among the 5 most intense fragments, matched within the fragment tolerance of accurate MS2:
            # within the 1 Da of mass_tolerance, 2-AB-labelled sialyllactoses in an orbitrap lost every reading to the label's fragment at 306.12 (Neu5Gc B1 306.08).
            # An a2-6-linked Neu5Ac leaves its own ion there, the 0,4A2 - CO2 ion of the residue it sits on (306.12), which an ion trap cannot tell from the
            # Neu5Gc B1: at 7-14% of a 290 base peak it emptied every 6'-sialyllactose and sialyl-Tn reading of ion-trap runs. Below half of the Neu5Ac B1 it is
            # that ion, not a Neu5Gc
            if 'Neu5Gc' not in m and not (re.search(r'Neu5Ac\(a2-(6|3/6|\?)', m) and (b1_levels[k].get('Neu5Ac') or 0) >= 0.1 and
                                          (b1_levels[k].get('Neu5Gc') or 0) < 0.5 * b1_levels[k]['Neu5Ac']):
                truth.append(not any(abs(sm + PROTON_MASS * multiplier - j) < (sia_tol if sia_tol is not None else j * fragment_ppm / 1e6)
                                     for j in top_frags[:5] if isinstance(j, float) for sm in sia_masses['Neu5Gc']))
            # ... nor, in accurate MS2, its ion less water (less methanol when permethylated), which permethylated Neu5Ac leaves as 344.17 beside or instead
            # of 376.20 and which no residue chain of an asialo glycan gives: asialo readings of spectra with 344.17 among their 5 most intense fragments
            # were three in four FPs in permethylated C18 runs (chimeric spectra of a co-eluting sialylated glycan)
            if 'Neu5Ac' not in m and 'Neu5Gc' not in m:
                truth.append(not any(abs(sm + PROTON_MASS * multiplier - w - j) < (sia_tol if sia_tol is not None else j * fragment_ppm / 1e6)
                                     for j in top_frags[:5] if isinstance(j, float) for sm in sia_masses['Neu5Ac'] for w in ((0, water) if fragment_tolerance is not None else (0,))))
            if 'Neu5Ac' not in m and (m.count('Fuc') + m.count('dHex') > 1) and sample_prep == 'underivatized' and sialic_derivatization is None:
                # Neu5Ac (291.095) and two dHex (292.116) differ by 1.02 Da, inside 2x mass_tolerance, and the 13C peak of a loss of two dHex sits 0.02 Da from a
                # loss of Neu5Ac: a Neu5Ac ion or loss only counts within half the mass tolerance and if it is not the 13C peak of a more intense peak below it.
                # Not where they are no isobars (permethylated, 13 Da apart, or with a derivatized sialic acid), which emptied difucosylated glycans whose
                # spectra carry a co-isolated sialic acid ion
                pk = peak_col[k]
                truth.append(not any((abs(sm + PROTON_MASS * multiplier - j) < mass_tolerance / 2 or abs(precursor_mz - sm - j) < mass_tolerance / 2) and not any(
                    abs(j - ISOTOPE_SPACING - q) < 0.15 and y > max([v for p, v in pk.items() if abs(p - j) < 0.01], default = 0) for q, y in pk.items())
                                     for j in top_frags[:10] if isinstance(j, float) for sm in sia_masses['Neu5Ac']))
            if 'S' in m and len(current_preds) == 1:
                # Rows exploded from one spectrum share top_frags, so each fragment's composition lookup is cached
                for t in top_frags[:20]:
                    if t not in has_sulfate:
                        has_sulfate[t] = 'S' in (mz_to_composition(t, max_charge = max_charge, mass_tolerance = mass_tolerance,
                                                                   glycan_class = glycan_class if isinstance(glycan_class, str) else 'all', df_use = df_use,
                                                                   filter_out = filter_out, modification = modification,
                                                                   sample_prep = sample_prep)[0:1] or ({},))[0]
                    if has_sulfate[t]:
                        break
                truth.append(any(has_sulfate[t] for t in top_frags[:20]))
            # Check fragment size distribution: a multiply charged precursor shows singly charged fragments above its m/z, or loses one of its
            # residues at its own charge, which a singly charged ion cannot (large N-glycans in ion traps, e.g. Man9 [M-2H]2- 941.3 -> 860.3, -Hex/2),
            # or shows one of its 5 most intense fragments with a 13C peak half a mass unit above it among the 10 most intense.
            # A charge state the instrument read off resolved isotopes of an accurate survey scan needs no such check: timsTOF beam-type CID breaks
            # [M-2H]2- sialylated N-glycans into small B/C ions, so the check emptied A2G2S2 at 1111.39 and every other z = 2 glycan of a serum run
            trusted = header_col[k] is not None and not pd.isna(header_col[k]) and abs(int(header_col[k])) == c
            if c > 1 and not trusted:
                top10 = sorted(peak_col[k].items(), key = lambda x: x[1], reverse = True)[:10]
                multiply_charged = any(j > precursor_mz * 1.2 for j in top_frags[:15]) or any(
                    abs(precursor_mz - rm / c - j) < mass_tolerance / 2 for j in float_frags[:3] for r in
                    get_comp(m) if r in res_mass for rm in sia_masses.get(r, [res_mass[r] + cap])) or any(
                    0.4 <= q - j <= 0.62 and 0.3 * y <= w <= 1.5 * y for j, y in top10[:5] for q, w in top10)
                # Without these signs, the charge state still holds if CandyCrumbs explains at least 3 of the 20 most intense peaks (one per mass_tolerance)
                # only as fragments of a single glycosidic cleavage above charge 1, with no singly charged fragment of the structure at that peak (z = 2
                # N-glycans in ion traps whose doubly charged Y ions dominate)
                if not multiply_charged and all(truth) and sialic_derivatization is None:
                    peaks = []
                    for j in sorted(peak_col[k], key = peak_col[k].get, reverse = True)[:20]:
                        if all(abs(j - q) > mass_tolerance for q in peaks):
                            peaks.append(j)
                    try:
                        cc_out = CandyCrumbs(m.replace('-ol', '').replace('1Cer', ''), peaks, mass_tolerance, simplify = False, charge = int(charge_col[k]),
                                             disable_global_mods = True, disable_X_cross_rings = True, disable_A_cross_rings = charge_col[k] > 0, max_cleavages = 2, sample_prep = sample_prep,
                                             mass_tag = crumbs_mass_dict.get((modification, sample_prep), 0) + (mass_tag or 0) + (
                                                 df_out['re_offset'].values[k] if 're_offset' in df_out.columns and sample_prep != 'deuteroperacetylated' else 0))
                    except Exception:
                        cc_out = {}
                    multiply_charged = sum(bool(v) and all(abs(q) > 1 for q in v['Fragment charges']) and any(
                        len(d) == 1 and d[0].split('_')[0] in ('B', 'C', 'Y', 'Z') for d in v['Domon-Costello nomenclatures']) for v in cc_out.values()) >= 3
                truth.append(multiply_charged)
            if c == 1 and not trusted:
                # A singly charged precursor cannot have fragments above its m/z; a weak one (below 20% of the base peak) is a co-isolated ion, not a wrong charge
                top_peaks = sorted(peak_col[k].items(), key = lambda x: x[1], reverse = True)[:5]
                truth.append(all(j < precursor_mz * 1.1 or y < 0.2 * top_peaks[0][1] for j, y in top_peaks))
            if len(top_frags) < 2:
                truth.append(False)
            # Check neutral loss of adduct for adducts
            # An anion adduct (or NH4+, as NH3) leaves as a neutral and gives the (de)protonated ion; a metal cation stays on the fragments. Not asked of
            # an NH4+ the run carries (adducts), nor of permethylated glycans, whose ammonium adducts (95% of the signal of high-mannose N-glycans in
            # ammonium-buffered C18 runs) fragment at low collision energy without an NH3-loss ion among their 10 most intense peaks: the check emptied
            # 727 of 731 such rows of one orbitrap run, among them every high-mannose glycan
            if isinstance(adduct_name, str) and (mode == 'negative' or (adduct_name == 'NH4+' and adduct_name not in RUN_ADDUCTS.get() and sample_prep not in ('permethylated', 'deuteropermethylated'))):
                neutral_loss = mass_dict.get(adduct_name, 999) - (PROTON_MASS * multiplier)
                expected_frag = precursor_mz - neutral_loss / c
                truth.append(coeluting[k] or any(abs(expected_frag - j) < mass_tolerance for j in top_frags[:10]))
            if all(truth):
                keep.append(current_preds[i])
        new_preds.append(keep)
    df_out['predictions'] = new_preds
    return df_out


def impute(df_out, pred_thresh, mode = 'negative', modification = 'reduced', sample_prep = 'underivatized', mass_tag = 0.0, glycan_class = "O",
           sialic_derivatization = None, filter_out = frozenset()):
    """searches for specific isomers that could be added to the prediction dataframe\n
    | Arguments:
    | :-
    | df_out (dataframe): prediction dataframe generated within wrap_inference
    | pred_thresh (float): confidence given to an imputed prediction
    | mode (string): mass spectrometry mode, either 'negative' or 'positive'; default:'negative'
    | modification (string): chemical modification of glycans; options are reduced/reduced_D/2AA/2AB/procainamide/PA/APTS/RFMS/InstantPC/aminoxyTMT/GirardP/benzyl/glycolate/lactate or 'custom'; default:'reduced'
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
    | mass_tag (float): mass of custom reducing end tag that should be considered if relevant; default:0.0
    | glycan_class (string or list): glycan class of the run, options are "O", "N", "lipid", "free", or a list of several measured together; default:"O"
    | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization (glycowork's SIALIC_DERIVATIZATIONS); variants with a sialic acid of
    |                                          unknown linkage then have no mass and are not imputed; default:None
    | filter_out (set): set of monosaccharide or modification types no imputed structure may contain; default:frozenset()\n
    | Returns:
    | :-
    | Returns prediction dataframe with imputed predictions (if possible)
    """

    def _get_all_variants(iupac_string, pattern1, pattern2):
        # Generate every combination of forward and reverse substitutions between two interchangeable monosaccharides
        p1_count = iupac_string.count(pattern1)
        all_variants = {iupac_string}
        for fwd in range(p1_count + 1):
            variant = iupac_string.replace(pattern1, pattern2, fwd)
            all_variants.add(variant)
            for rev in range(1, p1_count - fwd + 1):
                all_variants.add(pattern2.join(variant.rsplit(pattern1, rev)))
        final_strings = all_variants.copy()
        for current_variant in all_variants:
            p2_count = current_variant.count(pattern2)
            for fwd in range(p2_count + 1):
                variant = current_variant.replace(pattern2, pattern1, fwd)
                final_strings.add(variant)
                for rev in range(1, p2_count - fwd + 1):
                    final_strings.add(pattern1.join(variant.rsplit(pattern2, rev)))
        return sorted(final_strings)

    predictions_list = df_out.predictions.values.tolist()
    index_list = df_out.index.tolist()
    charge_list = df_out.charge.tolist()
    seqs = [p[0][0] for p in predictions_list if p and ("Neu5Ac" in p[0][0] or "Neu5Gc" in p[0][0])]
    variants = set(unwrap([_get_all_variants(s, 'Neu5Ac', 'Neu5Gc') for s in seqs]))
    if "O" in glycan_classes(glycan_class):
        # O-glycans may carry a sulfated GlcNAc branch that is interchangeable with the unsulfated form
        seqs = [p[0][0] for p in predictions_list if p and ("GlcNAc6S(b1-6)" in p[0][0] or "GlcNAc(b1-6)" in p[0][0])]
        variants.update(unwrap([_get_all_variants(s, 'GlcNAc6S(b1-6)', 'GlcNAc(b1-6)') for s in seqs]))
    # Every empty row tries the same variants (first match in sorted order, as mass_check would find it), so their masses and ion m/z are
    # computed once per charge state instead of once per row and variant
    variants = sorted(v for v in variants if not filter_out.intersection(get_comp(v)))
    variant_masses, ion_mzs = [], {}
    for v in variants:
        try:
            variant_masses.append(glycan_to_mass(v, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization))
        except Exception:
            variant_masses.append(np.nan)
    variant_masses = np.array(variant_masses) + (mass_tag or 0)
    for i, k in enumerate(predictions_list):
        if len(k) < 1 and variants:
            z = abs(charge_list[i])
            if z not in ion_mzs:
                ions = get_ion_mzs(variant_masses, max_charge = int(z) * (1 if mode == 'positive' else -1), adducts = get_adduct_list(mode),
                                   min_mass = {2: 900, 3: 1500, 4: 3500})
                ion_mzs[z] = np.array([m for ion, m in ions.items() if int(ion.rsplit(']', 1)[1][:-1] or 1) == z])
            hits = np.flatnonzero((np.abs(index_list[i] - ion_mzs[z]) < 0.5).any(axis = 0))
            if hits.size:
                df_out.iat[i, 0] = [(variants[hits[0]], pred_thresh)]
    return df_out


def possibles(df_out, mass_dic, mass_offset):
    """searches for known glycans that could explain the observed m/z value if we don't have a prediction there\n
   | Arguments:
   | :-
   | df_out (dataframe): prediction dataframe generated within wrap_inference
   | mass_dic (dict): dictionary of form mass : list of glycans
   | mass_offset (float): mass from reducing end modification\n
   | Returns:
   | :-
   | Returns prediction dataframe with imputed predictions (if possible)
   """
    predictions_list = df_out.predictions.values.tolist()
    top1_preds = {k[0][0] for k in predictions_list if k and k[0]}
    index_list = df_out.index.tolist()
    mass_keys = np.array(list(mass_dic.keys()))
    for k in range(len(df_out)):
        if len(predictions_list[k]) < 1:
            check_mass = index_list[k] - mass_offset
            diffs = np.abs(mass_keys - check_mass)
            min_diff_index = np.argmin(diffs)
            if diffs[min_diff_index] < 0.5:
                possible = mass_dic[mass_keys[min_diff_index]]
                df_out.iat[k, 0] = [(m,) for m in possible if m not in top1_preds]
    return df_out


_DIC_MASSES = {}


def make_mass_dic(glycans, glycan_class, filter_out, df_use, sample_prep = 'underivatized', sialic_derivatization = None):
    """generates a mass dict that can be used in the possibles() function\n
   | Arguments:
   | :-
   | glycans (list): glycans used for training CandyCrunch
   | glycan_class (string or list): glycan class of the run, options are "O", "N", "lipid", "free", or a list of several measured together
   | filter_out (set): set of monosaccharide or modification types that is used to filter out compositions (e.g., if you know there is no Pen)
   | df_use (dataframe): sugarbase-like database of glycans with species associations etc.
   | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
   | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization (glycowork's SIALIC_DERIVATIZATIONS); a glycan is then listed under
   |                                          the mass of every way its sialic acids can be linked, with the linkages that mass decides filled in; default:None\n
   | Returns:
   | :-
   | Returns a dictionary of form mass : list of glycans
   """
    exp_glycans = set(df_use.glycan.values.tolist())
    class_glycans = [k for k in glycans if in_classes(k, glycan_classes(glycan_class))]
    exp_glycans.update(class_glycans)
    mass_dic = {9999: []}
    for k in exp_glycans:
        try:
            composition = get_comp(k)
            if filter_out.intersection(composition):
                mass_dic[9999].append(k)
            elif sialic_derivatization is not None:
                for split in sialic_linkage_splits(composition, sialic_derivatization = sialic_derivatization):
                    if (resolved := resolve_sialic_linkages(k, split)) is not None:
                        mass_dic.setdefault(composition_to_mass(split, sample_prep = sample_prep, sialic_derivatization = sialic_derivatization), []).append(resolved)
            else:
                # (kept across calls: every run weighs the same few thousand database and vocabulary glycans)
                mass = _DIC_MASSES.get((k, sample_prep))
                if mass is None:
                    mass = _DIC_MASSES[(k, sample_prep)] = glycan_to_mass(k, sample_prep = sample_prep)
                mass_dic.setdefault(mass, []).append(k)
        except Exception:
            mass_dic[9999].append(k)
    return mass_dic


# subgraph_isomorphism of (candidate, top structure) pairs, which recur in every file of a batch
_SUBGRAPHS = {}


def canonicalize_biosynthesis(df_out):
    """regularize predictions by incentivizing biosynthetic feasibility\n
   | Arguments:
   | :-
   | df_out (dataframe): prediction dataframe generated within wrap_inference\n
   | Returns:
   | :-
   | Returns prediction dataframe with re-ordered predictions, based on observed biosynthetic activities
   """
    df_out = df_out.assign(
        true_mass = df_out.index * abs(df_out['charge']) - (df_out['charge'] + np.sign(df_out['charge'].sum())))
    df_out = df_out.sort_values(by = 'true_mass')
    strong_evidence_preds = [pred[0][0] for pred, evidence in zip(df_out['predictions'], df_out['evidence']) if
                             len(pred) > 0 and evidence == 'strong']
    rest_top1 = set(strong_evidence_preds)
    # How many of those each candidate is part of, once per candidate (rows share most of their candidates)
    sub_counts = {}
    prediction_column = []
    for _, row in df_out[::-1].iterrows():
        new_preds = []
        preds = row['predictions']
        if len(preds) == 0:
            prediction_column.append(new_preds)
            continue
        for p in [x for x in preds if len(x) == 2 if x[1]]:
            p_list = list(p)
            if p_list[0] not in sub_counts:
                # (a cohort of 91 runs asks for about 930,000 pairs, 234,000 of them distinct, which a cap of 100,000 cleared ten times)
                if len(_SUBGRAPHS) > 1000000:
                    _SUBGRAPHS.clear()
                sub_counts[p_list[0]] = sum(_SUBGRAPHS[k] if (k := (p_list[0], t)) in _SUBGRAPHS else _SUBGRAPHS.setdefault(k, subgraph_isomorphism(*k))
                                            for t in rest_top1 if t != p_list[0])
            p_list[1] += 0.1 * sub_counts[p_list[0]]
            new_preds.append(tuple(p_list))
        new_preds.sort(key = lambda x: x[1], reverse = True)
        total = sum(p[1] for p in new_preds)
        if total > 1:
            new_preds = [(p[0], p[1] / total) for p in new_preds][:5]
        else:
            new_preds = new_preds[:5]
        prediction_column.append(new_preds)
    df_out['predictions'] = prediction_column[::-1]
    return df_out.drop(['true_mass'], axis = 1).sort_index()


def pair_spectra(df, max_scans = 30, ppm = 10.0):
    """pairs each HCD scan with the EThcD, ETD, ECD, or ETciD scan of its precursor: in a product-triggered method the next such scan of the same precursor, in a method that
    acquires the electron-activated scan first the one before\n
    | Arguments:
    | :-
    | df (dataframe): MS2 spectra of one run, as load_spectra_filepath returns them, with activation and scan
    | max_scans (int): how many scans later the partner may come; default:30
    | ppm (float): tolerance of the precursor m/z; default:10.0\n
    | Returns:
    | :-
    | Returns the HCD scans of df (all scans but the electron-activated ones in a run without HCD; the electron-activated ones, unpaired, in a run of nothing else), with their
    | partners' peaks, activation, analyzer, and scan number in paired_peak_d, paired_activation, paired_analyzer, and paired_scan; a run whose electron-activated scans come
    | before their HCD scans (more HCD scans find a partner within max_scans before than after) is paired backwards, each HCD scan with the nearest earlier one. In a run whose
    | HCD scans come at two or three collision energies, a precursor fragmented at the lowest and the highest is one row, its scan at the highest energy, with its scan at the
    | lowest in stepped_peak_d, stepped_scan, and stepped_collision_energy (the nearest such scan of its precursor within max_scans either way); a scan at the middle energy
    | of three stays a row of its own; a frame of peak arrays (load_spectra_filepath's peak_arrays) keeps its partners' peaks as arrays, in paired_peak_mz and
    | paired_peak_int, and stepped_peak_mz and stepped_peak_int
    """
    df = df.dropna(subset = ['precursor_charge'])
    # Spectra without scan numbers (an MGF whose titles name none, native IDs that are no numbers) pair in the order of the file, and keep their IDs
    ids = None if pd.to_numeric(df['scan'], errors = 'coerce').notna().all() else df['scan'].to_numpy(dtype = object)
    df = (df if ids is None else df.assign(scan = np.arange(len(df)))).sort_values('scan')
    # Survey scans stay with the reader's table: pandas compares attrs when runs are concatenated, which raises on the arrays of different runs
    df.attrs = {k: v for k, v in df.attrs.items() if k != 'ms1'}
    electron = df[df['activation'].isin(['EThcD', 'ETD', 'ECD', 'ETciD'])]
    hcd = df[~df.index.isin(electron.index)]
    # A run of electron-activated scans alone (EThcD-only methods) keeps those, unpaired
    if hcd.empty:
        hcd, electron = electron, electron.iloc[:0]
    # CID scans that an HCD scan triggered (HCD-pd-CID) are not the run's HCD spectra; a run without HCD keeps its other scans
    hcd = (hcd[hcd['activation'].eq('HCD')] if hcd['activation'].eq('HCD').any() else hcd).copy()
    # A method that fragments each precursor by HCD at two collision energies (the oxonium-triggered 33% and 20% scans of the PXD035158 mouse brain runs, the 20% scan 1-3 scans
    # after its 33% one; the 30% and 20% scans of PXD080194's stepped HILIC runs) gives the precursor one row, its scan at the higher energy, which keeps the nearest scan of its
    # precursor at the lower energy within max_scans either way. A method of three energies (the 20, 30, and 35% scans of every precursor in the Larson lab's GAG glycopeptide
    # runs, PXD033230 and PXD024230) pairs its highest with its lowest, where the linkage-region Y ladder of a GAG glycopeptide is richest (3.9 Y0-Y4 ions a scan at 20%, 2.4
    # at 30%, 1.5 at 35%; the richest in 151 of 167 curated bikunin precursors), and keeps the middle scan as a row of its own: in GAG search, curated scans
    # called 78 -> 80 (mother) and 20 -> 21 (patient), scans read at 1% 536 -> 680 and 105 -> 120. Runs of one energy, and energy series of more (MSV000091172's 5-50% cycles),
    # stay as they are
    energy = pd.to_numeric(hcd['collision_energy'], errors = 'coerce') if 'collision_energy' in hcd else pd.Series(np.nan, index = hcd.index)
    levels = np.sort(energy.dropna().unique())
    stepped = {}
    if len(levels) in (2, 3) and hcd['activation'].eq('HCD').all():
        low, high = hcd[energy.eq(levels[0])], hcd[energy.eq(levels[-1])]
        h_scan, h_mz, h_z = high['scan'].values, high['m/z'].values, high['precursor_charge'].values
        for i, scan, mz, z in zip(low.index, low['scan'].values, low['m/z'].values, low['precursor_charge'].values):
            near = [j for j in range(np.searchsorted(h_scan, scan - max_scans), np.searchsorted(h_scan, scan + max_scans, side = 'right'))
                    if h_z[j] == z and abs(h_mz[j] - mz) <= mz * ppm * 1e-6]
            if near:
                j = min(near, key = lambda j: abs(h_scan[j] - scan))
                # a scan at the higher energy keeps the nearest of the lower-energy scans that chose it
                if high.index[j] not in stepped or abs(h_scan[j] - scan) < abs(h_scan[j] - df.at[stepped[high.index[j]], 'scan']):
                    stepped[high.index[j]] = i
        hcd = hcd.drop(index = list(stepped.values()))
    e_scan, e_mz, e_z = electron['scan'].values, electron['m/z'].values, electron['precursor_charge'].values
    def partners(later):
        # The nearest electron-activated scan of the same precursor within max_scans after the HCD scan (later) or before it
        found, scans = {}, hcd['scan'].values
        starts, ends = (np.searchsorted(e_scan, scans + reach).tolist() for reach in ((0, max_scans) if later else (-max_scans, 0)))
        for i, start, end, mz, z in zip(hcd.index, starts, ends, hcd['m/z'].values, hcd['precursor_charge'].values):
            for j in range(start, end) if later else reversed(range(start, end)):
                if abs(e_mz[j] - mz) <= mz * ppm * 1e-6 and e_z[j] == z:
                    found[i] = electron.index[j]
                    break
        return found
    partner = partners(True)
    # A method that acquires each precursor's electron-activated scan before its HCD scan (the Fusion's decision tree of the Drosophila OGA runs of PXD025344, ETciD then
    # HCD, the partner 1-4 scans earlier for every HCD scan, of which 64 of 13,410 had paired) is paired backwards: a run's pairs go the way more of its HCD scans find one
    if len(partner) < len(hcd):
        earlier = partners(False)
        if len(earlier) > len(partner):
            partner = earlier
    rows = pd.Series(partner, dtype = object)
    peaks = ['peak_d'] if 'peak_d' in df else ['peak_mz', 'peak_int']
    for col in peaks:
        hcd[f'paired_{col}'] = pd.Series([df.at[j, col] for j in rows.values], index = rows.index, dtype = object).reindex(hcd.index)
    for col in ('activation', 'analyzer', 'scan'):
        hcd[f'paired_{col}'] = pd.Series(df.loc[rows.values, col].values if col in df else None, index = rows.index).reindex(hcd.index)
    stepped = pd.Series(stepped, dtype = object)
    for col in peaks:
        hcd[f'stepped_{col}'] = pd.Series([df.at[i, col] for i in stepped.values], index = stepped.index, dtype = object).reindex(hcd.index)
    for col in ('scan', 'collision_energy'):
        hcd[f'stepped_{col}'] = pd.Series(df.loc[stepped.values, col].values if col in df else None, index = stepped.index, dtype = float).reindex(hcd.index)
    if ids is not None:
        for col in ('scan', 'paired_scan', 'stepped_scan'):
            hcd[col] = [ids[int(s)] if pd.notna(s) else None for s in hcd[col]]
    return hcd


def consensus_spectra(df, ppm = 10.0, gap = 1.0, tolerance = 20.0):
    """averages the spectra of each precursor that a run fragmented several times with the same settings, as data-dependent methods do while an abundant ion elutes\n
    | Arguments:
    | :-
    | df (dataframe): MS2 spectra as pair_spectra returns them, of one run or of several with a run column
    | ppm (float): tolerance of the precursor m/z, from the lightest of a precursor's spectra; default:10.0
    | gap (float): the longest time in minutes between consecutive spectra of one precursor; default:1.0
    | tolerance (float): fragment tolerance in ppm within which peaks of different spectra are one peak; default:20.0\n
    | Returns:
    | :-
    | Returns one row per precursor with two or more spectra of one charge, activation, collision energy, and analyzer (and run, paired activation, and stepped energy where df
    | has them), precursor m/z within ppm, and consecutive retention times within gap: the columns of its most intense spectrum, with the median m/z and RT of its spectra, their
    | scans in consensus_scans (';'-joined), and as peak_d their average: each spectrum scaled to its base peak, peaks of different spectra within tolerance one peak (at most
    | one of each spectrum) at their intensity-weighted m/z with the mean of their intensities over all the spectra, times the spectra's mean base peak; paired_peak_d and
    | stepped_peak_d likewise where every spectrum has one. The average keeps every fragment a spectrum shows and lowers what only one holds: on glycopeptide HCD runs a
    | consensus of two spectra outscored the better of them in half of the precursors, while one keeping only the peaks most spectra share fell below it in 94%.
    | A frame of peak arrays (load_spectra_filepath's peak_arrays) gets the averages as arrays in m/z order, in peak_mz and peak_int (paired_ and stepped_ likewise)
    """
    df = df.dropna(subset = ['precursor_charge'])
    keys = [k for k in ('run', 'source_run', 'precursor_charge', 'activation', 'collision_energy', 'analyzer', 'paired_activation', 'stepped_collision_energy') if k in df]

    def averaged(spectra):
        parts, scale = [], []
        for k, (m, w) in enumerate(spectra):
            m, w = m[w > 0].astype(float), w[w > 0].astype(float)
            if len(m):
                scale.append(w.max())
                parts.append((m, w / scale[-1], np.full(len(m), k)))
        if not parts:
            return np.zeros(0), np.zeros(0)
        mz, w, spectrum = (np.concatenate(column) for column in zip(*parts))
        order = np.argsort(mz, kind = 'stable')
        mz, w, spectrum = mz[order], w[order], spectrum[order]
        limit = mz * tolerance * 1e-6
        # A peak further than the tolerance from the one before it starts a new group; between two such peaks all are one group where they are of different spectra
        # and within the tolerance of the first, else they are read one by one
        new = np.append(True, np.diff(mz) > limit[:-1])
        starts, stretch = np.flatnonzero(new), np.cumsum(new) - 1
        ends = np.append(starts[1:], len(mz))
        held = np.sort(stretch * len(spectra) + spectrum)
        apart = mz[ends - 1] - mz[starts] > limit[starts]
        apart[held[1:][held[1:] == held[:-1]] // len(spectra)] = True
        for i, end in zip(starts[apart].tolist(), ends[apart].tolist()):
            seen, first = {spectrum[i]}, i
            for j in range(i + 1, end):
                if mz[j] - mz[first] > limit[first] or spectrum[j] in seen:
                    new[j], seen, first = True, set(), j
                seen.add(spectrum[j])
        starts, group = np.flatnonzero(new), np.cumsum(new) - 1
        weight, weighted = np.bincount(group, w), np.bincount(group, mz * w)
        # (numpy sums 8 values or more in another order than one by one)
        for g in np.flatnonzero(np.bincount(group) >= 8).tolist():
            i, j = starts[g], starts[g + 1] if g + 1 < len(starts) else len(mz)
            weight[g], weighted[g] = w[i:j].sum(), (mz[i:j] * w[i:j]).sum()
        return distinct(weighted / weight, weight / len(spectra) * np.mean(scale))

    def as_arrays(peaks):
        return np.fromiter(peaks.keys(), float, len(peaks)), np.fromiter(peaks.values(), float, len(peaks))

    def distinct(mz, intensity):
        # (of several peaks at one m/z the last one, as a peak dictionary holds them)
        return (mz, intensity) if (np.diff(np.sort(mz)) > 0).all() else as_arrays(dict(zip(mz.tolist(), intensity.tolist())))

    def as_peaks(mz, intensity):
        return dict(zip(mz.tolist(), intensity.tolist()))

    # (positions in df and its columns as arrays and lists: taking rows of a frame with many columns, string ones among them, for every window was most of the time)
    codes = df.groupby([df[k].astype(str) for k in keys], sort = False, dropna = False).ngroup().to_numpy()
    mz_all, rt_all = df['m/z'].to_numpy(float), df['RT'].to_numpy(float)
    strongest = df['intensity'].fillna(-1.0).to_numpy(float) if 'intensity' in df else None
    scans = list(df['scan'])
    peaks = {col: list(df[col]) for col in ('peak_d', 'paired_peak_d', 'stepped_peak_d', 'peak_mz', 'peak_int', 'paired_peak_mz', 'paired_peak_int', 'stepped_peak_mz', 'stepped_peak_int') if col in df}
    out, rows = [], []
    for code in range(codes.max() + 1 if len(codes) else 0):
        part = np.flatnonzero(codes == code)
        part = part[np.argsort(mz_all[part], kind = 'stable')]
        ends, i = np.searchsorted(mz_all[part], mz_all[part] * (1 + ppm * 1e-6), side = 'right').tolist(), 0
        while i < len(part):
            j = ends[i]
            # (a precursor fragmented once has no consensus)
            if j - i < 2:
                i = j
                continue
            near = part[i:j][np.argsort(rt_all[part[i:j]], kind = 'stable')]
            # A precursor's spectra of one elution: consecutive retention times within gap
            for members in np.split(near, np.flatnonzero(np.diff(rt_all[near]) > gap) + 1):
                if len(members) < 2:
                    continue
                rows.append(int(members[int(np.argmax(strongest[members]))]) if strongest is not None else int(members[0]))
                row = {'m/z': float(np.nanmedian(mz_all[members])), 'RT': float(np.nanmedian(rt_all[members]))}
                if 'peak_d' in peaks:
                    row['peak_d'] = as_peaks(*averaged([as_arrays(p if isinstance(p, dict) else {}) for p in (peaks['peak_d'][k] for k in members)]))
                    for col in ('paired_peak_d', 'stepped_peak_d'):
                        if col in peaks:
                            spectra = [peaks[col][k] for k in members]
                            row[col] = as_peaks(*averaged([as_arrays(p) for p in spectra])) if all(isinstance(p, dict) and p for p in spectra) else np.nan
                else:
                    # (a frame of peak arrays: each average as arrays, in m/z order)
                    for pre in ('', 'paired_', 'stepped_'):
                        if f'{pre}peak_mz' in peaks:
                            spectra = [(peaks[f'{pre}peak_mz'][k], peaks[f'{pre}peak_int'][k]) for k in members]
                            spectra = [distinct(m, w) if isinstance(m, np.ndarray) else (np.zeros(0), np.zeros(0)) for m, w in spectra]
                            row[f'{pre}peak_mz'], row[f'{pre}peak_int'] = averaged(spectra) if not pre or all(len(m) for m, _ in spectra) else (np.nan, np.nan)
                row['consensus_scans'] = ';'.join(str(int(s)) if isinstance(s, (int, float, np.number)) and float(s).is_integer() else str(s) for s in (scans[k] for k in members) if s is not None and s == s)
                out.append(row)
            i = j
    # (each row's other columns, those of its most intense spectrum, taken from df at once)
    made = {col: [row[col] for row in out] for col in (out[0] if out else ())}
    columns = [*df.columns, 'consensus_scans']
    values = [made[col] if col in made else df[col].iloc[rows].tolist() for col in columns] if out else []
    return pd.DataFrame(list(zip(*values)), columns = columns)


# Scans written as collisional at a collision energy too low to fragment come from an activation cell added to the instrument (an Omnitrap, an ExD cell), which its
# host records as HCD or CID at the few volts or percent that carry the ions through. Electron capture leaves the charge-reduced precursor in many of them, which
# collisional activation, UV photodissociation, and electron-induced dissociation hardly make: in PXD071023 (an Omnitrap on an Exploris 480, every scan written as
# HCD at 3 V, nothing in the file naming the activation), the MS2 scans of charge 2+ holding it at 2% of the base peak or more were 41% and 74% for ECD, 13% and
# 66% for activated-ion ECD, 0.3-1.5% for EID (eight runs), and 0.4-0.9% for UVPD (fifteen), against 0.8% and 1.4% for stepped HCD at its usual energies, 0-0.3%
# for HCD at NCE 5 (MSV000091172), and 65% and 36% for an ion trap's ETD and EThcD
LOW_COLLISION_ENERGY = 5.0
ELECTRON_CAPTURE_SHARE = 0.05


def electron_capture_activation(df, ppm = 20, floor = 0.02):
    """reads a run's scans written as collisional at a collision energy too low to fragment as ECD where its charge-reduced precursors show electron capture\n
   | Arguments:
   | :-
   | df (dataframe): a run's spectra as its reader gives them (m/z, peak_d or peak_mz and peak_int, precursor_charge, activation, collision_energy, polarity)
   | ppm (float): mass tolerance of the charge-reduced precursor in ppm; default:20
   | floor (float): the share of a scan's base peak the charge-reduced precursor reaches; default:0.02\n
   | Returns:
   | :-
   | Returns df with its positive-mode scans written as HCD or CID at LOW_COLLISION_ENERGY or less read as ECD, without a collision energy as an ECD scan has none,
   | where ELECTRON_CAPTURE_SHARE of those of charge 2+ hold the charge-reduced precursor ([M+zH](z-1)+. or (z-2)+., or one hydrogen atom heavier or lighter);
   | else df as it was
   """
    if 'collision_energy' not in df or 'activation' not in df:
        return df
    positive = df['polarity'].ne('-').to_numpy() if 'polarity' in df else np.full(len(df), df.attrs.get('detected_mode') != 'negative')
    low = df['activation'].isin(['HCD', 'CID']).to_numpy() & (pd.to_numeric(df['collision_energy'], errors = 'coerce').to_numpy(dtype = float) <= LOW_COLLISION_ENERGY) & positive
    charges = pd.to_numeric(df['precursor_charge'], errors = 'coerce').fillna(0).to_numpy()
    rows = np.flatnonzero(low & (charges >= 2))
    if not len(rows):
        return df
    shifts = np.array([0.0, HYDROGEN_MASS, -HYDROGEN_MASS])
    held = 0
    for k in rows:
        if 'peak_d' in df:
            peaks = df['peak_d'].iat[k]
            mzs, ints = np.fromiter(peaks, float, len(peaks)), np.fromiter(peaks.values(), float, len(peaks))
        else:
            mzs, ints = np.asarray(df['peak_mz'].iat[k], float), np.asarray(df['peak_int'].iat[k], float)
        if not len(mzs):
            continue
        z, mass = int(charges[k]), float(df['m/z'].iat[k]) * charges[k]
        targets = np.concatenate([(mass + (z - r) * ELECTRON_MASS + shifts) / r for r in range(z - 1, max(z - 3, 0), -1)])
        near = (np.abs(mzs[:, None] - targets) <= targets * ppm * 1e-6).any(axis = 1)
        held += bool(near.any() and ints[near].max() >= floor * ints.max())
    if held < ELECTRON_CAPTURE_SHARE * len(rows):
        return df
    df['activation'] = df['activation'].where(~low, 'ECD')
    df['collision_energy'] = df['collision_energy'].where(~low, None)
    return df


def load_spectra_filepath(spectra_filepath, extract_ms1 = False, peak_arrays = False, tof_peaks = TIMS_MS2_PEAKS):
    """loads the MS2 spectra of a run file into the table wrap_inference works on\n
   | Arguments:
   | :-
   | spectra_filepath (string): a Thermo .raw file, a Waters .raw folder, a SCIEX .wiff file (its .wiff.scan beside it), a Bruker .d folder (timsTOF, Q-TOF or ion trap), an mzML, mzXML or
   |                            mgf file, a .zip of one such run (a .d or .raw folder zipped with or without the folder itself), or a .cc/.xlsx file from extract_spectra;
   |                            MALDI spectra (process_maldi_stack): a Bruker flex folder (or a .zip of one), a SCIEX .t2d file, an mzML, mzXML, or text file
   | extract_ms1 (bool): whether to also keep the survey scans (attrs['ms1']), for XIC quantification and precursor refinement; default:False
   | peak_arrays (bool): whether a Thermo .raw file or a .cc gives each spectrum's peaks as two arrays (columns peak_mz and peak_int) instead of a peak
   |                     dictionary (peak_d), for data-independent runs too large for peak dictionaries; other files keep peak_d; default:False
   | tof_peaks (int or None): the most intense centroids each MS2 spectrum of a TOF instrument keeps, as the TOF readers cut them (from a .cc written with more,
   |                          its first ones); None keeps every centroid the file holds, up to the readers' 1,000; default:TIMS_MS2_PEAKS\n
   | Returns:
   | :-
   | Returns a dataframe with one row per MS2 spectrum (reducing_mass, peak_d or with peak_arrays peak_mz and peak_int, RT, precursor_charge, intensity and the spectrum details), with the detected
   | ion mode, analyzers, acquisition (DIA for a data-independent Thermo run) and file metadata in attrs; scans written as collisional at an energy too low to
   | fragment are read as ECD where the run's charge-reduced precursors show electron capture (electron_capture_activation)
   """
    loaded = _read_spectra_file(spectra_filepath, extract_ms1 = extract_ms1, peak_arrays = peak_arrays, tof_peaks = tof_peaks)
    # A .cc, .pkl, or .xlsx holds what the loader of its time made of the run file
    if os.path.splitext(os.path.normpath(spectra_filepath))[1].lower() in ('.cc', '.pkl', '.xlsx'):
        return loaded
    return electron_capture_activation(loaded)


def _read_spectra_file(spectra_filepath, extract_ms1 = False, peak_arrays = False, tof_peaks = TIMS_MS2_PEAKS):
    """the spectra of a run file as its reader gives them (load_spectra_filepath)"""
    # A timsTOF .d is a folder, which may come with a trailing separator
    if not os.path.exists(spectra_filepath):
        raise FileNotFoundError(f"{spectra_filepath} does not exist; check the path")
    ext = os.path.splitext(os.path.normpath(spectra_filepath))[1].lower()
    if ext == ".zip":
        # A run uploaded as a zip archive: a .d or Waters .raw folder zipped with the folder (run.raw.zip holding run.raw/...) or without it (run.d.zip holding
        # analysis.tdf, ...), or a run file; it is unpacked into a temporary folder, read and deleted
        name = os.path.basename(spectra_filepath)
        with zipfile.ZipFile(spectra_filepath) as archive:
            names = [n for n in archive.namelist() if not n.endswith('/') and not n.startswith('__MACOSX/') and not os.path.basename(n).startswith('._')]
            runs = {next(('/'.join(parts[:i + 1]) for i, part in enumerate(parts) if part.lower().endswith(('.d', '.raw', '.wiff', '.mzml', '.mzxml', '.mzdata',
                                                                                                          '.mzdata.xml', '.mgf'))), None) for parts in (n.split('/') for n in names)} - {None}
            stem = os.path.splitext(name)[0]
            if not runs and {n.lower() for n in names} & {'analysis.tdf', 'analysis.tsf', 'analysis.yep', 'analysis.baf', 'acqdata/msscan.bin', '_functns.inf'}:
                runs = {stem if stem.lower().endswith(('.d', '.raw')) else stem + ('.raw' if '_functns.inf' in {n.lower() for n in names} else '.d')}
                root = next(iter(runs))
            elif not runs and any(n.split('/')[-1] == 'fid' for n in names):
                # MALDI spectra of a Bruker flex instrument, one or more folders deep, of which only the fid and acqus files are read
                names, runs, root = [n for n in names if n.split('/')[-1] in ('fid', 'acqus')], {stem}, stem
            else:
                root = None
            if len(runs) != 1:
                raise ValueError(f"{name} holds {len(runs)} runs ({', '.join(sorted(runs)[:3])}{', ...' if len(runs) > 3 else ''}); unzip it and read each run on its own."
                                 if runs else f"{name} holds no run CandyCrunch reads.")
            folder = tempfile.mkdtemp(prefix = 'candycrunch_')
            try:
                archive.extractall(os.path.join(folder, root) if root else folder, names)
                return load_spectra_filepath(os.path.join(folder, *next(iter(runs)).split('/')), extract_ms1 = extract_ms1, peak_arrays = peak_arrays,
                                             tof_peaks = tof_peaks)
            finally:
                shutil.rmtree(folder, ignore_errors = True)
                if os.path.exists(folder):
                    # a reader that raised holds its open file through the frames of its exception, which Windows will not delete until it is gone
                    import atexit
                    atexit.register(shutil.rmtree, folder, ignore_errors = True)
    if ext == ".gz":
        # A gzipped run file (run.mzML.gz, as msconvert's --gzip writes it and repositories serve it): unpacked into a temporary folder, read and deleted
        name = os.path.basename(spectra_filepath)[:-3]
        if not name.lower().endswith(('.mzml', '.mzxml', '.mzdata', '.mzdata.xml', '.mgf')):
            raise ValueError(f"{os.path.basename(spectra_filepath)} is no gzipped .mzML, .mzXML, mzData or .mgf file, the run files CandyCrunch reads gzipped")
        folder = tempfile.mkdtemp(prefix = 'candycrunch_')
        try:
            try:
                with gzip.open(spectra_filepath, 'rb') as packed, open(os.path.join(folder, name), 'wb') as unpacked:
                    shutil.copyfileobj(packed, unpacked, 1 << 24)
            except (gzip.BadGzipFile, EOFError, zlib.error) as e:
                raise ValueError(f"{os.path.basename(spectra_filepath)} is not a complete gzip file ({e}); it may have been cut short while being copied or "
                                 f"downloaded") from e
            return load_spectra_filepath(os.path.join(folder, name), extract_ms1 = extract_ms1, tof_peaks = tof_peaks)
        finally:
            shutil.rmtree(folder, ignore_errors = True)
            if os.path.exists(folder):
                import atexit
                atexit.register(shutil.rmtree, folder, ignore_errors = True)
    if ext == ".d":
        # timsTOF folders hold an analysis.tdf (an analysis.tsf without ion mobility), the ion traps (esquire, HCT, amaZon) an Analysis.yep, Bruker Q-TOF runs an
        # analysis.baf, Agilent MassHunter runs (Q-TOF) an AcqData/MSScan.bin
        if os.path.exists(os.path.join(spectra_filepath, 'Analysis.yep')):
            return process_yep_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1)
        stack = (process_masshunter_stack if os.path.exists(os.path.join(spectra_filepath, 'AcqData', 'MSScan.bin')) else process_baf_stack
                 if os.path.exists(os.path.join(spectra_filepath, 'analysis.baf')) else process_tsf_stack
                 if os.path.exists(os.path.join(spectra_filepath, 'analysis.tsf')) else process_tdf_stack)
        return stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1, tof_peaks = tof_peaks)
    if ext in (".mzml", ".mzxml"):
        try:
            if untimed_export(spectra_filepath):
                return process_maldi_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1, tof_peaks = tof_peaks)
            if ext == ".mzml":
                return process_mzML_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1, tof_peaks = tof_peaks)
            return process_mzXML_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1)
        except SyntaxError as e:
            # The XML parser's ParseError (a SyntaxError) does not say that the file is incomplete or no mzML/mzXML at all
            raise ValueError(f"{os.path.basename(spectra_filepath)} is not a complete {'mzML' if ext == '.mzml' else 'mzXML'} file ({e}); it may have been cut "
                             f"short while being copied or converted") from e
    if ext == ".wiff":
        return process_wiff_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1, tof_peaks = tof_peaks)
    # SCIEX OS also writes a run as .wiff2, an encrypted SQLite database (past its header's page size, every byte reads as random)
    if ext == ".wiff2":
        raise ValueError(f"{os.path.basename(spectra_filepath)} is a SCIEX .wiff2 file, which is encrypted; read the run's .wiff (with its .wiff.scan) where SCIEX OS "
                         f"wrote one, or convert the .wiff2 to mzML with msconvert")
    if ext == ".raw":
        # Waters MassLynx runs are .raw folders, Thermo runs .raw files
        if os.path.isdir(spectra_filepath):
            return process_waters_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1, tof_peaks = tof_peaks)
        # MALDI software also exports a spectrum as text under this name (<spectrum>_profile.raw): a file whose head is text alone is read as one
        with open(spectra_filepath, 'rb') as f:
            head = f.read(4096)
        if head.strip() and not head.translate(None, bytes(range(32, 127)) + b'\t\r\n'):
            return process_maldi_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1, tof_peaks = tof_peaks)
        return process_raw_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1, peak_arrays = peak_arrays)
    if ext in (".mzdata", ".xml"):
        # mzData, PSI's format before mzML (Agilent MassHunter's MzDataExport writes run.mzdata.xml); any other .xml is no spectra file
        with open(spectra_filepath, 'rb') as f:
            mzdata = ext == ".mzdata" or b'<mzData' in f.read(4096)
        if mzdata:
            try:
                return process_mzdata_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1, tof_peaks = tof_peaks)
            except SyntaxError as e:
                raise ValueError(f"{os.path.basename(spectra_filepath)} is not a complete mzData file ({e}); it may have been cut short while being copied or "
                                 f"downloaded") from e
    if os.path.basename(spectra_filepath) == 'fid':
        spectra_filepath = os.path.dirname(os.path.abspath(spectra_filepath))
    if ext in (".t2d", ".txt", ".xy", ".csv", ".tsv") or any('fid' in files for _, _, files in os.walk(spectra_filepath)):
        return process_maldi_stack(spectra_filepath, intensity = True, extract_ms1 = extract_ms1, tof_peaks = tof_peaks)
    if ext == ".mgf":
        rows, agilent, exports, signs, titled, timed = [], [], [], set(), [], []
        for spectrum in read_mgf(spectra_filepath):
            params = spectrum['params']
            # msconvert writes the native ID into TITLE; scanId= is Agilent MassHunter's format (PSI-MS MS:1001508), whose MS/MS instruments are Q-TOFs. MassHunter's
            # own export titles a spectrum 'run.d, MS/MS of 548.2237 2+ at 9.48 mins' (0 for an unknown charge), with the sign its CHARGE does not have
            exported = re.search(r'\.d, MS/MS of [\d.]+ (?:0|\d+([+-])) at ', str(params.get('title', '')))
            exports.append(exported is not None)
            agilent.append('NativeID:"scanId=' in str(params.get('title', '')))
            if params.get('charge') and (exported is None or exported[1]):
                signs.add(exported[1] if exported else params.get('polarity'))
            # Like MS1 scans of mzML files, spectra without a precursor m/z (no or an empty PEPMASS) are not predicted
            if not len(spectrum['m/z array']) or params.get('pepmass', (None,))[0] is None or str(params.get('mslevel', '2')).strip() not in ('2', ''):
                continue
            timed.append('rtinseconds' in params)
            titled.append(params.get('rt_from_title', False))
            # Same conventions as process_mzML_stack: top 1000 peaks sorted by intensity, charge 1 treated as undetermined; so is CHARGE=0, which some
            # writers use for an unknown charge and which as a known charge left no candidate composition for any spectrum
            charge = (abs(int(params['charge'][0])) or None) if params.get('charge') and len(params['charge']) == 1 else None
            peak_d = dict(sorted(zip(spectrum['m/z array'].tolist(), spectrum['intensity array'].tolist()), key = lambda x: x[1], reverse = True)[:1000])
            # without SCANS, a TPP-style TITLE (run.scan.scan.charge, as Sequest Sorcerer, TPP and msconvert write it, msconvert with an empty charge where it has none)
            # gives the scan, and the run of a merged MGF
            tpp = None if params.get('scans') is not None else re.match(r'^(.+?)\.(\d+)\.\d+\.\d*(?:\s|$)', str(params.get('title', '')))
            rows.append([float(params['pepmass'][0]), peak_d, float(params['rtinseconds']) / 60 if timed[-1] else 0.0,
                         charge if charge != 1 else None, params['pepmass'][1] if params['pepmass'][1] is not None else np.nan,
                         int(tpp[2]) if tpp else int(params['scans']) if str(params.get('scans')).isdigit() else params.get('scans'), None, tpp[1] if tpp else None])
        df_out = pd.DataFrame(rows, columns = ['m/z', 'peak_d', 'RT', 'precursor_charge', 'intensity', 'scan', 'activation', 'source_run'])
        # an MGF that merges several runs (fractions searched as one sample) keeps which run each spectrum came from, as their retention times overlap
        if df_out['source_run'].nunique() < 2:
            df_out = df_out.drop(columns = 'source_run')
        if any(timed) and not all(timed):
            raise ValueError(f"{timed.count(False)} of the {len(timed)} MGF spectra of {os.path.basename(spectra_filepath)} have no retention time (RTINSECONDS, "
                             f"RTINMINUTES, or a time in minutes in their TITLE) while the others have one; export the spectra with their retention times")
        # Spectra without retention times (a direct infusion, a single spectrum), or with a time that every title repeats, which is part of a name (e.g.,
        # a '5 min gradient' run), are one time point: wrap_inference processes them as a direct infusion
        if not any(timed) or (len(df_out) > 1 and all(titled) and df_out['RT'].nunique() == 1):
            df_out['RT'] = 0.0
            df_out.attrs['no_rt'] = True
        # An mgf names no analyzer; Agilent Q-TOF precursors and fragments are accurate to a few ppm (MS1 'tof', MS2 'other', as for timsTOF). Its precursor
        # intensities are the survey abundance when DDA triggered, not a trace (Spearman 0.15/0.18 with MassHunter feature heights in GPST000570, spectrum
        # counts 0.70/0.56), so they are dropped, as no valley or apex can be read from them
        if agilent and all(agilent):
            df_out.attrs.update(detected_trap = 'other', detected_ms1_trap = 'tof')
            df_out['intensity'] = np.nan
        else:
            # (MassHunter's own export holds the m/z of its targets, which are up to 15 ppm off where they come from a list)
            if exports and all(exports):
                df_out.attrs['detected_trap'] = 'other'
            # Of the others, how close an ion's re-triggers lie tells whether the precursor m/z are accurate: of the neighbors in m/z within a minute and 100 ppm
            # of each other, a median of 99% lay within 10 ppm in runs with orbitrap survey scans, and of 51% (at most 87%) in runs with ion-trap ones
            order = np.argsort(df_out['m/z'].values, kind = 'stable')
            mzs, rts = df_out['m/z'].values[order], df_out['RT'].values[order]
            apart = (np.diff(mzs) / mzs[1:] * 1e6)[np.abs(np.diff(rts)) <= 1]
            apart = apart[(apart > 0) & (apart <= 100)]
            if len(apart) >= 100 and np.mean(apart <= 10) >= 0.9:
                df_out.attrs['detected_ms1_trap'] = 'tof'
        # Charges all written with one sign (2+, 2-) tell the ion mode, as the instrument's own files do; without it a positive-mode mgf run with the
        # default negative mode gave an empty table without a word
        if len(signs) == 1 and None not in signs:
            df_out.attrs['detected_mode'] = 'positive' if signs == {'+'} else 'negative'
        return df_out
    if ext == ".cc":
        # extract_spectra's binary file: numpy arrays stored as byte planes, numbers that are not peaks as loaded, a JSON header with the rest
        with np.load(spectra_filepath) as f:
            meta = json.loads(f['meta'].tobytes())
            arrays = {k: np.ascontiguousarray(f[k].T).view(meta['dtypes'][k]).ravel() for k in f.files if k != 'meta'}
        # A .cc holds what the loader of its time made of the raw file (refined precursors, centroids, charge states, dropped isotope triggers), so later loader
        # changes only reach it by extracting the raw file again
        if meta.get('loader') != SPECTRA_LOADER:
            print(f"WARNING: {os.path.basename(spectra_filepath)} was written by another version of CandyCrunch's spectra loader; extract it again from its raw file "
                  f"({meta.get('source')}) to get the current precursor refinement, centroiding, and charge states.")
        dicts = lambda n, mzs, ints: [dict(zip(m.tolist(), i.tolist())) for _, m, i in zip(n, np.split(mzs.astype(float), np.cumsum(n)[:-1]), np.split(ints.astype(float), np.cumsum(n)[:-1]))]
        if peak_arrays:
            ends = np.cumsum(arrays['peak_n'])[:-1]
            # (split at no end, the peaks of a .cc without spectra would still be one array)
            spectra = {'peak_mz': np.split(arrays['peak_mz'], ends)[:len(arrays['peak_n'])], 'peak_int': np.split(arrays['peak_int'], ends)[:len(arrays['peak_n'])]}
        else:
            spectra = {'peak_d': dicts(arrays['peak_n'], arrays['peak_mz'], arrays['peak_int'])}
        if 'ms3_n' in arrays:
            ms3 = list(zip(arrays['ms3_precursor'].tolist(), dicts(arrays['ms3_peak_n'], arrays['ms3_peak_mz'], arrays['ms3_peak_int'])))
            ends = np.cumsum(arrays['ms3_n']).tolist()
            spectra['ms3'] = [ms3[start:end] for start, end in zip([0] + ends[:-1], ends)]
        loaded_file = pd.DataFrame({c: spectra[c] if c in spectra else arrays[f'col{i}'] if f'col{i}' in arrays else meta['json_columns'][c]
                                    for i, col in enumerate(meta['columns']) for c in (('peak_mz', 'peak_int') if col == 'peak_d' and peak_arrays else (col,))})
        loaded_file.attrs.update(meta['attrs'])
        # A .cc records the cut its TOF reader made (attrs tof_peaks; none before, nor from mzXML, whose TOF spectra were never cut); one holding more of a TOF
        # spectrum's centroids than asked gives its first ones, which are the reader's cut, as TOF readers keep them most intense first
        held = loaded_file.attrs.get('tof_peaks', tof_peaks)
        if tof_peaks is not None and (held is None or held > tof_peaks):
            rows = np.flatnonzero(loaded_file['analyzer'].eq('tof').to_numpy())
            for col in (('peak_mz', 'peak_int') if peak_arrays else ('peak_d',)):
                values = loaded_file[col].to_numpy().copy()
                for k in rows:
                    values[k] = values[k][:tof_peaks] if peak_arrays else dict(zip(list(values[k])[:tof_peaks], list(values[k].values())[:tof_peaks]))
                loaded_file[col] = values
            loaded_file.attrs['tof_peaks'] = tof_peaks
        if extract_ms1 and 'ms1_rt' in arrays:
            loaded_file.attrs['ms1'] = (arrays['ms1_rt'], arrays['ms1_mz'], arrays['ms1_int'], np.concatenate([[0], np.cumsum(arrays['ms1_n'], dtype = np.int64)]))
        return loaded_file
    if ext == ".pkl":
        loaded_file = pd.read_pickle(spectra_filepath)
        return loaded_file
    if ext == ".xlsx":
        try:
            loaded_file = pd.read_excel(spectra_filepath)
        except (ValueError, zipfile.BadZipFile) as e:
            # pandas only says that it cannot tell the format (an empty or cut-short file, or another format renamed .xlsx)
            raise ValueError(f"{os.path.basename(spectra_filepath)} is not a readable .xlsx file ({e}); it may be empty, cut short, or another format "
                             f"renamed to .xlsx") from e
        if 'peak_d' not in loaded_file.columns:
            raise ValueError(f"{os.path.basename(spectra_filepath)} has no peak_d column; CandyCrunch reads .xlsx files of spectra made by extract_spectra, not "
                             f"result tables or other spreadsheets")
        # Every spectrum needs its precursor m/z and retention time (extract_spectra writes them as m/z and RT)
        if missing := [c for c in ('m/z', 'RT') if c not in loaded_file.columns and not (c == 'm/z' and 'reducing_mass' in loaded_file.columns)]:
            raise ValueError(f"{os.path.basename(spectra_filepath)} has no {' or '.join(missing)} column; spectra need their precursor m/z (column m/z) and "
                             f"retention time in minutes (column RT), as extract_spectra writes them")

        def parse_peak_dict(value):

            def convert_dict(d):
                converted = {}
                for k, v in d.items():
                    try:
                        key = float(k)
                        val = float(v)
                    except (TypeError, ValueError):
                        continue
                    converted[key] = val
                return converted if converted else None

            if isinstance(value, dict):
                return convert_dict(value)
            if isinstance(value, str):
                text = value.strip()
                if not text:
                    return None
                if 'np.float64' in text:
                    text = re.sub(r'np\.float64\(([^)]+)\)', r'\1', text)
                # A plain {m/z: intensity, ...} (as extract_spectra writes it) is split and read with float, which reads numbers as literal_eval does but
                # ~4x faster; anything else, or anything float rejects, goes through literal_eval
                if text[0] == '{' and text[-1] == '}' and set('0123456789.eE+-:, {}').issuperset(text):
                    try:
                        return dict(map(float, kv.split(':')) for kv in text[1:-1].split(','))
                    except ValueError:
                        pass
                try:
                    parsed = ast.literal_eval(text)
                except (SyntaxError, ValueError):
                    return None
                if isinstance(parsed, dict):
                    return convert_dict(parsed)
            return None

        loaded_file['peak_d'] = loaded_file['peak_d'].apply(parse_peak_dict)
        loaded_file = loaded_file[loaded_file['peak_d'].notnull()].reset_index(drop = True)
        # MS3 spectra written by extract_spectra, as a list of (MS3 precursor m/z, peak dictionary) per MS2 spectrum
        if 'ms3' in loaded_file.columns:
            loaded_file['ms3'] = [ast.literal_eval(x) if isinstance(x, str) else [] for x in loaded_file['ms3']]
        # Files written by extract_spectra carry the ion mode and the MS2 and survey scan analyzers detected from their raw file
        for k in ('mode', 'trap', 'ms1_trap'):
            if k in loaded_file.columns:
                detected = loaded_file.pop(k).dropna()
                loaded_file.attrs[f'detected_{k}'] = detected.iloc[0] if len(detected) else None
        return loaded_file
    raise ValueError(f"{os.path.basename(os.path.normpath(spectra_filepath))} is not a file type CandyCrunch reads (Thermo .raw file, Waters .raw folder, SCIEX .wiff, Bruker or Agilent MassHunter .d folder, "
                     f".mzML, .mzXML, mzData, .mgf, a MALDI spectrum as a Bruker flex folder, .t2d, or text file, a .zip of one of these, or .cc/.xlsx made by extract_spectra)")


# Hash of the code that turns spectra files into spectra (the readers in utils.py and the loader functions above), taken at import, before the app or
# the test harness wrap any of them; .cc files carry it, so that one written by another loader version can be told apart (None without readable source)
try:
    SPECTRA_LOADER = hashlib.sha1(''.join([inspect.getsource(inspect.getmodule(read_mzml))] + [inspect.getsource(f) for f in (
        refine_precursor_mz, refine_tof_precursors, process_mzML_stack, process_mzXML_stack, process_raw_stack, process_tdf_stack, process_yep_stack,
        process_masshunter_stack, process_baf_stack, process_tsf_stack, process_waters_stack, process_wiff_stack,
        process_mzdata_stack, process_maldi_stack, load_spectra_filepath, _read_spectra_file, electron_capture_activation)]).encode()).hexdigest()[:12]
except (OSError, TypeError):
    SPECTRA_LOADER = None
# Minutes around a peak that extract_spectra(region = ...) keeps, for misprediction reports: tails and neighboring isomers of PGC peaks lie within it
REGION_RT = 3.0


def extract_spectra(spectra_filepath, output_filepath = None, file_format = 'xlsx', region = None):
    """extracts the MS/MS spectra of a .raw/.wiff/.d/.mzML/.mzXML/.mgf file into a lightweight .xlsx or .cc file that wrap_inference reads directly\n
   | Arguments:
   | :-
   | spectra_filepath (string): absolute filepath ending in ".raw" (Thermo file or Waters folder), ".wiff" (SCIEX, with its .wiff.scan), ".d" (Bruker timsTOF, Q-TOF or ion trap, or Agilent MassHunter folder), ".mzML", ".mzXML", ".mzdata"/".mzdata.xml" (mzData), ".mgf", or ".zip" (one zipped run)
   | output_filepath (string): .xlsx or .cc filepath to write; default:None (spectra_filepath with the extension of file_format; run.d.zip gives run.cc)
   | file_format (string): 'xlsx' (opens in Excel; MS2 and MS3 spectra) or 'cc' (compact binary file that also keeps the survey scans, so predictions
   |                       from it are quantified by XIC areas, as from the original file); an output_filepath ending in .cc writes 'cc'; default:'xlsx'
   | region (tuple): (m/z, signed charge, RT) of a peak, to keep only its surroundings: the survey scans within REGION_RT min of RT and the MS2 (with
   |                 their MS3) spectra there of the same neutral mass at any charge up to 4, within 1.5 Da (isotope picks included); a .cc then also
   |                 records the peak, how many MS2 spectra the whole run has and its last MS2 RT, and names the source only by its file type; default:None\n
   | Returns:
   | :-
   | Returns the filepath of the written file; precursor m/z values are already refined from MS1 and isotope-triggered repeat spectra removed (a
   | data-independent Thermo run keeps its window centers, every scan and every peak),
   | MS3 spectra are kept (column ms3), and MS1 only in a .cc, so predictions from an .xlsx are quantified by precursor intensity instead of XIC areas
   """
    if file_format not in ('xlsx', 'cc'):
        raise ValueError(f"Unknown file_format {file_format!r}; use 'xlsx' or 'cc'.")
    cc = os.fspath(output_filepath or '.' + file_format).lower().endswith('.cc')
    stem = re.sub(r'(?i)(\.(d|raw|wiff|mzml|mzxml|mzdata\.xml|mzdata|mgf)\.(zip|gz)|\.mzdata\.xml)$', '', os.path.normpath(spectra_filepath))
    # (a MALDI folder's name has no extension: 'patient 1.5')
    stem = os.path.splitext(stem)[0] if stem == os.path.normpath(spectra_filepath) and not (os.path.isdir(stem) and not stem.lower().endswith(('.d', '.raw'))) else stem
    # A whole run goes into a .cc from peak arrays, which a data-independent run needs (its peak dictionaries would take ~15 GB) and which give the file the
    # dictionaries would
    # (a .cc keeps every centroid of a TOF spectrum, up to 1,000, which the loader cuts to the tof_peaks asked when the file is read; an .xlsx holds the default's)
    df = load_spectra_filepath(spectra_filepath, extract_ms1 = cc, peak_arrays = cc and region is None, tof_peaks = None if cc else TIMS_MS2_PEAKS)
    if df.empty and not (cc and df.attrs.get('ms1') is not None and len(df.attrs['ms1'][0])):
        # An empty .xlsx would only fail later as a run without glycan peaks; a .cc still holds the survey scans of a run without MS2, such as a wash
        raise ValueError(f"{os.path.basename(os.path.normpath(spectra_filepath))} has no MS2 spectra with a precursor m/z, so there is nothing to extract (full-MS "
                         f"profiling runs hold survey scans only, MSn files of direct infusion often only MS3 and higher stages; some conversions keep only the "
                         f"MS1 scans; data-independent acquisition such as Waters MSE has no precursors)")
    region_meta = None
    if region is not None:
        # The surroundings of one peak, as a misprediction report sends them: its ion at every charge state, in the survey scans and in the MS2/MS3 spectra
        mz, charge, rt = region
        z, sign = abs(int(charge)) or 1, -1 if charge < 0 else 1
        neutral, attrs = z * mz - sign * z * PROTON_MASS, df.attrs
        region_meta = {'mz': float(mz), 'charge': int(charge), 'rt': float(rt), 'rt_window': REGION_RT, 'run_ms2': len(df), 'run_rt_max': float(df['RT'].max())}
        keep = (np.abs(df['RT'].to_numpy(float) - rt) <= REGION_RT) & np.any(
            [np.abs(df['m/z'].to_numpy(float) - (neutral + sign * c * PROTON_MASS) / c) <= 1.5 / c for c in range(1, 5)], axis = 0)
        df = df[keep].reset_index(drop = True)
        df.attrs = attrs
        if attrs.get('ms1') is not None:
            rts, mzs, ints, offsets = attrs['ms1']
            lo, hi = np.searchsorted(rts, rt - REGION_RT, side = 'left'), np.searchsorted(rts, rt + REGION_RT, side = 'right')
            df.attrs['ms1'] = (rts[lo:hi], mzs[offsets[lo]:offsets[hi]], ints[offsets[lo]:offsets[hi]], offsets[lo:hi + 1] - offsets[lo])
    if cc:
        output_filepath = output_filepath or stem + '.cc'
        # A .cc is a zip of numpy arrays (np.load reads it), each stored as its byte planes (all first bytes, then all second bytes, ...), which deflate packs
        # far better than interleaved numbers. Everything is kept exactly as loaded (MS2/MS3 peaks as float32 where that is exact), as rounding MS2 m/z to
        # 0.1 mDa or intensities to 0.02% already changed rows and F1 by up to 0.01; only survey scan intensities are rounded to 12 significant bits (0.02%),
        # which left every prediction identical and moved abundances by < 0.001%. Columns that are not numbers (scan IDs that are text, activation) and the
        # detected ion mode and analyzers travel in a JSON header
        exact32 = lambda x: x.astype(np.float32) if np.array_equal(x.astype(np.float32), x) else x
        # Peaks loaded as arrays (peak_mz, peak_int) take peak_d's place among the columns, so the file is the one their peak dictionaries would give
        columns = [{'peak_mz': 'peak_d'}.get(c, c) for c in df.columns if c != 'peak_int']
        meta = {'format': 'CandyCrunch spectra', 'version': 1, 'source': os.path.basename(os.path.normpath(spectra_filepath)), 'loader': SPECTRA_LOADER, 'columns': columns,
                'attrs': {k: v for k, v in df.attrs.items() if k != 'ms1'}, 'json_columns': {c: df[c].tolist() for c in columns if c not in ('peak_d', 'ms3') and
                                                                                             not pd.api.types.is_numeric_dtype(df[c])}}
        if region_meta:
            meta.update(region = region_meta, source = 'run' + os.path.splitext(os.path.normpath(spectra_filepath))[1].lower())
        else:
            # The source's size and SHA-1 (a folder's: of its files' names and sizes), which tie the .cc to the file it was extracted from
            source = os.path.normpath(spectra_filepath)
            if os.path.isdir(source):
                files = sorted((os.path.relpath(os.path.join(d, f), source), os.path.getsize(os.path.join(d, f))) for d, _, names in os.walk(source) for f in names)
                meta.update(source_size = sum(n for _, n in files), source_sha1 = hashlib.sha1(json.dumps(files).encode()).hexdigest())
            else:
                digest = hashlib.sha1()
                with open(source, 'rb') as f:
                    for chunk in iter(lambda: f.read(1 << 24), b''):
                        digest.update(chunk)
                meta.update(source_size = os.path.getsize(source), source_sha1 = digest.hexdigest())
        arrays = {f'col{i}': df[c].to_numpy() for i, c in enumerate(columns) if c not in ('peak_d', 'ms3') and c not in meta['json_columns']}
        if 'peak_d' in df.columns:
            spectra = [('', df['peak_d'])]
        else:
            n = np.fromiter((len(m) for m in df['peak_mz']), dtype = np.int64, count = len(df))
            empty = np.zeros(0, np.float32)
            arrays.update(peak_n = n.astype(np.uint32), peak_mz = exact32(np.concatenate([empty, *df['peak_mz']])), peak_int = exact32(np.concatenate([empty, *df['peak_int']])))
            spectra = []
        spectra += [('ms3_', [d for x in df['ms3'] for _, d in x])] if 'ms3' in columns else []
        for prefix, dicts in spectra:
            # one pass over the peak dictionaries into flat arrays: half the time of an array per spectrum joined at the end, without holding a copy of every peak list
            n = np.fromiter((len(d) for d in dicts), dtype = np.int64, count = len(dicts))
            mzs = np.fromiter((m for d in dicts for m in d), dtype = float, count = int(n.sum()))
            ints = np.fromiter((i for d in dicts for i in d.values()), dtype = float, count = int(n.sum()))
            arrays.update({f'{prefix}peak_n': n.astype(np.uint32), f'{prefix}peak_mz': exact32(mzs), f'{prefix}peak_int': exact32(ints)})
        if 'ms3' in columns:
            arrays.update(ms3_n = np.array([len(x) for x in df['ms3']], dtype = np.uint32), ms3_precursor = np.array([p for x in df['ms3'] for p, _ in x], dtype = float))
        if df.attrs.get('ms1') is not None and len(df.attrs['ms1'][0]):
            rts, mzs, ints, offsets = df.attrs['ms1']
            # Survey scans past the last MS2 and REGION_RT cannot quantify any peak (a run without MS2 keeps them all)
            if len(df) and not region_meta:
                keep = np.searchsorted(rts, df['RT'].max() + REGION_RT, side = 'right')
                rts, mzs, ints, offsets = rts[:keep], mzs[:offsets[keep]], ints[:offsets[keep]], offsets[:keep + 1]
            arrays.update(ms1_rt = np.asarray(rts, dtype = float), ms1_mz = mzs, ms1_int = ((np.asarray(ints, dtype = np.float32).view(np.uint32) + np.uint32(0x400)) & np.uint32(0xFFFFF800)).view(np.float32),
                          ms1_n = np.diff(offsets).astype(np.uint32))
        meta['dtypes'] = {k: v.dtype.str for k, v in arrays.items()}
        with open(output_filepath, 'wb') as f:
            np.savez_compressed(f, meta = np.frombuffer(json.dumps(meta, default = lambda x: x.item()).encode(), dtype = np.uint8),
                                **{k: np.ascontiguousarray(np.ascontiguousarray(v).view(np.uint8).reshape(-1, v.dtype.itemsize).T) for k, v in arrays.items()})
        return output_filepath
    # Rounding keeps the file small and every peak dictionary below Excel's 32,767-character cell limit; 4 decimals and 4 significant
    # digits sit far below the binning and fragment-annotation tolerances
    df['peak_d'] = [str({round(float(mz), 4): float(f'{i:.4g}') for mz, i in d.items()}) for d in df['peak_d']]
    if 'ms3' in df.columns:
        df['ms3'] = [str([(round(p, 4), {round(float(mz), 4): float(f'{i:.4g}') for mz, i in d.items()}) for p, d in x]) for x in df['ms3']]
    # Ion mode and analyzers detected from the raw file would not survive the export, so they travel as columns that load_spectra_filepath
    # turns back into the attrs wrap_inference checks
    for k in ('mode', 'trap', 'ms1_trap'):
        df[k] = df.attrs.get(f'detected_{k}')
    output_filepath = output_filepath or stem + '.xlsx'
    write_excel(df, output_filepath)
    return output_filepath


def one_ms1_peak(ms1, mz, rt_a, rt_b, ions = None):
    """whether two retention times lie on one MS1 peak of an ion: from either its trace (3-scan mean of ion_trace) climbs to a maximum, and no valley below 0.7 of the
    lower maximum lies between the two (as condense_dataframe merges maxima). Isomers 0.3-0.7 min apart on C18, each fragmented at one charge only, had become one
    row; read only between the rows, the trace showed no valley either where one row stood at the foot of the other's peak (isomers 0.3-0.5 min apart on PGC, each
    at one charge: a z = 1 row on its own maximum joined a z = 2 row where the z = 1 trace was a twentieth of that maximum)\n
    | Arguments:
    | :-
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | mz (float): m/z of the ion
    | rt_a, rt_b (float): the two retention times
    | ions (list): (m/z, charge) of ions whose summed traces of M to M+3 are read in place of the trace of mz, where a valley also has to lie 6 noise sigmas (the
    |              trace's robust scan-to-scan scatter) below the lower maximum to part two peaks; default:None\n
    | Returns:
    | :-
    | Returns True if both lie on one peak, or if fewer than 5 survey scans cover them
    """
    a, b = sorted((rt_a, rt_b))
    half = (b - a) / 2 + 0.5
    trace = ion_trace(ms1, mz, (a + b) / 2, half_width = half) if ions is None else sum(
        ion_trace(ms1, m + k * ISOTOPE_SPACING / z, (a + b) / 2, half_width = half) for m, z in ions for k in range(4))
    if len(trace) < 5:
        return True
    s = np.convolve(np.pad(trace, 1, mode = 'edge'), np.ones(3) / 3, mode = 'valid')
    t = ms1[0][np.searchsorted(ms1[0], (a + b) / 2 - half):][:len(s)]
    tops = []
    for r in (a, b):
        k = int(np.argmin(np.abs(t - r)))
        while 0 < k < len(s) - 1 and max(s[k - 1], s[k + 1]) > s[k]:
            k += 1 if s[k + 1] > s[k - 1] else -1
        tops.append(k)
    p, q = sorted(tops)
    if ions is None:
        return s[p:q + 1].min() >= 0.7 * min(s[p], s[q])
    # ... and, on summed envelopes, only a dip deeper than the trace's noise: a permethylated glycan's z = 1-3 envelopes near the detection limit jump by a
    # fifth of their maximum from scan to scan, and its charge states dipped 2-5 noise sigmas between rows on one peak, while isomers dip tens of them
    sigma = np.median(np.abs(np.diff(trace))) * 1.4826 / np.sqrt(6)
    return s[p:q + 1].min() >= 0.7 * min(s[p], s[q]) or min(s[p], s[q]) - s[p:q + 1].min() < 6 * sigma


def combine_charge_states(df_out, ms1 = None, envelope = False):
    """looks for several charges at the same RT with the same top prediction composition and combines their relative abundances\n
    | Arguments:
    | :-
    | df_out (dataframe): prediction dataframe generated within wrap_inference
    | ms1 (tuple): flat MS1 data from process_mzML_stack; if given (survey scans that resolve isomers), two charge states only join on one MS1 peak; default:None
    | envelope (bool): whether that peak is read on the summed isotope envelopes of both rows' ions instead of the lower charge's monoisotopic trace; default:False\n
    | Returns:
    | :-
    | Returns prediction dataframe where one row per co-eluting charge-state group (a reported structure, then the most abundant) carries the sum of abundances
    """
    # Charge states are grouped by the composition of their top prediction, as the isomer chosen from a z = 1 and a z = 2 spectrum of one glycan can differ
    mzs, df_out = df_out.index, df_out.reset_index(drop = True)
    df_out['top_pred'] = [stringify_dict(get_comp(k[0][0])) if len(k) > 0 else np.nan for k in df_out.predictions]
    repeated_top_pred = df_out['top_pred'].value_counts()
    repeated_top_pred = repeated_top_pred[repeated_top_pred > 1].index.tolist()
    filtered_top_pred = []
    for pred in repeated_top_pred:
        charge_values = df_out[df_out['top_pred'] == pred]['charge']
        if abs(charge_values.max() - charge_values.min()) >= 1:
            filtered_top_pred.append(pred)
    df_filtered = df_out[df_out['top_pred'].isin(filtered_top_pred)].copy()
    for pred in filtered_top_pred:
        pred_rows = df_filtered[df_filtered['top_pred'] == pred]
        charge = pred_rows['charge'].abs()
        # Every lowest-charge row and the higher charge states of this glycan that co-elute with it are one species, reported by its best-supported
        # ion (a reported structure, then the most abundant), as the lowest charge alone let a weak row (e.g. imputed with this structure, without a
        # top1_pred) stand for a reported one, and a z = 1 row cannot match a peak curated at its z = 2 m/z while a z = 2 row matches both; of those a
        # (de)protonated ion before an adduct one, which finalise_predictions drops later unless a (de)protonated row of its composition co-elutes (a Man5
        # [M+H]+ taken by its stronger [M+2Na]2+ went with it)
        # A glycan's charge states co-elute, one ion per charge: each higher-charge row joins the lowest-charge row nearest in RT (within 1 min) that has no
        # row of its charge yet, nearest pairs first. Taking every higher-charge row within 1 min joined isomers that elute apart at that charge (three
        # Hex5HexNAc4 [M+2H]2+ peaks 0.5 min apart became one row with a co-eluting [M+H]+)
        partner_of = {}
        # With survey scans that resolve isomers, a glycan's charge states co-elute on one MS1 peak of the lower charge's ion (one_ms1_peak). The two ions
        # are one molecule, so with envelope the peak is read on the sum of both ions' M to M+3: the monoisotopic peak of a 4-5 kDa permethylated glycan at
        # z = 3-4 is a third of its M+1 and its centroids drop out of half the survey scans, whose 3-scan mean then dipped below 0.7 on one peak
        one_peak = lambda i, j: ms1 is None or not len(ms1[0]) or one_ms1_peak(ms1, mzs[i], pred_rows.at[i, 'RT'], pred_rows.at[j, 'RT'],
                                                                               ions = [(mzs[k], abs(pred_rows.at[k, 'charge'])) for k in (i, j)] if envelope else None)
        # ... and pairs of one ion form first: a glycan's (de)protonated ions and its adduct ions ([M+K+H]2+, [M+K+2H]3+) co-elute at every charge, and
        # a (de)protonated [M+3H]3+ joined the [M+H+K]2+ beside its [M+2H]2+, which then took the [M+K+2H]3+, so its two (de)protonated rows stayed apart
        form = {k: a if isinstance(a, str) else '' for k, a in (pred_rows['adduct'].items() if 'adduct' in pred_rows.columns else ((k, '') for k in pred_rows.index))}
        # A row of another reducing end (re_offset: a glycosylamine of a PA glycan, an unreduced glycan of an alditol) is another molecule, whose charge states
        # are its own: without accurate survey scans, a row of the run's end read on such a side product's M+2 sits at its MS1 maximum, and its [M+3H]3+
        # joined that row rather than its own [M+2H]2+, which left the row more spectra than the side product's readings and so a false row of its own
        end = pred_rows['re_offset'].to_dict() if 're_offset' in pred_rows.columns else dict.fromkeys(pred_rows.index, 0.0)
        # Rows a lower charge left without a partner then pair among themselves, the next charge up as the lowest: a z = 1 row on the main isomer's peak
        # had made every z = 2 and z = 3 row of the glycan a higher charge, so the minor isomers' [M-2H]2- and [M-3H]3- rows on one peak stayed two rows
        for low in sorted(set(charge))[:-1]:
            lows, highs = [i for i in pred_rows.index[charge == low] if i not in partner_of], pred_rows.index[charge > low]
            for _, d, i, j in sorted((form[i] != form[j], abs(pred_rows.at[j, 'RT'] - pred_rows.at[i, 'RT']), i, j) for i in lows for j in highs):
                if d < 1 and end[i] == end[j] and j not in partner_of and all(abs(pred_rows.at[k, 'charge']) != abs(pred_rows.at[j, 'charge']) for k, m in partner_of.items() if m == i) and one_peak(i, j):
                    partner_of[j] = i
        for idx in sorted(set(partner_of.values())):
            group = pred_rows.loc[[idx] + [j for j in pred_rows.index if partner_of.get(j) == idx]]
            rep = group.assign(_weak = group['top1_pred'].isna(), _adduct = group['adduct'].apply(lambda a: isinstance(a, str)) if 'adduct' in group.columns else False).sort_values(
                ['_weak', '_adduct', 'rel_abundance'], ascending = [True, True, False], kind = 'stable').index[0]
            df_filtered.at[rep, 'rel_abundance'] = group['rel_abundance'].sum()
            df_filtered.at[rep, 'num_spectra'] = group['num_spectra'].sum()
            if 'xic' in df_filtered.columns:
                df_filtered.at[rep, 'xic'] = sum(group['xic'], [])
            if 'scans' in df_filtered.columns:
                df_filtered.at[rep, 'scans'] = sum(group['scans'], [])
            df_filtered = df_filtered.drop(group.index.drop(rep))
    out = pd.concat([df_out[~df_out['top_pred'].isin(filtered_top_pred)], df_filtered]).drop(['top_pred'], axis = 1)
    out.index = mzs[out.index.values]
    return out.sort_index(kind = 'stable')


def combine_adduct_species(df_out, rt_diff = 1.0, mode = 'negative', isomers_apart = False):
    """combines abundances when the same glycan appears as different adduct forms (e.g., [M-H]⁻ and [M+Acetate]⁻)\n
    | Arguments:
    | :-
    | df_out (dataframe): prediction dataframe generated within wrap_inference
    | rt_diff (float): retention time tolerance (in minutes) for considering two rows the same species; default:1.0
    | mode (string): mass spectrometry mode, either 'negative' or 'positive'; default:'negative'
    | isomers_apart (bool): whether the rows' clusters are peaks of their precursor's MS1 trace (accurate survey scans), so that two (de)protonated
    |                       rows of different charge that combine_charge_states left apart are ions of different isomers and stay; default:False\n
    | Returns:
    | :-
    | Returns prediction dataframe with adduct abundances consolidated into the primary ion form
    """
    # In negative mode ion forms are grouped by the composition of their top prediction, as charge states are in combine_charge_states: the isomer chosen
    # from an anion adduct's spectrum can differ from the one of its (de)protonated ion, which then left the adduct as a species of its own (positive-mode
    # metal adducts are folded by composition in finalise_predictions, after the permethylated NH4+ check, which compares the rows' own abundances)
    df_out['top_pred'] = [(stringify_dict(get_comp(k[0][0])) if mode == 'negative' else k[0][0]) if len(k) > 0 else np.nan for k in df_out.predictions]
    repeated = df_out['top_pred'].value_counts()
    repeated = repeated[repeated > 1].index.tolist()
    # Rows by position, as two rows can share an m/z label, on which .at returns both
    mzs, df_out = df_out.index, df_out.reset_index(drop = True)
    # Only act when multiple rows share a prediction but differ in m/z (i.e., different ionization forms)
    rows_to_drop = []
    # The (de)protonated ion reports the species when it was observed, as it is the m/z every other tool lists, else the stronger signal
    plain = dict(zip(df_out.index, ~df_out['adduct'].apply(lambda a: isinstance(a, str)))) if 'adduct' in df_out.columns else defaultdict(lambda: True)
    # An anion adduct row counts for the (de)protonated row of its composition nearest in RT (within rt_diff), also if the model named no structure for it,
    # else for that of its exact isobar: formate and bicarbonate differ by an O, as Hex and dHex and as Neu5Gc and Neu5Ac do, so a bicarbonate adduct of a
    # fucosylated glycan whose spectrum the model did not name reads as the formate adduct of the composition with a Hex for its Fuc, and was dropped. The
    # nearest row, as below the first row in RT took the adduct ions of an isomer eluting up to rt_diff later; added once the (de)protonated ions are folded,
    # which compare their own signal
    nearest = {}
    if mode == 'negative' and 'adduct' in df_out.columns:
        swaps = {'Formate': ({'Hex': -1, 'dHex': 1}, {'Neu5Gc': -1, 'Neu5Ac': 1}), 'HCO3-': ({'Hex': 1, 'dHex': -1}, {'Neu5Gc': 1, 'Neu5Ac': -1})}
        rts = df_out['RT'].values
        plain_rows = defaultdict(list)
        for i, key in enumerate(df_out['top_pred']):
            if plain[i] and isinstance(key, str):
                plain_rows[key].append(i)
        for i, (a, c, preds) in enumerate(zip(df_out['adduct'], df_out['composition'], df_out['predictions'])):
            c = get_comp(preds[0][0]) if len(preds) else c
            if plain[i] or not isinstance(c, dict):
                continue
            for d in ({},) + swaps.get(a, ()):
                reading = {k: c.get(k, 0) + d.get(k, 0) for k in set(c) | set(d)}
                near = [j for j in plain_rows.get(stringify_dict({k: v for k, v in reading.items() if v}), []) if abs(rts[j] - rts[i]) <= rt_diff] if min(reading.values()) >= 0 else []
                if near:
                    nearest[i] = min(near, key = lambda j: abs(rts[j] - rts[i]))
                    break
    folded_into = {}
    for pred in repeated:
        pred_df = df_out[(df_out['top_pred'] == pred) & ~df_out.index.isin(list(nearest))].sort_values('RT')
        mz_vals = mzs[pred_df.index].values
        if len(pred_df) < 2 or mz_vals.max() - mz_vals.min() < 1.0:
            continue
        used = set()
        for i, (idx_i, row_i) in enumerate(pred_df.iterrows()):
            if idx_i in used:
                continue
            for idx_j, row_j in pred_df.iloc[i + 1:].iterrows():
                if idx_j in used:
                    continue
                if abs(row_i['RT'] - row_j['RT']) > rt_diff:
                    continue
                if abs(mzs[idx_i] - mzs[idx_j]) < 1.0:
                    continue
                # Two (de)protonated rows are charge states, which combine_charge_states has joined one per charge to the lowest-charge row nearest in
                # RT: where clusters are peaks of their precursor's MS1 trace, a row it left is another isomer's ion, which folding it here by its top
                # prediction took into its neighbour (PGC isomers and anomers 0.3-0.7 min apart, each fragmented at z = 1 or z = 2 only). Not without
                # survey scans, nor with ion-trap MS2 (condense_dataframe's single-spectrum peaks are off there), whose clusters of one glycan split along
                # its elution and tails, so that the rows left are its own charge states. Permethylated rows with accurate survey scans report their
                # envelope's maximum and are folded per peak in finalise_predictions first, so there too a row left apart is another isomer (two
                # tetrasialylated isomers 0.75 min apart, valley 0.5, each seen at z = 3 and z = 4, had become one row)
                if isomers_apart and plain[idx_i] and plain[idx_j]:
                    continue
                # Fold the weaker signal into the stronger one, with current values, as either row may already have absorbed another
                if (plain[idx_i], df_out.at[idx_i, 'rel_abundance']) >= (plain[idx_j], df_out.at[idx_j, 'rel_abundance']):
                    df_out.at[idx_i, 'rel_abundance'] = df_out.at[idx_i, 'rel_abundance'] + df_out.at[idx_j, 'rel_abundance']
                    df_out.at[idx_i, 'num_spectra'] = df_out.at[idx_i, 'num_spectra'] + df_out.at[idx_j, 'num_spectra']
                    if 'xic' in df_out.columns:
                        df_out.at[idx_i, 'xic'] = df_out.at[idx_i, 'xic'] + df_out.at[idx_j, 'xic']
                    if 'scans' in df_out.columns:
                        df_out.at[idx_i, 'scans'] = df_out.at[idx_i, 'scans'] + df_out.at[idx_j, 'scans']
                    rows_to_drop.append(idx_j)
                    used.add(idx_j)
                    folded_into[idx_j] = idx_i
                else:
                    df_out.at[idx_j, 'rel_abundance'] = df_out.at[idx_j, 'rel_abundance'] + df_out.at[idx_i, 'rel_abundance']
                    df_out.at[idx_j, 'num_spectra'] = df_out.at[idx_j, 'num_spectra'] + df_out.at[idx_i, 'num_spectra']
                    if 'xic' in df_out.columns:
                        df_out.at[idx_j, 'xic'] = df_out.at[idx_j, 'xic'] + df_out.at[idx_i, 'xic']
                    if 'scans' in df_out.columns:
                        df_out.at[idx_j, 'scans'] = df_out.at[idx_j, 'scans'] + df_out.at[idx_i, 'scans']
                    rows_to_drop.append(idx_i)
                    used.add(idx_i)
                    folded_into[idx_i] = idx_j
                    break
    for i, j in nearest.items():
        while j in folded_into:
            j = folded_into[j]
        df_out.at[j, 'rel_abundance'] = df_out.at[j, 'rel_abundance'] + df_out.at[i, 'rel_abundance']
        df_out.at[j, 'num_spectra'] = df_out.at[j, 'num_spectra'] + df_out.at[i, 'num_spectra']
        if 'xic' in df_out.columns:
            df_out.at[j, 'xic'] = df_out.at[j, 'xic'] + df_out.at[i, 'xic']
        if 'scans' in df_out.columns:
            df_out.at[j, 'scans'] = df_out.at[j, 'scans'] + df_out.at[i, 'scans']
        rows_to_drop.append(i)
    df_out = df_out.drop(rows_to_drop).drop(['top_pred'], axis = 1)
    df_out.index = mzs[df_out.index.values]
    return df_out


def filter_delayed_rts(df_out, mass_tolerance, ms1 = None, anchor = None):
    """drops rows more than 10 min after the first row with the same top1 prediction and m/z, unless they have the group's highest confidence x precursor intensity (x spectra without intensities), or a tenth of it and at least 3 spectra or (with ms1) a survey-scan peak of their own\n
    | Arguments:
    | :-
    | df_out (dataframe): prediction dataframe generated within wrap_inference
    | mass_tolerance (float): m/z window (in Da) within which rows with the same top1 prediction count as one group
    | ms1 (tuple): flat MS1 data from process_mzML_stack of accurate survey scans; if given, a delayed row also stays on a peak of its own (its ion's trace
    |              falls below half of the row's maximum between the group's previous row and it); default:None
    | anchor (array): whether each row's precursor fits its top1 prediction; a row that does not (another ion) cannot be the glycan's main peak, so the
    |                 group's highest confidence x intensity is taken over the rows that fit, where two or more do; default:None (every row)\n
    | Returns:
    | :-
    | Returns prediction dataframe in which, if possible, fake isomers have been deduplicated
    """
    # Create an empty list to store indices of rows to discard
    rows_to_discard = []
    # Group by m/z within mass_tolerance and identical top1 predictions
    # A flat background ion that triggers MS2 for minutes becomes one cluster of hundreds of spectra, so spectra would make it outweigh the real peak
    weight = df_out['rel_abundance'].to_numpy() if 'rel_abundance' in df_out.columns and (df_out['rel_abundance'] > 0).any() else df_out['num_spectra'].to_numpy()
    # A batch's rows carry their run's own first prediction (own_pred) beside their isomer group's structure: a delayed copy is one of the run's own reading of
    # its spectra, and the group's structure, voted by other files, could rename the run's first row of a glycan (a sialyl-T peak named by its a2-6 isomer),
    # so that its copies 15-30 min later were no longer delayed rows of anything
    own = df_out['own_pred'].tolist() if 'own_pred' in df_out.columns else [None] * len(df_out)
    cxn = np.array([o[1] if isinstance(o, tuple) else p[0][1] if p else 0.0 for o, p in zip(own, df_out['predictions'])]) * weight
    # numpy and a dict per window instead of a pandas groupby (rows without a top1 prediction belong to no group, as groupby leaves them out)
    mzs, rts, n_spectra = df_out.index.values, df_out['RT'].to_numpy(dtype = float), df_out['num_spectra'].to_numpy()
    top1 = [o[0] if isinstance(o, tuple) and isinstance(t, str) else t for o, t in zip(own, df_out['top1_pred'])]
    evidence = df_out['evidence'].to_numpy() if 'evidence' in df_out.columns else np.full(len(df_out), None)
    for mz_val in df_out.index.unique():
        groups = {}
        for r in np.flatnonzero((mzs >= mz_val - mass_tolerance) & (mzs <= mz_val + mass_tolerance)):
            if not pd.isna(top1[r]):
                groups.setdefault(top1[r], []).append(r)
        for group in groups.values():
            # the first instance (NaN RTs sort last) and the group's highest confidence x intensity (NaN skipped)
            first_rt = np.nanmin(rts[group]) if not np.isnan(rts[group]).all() else np.nan
            # (a row whose precursor misses the glycan is another ion and cannot be its main peak, which sets the bar: one 11 ppm off a tetra-antennary
            # composition 24 min before that glycan's own peak, cut by ppm later, made the peak's rows its delayed copies; where two rows or more read the
            # glycan's mass they confirm its peak, while a lone one among other ions keeps the whole group's bar)
            fits = [r for r in group if anchor is None or anchor[r]]
            fits = fits if len(fits) >= 2 else group
            max_cxn = np.nanmax(cxn[fits]) if not np.isnan(cxn[fits]).all() else np.nan
            # Delayed rows that lose to the group maximum, unless at least 3 spectra and a tenth of it back them: long gradients elute isomers the model names
            # alike more than 10 min apart (GPST000054 893.33 at 27.1 and 34.15, GPST000461 free 859.46, GPST000403 929.48 at 49.68)
            delayed = (rts[group] > first_rt + 10) & (cxn[group] < max_cxn) & ~((cxn[group] >= 0.1 * max_cxn) & (n_spectra[group] >= 3))
            if ms1 is not None and len(ms1[0]):
                # ... or, with accurate survey scans, a row named by its composition's database structure (which names every isomer of the composition alike,
                # so the repeated name tells no copy) with two spectra on a peak of their own: its ion's trace returns below half of its maximum after the
                # group's previous row (a tail or a re-triggered stretch of that row's peak does not)
                for k in np.flatnonzero(delayed & (cxn[group] >= 0.1 * max_cxn) & (n_spectra[group] >= 2) & (evidence[group] == 'composition')):
                    r = group[k]
                    before = rts[group][rts[group] < rts[r]].max()
                    half = (rts[r] - before) / 2 + 0.5
                    trace = ion_trace(ms1, mzs[r], (before + rts[r]) / 2, half_width = half)
                    if len(trace) < 5:
                        continue
                    s = np.convolve(np.pad(trace, 1, mode = 'edge'), np.ones(3) / 3, mode = 'valid')
                    t = ms1[0][np.searchsorted(ms1[0], (before + rts[r]) / 2 - half):][:len(s)]
                    top = int(np.argmin(np.abs(t - rts[r])))
                    while 0 < top < len(s) - 1 and max(s[top - 1], s[top + 1]) > s[top]:
                        top += 1 if s[top + 1] > s[top - 1] else -1
                    start = int(np.argmin(np.abs(t - before)))
                    delayed[k] = not (start < top and s[start:top].min() < 0.5 * s[top])
            rows_to_discard.extend(np.array(group)[delayed])
    # Discard the marked rows
    df_out_filtered = df_out[~np.isin(np.arange(len(df_out)), rows_to_discard)]
    return df_out_filtered


def filter_rts(loaded_file, rt_min, rt_max):
    if rt_min:
        loaded_file = loaded_file[loaded_file['RT'] >= rt_min].reset_index(drop = True)
    elif loaded_file['RT'].max() > 20:
        loaded_file = loaded_file[loaded_file['RT'] >= 2].reset_index(drop = True)
    if rt_max:
        loaded_file = loaded_file[loaded_file['RT'] <= rt_max].reset_index(drop = True)
    return loaded_file


def augment_predictions(df_out, pred_thresh, supplement, experimental, glycan_class, df_use, mode, modification,
                        mass_tag, filter_out, mass_tolerance, mass_dic, sample_prep = 'underivatized',
                        max_charge = -3, glycans = glycans, sialic_derivatization = None, trust_header_charge = False, accurate_ms2 = False,
                        fragment_tolerance = None, fragment_ppm = None, allowed = None, ms1 = None, calibration = None):
    """adds and reorders predictions based on possible structures\n
    | Arguments:
    | :-
    | df_out (dataframe): a dataframe of filtered predictions
    | pred_thresh (float): prediction confidence threshold used for filtering
    | supplement (bool): whether to impute observed biosynthetic intermediaries from biosynthetic networks
    | experimental (bool): whether to impute missing predictions via database searches etc.
    | glycan_class (string or list): glycan class of the run, options are "O", "N", "lipid", "free", or a list of several measured together
    | df_use (dataframe): sugarbase-like database of glycans with species associations etc.
    | mode (string): mass spectrometry mode, either 'negative' or 'positive'
    | modification (string): chemical modification of glycans; options are reduced/reduced_D/2AA/2AB/procainamide/PA/APTS/RFMS/InstantPC/aminoxyTMT/GirardP/benzyl/glycolate/lactate or 'custom'
    | mass_tag (float): mass of custom reducing end tag that should be considered if relevant
    | filter_out (set): set of monosaccharide or modification types that is used to filter out compositions (e.g., if you know there is no Pen)
    | mass_tolerance (float): the general mass tolerance (in Da) that is used for composition matching
    | mass_dic (dict): dictionary of form mass : list of glycans; generated here if None
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated
    | max_charge (int): maximum signed charge to consider for composition matching etc.; default:-3
    | glycans (list): CandyCrunch vocabulary whose structures of glycan_class join df_use in a mass_dic built here; default: the shipped vocabulary
    | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization (glycowork's SIALIC_DERIVATIZATIONS); default:None
    | trust_header_charge (bool): whether instrument charge states (precursor_charge column) are beyond doubt, as passed to domain_filter; default:False
    | accurate_ms2 (bool): whether the MS2 spectra are orbitrap spectra, whose rows supported by neither the model nor the fragment-backed database structure
    |                      are no glycan peaks; default:False
    | fragment_tolerance (float): fragment mass tolerance of accurate MS2 (orbitrap, TOF), as passed to domain_filter; default:None
    | fragment_ppm (float): relative fragment mass tolerance (ppm), as passed to domain_filter; default:None
    | allowed (callable): the structures as which a structure may be reported (a glycan database of the user's in place of glycowork's, listed_glycans'
    |                     reported_as), for the structures added here; default:None (any as it is)
    | ms1 (tuple): flat MS1 data of accurate survey scans, which keep a delayed row on a peak of its own (filter_delayed_rts); default:None
    | calibration (tuple): center and half-width (ppm) of the run's precursor errors in accurate survey scans, outside which a row's precursor does not
    |                      fit its top1 prediction for filter_delayed_rts (beyond twice the half-width); default:None\n
    | Returns:
    | :-
    | Returns a dataframe of predictions
    """
    # Rows of another reducing end (re_offset, from wrap_inference) passed domain_filter at their own mass there, which the precursor-based checks here would repeat at the wrong one
    variant = df_out['re_offset'].values != 0 if 're_offset' in df_out.columns else np.zeros(len(df_out), dtype = bool)
    df_variant, df_out = df_out[variant], df_out[~variant].copy()
    # Construct biosynthetic network from top1 predictions and check whether intermediates could be a fit for some of the spectra
    if supplement:
        try:
            df_out = supplement_prediction(df_out, glycan_class, mode = mode, modification = modification,
                                           mass_tag = mass_tag, sample_prep = sample_prep)
            df_out['evidence'] = [
                'medium' if pd.isna(evidence) and preds else evidence
                for evidence, preds in zip(df_out['evidence'], df_out['predictions'])
            ]
        except Exception:
            pass
    # Check for Neu5Ac-Neu5Gc swapped structures and search for glycans within SugarBase that could explain some of the spectra
    if experimental:
        df_out = impute(df_out, pred_thresh, mode = mode, modification = modification, mass_tag = mass_tag,
                        glycan_class = glycan_class, sample_prep = sample_prep, sialic_derivatization = sialic_derivatization, filter_out = filter_out)
    try:
        # Not for free reducing ends with accurate survey scans (trust_header_charge) and MS2 (fragment_tolerance), whose clusters condense_dataframe
        # regroups by the peaks of their MS1 trace, a spectrum on a peak above its background a cluster of its own: there a row 10 min after another of
        # its structure is a peak of its own, an isomer (PGC elutes the trisialylated isomers and anomers of a run 15-25 min apart, which the model names
        # by one hedged structure, each fragmented once or twice), no delayed copy of the first. Ion-trap MS2 fragments a precursor along its tails,
        # whose delayed rows stay copies (labelled and reduced ends are not regrouped: PGC tails 10-30 min after their glycan's peak)
        if not (trust_header_charge and modification is None and not mass_tag and fragment_tolerance is not None):
            # With accurate survey scans, a row whose precursor misses every ion of its top1 prediction by more than twice the half-width of the run's
            # calibration (at least 3 mDa each, as finalise_predictions cuts by ppm, which keeps the run's most intense ions within twice it) is another ion
            anchor = None if calibration is None else np.array([not p or any(abs((mz - m) / m * 1e6 - calibration[0]) <= 2 * max(calibration[1], 3000 / mz) for m in mass_check(
                mz, p[0][0], mode = mode, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep, permitted_charges = [abs(int(z))],
                mass_tolerance = mass_tolerance, sialic_derivatization = sialic_derivatization) or []) for mz, p, z in zip(df_out.index, df_out['predictions'], df_out['charge'])], dtype = bool)
            df_out = filter_delayed_rts(df_out, mass_tolerance, ms1 = ms1, anchor = anchor)
    except ValueError:
        pass
    if experimental:
        ionization = -PROTON_MASS if mode == 'negative' else PROTON_MASS
        # Reducing-end modification as glycowork adds it, including the group a derivatized alditol gains on its extra free OH
        mass_offset = composition_to_mass({}, sample_prep = sample_prep, modification = modification) - composition_to_mass(
            {}, sample_prep = sample_prep) + (mass_tag or 0) + ionization
        mass_dic = mass_dic if mass_dic else make_mass_dic(glycans, glycan_class, filter_out, df_use, sample_prep = sample_prep,
                                                           sialic_derivatization = sialic_derivatization)
        df_out = possibles(df_out, mass_dic, mass_offset)
        df_out['evidence'] = [
            'weak' if pd.isna(evidence) and preds else evidence
            for evidence, preds in zip(df_out['evidence'], df_out['predictions'])
        ]
        if accurate_ms2:
            # Orbitrap MS2 annotate a real glycan well enough for the model or the database fallback, so a row filled in only here is a tail or an artifact
            # of another ion
            df_out['predictions'] = [[] if e == 'weak' else preds for e, preds in zip(df_out['evidence'], df_out['predictions'])]
    if allowed is not None:
        # (the biosynthetic network, the sialic acid swaps, and the database search above draw on the model's vocabulary and glycowork's database)
        reported = []
        for preds in df_out['predictions']:
            kept = {}
            for k in preds if isinstance(preds, list) else []:
                for h in allowed(k[0]):
                    kept.setdefault(h, (h,) + tuple(k[1:]))
            reported.append(list(kept.values()) if isinstance(preds, list) else preds)
        df_out['predictions'] = reported
    # Filter out wrong predictions via diagnostic ions etc.
    df_out = domain_filter(df_out, glycan_class, mode = mode, filter_out = filter_out, modification = modification,
                           mass_tolerance = mass_tolerance, df_use = df_use, sample_prep = sample_prep,
                           mass_tag = mass_tag, max_charge = max_charge, sialic_derivatization = sialic_derivatization,
                           trust_header_charge = trust_header_charge, fragment_tolerance = fragment_tolerance, fragment_ppm = fragment_ppm)
    df_out['predictions'] = [[(k[0].replace('-ol', '').replace('1Cer', ''), k[1]) if len(k) > 1 else (
        k[0].replace('-ol', '').replace('1Cer', ''),) for k in j] if j else j for j in df_out['predictions']]
    return pd.concat([df_out, df_variant]) if len(df_variant) else df_out


def settled_linkages(glycan, isomers, sure = 0.6):
    """A structure with its open sialic acid linkages (a2-3/6) set where the model's own candidates for the spectrum agree on one, one after the other, the clearest first\n
   | Arguments:
   | :-
   | glycan (string): glycan in IUPAC-condensed nomenclature
   | isomers (list): the (structure, probability) candidates of its row
   | sure (float): share that the candidates agreeing on all positions set need to hold, of those that are more specific versions of the structure; default:0.6\n
   | Returns:
   | :-
   | Returns the structure; sialic acids on which no candidate or too few of them agree stay open, and so do all other linkages: for Fuc(a1-3/4) and
   | Gal(b1-3/4) the candidates name the common form also where the rare one is true (Lewis a, type 1), and for the arms (Man(a1-3/6)) they are wrong too often
   """
    votes = {g: p for g, p in isomers if p > 0 and compare_glycans(glycan, g, subsumes = True) and not compare_glycans(g, glycan, subsumes = True)}
    parts, total = re.split(r'(?<=\()([^()]+)(?=\))', glycan), sum(votes.values())
    while votes:
        held = {}
        for i in range(1, len(parts), 2):
            bond, _, positions = parts[i].rpartition('-')
            if bond == 'a2' and '/' in positions:
                for p in positions.split('/'):
                    version = ''.join(parts[:i] + [f'{bond}-{p}'] + parts[i + 1:])
                    held[i, f'{bond}-{p}'] = sum(v for g, v in votes.items() if compare_glycans(version, g, subsumes = True))
        best = max(held, key = held.get, default = None)
        if best is None or held[best] < sure * total:
            break
        parts[best[0]] = best[1]
    settled = ''.join(parts)
    return settled if settled == glycan else canonicalize_iupac(settled)


def finalise_predictions(df_out, get_missing, mode, modification, mass_tag, ppm_thresh, rt_diff,
                         sample_prep = 'underivatized', glycan_class = 'O', mass_tolerance = 0.5, ms1 = None, accurate_ms1 = False,
                         sialic_derivatization = None, n_jobs = 1, ms1_ppm_floor = 3.0, ion_trap = False, xic_details = False, run_anion = None, allowed = None):
    """Cleans up incorrect structure predictions, quantifies, and formats dataframe\n
    | Arguments:
    | :-
    | df_out (dataframe): a dataframe of augmented predictions
    | get_missing (bool): whether to also organize spectra without a matching prediction but a valid composition
    | mode (string): mass spectrometry mode, either 'negative' or 'positive'
    | modification (string): chemical modification of glycans; options are reduced/reduced_D/2AA/2AB/procainamide/PA/APTS/RFMS/InstantPC/aminoxyTMT/GirardP/benzyl/glycolate/lactate or 'custom'
    | mass_tag (float): mass of custom reducing end tag that should be considered if relevant
    | ppm_thresh (float): ppm error threshold; the file's own robust ppm error spread can only make it stricter
    | rt_diff (float): maximum retention time difference (in minutes) for combining adduct species of one glycan
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated
    | glycan_class (string or list): glycan class of the run, options are "O", "N", "lipid", "free", or a list of several measured together
    | mass_tolerance (float): flat-Da mass tolerance used for composition matching and XIC extraction; default:0.5
    | ms1 (tuple): flat MS1 data from process_mzML_stack; if given, abundances are XIC areas; default:None
    | accurate_ms1 (bool): whether precursor m/z come from accurate (orbitrap or timsTOF) survey scans; if not, mass errors are judged against the file's own m/z calibration; default:False
    | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization (glycowork's SIALIC_DERIVATIZATIONS); compositions then give each
    |                                          sialic acid's linkage, as the precursor mass tells it; default:None
    | n_jobs (int): number of processes for the supporting peaks of the rows (see run_jobs); default:1
    | ms1_ppm_floor (float): smallest half-width (ppm) of the composition-error window with accurate survey scans (MS1_PPM_FLOORS); default:3.0
    | ion_trap (bool): whether the MS2 spectra are ion-trap CID, the only data supporting_ions' linkage reading of a lone Neu5Ac was measured on, which
    |                  then goes into supported_by; default:False
    | xic_details (bool): whether to add the columns xic (per row the MS1 integrations its abundance sums: extract_xic_areas' details of its own ion and
    |                     of the rows folded into it; empty without MS1) and confidence_terms (how its confidence is built, see calibrated_confidence); default:False
    | run_anion (string or bool): the anion whose adduct ions count for each peak's abundance, False for none; default:None (with MS1 in negative mode, the anion the run's
    |                             major neutral glycans show, if any)
    | allowed (function): the listed structures a structure may be reported as, for a run on the user's glycan list alone (listed_glycans); default:None (any)\n
    | Returns:
    | :-
    | Returns a tuple of (dataframe of corrected predictions with unnormalized rel_abundance and the calibrated confidence of each structure, list of spectra)
    """
    # (the run's last-tenth cap, or None, and the RTs of its first and last MS2, and the calibration of its precursors from their composition matches,
    # model aside (center and half-width, ppm; None without header charges in orbitrap survey scans), which wrap_inference hands over in attrs)
    late_window, precursor_calibration, tof_tof = df_out.attrs.get('late_window'), df_out.attrs.get('precursor_calibration'), df_out.attrs.get('tof_tof')
    mass_tolerance = max(mass_tolerance, TOF_TOF_TOLERANCE) if tof_tof else mass_tolerance
    df_out = df_out.drop(columns = ['precursor_charge'], errors = 'ignore')
    # Reprioritize predictions based on how well they are explained by biosynthetic precursors in the same file (e.g., core 1 O-glycan making extended core 1 O-glycans more likely)
    try:
        df_out = canonicalize_biosynthesis(df_out)
    except ValueError:
        pass
    # Keep or remove spectra that still lack a prediction after all this (canonicalize_biosynthesis drops confidence-less database guesses)
    if not get_missing:
        df_out = df_out[df_out['predictions'].str.len() > 0]
    # Calculate ppm error
    valid_indices, ppm_errors, theo_mzs = [], [], []
    for preds, obs_mass in zip(df_out['predictions'], df_out.index):
        theo_mass = mass_check(obs_mass, preds[0][0], modification = modification, mass_tag = mass_tag, mode = mode,
                               sample_prep = sample_prep, mass_tolerance = mass_tolerance, sialic_derivatization = sialic_derivatization) if preds else None
        valid_indices.append(bool(theo_mass) or not preds)
        if theo_mass:
            ppm_errors.append(abs(((theo_mass[0] - obs_mass) / theo_mass[0]) * 1e6))
            theo_mzs.append(theo_mass[0])
        elif not preds:
            ppm_errors.append(np.nan)
            theo_mzs.append(obs_mass)
    df_out = df_out[np.array(valid_indices, dtype = bool)]
    df_out['ppm_error'] = ppm_errors
    df_out['theo_mz'] = theo_mzs
    # Drop ppm outliers: robust 3-sigma above the file's median ppm error, never looser than ppm_thresh
    # Unreduced (unlabeled) rows (wrap_inference's reducing_end_variants, folded into their glycan below) are cut like every other row, but the file's error
    # and RT statistics come from the rows it reports
    if 're_offset' in df_out.columns:
        # ... and so are glycosylamines of PA glycans, a labeling side product as well, glycosylaminitols of reduced N-glycans, and glycosylamines of free ones
        df_out['unlabelled'] = ((np.abs(df_out['re_offset'].values + modification_mass_dict.get(modification, 0) + (mass_tag or 0)) < 0.01) | (
            np.isin(df_out['reducing_end'].values, ('glycosylamine', 'glycosylaminitol', 'free glycosylamine')) if 'reducing_end' in df_out.columns else False)) & (df_out['re_offset'].values != 0)
    regular = ~df_out['unlabelled'].values if 're_offset' in df_out.columns else np.ones(len(df_out), dtype = bool)
    known = regular & df_out['ppm_error'].notna().values
    known_ppm = df_out['ppm_error'].values[known]
    signed = (df_out.index.values - df_out['theo_mz'].values) / df_out['theo_mz'].values * 1e6
    # With accurate survey scans the errors center on the run's calibration, which the composition matches of junk spectra hide from a median and MAD. The
    # densest window lies within the run's precursor calibration, as wrap_inference's does: in a dilute run, five rows of high-mannose compositions the
    # model named at 0.01-0.15 with 2-4 annotations at -24 ppm outnumbered its three sialylated N-glycans at +1 ppm (precursor calibration +1.3 +- 12.7),
    # and the window centered on them cut every glycan of the run
    window = accurate_ms1_window(signed[known], df_out['annotation_score'].values[known], ppm_thresh, floor = ms1_ppm_floor, prior = precursor_calibration) if accurate_ms1 else None
    if window is not None:
        # (at least 3 mDa: the calibration moves with m/z, and low m/z rows left the window of the run's larger ions, Gal-GalNAc 384.15 at -6 ppm in runs centered at -2)
        half = np.maximum(window[1], 3000 / df_out.index.values.astype(float))
        keep = (df_out['ppm_error'].isna() | (np.abs(signed - window[0]) <= half)).values
        # ... or where at least two of its spectra, and at least half of them, read inside it: the row reports the reading of its most intense spectrum, which can
        # lie 10-20 ppm off its other spectra's (another ion in that survey scan's isolation window), and the window cut rows of a run's glycans whose other
        # spectra read in it (Hex5HexNAc4 [M+2H]2- at -20 ppm, its two other spectra at -0.8)
        if 'member_readings' in df_out.columns:
            # (rows joined after condense_dataframe, from the database, side-product and glycosylaminitol passes, carry no readings)
            readings = [m if isinstance(m, tuple) else () for m in df_out['member_readings']]
            inside = [sum(abs((m - t) / t * 1e6 - window[0]) <= h for m in ms) for ms, t, h in zip(readings, df_out['theo_mz'].values, half)]
            keep = keep | np.array([k >= 2 and 2 * k >= len(ms) for k, ms in zip(inside, readings)], dtype = bool)
        # ... with twice the half-width for the run's most intense ions (top 20% of precursor intensities), which an orbitrap reads a few ppm off the
        # calibration of the weaker ones, so that a half-width at its floor cut the most abundant glycans of a run
        ab = np.nan_to_num(df_out['rel_abundance'].values.astype(float)) if 'rel_abundance' in df_out.columns else np.zeros(len(df_out))
        loud = (ab >= np.quantile(ab[known], 0.8)) & (ab > 0) if known.any() else np.zeros(len(df_out), dtype = bool)
        keep = keep | (loud & (np.abs(signed - window[0]) <= 2 * half))
        # ... or, within twice the half-width, where a row of its top structure and ion (adduct and charge) read inside it lies on one MS1 peak with it (the
        # summed isotope envelopes of the ion for permethylated glycans, as combine_charge_states reads them): condense_dataframe splits the peak of a weak
        # large ion where its monoisotopic trace drops out, and the part fragmented on the early flank, read 3.5 ppm off, was cut while the later part, read
        # inside, stood on the tail and went as an orphan
        if ms1 is not None and len(ms1[0]):
            tops, theo, rts = [p[0][0] if p else None for p in df_out['predictions']], df_out['theo_mz'].values, df_out['RT'].values
            inside = np.flatnonzero(keep & df_out['ppm_error'].notna().values)
            for i in np.flatnonzero(~keep & df_out['ppm_error'].notna().values & (np.abs(signed - window[0]) <= 2 * half)):
                z = int(round(abs(float(df_out['charge'].iat[i]))))
                keep[i] = any(tops[j] == tops[i] and abs(theo[j] - theo[i]) < 1e-6 and abs(rts[j] - rts[i]) < rt_diff and one_ms1_peak(
                    ms1, theo[i], rts[i], rts[j], ions = [(theo[i], z)] if 'permethylated' in sample_prep else None) for j in inside)
    else:
        if len(known_ppm) >= 5:
            med = np.median(known_ppm)
            # ... but not below 100 ppm without accurate survey scans, which no few rows can show to read better than that
            ppm_thresh = min(ppm_thresh, max(med + 3.0 * np.median(np.abs(known_ppm - med)) * 1.4826, 0 if accurate_ms1 else 100))
        keep = (~(df_out['ppm_error'] >= ppm_thresh)).values
        if accurate_ms1 and precursor_calibration is not None:
            # (too few rows agree for a window, as in a run without glycans, whose rows are matches of other compositions up to ppm_thresh off: accurate survey
            # scans read no glycan more than 20 ppm off the run's calibration)
            keep = keep & (df_out['ppm_error'].isna().values | (np.abs(signed - precursor_calibration[0]) <= 20))
    errors, singly = df_out.index.values - df_out['theo_mz'].values, df_out['ppm_error'].notna().values & (
                np.abs(df_out['charge'].values) == 1) & regular
    z = np.abs(df_out['charge'].values)
    multi = df_out['ppm_error'].notna().values & (z > 1) & regular
    offset = None
    if not accurate_ms1 and singly.sum() >= 5:
        # Ion-trap survey scans read every precursor off by the file's m/z calibration (-0.15 to +0.15 Da in our test files), which the ppm cut takes for a
        # wrong composition at low m/z (-0.12 Da is -320 ppm at 384): singly charged rows count their error from the file's median z = 1 error instead, in Da,
        # within 4 robust SD (as ms1_mz_calibration). Multiply charged rows keep the ppm cut, as the ion trap merges their isotopes into one centroid that sits a
        # varying fraction of a spacing too high
        offset = np.median(errors[singly])
        width = max(4 * 1.4826 * np.median(np.abs(errors[singly] - offset)), 0.2)
        keep = np.where(np.abs(df_out['charge'].values) == 1,
                        df_out['ppm_error'].isna().values | (np.abs(errors - offset) <= width), keep)
    elif not accurate_ms1 and multi.sum() >= 5:
        # Without z = 1 rows to calibrate on (N-glycan runs of [M-2H]2- ions), the offset is the instrument's own calibration (0), with the narrowest window
        # of singly charged rows (0.2 m/z). Before, it was only set where the multiply charged rows read high as a population (median above half a spacing
        # of neutral mass), but survey scans that resolve the isotopes of weak ions merge them for intense ones: a 3D trap's space charge broadens its peaks
        # with the ion count, so along one [M-2H]2- N-glycan peak the precursors read +0.1 m/z in the tails and +0.42 at the apex, and a run's most abundant
        # glycans fell to the ppm cut while the median of its multiply charged rows stayed near 0. Merging only raises a reading, so where the multiply charged
        # rows read low as a population, their median is the survey scans' calibration, below 0: an ion-trap run of [M+2H]2- / [M+3H]3- PA N-glycans whose
        # survey scans read 0.3 m/z low throughout (resolved isotope ladders 0.5 apart from 777.95 for Man6P's 778.26) had lost every row read there
        offset, width = min(float(np.median(errors[multi])), 0.0), 0.2
    if not accurate_ms1 and singly.sum() < 5:
        # Fewer than 5 singly charged rows give the file no z = 1 calibration, and they kept only the ppm cut, narrower than an ion trap's calibration at low
        # m/z (0.14 m/z at 464): a small O-glycan run reading every [M-H]- 0.14-0.22 m/z low lost all its rows (sulfated core 1 at 463.93 for 464.11). They are
        # kept within the narrowest window of singly charged rows (0.2 m/z) of the file's offset, as multiply charged rows are (0 where no row sets one)
        keep = keep | ((z == 1) & (np.abs(errors - (offset or 0.0)) <= 0.2))
    if offset is not None:
        # ... unless fragments back a multiply charged row that the model or the database fallback named (annotation score of at least 10): its merged centroid
        # then counts from half the singly charged rows' window below the file's offset (2 robust SD), as the survey scan's calibration scatters every
        # reading while the merged centroid only adds to it (sulfated [M-2H]2- O-glycans 0.06-0.07 m/z under an ion-trap run's offset fell to its ppm cut;
        # with the whole window, rows 0.16-0.18 under it came in, composition isobars of the peak), up to the centroid of its whole isotope envelope plus
        # that half window: the mean isotope offset of its formula / z (0.61 m/z for a 2.2 kDa [M-2H]2-, 0.33 for a 1.2 kDa one), which a merged centroid
        # cannot exceed ([M-2H]2- milk oligosaccharides of an LTQ run read 0.23-0.38 m/z high, most of them database structures)
        backed = np.isin(df_out['evidence'].values, ['strong', 'composition']) & (df_out['annotation_score'].values >= 10)
        mean_isotope = {el: sum(k * a for k, a in enumerate(abundances)) for el, abundances in ISOTOPE_ABUNDANCES.items()}
        per_da = {p[0][0]: sum(int(k or 1) * mean_isotope.get(el, 0) for el, k in re.findall(r'([A-Z][a-z]?)(\d*)', get_formula(get_comp(p[0][0]), sample_prep = sample_prep)))
                  * ISOTOPE_SPACING / composition_to_mass(get_comp(p[0][0]), sample_prep = sample_prep) for p in df_out['predictions'][backed & (z > 1)] if p}
        envelope = np.array([per_da[p[0][0]] * t if p and p[0][0] in per_da else 0.0 for p, t in zip(df_out['predictions'], df_out['theo_mz'].values)])
        keep = keep | (backed & (z > 1) & (errors - offset >= -width / 2) & (errors - offset <= envelope + width / 2))
    if tof_tof:
        # A TOF/TOF instrument selects each precursor by itself, so a run's spectra share no calibration: two correct high-mannose glycans read 0.18 Da high fell
        # out of a run whose three others read 0.06 Da low. Fragments (annotation score of at least 10) keep a row as far off as its candidates may be
        keep = keep | ((df_out['annotation_score'].values >= 10) & (np.abs(errors) <= TOF_TOF_TOLERANCE))
    df_out = df_out[keep]
    # Retention-time outlier removal: drop predictions whose RT lies far outside the file's overall
    # elution distribution, scaled to the observed spread (tight cluster => strict, wide spread => permissive)
    has_pred = df_out['predictions'].apply(len) > 0
    # Negative-mode adduct rows (folded into their (de)protonated ion below, or dropped) do not count either: anion adducts of one glycan family narrowed
    # the window and cut early glycans (GPST000556 546.16 at 15.44)
    side = (df_out['unlabelled'].values.astype(bool) if 're_offset' in df_out.columns else np.zeros(len(df_out), dtype = bool)) | (
        df_out['adduct'].apply(lambda a: isinstance(a, str)).values.astype(bool) if mode == 'negative' and 'adduct' in df_out.columns else False)
    rts_pred = df_out.loc[has_pred.values & ~side, 'RT'].values
    if len(rts_pred) >= 5:
        rt_med = np.median(rts_pred)
        rt_mad = np.median(np.abs(rts_pred - rt_med))
        if rt_mad > 0:
            rt_cut = 3.0 * rt_mad * 1.4826  # ~3-sigma on robust spread
            # ... except for a major peak of the run (at least a tenth of the most abundant one), which is no stray elution
            top = df_out.loc[has_pred, 'rel_abundance'].max() if 'rel_abundance' in df_out.columns else 0
            major = (df_out['rel_abundance'] >= 0.1 * top).values if top > 0 else False
            # ... nor, with accurate survey scans that pin its composition, a row before the window lighter than every row inside it, as the smallest glycans elute first
            inside = (np.abs(df_out['RT'].values - rt_med) <= rt_cut) & has_pred.values
            neutral = df_out.index.values.astype(float) * np.abs(df_out['charge'].values)
            early = accurate_ms1 & (df_out['RT'].values < rt_med) & (neutral <= np.min(neutral[inside], initial = np.inf))
            # ... nor a row after the window that carries more charged residues (sialic acids, sulfates) than nine in ten rows inside it, at a hundredth of
            # the most abundant row or more: retention grows with every charged residue (PGC), so a run's tri- and tetrasialylated N-glycans elute as a
            # population of their own minutes after the window its neutral and monosialylated ones set (as the smallest glycans elute before it). Not
            # permethylated or with derivatized sialic acids, whose sialic acids carry no charge
            if sample_prep == 'underivatized' and top > 0 and (inside & ~side).any():
                acid = np.array([acidic_count(c) for c in df_out['composition']])
                early = early | ((df_out['RT'].values > rt_med + rt_cut) & (acid > np.percentile(acid[inside & ~side], 90)) & (df_out['rel_abundance'].values >= 0.01 * top))
            # ... nor a sulfated or phosphorylated row within the window of the run's (five or more) such rows: their acidic group, which stays charged,
            # makes them a population of their own, eluting minutes from the run's other glycans (labelled sulfated sialylated N-glycans on C18 at 27-31
            # min, where the others elute at 12-21, fell to the cut)
            acidic = np.array([bool(p) and any(get_comp(p[0][0]).get(k, 0) for k in ('S', 'P')) for p in df_out['predictions']], dtype = bool)
            rts_acidic, own = df_out.loc[acidic & ~side, 'RT'].values, False
            if len(rts_acidic) >= 5:
                acidic_med = np.median(rts_acidic)
                own = acidic & (np.abs(df_out['RT'].values - acidic_med) <= 3.0 * 1.4826 * np.median(np.abs(rts_acidic - acidic_med)))
            df_out = df_out[(~has_pred) | (np.abs(df_out['RT'] - rt_med) <= rt_cut) | major | early | own]
    # Clean-up
    if sialic_derivatization is None:
        df_out['composition'] = [get_comp(k[0][0]) if k else val for k, val in
                                 zip(df_out['predictions'], df_out['composition'])]
    else:
        # the sialic linkages of the composition are those whose derivatized mass is the precursor's, of the ones the structure allows
        df_out['composition'] = [val if not k else next((c for c in sialic_linkage_splits(get_comp(k[0][0]), sialic_derivatization = sialic_derivatization) if resolve_sialic_linkages(k[0][0], c) is not None and mass_check(
            obs, composition_to_mass(c, sample_prep = sample_prep, sialic_derivatization = sialic_derivatization), modification = modification, mass_tag = mass_tag, mode = mode,
            sample_prep = sample_prep, mass_tolerance = mass_tolerance)), val) for k, val, obs in zip(df_out['predictions'], df_out['composition'], df_out.index)]
    df_out['charge'] = round((df_out['composition'].apply(lambda x: composition_to_mass(x, sample_prep = sample_prep, modification = modification,
                                                                                        sialic_derivatization = sialic_derivatization)) + (mass_tag or 0)) /
                             df_out.index) * (-1 if mode == 'negative' else 1)
    df_out = df_out.astype({'num_spectra': 'int', 'charge': 'int'})
    # Accurate survey scans resolve a row's isotope peaks, so its charge can be read from them. A row of charge >= 2 without its next isotope peak, where the scan's
    # weakest centroid would show it, is an ion of another charge read as a composition that fits (an unreduced [M-2H]2- as a [M-3H]3- with 1-3 spectra took the whole
    # peak's area, up to 7% of a run). A row with a peak of at least half its height one isotope spacing below, centred on the 13C position (within 3 ppm of one
    # spacing below the row's own peak in the same scans, and within 8 ppm of one spacing below its precursor), sits on a stronger ion's 13C peak: the precursor
    # was the 13C peak of a larger neighbour that DDA fragmented less or not at all (up to 13x the row's own peak), whatever the row's spectra and other rows of
    # its composition (rows of it at every RT kept such rows; in N-glycan runs most compositions have several). A glycan's own glycosylaminitol (0.984 Da lighter,
    # 6-10 ppm from the 13C position at 2-3 kDa) is no such peak, nor is a co-eluting glycan 1.02 Da lighter (Neu5Ac for two dHex), whose 13C peak lies 12 ppm
    # below a singly charged precursor at 1.4 kDa and merges with it in the row's window (Hex4HexNAc2dHex2 [M-H]- 1363.49 beside Hex4HexNAc2Neu5Ac1). And the
    # row's next isotope peak has to continue the lighter ion's envelope: a 13C pick's M+1 is that ion's M+2, about half of what the row's own composition gives
    # its M+1, while a glycan beside another ion 1 Da lighter keeps its own (a permethylated Hex7HexNAc6 [M+3H]3+ with M-1 at half its M and M+1 at 1.6x)
    if accurate_ms1 and ms1 is not None and len(ms1[0]) > 0 and len(df_out) > 0:
        ms1_rts, ms1_mzs, ms1_ints, ms1_offsets = ms1
        zs, rts, own_rows = np.abs(df_out['charge'].values), df_out['RT'].values, df_out['re_offset'].values == 0 if 're_offset' in df_out.columns else np.ones(len(df_out), dtype = bool)
        supported = np.ones(len(df_out), dtype = bool)
        for i in np.flatnonzero(own_rows & (zs > 0)):
            s0, s1 = np.searchsorted(ms1_rts, rts[i] - 0.15), np.searchsorted(ms1_rts, rts[i] + 0.15, side = 'right')
            heights, weighted, floor = np.zeros(5), np.zeros(5), np.inf
            centers = df_out.index[i] + ISOTOPE_SPACING / zs[i] * np.arange(-1, 4)
            for si in range(s0, s1):
                scan_mzs, scan_ints = ms1_mzs[ms1_offsets[si]:ms1_offsets[si + 1]], ms1_ints[ms1_offsets[si]:ms1_offsets[si + 1]]
                if len(scan_ints):
                    floor = min(floor, float(scan_ints.min()))
                    for k, c in enumerate(centers):
                        lo, hi = np.searchsorted(scan_mzs, c * (1 - 15e-6)), np.searchsorted(scan_mzs, c * (1 + 15e-6))
                        heights[k] += scan_ints[lo:hi].sum()
                        weighted[k] += float(np.dot(scan_mzs[lo:hi].astype(np.float64), scan_ints[lo:hi]))
            if heights[1] > 0:
                no_isotope = zs[i] >= 2 and heights[2] < 0.05 * heights[1] and 0.3 * heights[1] > 3 * floor * (s1 - s0)
                lighter = weighted[0] / heights[0] if heights[0] > 0 else np.nan
                on_isotope = heights[0] >= 0.5 * heights[1] and abs(lighter - weighted[1] / heights[1] + ISOTOPE_SPACING / zs[i]) <= 3e-6 * df_out.index[i] and abs(
                    lighter - df_out.index[i] + ISOTOPE_SPACING / zs[i]) <= 8e-6 * df_out.index[i] and isinstance(df_out['composition'].iat[i], dict)
                # ... and a row's isotopes M+1 to M+3 over the same scans may not fall short of its composition's envelope (dot product of at least 0.9 with
                # it, as batch gap filling asks of a gap peak, once every isotope is capped at its expected height, since a co-eluting ion's envelope only
                # adds to them; counting the isotopes the scans' weakest centroid would show): a precursor whose M+1 and M+2 hold a quarter of what the
                # composition gives them is no ion of it (permethylated [M+3H]3+ rows of large sialylated glycans read at 0.1-0.5 of their M+1), and the model
                # names structures for such spectra while accurate MS1 lowers their annotation gate
                envelope = 1.0
                if isinstance(df_out['composition'].iat[i], dict):
                    try:
                        own = isotope_distribution(get_formula(df_out['composition'].iat[i], sample_prep = DEUTERATED_PREPS.get(sample_prep, sample_prep)), 4)
                        if on_isotope:
                            on_isotope = heights[2] < 0.8 * own[1] / own[0] * heights[1]
                        expected = own / own[0] * heights[1]
                        seen = expected > 3 * floor * (s1 - s0)
                        if seen[:2].all():
                            x, y = np.minimum(heights[1:], expected)[seen], expected[seen]
                            # ... nor may its M+1 alone hold less than half of what the composition gives it: the dot product barely sees a deficit that
                            # M+1 to M+3 share (rows whose isotopes all read at 0.3-0.5 of their composition's passed at 0.91-0.99), the envelope of a peak that is
                            # not the composition's monoisotopic one
                            envelope = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))) if heights[2] >= 0.5 * expected[1] else 0.0
                    except (ValueError, KeyError):
                        on_isotope = False
                supported[i] = not (no_isotope or on_isotope or envelope < 0.9)
        df_out = df_out[supported]
    # Rows of another reducing end (wrap_inference's reducing_end_variants) are carried at the m/z of the run's reducing end; their ions sit re_offset / z away
    if 're_offset' in df_out.columns:
        df_out['theo_mz'] += df_out['re_offset'].values / np.abs(df_out['charge'].values)
    # Quantify via MS1 where available, else keep precursor intensities: each row's isotope envelope at its theoretical m/z, over its own chromatographic peak, before charge states and adducts of a glycan are summed
    # (xic holds the integrations a row's abundance sums, which every fold below hands on with the abundance, as it hands on scans, the MS2 scans num_spectra counts)
    df_out['xic'] = [[] for _ in range(len(df_out))]
    df_out['scans'] = [list(s) if isinstance(s, list) else [] for s in df_out['scans']] if 'scans' in df_out.columns else [[] for _ in range(len(df_out))]
    if ms1 is not None and len(ms1[0]) > 0 and len(df_out) > 0:
        # Charge states of a row's composition that the neutral mass allows (as mass_check), up to the run's highest, except those another row of the
        # composition reports at its own ion within rt_diff (combine_charge_states adds those) and for adduct ions. Where combine_charge_states joins charge
        # states only on one MS1 peak of the lower charge's ion (accurate survey scans), such a row blocks only where it shares that peak with the row: an
        # isomer's row there left the row without that charge, which combine_charge_states then kept apart (a z = 3 row 1 min earlier left a z = 2 peak a
        # fifth of its signal)
        comps = [stringify_dict(c) if isinstance(c, dict) else None for c in df_out['composition']]
        apart = accurate_ms1 and not ion_trap and 'permethylated' not in sample_prep
        zs, rts = np.abs(df_out['charge'].values), df_out['RT'].values
        adducts = df_out['adduct'].apply(lambda a: isinstance(a, str)).values if 'adduct' in df_out.columns else np.zeros(len(df_out), dtype = bool)
        neutral = (df_out['theo_mz'].values - (-1 if mode == 'negative' else 1) * PROTON_MASS) * zs
        offsets = df_out['re_offset'].values if 're_offset' in df_out.columns else np.zeros(len(df_out))
        other_charges = [[] if comps[i] is None or adducts[i] else [z for z in range(1, zs.max() + 1) if z != zs[i] and neutral[i] >= {1: 0, 2: 900, 3: 1500}.get(z, 3500)
                          and not any(comps[j] == comps[i] and zs[j] == z and not adducts[j] and offsets[j] == offsets[i] and abs(rts[j] - rts[i]) < rt_diff and (
                              not apart or one_ms1_peak(ms1, df_out.index[i] if zs[i] < z else df_out.index[j], rts[i], rts[j])) for j in range(len(df_out)))] for i in range(len(df_out))]
        # (free glycosylamines do not set it: these accurate rows narrowed the windows, which lost the [M+Ca]2+ ions of high-mannose glycans, read as [M+H+K]2+
        # 4.5 mDa above them, with up to 85% of a glycan's area)
        own_end = df_out['reducing_end'].values != 'free glycosylamine' if 'reducing_end' in df_out.columns else np.ones(len(df_out), dtype = bool)
        calibration = ms1_mz_calibration(ms1, df_out['theo_mz'].values[own_end], df_out['RT'].values[own_end], df_out['charge'].values[own_end],
                                         mz_tolerance = mass_tolerance, accurate = accurate_ms1)
        # Neutral glycans can ionize largely as adducts of the mobile phase's anion and acidic ones hardly (ammonium bicarbonate, reduced N-glycans on PGC,
        # orbitrap survey scans: [M+HCO3-H]2- 0.67x of the [M-2H]2- of H4N4F1, 0.003x for H5N4S2), and DDA decided which adduct ions counted. The anion whose ions
        # the run's major neutral glycans show (at least a tenth of their own signal) is the run's: its ions, not fragmented ones alone, count for every peak they
        # follow, [M+2HCO3]2- among them (large neutral N-glycans ionize mostly as it)
        anion_shares = {}
        if run_anion is None and mode == 'negative':
            probe = [i for i in np.argsort(-np.nan_to_num(df_out['rel_abundance'].values.astype(float)), kind = 'stable')
                     if comps[i] is not None and not adducts[i] and offsets[i] == 0 and not acidic_count(df_out['composition'].iat[i])][:30]
            for anion in NEGATIVE_ADDUCTS if probe else []:
                found = []
                extract_xic_areas(ms1, df_out['theo_mz'].values[probe], rts[probe], charges = zs[probe], mz_tolerance = mass_tolerance, mz_calibration = calibration, mode = mode,
                                  adduct_ions = [anion_adduct_ions([zs[i]] + other_charges[i], anion) for i in probe], details = found)
                anion_shares[anion] = float(sum(o['area'] for d in found for o in d['others']) / max(sum(d['area'] for d in found), 1))
            run_anion = max(anion_shares, key = anion_shares.get) if anion_shares and max(anion_shares.values()) >= 0.1 else False
        adduct_ions = None
        if run_anion:
            # A row at an ion other than its (de)protonated one goes, as these ions now count for the peak they follow: it took the area of its own peak for whichever
            # glycan it was read as, and formate and bicarbonate are exact isobars with Hex and dHex swapped, so a bicarbonate adduct of a fucosylated glycan,
            # read as the formate adduct of the composition with a Hex for its Fuc, was lost or counted for that composition. (Rows of another reducing end carry no flag)
            plain_mz = np.array([(composition_to_mass(c, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) + (mass_tag or 0) + o - z * PROTON_MASS) / z
                                 if isinstance(c, dict) else m for c, o, z, m in zip(df_out['composition'], offsets, zs, df_out['theo_mz'].values)])
            keep = ~(adducts | (np.abs(df_out['theo_mz'].values - plain_mz) > 0.01))
            df_out, comps, zs, rts, neutral = df_out[keep], [c for c, k in zip(comps, keep) if k], zs[keep], rts[keep], neutral[keep]
            adducts, offsets = adducts[keep], offsets[keep]
            other_charges = [[] if comps[i] is None else [z for z in range(1, zs.max() + 1) if z != zs[i] and neutral[i] >= {1: 0, 2: 900, 3: 1500}.get(z, 3500)
                              and not any(comps[j] == comps[i] and zs[j] == z and offsets[j] == offsets[i] and abs(rts[j] - rts[i]) < rt_diff and (
                                  not apart or one_ms1_peak(ms1, df_out.index[i] if zs[i] < z else df_out.index[j], rts[i], rts[j])) for j in range(len(df_out)))] for i in range(len(df_out))]
            adduct_ions = [[] if comps[i] is None else anion_adduct_ions([zs[i]] + other_charges[i], run_anion) for i in range(len(df_out))]
            calibration = ms1_mz_calibration(ms1, df_out['theo_mz'].values, df_out['RT'].values, df_out['charge'].values,
                                             mz_tolerance = mass_tolerance, accurate = accurate_ms1)
        # A row of a lighter reducing end (an unreduced glycan, 2 Da below the reduced one) sums only its isotopes below the monoisotopic peak of the glycan
        # of the run's reducing end: its M+2 and M+3 are that glycan's M and M+1, which it would integrate a second time once folded into it
        isotopes = np.where(offsets < 0, np.clip(np.round(-offsets / ISOTOPE_SPACING) - 1, 0, 3), 3).astype(int)
        details = [] if xic_details else None
        xic_areas = extract_xic_areas(ms1, df_out['theo_mz'].values, df_out['RT'].values, charges = df_out['charge'].values,
                                      mz_tolerance = mass_tolerance, isotopes = isotopes, weights = df_out['rel_abundance'].values,
                                      mz_calibration = calibration, sample_prep = sample_prep, mode = mode, other_charges = other_charges,
                                      glycans = [k[0][0] if k else None for k in df_out['predictions']], details = details, adduct_ions = adduct_ions, adduct_peak = True)
        df_out.attrs['anion_shares'], df_out.attrs['run_anion'] = anion_shares, run_anion
        if (xic_areas > 0).any():
            df_out['rel_abundance'] = xic_areas
            df_out.attrs['ms1_calibration'] = calibration
            if details is not None:
                df_out['xic'] = [[d] for d in details]
            # One MS1 peak is one glycan. DDA fragments a broad or tailing peak again and again, and condense_dataframe chains spectra only within rt_diff of
            # an apex and cuts clusters at dips of the precursor intensity, which ion-trap survey scans make all along a PGC tail (a sialyl-T peak became ten
            # rows trailing its apex over 7 min, as neither the peak joins nor the tenfold tail rule take a tail that falls this steeply). The rows of a
            # composition and charge are therefore placed on the smoothed envelope trace of their ion (as extract_xic_areas takes and smooths it), each at the
            # maximum its RT climbs to, and a row joins a row with a higher maximum within 3 min, with its abundance and spectra, if it is that peak's tail
            # (its maximum later and at most half as high, the trace never below 0.6 of it in between) or if both have the same structure and no valley
            # below 0.7 of its maximum separates them. Isomers keep their rows where a valley separates them, co-eluting ones where the model names them
            # apart (the ground-truth audit's looser tail, down to 0.3 with an MS2 cosine >= 0.8, took real later isomers, whose spectra are as alike)
            # Accurate survey scans give condense_dataframe real precursor intensities to cut at, so its rows there are isomers that elute as shoulders of
            # one MS1 peak (high-mannose and sialyl linkage isomers, which the model names alike), and they stay; only the orphan test below runs there.
            # Not for permethylated glycans, whose isomers C18 separates by minutes (as the tail fold below has it) while their peaks are 2-3 min wide
            # and DDA re-triggers them every half minute, each trigger a row of the same structure on the same peak
            shift, half_width = calibration
            ab, ns, xc, sc = df_out.columns.get_loc('rel_abundance'), df_out.columns.get_loc('num_spectra'), df_out.columns.get_loc('xic'), df_out.columns.get_loc('scans')
            groups, into, keys1, orphans, climbed = {}, {}, None, set(), {}
            # Rows in the run's last tenth (from 0.9x the last MS2 RT in runs over 40 min) are where a column wash elutes contaminants and the background
            # rises: such a row needs a peak of its own ion as the orphan test below asks for one (within 0.5 min, twice the median over 2 min, or above
            # it with a valley below half towards a higher point), on its trace smoothed in time over the DDA span (0.05 min, at least 0.7 of the local
            # survey interval, which varies 30-fold in ion-trap methods), and its ion must be no background ion, at a quarter of that peak's height or
            # more during less than 0.25 of the span (an aminoxyTMT run's late glycans: at most 0.11; a contaminant fragmented 2164 times over a
            # run 0.74, wash readings of milk oligosaccharides and permethylated glycans 0.5-1.0). With accurate survey scans, whose trace holds only the
            # ion's own isotopes, an ion is background only where the trace's median over the span (weighted by the survey intervals) reaches a quarter
            # of that peak: a quarter of the span cut the late trisialylated isomers of PGC N-glycan runs (0.27-0.28), whose own earlier isomers stand
            # above a quarter of their small late peak for that long while the trace's median is 0. Ion-trap survey windows, a merged envelope over
            # 1.6 m/z, keep the quarter: there the median let through late wash readings (N-glycans in O-glycan runs, high-mannose glycans) at 0.25-0.5
            late = [i for i in range(len(df_out)) if late_window is not None and late_window[0] is not None and rts[i] >= late_window[0] and comps[i] is not None]
            # (its peak on the survey scans up to 2 min past the last MS2, as a glycan's apex can follow the last MS2 triggered on it)
            s0, s1 = (np.searchsorted(ms1[0], late_window[1]), np.searchsorted(ms1[0], late_window[2] + 2, side = 'right')) if late else (0, 0)
            if s1 - s0 >= 5:
                keys1 = np.repeat(np.arange(len(ms1[0])) * 1e4, np.diff(ms1[3]).astype(np.intp)) + ms1[1].astype(np.float64)
                order1 = np.argsort(keys1, kind = 'stable')
                keys1, cum1 = keys1[order1], np.concatenate([[0], np.cumsum(ms1[2][order1], dtype = np.float64)])
                t, b1 = ms1[0][s0:s1], np.arange(s0, s1) * 1e4
                steps = np.diff(t)
                dt = np.where(np.gradient(t) > 0, np.gradient(t), np.median(steps[steps > 0]) if (steps > 0).any() else 1.0)
                sigma = np.maximum(0.05, 0.7 * dt)
                lo, hi = np.searchsorted(t, t - 3 * sigma), np.searchsorted(t, t + 3 * sigma, side = 'right')
                # each scan's neighbours within 3 sigma (flat pairs of scan and neighbour), weighted by the Gaussian and the neighbour's interval
                counts = (hi - lo).astype(np.intp)
                at = np.repeat(np.arange(len(t), dtype = np.intp), counts)
                nb = np.arange(counts.sum(), dtype = np.intp) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(lo.astype(np.intp), counts)
                kernel = np.exp(-0.5 * ((t[nb] - t[at]) / sigma[at]) ** 2) * dt[nb]
                norm = np.bincount(at, kernel, len(t))
                span = t <= late_window[2]
                for i in late:
                    mz, sp = df_out['theo_mz'].values[i], ISOTOPE_SPACING / zs[i]
                    width = 0.5 * sp if half_width >= 0.2 * sp else max(half_width, 5e-6 * mz)
                    trace = sum(cum1[np.searchsorted(keys1, b1 + c + width)] - cum1[np.searchsorted(keys1, b1 + c - width)] for c in mz + shift + sp * np.arange(4))
                    sm = np.bincount(at, kernel * trace[nb], len(t)) / norm
                    height = 0.0
                    for j in np.flatnonzero(np.abs(t - rts[i]) <= 0.5):
                        if not (0 < j < len(sm) - 1 and sm[j] > sm[j - 1] and sm[j] >= sm[j + 1]):
                            continue
                        med = np.median(trace[np.abs(t - t[j]) <= 2])
                        higher = [h for h in (np.flatnonzero(sm[:j] > sm[j])[-1:], j + 1 + np.flatnonzero(sm[j + 1:] > sm[j])[:1]) if len(h)]
                        valley = max((sm[min(j, h[0]):max(j, h[0]) + 1].min() / sm[j] for h in higher), default = 0)
                        if sm[j] >= 2 * med or (sm[j] >= med and valley < 0.5):
                            height = max(height, sm[j])
                    if height <= 0 or dt[(sm >= 0.25 * height) & span].sum() >= (0.5 if accurate_ms1 else 0.25) * dt[span].sum():
                        orphans.add(i)
            # With accurate survey scans an adduct row ([M+Na]+, [M+Li]+ of permethylated glycans, the run's main ion) is placed and tested on its own ion,
            # with the rows of its composition, charge and adduct: skipped, its spectra on the flanks of peaks and in background stayed rows, which a model
            # that names many such spectra turned into dozens of false rows per run without any maximum of their ion (positive-mode permethylated runs).
            # On ion-trap survey scans, whose window of a metal adduct of permethylated milk oligosaccharides holds a broad background that drowns the
            # peaks of the run's weaker glycans, it is tested too but goes only beside a row of its ion that has a peak of its own (below)
            for i in range(len(df_out)):
                if comps[i] is not None and offsets[i] == 0 and df_out['predictions'].iloc[i]:
                    groups.setdefault((comps[i], zs[i], df_out['adduct'].iat[i] if adducts[i] else None), []).append(i)
            for (_, z, _), rows in groups.items():
                mz, sp = df_out['theo_mz'].values[rows[0]], ISOTOPE_SPACING / z
                s0, s1 = np.searchsorted(ms1[0], rts[rows].min() - 3.5), np.searchsorted(ms1[0], rts[rows].max() + 3.5, side = 'right')
                if s1 - s0 < 5:
                    continue
                if keys1 is None:
                    # every survey centroid keyed by scan and m/z, with cumulative intensities, so a window's trace over many scans is two searchsorted calls
                    keys1 = np.repeat(np.arange(len(ms1[0])) * 1e4, np.diff(ms1[3]).astype(np.intp)) + ms1[1].astype(np.float64)
                    order1 = np.argsort(keys1, kind = 'stable')
                    keys1, cum1 = keys1[order1], np.concatenate([[0], np.cumsum(ms1[2][order1], dtype = np.float64)])
                width, b1 = 0.5 * sp if half_width >= 0.2 * sp else max(half_width, 5e-6 * mz), np.arange(s0, s1) * 1e4
                trace = sum(cum1[np.searchsorted(keys1, b1 + c + width)] - cum1[np.searchsorted(keys1, b1 + c - width)] for c in mz + shift + sp * np.arange(4))
                t = ms1[0][s0:s1]
                # (the survey interval over the window of the composition's rows before the run's last tenth, and only up to its last MS2: ion-trap
                # methods scan MS1 only and 30x faster after it, and late rows whose window reached there smoothed the DDA part over 1.7 min, which made
                # every row of the composition an orphan; a late row also moved the interval of the window, which merged an isomer into its neighbour)
                ref = rts[rows]
                if late_window is not None and late_window[0] is not None and (ref < late_window[0]).any():
                    ref = ref[ref < late_window[0]]
                steps = np.diff(t[(t >= ref.min() - 3.5) & (t <= ref.max() + 3.5) & (t <= (np.inf if late_window is None else late_window[2]))])
                sigma = max(0.7, 0.05 / np.median(steps[steps > 0])) if (steps > 0).any() else 0.7
                kernel = np.exp(-0.5 * (np.arange(-int(3 * sigma), int(3 * sigma) + 1) / sigma) ** 2)
                sm = np.convolve(np.pad(trace, len(kernel) // 2, mode = 'edge'), kernel / kernel.sum(), mode = 'valid')
                # A row needs a peak of its own: DDA fragments a precursor m/z on the far flanks of its peaks and in background too, where the envelope
                # trace of its ion has no maximum within 0.5 min of the row, as the ground-truth audit takes them: above the trace's median over 2 min
                # around it, and twice that or with a valley below half its height towards the nearest higher point on either side (a bump on a
                # flank is none); such a row reports no chromatographic peak and goes. Accurate survey scans resolve minor isomers that elute on the
                # flank of a major one or within a hump of co-eluting ones (slow TOF cycles, PGC), whose maxima sit under the median the major one
                # raises: there a maximum also counts if it rises above the higher of its two valleys (towards the nearest higher point on either side,
                # at most 1 min out) by 5 times the noise of the smoothed trace (robust scatter of the raw trace about it within 0.5 min, through
                # the kernel), whereas a re-triggered PGC tail at 1-5% of its apex or an ion at the survey scans' detection limit only wiggles. A row
                # whose ion the survey scans do not show near it at all (outside their m/z range, a targeted run) is not tested. Accurate survey scans
                # come at irregular intervals (TOF methods put reference-only scans between full ones, DDA stretches them), so their trace is smoothed in
                # time (0.05 min, at least 0.7 of the local interval), not over a number of scans, which flattened maxima 0.3 min wide; where the
                # interval reaches 4 s the scan-to-scan steps are the peak's own shape, no noise, and any maximum counts. A peak wider than a minute (HILIC
                # over 2-3 h) is fragmented on both flanks more than 0.5 min from its apex: there the maximum the row's trace climbs to counts too if
                # the row stands at half its height or more
                if accurate_ms1:
                    dt = np.gradient(t)
                    dt = np.where(dt > 0, dt, np.median(dt[dt > 0]) if (dt > 0).any() else 1.0)
                    sig = np.maximum(0.05, 0.7 * dt)
                    lo, hi = np.searchsorted(t, t - 3 * sig), np.searchsorted(t, t + 3 * sig, side = 'right')
                    counts = (hi - lo).astype(np.intp)
                    at = np.repeat(np.arange(len(t), dtype = np.intp), counts)
                    nb = np.arange(counts.sum(), dtype = np.intp) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(lo.astype(np.intp), counts)
                    weights = np.exp(-0.5 * ((t[nb] - t[at]) / sig[at]) ** 2) * dt[nb]
                    norm = np.bincount(at, weights, len(t))
                    sm, gains = np.bincount(at, weights * trace[nb], len(t)) / norm, np.sqrt(np.bincount(at, weights ** 2, len(t))) / norm
                for i in rows:
                    if accurate_ms1 and not trace[np.abs(t - rts[i]) <= 0.5].any():
                        continue
                    js = list(np.flatnonzero(np.abs(t - rts[i]) <= 0.5))
                    if accurate_ms1:
                        a = a0 = int(np.clip(np.searchsorted(t, rts[i]), 0, len(t) - 1))
                        while 0 < a < len(sm) - 1 and max(sm[a - 1], sm[a + 1]) > sm[a]:
                            a += 1 if sm[a + 1] > sm[a - 1] else -1
                        js += [a] if sm[a0] >= 0.5 * sm[a] else []
                    for j in js:
                        if not (0 < j < len(sm) - 1 and sm[j] > sm[j - 1] and sm[j] >= sm[j + 1]):
                            continue
                        # Accurate survey scans hold only the ion's own isotopes, so at the detection limit its trace is empty in most scans and a single
                        # centroid in one scan (noise, or a spike of another ion within the window) stands as a maximum above a median of 0; a chromatographic
                        # peak spans several survey scans, so a maximum counts only where the ion shows in two of them within the smoothing kernel (not two
                        # adjacent ones: methods that alternate survey scans of two kinds, polarity switching, show an ion in every other one)
                        if accurate_ms1 and (trace[np.abs(t - t[j]) <= 3 * sig[j]] > 0).sum() < 2:
                            continue
                        med = np.median(trace[np.abs(t - t[j]) <= 2])
                        higher = [h for h in (np.flatnonzero(sm[:j] > sm[j])[-1:], j + 1 + np.flatnonzero(sm[j + 1:] > sm[j])[:1]) if len(h)]
                        valley = max((sm[min(j, h[0]):max(j, h[0]) + 1].min() / sm[j] for h in higher), default = 0)
                        if not accurate_ms1:
                            # On ion-trap survey scans the maximum stands at twice the background, the trace within 2 min outside its own peak (down to half
                            # its height, or to the valley towards a neighbouring maximum): a peak wider than a minute (slow LTQ cycles, PGC) raised the
                            # 2-min median it was measured against itself, and the valley clause that let such peaks through took any wiggle of a trace at
                            # its noise level, whose windows of half a spacing per isotope fluctuate by a third from scan to scan and dip below half between
                            # wiggles (rows passing by the clause alone: 629 false against 112 true over the ion-trap runs of the test sets, at any
                            # signal-to-noise or width), whatever the number of spectra: a bar of 1.75x for rows fragmented three times or more kept two false rows for
                            # each true one over the ion-trap runs of the test sets, at any spectrum count or confidence
                            before = np.flatnonzero((sm[:j] < 0.5 * sm[j]) | (sm[:j] > sm[1:j + 1]))
                            after = j + 1 + np.flatnonzero((sm[j + 1:] < 0.5 * sm[j]) | (sm[j + 1:] > sm[j:-1]))
                            outside = (np.abs(t - t[j]) <= 2) & ((np.arange(len(t)) <= before.max(initial = -1)) | (np.arange(len(t)) >= after.min(initial = len(t))))
                            if sm[j] >= 2 * (np.median(trace[outside]) if outside.sum() >= 3 else med):
                                break
                            continue
                        if sm[j] >= 2 * med or (sm[j] >= med and valley < 0.5):
                            break
                        if accurate_ms1:
                            near = np.flatnonzero(np.abs(t - t[j]) <= 1)
                            left = max([near[0]] + [h[0] for h in higher if h[0] < j])
                            right = min([near[-1]] + [h[0] for h in higher if h[0] > j])
                            # (the kernel's gain at most down to 0.64, its gain where scans come every 4.3 s: denser survey scans average away the
                            # scatter from scan to scan that the noise is read from, but not what moves the trace over seconds, so with the gain over all of
                            # them the bar fell with the interval, and at 1-2 s it passed undulations a few percent high on tails and flat stretches)
                            noise = 1.4826 * np.median(np.abs(trace - sm)[np.abs(t - t[j]) <= 0.5]) * max(gains[j], 0.64) if sig[j] > 0.7 * dt[j] else 0.0
                            if sm[j] - max(sm[left:j + 1].min(), sm[j:right + 1].min()) > 5 * noise:
                                break
                    else:
                        orphans.add(i)
                # On ion-trap survey scans the window of a metal adduct holds a broad background that can drown a weak glycan's only peak (sodiated
                # permethylated milk oligosaccharides at 1.3-1.9x it), so adduct rows go only where another row of their composition, charge and
                # adduct has a peak of its own: the trace shows that ion's peaks, and a row without one is a re-trigger (targeted MS2 of a standard
                # every cycle, [M+2Li]2+ readings of high-mannose glycans at RTs their ion is flat)
                if not accurate_ms1 and adducts[rows[0]] and not set(rows) - orphans:
                    orphans -= set(rows)
                tails, rows = [i for i in rows if i in orphans], [i for i in rows if i not in orphans]
                if not rows or (accurate_ms1 and 'permethylated' not in sample_prep):
                    continue
                apex = {}
                for i in rows:
                    a = int(np.clip(np.searchsorted(t, rts[i]), 0, len(t) - 1))
                    while 0 < a < len(sm) - 1 and max(sm[a - 1], sm[a + 1]) > sm[a]:
                        a += 1 if sm[a + 1] > sm[a - 1] else -1
                    apex[i] = a
                    # ... and a row reports the RT of that maximum, its peak's: DDA fragments a peak on its flanks, often only there (dynamic exclusion over
                    # a peak of 1-4 min), and the RT of a cluster's most intense spectrum lay up to 1.5 min down the flank
                    climbed[i] = round(float(t[a]), 2)
                # ... and a row without a maximum of its own whose trace climbs to the maximum of a row of its structure was fragmented on that peak's tail,
                # whose spectra and abundance count for that row instead of going with it
                for b in tails:
                    a = int(np.clip(np.searchsorted(t, rts[b]), 0, len(t) - 1))
                    while 0 < a < len(sm) - 1 and max(sm[a - 1], sm[a + 1]) > sm[a]:
                        a += 1 if sm[a + 1] > sm[a - 1] else -1
                    heads = [i for i in rows if apex[i] == a and df_out['predictions'].iloc[i][0][0] == df_out['predictions'].iloc[b][0][0]]
                    if heads:
                        into[b] = max(heads, key = lambda i: df_out.iat[i, ab])
                # (by the first of its predictions or by the structure it reports, which augment_predictions can make another of them: two rows reporting one
                # structure on one maximum stayed two rows)
                top1 = {i: (df_out['predictions'].iloc[i][0][0], df_out['top1_pred'].iat[i]) for i in rows}
                for b in rows:
                    tail = {a: t[apex[b]] > t[apex[a]] and sm[apex[a]] >= 2 * sm[apex[b]] for a in rows}
                    heads = [a for a in rows if (sm[apex[a]], df_out.iat[a, ab]) > (sm[apex[b]], df_out.iat[b, ab]) and abs(t[apex[a]] - t[apex[b]]) <= 3 and
                             (tail[a] or top1[a][0] == top1[b][0] or top1[a][1] == top1[b][1]) and sm[min(apex[a], apex[b]):max(apex[a], apex[b]) + 1].min() >= (0.6 if tail[a] else 0.7) * sm[apex[b]]]
                    if heads:
                        into[b] = max(heads, key = lambda a: (sm[apex[a]], df_out.iat[a, ab]))
            for b in into:
                a = into[b]
                while a in into:
                    a = into[a]
                df_out.iat[a, ab] += df_out.iat[b, ab]
                df_out.iat[a, ns] += df_out.iat[b, ns]
                df_out.iat[a, xc] = df_out.iat[a, xc] + df_out.iat[b, xc]
                df_out.iat[a, sc] = df_out.iat[a, sc] + df_out.iat[b, sc]
            for i, rt in climbed.items():
                df_out.iat[i, df_out.columns.get_loc('RT')] = rt
            df_out = df_out.iloc[[k for k in range(len(df_out)) if k not in into and k not in orphans]]
            # A row whose composition is a co-eluting row's with two dHex for a Neu5Ac (or Hex + dHex for a Neu5Gc), 1.02 Da heavier at the same charge, is
            # mostly that row's 13C peak read as the heavier isobar, and sometimes the reverse (the light row the heavy glycan's ion read 1 Da low). Ion traps
            # merge their isotopes, the light glycan's M+1 and M+2 outweigh its M above ~2.5 kDa at z = 2, and the MS2 of the two fit both compositions, so
            # neither spectra nor the precursor intensities deduplicate_predictions compares tell them apart (31 such pairs in our test runs, 17 of them a
            # true light row with a false heavy one). The intensity-weighted center of the whole isotope envelope does: it lies 1.02 / z higher for the heavy
            # glycan alone. Centers are taken relative to the run's offset, the median offset of the other rows' envelope centers from their compositions'
            # isotope patterns (a z = 1 calibration is often missing and ion-trap readings move by up to 0.2 m/z); a pair whose envelope sits within a third
            # of the way from one glycan's pattern keeps that row, which takes the other's spectra (not its abundance, the same envelope's isotopes). Singly
            # charged pairs, resolved on every instrument, are judged by peaks (BSM's Hex1HexNAc2Neu5Gc1 894.32 is a glycan 0.3 min before a 40x stronger
            # Hex2HexNAc2dHex1 [M-H]-, which the envelope center took it for)
            isobar_deltas = ({'dHex': 2, 'Neu5Ac': -1}, {'Hex': 1, 'dHex': 1, 'Neu5Gc': -1})
            comps2, zs2, rts2, mzs2 = list(df_out['composition']), np.abs(df_out['charge'].values).astype(int), df_out['RT'].values, df_out['theo_mz'].values
            pairs = [(i, k) for i in range(len(df_out)) for k in range(len(df_out)) if i != k and isinstance(comps2[i], dict) and isinstance(comps2[k], dict)
                     and zs2[i] == zs2[k] and abs(rts2[i] - rts2[k]) <= 0.3 and abs(mzs2[k] - mzs2[i] - 1.0204 / zs2[i]) < 0.01
                     and any(all(comps2[k].get(r, 0) - comps2[i].get(r, 0) == d.get(r, 0) for r in set(comps2[k]) | set(comps2[i]) | set(d)) for d in isobar_deltas)]
            if pairs:

                def envelope_centre(mz, z, rt):
                    # intensity-weighted mean m/z of the survey centroids from 0.45 / z below an ion to 5.5 / z above it, over 0.15 min around rt
                    num, den = 0.0, 0.0
                    for s in range(np.searchsorted(ms1[0], rt - 0.15), np.searchsorted(ms1[0], rt + 0.15, side = 'right')):
                        m, v = ms1[1][ms1[3][s]:ms1[3][s + 1]], ms1[2][ms1[3][s]:ms1[3][s + 1]]
                        a, b = np.searchsorted(m, mz - 0.45 / z), np.searchsorted(m, mz + 5.5 / z)
                        num, den = num + float(np.dot(m[a:b].astype(np.float64), v[a:b])), den + float(v[a:b].sum())
                    return num / den if den > 0 else np.nan

                def isotope_pattern(comp):
                    # relative abundances of a composition's isotope peaks M, M+1, ... from its elemental formula (None without one)
                    try:
                        formula = get_formula(comp, sample_prep = DEUTERATED_PREPS.get(sample_prep, sample_prep))
                    except ValueError:
                        return None
                    return isotope_distribution(formula, 12)

                def peak_sum(mz, rt):
                    # summed survey intensity within 0.3 m/z of an ion over 0.15 min around rt
                    total = 0.0
                    for s in range(np.searchsorted(ms1[0], rt - 0.15), np.searchsorted(ms1[0], rt + 0.15, side = 'right')):
                        m = ms1[1][ms1[3][s]:ms1[3][s + 1]]
                        total += float(ms1[2][ms1[3][s]:ms1[3][s + 1]][np.searchsorted(m, mz - 0.3):np.searchsorted(m, mz + 0.3)].sum())
                    return total

                def pattern_centre(comp, mz, z, ref):
                    # mean m/z of a composition's isotope pattern (monoisotopic at mz) within the window envelope_centre sums around ref
                    dist = isotope_pattern(comp)
                    if dist is None:
                        return np.nan
                    pos = mz + ISOTOPE_SPACING / z * np.arange(len(dist))
                    inside = (pos >= ref - 0.45 / z) & (pos <= ref + 5.5 / z)
                    return float(np.dot(pos[inside], dist[inside]) / dist[inside].sum())

                paired = {x for p in pairs for x in p}
                refs = [i for i in np.argsort(-np.nan_to_num(df_out['rel_abundance'].values.astype(float)), kind = 'stable') if isinstance(comps2[i], dict) and i not in paired][:30]
                offs = [c - e for c, e in ((envelope_centre(mzs2[i], zs2[i], rts2[i]), pattern_centre(comps2[i], mzs2[i], zs2[i], mzs2[i])) for i in refs)
                        if np.isfinite(c) and np.isfinite(e)]
                off = float(np.median(offs)) if len(offs) >= 5 else shift
                isobar_into = {}
                for i, k in pairs:
                    if i in isobar_into or k in isobar_into:
                        continue
                    if zs2[i] == 1:
                        # singly charged ions are resolved, and a glycan 1 Da lighter is no misreading of one: the heavy row is the light glycan's M+1
                        # if its peak (at its own RT) is at most 1.5x what the light glycan's peak there predicts, else both are glycans. The peaks are read
                        # at the run's calibration of singly charged ions where it has one (finalise's ppm step above), not at the envelope centres' offset,
                        # which multiply charged ions set: an ion-trap run whose envelopes sat 0.25 m/z high read its [M-H]- ions 0.18 low, the 0.3 m/z
                        # window missed the light glycan's peak, and every heavy row (13C peaks of Neu5Ac O-glycans read as two dHex) stayed a glycan
                        dist = isotope_pattern(comps2[i])
                        if dist is None or len(dist) < 2:
                            continue
                        z1 = off if offset is None else offset
                        at_heavy, heavy_peak = peak_sum(mzs2[i] + z1, rts2[k]), peak_sum(mzs2[k] + z1, rts2[k])
                        if heavy_peak <= 1.5 * at_heavy * dist[1] / dist[0]:
                            isobar_into[k] = i
                        continue
                    light, heavy = pattern_centre(comps2[i], mzs2[i], zs2[i], mzs2[i]), pattern_centre(comps2[k], mzs2[k], zs2[i], mzs2[i])
                    frac = (envelope_centre(mzs2[i], zs2[i], (rts2[i] + rts2[k]) / 2) - off - light) / (heavy - light)
                    if frac <= 1 / 3:
                        isobar_into[k] = i
                    elif frac >= 2 / 3:
                        isobar_into[i] = k
                for b in isobar_into:
                    a = isobar_into[b]
                    while a in isobar_into:
                        a = isobar_into[a]
                    df_out.iat[a, ns] += df_out.iat[b, ns]
                    df_out.iat[a, sc] = df_out.iat[a, sc] + df_out.iat[b, sc]
                df_out = df_out.iloc[[k for k in range(len(df_out)) if k not in isobar_into]]
    if mode == 'positive' and 'adduct' in df_out.columns and 'rt_range' in df_out.columns:
        # In positive mode a glycan's metal adduct ([M+K+H]2+, [M+Na+H]2+) can dominate its (de)protonated ion, whose weak, noisy precursor intensities then
        # split one chromatographic peak into several clusters; (de)protonated rows of a composition inside the RT span of one of its adduct clusters are
        # one peak, reported by the row closest to that cluster's apex, if the adduct dominates them
        # (as bool: an empty run's object mask selected columns instead of rows, and the result lost every column)
        plain = ~df_out['adduct'].apply(lambda a: isinstance(a, str)).values.astype(bool)
        comps = [stringify_dict(c) if isinstance(c, dict) else None for c in df_out['composition']]
        rts, ranges = df_out['RT'].values, df_out['rt_range'].values
        ab, ns, xc = df_out.columns.get_loc('rel_abundance'), df_out.columns.get_loc('num_spectra'), df_out.columns.get_loc('xic')
        sc = df_out.columns.get_loc('scans')
        merged = set()
        for i in sorted(np.flatnonzero(~plain), key = lambda i: -df_out.iat[i, ab]):
            if comps[i] is None or not isinstance(ranges[i], tuple):
                continue
            inside = [j for j in np.flatnonzero(plain) if j not in merged and comps[j] == comps[i] and ranges[i][0] <= rts[j] <= ranges[i][1]]
            if len(inside) > 1 and df_out.iat[i, ab] >= sum(df_out.iat[j, ab] for j in inside):
                keep = min(inside, key = lambda j: abs(rts[j] - rts[i]))
                for j in inside:
                    if j != keep:
                        df_out.iat[keep, ab] += df_out.iat[j, ab]
                        df_out.iat[keep, ns] += df_out.iat[j, ns]
                        df_out.iat[keep, xc] = df_out.iat[keep, xc] + df_out.iat[j, xc]
                        df_out.iat[keep, sc] = df_out.iat[keep, sc] + df_out.iat[j, sc]
                        merged.add(j)
        df_out = df_out.iloc[[k for k in range(len(df_out)) if k not in merged]]
    df_out = df_out.drop(columns = ['rt_range'], errors = 'ignore')
    if accurate_ms1 and len(df_out) > 1:
        # The instrument's monoisotopic pick of a large multiply charged glycan is sometimes its 13C peak, which then reads as a composition one or two isotope
        # spacings heavier (HexNAc7Hex8Neu5Ac2 for the M+2 of HexNAc5Hex6dHex1Neu5Ac4, 1.3 mDa apart), while a co-eluting charge state of the glycan shows its
        # true mass: such a row joins the row of that charge state (within 20 ppm of its neutral mass plus the spacings), whose abundance and spectra it adds.
        # Only if it lies nearer that position than the isobar's (two dHex for a Neu5Ac, Hex + dHex for a Neu5Gc, 1.0204 Da instead of 1.0034:
        # 8 ppm at 2.1 kDa, inside the 20 ppm), which is another glycan: a difucosylated N-glycan's [M+2H]2+ on its own PGC peak 0.5 min before its
        # sialylated isobar's [M+3H]3+ was folded into that row as its 13C peak. The isobar's offset follows the sample: permethylation moves it 13 Da
        # away, while ethyl esterification with amidation makes an a2-3 sialic acid an amide 2.0044 Da below two dHex, 1 ppm from two spacings.
        # Only where the precursors were refined on the survey scans that were read (read from the MS2 headers alone, an xlsx of standards, the 13C
        # picks of a sialylated glycan scatter across the midpoint of the two positions)
        sign = -1 if mode == 'negative' else 1
        refined = ms1 is not None and len(ms1[0]) > 0
        isobars = {composition_to_mass(rest, sample_prep = sample_prep) - composition_to_mass(c, sample_prep = sample_prep, sialic_derivatization = sialic_derivatization)
                   for rest, sia in (({'dHex': 2}, {'Neu5Ac': 1}), ({'Hex': 1, 'dHex': 1}, {'Neu5Gc': 1}))
                   for c in ([sia] if sialic_derivatization is None else sialic_linkage_splits(sia, sialic_derivatization = sialic_derivatization))}
        zs = np.abs(df_out['charge'].values)
        neutral = (df_out.index.values - sign * PROTON_MASS) * zs
        rts = df_out['RT'].values
        ab, ns, xc = df_out.columns.get_loc('rel_abundance'), df_out.columns.get_loc('num_spectra'), df_out.columns.get_loc('xic')
        sc = df_out.columns.get_loc('scans')
        folded = set()
        for i in range(len(df_out)):
            partners = [j for j in range(len(df_out)) if j != i and j not in folded and zs[j] != zs[i] and abs(rts[j] - rts[i]) < rt_diff and any(
                abs(neutral[i] - n * ISOTOPE_SPACING - neutral[j]) <= 2e-5 * neutral[i] and (not refined or abs(neutral[i] - n * ISOTOPE_SPACING - neutral[j]) <
                min(abs(neutral[i] - m * ISOTOPE_SPACING - d - neutral[j]) for m in range(n) for d in isobars)) for n in (1, 2))]
            if partners:
                j = min(partners, key = lambda j: abs(rts[j] - rts[i]))
                df_out.iat[j, ab] += df_out.iat[i, ab]
                df_out.iat[j, ns] += df_out.iat[i, ns]
                df_out.iat[j, xc] = df_out.iat[j, xc] + df_out.iat[i, xc]
                df_out.iat[j, sc] = df_out.iat[j, sc] + df_out.iat[i, sc]
                folded.add(i)
        df_out = df_out.iloc[[k for k in range(len(df_out)) if k not in folded]]
    # Glycosylaminitol rows, side products folded into their glycan's row below, stay out of the charge-state and ion-form merges, where one took a
    # co-eluting charge state of its alditol along and, without another row of that glycan to fold into, lost it
    side = np.isin(df_out['reducing_end'].values, ('glycosylaminitol', 'free glycosylamine')) if 'reducing_end' in df_out.columns else np.zeros(len(df_out), dtype = bool)
    df_side, df_out = df_out[side], df_out[~side]
    df_out = combine_charge_states(df_out, ms1 = ms1 if accurate_ms1 and not ion_trap else None, envelope = 'permethylated' in sample_prep)
    df_out = combine_adduct_species(df_out, rt_diff = rt_diff, mode = mode, isomers_apart = accurate_ms1 and not ion_trap)
    if len(df_side):
        df_out = pd.concat([df_out, df_side]).sort_index(kind = 'stable')
    if mode == 'negative' and 'adduct' in df_out.columns:
        # An anion adduct without a co-eluting (de)protonated ion of its composition is not reported: adduct readings only fill precursors that no
        # (de)protonated composition explains, formate and bicarbonate are exact isobars with Hex and dHex (or Neu5Ac and Neu5Gc) swapped, and [M+2Acetate]2-
        # sits on the bicarbonate reading of a composition one Hex + HexNAc heavier; each such row of the test sets was a false positive (GPST000054 832.84,
        # GPST000302 617.31 and 860.26, GPST000374 N 779.27, GPST000596 941.38)
        df_out = df_out[~df_out['adduct'].apply(lambda a: isinstance(a, str)).values.astype(bool)]
    if mode == 'positive' and (sample_prep in ('permethylated', 'deuteropermethylated') or (sample_prep == 'underivatized' and sialic_derivatization is None and accurate_ms1)) and len(df_out):
        # An NH4+ in place of a proton (NH3, 17.0265 Da) weighs 11.2 mDa more than Hex + dHex in place of a Neu5Ac (17.0153 Da, permethylated alike, as
        # the methyls cancel), so the [M+NH4+2H]3+ of A2G2S2 (935.16, 60% of its [M+3H]3+ in serum) reads as Hex6HexNAc4dHex1Neu5Ac1 [M+3H]3+: a row whose
        # composition is that of a co-eluting, at least as abundant row with k Hex + dHex in place of k Neu5Ac (k up to its charge) is that row's NH4+
        # adduct, and counts for it. The adduct sits k x 11.2 mDa / z above the reading's own ion, 4-6 ppm at z = 2-3, inside the precursor tolerance and
        # the scatter of the run's ppm errors, so only the apex tells them apart: an adduct forms in the source and peaks with its ion (an A3G3S3
        # alditol's [M+NH4+2H]3+, read as Hex7HexNAc5Neu5Ac2dHex1, at the same RT in ammonium-buffered HILIC), while Lewis x-carrying brain N-glycans
        # elute 0.4-1 min from their sialylated near-isobars and are real. Underivatized, where the adduct's offset exceeds the half-width of the run's
        # composition window, the precursor tells them apart too: a row read nearer its own m/z than the adduct's (after the run's calibration centre) is
        # the glycan itself (fucosylated N-glycans of a TOF run beside their sialylated isobars, read at -1..+1.5 ppm with the adduct 6.3 ppm above).
        # Permethylated glycans on C18 tail for minutes and DDA samples the tail, so an adduct's row can lie up to rt_diff from its ion's (1 min on 2 h
        # gradients), and a fucosylated glycan 0.3 min from its sialylated isobar on a short gradient is folded too; a narrower window, the precursor test
        # (orbitrap adducts read 1.8-3.8 ppm above their composition, at a 3 ppm half-width) and the correlation of the two ions' MS1 traces (r >= 0.97
        # for adducts there, but below 0.8 for 21 of 57 folds on long gradients, 20 of them rows without ground truth) each returned more false positives
        # than glycans
        deviation = None
        if sample_prep == 'underivatized' and window is not None:
            deviation = (df_out.index.values - df_out['theo_mz'].values) / df_out['theo_mz'].values * 1e6 - window[0]
            half_ppm = np.maximum(window[1], 3000 / df_out.index.values.astype(float))
            nh4_shift = mass_dict['NH4+'] - PROTON_MASS - (mass_dict['Hex'] + mass_dict['dHex'] - mass_dict['Neu5Ac'])
        window = rt_diff if sample_prep != 'underivatized' else 0.3
        comps = [c if isinstance(c, dict) else {} for c in df_out['composition']]
        keys = [stringify_dict(c) for c in comps]
        rts, zs = df_out['RT'].values, np.abs(df_out['charge'].values)
        ab, ns, xc = df_out.columns.get_loc('rel_abundance'), df_out.columns.get_loc('num_spectra'), df_out.columns.get_loc('xic')
        sc = df_out.columns.get_loc('scans')
        folded = set()
        for i in sorted(range(len(df_out)), key = lambda i: df_out.iat[i, ab]):
            c = comps[i]
            for k in range(1, min(c.get('Hex', 0), c.get('dHex', 0), zs[i]) + 1):
                gap = k * nh4_shift / zs[i] / df_out['theo_mz'].iat[i] * 1e6 if deviation is not None else 0.0
                if deviation is not None and gap > half_ppm[i] and deviation[i] < gap / 2:
                    continue
                target = stringify_dict({m: n for m, n in {**c, 'Hex': c['Hex'] - k, 'dHex': c['dHex'] - k, 'Neu5Ac': c.get('Neu5Ac', 0) + k}.items() if n})
                partners = [j for j in range(len(df_out)) if j != i and j not in folded and keys[j] == target and abs(rts[j] - rts[i]) <= window
                            and df_out.iat[j, ab] >= df_out.iat[i, ab]]
                if partners:
                    j = min(partners, key = lambda j: abs(rts[j] - rts[i]))
                    df_out.iat[j, ab] += df_out.iat[i, ab]
                    df_out.iat[j, ns] += df_out.iat[i, ns]
                    df_out.iat[j, xc] = df_out.iat[j, xc] + df_out.iat[i, xc]
                    df_out.iat[j, sc] = df_out.iat[j, sc] + df_out.iat[i, sc]
                    folded.add(i)
                    break
        df_out = df_out.iloc[[k for k in range(len(df_out)) if k not in folded]]
    if sample_prep in ('permethylated', 'deuteropermethylated') and len(df_out):
        # Permethylated glycans on C18 tail for minutes and DDA keeps sampling the tail, so a row within 3 min of an at least 5x more abundant row of its
        # composition is that peak's tail and counts for it; its isomers on C18 (sialic acid linkages) elute 6-7 min apart
        comps = [stringify_dict(c) if isinstance(c, dict) else None for c in df_out['composition']]
        rts = df_out['RT'].values
        ab, ns, xc = df_out.columns.get_loc('rel_abundance'), df_out.columns.get_loc('num_spectra'), df_out.columns.get_loc('xic')
        sc = df_out.columns.get_loc('scans')
        folded = set()
        for i in sorted(range(len(df_out)), key = lambda i: df_out.iat[i, ab]):
            partners = [j for j in range(len(df_out)) if j != i and j not in folded and comps[i] is not None and comps[j] == comps[i] and abs(rts[j] - rts[i]) <= 3
                        and df_out.iat[j, ab] >= 5 * df_out.iat[i, ab]]
            if partners:
                j = max(partners, key = lambda j: df_out.iat[j, ab])
                df_out.iat[j, ab] += df_out.iat[i, ab]
                df_out.iat[j, ns] += df_out.iat[i, ns]
                df_out.iat[j, xc] = df_out.iat[j, xc] + df_out.iat[i, xc]
                df_out.iat[j, sc] = df_out.iat[j, sc] + df_out.iat[i, sc]
                folded.add(i)
        df_out = df_out.iloc[[k for k in range(len(df_out)) if k not in folded]]
    if mode == 'positive' and 'adduct' in df_out.columns:
        # In positive mode a metal adduct ion ([M+K+H]2+, [M+Na+H]2+, [M+2Na]2+, ...) is reported by the co-eluting (de)protonated ion of its composition,
        # which takes its abundance and spectra count, whichever isomer each was given; without one it is no glycan peak, unless it is one of the run's own
        # charge carriers (adducts)
        # (as bool: an empty run's object mask selected columns instead of rows, and the result lost every column)
        plain = ~df_out['adduct'].apply(lambda a: isinstance(a, str)).values.astype(bool)
        comps = [stringify_dict(c) if isinstance(c, dict) else None for c in df_out['composition']]
        rts, ab, ns, xc = df_out['RT'].values, df_out.columns.get_loc('rel_abundance'), df_out.columns.get_loc('num_spectra'), df_out.columns.get_loc('xic')
        sc = df_out.columns.get_loc('scans')
        plain_ions, nh4_share = plain.copy(), None
        for i in np.flatnonzero(~plain):
            partners = [j for j in np.flatnonzero(plain) if comps[i] is not None and comps[j] == comps[i] and abs(rts[j] - rts[i]) <= rt_diff]
            if partners:
                j = min(partners, key = lambda j: abs(rts[j] - rts[i]))
                df_out.iat[j, ab] += df_out.iat[i, ab]
                df_out.iat[j, ns] += df_out.iat[i, ns]
                df_out.iat[j, xc] = df_out.iat[j, xc] + df_out.iat[i, xc]
                df_out.iat[j, sc] = df_out.iat[j, sc] + df_out.iat[i, sc]
            # (and, permethylated, unless it is an NH4+ ion: it is read after protons, so only where no protonated composition fits, and permethylated
            # glycans take the mobile phase's cations, so an ammonium-buffered run shows them as [M+H+NH4]2+ / [M+2NH4]2+ beside 1-5% [M+2H]2+)
            elif df_out['adduct'].iat[i] in RUN_ADDUCTS.get() or (df_out['adduct'].iat[i] == 'NH4+' and sample_prep in ('permethylated', 'deuteropermethylated')):
                # ... with accurate survey scans, unless under half of the survey signal within 1 m/z of its precursor (summed over 0.15 min around it) is
                # its composition's (M to M+4 of its ions of that charge with protons and the run's and usual adducts; further 13C peaks, under 2% of
                # a 2 kDa permethylated glycan's, fall on other molecules: Hex5HexNAc3dHex1 [M+H+NH4]2+ M+6 is Man7 [M+2NH4]2+): a quadrupole isolates
                # that whole window, so the spectrum is mostly another molecule's, whose fragments the carrier reading then explained. Only the run's
                # carriers are read before protons, so their readings take chance matches in the shadow of strong ions (permethylated N-glycans whose NH4+
                # ions dominate: Hex5HexNAc3dHex1 [M+Na+H]2+ 1000.00 beside Man7 [M+2NH4]2+ 1000.53 at 11-44x, its spectra Man7's); its own other ions
                # are the same glycan (Man7 [M+Na+H]2+ 994.49 among the 13C peaks of its [M+H+NH4]2+)
                own = total = 0.0
                if accurate_ms1 and ms1 is not None and isinstance(df_out['composition'].iat[i], dict):
                    z = abs(int(df_out['charge'].iat[i]))
                    mass = composition_to_mass(df_out['composition'].iat[i], sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) + (
                        mass_tag or 0) + (df_out['re_offset'].iat[i] if 're_offset' in df_out.columns else 0)
                    ladders = (np.array([mass + sum(c) for c in combinations_with_replacement([PROTON_MASS] + [carrier_mass(a) for a in get_adduct_list(mode) if a in mass_dict], z)])[:, None]
                               + ISOTOPE_SPACING * np.arange(5)).ravel() / z
                    for si in range(np.searchsorted(ms1[0], rts[i] - 0.15), np.searchsorted(ms1[0], rts[i] + 0.15, side = 'right')):
                        scan_mzs, scan_ints = ms1[1][ms1[3][si]:ms1[3][si + 1]], ms1[2][ms1[3][si]:ms1[3][si + 1]]
                        lo, hi = np.searchsorted(scan_mzs, df_out.index[i] - 1), np.searchsorted(scan_mzs, df_out.index[i] + 1)
                        own += scan_ints[lo:hi][(np.abs(scan_mzs[lo:hi, None] - ladders[None, :]) <= 15e-6 * df_out.index[i]).any(axis = 1)].sum()
                        total += scan_ints[lo:hi].sum()
                plain[i] = not total or own >= 0.5 * total
                # ... and, with accurate survey scans, unless an [M+NH4]+ stands over ten times further above its composition's [M+H]+ at that time than
                # any singly charged glycan of the run: NH4+ and H+ charge one molecule in proportions the run's mobile phase sets for its glycans alike
                # (NH4+ / H+ 0-1.4 over every glycan of a permethylated run), so an ion read as [M+NH4]+ with hardly any [M+H]+ (at 1/250) is
                # another molecule at its m/z, whose fragments are unlike the glycan's
                if plain[i] and accurate_ms1 and ms1 is not None and len(ms1[0]) and df_out['adduct'].iat[i] == 'NH4+' and 'NH4+' not in RUN_ADDUCTS.get() and (
                        abs(int(df_out['charge'].iat[i])) == 1):
                    if nh4_share is None:
                        shares = []
                        for j in np.flatnonzero(plain_ions & (np.abs(df_out['charge'].values) == 1)):
                            if (h := ion_trace(ms1, df_out['theo_mz'].iat[j], rts[j], half_width = 0.15).max(initial = 0)) > 0:
                                shares.append(ion_trace(ms1, df_out['theo_mz'].iat[j] + mass_dict['NH4+'] - PROTON_MASS, rts[j], half_width = 0.15).max(initial = 0) / h)
                        nh4_share = max(shares, default = np.inf)
                    ammonium = ion_trace(ms1, df_out['theo_mz'].iat[i], rts[i], half_width = 0.15).max(initial = 0)
                    proton = ion_trace(ms1, df_out['theo_mz'].iat[i] - mass_dict['NH4+'] + PROTON_MASS, rts[i], half_width = 0.15).max(initial = 0)
                    plain[i] = not (np.isfinite(nh4_share) and ammonium > 10 * nh4_share * proton)
        df_out = df_out[plain]
    if not accurate_ms1 and len(df_out):
        # Survey scans that do not resolve the isotopes of a multiply charged ion merge its envelope into one centroid a varying fraction of a spacing above
        # the monoisotopic peak (0.25-0.45 m/z for [M-2H]2- glycans of 1.5-2.5 kDa), which is no m/z of the ion and, as a neutral mass, up to a Da off: a row
        # with a composition is reported at the monoisotopic m/z of its ion, from which the adduct and reducing-end rows below are moved on (ppm_error keeps
        # the error of the precursor as measured). Not in the run's z = 1 calibration: the monoisotopic picks among such rows read the theoretical m/z where
        # the singly charged rows of the run read 0.1-0.15 low
        zs = np.abs(df_out['charge'].values)
        theo = df_out['theo_mz'].values - (df_out['re_offset'].values / zs if 're_offset' in df_out.columns else 0)
        df_out.index = pd.Index(np.where((zs > 1) & df_out['ppm_error'].notna().values, theo, df_out.index.values), name = df_out.index.name)
    df_out = df_out.drop(columns = ['theo_mz'])
    if 'adduct' in df_out.columns and sialic_derivatization is None:
        # A species seen only as an adduct is reported at the m/z of the (de)protonated ion of its charge, the m/z it is listed by elsewhere (and that its
        # (de)protonated row would have had); 'adduct' then names the observed ion
        new_index, observed = [], []
        for obs, top1, z, add in zip(df_out.index, df_out['top1_pred'], df_out['charge'], df_out['adduct']):
            ions = {}
            if isinstance(add, str) and isinstance(top1, str):
                try:
                    mass = glycan_to_mass(top1, sample_prep = sample_prep, modification = modification) + (mass_tag or 0)
                    ions = {k: float(v) for k, v in get_ion_mzs(mass, max_charge = int(z), adducts = get_adduct_list(mode)).items() if int(k.rsplit(']', 1)[1][:-1] or 1) == abs(int(z))}
                except Exception:
                    ions = {}
            z_str = str(abs(int(z))) if abs(int(z)) > 1 else ''
            plain = f"[M{'+' if z > 0 else '-'}{z_str}H]{z_str}{'+' if z > 0 else '-'}"
            if ions and plain in ions:
                name = min(ions, key = lambda k: abs(ions[k] * (1 + (RUN_CENTER.get() or 0) * 1e-6) - obs))
                new_index.append(obs - ions[name] + ions[plain])
                observed.append(name)
            else:
                new_index.append(obs)
                observed.append(add)
        df_out.index = pd.Index(new_index, name = df_out.index.name)
        df_out['adduct'] = observed
    if 're_offset' in df_out.columns:
        # An unreduced (unlabeled) glycan is a glycan of the run that escaped reduction (labeling), a glycosylamine one whose PA label was not reduced, a
        # glycosylaminitol a reduced N-glycan whose glycosylamine was reduced before it hydrolyzed, a free glycosylamine one that has not hydrolyzed: its
        # abundance and spectra count for that glycan's row nearest in RT (below), and it is no row of its own, unless a glycan is in the run only as one of the
        # last two: at least 10 spectra (the signal of a real peak; chance readings of a composition hold 5-7) leave the strongest as the glycan's row (a free
        # glycosylamine every peak that strong), at its observed m/z and named in reducing_end. Every other reducing end (e.g., ethyl glycosides) is a species of
        # its own, reported at its observed m/z
        unlabelled = df_out['unlabelled'].values
        # That row is the row of the side product's structure nearest in RT, within 5 min (side products lie within about 3 min of their glycan), or, where the
        # run reports its composition only as other isomers (the side product's isomer comes from its own fragments among the run's structures of the
        # composition), the composition's row nearest in RT: a glycosylaminitol elutes 1-2 min after its alditol, and the most abundant row of the structure
        # was often an isomer several minutes away
        top1 = df_out['top1_pred'].values
        comps = [stringify_dict(get_comp(g)) if isinstance(g, str) else None for g in top1]
        rts, own = df_out['RT'].values, np.flatnonzero(df_out['re_offset'].values == 0)
        own_comps = {comps[j] for j in own}
        orphans = defaultdict(list)
        for i in np.flatnonzero(unlabelled & np.array([isinstance(g, str) for g in top1], dtype = bool)):
            if comps[i] not in own_comps:
                orphans[comps[i]].append(i)
        unlabelled = unlabelled.copy()
        # Without accurate survey scans, a side product whose reducing end lies two isotope spacings below the run's (a glycosylamine 2.016 Da below its PA
        # glycan, an unreduced glycan below its alditol) also gives a row of its glycan at the run's end on its own M+2: one with fewer spectra than the
        # side-product readings of its composition within 0.5 min of it is that isotope peak, so it folds with them into the glycan's row, where the
        # composition has another row of the run's end. Not at one spacing (a glycosylaminitol, 0.984 Da below its alditol): that lies within an ion trap's
        # precursor scatter of the glycan itself, whose own spectra read low make those readings beside a real row of the glycan
        side = np.flatnonzero(unlabelled & np.array([isinstance(g, str) for g in top1], dtype = bool) & (np.abs(np.abs(df_out['re_offset'].values) - 2 * ISOTOPE_SPACING) <= 0.03))
        if not accurate_ms1 and len(side):
            spectra = df_out['num_spectra'].values
            isotope_rows = [j for j in own if sum(spectra[i] for i in side if comps[i] == comps[j] and abs(rts[i] - rts[j]) <= 0.5) > spectra[j]
                            and any(comps[k] == comps[j] and k != j for k in own)]
            unlabelled[isotope_rows] = True
            own = np.setdiff1d(own, isotope_rows)
        for rows in orphans.values():
            top = max(rows, key = lambda i: df_out['rel_abundance'].iloc[i])
            if df_out['reducing_end'].iloc[top] in ('glycosylaminitol', 'free glycosylamine') and sum(df_out['num_spectra'].iloc[i] for i in rows) >= 10:
                # (a free glycosylamine at each peak of that ion with as many spectra, rt_diff apart: the isomers of a glycan that has not hydrolyzed)
                peaks = [top]
                for i in sorted(rows, key = lambda i: -df_out['rel_abundance'].iloc[i]) if df_out['reducing_end'].iloc[top] == 'free glycosylamine' else ():
                    if df_out['num_spectra'].iloc[i] >= 10 and abs(df_out.index[i] - df_out.index[top]) < mass_tolerance and all(abs(rts[i] - rts[j]) >= rt_diff for j in peaks):
                        peaks.append(i)
                unlabelled[peaks] = False
                own = np.append(own, peaks)
        amounts = df_out['rel_abundance'].to_numpy(dtype = float, copy = True)
        for i in np.flatnonzero(unlabelled & np.array([isinstance(g, str) for g in top1], dtype = bool)):
            same = [j for j in own if top1[j] == top1[i] and abs(rts[j] - rts[i]) <= 5] or [j for j in own if comps[j] == comps[i]]
            t = min(same, key = lambda j: abs(rts[j] - rts[i]), default = None)
            # (with accurate survey scans, one stronger than the isomer of its name is that of the nearer isomer strong enough to be its source: a few
            # fragments decide between the names)
            near = min([j for j in own if comps[j] == comps[i]], key = lambda j: abs(rts[j] - rts[i]), default = None)
            if accurate_ms1 and t is not None and amounts[t] < amounts[i] <= amounts[near]:
                t = near
            if t is not None:
                for col in ('rel_abundance', 'num_spectra'):
                    df_out.iloc[t, df_out.columns.get_loc(col)] += df_out[col].iloc[i]
                # (each integration of a side product keeps its reducing end's name, as it peaks at another RT and m/z than the glycan it counts for)
                end = df_out['reducing_end'].iloc[i]
                df_out.iat[t, df_out.columns.get_loc('xic')] = df_out['xic'].iloc[t] + [{**d, 'end': end} if isinstance(end, str) else d for d in df_out['xic'].iloc[i]]
                df_out.iat[t, df_out.columns.get_loc('scans')] = df_out['scans'].iloc[t] + df_out['scans'].iloc[i]
        df_out.index = pd.Index(df_out.index.values + df_out['re_offset'].values / np.abs(df_out['charge'].values), name = df_out.index.name)
        df_out = df_out[~unlabelled]
    # With accurate survey scans, where a parent's peak separates from its substructure's the substructure holds a few percent of the parent at the parent's apex,
    # while a real glycan that happens to co-elute with its sialylated form holds up to a third of it, with the adduct ions of the same glycan at another RT.
    # Ion-trap survey windows merge the envelope with its neighbours, so a fragment's trace, a scaled copy of its parent's, carries the call there, and its parent
    # stands 2.5 times higher (in-source fragments 2.8 times below their parent passed at 3)
    df_out = flag_coeluting_substructures(df_out, glycan_class, sample_prep = sample_prep, unreduced = modification is None and not mass_tag,
                                          ms1 = ms1 if ms1 is not None and len(ms1[0]) > 0 else None, mz_tolerance = mass_tolerance,
                                          fragment_ratio = 20.0 if accurate_ms1 else 2.5)
    # With accurate survey scans, a row noted as an in-source fragment (a Y-type substructure whose trace is a scaled copy of its parent's, at the parent's
    # apex, at most a twentieth of it) is that fragment, not a glycan of the sample, but a peak of the run all the same: it stays, with its note (see
    # in_source_rows). Only if the scans were read: an xlsx is marked orbitrap without them, and its note rests on abundances alone
    survey = accurate_ms1 and ms1 is not None and len(ms1[0]) > 0
    if not survey and mode == 'positive' and 'notes' in df_out.columns and 'peak_d' in df_out.columns and len(df_out):
        # Without accurate survey scans the note alone dropped real glycans, but in positive mode a noted row that its parent's own MS2 makes as one of its
        # three most intense fragments is that fragment (CID of a sialylated N-glycan loses a whole antenna there, as in the source): GPST000750 Deriv_A1-1_8
        # FA2G2 1865.8 [M+H]+ under 6N-TRF(6) 1281.8 [M+2H]2+, whose MS2 base peak it is. In negative mode it dropped real glycans
        z1 = df_out.index.values * np.abs(df_out['charge'].values) - (np.abs(df_out['charge'].values) - 1) * PROTON_MASS
        keep = np.ones(len(df_out), dtype = bool)
        for a, note in enumerate(df_out['notes'].fillna('').values):
            if 'Possible in-source fragment of ' in note:
                parent = note.split('Possible in-source fragment of ')[1].split(' (co-elutes')[0]
                rows = np.flatnonzero((df_out['top1_pred'].values == parent) & (np.abs(df_out['RT'].values - df_out['RT'].values[a]) <= 0.1))
                # (its three most intense fragments from its spectrum, not from top_fragments, which holds only frag_num of them)
                keep[a] = not any(abs(f - z1[a]) <= 0.5 or abs(f - df_out.index.values[a]) <= 0.5 for b in rows for f in ([round(float(m), 4) for m, _ in sorted(
                    df_out['peak_d'].iloc[b].items(), key = lambda x: x[1], reverse = True)[:3]] if isinstance(df_out['peak_d'].iloc[b], dict) else []))
        df_out = df_out[keep]
    # The model's vocabulary holds hedged structures beside the structures each stands for, as the ground truths it learned from hedge isomers their
    # spectra could not tell apart. A reported structure with floating parts ({Fuc(a1-3/6)}..., {GlcNAc(b1-4/6)}...) leaves open where a residue sits,
    # which fragments tell (core or antenna Fuc, bisecting or antenna GlcNAc), and names one of its placements: the most likely full placement of it
    # among the row's predictions takes its place, with the hedge's probability added. A hedged linkage (a2-3/6) stays here, as fragments rarely tell those,
    # and so does a hedge none of whose placements the model names. A hedge of no class the run was set up for, such as Neu5Ac(a2-3)Gal(b1-3/4)HexNAc
    # (sialyl T or a sialyl LacNAc alditol), gives way in the same way where its most likely placement is of the run's classes (sialyl T in an O-glycan
    # run), as the release decides the reducing end the hedge leaves open. Only here, after every step that takes rows of one structure for copies of one
    # peak (deduplication, delayed copies, tails): an isomer row named by the hedge beside one named by its placement had been dropped as a copy
    classes, resolved = glycan_classes(glycan_class), []
    for top1, preds in zip(df_out['top1_pred'], df_out['predictions']):
        if isinstance(top1, str) and ('{' in top1 or not in_classes(top1, classes)):
            best = max([g for g in preds if len(g) > 1 and '{' not in g[0] and g[0] != top1 and compare_glycans(top1, g[0], subsumes = True)], key = lambda g: g[1], default = None)
            if best and ('{' in top1 or in_classes(best[0], classes)):
                hedge = next((g[1] for g in preds if len(g) > 1 and g[0] == top1), 0)
                top1, preds = best[0], [(best[0], round(min(best[1] + hedge, 1.0), 4))] + [g for g in preds if g[0] != best[0]]
        resolved.append((top1, preds))
    if resolved:
        df_out['top1_pred'], df_out['predictions'] = [r[0] for r in resolved], [r[1] for r in resolved]
    # A sialic acid linkage that is still open (a2-3/6) is set where the row's own candidates agree on one (settled_linkages) and else stays open: which form is
    # more common says nothing about the sample. The open structure stays among the predictions. (Floating parts and open reducing ends are up to the step above)
    settled = [settled_linkages(g, isomers) if isinstance(g, str) and isinstance(isomers, list) and re.search(r'\(a2-\d/', g) and not re.search(r'\{|\bHex(NAc)?$', g) else g
               for g, isomers in zip(df_out['top1_pred'], df_out['isomers'] if 'isomers' in df_out.columns else df_out['predictions'])]
    settled = [g if not isinstance(g, str) or g == top1 or ((allowed is None or allowed(g) == [g]) and (sialic_derivatization is None or fit_sialic_linkages(g, comp) == g)) else top1
               for g, top1, comp in zip(settled, df_out['top1_pred'], df_out['composition'])]
    changed = [(top1, g, rt) for top1, g, rt in zip(df_out['top1_pred'], settled, df_out['RT']) if isinstance(g, str) and g != top1]
    if changed:
        df_out['predictions'] = [[(g, round(min(sum(p[1] for p in preds if len(p) > 1 and compare_glycans(g, p[0])), 1.0), 4))] + [p for p in preds if p[0] != g] if isinstance(g, str) and g != top1 else preds
                                 for g, top1, preds in zip(settled, df_out['top1_pred'], df_out['predictions'])]
        df_out['top1_pred'] = settled
        if 'notes' in df_out.columns:
            # (a note on a co-eluting parent names it as its row does now)
            named = [min([c for c in changed if isinstance(note, str) and f' {c[0]} ' in note], key = lambda c: abs(c[2] - rt), default = None) for note, rt in zip(df_out['notes'], df_out['RT'])]
            df_out['notes'] = [note.replace(f' {c[0]} ', f' {c[1]} ') if c else note for note, c in zip(df_out['notes'], named)]
    # Map GlyTouCan IDs of the structure reported, which can differ from the first candidate
    df_out["GlyTouCan_ID"] = [glytoucan_mapping.get(g, '') if isinstance(g, str) else '' for g in df_out['top1_pred']]
    if 'reducing_end' in df_out.columns:
        # the ID of the glycan, not of its ethyl glycoside or other reducing-end variant (the run's own rows, which name their reducing end too when the run
        # has several side by side, keep it: all of them lost it)
        df_out.loc[df_out['reducing_end'].notna() & (df_out['re_offset'].values != 0), 'GlyTouCan_ID'] = ''
    # MS2 peaks that support the reported structure, per residue: intense single glycosidic cleavages that no other placement of that residue could form
    # (residues without any other placement are not counted), and peaks that only another placement explains
    supported_by = []
    for support in run_jobs([(supporting_ions, (top1, peaks), dict(charge = int(charge), candidates = [p[0] for p in preds if p[0] != top1],
                                                                    mass_tag = crumbs_mass_dict.get((modification, sample_prep), 0) + (mass_tag or 0) + offset,
                                                                    sample_prep = sample_prep, sialic_derivatization = sialic_derivatization))
                             if isinstance(top1, str) and isinstance(peaks, dict) else (dict, (), dict(residues = []))
                             for top1, preds, peaks, charge, offset in zip(df_out['top1_pred'], df_out['predictions'], df_out['peak_d'], df_out['charge'],
                                                                           df_out['re_offset'] if 're_offset' in df_out.columns else [0] * len(df_out))], n_jobs):
        tested, texts = [e for e in support['residues'] if e['support'] or e['open']], []
        for e in tested:
            names = [re.sub(r'_(\d+)_(.).*', lambda m: m[1] + m[2].lower(), s[2][0]) for s in e['support'][:2]]
            texts += [e['name'] + ' (' + ', '.join(f'{s[0]:.1f} {n}' for s, n in zip(e['support'], names)) + ')'] if names else []
            texts += [f"against {e['name']} ({a[0]:.1f} fits {a[4]})" for a in e['against'][:1]]
        # the linkage of a lone Neu5Ac read from how intense [M-H-Neu5Ac]- is, and the bisect from D-18 against Harvey's D ion, after the residue counts, which
        # they are not part of
        readings = [f"Neu5Ac linkage reads {e['linkage'][2]}" + ('' if e['linkage'][3] else ', not as shown') + f" ([M-H-Neu5Ac]- {e['linkage'][0]:.1f} at {e['linkage'][1]:.0%})"
                    for e in support['residues'] if ion_trap and e.get('linkage')]
        readings += [f"D ion reads {support['bisect'][2]}" + ('' if support['bisect'][3] else ', not as shown') +
                     f" (D-18 {support['bisect'][0]:.1f} at {support['bisect'][1]:.0%} of D + D-18)"] if ion_trap and support.get('bisect') else []
        supported_by.append('; '.join(([f"{sum(bool(e['support']) for e in tested)}/{len(tested)} residues supported" + (': ' + '; '.join(texts) if texts else '')] if tested else []) + readings))
    df_out['supported_by'] = supported_by
    # One calibrated confidence per structure (the probability that it is the peak's glycan, see confidence.py) takes the place of the scores it is built
    # from (fragment score, where the structure came from; the model's probabilities stay with the candidates in predictions, and supported_by stays as the
    # peaks themselves), whose breakdown stays in confidence_terms for the app
    df_out['confidence'], df_out['confidence_terms'] = calibrated_confidence(df_out)
    insource = in_source_rows(df_out, survey)
    if insource.any() and not insource.all():
        confidence, terms = calibrated_confidence(df_out[~insource])
        df_out.loc[~insource, 'confidence'] = confidence
        terms = iter(terms)
        df_out['confidence_terms'] = [t if s else next(terms) for s, t in zip(insource, df_out['confidence_terms'])]
    df_out = df_out.drop(columns = ['annotation_score', 'evidence', 'member_readings', 'isomers'], errors = 'ignore')
    if 're_offset' in df_out.columns:
        df_out = df_out.drop(columns = ['re_offset', 'unlabelled'] + (['reducing_end'] if df_out['reducing_end'].isna().all() else []))
    if len(df_out) and (df_out['rel_abundance'] == 0).all():
        df_out = df_out.drop(columns = ['rel_abundance'])
    # By m/z, but the rows of one ion (a composition and charge, whose m/z differ by noise) by RT; before the spectra are split off, which keep the row order
    df_out = df_out.iloc[np.argsort(mz_order(df_out.index, df_out['RT'], df_out['charge'].values, df_out['composition'].tolist()))]
    spectra_out = df_out.pop('peak_d').values.tolist()
    df_out = df_out[['top1_pred', 'confidence', 'predictions'] + [c for c in df_out.columns if c not in ('top1_pred', 'confidence', 'predictions', 'xic', 'confidence_terms')] + (
        ['xic', 'confidence_terms'] if xic_details else [])]
    df_out.index.name = "m/z"
    return df_out, spectra_out


# Notes of flag_coeluting_substructures on rows that are not glycans of the samples' glycoconjugates as released (in-source fragments, peeling products,
# glucose oligomers) or not of a class the run was set up for: wrap_inference_batch flags the features most of whose runs note them, and group
# comparisons leave flagged features out (candycrunch.differential)
FLAG_NOTES = {'in-source fragment': 'Possible in-source fragment of ', 'peeling product': 'Possible peeling product of ', 'other class': ' by structure, in ',
              'glucose oligomer': 'Glucose oligomer ('}


def in_source_rows(df_out, accurate_survey):
    # The rows finalise_predictions keeps as in-source fragments where accurate survey scans were read (it dropped them before): peaks of the run, not
    # glycans of its samples, so they stay out of the sum rel_abundance is a percentage of (on its scale), out of the abundance percentiles of the confidence
    # model (fitted without them) and out of gap filling (a gap row carries no note); wrap_inference_batch flags their features, which comparisons leave out
    if not accurate_survey or 'notes' not in df_out.columns:
        return np.zeros(len(df_out), dtype = bool)
    return df_out['notes'].fillna('').astype(str).str.contains(FLAG_NOTES['in-source fragment'], regex = False).values


def lighter_ion_isotope(ms1, center, charge, apex_rt, width):
    """whether a survey peak at m/z center (as the survey scans read it) is the isotope peak of a lighter ion: signal one isotope spacing below it at least as
    high as at it, in windows of width over the five survey scans around apex_rt. A monoisotopic peak has nothing there, while the 13C peak of an ion stands
    at most as high as its M up to ~2 kDa (doubly charged gap rows on ion-trap survey scans: median 0.50 of their own signal one spacing below where the map
    does not list them, 0.06 where it does)"""
    spacing = ISOTOPE_SPACING / charge
    scan = int(np.argmin(np.abs(ms1[0] - apex_rt)))
    peaks_mz, peaks_int = ms1[1][ms1[3][max(scan - 2, 0)]:ms1[3][min(scan + 3, len(ms1[0]))]], ms1[2][ms1[3][max(scan - 2, 0)]:ms1[3][min(scan + 3, len(ms1[0]))]]
    return peaks_int[np.abs(peaks_mz - center + spacing) <= width].sum() >= peaks_int[np.abs(peaks_mz - center) <= width].sum() > 0


def tof_scan_shifts(ms1):
    """each survey scan's shift of the mass axis (ppm) on a TOF: the median deviation of its 100 most intense centroids from the same ions (within 30 ppm) in
    the 8 scans on either side, twice (the second pass against the corrected neighbors); 0 for a scan with fewer than 10 such ions (wrap_inference)"""
    rts1, mzs1, ints1, offsets1 = ms1
    shift = np.zeros(len(rts1))
    for _ in range(2):
        new = shift.copy()
        for sc in range(len(rts1)):
            mz_s, int_s = mzs1[offsets1[sc]:offsets1[sc + 1]], ints1[offsets1[sc]:offsets1[sc + 1]]
            # the most intense first, ties by m/z, so that the 100 do not depend on the platform's sort
            top = mz_s[np.lexsort((mz_s, -int_s))[:100]] * (1 - shift[sc] * 1e-6)
            if len(top) < 10:
                continue
            found = []
            for t in range(max(sc - 8, 0), min(sc + 9, len(rts1))):
                other = mzs1[offsets1[t]:offsets1[t + 1]]
                if t == sc or len(other) < 2:
                    continue
                k = np.clip(np.searchsorted(other, top), 1, len(other) - 1)
                near = np.where(np.abs(other[k] - top) < np.abs(other[k - 1] - top), other[k], other[k - 1]) * (1 - shift[t] * 1e-6)
                found.append(np.where(np.abs(top - near) <= 3e-5 * near, (top - near) / near * 1e6, np.nan))
            found = np.array(found).reshape(-1, len(top))
            seen = np.isfinite(found).sum(axis = 0) >= 3
            if seen.sum() >= 10:
                new[sc] = shift[sc] + float(np.median(np.nanmedian(found[:, seen], axis = 0)))
        shift = new
    return shift


# The note of a row that a run's survey scans gave for an entry of the user's transition list, which wrap_inference_batch keeps as a feature without MS2
TRANSITION_NOTE = 'MS1 signal only; from the transition list'


def quantify_transitions(df_out, transitions, ms1, mode, modification = 'reduced', mass_tag = None, sample_prep = 'underivatized', mass_tolerance = 0.5,
                         mz_calibration = None, accurate_ms1 = False, sialic_derivatization = None, max_charge = 4, run_anion = None, xic = False):
    """quantifies the glycans of a transition list (read_transition_list) that a run does not report, from its survey scans: each entry's ions (its m/z, or every
    charge state its glycan's mass allows, protonated or with the run's charge carrier) are searched for a genuine peak within its RT window, with accurate
    survey scans also for the glycan's isotope envelope at the apex (envelope_dotp >= 0.9, as gap filling), on ion-trap ones for isotope traces that follow
    it, and on both for no lighter ion's isotope peak beneath it; the most intense ion's peak is integrated as the
    run's rows are (with the other charge states its mass allows and the run's anion adducts), so its abundance shares their scale\n
    | Arguments:
    | :-
    | df_out (dataframe): the run's rows (index m/z; composition, charge, RT); an entry with a row of its glycan within its window is reported by that row
    | transitions (list): entries of read_transition_list
    | ms1 (tuple): flat MS1 data from process_mzML_stack, (rts sorted ascending, mzs, intensities, scan offsets)
    | mode (string): ion mode, 'negative' or 'positive'
    | modification (string): the run's reducing end, as in wrap_inference; default:'reduced'
    | mass_tag (float): mass of a custom reducing-end label; default:None
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
    | mass_tolerance (float): m/z half-width of the search on survey scans that are not accurate; default:0.5
    | mz_calibration (tuple): the run's (m/z offset, half-width) from ms1_mz_calibration (df_out.attrs['ms1_calibration']); default:None
    | accurate_ms1 (bool): whether the survey scans are accurate (orbitrap, TOF); default:False
    | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization, as in wrap_inference; default:None
    | max_charge (int): highest charge searched for a glycan whose entry gives none; default:4
    | run_anion (string): the run's anion, whose adduct ions count for the abundance in negative mode; default:None
    | xic (bool): whether the rows carry extract_xic_areas' record of their integration in a column xic; default:False\n
    | Returns:
    | :-
    | Returns a tuple of (dataframe of the rows found, as wrap_inference's: num_spectra 0, notes naming the entry, attrs['entries'] the index of each row's
    | entry in transitions; names of the entries the run reports
    | already; names of the entries without a peak)
    """
    multiplier = -1 if mode == 'negative' else 1
    unit = DEUTERATED_PREPS.get(sample_prep, sample_prep)
    adducts = [a for a in RUN_ADDUCTS.get() if a.endswith('+') == (mode == 'positive')]
    shift = mz_calibration[0] if mz_calibration is not None else 0.0
    window = mz_calibration[1] if accurate_ms1 and mz_calibration is not None else mass_tolerance
    own = [(plain_composition(c) if isinstance(c, dict) else None, abs(int(z)) if pd.notna(z) else 0, mz, rt) for c, z, mz, rt in zip(
        df_out['composition'], df_out['charge'], df_out.index.values, df_out['RT'])] if len(df_out) else []
    # Each entry's ions as (entry, m/z, charge, composition): an m/z as given, at its charge or at the charges where its glycan has an ion there
    ions = []
    for t, entry in enumerate(transitions):
        glycan = entry['glycan']
        comp = glycan_to_composition(glycan) if isinstance(glycan, str) else dict(glycan) if glycan else None
        variants = sialic_linkage_splits(comp, sialic_derivatization) if comp is not None and sialic_derivatization is not None else [comp]
        found = []
        for variant in variants:
            if variant is None:
                continue
            mass = composition_to_mass(variant, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) + (mass_tag or 0)
            # (a charge the entry gives is searched whatever the glycan's mass)
            charged = get_ion_mzs(mass, max_charge = multiplier * max(entry['charge'] or abs(int(max_charge)), 1), adducts = adducts,
                                  min_mass = None if entry['charge'] else {2: 900, 3: 1500, 4: 3500})
            for name, mz in charged.items():
                z = int(name.rsplit(']', 1)[1][:-1] or 1)
                if np.isfinite(mz) and (not entry['charge'] or z == entry['charge']) and (entry['mz'] is None or abs(mz - entry['mz']) <= mass_tolerance):
                    found.append((t, entry['mz'] if entry['mz'] is not None else mz, z, variant))
        if entry['mz'] is not None and not found and entry['charge']:
            found = [(t, entry['mz'], entry['charge'], comp if comp is not None and sialic_derivatization is None else None)]
        ions.extend(found)
    if not ions:
        return pd.DataFrame(), [], [e['name'] for e in transitions]
    entry_of, mzs, zs, comps = (list(x) for x in zip(*ions))
    mzs, zs = np.array(mzs, dtype = float), np.array(zs, dtype = int)
    centers = np.array([transitions[t]['rt'] for t in entry_of], dtype = float)
    halves = np.array([transitions[t]['rt_window'] / 2 for t in entry_of], dtype = float)
    apex_rts, apex_ints, is_peak = np.full(len(mzs), np.nan), np.zeros(len(mzs)), np.zeros(len(mzs), dtype = bool)
    # The highest genuine peak within each entry's window (extract_xic_areas takes one window a call), at the ion's own m/z within the calibration window
    for half in np.unique(halves):
        m = halves == half
        _, apex_rts[m], apex_ints[m], is_peak[m] = extract_xic_areas(ms1, mzs[m], centers[m], zs[m], mz_tolerance = mass_tolerance, search_window = half, isotopes = 0,
                                                                     mz_calibration = (shift, window))
    ok = is_peak & np.isfinite(apex_rts) & (np.abs(apex_rts - centers) <= halves + 1e-6)
    # With accurate survey scans the apex has to show the glycan's isotope envelope: the narrow window alone takes any centroid there
    if accurate_ms1:
        for i in np.where(ok)[0]:
            if comps[i] is not None:
                distribution = isotope_distribution(get_formula(plain_composition(comps[i]), sample_prep = unit), 4)
                ok[i] = envelope_dotp(ms1, mzs[i], zs[i], apex_rts[i], distribution, mz_calibration = (shift, window), ppm = max(10.0, window / mzs[i] * 1e6)) >= 0.9
    # ... and no other, lighter ion's isotope peak (lighter_ion_isotope). On ion-trap survey scans, whose windows take every ion within half a spacing, the
    # peak has at most 0.3 of its M signal one spacing below over the five scans around its apex (a lighter ion's 13C peak otherwise), and the glycan's M+1
    # trace, or its M+2 trace against M and M+1 together (ion traps merge M and M+1 of a multiply charged ion into one centroid in some scans), follows the
    # M trace over the scans within 0.5 min (r >= 0.3): m/z-shifted decoys at the entries' RTs passed the peak test alone at 7-32% of entries on four
    # ion-trap runs and 1.0-5.2% with this, while 81-90% of the glycans their maps list were found on three of them (gap filling's M+1 test, tuned for
    # its own precision, kept 4-71%)
    for i in np.where(ok)[0]:
        spacing, center = ISOTOPE_SPACING / zs[i], mzs[i] + shift
        if accurate_ms1:
            ok[i] = not lighter_ion_isotope(ms1, center, zs[i], apex_rts[i], max(window, 5e-6 * center) if window < 0.2 * spacing else 0.5 * spacing)
            continue
        s0, s1 = int(np.searchsorted(ms1[0], apex_rts[i] - 0.5)), int(np.searchsorted(ms1[0], apex_rts[i] + 0.5, side = 'right'))
        traces = np.zeros((4, max(s1 - s0, 0)))
        for j, scan in enumerate(range(s0, s1)):
            cum = np.concatenate([[0.0], np.cumsum(ms1[2][ms1[3][scan]:ms1[3][scan + 1]], dtype = np.float64)])
            bounds = np.searchsorted(ms1[1][ms1[3][scan]:ms1[3][scan + 1]], center + spacing * np.array([-1.5, -0.5, 0.5, 1.5, 2.5]))
            traces[:, j] = cum[bounds[1:]] - cum[bounds[:-1]]
        apex = int(np.argmin(np.abs(ms1[0][s0:s1] - apex_rts[i]))) if s1 > s0 else 0
        below, at = traces[0, max(apex - 2, 0):apex + 3].sum(), traces[1, max(apex - 2, 0):apex + 3].sum()
        follows = [np.corrcoef(a, b)[0, 1] for a, b in ((traces[1], traces[2]), (traces[1] + traces[2], traces[3])) if a.std() > 0 and b.std() > 0]
        ok[i] = at > 0 and below <= 0.3 * at and max(follows, default = -1) >= 0.3
    # Per entry its most intense ion; an entry whose glycan (or ion) the run reports within its window keeps that row
    best, reported = {}, []
    for i in np.argsort(-apex_ints, kind = 'stable'):
        t = entry_of[i]
        if t in best or t in reported:
            continue
        entry, comp = transitions[t], plain_composition(comps[i]) if comps[i] is not None else None
        rt = apex_rts[i] if ok[i] else entry['rt']
        if any((comp is not None and c == comp or comp is None and z == zs[i] and abs(mz - mzs[i]) <= mass_tolerance) and abs(r - rt) <= max(halves[i], 0.1)
               for c, z, mz, r in own):
            reported.append(t)
        elif ok[i]:
            best[t] = i
    # Two entries of one glycan (isomers listed at their own RTs) on one peak: the nearer one takes it
    taken = {}
    for t, i in sorted(best.items(), key = lambda x: abs(apex_rts[x[1]] - centers[x[1]])):
        key = (stringify_dict(plain_composition(comps[i])) if comps[i] is not None else round(mzs[i], 2), round(apex_rts[i], 2))
        if key not in taken:
            taken[key] = t
    best = {t: best[t] for t in taken.values()}
    missed = [e['name'] for t, e in enumerate(transitions) if t not in best and t not in reported]
    if not best:
        return pd.DataFrame(), [transitions[t]['name'] for t in reported], missed
    order = sorted(best)
    rows = [best[t] for t in order]
    z_max = int(max(max(zs[rows]), max((z for _, z, _, _ in own), default = 1)))
    # the other charge states of each glycan that its neutral mass allows, as finalise_predictions adds them to the run's rows
    other_charges = [[z for z in range(1, z_max + 1) if z != zs[i] and (mzs[i] - multiplier * PROTON_MASS) * zs[i] >= {1: 0, 2: 900, 3: 1500}.get(z, 3500)] if comps[i] is not None else []
                     for i in rows]
    named = [transitions[t]['glycan'] if isinstance(transitions[t]['glycan'], str) else stringify_dict(plain_composition(comps[i])) if comps[i] is not None else None
             for t, i in zip(order, rows)]
    details = [] if xic else None
    areas = extract_xic_areas(ms1, mzs[rows], apex_rts[rows], charges = zs[rows], mz_tolerance = mass_tolerance, mz_calibration = mz_calibration, sample_prep = sample_prep,
                              glycans = named, other_charges = other_charges, mode = mode, details = details,
                              adduct_ions = [anion_adduct_ions([zs[i]] + c, run_anion) for i, c in zip(rows, other_charges)] if run_anion and mode == 'negative' else None,
                              adduct_peak = True)
    out = pd.DataFrame({
        'm/z': mzs[rows],
        'top1_pred': [transitions[t]['glycan'] if isinstance(transitions[t]['glycan'], str) else np.nan for t in order],
        'confidence': np.nan,
        'predictions': [[] for _ in rows],
        'composition': [comps[i] if comps[i] is not None else np.nan for i in rows],
        'num_spectra': 0,
        'charge': multiplier * zs[rows],
        'RT': np.round(apex_rts[rows], 2),
        'rel_abundance': areas,
        'GlyTouCan_ID': [glytoucan_mapping.get(transitions[t]['glycan'], '') if isinstance(transitions[t]['glycan'], str) else '' for t in order],
        'ppm_error': np.nan,
        'notes': [f"{TRANSITION_NOTE} ({transitions[t]['name']})" for t in order]}).set_index('m/z')
    if xic:
        out['xic'] = [[record] for record in details]
    out.attrs['entries'] = order
    return out, [transitions[t]['name'] for t in reported], missed


def fill_transitions(tables, transitions, filepaths, features = None, intra_cat_thresh = 1.0, max_charge = -3, modification = 'reduced', mass_tag = None,
                     sample_prep = 'underivatized', ppm_thresh = 300, sialic_derivatization = None, adducts = None, **settings):
    """quantifies, once a run or a batch has been processed, the glycans of a transition list (read_transition_list) that its results do not report, from the
    survey scans of its files, as wrap_inference's and wrap_inference_batch's transitions do during the run (quantify_transitions): each such glycan becomes an
    MS1-only row of the run, the run's abundances are rescaled so that its glycans still sum to 100%, and in a feature table it fills the empty cell of the
    feature of its composition nearest in RT (within intra_cat_thresh), else becomes a feature of its own, one per entry across the runs\n
    | Arguments:
    | :-
    | tables (dict): result tables of wrap_inference(spectra = True) or wrap_inference_batch(spectra = True) by run (a table, or a tuple of table and spectra;
    |                m/z as index or column), whose MS1 integrations (column xic) put the new rows on the scale of their abundances (a run without rows,
    |                such as a run of survey scans only, needs none: its new rows sum to 100%)
    | transitions (string or list): a transition list, as read_transition_list reads it
    | filepaths (list or dict): the runs' spectra files, as given to wrap_inference or wrap_inference_batch, or each run's file by its name
    | features (dataframe): the feature table of wrap_inference_batch; default:None
    | intra_cat_thresh (float): minutes a new row's RT may differ from the feature whose empty cell it fills; default:1.0
    | max_charge, modification, mass_tag, sample_prep, ppm_thresh, sialic_derivatization, adducts: the settings the runs were processed with, as in
    |                wrap_inference (other settings, such as the rest of a settings dictionary, are not needed)\n
    | Returns:
    | :-
    | Returns a tuple of (the tables in the form given, with the new rows (their spectra None) and the run's abundances rescaled; the feature table with them,
    | or None; a line per run on what was quantified, what the run reports already, and what has no peak)
    """
    transitions = read_transition_list(transitions)
    modification = modification[0] if isinstance(modification, (list, tuple)) else modification
    # ('custom' labels are described by mass_tag alone, as in wrap_inference; glycowork's mass functions only know the named modifications)
    modification = None if modification == 'custom' else modification
    if adducts is None and sample_prep in ('permethylated', 'deuteropermethylated', 'deuteroperacetylated') and max_charge > 0:
        adducts = ['Na+']
    context = contextvars.copy_context()
    context.run(RUN_ADDUCTS.set, tuple([adducts] if isinstance(adducts, str) else adducts or ()))
    paths = dict(filepaths) if isinstance(filepaths, dict) else dict(zip(run_labels(filepaths) if len(filepaths) > 1 else list(tables)[:1], filepaths))
    features = features.copy() if features is not None else None
    filled, messages, new_features = {}, [], {}
    for run, table in tables.items():
        df, spectra = table if isinstance(table, tuple) else (table, None)
        df = df.set_index('m/z') if 'm/z' in df.columns else df.copy()
        # A run's abundances are its rows' MS1 integrations over their sum, one factor for every row
        raw = [sum((d['area'] + sum(o['area'] for o in d['others'])) * d['scale'] for d in x) if isinstance(x, list) and x else np.nan for x in df['xic']] if 'xic' in df.columns else []
        ratios = [r / a for r, a in zip(raw, df['rel_abundance']) if np.isfinite(r) and a > 0] if 'rel_abundance' in df.columns else []
        loaded = load_spectra_filepath(paths[run], extract_ms1 = True) if (ratios or df.empty) and run in paths else None
        ms1 = loaded.attrs.get('ms1') if loaded is not None else None
        charges = df['charge'].dropna()
        mode = ('negative' if (charges < 0).mean() >= 0.5 else 'positive') if len(charges) else 'negative' if max_charge < 0 else 'positive'
        # A file that switches polarity is two runs: the survey scans of this one are those that triggered its mode's spectra
        if ms1 is not None and len(ms1[0]) and 'polarity' in loaded.columns and {'+', '-'} <= set(loaded['polarity']):
            triggered = np.searchsorted(ms1[0], loaded.loc[loaded['polarity'] == ('-' if mode == 'negative' else '+'), 'RT'].to_numpy(float), side = 'right') - 1
            keep = np.zeros(len(ms1[0]), dtype = bool)
            keep[triggered[triggered >= 0]] = True
            peaks = np.repeat(keep, np.diff(ms1[3]).astype(np.intp))
            ms1 = (ms1[0][keep], ms1[1][peaks], ms1[2][peaks], np.concatenate([[0], np.cumsum(np.diff(ms1[3])[keep])]))
        if ms1 is None or not len(ms1[0]):
            messages.append(f"{run}: " + ("its file is not among the files given" if (ratios or df.empty) and run not in paths else "its results hold no MS1 integrations (a run "
                                          "without survey scans, or results made without spectra = True)" if not (ratios or df.empty) else "its file holds no survey scans") +
                            ", so nothing was added.")
            filled[run] = table
            continue
        if loaded.attrs.get('detected_ms1_trap') == 'tof' and len(ms1[0]) > 2 and not loaded.attrs.get('survey_recalibrated'):
            shift = tof_scan_shifts(ms1)
            ms1 = (ms1[0], (ms1[1] * (1 - np.repeat(shift, np.diff(ms1[3]).astype(np.intp)) * 1e-6)).astype(ms1[1].dtype), ms1[2], ms1[3])
        # (an uncalibrated run's results are corrected by its offset, and so are the survey scans read again)
        if (offset := df.attrs.get('mz_offset')):
            ms1 = (ms1[0], (ms1[1] / (1 + offset * 1e-6)).astype(ms1[1].dtype), ms1[2], ms1[3])
        accurate_ms1 = MS1_PPM_FLOORS.get(loaded.attrs.get('detected_ms1_trap'), 0.0) > 0
        rows, reported, missed = context.run(quantify_transitions, df, transitions, ms1, mode, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep,
                                             mass_tolerance = ppm_thresh * MZ_REF / 1e6, mz_calibration = df.attrs.get('ms1_calibration'), accurate_ms1 = accurate_ms1,
                                             sialic_derivatization = sialic_derivatization, max_charge = abs(max_charge), run_anion = df.attrs.get('run_anion'),
                                             xic = 'xic' in df.columns)
        messages.append(f"{run}: {len(rows)} quantified from the survey scans, {len(reported)} reported already" + (
            f"; no peak within its window: {', '.join(missed[:10])}{', ...' if len(missed) > 10 else ''}" if missed else '') + '.')
        if len(rows):
            # (the glycans keep summing to 100%, in-source fragments on that scale beside them, as finalise_predictions puts them)
            rows['abundance'] = rows['rel_abundance']
            rows['rel_abundance'] = rows['rel_abundance'] / float(np.median(ratios)) if ratios else rows['rel_abundance'] / rows['rel_abundance'].sum() * 100
            glycans = ~in_source_rows(df, accurate_ms1)
            total = df['rel_abundance'][glycans if glycans.any() else ~glycans].sum() if ratios else 0.0
            factor = total / (total + rows['rel_abundance'].sum()) if ratios else 1.0
            attrs = df.attrs
            df = rows.reindex(columns = df.columns.union(rows.columns, sort = False)) if df.empty else pd.concat([df, rows[[c for c in rows.columns if c in df.columns]]])
            df['rel_abundance'] = df['rel_abundance'] * factor
            df.attrs = attrs
            spectra = list(spectra) + [None] * len(rows) if spectra is not None else None
            if features is not None and run in features.columns:
                features[run] = features[run] * factor
                # (a batch's feature RTs are on its reference clock, where a row of this run stands at its own RT with the run's drift added)
                model = features.attrs.get('rt_drift', {}).get(run)
                for (mz, row), t in zip(df.iloc[-len(rows):].iterrows(), rows.attrs['entries']):
                    comp = plain_composition(row['composition']) if isinstance(row['composition'], dict) else None
                    rt_ref = row['RT'] + (float(rt_drift(model, [row['RT']], [acidic_count(row['composition'])])[0]) if model else 0.0)
                    open_cells = [(abs(rt - rt_ref), k) for k, (c, rt, v) in enumerate(zip(features['composition'], features['RT'], features[run]))
                                  if comp is not None and isinstance(c, dict) and plain_composition(c) == comp and abs(rt - rt_ref) <= intra_cat_thresh and not v > 0]
                    if open_cells:
                        k = features.index[min(open_cells)[1]]
                        features.loc[k, run] = row['rel_abundance']
                        if f'evidence_{run}' in features.columns:
                            features.loc[k, f'evidence_{run}'] = 'ms1_only'
                    else:
                        entry = new_features.setdefault(t, {'top1_pred': row['top1_pred'], 'm/z': mz, 'RT': [], 'charge': row['charge'], 'composition': row['composition'],
                                                                       'GlyTouCan_ID': row['GlyTouCan_ID'], 'n_files_ms2': 0, 'flag': ''})
                        entry['RT'].append(rt_ref)
                        entry[run], entry[f'evidence_{run}'] = row['rel_abundance'], 'ms1_only'
        filled[run] = (df.reset_index() if 'm/z' in (table[0] if isinstance(table, tuple) else table).columns else df, spectra) if isinstance(table, tuple) else (
            df.reset_index() if 'm/z' in table.columns else df)
    if features is not None and new_features:
        added, attrs = pd.DataFrame([{**entry, 'RT': round(float(np.mean(entry['RT'])), 2)} for entry in new_features.values()]), features.attrs
        features = added[[c for c in added.columns if c in features.columns]].reindex(columns = features.columns) if features.empty else pd.concat(
            [features, added[[c for c in added.columns if c in features.columns]]], ignore_index = True)
        features.attrs = attrs
    return filled, features, messages


def flag_coeluting_substructures(df_out, glycan_class, sample_prep = 'underivatized', unreduced = False, ms1 = None, mz_tolerance = 0.5,
                                 rt_tolerance = 0.1, min_ratio = 3.0, fragment_ratio = 3.0):
    """Notes on rows to check before trusting them: possible in-source fragments and O-glycan peeling products, structures reported at more than one
    peak, structures outside the run's glycan class, and glucose oligomers\n
    | Arguments:
    | :-
    | df_out (dataframe): finalized predictions (index m/z; top1_pred, RT, charge, rel_abundance)
    | glycan_class (string or list): glycan class of the run, options are "O", "N", "lipid", "free", or a list of several measured together
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
    | unreduced (bool): whether the glycans have a free reducing end, whose anomers make two peaks of one structure; default:False
    | ms1 (tuple): flat MS1 data from process_mzML_stack; with it, an in-source fragment also needs the apex and peak shape of its parent; default:None
    | mz_tolerance (float): largest m/z half-width of an isotope window; default:0.5
    | rt_tolerance (float): largest retention time difference (min) of an in-source fragment and its parent; default:0.1
    | min_ratio (float): how many times more abundant than the row its source (peeling product) must be; default:3.0
    | fragment_ratio (float): how many times more abundant than the row its parent (in-source fragment) must be; default:3.0\n
    | Returns:
    | :-
    | Returns df_out with a 'notes' column
    """
    notes = [[] for _ in range(len(df_out))]
    tops, rts, zs, mzs = df_out['top1_pred'].values, df_out['RT'].values, df_out['charge'].values, df_out.index.values
    # Without precursor intensities nothing tells a fragment from its parent
    abundance = df_out['rel_abundance'].values.astype(float) if 'rel_abundance' in df_out.columns and (df_out['rel_abundance'] > 0).any() else None
    graphs = {}
    for g in {t for t in tops if isinstance(t, str) and '{' not in t}:
        try:
            graphs[g] = glycan_to_nxGraph(g)
        except Exception:
            pass
    # In-source fragments: only a fragment that keeps the reducing end (Y-type: the parent minus a non-reducing part) has the mass of a reducing-end-
    # intact glycan, and only without derivatization (a permethylated Y ion has a free hydroxyl where it lost a residue, 14 Da below the permethylated
    # smaller glycan). It co-elutes with its parent and is a small share of it; with MS1 it has the parent's apex and peak shape too. The old rule (any
    # substructure of the first prediction within 0.25 min, whatever its abundance) put the note on curated ground-truth peaks in four of five cases
    if sample_prep == 'underivatized' and abundance is not None:
        half_width = None
        # ... from one cleavage: the compositions a parent leaves with its reducing end and all but one of its non-reducing parts, as two cleavages in the
        # source are rare. A row of such a composition is that ion whatever structure it is given: where fragments cannot tell which antenna carries a
        # residue, the parent's structure may carry it on the other antenna, which its one cleavage then leaves in place of the row's
        cuts, residues = {}, {}
        for g, graph in graphs.items():
            labels, cuts[g] = dict(graph.nodes(data = 'string_labels')), set()
            for u in graph.nodes():
                if u % 2 or u == max(graph.nodes()):
                    continue
                left, stack = Counter(get_comp(g)), [u]
                while stack:
                    v = stack.pop()
                    stack.extend(graph.successors(v))
                    if v % 2 == 0:
                        left.subtract(residues.setdefault(labels[v], get_comp(labels[v])))
                cuts[g].add(frozenset((k, n) for k, n in left.items() if n))
        for a in range(len(df_out)):
            parents = {}
            for b in range(len(df_out)):
                # (with MS1, the trace heights decide the ratio, as a row's abundance also holds its adducts and charge states)
                if (a == b or abundance[a] <= 0 or (ms1 is None and abundance[b] < fragment_ratio * abundance[a]) or abs(rts[a] - rts[b]) > (0.25 if ms1 is not None else rt_tolerance)
                        or tops[a] not in graphs or tops[b] not in graphs or len(graphs[tops[a]]) >= len(graphs[tops[b]])):
                    continue
                if frozenset((k, n) for k, n in get_comp(tops[a]).items() if n) not in cuts[tops[b]]:
                    continue
                if ms1 is not None:
                    # Both isotope envelopes within 0.5 min of the parent: the fragment's highest point must be the parent's apex (within a scan), its
                    # trace a scaled copy of the parent's (r >= 0.9; ion-trap survey scans give only 10-12 points there), and the parent fragment_ratio times higher
                    ms1_rts, ms1_mzs, ms1_ints, ms1_offsets = ms1
                    half_width = ms1_mz_calibration(ms1, mzs, rts, zs, mz_tolerance = mz_tolerance)[1] if half_width is None else half_width
                    s0, s1 = np.searchsorted(ms1_rts, rts[b] - 0.5), np.searchsorted(ms1_rts, rts[b] + 0.5, side = 'right')
                    traces = np.zeros((2, max(s1 - s0, 0)))
                    for k, t in enumerate((a, b)):
                        spacing = ISOTOPE_SPACING / max(abs(zs[t]), 1)
                        width = 0.5 * spacing if half_width >= 0.2 * spacing else max(half_width, 5e-6 * mzs[t])
                        centers = mzs[t] + spacing * np.arange(3)
                        for j, si in enumerate(range(s0, s1)):
                            scan_mzs, cum = ms1_mzs[ms1_offsets[si]:ms1_offsets[si + 1]], np.concatenate([[0], np.cumsum(ms1_ints[ms1_offsets[si]:ms1_offsets[si + 1]], dtype = np.float64)])
                            traces[k, j] = np.sum(cum[np.searchsorted(scan_mzs, centers + width)] - cum[np.searchsorted(scan_mzs, centers - width)])
                    if (s1 - s0 < 5 or traces[0].std() == 0 or traces[1].std() == 0 or abs(np.argmax(traces[0]) - np.argmax(traces[1])) > 1
                            or np.corrcoef(traces[0], traces[1])[0, 1] < 0.9 or traces[1].max() < fragment_ratio * traces[0].max()):
                        continue
                parents[b] = traces[0].max() / traces[1].max() if ms1 is not None else abundance[a] / abundance[b]
            if parents:
                b = min(parents, key = parents.get)
                notes[a].append(f"Possible in-source fragment of {tops[b]} (co-elutes at {100 * parents[b]:.0f}% of its intensity" + (', same peak shape)' if ms1 is not None else ')'))
    # Peeling products: during release by beta-elimination, the reducing-end GalNAc can lose its 3-linked arm, which then elutes as a glycan of its own
    # (6-linked arms stay); a product is a small share of its source
    classes = glycan_classes(glycan_class)
    if 'O' in classes and abundance is not None:
        arms = {}
        for g, graph in graphs.items():
            root = max(graph.nodes())
            link = next((n for n in graph.successors(root) if graph.nodes[n]['string_labels'].endswith('-3')), None)
            if graph.nodes[root]['string_labels'] == 'GalNAc' and link is not None:
                child = next(graph.successors(link))
                # the arm: child and everything below it, added to the set breadth-first as networkx's descendants adds them, as its order decides the
                # subgraph's node order
                arm, queue = set(), [child]
                for n in queue:
                    for below in graph.succ[n]:
                        if below != child and below not in arm:
                            arm.add(below)
                            queue.append(below)
                arms[g] = graph_to_string(graph.subgraph(arm | {child}))
        for a in range(len(df_out)):
            sources = [b for b in range(len(df_out)) if b != a and abundance[a] > 0 and abundance[b] >= min_ratio * abundance[a] and tops[b] in arms and isinstance(tops[a], str)
                       and tops[a].count('(') == arms[tops[b]].count('(') and compare_glycans(tops[a], arms[tops[b]])]
            if sources:
                b = max(sources, key = lambda b: abundance[b])
                notes[a].append(f"Possible peeling product of {tops[b]} (its 3-linked arm, at {100 * abundance[a] / abundance[b]:.0f}% of its abundance)")
    # A fully specified structure elutes as one peak (two anomers if unreduced), so of several peaks with it at most one is likely that isomer (on the
    # test sets, 45% of such rows had the ground-truth structure, against 72% of the other rows)
    if not unreduced:
        same = defaultdict(list)
        for i, t in enumerate(tops):
            if isinstance(t, str) and not re.search(r'\?|/|\{|\b(Hex|HexNAc|HexN|HexA|dHex|Pen|Sia)\b', t):
                same[t].append(i)
        for rows in same.values():
            for i in rows:
                others = ', '.join(f'{rts[j]:.2f}' for j in sorted(rows, key = lambda j: rts[j]) if j != i)
                if others:
                    notes[i].append(f"Same structure as the peak at {others} min; one of the two is likely another isomer" if len(rows) == 2 else
                                    f"Same structure as the peaks at {others} min; all but one of these {len(rows)} are likely other isomers")
    # Structures of another class (an N-glycan in an O-glycan run) are real glycans in most cases, but outside what the run was set up for. Linear glucose
    # oligomers (the hexose ladders of glycan preparations) come from glycogen, starch or dextrins in the sample or its reagents, in a run of any class
    names = {'N': 'an N-glycan', 'O': 'an O-glycan', 'free': 'a free glycan', 'lipid': 'a glycolipid glycan', 'lipid/free': 'a free or glycolipid glycan'}
    run = ' or '.join(names[c] for c in classes)
    for i, t in enumerate(tops):
        if isinstance(t, str) and re.fullmatch(r'Glc(\([ab?]1-[\d?]\)Glc){2,}', t):
            notes[i].append(f"Glucose oligomer (Glc{t.count('Glc')}, a hexose ladder): likely from glycogen, starch, or dextrins in the sample or reagents, not a "
                            "glycan of its glycoconjugates")
        elif isinstance(t, str) and not in_classes(t, classes):
            name = names.get(get_class(t), 'a glycan of another class')
            notes[i].append(f"{name[0].upper() + name[1:]} by structure, in {run} run")
    df_out['notes'] = ['; '.join(n) for n in notes]
    return df_out


# Immonium ions of peptides (Pro, Val, Leu / Ile, and Lys, which amines of other origin give as well), then those of Phe and Tyr and the y1 ions of Lys and Arg
PEPTIDE_IONS = (70.0651, 72.0808, 86.0964, 129.1022, 120.0808, 136.0757, 147.1128, 175.1190)


def peptide_share(loaded, min_spectra = 50):
    """share of a run's accurate positive-mode MS2 spectra that are of peptides or glycopeptides: with at least three of PEPTIDE_IONS (within 2 mDa) among their
   50 most intense peaks, one of its last four among them. Runs of peptides and glycopeptides held them in 25-85% of their spectra, those of released
   glycans in at most 7%\n
   | Arguments:
   | :-
   | loaded (dataframe): positive-mode MS2 spectra as load_spectra_filepath returns them
   | min_spectra (int): fewest MS2 spectra to tell it from; default:50\n
   | Returns:
   | :-
   | Returns the share, 0 where the spectra do not tell (ion-trap MS2, fewer than min_spectra)
   """
    if loaded.attrs.get('detected_trap') not in ('orbitrap', 'other') or len(loaded) < min_spectra:
        return 0.0
    ions, found = np.array(PEPTIDE_IONS), 0
    for d in loaded['peak_d']:
        if not isinstance(d, dict) or not d:
            continue
        mzs, ints = np.fromiter(d.keys(), float, len(d)), np.fromiter(d.values(), float, len(d))
        hit = (np.abs((mzs[ints >= np.sort(ints)[-50]] if len(ints) > 50 else mzs)[:, None] - ions) <= 0.002).any(axis = 0)
        found += bool(hit.sum() >= 3 and hit[4:].any())
    return found / len(loaded)


def check_reducing_end(spectra_filepath, glycan_class, run_args, loaded = None, n_top = None, n_chosen = None, condensed = None):
    """checks whether another reducing end explains a file better than the chosen one (a forgotten label, or the default 'reduced' for unreduced glycans)\n
   | Arguments:
   | :-
   | spectra_filepath (string): spectra file, as for wrap_inference
   | glycan_class (string or list): glycan class, as for wrap_inference
   | run_args (dict): every other wrap_inference argument, with the chosen reducing end as modification and mass_tag
   | loaded (dataframe): the file as load_spectra_filepath returned it, so it is not read again; default:None
   | n_top (tuple): model predictions of the chosen reducing end among the file's 100 most intense clusters, as (rows, distinct compositions); default:None (processes those clusters)
   | n_chosen (tuple): model predictions of the chosen reducing end in the whole file, as (rows, distinct compositions); default:None (processes the file)
   | condensed (dict): wrap_inference's condensed clusters of loaded, so they are not condensed again for every reducing end; default:None\n
   | Returns:
   | :-
   | Returns the better reducing end as (modification, mass_tag), or None
   """
    # A wrong reducing end shifts every precursor and Y/Z ion, so the model finds few of its structures in the compositions and fragment annotations it gets:
    # under 20 among the 100 most intense clusters, against 24-45 with the right one on the test sets (and up to 14 with a wrong one). Those clusters are then
    # processed with every other reducing end (unreduced, 2AA, 2AB, procainamide, PA, and in positive ion-trap MS2 RFMS and InstantPC); if one
    # gives at least 1.5x as many model predictions (and at least 2), the whole file is processed with it, which takes over if it gives at least 1.5x as many
    # (and at least 5) as the chosen reducing end did. Reducing ends are compared by the compositions of their predictions, each once: a background ion
    # re-fragmented all through a run gives a row every minute or two, and one such ion read as a PA high-mannose (14 rows of one composition against 6 rows of 5
    # under the run's own reduced end) switched a run to PA. The limits that leave a run alone (20 predictions among the top clusters, 50 in the file) count
    # rows, as the right reducing end's real glycans repeat across isomers, charges and adducts. The random state is restored, so a run the check leaves alone
    # stays as it was
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state() if torch else None)
    args = {k: v for k, v in run_args.items() if k != '_return_intermediate'}
    # Every reducing end is tried in the file's own ion mode, which wrap_inference would otherwise override to, and warn of, once for each of them; with
    # the charge carriers that override leaves (none by default: the default Na+ of permethylated glycans follows the mode asked for, which is not the file's)
    file_mode = loaded.attrs.get('detected_mode') if loaded is not None else None
    if file_mode and (args['max_charge'] < 0) != (file_mode == 'negative') and not ('polarity' in loaded.columns and {'+', '-'} <= set(loaded['polarity'])):
        args['max_charge'], args['adducts'] = -args['max_charge'], [] if args['adducts'] is None else args['adducts']
    # and with the file's analyzer, which wrap_inference also overrides to, and warned of up to seven times for a batch's first file (its own run warns once);
    # a file of two analyzers keeps trap as given, as wrap_inference takes one of them
    if loaded is not None and loaded.attrs.get('detected_trap') and not ('analyzer' in loaded.columns and loaded['analyzer'].nunique() > 1):
        args['trap'] = loaded.attrs['detected_trap']
    chosen = ('custom' if args['modification'] in (None, 'custom') else args['modification'], args['mass_tag'] or None)
    # A label the user gave (custom with its mass_tag) is a decision, not a forgotten reducing end: the model knows few tagged spectra, so few predictions do not make it wrong
    if chosen[0] == 'custom' and chosen[1]:
        return None
    # A reducing end the spectra themselves name (its Y ions) needs no comparison: the model knows few glycans of the newer labels, so a run of theirs gave
    # too few predictions under any reducing end, and an empty table or a hint at a wrong label
    # (of a run that switches its polarity, the positive-mode spectra)
    read = loaded[loaded['polarity'] == '+'] if loaded is not None and 'polarity' in loaded.columns and {'+', '-'} <= set(loaded['polarity']) else loaded
    if (shown := spectra_reducing_end(read, args['sample_prep'], given = chosen) if loaded is not None and args['max_charge'] > 0 else None) is not None:
        if shown == chosen:
            return None
        print(f"WARNING: The MS2 spectra of {os.path.basename(spectra_filepath)} hold the Y ions of {CUSTOM_ENDS.get(shown, shown[0])} glycans, not of "
              f"{CUSTOM_ENDS.get(chosen, chosen[0])} ones. Overriding the reducing end to '{CUSTOM_ENDS.get(shown, shown[0])}'.")
        return shown
    # Nor does a label that has no name here but whose mass they tell: 3% of the spectra or more held its ions in most labeled runs, twice as many as those of
    # any other mass, and at most 1.7% in runs of unlabeled ones. The heavier ones, among them the peptide of a glycopeptide, and those that fewer spectra
    # hold are compared below
    known = {e: e[1] or composition_to_mass({}, modification = e[0]) - composition_to_mass({}) for e in Y_ION_ENDS['underivatized'] if e != ('custom', None)}
    labels = [(next((e for e, mass in known.items() if abs(mass - tag) <= 0.005), ('custom', tag)), tag, share) for tag, share in (
        spectra_label_masses(read) if args['sample_prep'] == 'underivatized' and args['max_charge'] > 0 and loaded is not None else [])]
    if labels and labels[0][0] != chosen and labels[0][1] <= 450 and labels[0][2] >= max([0.03] + [2 * share for _, _, share in labels[1:]]) and spectra_sample_prep(read) == 'underivatized':
        shown, tag, _ = labels[0]
        print(f"WARNING: The MS2 spectra of {os.path.basename(spectra_filepath)} hold the Y ions of glycans with a label of {tag} Da, not of {CUSTOM_ENDS.get(chosen, chosen[0])} ones. "
              f"Overriding the reducing end to {repr(shown[0]) if shown[1] is None else repr(shown[0]) + f' with mass_tag = {shown[1]}'}.")
        return shown
    ends = {'reduced': ('reduced', None), 'unreduced': ('custom', None), **{k: (k, None) for k in ('2AA', '2AB', 'procainamide', 'PA')}}
    # (accurate MS2 name RFMS and InstantPC by their Y ions, so their few predictions, which chance fits of a 2AA run matched, only count in ion-trap MS2)
    if args['sample_prep'] == 'underivatized' and args['max_charge'] > 0 and loaded is not None and loaded.attrs.get('detected_trap') not in ('orbitrap', 'other'):
        ends |= {k: (k, None) for k in ('RFMS', 'InstantPC')}
    ends |= {CUSTOM_ENDS.get(end, f'custom-labeled ({tag} Da)' if end[0] == 'custom' else end[0]): end for end, tag, _ in labels}
    names = {v: k for k, v in ends.items()}
    found, out = ({} if n_top is None else {chosen: n_top}), None
    # Condensing the whole file took as long as the rest of each run on its 100 most intense clusters, and it is the same for every reducing end (but for
    # orbitrap isotope corrections, which the cache key catches)
    condensed = {} if condensed is None else condensed

    def n_strong(df):
        # the model predictions the run can report (attrs['off_mass']: precursors that miss their structure by ppm_thresh, see wrap_inference), as rows and
        # distinct compositions; not those of three or more hexoses alone: glucose oligomers (hexose ladders from glycogen, starch or dextrins) come with free
        # reducing ends into preparations of every reducing end, and a model that knows them named a dilute reduced run's unreduced ladder (Hex3-Hex9, 120 rows
        # of 15 compositions against 13 of 9 reduced N-glycans) and switched it to unreduced
        if 'evidence' not in df.columns:
            return 0, 0
        comps = [tuple(sorted(c.items())) if isinstance(c, dict) else c for e, c, k in zip(df['evidence'], df['composition'], zip(df.index, df['RT'])) if
                 e == 'strong' and k not in df.attrs.get('off_mass', ()) and not (isinstance(c, dict) and set(c) == {'Hex'} and c['Hex'] >= 3)]
        return len(comps), len(set(comps))

    for end in [chosen] + [e for e in ends.values() if e != chosen]:
        if found.get(chosen, (0, 0))[0] >= 20:
            break
        if end not in found:
            df_end = wrap_inference(spectra_filepath, glycan_class, **{**args, 'modification': end[0], 'mass_tag': end[1]}, _return_intermediate = True,
                                    _loaded = loaded, _top_clusters = 100, _condensed = condensed)
            found[end] = n_strong(df_end)
    best = max(found, key = lambda e: found[e][1])
    if found[chosen][0] < 20 and found[best][1] >= max(2, 1.5 * found[chosen][1]):
        if n_chosen is None:
            df_end = wrap_inference(spectra_filepath, glycan_class, **args, _return_intermediate = True, _loaded = loaded, _condensed = condensed)
            n_chosen = n_strong(df_end)
        df_end = wrap_inference(spectra_filepath, glycan_class, **{**args, 'modification': best[0], 'mass_tag': best[1]}, _return_intermediate = True,
                                _loaded = loaded, _condensed = condensed)
        n_best = n_strong(df_end)
        chosen_name = names.get(chosen, f'custom-labeled ({chosen[1]} Da)' if chosen[0] == 'custom' else chosen[0])
        # A wrong reducing end gave at most 25 model predictions on the test sets (5-187 with the right one), so a file with 50 or more under the chosen one
        # holds glycans of that reducing end: GPST000461's partly unreduced permethylated milk oligosaccharides gave 127 reduced against 158 unreduced
        switch = n_best[1] >= max(5, 1.5 * n_chosen[1]) and n_chosen[0] < 50
        print(f"WARNING: With {chosen_name} glycans, {os.path.basename(spectra_filepath)} gave {n_chosen[0]} predicted structures of {n_chosen[1]} compositions; "
              f"with {names[best]} glycans, it gives {n_best[0]} of {n_best[1]}. " + (f"Overriding the reducing end to '{names[best]}'." if switch else f"Keeping '{chosen_name}', but check the reducing end."))
        if switch:
            out = best
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    if rng[2] is not None:
        torch.set_rng_state(rng[2])
    return out


# Y ions (singly charged) that name a reducing end: the reducing-end residue alone and with the residue beside it, HexNAc with Fuc, HexNAc, or Hex, and Hex with
# Hex; labeled and reduced glycans are told apart from each other, and of permethylated glycans the reduced from the unreduced ('custom'). Reducing ends are
# (modification, mass_tag), those of 'custom' with a name: aminoxyTMT sixplex is aminoxyTMT (zero) with four 13C and one 15N in every channel, and
# methylamidation of the sialic acids also turns the carboxyl of 2-AA into a methylamide, light or with six 13C in its ring (two samples in one run)
Y_ION_RESIDUES = [{'HexNAc': 1}, {'HexNAc': 1, 'dHex': 1}, {'HexNAc': 2}, {'Hex': 1, 'HexNAc': 1}, {'Hex': 1}, {'Hex': 2}]
CUSTOM_ENDS = {('custom', None): 'unreduced', ('custom', 301.2317): 'aminoxyTMT sixplex', ('custom', 134.0844): '2-AA methylamide', ('custom', 140.1045): '2-AA methylamide, 13C6'}
Y_ION_ENDS = {'underivatized': [(end, None) for end in ('reduced', '2AA', '2AB', 'procainamide', 'PA', 'APTS', 'aminoxyTMT', 'GirardP', 'RFMS', 'InstantPC')] + list(CUSTOM_ENDS),
              'permethylated': [('reduced', None), ('custom', None)]}


def spectra_reducing_end(loaded, sample_prep = 'underivatized', min_spectra = 50, min_share = 0.01, given = None):
    """tells a run's reducing end from the Y ions among the 50 most intense peaks (within 10 ppm, at least 0.005 m/z) of its accurate positive-mode MS2
   spectra: the one whose ions at least min_share of the spectra hold, and clearly more than hold any other's. Underivatized glycans show the labeled or
   reduced residue and that residue with its neighbor, each twice as often as any other reducing end's: labeled and reduced runs held their own in 1.2-41%
   of their spectra and any other's in at most 0.5%, but for unreduced Y ions (up to 5.4% in a reduced run with 37%) and the 2-AA ions of procainamide
   glycans (their label loses its amide, 2.6-9.7% against 24-27%). Permethylated glycans show the reducing-end HexNAc or that with its core fucose, five times
   as often as with the other end: reduced runs held theirs in up to 46%, unreduced ones in 1.8-4.5%, and the other's in a tenth of that or less\n
   | Arguments:
   | :-
   | loaded (dataframe): positive-mode MS2 spectra as load_spectra_filepath returns them
   | sample_prep (string): 'underivatized' or 'permethylated'; default:'underivatized'
   | min_spectra (int): fewest MS2 spectra to tell it from; default:50
   | min_share (float): smallest share of the spectra that hold the reducing end's ions; default:0.01
   | given (tuple): the run's reducing end as (modification, mass_tag), which is compared, too, if it is another one, so that a trace of a listed one does not
   |                pass for the run's; default:None\n
   | Returns:
   | :-
   | Returns the reducing end as (modification, mass_tag), as wrap_inference takes them, or None where the spectra do not tell (ion-trap MS2, fewer than
   | min_spectra, no clear share, another sample_prep, or underivatized unreduced glycans, whose Y ions labeled glycans also form)
   """
    if loaded.attrs.get('detected_trap') not in ('orbitrap', 'other') or len(loaded) < min_spectra or sample_prep not in Y_ION_ENDS:
        return None
    ends, permethylated = list(dict.fromkeys(Y_ION_ENDS[sample_prep] + ([given] if given else []))), sample_prep == 'permethylated'
    # (the oxygen a Y ion gains in place of the glycosidic bond carries a hydrogen, not a methyl)
    ions = np.array([[composition_to_mass(c, sample_prep = sample_prep, modification = None if end == 'custom' else end) + (tag or 0) - permethylated * calculate_adduct_mass('CH2')
                      + PROTON_MASS for c in Y_ION_RESIDUES] for end, tag in ends])
    hits = np.zeros(ions.shape)
    for d in loaded['peak_d']:
        if not isinstance(d, dict) or not d:
            continue
        mzs, ints = np.fromiter(d.keys(), float, len(d)), np.fromiter(d.values(), float, len(d))
        top = mzs[ints >= np.sort(ints)[-50]] if len(ints) > 50 else mzs
        hits += np.any(np.abs(top[:, None, None] - ions) <= np.maximum(0.005, 1e-5 * ions), axis = 0)
    shares = hits / len(loaded)
    shares = shares[:, :2].max(axis = 1) if permethylated else np.maximum(np.minimum(shares[:, 0], shares[:, 1:4].max(axis = 1)), np.minimum(shares[:, 4], shares[:, 5]))
    best = int(np.argmax(shares))
    # (the light and the heavy form of one label share a run, so neither speaks against the other)
    label = CUSTOM_ENDS.get(ends[best], ends[best][0]).split(',')[0]
    others = [s for s, end in zip(shares, ends) if CUSTOM_ENDS.get(end, end[0]).split(',')[0] != label]
    # (one or two spectra are chance: a blank of 79 spectra held an ion pair of InstantPC in one of them)
    told = shares[best] >= max(min_share, 3 / len(loaded)) and shares[best] >= (5 if permethylated else 2) * max(others)
    return ends[best] if told and (permethylated or ends[best] != ('custom', None)) else None


# Oxonium ions (singly charged B ions) of permethylated glycans (HexNAc, NeuAc, Hex-HexNAc, NeuAc-Hex-HexNAc) and of underivatized ones (HexNAc with its
# losses of water, Hex-HexNAc, NeuAc less water); their shares of a run's MS2 spectra tell its derivatization (spectra_sample_prep)
SAMPLE_PREP_IONS = {'permethylated': (260.1492, 376.1966, 464.2490, 825.4227), 'underivatized': (138.0550, 168.0655, 186.0761, 204.0867, 274.0921, 292.1027, 366.1395)}


def spectra_sample_prep(loaded, min_spectra = 50, min_share = 0.1, ratio = 5):
    """tells whether a run's glycans are permethylated or underivatized from the oxonium ions among the 50 most intense peaks (within 0.02 m/z) of its
   accurate positive-mode MS2 spectra: the derivatization whose ions at least min_share of the spectra hold, and ratio times as many as hold the other's.
   On the test sets, permethylated runs held their ions in 42-97% of their spectra and underivatized ions in at most 2.4%, underivatized runs theirs in
   19-53% and permethylated ones in at most 1.1%; ion-trap MS2 lose the ions below their low-mass cutoff\n
   | Arguments:
   | :-
   | loaded (dataframe): positive-mode MS2 spectra as load_spectra_filepath returns them
   | min_spectra (int): fewest MS2 spectra to tell it from; default:50
   | min_share (float): smallest share of the spectra that hold the derivatization's ions; default:0.1
   | ratio (float): how many times as many spectra hold its ions as the other's; default:5\n
   | Returns:
   | :-
   | Returns 'permethylated', 'underivatized', or None where the spectra do not tell (ion-trap MS2, fewer than min_spectra, or neither share clear)
   """
    if loaded.attrs.get('detected_trap') not in ('orbitrap', 'other') or len(loaded) < min_spectra:
        return None
    ions, hits = {k: np.array(v) for k, v in SAMPLE_PREP_IONS.items()}, dict.fromkeys(SAMPLE_PREP_IONS, 0)
    for d in loaded['peak_d']:
        if not isinstance(d, dict) or not d:
            continue
        mzs, ints = np.fromiter(d.keys(), float, len(d)), np.fromiter(d.values(), float, len(d))
        # (all peaks at least as intense as the 50th, so that ties do not depend on sort order)
        top = mzs[ints >= np.sort(ints)[-50]] if len(ints) > 50 else mzs
        for k, v in ions.items():
            hits[k] += bool(np.any(np.abs(top[:, None] - v) <= 0.02))
    perm, und = hits['permethylated'] / len(loaded), hits['underivatized'] / len(loaded)
    return 'permethylated' if perm >= min_share and perm >= ratio * und else 'underivatized' if und >= min_share and und >= ratio * perm else None


# Polysiloxanes, the commonest background of nanoflow LC-MS: (C2H6OSi)n as [M+H]+, less CH4, and less C3H8Si, with their 29Si and 13C peaks. Two of them
# (445.1200 and 299.0617) lie a Fuc apart, which made a label of 76.9648 Da of the background of an unlabeled run (11% of its spectra)
SILOXANE_IONS = np.array([n * 74.018792 + PROTON_MASS - loss + k * 1.0005 for n in range(3, 11) for loss in (0, 16.031300, 72.039527) for k in (0, 1, 2)])
# Metal ions that a glycan's fragment can hold in place of as many protons as they have charges, but for the one that charges it: (mass, charge) of Na+, K+,
# Ca2+, Mg2+, and Fe3+
METAL_IONS = [(22.989218, 1), (38.963158, 1), (39.961494, 2), (23.983945, 2), (55.933291, 3)]


def spectra_label_masses(loaded, min_spectra = 50, min_share = 0.01):
    """tells the mass of a label CandyCrunch has no name for from the Y ions of accurate positive-mode MS2 spectra: a labeled HexNAc stands beside the ion that has
   a second HexNAc or a core fucose more, and the lighter one of such a pair that no unlabeled glycan explains is HexNAc and the label. Not told the labels,
   it found the right one first in 55 of 57 runs of eight labels, and second in the other two, within 4 mDa\n
   | Arguments:
   | :-
   | loaded (dataframe): positive-mode MS2 spectra as load_spectra_filepath returns them
   | min_spectra (int): fewest MS2 spectra to tell it from; default:50
   | min_share (float): smallest share of the spectra that hold such a pair among their 50 most intense peaks; default:0.01\n
   | Returns:
   | :-
   | Returns the two commonest as (mass over the free glycan, as wrap_inference takes it as mass_tag; share of the spectra), the commonest first; none where the
   | spectra do not tell
   """
    if loaded.attrs.get('detected_trap') not in ('orbitrap', 'other') or len(loaded) < min_spectra:
        return []
    residues = {r: composition_to_mass({r: 1}) - calculate_adduct_mass('H2O') for r in ('HexNAc', 'dHex', 'Hex', 'Neu5Ac', 'Neu5Gc')}
    lighter, spectrum = [], []
    for i, d in enumerate(loaded['peak_d']):
        if not isinstance(d, dict) or len(d) < 2:
            continue
        mzs, ints = np.fromiter(d.keys(), float, len(d)), np.fromiter(d.values(), float, len(d))
        top = mzs[ints >= np.sort(ints)[-50]] if len(ints) > 50 else mzs
        apart = top[None, :] - top[:, None]
        found = top[((np.abs(apart - residues['HexNAc']) <= 0.005) | (np.abs(apart - residues['dHex']) <= 0.005)).any(axis = 1)]
        lighter += found.tolist()
        spectrum += [i] * len(found)
    order = np.argsort(lighter, kind = 'stable')
    masses, spectrum = np.array(lighter)[order] - PROTON_MASS, np.array(spectrum, int)[order]
    # Ions of unlabeled glycans, also reduced ones, with one or two waters less, and their isotope peaks (15 mDa: some TOF spectra are that far off)
    glycans = np.unique([sum(n * m for n, m in zip(c, residues.values())) for c in product(range(6), range(4), range(7), range(4), range(2))])
    water, hydrogens = calculate_adduct_mass('H2O'), composition_to_mass({'Hex': 1}, modification = 'reduced') - composition_to_mass({'Hex': 1})
    # ... or with a metal ion in place of protons (Fe3+ on 7% of the spectra's core fragments in a nanoPGC run), and polysiloxanes
    metals = [m - z * PROTON_MASS for m, z in METAL_IONS]
    known = np.sort(np.concatenate([glycans + n * water + h + k * 1.00335 for n in (-2, -1, 0, 1) for h in (0, hydrogens, *metals) for k in (0, 1, 2)] + [SILOXANE_IONS - PROTON_MASS]))
    at = np.searchsorted(known, masses)
    tags = masses - composition_to_mass({'HexNAc': 1})
    keep = (np.minimum(np.abs(masses - known[np.minimum(at, len(known) - 1)]), np.abs(masses - known[np.maximum(at, 1) - 1])) > 0.015) & (tags > 20) & (tags < 700)
    tags, spectrum, labels = tags[keep], spectrum[keep], []
    ends = np.searchsorted(tags, tags + 0.008, 'right')
    held = np.array([len(set(spectrum[i:j])) for i, j in enumerate(ends)])
    for i in np.argsort(-held, kind = 'stable'):
        tag = float(np.median(tags[i:ends[i]]))
        if held[i] < max(3, min_share * len(loaded)) or len(labels) == 2:
            break
        # (not a larger Y ion of a commoner label, or an isotope peak of one)
        if not any(np.abs(tag - t - glycans - k * 1.00335).min() <= 0.015 for t, _ in labels for k in (0, 1, 2)):
            labels.append((round(tag, 4), float(held[i] / len(loaded))))
    return labels


# Products of derivatized sialic acids whose B ions name a derivatization (spectra_sialic_derivatization), as wrap_inference's sialic_derivatization takes it. A
# lactone's are those of a sialic acid that lost water, and isopropylamides beside methylamides are those of another derivatization (SALSA)
SIALIC_B_IONS = {'methylamide': ('methylamide', 'methylamide'), 'amide': 'EEA', 'isopropylamide': None}


def spectra_sialic_derivatization(loaded, min_spectra = 50, min_share = 0.01):
    """tells how the sialic acids of a run's underivatized glycans were derivatized from their B ions, alone and with Hex-HexNAc, among the 50 most intense
   peaks (within 10 ppm, at least 0.005 m/z) of its accurate positive-mode MS2 spectra: the product of which at least min_share of the spectra hold both
   sizes. Methylamidated runs held them in 7.9-75% of their spectra and N-glycan runs with amidated a2-3 sialic acids in 1.0-8.1% (two runs of few sialic
   acids in 0.2-0.6%), runs of underivatized sialic acids in at most 0.22%\n
   | Arguments:
   | :-
   | loaded (dataframe): positive-mode MS2 spectra as load_spectra_filepath returns them
   | min_spectra (int): fewest MS2 spectra to tell it from; default:50
   | min_share (float): smallest share of the spectra that hold a product's ions; default:0.01\n
   | Returns:
   | :-
   | Returns the derivatization as wrap_inference's sialic_derivatization takes it (('methylamide', 'methylamide') or 'EEA'), or None where the spectra show
   | none of them (ion-trap MS2, fewer than min_spectra, underivatized sialic acids, or another derivatization)
   """
    if loaded.attrs.get('detected_trap') not in ('orbitrap', 'other') or len(loaded) < min_spectra:
        return None
    ions = np.array([[composition_to_mass(c, sialic_derivatization = (p, p)) - calculate_adduct_mass('H2O') + PROTON_MASS for c in ({'Neu5Ac': 1}, {'Neu5Ac': 1, 'Hex': 1, 'HexNAc': 1})]
                     for p in SIALIC_B_IONS])
    hits = np.zeros(ions.shape)
    for d in loaded['peak_d']:
        if not isinstance(d, dict) or not d:
            continue
        mzs, ints = np.fromiter(d.keys(), float, len(d)), np.fromiter(d.values(), float, len(d))
        top = mzs[ints >= np.sort(ints)[-50]] if len(ints) > 50 else mzs
        hits += np.any(np.abs(top[:, None, None] - ions) <= np.maximum(0.005, 1e-5 * ions), axis = 0)
    shown = [p for p, share in zip(SIALIC_B_IONS, hits.min(axis = 1) / len(loaded)) if share >= max(min_share, 3 / len(loaded))]
    return SIALIC_B_IONS[shown[0]] if len(shown) == 1 else None


# MALDI-TOF MS spectra (quantify_maldi): the mean spacing of a glycan's isotope peaks, and what a sodium in place of an acid's proton adds
MALDI_ISOTOPE_SPACING, SODIUM_SALT = 1.00286, mass_dict['Na+'] - PROTON_MASS
# The other ions a glycan forms beside its main one, by their distance from it: potassium for the sodium, or sodium and potassium for the proton, and
# dihydroxybenzoic acid, the usual matrix, bound with loss of water
MALDI_MINOR_IONS = {'Na+': (mass_dict['K+'] - mass_dict['Na+'], 136.01604), 'H+': (SODIUM_SALT, mass_dict['K+'] - PROTON_MASS, 136.01604)}
# The nominal masses beside a glycan's at which its decoys stand
MALDI_DECOYS = (-11, -9, -7, -5, 5, 6, 7, 9, 11, 13)


def mass_error_path(mzs, errors, weights, span):
    """the mass error of a MALDI-TOF spectrum as a function of m/z, which can drift by 100s of ppm over a spectrum. The errors of its peaks against every
    glycan mass nearby are mostly those of chance matches, so the function is the path along ln(m/z) through the most weight of errors that agree at the
    least change (dynamic programming over steps of 3% in m/z and 5 ppm), then the local mean of the errors within 25 ppm of that path\n
    | Arguments:
    | :-
    | mzs (array): m/z of each match
    | errors (array): its mass error in ppm
    | weights (array): its weight
    | span (float): the largest error to consider, in ppm\n
    | Returns:
    | :-
    | Returns a tuple of (ln(m/z) of the path's points, its error at each in ppm, the scatter of the errors around it in ppm); None with fewer than 5 matches
    | along the path
    """
    if len(mzs) < 5:
        return None
    width, cost, levels, x = 0.03, 0.015, np.arange(-span, span + 1, 5.0), np.log(mzs)
    steps = np.round(x / width).astype(int)
    first = steps.min()
    gains = np.zeros((steps.max() - first + 1, len(levels)))
    np.add.at(gains, steps - first, weights[:, None] * np.exp(-0.5 * ((errors[:, None] - levels) / 10) ** 2))
    change, total, origins = np.abs(levels[:, None] - levels), gains[0] - 0.1 * cost * np.abs(levels), []
    steep, change = (change / width / 1.2e6) ** 2, cost * change
    for k in range(1, len(gains)):
        # (a change costs its size and its squared slope, the latter more at higher m/z, where ions of one Da error are fewer ppm apart)
        reached = total - change - steep * np.exp(2 * (first + k) * width)
        origins.append(reached.argmax(axis = 1))
        total = reached.max(axis = 1) + gains[k]
    path = [int(total.argmax())]
    for origin in origins[::-1]:
        path.append(int(origin[path[-1]]))
    points, line = (np.arange(len(gains)) + first) * width, levels[path[::-1]]
    rest = errors - np.interp(x, points, line)
    near = np.abs(rest) < 25
    if near.sum() < 5:
        return None
    kernel = np.exp(-0.5 * ((points[:, None] - x[near]) / 0.05) ** 2) * weights[near]
    for _ in range(2):
        line = line + (kernel * rest[near]).sum(axis = 1) / (kernel.sum(axis = 1) + 0.5)
        rest = errors - np.interp(x, points, line)
    # (the scatter without the chance matches among them)
    near = np.abs(rest) < 25
    near = np.abs(rest) < max(4 * 1.4826 * np.median(np.abs(rest[near])), 10)
    return points, line, 1.4826 * float(np.median(np.abs(rest[near])))


def calibrate_maldi(mzs, ints, masses, counts, span = 700.0):
    """the mass error of a MALDI-TOF MS spectrum as a function of m/z, and how much of the spectrum it makes glycans, from its 200 strongest peaks that a 13C
    peak of a glycan's height follows and no peak of half their height precedes, against every glycan ion within span ppm (spectra stand up to 500 ppm off, 1
    Da at m/z 2,000, where a narrower search finds the glycans one isotope peak away)\n
    | Arguments:
    | :-
    | mzs (array): the spectrum's peaks, sorted
    | ints (array): their areas
    | masses (array): m/z of the glycan ions, sorted
    | counts (array): how common each is (structures in the database)
    | span (float): the largest mass error, in ppm; default:700\n
    | Returns:
    | :-
    | Returns a tuple of (ln(m/z) of the points of the calibration, mass error at each in ppm, weight of the peaks it puts on glycans: the logarithm of their
    | intensity times that of the glycan's count); None without a calibration
    """
    total = np.concatenate([[0.0], np.cumsum(ints)])
    beside = [total[np.searchsorted(mzs, mzs + d + 0.15)] - total[np.searchsorted(mzs, mzs + d - 0.15)] for d in (MALDI_ISOTOPE_SPACING, -MALDI_ISOTOPE_SPACING)]
    second = 5.3e-4 * mzs * ints
    top = np.flatnonzero((beside[0] > 0.4 * second) & (beside[0] < 2.5 * second) & (beside[1] < 0.5 * ints) & (mzs > masses[0] - 1) & (mzs < masses[-1] + 1))
    top = top[np.argsort(-ints[top], kind = 'stable')][:200]
    lo, hi = np.searchsorted(masses, mzs[top] * (1 - span * 1e-6)), np.searchsorted(masses, mzs[top] * (1 + span * 1e-6))
    peak, ion = np.repeat(top, hi - lo), np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)] + [np.zeros(0)]).astype(int)
    errors, weights = (mzs[peak] / masses[ion] - 1) * 1e6, np.log1p(ints[peak] / np.median(ints)) * np.log1p(counts[ion])
    path = mass_error_path(mzs[peak], errors, weights, span)
    if path is None:
        return None
    explained = np.zeros(len(mzs))
    np.maximum.at(explained, peak, weights * np.exp(-0.5 * ((errors - np.interp(np.log(mzs[peak]), *path[:2])) / 8) ** 2))
    return path[0], path[1], float(explained.sum())


def check_maldi_settings(survey, compositions, name, rivals = None, modification = None, mass_tag = None, sample_prep = 'underivatized', sialic_derivatization = None,
                         mode = 'positive', other_mode = False, adducts = None):
    """whether the MS spectra of a MALDI-TOF file show its glycans with another reducing end or derivatization than given: no fragments tell in them, and at
    masses shifted alike a glycan passes for another one. The settings compete by how much of the three spectra with the most peaks calibrate_maldi puts on
    the common glycans at the masses they have with each, and others take over if that is at least twice as much as with those given, and are named in a warning from 1.5x on.
    With the wrong glycan class another reducing end can fit better than the right one, so where the run's class asks for other settings, all of the classes choose
    them, and a class that explains at least twice as much as the run's own is named in a warning\n
    | Arguments:
    | :-
    | survey (tuple): the file's (survey scans, names of its MS spectra), from process_maldi_stack
    | compositions (tuple): the run's compositions, from maldi_compositions
    | name (string): the file's name
    | rivals (dict): the glycan classes the run does not look for, each with its compositions, from maldi_compositions; default:None
    | modification (string): reducing end, None for a free one or one labeled by its mass; default:None
    | mass_tag (float): mass of a custom reducing-end label; default:None
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
    | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization, as in wrap_inference; default:None
    | mode (string): ion mode, 'negative' or 'positive'; default:'positive'
    | other_mode (bool): whether the file may be of the other ion mode, as it does not state its own; default:False
    | adducts (string or list): the ions that carry the charge, if given; default:None\n
    | Returns:
    | :-
    | Returns a dictionary of the settings that take over (modification, mass_tag, sample_prep, sialic_derivatization, and mode), and of adducts (['Na+']) if none
    | are given and the glycans are sodium adducts; empty if those given stand
    """
    # A deuteroperacetylated run keeps its settings: the check knows no other derivatization of such glycans, and the few MS peaks of a purified oligosaccharide
    # fit underivatized compositions by chance
    if sample_prep == 'deuteroperacetylated':
        return {}
    # (a taxon can have no glycans of another class)
    (_, mzs, ints, offsets), counts, rivals = survey[0], compositions[1] or compositions[0], {c: v for c, v in (rivals or {}).items() if v}
    pools = {'own': counts, 'all': dict(sum((Counter(c) for c in rivals.values()), Counter(counts))), **rivals}
    pools = {k: common if len(common := {c: n for c, n in pool.items() if n >= 5}) >= 20 else pool for k, pool in pools.items()}
    richest = np.argsort(-np.diff(offsets), kind = 'stable')[:3]
    spectra = [(mzs[a:b][order].astype(float), ints[a:b][order].astype(float)) for a, b in zip(offsets[richest], offsets[richest + 1]) for order in [np.argsort(mzs[a:b], kind = 'stable')]]
    carriers = {'negative': [-PROTON_MASS], 'positive': [carrier_mass(a) for a in ([adducts] if isinstance(adducts, str) else adducts or []) if a[-1] == '+'] or [PROTON_MASS, mass_dict['Na+']]}
    masses = {}

    def weight(setting, spectra, pool = 'own'):
        end, tag, prep, sialic, polarity = setting
        if (prep, sialic, pool) not in masses:
            listed = [(composition_to_mass(v, sample_prep = prep, sialic_derivatization = sialic), n) for c, n in pools[pool].items() for v in (
                sialic_linkage_splits(dict(c), sialic) if sialic is not None else [dict(c)])]
            masses[(prep, sialic, pool)] = np.array(sorted(listed), dtype = float).T
        # (a reducing end shifts every glycan by the same mass)
        end_mass = composition_to_mass({}, sample_prep = prep, modification = end) - composition_to_mass({}, sample_prep = prep) + (tag or 0)
        # (a peak's 13C isotope as the peak itself takes a calibration hundreds of ppm off, which counts against a reading)
        expected, counted = masses[(prep, sialic, pool)]
        read = {c: [calibrate_maldi(*s, expected + end_mass + c, counted) for s in spectra] for c in carriers[polarity]}
        return max((sum(r[2] * (1 - np.abs(r[1]).mean() / 2000) for r in x if r), c) for c, x in read.items())

    given = (modification, mass_tag, sample_prep, sialic_derivatization, mode)
    ends = [(None, None)] + [(end, None) for end in ('reduced', '2AA', '2AB', 'PA', 'procainamide', 'GirardP')]
    # (labels whose Schiff base was not reduced are 2 H lighter)
    unreduced = {(None, round(composition_to_mass({}, modification = end) - composition_to_mass({}) - 2 * HYDROGEN_MASS, 4)): end for end in ('2AA', '2AB', 'PA', 'procainamide')}
    ends = dict.fromkeys(ends + list(unreduced) + [given[:2]])
    others = [end + ('underivatized', sialic) for end in ends for sialic in dict.fromkeys((None, 'EE', 'SALSA', sialic_derivatization))]
    others += [end + ('permethylated', None) for end in dict.fromkeys([(None, None), ('reduced', None), given[:2]])]
    others = [x + (polarity,) for x in others for polarity in (('positive', 'negative') if other_mode else (mode,))]

    def judge(pool):
        # The spectrum with the most peaks names the best three, which all of the spectra then judge, beside the best one's with the sialic acids as given (few of a
        # sample's glycans can tell their derivatization); of those within a fifth of the best, the one that changes the fewest settings
        alone = {x: weight(x, spectra[:1], pool)[0] for x in others if x != given}
        top = sorted(alone, key = alone.get, reverse = True)[:3]
        weights = {x: weight(x, spectra, pool) for x in dict.fromkeys(top + [x for x in [top[0][:3] + (sialic_derivatization, top[0][4])] if x in alone])}
        best = max(weights, key = lambda x: (weights[x][0] > max(weights.values())[0] / 1.2, -sum(a != b for a, b in zip((x[:2],) + x[2:], (given[:2],) + given[2:])), weights[x]))
        own = weight(given, spectra, pool)
        return own, best, weights, weights[best][0] >= max(1.5 * own[0], 40)

    own, best, weights, other = judge('own')
    if other and rivals and (wider := judge('all'))[1] != best:
        own, best, weights, other = wider
    settled = best if other and weights[best][0] >= 2 * own[0] else given
    if rivals and (seen := max((weight(settled, spectra, c)[0], c) for c in rivals))[0] >= max(2 * weight(settled, spectra)[0], 40):
        print(f"WARNING: the MS peaks of {name} fit {seen[1]}-glycans at least twice as well as the glycan class given; check glycan_class.")
    # (the ion that carries the charge, where it is not given, holds for the precursors of the MS/MS spectra too)
    sodium = {'adducts': ['Na+']} if adducts is None else {}
    if not other:
        return sodium if own[1] == mass_dict['Na+'] and own[0] > 0 else {}
    shown = {k: v for k, v, g in zip(('modification', 'mass_tag', 'sample_prep', 'sialic_derivatization', 'mode'), best, given) if v != g}
    if 'modification' in shown or 'mass_tag' in shown:
        shown.update(modification = best[0] or 'custom', mass_tag = best[1])
    said = [f"the reducing end to '{best[0] or 'unreduced'}'" if best[1] is None else f"the reducing end to {unreduced.get(best[:2], 'custom')} without reduction (mass_tag = {best[1]})"] * ('modification' in shown) + [f"the derivatization to sample_prep = '{best[2]}'"] * ('sample_prep' in shown) + [
        f"the derivatization of the sialic acids to {best[3]!r}"] * ('sialic_derivatization' in shown) + [f"the ion mode to {best[4]}"] * ('mode' in shown)
    said = ', '.join(said[:-1]) + (', and ' if len(said) > 2 else ' and ') * (len(said) > 1) + said[-1]
    switch = weights[best][0] >= 2 * own[0]
    print(f"WARNING: with the settings given, glycans explain {own[0]:.0f} of the MS peaks of {name} by weight, and with other ones {weights[best][0]:.0f}. "
          + (f"Overriding {said}." if switch else f"Keeping the settings, but check whether to change {said}."))
    carrier = (weights[best] if switch else own)[1]
    return {**(shown if switch else {}), **(sodium if carrier == mass_dict['Na+'] else {})}


def read_maldi_spectrum(mzs, ints, ions, guide, curve = None):
    """reads one MALDI-TOF MS spectrum for quantify_maldi: calibrates it on its glycans, resolves it into isotope envelopes, one on every nominal mass (glycans
    1-3 Da apart overlap), and scores the envelope at each glycan ion and each decoy mass by its mass, its amount over the local background (the amount
    of the envelopes at decoy masses within 15% of its m/z), and how many structures the database has for the composition\n
    | Arguments:
    | :-
    | mzs (array): the spectrum's peaks, sorted
    | ints (array): their areas
    | ions (dict): the ions to look for, from quantify_maldi
    | guide (tuple): m/z and weights of the ions to calibrate it on
    | curve (tuple): its calibration (calibrate_maldi) if the guide gives none; default:None\n
    | Returns:
    | :-
    | Returns a dictionary of score and decoy_score (-inf where there is none), amount (the ions' areas, 0 where the spectrum does not show them), error (ppm
    | after calibration), and curve; None without a calibration
    """
    curve = calibrate_maldi(mzs, ints, *guide) or curve
    if curve is None:
        return None
    spacing, size, peaks, total = MALDI_ISOTOPE_SPACING, len(ions['centers']), ions['envelopes'].shape[1], np.concatenate([[0.0], np.cumsum(ints)])
    mzs = mzs / (1 + np.interp(np.log(mzs), *curve[:2]) * 1e-6)
    # The amounts of the envelopes, whose sum fits the areas on the nominal masses (Richardson-Lucy deconvolution)
    moment = np.concatenate([[0.0], np.cumsum(ints * mzs)])
    lo, hi = np.searchsorted(mzs, ions['low']), np.searchsorted(mzs, ions['high'], side = 'right')
    observed = total[hi] - total[lo]
    if not observed.any():
        return None
    centroids = np.concatenate([np.where(hi > lo, (moment[hi] - moment[lo]) / np.maximum(observed, 1e-12), np.nan), np.full(peaks, np.nan)])
    rows, shape, padded = np.arange(size)[:, None] + np.arange(peaks), ions['envelopes'], np.concatenate([observed, np.zeros(peaks)])
    amounts, ridge = observed + 1e-9 * observed.max(), 1e-6 * observed.max()
    for _ in range(300):
        fit, factor = np.full(size + peaks, ridge), np.zeros(size)
        for k in range(peaks):
            fit[k:size + k] += amounts * shape[:, k]
        fit = padded / fit
        for k in range(peaks):
            factor += fit[k:size + k] * shape[:, k]
        amounts = amounts * factor
    own = amounts[:, None] * shape
    fit = np.bincount(rows.ravel(), own.ravel(), size + peaks) + ridge
    share, rest = own / fit[rows], padded[rows] - (fit[rows] - own)
    likeness = (own * rest).sum(axis = 1) / np.maximum(np.linalg.norm(own, axis = 1) * np.linalg.norm(rest, axis = 1), 1e-12)
    # An envelope's mass is that of its largest peaks that are mostly its own
    weight = np.where((share > 0.5) & (shape > 0.4 * shape.max(axis = 1, keepdims = True)) & np.isfinite(centroids[rows]), own, 0)
    masses = np.where(weight.sum(axis = 1) > 0, ((np.nan_to_num(centroids[rows]) - np.arange(peaks) * spacing) * weight).sum(axis = 1) / np.maximum(weight.sum(axis = 1), 1e-12), np.nan)
    share = share[:, 0]
    # The envelopes' masses calibrate it once more, on the glycans the database has several structures of
    common = guide[0][guide[1] >= 5] if (guide[1] >= 5).sum() >= 10 else guide[0]
    good, sigma = np.flatnonzero((share > 0.5) & (likeness > 0.95) & np.isfinite(masses) & (amounts > np.median(amounts[observed > 0]))), 10.0
    nearest = np.clip(np.searchsorted(common, masses[good]), 1, len(common) - 1)
    nearest = common[np.where(masses[good] - common[nearest - 1] < common[nearest] - masses[good], nearest - 1, nearest)]
    errors = (masses[good] / nearest - 1) * 1e6
    close = np.abs(errors) < 60
    if close.sum() >= 5 and (fine := mass_error_path(masses[good][close], errors[close], np.log1p(amounts[good] / np.median(amounts[good]))[close], 60.0)):
        masses, sigma = masses / (1 + np.interp(np.log(np.nan_to_num(masses, nan = 1.0)), *fine[:2]) * 1e-6), max(fine[2], 3.0)
    # The local background, and the width of the mass errors, which grows as the signal falls towards it
    level, lowest = np.log(np.maximum(amounts, 1e-12)), np.log(np.percentile(ints, 5))
    empty = np.unique(ions['decoy_slot'][ions['decoy']])
    empty = empty[(likeness[empty] > 0.9) & (share[empty] > 1 / 3)]
    grid = np.exp(np.arange(np.log(ions['mz'][0]) - 0.05, np.log(ions['mz'][-1]) + 0.1, 0.05))
    local = [level[empty[np.abs(ions['centers'][empty] / m - 1) < 0.15]] for m in grid]
    local = [x if len(x) >= 8 else level[empty] for x in local]
    background = np.interp(ions['centers'], grid, [max(np.median(x), lowest) if len(x) else lowest for x in local])
    width = np.sqrt(sigma ** 2 + 9 * np.exp(-np.clip(level - background, -3, 20)))
    # What the minor ions of lighter glycans add to an envelope, by the lower quartile of their share at the ten strongest glycans
    deviation = lambda mz, slot: np.abs(np.nan_to_num(masses[slot], nan = 1e9) / mz - 1) * 1e6 / width[slot]
    fits = lambda mz, slot: (likeness[slot] > 0.9) & (share[slot] > 1 / 3) & (deviation(mz, slot) < 4)
    strong = np.unique(ions['slot'][fits(ions['mz'], ions['slot']) & (deviation(ions['mz'], ions['slot']) < 2.5) & (ions['count'] > 3)])
    strong, minor = strong[np.argsort(-amounts[strong], kind = 'stable')], np.zeros(size)
    for shift in ions['minor']:
        held = strong[strong + shift < size][:10]
        if len(held) >= 5:
            minor[shift:] += np.quantile(amounts[held + shift] / amounts[held], 0.25) * amounts[:-shift]
    rest = np.maximum(amounts - minor, 0)
    signal, scores = np.log(np.maximum(rest, 1e-12)) - background, []
    for mz, slot, count, salt_of in ((ions['mz'], ions['slot'], ions['count'], ions['salt_of']), (ions['decoy_mz'], ions['decoy_slot'], ions['decoy_count'], ions['decoy_salt_of'])):
        found = fits(mz, slot) & (rest[slot] > 0.5 * amounts[slot])
        # (a sodium salt has the ion with one sodium less or more beside it)
        above = np.zeros(len(found), dtype = bool)
        above[salt_of[found & (salt_of >= 0)]] = True
        found &= (salt_of < 0) | found[salt_of] | above
        scores.append(np.where(found, -deviation(mz, slot) ** 2 / 2 - np.log(width[slot] / sigma) + 2 * np.log(count) + signal[slot], -np.inf))
    slot = ions['slot']
    shown = (deviation(ions['mz'], slot) < 5) & (share[slot] > 0.2) & (likeness[slot] > 0.7)
    return {'score': scores[0], 'decoy_score': np.where(ions['decoy'], scores[1], -np.inf), 'amount': np.where(shown, rest[slot], 0),
            'error': (masses[slot] / ions['mz'] - 1) * 1e6, 'curve': curve}


def quantify_maldi(spectra, compositions, mode = 'positive', modification = None, mass_tag = None, sample_prep = 'underivatized', sialic_derivatization = None,
                   adducts = (), guides = None, fdr = 0.05, n_jobs = 1):
    """the glycan compositions of MALDI-TOF MS spectra and their peak areas in each. The spectra are read together: a composition is one that its envelopes
    support over all of them, a nominal mass has one composition, and decoys, the masses 5-13 Da beside the glycans where no glycan has an isotope peak, give
    the false discovery rate. The compositions found then calibrate each spectrum once more\n
    | Arguments:
    | :-
    | spectra (list): (m/z array, area array) of the peaks of each spectrum, as process_maldi_stack gives them
    | compositions (dict or list): the compositions to look for, each as a tuple of (monosaccharide, count) pairs, with the number of structures a database has
    |                              of it, by which compositions of one nominal mass compete (a list: all alike)
    | mode (string): ion mode, 'negative' or 'positive'; default:'positive'
    | modification (string): the glycans' reducing end, as in wrap_inference (None: free); default:None
    | mass_tag (float): mass of a custom reducing-end label; default:None
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
    | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization, as in wrap_inference; default:None
    | adducts (list): the ions that may carry the glycans' charge (e.g., ['Na+']), of which the one that finds the most is taken; default:() (positive mode: H+
    |                 or Na+; negative mode: a lost proton)
    | guides (dict): further compositions (as in compositions), which only calibrate the spectra; default:None
    | fdr (float): false discovery rate of the compositions; default:0.05
    | n_jobs (int): number of processes (see run_jobs); default:1\n
    | Returns:
    | :-
    | Returns a tuple of (dataframe with a row per composition, by m/z: composition, charge, adduct (None for a proton), ppm_error (the median over the spectra,
    | after their calibration), q_value, and same_mass (the other compositions of its mass); array of its area in each spectrum, all charge carriers of a
    | sialylated or sulfated glycan together (0: not found, NaN: spectrum that could not be calibrated))
    """
    acids, elements = (set() if sample_prep != 'underivatized' or sialic_derivatization is not None else ACIDIC_RESIDUES), {}

    def candidates(compositions):
        # Every composition, in each way of linking its sialic acids that has a mass of its own: mass, composition, structures, nominal mass, and acids
        out = []
        for comp, count in (compositions if isinstance(compositions, dict) else dict.fromkeys(compositions, 1)).items():
            for c in (sialic_linkage_splits(dict(comp), sialic_derivatization) if sialic_derivatization is not None else [dict(comp)]):
                kwargs = {'sample_prep': sample_prep, 'modification': modification, 'sialic_derivatization': sialic_derivatization}
                atoms = {el: int(k or 1) for el, k in re.findall(r'([A-Z][a-z]?)(\d*)', get_formula(c, **kwargs))}
                elements.update({el: calculate_adduct_mass(el) for el in atoms if el not in elements})
                out.append((composition_to_mass(c, **kwargs) + (mass_tag or 0), c, max(count, 1), sum(round(elements[el]) * k for el, k in atoms.items()) + round(mass_tag or 0),
                            sum(k for m, k in c.items() if m in acids), atoms))
        return sorted(out, key = lambda x: x[0])

    glycans_in, guiding = candidates(compositions), candidates(guides) if guides else []
    if not glycans_in or not spectra:
        return pd.DataFrame(columns = ['composition', 'charge', 'adduct', 'ppm_error', 'q_value', 'same_mass'], index = pd.Index([], name = 'm/z')), np.zeros((0, len(spectra)))
    # Isotope envelopes by mass, of the glycans' mean elemental composition
    mean = Counter()
    for *_, atoms in glycans_in:
        mean.update(atoms)
    mean = {el: k / sum(g[0] for g in glycans_in) for el, k in mean.items()}
    by_mass = np.array([np.pad(d := isotope_distribution({el: round(k * max(m, 50)) for el, k in mean.items()}, peaks = 8), (0, 8 - len(d))) for m in range(0, int(glycans_in[-1][0]) + 400, 50)])
    by_mass /= by_mass.sum(axis = 1, keepdims = True)
    spectra = [(m[order].astype(float), y[order].astype(float)) for m, y in spectra for order in [np.argsort(m, kind = 'stable')]]

    def ion_list(carrier):
        # The ions of the glycans with one charge carrier, a free acid's sodium salts included, and their decoys, on the grid of nominal masses
        mass = -PROTON_MASS if carrier == 'H-' else PROTON_MASS if carrier == 'H+' else carrier_mass(carrier)
        listed = sorted((m + mass + k * SODIUM_SALT, n + round(mass) + 22 * k, i, k) for i, (m, _, _, n, acid, _) in enumerate(glycans_in) for k in range(acid + 1))
        mz, nominal, glycan, salts = (np.array(x) for x in zip(*listed))
        where = {(i, k): j for j, (_, _, i, k) in enumerate(listed)}
        salt_of = np.array([where.get((i, k - 1), -1) for _, _, i, k in listed])
        first, count, n = nominal[0] - 25, np.array([g[2] for g in glycans_in], dtype = float)[glycan], len(listed)
        slots = np.arange(first, nominal[-1] + 15)
        order = np.argsort(nominal, kind = 'stable')
        j = np.clip(np.searchsorted(nominal[order], slots), 1, max(n - 1, 1)) if n > 1 else np.zeros(len(slots), dtype = int)
        j = order[np.where(slots - nominal[order][j - 1] < nominal[order][j] - slots, j - 1, j)] if n > 1 else j
        centers = mz[j] + (slots - nominal[j]) * 1.0024
        # The m/z on a nominal mass where glycans have a peak: its own glycans' and the isotopes of the common ones 1-4 Da lighter, which differ by up to 0.3 Da
        # (sulfate and phosphate weigh less than their nominal mass, sugars more), and 0.2 Da on either side
        low, high = np.full(len(slots), np.inf), np.full(len(slots), -np.inf)
        for k in range(5):
            peak = np.ones(n, dtype = bool) if k == 0 else (count >= 5) if (count >= 5).any() else np.ones(n, dtype = bool)
            np.minimum.at(low, nominal[peak] - first + k, mz[peak] + k * MALDI_ISOTOPE_SPACING)
            np.maximum.at(high, nominal[peak] - first + k, mz[peak] + k * MALDI_ISOTOPE_SPACING)
        low, high = np.where(np.isfinite(low), low, centers) - 0.2, np.where(np.isfinite(high), high, centers) + 0.2
        middle = (high[:-1] + low[1:]) / 2
        low[1:], high[:-1] = np.where(high[:-1] > low[1:], middle, low[1:]), np.where(high[:-1] > low[1:], middle, high[:-1])
        isotopes = np.sort(np.concatenate([mz + k * MALDI_ISOTOPE_SPACING for k in range(-1, 5)]))
        decoy_mz = np.concatenate([mz + d * 1.0004 for d in MALDI_DECOYS])
        k = np.clip(np.searchsorted(isotopes, decoy_mz), 1, len(isotopes) - 1)
        return {'mz': mz, 'slot': nominal - first, 'glycan': glycan, 'salt_of': salt_of, 'count': count, 'centers': centers, 'low': low, 'high': high,
                'envelopes': by_mass[np.clip(np.round(centers / 50).astype(int), 0, len(by_mass) - 1)],
                'decoy_mz': decoy_mz, 'decoy_slot': np.concatenate([nominal - first + d for d in MALDI_DECOYS]), 'decoy_count': np.tile(count, len(MALDI_DECOYS)),
                'decoy_salt_of': np.concatenate([np.where(salt_of < 0, -1, salt_of + q * n) for q in range(len(MALDI_DECOYS))]),
                'decoy': np.minimum(np.abs(isotopes[k] - decoy_mz), np.abs(isotopes[k - 1] - decoy_mz)) > 0.15,
                'minor': [round(x) for x in MALDI_MINOR_IONS.get(carrier, MALDI_MINOR_IONS['H+'])],
                'guide': tuple(np.array(sorted(set(zip(mz.tolist(), count.tolist())) | {(g[0] + mass, float(g[2])) for g in guiding})).T)}

    def winners(slot, score):
        # The best ion on each nominal mass, best first
        order = np.argsort(-score, kind = 'stable')
        order = order[score[order] > 0]
        return order[np.sort(np.unique(slot[order], return_index = True)[1])]

    def read(ions, spectra, guide = None, curves = None):
        # The spectra read one by one, and the ions that pass the false discovery rate by their scores over all of them
        readings, score, decoy_score = [], np.zeros(len(ions['mz'])), np.zeros(len(ions['decoy_mz']))
        for start in range(0, len(spectra), 64):
            for r in run_jobs([(read_maldi_spectrum, (*s, ions, guide or ions['guide'], curves[start + i] if curves else None), {}) for i, s in enumerate(spectra[start:start + 64])], n_jobs):
                if r is not None:
                    score += np.maximum(r.pop('score'), 0)
                    decoy_score += np.maximum(r.pop('decoy_score'), 0)
                readings.append(r)
        kept, decoys = winners(ions['slot'], score), np.sort(decoy_score[winners(ions['decoy_slot'], decoy_score)])
        ratio = len(np.unique(ions['slot'])) / max(len(np.unique(ions['decoy_slot'][ions['decoy']])), 1)
        q = ratio * (len(decoys) - np.searchsorted(decoys, score[kept])) / np.arange(1, len(kept) + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        return readings, kept[q <= fdr], q[q <= fdr], score

    carriers = [a for a in adducts if a in mass_dict and a.endswith('+') == (mode == 'positive')] or (['H+', 'Na+'] if mode == 'positive' else ['H-'])
    lists = {a: ion_list(a) for a in carriers}
    # The charge carrier that makes glycans of the most peaks, over the ten spectra with the most peaks
    ions = lists[max(carriers, key = lambda a: sum((calibrate_maldi(*s, *lists[a]['guide']) or (0,))[-1] for s in sorted(spectra, key = lambda s: -len(s[0]))[:10])) if len(carriers) > 1 else carriers[0]]
    carrier = next(a for a in carriers if lists[a] is ions)
    readings, kept, q, score = read(ions, spectra)
    if len(kept) >= 5:
        order = kept[np.argsort(ions['mz'][kept], kind = 'stable')]
        readings, kept, q, score = read(ions, spectra, guide = (ions['mz'][order], np.maximum(score[order] / len(spectra), 1.0)), curves = [r and r['curve'] for r in readings])
    rows, areas = [], []
    for i in dict.fromkeys(ions['glycan'][kept].tolist()):
        own = kept[ions['glycan'][kept] == i]
        amounts = np.array([r['amount'][own] if r else np.full(len(own), np.nan) for r in readings])
        main = int(np.nansum(amounts, axis = 0).argmax())
        errors = np.array([r['error'][own[main]] for r, a in zip(readings, amounts[:, main]) if r and a > 0])
        mass, comp = glycans_in[i][:2]
        rows.append({'m/z': round(float(ions['mz'][own[main]]), 4), 'composition': comp, 'charge': 1 if mode == 'positive' else -1,
                     'adduct': carrier if carrier not in ('H+', 'H-') else None, 'ppm_error': float(np.median(np.abs(errors))) if len(errors) else np.nan,
                     'q_value': float(q[ions['glycan'][kept] == i].min()),
                     'same_mass': [g[1] for g in sorted(glycans_in, key = lambda g: -g[2]) if abs(g[0] - mass) < 0.002 and g[1] != comp]})
        areas.append(amounts.sum(axis = 1))
    if not rows:
        return pd.DataFrame(columns = ['composition', 'charge', 'adduct', 'ppm_error', 'q_value', 'same_mass'], index = pd.Index([], name = 'm/z')), np.zeros((0, len(spectra)))
    order = np.argsort([r['m/z'] for r in rows], kind = 'stable')
    rows, areas = [rows[i] for i in order], np.array(areas)[order]
    # Compositions of one mass (Neu5Gc and dHex weigh what Neu5Ac and Hex do) are told apart by the glycans beside them: the one whose own residues
    # occur in more of the signal one residue away from it, among the compositions whose mass no other has; else the one the database has more structures of
    shares = np.nanmean(areas / np.maximum(np.nansum(areas, axis = 0), 1e-12), axis = 1)
    clear = [(Counter(r['composition']), x) for r, x in zip(rows, shares) if not r['same_mass']]
    for r in rows:
        if r['same_mass']:
            options = [r['composition']] + r['same_mass']
            beside = [[(o, x) for o, x in clear if sum(abs(o[m] - c.get(m, 0)) for m in set(o) | set(c)) == 1] for c in options]
            support = [min(sum(x for o, x in near if o[m] >= k) for m, k in c.items() if k > min(o.get(m, 0) for o in options)) for c, near in zip(options, beside)]
            best = int(np.argmax(support))
            r['composition'], r['same_mass'] = options[best], options[:best] + options[best + 1:]
    return pd.DataFrame(rows).set_index('m/z'), areas


def maldi_ion_mode(loaded, mode):
    """the spectra of one ion mode of a MALDI-TOF file (process_maldi_stack) that holds both, such as the folder of a sample measured in both; any other file as it is"""
    names, sign = loaded.attrs.get('spectra', []), '-' if mode == 'negative' else '+'
    polarities = loaded.attrs.get('polarities') or [None] * len(names)
    if not loaded.attrs.get('maldi') or not {'+', '-'} <= {*polarities, *loaded['polarity']}:
        return loaded
    own, keep = loaded[loaded['polarity'] == sign].reset_index(drop = True), np.array([p in (sign, None) for p in polarities], dtype = bool)
    own.attrs.update(detected_mode = mode, spectra = [n for n, k in zip(names, keep) if k], polarities = [p for p, k in zip(polarities, keep) if k])
    if loaded.attrs.get('ms1') is not None:
        rts, mzs, ints, offsets = loaded.attrs['ms1']
        peaks = np.repeat(keep, np.diff(offsets))
        own.attrs['ms1'] = (rts[keep], mzs[peaks], ints[peaks], np.concatenate([[0], np.cumsum(np.diff(offsets)[keep])]))
    return own


def maldi_compositions(df_use, classes, taxonomy_level, taxonomy_filter, filter_out, glycan_database = None, only = False):
    """the compositions to look for in MALDI-TOF MS spectra (quantify_maldi), each with the number of its structures in the run's database, which a glycan of
    the user's glycan database has at least 10 of, and all of those of the run's database, which calibrate the spectra whatever the user's lists"""
    use = df_use[df_use['glycan_type'].isin(classes) & df_use[taxonomy_level].apply(lambda x: taxonomy_filter in x)]
    counts = dict(Counter(tuple(sorted(c.items())) for c in use['Composition'] if not filter_out.intersection(c)))
    if glycan_database is None:
        return counts, None
    listed = [tuple(sorted((c if isinstance(c, dict) else get_comp(c)).items())) for c in glycan_database]
    listed = {c: max(counts.get(c, 0), 10) for c in listed if not (filter_out - {'HexA'}).intersection(m for m, _ in c)}
    return listed if only else {**counts, **listed}, counts


def add_maldi_abundances(tables, surveys, labels, compositions, guides = None, **settings):
    """gives the tables of MALDI-TOF files the amounts of their glycans, from their MS spectra (quantify_maldi, all files together): a row with MS/MS spectra takes
    the area of its composition (rows of one composition share it equally), and each other composition found is a row without a structure\n
    | Arguments:
    | :-
    | tables (list): each file's rows (index m/z), as wrap_inference gives them
    | surveys (list): each file's (survey scans, names of its MS spectra), from process_maldi_stack
    | labels (list): each file's name
    | compositions (dict): the compositions to look for, as in quantify_maldi
    | guides (dict): compositions that only calibrate the spectra, as in quantify_maldi; default:None
    | **settings: mode, modification, mass_tag, sample_prep, sialic_derivatization, adducts, and n_jobs, as in quantify_maldi\n
    | Returns:
    | :-
    | Returns the tables with abundance (the mean area over the file's spectra), rel_abundance (the mean of its share of each spectrum's glycans, in percent),
    | q_value, and, for a file of several MS spectra, its share of each one's glycans in a column rel_abundance_<spectrum>
    """
    rows, areas = quantify_maldi([(ms1[1][a:b], ms1[2][a:b]) for ms1, _ in surveys for a, b in zip(ms1[3][:-1], ms1[3][1:])], compositions, guides = guides, **settings)
    at, start, out = {stringify_dict(c): i for i, c in enumerate(rows['composition'])}, 0, []
    for df_out, (_, names), label in zip(tables, surveys, labels):
        own, start = areas[:, start:start + len(names)], start + len(names)
        read = own.sum(axis = 0) > 0
        shares = np.full(own.shape, np.nan)
        shares[:, read] = own[:, read] / own[:, read].sum(axis = 0) * 100
        area, share = (x[:, read].mean(axis = 1) if read.any() else np.zeros(len(rows)) for x in (own, shares))
        carrier = (f"[M+{ion[:-2]}-H]+" if ion.endswith('2+') else f"[M+{ion[:-1]}]+") if len(rows) and (ion := rows['adduct'].iloc[0]) else '[M-H]-' if settings.get('mode') == 'negative' else '[M+H]+'
        print(f"{label}: {(area > 0).sum()} glycan compositions in {read.sum()} of {len(names)} MS spectr{'um' if len(names) == 1 else 'a'}" + (f", as {carrier} ions" if read.any() else '') + '.')
        if (area > 0).sum() < min(5, max(1, len(compositions) // 2)):
            print(f"WARNING: hardly any peak of the MS spectra of {label} fits a glycan; check that the settings fit the sample (glycan class, reducing end, sample_prep, "
                  f"derivatization of the sialic acids, ion mode, taxonomy).")
        elif not read.all():
            print(f"{label}: without enough glycan peaks to be read: {', '.join([n for n, r in zip(names, read) if not r][:10])}{', ...' if (~read).sum() > 10 else ''}.")
        columns = {}
        if len(names) > 1:
            # (a spectrum is named by the folders its path does not share with the others', as few as tell them apart)
            parts = [name.split('/') for name in names]
            shared = next((i for i, x in enumerate(zip(*parts)) if len(set(x)) > 1), 0)
            short = next((s for k in range(1, max(map(len, parts)) + 1) if len(set(s := ['/'.join(x[shared:shared + k]) for x in parts])) == len(s)), [f'{name}_{i}' for i, name in enumerate(names)])
            columns = {f'rel_abundance_{name}': shares[:, i] for i, name in enumerate(short)}
        columns = {'abundance': area, 'rel_abundance': share, 'q_value': rows['q_value'].to_numpy(float), **columns}
        keys = [stringify_dict(c) if isinstance(c, dict) else None for c in df_out['composition']]
        found = [i for i in np.flatnonzero(area > 0) if rows['composition'].iloc[i] and stringify_dict(rows['composition'].iloc[i]) not in keys]
        attrs, df_out = df_out.attrs, df_out.copy()
        for column, values in columns.items():
            divided = [values[at[k]] / (1 if column == 'q_value' else keys.count(k)) if k in at and area[at[k]] > 0 else np.nan for k in keys]
            if column in df_out.columns:
                df_out[column] = np.array(divided, dtype = float)
            else:
                df_out.insert(df_out.columns.get_loc('RT') + 1 + (column == 'rel_abundance') if column in ('abundance', 'rel_abundance') else len(df_out.columns), column, np.array(divided, dtype = float))
        new = rows.iloc[found]
        new = pd.DataFrame({'top1_pred': np.nan, 'confidence': np.nan, 'predictions': [[] for _ in found], 'composition': new['composition'], 'num_spectra': 0, 'charge': new['charge'], 'RT': 0.0,
                            'adduct': new['adduct'], 'ppm_error': new['ppm_error'], 'GlyTouCan_ID': '', 'evidence': 'ms1_only', 'xic': [[] for _ in found],
                            'notes': ['MS signal only' + (f"; same mass as {', '.join(format_composition(c) for c in same)}" if same else '') for same in new['same_mass']],
                            **{column: values[found] for column, values in columns.items()}}, index = new.index)
        new = new[[c for c in new.columns if c in df_out.columns]]
        if len(new):
            df_out = new.reindex(columns = df_out.columns) if df_out.empty else pd.concat([df_out, new])
        df_out.attrs = attrs
        out.append(df_out)
    return out


def wrap_inference(spectra_filepath, glycan_class, model = None, glycans = glycans, bin_num = bin_num,
                   max_charge = -3, frag_num = 100, modification = 'reduced', mass_tag = None, lc = 'PGC', trap = 'linear',
                   rt_min = 0, rt_max = 0, rt_diff = 1.0, rt_max_default = 30.0,
                   pred_thresh = 0.01, temperature = temperature, spectra = False, get_missing = False,
                   extra_thresh = 0.2, crumbs_thresh = 3, ppm_thresh = 300,
                   filter_out = {'HexA'}, supplement = True,
                   experimental = True, mass_dic = None, sample_prep = 'underivatized',
                   taxonomy_level = 'Class', taxonomy_filter = 'Mammalia', df_use = None, glycan_database = None, database_mode = 'only', plot_glycans = False,
                   sialic_derivatization = None, reducing_end_variants = None, adducts = None, run_anion = None, transitions = None, fragment_tolerance = None,
                   fragment_ppm = None, n_jobs = 1, return_inputs = False,
                   _return_intermediate = False, _loaded = None,
                   _top_clusters = None,
                   _condensed = None, _pair = None):
    """wrapper function to get & curate CandyCrunch predictions\n
   | Arguments:
   | :-
   | spectra_filepath (string or dataframe): absolute filepath ending in ".raw" (Thermo file or Waters folder), ".wiff" (SCIEX, with its .wiff.scan), ".d" (Bruker timsTOF, Q-TOF or ion trap, or Agilent MassHunter folder), ".mzML", ".mzXML", ".mzdata"/".mzdata.xml" (mzData), ".mgf", ".cc", or ".xlsx" pointing to a file containing
   |                            spectra or preprocessed spectra; MS3 spectra in it (.raw/.mzML/.mzXML, or .xlsx from extract_spectra) are used automatically, as fragment
   |                            evidence and to rank isomers; or a dataframe of spectra as load_spectra_filepath returns them (survey scans in attrs['ms1'], named by
   |                            attrs['name']), such as the pseudo-spectra of a DIA run
   | glycan_class (string or list): glycan class as string, options are "O", "N", "lipid", "free", or a list of the classes measured together in one
   |                               run (e.g., ["N", "O"]): candidate compositions and database structures then come from all of them, each candidate goes to
   |                               the model as a glycan of its own class, and only structures outside all of them need extra_thresh.
   |                               An "N" or "O" run with at least 2 rows of a structure only the other of the two has also looks for glycans of that class
   |                               among the peaks it did not report (e.g., O-glycans carried into an N-glycan release) and adds them
   | model (PyTorch or callable): trained CandyCrunch model, or any other structure predictor as a callable that takes a dataframe with one row per
   |                              (pooled spectrum, candidate composition) input, in input order (index m/z; columns spec_id, RT, intensity, peak_d,
   |                              num_spectra, precursor_charge, charge (unsigned), composition, compositional_vector, annotation_score, and member_peaks,
   |                              member_rts, member_mzs and member_scans, the peak dictionaries and RTs of the MS2 spectra pooled into peak_d and the precursor m/z and scans of all the cluster's MS2 spectra, as loaded and shared with the
   |                              run's later passes, so not to be changed in place; run settings
   |                              glycan_class, mode, modification, mass_tag, lc, trap, sample_prep in .attrs) and returns, per row, a list of
   |                              (IUPAC structure, probability) tuples; temperature and test-time augmentation only apply to a CandyCrunch model;
   |                              default:None (the shipped model)
   | glycans (list): full list of glycans used for training CandyCrunch, and the vocabulary a callable model's structures are written like; don't change default without changing model
   | bin_num (int): number of bins for binning; don't change; default: 2048
   | max_charge (int): maximum signed charge to consider for composition matching etc.; default:-3
   | frag_num (int): how many top fragments to show in df_out per spectrum; default:100
   | modification (string): chemical modification of glycans; options are reduced/reduced_D/2AA/2AB/procainamide/PA/APTS/RFMS/InstantPC/aminoxyTMT/GirardP/benzyl/glycolate/lactate or 'custom', or a list of them for
   |                       glycans of several reducing ends in one run (e.g., ['glycolate', 'lactate'] for O-glycans released oxidatively from Ser and Thr),
   |                       the first being the run's own: the others are searched in runs of their own, a spectrum keeps the reducing end whose structure its
   |                       fragments explain best, and the rows name it in a column reducing_end; default:'reduced'
   | mass_tag (float): mass of custom reducing end tag that should be considered if relevant; default:None (accurate positive-mode MS2 spectra tell it where they
   |                   hold the Y ions of an unlisted label)
   | lc (string): type of liquid chromatography; options are 'PGC', 'C18', 'other', and 'infusion' (direct infusion without LC: every MS2 spectrum is one
   |              time point, the middle of the acquisition, each precursor's spectra one row, quantified by precursor intensities; rt_min and rt_max still
   |              select spectra by acquisition time, without the default skip of the first 2 min); spectra without retention times are processed so
   |              whatever lc says; default:'PGC'
   | trap (string): mass analyzer of the MS2 spectra (the survey scan analyzer is read from the file); options are 'linear', 'orbitrap', 'amazon', and 'other'; default:'linear'
   | rt_min (float): spectra before this retention time (in minutes) are ignored; default:0 (runs longer than 20 min then skip their first 2 min)
   | rt_max (float): spectra after this retention time (in minutes) are ignored; default:0 (all; in runs longer than 40 min, rows in the last 10% need a peak of their own over a low background)
   | rt_diff (float): maximum retention time difference (in minutes) to peak apex that can be grouped with that peak; default:1.0
   | rt_max_default (float): minimum maximum retention time to normalize to; default: 30.0
   | pred_thresh (float): minimum model probability of a structure among the isomers of its composition; default:0.01
   | temperature (float): the temperature factor used to calibrate logits; default:1.15
   | spectra (bool): whether to also output the actual spectra used for prediction; default:False
   | get_missing (bool): whether to also organize spectra without a matching prediction but a valid composition; default:False
   | extra_thresh (float): model probability from which to allow cross-class predictions (e.g., N-glycans in O-glycan samples); below it, they are only allowed if more likely than every in-class structure of that composition; default:0.2
   | crumbs_thresh (float): threshold for annotation score to keep predictions; 2 lower for files with orbitrap or timsTOF survey scans, whose accurate precursor mass already confirms the composition; default:3
   | ppm_thresh (float): ppm error threshold for filtering; default:300
   | fragment_tolerance (float): fragment mass tolerance in Da, in place of the MS2 analyzer's (orbitrap 0.02 Da within 15 ppm, TOF 0.05 Da, ion traps and
   |                             MALDI-TOF/TOF the precursor window of ppm_thresh); default:None
   | fragment_ppm (float): fragment mass tolerance in ppm, alone or on top of fragment_tolerance; default:None
   | filter_out (set): set of monosaccharide or modification types that is used to filter out compositions (e.g., if you know there is no Pen); Ac is always left out of permethylated and peracetylated samples; default:{'HexA'}
   | supplement (bool): whether to impute observed biosynthetic intermediaries from biosynthetic networks; default:True
   | experimental (bool): whether to impute missing predictions via database searches etc.; default:True
   | mass_dic (dict): dictionary of form mass : list of glycans; will be generated internally
   | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; a run given as underivatized or permethylated whose accurate
   |                       positive-mode MS2 spectra show the other (spectra_sample_prep) is processed as that; default:'underivatized'
   | taxonomy_level (string): taxonomy level of taxonomy_filter; default:'Class'
   | taxonomy_filter (string): only glycans of this taxon in df_use supply candidate compositions and database structures; default:'Mammalia'
   | df_use (dataframe): sugarbase-like database of glycans with species associations etc.; default: use glycowork-stored df_glycan
   | glycan_database (string or list): the user's own glycan database: a .txt, .csv, .tsv, or .xlsx file, or a list, of glycan structures (IUPAC-condensed,
   |                                   WURCS, GlycoCT, GlyTouCan IDs) and compositions (H5N4F1, Hex5HexNAc4dHex1; see read_glycan_database). Its structures
   |                                   are candidates of their compositions, also those the model does not know: such a structure is a spectrum's if its
   |                                   fragments back it as a database structure needs and the model names no structure of the spectrum. A composition it
   |                                   gives without a structure is a candidate with the structures glycowork's database or the model's vocabulary has of it;
   |                                   default:None
   | database_mode (string): 'only' (glycan_database in place of glycowork's database: only its compositions are candidates, and only its glycans are
   |                         reported, the model's structures included) or 'add' (beside glycowork's database of taxonomy_filter); default:'only'
   | plot_glycans (bool): whether to save an .xlsx file with SNFG images of all top1 predictions next to spectra_filepath, named like it plus _output; default:False
   | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization of the underivatized sample (or of one permethylated after it): 'EE' (ethyl esterification), 'EEA'
   |                                          (ethyl esterification and amidation), 'ME' (methyl esterification), 'DMA' (dimethylamidation), 'SALSA', 'GQ' (glycoqueuing:
   |                                          aniline on every sialic acid, which tells no linkage; with modification 'GirardP'), 'GQ-d5' (d5-aniline on a2-6), or a pair of
   |                                          glycowork's SIALIC_PRODUCTS for a2-6 and a2-3/8/9 sialic acids. Precursor masses then tell how many sialic acids are a2-6
   |                                          and how many a2-3/8/9 (compositions as H5N4E1L1), structures must have these linkages (unknown ones are filled in where
   |                                          the mass decides them), and fragments carry the derivatized sialic acids. The model was trained on underivatized
   |                                          spectra; default:None (methylamides and 'EEA' are recognized by their ions in accurate positive-mode MS2 spectra)
   | reducing_end_variants (dict): other reducing ends that glycans of the (underivatized) sample may carry, as name: group on the free glycan's reducing end
   |                               (formula or mass; 0 for a free reducing end), e.g. {'free': 0} for glycans that escaped reduction or labeling, whose
   |                               abundance and spectra then count for their glycan's row, or {'ethyl glycoside': 'C2H4'}, reported as rows of their own at
   |                               their observed m/z and named in a column reducing_end. Only structures the run reports with its own reducing end are searched
   |                               for; default:None (free reducing ends of reduced or labeled glycans, plus ethyl glycosides for 'lipid', as released
   |                               glycosphingolipid glycans form them, for 'PA' glycosylamines, the PA glycan 2 H lighter, and for reduced N-glycans
   |                               glycosylaminitols (1-amino-1-deoxy-alditols, from PNGase F's glycosylamines reduced before they hydrolyzed), the alditol
   |                               0.984 Da lighter, whose abundance and spectra count for their glycan's row like those of unlabeled glycans; these are also
   |                               searched for at compositions whose alditol readings pass the annotation gate, and a glycan held only by them, at 10 spectra
   |                               or more, is reported at its strongest one, named in reducing_end; so are, for N-glycans with a free reducing end (modification
   |                               'custom' without mass_tag) and accurate survey scans, 'free glycosylamine', PNGase F's glycosylamines that have not hydrolyzed,
   |                               0.984 Da lighter)
   | adducts (string or list): ions of glycowork's adduct table that carry the charge of the run's precursors in place of protons, e.g., 'Li+' for lithium salts in
   |                           the mobile phase ([M+Li]+, [M+2Li]2+, [M+Li+H]2+, ...): their compositions come before the protonated ones, and fragments of such
   |                           precursors carry them; the mode's usual adducts (Na+, K+, NH4+ or acetate, formate, HCO3-) are always considered after protons, with
   |                           orbitrap survey scans also Ca2+ and Mg2+ ([M+Ca]2+ lies 4.5 mDa below [M+K+H]2+);
   |                           default:None (['Na+'] for permethylated glycans in positive mode, which [] turns off)
   | run_anion (string): the anion of the mobile phase in negative mode ('HCO3-', 'Formate', or 'Acetate'): read before the other anion adducts, and with MS1 its
   |                     adduct ions count for each peak's abundance; default:None (all three are considered, and with MS1 the anion the run's major neutral glycans show, if any, counts)
   | transitions (string or list): a transition list of glycans known to be in the run, each at a retention time (a .csv, .tsv, or .xlsx file, also as Skyline
   |                               writes them, or a list of dicts; see read_transition_list): each one the run does not report is quantified from its survey
   |                               scans where they show its peak within its RT window (quantify_transitions), as a row without spectra noted 'from the transition
   |                               list', and a run of survey scans only (full-MS profiling, no MS2 spectra) is the rows of its list; default:None
   | n_jobs (int): number of processes for fragment scoring (CandyCrumbs) and supporting peaks, which are pure Python; the model already uses every core.
   |               The processes stay up for later runs; a script using n_jobs > 1 needs if __name__ == '__main__' on Windows and macOS; default:1
   | return_inputs (bool): whether to return the model's inputs instead of predictions, as a callable model receives them (e.g., to build training data from
   |                       runs with known structures); the model and everything after it, including the reducing-end and glycan-class checks by its
   |                       predictions, are skipped, so modification and glycan_class have to be right; default:False\n
   | Returns:
   | :-
   | Returns dataframe of predictions for spectra in file, with the calibrated confidence of each row's structure (confidence: the probability that it is
   | the peak's glycan, as written; see calibrated_confidence), with sialic acid linkages the model leaves open (a2-3/6) set where its candidates for the
   | spectrum agree and open elsewhere, its abundance (MS1 peak area, else precursor intensity) and rel_abundance (as % of the
   | run's glycans), and the scans of its MS2 spectra (scans, as the file numbers them, msconvert's native IDs where not a number); if spectra=True, a tuple of (dataframe, list of its MS2 spectra) with the columns xic (the
   | MS1 integrations each row's abundance sums, see finalise_predictions) and confidence_terms (how each confidence is built), and files with MS3 spectra
   | then also have a column ms3 (list of (isolated MS2 fragment m/z, MS3 peak dictionary) per row); with return_inputs, the dataframe of model inputs,
   | each with the binned_intensities, mz_remainder, RT2 and glycan_type it was encoded with; the dataframe's attrs['overrides'] holds the settings the run's
   | checks overrode (max_charge, trap, modification, mass_tag, glycan_class, sample_prep, sialic_derivatization) with the values it was processed with. The MS
   | spectra of a MALDI-TOF file give each glycan composition in them its abundance (mean peak area) and rel_abundance (mean % of a spectrum's glycans), with a
   | q_value, also those without MS/MS spectra (rows without a structure, noted 'MS signal only'), and its share of each spectrum in rel_abundance_<spectrum>
   | if the file has several (add_maldi_abundances)
   """
    # A glycan database of the user's is read once, so that the passes below over the run (reducing end and glycan class checks) take it as read
    if database_mode not in ('only', 'add'):
        raise ValueError(f"database_mode {database_mode!r} is neither 'only' (glycan_database in place of glycowork's database) nor 'add' (beside it).")
    lc, trap, taxonomy_level = setting_values(lc, trap, taxonomy_level)
    glycan_database = read_glycan_database(glycan_database) if glycan_database is not None else None
    transitions = read_transition_list(transitions) if transitions is not None and not _return_intermediate else None
    # For processing the file as another glycan class, if its predictions say that it holds that class rather than glycan_class
    run_args = {k: v for k, v in locals().items() if k not in ('spectra_filepath', 'glycan_class', '_return_intermediate', '_loaded', '_top_clusters', '_condensed', '_pair')}
    # ... and the settings as given, which the checks below can override
    given = {**run_args, 'glycan_class': glycan_class}
    only = glycan_database is not None and database_mode == 'only'
    # Permethylated glycans carry no proton in positive mode: their sodium adducts are the run's own charge carrier (protonated ions are under 1% of the signal), so finalise_predictions keeps them without a protonated partner; adducts = [] opts out
    if adducts is None and sample_prep in ('permethylated', 'deuteropermethylated', 'deuteroperacetylated') and max_charge > 0:
        adducts = ['Na+']
    adducts = [adducts] if isinstance(adducts, str) else list(adducts or [])
    if unknown := [a for a in adducts if a not in mass_dict or not (a[-1] in '+-' or a in NEGATIVE_ADDUCTS) or a == 'H+']:
        raise ValueError(f"adducts {unknown} are not charge carriers in glycowork's adduct table (e.g., 'Li+', 'Na+', 'Cl-'; protons are always considered).")
    if run_anion is not None and run_anion not in NEGATIVE_ADDUCTS:
        raise ValueError(f"run_anion {run_anion!r} is not one of {NEGATIVE_ADDUCTS}.")
    RUN_ADDUCTS.set(tuple(adducts))
    RUN_ANION.set(run_anion)
    RUN_CENTER.set(None)
    # Spectra already in memory are processed as if loaded from a file named after attrs['name']
    if isinstance(spectra_filepath, pd.DataFrame):
        spectra_filepath, _loaded = spectra_filepath.attrs.get('name', 'spectra'), spectra_filepath
    # A timsTOF .d is a folder, which a shell completes with a trailing separator
    spectra_filepath = os.path.normpath(spectra_filepath)
    # ppm_thresh is the only tolerance the user sets; derive the flat-Da window everything downstream needs from it here
    mass_tolerance = ppm_thresh * MZ_REF / 1e6
    # Glycans of several reducing ends side by side (O-glycans released oxidatively keep the glycolic acid of their Ser or the lactic acid of their Thr) are a
    # list, the first of which is the run's own; mass_tag belongs to it
    modification, *other_ends = modification if isinstance(modification, (list, tuple)) else [modification]
    if not other_ends:
        run_args['modification'] = modification
    # 'custom' labels are described by mass_tag alone; glycowork's mass functions only know the named modifications
    modification, other_ends = None if modification == 'custom' else modification, [None if m == 'custom' else m for m in other_ends]
    for end in [modification] + other_ends:
        if end is not None and end not in modification_formula_dict:
            raise ValueError(f"Unknown modification {end!r}; use one of {list(modification_formula_dict)}, or 'custom' with mass_tag."
                             + f" Derivatization of the whole glycan is sample_prep = {end!r}." * (end in ('underivatized', 'permethylated', 'deuteropermethylated', 'peracetylated', 'deuteroperacetylated')))
    if sample_prep not in ('underivatized', 'permethylated', 'deuteropermethylated', 'peracetylated', 'deuteroperacetylated'):
        raise ValueError(f"Unknown sample_prep {sample_prep!r}; use 'underivatized', 'permethylated', 'deuteropermethylated', 'peracetylated', or 'deuteroperacetylated'.")
    mode = "negative" if max_charge < 0 else "positive"
    # Several glycan classes measured in one run (e.g., N- and O-glycans of one sample) are a list; a list of one class is that class
    classes = glycan_classes(glycan_class)
    glycan_class = classes[0] if len(classes) == 1 else classes
    if sialic_derivatization is not None and sample_prep not in ('underivatized', 'permethylated', 'deuteropermethylated'):
        raise ValueError(f"sialic_derivatization is a derivatization of underivatized glycans or of glycans (deutero)permethylated after it, not of {sample_prep} ones.")
    # A pair of products read from JSON settings is a list, which the caches keyed by the settings cannot hold
    sialic_derivatization = tuple(sialic_derivatization) if isinstance(sialic_derivatization, list) else sialic_derivatization
    # Permethylation's base strips O-acetyl esters and peracetylation acetylates every hydroxyl, so a derivatized glycan's Ac composition is another ion of its mass
    filter_out = set(filter_out or ()) | ({'Ac'} if sample_prep != 'underivatized' else set())
    if not _return_intermediate:
        print(f"Your chosen settings are: {'+'.join(classes)} glycans, {mode} ion mode, {'+'.join(e or ('unreduced' if not mass_tag else f'custom {mass_tag}') for e in [modification] + other_ends)} glycans, {lc} LC, and {trap} mass analyzer. If any of that seems off to you, please restart with correct parameters.")
    database_rows = None
    if df_use is None:
        df_use = glycan_loader.df_glycan
        df_use = copy.deepcopy(df_use[df_use.glycan_type.isin(classes)])
        df_use = df_use[df_use[taxonomy_level].apply(lambda x: taxonomy_filter in x)]
        # (the rows of df_glycan it holds, whose structure maps are kept)
        database_rows = df_use.index
        df_use = df_use.reset_index(drop = True)
        if df_use.empty:
            raise ValueError(f"No {'+'.join(classes)} glycans of {taxonomy_level} '{taxonomy_filter}' in glycowork's database; check the taxonomic level and the taxon (e.g., Class and Mammalia, or Species and Homo_sapiens)")
    multiplier = -1 if mode == 'negative' else 1
    loaded_file = _loaded.copy() if _loaded is not None else load_spectra_filepath(spectra_filepath, extract_ms1 = True)
    both_modes, loaded_file = loaded_file, maldi_ion_mode(loaded_file, mode)
    if loaded_file is not both_modes and not _return_intermediate:
        print(f"This file holds MALDI spectra of both ion modes: its {mode}-mode spectra are processed, as max_charge = {max_charge} asks; process it again with the other sign for the rest.")
    ms1 = loaded_file.attrs.pop('ms1', None)
    # A data-independent run fragments every precursor of a wide window together, and its windows' centers name none of them, so it ran to an empty result
    # that read as wrong settings
    if loaded_file.attrs.get('acquisition') == 'DIA':
        raise ValueError(f"{os.path.basename(spectra_filepath)} is a data-independent (DIA) run; CandyCrunch needs data-dependent MS2 spectra, whose precursor "
                         f"m/z is that of the glycan they fragment.")
    # A run that switches polarity is two runs in one file: this one is the spectra of the ion mode max_charge asks for and the survey scans that
    # triggered them (a survey scan has the polarity of the MS2 scans that follow it), not all of it read in the mode of its first spectrum
    if 'polarity' in loaded_file.columns and {'+', '-'} <= set(loaded_file['polarity']):
        own = (loaded_file['polarity'] == ('-' if mode == 'negative' else '+')).to_numpy()
        if ms1 is not None and len(ms1[0]):
            triggered = np.searchsorted(ms1[0], loaded_file['RT'].to_numpy(float)[own], side = 'right') - 1
            keep = np.zeros(len(ms1[0]), dtype = bool)
            keep[triggered[triggered >= 0]] = True
            peaks = np.repeat(keep, np.diff(ms1[3]).astype(np.intp))
            ms1 = (ms1[0][keep], ms1[1][peaks], ms1[2][peaks], np.concatenate([[0], np.cumsum(np.diff(ms1[3])[keep])]))
        loaded_file = loaded_file[own].reset_index(drop = True)
        loaded_file.attrs['detected_mode'] = mode
        if not _return_intermediate:
            print(f"This run switches polarity: its {mode}-mode spectra are processed, as max_charge = {max_charge} asks; process it again with the other sign for the rest.")
    detected_mode = loaded_file.attrs.get('detected_mode')
    source = os.path.basename(os.path.normpath(spectra_filepath)) if isinstance(spectra_filepath, str) else 'This input'
    if detected_mode and detected_mode != mode:
        print(f"WARNING: {source} holds {detected_mode}-mode spectra, but max_charge = {max_charge} asks for {mode} mode. Overriding to {detected_mode} mode.")
        mode = detected_mode
        multiplier = -1 if mode == 'negative' else 1
        # The sign of max_charge is the ion mode for everything that takes it (e.g., mz_to_composition in domain_filter)
        max_charge = abs(max_charge) * multiplier
        # The Na+ that permethylated glycans default to when positive mode is asked for cannot carry the charge of a negative run (it raised instead)
        # (nor can the one the MS spectra of a batch's positive-mode MALDI files show carry that of its negative-mode ones)
        if max_charge < 0 and (run_args['adducts'] is None or loaded_file.attrs.get('maldi')):
            adducts = []
            RUN_ADDUCTS.set(())
        # The checks and passes below run with the file's mode and the charge carriers taken here, so that they do not override and warn again
        run_args.update(max_charge = max_charge, adducts = adducts)
    # A TOF's survey scans can each read the whole mass axis off by a common shift, up to +-20 ppm from one scan to the next with every ion of the scan moving
    # together (M, M+1 and M+2 within 1 ppm of each other), so the precursors of one peak, each refined from the scans around its trigger, read 20-30 ppm
    # apart, split its cluster and fell outside the run's accurate-MS1 window. Each scan's shift is the median deviation of its 100 most intense centroids
    # from the same ions (within 30 ppm) in the 8 scans on either side, twice (the second pass against the corrected neighbours), and every scan and each
    # precursor (by the shifts of the survey scans its refinement averaged, the one before it and its neighbours) are corrected by it. The slow drift of the
    # mass axis over the run, which the neighbors share, stays (finalise_predictions' window is centered on the run's calibration)
    if ms1 is not None and len(ms1[0]) > 2 and loaded_file.attrs.get('detected_ms1_trap') == 'tof' and not loaded_file.attrs.get('survey_recalibrated'):
        rts1, mzs1, ints1, offsets1 = ms1
        shift = tof_scan_shifts(ms1)
        ms1 = (rts1, (mzs1 * (1 - np.repeat(shift, np.diff(offsets1).astype(np.intp)) * 1e-6)).astype(mzs1.dtype), ints1, offsets1)
        # ... and, as the scans now agree, a precursor's m/z is the intensity-weighted mean of its centroid (within 10 ppm) in the 7 survey scans around its
        # trigger, not the 3 its refinement averaged: a weak ion's centroid scatters by several ppm from scan to scan by counting statistics alone
        scans = np.searchsorted(rts1, loaded_file['RT'].to_numpy(float), side = 'right') - 1
        refined = []
        for mz, sc in zip(loaded_file['m/z'].to_numpy(float), scans):
            mz = mz * (1 - (shift[max(sc - 1, 0):sc + 2].mean() if sc >= 0 else 0.0) * 1e-6)
            pos, wts = [], []
            for t in range(max(sc - 3, 0), min(sc + 4, len(rts1)) if sc >= 0 else 0):
                other = ms1[1][offsets1[t]:offsets1[t + 1]]
                k = int(np.searchsorted(other, mz))
                near = [j for j in (k - 1, k) if 0 <= j < len(other) and abs(other[j] - mz) <= 1e-5 * mz]
                if near:
                    j = min(near, key = lambda j: abs(other[j] - mz))
                    pos.append(other[j])
                    wts.append(ints1[offsets1[t] + j])
            refined.append(float(np.average(pos, weights = wts)) if sum(wts) > 0 else mz)
        loaded_file['m/z'] = refined
        loaded_file.attrs['survey_recalibrated'] = True
    # A run that fragments every precursor in two analyzers (ion-trap CID and orbitrap HCD) is processed with the spectra of one: the other's fragments
    # miss its tolerances (a run read as orbitrap by its first MS2 lost every ion-trap spectrum, and with them all 47 rows), and a cluster would pool
    # both kinds. The analyzer whose 100 most intense clusters give more rows with a structure is taken; on a tie (often none: the largest peaks of a
    # run need not be glycans the model names) the one that keeps more rows of them, then the one with more spectra
    if 'analyzer' in loaded_file.columns and loaded_file['analyzer'].nunique() > 1:
        parts = {a: loaded_file[loaded_file['analyzer'] == a].reset_index(drop = True) for a in loaded_file['analyzer'].dropna().unique()}
        found = {}
        for a, part in parts.items():
            # (the analyzer column names TOF spectra 'tof', which the trap setting calls 'other')
            trap_a = {'tof': 'other'}.get(a, a)
            part.attrs = {**loaded_file.attrs, 'detected_trap': trap_a, 'ms1': ms1}
            probe = wrap_inference(spectra_filepath, glycan_class, **{**run_args, 'trap': trap_a}, _return_intermediate = True, _loaded = part, _top_clusters = 100)
            found[a] = (sum(bool(x) for x in probe['predictions']), len(probe), len(part))
        best = max(found, key = found.get)
        if not _return_intermediate:
            print(f"{os.path.basename(spectra_filepath)} holds MS2 spectra of {len(parts)} analyzers ({', '.join(f'{a}: {len(v)}' for a, v in parts.items())}); "
                  f"its {best} spectra are processed, which explain more of its largest peaks.")
        loaded_file = parts[best]
        loaded_file.attrs.pop('ms1')
    # The spectra as loaded, for processing the file again with other settings without reading it again
    # (and its survey scans, which an infusion drops below)
    loaded_spectra, loaded_ms1 = None if _return_intermediate else loaded_file.copy(), ms1

    def start_over(**shown):
        # processes the run again, with settings its spectra show in place of those given, as if they had been given
        if loaded_file.attrs.get('mz_offset'):
            print(f"That correction of {source}'s m/z was measured with the settings given and is dropped; its m/z are checked again with these.")
        loaded_spectra.attrs['ms1'] = loaded_ms1
        # (a mass_dic given lists the glycans of the given class at their masses with the given derivatization)
        out = wrap_inference(spectra_filepath, **{**run_args, 'glycan_class': glycan_class, 'mass_dic': None, **shown}, _loaded = loaded_spectra)
        # (with the ion mode and analyzer this call took over, which the run with them as given does not name)
        attrs = (out[0] if isinstance(out, tuple) else out).attrs
        attrs['overrides'] = {**{k: run_args[k] for k in ('max_charge', 'trap') if run_args[k] != given[k]}, **shown, **attrs.get('overrides', {})}
        return out

    detected_trap = loaded_file.attrs.get('detected_trap')
    if detected_trap and detected_trap != trap:
        if len(loaded_file):
            print(f"WARNING: {source} was acquired with analyzer '{detected_trap}', not trap = '{trap}'. Overriding to '{detected_trap}'.")
        trap = detected_trap
        run_args['trap'] = trap
    # (said once for a run that starts over with other settings)
    if not _return_intermediate and mode == 'positive' and not loaded_spectra.attrs.get('peptides_checked'):
        loaded_spectra.attrs['peptides_checked'] = True
        if (share := peptide_share(loaded_file)) >= 0.1:
            print(f"WARNING: {share:.0%} of the MS2 spectra of {source} are of peptides or glycopeptides, which CandyCrunch does not identify: it reads released glycans.")
    if not _return_intermediate and mode == 'positive' and sample_prep in ('underivatized', 'permethylated') and (shown := spectra_sample_prep(loaded_file)) not in (None, sample_prep):
        print(f"WARNING: The MS2 spectra of {source} hold the oxonium ions of {shown} glycans, not of {sample_prep} ones. Overriding the derivatization to sample_prep = '{shown}'.")
        return start_over(sample_prep = shown)
    # ... and a reducing end that they name by their Y ions, given or not, needs no reducing end check below
    if not _return_intermediate and mode == 'positive' and not mass_tag and not other_ends and not loaded_spectra.attrs.get('end_checked') and (
            shown := spectra_reducing_end(loaded_file, sample_prep, given = (modification or 'custom', None))):
        loaded_spectra.attrs['end_checked'] = True
        if shown != (modification or 'custom', None):
            print(f"WARNING: The MS2 spectra of {source} hold the Y ions of {CUSTOM_ENDS.get(shown, shown[0])} glycans, not of {modification or 'unreduced'} ones. "
                  f"Overriding the reducing end to '{CUSTOM_ENDS.get(shown, shown[0])}'.")
            return start_over(modification = shown[0], mass_tag = shown[1])
    if not _return_intermediate and mode == 'positive' and sample_prep == 'underivatized' and sialic_derivatization is None and (shown := spectra_sialic_derivatization(loaded_file)):
        print(f"WARNING: The MS2 spectra of {source} hold the ions of derivatized sialic acids. Overriding the derivatization of the sialic acids to {shown!r}.")
        return start_over(sialic_derivatization = shown)
    if wrong := [a for a in adducts if a.endswith('+') != (mode == 'positive')]:
        raise ValueError(f"adducts {wrong} cannot carry the charge of {mode}-mode precursors.")
    if run_anion and mode == 'positive':
        raise ValueError(f"run_anion {run_anion} cannot be an adduct of positive-mode precursors.")
    # The MS spectra of a MALDI-TOF file hold the amounts of its glycans (add_maldi_abundances), whose masses are first checked against the settings
    maldi_survey = ms1 if loaded_file.attrs.get('maldi') and ms1 is not None and len(ms1[0]) else None
    maldi = (ms1, loaded_file.attrs['spectra']) if maldi_survey is not None and not return_inputs else None
    if maldi and not _return_intermediate:
        maldi_comps = maldi_compositions(df_use, classes, taxonomy_level, taxonomy_filter, filter_out, glycan_database = glycan_database, only = only)
        rivals = {c: maldi_compositions(glycan_loader.df_glycan, {c}, taxonomy_level, taxonomy_filter, filter_out)[0] for c in ('N', 'O') if c not in classes and glycan_database is None}
        shown = {} if other_ends or loaded_file.attrs.get('maldi_checked') else check_maldi_settings(maldi, maldi_comps, source, rivals = rivals, modification = modification, mass_tag = mass_tag,
                                                                                               sample_prep = sample_prep, sialic_derivatization = sialic_derivatization, mode = mode,
                                                                                               other_mode = not detected_mode, adducts = run_args['adducts'])
        if (carriers := shown.pop('adducts', None)):
            run_args['adducts'] = adducts = carriers
            RUN_ADDUCTS.set(tuple(adducts))
        if shown:
            if shown.pop('mode', None):
                shown['max_charge'] = -max_charge
            loaded_spectra.attrs['maldi_checked'] = True
            return start_over(**shown)
    # The run's fragmentation (its most frequent activation), which models of settings encoding version 2 take with the trap
    activation = loaded_file['activation'].dropna().mode().iloc[0] if 'activation' in loaded_file.columns and loaded_file['activation'].notna().any() else None
    detected_ms1_trap = loaded_file.attrs.get('detected_ms1_trap')
    # An orbitrap or timsTOF survey scan pins a precursor's composition to a few ppm, so fewer annotated fragments need to back it up; a lower threshold loses on ion-trap MS1 files
    ms1_ppm_floor = MS1_PPM_FLOORS.get(detected_ms1_trap, 0.0)
    accurate_ms1 = ms1_ppm_floor > 0
    # The accurate mass only makes up for fragment evidence within glycan_class; a composition of another class keeps the full threshold
    cross_crumbs_thresh = crumbs_thresh
    if accurate_ms1:
        crumbs_thresh = max(crumbs_thresh - 2, 0)
    # A direct infusion (lc = 'infusion', or spectra without retention times) sprays every glycan of the sample for the whole acquisition, so its MS2
    # spectra are one time point, the middle of the acquisition, as one elution peak is: each precursor's spectra pool into one cluster, as their
    # times would otherwise chain or split them and the spray's fluctuating precursor intensities read as valleys between isomers (one glycan
    # became up to three rows); and its survey scans hold no elution peak to place, test, or integrate a row on, so its rows are quantified by
    # their precursor intensities. The acquisition times still select spectra (rt_min, rt_max), without the gradient's defaults (a run's first
    # 2 min, its last tenth)
    infusion = lc == 'infusion' or bool(loaded_file.attrs.get('no_rt'))
    if infusion and not _return_intermediate and lc != 'infusion' and len(loaded_file):
        print(f"{source} gives its spectra no retention times, so it is processed as a direct infusion: every spectrum is one time point, and isomers that "
              f"chromatography would separate are reported once.")
    rt_cap = 0.9 * loaded_file['RT'].max() if not infusion and not rt_max and len(loaded_file) and loaded_file['RT'].max() > 40 else None
    # (an rt_min of -inf keeps every spectrum before rt_max, as filter_rts drops the first 2 min of runs over 20 min only without an rt_min)
    loaded_file = filter_rts(loaded_file, (rt_min or -np.inf) if infusion else rt_min, rt_max)
    if infusion:
        loaded_file['RT'] = float(loaded_file['RT'].median()) if len(loaded_file) else 0.0
        ms1 = None
    if _top_clusters and rt_cap is not None:
        # The probes on the most intense clusters (reducing end, analyzer) read the run's gradient: in its last tenth, the column wash's contaminants are
        # among the most intense clusters (a PA reading of a background ion re-fragmented every minute took over a reduced N-glycan run)
        loaded_file = loaded_file[loaded_file['RT'] < rt_cap].reset_index(drop = True)

    def without_glycan_peaks():
        # The columns of any other run's results, and the glycans of a transition list quantified from the survey scans as in any other run (a full-MS
        # profiling run is its transition rows), only without the m/z calibration that a run's MS2 precursors give
        df_out = pd.DataFrame(columns = ['top1_pred', 'confidence', 'predictions', 'composition', 'num_spectra', 'charge', 'RT', 'abundance', 'rel_abundance',
                                         'top_fragments', 'scans', 'adduct', 'ppm_error', 'notes', 'GlyTouCan_ID', 'supported_by'] +
                              (['xic', 'confidence_terms'] if spectra else []), index = pd.Index([], name = 'm/z'))
        if transitions and (ms1 is None or not len(ms1[0])):
            print(f"WARNING: {os.path.basename(spectra_filepath)} has no {'retention times' if maldi else 'survey scans'}, so its transition list cannot be quantified"
                  f"{'; give its glycans as glycan_database instead' if maldi else ''}.")
        elif transitions:
            rows, _, missed = quantify_transitions(df_out, transitions, ms1, mode, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep,
                                                   mass_tolerance = mass_tolerance, accurate_ms1 = accurate_ms1, sialic_derivatization = sialic_derivatization,
                                                   max_charge = abs(max_charge), run_anion = run_anion, xic = spectra)
            print(f"{os.path.basename(spectra_filepath)}: of {len(transitions)} transitions, {len(rows)} quantified from the survey scans" + (
                  f"; no peak within its window: {', '.join(missed[:10])}{', ...' if len(missed) > 10 else ''}" if missed else '') + '.')
            if len(rows):
                df_out = rows.reindex(columns = df_out.columns).assign(abundance = rows['rel_abundance'], rel_abundance = rows['rel_abundance'] / rows['rel_abundance'].sum() * 100)
        if maldi:
            df_out, = add_maldi_abundances([df_out], [maldi], [source], *maldi_comps, mode = mode, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep,
                                           sialic_derivatization = sialic_derivatization, adducts = adducts, n_jobs = n_jobs)
        # (with the run's anion, whose adducts Add glycans… then counts as these rows do, and the settings that the run's checks overrode)
        df_out.attrs.update(run_anion = run_anion, overrides = {k: run_args[k] for k in ('max_charge', 'trap') if run_args[k] != given[k]})
        return (df_out, [None] * len(df_out)) if spectra else df_out

    if loaded_file.empty:
        # Without MS2 spectra there are no glycan peaks, so this is the empty result of any other file without them (not said by the probes on the most
        # intense clusters, which leave out a long run's last tenth: a run with all its spectra there heard it once per reducing end probed)
        if not _top_clusters and not maldi and loaded_file.attrs.get('maldi'):
            print(f"WARNING: {os.path.basename(spectra_filepath)} holds no MALDI-TOF spectrum with peaks, so it has no glycan peaks (a Bruker flex spectrum needs its fid and its acqus file).")
        elif not _top_clusters and not maldi:
            print(f"WARNING: {os.path.basename(spectra_filepath)} has no MS2 spectra with a precursor m/z in its RT range, so it has no glycan peaks "
                  f"(data-independent acquisition such as Waters MSE has none)" + ("; glycans you know are in it are quantified from its survey scans with a "
                  "transition list (transitions, --transitions, or the app's Add glycans)" if not transitions and ms1 is not None and len(ms1[0]) else '') + '.')
        df_out = pd.DataFrame(columns = ['predictions', 'composition', 'num_spectra', 'charge', 'RT', 'peak_d', 'annotation_score', 'rel_abundance',
                                         'top_fragments'], index = pd.Index([], name = 'm/z'))
        if _return_intermediate:
            df_out.attrs.update(ms1 = ms1, mode = mode, accurate_ms1 = accurate_ms1, maldi = maldi)
            return df_out
        return without_glycan_peaks()
    intensity = 'intensity' in loaded_file.columns and not (loaded_file['intensity'] == 0).all() and not loaded_file['intensity'].isnull().all()
    # Prepare file for processing
    loaded_file = loaded_file.dropna(subset = ['peak_d'])
    idx_col = 'm/z' if 'm/z' in loaded_file.columns else 'reducing_mass'
    if not _return_intermediate and len(loaded_file) >= 20:
        # An MS2 spectrum without a peak more than 5 m/z from its precursor (nearer than any fragment or neutral loss of a glycan) holds the isolated
        # precursor alone, which nothing annotates: in runs whose activation left the precursors whole, 35-62% of the spectra, their peak often a few m/z
        # below the trigger m/z, against < 1% in nearly every other run (24% at most); such a run would otherwise end in few or no rows with a word
        # only about its settings
        whole = np.mean([bool(d) and all(abs(m - p) <= 5 for m in d) for d, p in zip(loaded_file['peak_d'], loaded_file[idx_col])])
        if whole >= 0.3:
            print(f"WARNING: {whole:.0%} of the MS2 spectra of {os.path.basename(spectra_filepath)} hold only the isolated precursor, without fragment ions, "
                  f"so nothing can be annotated in them; check the run's fragmentation (activation, collision energy).")
    if trap in ('linear', 'amazon') and len(loaded_file):
        # An ion trap scans fragments only up to its upper m/z limit; the singly charged fragments of a multiply charged precursor heavier than that limit
        # leave a smear just below it: a hundred centroids about one per m/z, none much stronger than the rest, which in positive-mode CID of large labelled
        # N-glycans at z = 2 held 50-90% of a spectrum's signal in the last 6% of its range and outweighed the real fragments for the model and CandyCrumbs
        # alike. Such a band (above 0.94x the spectrum's highest centroid and the precursor m/z) is dropped where it holds most of the signal, has at least
        # 50 centroids and its 3 strongest hold less than half of it; real fragments there are a few peaks with their isotopes (5-25 centroids, the 3
        # strongest holding 80-99%)
        z_known = pd.to_numeric(loaded_file['precursor_charge'], errors = 'coerce').abs().fillna(2).values if 'precursor_charge' in loaded_file.columns else np.full(len(loaded_file), 2.0)
        peaks = []
        for d, z, mz in zip(loaded_file['peak_d'], z_known, loaded_file[idx_col]):
            top = max(d) if d else 0
            band = sorted((y for m, y in d.items() if m > 0.94 * top), reverse = True) if d and z > 1 and mz < 0.94 * top < top < z * mz - (z - 1) * PROTON_MASS else []
            smear = len(band) >= 50 and sum(band) > 0.5 * sum(d.values()) and sum(band[:3]) < 0.5 * sum(band)
            peaks.append({m: y for m, y in d.items() if m <= 0.94 * top} if smear else d)
        loaded_file['peak_d'] = peaks
        loaded_file = loaded_file[np.array([bool(d) for d in loaded_file['peak_d']], dtype = bool)]
    # A targeted run (PRM, tMS2) isolates a list of precursor m/z over and over, without survey scans and so without precursor intensities; there each
    # MS2's own signal (PRM quantifies by fragments) traces its target's elution, so it finds the peaks and abundances that precursor intensities give
    targeted = not intensity and len(loaded_file) >= 100 and (loaded_file[idx_col].round(4).map(loaded_file[idx_col].round(4).value_counts()) >= 20).mean() >= 0.9
    if targeted:
        loaded_file['intensity'] = [float(sum(d.values())) for d in loaded_file['peak_d']]
        intensity = True
    if intensity:
        loaded_file.loc[loaded_file['intensity'].isnull(), 'intensity'] = 0
    else:
        loaded_file['intensity'] = [0] * len(loaded_file)
    # A fixed tie-break jitter, so the output does not depend on the global random state
    loaded_file[idx_col] += np.random.RandomState(0).uniform(10 ** (-20), 0.00001, size = len(loaded_file))
    maps = None
    if database_rows is not None:
        maps = class_struct_maps(classes, filter_out, taxonomy_level, taxonomy_filter)
        # indexed by their rows in df_use, as made from it
        maps = [(m[0], m[1].set_axis(database_rows.get_indexer(m[1].index)), m[2]) for m in maps]
    common_structure_map, df_use, topo_struct_map = create_struct_maps(df_use, classes, filter_out = filter_out,
                                                                       phylo_level = taxonomy_level,
                                                                       phylo_filter = taxonomy_filter, maps = maps)
    # A run whose survey scans were never calibrated (a Q-TOF 40 ppm low) loses its glycans to near-isobars that lie closer to the misread precursor (three
    # Hex against two HexNAc and a sulfate, 29 ppm at Man5): its offset is taken out before anything is matched, one for all passes over its spectra
    _condensed = {} if _condensed is None else _condensed
    if accurate_ms1 and not targeted:
        if 'offset' not in _condensed:
            splits = [[c] if sialic_derivatization is None else sialic_linkage_splits(c, sialic_derivatization = sialic_derivatization) for c in df_use.groupby('comp_str').first()['Composition']]
            neutral = np.array([composition_to_mass(c, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) for c in chain(*splits)]) + (mass_tag or 0)
            charges = np.abs(loaded_file['precursor_charge'].values.astype(float)) if 'precursor_charge' in loaded_file.columns else np.full(len(loaded_file), np.nan)
            _condensed['offset'] = run_offset(loaded_file[idx_col].values.astype(float), charges, neutral, multiplier)
        loaded_file.attrs['mz_offset'] = _condensed['offset']
        if (offset := _condensed['offset']):
            scale = 1 + offset * 1e-6
            ms1 = None if ms1 is None else (ms1[0], (ms1[1] / scale).astype(ms1[1].dtype), *ms1[2:])
            loaded_file[idx_col] = loaded_file[idx_col] / scale
            loaded_file['peak_d'] = [{m / scale: v for m, v in d.items()} if isinstance(d, dict) else d for d in loaded_file['peak_d']]
            # (loaded_spectra stay as read: the passes over them take this offset with _condensed, while a run that starts over with another reducing end or
            # glycan class measures its own, as an offset under a wrong one is a pile of chance fits, 20-37 ppm off in runs that read right)
            if not _return_intermediate:
                print(f"{source} reads its m/z {abs(offset):.0f} ppm too {'high' if offset > 0 else 'low'}, by the errors of its precursors to the compositions of its glycans; they are corrected by that.")
    # The run's calibration from the instrument's own monoisotopic picks (all precursors, model aside), which the database fallback below holds its window to,
    # and the densest pile of those picks, which the 13C move and the rescue take
    precursor_calibration = pile_calibration = None
    if (loaded_file.attrs.get('detected_ms1_trap') == 'orbitrap' or targeted) and 'precursor_charge' in loaded_file.columns and loaded_file['precursor_charge'].notna().any():
        # With a header charge, the precursor m/z is the instrument's own monoisotopic pick in the orbitrap survey scan, which for large multiply charged
        # glycans sometimes lands on the 13C isotope. Such a precursor sits one or two isotope spacings / z above a
        # composition, and only the accurate m/z tells this from a composition at the m/z itself (isobaric combinations, e.g., Neu5Gc2 vs Hex2Neu5Ac, differ from
        # 13C by several ppm), so it moves down when only an isotope fits within the file's own calibration (center and spread of the ppm errors within 20 ppm).
        # A targeted run's precursors are its targets as set, computed m/z that are often of the 13C peak (the most intense isotope of large glycans: all 30
        # PRM targets of GPST000403, at 0.6-5 ppm), so they move down alike, within 10 ppm of the computed m/z instead of a calibration
        known = loaded_file['precursor_charge'].notna().values
        charges = np.abs(loaded_file['precursor_charge'].values[known].astype(float)).reshape(-1, 1)
        neutral = np.array([composition_to_mass(c, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization)
                            for comp in df_use.groupby('comp_str').first()['Composition'] for c in ([comp] if sialic_derivatization is None else sialic_linkage_splits(comp, sialic_derivatization = sialic_derivatization))]) + (mass_tag or 0)
        mzs, z_all = loaded_file[idx_col].values[known], charges.ravel()
        def isotope_ppm(k, width):
            # The ppm errors of precursors (less k isotope spacings) to the composition ions of their charge, only for the compositions in a window of a
            # little more than width ppm around each, found in their sorted m/z (comparing every precursor with every composition was 4% of an orbitrap run)
            rows, errors = [np.zeros(0, dtype = int)], [np.zeros(0)]
            for z in np.unique(z_all):
                at = np.flatnonzero(z_all == z)
                theo = np.sort((neutral + multiplier * z * PROTON_MASS) / z)
                x = mzs[at] - k * ISOTOPE_SPACING / z_all[at]
                lo = np.searchsorted(theo, x / (1 + (width + 1) * 1e-6))
                n = np.searchsorted(theo, x / (1 - (width + 1) * 1e-6), side = 'right') - lo
                rows.append(np.repeat(at, n))
                t = theo[np.repeat(lo - np.cumsum(n) + n, n) + np.arange(n.sum())]
                errors.append((mzs[rows[-1]] - k * ISOTOPE_SPACING / z_all[rows[-1]] - t) / t * 1e6)
            return np.concatenate(rows), np.concatenate(errors)
        exact = isotope_ppm(0, 20)[1]
        exact = exact[np.abs(exact) < 20]
        if targeted or len(exact) >= 5:
            cal = 0 if targeted else np.median(exact)
            tol = 10 if targeted else max(3 * 1.4826 * np.median(np.abs(exact - cal)), 2)
            # accurate_ms1_window and the database fallback keep the median and 3 robust SD of every fit: the window is placed on the rows' own densest ppm
            # and the calibration only bounds where it is looked for, and its spread is what tells a pass for the run's own reducing end from one for
            # another, whose fits match by chance (3 robust SD of 20-55 ppm; a pass for another end can still hold a narrow pile of near-isobars)
            precursor_calibration = None if targeted else (cal, tol)
            if not targeted:
                # With a large database (N-glycans with Neu5Gc, sulfate, phosphate) most exact fits are chance hits spread over the 20 ppm, and near-isobaric
                # compositions pile up beside the real ones at a fixed mass offset (permethylated: three Neu5Ac for three HexNAc and two dHex, 36 mDa, -8 to
                # -18 ppm): their spread widened the calibration to 12-29 ppm in runs whose glycans read within 3-5 ppm, and a median between the two piles
                # missed both (a run reading +3.6 ppm got -2.4 +- 26). The densest pile of fits is the calibration where it stands at three times the fits'
                # mean density or more and is narrower than their spread: the median of its fits within its half width at half maximum, and four standard
                # deviations of a Gaussian of that half width (less the spread of the counting window, the narrowest of 2-8 ppm that holds 40 fits, as few
                # fits make spikes in a narrow one)
                piled, ppm_grid = np.sort(exact), np.arange(-20, 20.001, 0.1)
                for window in (2, 3, 4, 6, 8):
                    counts = np.searchsorted(piled, ppm_grid + window / 2, side = 'right') - np.searchsorted(piled, ppm_grid - window / 2)
                    if counts.max() >= 40:
                        break
                densest = np.flatnonzero(counts == counts.max())
                peak = densest[len(densest) // 2]
                if counts[peak] / window >= 3 * len(piled) / 40:
                    above, below = np.flatnonzero(counts[peak:] <= counts[peak] / 2), np.flatnonzero(counts[peak::-1] <= counts[peak] / 2)
                    hwhm = 0.1 * ((above[0] if len(above) else len(ppm_grid) - 1 - peak) + (below[0] if len(below) else peak)) / 2
                    width = max(4 * np.sqrt(max((hwhm / 1.1774) ** 2 - window ** 2 / 12, 0.01)), 2)
                    if width < tol:
                        cal, tol = np.median(piled[np.abs(piled - ppm_grid[peak]) <= max(hwhm, 0.5)]), width
            pile_calibration = None if targeted else (cal, tol)
            RUN_CENTER.set(None if targeted else cal)
            fits = []
            for k in range(3):
                rows, errors = isotope_ppm(k, abs(cal) + tol)
                fits.append(np.isin(np.arange(len(mzs)), rows[np.abs(errors - cal) < tol]))
            moves = np.where(fits[0], 0, np.where(fits[1], 1, np.where(fits[2], 2, 0)))
            if not targeted and ms1 is not None and len(ms1[0]):
                # A precursor whose survey scan shows it is only a 13C pick if that scan also shows the lighter peak it moves to, with at least half of
                # what the isotope envelope of a glycan of its mass gives it against the picked peak (as the M+1 test of finalise_predictions' isotope
                # support). Glycans 2 H heavier than the reducing end set (alditols processed as free) sit 2 spacings / z above a composition, 2.016 vs
                # 2.007 Da, 3-5 ppm, inside the calibration of a run whose exact fits are mostly chance hits: such precursors moved onto free compositions
                # with no signal at their m/z. With a large database (N-glycans with Neu5Gc, sulfate, phosphate) those chance hits widen the calibration to
                # 12 ppm, and real monoisotopic picks moved one spacing down onto a composition there, beside a peak a tenth of theirs (the floor until
                # then; the composition's own M+1, the picked peak, at 3-700x what its envelope gives it), each a row of a glycan absent from the run.
                # The peaks are summed over that scan and its two neighbors (as refine_precursor_mz centroids them): a weak precursor's lighter isotope
                # drops out of single noisy scans or is centroided more than 10 ppm off, and its real 13C picks stayed on the 13C peak (an [M+4H]4+ at 1e5
                # whose M was in the scans before and after its own). Where survey scans come every second or faster, the scans within 0.05 min of it:
                # a weak ion's centroids drop out of two scans in three there, so three scans held its M once and its M+2 once, at the noise of one
                # centroid each (0.48 of the picked peak against the 0.53 its envelope asks for), while over 0.05 min either way they stand at 0.96
                ms1_rts, ms1_mzs, ms1_ints, ms1_offsets = ms1
                scans = np.clip(np.searchsorted(ms1_rts, loaded_file['RT'].values[known], side = 'right') - 1, 0, len(ms1_rts) - 1)
                # atoms per Da of a disialylated biantennary N-glycan as the run's sample prep makes it, and its envelope per 10 Da
                prep, envelopes = DEUTERATED_PREPS.get(sample_prep, sample_prep), {}
                per_da = {el: int(n or 1) / composition_to_mass({'Hex': 5, 'HexNAc': 4, 'Neu5Ac': 2}, sample_prep = prep) for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', get_formula({'Hex': 5, 'HexNAc': 4, 'Neu5Ac': 2}, sample_prep = prep))}
                for i in np.flatnonzero(moves):
                    lighter, picked, below = mzs[i] - moves[i] * ISOTOPE_SPACING / z_all[i], 0.0, 0.0
                    for scan in range(min(max(scans[i] - 1, 0), np.searchsorted(ms1_rts, ms1_rts[scans[i]] - 0.05)),
                                      max(min(scans[i] + 2, len(ms1_rts)), np.searchsorted(ms1_rts, ms1_rts[scans[i]] + 0.05, side = 'right'))):
                        m, x = ms1_mzs[ms1_offsets[scan]:ms1_offsets[scan + 1]], ms1_ints[ms1_offsets[scan]:ms1_offsets[scan + 1]]
                        picked += x[np.abs(m - mzs[i]) <= 1e-5 * mzs[i]].max(initial = 0)
                        below += x[np.abs(m - lighter) <= 1e-5 * lighter].max(initial = 0)
                    mass = int(lighter * z_all[i] // 10) * 10
                    if mass not in envelopes:
                        envelopes[mass] = isotope_distribution({el: round(n * mass) for el, n in per_da.items()}, 3)
                    if picked and below < 0.5 * envelopes[mass][0] / envelopes[mass][moves[i]] * picked:
                        moves[i] = 0
            loaded_file.loc[known, idx_col] -= moves * ISOTOPE_SPACING / charges.ravel()
            if targeted and (fits[0] | fits[1] | fits[2]).mean() >= 0.5:
                # Targets set from computed m/z then pin their compositions like orbitrap survey scans, within the 10 ppm they were matched to (the z = 3
                # targets of GPST000403 sit 3-5 ppm below their compositions, its z = 2 ones 0.7 ppm)
                ms1_ppm_floor, accurate_ms1, crumbs_thresh = 10.0, True, max(crumbs_thresh - 2, 0)
    # A glycan database of the user's: its structures are candidates of their compositions, in place of glycowork's database (only) or beside it.
    # domain_filter still looks up fragment compositions in glycowork's (known_use), as a database of whole glycans holds few of them
    known_use, allowed, listed = df_use, None, set()
    if glycan_database is not None:
        common_structure_map, df_use, topo_struct_map = database_maps(glycan_database, classes, (common_structure_map, df_use, topo_struct_map), only, filter_out, glycans)
        if df_use.empty:
            raise ValueError("No glycan of the glycan database is a candidate: filter_out excludes its structures, and glycowork's database and the model's "
                             "vocabulary have no structure of its compositions.")
        structures, _, allowed = listed_glycans(glycan_database)
        listed, allowed = set(structures), allowed if only else None
        if not _return_intermediate:
            print(database_note(glycan_database, glycans, only))
    # Group spectra by mass/retention isomers and process them for being inputs to CandyCrunch. The reducing end and glycan class checks process the same
    # spectra again, so the clusters are kept for them, keyed by the precursor m/z and RT (only the isotope correction above can differ between their runs)
    # With accurate survey scans, spectra join a peak within 20 ppm instead of the flat-Da window: at 0.48 Da, z = 3/4 peaks pooled the MS2 triggered on their
    # 13C peaks 0.25-0.33 m/z higher (GPST000403 978.83 with 979.16, 1199.62 with 1199.95/1200.29). GPST000403 +0.033, GPST000548 +0.005, GPST000134 +0.008,
    # timsTOF serum -0.006 (an open isomer peak), 10 and 50 ppm alike; matching compositions within 20 ppm as well lost (GPST000548 -0.047, 461_O -0.041)
    mz_ppm = 20 if accurate_ms1 else None
    condensed = {} if _condensed is None else _condensed
    # Clusters follow the MS1 peaks of their precursor for free reducing ends, whose anomers make two peaks 0.5-2 min apart, and with ion-trap MS2, whose inclusion lists
    # and low thresholds keep fragmenting a precursor's m/z in background and on tails, each stretch becoming a row (with orbitrap MS2 of derivatized glycans it lost 0.06 F1)
    regroup = accurate_ms1 and ((modification is None and not mass_tag) or trap in ('linear', 'amazon'))
    # Orbitrap and TOF MS2 hold hundreds of fragments, which the 0.48 Da window annotated by chance: junk spectra of a permethylated serum run (Q Exactive
    # HCD) reached annotation scores of 4-10 and filled 400+ rows through the accurate-MS1 database fallback, while its real glycans scored 9-46
    # TOF MS2 fragments sit 10-40 ppm off, 0.02 Da lost glycans there. Orbitrap fragment errors scale with m/z (0.02 Da is 100 ppm at m/z 200), so they are
    # matched within 15 ppm, as the app annotates them: GPST000548 +0.010, GPST000403 +0.001 (10 ppm +0.010/+0.006, 20 ppm as 15). TOF MS2 keep 0.05 Da:
    # 50 ppm lost GPST000570 N 0.032 and O 0.015. A fragment tolerance of the user's replaces the analyzer's (a ppm alone with a Da window as wide as it is at
    # m/z 5000, so that the ppm decides); with ion-trap MS2 it only sets where fragments are annotated, as the steps that weigh fragments as accurate MS2 take
    # orbitrap and TOF MS2 only. The fragments of a MALDI-TOF/TOF spectrum, whose calibration is made for its precursor, sit up to 0.5 Da off, all by about the same
    # shift, so they are matched in the precursor window
    if fragment_tolerance is None and fragment_ppm is None:
        fragment_tolerance, fragment_ppm = analyzer_tolerance(trap, mass_tolerance if loaded_file.attrs.get('maldi') else 0.05)
    elif fragment_tolerance is None:
        fragment_tolerance = fragment_ppm * 5000 / 1e6
    annotation_tolerance = (fragment_tolerance, fragment_ppm)
    if trap not in ('orbitrap', 'other'):
        fragment_tolerance, fragment_ppm = None, None
    # Otherwise, in files whose DDA fragments each ion again only after a minute or more (condense_dataframe's re-trigger interval), a precursor m/z whose
    # spectra chained into a cluster longer than any chromatographic peak (10 re-trigger intervals) is split along its MS1 trace: sampled that sparsely,
    # the precursor intensities cannot show the valleys between isomers, tails and background, which chain into one cluster reported at one RT (an A3G3S3
    # alditol from 81 to 141 min, re-fragmented every 1.0 min; at 5 min, permethylated C18 tails re-fragmented every 1.2 min split into extra rows)
    regroup_span = None if regroup else 10
    # A peak fragmented once is a peak (condense_dataframe's single_spectrum_peaks), but not with ion-trap MS2, which samples a peak every few seconds and,
    # with its low thresholds, a precursor m/z in background and on tails (single spectra on small maxima of ion-trap runs were rows the ground truth does
    # not hold), nor for permethylated glycans, whose long C18 tails are rows of noise maxima
    single_spectrum_peaks = trap not in ('linear', 'amazon') and 'permethylated' not in sample_prep
    # (and whether survey scans came with the spectra: the reducing end and glycan class checks get the file without them, and clusters regrouped along
    # MS1 traces are no clusters of theirs)
    key = (loaded_file[idx_col].values.tobytes(), loaded_file['RT'].values.tobytes(), mass_tolerance, rt_diff, bin_num, regroup, fragment_tolerance,
           accurate_ms1 and ms1 is not None, single_spectrum_peaks, ms1 is not None)
    # (the reducing end check's runs on the most intense clusters only pool those, unless the whole file was condensed with the same precursors)
    if key not in condensed and _top_clusters:
        key = key + (_top_clusters,)
    if key not in condensed:
        condensed[key] = condense_dataframe(loaded_file, mz_diff = mass_tolerance, rt_diff = rt_diff, bin_num = bin_num, mz_ppm = mz_ppm,
                                            merged = condensed.setdefault('merged', {}), ms1 = ms1 if accurate_ms1 else None, top_n = _top_clusters,
                                            peak_tol = fragment_tolerance if trap == 'orbitrap' else None, regroup_span = regroup_span,
                                            single_spectrum_peaks = single_spectrum_peaks, survey = None if accurate_ms1 else ms1)
    df_out = condensed[key].copy()
    # The most intense clusters, which the reducing end check below looks at
    top_clusters = (df_out if rt_cap is None else df_out[df_out['RT'].values < rt_cap]).sort_values(['intensity', 'num_spectra'], ascending = False, kind = 'stable').iloc[:_top_clusters or 100]
    if _top_clusters:
        df_out = top_clusters.sort_index()
    if _pair is not None:
        # The other-class pass below: clusters at a row the run already reports, or of one spectrum (it keeps rows from >= 2), cannot add a row
        mzs, rts = np.array(_pair[1], dtype = float).reshape(-1, 2).T
        df_out = df_out[(df_out['num_spectra'].values >= 2) & ~((np.abs(df_out['m/z'].values[:, None] - mzs) < mass_tolerance) & (np.abs(df_out['RT'].values[:, None] - rts) < rt_diff)).any(axis = 1)]
    # A spectrum without an instrument charge state still shows a single charge in the survey scans, by its precursor's isotope spacing: an M+1 peak 1.003 above
    # the monoisotopic one with at least a fifth of its intensity, and none such 1.003 / z above for z = 2-4. assign_candidate_structures and domain_filter
    # trust that charge 1 as they trust the instrument's: a TOF run without header charges, whose MS2 hold a hundred peaks up to three times the precursor m/z,
    # mostly noise, lost its singly charged Man3, Man4, and agalacto glycans to the test for fragments above a singly charged precursor, first in domain_filter
    # and then in the candidates, where those peaks gave the spectrum a z = 2 composition of the same m/z instead (survey scans: M+1 at 0.4-0.6 of M, 0.00-0.08
    # half a unit above). Higher charges read this way stay under the charge state's fragment test: trusted too, they added rows of glycans at retention times
    # the maps lack (13 such against 4 found)
    if accurate_ms1 and ms1 is not None and len(ms1[0]) and 'precursor_charge' in df_out.columns:
        ms1_rts, ms1_mzs, ms1_ints, ms1_offsets = ms1
        survey = {}
        for mz, rt, h in zip(df_out['m/z'].values, df_out['RT'].values, df_out['precursor_charge'].values):
            if (h is None or pd.isna(h)) and (mz, rt) not in survey:
                centers, tol, found = mz + ISOTOPE_SPACING / np.array([np.inf, 1, 2, 3, 4]), max(mz * 1e-5, 0.003), np.zeros(5)
                i = int(np.argmin(np.abs(ms1_rts - rt)))
                for k in range(max(i - 2, 0), min(i + 3, len(ms1_rts))):
                    scan_mzs, scan_ints = ms1_mzs[ms1_offsets[k]:ms1_offsets[k + 1]], ms1_ints[ms1_offsets[k]:ms1_offsets[k + 1]]
                    found += [scan_ints[a:b].sum() for a, b in zip(np.searchsorted(scan_mzs, centers - tol), np.searchsorted(scan_mzs, centers + tol, side = 'right'))]
                survey[mz, rt] = 1 if found[0] > 0 and found[1] >= 0.2 * found[0] and (found[2:] < 0.2 * found[0]).all() else None
        df_out['precursor_charge'] = [survey.get((mz, rt)) if h is None or pd.isna(h) else h for mz, rt, h in zip(df_out['m/z'].values, df_out['RT'].values, df_out['precursor_charge'].values)]
    # Other reducing ends (unreduced glycans that escaped reduction, ethyl glycosides formed on ethanol during glycosphingolipid glycan release): neutral mass
    # difference to the run's reducing end -> name; the condensed spectra are searched for them once the run's own glycans are known (not in the reducing end
    # check's runs on the most intense clusters)
    # PA labeling leaves part of the glycans as their glycosylamine (the Schiff base not reduced, 2 H lighter; GPST000750 lists 162 such rows of 1536 and its
    # Deriv_A1-1_8 holds 6N-TRF(6) as glycosylamine at 39.17 min, twice the apex of the PA glycan at 42.72), a side product like an unlabeled glycan
    # PNGase F releases N-glycans as glycosylamines, which reduction before their hydrolysis turns into 1-amino-1-deoxy-alditols (glycosylaminitols, NH2 for
    # the alditol's C1 OH), a side product as well. Without reduction or label they stay glycosylamines (NH2 for the free glycan's C1 OH), which hydrolyze only
    # slowly: in PNGase F-released glycans with a free reducing end they had MS1 peaks of their own at 0.1-1.2 of the free glycans' signal, 0.5 min (negative
    # mode) to 6 min (positive mode) before them on PGC. Only accurate survey scans tell them from the free glycan: singly charged precursors of an ion trap
    # scatter by as much, and background 1 Da below Man5's [M+Na]+ became its glycosylamine at every RT and took its row
    variants = ({'free': 0} | ({'ethyl glycoside': 'C2H4'} if 'lipid' in classes else {}) | ({'glycosylamine': 'C5H4N2-O'} if modification == 'PA' else {}) | (
        {'glycosylaminitol': 'NH3-O'} if modification == 'reduced' and 'N' in classes else {}) | (
        {'free glycosylamine': 'NH-O'} if modification is None and not mass_tag and 'N' in classes and accurate_ms1 else {}) if reducing_end_variants is None else reducing_end_variants)
    label = modification_mass_dict.get(modification, 0) + (mass_tag or 0)
    re_names = {(calculate_adduct_mass(g) if isinstance(g, str) else g) - label: name for name, g in variants.items()} if (
        sample_prep == 'underivatized' and not _top_clusters) else {}
    re_names = {offset: name for offset, name in re_names.items() if abs(offset) >= 0.01}
    df_cond = df_out.copy() if re_names else None
    # Compositions of the other glycan classes, for spectra that no composition of glycan_class explains. Only accurate survey scans tell them
    # apart from an in-class composition at the same nominal mass: with ion-trap MS1 they added as many glycans outside the ground truth as
    # inside it. The 20 ppm allow for the few ppm of orbitrap calibration offset seen in practice (up to -9 ppm)
    cross_class = other_class_maps(classes, filter_out, taxonomy_level, taxonomy_filter) if accurate_ms1 and not only else None
    # The model's structures of compositions that no database of the taxon holds, for spectra whose fragments prove a charge state at which the database
    # has no composition (assign_candidate_structures)
    vocabulary = vocabulary_maps(classes, glycans, filter_out) if sialic_derivatization is None and _pair is None and not only else None
    if sample_prep == 'deuteroperacetylated':
        # A sulfate keeps its site free of an acetyl, so where a glycan's sulfates sit sets what its fragments weigh: every structure of a composition is a candidate of its own
        topo_struct_map = {**topo_struct_map, **{k: list(dict.fromkeys(v)) for k, v in df_use.groupby('comp_str')['glycan']}}
    df_out = assign_candidate_structures(df_out, df_use, common_structure_map, topo_struct_map, max(mass_tolerance, TOF_TOF_TOLERANCE) if loaded_file.attrs.get('maldi') else mass_tolerance, mode,
                                         mass_tag, modification = modification, max_charge = max_charge,
                                         sample_prep = sample_prep, cross_class = cross_class, ms1_ppm = 20 if accurate_ms1 else None,
                                         sialic_derivatization = sialic_derivatization, adducts = adducts, vocabulary = vocabulary, survey = maldi_survey)
    if _pair is not None:
        # and only compositions of the other class can give one of its structures, so only they go to the model
        pair_comps = set(df_use.loc[df_use['glycan_type'] == _pair[0], 'comp_str'])
        df_out = df_out[np.array([isinstance(c, dict) and stringify_dict(c) in pair_comps for c in df_out['composition']], dtype = bool)]
    df_out = assign_annotation_scores_pooled(df_out, multiplier, mass_tag, mass_tolerance, modification = modification,
                                             sample_prep = sample_prep, sialic_derivatization = sialic_derivatization, n_jobs = n_jobs,
                                             fragment_tolerance = annotation_tolerance[0], fragment_ppm = annotation_tolerance[1], deisotoped = condensed.setdefault('deisotoped', {}))
    if sample_prep == 'deuteroperacetylated':
        # ... and the one that explains a spectrum best comes first among those of its composition, as an input keeps the score of its first row
        first = df_out.assign(n = np.arange(len(df_out)), c = df_out['composition'].map(str)).groupby(['spec_id', 'c', 'charge', 're_offset'], dropna = False)['n'].transform('min').values
        df_out = df_out.iloc[np.lexsort((-df_out['annotation_score'].values, first))]
    # A glycosylamine (of a PA or free glycan) or glycosylaminitol reading is checked against every candidate of its spectrum at the run's own reducing end (below): their best
    # annotation score, and their masses, against which every side-product reading is checked
    own_best = df_out.groupby('spec_id')['annotation_score'].max() if {'glycosylamine', 'glycosylaminitol', 'free glycosylamine'} & set(re_names.values()) else None
    own_masses = df_out.groupby('spec_id')['composition'].agg(lambda cs: [composition_to_mass(c, sample_prep = sample_prep, modification = modification,
        sialic_derivatization = sialic_derivatization) for c in cs if isinstance(c, dict)]) if re_names else None
    df_out = df_out[df_out['compositional_vector'].notnull()].reset_index(drop = True)
    # Spectra without an annotation above crumbs_thresh are dropped unless rescued, so their inputs get one plain pass instead of 3 augmented ones
    # In a run of several classes, each candidate goes to the model as a glycan of the class whose database structure it is
    if len(classes) == 1:
        coded_class = CLASS_CODES[glycan_class]
    else:
        # (a structure of the model's vocabulary, as candidate of a composition no database holds, by the class whose vocabulary it is in)
        struct_class = structure_classes(classes, [df_use] + ([vocabulary[0]] if vocabulary else []))
        coded_class = [CLASS_CODES[struct_class.get(g, classes[0])] for g in df_out['candidate_structure']]
    loader, df_out = process_for_inference(df_out, coded_class, mode = mode, modification = modification_code(modification, mass_tag, sample_prep), lc = lc, trap = trap,
                                           rt_max_default = rt_max_default, tta_thresh = crumbs_thresh, keep_inputs = return_inputs and not _return_intermediate, rt_cap = rt_cap)
    if return_inputs and not _return_intermediate:
        # One row per input (pooled spectrum and candidate composition; index its m/z), as a callable model gets them, with the settings it was encoded with
        df_in = df_out.drop_duplicates('input_id').drop(columns = ['input_id', 'tta'])
        df_in.attrs.update(glycan_class = glycan_class, mode = mode, modification = modification, mass_tag = mass_tag, lc = lc, trap = trap,
                           sample_prep = sample_prep, accurate_ms1 = accurate_ms1, activation = activation, ms1_trap = detected_ms1_trap,
                           run_anion = RUN_ANION.get(), run_center = RUN_CENTER.get())
        return df_in
    model = default_model() if model is None else model
    if isinstance(model, CandyCrunchCNN) or (_torch() is not None and isinstance(model, torch.nn.Module)):
        # Predict glycans from spectra
        # (the reducing end, glycan class and other-class passes below test the run's spectra again, and the spectra keep their features)
        preds, pred_conf = get_topk(loader, model, glycans, temp = True, temperature = temperature, encoded = condensed.setdefault('encoded', {}))
        del loader
        preds, pred_conf = pool_augmented(preds, pred_conf, df_out.drop_duplicates('input_id')['tta'].values)
    else:
        # Any other model is a callable from the distinct inputs (one row per input_id, in order; run settings in attrs) to (structure, probability)
        # lists. Its structures are written like the vocabulary in glycans (same glycan, same string; no -ol, the reducing end is `modification`),
        # so GlyTouCan IDs, deduplication, biosynthesis and supporting peaks treat them alike, and repeats of one structure (e.g. beams) add up
        df_in = df_out.drop_duplicates('input_id').drop(columns = ['input_id', 'tta'])
        df_in.attrs.update(glycan_class = glycan_class, mode = mode, modification = modification, mass_tag = mass_tag, lc = lc, trap = trap,
                           sample_prep = sample_prep)
        vocab = {canonicalize_iupac(g): g for g in glycans}
        written = {}
        preds, pred_conf = [], []
        for ranked in model(df_in):
            combs = defaultdict(float)
            for g, c in ranked:
                if g not in written:
                    try:
                        written[g] = canonicalize_iupac(g[:-3] if g.endswith('-ol') else g)
                        written[g] = vocab.get(written[g], written[g])
                    except Exception:
                        # A structure glycowork cannot parse is no candidate: glycan_to_composition still reads some (e.g., unbalanced branches in
                        # GlycoBERT's class list), and later steps that parse the structure then fail
                        written[g] = None
                if written[g]:
                    combs[written[g]] += float(c)
            combs = sorted(combs.items(), key = lambda x: x[1], reverse = True)
            preds.append([g for g, _ in combs])
            pred_conf.append([c for _, c in combs])
    if allowed is not None:
        # With the user's glycan database alone, the model's structures are its glycans (listed_glycans: a hedge of the model as the listed structures it
        # covers), at the probabilities the model gives them
        reported = [{} for _ in preds]
        for p, q, r in zip(preds, pred_conf, reported):
            for g, c in zip(p, q):
                for h in allowed(g):
                    r[h] = max(r.get(h, 0), c)
        reported = [sorted(r.items(), key = lambda x: x[1], reverse = True) for r in reported]
        preds, pred_conf = [[g for g, _ in r] for r in reported], [[c for _, c in r] for r in reported]
        # ... and the candidate structures that only scored their composition (database_maps) are no database structures for it
        df_out['candidate_structure'] = [g if isinstance(g, str) and allowed(g) == [g] else None for g in df_out['candidate_structure']]
    df_out['rel_abundance'] = df_out['intensity']
    df_out['predictions'] = [list(zip(preds[i], pred_conf[i])) for i in df_out['input_id']]
    _raw_predictions = df_out['predictions'].tolist()
    # Check correctness of glycan class & mass
    df_out['isomers'], allowed_structures, ladder_rows = composition_structures(df_out, classes, pred_thresh, extra_thresh, sialic_derivatization)
    df_out['predictions'] = [[(g, round(p, 4)) for g, p in structures[:5]] for structures in allowed_structures]
    # Cross-validate: for spectra where exact composition equality eliminated all model
    # predictions, run CandyCrumbs on the model's top mass-compatible prediction.
    # Accepted only when fragment annotation independently passes crumbs_thresh.
    _no_pred_indices = [i for i, p in enumerate(df_out['predictions']) if not p]
    _rescued = {}
    if _no_pred_indices:
        _tag = mass_tag if mass_tag else 0
        _adduct_list = get_adduct_list(mode)
        _model_tops = {}
        # What the user excludes stays out here too; the default HexA does not, as this is how GlcA milk oligosaccharides come out
        _excluded = filter_out - {'HexA'}
        # With accurate survey scans the precursor pins the composition, so a structure is mass-compatible only if one of its ions lies within the run's
        # precursor calibration (center and width of the instrument's monoisotopic picks, at least the analyzer's floor; 20 ppm, as candidates are
        # matched, without one): within the mass tolerance alone, the model's [M+H+NH4]2+ reading of a composition with a Neu5Gc for two Hex (its ion
        # 11 mDa heavier, 6 ppm at m/z 900) took spectra of plain high-mannose and hybrid [M+2H]2+ ions, and as finalise_predictions cuts such a row by ppm and the
        # spectrum then counted as named, the database structure of the composition its precursor fits was never tried either
        _cal = None if not accurate_ms1 else (pile_calibration[0], max(pile_calibration[1], ms1_ppm_floor)) if pile_calibration is not None else (0.0, 20.0)
        _mzs, _charges = df_out.index.to_numpy(), df_out['charge'].to_numpy()
        for i in _no_pred_indices:
            for g_name, g_conf in _raw_predictions[i]:
                if g_conf <= pred_thresh:
                    break
                if (in_classes(g_name, classes, g_conf, extra_thresh = extra_thresh) and not _excluded.intersection(get_comp(g_name))
                        and any(_cal is None or abs((_mzs[i] - m) / m * 1e6 - _cal[0]) <= _cal[1] for m in mass_check(
                            _mzs[i], g_name, mode = mode, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep,
                            permitted_charges = [abs(int(_charges[i]))], mass_tolerance = mass_tolerance, sialic_derivatization = sialic_derivatization) or [])):
                    _model_tops[i] = (g_name, g_conf)
                    break
        _struct_to_indices = defaultdict(list)
        for i, (g_name, _) in _model_tops.items():
            _struct_to_indices[g_name].append(i)
        for _struct, _indices in _struct_to_indices.items():
            _pred_comp = get_comp(_struct)
            if _pred_comp and sialic_derivatization is not None:
                # the sialic linkages whose derivatized mass is the precursor's, which the structure then gets for CandyCrumbs
                _pred_comp = next((c for c in sialic_linkage_splits(_pred_comp, sialic_derivatization = sialic_derivatization) if mass_check(
                    df_out.index[_indices[0]], composition_to_mass(c, sample_prep = sample_prep, sialic_derivatization = sialic_derivatization), mode = mode, modification = modification,
                    sample_prep = sample_prep, mass_tag = mass_tag, permitted_charges = [abs(int(df_out['charge'].iloc[_indices[0]]))], mass_tolerance = mass_tolerance)), None)
                _fitted = fit_sialic_linkages(_struct, _pred_comp, scoring = True) if _pred_comp else None
                if _fitted is None:
                    continue
            if not _pred_comp:
                continue
            _pred_comp_mass = composition_to_mass(_pred_comp, sample_prep = sample_prep,
                                                  modification = modification, sialic_derivatization = sialic_derivatization) + _tag
            _charges_arr = np.array([abs(int(df_out['charge'].iloc[i])) for i in _indices])
            _spec_masses = np.array([df_out.index[i] * _charges_arr[j] for j, i in enumerate(_indices)])
            _adducts = [adduct for adduct in _adduct_list if
                        np.any(np.abs(_pred_comp_mass + carrier_mass(adduct) - _spec_masses) < mass_tolerance) or
                        np.any(np.abs(_pred_comp_mass + carrier_mass(adduct) * _charges_arr - _spec_masses) < mass_tolerance)]
            _is_adduct = bool(_adducts)
            _row_charge = int(max(_charges_arr))
            _peak_dicts = [df_out['peak_d'].iloc[i] for i in _indices]
            _rounded_mass_rows = [[np.round(y, 1) for y in deisotope_ms2(d, _row_charge, 0.05, relabel = df_out['num_spectra'].iloc[i] >= 20, validate_pattern = trap in ('linear', 'amazon'))][:15] for d, i in zip(_peak_dicts, _indices)]
            _unq_rounded = {m for row in _rounded_mass_rows for m in row}
            try:
                _cc_out = CandyCrumbs(_struct if sialic_derivatization is None else _fitted, _unq_rounded, mass_tolerance, simplify = False,
                                      charge = int(multiplier * _row_charge),
                                      disable_global_mods = (not _is_adduct or mode == "negative"),
                                      disable_X_cross_rings = True, disable_A_cross_rings = multiplier > 0, max_cleavages = 2,
                                      mass_tag = crumbs_mass_dict.get((modification, sample_prep), 0) + (mass_tag or 0),
                                      sample_prep = sample_prep, sialic_derivatization = sialic_derivatization,
                                      metal_cations = precursor_metals(_adducts))
            except Exception:
                continue
            _tms = {}
            for _k, _v in _cc_out.items():
                if _v:
                    _filtered = []
                    for ant in _v['Domon-Costello nomenclatures']:
                        prefs = [a.split('_')[0][-1] for a in ant if not is_metal_cut(a)]
                        if ('A' in prefs or 'X' in prefs) and len(prefs) > 1:
                            continue
                        if 'M' in prefs and len(prefs) > 2:
                            continue
                        _filtered.append(ant)
                    _tms[_k] = len(_filtered)
                else:
                    _tms[_k] = 0
            for _idx, _rmasses in zip(_indices, _rounded_mass_rows):
                _score = sum(_tms.get(m, 0) for m in _rmasses)
                if _score > crumbs_thresh:
                    _rescued[_idx] = tuple(df_out[c].iloc[_idx] for c in ('predictions', 'isomers', 'composition', 'annotation_score'))
                    _gn, _gc = _model_tops[_idx]
                    _gn = _gn if sialic_derivatization is None else fit_sialic_linkages(_gn, _pred_comp) or _gn
                    df_out.iat[_idx, df_out.columns.get_loc('predictions')] = [(_gn, round(_gc, 4))]
                    df_out.iat[_idx, df_out.columns.get_loc('isomers')] = [(_gn, round(_gc, 4))]
                    df_out.iat[_idx, df_out.columns.get_loc('composition')] = get_comp(_gn) if sialic_derivatization is None else _pred_comp
                    df_out.iat[_idx, df_out.columns.get_loc('annotation_score')] = float(_score)
    database_rows = set(ladder_rows)
    has_pred = np.array([bool(p) for p in df_out['predictions']], dtype = bool)
    # Survey scans that do not resolve a multiply charged ion's isotopes read it at the centroid of its merged envelope, which lies at or above its
    # monoisotopic m/z (plus the run's calibration offset) and never further below it than the readings of the run scatter, so a composition whose ion lies
    # further above the precursor than that is not the ion: at z = 2 the composition with two dHex for a Neu5Ac (or a Hex and a dHex for a Neu5Gc) lies 0.51 m/z
    # above the right one, inside the ppm tolerance, and explained more fragments by chance. The floor lies 3 robust SD (at least 0.15 m/z, as
    # finalise_predictions' window of such rows is at least 0.2 m/z on either side) under the median error of the run's singly charged rows that the model
    # named (one per spectrum, its best-scoring), or under that of its multiply charged rows if lower: their merged centroids only read high, so a lower
    # median shows that the calibration of the singly charged ions does not hold for them (the [M-2H]2- N-glycans of a run read 0.28 m/z under its singly
    # charged rows). Without 5 singly charged rows the run's calibration is unknown and no floor applies
    floor = None
    if not accurate_ms1:
        named = df_out[has_pred].sort_values('annotation_score', ascending = False, kind = 'stable')
        errs = []
        for multi in (False, True):
            rows = named[(np.abs(named['charge'].values) > 1) == multi].drop_duplicates('spec_id')
            e = np.array([mz - (composition_to_mass(c, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) + (mass_tag or 0)
                                + multiplier * abs(z) * PROTON_MASS) / abs(z) for mz, c, z in zip(rows.index, rows['composition'], rows['charge']) if isinstance(c, dict)])
            # (rows matched as adducts sit an adduct's mass off their (de)protonated ion)
            errs.append(e[np.abs(e) < mass_tolerance])
        if len(errs[0]) >= 5:
            floor = min(np.median(errs[0]), np.median(errs[1]) if len(errs[1]) >= 5 else np.inf) - max(3 * 1.4826 * np.median(np.abs(errs[0] - np.median(errs[0]))), 0.15)
        # The cross-validation above gave a row without a model structure of its own composition the model's top structure of the precursor's mass (within
        # the unsigned mass tolerance) and that structure's composition; a multiply charged one whose ion lies further above the precursor than the floor is
        # no reading of it, so the row gets its own composition back (without a structure) if that one fits: the model knows many disialylated N-glycans only
        # as their isobars with two dHex for a Neu5Ac, 0.51 m/z heavier at z = 2, which replaced the right composition and were then cut by mass in
        # finalise_predictions (triantennary H6N5F1S2 [M-2H]2- read as H6N5F3S1 in cell-line N-glycomes). The precursor is the median reading of the row's
        # spectra, not the reading of its most intense one, which the row reports: merged centroids scatter by 0.2 m/z between the spectra of one peak (an
        # LTQ's Hex3HexNAc3dHex2 [M-2H]2- at 702.65, 702.86 and 703.09), and a low apex reading took the model's structure from rows its fragments back
        for i, old in _rescued.items() if floor is not None else []:
            z = abs(df_out['charge'].iloc[i])
            mzs = df_out['member_mzs'].iloc[i] if 'member_mzs' in df_out.columns else None
            precursor = np.median(mzs) if isinstance(mzs, list) and mzs else df_out.index[i]
            off = [precursor - (composition_to_mass(c, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization)
                                      + (mass_tag or 0) + multiplier * z * PROTON_MASS) / z for c in (df_out['composition'].iloc[i], old[2]) if isinstance(c, dict)]
            if z > 1 and len(off) == 2 and off[0] < floor <= off[1]:
                for c, v in zip(('predictions', 'isomers', 'composition', 'annotation_score'), old):
                    df_out.iat[i, df_out.columns.get_loc(c)] = v
                has_pred[i] = False
    # A composition that no database of the taxon holds (assign_candidate_structures' vocabulary candidates) counts only with a structure of the model:
    # its candidate structure is one labeled glycan of the vocabulary, not one the taxon is known to carry, so it takes no database structure below, and
    # without a model structure it does not take its spectrum from a row that has one (in an ion-trap run of trisialylated N-glycans, Hex6HexNAc7dHex1Neu5Ac3
    # [M+3H]3+ took the Sda-capped structure of the vocabulary without any GalNAc-capped B ion, and Hex7HexNAc7dHex1Neu5Ac3 without a structure emptied its spectrum)
    df_out['_vocab'] = np.array([vocabulary is not None and not xc and isinstance(c, dict) and stringify_dict(plain_composition(c)) not in common_structure_map
                                 for c, xc in zip(df_out['composition'], df_out['cross_class'])], dtype = bool)
    if accurate_ms1:
        # Accurate survey scans pin a precursor's composition, so a spectrum without any model prediction whose in-class composition matches within the
        # file's own calibration (median and 3 robust SD, at least 3 ppm, of the rows with a prediction) and whose fragments back up a database structure of
        # it as much as a model prediction without accurate survey scans needs (crumbs_thresh before lowering) takes that structure. The model knows few large
        # glycans (tri- and tetra-antennary sialylated N-glycans), which were lost although their peaks are plain: timsTOF serum N-glycans 45 -> 75 of 113
        # MS1 glycan peaks; together with the trusted charge states, GlycoGauntlet 7_N 0.695 -> 0.796, 8_O 0.698 -> 0.806, 2_O 0.890 -> 0.864 (seeds 0-2;
        # 2_O gains a large O-glycan its ground truth lacks)
        theo = np.array([(composition_to_mass(c, sample_prep = sample_prep, modification = modification,
                                              sialic_derivatization = sialic_derivatization) + (mass_tag or 0)
                          + multiplier * z * PROTON_MASS) / z if isinstance(c, dict) and z else np.nan for c, z in
                         zip(df_out['composition'], df_out['charge'])])
        ppm = (df_out.index.values - theo) / theo * 1e6
        # ppm is to the (de)protonated ion, so rows matched as adducts sit thousands of ppm off; they never pass and must not set the calibration either
        window = accurate_ms1_window(ppm[has_pred], df_out['annotation_score'].values[has_pred], ppm_thresh, floor = ms1_ppm_floor,
                                     groups = [f'{i} {c}' for i, c in zip(df_out['spec_id'].values[has_pred], df_out['composition'].values[has_pred])], prior = precursor_calibration)
        # The model's rows place the window only if most of those it was built from (within 5 ppm of its center, one per spectrum and composition) have
        # fragments backing them as much as a database structure needs: in a run of glycans the model does not know, its rows are compositions it
        # guessed at confidence 0.01-0.1 with nothing explained (permethylated sulfated O-glycans in negative mode: 2 of 7 backed), whose densest few
        # ppm moved by several ppm with single rows (-3.7 +- 3.7 ppm against the glycans' -0.8 to +1.4, cutting every glycan above 0 ppm). The precursor
        # calibration, from every precursor and model aside, is the window then, if its precursors pile up at all (3 robust SD below the 20 ppm they
        # were matched within: a pass for another reducing end matches by chance, 3 robust SD of 20-55 ppm)
        if window is not None and precursor_calibration is not None and precursor_calibration[1] < 20:
            near = has_pred & (np.abs(ppm - window[0]) <= 5)
            groups = {f'{i} {c}': s > cross_crumbs_thresh for i, c, s in sorted(zip(df_out['spec_id'].values[near], map(str, df_out['composition'].values[near]),
                                                                                   df_out['annotation_score'].values[near]), key = lambda x: x[2])}
            if 2 * sum(groups.values()) < len(groups):
                window = (precursor_calibration[0], max(precursor_calibration[1], ms1_ppm_floor))
        if window is not None:
            center, width = window
            predicted_specs = set(df_out['spec_id'][has_pred])
            # Orbitrap MS2 hold hundreds of fragments, so there a database structure needs 14 annotations; permethylated orbitrap DDA (GPST000403/548)
            # samples a real chromatographic peak repeatedly, so there it also needs 3 spectra (one-spectrum rows: 56 FP vs 5 TP in GPST000403), while with
            # dynamic exclusion most glycans get one or two (GPST000651, 2AB HILIC: 0.516 with 3 spectra, 0.589 with 2, 0.761 with 1)
            ok = (~has_pred & ~df_out['cross_class'].values & ~df_out['_vocab'].values & (np.abs(ppm - center) <= width) & (
                        df_out['annotation_score'].values > cross_crumbs_thresh) & (
                    (((df_out['num_spectra'].values >= 3) | (sample_prep not in ('permethylated', 'deuteropermethylated'))) & (df_out['annotation_score'].values >= 14)) if trap == 'orbitrap' else True)
                  & ~df_out['spec_id'].isin(predicted_specs).values & np.array(
                        [isinstance(g, str) for g in df_out['candidate_structure']]))
            # Below 6 residues, every topology of a composition is a candidate, and a chance annotation or two more made Man(b1-4)GlcNAc(b1-4)Man(b1-4)GlcNAc of a
            # chitobiose core with two Man: the most cited structure stays unless another one's annotation score is at least 4 higher (89 rows of known
            # glycans: right topology in 97% instead of 38%)
            scores, comps = df_out['annotation_score'].values, df_out['composition'].values
            for i in df_out.reset_index(drop = True)[ok].groupby('spec_id')['annotation_score'].idxmax().values if ok.any() else []:
                g, cited = df_out['candidate_structure'].iloc[i], common_structure_map.get(stringify_dict(plain_composition(comps[i])))
                own = [scores[j] for j in np.flatnonzero(((df_out['spec_id'] == df_out['spec_id'].iloc[i]) & (df_out['candidate_structure'] == cited)).values) if comps[j] == comps[i]]
                g = cited if own and scores[i] < max(own) + 4 else g
                df_out.iat[i, df_out.columns.get_loc('predictions')] = [(g, round(pred_thresh, 4))]
                df_out.iat[i, df_out.columns.get_loc('isomers')] = [(g, round(pred_thresh, 4))]
                database_rows.add(df_out.index[i])
    else:
        # The model knows few Neu5Gc glycans: in ion-trap runs it mostly has no structure of their composition in its top 25 and prefers the composition
        # with Hex + dHex instead (1 Da heavier, inside the precursor tolerance), so a spectrum without any model prediction whose candidate composition with
        # Neu5Gc, at a charge of at most 2, is backed up by more than 10 fragment annotations takes that composition's database structure. The same holds for
        # free glycans, as the model knows few of the large milk oligosaccharides, and for [M+3H]3+ and higher with at least 20 annotations whose fragments
        # pair up into B/C ions and their complements at that charge more often than at z = 2 (complementary_pairs), as the model rarely has a structure of
        # the composition of a large multiply sialylated N-glycan (GPST000237: 10 of its 12 trisialylated compositions); without the pairs it lost GPST000302
        # 0.030, GPST000487 0.028,  at 15 annotations GPST000237 0.515 instead of 0.530. Not for other compositions: there it filled O-glycans into
        # N runs and junk into O runs
        z3 = (df_out['charge'].values >= 3) & (df_out['annotation_score'].values >= 20) & np.array([
            c >= 3 and complementary_pairs(mz, peaks, int(c), 0.75 * mass_tolerance) > complementary_pairs(mz, peaks, 2, 0.75 * mass_tolerance)
            for mz, peaks, c in zip(df_out.index, df_out['peak_d'], df_out['charge'])], dtype = bool)
        # Positive-mode and sialic-derivatized runs lie outside the model's training data (underivatized spectra, mostly negative mode; it gets the plain
        # composition), so there a z <= 2 composition whose fragments clearly out-explain every other candidate composition of its spectrum (annotation score
        # of at least 20 and 1.5 times the next composition's) takes its database structure too: GPST000750 Deriv_A1-1_8 (PA, SALSA, LTQ) 6N-TRF(6) 1281.8
        # [M+2H]2+, 26 against 17. In negative-mode ion-trap runs the same rule filled more wrong large compositions than right ones. A MALDI spectrum is of one
        # singly charged precursor that somebody chose, and its few fragments seldom reach 20 annotations, so there 10 do (929 spectra of known glycans: 30% ->
        # 63% with their composition, 1-3% with another; with the precursor of another glycan of its project swapped in, 13% -> 28% of 340 got a structure)
        clear = np.zeros(len(df_out), dtype = bool)
        if mode == 'positive' or sialic_derivatization is not None:
            best = defaultdict(dict)
            for spec, c, score in zip(df_out['spec_id'].values, df_out['composition'].values, df_out['annotation_score'].values):
                if isinstance(c, dict):
                    best[spec][stringify_dict(c)] = max(best[spec].get(stringify_dict(c), 0), score)
            clear = np.array([isinstance(c, dict) and score >= (10 if loaded_file.attrs.get('maldi') else 20) and score == best[spec][stringify_dict(c)] and score >= 1.5 * max(
                [v for k, v in best[spec].items() if k != stringify_dict(c)], default = 0) for spec, c, score in zip(
                df_out['spec_id'].values, df_out['composition'].values, df_out['annotation_score'].values)], dtype = bool)
        # (in a run of several classes only for the free glycans' structures: in whole-glycome runs it gave every N- and O-glycan composition without a model
        # structure its database structure)
        free = set(df_use.loc[df_use['glycan_type'] == 'free', 'glycan']) if len(classes) > 1 and 'glycan_type' in df_use.columns else set()
        # The spectrum's row choice below passes over a multiply charged row whose structure lies ppm_thresh or more off the precursor for a rival within
        # it, so such a row takes the spectrum's database structure only if no rival within it qualifies: at z = 3 a Neu5Ac and two dHex lie 0.34 m/z
        # apart and the one further off often explains a fragment more by chance, which left the peak without any structure (with no rival, a merged
        # centroid reading half a spacing high still keeps it, which finalise_predictions allows fragment-backed rows)
        theo = [mass_check(mz, g, modification = modification, mass_tag = mass_tag, mode = mode, sample_prep = sample_prep, mass_tolerance = mass_tolerance,
                           sialic_derivatization = sialic_derivatization) if isinstance(g, str) and z > 1 else None
                for mz, g, z in zip(df_out.index, df_out['candidate_structure'], df_out['charge'])]
        reachable = np.array([t is None or bool(t) and abs(t[0] - mz) / t[0] * 1e6 < ppm_thresh for t, mz in zip(theo, df_out.index)], dtype = bool)
        # ... and a row whose ion lies further above the precursor than the run's floor (see above) comes after every other, also after rows off by ppm_thresh:
        # finalise_predictions keeps a fragment-backed row whose merged centroid reads high, never one below the floor
        fits = np.array([floor is None or not t or mz - t[0] >= floor for t, mz in zip(theo, df_out.index)], dtype = bool)
        # A multiply charged row without a model structure whose composition is the 1.02 Da lighter isobar (a Neu5Ac for two dHex) of a row of its spectrum
        # with one that lies further above the precursor than the floor takes its database structure, if no row of the spectrum with a model structure fits
        # and its fragments explain at least as much as the heavier one's: the precursor tells the pair apart (0.51 m/z at z = 2, 0.34 at z = 3) where the
        # model knows only the heavier one, unless the heavier one's fragments lead, as when the precursor was read one isotope spacing low. Not a Neu5Gc for
        # a Hex and a dHex: such rows took more spectra of glycans without Neu5Gc (also in runs of cells that hardly sialylate) than of Neu5Gc glycans
        low = has_pred & (df_out['charge'].values > 1) & np.array([floor is not None and isinstance(c, dict) and mz - (composition_to_mass(
            c, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) + (mass_tag or 0) + multiplier * z * PROTON_MASS) / z < floor
                                                                for mz, c, z in zip(df_out.index, df_out['composition'], df_out['charge'])], dtype = bool)
        heavy = defaultdict(float)
        for spec, c, score in zip(df_out['spec_id'].values[low], df_out['composition'].values[low], df_out['annotation_score'].values[low]):
            heavy[spec, stringify_dict(c)] = max(heavy[spec, stringify_dict(c)], score)
        light = np.array([isinstance(c, dict) and c.get('Neu5Ac', 0) > 0 and score >= heavy.get((spec, stringify_dict({k: v for k, v in dict(
            c, Neu5Ac = c['Neu5Ac'] - 1, dHex = c.get('dHex', 0) + 2).items() if v})), np.inf) for spec, c, score in zip(df_out['spec_id'].values, df_out['composition'].values,
                                                                                                    df_out['annotation_score'].values)], dtype = bool)
        light &= (df_out['charge'].values > 1) & fits & reachable & ~df_out['spec_id'].isin(set(df_out['spec_id'][has_pred & ~low])).values
        ok = (~has_pred & ~df_out['cross_class'].values & ~df_out['_vocab'].values & np.array([isinstance(g, str) for g in df_out['candidate_structure']], dtype = bool) & (light | (
            (df_out['annotation_score'].values >= 10) & ((df_out['charge'].values <= 2) | z3) & ~df_out['spec_id'].isin(set(df_out['spec_id'][has_pred])).values
            & (np.array([isinstance(c, dict) and ('Neu5Gc' in c or ('free' in classes and (len(classes) == 1 or g in free))) for c, g in zip(
                df_out['composition'], df_out['candidate_structure'])], dtype = bool) | z3 | clear))))
        picks = df_out.reset_index(drop = True).assign(_fit = fits, _reach = reachable)[ok.astype(bool)].sort_values(['_fit', '_reach', 'annotation_score'], ascending = False).groupby('spec_id').head(1)
        # In a TOF/TOF spectrum, the structure of that composition whose fragments explain most of the intensity, then the most fragments, then the most cited:
        # it had the right topology in 61% of 446 spectra of known glycans, the most cited one in 46%
        best_backed = {}
        if loaded_file.attrs.get('maldi') and len(picks):
            by_comp = df_use.groupby('comp_str')['glycan']
            rivals = [(i, g) for i, c in zip(picks.index.values, picks['composition']) if (key := stringify_dict(plain_composition(c))) in by_comp.groups
                      for g in dict.fromkeys(fit_sialic_linkages(x, c) for x in by_comp.get_group(key)) if g]
            scored = df_out.iloc[[i for i, _ in rivals]].assign(candidate_structure = [g if sialic_derivatization is None else fit_sialic_linkages(g, picks.at[i, 'composition'], scoring = True)
                                                                                       for i, g in rivals], _row = [i for i, _ in rivals], _shown = [g for _, g in rivals])
            if len(scored):
                scored = assign_annotation_scores_pooled(scored.reset_index(), multiplier, mass_tag, mass_tolerance, modification = modification, sample_prep = sample_prep,
                                                         sialic_derivatization = sialic_derivatization, n_jobs = n_jobs, fragment_tolerance = annotation_tolerance[0],
                                                         fragment_ppm = annotation_tolerance[1], deisotoped = condensed.setdefault('deisotoped', {}))
                scored = scored.assign(annotated_share = scored['annotated_share'].round(3)).sort_values(['annotated_share', 'annotated'], ascending = False, kind = 'stable')
                best_backed = dict(scored.groupby('_row')['_shown'].first())
        for i in picks.index.values:
            g = best_backed.get(i, df_out['candidate_structure'].iloc[i])
            df_out.iat[i, df_out.columns.get_loc('predictions')] = [(g, round(pred_thresh, 4))]
            df_out.iat[i, df_out.columns.get_loc('isomers')] = [(g, round(pred_thresh, 4))]
            database_rows.add(df_out.index[i])
    if listed:
        # A structure of the user's glycan database that the model does not name (it names only structures it was trained on, and with the database alone
        # only those of it) is its spectrum's if its fragments back it as much as a database structure needs above, within the run's accurate-MS1 window or
        # fitting the precursor as above, and no candidate of the spectrum has a model structure; of several, the best backed
        named = np.array([bool(p) for p in df_out['predictions']], dtype = bool)
        ok = ~named & np.array([isinstance(g, str) and g in listed for g in df_out['candidate_structure']], dtype = bool) & (
            df_out['annotation_score'].values > cross_crumbs_thresh) & ((df_out['annotation_score'].values >= 14) if trap == 'orbitrap' else True) & ~df_out[
            'spec_id'].isin(set(df_out['spec_id'][named])).values
        if accurate_ms1 and window is not None:
            ok &= np.abs(ppm - window[0]) <= window[1]
        elif not accurate_ms1:
            ok &= fits & reachable
        for i in df_out.reset_index(drop = True)[ok].groupby('spec_id')['annotation_score'].idxmax().values if ok.any() else []:
            g = df_out['candidate_structure'].iloc[i]
            df_out.iat[i, df_out.columns.get_loc('predictions')] = [(g, round(pred_thresh, 4))]
            df_out.iat[i, df_out.columns.get_loc('isomers')] = [(g, round(pred_thresh, 4))]
            database_rows.add(df_out.index[i])
    df_out['charge'] = [c * multiplier for c in df_out['charge']]
    df_out['RT'] = df_out['RT'].round(2)
    # Extract & sort the top frag_num fragments by intensity
    df_out['top_fragments'] = [
        [round(float(frag[0]), 4) for frag in ranked_peaks(peak_d, frag_num)]
        for peak_d in df_out['peak_d']
    ]
    # Fragment evidence overrules the model's top isomer only when it is decisive: an isomer (down to a tenth of pred_thresh, of any class) that explains at
    # least two of the 20 most intense peaks by a single glycosidic cleavage which the top isomer cannot explain at all, beyond any such peaks of the top
    # isomer; before domain_filter, which vets the new order (supporting_ions without reference glycans only compares the candidates, not every
    # placement of each residue), and only for rows that can pass crumbs_thresh
    rows = [(preds, [g for g in isomers if g[0] != preds[0][0]] if preds and score > crumbs_thresh and isinstance(peaks, dict) else [], peaks, charge)
            for preds, isomers, peaks, charge, score in zip(df_out['predictions'], df_out['isomers'], df_out['peak_d'], df_out['charge'], df_out['annotation_score'])]
    # Accurate fragment masses (orbitrap, TOF) resolve isotope envelopes, whose 13C peaks would otherwise pass for fragments one isotope spacing heavier
    supports = iter(run_jobs([(supporting_ions, (preds[0][0], deisotope_ms2(peaks, int(abs(charge)), 0.02) if trap in ('orbitrap', 'other') else peaks),
                               dict(charge = int(charge), candidates = [g[0] for g in others], mass_tag = crumbs_mass_dict.get((modification, sample_prep), 0) + (mass_tag or 0),
                                    sample_prep = sample_prep, reference_glycans = [], sialic_derivatization = sialic_derivatization))
                              for preds, others, peaks, charge in rows if others], n_jobs))
    reordered = []
    for preds, others, _, _ in rows:
        compared = {c['structure']: len(c['against']) - len(c['support']) for c in next(supports)['candidates']} if others else {}
        best = next((g for g in others if compared.get(g[0], 0) >= 2 and compared[g[0]] == max(compared.values())), None)
        reordered.append([(best[0], round(best[1], 4))] + [g for g in preds if g[0] != best[0]][:4] if best else preds)
    df_out['predictions'] = reordered
    # Core or antenna Fuc of a reduced N-glycan in negative mode: losing the reducing-end GlcNAc-ol (B(R-1), at any charge up to the precursor's) takes a core Fuc
    # along and leaves an antenna Fuc on the ion. Either isomer explains both ions by up to two cleavages, so the override above cannot tell them apart. In ion-trap
    # CID of curated reduced N-glycans with one Fuc, B(R-1) less the Fuc at >= 10% of the base peak and at least twice B(R-1) with it came with a core Fuc in 1,246
    # GT rows and an antenna one in 4 (the converse does not hold), so there the row's best isomer with a core Fuc goes first
    if mode == 'negative' and modification == 'reduced' and sample_prep == 'underivatized' and sialic_derivatization is None:
        alditol = composition_to_mass({'HexNAc': 1}, sample_prep = sample_prep, modification = modification)
        for i, (preds, isomers, peaks, charge) in enumerate(zip(df_out['predictions'], df_out['isomers'], df_out['peak_d'], df_out['charge'])):
            top = preds[0][0] if preds else None
            if not isinstance(top, str) or top.count('Fuc') != 1 or not top.endswith('Man(b1-4)GlcNAc(b1-4)GlcNAc') or not isinstance(peaks, dict) or not peaks:
                continue
            core = next((g for g in isomers if g[0].endswith('Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc') and g[0].count('Fuc') == 1), None)
            if core is None:
                continue
            z, mzs, ints = int(abs(charge)), np.array(list(peaks), dtype = float), np.array(list(peaks.values()), dtype = float)
            b = composition_to_mass(glycan_to_composition(top), sample_prep = sample_prep, modification = modification) - alditol
            without, kept = [max(ints[np.abs(mzs - (b - fuc - q * PROTON_MASS) / q) <= (fragment_tolerance or 0.3)].max(initial = 0) for q in range(1, z + 1)) / (ints.max() or 1)
                             for fuc in (mass_dict['dHex'], 0)]
            if without >= 0.1 and without >= 2 * kept:
                df_out.iat[i, df_out.columns.get_loc('predictions')] = [(core[0], round(core[1], 4))] + [g for g in preds if g[0] != core[0]][:4]
    # The model's readings that the annotation gate backs: a glycan present mostly as its glycosylaminitol has few spectra at its alditol's mass, whose readings can
    # leave below although its glycosylaminitol spectra carry its signal
    gated_readings = [p[0] for p, s in zip(df_out['predictions'], df_out['annotation_score']) if p and s > crumbs_thresh]
    # Filter out wrong predictions via diagnostic ions etc.
    df_out = domain_filter(df_out, glycan_class, mode = mode, filter_out = filter_out, sample_prep = sample_prep,
                           mass_tag = mass_tag, max_charge = max_charge,
                           modification = modification, mass_tolerance = mass_tolerance,
                           df_use = known_use, sialic_derivatization = sialic_derivatization, trust_header_charge = accurate_ms1,
                           fragment_tolerance = fragment_tolerance, fragment_ppm = fragment_ppm).reset_index()
    # A spectrum's row is the one with the best fragment evidence, unless its top structure is at least ppm_thresh off the precursor where
    # finalise_predictions cuts by ppm alone (multiply charged rows, or accurate survey scans), so it could never be reported, while another composition of
    # the spectrum has a prediction: at z = 2, Neu5Ac and two dHex (or Neu5Gc and Hex + dHex) lie 0.51 m/z apart, so with an ion-trap precursor both are
    # candidates, and the one 0.4 m/z off often explains a few more fragments by chance
    theo = [mass_check(mz, preds[0][0], modification = modification, mass_tag = mass_tag, mode = mode, sample_prep = sample_prep, mass_tolerance = mass_tolerance,
                       sialic_derivatization = sialic_derivatization) if preds and (accurate_ms1 or abs(charge) > 1) else None
            for mz, preds, charge in zip(df_out['m/z'], df_out['predictions'], df_out['charge'])]
    df_out['doomed'] = [t is not None and (not t or abs(t[0] - mz) / t[0] * 1e6 >= ppm_thresh) for t, mz in zip(theo, df_out['m/z'])]
    # With accurate survey scans the precursor tells a composition from the near-isobars the mass tolerance holds (three Hex for two HexNAc and a sulfate,
    # 0.04 Da; a Neu5Ac for two dHex, 1.02 Da): a composition without a structure whose (de)protonated ion lies outside twice the run's calibration window
    # (the width finalise_predictions keeps the run's most intense ions within) is no reading of the precursor, so it comes after every other row of its
    # spectrum, as the rows the run cannot report do. Its chance fragments had out-explained the composition the model named and emptied the spectrum
    # (high-mannose [M+2H]2+ read as Hex(n-3)HexNAc4S1 30 ppm off, Hex6HexNAc5Neu5Ac3dHex2 [M+3H]3+ as Hex6HexNAc5Neu5Ac4)
    if accurate_ms1 and window is not None:
        ion_mz = np.array([(composition_to_mass(c, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) + (mass_tag or 0)
                            + multiplier * abs(z) * PROTON_MASS) / abs(z) if isinstance(c, dict) and z else np.nan for c, z in zip(df_out['composition'], df_out['charge'])])
        ion_ppm = (df_out['m/z'].values.astype(float) - ion_mz) / ion_mz * 1e6
        df_out['doomed'] |= np.array([not p and not isinstance(a, str) for p, a in zip(df_out['predictions'], df_out['adduct'])], dtype = bool) & (
            np.abs(ion_ppm - window[0]) > 2 * np.maximum(window[1], 3000 / df_out['m/z'].values.astype(float)))
    # A multiply charged composition, with a model structure or without, whose ion lies further above the precursor than the run's floor (see above) comes
    # after every other row of its spectrum, also after rows off by ppm_thresh: finalise_predictions keeps a fragment-backed row whose merged centroid reads
    # high, never one below the floor (at z = 2 a sialylated glycan read 0.35 m/z high lost its spectrum to its two-dHex isobar 0.16 m/z under it)
    df_out['_below'] = np.array([floor is not None and abs(z) > 1 and isinstance(c, dict) and mz - (composition_to_mass(c, sample_prep = sample_prep, modification = modification,
                                 sialic_derivatization = sialic_derivatization) + (mass_tag or 0) + multiplier * abs(z) * PROTON_MASS) / abs(z) < floor
                                 for mz, c, z in zip(df_out['m/z'], df_out['composition'], df_out['charge'])], dtype = bool)
    # The same for a multiply charged composition without a model structure that joined a singly charged one for its doubly charged fragment pairs
    # (assign_candidate_structures)
    zabs = np.abs(df_out['charge'].values.astype(float))
    df_out['doomed'] |= (zabs >= 2) & np.array([not p for p in df_out['predictions']], dtype = bool) & pd.Series(zabs == 1).groupby(df_out['spec_id'].values).transform('max').values
    df_out['doomed'] |= df_out['_vocab'] & np.array([not p for p in df_out['predictions']], dtype = bool)
    # Of the rest, a composition with a model structure counts one annotation more (ties going to it too): an ion-trap precursor fits isobars 0.5 m/z apart at
    # z = 2, and chance annotations of the one without a structure won (Hex4HexNAc4S1 over Man7 779.27, Hex4HexNAc4Neu5Gc1dHex2 over A2G2S1F 1038.87 in GPST000054)
    df_out['_pred'] = np.array([bool(p) for p in df_out['predictions']], dtype = float)
    df_out['_rank'] = df_out['annotation_score'] + df_out['_pred']
    # Rows that tie on that are often one reading of the spectrum told apart only by the class the model was told (a run of several classes codes each
    # candidate by its database structure's class, and Hex-HexNAc-HexNAc fragments alike as core 3 or Man-chitobiose): the reading of the run's main class
    # (the class of the most spectra whose predicted rows are all of one class) takes the spectrum, not the database's row order. The model's confidence
    # cannot decide, as it is not comparable across class codes (O-coded small glycans came out surer, also in N and free-glycan runs)
    top_class = [next((c for c in classes if enforce_class(p[0][0], c)), None) if p else None for p in df_out['predictions']]
    spec_classes = defaultdict(set)
    for spec, c in zip(df_out['spec_id'].values, top_class):
        if c is not None:
            spec_classes[spec].add(c)
    votes = Counter(next(iter(x)) for x in spec_classes.values() if len(x) == 1)
    main_class = votes.most_common(1)[0][0] if len(classes) > 1 and votes else None
    df_out['_main'] = [float(c is not None and c == main_class) for c in top_class]
    # Neu5Ac + Hex and Neu5Gc + dHex are one formula, so a spectrum is a row of both compositions, and the one with more residue kinds explains more
    # fragments by chance. Of such a pair, the row whose sialic acid leaves the weaker specific ions (its B1 ion, less water, its LacNAc antenna as B and
    # C ion, also with the mannose below, and the precursor less that acid at its charge or one lower) ranks lower, if its rival's reach at least 5% of the
    # base peak and twice its own (an acid's own ions outweighed the other's at least 2.5-fold wherever the acid was known)
    df_out['_sia'] = 0
    if sample_prep == 'underivatized' and sialic_derivatization is None:
        keys = [stringify_dict(c) if isinstance(c, dict) else None for c in df_out['composition']]
        spec_keys = defaultdict(set)
        for spec, key in zip(df_out['spec_id'].values, keys):
            spec_keys[spec].add(key)
        sia_tol = fragment_tolerance if fragment_tolerance else mass_tolerance
        evidence, promoted = {}, set()
        for i, (spec, c, mz, z, peaks) in enumerate(zip(df_out['spec_id'].values, df_out['composition'].values, df_out['m/z'].values, df_out['charge'].values, df_out['peak_d'].values)):
            if not isinstance(c, dict) or not isinstance(peaks, dict) or not peaks:
                continue
            for own, other, swap in (('Neu5Ac', 'Neu5Gc', {'Neu5Ac': -1, 'Hex': -1, 'Neu5Gc': 1, 'dHex': 1}), ('Neu5Gc', 'Neu5Ac', {'Neu5Gc': -1, 'dHex': -1, 'Neu5Ac': 1, 'Hex': 1})):
                rival = {k: c.get(k, 0) + swap.get(k, 0) for k in set(c) | set(swap)}
                rival_key = stringify_dict({k: v for k, v in rival.items() if v})
                if min(rival.values()) < 0 or rival_key not in spec_keys[spec]:
                    continue
                z_abs, base = int(abs(z)), max(peaks.values())
                neutral = mz * z_abs - multiplier * z_abs * PROTON_MASS
                for acid in (own, other):
                    if (spec, z_abs, acid) not in evidence:
                        a = mass_dict[acid]
                        ions = [a + multiplier * PROTON_MASS + w for w in (0, -mass_dict['H2O'])] + [
                            a + mass_dict['Hex'] + mass_dict['HexNAc'] + multiplier * PROTON_MASS + w for w in (0, mass_dict['H2O'])] + [
                            a + 2 * mass_dict['Hex'] + mass_dict['HexNAc'] + mass_dict['H2O'] + multiplier * PROTON_MASS] + [
                            (neutral - a + multiplier * q * PROTON_MASS) / q for q in (z_abs, z_abs - 1) if q > 0]
                        evidence[spec, z_abs, acid] = max(y for t in ions for y in [0] + [y for m, y in peaks.items() if abs(m - t) < sia_tol]) / base
                if evidence[spec, z_abs, other] >= max(0.05, 2 * evidence[spec, z_abs, own]):
                    df_out.iat[i, df_out.columns.get_loc('_sia')] = 1
                    if df_out['predictions'].iloc[i]:
                        promoted.add((spec, rival_key))
        # A row promoted this way without a model structure takes its composition's database structure, as in the Neu5Gc fallback above, if the row it
        # outranks had one: the model often has a structure only for the wrong one of the pair, and the peak, reported before, would go unreported
        for i, (spec, key, preds, g) in enumerate(zip(df_out['spec_id'].values, keys, df_out['predictions'].values, df_out['candidate_structure'].values)):
            if (spec, key) in promoted and not preds and isinstance(g, str) and not df_out['_vocab'].iloc[i]:
                df_out.iat[i, df_out.columns.get_loc('predictions')] = [(g, round(pred_thresh, 4))]
                df_out.iat[i, df_out.columns.get_loc('isomers')] = [(g, round(pred_thresh, 4))]
                df_out.iat[i, df_out.columns.get_loc('_pred')] = 1.0
                database_rows.add(df_out['m/z'].iloc[i])
    # Without accurate survey scans a multiply charged spectrum fits both readings of a 1.02 Da isobar (two dHex for a Neu5Ac, Hex + dHex for a Neu5Gc:
    # 0.51 m/z apart at z = 2), an ion trap merges the ion's isotopes into one centroid that reads up to its envelope's centre, and chance fragments do not
    # tell the two apart: the light reading 0.3-0.45 m/z high was doomed by ppm above (finalise_predictions keeps a fragment-backed multiply charged row up to
    # its envelope's centre), and its heavy isobar took the spectrum (A2G2S2 [M-2H]2- 1111.80 as Hex5HexNAc4Neu5Ac1dHex2 at 13 annotations against 19). The
    # centre of the whole survey envelope tells them apart, as in finalise_predictions' isobar step, which sees only pairs of rows: relative to the run's
    # offset (the median offset of the 30 most intense other spectra's envelope centres from their readings' isotope patterns), an envelope within a third
    # of the way from one reading's pattern ranks the other reading of the spectrum after it, and a light reading it places is not doomed. Only where both
    # readings have a model structure
    df_out['_iso'] = 0
    if not accurate_ms1 and ms1 is not None and len(ms1[0]):
        isobar_deltas = ({'dHex': 2, 'Neu5Ac': -1}, {'Hex': 1, 'dHex': 1, 'Neu5Gc': -1})
        comps_i, zs_i, specs_i = df_out['composition'].values, np.abs(df_out['charge'].values.astype(float)).astype(int), df_out['spec_id'].values
        named_i = np.array([bool(p) and isinstance(c, dict) for p, c in zip(df_out['predictions'], comps_i)], dtype = bool)
        by_spec = defaultdict(list)
        for i in np.flatnonzero(named_i & (zs_i > 1)):
            by_spec[specs_i[i]].append(i)
        pairs = [(i, k) for rows in by_spec.values() for i in rows for k in rows if i != k and zs_i[i] == zs_i[k] and any(all(
                 comps_i[k].get(r, 0) - comps_i[i].get(r, 0) == d.get(r, 0) for r in set(comps_i[k]) | set(comps_i[i]) | set(d)) for d in isobar_deltas)]
        if pairs:

            def ion_mz(i):
                return (composition_to_mass(comps_i[i], sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) + (mass_tag or 0)
                        + multiplier * zs_i[i] * PROTON_MASS) / zs_i[i]

            def envelope_centre(mz, z, rt):
                # intensity-weighted mean m/z of the survey centroids from 0.45 / z below an ion to 5.5 / z above it, over 0.15 min around rt
                num, den = 0.0, 0.0
                for s in range(np.searchsorted(ms1[0], rt - 0.15), np.searchsorted(ms1[0], rt + 0.15, side = 'right')):
                    m, v = ms1[1][ms1[3][s]:ms1[3][s + 1]], ms1[2][ms1[3][s]:ms1[3][s + 1]]
                    a, b = np.searchsorted(m, mz - 0.45 / z), np.searchsorted(m, mz + 5.5 / z)
                    num, den = num + float(np.dot(m[a:b].astype(np.float64), v[a:b])), den + float(v[a:b].sum())
                return num / den if den > 0 else np.nan

            def pattern_centre(comp, mz, z, ref):
                # mean m/z of a composition's isotope pattern (monoisotopic at mz) within the window envelope_centre sums around ref
                try:
                    dist = isotope_distribution(get_formula(comp, sample_prep = DEUTERATED_PREPS.get(sample_prep, sample_prep)), 12)
                except ValueError:
                    return np.nan
                pos = mz + ISOTOPE_SPACING / z * np.arange(len(dist))
                inside = (pos >= ref - 0.45 / z) & (pos <= ref + 5.5 / z)
                return float(np.dot(pos[inside], dist[inside]) / dist[inside].sum())

            # (each other spectrum's best-annotated named reading)
            refs = pd.DataFrame({'pos': np.flatnonzero(named_i & ~np.isin(specs_i, list({specs_i[i] for p in pairs for i in p})))})
            refs = refs.assign(spec = specs_i[refs['pos']], score = df_out['annotation_score'].values[refs['pos']], intensity = df_out['intensity'].values[refs['pos']])
            refs = refs.sort_values('score', ascending = False, kind = 'stable').drop_duplicates('spec').sort_values('intensity', ascending = False, kind = 'stable').head(30)
            offs = [c - e for c, e in ((envelope_centre(ion_mz(j), zs_i[j], df_out['RT'].iat[j]), pattern_centre(comps_i[j], ion_mz(j), zs_i[j], ion_mz(j))) for j in refs['pos'])
                    if np.isfinite(c) and np.isfinite(e)]
            off = float(np.median(offs)) if len(offs) >= 5 else 0.0
            iso, dm = df_out.columns.get_loc('_iso'), df_out.columns.get_loc('doomed')
            for i, k in pairs:
                light, heavy, z = ion_mz(i), ion_mz(k), zs_i[i]
                light_center, heavy_center = pattern_centre(comps_i[i], light, z, light), pattern_centre(comps_i[k], heavy, z, light)
                frac = (envelope_centre(light, z, df_out['RT'].iat[i]) - off - light_center) / (heavy_center - light_center)
                if frac <= 1 / 3:
                    df_out.iat[k, iso], df_out.iat[i, dm] = 1, False
                elif frac >= 2 / 3:
                    df_out.iat[i, iso] = 1
    # Of a composition's rows in a spectrum, the one a structure went to above (the model's, a rescue's, or a database structure) stands for the composition,
    # unless the choice below passes it over (doomed, below the floor, the wrong reading of an isobar pair): the others only scored the composition
    # (database_maps, each database structure of it, or the row the model-structure rescue gave the composition of another), and one of them explaining
    # more fragments took the spectrum without a structure (Hex7HexNAc4 [M-2H]2- 982.35, whose row with the model's structure explained 6 fragments and the
    # row of another of its database structures 15)
    keys = pd.Series([f'{s} {stringify_dict(c)}' if isinstance(c, dict) else '' for s, c in zip(df_out['spec_id'].values, df_out['composition'].values)])
    named = (df_out['_pred'].values > 0) & ~(df_out['doomed'].values.astype(bool) | df_out['_below'].values.astype(bool) | (df_out['_iso'].values > 0))
    df_out = df_out[(df_out['_pred'].values > 0) | ~keys.isin(set(keys[named])).values]
    df_out = df_out.sort_values(['spec_id', '_below', '_iso', 'doomed', '_sia', '_rank', '_pred', '_main'], ascending = [False, True, True, True, True, False, False, False]).groupby(
        'spec_id').first().drop(columns = ['_below', '_iso', 'doomed', '_sia', '_rank', '_pred', '_main', '_vocab'])
    # A sparse spectrum (at most 6 fragments, as an ion trap near its detection limit gives) can never pass crumbs_thresh, so it passes if at least two and 60%
    # of its fragments are annotated and the model is confident in its in-class top structure; a multiply charged one already if one fragment is annotated and
    # the model gives its top structure at least 0.75
    # The fragments a fixed-charge (sulfated or phosphorylated) row explains only as losses of its intact precursor count too, though not in the choice of
    # its spectrum's composition above: at most as many as its annotated cleavages and, as for a sparse spectrum, only if the model is confident in its
    # top structure, since losses confirm a glycan of the precursor's mass but do not identify one (junk spectra and tails near a sulfated composition's
    # mass passed on chance losses, at every RT)
    sparse = (df_out['fragments'] <= 6) & ~df_out['cross_class']
    top_conf = np.array([p[0][1] if p else 0 for p in df_out['predictions']])
    thresh = np.where(df_out['cross_class'], cross_crumbs_thresh, crumbs_thresh)
    annotated = df_out['annotated'] + np.minimum(df_out['losses'], df_out['annotated'])
    passes = (df_out['annotation_score'] > thresh) | (
        (df_out['annotation_score'] + np.minimum(df_out['losses'], df_out['annotation_score']) > thresh) & (top_conf >= 0.5)) | (
        sparse & (annotated >= np.maximum(2, 0.6 * df_out['fragments'])) & (top_conf >= 0.5)) | (
        sparse & (np.abs(df_out['charge']) > 1) & (annotated >= 1) & (top_conf >= 0.75))
    # A composition of two residues (sulfated and phosphorylated ones fragment charge-remotely and have their own rule) gives at most B1, C1, Y1 and Z1, so it
    # passes if its most intense fragment and 70% of its fragment intensity are annotated, the model is confident, and it is the strongest appearance of its
    # composition: repeats of a small glycan at other RTs (column bleed of an abundant one, re-triggered for many minutes) are weaker than its own peak
    comp_keys = [str(sorted(c.items())) for c in df_out['composition']]
    strongest = df_out['rel_abundance'] >= df_out['rel_abundance'].where(df_out['annotated'] >= 2).groupby(comp_keys).transform('max').fillna(np.inf)
    passes = passes | (np.array([sum(c.values()) <= 2 and not {'S', 'P'} & set(c) for c in df_out['composition']]) & ~df_out['cross_class'] &
                       (df_out['annotated'] >= 2) & (df_out['annotated_share'] >= 0.7) & (top_conf >= 0.5) & strongest)
    # One chromatographic peak is one glycan: when a cluster's fragments fail crumbs_thresh while a cluster at least ten times weaker at the same m/z,
    # whose spectra continue it (within 0.25 min), passes with the same top prediction, the tail's evidence counts for the peak, reported at its apex
    # (each row's candidates from the rows sorted by m/z, in row order: a mask over all rows for every passing row was quadratic)
    tails, passed = [], passes.to_numpy().copy()
    mz_vals, abund, preds, ranges = df_out['m/z'].to_numpy(), df_out['rel_abundance'].to_numpy(), df_out['predictions'].to_numpy(), df_out['rt_range'].to_numpy()
    mz_order = np.argsort(mz_vals, kind = 'stable')
    mz_sorted = mz_vals[mz_order]
    for i in np.flatnonzero(passed & np.array([bool(p) for p in preds], dtype = bool)):
        near = np.sort(mz_order[np.searchsorted(mz_sorted, mz_vals[i] - mass_tolerance - 1e-6):np.searchsorted(mz_sorted, mz_vals[i] + mass_tolerance + 1e-6, side = 'right')])
        near = near[~passed[near] & (np.abs(mz_vals[near] - mz_vals[i]) <= mass_tolerance) & (abund[near] >= 10 * abund[i])]
        near = near[[bool(preds[j]) and preds[j][0][0] == preds[i][0][0] and max(ranges[j][0] - ranges[i][1], ranges[i][0] - ranges[j][1]) <= 0.25 for j in near]]
        if len(near):
            a = df_out.index[near[np.argmax(abund[near])]]
            df_out.at[a, 'annotation_score'] = df_out['annotation_score'].iat[i]
            df_out.at[a, 'num_spectra'] += df_out['num_spectra'].iat[i]
            df_out.at[a, 'member_scans'] = df_out.at[a, 'member_scans'] + df_out['member_scans'].iat[i]
            passes[a] = True
            passed[df_out.index == a] = True
            tails.append(df_out.index[i])
    df_out = df_out[passes].drop(tails).drop(columns = ['candidate_structure']).set_index('m/z')
    if 'ms3' in df_out.columns:
        # MS3 spectra resolve isomers whose MS2 fragments look alike: an isomer explaining a row's MS3 spectra with more fragments of the fragment
        # they isolated (scored as in assign_annotation_scores_pooled) moves up, isomers explaining them equally well keep the model's order
        reranked = []
        row_adducts = df_out['adduct'] if 'adduct' in df_out.columns else [None] * len(df_out)
        for preds, ms3, charge, comp, adduct in zip(df_out['predictions'], df_out['ms3'], df_out['charge'], df_out['composition'], row_adducts):
            pools = {}
            for p, x in ms3 if len(preds) > 1 else []:
                pools.setdefault(round(p), (p, []))[1].append([np.round(y, 1) for y in deisotope_ms2(x, int(abs(charge)), 0.05)][:15])
            # An adduct ion's fragments carry its metal, as assign_annotation_scores_pooled reads them (a sodiated row's MS3 explained nothing)
            tag = crumbs_mass_dict.get((modification, sample_prep), 0) + (mass_tag or 0)
            crumbs_kwargs = dict(simplify = False, charge = int(charge), disable_global_mods = not isinstance(adduct, str) or mode == 'negative', disable_X_cross_rings = True,
                                 disable_A_cross_rings = charge > 0 and ('non_reducing' if abs(tag) < 1e-6 else True), max_cleavages = 2, mass_tag = tag, sample_prep = sample_prep,
                                 sialic_derivatization = sialic_derivatization, metal_cations = precursor_metals([adduct] if isinstance(adduct, str) else []))
            scores = [0] * len(preds)
            for i, (g, _) in enumerate(preds):
                g = g if sialic_derivatization is None else fit_sialic_linkages(g, comp, scoring = True)
                for p, ms3_spectra in pools.values() if g else []:
                    cc_out = CandyCrumbs(g, {m for masses in ms3_spectra for m in masses}, mass_tolerance, ms3_precursor = p, **crumbs_kwargs)
                    # Judged on the cleavages made in MS3, as assign_annotation_scores_pooled judges them: the isolated fragment's least-cleaved readings,
                    # which its MS3 annotations inherit, are taken out first
                    parent = next(iter(CandyCrumbs(g, [p], mass_tolerance, **crumbs_kwargs).values()))
                    parents = [set(a) for a in parent['Domon-Costello nomenclatures']] if parent else []
                    parents = [a for a in parents if sum(not is_metal_cut(x) for x in a) == min(sum(not is_metal_cut(x) for x in b) for b in parents)]
                    counts = {}
                    for k, v in cc_out.items():
                        counts[k] = 0
                        for ant in v['Domon-Costello nomenclatures'] if v else []:
                            ant = [a for a in ant if a not in max((b for b in parents if b <= set(ant)), key = len, default = set())]
                            prefs = [a.split('_')[0][-1] for a in ant if not is_metal_cut(a)]
                            counts[k] += bool(ant) and not (('A' in prefs or 'X' in prefs) and len(prefs) > 1) and not ('M' in prefs and len(prefs) > 2)
                    scores[i] += np.mean([sum(counts[m] for m in masses) for masses in ms3_spectra])
            reranked.append([preds[i] for i in sorted(range(len(preds)), key = lambda i: -scores[i])])
        df_out['predictions'] = reranked
    if lc == 'PGC' and len(df_out):
        # On PGC, a sialic acid linked a2-6 elutes before the same glycan with it linked a2-3. Rows whose top structures differ only in such linkages
        # (one family) and lie at least rt_diff apart therefore get structures from their isomers with a non-decreasing number of a2-3 linkages and, if
        # the family's isomers suffice, never the same structure twice (the model tends to name every peak of a family by its most common isomer).
        # The most likely such assignment wins; a row's reported structure counts as its most likely isomer (fragment evidence or MS3 may have put it first)
        sia_link = r'((?:Neu5Ac|Neu5Gc|Kdn)[^()]*\(a2-)([36])\)'
        sialylated = {g for isomers in df_out['isomers'] for g, _ in isomers if re.search(sia_link, g)}
        canon = {g: canonicalize_iupac(g) for g in sialylated}
        family = {g: canonicalize_iupac(re.sub(sia_link, r'\1?)', g)) for g in sialylated}
        n_a23 = {g: sum(m[1] == '3' for m in re.findall(sia_link, g)) for g in sialylated}
        top1 = [p[0][0] if p and p[0][0] in sialylated else None for p in df_out['predictions']]
        for fam in {family[g] for g in top1 if g}:
            rows = sorted([i for i, g in enumerate(top1) if g and family[g] == fam],
                          key = lambda i: df_out['RT'].iloc[i])
            cands = [[(top1[i], max([p for _, p in df_out['isomers'].iloc[i]], default = 1.0))] +
                     [(g, p) for g, p in df_out['isomers'].iloc[i] if family.get(g) == fam and g != top1[i]] for i in
                     rows]
            rts = [df_out['RT'].iloc[i] for i in rows]
            pairs = [(a, b) for a in range(len(rows)) for b in range(a + 1, len(rows)) if rts[b] - rts[a] >= rt_diff]
            if not pairs or np.prod([len(c) for c in cands], dtype = float) > 50000:
                continue
            best, best_score = None, (False, -np.inf)
            for combo in np.ndindex(*[len(c) for c in cands]):
                picked = [cands[k][c] for k, c in enumerate(combo)]
                if all(n_a23[picked[a][0]] <= n_a23[picked[b][0]] for a, b in pairs):
                    score = (all(canon[picked[a][0]] != canon[picked[b][0]] for a, b in pairs),
                             sum(np.log(max(p, 1e-6)) for _, p in picked))
                    if score > best_score:
                        best, best_score = picked, score
            for i, (g, p) in zip(rows, best or []):
                if g != top1[i]:
                    df_out.iat[i, df_out.columns.get_loc('predictions')] = [(g, round(p, 4))] + [x for x in df_out[
                        'predictions'].iloc[i] if x[0] != g][:4]
    if 'member_mzs' in df_out.columns:
        df_out = df_out.assign(member_readings = [tuple(m) if isinstance(m, list) else () for m in df_out['member_mzs']])
    if 'member_scans' in df_out.columns:
        df_out = df_out.assign(scans = [list(s) if isinstance(s, list) else [] for s in df_out['member_scans']])
    df_out = df_out[
        ['predictions', 'composition', 'num_spectra', 'charge', 'RT', 'peak_d', 'annotation_score', 'rel_abundance',
         'top_fragments', 'isomers'] + [c for c in ('ms3', 'precursor_charge', 'rt_range', 'member_readings', 'scans') if c in df_out.columns]]
    off_mass = set()
    if not df_out.empty:
        # Deduplicate identical predictions for different spectra
        df_out = deduplicate_predictions(df_out, mz_diff = mass_tolerance, rt_diff = rt_diff, mz_ppm = mz_ppm)
        # Positive-mode rows keep their clusters' RT span for finalise_predictions, which merges (de)protonated rows under one dominant adduct peak
        if _return_intermediate or mode == 'negative':
            df_out = df_out.drop(columns = ['rt_range'], errors = 'ignore')
        # A database structure of a composition that accurate survey scans and fragments confirm is weaker evidence than a model prediction
        df_out['evidence'] = ['composition' if mz in database_rows else 'strong' if preds else np.nan for mz, preds in zip(df_out.index, df_out['predictions'])]
        # Model predictions whose precursor misses their top structure by ppm_thresh or more where finalise_predictions cuts by ppm alone (the 'doomed'
        # rows above) are no glycans the run can report, so the reducing end check does not count them: a background ion at one m/z all through a run,
        # 0.3 m/z off an adduct of one composition under a wrong label, gave that label 10 such rows against 1 of the run's own glycans, and switching to
        # it lost every glycan of the run
        off_mass = {(mz, rt) for mz, rt, preds, charge, e in zip(df_out.index, df_out['RT'], df_out['predictions'], df_out['charge'], df_out['evidence']) if e == 'strong' and (
            accurate_ms1 or abs(charge) > 1) and (not (t := mass_check(mz, preds[0][0], modification = modification, mass_tag = mass_tag, mode = mode, sample_prep = sample_prep,
                                                                       mass_tolerance = mass_tolerance, sialic_derivatization = sialic_derivatization)) or abs(t[0] - mz) / t[0] * 1e6 >= ppm_thresh
                                                                       or (floor is not None and abs(charge) > 1 and mz - t[0] < floor))}
    if re_names and not df_out.empty:
        # A glycan of another reducing end is a side product of a glycan of the run, so the structures the run reports are looked for at each variant's mass
        # (re_offset) in every spectrum, with their best confidence. A spectrum is such a variant if fragments of one of them at that reducing end pass the
        # annotation gate and, where the spectrum has a row with a prediction, outscore it by more than 2 (any lead gave rows of real glycans to compositions
        # with more chance hits, e.g. 840.94 in GPST000169 12_N); the variant then replaces that row
        known = defaultdict(dict)
        for g, conf in [p[0] for p in df_out['predictions'] if p]:
            known[stringify_dict(get_comp(g))][g] = max(conf, known[stringify_dict(get_comp(g))].get(g, 0))
        gated = defaultdict(dict)
        for g, conf in gated_readings:
            if stringify_dict(get_comp(g)) not in known:
                gated[stringify_dict(get_comp(g))][g] = max(conf, gated[stringify_dict(get_comp(g))].get(g, 0))
        every = {**known, **gated}
        found = []
        for offset, name in re_names.items():
            cands = assign_candidate_structures(df_cond.copy(), df_use, common_structure_map, topo_struct_map, mass_tolerance, mode, (mass_tag or 0) + offset,
                                                modification = modification, max_charge = max_charge, sample_prep = sample_prep, cross_class = cross_class,
                                                ms1_ppm = 20 if accurate_ms1 else None, sialic_derivatization = sialic_derivatization, adducts = adducts)
            # with a sialic derivatization the candidates carry their sialic linkages (Neu5Ac_a2-6), the run's structures their plain composition
            cands['comp_str'] = [stringify_dict(plain_composition(c)) if isinstance(c, dict) else None for c in cands['composition']]
            pool = every if name in ('glycosylaminitol', 'free glycosylamine') else known
            cands = cands[cands['comp_str'].isin(list(pool))].drop_duplicates(['spec_id', 'comp_str'])
            if len(cands):
                cands = cands.assign(reported = [list(pool[c]) for c in cands['comp_str']], re_offset = offset, reducing_end = name).explode('reported').reset_index(drop = True)
                # scored with the sialic linkages the variant's precursor mass gives, reported as the run reports the structure
                cands['candidate_structure'] = cands['reported'] if sialic_derivatization is None else [
                    fit_sialic_linkages(g, c, scoring = True) for g, c in zip(cands['reported'], cands['composition'])]
                found.append(assign_annotation_scores_pooled(cands[cands['candidate_structure'].notna()].reset_index(drop = True), multiplier, mass_tag, mass_tolerance,
                                                             modification = modification, sample_prep = sample_prep, sialic_derivatization = sialic_derivatization,
                                                             n_jobs = n_jobs, fragment_tolerance = annotation_tolerance[0], fragment_ppm = annotation_tolerance[1],
                                                             deisotoped = condensed.setdefault('deisotoped', {})))
        df_var = pd.concat(found, ignore_index = True) if found else pd.DataFrame(columns = ['annotation_score'])
        df_var['conf'] = [every[c][g] for c, g in zip(df_var.get('comp_str', []), df_var.get('reported', []))]
        if len(df_var):
            sparse = (df_var['fragments'] <= 6) & (df_var['annotated'] >= np.maximum(2, 0.6 * df_var['fragments'])) & (df_var['conf'] >= 0.5)
            own = df_out[df_out['predictions'].str.len() > 0]
            own = own.groupby([np.round(own.index.values, 5), own['RT']])['annotation_score'].max()
            # A variant has to fit its precursor as a row of the run has to (the doomed rule below): with an ion-trap precursor, the unreduced form of a glycan with
            # two dHex in place of a Neu5Ac lies 0.5 m/z (z = 2) below the reduced sialylated glycan, so it matched that glycan's precursor 0.46 off, outscored it
            # by chance fragments and replaced it, and finalise_predictions then cut it by ppm (GPST000153 1038.87 [M-2H]2-, the run's main sialylated peak)
            theo = [mass_check(mz, g, modification = modification, mass_tag = (mass_tag or 0) + o, mode = mode, sample_prep = sample_prep,
                               mass_tolerance = mass_tolerance, sialic_derivatization = sialic_derivatization) if accurate_ms1 or abs(z) > 1 else None
                    for mz, g, z, o in zip(df_var['m/z'], df_var['candidate_structure'], df_var['charge'], df_var['re_offset'])]
            doomed = np.array([t is not None and (not t or abs(t[0] - mz) / t[0] * 1e6 >= ppm_thresh or (floor is not None and abs(z) > 1 and mz - t[0] < floor))
                               for t, mz, z in zip(theo, df_var['m/z'], df_var['charge'])], dtype = bool)
            # A glycosylamine lies 2.016 Da below its PA glycan, so an ion trap's precursor window also fits the glycosylamine of a composition about 1 Da heavier
            # (two dHex for a Neu5Ac) at a real PA glycan: in GPST000237 the 8 spectra of Hex7HexNAc6Neu5Ac3 1108.41 [M+3H]3+ went to a fucosylated
            # glycosylamine. One has to outscore every candidate of its spectrum at the run's own reducing end, whether the model named one or not. So does a
            # glycosylaminitol, 0.984 Da below its alditol, and the glycosylamine of a free glycan, 0.984 Da below it
            ga = np.isin(df_var['reducing_end'].values, ('glycosylamine', 'glycosylaminitol', 'free glycosylamine'))
            ga_ok = ~ga | (df_var['annotation_score'].values > df_var['spec_id'].map(own_best).fillna(-np.inf).values + 2) if own_best is not None else True
            if own_best is not None and len(df_var):
                # Its precursor has to lie nearer to it than to its glycan at the run's reducing end, which an ion trap's precursor window also fits (0.49 m/z
                # at z = 2 for a glycosylaminitol), as chance fragments otherwise decided. Without accurate survey scans, no candidate of the spectrum at the
                # run's reducing end may weigh the same within 0.1 Da either: the glycosylaminitol of a glycan with two dHex for a Neu5Ac lies 0.037 Da above
                # the alditol of the sialylated glycan, the run's main product, which fewer residue kinds left with fewer chance fragments

                def fit(mz, g, z, tag):
                    return min([abs(m - mz) for m in mass_check(mz, g, mode = mode, modification = modification, sample_prep = sample_prep, mass_tag = tag,
                                                                 mass_tolerance = mass_tolerance, permitted_charges = [abs(int(z))],
                                                                 sialic_derivatization = sialic_derivatization) or []], default = np.inf)

                ga_ok = ga_ok & np.array([not a or fit(mz, g, z, (mass_tag or 0) + o) < fit(mz, g, z, mass_tag) for a, mz, g, z, o in zip(
                    ga, df_var['m/z'], df_var['candidate_structure'], df_var['charge'], df_var['re_offset'])], dtype = bool)
                if mode == 'positive' and sialic_derivatization is None:
                    # The sialic acids of a free glycosylamine have to show an oxonium ion (their own, less water, or with the antenna's Hex-HexNAc) at 5% of the
                    # base peak or more, as in every spectrum of the sialylated free glycans and glycosylamines of four runs: [M+H+2Na]3+ ions, which are no
                    # candidate at the run's own reducing end, have the mass of glycosylamines with three Neu5Gc (Hex8HexNAc7dHex1 that of Hex6HexNAc5Neu5Gc3)
                    oxonium = {sia: [mass_dict[sia] + PROTON_MASS + a for a in (0, -mass_dict['H2O'], mass_dict['Hex'] + mass_dict['HexNAc'])] for sia in ('Neu5Ac', 'Neu5Gc')}
                    ga_ok = ga_ok & np.array([name != 'free glycosylamine' or all(any(
                        y >= 0.05 * max(peaks.values()) and any(abs(m - ion) < mass_tolerance / 2 for ion in oxonium[sia]) for m, y in peaks.items()) for sia in oxonium if sia in g)
                        for name, g, peaks in zip(df_var['reducing_end'], df_var['candidate_structure'], df_var['peak_d'])], dtype = bool)
            if own_masses is not None and len(df_var):
                var_masses = [composition_to_mass(c, sample_prep = sample_prep, modification = modification, sialic_derivatization = sialic_derivatization) + o
                              for c, o in zip(df_var['composition'], df_var['re_offset'])]
                # With accurate survey scans the reading has to lie nearer to the precursor than every such candidate, as both pass their 20 ppm window: the
                # glycosylaminitol of Hex5HexNAc4dHex3 lies 15 ppm above the alditol of Hex5HexNAc4Neu5Ac1dHex1 at z = 2, took its spectra by chance fragments
                # and, with no row of its composition to fold into, took the run's main sialylated glycan out of the table. So does every other side-product
                # reading: the unreduced Hex6HexNAc5dHex4Neu5Ac1 lies 0.02 Da from the alditol of Hex6HexNAc5Neu5Ac3, and a structure of it that the run
                # reported elsewhere (with four fucoses and a Neu5Ac, more chance fragments) took the spectra of the run's trisialylated glycan at three RTs
                observed = [mz * abs(z) + abs(z) * PROTON_MASS * (1 if mode == 'negative' else -1) for mz, z in zip(df_var['m/z'], df_var['charge'])]
                ga_ok = ga_ok & ~np.array([any(abs(m - q) <= abs(v - q) if accurate_ms1 else abs(m - v) < 0.1 for m in own_masses.get(s, [])) for s, v, q in zip(df_var['spec_id'], var_masses, observed)], dtype = bool)
            df_var = df_var[((df_var['annotation_score'] > crumbs_thresh) | sparse) & ~doomed & ga_ok & (df_var['annotation_score'] > np.array(
                [own.get(key, -np.inf) for key in zip(np.round(df_var['m/z'].values, 5), np.round(df_var['RT'].values, 2))]) + 2)]
        if len(df_var):
            df_var = df_var.sort_values(['annotation_score', 'conf'], ascending = False, kind = 'stable')
            # a spectrum's predictions are the structures of its best variant, by annotation score, then confidence
            preds = {spec: [(g, round(c, 4)) for g, c, o in zip(x['reported'], x['conf'], x['re_offset']) if o == x['re_offset'].iloc[0]][:5]
                     for spec, x in df_var.groupby('spec_id', sort = False)}
            df_var = df_var.drop_duplicates('spec_id')
            df_var = df_var.assign(predictions = [preds[k] for k in df_var['spec_id']], charge = df_var['charge'] * multiplier, RT = df_var['RT'].round(2),
                                   rel_abundance = df_var['intensity'], evidence = 'side product', scans = [list(s) if isinstance(s, list) else [] for s in df_var['member_scans']]
                                   if 'member_scans' in df_var.columns else [[] for _ in range(len(df_var))], top_fragments = [
                    [round(float(m), 4) for m, _ in ranked_peaks(p, frag_num)] for p in df_var['peak_d']]).set_index('m/z')
            df_var = domain_filter(df_var, glycan_class, mode = mode, filter_out = filter_out, sample_prep = sample_prep, mass_tag = mass_tag,
                                   max_charge = max_charge, modification = modification, mass_tolerance = mass_tolerance, df_use = known_use,
                                   sialic_derivatization = sialic_derivatization, trust_header_charge = accurate_ms1)
            df_var = df_var[df_var['predictions'].str.len() > 0][[c for c in df_out.columns if c in df_var.columns and c != 'rt_range'] + ['re_offset', 'reducing_end', 'rt_range']]
        if len(df_var):
            df_var = deduplicate_predictions(df_var, mz_diff = mass_tolerance, rt_diff = rt_diff).drop(columns = ['rt_range'])
            replaced = set(zip(np.round(df_var.index.values, 5), df_var['RT']))
            df_var.index = pd.Index(df_var.index.values - df_var['re_offset'].values / np.abs(df_var['charge'].values), name = df_out.index.name)
            df_out = pd.concat([df_out[[key not in replaced for key in zip(np.round(df_out.index.values, 5), df_out['RT'])]].assign(re_offset = 0.0), df_var])
        else:
            # A run without side products carries the columns too: wrap_inference_batch concatenates runs, which gave such a run NaN offsets (NaN m/z, and a ZeroDivisionError in the MS1 quantification)
            df_out = df_out.assign(re_offset = 0.0, reducing_end = None)
    if other_ends and not df_out.empty:
        # Every other reducing end of the run is a run of its own (its candidates, model predictions and fragment scores), whose rows are carried at the m/z of
        # the run's reducing end (re_offset), as side products are. A spectrum keeps the reducing end whose structure its fragments explain best, the run's own
        # on a tie: O-glycans released from Ser and from Thr differ by 14.016 Da (CH2), so one spectrum can fit a structure at either reducing end
        if 're_offset' not in df_out.columns:
            df_out = df_out.assign(re_offset = 0.0, reducing_end = None)
        label = modification_mass_dict.get(modification, 0) + (mass_tag or 0)
        for end in other_ends:
            df_end = wrap_inference(spectra_filepath, glycan_class, **{**run_args, 'modification': end, 'mass_tag': None, 'reducing_end_variants': {}},
                                    _return_intermediate = True, _loaded = loaded_spectra, _condensed = condensed)
            df_end.attrs.clear()
            df_end = df_end[df_end['predictions'].str.len() > 0]
            if df_end.empty:
                continue
            keys = list(zip(np.round(df_out.index.values + df_out['re_offset'].values / np.abs(df_out['charge'].values), 5), df_out['RT']))
            best = {}
            for key, score, preds in zip(keys, df_out['annotation_score'], df_out['predictions']):
                if preds:
                    best[key] = max(best.get(key, -np.inf), score)
            end_keys = list(zip(np.round(df_end.index.values, 5), df_end['RT']))
            df_end = df_end[[score > best.get(key, -np.inf) for key, score in zip(end_keys, df_end['annotation_score'])]]
            taken = set(zip(np.round(df_end.index.values, 5), df_end['RT']))
            offset = modification_mass_dict.get(end, 0) - label
            df_end = df_end.assign(re_offset = offset, reducing_end = end or 'free')[[c for c in df_out.columns if c in df_end.columns or c in ('re_offset', 'reducing_end')]]
            df_end.index = pd.Index(df_end.index.values - offset / np.abs(df_end['charge'].values), name = df_out.index.name)
            df_out = pd.concat([df_out[np.array([key not in taken for key in keys], dtype = bool)], df_end])
        # ... and the run's own rows name their reducing end as well
        own_end = modification or ('free' if not mass_tag else f'custom {mass_tag}')
        df_out['reducing_end'] = [own_end if o == 0 else e for o, e in zip(df_out['re_offset'], df_out['reducing_end'])]
    if not _return_intermediate:
        # A wrong reducing end shows in the run itself: few model predictions among its most intense clusters
        # (hexose chains do not count, see check_reducing_end)
        strong = df_out[(df_out['evidence'].values == 'strong') & np.array([k not in off_mass and not (isinstance(c, dict) and set(c) == {'Hex'} and c['Hex'] >= 3) for k, c in zip(
            zip(df_out.index, df_out['RT']), df_out['composition'])], dtype = bool)] if 'evidence' in df_out.columns else df_out.iloc[:0]
        comps = [tuple(sorted(c.items())) if isinstance(c, dict) else c for c in strong['composition']]
        top = [c for c, mz, rt in zip(comps, strong.index, strong['RT']) if np.any((np.abs(top_clusters['m/z'].values - mz) < mass_tolerance) & (
            np.abs(top_clusters['RT'].values - rt) < rt_diff))]
        # (reducing ends given side by side are the run's, not a guess)
        best = check_reducing_end(spectra_filepath, glycan_class, run_args, loaded_spectra, n_top = (len(top), len(set(top))), n_chosen = (len(comps), len(set(comps))),
                                  condensed = condensed) if not other_ends and not loaded_spectra.attrs.get('end_checked') else None
        if best is not None:
            # (the checks process the file without its survey scans, whose lack cost a run up to 40% of its rows, so the run is processed again with them)
            loaded_spectra.attrs['end_checked'] = True
            condensed.clear()
            return start_over(modification = best[0], mass_tag = best[1])
        # A wrong glycan_class shows in the run itself: about as many of its glycans get the top structure of another class (above extra_thresh, or the
        # likelier isomer) as of glycan_class. The file is then also processed as that class, which takes over if it finds at least 1.5x as many glycans of
        # its own class.
        # (rows of another reducing end repeat structures of the run's own rows, so they do not count, and neither do chains of three or more hexoses, which
        # tell no class: glucose oligomers are in preparations of every class, and their rungs read as free glycans switched a dilute N-glycan run to free glycans)
        tops = [p[0][0] for p in (df_out.loc[df_out['re_offset'] == 0, 'predictions'] if 're_offset' in df_out.columns else df_out['predictions']) if p and not (set(get_comp(p[0][0])) == {'Hex'} and get_comp(p[0][0])['Hex'] >= 3)]
        # Another class only counts structures no class of the run can hold: free and lipid glycans share every reducing end, and O and free share Gal and GlcNAc
        label, own = '+'.join(classes), sum(in_classes(g, classes) for g in tops)
        counts = {c: sum(enforce_class(g, c) and not in_classes(g, classes) for g in tops) for c in ['N', 'O', 'free'] if c not in classes}
        other = max(counts, key = counts.get, default = None)
        if other is not None and counts[other] >= max(5, own) and not only and not loaded_spectra.attrs.get('class_checked'):
            df_other = wrap_inference(spectra_filepath, other, **run_args, _return_intermediate = True, _loaded = loaded_spectra, _condensed = condensed)
            found = sum(bool(p) and enforce_class(p[0][0], other) and not (set(get_comp(p[0][0])) == {'Hex'} and get_comp(p[0][0])['Hex'] >= 3) for p in (
                df_other.loc[df_other['re_offset'] == 0, 'predictions'] if 're_offset' in df_other.columns else df_other['predictions']))
            print(f"WARNING: As {label} glycans, {os.path.basename(spectra_filepath)} gave {own} {label} structures and "
                  f"{counts[other]} {other} structures that no {label} glycan has; as {other} glycans, it gives {found} {other} structures. " + (
                      f"Overriding the glycan class to '{other}'." if found >= 1.5 * own else f"Keeping '{label}', but check the glycan class."))
            if found >= 1.5 * own:
                loaded_spectra.attrs['class_checked'] = True
                condensed.clear()
                return start_over(glycan_class = other)
            df_other.attrs.clear()
        # The clusters (with their binned spectra) are not needed any more, and MS1 quantification is next (an N or O run keeps them for its other-class passes)
        pairs = {'N': ['O', 'free'], 'O': ['N', 'free']}.get(classes[0], []) if len(classes) == 1 and not only else []
        if not pairs:
            condensed.clear()
    if _return_intermediate:
        df_out.attrs.update(ms1 = ms1, mode = mode, accurate_ms1 = accurate_ms1, df_use = df_use, accurate_ms2 = trap == 'orbitrap', ms1_ppm_floor = ms1_ppm_floor, mz_offset = loaded_file.attrs.get('mz_offset', 0.0),
                            ion_trap = trap in ('linear', 'amazon'), off_mass = off_mass, fragment_tolerance = (fragment_tolerance, fragment_ppm),
                            annotation_tolerance = (annotation_tolerance[0] or mass_tolerance, annotation_tolerance[1]),
                            late_window = (rt_cap, float(loaded_file['RT'].min()), float(loaded_file['RT'].max())) if len(loaded_file) else None,
                            precursor_calibration = precursor_calibration, run_center = pile_calibration[0] if pile_calibration is not None else None, activation = activation, maldi = maldi,
                            tof_tof = bool(loaded_file.attrs.get('maldi')))
        return df_out
    # The settings the run's checks overrode (ion mode and analyzer; start_over names the others), with the values the run was processed with, which the app
    # then annotates its spectra with and reports name
    overrides = {k: run_args[k] for k in ('max_charge', 'trap') if run_args[k] != given[k]}
    if df_out.empty:
        # MS2 spectra without a single glycan peak mostly mean settings that do not fit the run, which would otherwise end in an empty table without a word
        print(f"WARNING: none of the {len(loaded_file)} MS2 spectra of {os.path.basename(spectra_filepath)} in its RT range gave a glycan peak; check that the "
              f"settings fit the run (glycan class, reducing end, sample_prep, ion mode, ppm_thresh).")
        return without_glycan_peaks()
    df_out['top1_pred'] = [x[0][0] if x else np.nan for x in df_out.predictions]
    # Same augmentation and clean-up as every file in wrap_inference_batch; with the user's glycan database alone, the database search looks up its glycans
    if only and experimental and not mass_dic:
        mass_dic = make_mass_dic([g for g in glycans if allowed(g) == [g]], glycan_class, filter_out, pd.concat([df_use, known_use[[allowed(g) == [g] for g in known_use['glycan']]]]),
                                 sample_prep = sample_prep, sialic_derivatization = sialic_derivatization)
    # (the passes above for other settings leave their own calibration behind)
    RUN_CENTER.set(pile_calibration[0] if pile_calibration is not None else None)
    df_out = augment_predictions(df_out, pred_thresh, supplement, experimental, glycan_class, known_use if only else df_use, mode,
                                 modification, mass_tag, filter_out, mass_tolerance, mass_dic,
                                 sample_prep = sample_prep, max_charge = max_charge, glycans = glycans,
                                 sialic_derivatization = sialic_derivatization, trust_header_charge = accurate_ms1, accurate_ms2 = trap == 'orbitrap',
                                 fragment_tolerance = fragment_tolerance, fragment_ppm = fragment_ppm, allowed = allowed, ms1 = ms1 if accurate_ms1 else None,
                                 calibration = (pile_calibration[0], max(pile_calibration[1], ms1_ppm_floor)) if accurate_ms1 and pile_calibration is not None else None)
    if len(loaded_file):
        df_out.attrs['late_window'] = (rt_cap, float(loaded_file['RT'].min()), float(loaded_file['RT'].max()))
    df_out.attrs['precursor_calibration'], df_out.attrs['tof_tof'] = precursor_calibration, bool(loaded_file.attrs.get('maldi'))
    lone = mode == 'positive' and 'adduct' in df_out.columns and df_out['adduct'].apply(lambda a: isinstance(a, str)).any()
    df_out, spectra_out = finalise_predictions(df_out, get_missing, mode, modification, mass_tag,
                                               ppm_thresh, rt_diff, sample_prep = sample_prep,
                                               glycan_class = glycan_class, mass_tolerance = mass_tolerance, ms1 = ms1,
                                               accurate_ms1 = accurate_ms1, sialic_derivatization = sialic_derivatization, n_jobs = n_jobs,
                                               ms1_ppm_floor = ms1_ppm_floor, ion_trap = trap in ('linear', 'amazon'), xic_details = spectra, run_anion = run_anion, allowed = allowed)
    if df_out.attrs.get('run_anion') and not run_anion:
        print(f"{os.path.basename(spectra_filepath)}: neutral glycans ionize largely as {df_out.attrs['run_anion']} adducts ({df_out.attrs['anion_shares'][df_out.attrs['run_anion']]:.2f} of the signal of their own ions), whose ions count for their abundances.")
    report_main_adduct(os.path.basename(spectra_filepath), [df_out], lone)
    # The other of N and O (O-glycans in an N-glycan release, N-glycans in an O-glycan one), then free glycans (free oligosaccharides of milk or other body
    # fluids carried along by a glycan release): if >= 2 rows have a structure only that class has, the clusters without a row are processed again as glycans
    # of both classes, with only the compositions of that class (so the model only sees inputs that can add a row) and without the side-product search (none of
    # its rows were side products), and its rows of such a structure join the run. Whole runs of both classes worsened the own-class rows, and these rows added
    # to every run lost on files without the other class. Only free glycans have a Glc (or inositol) reducing end, as O shares Gal and GlcNAc with them. Hexose
    # chains neither tell free glycans nor join as such: glucose oligomers (hexose ladders from glycogen, starch or dextrins) are in preparations of every class,
    # and the model reads their short rungs as galacto-oligosaccharides (Gal(a1-4)Gal(b1-4)Glc for Hex3), so only structures with another residue count
    for pair in pairs:
        only_class = lambda g: isinstance(g, str) and enforce_class(g, pair) and not any(enforce_class(g, c) for c in ('N', 'O') if c != pair) and (
            pair != 'free' or set(glycan_to_composition(g)) != {'Hex'})
        if sum(only_class(g) for g in df_out['top1_pred']) >= 2:
            df_pair = wrap_inference(spectra_filepath, [classes[0], pair], **{**run_args, 'reducing_end_variants': {}}, _return_intermediate = True,
                                     _loaded = loaded_spectra, _condensed = condensed, _pair = (pair, list(zip(df_out.index.values, df_out['RT'].values))))
            # Its rows of a structure only the other class has, from >= 2 spectra, are augmented and finalized as any run's rows and join the run unless they are
            # another charge state of a row it reports (a confidence cut does not carry over from N+O runs: finalize sums the confidences of the rows it merges)
            only = lambda p: isinstance(p, list) and len(p) > 0 and only_class(p[0][0])
            use_pair = df_pair.attrs['df_use']
            df_pair = df_pair[[only(p) and n >= 2 for p, n in zip(df_pair['predictions'], df_pair['num_spectra'])]]
            df_pair.attrs.clear()
            if len(df_pair):
                df_pair = augment_predictions(df_pair.assign(top1_pred = [p[0][0] for p in df_pair['predictions']]), pred_thresh, supplement, experimental,
                                              [classes[0], pair], use_pair, mode, modification, mass_tag, filter_out, mass_tolerance, None, sample_prep = sample_prep,
                                              max_charge = max_charge, glycans = glycans, sialic_derivatization = sialic_derivatization,
                                              trust_header_charge = accurate_ms1, accurate_ms2 = trap == 'orbitrap', fragment_tolerance = fragment_tolerance,
                                              fragment_ppm = fragment_ppm)
                if len(loaded_file):
                    df_pair.attrs['late_window'] = (rt_cap, float(loaded_file['RT'].min()), float(loaded_file['RT'].max()))
                df_pair.attrs['precursor_calibration'], df_pair.attrs['tof_tof'] = precursor_calibration, bool(loaded_file.attrs.get('maldi'))
                df_pair, spectra_pair = finalise_predictions(df_pair, False, mode, modification, mass_tag, ppm_thresh, rt_diff, sample_prep = sample_prep,
                                                             glycan_class = glycan_class, mass_tolerance = mass_tolerance, ms1 = ms1, accurate_ms1 = accurate_ms1,
                                                             sialic_derivatization = sialic_derivatization, n_jobs = n_jobs, ms1_ppm_floor = ms1_ppm_floor,
                                                             ion_trap = trap in ('linear', 'amazon'), xic_details = spectra, run_anion = df_out.attrs.get('run_anion') or False, allowed = allowed)
                neutral = lambda mz, z: np.abs(z) * mz - (np.abs(z) - 1) * multiplier * PROTON_MASS
                own_n, own_rt = neutral(df_out.index.values, df_out['charge'].values), df_out['RT'].values
                # With accurate survey scans, the few rows of the other class cannot show the run's calibration, so finalize judged them at ppm_thresh
                # (an O-glycan 143 ppm off joined an orbitrap-MS1 N-glycan run four times): they stay within the largest error of the run's own rows
                own_ppm = np.nanmax(df_out['ppm_error'].values.astype(float)) if accurate_ms1 and df_out['ppm_error'].notna().any() else np.inf
                keep = [only(p) and not ((np.abs(own_n - neutral(mz, z)) < mass_tolerance) & (np.abs(own_rt - rt) < rt_diff)).any() and not e > own_ppm
                        for p, mz, z, rt, e in zip(df_pair['predictions'], df_pair.index.values, df_pair['charge'].values, df_pair['RT'].values, df_pair['ppm_error'].values)]
                df_pair, spectra_pair = df_pair[keep], [x for x, k in zip(spectra_pair, keep) if k]
                if len(df_pair):
                    print(f"{os.path.basename(spectra_filepath)} also holds {pair}-glycans: {len(df_pair)} {pair}-glycan peak(s) added to its {classes[0]}-glycans.")
                    # (the run's attrs, such as its MS1 calibration, stay those of its own rows)
                    attrs, df_pair.attrs = df_out.attrs, {}
                    df_out, spectra_out = pd.concat([df_out, df_pair]), spectra_out + spectra_pair
                    df_out.attrs = attrs
    if pairs:
        condensed.clear()
    # Glycans of the user's transition list that the run does not report, from its survey scans, on the scale of its rows
    if transitions:
        if ms1 is None or not len(ms1[0]) or 'rel_abundance' not in df_out.columns:
            print(f"WARNING: {os.path.basename(spectra_filepath)} has no {'retention times' if maldi else 'survey scans'}, so its transition list cannot be quantified"
                  f"{'; give its glycans as glycan_database instead' if maldi else ''}.")
        else:
            df_transitions, reported, missed = quantify_transitions(df_out, transitions, ms1, mode, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep,
                                                                    mass_tolerance = mass_tolerance, mz_calibration = df_out.attrs.get('ms1_calibration'), accurate_ms1 = accurate_ms1,
                                                                    sialic_derivatization = sialic_derivatization, max_charge = abs(max_charge),
                                                                    run_anion = df_out.attrs.get('run_anion') or run_anion, xic = spectra)
            print(f"{os.path.basename(spectra_filepath)}: of {len(transitions)} transitions, {len(df_transitions)} quantified from the survey scans, {len(reported)} reported by "
                  f"spectra" + (f"; no peak within its window: {', '.join(missed[:10])}{', ...' if len(missed) > 10 else ''}" if missed else '') + '.')
            if len(df_transitions):
                attrs, rows = df_out.attrs, df_transitions[[c for c in df_transitions.columns if c in df_out.columns]]
                # (a run without glycan peaks of its own is its transition rows, with the empty columns it had)
                df_out = rows.reindex(columns = df_out.columns).astype({c: df_out[c].dtype for c in df_out.columns if c not in rows.columns}) if df_out.empty else pd.concat([df_out, rows])
                spectra_out = spectra_out + [None] * len(df_transitions)
                df_out.attrs = attrs
    if 'rel_abundance' in df_out.columns:
        glycans = ~in_source_rows(df_out, accurate_ms1 and ms1 is not None and len(ms1[0]) > 0)
        # (beside it the absolute abundance, the MS1 peak area or precursor intensity it is a percentage of)
        df_out.insert(df_out.columns.get_loc('rel_abundance'), 'abundance', df_out['rel_abundance'].values)
        df_out['rel_abundance'] = df_out['rel_abundance'] / df_out['rel_abundance'][glycans if glycans.any() else ~glycans].sum() * 100
    if maldi:
        df_out, = add_maldi_abundances([df_out], [maldi], [source], *maldi_comps, mode = mode, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep,
                                       sialic_derivatization = sialic_derivatization, adducts = adducts, n_jobs = n_jobs)
        spectra_out = spectra_out + [None] * (len(df_out) - len(spectra_out))
    if plot_glycans:
        from glycowork.motif.draw import plot_glycans_excel
        plot_glycans_excel(df_out.drop(columns = ['ms3'], errors = 'ignore').reset_index(),
                           os.path.splitext(spectra_filepath)[0] + '_output.xlsx', glycan_col_num = 'top1_pred')
    # the run's fragmentation (its most frequent activation, None where the file names none) and fragment tolerance (Da, and ppm where relative), with
    # which the app annotates its spectra and reports name them
    df_out.attrs['activation'], df_out.attrs['fragment_tolerance'] = activation, (annotation_tolerance[0] or mass_tolerance, annotation_tolerance[1])
    df_out.attrs['overrides'] = overrides
    # ... and the offset (ppm) taken out of an uncalibrated run's m/z, which its survey scans have when its file is read again (fill_transitions, glycan_report)
    df_out.attrs['mz_offset'] = loaded_file.attrs.get('mz_offset', 0.0)
    # MS3 spectra are output like the MS2 spectra, only with spectra=True
    return (df_out, spectra_out) if spectra else df_out.drop(columns = ['ms3'], errors = 'ignore')


def concat_files(frames):
    # The row tables of several files as one: a column without any value in one file (precursor_charge of a file without instrument charges) would set
    # the dtype of the concatenation in future pandas; it takes the dtype that the files with values give it, which is what pandas does so far
    dtypes = {c: pd.concat([v[c] for v in frames if c in v.columns and v[c].notna().any()]).dtype for c in {c for v in frames for c in v.columns}
              if any(c in v.columns and v[c].notna().any() for v in frames)}
    return pd.concat([v.astype({c: np.float64 if dtypes[c].kind in 'iu' else object if dtypes[c].kind == 'b' else dtypes[c] for c in v.columns if c in dtypes and v[c].isna().all()}) for v in frames])


def wrap_inference_batch(spectra_filepath_list, glycan_class, intra_cat_thresh, top_n_isomers = 5, model = None,
                         glycans = glycans, bin_num = bin_num, max_charge = -3,
                         frag_num = 100, modification = 'reduced', mass_tag = None, lc = 'PGC',
                         trap = 'linear', rt_min = 0, rt_max = 0, rt_diff = 1.0, rt_max_default = 30.0,
                         pred_thresh = 0.01, temperature = temperature, spectra = False, get_missing = False,
                         extra_thresh = 0.2, crumbs_thresh = 3, ppm_thresh = 300,
                         filter_out = {'HexA'}, supplement = True,
                         experimental = True, mass_dic = None, sample_prep = 'underivatized',
                         taxonomy_level = 'Class', taxonomy_filter = 'Mammalia', df_use = None, glycan_database = None, database_mode = 'only', plot_glycans = False,
                         n_jobs = 1, sialic_derivatization = None, library_thresh = 0.9, reducing_end_variants = None, adducts = None, run_anion = None, transitions = None,
                         fragment_tolerance = None, fragment_ppm = None):
    """wrapper function to get & curate CandyCrunch predictions, then harmonize them across multiple files\n
   | Arguments:
   | :-
   | spectra_filepath_list (list): list of absolute filepaths ending in ".raw" (Thermo file or Waters folder), ".wiff" (SCIEX, with its .wiff.scan), ".d" (Bruker timsTOF, Q-TOF or ion trap, or Agilent MassHunter folder), ".mzML", ".mzXML", ".mzdata"/".mzdata.xml" (mzData), ".mgf", ".cc", or ".xlsx" pointing to files containing spectra
   | glycan_class (string or list): glycan class as string, options are "O", "N", "lipid", "free", or a list of the classes measured together in one
   |                               run (e.g., ["N", "O"]): candidate compositions and database structures then come from all of them, each candidate goes to
   |                               the model as a glycan of its own class, and only structures outside all of them need extra_thresh.
   |                               An "N" or "O" file with at least 2 rows of a structure only the other of the two has also looks for glycans of
   |                               that class among the peaks it did not report, as in wrap_inference
   | intra_cat_thresh (float): minutes the RT of a structure can differ from the mean of a group, after correcting each file's consistent RT drift against the file with the most predicted peaks (over peaks both files share; with enough of them as a function of RT and of the number of sialic acids and other charged residues)
   | top_n_isomers (int): number of isomer groups at each composition to retain per file (a group stays if it is among the top_n_isomers of any file); default:5
   | model (PyTorch or callable): trained CandyCrunch model, or any other structure predictor as a callable (see wrap_inference); with n_jobs > 1 it has to be picklable (a module-level function or class instance); default:None (the shipped model)
   | glycans (list): full list of glycans used for training CandyCrunch; don't change default without changing model
   | bin_num (int): number of bins for binning; don't change; default: 2048
   | max_charge (int): maximum signed charge to consider for composition matching etc.; default:-3
   | frag_num (int): how many top fragments to show in df_out per spectrum; default:100
   | modification (string): chemical modification of glycans; options are reduced/reduced_D/2AA/2AB/procainamide/PA/APTS/RFMS/InstantPC/aminoxyTMT/GirardP/benzyl/glycolate/lactate or 'custom', or a list of them for
   |                       glycans of several reducing ends in one run (e.g., ['glycolate', 'lactate'] for O-glycans released oxidatively from Ser and Thr),
   |                       the first being the run's own: the others are searched in runs of their own, a spectrum keeps the reducing end whose structure its
   |                       fragments explain best, and the rows name it in a column reducing_end; default:'reduced'
   | mass_tag (float): mass of custom reducing end tag that should be considered if relevant; default:None (accurate positive-mode MS2 spectra tell it where they
   |                   hold the Y ions of an unlisted label)
   | lc (string): type of liquid chromatography; options are 'PGC', 'C18', 'other', and 'infusion' (direct infusion without LC: every MS2 spectrum is one
   |              time point, the middle of the acquisition, each precursor's spectra one row, quantified by precursor intensities; rt_min and rt_max still
   |              select spectra by acquisition time, without the default skip of the first 2 min); spectra without retention times are processed so
   |              whatever lc says; default:'PGC'
   | trap (string): mass analyzer of the MS2 spectra (the survey scan analyzer is read from the file); options are 'linear', 'orbitrap', 'amazon', and 'other'; default:'linear'
   | rt_min (float): spectra before this retention time (in minutes) are ignored; default:0 (runs longer than 20 min then skip their first 2 min)
   | rt_max (float): spectra after this retention time (in minutes) are ignored; default:0 (all; in runs longer than 40 min, rows in the last 10% need a peak of their own over a low background)
   | rt_diff (float): maximum retention time difference (in minutes) to peak apex that can be grouped with that peak; default:1.0
   | rt_max_default (float): minimum maximum retention time to normalize to; default: 30.0
   | pred_thresh (float): minimum model probability of a structure among the isomers of its composition; default:0.01
   | temperature (float): the temperature factor used to calibrate logits; default:1.15
   | spectra (bool): whether to also output the actual spectra used for prediction; default:False
   | get_missing (bool): whether to also organize spectra without a matching prediction but a valid composition; default:False
   | extra_thresh (float): model probability from which to allow cross-class predictions (e.g., N-glycans in O-glycan samples); below it, they are only allowed if more likely than every in-class structure of that composition; default:0.2
   | crumbs_thresh (float): threshold for annotation score to keep predictions; 2 lower for files with orbitrap or timsTOF survey scans, whose accurate precursor mass already confirms the composition; default:3
   | ppm_thresh (float): ppm error threshold for filtering; default:300
   | fragment_tolerance (float): fragment mass tolerance in Da, in place of the MS2 analyzer's (orbitrap 0.02 Da within 15 ppm, TOF 0.05 Da, ion traps and
   |                             MALDI-TOF/TOF the precursor window of ppm_thresh); default:None
   | fragment_ppm (float): fragment mass tolerance in ppm, alone or on top of fragment_tolerance; default:None
   | filter_out (set): set of monosaccharide or modification types to filter out; Ac is always left out of permethylated and peracetylated samples; default:{'HexA'}
   | supplement (bool): whether to impute observed biosynthetic intermediaries from biosynthetic networks; default:True
   | experimental (bool): whether to impute missing predictions via database searches etc.; default:True
   | mass_dic (dict): dictionary of form mass : list of glycans; will be generated internally
   | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; files given as underivatized or permethylated whose first
   |                       file's accurate positive-mode MS2 spectra show the other (spectra_sample_prep) are processed as that; default:'underivatized'
   | taxonomy_level (string): taxonomy level to filter by; default:'Class'
   | taxonomy_filter (string): which taxonomy to pull glycans for; default:'Mammalia'
   | df_use (dataframe): sugarbase-like database of glycans with species associations etc.; default: use glycowork-stored df_glycan
   | glycan_database (string or list): the user's own glycan database, as in wrap_inference; default:None
   | database_mode (string): 'only' (glycan_database in place of glycowork's database) or 'add' (beside it), as in wrap_inference; default:'only'
   | plot_glycans (bool): whether to save a <file>_output.xlsx file per input file with SNFG images of all top1 predictions; default:False
   | n_jobs (int): number of files to process in parallel (separate processes), and of processes for the supporting peaks of each file's rows; default:1
   | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization of the samples, as in wrap_inference; default:None
   | library_thresh (float): MS2 cosine at which a peak without a structure takes the structure of a matching peak of another file (see below); None turns this off; default:0.9
   | reducing_end_variants (dict): other reducing ends that glycans of the samples may carry, as in wrap_inference; default:None
   | adducts (string or list): ions that carry the charge of the samples' precursors in place of protons, as in wrap_inference; default:None
   | run_anion (string): the anion of the samples' mobile phase in negative mode, as in wrap_inference; default:None
   | transitions (string or list): a transition list of glycans known to be in the runs, as in wrap_inference: each file is searched for the ones it does not
   |                               report (after gap filling), and a glycan found joins the feature of its composition within intra_cat_thresh, else is a
   |                               feature of its own; default:None\n
   | Returns:
   | :-
   | Returns a tuple of (feature table with one row per composition of an isomer group (by its structure, or by its composition where no file names one and MS2 shows it in some file; a glycan that files report at different charge states is one row): top1_pred, consensus m/z, RT (on the clock of the file the others are aligned to, see intra_cat_thresh: the median of its rows' RTs with their file's drift added; the table's attrs['rt_reference'] names that file (None where no file was aligned) and attrs['rt_drift'] holds each aligned file's drift, a fit_rt_drift model for rt_drift; attrs['overrides'] holds the settings the checks overrode (modification, mass_tag, glycan_class, sample_prep, sialic_derivatization) with the values all files were processed with), charge, composition, GlyTouCan_ID, number of files with MS2 evidence, flag (what most of its files with MS2 evidence note it as: in-source fragment, peeling product, other class, glucose oligomer, joined by '; '; empty for most; group comparisons leave flagged features out), then per file its rel_abundance (num_spectra if no file has intensities) and evidence_<file> ('ms2', or 'ms1_only' where the file has only MS1 signal of it); dict of per-file dataframes with the confidence of each structure (none for MS1-only rows) and the evidence of each row ('ms2' or 'ms1_only'), or of (dataframe, spectra) tuples if spectra=True, with the columns xic and confidence_terms, and ms3 for files with MS3 spectra, as in wrap_inference); MALDI-TOF files give their glycans' abundances from their MS spectra, as in wrap_inference
   """
    if not spectra_filepath_list:
        raise ValueError('spectra_filepath_list holds no files')
    if isinstance(spectra_filepath_list, (str, os.PathLike)):
        spectra_filepath_list = [spectra_filepath_list]
    mode = "negative" if max_charge < 0 else "positive"
    mass_tolerance = ppm_thresh * MZ_REF / 1e6
    # Several reducing ends side by side go to each file's run as given (see wrap_inference); the batch's own steps take the first, the runs' own
    ends = list(modification) if isinstance(modification, (list, tuple)) else None
    modification = ends[0] if ends else modification
    modification = None if modification == 'custom' else modification
    classes = glycan_classes(glycan_class)
    glycan_class = classes[0] if len(classes) == 1 else classes
    sialic_derivatization = tuple(sialic_derivatization) if isinstance(sialic_derivatization, list) else sialic_derivatization
    filter_out = set(filter_out or ()) | ({'Ac'} if sample_prep != 'underivatized' else set())
    if database_mode not in ('only', 'add'):
        raise ValueError(f"database_mode {database_mode!r} is neither 'only' (glycan_database in place of glycowork's database) nor 'add' (beside it).")
    # A glycan database of the user's is read once and goes to every file's run as read
    glycan_database = read_glycan_database(glycan_database) if glycan_database is not None else None
    transitions = read_transition_list(transitions) if transitions is not None else None
    lc, trap, taxonomy_level = setting_values(lc, trap, taxonomy_level)
    only = glycan_database is not None and database_mode == 'only'
    allowed = listed_glycans(glycan_database)[2] if only else None
    print(f"Your chosen settings are: {'+'.join(classes)} glycans, {mode} ion mode, {'+'.join(e if e and e != 'custom' else ('unreduced' if not mass_tag else f'custom {mass_tag}') for e in ends or [modification])} glycans, {lc} LC, and {trap} mass analyzer. If any of that seems off to you, please restart with correct parameters.")
    # The runs of the files take database glycans as None, as they then build the same ones and keep their structure maps across files (wrap_inference)
    given_df_use = df_use
    if df_use is None:
        df_use = glycan_loader.df_glycan
        df_use = copy.deepcopy(df_use[df_use.glycan_type.isin(classes)])
        df_use = df_use[df_use[taxonomy_level].apply(lambda x: taxonomy_filter in x)].reset_index(drop = True)
        if df_use.empty:
            raise ValueError(f"No {'+'.join(classes)} glycans of {taxonomy_level} '{taxonomy_filter}' in glycowork's database; check the taxonomic level and the taxon (e.g., Class and Mammalia, or Species and Homo_sapiens)")
    # Files with the same name in different folders still get distinct labels; a .d or Waters .raw folder may come with a trailing separator
    spectra_filepath_list = [os.path.normpath(fp) for fp in spectra_filepath_list]
    file_labels = run_labels(spectra_filepath_list)
    # Core inference per file via wrap_inference intermediate return; MS1 data is parked on disk so only one file's MS1 is in memory at a time
    ms1_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors = True)
    # The charge carriers of the batch's own steps (augment_predictions, finalise_predictions) as each file's wrap_inference takes them, with the Na+ of
    # permethylated glycans in positive mode; the files get adducts as given, so that a file of the other mode drops that Na+ (wrap_inference)
    RUN_ADDUCTS.set(('Na+',) if adducts is None and sample_prep in ('permethylated', 'deuteropermethylated', 'deuteroperacetylated') and max_charge > 0 else tuple([adducts] if isinstance(adducts, str) else adducts or ()))
    RUN_ANION.set(run_anion)
    inference_kwargs = dict(glycans = glycans, bin_num = bin_num, max_charge = max_charge,
                            frag_num = frag_num, modification = ends or modification, mass_tag = mass_tag, lc = lc, trap = trap,
                            rt_min = rt_min, rt_max = rt_max, rt_diff = rt_diff, rt_max_default = rt_max_default,
                            pred_thresh = pred_thresh, temperature = temperature, extra_thresh = extra_thresh,
                            crumbs_thresh = crumbs_thresh, ppm_thresh = ppm_thresh, filter_out = filter_out,
                            experimental = experimental, sample_prep = sample_prep, taxonomy_level = taxonomy_level,
                            taxonomy_filter = taxonomy_filter, sialic_derivatization = sialic_derivatization,
                            reducing_end_variants = reducing_end_variants, adducts = adducts, run_anion = run_anion, glycan_database = glycan_database,
                            database_mode = database_mode, fragment_tolerance = fragment_tolerance, fragment_ppm = fragment_ppm, _return_intermediate = True)
    if glycan_database is not None:
        print(database_note(glycan_database, glycans, only))
    # Worker processes load the default model themselves, so only a custom model has to be sent to them
    if model is not None and model is not globals().get('candycrunch'):
        inference_kwargs['model'] = model
    # Pool processes limit the threads of the runtime the model runs on: ONNX Runtime (the shipped model without a GPU) or PyTorch
    on_torch = _default_on_torch() if model is None else not isinstance(model, CandyCrunchCNN)
    # The reducing end check of wrap_inference, on the first file: all files are then processed with the reducing end it takes over. The file is read once,
    # with its MS1 data, which the check does not need; when files are processed one after the other, the first one's prediction then takes it as read.
    # The first file that can be read: one that cannot is left out below like any file whose run fails (an unreadable first file had ended the batch)
    for k0, fp in enumerate(spectra_filepath_list):
        try:
            first = load_spectra_filepath(fp, extract_ms1 = True)
            break
        except Exception:
            if k0 == len(spectra_filepath_list) - 1:
                raise
    first = maldi_ion_mode(first, mode)
    ms1 = first.attrs.pop('ms1', None)
    condensed = {}
    # (the settings the checks override, which the feature table's attrs name)
    overrides = {}
    # The sample_prep check of wrap_inference, on the first file: all files are then processed with the derivatization its spectra show (if it switches its
    # polarity, those of the ion mode asked for)
    switching = 'polarity' in first.columns and {'+', '-'} <= set(first['polarity'])
    read, read_mode = first[first['polarity'] == ('-' if mode == 'negative' else '+')] if switching else first, mode if switching else first.attrs.get('detected_mode') or mode
    if read_mode == 'positive' and sample_prep in ('underivatized', 'permethylated') and (shown := spectra_sample_prep(read)) not in (None, sample_prep):
        print(f"WARNING: The MS2 spectra of {os.path.basename(spectra_filepath_list[k0])} hold the oxonium ions of {shown} glycans, not of {sample_prep} ones. "
              f"Overriding the derivatization to sample_prep = '{shown}' for all files.")
        sample_prep, overrides['sample_prep'] = shown, shown
        filter_out = (filter_out - {'Ac'}) | ({'Ac'} if shown != 'underivatized' else set())
        RUN_ADDUCTS.set(('Na+',) if adducts is None and shown == 'permethylated' and max_charge > 0 else tuple([adducts] if isinstance(adducts, str) else adducts or ()))
        inference_kwargs.update(sample_prep = shown, filter_out = filter_out)
    # ... that of the sialic acids' derivatization
    if read_mode == 'positive' and sample_prep == 'underivatized' and sialic_derivatization is None and (shown := spectra_sialic_derivatization(read)):
        print(f"WARNING: The MS2 spectra of {os.path.basename(spectra_filepath_list[k0])} hold the ions of derivatized sialic acids. Overriding the derivatization of "
              f"the sialic acids to {shown!r} for all files.")
        sialic_derivatization = overrides['sialic_derivatization'] = inference_kwargs['sialic_derivatization'] = shown
    # ... and the check of a MALDI-TOF file's MS spectra
    survey, k1, stated = (ms1, first.attrs.get('spectra')), k0, first.attrs.get('detected_mode')
    while first.attrs.get('maldi') and (survey[0] is None or not len(survey[0][0])) and k1 + 1 < len(spectra_filepath_list):
        # (MS/MS spectra often come in files of their own, before those with the MS spectra)
        k1 += 1
        try:
            other = maldi_ion_mode(load_spectra_filepath(spectra_filepath_list[k1], extract_ms1 = True), mode)
        except Exception:
            continue
        survey, stated = ((other.attrs.get('ms1'), other.attrs['spectra']), other.attrs.get('detected_mode')) if other.attrs.get('maldi') else (survey, stated)
    if first.attrs.get('maldi') and survey[0] is not None and len(survey[0][0]) and not ends:
        rivals = {c: maldi_compositions(glycan_loader.df_glycan, {c}, taxonomy_level, taxonomy_filter, filter_out)[0] for c in ('N', 'O') if c not in classes and glycan_database is None}
        shown = check_maldi_settings(survey, maldi_compositions(df_use, classes, taxonomy_level, taxonomy_filter, filter_out, glycan_database = glycan_database, only = only),
                                     os.path.basename(spectra_filepath_list[k1]), rivals = rivals, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep,
                                     sialic_derivatization = sialic_derivatization, mode = stated or mode, other_mode = not stated, adducts = adducts)
        # (the files that state no ion mode follow the one that the file of the MS spectra states)
        if stated and stated != mode:
            print(f"WARNING: {os.path.basename(spectra_filepath_list[k1])} holds {stated}-mode spectra, but max_charge = {max_charge} asks for {mode} mode. Overriding to {stated} mode for all files.")
            shown['mode'] = stated
        if (carriers := shown.pop('adducts', None)):
            inference_kwargs['adducts'] = adducts = carriers
            RUN_ADDUCTS.set(tuple(adducts))
        if shown:
            if (found := shown.pop('mode', None)):
                mode, max_charge = found, -max_charge
                shown['max_charge'] = max_charge
            overrides.update(shown)
            modification, mass_tag = None if (end := shown.get('modification', modification)) == 'custom' else end, shown.get('mass_tag', mass_tag)
            sample_prep, sialic_derivatization = shown.get('sample_prep', sample_prep), shown.get('sialic_derivatization', sialic_derivatization)
            filter_out = (filter_out - {'Ac'}) | ({'Ac'} if sample_prep != 'underivatized' else set())
            RUN_ADDUCTS.set(('Na+',) if adducts is None and sample_prep == 'permethylated' and max_charge > 0 else tuple([adducts] if isinstance(adducts, str) else adducts or ()))
            inference_kwargs.update(shown, filter_out = filter_out)
    best = check_reducing_end(spectra_filepath_list[k0], glycan_class, {**inference_kwargs, 'model': model, 'df_use': given_df_use}, loaded = first, condensed = condensed) if not ends else None
    if ms1 is not None:
        first.attrs['ms1'] = ms1
    # A switch must hold in most of the first three files (a tie keeps the reducing end given): the first file by name can be a blank or the most dilute run
    # of a series, whose few ions read better as another reducing end, and it switched a whole batch whose other runs keep their own (a dilution series of
    # N-glycans lost its 100x and 1000x runs)
    for k, fp in enumerate(spectra_filepath_list[k0 + 1:k0 + 3] if best is not None else []):
        try:
            other = load_spectra_filepath(fp)
        except Exception:
            other = None
        shown = None if other is None else check_reducing_end(fp, glycan_class, {**inference_kwargs, 'model': model, 'df_use': given_df_use}, loaded = other, condensed = {})
        # (a label told by its mass is measured in each file, and of the light and the heavy form of one label each file names its commoner one)
        if shown is not None and shown[0] == best[0] and (abs((shown[1] or 0) - (best[1] or 0)) <= 0.01 or {shown, best} <= set(CUSTOM_ENDS) and CUSTOM_ENDS[shown].split(',')[0] == CUSTOM_ENDS[best].split(',')[0]):
            break
        if k == 1 or len(spectra_filepath_list) == k0 + 2:
            print("These runs: most of the first files keep the reducing end given, so all files keep it.")
            best = None
    if best is not None:
        overrides.update(modification = best[0], mass_tag = best[1])
        modification, mass_tag, mass_dic = (None if best[0] == 'custom' else best[0]), best[1], None
        inference_kwargs.update(modification = best[0], mass_tag = best[1])
        # (an offset of the first file's m/z was measured with the reducing end given)
        condensed.pop('offset', None)
    # ... and its clusters as the check condensed them, unless survey scans let its run regroup them by their MS1 traces (free reducing ends, ion-trap MS2,
    # chains of sparse re-fragmentation), which the check did not read
    condensed = [condensed] if n_jobs <= 1 and ms1 is None else []
    first, ms1 = ([first] if n_jobs <= 1 else []), None
    mass_dic = None if overrides else mass_dic
    # The glycan class check of wrap_inference, over the predictions of all files: if they say that the files hold another class rather than
    # glycan_class, all files are also processed as that class, which takes over if it finds at least 1.5x as many glycans of its own class
    runs, key, label = {}, tuple(classes), '+'.join(classes)
    for c in [key, None]:
        use_c = df_use
        if c is None:
            tops = [p[0][0] for r in runs[key][0] for p in (r[0].loc[r[0]['re_offset'] == 0, 'predictions'] if 're_offset' in r[0].columns else r[0]['predictions']) if p and not (set(get_comp(p[0][0])) == {'Hex'} and get_comp(p[0][0])['Hex'] >= 3)]
            own = sum(in_classes(g, classes) for g in tops)
            counts = {c: sum(enforce_class(g, c) and not in_classes(g, classes) for g in tops) for c in ['N', 'O', 'free'] if c not in classes}
            c = max(counts, key = counts.get, default = None)
            if c is None or counts[c] < max(5, own) or only:
                break
            use_c = glycan_loader.df_glycan
            use_c = copy.deepcopy(use_c[use_c.glycan_type == c])
            use_c = use_c[use_c[taxonomy_level].apply(lambda x: taxonomy_filter in x)].reset_index(drop = True)
        # (each pass writes the survey scans of its files under names of its own: a file left out after the first pass renumbers the files of the second,
        # which wrote theirs over other files' first-pass scans, which the first pass's results still read)
        tasks = [(fp, os.path.join(ms1_dir.name, f"{'' if c == key else 'other_'}{i}.npz"), {**inference_kwargs, 'glycan_class': glycan_class if c == key else c, 'df_use': given_df_use if c == key else None, **({'_loaded': first.pop()} if i == k0 and first else {}),
                                                                       **({'_condensed': condensed.pop()} if i == k0 and condensed else {})}) for i, fp in enumerate(spectra_filepath_list)]
        if n_jobs > 1:
            with ProcessPoolExecutor(max_workers = n_jobs, initializer = _pool_threads, initargs = (max(1, (os.cpu_count() or 1) // n_jobs), on_torch)) as pool:
                runs[c] = (list(pool.map(_batch_inference_file, *zip(*tasks))), use_c)
        else:
            # each task is let go once done, so the first file's spectra and MS1 data are not kept while the others run
            runs[c] = ([_batch_inference_file(*tasks.pop(0)) for _ in range(len(tasks))], use_c)
        # A file that failed is left out with a warning, so that one file cut short or not a run does not end the batch after the others ran
        if failed := [i for i, r in enumerate(runs[c][0]) if isinstance(r, Exception)]:
            if c != key or len(failed) == len(file_labels):
                raise runs[c][0][failed[0]]
            for i in failed:
                print(f"WARNING: {os.path.basename(spectra_filepath_list[i])} is left out of the batch, as it could not be processed: {runs[c][0][i]}")
            spectra_filepath_list, file_labels = [x for i, x in enumerate(spectra_filepath_list) if i not in failed], [x for i, x in enumerate(file_labels) if i not in failed]
            runs[c] = ([r for r in runs[c][0] if not isinstance(r, Exception)], use_c)
    if len(runs) > 1:
        found = sum(bool(p) and enforce_class(p[0][0], c) and not (set(get_comp(p[0][0])) == {'Hex'} and get_comp(p[0][0])['Hex'] >= 3) for r in runs[c][0] for p in (
            r[0].loc[r[0]['re_offset'] == 0, 'predictions'] if 're_offset' in r[0].columns else r[0]['predictions']))
        print(f"WARNING: As {label} glycans, these files gave {own} {label} structures and {counts[c]} {c} structures that no "
              f"{label} glycan has; as {c} glycans, they give {found} {c} structures. " + (f"Overriding the glycan class to '{c}'." if found >= 1.5 * own else f"Keeping '{label}', but check the glycan class."))
        if found >= 1.5 * own:
            glycan_class, classes, key, mass_dic = c, [c], c, None
            overrides['glycan_class'] = c
    results, df_use = runs[key]
    # Built once here instead of once per file inside augment_predictions; with a glycan database of the user's, from its structures too, and with it alone
    # only from its glycans
    if experimental and not mass_dic:
        listed = pd.DataFrame({'glycan': listed_glycans(glycan_database)[0] if glycan_database is not None else []})
        mass_dic = make_mass_dic([g for g in glycans if allowed is None or allowed(g) == [g]], glycan_class, filter_out, pd.concat([listed, df_use[[allowed is None or allowed(g) == [g] for g in df_use['glycan']]]]),
                                 sample_prep = sample_prep, sialic_derivatization = sialic_derivatization)
    inference_dfs, file_modes, ms1_paths, accurate_ms1s, accurate_ms2s, ms1_ppm_floors, ion_traps, late_windows, fragment_tolerances, mz_offsets = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    precursor_calibrations, run_centers, activations, annotation_tolerances, surveys, tof_tofs = {}, {}, {}, {}, {}, {}
    for file_label, (df_out, file_mode, ms1_path, accurate_ms1, accurate_ms2, ms1_ppm_floor, ion_trap) in zip(file_labels, results):
        # wrap_inference overrides the ion mode if the file says otherwise, so downstream steps have to follow it
        file_modes[file_label], ms1_paths[file_label], accurate_ms1s[file_label], accurate_ms2s[file_label] = file_mode, ms1_path, accurate_ms1, accurate_ms2
        if (share := df_out.attrs.pop('peptides', 0.0)) >= 0.1:
            print(f"WARNING: {share:.0%} of the MS2 spectra of {file_label} are of peptides or glycopeptides, which CandyCrunch does not identify: it reads released glycans.")
        ms1_ppm_floors[file_label], ion_traps[file_label], late_windows[file_label] = ms1_ppm_floor, ion_trap, df_out.attrs.pop('late_window', None)
        fragment_tolerances[file_label], mz_offsets[file_label] = df_out.attrs.pop('fragment_tolerance', (None, None)), df_out.attrs.pop('mz_offset', 0.0)
        if (offset := mz_offsets[file_label]):
            print(f"{file_label} reads its m/z {abs(offset):.0f} ppm too {'high' if offset > 0 else 'low'}, by the errors of its precursors to the compositions of its glycans; they are corrected by that.")
        annotation_tolerances[file_label] = df_out.attrs.pop('annotation_tolerance', None) or (mass_tolerance, None)
        precursor_calibrations[file_label], run_centers[file_label] = df_out.attrs.pop('precursor_calibration', None), df_out.attrs.pop('run_center', None)
        activations[file_label], tof_tofs[file_label] = df_out.attrs.pop('activation', None), df_out.attrs.pop('tof_tof', False)
        if (maldi := df_out.attrs.pop('maldi', None)):
            surveys[file_label] = maldi
        inference_dfs[file_label] = df_out.assign(condition_label = file_label) if not df_out.empty else df_out
    if transitions and surveys:
        print("WARNING: MALDI-TOF files have no retention times, so the transition list cannot be quantified in them; give its glycans as glycan_database instead.")
        transitions = None if len(surveys) == len(file_labels) else transitions
    # The table of a file without any glycan peak
    empty_table = pd.DataFrame(columns = ['top1_pred', 'predictions', 'composition', 'num_spectra', 'charge', 'RT', 'rel_abundance'],
                               index = pd.Index([], name = 'm/z'))
    non_empty = {k: v for k, v in inference_dfs.items() if not v.empty}

    def with_maldi(features, tables):
        # The tables of MALDI-TOF files with the amounts of their glycans (add_maldi_abundances, all files read together), and the feature table with those of
        # each file: a feature with MS/MS spectra takes its composition's, and each composition without one is a feature of its own
        comps, filled = maldi_compositions(df_use, classes, taxonomy_level, taxonomy_filter, filter_out, glycan_database = glycan_database, only = only), {}
        # (the files of each ion mode together, as their glycans stand at other masses)
        for file_mode in dict.fromkeys(file_modes[k] for k in surveys):
            own = [k for k in surveys if file_modes[k] == file_mode]
            carriers = ['Na+'] if adducts is None and sample_prep in ('permethylated', 'deuteropermethylated', 'deuteroperacetylated') and file_mode == 'positive' else [adducts] if isinstance(adducts, str) else adducts or []
            # (a file without rows of its own, beside files with rows, had few of those columns, and its MS rows came without adduct, mass error, notes, and integrations)
            filled.update(zip(own, add_maldi_abundances([tables[k] if len(tables[k]) else blank.copy() for k in own], [surveys[k] for k in own], own, *comps, mode = file_mode, modification = modification, mass_tag = mass_tag,
                                                        sample_prep = sample_prep, sialic_derivatization = sialic_derivatization, adducts = carriers, n_jobs = n_jobs)))
        for table in filled.values():
            table['evidence'] = ['ms2' if n else 'ms1_only' for n in table['num_spectra']]
        tables = {**tables, **filled}
        pooled = [t.reset_index()[['m/z', 'charge', 'composition', 'rel_abundance']].assign(file = k, key = [stringify_dict(c) for c in t['composition']]) for k, t in filled.items()]
        pooled = pd.concat([t for t in pooled if len(t)] or pooled[:1])
        amounts = pooled.pivot_table(index = 'key', columns = 'file', values = 'rel_abundance', aggfunc = 'sum')
        keys = [stringify_dict(c) for c in features['composition']]
        first_rows = pooled[~pooled['key'].isin(keys) & pooled['key'].isin(amounts.index)].drop_duplicates('key')
        new = first_rows[['m/z', 'charge', 'composition']].assign(top1_pred = np.nan, RT = 0.0, GlyTouCan_ID = '', n_files_ms2 = 0, flag = '')
        attrs, count = features.attrs, Counter(keys)
        features = new.reindex(columns = features.columns) if features.empty else pd.concat([features, new])
        keys += first_rows['key'].tolist()
        for k in surveys:
            values = amounts[k].reindex(keys).to_numpy(float) / [max(count[c], 1) for c in keys] if k in amounts.columns else np.full(len(keys), np.nan)
            features[k] = np.where(values > 0, values, np.nan)
            features[f'evidence_{k}'] = [e if isinstance(e, str) else 'ms1_only' if v > 0 else np.nan for e, v in zip(features[f'evidence_{k}'], values)]
        features = features.sort_values('m/z', kind = 'stable').reset_index(drop = True)
        features.attrs = attrs
        return features, tables

    # A run without glycan peaks has a table without rows, in the columns of any other: Add glycans… adds its rows to it, and the MS spectra of a MALDI-TOF file theirs
    blank = pd.DataFrame(columns = ['top1_pred', 'confidence', 'predictions', 'composition', 'num_spectra', 'charge', 'RT', 'abundance', 'rel_abundance', 'top_fragments', 'scans',
                                    'adduct', 'ppm_error', 'notes', 'GlyTouCan_ID', 'supported_by'] + (['xic', 'confidence_terms'] if spectra else []), index = pd.Index([], name = 'm/z'))
    blank.attrs['run_anion'] = run_anion
    if not non_empty:
        ms1_dir.cleanup()
        # A batch without glycan peaks has runs and a feature table without rows, in the columns of any other, to which Add glycans… can add; one of survey scans
        # only (full-MS profiling runs) is its transition list: each run's rows quantified as Add glycans… quantifies them (with each run's file by its name, as a
        # file left out can rename the others), each glycan a feature across the runs
        empty = pd.DataFrame(columns = ['top1_pred', 'm/z', 'RT', 'charge', 'composition', 'GlyTouCan_ID', 'n_files_ms2', 'flag'] + file_labels + [f'evidence_{k}' for k in file_labels])
        tables = {k: (blank.copy(), []) for k in file_labels}
        if transitions:
            tables, empty, messages = fill_transitions(tables, transitions, dict(zip(file_labels, spectra_filepath_list)), features = empty, intra_cat_thresh = intra_cat_thresh,
                                                       max_charge = max_charge, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep,
                                                       ppm_thresh = ppm_thresh, sialic_derivatization = sialic_derivatization, adducts = adducts)
            print('\n'.join(messages))
        if surveys:
            empty, filled = with_maldi(empty, {k: v[0] for k, v in tables.items()})
            tables = {k: (v, [None] * len(v)) for k, v in filled.items()}
        empty.attrs['overrides'] = overrides
        return empty, tables if spectra else {k: v[0] for k, v in tables.items()}
    all_ms2 = concat_files(list(non_empty.values()))

    def mass_labels(mzs):
        # Cluster precursor m/z across files: split at gaps above the mass tolerance, then split clusters wider than it at their largest gap
        mz_sorted = np.unique(mzs)
        to_split, mz_clusters = np.split(mz_sorted, np.where(np.diff(mz_sorted) > mass_tolerance)[0] + 1), []
        while to_split:
            cluster = to_split.pop()
            if cluster[-1] - cluster[0] <= mass_tolerance:
                mz_clusters.append(cluster)
            else:
                cut = np.argmax(np.diff(cluster)) + 1
                to_split.extend([cluster[:cut], cluster[cut:]])
        return {mz: round(float(np.median(cluster)), 4) for cluster in mz_clusters for mz in cluster}

    all_ms2['mass_label'] = all_ms2.index.map(mass_labels(all_ms2.index.values))
    def ms1_maxima(rows):
        # Per row the MS1 maximum its area is integrated around and the other maxima its run resolves from it, at the file's own RTs, where the survey scans are accurate
        peaks, labels = [None] * len(rows), rows['condition_label'].to_numpy(dtype = object)
        for file_label in dict.fromkeys(labels):
            if not accurate_ms1s[file_label] or not ms1_paths[file_label]:
                continue
            at, details = np.flatnonzero(labels == file_label), []
            with np.load(ms1_paths[file_label]) as ms1_file:
                extract_xic_areas((ms1_file['rts'], ms1_file['mzs'], ms1_file['ints'], ms1_file['offsets']), rows.index.values[at], rows['RT'].values[at],
                                  charges = rows['charge'].values[at], mz_tolerance = mass_tolerance, details = details)
            for k, d in zip(at, details):
                times, apex = d['times'].astype(float), d['apex']
                if apex < 0 or len(times) < 5:
                    continue
                # (smoothed as extract_xic_areas smooths; another maximum counts from a twentieth of the row's own, past a valley below 0.7 of the lower of the
                # two, as one_ms1_peak parts them)
                steps = np.diff(times)
                sigma = max(0.7, 0.05 / np.median(steps[steps > 0])) if (steps > 0).any() else 0.7
                kernel = np.exp(-0.5 * (np.arange(-int(3 * sigma), int(3 * sigma) + 1) / sigma) ** 2)
                trace = np.convolve(np.pad(np.clip(d['trace'].astype(float) - d['baseline'], 0, None), len(kernel) // 2, mode = 'edge'), kernel / kernel.sum(), mode = 'valid')
                tops = np.flatnonzero((trace[1:-1] >= trace[:-2]) & (trace[1:-1] > trace[2:])) + 1
                tops = [i for i in tops if trace[i] >= 0.05 * trace[apex] and trace[min(i, apex):max(i, apex) + 1].min() < 0.7 * min(trace[i], trace[apex])]
                peaks[k] = (times[apex], times[tops])
        return rows.assign(ms1_peaks = peaks)

    all_ms2 = ms1_maxima(all_ms2)
    # Retention time alignment (as LaCyTools and GlycReSoft align runs on analytes they share): a file's drift towards the file with the most predicted rows
    # comes from anchor peaks, a mass_label and first prediction found exactly once in both files. On PGC it can grow with retention time and with every
    # charged residue (sialic acids, sulfates, phosphates), so with at least 10 anchors it is a + b * RT + c * acidic residues (robust least squares; each
    # term only where the anchors span it), else the median difference over at least 3 anchors. Isomer groups, gap filling and feature merging compare RTs
    # shifted by it, while every row keeps its own RT
    rt_shift, scattered = {}, set()
    keyed = all_ms2.assign(top = [p[0][0] if p else None for p in all_ms2['predictions']]).dropna(subset = ['top'])
    keyed = keyed[keyed.groupby(['condition_label', 'mass_label', 'top'])['RT'].transform('size') == 1].set_index(['mass_label', 'top'])
    if len(keyed):
        # (of files with as many such rows, the first by name: the first one listed made the clock and every group depend on the order of the files)
        counts = keyed['condition_label'].value_counts()
        ref = min(counts.index[counts == counts.max()])
        ref_rts = keyed.loc[keyed['condition_label'] == ref, 'RT']
        for file_label, file_rows in keyed[keyed['condition_label'] != ref].groupby('condition_label'):
            diffs = (ref_rts - file_rows['RT']).dropna()
            model = fit_rt_drift(file_rows.loc[diffs.index, 'RT'].values.astype(float), diffs.values.astype(float),
                                 [acidic_count(c) for c in file_rows.loc[diffs.index, 'composition']])
            if model is not None:
                rt_shift[file_label] = model
            elif len(diffs) >= 3:
                scattered.add(file_label)
        # Files with accurate survey scans are then aligned on the peaks of all masses they share, which outnumber those anchors severalfold: first to the reference,
        # then to the peaks of all other files on its clock (each peak's share averaged over them), as one run lacks many glycans of the others
        tables = {}
        for file_label in non_empty:
            if accurate_ms1s[file_label] and ms1_paths[file_label]:
                rows = all_ms2[all_ms2['condition_label'] == file_label]
                # (rows of one mass less than 0.05 min apart are one peak, the most abundant row's)
                peaks = pd.DataFrame({'mass': rows['mass_label'].values, 'rt': [p[0] if p else rt for p, rt in zip(rows['ms1_peaks'], rows['RT'])],
                                      'amount': rows['rel_abundance'].fillna(0).values, 'acidic': [acidic_count(c) for c in rows['composition']]}).astype(float).sort_values(['mass', 'rt'])
                peaks['peak'] = ((peaks['mass'].diff() != 0) | (peaks['rt'].diff() > 0.05)).cumsum()
                peaks = peaks.sort_values('amount', kind = 'stable').drop_duplicates('peak', keep = 'last')
                by_mass = peaks.groupby('mass')['amount']
                share = (peaks['amount'] / by_mass.transform('sum')).fillna(1 / by_mass.transform('size'))
                tables[file_label] = tuple(x.to_numpy() for x in (peaks['mass'], peaks['rt'], share, peaks['acidic']))
        for others in (False, True) if ref in tables else ():
            clock = {k: (m, t + rt_drift(rt_shift[k], t, a) if k in rt_shift else t, s) for k, (m, t, s, a) in tables.items()}
            fitted = {k: fit_rt_drift_to_peaks(peaks, [v for o, v in clock.items() if o != k] if others else [clock[ref]], rt_shift.get(k)) for k, peaks in tables.items() if k != ref}
            rt_shift.update({k: v for k, v in fitted.items() if v is not None})
        scattered -= set(rt_shift)
        if rt_shift:
            mid = np.median(keyed['RT'])
            print(f"Retention times aligned to {ref}: " + ', '.join(f"{k} {a + b * mid:+.2f} min" + (f" ({b:+.3f}/min, {c:+.2f} per acidic residue)" if b or c else '')
                                                                     for k, (a, b, c, *_) in rt_shift.items()))

    def drift(rts, labels, comps):
        # Each row's drift towards the reference at its own RT and number of acidic residues (within the ranges of its file's anchors; 0 for the reference)
        rts, labels, comps, out = np.asarray(rts, dtype = float), np.asarray(labels), np.asarray(comps, dtype = object), np.zeros(len(rts))
        for k, model in rt_shift.items():
            m = labels == k
            if m.any():
                out[m] = rt_drift(model, rts[m], [acidic_count(x) for x in comps[m]])
        return out

    def file_rt(rts, label, comps):
        # A file's own RT of a reference-aligned RT (the fixed point of t = T - drift(t))
        rts = np.asarray(rts, dtype = float)
        t = rts.copy()
        for _ in range(10):
            t = rts - drift(t, [label] * len(t), comps)
        return t

    def aligned_rows(rows):
        # The rows (with their ms1_maxima) at their RT on the reference's clock, their own kept in RT_own, and so their maxima: isomers a few tenths of a minute apart
        # lie within intra_cat_thresh, and by RT alone a group took the peak of one isomer in some runs and of its neighbor in others, wherever each run's MS2 fell, so
        # one feature compared two isomers across runs
        shift = drift(rows['RT'], rows['condition_label'], rows['composition'])
        return rows.assign(RT = rows['RT'] + shift, RT_own = rows['RT'], ms1_peaks = [(p[0] + s, p[1] + s) if p else None for p, s in zip(rows['ms1_peaks'], shift)],
                           ms1_peak = [p[0] if p else np.nan for p in rows['ms1_peaks']])

    # Cross-file harmonization: resolve variant predictions, link DDA gaps
    assigned_cats = assign_categories(aligned_rows(all_ms2), intra_cat_thresh = intra_cat_thresh)
    assigned_cats['RT'] = assigned_cats.pop('RT_own')
    isomer_peaks = [assigned_cats[['condition_label', 'mass_label', 'category_label', 'RT', 'ms1_peak']].assign(ms1_peaks = assigned_cats.pop('ms1_peaks'))]
    assigned_cats = assigned_cats.drop(columns = 'ms1_peak')
    # (each row's own first prediction, by which augment_predictions judges delayed copies within its file: filter_delayed_rts)
    assigned_cats['own_pred'] = [p[0] if p else None for p in assigned_cats['predictions']]
    smoothed_category_predictions = assign_modal_category_prediction(assigned_cats)
    # Cross-run library: a row still without a structure takes the one of the most similar row of another file with a structure of glycan_class, at the
    # same m/z (within mass_tolerance) and charge, if their pooled MS2 spectra (square-root intensities in 1 Da bins, as in condense_dataframe) have a
    # cosine of at least library_thresh. It also takes that row's composition: its own is often an isobaric alternative (Hex4HexNAc4S1 for Man7)
    if library_thresh is not None:
        cats = smoothed_category_predictions
        named = np.array([bool(p) and isinstance(t, str) for p, t in zip(cats['predictions'], cats['top1_pred'])], dtype = bool)
        in_library = named & np.array([isinstance(t, str) and in_classes(t, classes) for t in cats['top1_pred']], dtype = bool)
        unnamed = ~named & np.array([isinstance(p, dict) for p in cats['peak_d']], dtype = bool)
        # (the vectors of the library rows and the rows without a structure only, each kept as its nonzero bins: one dense float32 row of 3001 bins for every
        # row ran a batch of tens of thousands of rows out of memory, as the square root and the normalization each copied the GB-sized matrix)
        peak_ds, bins, weights = list(cats['peak_d']), [np.zeros(0, dtype = np.intp)] * len(cats), [np.zeros(0, dtype = np.float32)] * len(cats)
        for k in np.flatnonzero(in_library | unnamed):
            vec = np.zeros((1, 3001), dtype = np.float32)
            for m, x in peak_ds[k].items() if isinstance(peak_ds[k], dict) else []:
                vec[0, int(round(min(max(m, 0), 3000)))] += x
            bins[k] = np.flatnonzero(vec[0])
            vec = np.sqrt(vec)
            vec /= np.linalg.norm(vec, axis = 1, keepdims = True) + 1e-12
            weights[k] = vec[0, bins[k]]
        sizes = np.array([len(b) for b in bins], dtype = np.intp)
        offsets, bins, weights = np.cumsum(sizes) - sizes, np.concatenate([np.zeros(0, dtype = np.intp)] + bins), np.concatenate([np.zeros(0, dtype = np.float32)] + weights)

        def dense(rows):
            # (rows as the dense float32 vectors they were, so that their cosines stay bit for bit those of the full matrix)
            n = sizes[rows]
            at = np.repeat(offsets[rows] - np.cumsum(n) + n, n) + np.arange(n.sum())
            out = np.zeros((len(rows), 3001), dtype = np.float32)
            out[np.repeat(np.arange(len(rows)), n), bins[at]] = weights[at]
            return out
        # (the file labels as a NumPy array: indexing a string extension array row by row took 60 ms a row)
        mzs, charges, files = cats.index.values.astype(float), cats['charge'].abs().values, cats['condition_label'].to_numpy(dtype = object)
        top1, predictions, compositions = list(cats['top1_pred']), list(cats['predictions']), list(cats['composition'])
        # (each row's candidates from the library rows sorted by m/z, in row order: testing every row for every row was quadratic)
        lib = np.flatnonzero(in_library)
        lib = lib[np.argsort(mzs[lib], kind = 'stable')]
        lib_mzs = mzs[lib]
        for k in np.flatnonzero(unnamed):
            near = np.sort(lib[np.searchsorted(lib_mzs, mzs[k] - mass_tolerance - 1e-6):np.searchsorted(lib_mzs, mzs[k] + mass_tolerance + 1e-6, side = 'right')])
            hits = near[(np.abs(mzs[near] - mzs[k]) <= mass_tolerance) & (charges[near] == charges[k]) & (files[near] != files[k])]
            sims = dense(hits) @ dense(np.array([k]))[0]
            if len(hits) and sims.max() >= library_thresh:
                j = hits[np.argmax(sims)]
                top1[k], predictions[k], compositions[k] = top1[j], [cats['predictions'].iloc[j][0]], compositions[j]
        cats['top1_pred'], cats['predictions'], cats['composition'] = top1, predictions, compositions
    prevailing_category_predictions = filter_top_n_isomers(smoothed_category_predictions, top_n = top_n_isomers, rt_diff = rt_diff)
    # Per-file augment, finalize, and quantify
    harmonized_labels = set(prevailing_category_predictions.condition_label.unique())
    augmented = {}

    def finalise_file(file_label, df_out, run_anion = None):
        ms1 = None
        if ms1_paths[file_label]:
            with np.load(ms1_paths[file_label]) as ms1_file:
                ms1 = (ms1_file['rts'], ms1_file['mzs'], ms1_file['ints'], ms1_file['offsets'])
        df_out.attrs['late_window'], df_out.attrs['precursor_calibration'], df_out.attrs['tof_tof'] = late_windows[file_label], precursor_calibrations[file_label], tof_tofs[file_label]
        RUN_CENTER.set(run_centers[file_label])
        return finalise_predictions(df_out, get_missing, file_modes[file_label], modification,
                                    mass_tag, ppm_thresh, rt_diff, sample_prep = sample_prep,
                                    glycan_class = glycan_class, mass_tolerance = mass_tolerance,
                                    ms1 = ms1, accurate_ms1 = accurate_ms1s[file_label],
                                    sialic_derivatization = sialic_derivatization, n_jobs = n_jobs,
                                    ms1_ppm_floor = ms1_ppm_floors[file_label], ion_trap = ion_traps[file_label], xic_details = spectra, run_anion = run_anion, allowed = allowed)

    for file_label in file_labels:
        file_mode = file_modes[file_label]
        RUN_CENTER.set(run_centers[file_label])
        df_out, spectra_out = empty_table.copy(), []
        if file_label in harmonized_labels:
            df_out = prevailing_category_predictions[prevailing_category_predictions['condition_label'] == file_label].sort_index()
            df_out = augment_predictions(df_out, pred_thresh, supplement, experimental, glycan_class, df_use,
                                         file_mode, modification, mass_tag, filter_out,
                                         mass_tolerance, mass_dic, sample_prep = sample_prep,
                                         max_charge = abs(max_charge) * (-1 if file_mode == 'negative' else 1),
                                         sialic_derivatization = sialic_derivatization, trust_header_charge = accurate_ms1s[file_label],
                                         accurate_ms2 = accurate_ms2s[file_label], fragment_tolerance = fragment_tolerances[file_label][0],
                                         fragment_ppm = fragment_tolerances[file_label][1], allowed = allowed).drop(columns = 'own_pred', errors = 'ignore')
            if len(df_out) > 0:
                augmented[file_label] = df_out
                df_out, spectra_out = finalise_file(file_label, df_out, run_anion = run_anion)
        inference_dfs[file_label] = (df_out, spectra_out)
    # Runs of a batch share their mobile phase, and a run deciding on its own would count the adduct ions of some runs only, right where a share near the cut
    # varies between replicates: the anion is the one with the highest median share over the files, and files that decided otherwise are finalized again
    shares = [inference_dfs[k][0].attrs['anion_shares'] for k in file_labels if inference_dfs[k][0].attrs.get('anion_shares')]
    medians = {a: np.median([x[a] for x in shares]) for a in NEGATIVE_ADDUCTS} if shares else {}
    batch_anion = run_anion or (max(medians, key = medians.get) if medians and max(medians.values()) >= 0.1 else False)
    for file_label in augmented:
        if file_modes[file_label] == 'negative' and ms1_paths[file_label] and (inference_dfs[file_label][0].attrs.get('run_anion') or False) != batch_anion:
            inference_dfs[file_label] = finalise_file(file_label, augmented[file_label], run_anion = batch_anion)
    lone = any(file_modes[k] == 'positive' and 'adduct' in t.columns and t['adduct'].apply(lambda a: isinstance(a, str)).any() for k, t in augmented.items())
    del augmented
    if batch_anion and not run_anion:
        print(f"Neutral glycans of these runs ionize largely as {batch_anion} adducts ({medians[batch_anion]:.2f} of the signal of their own ions), whose ions count for their abundances.")
    report_main_adduct('These runs', [inference_dfs[k][0] for k in file_labels], lone)
    # The other of N and O (O-glycans in N-glycan releases, N-glycans in O-glycan ones), then free glycans, as in wrap_inference: a file with >= 2 rows of a
    # structure only that class has (for free glycans: not a hexose chain) is processed again as glycans of both classes on its clusters without a row, and its rows of
    # such a structure from >= 2 spectra are harmonized across these files like the own rows (aligned RTs, isomer groups, modal structure, top_n_isomers),
    # augmented and finalized per file, and join their file unless they are another charge state of one of its rows; gap filling and the feature table then
    # treat them like any other row. Running the pass on every file once one file has the other class lost on the files without it
    next_cat = None
    for pair in ({'N': ['O', 'free'], 'O': ['N', 'free']}.get(classes[0], []) if len(classes) == 1 and not only else []):
        only_class = lambda g: isinstance(g, str) and enforce_class(g, pair) and not any(enforce_class(g, c) for c in ('N', 'O') if c != pair) and (
            pair != 'free' or set(glycan_to_composition(g)) != {'Hex'})
        only = lambda p: isinstance(p, list) and len(p) > 0 and only_class(p[0][0])
        triggered = [k for k in file_labels if sum(only_class(g) for g in inference_dfs[k][0]['top1_pred']) >= 2]
        pair_rows = []
        if triggered:
            use_pair = glycan_loader.df_glycan
            use_pair = copy.deepcopy(use_pair[use_pair.glycan_type.isin([classes[0], pair])])
            use_pair = use_pair[use_pair[taxonomy_level].apply(lambda x: taxonomy_filter in x)].reset_index(drop = True)
            tasks = [(spectra_filepath_list[file_labels.index(k)], None, {**inference_kwargs, 'glycan_class': [classes[0], pair], 'df_use': None, 'reducing_end_variants': {},
                                                                          '_pair': (pair, list(zip(inference_dfs[k][0].index.values, inference_dfs[k][0]['RT'].values))),
                                                                          **({'_loaded': ms1_paths[k][:-4] + '.pkl'} if ms1_paths[k] else {})}) for k in triggered]
            if n_jobs > 1:
                with ProcessPoolExecutor(max_workers = n_jobs, initializer = _pool_threads, initargs = (max(1, (os.cpu_count() or 1) // n_jobs), on_torch)) as pool:
                    pair_runs = list(pool.map(_batch_inference_file, *zip(*tasks)))
            else:
                pair_runs = [_batch_inference_file(*task) for task in tasks]
            # A file whose run failed here (out of memory) keeps the rows of its own class, as a file that fails the batch's own run is left out, instead of
            # ending the batch
            for k, r in zip(triggered, pair_runs):
                if isinstance(r, Exception):
                    print(f"WARNING: {k} keeps only its {classes[0]}-glycans, as its run with {pair}-glycans could not be processed: {r}")
            pair_rows = [r[0][[only(p) and n >= 2 for p, n in zip(r[0]['predictions'], r[0]['num_spectra'])]].assign(condition_label = k) for k, r in zip(triggered, pair_runs)
                         if not isinstance(r, Exception)]
            pair_rows = [r for r in pair_rows if len(r)]
        if pair_rows:
            pair_rows = concat_files(pair_rows)
            pair_rows['mass_label'] = pair_rows.index.map(mass_labels(pair_rows.index.values))
            pair_cats = assign_categories(aligned_rows(ms1_maxima(pair_rows)), intra_cat_thresh = intra_cat_thresh)
            pair_cats['RT'] = pair_cats.pop('RT_own')
            # (their isomer groups are numbered after the own ones and those of an earlier pass, so no group mixes them)
            next_cat = int(assigned_cats['category_label'].max()) + 1 if next_cat is None else next_cat
            pair_cats['category_label'] += next_cat
            next_cat = int(pair_cats['category_label'].max()) + 1
            isomer_peaks.append(pair_cats[['condition_label', 'mass_label', 'category_label', 'RT', 'ms1_peak']].assign(ms1_peaks = pair_cats.pop('ms1_peaks')))
            pair_cats = pair_cats.drop(columns = 'ms1_peak')
            pair_cats = filter_top_n_isomers(assign_modal_category_prediction(pair_cats), top_n = top_n_isomers, rt_diff = rt_diff)
            neutral = lambda mz, z, file_mode: np.abs(z) * mz - (np.abs(z) - 1) * (-1 if file_mode == 'negative' else 1) * PROTON_MASS
            for file_label, df_pair in pair_cats.groupby('condition_label', sort = False):
                file_mode = file_modes[file_label]
                RUN_CENTER.set(run_centers[file_label])
                df_pair = df_pair.sort_index()
                df_pair = augment_predictions(df_pair, pred_thresh, supplement, experimental, [classes[0], pair], use_pair, file_mode, modification, mass_tag,
                                              filter_out, mass_tolerance, None, sample_prep = sample_prep, max_charge = abs(max_charge) * (-1 if file_mode == 'negative' else 1),
                                              glycans = glycans, sialic_derivatization = sialic_derivatization, trust_header_charge = accurate_ms1s[file_label],
                                              accurate_ms2 = accurate_ms2s[file_label], fragment_tolerance = fragment_tolerances[file_label][0],
                                              fragment_ppm = fragment_tolerances[file_label][1], allowed = allowed)
                if not len(df_pair):
                    continue
                ms1 = None
                if ms1_paths[file_label]:
                    with np.load(ms1_paths[file_label]) as ms1_file:
                        ms1 = (ms1_file['rts'], ms1_file['mzs'], ms1_file['ints'], ms1_file['offsets'])
                df_pair.attrs['late_window'], df_pair.attrs['precursor_calibration'], df_pair.attrs['tof_tof'] = late_windows[file_label], precursor_calibrations[file_label], tof_tofs[file_label]
                df_pair, spectra_pair = finalise_predictions(df_pair, False, file_mode, modification, mass_tag, ppm_thresh, rt_diff, sample_prep = sample_prep,
                                                             glycan_class = glycan_class, mass_tolerance = mass_tolerance, ms1 = ms1, accurate_ms1 = accurate_ms1s[file_label],
                                                             sialic_derivatization = sialic_derivatization, n_jobs = n_jobs, ms1_ppm_floor = ms1_ppm_floors[file_label],
                                                             ion_trap = ion_traps[file_label], xic_details = spectra, run_anion = batch_anion if file_mode == 'negative' else False, allowed = allowed)
                df_out, spectra_out = inference_dfs[file_label]
                own_n, own_rt = neutral(df_out.index.values, df_out['charge'].values, file_mode), df_out['RT'].values
                # (as in wrap_inference: with accurate survey scans, a file's few rows of the other class stay within the largest error of its own rows)
                own_ppm = np.nanmax(df_out['ppm_error'].values.astype(float)) if accurate_ms1s[file_label] and df_out['ppm_error'].notna().any() else np.inf
                keep = [only(p) and not ((np.abs(own_n - neutral(mz, z, file_mode)) < mass_tolerance) & (np.abs(own_rt - rt) < rt_diff)).any() and not e > own_ppm
                        for p, mz, z, rt, e in zip(df_pair['predictions'], df_pair.index.values, df_pair['charge'].values, df_pair['RT'].values, df_pair['ppm_error'].values)]
                df_pair, spectra_pair = df_pair[keep], [x for x, k in zip(spectra_pair, keep) if k]
                if len(df_pair):
                    print(f"{file_label} also holds {pair}-glycans: {len(df_pair)} {pair}-glycan peak(s) added to its {classes[0]}-glycans.")
                    # (the file's attrs, such as its MS1 calibration, stay those of its own rows)
                    attrs, df_pair.attrs = df_out.attrs, {}
                    df_out = pd.concat([df_out, df_pair])
                    df_out.attrs = attrs
                    inference_dfs[file_label] = (df_out, spectra_out + spectra_pair)
    # Consensus of each isomer group that survived clean-up in at least one file, for MS1 gap filling in the others (not of in-source fragments)
    finalized = [v[0][~in_source_rows(v[0], accurate_ms1s[k] and bool(ms1_paths[k]))] for k, v in inference_dfs.items() if not v[0].empty]
    finalized = [v for v in finalized if not v.empty]
    # Rows with a top1_pred first, so every value of a group comes from one row (groupby.first skips NaN column by column), and of those the most confident
    # one (then the first file by name): the file listed first gave the group's gap rows its structure, charge and probabilities, which then depended on the
    # order of the files
    rows = pd.concat(finalized).reset_index().pipe(lambda x: x.assign(RT = x['RT'] + drift(x['RT'], x['condition_label'], x['composition']))) if finalized else None
    master = rows.sort_values(
        ['top1_pred', 'confidence', 'condition_label'], key = lambda s: s.isna() if s.name == 'top1_pred' else -s if s.name == 'confidence' else s, kind = 'stable').groupby(
        ['mass_label', 'category_label']).agg(
        repr_mz = ('m/z', 'median'),
        repr_rt = ('RT', 'median'),
        repr_charge = ('charge', 'first'),
        repr_composition = ('composition', 'first'),
        repr_predictions = ('predictions', 'first'),
        repr_top1 = ('top1_pred', 'first'),
        repr_confidence = ('confidence', 'max'),
        present_in = ('condition_label', set)
    ).reset_index() if finalized else pd.DataFrame(columns = ['present_in', 'repr_confidence'])
    master = master.assign(n_files = master['present_in'].map(len), n_peaks = 1, peak_window = intra_cat_thresh)
    # Isomer groups whose rows sit on neighboring MS1 peaks (rows_apart), each with the peaks of the groups it is apart from: they are gap-filled at the
    # median of their rows' MS1 maxima and within half the way to the nearest of those, and never merged below
    isomer_peaks, neighbors, peak_rts = pd.concat(isomer_peaks), defaultdict(dict), {}
    for m, x in isomer_peaks.groupby('mass_label', sort = False):
        cats = x['category_label'].values
        if len(np.unique(cats)) > 1 and (apart := rows_apart(list(x['ms1_peaks']), x['condition_label'])).any():
            centers = {c: float(np.nanmedian([p[0] if isinstance(p, tuple) else np.nan for p in x['ms1_peaks'][cats == c]])) for c in np.unique(cats[apart.any(axis = 1)])}
            for i, j in zip(*np.nonzero(apart)):
                if cats[i] != cats[j]:
                    neighbors[(m, cats[i])][(m, cats[j])], peak_rts[(m, cats[i])] = centers[cats[j]], centers[cats[i]]
    # An isomer group holds one peak per file, but a file whose survey scans resolve isomers (not ion-trap MS2, as in co_elute below) keeps two rows of one
    # structure apart where the trace between them falls (finalise_predictions), and the group then holds both. For files with accurate survey scans each such
    # peak is gap-filled on its own: at the RT of the file reporting the most of them, missing from the files without a row nearest to it, and searched within
    # half the way to its neighbors (one entry per group, at the median RT, gave a file without MS2 for the group one of the peaks, and a file reporting one
    # of them none of the others)
    peak_master, peaks = master, {}
    resolving = {k for k in file_labels if accurate_ms1s[k] and not ion_traps[k] and ms1_paths[k]}
    if finalized and resolving:
        named = rows[rows['top1_pred'].notna() & rows['condition_label'].isin(resolving)]
        counts = named.groupby(['mass_label', 'category_label', 'condition_label'], observed = True).size()
        for (m, c), n in counts[counts >= 2].groupby(level = [0, 1]):
            most = sorted(n[n == n.max()].index.get_level_values(2))[0]
            rts = np.unique(named.loc[(named['mass_label'] == m) & (named['category_label'] == c) & (named['condition_label'] == most), 'RT'].values.astype(float))
            if len(rts) < 2:
                continue
            group = rows[(rows['mass_label'] == m) & (rows['category_label'] == c)]
            nearest = np.abs(group['RT'].values.astype(float)[:, None] - rts[None, :]).argmin(axis = 1)
            space = np.diff(rts)
            windows = np.minimum(intra_cat_thresh, 0.5 * np.minimum(np.r_[np.inf, space], np.r_[space, np.inf]))
            peaks[(m, c)] = [(rt, set(group['condition_label'].values[nearest == k]), w) for k, (rt, w) in enumerate(zip(rts, windows))]
    if peaks or neighbors:
        entries = []
        for r in master.to_dict('records'):
            key = (r['mass_label'], r['category_label'])
            # (no less than the 0.15 min within which the runs' clocks agree: 0.07 min beside a group 0.14 min away missed a peak of up to 17% in five runs)
            half = min([intra_cat_thresh] + [max(0.5 * abs(rt - peak_rts[key]), 0.15) for rt in neighbors[key].values()]) if key in neighbors else intra_cat_thresh
            entries.extend([{**r, 'repr_rt': rt, 'present_in': files, 'n_peaks': len(peaks[key]), 'peak_window': min(w, half)} for rt, files, w in peaks[key]] if key in peaks else
                           [{**r, 'repr_rt': peak_rts[key], 'n_peaks': 2, 'peak_window': half}] if key in neighbors else [r])
        peak_master = pd.DataFrame(entries, columns = master.columns)
    for file_label, spectra_filepath in zip(file_labels, spectra_filepath_list):
        df_out, spectra_out = inference_dfs[file_label]
        file_mode = file_modes[file_label]
        RUN_CENTER.set(run_centers[file_label])
        # Cross-file MS1 gap filling: propagate isomer groups to files without MS2 for them when MS1 shows their peak
        # (only groups seen in a file of this ion mode: the m/z of the other mode's ions means nothing in this file's MS1). From 10 files on, only groups
        # that at least two files report: the gap rows of single-file groups pile up with batch size and replicate runs disagree on them (detection
        # Jaccard of technical replicates 0.72 at 12 runs, 0.65 at 91, against 0.72-0.74 at every size with two). And only groups whose structure a file with MS2
        # holds more likely right than wrong (calibrated confidence >= 0.5): a gap row has no spectrum of its own and is only as right as the rows it copies, and
        # below 0.5 those are mostly peaks without that glycan, whose MS1 peak the gap search finds all the same (gap rows of such groups matched their glycan in
        # a quarter to a third of cases, those of the other groups in about half). And not where the runs keep no common clock: runs whose shared glycans
        # (anchors) scatter by more than a minute around any drift (other LC set-ups or columns), with no run aligned, tell no RT at which a group of one run
        # elutes in another (gap rows of such batches matched their glycan in under a third of cases); runs with too few anchors to tell (a dilution series'
        # most dilute run) keep their gap rows
        source = peak_master if accurate_ms1s[file_label] and df_out.attrs.get('ms1_calibration') else master
        missing = source[np.array([file_label not in s and any(file_modes[f] == file_mode for f in s) and n >= (2 if len(file_labels) >= 10 else 1)
                                   for s, n in zip(source['present_in'], source['n_files'])], dtype = bool) & ~(source['repr_confidence'] < 0.5)] if rt_shift or not scattered else source.iloc[:0]
        ms1 = None
        if ms1_paths[file_label] and not missing.empty:
            with np.load(ms1_paths[file_label]) as ms1_file:
                ms1 = (ms1_file['rts'], ms1_file['mzs'], ms1_file['ints'], ms1_file['offsets'])
            theo_mzs = [(mass_check(mz, top1, mode = file_mode, modification = modification, mass_tag = mass_tag,
                                    sample_prep = sample_prep, mass_tolerance = mass_tolerance, sialic_derivatization = sialic_derivatization) or [mz])[0] if isinstance(top1, str) else mz
                        for mz, top1 in zip(missing['repr_mz'], missing['repr_top1'])]
            # Look for the apex within intra_cat_thresh of the group's consensus RT, on the monoisotopic trace: around the consensus m/z within the mass tolerance on
            # ion-trap survey scans, which cannot tell a glycan from an ion within half a spacing of it; with accurate survey scans at the glycan's own m/z within the
            # file's calibration window, as the 0.5 m/z window summed every ion near it into a peak of its own (an envelope test below then confirms the glycan)
            calibration = df_out.attrs.get('ms1_calibration') if accurate_ms1s[file_label] else None
            _, apex_rts, apex_ints, is_peak = extract_xic_areas(ms1, theo_mzs if calibration else missing['repr_mz'].values, file_rt(missing['repr_rt'].values, file_label, missing['repr_composition'].values),
                                                                mz_tolerance = mass_tolerance, search_window = intra_cat_thresh,
                                                                isotopes = 0, mz_calibration = calibration or (0, mass_tolerance))
            for i in np.flatnonzero(missing['peak_window'].values.astype(float) < intra_cat_thresh):
                _, apex_rts[i:i + 1], apex_ints[i:i + 1], is_peak[i:i + 1] = extract_xic_areas(
                    ms1, np.array([theo_mzs[i] if calibration else missing['repr_mz'].iat[i]]), file_rt(missing['repr_rt'].values[i:i + 1], file_label, missing['repr_composition'].values[i:i + 1]),
                    mz_tolerance = mass_tolerance, search_window = float(missing['peak_window'].iat[i]), isotopes = 0, mz_calibration = calibration or (0, mass_tolerance))
            # Then quantify that peak exactly like the MS2 rows of this file, so both share one abundance scale
            # with the other charge states the neutral mass allows, as finalise_predictions quantifies the MS2 rows
            z_max = int(max(np.abs(missing['repr_charge']).max(), np.abs(df_out['charge']).max() if len(df_out) else 1))
            other_charges = [[z for z in range(1, z_max + 1) if z != abs(int(z0)) and (mz - (-1 if file_mode == 'negative' else 1) * PROTON_MASS) * abs(z0) >= {1: 0, 2: 900, 3: 1500}.get(z, 3500)]
                             for mz, z0 in zip(theo_mzs, missing['repr_charge'])]
            details = [] if spectra else None
            areas = extract_xic_areas(ms1, theo_mzs, np.where(np.isnan(apex_rts), file_rt(missing['repr_rt'].values, file_label, missing['repr_composition'].values), apex_rts),
                                      charges = missing['repr_charge'].values, mz_tolerance = mass_tolerance,
                                      mz_calibration = df_out.attrs.get('ms1_calibration'), sample_prep = sample_prep,
                                      glycans = missing['repr_top1'].tolist(), other_charges = other_charges, mode = file_mode, details = details,
                                      adduct_ions = [anion_adduct_ions([abs(int(z0))] + c, batch_anion) for z0, c in zip(missing['repr_charge'], other_charges)] if batch_anion and file_mode == 'negative' else None,
                                      adduct_peak = True)
            # Only fill with a genuine peak at least as intense as the weakest precursor that got MS2 in this file,
            # and never with the peak of a feature that already has MS2 in this file
            own = all_ms2[all_ms2['condition_label'] == file_label]
            # (in windows as wide as the gap search's: the observed precursors carry the file's offset)
            own_apex = extract_xic_areas(ms1, own.index.values, own['RT'].values, mz_tolerance = mass_tolerance,
                                         search_window = rt_diff, isotopes = 0,
                                         mz_calibration = (0, calibration[1]) if calibration else (0, mass_tolerance))[2] if len(own) else np.zeros(0)
            floor = own_apex[own_apex > 0].min() if (own_apex > 0).any() else 0
            own_rts, own_peaks = defaultdict(list), {}
            for m, c, rt, peak in isomer_peaks.loc[isomer_peaks['condition_label'] == file_label, ['mass_label', 'category_label', 'RT', 'ms1_peak']].itertuples(index = False):
                own_rts[m].append((rt, (m, c)))
                own_peaks.setdefault((m, c), []).append(peak)
            # A glycan this file reports at another charge state already holds the area of this one (finalise_predictions adds co-eluting charge states)
            comp_rts = defaultdict(list)
            for c, rt, m, cat in zip(df_out['composition'], df_out['RT'], df_out['mass_label'], df_out['category_label']) if len(df_out) else []:
                if isinstance(c, dict):
                    comp_rts[stringify_dict(c)].append((rt, (m, cat)))
            # A gap peak k/z above a co-eluting precursor of this file at least a quarter as intense (k = 1-3, same charge) is that precursor's 13C isotope peak
            # (the gap's monoisotopic window then also holds the precursor's own M, so its apex can be twice the precursor's or more for large z = 2 glycans):
            # replacing one Neu5Ac by two dHex adds 1.02 Da, so many compositions sit there. Of the gap rows of one composition (at any charge) on one peak
            # only the most intense stays (ion traps scatter a precursor over several m/z clusters, and each of them would fill that peak again)
            own_z = np.abs(own['charge'].values.astype(float)) if len(own) else np.zeros(0)
            # A file holds the glycan classes its own MS2 rows show: a gap row of a class none of them has (an O-glycan in the N-glycan release of a sample whose
            # O-glycan release is in the batch) is another ion at its mass
            own_classes = {c for t in set(df_out['top1_pred']) if isinstance(t, str) for c in ('N', 'O', 'free') if enforce_class(t, c)} if len(df_out) else set()
            keep, gap_rts = np.zeros(len(missing), dtype = bool), defaultdict(list)

            def resolved(i, t1, t2):
                # Two peaks of the gap row's ion, as finalise_predictions keeps them apart: its survey-scan trace (3-scan medians, in the window of the envelope
                # test) falls below half the lower of its maxima within 0.1 min of either RT on the way between them
                center = theo_mzs[i] + calibration[0]
                width = max(calibration[1], 5e-6 * center)
                s0, s1 = int(np.searchsorted(ms1[0], min(t1, t2) - 0.1)), int(np.searchsorted(ms1[0], max(t1, t2) + 0.1, side = 'right'))
                if s1 - s0 < 3:
                    return False
                trace = median3(np.array([ms1[2][ms1[3][s]:ms1[3][s + 1]][np.abs(ms1[1][ms1[3][s]:ms1[3][s + 1]] - center) <= width].sum() for s in range(s0, s1)]))
                a, b = np.flatnonzero(np.abs(ms1[0][s0:s1] - min(t1, t2)) <= 0.1), np.flatnonzero(np.abs(ms1[0][s0:s1] - max(t1, t2)) <= 0.1)
                if not len(a) or not len(b):
                    return False
                a, b = a[np.argmax(trace[a])], b[np.argmax(trace[b])]
                return bool(b > a + 1 and trace[a + 1:b].min() < 0.5 * min(trace[a], trace[b]))

            for i in np.argsort(-np.nan_to_num(np.asarray(areas, dtype = float)), kind = 'stable'):
                row, apex_rt = missing.iloc[i], apex_rts[i]
                apart, key = bool(calibration) and row['n_peaks'] > 1, (row['mass_label'], row['category_label'])
                # (a row of a neighboring isomer peak stands at its trigger times, which can lie between the two peaks: its MS1 maximum tells them apart)
                taken = lambda r, k: abs(r - apex_rt) <= rt_diff and not (apart and (min((abs(p - apex_rt) for p in own_peaks.get(k, []) if p == p), default = np.inf) > 0.1 if k in neighbors.get(key, {})
                                                                                     else resolved(i, r, apex_rt)))
                if not is_peak[i] or apex_ints[i] < floor or any(taken(r, k) for r, k in own_rts.get(row['mass_label'], [])):
                    continue
                if own_classes and isinstance(row['repr_top1'], str) and not any(enforce_class(row['repr_top1'], c) for c in own_classes) and any(
                        enforce_class(row['repr_top1'], c) for c in ('N', 'O', 'free')):
                    continue
                # With accurate survey scans the apex has to show the glycan's isotope envelope (M..M+3 of its formula, dot product >= 0.9 over the survey scans around
                # it, as match between runs takes analytes in MaillardMorsels): the narrow window alone takes any centroid there
                if calibration and isinstance(row['repr_composition'], dict) and envelope_dotp(ms1, theo_mzs[i], abs(int(row['repr_charge'])) or 1, apex_rt, isotope_distribution(get_formula(
                        plain_composition(row['repr_composition']), sample_prep = DEUTERATED_PREPS.get(sample_prep, sample_prep)), 4),
                        mz_calibration = calibration, ppm = max(10.0, calibration[1] / theo_mzs[i] * 1e6)) < 0.9:
                    continue
                z = abs(int(row['repr_charge'])) or 1
                # ... and no isotope peak of a lighter ion that got no MS2 here (the rule below catches those that did), in windows as wide as the search's
                center, spacing = (theo_mzs[i] + calibration[0]) if calibration else row['repr_mz'], ISOTOPE_SPACING / z
                width = max(calibration[1], 5e-6 * center) if calibration and calibration[1] < 0.2 * spacing else 0.5 * spacing
                if lighter_ion_isotope(ms1, center, z, apex_rt, width):
                    continue
                # On ion-trap survey scans, whose window holds every ion within half a spacing of the glycan's m/z, the glycan's M+1 trace has to follow its M trace
                # over the survey scans within 0.5 min of the apex (Pearson r >= 0.95, windows of half a spacing around its calibrated m/z): the peak found there was
                # mostly another ion or background otherwise (accurate survey scans made ion-trap-like: 28% of these rows were the glycan, 82% with the test, and its
                # abundance within 2x of the accurate one for 59% -> 90%). Ion traps merge the M and M+1 of a multiply charged ion into one centroid between them in
                # some scans (a fifth of the peak scans at z = 2, half where the ion is the scan's base peak), which the windows put wholly into M: a peak also stays
                # where traces that share each centroid between its two nearest isotope positions, averaged over three scans, correlate (r >= 0.97), with M+1 / M over
                # the peak's scans 0.71-1.41x the formula's, at most half of that signal between the isotope positions (a lone ion there counts for M and M+1
                # alike) and at most a fifth of M one spacing below (a lighter ion's 13C peak): known glycans passing at z = 2 23% -> 44%, at the same simulated precision
                if not calibration:
                    shift, spacing = (df_out.attrs.get('ms1_calibration') or (0, mass_tolerance))[0], ISOTOPE_SPACING / z
                    s0, s1 = int(np.searchsorted(ms1[0], apex_rt - 0.5)), int(np.searchsorted(ms1[0], apex_rt + 0.5, side = 'right'))
                    traces, shared, between = np.zeros((2, max(s1 - s0, 0))), np.zeros((3, max(s1 - s0, 0))), np.zeros((2, max(s1 - s0, 0)))
                    for j, s in enumerate(range(s0, s1)):
                        cum = np.concatenate([[0.0], np.cumsum(ms1[2][ms1[3][s]:ms1[3][s + 1]], dtype = np.float64)])
                        bounds = np.searchsorted(ms1[1][ms1[3][s]:ms1[3][s + 1]], theo_mzs[i] + shift + spacing * np.array([-0.5, 0.5, 1.5]))
                        traces[:, j] = cum[bounds[1:]] - cum[bounds[:-1]]
                        lo, hi = ms1[3][s] + np.searchsorted(ms1[1][ms1[3][s]:ms1[3][s + 1]], theo_mzs[i] + shift + spacing * np.array([-2, 2]))
                        u, intensity = (ms1[1][lo:hi] - theo_mzs[i] - shift) / spacing, ms1[2][lo:hi]
                        shared[:, j] = (intensity * np.clip(1 - np.abs(u - np.array([[-1], [0], [1]])), 0, None)).sum(axis = 1)
                        between[:, j] = intensity[(u > 0.25) & (u < 0.75)].sum(), intensity[(u >= -0.5) & (u < 1.5)].sum()
                    if s1 - s0 < 5:
                        continue
                    if not ((traces.std(axis = 1) > 0).all() and np.corrcoef(traces)[0, 1] >= 0.95):
                        peak = shared[1] >= 0.3 * shared[1].max()
                        distribution = isotope_distribution(get_formula(plain_composition(row['repr_composition']), sample_prep = DEUTERATED_PREPS.get(sample_prep, sample_prep)),
                                                            2) if isinstance(row['repr_composition'], dict) else None
                        smoothed = np.array([np.convolve(x, np.ones(3) / 3, mode = 'same') for x in shared[1:]])
                        if (distribution is None or not (smoothed.std(axis = 1) > 0).all() or np.corrcoef(smoothed)[0, 1] < 0.97 or
                                not 0.71 <= shared[2][peak].sum() / shared[1][peak].sum() * distribution[0] / distribution[1] <= 1.41 or
                                not between[0][peak].sum() <= 0.5 * between[1][peak].sum() > 0 or shared[0][peak].sum() > 0.2 * shared[1][peak].sum()):
                            continue
                near = (own_z == z) & (np.abs(own['RT'].values - apex_rt) <= rt_diff) & (own_apex >= 0.25 * apex_ints[i]) if len(own) else np.zeros(0, dtype = bool)
                if any((np.abs(row['repr_mz'] - own.index.values[near] - k * 1.00336 / z) <= mass_tolerance / 2).any() for k in (1, 2, 3)):
                    continue
                if isinstance(row['repr_composition'], dict):
                    ck = stringify_dict(row['repr_composition'])
                    if any(taken(r, k) for r, k in comp_rts.get(ck, []) + gap_rts[ck]):
                        continue
                    gap_rts[ck].append((apex_rt, key))
                    own_peaks.setdefault(key, []).append(apex_rt)
                keep[i] = True
            gaps = [{
                'm/z': row['repr_mz'],
                'top1_pred': row['repr_top1'],
                'predictions': row['repr_predictions'],
                'composition': row['repr_composition'],
                'num_spectra': 0,
                'charge': row['repr_charge'],
                'RT': round(apex_rt, 2),
                'rel_abundance': area,
                'evidence': 'ms1_only',
                'condition_label': file_label,
                'mass_label': row['mass_label'],
                'category_label': row['category_label'],
                'GlyTouCan_ID': glytoucan_mapping.get(row['repr_top1'], ''),
                'ppm_error': np.nan,
                'notes': 'MS1 signal only; structure from the MS2 spectra of ' + ', '.join(sorted(row['present_in'])[:3]) + (
                    f", and {len(row['present_in']) - 3} more run{'s' if len(row['present_in']) > 4 else ''}" if len(row['present_in']) > 3 else ''),
                **({'xic': [record]} if spectra else {})}
                for (_, row), area, apex_rt, record, k in
                zip(missing.iterrows(), areas, apex_rts, details or [None] * len(missing), keep) if k]
            if gaps:
                gap_df = pd.DataFrame(gaps).set_index('m/z')
                # (the file's attrs, such as its MS1 calibration and anion, stay those of its own rows: concat drops attrs that its frames do not share)
                attrs = df_out.attrs
                df_out = pd.concat([df_out, gap_df]) if not df_out.empty else gap_df
                df_out.attrs = attrs
                spectra_out = spectra_out + [None] * len(gaps)
        # Glycans of the user's transition list that the file reports neither by spectra nor by gap filling, from its survey scans; each joins the isomer
        # group of its composition nearest in RT (within intra_cat_thresh), else is a group of its own (category -1 - its entry), one across the files
        if transitions and not ms1_paths[file_label] and file_label not in surveys:
            print(f"WARNING: {file_label} has no survey scans, so its transition list cannot be quantified.")
        if transitions and ms1_paths[file_label] and file_label not in surveys:
            if ms1 is None:
                with np.load(ms1_paths[file_label]) as ms1_file:
                    ms1 = (ms1_file['rts'], ms1_file['mzs'], ms1_file['ints'], ms1_file['offsets'])
            df_transitions, reported, missed = quantify_transitions(df_out, transitions, ms1, file_mode, modification = modification, mass_tag = mass_tag, sample_prep = sample_prep,
                                                                    mass_tolerance = mass_tolerance, mz_calibration = df_out.attrs.get('ms1_calibration'),
                                                                    accurate_ms1 = accurate_ms1s[file_label], sialic_derivatization = sialic_derivatization,
                                                                    max_charge = abs(max_charge), run_anion = batch_anion, xic = spectra)
            print(f"{file_label}: of {len(transitions)} transitions, {len(df_transitions)} quantified from the survey scans, {len(reported)} reported by spectra or gap filling" + (
                f"; no peak within its window: {', '.join(missed[:10])}{', ...' if len(missed) > 10 else ''}" if missed else '') + '.')
            if len(df_transitions):
                # (entries of one name, such as two isomers of one composition listed without names, are told apart by their entry: keyed by name, both rows took
                # the last entry's feature, which summed them, and by the list RT nearest the row's, both took one entry where the run elutes them later)
                labels = []
                for mz, comp, rt, t in zip(df_transitions.index, df_transitions['composition'], df_transitions['RT'], df_transitions.attrs['entries']):
                    near = master[[isinstance(c, dict) and isinstance(comp, dict) and plain_composition(c) == plain_composition(comp) for c in master['repr_composition']]] if len(master) else master
                    gap = np.abs(file_rt(near['repr_rt'].values, file_label, near['repr_composition'].values) - rt) if len(near) else np.zeros(0)
                    labels.append((near['mass_label'].iloc[int(np.argmin(gap))], near['category_label'].iloc[int(np.argmin(gap))]) if len(gap) and gap.min() <= intra_cat_thresh else (
                        round(float(mz), 4), -1 - t))
                df_transitions = df_transitions.assign(condition_label = file_label, mass_label = [m for m, _ in labels], category_label = [c for _, c in labels])
                attrs = df_out.attrs
                df_out = pd.concat([df_out, df_transitions]) if not df_out.empty else df_transitions
                df_out.attrs = attrs
                spectra_out = spectra_out + [None] * len(df_transitions)
        # MS2 of the row in this file, or only MS1 signal (a gap filled above)
        df_out['evidence'] = np.where(df_out['num_spectra'].values.astype(float) > 0, 'ms2', 'ms1_only')
        glycans = ~in_source_rows(df_out, accurate_ms1s[file_label] and bool(ms1_paths[file_label]))
        if 'rel_abundance' in df_out.columns and df_out['rel_abundance'][glycans].sum() > 0:
            df_out.insert(df_out.columns.get_loc('rel_abundance'), 'abundance', df_out['rel_abundance'].values)
            df_out['rel_abundance'] = df_out['rel_abundance'] / df_out['rel_abundance'][glycans].sum() * 100
        if plot_glycans and not df_out.empty:
            from glycowork.motif.draw import plot_glycans_excel
            plot_glycans_excel(df_out.drop(columns = ['ms3'], errors = 'ignore').reset_index(),
                               os.path.splitext(spectra_filepath)[0] + '_output.xlsx',
                               glycan_col_num = 'top1_pred')
        # (the run's activation and fragment tolerance in Da and ppm (None: Da alone), with which the app and the batch report annotate its spectra, and
        # whether accurate survey scans were read, by which the report tells the in-source fragments kept (in_source_rows))
        # (and the offset of an uncalibrated run, as in wrap_inference)
        df_out.attrs.update(activation = activations[file_label], fragment_tolerance = annotation_tolerances[file_label], mz_offset = mz_offsets[file_label],
                            accurate_survey = accurate_ms1s[file_label] and bool(ms1_paths[file_label]))
        # MS3 spectra are output like the MS2 spectra, only with spectra=True
        inference_dfs[file_label] = (df_out, spectra_out) if spectra else df_out.drop(columns = ['ms3'], errors = 'ignore')
    all_outputs = [d for d in (v[0] if spectra else v for v in inference_dfs.values()) if not d.empty]
    # A feature is one composition of an isomer group: an m/z cluster can hold isobars that ion traps cannot tell apart (Hex4 [M-H]- 667.23 and a sulfated
    # HexHexNAc2 667.18 at one RT, each in some of the runs), and a feature per group had taken the group's first composition and structure for both, summed
    # their abundances and judged its flags over both. A row without a composition counts for the group's composition that the most files report
    group_keys = ['mass_label', 'category_label', 'comp_key']
    # (rows with a structure first, the most confident first, then by file name: a feature's structure, charge and composition, and the composition its rows
    # without one count for, came from the file listed first)
    all_outputs = pd.concat(all_outputs).reset_index().sort_values(['top1_pred', 'confidence', 'condition_label'], key = lambda s: s.isna() if s.name == 'top1_pred' else
                                                                    -s if s.name == 'confidence' else s, kind = 'stable') if all_outputs else pd.DataFrame()
    if not all_outputs.empty:
        all_outputs['comp_key'] = [stringify_dict(c) if isinstance(c, dict) else None for c in all_outputs['composition']]
        majority = all_outputs.groupby(group_keys, sort = False)['condition_label'].nunique().sort_values(ascending = False, kind = 'stable').reset_index().drop_duplicates(group_keys[:2])
        majority = dict(zip(zip(majority.mass_label, majority.category_label), majority.comp_key))
        all_outputs['comp_key'] = [k if k is not None else majority.get((m, c), '') for k, m, c in zip(all_outputs['comp_key'], all_outputs.mass_label, all_outputs.category_label)]
        # An in-source fragment that a file with accurate survey scans reports is a feature of its own (flagged below): other files may hold the glycan
        # itself at that RT, whose feature keeps only their rows, as when such fragments were dropped
        insource = np.array([accurate_ms1s[f] and bool(ms1_paths[f]) for f in all_outputs['condition_label']], dtype = bool) & all_outputs['notes'].fillna('').astype(str).str.contains(
            FLAG_NOTES['in-source fragment'], regex = False).values
        all_outputs['comp_key'] = [k + ' in-source' if s else k for k, s in zip(all_outputs['comp_key'], insource)]
    # An isomer group without a structure in any file is a feature by its composition, as the per-file tables report it, where MS2 shows it in some file
    # (sulfated and sialylated O-glycans the model cannot name were dropped from the feature table, up to 12% of a run) or the user's transition list names
    # it; a group with neither goes
    if not all_outputs.empty:
        named = all_outputs.groupby(group_keys)['top1_pred'].transform('count') > 0
        seen = ((all_outputs['evidence'] != 'ms1_only') | all_outputs['notes'].fillna('').astype(str).str.startswith(TRANSITION_NOTE)).groupby(
            [all_outputs[k] for k in group_keys]).transform('any')
        all_outputs = all_outputs[named | ((all_outputs['comp_key'] != '') & seen)]
    if all_outputs.empty:
        ms1_dir.cleanup()
        empty = pd.DataFrame(columns = ['top1_pred', 'm/z', 'RT', 'charge', 'composition', 'GlyTouCan_ID', 'n_files_ms2', 'flag'] + file_labels + [f'evidence_{k}' for k in file_labels])
        if surveys:
            empty, filled = with_maldi(empty, {k: v[0] if spectra else v for k, v in inference_dfs.items()})
            inference_dfs = {k: (v, inference_dfs[k][1] + [None] * (len(v) - len(inference_dfs[k][1]))) if spectra else v for k, v in filled.items()}
        empty.attrs['overrides'] = overrides
        return empty, inference_dfs
    # Feature table: one row per composition of an isomer group with its consensus annotation, then abundance and evidence per file
    # Without any intensities (e.g., only .mgf files), spectrum counts stand in for abundances; a file without them in a batch of files with them (an .mgf
    # beside .mzML files) gives its spectrum counts as shares of its spectra in percent, the scale of rel_abundance (its features read 0 otherwise)
    value_col = 'rel_abundance' if 'rel_abundance' in all_outputs.columns else 'num_spectra'
    if value_col == 'rel_abundance' and (unweighed := all_outputs.groupby('condition_label')['rel_abundance'].transform('count').values == 0).any():
        shares = all_outputs['num_spectra'] / all_outputs.groupby('condition_label')['num_spectra'].transform('sum') * 100
        all_outputs = all_outputs.assign(rel_abundance = np.where(unweighed, shares, all_outputs['rel_abundance']))
    # One glycan stays one feature when files report it at different charge states or in neighboring m/z clusters: groups with the same structure, RTs
    # within intra_cat_thresh and no file in common join the group seen in the most files, which supplies m/z, RT and charge
    aligned = all_outputs['RT'].values + drift(all_outputs['RT'], all_outputs['condition_label'], all_outputs['composition'])
    groups = all_outputs.assign(RT = aligned).groupby(group_keys).agg(
        top1 = ('top1_pred', 'first'), rt = ('RT', 'median'), files = ('condition_label', set), charge = ('charge', 'first')).reset_index()
    groups = groups.assign(n = groups['files'].map(len)).sort_values('n', ascending = False, kind = 'stable')
    target = {}
    for _, grp in groups[groups['top1'].notna()].groupby(['top1', groups['comp_key'].str.endswith(' in-source')]):
        kept = []
        for key, rt, files in zip(zip(grp.mass_label, grp.category_label, grp.comp_key), grp.rt, grp.files):
            hit = next((k for k in kept if abs(k[1] - rt) <= intra_cat_thresh and not (k[2] & files) and not (k[3] & set(neighbors.get(key[:2], {})))), None)
            if hit:
                hit[2].update(files)
                hit[3].add(key[:2])
                target[key] = hit[0]
            else:
                kept.append([key, rt, set(files), {key[:2]}])
    # Then a glycan's charge states join by composition, as combine_charge_states joins them in each file: the isomer named from a z = 1 and a z = 2 spectrum
    # of one glycan can differ, and a glycan each file reports at one charge had stayed two features with complementary files (a disialylated core 2 named
    # sialyl Lewis X at z = 1 in 16 runs, sialyl Lewis A at z = 2 in 56 others, at one RT). A merged group joins the group of its composition with a structure,
    # then seen in the most files, within intra_cat_thresh that has no file in common and no group of its charge yet, where the two co-elute: within
    # intra_cat_thresh after drift correction also lie isomers 0.4-0.9 min apart that files fragmented at different charges (N-glycans on PGC, C18 and
    # HILIC, permethylated N-glycans on C18), which had become one feature under one of their structures
    ms2_rows = all_outputs[all_outputs['evidence'] != 'ms1_only']
    rows_of = defaultdict(list)
    for key, label, rt, mz, charge in zip(zip(ms2_rows.mass_label, ms2_rows.category_label, ms2_rows.comp_key), ms2_rows['condition_label'], ms2_rows['RT'],
                                         ms2_rows['m/z'], ms2_rows['charge']):
        rows_of[target.get(key, key)].append((label, rt, mz, charge))

    def co_elute(a, b):
        # A glycan's charge states are ions of one molecule and peak together, while an isomer peaks at its own RT: in each file whose survey scans resolve
        # isomers and whose rows stand on their MS1 peaks (not ion-trap MS2, whose rows stand at trigger times, as in combine_charge_states), the
        # other group's ion peaks at the MS1 maximum an MS2 row's own ion climbs to from the row's RT: there it stands at no less than 0.4 of its highest
        # maximum within intra_cat_thresh, and does not fall below half that level on the way to it (each isomer can show at both charges, the larger
        # one nearby); 3-scan means, and a maximum the survey scans show in fewer than 3 of its 5 scans (sporadic hits of a weak ion) is no evidence
        for rows, other in ((rows_of[a], rows_of[b]), (rows_of[b], rows_of[a])):
            ions = [float(np.median([m for _, _, m, z in other if z == charge])) for charge in {r[3] for r in other}]
            for label in {r[0] for r in rows if accurate_ms1s[r[0]] and not ion_traps[r[0]] and ms1_paths[r[0]]}:
                with np.load(ms1_paths[label]) as ms1_file:
                    ms1 = (ms1_file['rts'], ms1_file['mzs'], ms1_file['ints'], ms1_file['offsets'])
                for _, rt, mz, _ in (r for r in rows if r[0] == label):
                    times = ms1[0][np.searchsorted(ms1[0], rt - 2 * intra_cat_thresh):np.searchsorted(ms1[0], rt + 2 * intra_cat_thresh)]
                    if len(times) < 5:
                        continue
                    raws = [ion_trace(ms1, m, rt, half_width = 2 * intra_cat_thresh) for m in [mz] + ions]
                    traces = [np.convolve(np.pad(x, 1, mode = 'edge'), np.ones(3) / 3, mode = 'valid') for x in raws]
                    apex = int(np.argmin(np.abs(times - rt)))
                    while 0 < apex < len(times) - 1 and max(traces[0][apex - 1], traces[0][apex + 1]) > traces[0][apex]:
                        apex += 1 if traces[0][apex + 1] > traces[0][apex - 1] else -1
                    near = np.flatnonzero(np.abs(times - times[apex]) <= intra_cat_thresh)
                    for raw, smooth in zip(raws[1:], traces[1:]):
                        peak = int(near[np.argmax(smooth[near])])
                        if np.count_nonzero(raw[max(peak - 2, 0):peak + 3]) >= 3 and (smooth[apex] < 0.4 * smooth[peak] or
                                                                                      smooth[min(apex, peak):max(apex, peak) + 1].min() < 0.5 * smooth[apex]):
                            return False
        return True

    roots = {}
    for key, rt, files, charge in zip(zip(groups.mass_label, groups.category_label, groups.comp_key), groups.rt, groups.files, groups.charge):
        root = target.get(key, key)
        entry = roots.setdefault(root, [root, rt, set(), set(), False])
        if root == key:
            entry[1] = rt
        entry[2].update(files)
        entry[3].add(charge)
    for key, top1 in zip(zip(groups.mass_label, groups.category_label, groups.comp_key), groups.top1):
        roots[target.get(key, key)][4] |= isinstance(top1, str)
    by_comp = {}
    for root, rt, files, charges, named in sorted(roots.values(), key = lambda e: (not e[4], -len(e[2]))):
        if not root[2] or root[2].endswith(' in-source'):
            continue
        kept = by_comp.setdefault(root[2], [])
        hit = next((k for k in kept if abs(k[1] - rt) <= intra_cat_thresh and not (k[2] & files) and not (k[3] & charges) and co_elute(k[0], root)), None)
        if hit:
            hit[2].update(files)
            hit[3].update(charges)
            rows_of[hit[0]].extend(rows_of[root])
            target.update({k: hit[0] for k, v in list(target.items()) if v == root})
            target[root] = hit[0]
        else:
            kept.append([root, rt, set(files), set(charges)])
    # Removed once the MS1 data is not needed any more (the charge-state merge above reads it), as an implicit clean-up raises a ResourceWarning
    ms1_dir.cleanup()
    keys = list(zip(all_outputs.mass_label, all_outputs.category_label, all_outputs.comp_key))
    rep = np.array([k not in target for k in keys], dtype = bool)
    merged = [target.get(k, k) for k in keys]
    all_outputs = all_outputs.assign(mass_label = [k[0] for k in merged], category_label = [k[1] for k in merged], comp_key = [k[2] for k in merged])
    # A feature's RT is on the reference file's clock, on which its isomer groups were formed and merged: the files' own RTs differ by their drift, and
    # their median had put features up to minutes off that clock and listed isomers of drifting runs out of their order
    combined_batch = all_outputs[rep].assign(RT = aligned[rep]).groupby(group_keys).agg(top1_pred = ('top1_pred', 'first'), mz = ('m/z', 'median'),
                                                         RT = ('RT', 'median'), charge = ('charge', 'first'),
                                                         composition = ('composition', 'first'),
                                                         GlyTouCan_ID = ('GlyTouCan_ID', 'first'))
    combined_batch['n_files_ms2'] = all_outputs[all_outputs['evidence'] != 'ms1_only'].groupby(group_keys)[
        'condition_label'].nunique().reindex(combined_batch.index, fill_value = 0)
    # A feature that most of its runs with MS2 note as an in-source fragment, a peeling product, a glucose oligomer, or a structure outside the run's
    # classes (FLAG_NOTES; structures of every class a run lists are not noted) is flagged: it stays in the table, and group comparisons leave it out
    ms2_rows = all_outputs[all_outputs['evidence'] != 'ms1_only']
    notes = ms2_rows['notes'].fillna('').astype(str) if 'notes' in ms2_rows.columns else pd.Series('', index = ms2_rows.index)
    flagged = ms2_rows[group_keys].assign(**{k: notes.str.contains(text, regex = False) for k, text in FLAG_NOTES.items()}).groupby(group_keys).mean().reindex(
        combined_batch.index, fill_value = 0) >= 0.5
    combined_batch['flag'] = ['; '.join(k for k, f in zip(FLAG_NOTES, row) if f) for row in flagged[list(FLAG_NOTES)].values]
    if 'reducing_end' in all_outputs.columns:
        # an ethyl glycoside (or other reducing-end variant) is a feature of its own, at its own m/z
        combined_batch['reducing_end'] = all_outputs[rep].groupby(group_keys)['reducing_end'].first().reindex(combined_batch.index)
    abundances = all_outputs.pivot_table(index = group_keys, columns = 'condition_label', values = value_col,
                                         aggfunc = 'sum')
    evidence = all_outputs.pivot_table(index = group_keys, columns = 'condition_label', values = 'evidence',
                                       aggfunc = 'first')
    # Every input file keeps its columns, even without any feature, so they can serve as groups downstream
    combined_batch = combined_batch.join(abundances.reindex(columns = file_labels)).join(
        evidence.reindex(columns = file_labels).add_prefix('evidence_'))
    combined_batch = combined_batch.rename(columns = {'mz': 'm/z'})
    combined_batch = combined_batch.iloc[np.argsort(mz_order(combined_batch['m/z'], combined_batch['RT'], combined_batch['charge'].values,
                                                             combined_batch['composition'].tolist()))].reset_index(drop = True)
    # Each aligned file's drift (fit_rt_drift's model, plain floats), by which a reader finds a feature in that file's own RTs (glycan_report's searches,
    # the app's rows of a feature): a feature's RT R lies at T in the file where T + rt_drift(model, [T], [its acidic residues]) = R; and the file whose
    # clock the RTs are on, which the report and the app name (None where no file was aligned, and the RTs are the medians of the files' own)
    combined_batch.attrs['rt_drift'] = {k: tuple(float(x) for x in model) for k, model in rt_shift.items()}
    combined_batch.attrs['rt_reference'] = str(ref) if rt_shift else None
    # The settings the checks overrode (reducing end, glycan class, sample_prep), with the values all files were processed with
    combined_batch.attrs['overrides'] = overrides
    if surveys:
        combined_batch, filled = with_maldi(combined_batch, {k: v[0] if spectra else v for k, v in inference_dfs.items()})
        inference_dfs = {k: (v, inference_dfs[k][1] + [None] * (len(v) - len(inference_dfs[k][1]))) if spectra else v for k, v in filled.items()}
    return combined_batch, inference_dfs


def _batch_inference_file(spectra_filepath, ms1_path, inference_kwargs):
    """runs the per-file part of wrap_inference_batch and parks the file's MS1 data and its spectra as read on disk; module-level so that it can run in a
   process pool\n
   | Returns:
   | :-
   | Returns a tuple of (intermediate prediction dataframe, ion mode used, path to the MS1 .npz or None (the spectra as read in a .pkl beside it), whether
   | the survey scans are accurate (orbitrap, TOF), whether the MS2 spectra are orbitrap spectra, the survey scans' ppm floor of MS1_PPM_FLOORS, whether
   | the MS2 spectra are ion-trap spectra)
   """
    try:
        # The other-class pass processes some files again and takes their spectra as parked here, by their path, instead of reading the file again (half of
        # that pass for a cohort of ion-trap .raw files)
        loaded = inference_kwargs.get('_loaded')
        if isinstance(loaded, str):
            with open(loaded, 'rb') as file:
                loaded = pickle.load(file)
        elif loaded is None and ms1_path is not None:
            loaded = load_spectra_filepath(spectra_filepath, extract_ms1 = True)
        # In a context of its own, as in a pool process: the charge carriers a file's run sets (its own mode's) stay out of the batch's later steps, which
        # took those of the last file processed when the files ran one after the other, and the batch's own with n_jobs > 1
        df_out = contextvars.copy_context().run(wrap_inference, spectra_filepath, **{**inference_kwargs, '_loaded': loaded})
    except Exception as e:
        # returned, not raised, so that wrap_inference_batch can leave out a file it cannot read (cut short, not a run) instead of losing the other files
        e.add_note(traceback.format_exc())
        return e
    ms1, file_mode, accurate_ms1 = df_out.attrs.pop('ms1', None), df_out.attrs.pop('mode'), df_out.attrs.pop('accurate_ms1', False)
    accurate_ms2, ms1_ppm_floor, ion_trap = df_out.attrs.pop('accurate_ms2', False), df_out.attrs.pop('ms1_ppm_floor', 3.0), df_out.attrs.pop('ion_trap', False)
    late_window, fragment_tolerance, run_center = df_out.attrs.get('late_window'), df_out.attrs.get('fragment_tolerance', (None, None)), df_out.attrs.get('run_center')
    precursor_calibration, activation, annotation_tolerance = df_out.attrs.get('precursor_calibration'), df_out.attrs.get('activation'), df_out.attrs.get('annotation_tolerance')
    mz_offset = df_out.attrs.get('mz_offset', 0.0)
    maldi, tof_tof = df_out.attrs.get('maldi'), df_out.attrs.get('tof_tof', False)
    peptides = peptide_share(loaded) if file_mode == 'positive' and loaded is not None else 0.0
    df_out.attrs.clear()
    # (the late-row window and precursor calibration of finalise_predictions, the fragment tolerance of augment_predictions, the run's activation and the
    # tolerance its fragments were annotated at travel with the frame; wrap_inference_batch takes them off before pooling the files)
    df_out.attrs.update(late_window = late_window, fragment_tolerance = fragment_tolerance, run_center = run_center, precursor_calibration = precursor_calibration, activation = activation, mz_offset = mz_offset,
                        annotation_tolerance = annotation_tolerance, maldi = maldi, peptides = peptides, tof_tof = tof_tof)
    if ms1 is None or len(ms1[0]) == 0 or ms1_path is None:
        return df_out, file_mode, None, accurate_ms1, accurate_ms2, ms1_ppm_floor, ion_trap
    np.savez(ms1_path, rts = ms1[0], mzs = ms1[1], ints = ms1[2], offsets = ms1[3])
    with open(ms1_path[:-4] + '.pkl', 'wb') as file:
        pickle.dump(loaded, file, protocol = pickle.HIGHEST_PROTOCOL)
    return df_out, file_mode, ms1_path, accurate_ms1, accurate_ms2, ms1_ppm_floor, ion_trap


def filter_top_n_isomers(df_in, top_n = 5, rt_diff = 1.0):
    df_out = df_in.copy(deep = True)
    # Rank the isomer groups (categories) at each mass within each file: carrying a prediction first, then by abundance in that file, then by the number of
    # files they were seen in; a group stays if it is among the top_n of any file. One cap over all files dropped real isomers once more files brought more
    # groups, and compared intensities across files; ranking by the number of files first dropped a file's strongest isomers (22 spectra of A2G2S2 on PGC)
    # for one-spectrum rows that another file shares. Groups without a prediction take no place and stay, as their rows stay in a single run: finalise_predictions
    # reports a peak by its composition where no structure fits, and the feature table keeps such a group where MS2 shows it. Capped after the named ones,
    # a quarter of these rows went missing from batches of isomer-rich runs (15 isomer groups at one m/z of sialylated N-glycans on C18)
    keys = ['mass_label', 'category_label']
    cats = df_out.groupby(keys).agg(has_pred = ('top1_pred', lambda x: x.notna().any()), file_presences = ('condition_label', 'nunique')).reset_index()
    cats = df_out.groupby(keys + ['condition_label'])['rel_abundance'].sum().reset_index().merge(cats, on = keys)
    cats = cats.sort_values(['has_pred', 'rel_abundance', 'file_presences'], ascending = False, kind = 'stable')
    # The cap counts the isomer peaks a file will report: a group whose rows in the file all carry the structure of rows of a group ranked before it within
    # rt_diff is that peak again (a cluster of the same precursors that took another structure before the modal vote), which finalise_predictions merges
    # into it, so it takes no place of its own. A one-spectrum copy of a stronger isomer had pushed out a disialylated biantennary isomer (4 spectra) of a PGC run
    rows = defaultdict(list)
    for key in zip(df_out.mass_label, df_out.category_label, df_out.condition_label, df_out.top1_pred, df_out.RT):
        rows[key[:3]].append(key[3:])
    taken, counted, kept = defaultdict(list), defaultdict(int), []
    for m, c, f, named in zip(cats.mass_label, cats.category_label, cats.condition_label, cats.has_pred):
        own = rows[(m, c, f)]
        copy_of_kept = all(isinstance(t, str) and any(t == t2 and abs(rt - rt2) <= rt_diff for t2, rt2 in taken[(m, f)]) for t, rt in own)
        if not named or copy_of_kept or counted[(m, f)] < top_n:
            counted[(m, f)] += named and not copy_of_kept
            taken[(m, f)].extend(own)
            kept.append(True)
        else:
            kept.append(False)
    cats = cats[kept]
    permitted = dict(zip(zip(cats.mass_label, cats.category_label), cats.file_presences))
    df_out['file_presences'] = [permitted.get(k, 0) for k in zip(df_out.mass_label, df_out.category_label)]
    return df_out[df_out['file_presences'] > 0]


def assign_modal_category_prediction(assigned_cats):
    # Each isomer group takes the structure most of its rows rank first, ties going to the highest probability summed over all rows' candidates
    # (a 1:1 tie between two files went to the later file), then to the structure whose composition more of the group's rows have (rows without a prediction
    # too), then by name: two isobars named once each at 0.01 went to the file listed first, and with them the structure of a third file's row
    # without a prediction, which takes the group's structure only if it has its composition; every row keeps its own candidates and its own probability of
    # that structure
    keys = list(zip(assigned_cats.mass_label, assigned_cats.category_label))
    votes, probs, comps = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for key, preds, comp in zip(keys, assigned_cats['predictions'], assigned_cats['composition']):
        if preds:
            votes[key][preds[0][0]] += 1
        for p in preds:
            if len(p) > 1:
                probs[key][p[0]].append(p[1])
        if isinstance(comp, dict):
            comps[key].append(plain_composition(comp))
    modal = {key: max(v, key = lambda g: (v[g], sum(probs[key][g]), comps[key].count(get_comp(g)), g)) for key, v in votes.items()}
    top1, predictions = [], []
    for key, preds, comp in zip(keys, assigned_cats['predictions'], assigned_cats['composition']):
        g = modal.get(key)
        # A row of another composition keeps its own structures: m/z clusters can join isobars 0.51 m/z apart at z = 2 (a sialic acid for two dHex or for Hex +
        # dHex), whose precursors ion traps scatter over the gap, and an A2G2Gc2 row took the structure of its fucosylated isobar and its m/z
        if g is not None and preds and isinstance(comp, dict) and get_comp(g) != plain_composition(comp):
            top1.append(preds[0][0])
            predictions.append(preds)
            continue
        # A row without a prediction (e.g., one that failed the class or confidence filters in its file) takes the group's structure if it has its composition
        if g is None or not (preds or (isinstance(comp, dict) and get_comp(g) == plain_composition(comp))):
            top1.append(None)
            predictions.append(preds)
            continue
        own = next((p[1] for p in preds if len(p) > 1 and p[0] == g), None)
        top1.append(g)
        predictions.append([(g, own if own is not None else round(float(np.mean(probs[key][g] or [0])), 4))] + [p for p in preds if p[0] != g])
    assigned_cats['top1_pred'], assigned_cats['predictions'] = top1, predictions
    if 'isomers' in assigned_cats.columns:
        # Which open sialic acid linkages of the group's structure are set is decided per file (finalise_predictions), on the mean probabilities over all of the group's rows
        pooled, sizes = defaultdict(lambda: defaultdict(float)), Counter(keys)
        for key, isomers in zip(keys, assigned_cats['isomers']):
            for g, p in isomers if isinstance(isomers, list) else []:
                pooled[key][g] += p / sizes[key]
        assigned_cats['isomers'] = [list(pooled[key].items()) for key in keys]
    return assigned_cats


def rows_apart(peaks, files):
    # Which rows of one m/z sit on different chromatographic peaks, from each row's own MS1 maximum and the other maxima its run resolves from it (all on the
    # reference run's clock; None without accurate survey scans): both runs show the other row's peak beside their own, each within a third of the distance
    # between the two. What two runs show then holds for every row at those two places, also of a run that resolves only one of the peaks: as apart from
    # neither, such rows of both peaks had joined one group, while the rows of the runs that resolve them formed a second group on the same peak. It needs a
    # fifth of the runs with a row there to resolve both, as the more runs, the likelier one shows noise on a peak's flank as a maximum (two of 25 runs split
    # an 8% glycan of all of them at 0.1 min)
    files, names = pd.factorize(np.asarray(files, dtype = object))
    own = np.array([p[0] if isinstance(p, tuple) else np.nan for p in peaks], dtype = float)
    shown = np.zeros((len(peaks), len(peaks)), dtype = bool)
    for i, p in enumerate(peaks):
        if isinstance(p, tuple) and len(p[1]):
            shown[i] = np.abs(p[1][:, None] - own[None, :]).min(axis = 0) <= np.abs(own - own[i]) / 3
    apart = shown & shown.T
    i, j = np.nonzero(np.triu(apart))
    low, high = np.minimum(own[i], own[j]), np.maximum(own[i], own[j])
    maxima = [np.r_[p] if isinstance(p, tuple) else np.zeros(0) for p in peaks]
    seen, seen_in = np.concatenate(maxima), np.repeat(files, [len(m) for m in maxima])
    places = np.unique(np.round(np.c_[low, high], 2), axis = 0)

    def files_near(rts, rt_files):
        # Which files have one of these RTs near the first and near the second place of each pair, from running counts per file along the sorted RTs
        # (comparing every RT with every pair took two minutes in a batch of 187 runs)
        order, third = np.argsort(rts), (places[:, 1] - places[:, 0]) / 3
        count = np.vstack([np.zeros(len(names), dtype = int), np.cumsum(np.eye(len(names), dtype = int)[rt_files[order]], axis = 0)])
        return [count[np.searchsorted(rts[order], place + third, side = 'right')] > count[np.searchsorted(rts[order], place - third)] for place in places.T]

    (seen_low, seen_high), (rows_low, rows_high) = files_near(seen, seen_in), files_near(own, files)
    places = places[(seen_low & seen_high).sum(axis = 1) >= 0.2 * (rows_low | rows_high).sum(axis = 1)]
    for k in range(0, len(places), 1000):
        a, b = places[k:k + 1000, :1], places[k:k + 1000, 1:]
        at_a, at_b = ((np.abs(own - place) <= (b - a) / 3).astype(np.float32) for place in (a, b))
        pairs = at_a.T @ at_b > 0
        apart |= pairs | pairs.T
    return apart


def assign_categories(all_ms2_spectra, intra_cat_thresh = 3):
    # Isomer groups at each mass, independent of the file order: the RT that the most files have a row within intra_cat_thresh of (then the most
    # abundance, then the earliest) becomes a group, which takes each file's row closest to it (re-centered once on their median) and that file's other
    # rows in the window with the same first prediction (one peak, which deduplicate_predictions merges later); its rows leave, and the next group forms.
    # Assigning one file after the other to the nearest group mean made the groups depend on the file order (91 runs in reverse order: per-run profiles
    # 1.1% apart, 330 detections flipped), and a file with two rows of one peak opened a second group that later files split between
    # RT_group numbers the rows of each file at each mass
    all_ms2_spectra = all_ms2_spectra.assign(RT_group = all_ms2_spectra.groupby(['mass_label', 'condition_label'], sort = False).cumcount())
    grouped = []
    for _, mass_df in all_ms2_spectra.groupby('mass_label', sort = False):
        rts, abundance = mass_df['RT'].values.astype(float), mass_df['rel_abundance'].fillna(0).values.astype(float)
        files = pd.factorize(mass_df['condition_label'])[0]
        top = np.array([p[0][0] if isinstance(p, list) and p else None for p in mass_df['predictions']], dtype = object)
        # (rows at the run's own reducing end, not at that of a side product or another reducing-end variant)
        regular = mass_df['re_offset'].fillna(0).values == 0 if 're_offset' in mass_df.columns else np.ones(len(mass_df), dtype = bool)
        apart = rows_apart(list(mass_df['ms1_peaks']), mass_df['condition_label']) if 'ms1_peaks' in mass_df.columns else np.zeros((len(mass_df), len(mass_df)), dtype = bool)
        remaining, groups = np.arange(len(mass_df)), []
        while len(remaining):
            r, f, t, a, parted = rts[remaining], files[remaining], top[remaining], abundance[remaining], apart[np.ix_(remaining, remaining)]
            near = (np.abs(r[:, None] - r[None, :]) <= intra_cat_thresh) & ~parted
            support = (near.astype(int) @ (f[:, None] == np.unique(f)[None, :]) > 0).sum(axis = 1)
            first_row = np.lexsort((r, -(near @ a), -support))[0]
            center = r[first_row]
            for _ in range(2):
                within = (np.abs(r - center) <= intra_cat_thresh) & ~parted[first_row]
                # (a row below a tenth of its file's strongest row in the window does not take the file's place: a re-trigger on a peak's flank or a trace of
                # another isomer nearer the center had taken it from the peak itself, which then opened a group of its own in a third of the files)
                # (nor does a side product, such as a glycan that escaped reduction, take it from a glycan at the run's own reducing end: named as another isomer
                # from its few spectra, it had put the glycan of a fifth of the files into a group named after the side products)
                eligible = within & (regular[remaining] | ~np.isin(f, f[within & regular[remaining]]))
                strongest = np.zeros(files.max() + 1)
                np.maximum.at(strongest, f[eligible], a[eligible])
                dist = np.where(eligible & (a >= strongest[f] / 10), np.abs(r - center), np.inf)
                order = np.lexsort((r, dist, f))
                first = order[np.r_[True, f[order][1:] != f[order][:-1]]]
                members = first[np.isfinite(dist[first])]
                center = np.median(r[members])
            own = dict(zip(f[members], t[members]))
            members = np.union1d(members, np.array([i for i in np.flatnonzero(within) if t[i] is not None and own.get(f[i]) == t[i]], dtype = int))
            # (a run that shows only one of two isomer peaks is apart from neither, so its row can bring rows of both into one group)
            while (clashes := parted[np.ix_(members, members)].sum(axis = 1)).any():
                members = np.delete(members, np.lexsort((-np.abs(r[members] - center), -clashes))[0])
            groups.append(remaining[members])
            remaining = np.delete(remaining, members)
        order = [(g, i) for g, idx in enumerate(groups, 1) for i in sorted(idx, key = lambda i: (files[i], rts[i]))]
        grouped.append(mass_df.iloc[[i for _, i in order]].assign(category_label = [g for g, _ in order]))
    return pd.concat(grouped)


def supplement_prediction(df_in, glycan_class, mode = 'negative', modification = 'reduced',
                          sample_prep = 'underivatized',
                          mass_tag = None):
    """searches for biosynthetic precursors of CandyCrunch predictions that could explain peaks\n
   | Arguments:
   | :-
   | df_in (pandas dataframe): output file produced by wrap_inference
   | glycan_class (string): glycan class as string, options are "O", "N", "lipid", "free"
   | mode (string): mass spectrometry mode, either 'negative' or 'positive'; default: 'negative'
   | modification (string): chemical modification of glycans; options are reduced/reduced_D/2AA/2AB/procainamide/PA/APTS/RFMS/InstantPC/aminoxyTMT/GirardP/benzyl/glycolate/lactate or 'custom'; default:'reduced'
   | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated
   | mass_tag (float): mass of custom reducing end tag that should be considered if relevant; default:None\n
   | Returns:
   | :-
   | Returns dataframe with supplemented predictions based on biosynthetic network
   """
    # glycowork's biosynthetic networks load networkx, which no other step of a run needs before it
    from glycowork.network.biosynthesis import construct_network, evoprune_network
    df = copy.deepcopy(df_in)
    preds = [k[0][0] for k in df['predictions'] if k]
    permitted_roots = {
        'free': {"Gal(b1-4)Glc-ol", "Gal(b1-4)GlcNAc-ol"},
        'lipid': {"Glc", "Gal"},
        'O': {'GalNAc', 'Fuc', 'Man'},
        'N': {'GlcNAc(b1-4)GlcNAc'}
    }.get(glycan_class, {})
    if glycan_class == 'free':
        preds = [f"{k}-ol" for k in preds]
    # Positions on the m/z index raise a KeyError (caught in augment_predictions) whenever a row lacks a prediction, which keeps this step inactive as
    # measured; so it fails before building the network, which took 2-4 s per file for nothing
    unexplained_idx = [idx for idx, pred in enumerate(df['predictions']) if not pred]
    unexplained = df.index[unexplained_idx].tolist()
    charges = df.charge[unexplained_idx].tolist()
    net = construct_network(preds, permitted_roots = permitted_roots)
    if glycan_class == 'free':
        net = evoprune_network(net)
    preds_set = set(preds)
    new_nodes = [k for k in net.nodes() if k not in preds_set]
    explained_idx = [[unexplained_idx[k] for k, check in enumerate([mass_check(j, node,
                                                                               modification = modification, mode = mode,
                                                                               mass_tag = mass_tag,
                                                                               sample_prep = sample_prep,
                                                                               permitted_charges = [abs(c)]) for j, c in
                                                                    zip(unexplained, charges)]) if check] for node in
                     new_nodes]
    new_nodes = [(node, idx) for node, idx in zip(new_nodes, explained_idx) if idx]
    explained = {k: [] for k in set(unwrap(explained_idx))}
    for node, indices in new_nodes:
        for index in indices:
            explained[index].append(node)
    pred_idx = df.columns.get_loc('predictions')
    for index, values in explained.items():
        df.iat[index, pred_idx] = [(t, 0) for t in values[:5]]
    return df
