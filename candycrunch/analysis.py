import copy
import math
import os
from pathlib import Path
import ast
import pickle
from collections import Counter
from functools import lru_cache
import re
import warnings
from itertools import combinations, combinations_with_replacement, permutations, product
from operator import neg
import bisect
import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from glycowork.motif.processing import canonicalize_composition, is_composition, rescue_glycans, get_class
from glycowork.motif.tokenization import map_to_basic as glycowork_map_to_basic, HYDROGEN_MASS, PROTON_MASS, ELECTRON_MASS, calculate_adduct_mass, \
    composition_to_mass, glycan_to_composition, get_core, get_modification, compositions_to_structures, AMINO_ACID_FORMULAS, PEPTIDE_MODIFICATIONS, \
    SIALIC_DERIVATIZATIONS, SIALIC_PRODUCTS, SIALIC_PRODUCT_CAPS, SIALIC_KEYS, _carboxyl_sites, modification_formula_dict
from glycowork.motif.graph import glycan_to_glycangraph, get_possible_topologies, graph_to_string, _attrs, _graph
from glycowork.motif.smiles import glycan_to_smiles, parse_smiles, _rings_of_atoms, _number_residue, _split_token
from glycowork.motif.draw import plot_glycans_excel
from glycowork.glycan_data.loader import lib


@lru_cache(maxsize = 4096)
def map_to_basic(glycoletter, obfuscate_ptm = True):
    """glycowork's map_to_basic, except that only an aldopyranose (also modified or prefixed, Gal3S, D-Rha) goes by its class, whose cross-rings are a pyranose's:
    a furanose (Araf, GalfNAc, Galf3S), ketose (Fru), branched sugar (Api), or cyclitol (Ins) keeps its own label, and so gets the cross-rings of its own atoms"""
    basic = glycowork_map_to_basic(glycoletter, obfuscate_ptm = obfuscate_ptm)
    aldopyranose = r'(?:[DL]-)?(?:(?:6d)?(?:Glc|Gal|Man|All|Alt|Gul|Ido|Tal)|Fuc|Qui|Rha|Ara|Xyl|Rib|Lyx|d?Hex|Pen)(?![AN]?f)'
    return glycoletter if re.match(r'd?Hex|Pen', basic) and not re.match(aldopyranose, glycoletter) else basic


mono_attributes = {
    'Hex': {'mass': {'03X': 72.0211, '02X': 42.0106, '15X': 27.9949, '13A': 60.0211, '24A': 60.0211, '15A': 134.057859,
                     '04A': 60.0211, '35A': 74.0368, '25A': 104.0473, '02A': 120.0423, '03A': 90.0317, '24X': 102.0317,
                     '04X': 102.0317, '35X': 88.016, 'Hex': 162.0528},
            'atoms': {'03X': [1, 2, 3], '02X': [1, 2], '15X': [1], '13A': [2, 3], '24A': [3, 4], '15A': [2, 3, 4, 5, 6],
                      '04A': [5, 6], '35A': [4, 5, 6], '25A': [3, 4, 5, 6], '02A': [3, 4, 5, 6], '03A': [4, 5, 6],
                      '24X': [1, 2, 5, 6], '04X': [1, 2, 3, 4],
                      '35X': [1, 2, 3], 'Hex': [1, 2, 3, 4, 5, 6]}},
    'HexNAc': {'mass': {'04A': 60.0211, '24A': 60.0211, '35A': 74.0368, '03A': 90.0317, '25A': 104.0473, '25X': 99.0321,
                        '02A': 120.0423, '24X': 143.0583, '14A': 131.058244, '15A': 175.084458, '15X': 27.994941,
                        '04X': 143.0583, '35X': 129.0426, '02X': 83.037114,
                        '14X': 72.021156, '13X': 102.031741, '13A': 101.047659, 'HexNAc': 203.0794},
               'atoms': {'04A': [5, 6], '24A': [3, 4], '35A': [4, 5, 6], '03A': [4, 5, 6], '25A': [3, 4, 5, 6],
                         '25X': [1, 2], '02X': [1, 2],
                         '02A': [3, 4, 5, 6], '24X': [1, 2, 5, 6], '14A': [2, 3, 4], '15A': [2, 3, 4, 5, 6], '15X': [1],
                         '04X': [1, 2, 3, 4], '35X': [1, 2, 3],
                         '14X': [1, 5, 6], '13X': [1, 4, 5, 6], '13A': [2, 3], 'HexNAc': [1, 2, 3, 4, 5, 6]}},
    'Neu5Ac': {'mass': {'02X': 70.0055, '04X': 170.0453, '24X': 191.0556, '02A': 221.0899,
                        '04A': 121.0501, '24A': 100.0398, 'Neu5Ac': 291.0954},
               'atoms': {'02X': [1, 2, 3], '04X': [1, 2, 3, 4, 5], '24X': [1, 2, 3, 6, 7, 8, 9],
                         '02A': [4, 5, 6, 7, 8, 9],
                         '04A': [6, 7, 8, 9], '24A': [4, 5], 'Neu5Ac': [1, 2, 3, 4, 5, 6, 7, 8, 9]}},
    'Neu5Gc': {'mass': {'02X': 70.0055, '04X': 186.0402, '24X': 191.0556, '02A': 237.0848,
                        '04A': 121.0501, '24A': 116.0347, 'Neu5Gc': 307.0903},
               'atoms': {'02X': [1, 2, 3], '04X': [1, 2, 3, 4, 5], '24X': [1, 2, 3, 6, 7, 8, 9],
                         '02A': [4, 5, 6, 7, 8, 9],
                         '04A': [6, 7, 8, 9], '24A': [4, 5], 'Neu5Gc': [1, 2, 3, 4, 5, 6, 7, 8, 9]}},
    'Kdn': {'mass': {'02X': 70.0055, '04X': 129.0188, '24X': 191.0556, '02A': 180.0634,
                     '04A': 121.0501, '24A': 59.0133, 'Kdn': 250.0689},
            'atoms': {'02X': [1, 2, 3], '04X': [1, 2, 3, 4, 5], '24X': [1, 2, 3, 6, 7, 8, 9], '02A': [4, 5, 6, 7, 8, 9],
                      '04A': [6, 7, 8, 9], '24A': [4, 5], 'Kdn': [1, 2, 3, 4, 5, 6, 7, 8, 9]}},
    'HexA': {'mass': {'02X': 42.0106, '02A': 134.02159, '24X': 116.01099, '24A': 60.0211, 'HexA': 176.03209},
             'atoms': {'02X': [1, 2], '02A': [3, 4, 5, 6], '24X': [1, 2, 5, 6], '24A': [3, 4],
                       'HexA': [1, 2, 3, 4, 5, 6]}},
    'dHex': {'mass': {'02X': 42.0106, '02A': 104.0474, '25X': 58.0055, '25A': 88.0524, 'dHex': 146.0579},
             'atoms': {'02X': [1, 2], '02A': [3, 4, 5, 6], '25X': [1, 2], '25A': [3, 4, 5, 6],
                       'dHex': [1, 2, 3, 4, 5, 6]}},
    'Pen': {'mass': {'01A': 120.0423, '02A': 90.0317, '03A': 60.0211, '15X': 27.994941, '15A': 104.047359,
                     '12X': 102.0317, '03X': 72.0211, '02X': 42.0106, 'Pen': 132.0423},
            'atoms': {'01A': [2, 3, 4, 5], '02A': [3, 4, 5], '03A': [4, 5], '15X': [1], '15A': [2, 3, 4, 5],
                      '12X': [1, 3, 4, 5], '03X': [1, 2, 3], '02X': [1, 2], 'Pen': [1, 2, 3, 4, 5]}},
    'Global': {'mass': {'H2O': -calculate_adduct_mass('H2O'), 'NH3': -17.026549, 'CH2O': -30.0106, 'CH4O': -32.026215, 'C2H2O': -42.0106, 'CO2': -43.9898,
                        'NMe3': -59.073499, 'SO4': -79.9568, 'PO4': -79.9663, 'C3H8O4': -108.0423, 'C2H4O2': -60.0211, 'CD3OH': -35.045046, 'C2HD3O2': -63.039961, 'CH3SOH': -63.998285,
                        '+Acetate': 59.013851,
                        '+Na': +22.989218, '+K': 38.963158, '+Li': 7.015454, '+H': HYDROGEN_MASS, '-H': -HYDROGEN_MASS}}
}
WATER_MASS = calculate_adduct_mass('H2O')
CH2_MASS = calculate_adduct_mass('CH2')
bond_type_helper = {1: ['bond', 'no_bond'], 2: ['red_bond', 'red_no_bond'], 3: ['peptide_a', 'peptide_b', 'peptide_c', 'peptide_c-1'],
                    4: ['peptide_y', 'peptide_z', 'peptide_w', 'peptide_z+1']}
# Neutral radical lost from a z. ion by Cbeta-Cgamma homolysis, giving the w ion; residues without a
# gamma atom (G, A, P) cannot form w ions and are absent by design
W_SIDE_CHAIN_LOSSES = {'C': 32.979896, 'D': 44.997655, 'E': 59.013305, 'F': 77.039125, 'H': 67.029623,
                       'I': 29.039125, 'K': 58.065674, 'L': 43.054775, 'M': 61.011196, 'N': 44.013639,
                       'Q': 58.029289, 'R': 86.071822, 'S': 17.002740, 'T': 15.023475, 'V': 15.023475,
                       'W': 116.050024, 'Y': 93.034040}
W_SIDE_CHAIN_LOSSES['c'] = 90.001360  # Carbamidomethyl Cys, cleaved at Cbeta-Sgamma
# Methylthio (MMTS), Propionamide (acrylamide), and Carboxymethyl (iodoacetic acid) Cys, the radical keeping the group on its Sgamma as carbamidomethyl Cys's does
W_SIDE_CHAIN_LOSSES['d'] = W_SIDE_CHAIN_LOSSES['C'] + 45.987721
W_SIDE_CHAIN_LOSSES['v'] = W_SIDE_CHAIN_LOSSES['C'] + 71.037114
W_SIDE_CHAIN_LOSSES['J'] = W_SIDE_CHAIN_LOSSES['C'] + 58.005479
W_SIDE_CHAIN_LOSSES['m'] = W_SIDE_CHAIN_LOSSES['M'] + 15.994915  # Met sulfoxide, the lost radical keeps the oxygen
W_SIDE_CHAIN_LOSSES['O'] = W_SIDE_CHAIN_LOSSES['M'] + 43.005814  # Met whose S-methyl carbamidomethyl replaced (Met + CHNO), the lost radical keeps the group
W_SIDE_CHAIN_LOSSES['i'] = 31.018390  # homoserine loses CH2OH; its lactone (l) is a ring and has no w ion
# the radical lost by a labeled Lys keeps the label on its Nepsilon (j: guanidinyl CH2N2, k: TMT, g: TMTpro, b, o, u, z: dimethyl light, 2H(4), 2H(4)13C(2), 2H(6)13C(2),
# e, h: diethyl light, 13C(4))
W_SIDE_CHAIN_LOSSES['j'] = W_SIDE_CHAIN_LOSSES['K'] + 42.02180
W_SIDE_CHAIN_LOSSES['k'] = W_SIDE_CHAIN_LOSSES['K'] + 229.16293
W_SIDE_CHAIN_LOSSES['g'] = W_SIDE_CHAIN_LOSSES['K'] + 304.207146
W_SIDE_CHAIN_LOSSES |= {token: W_SIDE_CHAIN_LOSSES['K'] + mass for token, mass in (('b', 28.0313), ('o', 32.056407), ('u', 34.063117), ('z', 36.07567),
                                                                                   ('e', 56.0626), ('h', 60.076021))}
# deamidated Asn and Gln are Asp and Glu
W_SIDE_CHAIN_LOSSES['n'] = W_SIDE_CHAIN_LOSSES['D']
W_SIDE_CHAIN_LOSSES['q'] = W_SIDE_CHAIN_LOSSES['E']
# the radical lost by oxidized Trp, N-formylkynurenine, AEBS-Tyr and carbamyl-Lys keeps its modification, as for Met sulfoxide
W_SIDE_CHAIN_LOSSES['w'] = W_SIDE_CHAIN_LOSSES['W'] + 15.994915
W_SIDE_CHAIN_LOSSES['f'] = W_SIDE_CHAIN_LOSSES['W'] + 31.989829
W_SIDE_CHAIN_LOSSES['y'] = W_SIDE_CHAIN_LOSSES['Y'] + 183.035399
W_SIDE_CHAIN_LOSSES['r'] = W_SIDE_CHAIN_LOSSES['K'] + 43.005814
W_SIDE_CHAIN_LOSSES['B'] = W_SIDE_CHAIN_LOSSES['K'] + 57.021464  # carbamidomethylated Lys and His, the lost radical keeps the group
W_SIDE_CHAIN_LOSSES['Z'] = W_SIDE_CHAIN_LOSSES['H'] + 57.021464
W_SIDE_CHAIN_LOSSES['X'] = W_SIDE_CHAIN_LOSSES['K'] + 2 * 57.021464  # a Lys with two of them
# phospho-Ser loses its phosphate with the Ogamma; phospho-Thr loses the methyl, as Thr does, and the w ion keeps the phosphate
W_SIDE_CHAIN_LOSSES['s'] = W_SIDE_CHAIN_LOSSES['S'] + 79.966331
W_SIDE_CHAIN_LOSSES['t'] = W_SIDE_CHAIN_LOSSES['T']
cut_type_dict = {'bond': 'Y', 'no_bond': 'Z', 'red_bond': 'C', 'red_no_bond': 'B',
                 '13A': '13A', '14A': '14A', '15A': '15A', '24A': '24A', '04A': '04A', '35A': '35A', '03A': '03A',
                 '25A': '25A', '02A': '02A',
                 '02X': '02X', '03X': '03X', '04X': '04X', '12X': '12X', '13X': '13X', '14X': '14X', '15X': '15X',
                 '24X': '24X', '25X': '25X', '35X': '35X'}
A_cross_rings = {c for c in cut_type_dict if c[-1] == 'A'}
X_cross_rings = {c for c in cut_type_dict if c[-1] == 'X'}
ranks = ['Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon', 'Zeta', 'Eta', 'Theta', 'Iota', 'Kappa', 'Lambda', 'Mu']
# Residue masses from glycowork's formulas (the old 4-decimal table was up to 0.1 mDa off), plus the modified residues CandyCrumbs encodes
AA_masses = {aa: calculate_adduct_mass(f) for aa, f in AMINO_ACID_FORMULAS.items()}
# carboxymethyl Cys reached glycowork's PEPTIDE_MODIFICATIONS in 1.13.0; named here in glycowork's own dict, which its peptide parser reads, until the floor gets there
PEPTIDE_MODIFICATIONS.setdefault('Carboxymethyl', '+C2H2O2')
# two carbamidomethyl groups on one amine (Unimod 1290), not in glycowork yet
PEPTIDE_MODIFICATIONS.setdefault('Dicarbamidomethyl', '+C4H6N2O2')
# a Met left as homoserine lactone (Unimod 11, less CH4S) or as homoserine (Unimod 10, less C H2 S plus O) at the end of a chain cleaved behind it, not in glycowork yet
PEPTIDE_MODIFICATIONS.setdefault('Met->Hsl', '-CH4S')
PEPTIDE_MODIFICATIONS.setdefault('Met->Hse', '+O-CH2S')
# the tokens of the modified residues, by residue and the modification's Unimod name in glycowork's PEPTIDE_MODIFICATIONS (TMT- and TMTpro-labeled Lys, Carbamidomethyl Cys,
# Cys alkylated by methyl methanethiosulfonate (Methylthio) or acrylamide (Propionamide) in place of iodoacetamide, carboxymethyl Cys, which iodoacetic acid makes and
# iodoacetamide digests carry beside carbamidomethyl Cys (J, as no lowercase letter is left and I = L keys never need J), phospho-Ser and phospho-Thr (s, t),
# Guanidinyl Lys, Met sulfoxide, the variable modification of nearly every glycoproteomics search, deamidated Asn and Gln, which PNGase F leaves at
# released N-glycosites, carbamidomethylated Met, the sulfonium iodoacetamide makes beside every Cys,
# the thioether that sulfonium leaves on losing its S-methyl (S-carbamidomethylhomocysteine: Met + CHNO, which Unimod lists as Carbamyl on Met; O, as no lowercase letter is
# left and pyrrolysine, whose letter it is, occurs in methanogens alone, where proteomes hold B, U, X, and Z),
# the Lys and His iodoacetamide alkylates as it does N-termini (B and Z, a database's Asx and Glx, whose masses are undefined, so no peptide with either could be read) and the Lys it
# alkylates twice (X, a database's unknown residue), the homoserine lactone and homoserine a Met becomes where the chain is cleaved behind it (l, i: C-terminal residues; U, the
# last letter left, is selenocysteine, which human proteins hold), the Lys of stable-isotope dimethyl labeling, light,
# 2H(4), 2H(4)13C(2), and 2H(6)13C(2), and of diethyl labeling, light (Unimod 518) and 13C(4) (no Unimod entry; named after its pattern), whose letters are no amino
# acid's, and the N-terminal cyclizations of a Gln to pyro-Glu and of a carbamidomethyl Cys to pyro-carbamidomethyl Cys, each less NH3, which leave the b and c ions with
# the loss and the y, z, and Y ions as the plain peptide's), so that peptide_to_glycowork can write them as glycowork does
TOKEN_MODIFICATIONS = {'k': ('K', 'TMT6plex'), 'c': ('C', 'Carbamidomethyl'), 'j': ('K', 'Guanidinyl'), 'm': ('M', 'Oxidation'), 'n': ('N', 'Deamidated'),
                       'q': ('Q', 'Deamidated'), 'x': ('M', 'Carbamidomethyl'), 'b': ('K', 'Dimethyl'), 'o': ('K', 'Dimethyl:2H(4)'), 'u': ('K', 'Dimethyl:2H(4)13C(2)'),
                       'z': ('K', 'Dimethyl:2H(6)13C(2)'), 'e': ('K', 'Diethyl'), 'h': ('K', 'Diethyl:13C(4)'), 'p': ('Q', 'Gln->pyro-Glu'),
                       'a': ('C', 'Pyro-carbamidomethyl'), 'w': ('W', 'Oxidation'), 'f': ('W', 'Dioxidation'), 'y': ('Y', 'AEBS'), 'r': ('K', 'Carbamyl'),
                       'g': ('K', 'TMTpro'), 'd': ('C', 'Methylthio'), 'v': ('C', 'Propionamide'), 'J': ('C', 'Carboxymethyl'), 'O': ('M', 'Carbamyl'),
                       'B': ('K', 'Carbamidomethyl'), 'Z': ('H', 'Carbamidomethyl'), 'X': ('K', 'Dicarbamidomethyl'), 's': ('S', 'Phospho'),
                       't': ('T', 'Phospho'), 'l': ('M', 'Met->Hsl'), 'i': ('M', 'Met->Hse')}
def peptide_modification_mass(modification):
    """Mass of a peptide modification: a number, or its Unimod name in glycowork's PEPTIDE_MODIFICATIONS (e.g., 'Carbamidomethyl')"""
    if isinstance(modification, (int, float)):
        return float(modification)
    value = PEPTIDE_MODIFICATIONS.get(modification)
    if value is None:
        raise ValueError(f"No peptide modification {modification!r}; give a mass or a Unimod name of glycowork's PEPTIDE_MODIFICATIONS, e.g., 'Carbamidomethyl'")
    return float(value) if re.fullmatch(r'[+-]\d*\.?\d+', value) else calculate_adduct_mass(value)


AA_masses |= {token: AA_masses[aa] + peptide_modification_mass(name) for token, (aa, name) in TOKEN_MODIFICATIONS.items()}
MODIFICATION_TOKENS = {
    'Carbamidomethyl': {'C': 'c', 'M': 'x', 'K': 'B', 'H': 'Z'},
    'Dicarbamidomethyl': {'K': 'X'},
    'Methylthio': {'C': 'd'},
    'Propionamide': {'C': 'v'},
    'Carboxymethyl': {'C': 'J'},
    'Guanidinyl': {'K': 'j'},
    'TMT6plex': {'K': 'k'},
    'TMTpro': {'K': 'g'},
    'Dimethyl': {'K': 'b'},
    'Dimethyl:2H(4)': {'K': 'o'},
    'Dimethyl:2H(4)13C(2)': {'K': 'u'},
    'Dimethyl:2H(6)13C(2)': {'K': 'z'},
    'Diethyl': {'K': 'e'},
    'Diethyl:13C(4)': {'K': 'h'},
    'Oxidation': {'M': 'm', 'W': 'w'},
    'Deamidated': {'N': 'n', 'Q': 'q'},
    'Gln->pyro-Glu': {'Q': 'p'},
    'Pyro-carbamidomethyl': {'C': 'a'},
    'AEBS': {'Y': 'y'},
    'Carbamyl': {'K': 'r', 'M': 'O'},
    'Dioxidation': {'W': 'f'},
    'Phospho': {'S': 's', 'T': 't'},
    'Met->Hsl': {'M': 'l'},
    'Met->Hse': {'M': 'i'},
}
# Relative abundance of the backbone ion types within a fragmentation method; the method already gates
# which types can occur, so these only rank the allowed types against each other
PEPTIDE_ION_PRIORS = {'y': 1.0, 'b': 0.9, 'c': 0.9, 'z': 0.9, 'a': 0.3, 'w': 0.3, 'x': 0.1}
# Electron transfer also gives c and z ions after a hydrogen atom moved between the two halves: c-1 (c - H, as pyteomics names it) and z+1 (z. + H, pyteomics'
# z+2, as CandyCrunch's z is the radical, pyteomics' z-dot). In ETD runs, unannotated peaks lay 1 H above a z ion as often as at its 13C peak,
# and with both ion types CandyCrumbs told the Byonic glycan of ion-trap ETD spectra from its isobar (Neu5Ac + Hex vs Neu5Gc + Fuc) in 0.41 instead of 0.37
N_TERM_IONS = {'a', 'b', 'c', 'c-1'}
C_TERM_IONS = {'w', 'x', 'y', 'z', 'z+1'}
PEPTIDE_ION_TYPES = {'CID': {'b', 'y'}, 'HCD': {'a', 'b', 'y'}, 'ETD': {'c', 'c-1', 'z', 'z+1'}, 'ECD': {'c', 'c-1', 'z', 'z+1'},
                     'EThcD': {'b', 'c', 'c-1', 'w', 'y', 'z', 'z+1'}, 'ETciD': {'b', 'c', 'c-1', 'w', 'y', 'z', 'z+1'},
                     None: (N_TERM_IONS | C_TERM_IONS) - {'c-1', 'z+1'}} | dict.fromkeys(('EED', 'EDD', 'NETD', 'UVPD'), (N_TERM_IONS | C_TERM_IONS) - {'c-1', 'z+1'})
# Side chains that collisional activation strips from every fragment: the S-carbamidomethyl sulfonium of an alkylated Met leaves as 2-(methylthio)acetamide (C3H7NOS),
# so the residue's backbone and Y ions sit 48.003 Da below an unmodified Met's (the residue becomes homoserine lactone), while the precursor carries the whole residue. On
# two LAMP-2 runs (MaillardMorsels) the HCD spectra of WQxNFTVR glycoforms held Y0 at the peptide - 105.025 in 37 of 40, and their EThcD partners c3 and z ions at the same loss
LABILE_SIDE_CHAINS = {'x': calculate_adduct_mass('C3H7NOS')}


def fragment_residue_mass(token):
    """Mass of a residue token in a fragment ion: its residue mass less a side chain that collisional activation strips (LABILE_SIDE_CHAINS)\n
   | Arguments:
   | :-
   | token (string): one-letter residue or CandyCrunch token, e.g., 'M', 'c', 'x'\n
   | Returns:
   | :-
   | Returns the mass of the residue as backbone and Y ions carry it
   """
    return AA_masses[token] - LABILE_SIDE_CHAINS.get(token, 0.0)


def backbone_ions(residues, lengths = None, n_term = 0.0):
    """Neutral masses of the backbone fragments of every cleavage of one peptide or of many at once: b and c ions from the N-terminus, y and z. ions (the radical electron
    activation makes) from the C-terminus\n
    | Arguments:
    | :-
    | residues (array): residue masses as fragments carry them (fragment_residue_mass), the peptides one after another
    | lengths (array): residues of each peptide; default:None (one peptide)
    | n_term (float or array): what every N-terminal fragment carries beyond its residues (an N-terminal modification), one value or one per peptide; default:0.0\n
    | Returns:
    | :-
    | Returns a dict of arrays over the cleavages, peptide by peptide, cleavage k leaving k residues N-terminal (k = 1 .. length - 1): 'b', 'c', 'y', 'z' (neutral
    | masses; + PROTON_MASS gives the singly protonated ion), 'peptide' (index of the peptide), and 'cleavage' (k)
    """
    residues = np.asarray(residues, dtype = np.float64)
    lengths = np.array([len(residues)], dtype = np.int64) if lengths is None else np.asarray(lengths, dtype = np.int64)
    # one row per peptide, summed from either end within its row: every peptide's ions are its own running sums, as many peptides as one alone (a running sum over all of
    # them drifts by up to 2e-7 Da across 50,000 peptides)
    columns = np.arange(lengths.max(initial = 0))
    inside = columns < lengths[:, None]
    grid = np.zeros(inside.shape)
    grid[inside] = residues
    prefix, suffix = np.cumsum(grid, axis = 1), np.cumsum(grid[:, ::-1], axis = 1)[:, ::-1]
    n_side, c_side = columns < lengths[:, None] - 1, inside & (columns > 0)
    peptide = np.broadcast_to(np.arange(len(lengths))[:, None], inside.shape)[n_side]
    b = prefix[n_side]
    if np.any(n_term):
        b = b + (np.asarray(n_term, dtype = np.float64)[peptide] if np.ndim(n_term) else n_term)
    y = suffix[c_side] + WATER_MASS
    return {'b': b, 'c': b + 17.026549, 'y': y, 'z': y - 17.026549 + HYDROGEN_MASS, 'peptide': peptide,
            'cleavage': np.broadcast_to(columns + 1, inside.shape)[n_side]}


tester_ma_addition = {k: {'mass': {k: fragment_residue_mass(k)}, 'atoms': {k: [1, 2, 3, 4, 5, 6]}} for k in AA_masses}
mono_attributes = mono_attributes | tester_ma_addition
bond_masses = {'red_bond': WATER_MASS, 'no_bond': -WATER_MASS, 'peptide_b': -WATER_MASS,
               'peptide_c': -(WATER_MASS - 17.026549),
               'peptide_z': -(17.026549 - 1.007825),
               'peptide_w': -(17.026549 - 1.007825),  # plus a residue-specific side-chain loss
               'peptide_a': -(WATER_MASS + 27.994915),  # z here is the EThcD radical z. convention
               'peptide_c-1': -(WATER_MASS - 17.026549) - 1.007825, 'peptide_z+1': -(17.026549 - 2 * 1.007825)}
# Atom positions whose -OH (or amide N-H, -NH2, -COOH) groups get derivatized, per base monosaccharide; C1 (C2 of the
# nonulosonic acids) is excluded as the glycosidic bond takes it in the residue mass convention. A position carrying more
# than one group is listed once per group (the N-glycolyl of Neu5Gc twice, the free amine of HexN three times, as permethylation
# makes it a trimethylammonium, counted as glycowork does as the neutral molecule minus H). Permethylation also methylates amide
# N-H and carboxylic acids, peracetylation does neither
derivatization_sites = {
    'permethylated': {'Hex': (2, 3, 4, 6), 'HexNAc': (2, 3, 4, 6), 'HexN': (2, 2, 2, 3, 4, 6), 'dHex': (2, 3, 4),
                      'Pen': (2, 3, 4), 'HexA': (2, 3, 4, 6), 'Neu5Ac': (1, 4, 5, 7, 8, 9),
                      'Neu5Gc': (1, 4, 5, 5, 7, 8, 9), 'Kdn': (1, 4, 5, 7, 8, 9)},
    'peracetylated': {'Hex': (2, 3, 4, 6), 'HexNAc': (3, 4, 6), 'HexN': (2, 3, 4, 6), 'dHex': (2, 3, 4),
                      'Pen': (2, 3, 4), 'HexA': (2, 3, 4), 'Neu5Ac': (4, 7, 8, 9), 'Neu5Gc': (4, 5, 7, 8, 9),
                      'Kdn': (4, 5, 7, 8, 9)}}
# the mass of one derivatized group; deuteropermethylation (CD3 caps) derivatizes the permethylation sites and deuteroperacetylation (CD3CO caps) the peracetylation
# sites, whose count tables they share
DERIVATIZATION_MASSES = {'permethylated': CH2_MASS, 'deuteropermethylated': CH2_MASS + calculate_adduct_mass('D3-H3'), 'peracetylated': calculate_adduct_mass('C2H2O'),
                         'deuteroperacetylated': calculate_adduct_mass('C2H2O') + calculate_adduct_mass('D3-H3')}
DEUTERATED_PREPS = {'deuteropermethylated': 'permethylated', 'deuteroperacetylated': 'peracetylated'}
# Substituents of modified monosaccharides (GlcNAc6S, Neu5Ac9Ac, ...) and of compositions, with how each changes the
# number of derivatized groups as glycowork has it (an O-sulfate takes a hydroxyl out of permethylation: -1, ...)
SUBSTITUENTS = {s: {'mass': composition_to_mass({s: 1}) - composition_to_mass({})} | {
    prep: round((composition_to_mass({s: 1}, sample_prep = parent) - composition_to_mass({}, sample_prep = parent) -
                 composition_to_mass({s: 1}) + composition_to_mass({})) / DERIVATIZATION_MASSES[parent])
    for prep, parent in [(p, DEUTERATED_PREPS.get(p, p)) for p in DERIVATIZATION_MASSES]} for s in ('S', 'P', 'Me', 'Ac', 'PCho', 'PEtN', '-H2O')}
# a sulfate on the amine of a hexosamine (GlcNS) leaves it one N-H, which permethylation caps where it would have made the amine a trimethylammonium
SUBSTITUENTS['NS'] = {'mass': SUBSTITUENTS['S']['mass']} | {
    prep: round((composition_to_mass({'HexN': 1, 'S': 1}, sample_prep = parent) - composition_to_mass({'HexN': 1}, sample_prep = parent) - SUBSTITUENTS['S']['mass']) / DERIVATIZATION_MASSES[parent])
    for prep, parent in [(p, DEUTERATED_PREPS.get(p, p)) for p in DERIVATIZATION_MASSES]}
# HexN is HexNAc without the N-acetyl on C2
mono_attributes['HexN'] = {
    'atoms': {'HexN' if f == 'HexNAc' else f: atoms for f, atoms in mono_attributes['HexNAc']['atoms'].items()},
    'mass': {
        'HexN' if f == 'HexNAc' else f: m - SUBSTITUENTS['Ac']['mass'] * (2 in mono_attributes['HexNAc']['atoms'][f])
        for f, m in mono_attributes['HexNAc']['mass'].items()}}
# how many derivatized groups each fragment of a base monosaccharide keeps
for mono in derivatization_sites['permethylated']:
    mono_attributes[mono] |= {prep: {frag: sum(s in atoms for s in sites[mono]) for frag, atoms in
                                     mono_attributes[mono]['atoms'].items()} for prep, sites in
                              derivatization_sites.items()}
# to be updated with a more empirical estimation once we have clear-cut annotation data
fragmentation_priors = {
    'cleavage_type': {
        -1: {  # negative ion mode
            'Y': 1.0, 'Z': 0.7, 'C': 0.4, 'B': 0.3,
            '02A': 0.6, '24A': 0.5, '03A': 0.45, '04A': 0.4,
            '35A': 0.35, '25A': 0.35, '13A': 0.3, '14A': 0.3, '15A': 0.25,
            '02X': 0.3, '04X': 0.25, '24X': 0.25, '03X': 0.2,
            '35X': 0.2, '25X': 0.2, '13X': 0.15, '14X': 0.15, '15X': 0.15, '12X': 0.15,
        },
        1: {  # positive ion mode
            'B': 1.0, 'Y': 0.9, 'C': 0.5, 'Z': 0.3,
            '02A': 0.5, '24A': 0.45, '04A': 0.4, '03A': 0.35,
            '35A': 0.3, '25A': 0.3, '13A': 0.25, '14A': 0.25, '15A': 0.2,
            '02X': 0.25, '04X': 0.2, '24X': 0.2, '03X': 0.15,
            '35X': 0.15, '25X': 0.15, '13X': 0.1, '14X': 0.1, '15X': 0.1, '12X': 0.1,
        },
    },
    'global_mod': {
        'H2O': 0.9, 'NH3': 0.7, 'CH2O': 0.5, 'C2H2O': 0.4, 'CO2': 0.7, 'NMe3': 0.8,
        'C2H4O2': 0.3, 'SO4': 0.6, 'PO4': 0.6, 'C3H8O4': 0.2,
        '+Acetate': 0.4, '+Na': 0.5, '+K': 0.3, '+Li': 0.5,
    },
    'multi_cleavage_penalty': {'glycosidic': 0.6, 'cross_ring': 0.35},
    # factor for a fragment one (odd-electron) or two hydrogen atoms off its even-electron mass, of radical activation methods (EED, EDD, NETD, UVPD, ETD)
    'hydrogen_shift': {1: 0.5, 2: 0.25},
    # an ion without a residue (HSO4-, a label's reporter ion) is specific to its group, so it outranks any single cleavage
    'small_ion': 1.5,
    # an open-chain ion of a labeled reducing end (CHAIN_IONS) is a cleavage of that residue, as likely as a Y ion
    'chain_ion': 1.0,
    # Alkali-cation-adducted fragments only (Na+/CID; from doi:10.1021/acs.jpca.6c00953): cross-ring dissociation needs reducing-end
    # ring-opening via the free anomeric O1, so it concentrates on the reducing-terminal residue.
    # X_1 cross-rings retain the reducing end and are the diagnostic class; cross-rings on
    # non-reducing-terminal residues are strongly disfavored. Detected per-fragment via the M_+Na
    # token, so protonated and negative-mode fragments (where internal 02A/24A are diagnostic) are untouched.
    'reducing_end_cross_ring': {'boost': 1.6, 'non_reducing_penalty': 0.2, 'adducts': {'+Na', '+K', '+Li'}},
}
# What a linkage-specific sialic acid derivatization makes of a carboxyl, written into the residue: at C1 of a sialic acid (Neu1Et5Ac is the ethyl ester of
# Neu5Ac, as glycowork writes its methyl ester Neu1Me5Ac), at C6 of a uronic acid (GlcA6Et)
CARBOXYL_TOKENS = {'ethyl ester': 'Et', 'methyl ester': 'Me', 'lactone': 'lactone', 'amide': 'N', 'methylamide': 'NMe', 'dimethylamide': 'NMe2',
                   'isopropylamide': 'NiPr', 'anilide': 'NPh', 'd5-anilide': 'NPhD5', 'nitrophenylhydrazide': 'NPH'}
CARBOXYL_LABELS = set()  # the residues derivatize_carboxyls made, which a composition counts like base residues
linkage_lability = {
    ('Neu5Ac', '2-3'): 1.0, ('Neu5Ac', '2-6'): 0.3, ('Neu5Ac', '2-8'): 0.5,
    ('Neu5Gc', '2-3'): 1.0, ('Neu5Gc', '2-6'): 0.3, ('Neu5Gc', '2-8'): 0.5,
    ('Kdn', '2-3'): 1.0, ('Kdn', '2-6'): 0.3,
    ('dHex', '1-2'): 0.7, ('dHex', '1-3'): 0.9, ('dHex', '1-4'): 0.6, ('dHex', '1-6'): 0.4,
}
DEFAULT_LABILITY = 0.5


def combine_global_mods(mods):
    """Canonical token for a combination of global modifications, e.g. ('H2O', 'H2O') -> '2H2O'"""
    counts = Counter(mods)
    return '|'.join(f"{n if n > 1 else ''}{name}" for name, n in sorted(counts.items()))


def parse_global_mod(global_mod):
    """Splits a global modification token back into its component modifications"""
    if not global_mod:
        return []
    components = []
    for chunk in global_mod.split('|'):
        multiple = re.match(r'(\d+)(.+)', chunk)
        components.extend([multiple.group(2)] * int(multiple.group(1)) if multiple else [chunk])
    return components


def global_mod_mass(global_mod, mode_mass = 0.0):
    """Total mass shift of a global modification token, adducts corrected for the charge carrier"""
    return sum(mono_attributes['Global']['mass'][x] - (mode_mass if x in ADDUCT_GLOBAL_MODS else 0)
               for x in parse_global_mod(global_mod))


# The hand tables split a nonulosonic acid's ring with a hydrogen moving across the 0,4 and 2,4 cleavages (0,4A and 2,4X keep one more)
ULOSONIC_HYDROGEN_SHIFT = {'02': 0, '04': 1, '24': -1}
ELEMENT_VALENCES = {'C': (4,), 'N': (3, 5), 'O': (2,), 'P': (3, 5), 'S': (2, 4, 6), 'F': (1,), 'Cl': (1,), 'Br': (1,), 'I': (1,)}


def smiles_mono_attributes(label):
    """Fragment tables of any monosaccharide glycowork can write as SMILES (Kdo, heptoses, furanoses, QuiNAc, ...), read off its atoms\n
    | Arguments:
    | :-
    | label (string): monosaccharide, e.g. 'Kdo4P', 'LDManHepOPEtN' or 'Araf'\n
    | Returns:
    | :-
    | Returns its mono_attributes entry: mass, retained carbons and derivatized groups of every cross-ring fragment cut_type_dict names
    | (only the 0,2/0,4/2,4 pairs of the hand tables for ulosonic acids) and of the whole residue, keyed by its map_to_basic label
    """
    key, tables = map_to_basic(label, obfuscate_ptm = False), []
    # a substituent at an unknown position (KdoOP, LDManHepOPEtN) counts on every fragment keeping a hydroxyl, as for the residues
    # derived from compositions, so the ring is read without it and the substituent added afterwards
    stripped = label
    for _, mod in [m for m in _split_token(label)[1] if m[0] is None and m[1][0] != 'N' and m[1] != 'A']:
        cut = stripped.rfind(mod)
        stripped = stripped[:cut] + stripped[cut + len(mod):]
    for token in dict.fromkeys((stripped, label)):
        smiles = glycan_to_smiles(token)
        atoms, bonds, rings, _ = parse_smiles(smiles)
        elements = [a[0] for a in atoms]
        adjacency, valence, double = {i: set() for i in range(len(atoms))}, [0] * len(atoms), set()
        for a, b, o in bonds:
            adjacency[a].add(b)
            adjacency[b].add(a)
            valence[a] += o
            valence[b] += o
            if o == 2:
                double |= {(a, b), (b, a)}
        if any(e not in ELEMENT_VALENCES or valence[i] > ELEMENT_VALENCES[e][-1] for i, e in enumerate(elements)):
            raise ValueError(f"'{token}' has no SMILES with standard valences")
        hydrogens = [tok.count('H') if tok[0] == '[' else next(v for v in ELEMENT_VALENCES[elements[i]] if v >= valence[i]) - valence[i]
                     for i, tok in enumerate(re.findall(r'\[[^\]]*\]|Br|Cl|[BCNOPSFI]', smiles))]
        numbering = None
        for cycle in _rings_of_atoms(bonds, rings):
            try:
                numbering = (cycle, *_number_residue(cycle, elements, adjacency))
                break
            except ValueError:
                continue
        # atom 0 is the anomeric oxygen, or the group taking its place (Glc1Me, GlcNAc1P), and has to hang off the anomeric carbon alone
        if numbering is None or len(adjacency[0]) != 1:
            raise ValueError(f"'{token}' has no sugar ring with a free anomeric position")
        cycle, number, ring_oxygen, anomeric = numbering
        ring = [ring_oxygen, anomeric]
        while step := [a for a in adjacency[ring[-1]] if a in cycle and a not in ring]:
            ring.append(step[0])
        # every O-H and N-H is methylated but a sulfate's (a phosphate's charged oxygen counts as its OH, an azide's charged nitrogen as nothing), and an amine not next to a
        # carbonyl, sulfonyl or phosphoryl group once more, as a trimethylammonium (derivatization_sites); acetylation caps alcohols and free amines once, never an O or N next
        # to a carbonyl, sulfonyl or phosphoryl group
        capped = {i for i in range(len(atoms)) if any(elements[o] in 'CSP' and any(elements[q] == 'O' and q != i and (o, q) in double
                                                                                     for q in adjacency[o]) for o in adjacency[i])}
        methyls = [hydrogens[i] + (atoms[i][1] < 0 and elements[i] == 'O') + (elements[i] == 'N' and hydrogens[i] > 0 and i not in capped)
                   if elements[i] in 'ON' and not (elements[i] == 'O' and any(elements[o] == 'S' for o in adjacency[i])) else 0 for i in range(len(atoms))]
        acetyls = [min(hydrogens[i], 1) if elements[i] in 'ON' and i not in capped and not atoms[i][1] else 0 for i in range(len(atoms))]
        acid = number[anomeric] == 2 and any(number.get(o) == 1 and any((o, q) in double for q in adjacency[o]) for o in adjacency[anomeric])
        cuts = [(i, j) for i in range(len(ring)) for j in range(i + 2, len(ring)) if (i, j) != (0, len(ring) - 1) and (not acid or f'{i}{j}' in ULOSONIC_HYDROGEN_SHIFT)]
        table = {'mass': {}, 'atoms': {}, 'permethylated': {}, 'peracetylated': {}}
        for i, j in [(None, None)] + cuts:
            # the two parts of the residue once ring bonds i and j are broken; the part with the anomeric carbon is a residue (minus water, and
            # minus the reducing-end group that the reducing-end bonus adds back), the other part keeps its atoms as they are
            broken = set() if i is None else {(ring[i], ring[i + 1]), (ring[i + 1], ring[i]), (ring[j], ring[(j + 1) % len(ring)]), (ring[(j + 1) % len(ring)], ring[j])}
            side, stack = {anomeric}, [anomeric]
            while stack:
                atom = stack.pop()
                for o in adjacency[atom]:
                    if o not in side and (atom, o) not in broken:
                        side.add(o)
                        stack.append(o)
            if i is not None and ring[i + 1] in side and ring[(j + 1) % len(ring)] in side:
                continue  # an anhydro bridge or a cyclic acetal keeps the residue in one piece
            for part, members in [('', side)] if i is None else [('X', side), ('A', set(range(len(atoms))) - side)]:
                name = key if i is None else f'{i}{j}{part}'
                if part and name not in cut_type_dict:
                    continue
                shift = ULOSONIC_HYDROGEN_SHIFT[f'{i}{j}'] * (1 if part == 'A' else -1) if acid and part else 0
                reducing = part != 'A'
                table['mass'][name] = sum(calculate_adduct_mass(elements[a]) + hydrogens[a] * HYDROGEN_MASS for a in members) + (shift - 2 * reducing) * HYDROGEN_MASS - reducing * calculate_adduct_mass('O')
                table['atoms'][name] = sorted(number[a] for a in members if a in number)
                table['permethylated'][name] = sum(methyls[a] for a in members) - reducing
                table['peracetylated'][name] = sum(acetyls[a] for a in members) - reducing
        tables.append(table)
    if len(tables) == 1:
        return tables[0]
    table, full = tables
    delta = {prop: full[prop][key] - table[prop][key] for prop in ['mass', *derivatization_sites]}
    return {prop: {f: v + delta[prop] if prop != 'atoms' and (table['peracetylated'][f] > 0 or f == key) else v for f, v in values.items()}
            for prop, values in table.items()}


# the hand tables of the base residues lack cross-rings (Hex 1,4A, HexNAc 0,3X, most of dHex, HexA, and Pen); they are filled from one stereoisomer each, which
# agrees with every hand entry, as masses, retained carbons and derivatized groups do not depend on the stereochemistry
for base, isomer in {'Hex': 'Glc', 'HexNAc': 'GlcNAc', 'HexN': 'GlcN', 'dHex': 'Fuc', 'HexA': 'GlcA', 'Pen': 'Xyl'}.items():
    generated = smiles_mono_attributes(isomer)
    for prop in ('mass', 'atoms', *derivatization_sites):
        mono_attributes[base][prop] = generated[prop] | mono_attributes[base][prop]
# inositol (GPI anchors) is a cyclitol without a ring oxygen and so without sugar cross-rings: only its residue, with the mass and derivatized groups of a Hex
mono_attributes['Ins'] = {prop: {'Ins': values['Hex']} for prop, values in mono_attributes['Hex'].items()}
# the metabolic chemical reporter residues of compositions (glycowork's REPORTER_RESIDUES: azidoacetyl sugars and the aminoacetyl ones their azides are reduced to), from one
# stereoisomer each, as for the base residues above
for _key, _isomer in {'HexNAz': 'GlcNAz', 'HexNGly': 'GlcNGly', 'Neu5Az': 'Neu5Az', 'Neu5Gly': 'Neu5Gly'}.items():
    _generated = smiles_mono_attributes(_isomer)
    _whole = next(f for f in _generated['mass'] if not f[0].isdigit())
    mono_attributes[_key] = {prop: {_key if f == _whole else f: v for f, v in values.items()} for prop, values in _generated.items()}


def derivatize_carboxyls(glycan, sialic_derivatization):
    """Writes a linkage-specific sialic acid derivatization into a glycan or composition, as residues with fragment tables of their own\n
    | Arguments:
    | :-
    | glycan (string or dict): glycan in IUPAC-condensed format, or a composition with linkage-resolved sialic acids (e.g., 'H5N4E1L1')
    | sialic_derivatization (string or tuple): 'EE', 'EEA', 'ME', 'DMA', 'SALSA', 'GQ', 'GQ-d5' (glycowork's SIALIC_DERIVATIZATIONS), or a pair of its SIALIC_PRODUCTS
    |                                          for a2-6 and a2-3/8/9 sialic acids\n
    | Returns:
    | :-
    | Returns the glycan with every sialic acid written as its product at C1 (Neu5Ac(a2-6) of ethyl esterification as Neu1Et5Ac(a2-6), a lactone as
    | Neu1lactone5Ac) and every uronic acid as the a2-6 product at C6 (GlcA6Et), or the composition with such residues as keys; the product's mass counts
    | on every fragment that keeps that carbon, the lactone's water loss included (it bridges to the neighboring residue, which is not modeled)
    """
    products = SIALIC_DERIVATIZATIONS.get(sialic_derivatization) if isinstance(sialic_derivatization, str) else tuple(sialic_derivatization)
    if products is None or len(products) != 2 or not set(products) <= SIALIC_PRODUCTS.keys():
        raise ValueError(f"Unknown sialic_derivatization {sialic_derivatization!r}; use one of {list(SIALIC_DERIVATIZATIONS)} or a pair of products for a2-6 and a2-3/8/9 sialic acids from {list(SIALIC_PRODUCTS)}.")
    deltas = [sum(calculate_adduct_mass(f) for f in SIALIC_PRODUCTS[p]) for p in products]
    # a product permethylated after the derivatization has its N-H capped instead of the carboxyl
    caps = [SIALIC_PRODUCT_CAPS[p] - 1 if SIALIC_PRODUCT_CAPS[p] is not None else 0 for p in products]
    # one product for every sialic acid needs no linkages
    same = products[0] == products[1]
    linked = {k: (base, i) for base, keys in SIALIC_KEYS.items() for i, k in enumerate(keys)} | {'HexA': ('HexA', 0)} | ({base: (base, 0) for base in SIALIC_KEYS} if same else {})
    composition = glycan if isinstance(glycan, dict) else canonicalize_composition(glycan) if is_composition(glycan) else None
    if composition is not None:
        if not same and (unknown := [k for k in SIALIC_KEYS if composition.get(k)]):
            raise ValueError(f"A linkage-specific derivatization makes something else of each sialic acid by its linkage, which {unknown} of {glycan} do not give; write them as a2-6 or a2-3 (e.g., 'H5N4E1L1').")
        sites = [(*linked[k], linked[k][0]) for k in composition if k in linked]
    else:
        sites = _carboxyl_sites(glycan)
        if not same and (unknown := [glycan[span[0]:span[1]] for _, i, span, _ in sites if i is None]):
            raise ValueError(f"A linkage-specific derivatization makes something else of each sialic acid by its linkage, which is unknown for {unknown} in '{glycan}' "
                             f"(a2-3/6, a2-?, or the reducing end); glycowork's resolve_sialic_linkages fills it in from a linkage-resolved composition.")
        glycan_to_graph_monos(glycan)  # the tables of the residues as written, which the derivatized ones build on
        sites = [(base, 0 if i is None else i, glycan[start:end], start, end) for base, i, (start, end), _ in sites]
    labels = {}
    for base, i, label, *_ in sites:
        new = label[:3] + '1' + CARBOXYL_TOKENS[products[i]] + label[3:] if base in SIALIC_KEYS else label + '6' + CARBOXYL_TOKENS[products[i]]
        old_key, new_key = map_to_basic(label, obfuscate_ptm = False), map_to_basic(new, obfuscate_ptm = False)
        if new_key not in mono_attributes and old_key in mono_attributes:
            carbon, table = 1 if base in SIALIC_KEYS else 6, mono_attributes[old_key]
            mono_attributes[new_key] = {'atoms': {new_key if f == old_key else f: a for f, a in table['atoms'].items()}} | {
                prop: {new_key if f == old_key else f: v + (deltas[i] if prop == 'mass' else caps[i] if prop == 'permethylated' else 0) * (carbon in table['atoms'][f]) for f, v in table[prop].items()}
                for prop in ['mass', *derivatization_sites] if prop in table}
        CARBOXYL_LABELS.add(new_key)
        labels[(label, i)] = new
    if composition is not None:
        out = {}
        for k, v in composition.items():
            new = labels[(linked[k][0], linked[k][1])] if k in linked else k
            out[new] = out.get(new, 0) + v
        return out
    for _, i, label, start, end in sorted(sites, key = lambda x: -x[3]):
        glycan = glycan[:start] + labels[(label, i)] + glycan[end:]
    return glycan


def glycan_to_graph_monos(glycan):
    """Monosaccharide-only view of glycowork's glycan graph; every floating part ({...}) is placed at its first possible position\n
    | Arguments:
    | :-
    | glycan (string): IUPAC-condensed glycan sequence\n
    | Returns:
    | :-
    | (1) a dictionary of node : monosaccharide
    | (2) an adjacency matrix of size monosaccharide X monosaccharide
    | (3) a dictionary of node : monosaccharide/linkage
    """
    # get_possible_topologies places one floating part per call, and a part left floating breaks the even/odd node order
    while '{' in glycan:
        glycan = get_possible_topologies(glycan)[0]
    ggraph = glycan_to_glycangraph(glycan)
    all_mask_dic = {k: d['string_labels'] for k, d in ggraph.nodes.items()}
    mono_mask_dic = {k // 2: v for k, v in all_mask_dic.items() if not k % 2}
    # A modified monosaccharide (GlcNAc6S, Neu5Ac9Ac, IdoA2S, GlcNS, ...) gets the tables of its base residue: each
    # substituent adds its mass and derivatization change to the cross-ring fragments keeping its position. One at an
    # unknown position (GalOS, ManOMe) is taken to sit on every fragment keeping a hydroxyl (the peracetylation sites) it
    # could occupy, as a sulfate carries the charge of the fragments that get observed
    for label in set(mono_mask_dic.values()):
        if (key := map_to_basic(label, obfuscate_ptm = False)) in mono_attributes:
            continue
        try:
            comp = glycan_to_composition(label)
        except ValueError:
            comp = {}
        base = [k for k in comp if k not in SUBSTITUENTS]
        modification = get_modification(label)
        positions = re.findall(r'((?:\d/)*\d|O)?(PCho|PEtN|Ac|Me|S|P)', modification)
        # glycowork's composition drops what it does not know (Qui3NAc becomes dHex, ManNAcA HexNAc), so a residue is
        # only derived if its substituents, an alditol, a stereo prefix, a lactone or an aglycone fully explain it; a substituent
        # written straight after another one belongs to it (GlcNAc1PP, Man3PMe, GlcN4PPEtN) and does not sit at an unknown position; a furanose (Galf2Ac,
        # GalfNAc) is no modified pyranose, though glycowork's composition counts it as one, and a modified inositol (Ins3PEtN) keeps only its residue
        explained = not (len(base) != 1 or comp[base[0]] != 1 or base[0] not in derivatization_sites['permethylated'] or
                         Counter(s for _, s in positions) != {k: v for k, v in comp.items() if k in SUBSTITUENTS and k != '-H2O'} or
                         re.sub(r'((?:\d/)*\d|O)?(PCho|PEtN|Ac|Me|S|P)|\d,\dlactone|^\d,\d-Anhydro-|^[DL]-|-ol$|^1(Ser|Thr|Asn|Cer)$', '', modification) or
                         re.search(r'(?<=[A-NP-Za-z])(PCho|PEtN|Ac|Me|S|P)', modification))
        core = map_to_basic(get_core(label), obfuscate_ptm = False)
        if not explained or core not in (base[0], 'Ins') or '-Anhydro-' in modification:
            # everything else (Kdo, heptoses, furanoses, QuiNAc, diphosphates, ...) is read off its atoms, if glycowork can write it as SMILES; one it cannot
            # write (Fru6P) keeps its residue, without cross-rings, where its composition explains it
            try:
                mono_attributes[key] = smiles_mono_attributes(label)
                continue
            except ValueError:
                if not explained:
                    continue
        base = base[0]
        # a substituent without a number sits on the amine of a hexosamine (GlcNS, a sulfate there an N-sulfate, also written GlcN2S), one on O at an unknown
        # hydroxyl, one at alternative positions (Gal3/6S) at one of them, so like O on every fragment keeping one of them
        subs = [('NS' if s == 'S' else s, {2}) if (not p or p == '2' and ('', 'S') not in positions) and get_core(label).endswith('N') else (s, {int(x) for x in p.split('/')} if p[:1].isdigit() else None)
                for p, s in positions] + [('-H2O', None)] * comp.get('-H2O', 0)
        base_attr = mono_attributes[base]
        frags = [f for f in base_attr['mass'] if f == base or core == base]
        hydroxyls = set(derivatization_sites['peracetylated'][base])
        in_frag = {f: [s for s, p in subs if (p if p is not None else hydroxyls) & set(base_attr['atoms'][f])]
                   for f in frags}
        mono_attributes[key] = {'atoms': {key if f == base else f: base_attr['atoms'][f] for f in frags}} | {
            prop: {key if f == base else f: base_attr[prop][f] + sum(SUBSTITUENTS[s][prop] for s in in_frag[f])
                   for f in frags} for prop in ['mass', *derivatization_sites]} | {
            'sulfates': {key if f == base else f: sum(s in ('S', 'NS') for s in in_frag[f]) for f in frags}}
    adj_matrix = np.zeros((len(mono_mask_dic), len(mono_mask_dic)), dtype = int)
    # glycowork alternates monosaccharide (even) and linkage (odd) nodes, with edges pointing parent -> linkage -> child
    for parent, children in ggraph.succ.items():
        for link in children:
            if link % 2:
                adj_matrix[link // 2, parent // 2] = 1
    return mono_mask_dic, adj_matrix, all_mask_dic


class MonoGraph:
    """The directed graph CandyCrumbs works on (residues, with edges pointing towards the reducing end and along a glycopeptide's peptide), in networkx's
    DiGraph layout (node : attribute dict, successors and predecessors as node : {neighbor : edge attribute dict}, one dict per edge) and with the part of
    its interface used here, iterating in its orders, so that every result is the one networkx gave. subgraph makes a graph over the same attribute
    dicts, in the order a networkx subgraph view iterates its nodes: a set rebuilt from them if it holds less than half of the graph's nodes, else the
    graph's order (neighbors always in the graph's order)"""
    __slots__ = ('_node', '_succ', '_pred', 'graph')

    def __init__(self, node = None, succ = None, pred = None, graph = None):
        self._node, self._succ, self._pred = {} if node is None else node, {} if succ is None else succ, {} if pred is None else pred
        self.graph = {} if graph is None else graph

    def __iter__(self):
        return iter(self._node)

    def __contains__(self, node):
        return node in self._node

    def __len__(self):
        return len(self._node)

    def __getitem__(self, node):
        return self._succ[node]

    @property
    def nodes(self):
        return NodeView(self._node)

    @property
    def edges(self):
        return EdgeView(self._succ)

    @property
    def out_degree(self):
        return DegreeView(self._succ, (self._succ,))

    @property
    def in_degree(self):
        return DegreeView(self._succ, (self._pred,))

    @property
    def degree(self):
        return DegreeView(self._succ, (self._succ, self._pred))

    def successors(self, node):
        return iter(self._succ[node])

    def predecessors(self, node):
        return iter(self._pred[node])

    def in_edges(self, node):
        return [(u, node) for u in self._pred[node]]

    def number_of_nodes(self):
        return len(self._node)

    def number_of_edges(self):
        return sum(map(len, self._succ.values()))

    def add_node(self, node, **attr):
        if node not in self._node:
            self._succ[node], self._pred[node], self._node[node] = {}, {}, {}
        self._node[node].update(attr)

    def add_edge(self, u, v, **attr):
        for node in (u, v):
            if node not in self._node:
                self._succ[node], self._pred[node], self._node[node] = {}, {}, {}
        data = self._succ[u].get(v, {})
        data.update(attr)
        self._succ[u][v] = self._pred[v][u] = data

    def subgraph(self, nodes):
        keep = set(n for n in nodes if n in self._node)
        order = keep if 2 * len(keep) < len(self._node) else [n for n in self._node if n in keep]
        return MonoGraph({n: self._node[n] for n in order}, {n: {v: d for v, d in self._succ[n].items() if v in keep} for n in order},
                         {n: {u: d for u, d in self._pred[n].items() if u in keep} for n in order}, self.graph)


class NodeView:
    """The nodes of a MonoGraph, as networkx's NodeView: iterates them, indexes their attribute dicts, and called with data gives (node, attribute dict)
    pairs, or with an attribute name (node, value or default) pairs"""
    __slots__ = ('_node',)

    def __init__(self, node):
        self._node = node

    def __iter__(self):
        return iter(self._node)

    def __len__(self):
        return len(self._node)

    def __contains__(self, node):
        return node in self._node

    def __getitem__(self, node):
        return self._node[node]

    def __call__(self, data = False, default = None):
        if data is False:
            return self
        return [(n, d) if data is True else (n, d.get(data, default)) for n, d in self._node.items()]

    def items(self):
        return self._node.items()

    def values(self):
        return self._node.values()


class EdgeView:
    """The edges of a MonoGraph, as networkx's OutEdgeView: iterates (u, v), indexes edge attribute dicts by (u, v), and called with data gives
    (u, v, attribute dict) triples, or with an attribute name (u, v, value or default) triples"""
    __slots__ = ('_succ',)

    def __init__(self, succ):
        self._succ = succ

    def __iter__(self):
        return ((u, v) for u, nbrs in self._succ.items() for v in nbrs)

    def __len__(self):
        return sum(map(len, self._succ.values()))

    def __getitem__(self, edge):
        return self._succ[edge[0]][edge[1]]

    def __call__(self, data = False, default = None):
        if data is False:
            return self
        return [(u, v, d) if data is True else (u, v, d.get(data, default)) for u, nbrs in self._succ.items() for v, d in nbrs.items()]


class DegreeView:
    """Degrees of a MonoGraph's nodes (the number of their neighbors in each of adjs), as networkx's degree views: indexed by node, called with a node
    for its degree, and iterating (node, degree) pairs in the graph's order"""
    __slots__ = ('_nodes', '_adjs')

    def __init__(self, nodes, adjs):
        self._nodes, self._adjs = nodes, adjs

    def __getitem__(self, node):
        return sum(len(adj[node]) for adj in self._adjs)

    def __call__(self, node = None):
        return self if node is None else self[node]

    def __iter__(self):
        return ((n, self[n]) for n in self._nodes)


def node_attributes(graph, attr):
    """networkx's get_node_attributes: node : value of attr, for the nodes of graph that have it"""
    return {n: d[attr] for n, d in graph._node.items() if attr in d}


def edge_attributes(graph, attr):
    """networkx's get_edge_attributes: (u, v) : value of attr, for the edges of graph that have it"""
    return {(u, v): d[attr] for u, nbrs in graph._succ.items() for v, d in nbrs.items() if attr in d}


def ancestors(graph, node):
    """networkx's ancestors: the nodes with a path to node, added to the set breadth-first, in the order networkx adds them"""
    found, queue = set(), [node]
    for n in queue:
        for p in graph._pred[n]:
            if p != node and p not in found:
                found.add(p)
                queue.append(p)
    return found


def nodes_outside(graph, nodes):
    """The nodes of graph not in nodes (a set of its nodes), as networkx's NodeView ^ nodes gives them: a set built in graph order, then copied, which
    can change its order"""
    return set({v for v in graph if v not in nodes})


def path_to(graph, source, target):
    """The path from source to target along successors, or None; every node here has at most one successor (towards the reducing end or the peptide's
    C-terminus), so this is the one path networkx's shortest_path and all_simple_paths find"""
    path = [source]
    while path[-1] != target:
        nxt = next(iter(graph._succ[path[-1]]), None)
        if nxt is None:
            return None
        path.append(nxt)
    return path


def relabel_graph(graph, mapping):
    """networkx's relabel_nodes with copy: a new graph with the nodes renamed by mapping (dict), in graph's order, attribute dicts copied"""
    new = MonoGraph()
    for n, d in graph._node.items():
        new.add_node(mapping.get(n, n))
        new._node[mapping.get(n, n)] = d.copy()
    for u, nbrs in graph._succ.items():
        for v, d in nbrs.items():
            new.add_edge(mapping.get(u, u), mapping.get(v, v), **d)
    new.graph.update(graph.graph)
    return new


def mono_graph_to_nx(mono_graph, directed = True):
    """Converts the output of glycan_to_graph_monos into a graph (MonoGraph, the same networkx gave), with the bonds as edge labels and the terminal and
    reducing-end labels\n
    | Arguments:
    | :-
    | mono_graph (tuple): output of glycan_to_graph_monos
    | directed (bool): bonds pointing from leaf to reducing end, the only kind of graph CandyCrumbs makes; default:True\n
    | Returns:
    | :-
    | Returns a MonoGraph of a glycan made up of only monosaccharides
    """
    if not directed:
        raise ValueError('CandyCrumbs only makes directed graphs')
    node_dict_mono, adj_matrix, all_dict = mono_graph
    gr = MonoGraph()
    # nodes in index order and the edges of the adjacency matrix row by row, as networkx's from_numpy_array adds them
    for n in range(len(node_dict_mono)):
        gr.add_node(n)
    for u, v in zip(*np.nonzero(adj_matrix)):
        gr.add_edge(int(u), int(v), bond_label = all_dict[(int(u) * 2) + 1])
    for n, label in node_dict_mono.items():
        gr._node[n]['string_labels'] = label
    for n in gr:
        gr._node[n]['termini'] = 'terminal' if gr.degree[n] == 1 else 'internal'
    gr._node[max(gr)]['reducing_end'] = 2
    return gr


def enumerate_subgraphs(nx_mono, masks = False, max_cuts = None, uncut = ()):
    """Returns the node sets of all connected induced subgraphs of a graph\n
    | Arguments:
    | :-
    | nx_mono (MonoGraph): monosaccharide only graph
    | masks (bool): whether to also return each node set as a bit mask (bit i for the i-th node in sorted order); default:False
    | max_cuts (int): leaves out node sets that have more than this many nodes, other than those in uncut, with a neighbor outside the set, as
    |                 generate_atomic_frags takes no others (some sets with more are still returned); default:None (all sets)
    | uncut (set): nodes never counted for max_cuts; default:()\n
    | Returns:
    | :-
    | Returns a list of node sets, one per connected induced subgraph (nx_mono.subgraph(node_set) gives the subgraph), and with masks, a list of their masks
    """
    n = nx_mono.number_of_nodes()
    by_size = [[] for _ in range(n)]
    if n > 1:
        # extend_subgraph's search (with all_sizes) with the extension and neighbors as bit masks; one search collects all sizes, a search per size would
        # repeat every smaller level, and each size keeps the order of its own search
        nodes = sorted(nx_mono)
        bit = {v: 1 << i for i, v in enumerate(nodes)}
        neighbor_bits = {v: sum(bit[u] for u in set(nx_mono.predecessors(v)) | set(nx_mono.successors(v))) for v in nx_mono}
        counted = sum(bit[v] for v in nx_mono if v not in uncut)

        def extend(subgraph, mask, extension, above, neighbors):
            if max_cuts is not None:
                # A node of the set whose neighbor is neither in the set nor in its extension stays cut in every set this search grows from it, as the
                # search only adds nodes of the extension and nodes beyond the set's neighbors: with more such nodes than max_cuts, none of them is wanted
                outside, cut, rest = ~(mask | extension), 0, mask & counted
                while rest:
                    low = rest & -rest
                    rest ^= low
                    if neighbor_bits[nodes[low.bit_length() - 1]] & outside:
                        cut += 1
                        if cut > max_cuts:
                            return
            by_size[len(subgraph)].append((subgraph, mask))
            if len(subgraph) < n - 1:
                while extension:
                    low = extension & -extension
                    extension ^= low
                    w = nodes[low.bit_length() - 1]
                    extend(subgraph | {w}, mask | low, extension | (neighbor_bits[w] & ~neighbors & above), above, neighbors | neighbor_bits[w])

        for node in nx_mono.nodes():
            # the nodes after this one
            above = -(bit[node] << 1)
            extend({node}, bit[node], neighbor_bits[node] & above, above, neighbor_bits[node])
    found = [x for size in by_size for x in size]
    return ([s for s, _ in found], [m for _, m in found]) if masks else [s for s, _ in found]


def enumerate_k_graphs(nx_mono, k):
    """Finds all connected induced subgraphs of size k, implementation of Wernicke, S. (2005). A Faster Algorithm for Detecting Network Motifs. In: Casadio, R., Myers, G. (eds) Algorithms in Bioinformatics\n
    | Arguments:
    | :-
    | nx_mono (MonoGraph): monosaccharide only graph
    | k (int): size of subgraphs to be enumerated\n
    | Returns:
    | :-
    | Returns a list of all subgraphs (MonoGraph) of size k
    """
    neighbor_dict = {v: set(nx_mono.predecessors(v)) | set(nx_mono.successors(v)) for v in nx_mono.nodes}
    k_subgraphs = []
    for node in nx_mono.nodes():
        node_neighbors = {x for x in neighbor_dict[node] if x > node}
        subgraph = {node}
        extend_subgraph(subgraph, node_neighbors, node, k, k_subgraphs, neighbor_dict, nx_mono)
    return k_subgraphs


def extend_subgraph(subgraph, extension, node, k, k_subgraphs, neighbor_dict, nx_mono, all_sizes = False, neighbors = None):
    """Main recursive feature of enumerate_k_graphs, calls itself to grow subgraph via an arbitrary path until it reaches size k\n
    | Arguments:
    | :-
    | subgraph (set): nodes making up a connected induced subgraph
    | extension (set): nodes neighboring the subgraph with a higher node label than the start node
    | node (int): single node used to start the subgraph and take neighbors higher than
    | k (int): size of subgraph at which to stop extending and add it to the list of subgraphs
    | k_subgraphs (list): list used to accumulate all subgraphs already found of size k
    | neighbor_dict (dict): mapping of all nodes and their neighbors in the original graph
    | nx_mono (MonoGraph): the original monosaccharide only graph being searched
    | all_sizes (bool): whether to also collect every smaller subgraph passed on the way to size k, as node sets instead of subgraph views; default:False
    | neighbors (set): all neighbors of the subgraph's nodes, if already at hand; default:None\n
    | Returns:
    | :-
    | Returns None
    """
    if len(subgraph) == k:
        k_subgraphs.append(subgraph if all_sizes else nx_mono.subgraph(subgraph))
        return None
    if all_sizes:
        k_subgraphs.append(subgraph)
    if neighbors is None:
        neighbors = {x for n in subgraph for x in neighbor_dict[n]}
    while extension:
        w = min(extension)
        extension.discard(w)
        # the exclusive neighbors of w: those that neighbor no node of the subgraph
        new_extension = extension | {x for x in neighbor_dict[w] - neighbors if x > node}
        extend_subgraph(subgraph | {w}, new_extension, node, k, k_subgraphs, neighbor_dict, nx_mono, all_sizes, neighbors | neighbor_dict[w])


def get_broken_bonds(subg, nx_edge_dict):
    """Determines bonds which are floating on the subgraph nodes\n
    | Arguments:
    | :-
    | subg (MonoGraph): a subgraph of the original monosaccharide only graph
    | nx_edge_dict (dict): a mapping of each edge in the original graph to its bond label\n
    | Returns:
    | :-
    | Returns a dict of bonds no longer in the subgraph and their bond label
    """
    subg_nodes = set(subg.nodes())
    # subg is an induced subgraph, so its floating bonds are exactly the edges with one end inside it
    return {bond: label['bond_label'] for bond, label in nx_edge_dict.items() if (bond[0] in subg_nodes) != (bond[1] in subg_nodes)}


def get_terminals(neighbor_dict, subg):
    """Determines all of the monosaccharides with fewer bonds than the original graph\n"""
    subg_nodes = set(subg)
    return [x for x in subg if not neighbor_dict[x] <= subg_nodes]


@lru_cache(maxsize = 4096)
def linkage_positions(bond_label, parent_label, taken = ()):
    """The ring positions of the parent residue a child's bond can sit at: its own (a1-3), the ones it lists (b1-3/4), or for an unknown position (?)
    every hydroxyl of the parent (the peracetylation sites of its base residue, less the positions its own substituents take; on a residue without
    such a table 3, 6, 2, 4 and 5, as far as it has them), less the positions taken by its other bonds at a known position (taken)"""
    position = bond_label.split('-')[-1]
    if position.isdigit():
        return (int(position),)
    positions = [int(p) for p in position.split('/') if p.isdigit()]
    if not positions:
        core = map_to_basic(get_core(parent_label), obfuscate_ptm = False)
        if core in derivatization_sites['peracetylated']:
            substituted = {int(p) for p in re.findall(r'(?<![\d/])(\d)(?=[A-Z])', get_modification(parent_label))}
            positions = [p for p in derivatization_sites['peracetylated'][core] if p not in substituted]
        else:
            basic = map_to_basic(parent_label, obfuscate_ptm = False)
            positions = [p for p in (3, 6, 2, 4, 5) if p in mono_attributes[basic]['atoms'][basic]]
    return tuple(p for p in positions if p not in taken) or tuple(positions)


def child_positions(graph, node, labels = None):
    """linkage_positions of each child of a residue in a graph (MonoGraph), as a dict child : positions; labels: string label by node, if not the
    graph's own"""
    bonds = {child: d['bond_label'] for child, d in graph._pred[node].items() if d['bond_label'] not in ('glycosite', 'peptide')}
    taken = tuple(sorted({int(b.split('-')[-1]) for b in bonds.values() if b.split('-')[-1].isdigit()}))
    parent_label = graph._node[node]['string_labels'] if labels is None else labels[node]
    return {child: linkage_positions(b, parent_label, taken = taken) for child, b in bonds.items()}


def atom_mods_init(subg, present_breakages, terminals, terminal_labels):
    """Creates the initial nested dict of each terminal node with floating bonds labeled 1 and the reducing end floating bond labeled 2\n
    | Arguments:
    | :-
    | subg (MonoGraph): a subgraph
    | present_breakages (dict): floating bonds and their bond label
    | terminals (list): node labels of nodes with floating bonds
    | terminal_labels (list): string labels of nodes in terminals\n
    | Returns:
    | :-
    | (1) a dict of each node label keying a dict of atoms in that node
    | (2) a dict of each node label keying its children with an ambiguous (3/4) or unknown (?) linkage, as (positions it can take, whether it is in the
    |     subgraph), which generate_mod_permutations places
    """
    atomic_mod_dict, ambiguous = {}, {}
    for terminal, terminal_label in zip(terminals, terminal_labels):
        terminal_label = map_to_basic(terminal_label, obfuscate_ptm = False)
        atomic_mod_dict[terminal] = dict.fromkeys(mono_attributes[terminal_label]['atoms'][terminal_label], 0)
        # every bond of the terminal to a child, in the subgraph or cut, for the positions a child at an ambiguous one can take
        bonds = [(d['bond_label'], True) for d in subg._pred[terminal].values() if d['bond_label'] not in ('glycosite', 'peptide')] + [
            (label, False) for bond, label in present_breakages.items() if bond[1] == terminal and bond[0] not in subg and label not in ('glycosite', 'peptide')]
        taken = tuple(sorted({int(b.split('-')[-1]) for b, _ in bonds if b.split('-')[-1].isdigit()}))
        ambiguous[terminal] = [(linkage_positions(b, terminal_label, taken = taken), kept) for b, kept in bonds if not b.split('-')[-1].isdigit()]
    for bond, bond_label in present_breakages.items():
        if bond_label == 'glycosite':
            if bond[0] in subg.nodes():
                atomic_mod_dict[bond[0]][3] = 1
            else:
                atomic_mod_dict[bond[1]][1] = 2
            continue
        if bond_label == 'peptide':
            if bond[0] in subg.nodes():
                atomic_mod_dict[bond[0]][6] = 3
            else:
                atomic_mod_dict[bond[1]][1] = 4
            continue
        if bond[0] in subg.nodes():
            # the child's own carbon in the bond, with or without an anomeric letter (a2-3, or 1-5 in teichoic acids)
            red_breakage = int(bond_label.split('-')[0][-1])
            atomic_mod_dict[bond[0]][red_breakage] = 2
        elif bond_label.split('-')[-1].isdigit():
            atomic_mod_dict[bond[1]][int(bond_label.split('-')[-1])] = 1
    return atomic_mod_dict, ambiguous


def get_mono_mods_list(root_node, subg, terminals, terminal_labels, nx_edge_dict, allowed_X_cleavages,
                       disable_A_cross_rings = False):
    """Determines all possible cross-ring modifications for each node label in terminals\n
    | Arguments:
    | :-
    | root_node (int): node label which is the root of the directed nx_mono the subgraph comes from
    | subg (MonoGraph): a subgraph
    | terminals (list): node labels of nodes with floating bonds
    | terminal_labels (list): string labels of nodes in terminals
    | nx_edge_dict (dict): a mapping of each edge in the original graph to its bond label
    | allowed_X_cleavages (list): X-type cross-rings allowed on the terminal nodes other than root_node
    | disable_A_cross_rings (bool): whether to strip out any A-type cross-rings; default: False\n
    | Returns:
    | :-
    | Returns a nested list with one list of modifications per terminal node
    """
    terminal_mods = []
    for node, label in zip(terminals, terminal_labels):
        basic_label = map_to_basic(label, obfuscate_ptm = False)
        if node == root_node:
            valid_A_frags = get_valid_A_frags(subg, node, label, nx_edge_dict)
            if disable_A_cross_rings:
                valid_A_frags = [x for x in valid_A_frags if x not in A_cross_rings]
            terminal_mods.append(valid_A_frags)
        else:
            # an X cross-ring keeps C1 and has to keep the positions of the children still in the fragment (0,4X of a branching Man keeps its 3-arm and
            # loses its 6-arm); one at an ambiguous (3/4) or unknown (?) position is placed by generate_mod_permutations
            kept = {int(p) for bond in subg.in_edges(node) if (p := nx_edge_dict[bond]['bond_label'].split('-')[-1]).isdigit()}
            terminal_mods.append([x for x in mono_attributes[basic_label]['mass'] if x == basic_label or (
                x in allowed_X_cleavages and kept <= set(mono_attributes[basic_label]['atoms'][x]))])
    return terminal_mods


def get_valid_A_frags(subg, node, label, nx_edge_dict):
    """Checks which A cross-ring fragmentation is possible for the input node\n
    | Arguments:
    | :-
    | subg (MonoGraph): a subgraph
    | node (int): label of node to be checked
    | label (string): string labels of nodes in terminals
    | nx_edge_dict (dict): a mapping of each edge in the original graph to its bond label\n
    | Returns:
    | :-
    | Returns a list of names of possible modifications
    """
    idx_label = map_to_basic(label, obfuscate_ptm = False)
    A_mods_list = [x for x in mono_attributes[idx_label]['mass'] if x in A_cross_rings or x == label]
    # (a child at an ambiguous (3/4) or unknown (?) position is placed by generate_mod_permutations)
    bond_numbers = set(int(p) for bond in subg.in_edges(node) if (p := nx_edge_dict[bond]['bond_label'].split('-')[-1]).isdigit())
    valid_A_mods_list = [mod for mod in A_mods_list
                         if bond_numbers <= set(mono_attributes[idx_label]['atoms'][mod])]
    return valid_A_mods_list


def place_ambiguous(atom_dict, ambiguous):
    """The atom dictionaries of a terminal's ring part (atom_dict, of the atoms a cross-ring retains) for every placement of its children at an ambiguous
    (3/4) or unknown (?) position (ambiguous, from atom_mods_init): a child in the fragment sits on a retained atom, a cut one either on a retained atom
    (a bond, labeled 1) or off the ring part (lost with the other part). Placements differing only in which free retained atoms the cut children take
    have one mass and name, so each set of cut children on the ring part comes once; none if no placement fits"""
    if not ambiguous:
        return [atom_dict]
    outcomes, dicts = {}, []

    def place(i, used, on_ring):
        if i == len(ambiguous):
            outcomes.setdefault(frozenset(c for c, _ in on_ring), on_ring)
            return
        positions, kept = ambiguous[i]
        for p in positions:
            if p in used or atom_dict.get(p):
                continue
            if p in atom_dict:
                place(i + 1, used | {p}, on_ring if kept else on_ring + ((i, p),))
            elif not kept:
                place(i + 1, used | {p}, on_ring)

    place(0, frozenset(), ())
    for _, placed in sorted(outcomes.items(), key = lambda x: sorted(x[0])):
        if (d := {**atom_dict, **{p: 1 for _, p in placed}}) not in dicts:
            dicts.append(d)
    return dicts


def generate_mod_permutations(terminals, terminal_labels, mono_mods_list, atomic_mod_dict_subg, peptide_ion_types = None, ambiguous = None):
    """Determines all possible monosaccharide modifications and their respective atom level representations\n
    | Arguments:
    | :-
    | terminals (list): node labels of nodes with floating bonds
    | terminal_labels (list): string labels of nodes in terminals
    | mono_mods_list (list): a nested list with one list of modifications per terminal node
    | atomic_mod_dict_subg (dict): nested dict of each terminal node with floating bonds labeled at each atom
    | peptide_ion_types (set): the peptide backbone ion types a cut peptide bond may give; default:None (all)
    | ambiguous (dict): the children of each terminal node at an ambiguous (3/4) or unknown (?) position, from atom_mods_init; default:None (none)\n
    | Returns:
    | :-
    | (1) a nested list of all possible cross ring level fragmentations for each terminal node
    | (2) a nested list of all possible bond fragmentation dictionaries for each terminal node
    """
    all_terminal_perms, all_mono_mods = [], []
    for node, label, mono_mods in zip(terminals, terminal_labels, mono_mods_list):
        label = map_to_basic(label, obfuscate_ptm = False)
        # (one atom dictionary per placement of the children at an ambiguous position, as each cross-ring retains its own atoms)
        possible_node_atoms = [(mod, d) for mod in mono_mods for d in place_ambiguous({k: v for k, v in atomic_mod_dict_subg[node].items() if
                                k in mono_attributes[label]['atoms'][map_to_basic(mod, obfuscate_ptm = False)]}, (ambiguous or {}).get(node))]
        mono_mods = [mod for mod, _ in possible_node_atoms]
        all_atom_dict_perms, all_mono_mod_perms = [], []
        for i, (_, atom_dict) in enumerate(possible_node_atoms):
            # every bond permutation of the atoms with floating bonds
            modded_atoms = [k for k, v in atom_dict.items() if v in bond_type_helper]
            dict_perms = [{**atom_dict, **dict(zip(modded_atoms, perm))} for perm in product(*(bond_type_helper[atom_dict[y]] for y in modded_atoms))]
            if label not in W_SIDE_CHAIN_LOSSES:
                dict_perms = [x for x in dict_perms if 'peptide_w' not in x.values()]
            if peptide_ion_types is not None:
                dict_perms = [x for x in dict_perms if all(v[8:] in peptide_ion_types for v in x.values() if isinstance(v, str) and v.startswith('peptide_'))]
            all_atom_dict_perms.extend(dict_perms)
            all_mono_mod_perms.extend(len(dict_perms) * [mono_mods[i]])
        all_terminal_perms.append(all_atom_dict_perms)
        all_mono_mods.append(all_mono_mod_perms)
    return all_mono_mods, all_terminal_perms


def precalculate_mod_masses(all_mono_mods, all_terminal_perms, terminal_labels, global_mods,
                            sample_prep = 'underivatized', charge = -1):
    """Determines the masses of all possible monosaccharide modifications and their respective atom level representations\n
    | Arguments:
    | :-
    | all_mono_mods (list): all possible cross ring level fragmentations
    | all_terminal_perms (list): all possible bond fragmentation dictionaries
    | terminal_labels (list): string labels of nodes in terminals
    | global_mods (list): possible global modifications
    | sample_prep (string): underivatized/permethylated/peracetylated
    | charge (int): negative/positive charge state of precursor\n
    | Returns:
    | :-
    | (1) a nested list with the mass of each cross ring option per terminal node
    | (2) a nested list with the mass of each bond fragmentation option per terminal node
    | (3) a list of masses corresponding to each of the global mods
    """
    deriv_mass = DERIVATIZATION_MASSES.get(sample_prep, 0)
    all_mono_mod_masses = []
    for mods, label in zip(all_mono_mods, terminal_labels):
        label_basic = map_to_basic(label, obfuscate_ptm = False)
        masses = []
        for mod in mods:
            mod_basic = map_to_basic(mod, obfuscate_ptm = False)
            masses.append(mono_attributes[label_basic]['mass'][mod_basic] + get_derivatization_mass(label_basic, mod_basic, sample_prep))
        all_mono_mod_masses.append(masses)
    # a glycosidic cleavage frees the hydroxyl the bond had taken, which stays underivatized
    active_bond_masses = bond_masses | {'bond': -deriv_mass, 'no_bond': -(WATER_MASS + deriv_mass)} if deriv_mass else bond_masses
    all_atom_dict_masses = []
    for node, label in zip(all_terminal_perms, terminal_labels):
        node_dict_masses = []
        for mod in node:
            present_atom_mods = [active_bond_masses[x] for x in mod.values() if x in active_bond_masses]
            if 'peptide_w' in mod.values():
                present_atom_mods.append(-W_SIDE_CHAIN_LOSSES[label])
            node_dict_masses.append(sum(present_atom_mods))
        all_atom_dict_masses.append(node_dict_masses)
    mode_mass = -PROTON_MASS if charge < 0 else PROTON_MASS
    global_mods_mass = [global_mod_mass(x, mode_mass) for x in global_mods[1:]]
    return all_mono_mod_masses, all_atom_dict_masses, global_mods_mass


def temporary_root_calc_func(subg, parent_graph = None):
    """Determines whether and where to add label and extra oxygen masses to the reducing end of a glycan\n"""
    reducing_ends = list(node_attributes(subg, 'reducing_end'))
    if not reducing_ends:
        return False, None
    graph = subg if parent_graph is None else parent_graph
    bond_labels = edge_attributes(graph, 'bond_label')
    for red_end in reducing_ends:
        for x in graph.in_edges(red_end):
            if bond_labels.get(x) == 'glycosite':
                return False, None
    return True, red_end


def reducing_end_bonus(root_mods, mass_tag, sample_prep = 'underivatized', root_label = None):
    """The mass a fragment holding the reducing end gains from it, for each cross-ring option of the reducing-end residue: its water, label (mass_tag)
    and extra derivatized groups, or with an A cross-ring only the label and groups if it keeps C1 of root_label (none without root_label)"""
    is_not_A = np.array([rm not in A_cross_rings for rm in root_mods])
    # a derivatized reducing end carries one more group, and an alditol (mass_tag of 2 H) one more again
    re_deriv = DERIVATIZATION_MASSES.get(sample_prep, 0) * (1 + (abs(mass_tag - 2 * HYDROGEN_MASS) < 0.01))
    bonus = np.where(is_not_A, WATER_MASS + mass_tag + re_deriv, 0.0)
    if root_label is not None:
        root_basic = map_to_basic(root_label, obfuscate_ptm = False)
        for idx in np.where(~is_not_A)[0]:
            rm = root_mods[idx]
            if 1 in mono_attributes.get(root_basic, {}).get('atoms', {}).get(
                    map_to_basic(rm, obfuscate_ptm = False), []):
                bonus[idx] += mass_tag + re_deriv
    return bonus


def preliminary_calculate_mass(mono_mods_mass, atom_mods_mass, global_mods_mass, terminals,
                               inner_mass, bonus_root_mass, bonus_root_node, mass_tag, charge, mono_mod_perms,
                               perm_indices, sample_prep = 'underivatized', root_label = None):
    """Determines the mass of every requested permutation of monosaccharide, atom, and global modification\n
    | Arguments:
    | :-
    | mono_mods_mass (list): nested list with the mass of each cross ring option per terminal node
    | atom_mods_mass (list): nested list with the mass of each bond fragmentation option per terminal node
    | global_mods_mass (list): masses corresponding to each of the global mods
    | terminals (list): node labels of the terminal nodes
    | inner_mass (float): total mass of non-terminal nodes in subgraph
    | bonus_root_mass (bool): whether the subgraph holds the reducing end of the glycan, which adds its reducing-end mass
    | bonus_root_node (int): the node label of that reducing end
    | mass_tag (float): mass of the glycan label or reducing end modification
    | charge (int): assumed charge of glycan
    | mono_mod_perms (list): nested list with the name of each cross ring option per terminal node
    | perm_indices (array): one row per permutation to calculate, holding the option index of each terminal node
    | sample_prep (string): underivatized/permethylated/peracetylated
    | root_label (string): string label of the reducing-end node, for the A cross-rings keeping its C1; default:None\n
    | Returns:
    | :-
    | Returns a list every single mass of each modification combination for each cross ring combination
    """
    mode_mass = -PROTON_MASS if charge < 0 else PROTON_MASS
    bonus_pep_mass = WATER_MASS if any(isinstance(x, str) and x.split('-')[0] == '0' for x in terminals) else 0
    mono_arr = np.stack([np.array(x)[perm_indices[:, i]] for i, x in enumerate(mono_mods_mass)], axis = 1)
    atom_arr = np.stack([np.array(x)[perm_indices[:, i]] for i, x in enumerate(atom_mods_mass)], axis = 1)
    base_masses = inner_mass + mode_mass + bonus_pep_mass + mono_arr.sum(axis = 1) + atom_arr.sum(axis = 1)
    if bonus_root_mass:
        root_node_idx = terminals.index(bonus_root_node)
        base_masses += reducing_end_bonus(mono_mod_perms[root_node_idx], mass_tag, sample_prep, root_label)[perm_indices[:, root_node_idx]]
    if not global_mods_mass:
        return base_masses.tolist()
    global_arr = np.array(global_mods_mass)
    expanded = base_masses[:, np.newaxis] + np.concatenate([[0.0], global_arr])
    return expanded.ravel().tolist()


GLYCAN_ONLY_GLOBAL_MODS = {'CH2O', 'C2H2O', 'C2H4O2', 'C2HD3O2', 'C3H8O4', 'CO2', 'NMe3', 'SO4', 'PO4'}
PEPTIDE_ONLY_GLOBAL_MODS = {'NH3'}
# labels whose primary amide loses ammonia, so a glycan fragment that keeps the labeled reducing end loses NH3 like a peptide does: 2-AB Y ions of
# positive-mode ion-trap CID show [Y - NH3]+ as strong as Y itself (Gal-GalNAc-2AB: Y1 342.17 and 325.14 at the top of the spectrum)
AMIDE_LABELS = ('2AB',)
AMIDE_LABEL_MASSES = [calculate_adduct_mass(modification_formula_dict[x]) for x in AMIDE_LABELS]
ADDUCT_GLOBAL_MODS = {'+Na', '+K', '+Li', '+Acetate'}
# the methanol only permethylated glycans lose, with its deuterated caps when deuteropermethylated, and the acetic acid-d3 of deuteroperacetylated ones (a uronic
# acid that closed a lactone in place of taking an acetyl is lighter by the same C2HD3O2)
METHANOL_LOSSES = {'permethylated': 'CH4O', 'deuteropermethylated': 'CD3OH', 'deuteroperacetylated': 'C2HD3O2'}
# Only small neutral losses realistically occur more than once on a single fragment; combining the
# bulkier cross-ring losses would inflate the search space without describing real chemistry
REPEATABLE_GLOBAL_MODS = ('H2O', 'NH3')
# metal cations on a free glycan's fragment: one carries the charge, more neutralize acidic groups or carry more charges ([F+2Na-H]+, [F+2Na]2+)
METAL_GLOBAL_MODS = {'+Na', '+K', '+Li'}
# the ones a metal adduct precursor's fragments may carry unless its ion names another (precursor_metals): a +Li fragment lies one oxygen (16.0 Da) below the
# +Na fragment of the same cleavage, so sodiated precursors would gain chance annotations
DEFAULT_METAL_CATIONS = {'+Na', '+K'}


def precursor_metals(adducts):
    """metal_cations for the fragments of a precursor read as these adduct ions ('Li+', or ion names such as '[M+2Li]2+'): the metals of METAL_GLOBAL_MODS
    beyond DEFAULT_METAL_CATIONS that they name, else True (the default ones)"""
    return {f'+{m}' for a in adducts for m in re.findall(r'[A-Z][a-z]?', a)} & (METAL_GLOBAL_MODS - DEFAULT_METAL_CATIONS) or True


def is_metal_cut(cut):
    """whether a Domon-Costello entry is only the metal an adduct ion's fragment carries (M_+Na, M_2+Na): its charge carrier, no cleavage"""
    return cut.startswith('M_') and set(parse_global_mod(cut[2:])) <= METAL_GLOBAL_MODS
# Global modifications a fragment of a glycopeptide composition can carry, by the kind of ion (glycan-only, intact peptide, backbone ion): in spectra of
# identified glycopeptides (HCD, EThcD, ETD) only these were annotated more often than in the same spectra shifted out of tolerance; metal adducts, CH2O,
# CO2, C3H8O4 and H2O + NH3 never were, nor NH3 or two waters on backbone ions; a Met sulfoxide's CH3SOH leaves the intact peptide and backbone ions keeping it
GLYCOPEPTIDE_GLOBAL_MODS = {'No Peptide': {'H2O', '2H2O', 'C2H4O2'}, 'Peptide': {'H2O', '2H2O', 'NH3', '2NH3', 'C2H2O', 'C2H4O2', 'CH3SOH'}, 'backbone': {'H2O', 'CH3SOH'}}
BASIC_RESIDUES = {'H', 'K', 'R', 'j', 'k', 'g', 'b', 'o', 'u', 'z', 'e', 'h', 'B', 'Z', 'X'}
# radical activation (electrons or UV photons) gives free glycans fragments one hydrogen atom off their even-electron mass (odd-electron ions) or two
# (hydrogen-shifted ions), written as global modifications (M_+H, M_2-H|H2O) that are no cleavage
RADICAL_METHODS = {'ETD', 'ECD', 'EThcD', 'ETciD', 'EED', 'EDD', 'NETD', 'UVPD'}
# Electron transfer or capture to a multiply protonated glycopeptide leaves the intact molecule with all its protons at a lower charge (no dissociation),
# one hydrogen atom more or less, and losing small groups from the radical: NH3, H2O, CO2 + H, and ketene or acetamide (ketene + NH3) of the HexNAc
# N-acetyl groups. In spectra of identified glycopeptides these were the most intense peaks left unannotated, each loss with these hydrogen shifts
# (relative to all protons kept) matched more often than in the same spectra shifted out of tolerance
CHARGE_REDUCING_METHODS = {'ETD', 'ECD', 'EThcD', 'ETciD'}
CHARGE_REDUCED_LOSSES = (((), (0, 1)), (('NH3',), (0, 1)), (('H2O',), (0, 1)), (('H2O', 'NH3'), (0,)), (('C2H2O',), (0, 1)), (('C2H2O', 'NH3'), (-1, 0)),
                         (('CO2',), (-1,)))
HYDROGEN_ATOMS = {'+H', '-H'}
HYDROGEN_SHIFTS = ('+H', '-H', '2+H', '2-H')
# Ions without a residue, as m/z of the singly charged ion with what a glycan needs to give it and labels for domon_costello_to_mpl/_html: the inorganic
# anions of sulfates and phosphates (negative mode; SO3- is a radical anion), and in positive mode the protonated label of a reductively aminated glycan
# (its net reducing-end formula, glycowork's, lacks the label's oxygen), the diethylmethyleneammonium ion of procainamide's side chain, and of RapiFluor-MS's
# urea the protonated isocyanate of its amine (C17H21N4O2+, 313.1659) and that minus diethylamine (C13H10N3O2+, 240.0768): in HCD, at 2% of the base peak
# or more, in 18 and 17 of the 18 spectra of GPST000705 (median 18% and 34% of it), against 14 and 0 of 26,928 other positive Orbitrap spectra (0.01 Da).
# A phosphorylcholine leaves as protonated phosphocholine (184.0733) and choline (104.1070), in positive mode: at 2% of the base peak or more in 97% and 85%
# of 197 MALDI-TOF/TOF spectra of glycans with one, against 11% and 13% of 655 and 587 of glycans without
SMALL_IONS = {'HSO4': (calculate_adduct_mass('HSO4') + ELECTRON_MASS, 'S', 'HSO_{4}^{-}', 'HSO<sub>4</sub><sup>-</sup>'),
              'SO3': (calculate_adduct_mass('SO3') + ELECTRON_MASS, 'S', 'SO_{3}^{-\u2022}', 'SO<sub>3</sub><sup>-&bull;</sup>'),
              'H2PO4': (calculate_adduct_mass('H2PO4') + ELECTRON_MASS, 'P', 'H_{2}PO_{4}^{-}', 'H<sub>2</sub>PO<sub>4</sub><sup>-</sup>'),
              'PO3': (calculate_adduct_mass('PO3') + ELECTRON_MASS, 'P', 'PO_{3}^{-}', 'PO<sub>3</sub><sup>-</sup>')} | {
    label: (calculate_adduct_mass(modification_formula_dict[label] + 'O') + PROTON_MASS, label, f'[{label}+H]^{{+}}', f'[{label}+H]<sup>+</sup>')
    for label in ('2AA', '2AB', 'procainamide')} | {
    'C5H12N': (calculate_adduct_mass('C5H12N') - ELECTRON_MASS, 'procainamide', 'C_{5}H_{12}N^{+}', 'C<sub>5</sub>H<sub>12</sub>N<sup>+</sup>'),
    'C17H21N4O2': (calculate_adduct_mass('C17H21N4O2') - ELECTRON_MASS, 'RFMS', 'C_{17}H_{21}N_{4}O_{2}^{+}', 'C<sub>17</sub>H<sub>21</sub>N<sub>4</sub>O<sub>2</sub><sup>+</sup>'),
    'C13H10N3O2': (calculate_adduct_mass('C13H10N3O2') - ELECTRON_MASS, 'RFMS', 'C_{13}H_{10}N_{3}O_{2}^{+}', 'C<sub>13</sub>H<sub>10</sub>N<sub>3</sub>O<sub>2</sub><sup>+</sup>'),
    'C5H15NO4P': (calculate_adduct_mass('C5H15NO4P') - ELECTRON_MASS, 'PCho', 'C_{5}H_{15}NO_{4}P^{+}', 'C<sub>5</sub>H<sub>15</sub>NO<sub>4</sub>P<sup>+</sup>'),
    'C5H14NO': (calculate_adduct_mass('C5H14NO') - ELECTRON_MASS, 'PCho', 'C_{5}H_{14}NO^{+}', 'C<sub>5</sub>H<sub>14</sub>NO<sup>+</sup>')}
# Ions of the open chain a reductive amination label makes of the reducing-end residue, in negative mode, where the label holds the charge: the label with
# carbons C1 to Ck of that residue (^{0,k}X_0, a bond of the chain cleaved), as such or after losing water, hydrogen and, from a HexNAc, acetamide or acetic
# acid, as {name: (k, HexNAc only)}, the losses written in the name. These are the ones 2AB N-glycans give in >= 25% of their HCD spectra against <= 2% for
# m/z-shifted decoys (GPST000651: 6.5 of them per spectrum against 0.08, 173.07 ^{0,3}X_0 - C2H5NO - H2O in 89%); an alditol gives them at chance (0 in the 91
# timsTOF N-glycan spectra whose top 100 peaks reach their m/z, ion traps cut them off).
# Like other X cross-rings, disable_X_cross_rings strips them, so the pipeline's annotation scores do not count them: they are the same for every candidate
# structure, and counting them only loosened the score gates (GPST000651 F1 0.761 -> 0.749, 4 more FP rows of the database fallback). They are in SMALL_IONS
# for their names, without an m/z, which chain_ions computes
CHAIN_IONS = {'02X0': (2, False), '02X0-H2O': (2, False), '02X0-H2': (2, False), '02X0-C2H5NO': (2, True), '02X0-C2H4O2': (2, True), '03X0-H2O': (3, False),
              '03X0-C2H5NO-H2O': (3, True), '04X0': (4, False), '04X0-H2O': (4, False), '04X0-2H2O': (4, False), '04X0-C2H5NO-H2O': (4, True),
              '04X0-C2H5NO-2H2O': (4, True), '04X0-C2H5NO-H2O-H2': (4, True)}
AMINATED_LABELS = ('2AA', '2AB', 'procainamide', 'PA')
SMALL_IONS |= {name: (None, 'chain', f'^{{0,{k}}}X_{{0}}' + ''.join(' - ' + re.sub(r'(?<=[A-Za-z])(\d+)', r'_{\1}', x) for x in name.split('-')[1:]),
                      f'<sup>0,{k}</sup>X<sub>0</sub>' + ''.join(' - ' + re.sub(r'(?<=[A-Za-z])(\d+)', r'<sub>\1</sub>', x) for x in name.split('-')[1:]))
               for name, (k, _) in CHAIN_IONS.items()}


def acidic_groups(label):
    """How many acidic groups (carboxyl, sulfate, phosphate) a monosaccharide or a composition key has, each of which can hold a metal cation as a salt"""
    carboxyl = label not in CARBOXYL_LABELS and (label.startswith(('Neu', 'Kdn', 'Kdo')) or map_to_basic(label, obfuscate_ptm = False).startswith('HexA'))
    return carboxyl + len(re.findall(r'(?:\d|O|N|^)(?:S|P)(?![a-z])', label))


def small_ions(residues, charge, mass_tag):
    """The ions without a residue (SMALL_IONS) a glycan gives, as {token: m/z}: in negative mode those of its sulfates and phosphates, in positive
    mode the reporter ions of its reducing-end label, recognized by mass_tag, and those of its phosphorylcholines\n
    | Arguments:
    | :-
    | residues (iterable): the glycan's monosaccharide labels, or the keys of a composition
    | charge (int): the precursor's charge, whose sign sets the ion mode
    | mass_tag (float): mass of the glycan label or reducing end modification, as in CandyCrumbs\n
    | Returns:
    | :-
    | Returns a dict of fragment name ('I_HSO4') : m/z
    """
    if charge < 0:
        # a sulfate follows a position, O or the amine of a hexosamine (GlcNS), a phosphate a position or O (Man6P; not the P of Pen, Pse, Pyr); a composition has S/P
        present = {s for s, pattern in (('S', r'(\d|O|N)S(?![a-z])'), ('P', r'(\d|O)P(?![a-z])')) if any(r == s or re.search(pattern, r) for r in residues)}
    else:
        # (RFMS where glycowork names it, from 1.12.3)
        present = {label for label in ('2AA', '2AB', 'procainamide', 'RFMS') if mass_tag is not None and label in modification_formula_dict and
                   abs(mass_tag - calculate_adduct_mass(modification_formula_dict[label])) < 0.01} | ({'PCho'} if any('PCho' in r for r in residues) else set())
    return {f'I_{k}': v[0] for k, v in SMALL_IONS.items() if v[1] in present}


def chain_ions(root_label, charge, mass_tag, sample_prep = 'underivatized'):
    """The open-chain ions of a labeled reducing end (CHAIN_IONS) a glycan gives, as {token: m/z}: in negative mode, for an underivatized Hex or HexNAc
    carrying a reductive amination label, recognized by mass_tag\n
    | Arguments:
    | :-
    | root_label (string): the reducing-end monosaccharide
    | charge (int): the precursor's charge, whose sign sets the ion mode
    | mass_tag (float): mass of the glycan label or reducing end modification, as in CandyCrumbs
    | sample_prep (string): underivatized/permethylated/peracetylated\n
    | Returns:
    | :-
    | Returns a dict of fragment name ('I_02X0') : m/z
    """
    base = map_to_basic(root_label, obfuscate_ptm = False)
    if charge > 0 or sample_prep != 'underivatized' or base not in ('Hex', 'HexNAc') or mass_tag is None or not any(
            abs(mass_tag - calculate_adduct_mass(modification_formula_dict[x])) < 0.01 for x in AMINATED_LABELS):
        return {}
    # each carbon of the chain as CH2O, the N-acetylated C2 of a HexNAc as C3H5NO; the label with C1 alone is the label plus CH2O
    carbons = [calculate_adduct_mass('C3H5NO') if base == 'HexNAc' and i == 1 else calculate_adduct_mass('CH2O') for i in range(6)]
    return {f'I_{name}': mass_tag + sum(carbons[:k]) - sum(int(n or 1) * calculate_adduct_mass(f) for n, f in (re.fullmatch(r'(\d*)(.+)', x).groups()
                                                                                                         for x in name.split('-')[1:])) - PROTON_MASS
            for name, (k, hexnac) in CHAIN_IONS.items() if base == 'HexNAc' or not hexnac}


def update_global_mods(subg, global_mods, special_residues, amide_label = False):
    """Returns the valid list of global modifications for a given subgraph\n
    | Arguments:
    | :-
    | subg (MonoGraph): a subgraph
    | global_mods (list): global modifications of the whole glycan, from get_initial_global_mods
    | special_residues (list): residues of the glycan with losses of their own (CO2 of acids, NMe3 of PCho, SO4 of S, PO4 of P), from get_initial_global_mods
    | amide_label (bool): whether the reducing end carries a label of AMIDE_LABELS, whose NH3 loss fragments holding the reducing end may show; default:False\n
    | Returns:
    | :-
    | Returns a list of modification names
    """
    all_labels = list(node_attributes(subg, 'string_labels').values())
    node_labels = ''.join(v for v in all_labels if len(v) > 1)
    excluded = set()
    if not node_labels:
        excluded |= GLYCAN_ONLY_GLOBAL_MODS
    if all(len(v) > 1 for v in all_labels) and not (amide_label and any('reducing_end' in d for d in subg.nodes.values())):
        excluded |= PEPTIDE_ONLY_GLOBAL_MODS
    subg_global_mods = [x for x in global_mods if not (excluded & set(parse_global_mod(x)))]
    # the lactones of a deuteroperacetylated glycan (get_initial_global_mods) are those of a fragment's own uronic acids; without one it only loses acetic acid-d3 itself
    if 'C2HD3O2' in global_mods and not any(map_to_basic(v, obfuscate_ptm = False).startswith('HexA') and not v.startswith('IdoA2S') for v in all_labels if len(v) > 1):
        subg_global_mods = [x for x in subg_global_mods if x is None or 'C2HD3O2' not in x or x == 'C2HD3O2']
    # residue by residue (the joined labels of Glc(a1-4)Ara contain GlcA), with every uronic acid (IdoA, GalA) as HexA and only phosphate
    # substituents (Man6P, GlcNAcOP) as P, not the P of Pen, Pse, Pyr or Prop, nor that of PCho and PEtN, diesters that lose no HPO3; a derivatized carboxyl
    # (derivatize_carboxyls) loses no CO2
    present_specials = [x for x in special_residues if any(re.search(r'(\d|O)P(?![a-z]|Cho|EtN)', v) if x == 'P' else x in v or (
        x == 'HexA' and map_to_basic(v, obfuscate_ptm = False).startswith(x)) for v in all_labels if len(v) > 1 and v not in CARBOXYL_LABELS)]
    if not present_specials:
        return subg_global_mods
    own = [mod for mod, present in (('CO2', any(k in present_specials for k in ['Neu5Ac', 'Neu5Gc', 'Neu5Az', 'Neu5Gly', 'GlcA', 'HexA', 'Kdn'])),
                                    ('NMe3', 'PCho' in present_specials), ('SO4', 'S' in present_specials), ('PO4', 'P' in present_specials)) if present]
    # with hydrogen shifts (radical activation), a residue's own loss can come with one too
    return subg_global_mods + own + [combine_global_mods([mod] + parse_global_mod(s)) for mod in own for s in HYDROGEN_SHIFTS if s in global_mods]


def mod_count(node_mod, global_mod):
    """Given a description of subgraph modifications, returns a summed count of modifications\n
    | Arguments:
    | :-
    | node_mod (nested list): nested list of (i) monosaccharide level modifications and (ii) atom level modifications
    | global_mod (string): description of global modification, or None if no modification\n
    | Returns:
    | :-
    | Returns a sum of modifications
    """
    # a hydrogen shift alone (M_+H) is no cleavage
    c = 1 if global_mod is not None and not set(parse_global_mod(global_mod)) <= HYDROGEN_ATOMS else 0
    c += sum(1 for k in node_mod[0] if k in A_cross_rings or k in X_cross_rings)
    c += sum(1 for n in node_mod[1] for k in n.values() if isinstance(k, str))
    return c


def extend_masses(fragment_masses, charge):
    """Extends a list of masses with the additional masses to include multiply charged fragments in the filter\n
    | Arguments:
    | :-
    | fragment_masses (list): a list of observed masses to be searched for possible fragments
    | charge (int): the charge to use when calculating multiply charged masses\n
    | Returns:
    | :-
    | Returns an array of both the input masses and the other masses at which to search to assign multiply charged fragments to the initial masses
    """
    fragment_masses = np.asarray(fragment_masses, dtype = float)
    return np.concatenate([fragment_masses] + [fragment_masses * z - (z - 1) * PROTON_MASS * np.sign(charge) for z in range(2, abs(charge) + 1)])


def annotate_subgraph(node_data, succ, graph_attributes, mono_mods, atom_mods, global_mod, terminals):
    """Builds a fragment: a graph of the nodes and edges of a subgraph with the node, atom, and global modification attributes describing the cleavages\n
    | Arguments:
    | :-
    | node_data (dict): node : attribute dict of the subgraph, in its node order
    | succ (dict): node : {successor: edge attribute dict} of the subgraph
    | graph_attributes (dict): graph attributes of the subgraph
    | mono_mods (list): cleavage type (cross-ring or residue) at each terminal node
    | atom_mods (list): atom dictionary at each terminal node
    | global_mod (string): the chemical species globally lost or gained by the graph, or None
    | terminals (list): node labels of the terminal nodes, in the order of mono_mods and atom_mods\n
    | Returns:
    | :-
    | Returns a MonoGraph with node attributes 'mod_labels', 'atomic_mod_dict' (terminals) and 'global_mod' (all nodes, one shared list)
    """
    # what copying the subgraph and set_node_attributes give (node, attribute and edge order, attribute dicts copied), built straight as dicts, as
    # networkx adds nodes and edges one by one; every candidate fragment is such a graph
    mods = dict(zip(terminals, zip(mono_mods, atom_mods)))
    if global_mod:
        global_mod = [global_mod]
        node_data = {n: {**d, 'mod_labels': mods[n][0], 'atomic_mod_dict': mods[n][1], 'global_mod': global_mod} if n in mods else {**d, 'global_mod': global_mod}
                     for n, d in node_data.items()}
    else:
        node_data = {n: {**d, 'mod_labels': mods[n][0], 'atomic_mod_dict': mods[n][1]} if n in mods else d.copy() for n, d in node_data.items()}
    adj, pred = {n: {} for n in node_data}, {n: {} for n in node_data}
    for u, nbrs in succ.items():
        for v, d in nbrs.items():
            adj[u][v] = pred[v][u] = d.copy()
    return MonoGraph(node_data, adj, pred, dict(graph_attributes))


class Fragment:
    """A candidate fragment of generate_atomic_frags: a node set of the glycan with the cleavage (cross-ring or residue) and atom dictionary at each
    terminal and a global modification. It iterates and tests membership like its nodes, and its graph (annotate_subgraph) is only built when asked
    for, as most candidates are only named and matched to a peak (building every one was half of an annotation's time)"""
    __slots__ = ('nodes', 'terminals', 'mono_mods', 'atom_mods', 'global_mod', '_parts', '_graph')

    def __init__(self, node_data, succ, graph_attributes, mono_mods, atom_mods, global_mod, terminals):
        # node_data and succ are those of the node set, shared by its fragments (annotate_subgraph copies them into each graph); nodes is node_data, as
        # node : attribute dict of the parent graph
        self.nodes, self.terminals, self.mono_mods, self.atom_mods, self.global_mod = node_data, terminals, mono_mods, atom_mods, global_mod
        self._parts, self._graph = (node_data, succ, graph_attributes), None

    def __iter__(self):
        return iter(self.nodes)

    def __contains__(self, node):
        return node in self.nodes

    def number_of_nodes(self):
        return len(self.nodes)

    @property
    def graph(self):
        if self._graph is None:
            self._graph = annotate_subgraph(*self._parts, self.mono_mods, self.atom_mods, self.global_mod, self.terminals)
        return self._graph


# Fragment options of single terminals and global modifications of label sets, the node sets of a topology with few enough cut bonds, and what the
# precheck of a glycan's node sets takes before the wanted masses (see generate_atomic_frags), kept across calls
_TERMINAL_OPTIONS = {}
_NODE_SETS = {}
_PREPARED = {}
_GLYCAN_GRAPHS = {}


def generate_atomic_frags(nx_mono, global_mods, special_residues, allowed_X_cleavages, max_cleavages = 3,
                          fragment_masses = [], subgraphs = None,
                          threshold = 0.5, mass_tag = None, charge = -1, sample_prep = 'underivatized',
                          disable_A_cross_rings = False, threshold_ppm = None, peptide_ion_types = None, max_cross_rings = None, metal_carrier = False):
    """Calculates the graph and mass of all possible fragments of the input\n
    | Arguments:
    | :-
    | nx_mono (MonoGraph): the original monosaccharide only graph
    | global_mods (list): global modifications of the whole glycan, from get_initial_global_mods
    | special_residues (list): residues of the glycan with losses of their own, from get_initial_global_mods
    | allowed_X_cleavages (list): X-type cross-rings allowed on terminal nodes
    | max_cleavages (int): maximum number of allowed concurrent fragmentations per mass; default:3
    | fragment_masses (list): all masses which are to be annotated with a fragment name; default:[] (every fragment is kept)
    | subgraphs (list): node sets or subgraphs of nx_mono to fragment; default:None (all connected subgraphs and nx_mono)
    | threshold (float): the range around the observed mass in which to constrain potential fragments; default:0.5
    | mass_tag (float): mass of the glycan label or reducing end modification; default:None (alditol, 2 H)
    | charge (int): the maximum possible charge on the fragments to be matched; default:-1
    | sample_prep (string): underivatized/permethylated/peracetylated
    | disable_A_cross_rings (bool or string): whether to strip out any A-type cross-rings, or 'non_reducing' for all but those of the reducing-terminal
    |                                         residue on fragments with a metal cation; default: False
    | threshold_ppm (float): relative tolerance in ppm on top of threshold, as match_fragment_properties applies it (a fragment it could never match
    |                        is not made); default:None
    | peptide_ion_types (set): the peptide backbone ion types to make, as CandyCrumbs names only those of its fragmentation method; default:None (all)
    | max_cross_rings (int): most cross-ring cleavages (A or X) a fragment may have, as CandyCrumbs and supporting_ions use no others; default:None (any)
    | metal_carrier (bool): whether a positive precursor's metal cation carries the charge through electron activation (ExD), so that a fragment keeping
    |                       the metal may also have two cleavages; default:False\n
    | Returns:
    | :-
    | Returns a dict of lists of Fragments by their mass
    """
    if mass_tag is None:
        mass_tag = 2 * HYDROGEN_MASS
    amide_label = any(abs(mass_tag - m) < 0.01 for m in AMIDE_LABEL_MASSES)
    # ... a loss of the label, not a neutral loss of the glycan, so it stays when the other global modifications are disabled (protonated precursors)
    if amide_label and 'NH3' not in global_mods:
        global_mods = list(global_mods) + ['NH3']
    charge_masses = extend_masses(fragment_masses, charge)
    sorted_charge_masses = sorted(charge_masses)
    unfiltered = not len(charge_masses)
    threshold = abs(threshold)
    true_root_node = next(v for v, d in nx_mono.out_degree() if d == 0)
    all_other_terminals = {node for node in nx_mono.nodes() if nx_mono.degree()[node] < 2 or node == true_root_node}
    nx_edge_dict = {(node[0], node[1]): node[2] for node in nx_mono.edges(data = True)}
    node_dict = node_attributes(nx_mono, 'string_labels')
    node_dict_basic = {k: map_to_basic(v, obfuscate_ptm = False) for k, v in node_dict.items()}
    subgraph_fragments = {}
    present_global_masses = [global_mod_mass(x, -PROTON_MASS if charge < 0 else PROTON_MASS)
                             for x in global_mods] + [0.0]
    max_global_mass = max(present_global_masses)
    min_global_mass = min(present_global_masses)
    # degree lookups on subgraph views are slow, so terminals are found via neighbor sets of the parent graph
    neighbor_dict = {v: set(nx_mono.predecessors(v)) | set(nx_mono.successors(v)) for v in nx_mono.nodes}
    succ_sets = {v: set(nx_mono.successors(v)) for v in nx_mono.nodes}
    deriv_mass = DERIVATIZATION_MASSES.get(sample_prep, 0)
    full_masses = {k: mono_attributes[v]['mass'][v] + get_derivatization_mass(v, v, sample_prep) for k, v in node_dict_basic.items()}
    # a derivatized glycosidic cleavage loses one more group, which the lower bound has to allow for
    min_bond_mass = min(bond_masses.values()) - deriv_mass - max(W_SIDE_CHAIN_LOSSES.values())
    peptide_graph = isinstance(true_root_node, str)
    check_cuts = subgraphs is not None
    node_list = list(nx_mono)
    membership = None
    if subgraphs is None:
        # Which node sets have few enough cut bonds depends only on the topology, which recurs across structures (isomers, the placements supporting_ions
        # compares, a glycopeptide's spectra), so a glycan's or glycopeptide's list (and which nodes each holds, as a matrix for the precheck) is kept
        # across calls (same sets, same order)
        key = (tuple(nx_mono), tuple(nx_mono.edges()), max_cleavages)
        cached = _NODE_SETS.get(key)
        if cached is None:
            sets, masks = enumerate_subgraphs(nx_mono, masks = True, max_cuts = max_cleavages, uncut = all_other_terminals)
            # which nodes each set holds, as a matrix (read off the sets' bit masks while they fit an int64): a node is a cut terminal if one of its neighbors
            # is outside the set
            pos = {v: j for j, v in enumerate(node_list)}
            if len(node_list) < 64:
                member = (np.array(masks, dtype = np.uint64)[:, np.newaxis] >> np.array([sorted(node_list).index(v) for v in node_list], dtype = np.uint64)) & np.uint64(1) == 1
            else:
                member = np.zeros((len(sets), len(node_list)), dtype = bool)
                member[np.repeat(np.arange(len(sets)), [len(x) for x in sets]), [pos[v] for x in sets for v in x]] = True
            cuts = np.zeros(len(sets), dtype = int)
            for j, v in enumerate(node_list):
                if v not in all_other_terminals:
                    cuts += member[:, j] & ~member[:, [pos[u] for u in neighbor_dict[v]]].all(axis = 1)
            ok = np.flatnonzero(cuts <= max_cleavages)
            # the whole glycan (or glycopeptide) joins them as the set of all its nodes, which goes through every step like the graph itself did
            cached = [[sets[k] for k in ok.tolist()] + [set(nx_mono)], np.vstack([member[ok], np.ones((1, len(node_list)), dtype = bool)])]
            if len(_NODE_SETS) > 5000:
                _NODE_SETS.clear()
            _NODE_SETS[key] = cached
        subgraphs, membership = cached[0], cached
    # The options of a terminal (cross-ring and bond permutations, their masses and cleavage counts) depend only on its label, its bonds and which of them are
    # cut, whether it is the root of the node set or the reducing end, and the settings, and the global modifications of a node set only on its labels, so
    # they are kept across calls. With them, the fragment masses of all node sets are checked at once, in arrays, before any of them becomes a subgraph:
    # most node sets have no fragment near any wanted mass (~85% in supporting_ions and the pipeline's scoring). A node set's root is its first sink in
    # node order, as the full calculation takes it (a glycopeptide's set has two, the C-terminal residue of its peptide part and a glycan's reducing end).
    # The check sums in another order than the full calculation, so it allows 1e-6 more
    precheck = not unfiltered
    set_idx = np.arange(len(subgraphs)) if membership is not None else np.array([i for i, s in enumerate(subgraphs) if isinstance(s, set)], dtype = int)
    # a fragment with an adduct may have one cleavage besides it (positive mode); in ExD of a metal-adducted precursor the metal carries the charge, and its
    # internal ions (sodiated B/Y and C/Z of permethylated glycans) are the isomers' diagnostic ions, so there it may have two
    todo, found, m_thresh = range(len(subgraphs)), {}, 1 if charge < 0 else 2 + metal_carrier
    if precheck and len(set_idx):
        mode_mass = -PROTON_MASS if charge < 0 else PROTON_MASS
        targets = np.sort(charge_masses)
        red_ends = {v: not any(nx_edge_dict[x]['bond_label'] == 'glycosite' for x in nx_mono.in_edges(v)) for v, d in nx_mono.nodes(data = True) if 'reducing_end' in d}
        settings = (tuple(allowed_X_cleavages), disable_A_cross_rings, sample_prep, mass_tag, None if peptide_ion_types is None else tuple(sorted(peptide_ion_types)))
        global_settings = (tuple(global_mods), tuple(special_residues), charge < 0)
        pos = {v: j for j, v in enumerate(node_list)}
        # Everything before the wanted masses depends only on the glycan, its topology's node sets and the settings, and the same structures come up for
        # many spectra (supporting_ions compares each with its placements for every spectrum), so it is kept across calls for a glycan's enumerated node sets
        prep_key = (key, tuple(node_dict.values()), tuple(d['bond_label'] for d in nx_edge_dict.values()), tuple(red_ends.items()), settings,
                    global_settings) if membership is not None else None
        prepared = _PREPARED.get(prep_key) if prep_key is not None else None
        if prepared is None:
            incident = {v: [] for v in nx_mono.nodes}
            for (u, v), d in nx_edge_dict.items():
                incident[u].append((v, d['bond_label'], True))
                incident[v].append((u, d['bond_label'], False))
            if len(_TERMINAL_OPTIONS) > 50000:
                _TERMINAL_OPTIONS.clear()
            # Per node set and node: whether the node has a cut bond, whether it is the root of the set, and which of its bonds stay in the set (bit k for its
            # k-th bond), and from these the terminals, sets left to the full calculation and kinds of terminal below, which only depend on the topology (and
            # which nodes are reducing ends), so they are kept with its node sets
            topology = membership[5].get(tuple(red_ends)) if membership is not None and len(membership) > 2 else None
            if topology is None:
                if membership is not None and len(membership) > 2:
                    member, cut, is_root, bonds = membership[1:5]
                else:
                    if membership is not None:
                        member = membership[1]
                    else:
                        sets = [subgraphs[i] for i in set_idx]
                        member = np.zeros((len(sets), len(node_list)), dtype = bool)
                        member[np.repeat(np.arange(len(sets)), [len(x) for x in sets]), [pos[v] for x in sets for v in x]] = True
                    cut = np.column_stack([member[:, j] & ~member[:, [pos[u] for u in neighbor_dict[v]]].all(axis = 1) for j, v in enumerate(node_list)])
                    is_root = np.column_stack([member[:, j] & ~member[:, [pos[u] for u in succ_sets[v]]].any(axis = 1) for j, v in enumerate(node_list)])
                    is_root &= np.cumsum(is_root, axis = 1) == 1
                    bonds = np.zeros(member.shape, dtype = np.uint8 if max(map(len, incident.values())) <= 8 else np.int64)
                    for j, v in enumerate(node_list):
                        for k, (u, _, _) in enumerate(incident[v]):
                            bonds[:, j] |= member[:, pos[u]].astype(bonds.dtype) << k
                    if membership is not None:
                        membership[2:] = [cut, is_root, bonds, {}]
                # a terminal has a cut bond, or is a leaf or the reducing end of the glycan
                other = np.array([v in all_other_terminals for v in node_list])
                terminal = cut | (member & other)
                # node sets with too many cleavages, which their nodes alone tell (enumerated ones are filtered above), are skipped, and ones with two reducing
                # ends are left to the full calculation
                allowed = (cut & ~other).sum(axis = 1) <= max_cleavages if check_cuts else np.ones(len(member), dtype = bool)
                two_reds = member[:, [pos[v] for v in red_ends]].sum(axis = 1) >= 2
                active = allowed & ~two_reds
                # each terminal's options, looked up once per node and kind of terminal (root or not, which of its bonds stay in the set)
                rows, cols = np.nonzero(terminal & active[:, np.newaxis])
                degree = np.array([len(incident[v]) for v in node_list])
                uniq, first, inverse = np.unique((cols.astype(np.int64) << 32) | (is_root[rows, cols].astype(np.int64) << degree[cols]) | bonds[rows, cols].astype(np.int64),
                                                 return_index = True, return_inverse = True)
                # the inner nodes and bonds of each set, and how many peptide terminals it has
                edges = np.array([[pos[u], pos[v]] for u, v in nx_edge_dict], dtype = int).reshape(-1, 2)
                # (the sets' terminals with an option, in node order and then the others, as the slots below take them)
                optioned = terminal & active[:, np.newaxis]
                topology = (member, allowed, two_reds, active, rows, cols, uniq.tolist(), first.tolist(), inverse.ravel(), member & ~terminal,
                            (member[:, edges[:, 0]] & member[:, edges[:, 1]]).sum(axis = 1),
                            (terminal & np.array([v.split('-')[0] == '0' for v in node_list])).sum(axis = 1) if peptide_graph else None,
                            np.argsort(~optioned, axis = 1, kind = 'stable'), optioned.sum(axis = 1))
                if membership is not None:
                    membership[5][tuple(red_ends)] = topology
            member, allowed, two_reds, active, rows, cols, uniq, first, inverse, inner, inner_bonds, peptide_terminals, slot_order, n_terminals = topology
            opt_table, opt_ids = [], np.full(member.shape, -1)
            # a terminal's options are kept by its label, bonds (label, direction), whether it is the root (bit len(bonds)) and which bonds stay (bit k for the
            # k-th), whether it is the reducing end, and the settings
            signatures = {v: (node_dict[v], tuple((label, child) for _, label, child in incident[v]), red_ends.get(v, False), settings) for v in node_list}
            for code, f in zip(uniq, first):
                v = node_list[code >> 32]
                # read once with get, as another thread (the app's annotation) may clear the store in between
                key = (signatures[v], code & 0xFFFFFFFF)
                opt = _TERMINAL_OPTIONS.get(key)
                if opt is None:
                    rep = subgraphs[set_idx[rows[f]]]
                    view, root = nx_mono.subgraph(rep), next(u for u in node_list if u in rep and not succ_sets[u] & rep)
                    breaks = {b: l for b, l in get_broken_bonds(view, nx_edge_dict).items() if (b[0] if b[0] in rep else b[1]) == v}
                    mods = get_mono_mods_list(root, view, [v], [node_dict_basic[v]], nx_edge_dict, allowed_X_cleavages, disable_A_cross_rings = not red_ends.get(v, False)
                                              if disable_A_cross_rings == 'non_reducing' else disable_A_cross_rings)
                    atom_mods, ambiguous = atom_mods_init(view, breaks, [v], [node_dict_basic[v]])
                    mono_perms, atom_perms = generate_mod_permutations([v], [node_dict_basic[v]], mods, atom_mods, peptide_ion_types = peptide_ion_types,
                                                                       ambiguous = ambiguous)
                    mono_m, atom_m, _ = precalculate_mod_masses(mono_perms, atom_perms, [node_dict_basic[v]], [None], sample_prep = sample_prep, charge = charge)
                    bonus = red_ends.get(v, False)
                    vals = np.array(
                        preliminary_calculate_mass(mono_m, atom_m, [], [v], 0.0, bonus, v if bonus else None,
                                                   mass_tag, charge, mono_perms,
                                                   np.arange(len(mono_perms[0]))[:, np.newaxis],
                                                   sample_prep = sample_prep,
                                                   root_label = node_dict[v] if bonus else None)) - mode_mass
                    bonus = reducing_end_bonus(mono_perms[0], mass_tag, sample_prep = sample_prep, root_label = node_dict[v]).tolist() if bonus else None
                    # then its residue, bond and reducing-end masses per option as one array, as the exact calculation sums them, and whether each option is a
                    # cross-ring
                    opt = _TERMINAL_OPTIONS[key] = (vals, np.array(
                        [mod_count([[m], [a]], None) for m, a in zip(mono_perms[0], atom_perms[0])], dtype = int),
                                                    mono_perms[0], atom_perms[0], mono_m[0], atom_m[0],
                                                    vals.min(initial = np.inf), vals.max(initial = -np.inf), bonus,
                                                    np.array([mono_m[0], atom_m[0], bonus or [0.0] * len(vals)], dtype = float).reshape(3, -1),
                                                    np.array([m in A_cross_rings or m in X_cross_rings for m in mono_perms[0]], dtype = int))
                opt_table.append(opt)
            opt_ids[rows, cols] = inverse
            # the global modifications of each node set, by the labels it holds (bit k for the k-th)
            labels = sorted(set(node_dict.values()))
            holds = np.bitwise_or.reduce(np.where(member, np.array([1 << labels.index(node_dict[v]) for v in node_list],
                                                                   dtype = object if len(labels) > 62 else np.int64), 0), axis = 1)
            # (bit 0: the set holds an amide-labelled reducing end, whose fragments may lose NH3)
            holds = holds * 2 + (member[:, [pos[v] for v in red_ends]].any(axis = 1) if amide_label and red_ends else 0)
            uniq, first, gid = np.unique(holds, return_index = True, return_inverse = True)
            gid, global_table = gid.ravel(), []
            for present, f in zip(uniq.tolist(), first.tolist()):
                key = (frozenset(label for k, label in enumerate(labels) if present >> (k + 1) & 1), present & 1, global_settings)
                opt = _TERMINAL_OPTIONS.get(key)
                if opt is None:
                    gm = update_global_mods(nx_mono.subgraph(subgraphs[set_idx[f]]), global_mods, special_residues, amide_label = amide_label)
                    g_masses = [global_mod_mass(x, mode_mass = mode_mass) for x in gm[1:]]
                    opt = _TERMINAL_OPTIONS[key] = (gm, g_masses, np.array([0.0] + g_masses), np.array([mod_count([[], []], x) for x in gm], dtype = int),
                                                    np.array([bool(ADDUCT_GLOBAL_MODS & set(parse_global_mod(x))) for x in gm]), min([0.0] + g_masses), max([0.0] + g_masses))
                global_table.append(opt)
            # without a wanted mass between the lightest and heaviest combination of options, a set has no fragment to check one by one
            lens = np.array([len(o[0]) for o in opt_table] + [1])
            offsets = np.cumsum(lens) - lens
            flat_masses = np.concatenate([o[0] for o in opt_table] + [np.zeros(1)])
            flat_counts = np.concatenate([o[1] for o in opt_table] + [np.zeros(1, dtype = int)])
            flat_rings = np.concatenate([o[10] for o in opt_table] + [np.zeros(1, dtype = int)])
            lightest = np.array([o[6] for o in opt_table] + [0.0])[opt_ids].sum(axis = 1) + np.array([o[5] for o in global_table])[gid]
            heaviest = np.array([o[7] for o in opt_table] + [0.0])[opt_ids].sum(axis = 1) + np.array([o[6] for o in global_table])[gid]
            base = inner @ np.array([full_masses[v] for v in node_list]) + mode_mass - (inner_bonds * deriv_mass if deriv_mass else 0)
            if peptide_graph:
                # the options of each peptide terminal carry the water of the peptide's termini, which a fragment gains once
                base -= WATER_MASS * np.maximum(peptide_terminals - 1, 0)
            caps = max_cleavages - np.array([o[3].min() for o in global_table])[gid]
            # sets of other labels mostly have the same global modifications, so they are checked together
            same = {}
            for o in global_table:
                same.setdefault(tuple(o[0]), o)
            group = np.array([list(same).index(tuple(o[0])) for o in global_table])[gid]
            flat_options = np.concatenate([o[9] for o in opt_table] + [np.zeros((3, 1))], axis = 1)
            # the global modifications of every set's labels, padded to the longest (the padding never kept)
            g_width = max(len(o[0]) for o in global_table)
            g_pad = np.zeros((len(global_table), g_width)), np.full((len(global_table), g_width), max_cleavages + 1), np.zeros((len(global_table), g_width), dtype = bool)
            for k, o in enumerate(global_table):
                g_pad[0][k, :len(o[0])], g_pad[1][k, :len(o[0])], g_pad[2][k, :len(o[0])] = o[2], o[3], o[4]
            # each set's terminal options in node order, the empty option (-1) after them
            slots = np.take_along_axis(opt_ids, slot_order, axis = 1)
            prepared = (member, allowed, two_reds, active, opt_table, opt_ids, gid, global_table, lens, offsets, flat_masses, flat_counts, flat_rings, base,
                        base + lightest, base + heaviest, caps, same, group, flat_options, g_pad, slots, n_terminals)
            if prep_key is not None:
                if len(_PREPARED) > 1000:
                    _PREPARED.clear()
                _PREPARED[prep_key] = prepared
        (member, allowed, two_reds, active, opt_table, opt_ids, gid, global_table, lens, offsets, flat_masses, flat_counts, flat_rings, base, lightest, heaviest,
         caps, same, group, flat_options, g_pad, slots, n_terminals) = prepared
        first = np.searchsorted(targets, lightest - threshold - 2e-6, 'right')
        rows = np.flatnonzero(active & (first < len(targets)) & (np.append(targets, np.inf)[first] < heaviest + threshold + 2e-6))
        # every combination of options of these sets, with its index in the product of the set's terminal options in node order, built terminal by terminal
        # (the k-th terminal of a set in node order; a set with fewer terminals takes the empty option, the last); cleavage and cross-ring counts only add
        # up, so partial combinations over the caps are dropped as they appear
        slots = slots[rows]
        c_set, c_mass, c_count, c_index = np.arange(len(rows)), np.zeros(len(rows)), np.zeros(len(rows), dtype = int), np.zeros(len(rows), dtype = np.int64)
        c_rings, ring_cap = np.zeros(len(rows), dtype = int), max_cleavages if max_cross_rings is None else max_cross_rings
        for k in range(int(n_terminals[rows].max(initial = 0))):
            o = slots[c_set, k]
            n = lens[o]
            src = np.repeat(np.arange(len(c_set)), n)
            local = np.arange(len(src)) - np.repeat(np.cumsum(n) - n, n)
            option = np.repeat(offsets[o], n) + local
            c_set, c_mass, c_count, c_index = c_set[src], c_mass[src] + flat_masses[option], c_count[src] + flat_counts[option], c_index[src] * n[src] + local
            c_rings = c_rings[src] + flat_rings[option]
            ok = (c_count <= caps[rows[c_set]]) & (c_rings <= ring_cap)
            c_set, c_mass, c_count, c_index, c_rings = c_set[ok], c_mass[ok], c_count[ok], c_index[ok], c_rings[ok]
        c_slot, c_set = c_set, rows[c_set]
        # the combinations with any global modification near a wanted mass are the only ones the full calculation has to do, as it would keep no other
        near = np.zeros(len(c_set), dtype = bool)
        bounded = np.append(targets, np.inf)
        for g, (_, _, g_offsets, g_counts, g_adduct, g_lightest, g_heaviest) in enumerate(same.values()):
            sel = np.flatnonzero(group[c_set] == g)
            if len(g_offsets) > 1:
                # first the combinations with a wanted mass between their lightest and heaviest global modification
                masses = c_mass[sel] + base[c_set[sel]]
                sel = sel[bounded[np.searchsorted(targets, masses + g_lightest - threshold - 2e-6, 'right')] < masses + g_heaviest + threshold + 2e-6]
            full = c_count[sel, np.newaxis] + g_counts
            masses = c_mass[sel, np.newaxis] + (base[c_set[sel], np.newaxis] + g_offsets)
            reach = threshold + 1e-6 if threshold_ppm is None else np.minimum(threshold, masses * threshold_ppm / 1e6 + 1e-5) + 1e-6
            near[sel] = ((full <= max_cleavages) & ~((full > m_thresh) & g_adduct) &
                         (bounded[np.searchsorted(targets, masses - reach, 'right')] < masses + reach)).any(axis = 1)
        hit_set, hit_slot, hit_index, hit_count = c_set[near], c_slot[near], c_index[near], c_count[near]
        found = {int(set_idx[row]): row for row in np.unique(hit_set).tolist()}
        # what the precheck left: sets with a combination near a wanted mass, and sets it does not cover (two reducing ends, a graph)
        todo = sorted(set(found) | (set() if membership is not None else {i for i, s in enumerate(subgraphs) if not isinstance(s, set)}) | set(set_idx[allowed & two_reds].tolist()))
    if not unfiltered:
        # the exact check of check_masses (a mass is kept if the nearest wanted mass on either side is within threshold), with the sorted wanted masses
        # padded at both ends so that the nearest ones are two lookups
        padded = np.sort(charge_masses)
        padded = np.concatenate([padded[:1], padded, padded[-1:]])
    # first each node set's terminals, its node and successor dicts and, for the sets the precheck does not cover, its fragments; then the fragments of the
    # sets it found, all at once; then the fragments, set by set
    plan, exact = [], []
    for i in todo:
        subg = subgraphs[i]
        opts = None
        if isinstance(subg, set):
            if check_cuts and not precheck and sum(not neighbor_dict[x] <= subg and x not in all_other_terminals for x in subg) > max_cleavages:
                continue
            # the order a subgraph view of the set iterates its nodes in, which decides the order of terminals and fragments (networkx walks a set rebuilt
            # from it if it holds less than half of the graph's nodes, else the graph); the view itself is slow to make and never needed. A view of few nodes
            # iterates them in set order, which for the string nodes of a glycopeptide follows PYTHONHASHSEED and decided between equally good fragments
            # (02X_5_Alpha or 02X_5_Beta), so those are walked in the order of the parent graph
            nodes = [v for v in nx_mono if v in subg] if peptide_graph or 2 * len(subg) >= len(nx_mono) else list(set(v for v in subg))
            if i in found:
                row = found[i]
                terms = [x for x in nodes if not neighbor_dict[x] <= subg]
                terms += [x for x in nodes if x in all_other_terminals and x not in terms]
                opts = {t: opt_table[opt_ids[row, pos[t]]] for t in terms}
                reds, root = [v for v in red_ends if v in subg], next(v for v in nodes if not succ_sets[v] & subg)
        else:
            nodes = [v for v in nx_mono if v in subg] if peptide_graph else subg
        terminals = terms if opts else get_terminals(neighbor_dict, nodes)
        new_terminals = [x for x in terminals if x not in all_other_terminals]
        if len(new_terminals) > max_cleavages:
            continue
        if not opts:
            terminals = terminals + [x for x in nodes if x in all_other_terminals and x not in terminals]
        # every glycosidic bond takes one derivatizable group of the residue it is attached to
        inner_mass = sum(full_masses[m] for m in nodes if m not in terminals) - (
            (sum(len(succ_sets[v] & subg) for v in subg) if isinstance(subg, set) else subg.number_of_edges()) * deriv_mass if deriv_mass else 0)
        max_graph_mass = inner_mass + sum(full_masses[m] for m in terminals) + WATER_MASS * len(terminals)
        max_graph_mass += max_global_mass + max(mass_tag, 0) + PROTON_MASS + 2 * deriv_mass
        min_terminal_mass = sum(min(mass + min(get_derivatization_mass(node_dict_basic[m], f, sample_prep), 0) for f, mass in mono_attributes[node_dict_basic[m]]['mass'].items()) + min_bond_mass for m in terminals)
        min_graph_mass = inner_mass + min_terminal_mass + min_global_mass
        avg_graph_mass = (min_graph_mass + max_graph_mass) / 2
        graph_mass_thresh = (max_graph_mass - min_graph_mass) / 2 + threshold
        if not unfiltered:
            lo = bisect.bisect_left(sorted_charge_masses, avg_graph_mass - graph_mass_thresh)
            if lo >= len(sorted_charge_masses) or sorted_charge_masses[lo] > avg_graph_mass + graph_mass_thresh:
                continue
        # the surviving node set as the node and successor dicts a copy of its subgraph view has (its node order, each node's out-edges in parent order,
        # attribute dicts copied), built straight from the parent graph's dicts, as networkx adds nodes and edges one by one; glycopeptide subgraphs
        # are copied in parent order, as the first reducing end temporary_root_calc_func finds depends on it. The Fragments of sets the precheck found keep
        # the parent graph's attribute dicts, which they only read and annotate_subgraph copies
        if opts:
            node_data = {v: nx_mono._node[v] for v in nodes}
            succ = {u: {v: d for v, d in nx_mono._succ[u].items() if v in node_data} for u in node_data}
        else:
            node_data = {v: nx_mono._node[v].copy() for v in nodes}
            succ = {u: {v: d.copy() for v, d in nx_mono._succ[u].items() if v in node_data} for u in node_data}
        if opts:
            # the options the precheck took, whose combinations near a wanted mass are checked below
            bonus_root_mass, root_node = bool(reds) and red_ends[reds[0]], root
            bonus_root_node = reds[0] if bonus_root_mass else None
            mono_mod_perms, atom_dict_perms = [opts[t][2] for t in terminals], [opts[t][3] for t in terminals]
            fragments = []
            exact.append((fragments, row, terminals, inner_mass, bonus_root_mass, bonus_root_node, opts))
        else:
            # a real graph makes every later degree/edge query far cheaper than the view
            subg = MonoGraph(node_data, succ, {v: {u: succ[u][v] for u in node_data if v in succ[u]} for v in node_data}, dict(nx_mono.graph))
            terminal_labels = [node_dict_basic[x] for x in terminals]
            bonus_root_mass, bonus_root_node = temporary_root_calc_func(subg, nx_mono)
            subg_global_mods = update_global_mods(subg, global_mods, special_residues, amide_label = amide_label)
            present_breakages = get_broken_bonds(subg, nx_edge_dict)
            # glycopeptide subgraphs have two sinks (C-terminal residue, glycan reducing end); pick in parent graph order
            # like true_root_node, as the subgraph view iterates string node labels in hash-randomized set order
            root_node = next(v for v in nx_mono if v in subg and subg.out_degree(v) == 0)
            atomic_mod_dict_subg, ambiguous = atom_mods_init(subg, present_breakages, terminals, terminal_labels)
            mono_mods_list = get_mono_mods_list(root_node, subg, terminals, terminal_labels, nx_edge_dict, allowed_X_cleavages,
                                                not (bonus_root_mass and root_node == bonus_root_node) if disable_A_cross_rings == 'non_reducing' else disable_A_cross_rings)
            mono_mod_perms, atom_dict_perms = generate_mod_permutations(terminals, terminal_labels, mono_mods_list,
                                                                        atomic_mod_dict_subg, peptide_ion_types = peptide_ion_types, ambiguous = ambiguous)
            mono_masses, atom_masses, global_masses = precalculate_mod_masses(mono_mod_perms, atom_dict_perms,
                                                                              terminal_labels, subg_global_mods,
                                                                              sample_prep = sample_prep, charge = charge)
            # nearly all permutations exceed max_cleavages, so cleavages are counted before any mass is calculated
            inner_counts = np.zeros(1, dtype = int)
            for mods, atom_dicts in zip(mono_mod_perms, atom_dict_perms):
                inner_counts = (inner_counts[:, np.newaxis] + [mod_count([[mod], [atom_dict]], None) for mod, atom_dict in
                                                               zip(mods, atom_dicts)]).ravel()
            global_counts = np.array([mod_count([[], []], x) for x in subg_global_mods], dtype = int)
            inner_idx = np.flatnonzero(inner_counts + global_counts.min() <= max_cleavages)
            if inner_idx.size == 0:
                continue
            row_counts, has_adduct = inner_counts[inner_idx], np.tile([bool(ADDUCT_GLOBAL_MODS & set(parse_global_mod(x))) for x in subg_global_mods], inner_idx.size)
            perm_indices = vectorized_lazy_product_indices(mono_mod_perms, inner_idx)[:, ::-1]
            initial_masses = np.array(
                preliminary_calculate_mass(mono_masses, atom_masses, global_masses, terminals, inner_mass, bonus_root_mass,
                                           bonus_root_node, mass_tag, charge, mono_mod_perms, perm_indices,
                                           sample_prep = sample_prep, root_label = node_dict.get(bonus_root_node) if bonus_root_mass else None))
            counts = (row_counts[:, np.newaxis] + global_counts).ravel()
            keep = (counts <= max_cleavages) & ~((counts > m_thresh) & has_adduct)
            if max_cross_rings is not None:
                keep &= np.repeat(sum(np.array([m in A_cross_rings or m in X_cross_rings for m in perms], dtype = int)[perm_indices[:, t]]
                                      for t, perms in enumerate(mono_mod_perms)) <= max_cross_rings, len(subg_global_mods))
            if not unfiltered:
                idx = np.searchsorted(padded[1:-1], initial_masses)
                # with threshold_ppm, within it too (with the 5-decimal rounding of the fragment masses match_fragment_properties compares)
                keep &= np.minimum(np.abs(initial_masses - padded[idx]), np.abs(initial_masses - padded[idx + 1])) < (
                    threshold if threshold_ppm is None else np.minimum(threshold, initial_masses * threshold_ppm / 1e6 + 1e-5))
            if not keep.any():
                continue
            # each kept fragment's option per terminal, its global modification, mass and cleavage count
            rows, mods = np.divmod(np.flatnonzero(keep), len(subg_global_mods))
            fragments = zip(perm_indices[rows].tolist(), [subg_global_mods[k] for k in mods.tolist()], initial_masses[keep].tolist(), counts[keep].tolist())
        plan.append((node_data, succ, terminals, root_node, bonus_root_mass, bonus_root_node, mono_mod_perms, atom_dict_perms, fragments))
    if exact:
        # The combinations the precheck found near a wanted mass, through the full calculation's exact masses, cleavage counts and check, all at once: each
        # set's terminals in the order the full calculation takes them (cut ones, then the others, in the order of the set's view), the combinations by
        # their option per terminal in that order (decoded from their index over the terminals in node order), and their masses summed as
        # preliminary_calculate_mass sums them (terminal by terminal, so up to 7 one after the other; with 8 or more, numpy sums pairwise, so those go to it)
        entry = np.full(len(member), -1)
        entry[[e[1] for e in exact]] = np.arange(len(exact))
        sel = np.flatnonzero(entry[hit_set] >= 0)
        set_of, slot_ids, count = entry[hit_set[sel]], slots[hit_slot[sel]], hit_count[sel]
        width = max(len(e[2]) for e in exact)
        slot_ids = slot_ids[:, :width]
        digits, index = np.zeros(slot_ids.shape, dtype = np.int64), hit_index[sel]
        for k in range(width - 1, -1, -1):
            index, digits[:, k] = np.divmod(index, lens[slot_ids[:, k]])
        # per set, the terminal in node order of each of its terminals (the empty option, past its last, for the rest), and the reducing end's position
        order = np.full((len(exact), width + 1), width)
        root_at = np.full(len(exact), width)
        for k, (_, _, terminals, _, bonus_root_mass, bonus_root_node, _) in enumerate(exact):
            by_node = sorted(pos[t] for t in terminals)
            order[k, :len(terminals)] = [by_node.index(pos[t]) for t in terminals]
            if bonus_root_mass:
                root_at[k] = terminals.index(bonus_root_node)
        order = order[set_of]
        digits = np.take_along_axis(np.hstack([digits, np.zeros((len(sel), 1), dtype = np.int64)]), order, axis = 1)
        option = offsets[np.take_along_axis(np.hstack([slot_ids, np.full((len(sel), 1), -1)]), order, axis = 1)] + digits
        # sets in their order, a set's combinations as the full calculation sorts them
        rank = np.lexsort([count] + [digits[:, k] for k in range(width - 1, -1, -1)] + [set_of])
        set_of, count, digits, option = set_of[rank], count[rank], digits[rank], option[rank]
        flat_mono, flat_atom, flat_bonus = flat_options
        mono, atom = np.zeros(len(sel)), np.zeros(len(sel))
        for k in range(width + 1):
            mono = mono + flat_mono[option[:, k]]
        for k in range(width + 1):
            atom = atom + flat_atom[option[:, k]]
        # a fragment with a peptide terminal gains the water of the peptide's termini once, as preliminary_calculate_mass adds it
        constant = np.array([e[3] + mode_mass + (WATER_MASS if peptide_graph and any(t.split('-')[0] == '0' for t in e[2]) else 0) for e in exact])
        masses = constant[set_of] + mono + atom + flat_bonus[option[np.arange(len(sel)), root_at[set_of]]]
        for k, (_, _, terminals, inner_mass, bonus_root_mass, bonus_root_node, opts) in enumerate(exact):
            if len(terminals) > 7:
                rows = np.flatnonzero(set_of == k)
                masses[rows] = preliminary_calculate_mass([opts[t][4] for t in terminals], [opts[t][5] for t in terminals], [], terminals, inner_mass, bonus_root_mass,
                                                          bonus_root_node, mass_tag, charge, [opts[t][2] for t in terminals], digits[rows, :len(terminals)],
                                                          sample_prep = sample_prep, root_label = node_dict.get(bonus_root_node) if bonus_root_mass else None)
        # each combination with each global modification of its set
        g_offsets, g_counts, g_adduct = g_pad
        set_gid = np.array([gid[e[1]] for e in exact])[set_of]
        masses, count = masses[:, np.newaxis] + g_offsets[set_gid], count[:, np.newaxis] + g_counts[set_gid]
        idx = np.searchsorted(padded[1:-1], masses)
        rows, g = np.nonzero((count <= max_cleavages) & ~((count > m_thresh) & g_adduct[set_gid]) &
                             (np.minimum(np.abs(masses - padded[idx]), np.abs(masses - padded[idx + 1])) < (
                                 threshold if threshold_ppm is None else np.minimum(threshold, masses * threshold_ppm / 1e6 + 1e-5))))
        digits = digits.tolist()
        for row, col, mass, n_cuts, g_id in zip(rows.tolist(), g.tolist(), masses[rows, g].tolist(), count[rows, g].tolist(), set_gid[rows].tolist()):
            fragments, _, terminals = exact[set_of[row]][:3]
            fragments.append((tuple(digits[row][:len(terminals)]), global_table[g_id][0][col], mass, n_cuts))
    kept_masses, kept_fragments = [], []
    for node_data, succ, terminals, root_node, bonus_root_mass, bonus_root_node, mono_mod_perms, atom_dict_perms, fragments in plan:
        # an alditol (or reductively aminated) reducing end has no ring, so its cross-ring only stands in for a cleavage of the open chain on its own;
        # stacked onto another cleavage it read the Neu5Ac-HexNAc B ion (493) as Neu5Ac on the reduced GalNAc (1,5A + 1,5X, 1,3A - C2H4O2)
        root_pos = terminals.index(root_node) if mass_tag and root_node == true_root_node else None
        # with disable_A_cross_rings 'non_reducing', the A cross-rings of the reducing-terminal residue need a metal cation, which opens that ring (A_R ions)
        metal_pos = terminals.index(root_node) if disable_A_cross_rings == 'non_reducing' and bonus_root_mass and root_node == bonus_root_node else None
        for option, global_mod, mass, count in fragments:
            mono_mods = [perms[k] for perms, k in zip(mono_mod_perms, option)]
            if root_pos is not None and count > 1 and mono_mods[root_pos] in A_cross_rings:
                continue
            if metal_pos is not None and mono_mods[metal_pos] in A_cross_rings and not (global_mod and METAL_GLOBAL_MODS & set(parse_global_mod(global_mod))):
                continue
            # A neutral loss leaves an ion larger than itself: C3H8O4 (108.04) off one residue's B, Z or Y ion read m/z 53.00, 96.05 and 114.06 (Gal-GalNAc at
            # -1), and off its 2,5A ion a negative m/z; CandyCrumbs knows the masses of the fragments, not their atoms, so this stands in for a check of those
            if global_mod and mass < -sum(m for m in map(mono_attributes['Global']['mass'].get, parse_global_mod(global_mod)) if m < 0):
                continue
            # ... and a deuteroperacetylated fragment lacks at most one acetic acid-d3 per uronic acid of its own that can have closed a lactone, and holds metal
            # cations beyond the precursor's charge only as salts of the carboxyls of those that closed none
            if sample_prep == 'deuteroperacetylated' and global_mod and global_mod != 'C2HD3O2' and (
                    (lost := (parts := parse_global_mod(global_mod)).count('C2HD3O2')) + (salts := max(sum(x in METAL_GLOBAL_MODS for x in parts) - abs(charge), 0))):
                acids = [d['string_labels'].startswith('IdoA2S') for d in node_data.values() if map_to_basic(d['string_labels'], obfuscate_ptm = False).startswith('HexA')]
                if lost > len(acids) - sum(acids) or lost + salts > len(acids):
                    continue
            kept_masses.append(mass)
            kept_fragments.append(Fragment(node_data, succ, nx_mono.graph, mono_mods, [perms[k] for perms, k in zip(atom_dict_perms, option)], global_mod, terminals))
    # the fragments by their mass rounded to 5 decimals, all rounded at once
    for mass, fragment in zip(np.round(np.array(kept_masses), 5), kept_fragments):
        subgraph_fragments.setdefault(mass, []).append(fragment)
    return subgraph_fragments


def rank_chains(nx_mono):
    """Ranks each glycan chain (terminal to reducing end) by mass in the form alpha, beta, etc.\n
    | Arguments:
    | :-
    | nx_mono (MonoGraph): the original monosaccharide only graph\n
    | Returns:
    | :-
    | A iterable of tuples containing the string rank and a list of integer node labels describing the chain
    """
    node_dict = node_attributes(nx_mono, 'string_labels')
    og_root = next(v for v, d in nx_mono.out_degree() if d == 0)
    og_leaves = set(v for v, d in nx_mono.in_degree() if d == 0)
    leaf_chains = [path_to(nx_mono, og_leaf, og_root) for og_leaf in og_leaves]
    basic = {n: map_to_basic(v, obfuscate_ptm = False) for n, v in node_dict.items()}
    main_chains = sorted(leaf_chains,
                         key = lambda x: sum(mono_attributes[basic[n]]['mass'][basic[n]] for n in x), reverse = True)
    return zip(ranks, main_chains)


def domon_costello_to_node_labels(fragment, chain_rank):
    """Determines the cleavage points on each different glycan chain\n
    | Arguments:
    | :-
    | fragment (list): containing underscore separated string forms of Domon-Costello e.g(['Y_1_Alpha'])
    | chain_rank (dict): a dictionary keyed by rank with each pointing to a list of integer node labels representing the glycan chain\n
    | Returns:
    | :-
    | (1) a dict keyed by integer node label with each pointing to a cleavage type
    | (2) an integer node label at which the B or C type cleavage occurred, otherwise None
    | (3) a string describing the global mass change to the glycan, otherwise None
    | (4) a set of the integer node labels of children a cross-ring loses at an ambiguous (3/4) or unknown (?) position (its name's last part)
    """
    skelly_dict = {}
    global_mod = None
    post_mono = None
    lost = set()
    for cut in fragment:
        if cut.startswith('M'):
            global_mod = cut.partition('_')[2] or None
            continue
        cut_type, cut_num, chain_label, *lost_chains = cut.split('_')
        cut_type_last_char = cut_type[-1]
        cut_num = int(cut_num)
        chain = chain_rank[chain_label]
        if cut_type_last_char in 'YZ':
            mono = chain[::-1][cut_num]
        elif cut_type_last_char == 'X':
            mono = chain[::-1][cut_num - 1]
        elif cut_type_last_char in 'BC':
            mono = chain[cut_num]
            post_mono = chain[cut_num - 1]
        elif cut_type_last_char == 'A':
            mono = chain[cut_num - 1]
        skelly_dict[mono] = cut_type
        # each lost child is named by its chain, which runs through the cross-ring's residue right after it
        lost.update(chain_rank[c][chain_rank[c].index(mono) - 1] for x in lost_chains for c in x.split('-'))
    return skelly_dict, post_mono, global_mod, lost


def node_labels_to_domon_costello(cuts, chain_rank, global_mods = {}):
    """Converts the cleavages, ranks, and global modifications into the Domon & Costello fragment name\n
    | Arguments:
    | :-
    | cuts (list): a list of tuples each containing the cleavage type, and related integer node labels
    | chain_rank (list): a list of tuples each containing rank and a list of integer node labels representing the glycan chain
    | global_mods (dict): the output of get_node_attributes(subg, 'global_mod') a dict containing integer node labels each pointing to a global mass change\n
    | Returns:
    | :-
    | Returns a list containing all of the cleavages making up the fragment in Domon-Costello form; a cross-ring that loses children at an ambiguous (3/4)
    | or unknown (?) position that it could keep (a cut (cross-ring, node, lost nodes)) names their chains last, '03A_2_Alpha_Beta-Gamma'
    """
    dc_cuts = []
    for cut in cuts:
        cut_type = cut_type_dict[cut[0]]
        cut_rank, cut_chain = next((rank, chain) for rank, chain in chain_rank if cut[1] in chain)
        if cut_type[-1] in {'B', 'C', 'A'}:
            cut_number = cut_chain.index(cut[1]) + 1
        elif cut_type[-1] in {'Y', 'Z'}:
            cut_number = cut_chain[::-1].index(cut[2]) + 1
        elif cut_type[-1] in {'X'}:
            cut_number = cut_chain[::-1].index(cut[1]) + 1
        suffix = ''
        if cut_type[-1] in {'A', 'X'} and len(cut) > 2:
            # each lost child by the first chain through it, in rank order
            lost = {next(rank for rank, chain in chain_rank if c in chain) for c in cut[2]}
            suffix = '_' + '-'.join(rank for rank, _ in chain_rank if rank in lost)
        dc_cuts.append(f"{cut_type}_{cut_number}_{cut_rank}{suffix}")
    if global_mods:
        dc_cuts.append(f"M_{next(iter(global_mods.values()))[0]}")
    return dc_cuts or ['M']


def find_main_chain(subgraph, leaves, root_node):
    """Calculates the main chain of a subgraph\n
    | Arguments:
    | :-
    | subgraph (MonoGraph): a subgraph
    | leaves (list): integer labels of leaf nodes
    | root_node (int): integer label of the root node\n
    | Returns:
    | :-
    | Returns a list of integer node labels representing the inputs main chain
    """
    bond_dict = edge_attributes(subgraph, 'bond_label')
    all_paths = [path for leaf in leaves if (path := path_to(subgraph, leaf, root_node)) is not None]
    main_chain = max(all_paths, key = len)
    main_chain_len = len(main_chain)
    main_chains = [k for k in all_paths if len(k) == main_chain_len]
    for i in range(main_chain_len)[::-1]:
        step = [c[i] for c in main_chains]
        if len(set(step)) > 1:
            bond_nums = [bond_dict[e][-1] for j in step for e in subgraph.edges if j == e[0]]
            main_chains = [main_chains[k] for k, x in enumerate(bond_nums) if x == min(bond_nums)]
    return main_chains[0]


def subgraph_to_label_skeleton(sub_g):
    """Breaks up a graph object into the skeleton of the IUPAC condensed nomenclature\n
    | Arguments:
    | :-
    | sub_g (MonoGraph): a graph or subgraph of monosaccharides\n
    | Returns:
    | :-
    | Returns a list of integer node labels and branching brackets in the same order as the IUPAC condensed string
    """
    if len(sub_g.nodes) == 1:
        return [str(next(iter(sub_g.nodes)))]
    root_node = next(k for k, v in sub_g.out_degree if v == 0)
    leaves = [v for v, d in sub_g.in_degree() if d == 0]
    main_chain = [str(i) for i in find_main_chain(sub_g, leaves, root_node)]
    n_skelly = main_chain
    while {str(k) for k in sub_g.nodes} != {k for k in n_skelly if k.isnumeric()}:
        for i in [m for m in main_chain if m.isnumeric()][::-1]:
            new_root_node = [x for x in (*sub_g._pred[int(i)], *sub_g._succ[int(i)]) if str(x) not in main_chain]
            if len(new_root_node) < 1:
                continue
            new_root_node = new_root_node[0]
            new_leaves = set(ancestors(sub_g, new_root_node)) & set(leaves)
            if len(new_leaves) == 0:
                new_chain = [new_root_node]
            else:
                new_chain = find_main_chain(sub_g, new_leaves, new_root_node)
            n_skelly[n_skelly.index(i): n_skelly.index(i)] = ['['] + [str(k) for k in new_chain] + [']']
        main_chain = n_skelly
    return n_skelly


def label_skeleton_to_string(n_skelly, sub_g):
    """Converts a glycan skeleton into a canonical string representation\n
    | Arguments:
    | :-
    | n_skelly (list): a list of integer node labels and branching brackets in the same order as the IUPAC condensed string
    | sub_g (MonoGraph): a graph or subgraph of monosaccharides\n
    | Returns:
    | :-
    | Returns an IUPAC condensed representation of the input graph, in the case of fragment graphs it returns the closest canonical string representation
    """
    bond_dict = edge_attributes(sub_g, 'bond_label')
    mono_to_bond = {k[0]: v for k, v in bond_dict.items()}
    string_labels = node_attributes(sub_g, 'string_labels')
    for i in n_skelly:
        if i.isnumeric():
            if int(i) in mono_to_bond:
                n_skelly.insert(n_skelly.index(i) + 1, f'({mono_to_bond[int(i)]})')
            n_skelly[n_skelly.index(i)] = string_labels[int(i)]
    return ''.join(n_skelly)


def mono_frag_to_string(sub_g):
    """Converts a monosaccharide graph to a string\n
    | Arguments:
    | :-
    | sub_g (MonoGraph): a graph or subgraph of monosaccharides\n
    | Returns:
    | :-
    | Returns an IUPAC condensed representation of the input graph, in the case of fragment graphs it returns the closest canonical string representation
    """
    return label_skeleton_to_string(subgraph_to_label_skeleton(sub_g), sub_g)


def domon_costello_to_fragIUPAC(glycan_string, fragment):
    """Converts a glycan string and a Domon-Costello fragment name into a fragmented version of the original string\n
    | Arguments:
    | :-
    | glycan_string (string): glycan in IUPAC-condensed format
    | fragment (list): underscore separated string form of Domon-Costello e.g(['Y_1_Alpha'])\n
    | Returns:
    | :-
    | Returns the fragmented glycan in a version of IUPAC condensed which is GlycoDraw compatible, or None for an ion without a residue (I_ names)
    """
    # a reporter, label or open-chain ion (I_02X0, HSO4-) has no structure to draw; its name failed to unpack as a cleavage
    if any(cut.startswith('I_') for cut in fragment):
        return None
    mono_graph = glycan_to_graph_monos(glycan_string)
    nx_mono = mono_graph_to_nx(mono_graph, directed = True)
    chain_rank = dict(rank_chains(nx_mono))
    skelly_dict, post_mono, global_mod, lost = domon_costello_to_node_labels(fragment, chain_rank)
    excluded_nodes = set()
    for k, v in skelly_dict.items():
        if v[-1] in {'A', 'X'}:
            if v[-1] == 'A':
                excluded_nodes.update(nodes_outside(nx_mono, ancestors(nx_mono, k) | {k}))
            # as in get_fragment_mass, a cross-ring keeps the children on the ring atoms it retains (one at an ambiguous position: if it may sit on one,
            # and its name does not list it as lost), unless a cleavage of their own takes them
            retained_atoms = set(mono_attributes[map_to_basic(nx_mono.nodes[k]['string_labels'], obfuscate_ptm = False)]['atoms'][v])
            for child, positions in child_positions(nx_mono, k).items():
                if child in lost or not retained_atoms & set(positions):
                    excluded_nodes.update(ancestors(nx_mono, child) | {child})
        elif v[-1] in {'B', 'C'}:
            excluded_nodes.update(nodes_outside(nx_mono, ancestors(nx_mono, post_mono) | {post_mono, k}))
        elif v[-1] in {'Y', 'Z'}:
            excluded_nodes.update(ancestors(nx_mono, k))
    frag_subg = nx_mono.subgraph(set(nx_mono.nodes()) ^ set(excluded_nodes))
    label_skelly = subgraph_to_label_skeleton(frag_subg)
    skelly_dict = {str(k): v for k, v in skelly_dict.items()}
    mono_to_bond = {str(k[0]): v for k, v in edge_attributes(frag_subg, 'bond_label').items()}
    node_dict = {str(k): v for k, v in node_attributes(frag_subg, 'string_labels').items()}
    for i in label_skelly[::-1]:
        if i in mono_to_bond:
            label_skelly.insert(label_skelly.index(i) + 1, f'({mono_to_bond[i]})')
        if i in skelly_dict:
            label_skelly[label_skelly.index(i)] = skelly_dict[i]
        elif i in node_dict:
            label_skelly[label_skelly.index(i)] = node_dict[i]
    full_skelly = ''.join(label_skelly)
    if global_mod:
        # as in domon_costello_to_label
        terms = ' '.join(f"{sign} {term}" for sign, term in global_mod_terms(global_mod))
        full_skelly = '{' + re.sub(r'(?<=[A-Za-z])\d+', lambda m: ''.join(chr(0x2080 + int(c)) for c in m.group()), terms) + '}' + full_skelly
    return full_skelly


def global_mod_terms(global_mod):
    """Signed terms of a global modification token for fragment labels: adducts and hydrogen atoms with a + are gains, everything else a loss, a
    leading count (2H2O, 2+Na) stays a multiplier, combinations are split at |, and an odd hydrogen shift marks a radical ('+H|H2O' -> [('+', 'H•'),
    ('-', 'H2O')])"""
    terms = []
    for chunk in global_mod.split('|'):
        count, sign, name = re.fullmatch(r'(\d*)([+-]?)(.+)', chunk).groups()
        terms.append(('+' if sign == '+' else '-', count + name + ('\u2022' if name == 'H' and int(count or 1) % 2 else '')))
    return terms


def radical_ion(series):
    """A peptide ion series as written: CandyCrunch's z is the radical, z\u2022, and its z+1 is z\u2022+1 (z\u2022 + H); every other series as named"""
    return series.replace('z', 'z\u2022', 1)


def domon_costello_to_html(dc_name):
    """Converts a Domon-Costello fragment name to a prettified HTML string\n
    | Arguments:
    | :-
    | dc_name (list): a list of Domon-Costello cleavage names\n
    | Returns:
    | :-
    | Returns a HTML ready string containing the correctly formatted superscript and subscript elements of the fragment name
    """
    html_name = []
    for nom in dc_name:
        html_nom = nom
        html_nom_parts = html_nom.split('_')
        if len(html_nom_parts) == 4 and html_nom_parts[0][-1:] in ('A', 'X'):
            # a cross-ring that loses children at an ambiguous position, as in domon_costello_to_label
            lost = html_nom_parts.pop()
            html_nom = html_nom[:-len(lost) - 1]
            lost = f"(&minus;{','.join('&' + c[0].lower() + c[1:] + ';' for c in lost.split('-'))})"
        else:
            lost = ''
        if len(html_nom_parts) == 3:
            branch = html_nom_parts[2]
            branch_symbol = branch[0].lower() + branch[1:]
            html_nom = html_nom.replace(f'_{branch}', f"<sub>&{branch_symbol};</sub>")
            branch_number = html_nom_parts[1]
            html_nom = html_nom.replace(f'_{branch_number}', f"<sub>{branch_number}</sub>")
            frag_type = html_nom_parts[0]
            if len(frag_type) > 1:
                html_nom = html_nom.replace(f'{frag_type}', f"<sup>{frag_type[0]},{frag_type[1]}</sup>{frag_type[2]}") + lost
        if len(html_nom_parts) == 2 and html_nom_parts[0] in N_TERM_IONS | C_TERM_IONS:
            html_nom = f"{radical_ion(html_nom_parts[0]).replace(chr(0x2022), '&bull;')}<sub>{html_nom_parts[1]}</sub>"
        elif len(html_nom_parts) == 2 and html_nom_parts[0] == 'I':
            html_nom = SMALL_IONS[html_nom_parts[1]][3]
        elif len(html_nom_parts) >= 2 and html_nom_parts[0] == 'M':
            # as in domon_costello_to_label
            terms = ''.join(f" {sign} {term}" for sign, term in global_mod_terms('_'.join(html_nom_parts[1:])))
            html_nom = 'M' + re.sub(r'(?<=[A-Za-z])(\d+)', r'<sub>\1</sub>', terms).replace('\u2022', '&bull;')
        html_name.append(html_nom)
    return ", ".join(html_name)


def subgraphs_to_domon_costello(nx_mono, subgs, chain_rank = None):
    """Converts the subgraphs of a given graph object into their canonical Domon & Costello fragment names\n
    | Arguments:
    | :-
    | nx_mono (MonoGraph): the original monosaccharide only graph
    | subgs (list): a list of Fragments (generate_atomic_frags) or fragment graphs (MonoGraph)
    | chain_rank (list): rank_chains of nx_mono, if already at hand; default:None\n
    | Returns:
    | :-
    | Returns a nested list with one list of fragment labels for each subgraph
    """
    ion_names = []
    node_dict = {k: map_to_basic(v, obfuscate_ptm = False) for k, v in nx_mono.nodes(data = 'string_labels') if v is not None}
    if chain_rank is None:
        chain_rank = list(rank_chains(nx_mono))
    # the positions each child's bond can take on its parent
    in_children = {node: child_positions(nx_mono, node) for node in nx_mono if any(d['bond_label'] not in ('glycosite', 'peptide') for d in nx_mono._pred[node].values())}

    def node_cuts(node, mod_label, atom_mods, nodes):
        # The cleavages at a terminal: each cut bond names the child it took off (children at an ambiguous (3/4) or unknown (?) position by the first
        # placement that puts them on the cut atoms), and a cross-ring the children at such a position that it loses though it could keep them
        children = {c: p for c, p in in_children.get(node, {}).items() if c not in nodes}
        cut_atoms = [a for a, v in atom_mods.items() if v in {'bond', 'no_bond'}]
        named = {a: c for a in cut_atoms if (c := next((c for c, p in children.items() if p == (a,)), None)) is not None}
        rest = [a for a in cut_atoms if a not in named]
        if rest:
            others = [c for c in children if c not in named.values()]
            named |= dict(zip(rest, next((x for x in permutations(others, min(len(rest), len(others))) if all(a in children[c] for a, c in zip(rest, x))),
                                         others[:len(rest)])))
        cuts = [(v, named[a], node) if v in {'bond', 'no_bond'} else (v, node) for a, v in atom_mods.items() if a in named or v in {'red_bond', 'red_no_bond'}]
        if node_dict.get(node) != mod_label:
            retained = set(mono_attributes[node_dict[node]]['atoms'][map_to_basic(mod_label, obfuscate_ptm = False)])
            lost = tuple(c for c, p in children.items() if c not in named.values() and len(p) > 1 and retained & set(p))
            cuts.append((mod_label, node, lost) if lost else (mod_label, node))
        return cuts

    # a Fragment's cleavages are named per terminal, once for each of its options (the atom dictionary of an option tells which bonds of the terminal are
    # cut, and so which children the fragment lacks)
    pieces = {}
    for subg in subgs:
        if isinstance(subg, Fragment):
            dc_cuts = [f"M_{subg.global_mod}"] if subg.global_mod else []
            for node, mod_label, atom_mods in zip(subg.terminals, subg.mono_mods, subg.atom_mods):
                key = (node, mod_label, id(atom_mods))
                piece = pieces.get(key)
                if piece is None:
                    cuts = node_cuts(node, mod_label, atom_mods, subg.nodes)
                    piece = pieces[key] = node_labels_to_domon_costello(cuts, chain_rank) if cuts else []
                dc_cuts.extend(piece)
            ion_names.append(sorted(dc_cuts or ['M']))
            continue
        cuts, global_mods, mono_mod_dict, atomic_mod_dict = [], {}, {}, {}
        # plain reads of the node data in one pass, as node_attributes (or even making a node view of a new graph) costs more than the naming itself
        for n, d in subg._node.items():
            if 'global_mod' in d:
                global_mods[n] = d['global_mod']
            if 'mod_labels' in d:
                mono_mod_dict[n] = d['mod_labels']
            if 'atomic_mod_dict' in d:
                atomic_mod_dict[n] = d['atomic_mod_dict']
        for node, atom_mods in atomic_mod_dict.items():
            cuts.extend(node_cuts(node, mono_mod_dict.get(node, node_dict.get(node)), atom_mods, subg))
        dc_cuts = node_labels_to_domon_costello(cuts, chain_rank, global_mods = global_mods)
        ion_names.append(sorted(dc_cuts))
    return ion_names


def score_fragment_prior(dc_name, charge, chain_lengths = None):
    """Calculates an empirical prior score for a Domon-Costello fragment based on known fragmentation tendencies\n
    | Arguments:
    | :-
    | dc_name (list): list of Domon-Costello cleavage names making up a fragment
    | charge (int): charge state of the precursor ion
    | chain_lengths (dict): residues per chain rank of the glycan, which tell the A cross-rings of the reducing-terminal residue (A_R); default:None\n
    | Returns:
    | :-
    | Returns a float score where higher values indicate more commonly observed fragmentation patterns
    """
    if not dc_name:
        return 0.0
    re_weights = fragmentation_priors['reducing_end_cross_ring']
    # each cleavage is read once (prior_term); most fragment names are new, but made of a few cleavages
    terms = [prior_term(cut, 1 if charge > 0 else -1 if charge < 0 else 0) for cut in dc_name]
    cation_adduct = any(t[3] for t in terms)
    score = 0.0
    n_cleavages = hydrogens = n_cross = 0
    for cut_score, cleaves, shift, _, cross in terms:
        hydrogens += shift
        if cut_score is None:
            continue
        if cation_adduct and cross:
            # the reducing-terminal residue: X_1, or an A cross-ring numbered by the length of its chain (A_R)
            parts = cross[1]
            reducing = parts[1] == '1' if cross[0] else chain_lengths is not None and chain_lengths.get(parts[2]) == int(parts[1])
            cut_score *= re_weights['boost'] if reducing else re_weights['non_reducing_penalty']
        score += cut_score
        n_cleavages += cleaves
        n_cross += cross is not None
    if n_cleavages > 1:
        n_glyco = n_cleavages - n_cross
        penalties = fragmentation_priors['multi_cleavage_penalty']
        score *= penalties['glycosidic'] ** (max(n_glyco - 1, 0) if n_glyco else 0)
        score *= penalties['cross_ring'] ** (n_cross if n_glyco else max(n_cross - 1, 0))
    return score * fragmentation_priors['hydrogen_shift'].get(hydrogens, 1.0)


@lru_cache(maxsize = 65536)
def prior_term(cut, mode):
    """score_fragment_prior's reading of one cleavage name in an ion mode (sign of the charge): its prior (None if it adds none), cleavages, hydrogen
    shifts, whether it is a metal adduct, and for a cross-ring (whether it is an X, its name split at '_'), else None"""
    parts = cut.split('_')
    if parts[0] == 'M':
        # a hydrogen shift scales the whole fragment's prior, everything else adds its own
        components = parse_global_mod('_'.join(parts[1:]))
        other = [x for x in components if x not in HYDROGEN_ATOMS]
        prior = (math.prod(fragmentation_priors['global_mod'].get(x, 0.2) for x in other) if other else 0.2) if other or not components else None
        return prior, 0, len(components) - len(other), cut.startswith('M_') and any(a in cut for a in fragmentation_priors['reducing_end_cross_ring']['adducts']), None
    if parts[0] == 'I':
        return fragmentation_priors['chain_ion' if parts[1] in CHAIN_IONS else 'small_ion'], 1, 0, False, None
    cleavage_weights = fragmentation_priors['cleavage_type'].get(mode, fragmentation_priors['cleavage_type'][-1])
    return cleavage_weights.get(parts[0], 0.1), 1, 0, False, (parts[0] in X_cross_rings, parts) if parts[0] in A_cross_rings or parts[0] in X_cross_rings else None


def count_cleavages(dc_name):
    """Number of cleavages a fragment name stands for, as fragments are ranked: a global modification counts as one, the intact precursor and a hydrogen
    shift alone (an odd-electron or hydrogen-shifted ion, M_+H) as none"""
    return sum(not c.startswith('M') or (c != 'M' and not (('+H' in c or '-H' in c) and set(parse_global_mod(c[2:])) <= HYDROGEN_ATOMS)) for c in dc_name)


@lru_cache(maxsize = 65536)
def fragment_rank(dc_name, charge, chain_lengths = None):
    """count_cleavages and score_fragment_prior of a fragment name as a tuple (chain_lengths as a tuple of its items), which priority_filter and
    simplify_fragments look up for every peak a fragment can explain"""
    return count_cleavages(dc_name), score_fragment_prior(dc_name, charge, chain_lengths = None if chain_lengths is None else dict(chain_lengths))


def compute_fragment_lability(edge_lability, subg):
    """Scores how labile the broken glycosidic bonds are (edge_lability: bond lability by edge of the parent glycan); higher means more expected cleavage"""
    broken = [lability for (u, v), lability in edge_lability.items() if (u in subg) != (v in subg)]
    return sum(broken) / len(broken) if broken else DEFAULT_LABILITY


def merge_gp_global_mods(gp_names):
    """Reports a fragment-wide global modification only once across the peptide and glycan label lists"""
    seen, out = set(), []
    for sub in gp_names:
        new = []
        for y in sub:
            if y.startswith('M_'):
                if y in seen:
                    continue
                seen.add(y)
            new.append(y)
        out.append(new if new else ['M'])
    return out


def count_gp_cleavages(gp_names):
    """Counts the bond cleavages a glycopeptide fragment label actually implies"""
    n, global_mods = 0, set()
    for sub in gp_names:
        for y in sub:
            if y in ('Peptide', 'No Peptide', 'M') or y.startswith('loss of glycan'):
                continue
            if y.startswith('M_'):
                global_mods.add(y)
                continue
            n += 1
    return n + len(global_mods)


def score_gp_prior(gp_names, charge):
    """Prior score for the glycan cleavages and global modifications of a glycopeptide fragment"""
    cuts, pep_scores = [], []
    for sub in gp_names:
        for y in sub:
            if y in ('Peptide', 'No Peptide', 'M') or y.startswith('loss of glycan'):
                continue
            if y[0] in N_TERM_IONS | C_TERM_IONS and '_' in y and y.split('_')[-1].isdigit():
                pep_scores.append(PEPTIDE_ION_PRIORS[y[0]])
            else:
                cuts.append(y)
    if not cuts and not pep_scores:
        return 1.0
    return min((score_fragment_prior(cuts, charge) + sum(pep_scores)) / (len(cuts) + len(pep_scores)), 1.0)


# a glycan piece of a glycopeptide fragment's label, scored as its cleavage type ('Y HexNAc(1)' as 'Y_1', '02X HexNAc' as '02X_1')
_PIECE_CLEAVAGE = re.compile(r'^([BCYZ]|\d\d[AX]) .*')


@lru_cache(maxsize = 65536)
def _gp_label_prior(label, charge):
    """score_gp_prior of a glycopeptide fragment's label (a tuple of its parts' tuples), its glycan pieces read as their cleavage type; cached, as matching ranks the
    same labels on every peak of every candidate composition"""
    return score_gp_prior([[_PIECE_CLEAVAGE.sub(r'\1_1', y) for y in part] for part in label], charge)


def glycopeptide_frag_to_string(pep_gr, subg):
    """IUPAC-condensed representation of a glycopeptide fragment, glycans delimited by asterisks"""
    peptide_nodes = set(pep_gr.nodes)
    labels = node_attributes(subg, 'string_labels')
    pep_part = ''.join(v for k, v in sorted(((k, v) for k, v in labels.items() if k in peptide_nodes),
                                            key = lambda x: int(x[0].split('-')[1])))
    glycan_strings = []
    for prefix in sorted({x.split('-')[0] for x in subg.nodes if x not in peptide_nodes}, key = int):
        glyc = subg.subgraph([x for x in subg.nodes if x.split('-')[0] == prefix])
        glycan_strings.append(mono_frag_to_string(relabel_graph(glyc, {x: int(x.split('-')[1]) for x in glyc.nodes})))
    if not pep_part:
        return '*'.join(glycan_strings)
    if not glycan_strings:
        return pep_part
    return pep_part + '*' + '*'.join(glycan_strings)


def priority_filter(dc_names, diffs, peptide = False, charge = -1, lability = None, chain_lengths = None, ranks = None):
    """Filters Domon-Costello fragment names by number of cleavages, fragmentation prior, and difference from observed mass\n
    | Arguments:
    | :-
    | dc_names (list): Domon-Costello names (each a list of cleavages) of the fragments matching one observed mass
    | diffs (list): their differences from the observed mass
    | peptide (bool): whether the input is a glycopeptide; default:False
    | charge (int): charge state of the precursor ion; default:-1
    | lability (list): lability score of each fragment; default:None (DEFAULT_LABILITY for all)
    | chain_lengths (dict): residues per chain rank of the glycan, as score_fragment_prior takes them; default:None
    | ranks (dict): fragment_rank of each name by its id, if already at hand; default:None\n
    | Returns:
    | :-
    | Returns the fragment names sorted by number of cleavages (none for the intact precursor), prior score, observed mass difference and lability,
    | and their mass differences and lability scores in the same order
    """
    lability = [DEFAULT_LABILITY] * len(dc_names) if lability is None else list(lability)
    if peptide:
        sorted_frags = sorted(zip(dc_names, diffs, lability),
                              key = lambda x: (count_gp_cleavages(x[0]), -score_gp_prior(x[0], charge), x[1]))
    else:
        if ranks is None:
            lengths = None if chain_lengths is None else tuple(chain_lengths.items())
            ranks = {id(x): fragment_rank(tuple(x), charge, chain_lengths = lengths) for x in dc_names}
        sorted_frags = sorted(zip(dc_names, diffs, lability), key = lambda x: ((rank := ranks[id(x[0])])[0], -rank[1], x[1], -x[2]))
    return [f[0] for f in sorted_frags], [f[1] for f in sorted_frags], [f[2] for f in sorted_frags]


def max_fragment_charge(graph, peptide = False):
    """Caps a fragment's charge at the number of sites that can plausibly carry one: the N-terminus and basic residues of its peptide
    part, plus, with glycan residues on it, one more on a backbone fragment (EThcD c3 2+ of ETQ with sialyl-T) or one per four glycan
    residues on the intact peptide (EEQYNSTYR, one basic residue, is seen at 3+ with G0F and at 4+/5+ with sialylated glycans)"""
    if not peptide:
        return graph.number_of_nodes()
    # a Fragment's labels and terminal atom dictionaries are read directly, without building its graph
    fragment = isinstance(graph, Fragment)
    labels = {k: d['string_labels'] for k, d in graph.nodes.items()} if fragment else node_attributes(graph, 'string_labels')
    pep_labels = [v for k, v in labels.items() if k.split('-')[0] == '0']
    if not pep_labels:
        return graph.number_of_nodes()
    n_glycan = len(labels) - len(pep_labels)
    backbone = any(isinstance(x, str) and x.startswith('peptide_') for d in (graph.atom_mods if fragment else node_attributes(graph, 'atomic_mod_dict').values())
                   for x in d.values())
    return 1 + sum(1 for v in pep_labels if v in BASIC_RESIDUES) + (min(n_glycan, 1) if backbone else math.ceil(n_glycan / 4))


def match_fragment_properties(subg_frags, mass, mass_threshold, charge, sorted_frag_keys = None, peptide = False,
                              mass_threshold_ppm = None):
    """Searches subg_frags for any fragments which could correspond to the observed mass and its charge\n
    | Arguments:
    | :-
    | subg_frags (dict): lists of Fragments indexed by their mass, from generate_atomic_frags
    | mass (float): the observed mass to match potential fragments against
    | mass_threshold (float): the range around the observed mass in which to match potential fragments
    | charge (int): the maximum possible charge on the fragments to be matched
    | sorted_frag_keys (list): the sorted keys of subg_frags, if already at hand; default:None
    | peptide (bool): whether the fragments are glycopeptide fragments, which caps their charge; default:False
    | mass_threshold_ppm (float): relative tolerance in ppm, applied on top of mass_threshold; default:None\n
    | Returns:
    | :-
    | (1) a list of only the observed mass with length equal to the number of matched outputs
    | (2) a list of the theoretical masses of the fragments matched with the observed mass
    | (3) a list of each of the differences from the matched fragments and the observed mass
    | (4) a list of the charge of each matched fragment
    | (5) a list of the matched Fragments
    """
    fragment_properties = []
    # the sign as a plain int for the arithmetic (numpy scalars are slow), as numpy's for the charges reported
    modifier, sign = np.sign(charge), 1 if charge > 0 else -1
    if sorted_frag_keys is None:
        sorted_frag_keys = sorted(subg_frags.keys())
    for z in range(1, abs(charge) + 1):
        charged_mass = (mass * z) - (z - 1) * PROTON_MASS * sign
        lo = bisect.bisect_left(sorted_frag_keys, charged_mass - mass_threshold)
        hi = bisect.bisect_right(sorted_frag_keys, charged_mass + mass_threshold)
        for frag_mass in sorted_frag_keys[lo:hi]:
            if mass_threshold_ppm is not None and abs(charged_mass - frag_mass) > frag_mass * mass_threshold_ppm / 1e6:
                continue
            for graph in subg_frags[frag_mass]:
                if z > 1 and z > max_fragment_charge(graph, peptide = peptide):
                    continue
                # metal cations beyond the fragment's charge each neutralize one of its acidic groups ([F+2Na-H]+ of a sialic acid salt)
                if (mod := graph.global_mod) and any(x in mod for x in METAL_GLOBAL_MODS) and \
                        (metals := sum(x in METAL_GLOBAL_MODS for x in parse_global_mod(mod))) > z and \
                        metals - z > sum(acidic_groups(d['string_labels']) for d in graph.nodes.values()):
                    continue
                fragment_properties.append((mass, frag_mass, abs(charged_mass - frag_mass), modifier * z, graph))
    if fragment_properties:
        return list(zip(*fragment_properties))
    return [[], [], [], [], []]


def simplify_fragments(dc_names, peptide = False, diffs = None, intensities = None, charge = -1, prior_weight = 1.0,
                       lability_scores = None, mass_threshold = 0.5, chain_lengths = None, ranks = None):
    """Sorts a list of possible fragments for each observed mass into a list of one fragment per observed mass\n
    | Arguments:
    | :-
    | dc_names (list): a list of Domon-Costello fragment names grouped by mass
    | peptide (bool): whether the input is a glycopeptide; default:False
    | diffs (list): a nested list of mass differences; default:None
    | intensities (list): intensities of the observed masses; the most intense are assigned first, so weaker ones favor cleavages already
    |                     chosen; default:None (in mass order)
    | charge (int): charge state of the precursor ion; default:-1
    | prior_weight (float): scaling factor for fragmentation prior contribution to scoring; default:1.0
    | lability_scores (list): a nested list of the lability score of each fragment option; default:None
    | mass_threshold (float): mass tolerance, which scales the mass difference term for glycopeptides; default:0.5
    | chain_lengths (dict): residues per chain rank of the glycan, as score_fragment_prior takes them; default:None
    | ranks (dict): fragment_rank of each name by its id, if already at hand; default:None\n
    | Returns:
    | :-
    | Returns a nested list with each list containing a single fragment or being empty
    """
    observed_frags = []
    if peptide:
        diff_weight = 10.0 / mass_threshold if mass_threshold > 0 else 25.0
        for i, possible_frags in enumerate(dc_names):
            if not possible_frags or len(possible_frags[0]) == 0:
                observed_frags.append([])
                continue
            frag_diffs = diffs[i] if diffs and diffs[i] else [0.0] * len(possible_frags)
            paired = sorted(zip(possible_frags, frag_diffs),
                            key = lambda x: (count_gp_cleavages(x[0]) + diff_weight * x[1] -
                                             0.5 * prior_weight * score_gp_prior(x[0], charge), x[1]))
            observed_frags.append([paired[0][0]])
        return observed_frags
    observed_frags = [[] for _ in dc_names]
    # how many of the fragments chosen so far contain each cleavage, so an option's overlap with them is one lookup per cleavage
    seen_cuts = Counter()
    order = sorted(range(len(dc_names)), key = lambda j: -intensities[j]) if intensities else list(range(len(dc_names)))
    if ranks is None:
        lengths = None if chain_lengths is None else tuple(chain_lengths.items())
        ranks = {id(f): fragment_rank(tuple(f), charge, chain_lengths = lengths) for names in dc_names for f in names}
    for i in order:
        possible_frags = sorted(dc_names[i], key = lambda f: ranks[id(f)][0])
        cleavages = [ranks[id(f)][0] for f in possible_frags]
        if not possible_frags or len(possible_frags[0]) == 0:
            continue
        if cleavages[0] <= 1:
            observed_frags[i] = [possible_frags[0]]
        else:
            min_cleavages = cleavages[0]
            frag_options = [x for x, c in zip(possible_frags, cleavages) if c == min_cleavages]
            # a shared global modification is not evidence of a shared cleavage
            max_overlaps_seen = [sum(seen_cuts[c] for c in set(f) if c[0] != 'M') for f in frag_options]
            prior_scores = [ranks[id(f)][1] for f in frag_options]
            if lability_scores and lability_scores[i]:
                option_lability = [l for c, l in zip(cleavages, lability_scores[i]) if c == min_cleavages]
            else:
                option_lability = [DEFAULT_LABILITY] * len(frag_options)
            if diffs and diffs[i]:
                option_diffs = [d for c, d in zip(cleavages, diffs[i]) if c == min_cleavages]
                scores = [overlap - 0.5 * diff + prior_weight * (prior + lability)
                          for overlap, diff, prior, lability in
                          zip(max_overlaps_seen, option_diffs, prior_scores, option_lability)]
            else:
                scores = [overlap + prior_weight * (prior + lability)
                          for overlap, prior, lability in zip(max_overlaps_seen, prior_scores, option_lability)]
            # the best score, the last of tied ones
            max_overlap_idx = max(range(len(scores)), key = lambda j: (scores[j], j))
            observed_frags[i] = [frag_options[max_overlap_idx]]
        seen_cuts.update(set(observed_frags[i][0]))
    return observed_frags


def get_initial_global_mods(nx_mono, charge, disable_global_mods = False, max_global_mods = 1, sample_prep = 'underivatized', hydrogen_shifts = False,
                            metal_cations = True):
    """Creates a list of global modifications dependent on the original structure, ion mode and sample preparation (methanol is lost by permethylated glycans
    only); a free glycan's fragment can carry as many metal cations as max_global_mods allows (none without metal_cations: fragments of a (de)protonated
    precursor), and with hydrogen_shifts (radical activation) every modification, and none, also comes with each of HYDROGEN_SHIFTS"""
    if disable_global_mods:
        return [None] + (list(HYDROGEN_SHIFTS) if hydrogen_shifts else []), []
    global_mods = [x for x in mono_attributes['Global']['mass'] if x not in ['CO2', 'NMe3', 'SO4', 'PO4', 'CH3SOH', *HYDROGEN_ATOMS] and (x not in METHANOL_LOSSES.values() or x == METHANOL_LOSSES.get(sample_prep))]
    charge_mods = {-1: ['+Na', '+K', '+Li'], 1: ['+Acetate']}
    metals = DEFAULT_METAL_CATIONS if metal_cations is True else set(metal_cations or ())
    global_mods = [mod for mod in global_mods if mod not in charge_mods[np.sign(charge)] and (mod in metals or mod not in METAL_GLOBAL_MODS)]
    labels = [v for v in node_attributes(nx_mono, 'string_labels').values() if len(v) > 1]
    special_mod_residues = ['Neu5Ac', 'Neu5Gc', 'Neu5Az', 'Neu5Gly', 'GlcA', 'HexA', 'Kdn', 'PCho', 'S', 'P']
    # residue by residue (the joined labels of Glc(a1-4)Ara contain GlcA), with every uronic acid (IdoA, GalA) as HexA and only phosphate
    # substituents (Man6P, GlcNAcOP) as P, not the P of Pen, Pse, Pyr or Prop, nor that of PCho and PEtN, diesters that lose no HPO3; a derivatized carboxyl
    # (derivatize_carboxyls) loses no CO2
    present_special_residues = [x for x in special_mod_residues if any(re.search(r'(\d|O)P(?![a-z]|Cho|EtN)', v) if x == 'P' else x in v or (
        x == 'HexA' and map_to_basic(v, obfuscate_ptm = False).startswith(x)) for v in labels if v not in CARBOXYL_LABELS)]
    combos = sorted(global_mods)
    if max_global_mods > 1:
        peptide = isinstance(next(iter(nx_mono)), str)
        repeatable = [x for x in combos if x in REPEATABLE_GLOBAL_MODS or (x in METAL_GLOBAL_MODS and not peptide)]
        combos += sorted({combine_global_mods(c) for n in range(2, max_global_mods + 1)
                          for c in combinations_with_replacement(repeatable, n)})
    if sample_prep == 'deuteroperacetylated':
        # its sulfates left in the source, so its fragments lose none. Each uronic acid may have closed a lactone in place of taking an acetyl (a 2-O-sulfated
        # iduronic acid closes none), which leaves a fragment, also one with a metal cation, lighter by one acetic acid-d3; one that closed none keeps a free
        # carboxyl, which holds a further metal cation as its salt ([F+2Na-H]+). Every such state of the glycan's uronic acids, of which generate_atomic_frags
        # keeps those a fragment's own allow
        present_special_residues = [x for x in present_special_residues if x != 'S']
        acids = [v.startswith('IdoA2S') for v in labels if map_to_basic(v, obfuscate_ptm = False).startswith('HexA')]
        combos += [x for x in dict.fromkeys(combine_global_mods([c] * (1 + salts) * (c is not None) + ['C2HD3O2'] * n) for c in [None] + [x for x in combos if x in METAL_GLOBAL_MODS]
                                            for salts in range(len(acids) + 1 if c else 1) for n in range(len(acids) - sum(acids) + 1) if n + salts <= len(acids)) if x and x not in combos]
    if hydrogen_shifts:
        combos += list(HYDROGEN_SHIFTS) + [combine_global_mods(parse_global_mod(c) + parse_global_mod(s)) for c in combos for s in HYDROGEN_SHIFTS]
    return [None] + combos, present_special_residues


def infer_glycosites(peptide_seq, glycan_class = None):
    """Infers potential N- and O-glycosylation sites from a peptide sequence\n
    | Arguments:
    | :-
    | peptide_seq (string): amino acid sequence
    | glycan_class (string): 'N', 'O', or None (both); default:None\n
    | Returns:
    | :-
    | Returns a list of 0-indexed positions: N-X-S/T (X not P, the S/T also phosphorylated) and S/T in sequence order, then N-X-C and an N-X or N ending the peptide
    """
    sites, other_n = [], []
    for i, aa in enumerate(peptide_seq):
        if glycan_class != 'O' and aa == 'N' and i + 2 < len(peptide_seq) and peptide_seq[i + 1] != 'P' and peptide_seq[i + 2] in 'STst':
            sites.append(i)
        elif glycan_class != 'N' and aa in 'ST':
            sites.append(i)
        # N-X-C sequons (also with Carbamidomethyl, Methylthio, Propionamide, or Carboxymethyl Cys, c, d, v, J) and an N-X or N at the C-terminus, whose S/T lies past the cleavage, come after these
        # sites, so that callers taking the first ones still pick a canonical site where there is one
        elif glycan_class != 'O' and aa == 'N' and (i == len(peptide_seq) - 1 or (peptide_seq[i + 1] != 'P' and peptide_seq[i + 2:i + 3] in ('', 'C', 'c', 'd', 'v', 'J'))):
            other_n.append(i)
    return sites + other_n


def peptide_to_glycowork(peptide):
    """Writes a peptide in CandyCrunch's one-letter code (a, b, B, c, d, e, f, g, h, i, j, J, k, l, m, n, o, O, p, q, r, s, t, u, v, w, x, X, y, z, Z for modified residues, TOKEN_MODIFICATIONS) in glycowork's notation, for glycowork's glycopeptide masses
    and formulas\n
    | Arguments:
    | :-
    | peptide (string): amino acid sequence, e.g., 'NcSK'\n
    | Returns:
    | :-
    | Returns the peptide with named modifications, e.g., 'NC[Carbamidomethyl]SK', for composition_to_mass, glycan_to_mass or get_formula(..., peptide = ...)
    """
    return ''.join(f'{TOKEN_MODIFICATIONS[aa][0]}[{TOKEN_MODIFICATIONS[aa][1]}]'
                   if aa in TOKEN_MODIFICATIONS else aa for aa in peptide)


def build_glycopeptide_input(peptide, modification_str, structures = None):
    """Parses a Peptide Modification string and returns a CandyCrumbs-ready input dict\n
    | Arguments:
    | :-
    | peptide (string): amino acid sequence
    | modification_str (string): modification string from glycoproteomics search (e.g., 'T1(Hex(1)HexNAc(1));K14(Guanidinyl)')
    | structures (dict): optional map of composition string to IUPAC-condensed structure, e.g.
    |                    {'Hex(1)HexNAc(1)': 'Gal(b1-3)GalNAc'}, for structure-level annotation; default:None\n
    | Returns:
    | :-
    | Returns a dict with 'peptide' (modified sequence), 'glycans' (list of composition dicts), and 'glycosites' (list of 0-indexed positions)
    """
    peptide = list(peptide)
    glycans = []
    glycosites = []
    for mod in modification_str.split(';'):
        mod = mod.strip()
        if not mod:
            continue
        aa = mod[0]
        rest = mod[1:]
        pos_match = re.match(r'\d+', rest)
        if not pos_match or not rest.endswith(')'):
            raise ValueError(f"Could not parse modification '{mod}'; expected, e.g., 'T1(Hex(1)HexNAc(1))'")
        pos_str = pos_match.group()
        pos = int(pos_str) - 1
        if not 0 <= pos < len(peptide):
            raise ValueError(f"Modification '{mod}' is at position {pos + 1}, outside peptide of length {len(peptide)}")
        if peptide[pos] != aa:
            raise ValueError(
                f"Modification '{mod}' expects {aa} at position {pos + 1} but the peptide has {peptide[pos]}")
        content = rest[len(pos_str):][1:-1]
        if content in MODIFICATION_TOKENS and aa in MODIFICATION_TOKENS[content]:
            peptide[pos] = MODIFICATION_TOKENS[content][aa]
            continue
        if structures and content in structures:
            glycans.append(structures[content])
        else:
            # without strict, canonicalize_composition takes any word as a residue ('Oxidation' became the glycan {'Oxidation': 1}, which has
            # no mass and moved every site after it), and a phosphate alone is no glycan, so a glycan needs a monosaccharide too
            try:
                comp = canonicalize_composition(content, strict = True)
            except ValueError:
                comp = {}
            if not any(k in derivatization_sites['permethylated'] for k in comp):
                raise ValueError(
                    f"Modification '{mod}' is neither a glycan composition nor one of {sorted(MODIFICATION_TOKENS)} on its residue")
            glycans.append(comp)
        glycosites.append(pos)
    return {'peptide': ''.join(peptide), 'glycans': glycans, 'glycosites': glycosites}


def create_peptide_graph(pep_seq):
    """Creates a network object of a peptide"""
    pep_arr = np.roll(np.eye(len(pep_seq)), (2, 1), axis = (1, 0))
    pep_arr[:, 0] = 0
    pep_gr = MonoGraph()
    # as networkx's from_numpy_array made it: nodes in index order, the edges row by row with their weight
    for n, label in enumerate(pep_seq):
        pep_gr.add_node(n, string_labels = label)
    for u, v in zip(*np.nonzero(pep_arr)):
        pep_gr.add_edge(int(u), int(v), weight = float(pep_arr[u, v]), bond_label = 'peptide')
    return pep_gr


def create_glycopeptide_graph(peptide, glycans, glycosites):
    """Creates and merges network objects of a peptide and glycans"""
    pep_gr = create_peptide_graph(peptide)
    glycan_graphs = [mono_graph_to_nx(glycan_to_graph_monos(glyc), directed = True) for glyc in glycans]
    red_nodes = [next(iter(node_attributes(glyc, 'reducing_end'))) for glyc in glycan_graphs]
    prefixes = [f'{l}-' for l in range(len(glycan_graphs) + 1)]
    glyco_pep = MonoGraph()
    for prefix, gr in zip(prefixes, [pep_gr] + glycan_graphs):
        glyco_pep.graph.update(gr.graph)
        for n, d in gr._node.items():
            glyco_pep.add_node(f'{prefix}{n}', **d)
        for u, nbrs in gr._succ.items():
            for v, d in nbrs.items():
                glyco_pep.add_edge(f'{prefix}{u}', f'{prefix}{v}', **d)
    for pref, gsite, red_node in zip(prefixes[1:], glycosites, red_nodes):
        glyco_pep.add_edge(f'0-{gsite}', f'{pref}{red_node}')
        glyco_pep[f'0-{gsite}'][f'{pref}{red_node}']['bond_label'] = 'glycosite'
    pep_gr = copy.deepcopy(glyco_pep.subgraph([x for x in glyco_pep.nodes() if x.split('-')[0] == '0']))
    return glyco_pep, pep_gr


def input_to_graph(input_dict):
    if not input_dict['peptide'] and not input_dict['glycosites']:
        if isinstance(input_dict['glycans'], str) or len(input_dict['glycans']) == 1:
            # a glycan's graph is only read, and the same structures come up for many spectra (supporting_ions compares each with all its placements)
            glycan = input_dict['glycans'] if isinstance(input_dict['glycans'], str) else input_dict['glycans'][0]
            # read once with get, as another thread (the app's annotation) may clear the store in between
            nx_mono = _GLYCAN_GRAPHS.get(glycan)
            if nx_mono is None:
                if len(_GLYCAN_GRAPHS) > 5000:
                    _GLYCAN_GRAPHS.clear()
                nx_mono = _GLYCAN_GRAPHS[glycan] = mono_graph_to_nx(glycan_to_graph_monos(glycan))
            return nx_mono, None
    if input_dict['peptide']:
        return create_glycopeptide_graph(input_dict['peptide'], input_dict['glycans'], input_dict['glycosites'])


def get_glycan_cleavages(gp, subgs, glycosites, chain_ranks):
    """Return Domon-Costello labels for all glycans on each glycopeptide fragment (Fragments or graphs; chain_ranks: rank_chains of each glycan, keyed by its
    graph prefix), each glycan's cleavages named for all fragments in one call"""
    all_mods = [[] for _ in subgs]
    atom_dicts = [dict(zip(subg.terminals, subg.atom_mods)) if isinstance(subg, Fragment) else node_attributes(subg, 'atomic_mod_dict') for subg in subgs]
    for prefix, glycosite in enumerate(glycosites, 1):
        prefix = str(prefix)
        glyc = [x for x in gp.nodes() if x.split('-')[0] == prefix]
        holding, parts = [], []
        for k, subg in enumerate(subgs):
            if any(x.split('-')[0] == prefix for x in subg.nodes):
                holding.append(k)
                if isinstance(subg, Fragment):
                    # the glycan's part of the fragment, only to be named (without the dicts its graph would need)
                    terms = [i for i, t in enumerate(subg.terminals) if t.split('-')[0] == prefix]
                    parts.append(Fragment({x: d for x, d in subg.nodes.items() if x.split('-')[0] == prefix}, None, None, [subg.mono_mods[i] for i in terms],
                                          [subg.atom_mods[i] for i in terms], subg.global_mod, [subg.terminals[i] for i in terms]))
                else:
                    parts.append(subg.subgraph(glyc))
            elif f'0-{glycosite}' in atom_dicts[k] and atom_dicts[k][f'0-{glycosite}'][3]:
                all_mods[k].append([f'{cut_type_dict[atom_dicts[k][f"0-{glycosite}"][3]]}_0_Alpha'])
            else:
                all_mods[k].append([f'loss of glycan {prefix}'])
        for k, name in zip(holding, subgraphs_to_domon_costello(gp.subgraph(glyc), parts, chain_ranks[prefix]) if parts else []):
            all_mods[k].append(name if name else ['M'])
    return all_mods


def peptide_to_RF_nomenclature(peptide, pep_subg, allowed_ion_types = None, allow_internal = False):
    """Return Roepstorff and Fohlman peptide fragment nomenclature, or None if the fragment is rejected"""
    RF_cleavages = []
    # the peptide's residues are the nodes '0-0' to '0-{n - 1}' (create_peptide_graph), so a cut's site is read off its node
    peptide_node_set = set(peptide.nodes)
    if not any(x in peptide_node_set for x in pep_subg.nodes):
        return ['No Peptide']
    # a Fragment's terminal atom dictionaries and global modification are read directly, without building its graph
    if isinstance(pep_subg, Fragment):
        pep_atom_dict = {k: v for k, v in zip(pep_subg.terminals, pep_subg.atom_mods) if k in peptide_node_set}
        global_mods = {None: [pep_subg.global_mod]} if pep_subg.global_mod else {}
    else:
        pep_atom_dict = {k: v for k, v in node_attributes(pep_subg, 'atomic_mod_dict').items() if
                         k in peptide_node_set}
        global_mods = node_attributes(pep_subg, 'global_mod')
    n_term_cuts, c_term_cuts = 0, 0
    for node, cleavages in pep_atom_dict.items():
        for cleavage in [x for x in cleavages.values() if isinstance(x, str) and x.startswith('peptide_')]:
            ion_type = cleavage[len('peptide_'):]
            if allowed_ion_types is not None and ion_type not in allowed_ion_types:
                return None
            if ion_type in C_TERM_IONS:
                c_term_cuts += 1
                cut_site = len(peptide_node_set) - int(node.split('-')[1])
            elif ion_type in N_TERM_IONS:
                n_term_cuts += 1
                cut_site = int(node.split('-')[1]) + 1
                if cut_site == 1 and ion_type in ('a', 'b'):
                    return None
            else:
                raise ValueError(f"Unrecognized peptide cleavage type: {cleavage}")
            RF_cleavages.append(f'{ion_type}_{cut_site}')
    if n_term_cuts and c_term_cuts and not allow_internal:
        return None
    if not RF_cleavages:
        RF_cleavages = ['Peptide']
    if global_mods:
        RF_cleavages.append(f"M_{next(iter(global_mods.values()))[0]}")
    return sorted(RF_cleavages)


def vectorized_lazy_product_indices(arrays, indices):
    """Calculates indices of elements in arrays given indices of array permutations"""
    reversed_arrays = arrays[::-1]
    array_sizes = np.array([len(arr) for arr in reversed_arrays])
    weights = np.cumprod([1] + list(array_sizes[:-1]))
    indices_expanded = indices[:, np.newaxis]
    weights_expanded = weights[np.newaxis, :]
    array_sizes_expanded = array_sizes[np.newaxis, :]
    array_indices = (indices_expanded // weights_expanded) % array_sizes_expanded
    return array_indices


def check_masses(desired_masses, new_masses, threshold):
    """Calculates indices of masses which are within a threshold of any mass in another array"""
    d = np.sort(np.asarray(desired_masses))
    f = np.asarray(new_masses)
    idx = np.searchsorted(d, f)
    left = np.abs(f - d[np.clip(idx - 1, 0, len(d) - 1)])
    right = np.abs(f - d[np.clip(idx, 0, len(d) - 1)])
    return np.minimum(left, right) < threshold


def glycopeptide_string_to_input(gpep_string):
    input_dict = {k: [] for k in ['glycans', 'peptide', 'glycosites']}
    split_string = gpep_string.split("*")
    if len(split_string) == 1:
        chem_string = split_string[0]
        # testing for '(' or a trailing 'c' mistook bare monosaccharides ('Man') for peptides and
        # Carbamidomethyl-Cys-terminated peptides ('AVAVTLQSHc') for glycans; a monosaccharide glycowork knows stays one, as the residue tokens also spell
        # some ('Fuc': Phe, 2H(4)13C(2)-dimethyl Lys, carbamidomethyl Cys, annotated as a peptide by its y ions)
        if set(chem_string) <= set(AA_masses) and chem_string not in lib:
            input_dict['peptide'] = chem_string
        else:
            input_dict['glycans'] = [chem_string]
        return input_dict
    input_dict['peptide'] = ''.join(split_string[::2])
    input_dict['glycans'] = split_string[1::2]
    input_dict['glycosites'] = np.cumsum([len(x) for x in split_string[::2][:-1]]) - 1
    return input_dict


def get_derivatization_count(mono_type, fragment_type, sample_prep = 'permethylated'):
    """Returns the number of derivatized groups (methyls when (deutero)permethylated, acetyls when (deutero)peracetylated) a fragment keeps"""
    return mono_attributes.get(mono_type, {}).get(DEUTERATED_PREPS.get(sample_prep, sample_prep), {}).get(fragment_type, 0)


def get_derivatization_mass(mono_type, fragment_type, sample_prep):
    """Returns what derivatization changes the mass of a fragment by: its derivatized groups, less the sulfates it held when deuteroperacetylated, which leave
    such a glycan in the source (a hydroxyl that carried one stays without acetyl, the nitrogen of an N-sulfate has its acetyl)"""
    return get_derivatization_count(mono_type, fragment_type, sample_prep) * DERIVATIZATION_MASSES.get(sample_prep, 0) - (
        mono_attributes.get(mono_type, {}).get('sulfates', {}).get(fragment_type, 0) * SUBSTITUENTS['S']['mass'] if sample_prep == 'deuteroperacetylated' else 0)


def _composition_parts(composition, sample_prep):
    """The parts of a monosaccharide composition that its fragments are made of, as (composition with every sialic acid of known linkage as its residue, residues, residues and
    substituents, mass of each part); None for a composition without fragments"""
    # a sialic acid of known linkage (Neu5Ac_a2-6) is its residue, unless derivatize_carboxyls made it a residue of its own
    linked = {k: base for base, keys in SIALIC_KEYS.items() for k in keys}
    if not linked.keys().isdisjoint(composition):
        folded = {}
        for k, v in composition.items():
            folded[linked.get(k, k)] = folded.get(linked.get(k, k), 0) + v
        composition = folded
    mono_types = sorted(m for m in composition if (m in derivatization_sites['permethylated'] or m in CARBOXYL_LABELS) and composition[m] > 0)
    # a residue without fragment tables (Kdo, Hep, dHexNAc) would be missing from every fragment, the intact molecule included
    if not mono_types or any(v > 0 and m not in mono_types and m not in SUBSTITUENTS for m, v in composition.items()):
        return None
    # a substituent (S, P, Ac, ...) of a composition can sit on any residue, so a fragment can carry any number of them
    parts = mono_types + sorted(m for m in composition if m in SUBSTITUENTS and composition[m] > 0)
    deriv_mass = DERIVATIZATION_MASSES.get(sample_prep, 0)
    return composition, mono_types, parts, {m: mono_attributes[m]['mass'][m] + get_derivatization_mass(m, m, sample_prep) if m in mono_types else
                                            SUBSTITUENTS[m]['mass'] * (m != 'S' or sample_prep != 'deuteroperacetylated') + SUBSTITUENTS[m].get(sample_prep, 0) * deriv_mass for m in parts}


def _build_composition_fragments(composition, re_bonus, sample_prep = 'underivatized',
                                 disable_X_cross_rings = False, disable_A_cross_rings = None, targets = None, tolerance = 0.0):
    """Builds glycan fragment options from a monosaccharide composition\n
    | Arguments:
    | :-
    | composition (dict): monosaccharide composition, e.g., {'Hex': 5, 'HexNAc': 4, 'S': 1}
    | re_bonus (float): mass bonus for fragments retaining the reducing end (Y/Z/M)
    | sample_prep (string): underivatized/permethylated/peracetylated
    | disable_X_cross_rings (bool): whether to disable X-type cross-ring cleavages
    | disable_A_cross_rings (bool or string): A-type cross-rings of a free glycan as CandyCrumbs takes them (False or 'non_reducing': of every residue,
    |                                         carrying any part of the rest; True: none); default:None (A cross-rings of single residues, the glycan-only
    |                                         ions of a glycan on a peptide)
    | targets (array): masses (without the charge carrier) within tolerance of which the A cross-rings carrying further residues are made; default:None (all)
    | tolerance (float): see targets; default:0.0\n
    | Returns:
    | :-
    | Returns a list of (mass_without_mode, label_string, n_cleavages) tuples
    """
    deriv_mass = DERIVATIZATION_MASSES.get(sample_prep, 0)
    made_of = _composition_parts(composition, sample_prep)
    if made_of is None:
        return []
    composition, mono_types, parts, part_masses = made_of
    # a composition's sulfates sit on the amines of its HexN first, as glycowork has it (heparan sulfate), each then an N-sulfate
    n_sulfate = (SUBSTITUENTS['NS'].get(sample_prep, 0) - SUBSTITUENTS['S'].get(sample_prep, 0)) * deriv_mass
    amine = [parts.index('HexN'), parts.index('S')] if n_sulfate and {'HexN', 'S'} <= set(parts) else None
    frags, subs = [], []
    ion_adj = [(f'{ion_type} ', bond_adj, red_bon) for ion_type, (bond_adj, red_bon) in
               {'Y': (-deriv_mass, re_bonus), 'Z': (-(WATER_MASS + deriv_mass), re_bonus), 'B': (0, 0), 'C': (WATER_MASS, 0)}.items()]
    # per part and count, its mass and its piece of the label, made once (a large composition has thousands of sub-compositions); parts list the residues first,
    # and a label names its parts in alphabetical order
    counts = [int(composition[m]) for m in parts]
    n_mono = len(mono_types)
    masses_of = [[part_masses[m] * c for c in range(n + 1)] for m, n in zip(parts, counts)]
    pieces_of = [[f"{m}({c})" for c in range(n + 1)] for m, n in zip(parts, counts)]
    by_name = sorted(range(len(parts)), key = parts.__getitem__)
    full, with_subs = tuple(counts), disable_A_cross_rings in (False, 'non_reducing')
    for combo in product(*(range(n + 1) for n in counts)):
        n_monos = sum(combo[:n_mono])
        comp_str = '/'.join([pieces_of[k][combo[k]] for k in by_name if combo[k]])
        part_sum = sum([masses_of[k][c] for k, c in enumerate(combo) if c]) + (min(combo[amine[0]], combo[amine[1]]) * n_sulfate if amine else 0)
        if with_subs and any(combo):
            subs.append((combo, comp_str, part_sum - n_monos * deriv_mass))
        if not n_monos:
            continue
        # every glycosidic bond within the fragment takes one derivatizable group
        residue_sum = part_sum - (n_monos - 1) * deriv_mass
        if combo == full:
            frags.append((residue_sum + re_bonus, f'M {comp_str}', 0))
        else:
            frags.extend([(residue_sum + bond_adj + red_bon, prefix + comp_str, 1) for prefix, bond_adj, red_bon in ion_adj])
    allowed_X = X_cross_rings if not disable_X_cross_rings else set()
    carriers = []
    for mono in mono_types:
        for frag_type, frag_mass in mono_attributes[mono]['mass'].items():
            if frag_type == mono or (frag_type in A_cross_rings and disable_A_cross_rings is True):
                continue
            if frag_type in A_cross_rings or frag_type in allowed_X:
                frags.append((frag_mass + get_derivatization_mass(mono, frag_type, sample_prep), f'{frag_type} {mono}', 1))
            # The A piece of a residue keeps what sits on its kept ring atoms (the 2,4A ladder of a 4-linked chain, the 0,2A ion of a 3-linked branch
            # residue with its branch), as a structure's A ions do; a composition does not say where the rest sits, so any part of it (residues,
            # substituents) rides on a piece that keeps a hydroxyl, each glycosidic bond to the piece taking a derivatizable group. Which residue is
            # the reducing-terminal one is not known either, so 'non_reducing' keeps them all, for the caller to count only with a metal cation
            if frag_type in A_cross_rings and disable_A_cross_rings is not None and get_derivatization_count(mono, frag_type, 'peracetylated'):
                carriers.append((parts.index(mono), f'{frag_type} {mono}', frags[-1][0]))
    if carriers and subs:
        # Only those near the caller's targets (its observed masses less the global modifications it may add) are made, as a composition has far
        # more of them than glycosidic fragments
        keep = np.array([x[0] for x in subs])[:, [k for k, _, _ in carriers]].T < np.array([composition[parts[k]] for k, _, _ in carriers])[:, None]
        if targets is not None:
            masses = np.array([m for _, _, m in carriers])[:, None] + np.array([x[2] for x in subs])[None, :]
            keep &= check_masses(targets, masses.ravel(), tolerance).reshape(keep.shape) if len(targets) else False
        frags += [(carriers[i][2] + subs[j][2], f'{carriers[i][1]}/{subs[j][1]}', 1) for i, j in zip(*(x.tolist() for x in np.nonzero(keep)))]
    return frags


class _GlycanPieces:
    """Fragments of one glycan of a glycopeptide: their masses as an array, and their labels made one by one when asked for, as a composition of 50 residues has some
    100,000 sub-compositions and a spectrum needs the labels of a few. Each sub-composition (code: its place in the product of the parts' counts) comes as two ion types,
    one after the other, and the cross-rings follow them all; each fragment is one cleavage"""
    __slots__ = ('sums', 'codes', 'ions', 'parts', 'counts', 'cross', 'labels')

    def __init__(self, sums, codes, ions, parts, counts, cross):
        self.sums, self.codes, self.ions, self.parts, self.counts, self.cross, self.labels = sums, codes, ions, parts, counts, cross, {}

    def masses(self):
        """The mass of every fragment"""
        return np.concatenate([np.stack([self.sums + adjustment for _, adjustment in self.ions], axis = 1).ravel(), np.array([mass for mass, _ in self.cross], dtype = float)])

    def find_single(self, part):
        """Where the first ion type of one residue alone (Y HexNAc(1)) is among the fragments, as a list of one or none"""
        code = math.prod(n + 1 for n in self.counts[self.parts.index(part) + 1:]) if part in self.parts else 0
        return [2 * k for k in np.flatnonzero(self.codes == code).tolist()]

    def label(self, k):
        """The label of fragment k, as _build_composition_fragments writes it ('Y Hex(2)/HexNAc(2)', '02X HexNAc'), made once"""
        if k >= 2 * len(self.codes):
            return self.cross[k - 2 * len(self.codes)][1]
        if k not in self.labels:
            code, pieces = int(self.codes[k // 2]), []
            for part, n in zip(reversed(self.parts), reversed(self.counts)):
                code, count = divmod(code, n + 1)
                if count:
                    pieces.append(f'{part}({count})')
            self.labels[k] = self.ions[k % 2][0] + '/'.join(sorted(pieces, key = lambda x: x.split('(')[0]))
        return self.labels[k]


@lru_cache(maxsize = 65536)
def _n_residues(piece):
    """How many residues a glycan fragment ('Y Hex(2)/HexNAc(2)', '02X HexNAc') holds, substituents aside"""
    return sum(int(r.split('(')[1][:-1]) if '(' in r else 1 for r in piece.split(' ')[1].split('/') if r.split('(')[0] not in SUBSTITUENTS)


@lru_cache(maxsize = 1024)
def _glycan_on_peptide(composition_items, sample_prep, disable_X_cross_rings, n_site):
    """What one glycan of a glycopeptide fragments into, which depends on its composition alone, cached, as a search ranks the same compositions on spectrum after
    spectrum (on yeast, its fragments were a quarter of composition_to_fragments' time)\n
    | Arguments:
    | :-
    | composition_items (tuple): the composition's (residue, count) pairs, sorted
    | sample_prep (string): underivatized/permethylated/peracetylated
    | disable_X_cross_rings (bool): whether to disable X-type cross-ring cleavages
    | n_site (bool): whether the glycan sits on an Asn\n
    | Returns:
    | :-
    | Returns (the glycan's intact mass, None without fragments; its sub-fragments on the intact peptide or a backbone ion: Y/Z ions and, on an Asn, X cross-rings
    | of the piece holding the reducing end, which there holds a HexNAc; its glycan-only sub-fragments: B/C ions and A cross-rings), both as _GlycanPieces of the
    | fragments of _build_composition_fragments, in its order
    """
    made_of = _composition_parts(dict(composition_items), sample_prep)
    if made_of is None:
        return None, (), ()
    composition, mono_types, parts, part_masses = made_of
    deriv_mass = DERIVATIZATION_MASSES.get(sample_prep, 0)
    counts = [int(composition[m]) for m in parts]
    part_sums, n_monos = np.zeros(1), np.zeros(1, dtype = int)
    for m, n in zip(parts, counts):
        part_sums = (part_sums[:, None] + part_masses[m] * np.arange(n + 1)).ravel()
        n_monos = (n_monos[:, None] + np.arange(n + 1) * (m in mono_types)).ravel()
    # every glycosidic bond within the fragment takes one derivatizable group
    part_sums -= (n_monos - 1) * deriv_mass
    # all sub-compositions with a residue but the last, the glycan itself
    codes = np.flatnonzero(n_monos[:-1]).astype(np.int32)
    on_peptide = codes
    if n_site:
        on_peptide = codes[codes // math.prod(n + 1 for n in counts[parts.index('HexNAc') + 1:]) % (composition['HexNAc'] + 1) > 0] if 'HexNAc' in parts else codes[:0]
    cross = [(mass + get_derivatization_mass(mono, kind, sample_prep), f'{kind} {mono}', kind) for mono in mono_types
             for kind, mass in mono_attributes[mono]['mass'].items() if kind != mono]
    states = _GlycanPieces(part_sums[on_peptide], on_peptide, (('Y ', -deriv_mass), ('Z ', -(WATER_MASS + deriv_mass))), parts, counts,
                           [x[:2] for x in cross if n_site and not disable_X_cross_rings and x[2] in X_cross_rings and x[1].split(' ')[1] == 'HexNAc'])
    only = _GlycanPieces(part_sums[codes], codes, (('B ', 0), ('C ', WATER_MASS)), parts, counts, [x[:2] for x in cross if x[2] in A_cross_rings])
    return float(part_sums[-1]), states, only


def add_charge_reduced_ions(hit_dict, molecule_mass, n_glycans, charge, mass_threshold, mass_threshold_ppm = None):
    """Annotates the peaks of an electron-transfer glycopeptide spectrum that no fragment explains as the charge-reduced intact molecule or its small losses
    (CHARGE_REDUCED_LOSSES), named as the intact glycopeptide with the hydrogen atoms and losses as global modifications ('M_2+H|NH3')\n
    | Arguments:
    | :-
    | hit_dict (dict): observed m/z : CandyCrumbs annotation or None, changed in place
    | molecule_mass (float): neutral monoisotopic mass of the glycopeptide
    | n_glycans (int): number of glycans on it
    | charge (int): precursor charge
    | mass_threshold (float): tolerance in Da of the singly charged mass, as in matching
    | mass_threshold_ppm (float): relative tolerance in ppm on top of it; default:None\n
    | Returns:
    | :-
    | Returns hit_dict
    """
    charge = abs(charge)
    empty = [m for m, hit in hit_dict.items() if hit is None]
    if charge < 2 or not empty:
        return hit_dict
    # an ion of charge q that kept all charge protons carries charge - q hydrogen atoms more than the protonated intact molecule
    options = [(q, mod) for q in range(1, charge) for losses, shifts in CHARGE_REDUCED_LOSSES
               for mod in (combine_global_mods(list(losses) + ['+H'] * (charge - q + shift)) for shift in shifts)]
    zs = np.array([q for q, _ in options])
    targets = np.array([molecule_mass + PROTON_MASS + global_mod_mass(mod) for _, mod in options])
    errors = np.abs(np.array(empty)[:, None] * zs[None, :] - (zs[None, :] - 1) * PROTON_MASS - targets[None, :])
    errors[errors > (np.minimum(mass_threshold, targets * mass_threshold_ppm / 1e6) if mass_threshold_ppm is not None else mass_threshold)] = np.inf
    for observed_mass, row in zip(empty, errors):
        k = int(np.argmin(row))
        if np.isfinite(row[k]):
            hit_dict[observed_mass] = {'Theoretical fragment masses': [round(float(targets[k]), 5)], 'Fragment charges': [int(zs[k])],
                                       'Domon-Costello nomenclatures': [[['Peptide'] + ([f'M_{options[k][1]}'] if options[k][1] else [])] + [['M'] for _ in range(n_glycans)]]}
    return hit_dict


def composition_to_fragments(composition, fragment_masses, mass_threshold, max_cleavages = 3,
                             charge = -1, mass_tag = None, simplify = True, disable_global_mods = False,
                             disable_X_cross_rings = None, sample_prep = 'underivatized',
                             peptide_seq = None, glycosites = None, glycan_class = None,
                             fragmentation_method = None, max_global_mods = 1, mass_threshold_ppm = None, hydrogen_shifts = False, metal_cations = True,
                             n_term_modification = None, disable_A_cross_rings = False, fragment_charges = None, alternatives = 0):
    """Calculates all possible fragment masses from a monosaccharide composition, optionally on a peptide\n
    | Arguments:
    | :-
    | composition (dict or list): monosaccharide composition(s); a single dict or list of dicts for multi-glycan glycopeptides
    | fragment_masses (list): observed masses to annotate
    | mass_threshold (float): maximum tolerated mass difference for fragment matching
    | max_cleavages (int): maximum number of allowed concurrent fragmentations per mass; default:3
    | charge (int): charge state of the precursor ion; default:-1
    | mass_tag (float): mass of the glycan label or reducing end modification; default:2*H (free glycan) or 0 (glycopeptide)
    | simplify (bool): whether to condense fragment options to the most likely; default:True
    | disable_global_mods (bool): whether to disable global modifications; default:False
    | disable_X_cross_rings (bool): whether to disable X-type cross-ring cleavages; default:None (disabled in positive mode)
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated
    | peptide_seq (string): amino acid sequence; when provided, generates glycopeptide fragments; default:None
    | glycosites (list): 0-indexed peptide positions for each glycan; inferred from sequence if None; default:None
    | glycan_class (string): 'N' or 'O', to infer glycosites; default:None (both)
    | fragmentation_method (string or set): 'CID'/'HCD'/'ETD'/'ECD'/'EThcD'/'ETciD', or a set of peptide ion types; default:None (all)
    | max_global_mods (int): how many global modifications (metal cations on a free glycan's fragment included) may co-occur on one fragment; default:1
    | mass_threshold_ppm (float): relative tolerance in ppm, applied on top of mass_threshold; default:None
    | hydrogen_shifts (bool): whether free-glycan fragments also come one or two hydrogen atoms off their mass (radical activation); default:False
    | metal_cations (bool or set): whether fragments can carry metal cations (positive mode; True: Na+ and K+), which those of a (de)protonated precursor
    |                              cannot, or the ones they can carry (e.g., {'+Li'} for a lithiated precursor); default:True
    | n_term_modification (string or float): a modification of the peptide's N-terminal amine, by Unimod name (e.g., 'Carbamidomethyl', 'Acetyl') or mass, which every
    |                                        N-terminal ion and the intact peptide carry; default:None
    | disable_A_cross_rings (bool or string): for a free glycan, whether to strip out any A-type cross-rings, or 'non_reducing' to keep them only with a
    |                                         metal cation (the A_R ions of CandyCrumbs, as a composition does not tell the reducing-terminal residue's
    |                                         pieces from the others); a glycan on a peptide keeps its glycan-only A cross-rings of single residues; default:False
    | fragment_charges (dict): observed mass : the charge its isotope spacing shows, to which that mass's fragments are then held; default:None
    | alternatives (int): with simplify, how many other fragments of each mass to list after the one picked; default:0\n
    | Returns:
    | :-
    | Returns a dict keyed by observed mass, each pointing to an annotation dict or None
    """
    if disable_X_cross_rings is None:
        disable_X_cross_rings = charge > 0
    is_glycopeptide = peptide_seq is not None
    if mass_tag is None:
        mass_tag = 0 if is_glycopeptide else 2 * HYDROGEN_MASS
    mode_mass = -PROTON_MASS if charge < 0 else PROTON_MASS
    modifier = np.sign(charge)
    # fragments that only count with a metal cation (the A_R ions of 'non_reducing'), made by the global modifications below
    frag_dict, metal_only = {}, {}
    all_comps = ([composition] if isinstance(composition, dict) else list(composition)) if is_glycopeptide else [composition]
    window_masses = extend_masses(fragment_masses, charge)
    # Global modifications (shared), set up first, as a glycopeptide's backbone fragments are only made near an observed mass, also after one of them
    if not disable_global_mods:
        charge_exclude = {-1: ['+Na', '+K', '+Li'], 1: ['+Acetate']}
        excluded = set(charge_exclude.get(np.sign(charge), [])) | (METAL_GLOBAL_MODS - (DEFAULT_METAL_CATIONS if metal_cations is True else set(metal_cations or ())))
        if not is_glycopeptide:
            excluded.add('NH3')
        global_mods_dict = {k: v for k, v in mono_attributes['Global']['mass'].items()
                            if k not in ('CO2', 'NMe3', 'SO4', 'PO4', 'CH3SOH', *HYDROGEN_ATOMS) and k not in excluded and (k not in METHANOL_LOSSES.values() or k == METHANOL_LOSSES.get(sample_prep))}
        if max_global_mods > 1:
            repeatable = [x for x in global_mods_dict if x in REPEATABLE_GLOBAL_MODS or (x in METAL_GLOBAL_MODS and not is_glycopeptide)]
            for n in range(2, max_global_mods + 1):
                for combo in combinations_with_replacement(repeatable, n):
                    global_mods_dict[combine_global_mods(combo)] = sum(global_mods_dict[x] for x in combo)
        if sample_prep == 'deuteroperacetylated':
            # as in get_initial_global_mods: one acetic acid-d3 less per uronic acid that closed a lactone, a further metal cation per one that closed none
            acids = max(comp.get('HexA', 0) for comp in all_comps)
            for c in [None] + [x for x in global_mods_dict if x in METAL_GLOBAL_MODS]:
                for salts in range(acids + 1 if c else 1):
                    for n in range(acids - salts + 1):
                        if c or n:
                            global_mods_dict.setdefault(combine_global_mods([c] * (1 + salts) * (c is not None) + ['C2HD3O2'] * n), (global_mods_dict[c] * (1 + salts) if c else 0) + n * global_mods_dict['C2HD3O2'])
        # per residue, as the joined labels of {'Hex': 2, 'Ac': 1} contain HexA; a sialic acid of known linkage (Neu5Ac_a2-6) too
        if any(m.split('_')[0] in ['Neu5Ac', 'Neu5Gc', 'Neu5Az', 'Neu5Gly', 'GlcA', 'HexA', 'Kdn'] for comp in all_comps for m in comp):
            global_mods_dict['CO2'] = mono_attributes['Global']['mass']['CO2']
        if any('S' in comp for comp in all_comps) and sample_prep != 'deuteroperacetylated':
            global_mods_dict['SO4'] = mono_attributes['Global']['mass']['SO4']
        if any(m == 'P' or m.endswith('P') for comp in all_comps for m in comp):
            global_mods_dict['PO4'] = mono_attributes['Global']['mass']['PO4']
        if any('PCho' in comp for comp in all_comps):
            global_mods_dict['NMe3'] = mono_attributes['Global']['mass']['NMe3']
        # a Met sulfoxide loses methanesulfenic acid on collisional activation, not on electron transfer or capture alone
        if is_glycopeptide and 'm' in peptide_seq and fragmentation_method not in ('ETD', 'ECD'):
            global_mods_dict['CH3SOH'] = mono_attributes['Global']['mass']['CH3SOH']
    if is_glycopeptide:
        compositions = all_comps
        if glycosites is None or not len(glycosites):
            glycosites = infer_glycosites(peptide_seq, glycan_class)[:len(compositions)]
        glycosites = list(glycosites)
        if len(glycosites) != len(compositions):
            raise ValueError(
                f"Could not assign {len(compositions)} glycan composition(s) to {len(glycosites)} glycosylation site(s) on {peptide_seq}; pass 'glycosites' explicitly")
        if any(not 0 <= gs < len(peptide_seq) for gs in glycosites):
            raise ValueError(f"Glycosite index out of range for peptide of length {len(peptide_seq)}: {glycosites}")
        n_glycans = len(compositions)
        # Glycan fragment options per glycan (re_bonus=0: reducing end bonded to peptide)
        glycan_parts = [_glycan_on_peptide(tuple(sorted(comp.items())), sample_prep, disable_X_cross_rings, peptide_seq[gs] == 'N') for comp, gs in zip(compositions, glycosites)]
        # as for a structure, a glycan without fragments (a residue without fragment tables) leaves nothing to annotate
        if any(total is None for total, _, _ in glycan_parts):
            return dict.fromkeys(fragment_masses)
        glycan_totals = [total for total, _, _ in glycan_parts]
        total_glycan = sum(glycan_totals)
        # Peptide masses; a residue without one (a letter no token names, a modification in brackets) would leave every ion holding it that much light
        if unknown := sorted(set(peptide_seq) - AA_masses.keys()):
            raise ValueError(f"No residue mass for {unknown} in {peptide_seq}; write modified residues as CandyCrunch's tokens (TOKEN_MODIFICATIONS), e.g., 'c' for Carbamidomethyl Cys")
        pep_res = [fragment_residue_mass(aa) for aa in peptide_seq]
        # what the precursor carries beyond its fragments: the side chains collisional activation strips (LABILE_SIDE_CHAINS)
        labile = sum(LABILE_SIDE_CHAINS.get(aa, 0.0) for aa in peptide_seq)
        # an N-terminal modification (e.g., the carbamidomethylated amine of an over-alkylated peptide) rides on the first residue, so every N-terminal ion and the intact
        # peptide carry it and no C-terminal ion does
        if n_term_modification is not None:
            pep_res[0] += peptide_modification_mass(n_term_modification)
        n_aa = len(pep_res)
        full_pep = sum(pep_res) + WATER_MASS
        # ion i holds i residues: an N-terminal one is cleavage i of the ladder, a C-terminal one cleavage n_aa - i
        ladder = backbone_ions(pep_res)
        allowed_ion_types = PEPTIDE_ION_TYPES[fragmentation_method] if isinstance(fragmentation_method, (str, type(None))) else set(fragmentation_method)
        pep_ions = [('b', lambda i: ladder['b'][i - 1], 'n'),
                    ('a', lambda i: ladder['b'][i - 1] - 27.994915, 'n'),
                    ('c', lambda i: ladder['c'][i - 1], 'n'),
                    ('y', lambda i: ladder['y'][n_aa - i - 1], 'c'),
                    ('z', lambda i: ladder['z'][n_aa - i - 1], 'c'),
                    ('c-1', lambda i: ladder['c'][i - 1] - HYDROGEN_MASS, 'n'),
                    ('z+1', lambda i: ladder['y'][n_aa - i - 1] - 17.026549 + 2 * HYDROGEN_MASS, 'c'),
                    ('w', lambda i: ladder['z'][n_aa - i - 1] - W_SIDE_CHAIN_LOSSES[peptide_seq[n_aa - i]]
                     if peptide_seq[n_aa - i] in W_SIDE_CHAIN_LOSSES else None, 'c')]
        pep_ions = [x for x in pep_ions if x[0] in allowed_ion_types]
        # a1/b1 require N-terminal acylation and are not formed by ordinary peptides
        first_i = {'a': 2, 'b': 2}

        def add(mass, label, nc):
            frag_dict.setdefault(round(mass, 5), []).append((label, nc))

        # Full molecule, the precursor itself, with every side chain
        add(full_pep + labile + total_glycan + mode_mass, [['Peptide']] + [['M'] for _ in range(n_glycans)], 0)
        # Per-glycan states: intact, fully cleaved off, or sub-fragmented; a glycan still on the peptide keeps its reducing end, so
        # only Y/Z ions and X cross-rings of the reducing-end residue qualify (B/C/A ones put, e.g., '35A Hex' on a peptide at the mass of
        # y8 + HexNAc). On an N-site that residue is HexNAc, so the piece has to contain one ('02X Hex' and 'Y Hex(2)/dHex(1)' were
        # options on EEQYNSTYR), while O-sites also carry Man, Fuc, Glc, or Xyl. X cross-rings only on an N-site: the peptide + 0,2X/0,4X HexNAc of
        # N-glycopeptides were real, X cross-rings on O-glycopeptides as frequent as in the same spectra shifted out of tolerance
        glycan_options = [[(['M'], glycan_totals[g_idx], 0), ([f'loss of glycan {g_idx + 1}'], 0.0, 1)] for g_idx in range(n_glycans)]
        # A backbone ion keeps each glycan on its side whole, loses it, or keeps the core HexNAc of an N-glycan (y + HexNAc in HCD): in spectra of
        # identified glycopeptides, backbone ions with any other part of a glycan were annotated no more often than in the same spectra shifted out of
        # tolerance, while the intact peptide's Y/Z and X ions were real
        glycan_masses = [states.masses() for _, states, _ in glycan_parts]
        backbone_options = [opts + [([states.label(k)], float(masses[k]), 1) for k in (states.find_single('HexNAc') if peptide_seq[gs] == 'N' else [])]
                            for opts, masses, (_, states, _), gs in zip(glycan_options, glycan_masses, glycan_parts, glycosites)]
        # Fragments far from every observed mass, as it is or less a global modification, can match none (a superset of what matching and the global modifications
        # use; the margin covers the 5-decimal rounding): of the intact peptide's glycan states and the glycan-only ions only those near one are made, as of the backbone ions
        near = (np.asarray(window_masses, dtype = float)[:, None] - np.array([0.0] + ([global_mod_mass(g, mode_mass = mode_mass) for g in global_mods_dict]
                                                                                       if not disable_global_mods else []))[None, :]).ravel()
        heaviest = max([0.0] + ([global_mod_mass(g, mode_mass = mode_mass) for g in global_mods_dict] if not disable_global_mods else []))

        def reach(masses):
            """How far from an observed mass each fragment can lie and still match it, as it is or after a global modification"""
            return (mass_threshold if mass_threshold_ppm is None else np.minimum(mass_threshold, (masses + heaviest) * mass_threshold_ppm / 1e6)) + 2e-4

        # Intact peptide with any combination of glycan states
        if n_glycans == 1 and len(near):
            # the glycan lost whole, then its sub-fragments, one cleavage each
            opt_masses = np.concatenate([[0.0], glycan_masses[0]])
            for k in np.flatnonzero(check_masses(near, full_pep + opt_masses + mode_mass, reach(full_pep + opt_masses + mode_mass))).tolist() if max_cleavages > 0 else []:
                add(full_pep + float(opt_masses[k]) + mode_mass, [['Peptide'], [glycan_parts[0][1].label(k - 1) if k else 'loss of glycan 1']], 1)
        else:
            for combo in product(*(opts + [([states.label(k)], mass, 1) for k, mass in enumerate(masses.tolist())]
                                   for opts, masses, (_, states, _) in zip(glycan_options, glycan_masses, glycan_parts))):
                nc = sum(c[2] for c in combo)
                if not 0 < nc <= max_cleavages:
                    continue
                add(full_pep + sum(c[1] for c in combo) + mode_mass, [['Peptide']] + [list(c[0]) for c in combo], nc)
        # Peptide backbone fragments; glycans outside the fragment are lost without costing a cleavage. They are most of the fragments (each backbone
        # ion with each glycan state), and few come near an observed mass, so with one glycan the masses are summed in numpy and only those near an
        # observed mass, as they are or after a global modification, are made (with a margin, a superset of what matching and the global modifications use)
        offsets = [0.0] + ([global_mod_mass(g, mode_mass = mode_mass) for g in global_mods_dict if g in GLYCOPEPTIDE_GLOBAL_MODS['backbone']] if not disable_global_mods else [])
        targets = (np.asarray(window_masses, dtype = float)[:, None] - np.array(offsets)[None, :]).ravel()
        opt_masses = np.array([c[1] for c in backbone_options[0]], dtype = float)
        opt_cleavages = np.array([c[2] for c in backbone_options[0]])
        for ion_name, mass_fn, terminus in pep_ions:
            ions = [(i, pmass) for i in range(first_i.get(ion_name, 1), n_aa) for pmass in [mass_fn(i)] if pmass is not None]
            # with one glycan, the ions of the ladder that hold it are checked against the observed masses at once
            held = [k for k, (i, _) in enumerate(ions) if (glycosites[0] < i if terminus == 'n' else glycosites[0] >= n_aa - i)] if n_glycans == 1 and len(targets) else []
            near_ions = {}
            if held:
                keys = np.round(np.array([ions[k][1] for k in held])[:, None] + opt_masses[None, :] + mode_mass, 5)
                kept = (opt_cleavages < max_cleavages)[None, :] & check_masses(targets, keys.ravel(), reach(keys.ravel())).reshape(keys.shape)
                near_ions = {k: (row_keys, row_kept) for k, row_keys, row_kept in zip(held, keys, kept)}
            for n_ion, (i, pmass) in enumerate(ions):
                plabel = f'{ion_name}_{i}'
                if n_ion in near_ions:
                    keys, kept = near_ions[n_ion]
                    for k in np.flatnonzero(kept):
                        frag_dict.setdefault(keys[k], []).append(([[plabel], list(backbone_options[0][k][0])], 1 + int(opt_cleavages[k])))
                    continue
                opts = [backbone_options[j] if (gs < i if terminus == 'n' else gs >= n_aa - i)
                        else [([f'loss of glycan {j + 1}'], 0.0, 0)] for j, gs in enumerate(glycosites)]
                for combo in product(*opts):
                    nc = 1 + sum(c[2] for c in combo)
                    if nc > max_cleavages:
                        continue
                    add(pmass + sum(c[1] for c in combo) + mode_mass, [[plabel]] + [list(c[0]) for c in combo], nc)
        # Glycan-only (no peptide): oxonium / B-type ions
        for g_idx in range(n_glycans):
            # Full glycan B-ion (single cleavage: glycan detaches from peptide)
            comp = compositions[g_idx]
            comp_str = '/'.join(f"{m}({c})" for m, c in sorted(comp.items()))
            glyc = [[f'loss of glycan {j + 1}'] for j in range(n_glycans)]
            glyc[g_idx] = [f'B {comp_str}']
            add(glycan_totals[g_idx] + mode_mass, [['No Peptide']] + glyc, 1)
            # Sub-composition glycan-only fragments, which lack the reducing end and so are B/C ions or A cross-rings
            only = glycan_parts[g_idx][2]
            only_masses = only.masses()
            for k in np.flatnonzero(check_masses(near, only_masses + mode_mass, reach(only_masses + mode_mass))).tolist() if len(near) else range(len(only_masses)):
                glyc = [[f'loss of glycan {j + 1}'] for j in range(n_glycans)]
                glyc[g_idx] = [only.label(k)]
                add(float(only_masses[k]) + mode_mass, [['No Peptide']] + glyc, 1)
            # the HexNAc oxonium ions 138.055 and 126.055 (their ratio to 144.065 tells GlcNAc from GalNAc) lose more than max_global_mods combines
            if 'HexNAc' in comp and charge > 0 and sample_prep == 'underivatized':
                glyc = [[f'loss of glycan {j + 1}'] for j in range(n_glycans)]
                glyc[g_idx] = ['B HexNAc(1)']
                for loss in ('CH2O|2H2O', 'C2H4O2|H2O'):
                    add(mono_attributes['HexNAc']['mass']['HexNAc'] + global_mod_mass(loss) + mode_mass, [['No Peptide', f'M_{loss}']] + glyc, 2)
    else:
        # Pure composition (existing behavior)
        # a derivatized reducing end carries one more group, and an alditol (mass_tag of 2 H) one more again
        re_bonus = WATER_MASS + mass_tag + DERIVATIZATION_MASSES.get(sample_prep, 0) * (1 + (abs(mass_tag - 2 * HYDROGEN_MASS) < 0.01))
        # the masses an A cross-ring has to come near: an observed mass at any charge, as it is or less a global modification, either also with a hydrogen
        # shift (a superset of what the global modifications and matching use; the margin covers the 5-decimal rounding)
        offsets = [0.0] + ([global_mod_mass(g, mode_mass) for g in global_mods_dict] if not disable_global_mods else [])
        offsets += [o + global_mod_mass(s) for o in offsets for s in HYDROGEN_SHIFTS] if hydrogen_shifts else []
        # Within a flat window of 0.1 Da or more (ion traps) the A pieces carrying further residues are left out, as chance_filter leaves out chance kinds
        # there: with any part of the rest on any residue's piece they lie about every Da, and of the 10 most intense fragments of m/z-shifted decoys of
        # ion-trap spectra they explained 2.9 instead of 1.3 (true spectra 7.2 instead of 5.6); at accurate tolerances decoys stay near none
        glycan_frags = _build_composition_fragments(composition, re_bonus, sample_prep, disable_X_cross_rings,
                                                    disable_A_cross_rings = disable_A_cross_rings if disable_A_cross_rings is True or mass_threshold < 0.1 else None,
                                                    targets = (np.asarray(window_masses, dtype = float)[:, None] - mode_mass - np.array(offsets)[None, :]).ravel(),
                                                    tolerance = mass_threshold + 2e-4)
        if not glycan_frags:
            return dict.fromkeys(fragment_masses)
        for gm, gl, gc in glycan_frags:
            (metal_only if disable_A_cross_rings == 'non_reducing' and gl.split(' ')[0] in A_cross_rings else frag_dict).setdefault(round(gm + mode_mass, 5), []).append(([gl], gc))
        # A HexNAc oxonium ion (204 in positive mode) loses water, C2H4O2 and CH2O from its ring (186, 168, 144, 138, 126), ions that dominate collisional
        # spectra of small protonated N-glycans as of glycopeptides; those with more losses than max_global_mods combines are fragments of their own, as on
        # a peptide, and all of them are without global modifications
        if composition.get('HexNAc') and charge > 0 and sample_prep == 'underivatized':
            for loss in ('H2O', '2H2O', 'C2H4O2', 'C2H4O2|H2O', 'CH2O|2H2O'):
                if disable_global_mods or loss not in global_mods_dict:
                    frag_dict.setdefault(round(mono_attributes['HexNAc']['mass']['HexNAc'] + global_mod_mass(loss) + mode_mass, 5), []).append((['B HexNAc(1)', f'M_{loss}'], 2))
    if not disable_global_mods:
        # snapshot the label lists, else a variant landing on an existing mass is modified again by later global mods
        base_entries = [(base_mass, list(entries), False) for base_mass, entries in frag_dict.items()] + [(base_mass, entries, True) for base_mass, entries in metal_only.items()]
        base_masses = np.array([base_mass for base_mass, *_ in base_entries])
        # every metal cation of a combination (2+Na) takes a charge carrier's place
        adj_masses = [global_mod_mass(gmod, mode_mass) for gmod in global_mods_dict]
        # only variants that can match an observed mass are materialized; the margin covers the 5-decimal rounding
        in_window = check_masses(window_masses, np.add.outer(adj_masses, base_masses), mass_threshold + 1e-4) if len(window_masses) else np.zeros((len(adj_masses), 0), dtype = bool)
        for gmod, adj_mass, near_observed in zip(global_mods_dict, adj_masses, in_window):
            for j in np.flatnonzero(near_observed).tolist():
                base_mass, entries, needs_metal = base_entries[j]
                if needs_metal and METAL_GLOBAL_MODS.isdisjoint(parse_global_mod(gmod)):
                    continue
                for label, nc in entries:
                    if is_glycopeptide and gmod not in GLYCOPEPTIDE_GLOBAL_MODS.get(label[0][0], GLYCOPEPTIDE_GLOBAL_MODS['backbone']):
                        continue
                    if gmod == 'CH3SOH' and label[0][0] != 'Peptide':
                        # methanesulfenic acid leaves from a Met sulfoxide, so a backbone ion (b_i: the first i residues, y_i: the last i) loses it only if it keeps one
                        ion, _, size = label[0][0].rpartition('_')
                        if not size.isdigit() or not any(k < int(size) if ion in ('a', 'b', 'c', 'c-1') else k >= len(peptide_seq) - int(size)
                                                         for k, aa in enumerate(peptide_seq) if aa == 'm'):
                            continue
                    if gmod in ('CO2', 'NMe3', 'SO4', 'PO4'):
                        # as update_global_mods does for structures, a residue's own loss needs that residue on the fragment: in the glycans an ion keeps
                        # whole ('M' on a peptide) or in part ('B Hex(1)/Neu5Ac(1)', '02A Neu5Ac'), not in those it lost
                        residues = {r.split('(')[0].split('_')[0] for i, (piece, *_) in enumerate(label[1:] if is_glycopeptide else [label])
                                    if not piece.startswith('loss of') for r in (all_comps[i] if piece == 'M' else piece.split(' ')[1].split('/'))}
                        if not (residues & {'Neu5Ac', 'Neu5Gc', 'Neu5Az', 'Neu5Gly', 'GlcA', 'HexA', 'Kdn'} if gmod == 'CO2' else 'S' in residues if gmod == 'SO4' else
                                'PCho' in residues if gmod == 'NMe3' else any(r == 'P' or r.endswith('P') for r in residues)):
                            continue
                    if nc + 1 <= max_cleavages:
                        if is_glycopeptide:
                            new_label = [sub[:] for sub in label]
                            new_label[0] = new_label[0] + [f'M_{gmod}']
                        else:
                            new_label = label + [f'M_{gmod}']
                        frag_dict.setdefault(round(base_mass + adj_mass, 5), []).append((new_label, nc + 1))
    if hydrogen_shifts and not is_glycopeptide:
        # every fragment, also one with a global modification, can be one or two hydrogen atoms off, which costs no cleavage
        base_entries = [(base_mass, list(entries)) for base_mass, entries in frag_dict.items()]
        base_masses = np.array([base_mass for base_mass, _ in base_entries])
        for shift in HYDROGEN_SHIFTS:
            in_window = check_masses(window_masses, base_masses + global_mod_mass(shift), mass_threshold + 1e-4) if len(window_masses) else []
            for j in np.flatnonzero(in_window):
                base_mass, entries = base_entries[j]
                for label, nc in entries:
                    mods = [parse_global_mod(x[2:]) for x in label if x.startswith('M_')]
                    new_label = [x for x in label if not x.startswith('M_')] + [f"M_{combine_global_mods((mods[0] if mods else []) + parse_global_mod(shift))}"]
                    frag_dict.setdefault(round(base_mass + global_mod_mass(shift), 5), []).append((new_label, nc))
    # an ion without a residue (HSO4-, a label's reporter ion) matches as itself, singly charged, ahead of any fragment
    small = small_ions(composition, charge, mass_tag) if not is_glycopeptide and not disable_global_mods else {}
    # Matching (shared), the fragments within mass_threshold of each observed mass at each charge found for all at once
    sorted_frag_keys = sorted(frag_dict.keys())
    zs = np.arange(1, abs(charge) + 1)
    charged_masses = np.asarray(fragment_masses, dtype = float)[:, None] * zs - (zs - 1) * PROTON_MASS * modifier
    windows = np.searchsorted(sorted_frag_keys, charged_masses - mass_threshold), np.searchsorted(sorted_frag_keys, charged_masses + mass_threshold, side = 'right')
    hit_dict = {}
    for observed_mass, *at_charges in zip(fragment_masses, charged_masses.tolist(), *(w.tolist() for w in windows)):
        matches = []
        seen = (fragment_charges or {}).get(observed_mass)
        for z, charged_mass, lo, hi in zip(range(1, abs(charge) + 1), *at_charges):
            if seen not in (None, z):
                continue
            for frag_mass in sorted_frag_keys[lo:hi]:
                if mass_threshold_ppm is not None and abs(charged_mass - frag_mass) > frag_mass * mass_threshold_ppm / 1e6:
                    continue
                for label, nc in frag_dict[frag_mass]:
                    if nc > max_cleavages:
                        continue
                    # as in match_fragment_properties, metal cations beyond the charge each neutralize an acidic group of the fragment
                    if not is_glycopeptide and (metals := sum(x in METAL_GLOBAL_MODS for t in label if t.startswith('M_') for x in parse_global_mod(t[2:]))) > z and \
                            metals - z > sum((int(r.split('(')[1][:-1]) if '(' in r else 1) * acidic_groups(r.split('(')[0]) for r in label[0].split(' ')[1].split('/')):
                        continue
                    if z > 1:
                        # capped as max_fragment_charge caps a structure fragment: one charge per glycan residue of a glycan-only ion; on a peptide one at the
                        # N-terminus and each basic residue, plus one for glycan on a backbone fragment, or one per four glycan residues on the intact peptide
                        n_glycan = sum(sum(v for k, v in all_comps[i].items() if k not in SUBSTITUENTS) if piece == 'M' else _n_residues(piece)
                                       for i, (piece, *_) in enumerate(label[1:] if is_glycopeptide else [label]) if not piece.startswith('loss of'))
                        backbone = label[0][0] if is_glycopeptide else 'No Peptide'
                        if backbone == 'No Peptide':
                            # glycan-only ions of a glycopeptide were annotated at 2+ and above no more often than by chance
                            z_max = 1 if is_glycopeptide else n_glycan
                        else:
                            ion, _, pos = backbone.partition('_')
                            pep_part = peptide_seq if backbone == 'Peptide' else peptide_seq[:int(pos)] if ion in N_TERM_IONS else peptide_seq[n_aa - int(pos):]
                            z_max = 1 + sum(aa in BASIC_RESIDUES for aa in pep_part) + (math.ceil(n_glycan / 4) if backbone == 'Peptide' else min(n_glycan, 1))
                        if z > z_max:
                            continue
                    matches.append((frag_mass, label, modifier * z, abs(charged_mass - frag_mass), nc))
        small_hits = [(m, [t], modifier, abs(observed_mass - m), 1) for t, m in small.items() if abs(observed_mass - m) <= mass_threshold and (
            mass_threshold_ppm is None or abs(observed_mass - m) <= m * mass_threshold_ppm / 1e6)]
        if matches or small_hits:
            # equal-cleavage glycopeptide options are often isobaric (a5 plus a 1,5X HexNAc is b5 that lost its glycan), so, as in the
            # structure path, the fragmentation prior of the ion types ranks them before the mass error does; a composition fragment
            # ('Y HexNAc(1)', '02X HexNAc') is scored as its cleavage type, an X cross-ring on the peptide being on the reducing-end residue. A free
            # glycan's cross-ring ranks after a glycosidic fragment of as many cleavages, as their priors rank them for a structure: a composition's A
            # pieces of any residue with any part of the rest lie within a wide window of most glycosidic ions
            matches.sort(key = lambda x: (x[4], -_gp_label_prior(tuple(map(tuple, x[1])), charge), x[3])
                         if is_glycopeptide else (x[4], x[1][0][:2].isdigit(), x[3]))
            matches = small_hits + matches
            matches = matches[:1 + alternatives] if simplify else matches[:5]
            hit_dict[observed_mass] = {
                'Theoretical fragment masses': [float(m[0]) for m in matches],
                'Domon-Costello nomenclatures': [m[1] for m in matches],
                'Fragment charges': [int(m[2]) for m in matches],
            }
        else:
            hit_dict[observed_mass] = None
    if is_glycopeptide and isinstance(fragmentation_method, str) and fragmentation_method in CHARGE_REDUCING_METHODS:
        add_charge_reduced_ions(hit_dict, full_pep + labile + total_glycan, n_glycans, charge, mass_threshold, mass_threshold_ppm = mass_threshold_ppm)
    return hit_dict


@rescue_glycans
def chance_fragment(name):
    # Fragment kinds that m/z-shifted decoy spectra match as often as real ones at a wide (ion-trap) tolerance: a cross-ring together with any other
    # cleavage or neutral loss, three or more glycosidic cleavages, a neutral loss on two glycosidic cleavages
    glyco = sum(t[:2] in ('B_', 'C_', 'Y_', 'Z_') for t in name)
    cross = sum(len(t) > 3 and t[:2].isdigit() and t[2] in 'AX' for t in name)
    mods = sum(t.startswith('M_') for t in name)
    return bool(cross and (glyco or mods or cross > 1)) or glyco > 2 or bool(mods and glyco > 1)


# Whether the positive-mode A cross-ring warning was shown: Python's own once-per-location registry is reset whenever a library changes the warning filters
_WARNED_A_CROSS_RINGS = False


def CandyCrumbs(input_string, fragment_masses, mass_threshold = None,
                max_cleavages = 3, simplify = True, charge = -1, mass_tag = None,
                iupac = False, intensities = None, disable_global_mods = False, disable_X_cross_rings = None, chance_filter = None,
                disable_A_cross_rings = None, sample_prep = 'underivatized', prior_weight = 1.0, glycan_class = None,
                fragmentation_method = None, allow_internal_peptide_fragments = False, mass_threshold_ppm = None,
                max_global_mods = None, ms3_precursor = None, sialic_derivatization = None, metal_cations = True, n_term_modification = None,
                fragment_charges = None, alternatives = 0):
    """Basic wrapper for the annotation of observed masses with correct nomenclature given a glycan\n
    | Arguments:
    | :-
    | input_string (string or dict): glycan in IUPAC-condensed format, composition as dict/string, or glycopeptide as 'PEPT*glycan*IDE' or a dict with 'peptide', 'glycans', 'glycosites'
    | fragment_masses (list): all masses which are to be annotated with a fragment name
    | mass_threshold (float): the maximum tolerated mass difference around each observed mass at which to include fragments; default:None (0.5 Da, or 10 ppm for glycopeptides)
    | max_cleavages (int): maximum number of allowed concurrent fragmentations per mass; default:3
    | simplify (bool): whether to try condensing fragment options to the most likely option; default:True
    | charge (int): the charge state of the precursor ion (singly-charged, doubly-charged); default:-1
    | mass_tag (float): mass of the glycan label or reducing end modification; default:None (alditol, 2 H; none for glycopeptide compositions)
    | iupac (bool): whether to add the fragment sequence in IUPAC-condensed nomenclature to the annotations; default:False
    | intensities (list): intensities of fragment_masses; with simplify, the most intense peaks are assigned first; default:None
    | disable_global_mods (bool): whether to disable global modifications (neutral losses, adducts) and the ions without a residue (HSO4-, SO3-, H2PO4-,
    |                             PO3- of sulfates and phosphates in negative mode, the reporter ions of a 2AA/2AB/procainamide/RFMS label in positive mode); default:False
    | disable_X_cross_rings (bool): whether to strip out any X-type cross-rings, the open-chain ions of a labeled reducing end (CHAIN_IONS) included;
    |                               default:None (kept)
    | chance_filter (bool): whether to leave out the fragment kinds that match m/z-shifted decoy spectra as often as real ones at a wide tolerance (a
    |                       cross-ring with any other cleavage or neutral loss, three or more glycosidic cleavages, a neutral loss on two of them);
    |                       default:None (on for the fragment simplify picks, for free-glycan structures at a flat window of 0.1 Da or more, outside
    |                       MS3; the full option lists of simplify = False, which the pipeline scores, keep every kind)
    | disable_A_cross_rings (bool or string): whether to strip out any A-type cross-rings, or 'non_reducing' for all but the A_R ions (cross-rings of the
    |                                         reducing-terminal residue) of fragments with a metal cation; default:None ('non_reducing' in positive mode for
    |                                         unreduced glycans (mass_tag 0), stripped for other positive-mode glycans)
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated
    | prior_weight (float): weighting of prior-informed scoring in simplify=True
    | glycan_class (string): "N" or "O" if relevant (only used to assign candidate sites in glycopeptides, nowhere else)
    | fragmentation_method (string): 'CID'/'HCD'/'ETD'/'ECD'/'EThcD'/'ETciD'/'EED'/'EDD'/'NETD'/'UVPD'; restricts peptide backbone ion types (not for
    |                                EED/EDD/NETD/UVPD; c-1 and z+1 only with ETD/ECD/EThcD/ETciD), and the radical methods (all but CID/HCD) give free-glycan
    |                                fragments that are one (odd-electron, M_+H) or two hydrogen atoms (M_2-H) off, at no cleavage but half (a quarter) of their
    |                                fragmentation prior; default:None (all but c-1 and z+1)
    | allow_internal_peptide_fragments (bool): whether to allow peptide fragments cleaved at both termini; default:False
    | mass_threshold_ppm (float): relative tolerance in ppm, applied on top of mass_threshold; default:None
    | max_global_mods (int): how many global modifications may co-occur on one fragment; 2 captures the
    |                        sequential water losses of the oxonium series, and a free glycan's fragments with two metal cations
    |                        ([F+2Na-H]+ of a sialic acid salt, [F+2Na]2+). Counts as one cleavage either way;
    |                        default:None (2 for glycopeptides, 1 for free glycans)
    | ms3_precursor (float): m/z of the MS2 fragment that was isolated for an MS3 spectrum whose peaks are fragment_masses; these are then only
    |                        annotated as fragments of what that MS2 fragment can be in this glycan (within max_cleavages), with up to
    |                        max_cleavages cleavages that fragment does not have (at most one X cross-ring), and all are None if it cannot be any
    |                        fragment of it; glycan structures only; default:None
    | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization of an underivatized sample (or of one permethylated after it), 'EE', 'EEA', 'ME', 'DMA', 'SALSA', 'GQ', 'GQ-d5', or a
    |                        pair of glycowork SIALIC_PRODUCTS for a2-6 and a2-3/8/9 sialic acids; every sialic acid then needs its linkage (a2-6 or a2-3/8/9 in a
    |                        structure, E/L in a composition), and fragments keeping its C1 carry the product; default:None
    | metal_cations (bool or set): whether fragments can carry metal cations (positive mode; True: Na+ and K+), which those of a (de)protonated precursor
    |                              cannot, or the ones they can carry (e.g., {'+Li'} for a lithiated precursor); default:True
    | n_term_modification (string or float): a modification of a glycopeptide's N-terminal amine, by Unimod name (e.g., 'Carbamidomethyl' of an over-alkylated
    |                                        peptide) or mass, which every N-terminal ion and the intact peptide carry; glycopeptides with glycan compositions;
    |                                        default:None
    | fragment_charges (dict): observed mass : the charge its isotope spacing shows (e.g., from deisotope_ms2's return_charges), to which that mass's
    |                          fragments are then held; default:None (any charge up to the precursor's)
    | alternatives (int): with simplify, how many of the other fragments within tolerance of each mass to list after the one picked, most likely first
    |                     (fewest cleavages, then fragmentation prior, then mass error); default:0\n
    | Returns:
    | :-
    | Returns a dict keyed by observed mass, each pointing to None or a dict of 'Theoretical fragment masses', 'Domon-Costello nomenclatures' and
    | 'Fragment charges' (the best option and its alternatives, or up to 5 without simplify; plus 'Fragment IUPAC' with iupac)
    """
    if not len(fragment_masses):
        return {}
    # Any other sample_prep would be annotated at underivatized masses
    if sample_prep not in ('underivatized', 'permethylated', 'deuteropermethylated', 'peracetylated', 'deuteroperacetylated'):
        raise ValueError(f"Unknown sample_prep {sample_prep!r}; CandyCrumbs annotates 'underivatized', 'permethylated', 'deuteropermethylated', 'peracetylated', or 'deuteroperacetylated' glycans.")
    if isinstance(input_string, str) and '*' in input_string:
        # A glycopeptide string is read as its peptide, glycans, and glycosites; a last glycan without its closing asterisk names no site and gets one as in a dict without glycosites
        parts = glycopeptide_string_to_input(input_string)
        if input_string[0] == '*' or not all(g.strip() for g in parts['glycans']):
            raise ValueError(f"{input_string!r} is no complete glycopeptide, whose glycans stand between asterisks after the residues they sit on, e.g., 'VQPFN*Hex5HexNAc4*VTQGK'")
        input_string = parts | {'glycosites': list(parts['glycosites'])}
    if sialic_derivatization is not None:
        if sample_prep not in ('underivatized', 'permethylated', 'deuteropermethylated'):
            raise ValueError(f"sialic_derivatization is a derivatization of underivatized glycans or of glycans (deutero)permethylated after it, not of {sample_prep} ones.")
        if sample_prep in ('permethylated', 'deuteropermethylated') and 'lactone' in (SIALIC_DERIVATIZATIONS.get(sialic_derivatization, ()) if isinstance(sialic_derivatization, str) else sialic_derivatization):
            raise ValueError(f"A lactone does not survive permethylation; give the product its sialic acids end up as, e.g., ('dimethylamide', 'methyl ester') instead of {sialic_derivatization!r}.")
        if isinstance(input_string, dict) and 'peptide' in input_string:
            input_string = input_string | {'glycans': [derivatize_carboxyls(g, sialic_derivatization) for g in input_string.get('glycans', [])]}
        else:
            input_string = derivatize_carboxyls(input_string, sialic_derivatization)
    # Glycans in the order of their sites, as a peptide*glycan* string numbers them
    if isinstance(input_string, dict) and input_string.get('peptide') and input_string.get('glycosites') is not None and None not in list(input_string['glycosites']) and len(input_string['glycosites']) == len(input_string.get('glycans', [])) > 1:
        sites, glycans = zip(*sorted(zip(input_string['glycosites'], input_string['glycans']), key = lambda x: x[0]))
        input_string = input_string | {'glycosites': list(sites), 'glycans': list(glycans)}
    if isinstance(input_string, dict) and 'peptide' in input_string and not input_string['peptide'] and len(input_string.get('glycans', [])) == 1:
        input_string = input_string['glycans'][0]
    glycopeptide_input = isinstance(input_string, dict) and bool(input_string.get('peptide'))
    if n_term_modification is not None and not glycopeptide_input:
        raise ValueError(f"n_term_modification modifies a glycopeptide's N-terminus, and {input_string!r} has no peptide")
    if max_global_mods is None:
        # Glycopeptide oxonium series routinely lose two waters; free glycans rarely need a second modification
        max_global_mods = 2 if glycopeptide_input else 1
    hydrogen_shifts = isinstance(fragmentation_method, str) and fragmentation_method in RADICAL_METHODS and not glycopeptide_input
    if chance_filter is None:
        # on by default only for the one fragment picked per peak (simplify) where chance matches swamp the real ones: free-glycan structures at a
        # flat window of 0.1 Da or more (on ion-trap spectra at 0.5 Da these kinds annotated as much signal of m/z-shifted decoys as of the spectra;
        # at accurate tolerances they are real); the full option lists keep them, as the pipeline's scores lost by the filter and experts use them
        chance_filter = simplify and not glycopeptide_input and mass_threshold_ppm is None and (mass_threshold is None or mass_threshold >= 0.1) and ms3_precursor is None
    if mass_threshold_ppm is None and mass_threshold is None and glycopeptide_input:
        # Intact glycopeptides are only measurable on FT instruments, where a fixed Da window is far too
        # loose; an explicitly given mass_threshold is always respected instead
        mass_threshold_ppm = 10
    if mass_threshold is None:
        mass_threshold = 0.5
    if mass_threshold_ppm is not None:
        mass_threshold = min(mass_threshold, max(fragment_masses) * abs(charge) * mass_threshold_ppm / 1e6)
    if disable_A_cross_rings is None:
        # a metal cation opens the free reducing end of an unreduced glycan, so its A_R ions are the A cross-rings positive mode keeps in CID; radical
        # activation (ExD) makes A cross-rings of every residue (1,5A and 0,2A ions of sodiated permethylated glycans in EED)
        disable_A_cross_rings = ('non_reducing' if mass_tag is not None and abs(mass_tag) < 1e-6 else True) if charge > 0 and not hydrogen_shifts else False
        # a warning shows once per session, while a print repeated for every glycan CandyCrunch scores in positive mode
        global _WARNED_A_CROSS_RINGS
        if disable_A_cross_rings and not _WARNED_A_CROSS_RINGS:
            _WARNED_A_CROSS_RINGS = True
            warnings.warn(
                "A-type cross-ring fragmentation auto-disabled for positive mode, except the A_R ions of metal-adducted unreduced glycans; reducing-end X-type cross-rings kept (Na+/CID diagnostic). Override A with disable_A_cross_rings=False")
    if disable_X_cross_rings is None:
        disable_X_cross_rings = False
    composition = None
    if isinstance(input_string, dict):
        if 'peptide' in input_string:
            glycan_comps = []
            all_comp = True
            for g in input_string.get('glycans', []):
                c = g if isinstance(g, dict) else (
                    canonicalize_composition(g) if isinstance(g, str) and is_composition(g) else None)
                if c:
                    glycan_comps.append(c)
                else:
                    all_comp = False
                    break
            if all_comp and glycan_comps:
                return composition_to_fragments(
                    glycan_comps if len(glycan_comps) > 1 else glycan_comps[0],
                    sorted(fragment_masses), mass_threshold, max_cleavages = max_cleavages,
                    charge = charge, mass_tag = mass_tag, simplify = simplify,
                    disable_global_mods = disable_global_mods,
                    disable_X_cross_rings = disable_X_cross_rings,
                    sample_prep = sample_prep, fragmentation_method = fragmentation_method,
                    max_global_mods = max_global_mods, mass_threshold_ppm = mass_threshold_ppm,
                    peptide_seq = input_string['peptide'],
                    glycosites = list(input_string['glycosites']) if input_string.get('glycosites') is not None and len(input_string['glycosites']) else None,
                    glycan_class = glycan_class, metal_cations = metal_cations, n_term_modification = n_term_modification,
                    fragment_charges = fragment_charges, alternatives = alternatives)
            else:
                glycans = input_string.get('glycans', [])
                if not glycans:
                    return dict.fromkeys(fragment_masses)
                peptide = input_string['peptide']
                gc = glycan_class if glycan_class else get_class(glycans[0])
                sites = list(input_string['glycosites']) if input_string.get('glycosites') is not None and len(input_string['glycosites']) else infer_glycosites(peptide, gc)[:len(glycans)]
                if len(sites) != len(glycans):
                    raise ValueError(
                        f"Could not assign {len(glycans)} glycan(s) to {len(sites)} glycosylation site(s) on {peptide}; pass 'glycosites' explicitly")
                for site, glycan in sorted(zip(sites, glycans), reverse = True):
                    peptide = peptide[:site + 1] + '*' + glycan + '*' + peptide[site + 1:]
                input_string = peptide
        else:
            composition = input_string
    elif isinstance(input_string, str) and is_composition(input_string):
        composition = canonicalize_composition(input_string)
        if not composition:
            return dict.fromkeys(fragment_masses)
    if composition is not None:
        return composition_to_fragments(composition, sorted(fragment_masses), mass_threshold,
                                        max_cleavages = max_cleavages, charge = charge, mass_tag = mass_tag,
                                        simplify = simplify,
                                        disable_global_mods = disable_global_mods,
                                        disable_X_cross_rings = disable_X_cross_rings,
                                        sample_prep = sample_prep, glycan_class = glycan_class,
                                        max_global_mods = max_global_mods, mass_threshold_ppm = mass_threshold_ppm, hydrogen_shifts = hydrogen_shifts,
                                        metal_cations = metal_cations, disable_A_cross_rings = disable_A_cross_rings,
                                        fragment_charges = fragment_charges, alternatives = alternatives)
    hit_dict = {}
    input_dict = glycopeptide_string_to_input(input_string)
    if n_term_modification is not None:
        raise ValueError(f"n_term_modification is read for glycopeptides with glycan compositions (e.g., 'PEPN*H5N4F1*TIDE'), not for {input_string!r}")
    if intensities is not None:
        fragment_masses, intensities = map(list, zip(*sorted(zip(fragment_masses, intensities))))
    else:
        fragment_masses = sorted(fragment_masses)
    # (compositions returned above, where charge 0 finds nothing, as it did)
    if not charge:
        raise ValueError(f'charge is the charge of the precursor ion, negative in negative mode (e.g., -1 or -2), not {charge!r}')
    nx_mono, pep_gr = input_to_graph(input_dict)
    node_labels = node_attributes(nx_mono, 'string_labels')
    if any(map_to_basic(v, obfuscate_ptm = False) not in mono_attributes for v in node_labels.values() if len(v) > 1):
        return dict.fromkeys(fragment_masses)
    global_mods, special_residues = get_initial_global_mods(nx_mono, charge,
                                                            disable_global_mods = disable_global_mods,
                                                            max_global_mods = max_global_mods, sample_prep = sample_prep,
                                                            hydrogen_shifts = hydrogen_shifts, metal_cations = metal_cations)
    allowed_X_cleavages = [] if disable_X_cross_rings else X_cross_rings
    parents, subgraphs = None, None
    if ms3_precursor is not None and not input_dict['peptide']:
        # An MS3 peak is a fragment of the isolated MS2 fragment, so it can only come from inside one of that fragment's least-cleaved
        # annotations, of no higher charge, keeping its cross-ring cleavages
        prec_frags = generate_atomic_frags(nx_mono, global_mods, special_residues, allowed_X_cleavages, max_cleavages = max_cleavages,
                                           fragment_masses = [ms3_precursor], threshold = mass_threshold, mass_tag = mass_tag,
                                           charge = charge, sample_prep = sample_prep, disable_A_cross_rings = disable_A_cross_rings,
                                           metal_carrier = hydrogen_shifts and charge > 0)
        parents = list(zip(*match_fragment_properties(prec_frags, ms3_precursor, mass_threshold, charge,
                                                      mass_threshold_ppm = mass_threshold_ppm)[1:]))
        if not parents:
            return dict.fromkeys(fragment_masses)
        cuts = [count_cleavages(x) for x in subgraphs_to_domon_costello(nx_mono, [p[3] for p in parents])]
        parents = [p for p, c in zip(parents, cuts) if c == min(cuts)]
        subgraphs = [s for s in enumerate_subgraphs(nx_mono) + [set(nx_mono)] if any(s <= set(p[3]) for p in parents)]
        node_basic = {k: map_to_basic(v, obfuscate_ptm = False) for k, v in node_labels.items()}

        def fragment_cuts(g):
            # a fragment's cleavages as (node, atom, bond type), (node, cross-ring) and (None, global modification), so the cleavages an MS3 fragment
            # shares with the isolated fragment can be told apart from the ones that happened in MS3
            return {(n, a, v) for n, d in zip(g.terminals, g.atom_mods) for a, v in d.items() if isinstance(v, str)} | {
                (n, m) for n, m in zip(g.terminals, g.mono_mods) if m in A_cross_rings or m in X_cross_rings} | ({(None, g.global_mod)} if g.global_mod else set())

        parent_cuts = [fragment_cuts(p[3]) for p in parents]
        # what an MS3 fragment is checked against: each isolated fragment's mass, charge, nodes, cross-ring per node and cleavages; and whether each
        # fragment (at each charge) passes, as one fragment matches several MS3 peaks
        parent_info = [(p_mass, abs(p_z), set(p_g), dict.fromkeys(p_g.nodes) | dict(zip(p_g.terminals, p_g.mono_mods)), p_cuts) for (p_mass, _, p_z, p_g), p_cuts
                       in zip(parents, parent_cuts)]
        ms3_keep = {}
        # cleavages are counted from the isolated fragment, so an MS3 fragment keeping all of its cleavages may have max_cleavages more
        ms3_cleavages, max_cleavages = max_cleavages, max(map(len, parent_cuts)) + max_cleavages
    # a glycopeptide's backbone ions are only made in the types its fragmentation method gives, as only those are named
    allowed_ion_types = (PEPTIDE_ION_TYPES[fragmentation_method] if isinstance(fragmentation_method, (str, type(None))) else set(fragmentation_method)) if (
        input_dict['peptide']) else None
    # at most one ring cleavage per fragment of a glycan (outside MS3): an A on its root plus an X on a leaf (or two X) has fewer cuts than a B/Y internal ion
    # with a neutral loss, so such readings outranked it (246.99 of TEST_DICTS[3] as 02X + 24A instead of B + Y - C2H4O2)
    subg_frags = generate_atomic_frags(nx_mono, global_mods, special_residues, allowed_X_cleavages,
                                       max_cleavages = max_cleavages, fragment_masses = fragment_masses,
                                       subgraphs = subgraphs, threshold = mass_threshold, mass_tag = mass_tag,
                                       charge = charge, sample_prep = sample_prep,
                                       disable_A_cross_rings = disable_A_cross_rings, threshold_ppm = mass_threshold_ppm, peptide_ion_types = allowed_ion_types,
                                       max_cross_rings = None if input_dict['peptide'] or parents is not None else 1,
                                       # (an MS3 fragment keeps the cleavage MS2 made, so with a metal it may have one more, as in ExD)
                                       metal_carrier = (hydrogen_shifts or parents is not None) and charge > 0)
    sorted_frag_keys = sorted(subg_frags.keys())
    if input_dict['peptide']:
        # each glycan's chains are ranked once, on the integer nodes of the free glycan: rank_chains orders equal-mass chains (the two arms
        # of a biantennary N-glycan) in set order, which for '1-3'-style string nodes swapped Alpha and Beta with PYTHONHASHSEED
        chain_rank = {}
        for prefix in sorted({x.split('-')[0] for x in nx_mono} - {'0'}, key = int):
            glyc = [x for x in nx_mono if x.split('-')[0] == prefix]
            chain_rank[prefix] = [(rank, [f'{prefix}-{n}' for n in chain]) for rank, chain in
                                  rank_chains(relabel_graph(nx_mono.subgraph(glyc), {x: int(x.split('-')[1]) for x in glyc}))]
    else:
        # read once with get, as another thread (the app's annotation) may clear the store in between
        chain_rank = _CHAIN_RANKS.get(input_dict['glycans'][0])
        if chain_rank is None:
            if len(_CHAIN_RANKS) > 5000:
                _CHAIN_RANKS.clear()
            chain_rank = _CHAIN_RANKS[input_dict['glycans'][0]] = list(rank_chains(nx_mono))
    # the lability of every glycosidic bond is looked up once, not for every candidate fragment
    edge_lability = {(u, v): linkage_lability.get((map_to_basic(node_labels[u], obfuscate_ptm = False), d['bond_label'][1:] if
                                                   d['bond_label'][0].isalpha() else d['bond_label']), DEFAULT_LABILITY)
                     for u, v, d in nx_mono.edges(data = True) if d['bond_label'] not in ('glycosite', 'peptide')}
    downstream_values = []
    if input_dict['peptide']:
        peptide = True
        matches = [match_fragment_properties(subg_frags, observed_mass, mass_threshold, charge, sorted_frag_keys, peptide = True,
                                             mass_threshold_ppm = mass_threshold_ppm) for observed_mass in fragment_masses]
        # every matched fragment is named once (one fragment can match several observed masses; each gets its own copy of the names), each glycan's
        # cleavages for all of them in one call; one without an allowed peptide ion is dropped
        frags = list({id(g): g for m in matches for g in m[-1]}.values())
        rf_names = [peptide_to_RF_nomenclature(pep_gr, g, allowed_ion_types = allowed_ion_types, allow_internal = allow_internal_peptide_fragments) for g in frags]
        frags, rf_names = [g for g, rf in zip(frags, rf_names) if rf is not None], [rf for rf in rf_names if rf is not None]
        names = {id(g): merge_gp_global_mods([rf] + dc) for g, rf, dc in zip(frags, rf_names, get_glycan_cleavages(nx_mono, frags, input_dict['glycosites'], chain_rank))}
        lability = {id(g): compute_fragment_lability(edge_lability, g) for g in frags}
        n_sites = [input_dict['peptide'][site] == 'N' for site in input_dict['glycosites']]

        def plausible(name, z, frag):
            # As for glycopeptide compositions: in spectra of identified glycopeptides, glycan-only ions above 1+, backbone ions with part of a glycan (a
            # glycan lost whole is a Y_0/Z_0 piece; an N-glycan's core HexNAc, Y_1 cuts of all its chains, was real), X cross-rings on the intact peptide
            # other than one of an N-glycan's core HexNAc alone (peptide + 0,2X), and global modifications outside GLYCOPEPTIDE_GLOBAL_MODS of their kind
            # of ion were annotated no more often than in the same spectra shifted out of tolerance; the glycan-only ions keep all of theirs, which were real
            backbone = next(x for x in name[0] if not x.startswith('M_'))
            if backbone == 'No Peptide':
                return abs(z) == 1
            kind = 'Peptide' if backbone == 'Peptide' else 'backbone'
            if not {x[2:] for sub in name for x in sub if x.startswith('M_')} <= GLYCOPEPTIDE_GLOBAL_MODS[kind]:
                return False
            for prefix, (sub, n_site) in enumerate(zip(name[1:], n_sites), 1):
                pieces = [x for x in sub if not x.startswith('M_') and x != 'M' and not x.startswith('loss of')]
                if kind == 'Peptide':
                    if any(re.match(r'\d\dX', x) for x in pieces) and not (n_site and len(pieces) == 1 and re.fullmatch(r'\d\dX_1_[A-Za-z]+(_[A-Za-z-]+)?', pieces[0])):
                        return False
                elif pieces and not all(re.fullmatch(r'[YZ]_0_[A-Za-z]+', x) for x in pieces) and not (n_site and all(re.fullmatch(r'Y_1_[A-Za-z]+', x) for x in pieces) and
                                                                                                        sum(x.split('-')[0] == str(prefix) for x in frag) == 1):
                    return False
            return True

        for observed_mass, fragment_properties in zip(fragment_masses, matches):
            seen = (fragment_charges or {}).get(observed_mass)
            keep = [i for i, g in enumerate(fragment_properties[-1]) if id(g) in names and plausible(names[id(g)], fragment_properties[3][i], g) and
                    seen in (None, abs(fragment_properties[3][i]))]
            fragment_properties = [[v[i] for i in keep] for v in fragment_properties]
            downstream_values.append((*fragment_properties, [[list(x) for x in names[id(g)]] for g in fragment_properties[-1]],
                                      [lability[id(g)] for g in fragment_properties[-1]]))
    else:
        peptide = False
        small = {} if disable_global_mods or parents is not None else small_ions(node_labels.values(), charge, mass_tag)
        # the open chain of a labeled reducing end gives X cross-rings of its own, also without global modifications
        if parents is None and allowed_X_cleavages:
            small |= chain_ions(node_labels[next(v for v, d in nx_mono.out_degree() if d == 0)], charge, mass_tag, sample_prep)
        # every fragment is named once, as it can match several observed masses (each gets its own copy of the names)
        graphs = [g for gs in subg_frags.values() for g in gs]
        names = dict(zip(map(id, graphs), subgraphs_to_domon_costello(nx_mono, graphs, chain_rank)))
        # a fragment's lability only depends on its node set
        set_lability = {id(g.nodes): g for g in graphs}
        set_lability = {k: compute_fragment_lability(edge_lability, g) for k, g in set_lability.items()}
        # every fragment is ranked once (fragment_rank), and each copy of its names (and each small ion) is looked up by its id when ranking
        lengths, frag_ranks, ranks = tuple((rank, len(chain)) for rank, chain in chain_rank), {}, {}
        for observed_mass in fragment_masses:
            fragment_properties = match_fragment_properties(subg_frags, observed_mass, mass_threshold, charge,
                                                            sorted_frag_keys, mass_threshold_ppm = mass_threshold_ppm)
            # a peak whose isotope spacing shows its charge only takes fragments of that charge
            if (seen := (fragment_charges or {}).get(observed_mass)) is not None:
                keep = [i for i, z in enumerate(fragment_properties[3]) if abs(z) == seen]
                fragment_properties = [[v[i] for i in keep] for v in fragment_properties]
            if parents is not None:
                # at most ms3_cleavages cleavages the isolated fragment does not have, of which at most one X cross-ring
                keep = []
                for i, (mass, z, g) in enumerate(zip(fragment_properties[1], fragment_properties[3], fragment_properties[4])):
                    if (id(g), z) not in ms3_keep:
                        mods, cuts, ms3_keep[(id(g), z)] = dict.fromkeys(g.nodes) | dict(zip(g.terminals, g.mono_mods)), None, False
                        for p_mass, p_z, p_nodes, p_mods, p_cuts in parent_info:
                            if mass < p_mass and abs(z) <= p_z and mods.keys() <= p_nodes and all(p_mods[n] in (None, node_basic[n], m) for n, m in mods.items()):
                                cuts = fragment_cuts(g) if cuts is None else cuts
                                if len(new := cuts - p_cuts) <= ms3_cleavages and sum(len(c) == 2 and c[1] in X_cross_rings for c in new) <= 1:
                                    ms3_keep[(id(g), z)] = True
                                    break
                    if ms3_keep[(id(g), z)]:
                        keep.append(i)
                fragment_properties = [[v[i] for i in keep] for v in fragment_properties]
            dc_names = [list(names[id(sg)]) for sg in fragment_properties[-1]]
            if chance_filter:
                keep = [i for i, x in enumerate(dc_names) if not chance_fragment(x)]
                if len(keep) < len(dc_names):
                    fragment_properties = [[v[i] for i in keep] for v in fragment_properties]
                    dc_names = [dc_names[i] for i in keep]
            lability = [set_lability[id(sg.nodes)] for sg in fragment_properties[-1]]
            # an ion named without a graph: one without a residue, which its fragmentation prior puts ahead of any single cleavage, or an open-chain ion
            hits = [(t, m) for t, m in small.items() if abs(observed_mass - m) <= mass_threshold and (
                mass_threshold_ppm is None or abs(observed_mass - m) <= m * mass_threshold_ppm / 1e6)]
            if hits:
                fragment_properties = [[observed_mass] * len(hits) + list(fragment_properties[0]), [m for _, m in hits] + list(fragment_properties[1]),
                                       [abs(observed_mass - m) for _, m in hits] + list(fragment_properties[2]),
                                       [int(np.sign(charge))] * len(hits) + list(fragment_properties[3]), [None] * len(hits) + list(fragment_properties[4])]
                dc_names, lability = [[t] for t, _ in hits] + dc_names, [DEFAULT_LABILITY] * len(hits) + lability
            for x, sg in zip(dc_names, fragment_properties[-1]):
                if (rank := frag_ranks.get(key := x[0] if sg is None else id(sg))) is None:
                    rank = frag_ranks[key] = fragment_rank(tuple(x), charge, chain_lengths = lengths)
                ranks[id(x)] = rank
            downstream_values.append((*fragment_properties, dc_names, lability))
    chain_lengths = None if peptide else {rank: len(chain) for rank, chain in chain_rank}
    filtered_results = [priority_filter(x[5], x[2], peptide = peptide, charge = charge, lability = x[6], chain_lengths = chain_lengths,
                                        ranks = None if peptide else ranks) if x[0] else ([], [], []) for x in downstream_values]
    filtered_dc_names = [r[0] for r in filtered_results]
    if simplify:
        filtered_diffs = [r[1] for r in filtered_results]
        filtered_lability = [r[2] for r in filtered_results]
        filtered_dc_names = simplify_fragments(filtered_dc_names, peptide = peptide, diffs = filtered_diffs,
                                               intensities = intensities, charge = charge, prior_weight = prior_weight,
                                               lability_scores = filtered_lability, mass_threshold = mass_threshold, chain_lengths = chain_lengths,
                                               ranks = None if peptide else ranks)
        # the fragment picked, then the other candidates of its mass in priority order
        if alternatives:
            filtered_dc_names = [picked + [x for x in r[0] if x not in picked][:alternatives] if picked else picked for picked, r in zip(filtered_dc_names, filtered_results)]
    for i, frag_dc_names in enumerate(filtered_dc_names):
        if frag_dc_names:
            filtered_properties = list(zip(*downstream_values[i]))
            final_hits = [next(y for y in filtered_properties if y[5] == x) for x in frag_dc_names[:max(5, alternatives + 1) if simplify else 5]]
            final_hits = [list(x) for x in zip(*final_hits)]
            hit_dict[fragment_masses[i]] = {'Theoretical fragment masses': [float(x) for x in final_hits[1]],
                                            'Domon-Costello nomenclatures': final_hits[5],
                                            'Fragment charges': [int(x) for x in final_hits[3]]}
            if iupac:
                hit_dict[fragment_masses[i]]['Fragment IUPAC'] = [glycopeptide_frag_to_string(pep_gr, x.graph) if peptide else None if x is None else
                                                                  mono_frag_to_string(x.graph) for x in final_hits[4]]
        else:
            hit_dict[fragment_masses[i]] = None
    if peptide and isinstance(fragmentation_method, str) and fragmentation_method in CHARGE_REDUCING_METHODS:
        add_charge_reduced_ions(hit_dict, sum(AA_masses[aa] for aa in input_dict['peptide']) + WATER_MASS + sum(
            mono_attributes[b]['mass'][b] for b in (map_to_basic(v, obfuscate_ptm = False) for v in node_labels.values() if len(v) > 1)), len(input_dict['glycans']),
                                charge, mass_threshold, mass_threshold_ppm = mass_threshold_ppm)
    return hit_dict


_PLACEMENTS = {}
_RESIDUES = {}
_SIALIC_IONS = {}
_BISECT_IONS = {}
_EXPLAINED = {}
_CHAIN_RANKS = {}
_FRAGMENT_TABLES = {}
_POOL = {}


def _run_job(job):
    func, args, kwargs = job
    return func(*args, **kwargs)


def _watch_parent():
    # A pool process ends with the process that started it; terminated (e.g., the app's worker on Cancel), it would otherwise wait for jobs forever
    parent = multiprocessing.parent_process()
    threading.Thread(target = lambda: (parent.join(), os._exit(1)), daemon = True).start()


def run_jobs(jobs, n_jobs = 1):
    """Runs (function, args, kwargs) jobs and returns their results in order; with n_jobs > 1 in a pool of that many spawned processes, which stays up for
    later calls (CandyCrumbs and supporting_ions are pure Python, so threads would only take turns, and starting the processes costs a few seconds).
    A script calling this with n_jobs > 1 needs if __name__ == '__main__' on Windows and macOS, as every pool process imports it again\n
    | Arguments:
    | :-
    | jobs (list): (function, args tuple, kwargs dict) per job; the functions have to be module-level so that they can be sent to the pool
    | n_jobs (int): number of processes; default:1 (no pool)\n
    | Returns:
    | :-
    | Returns a list of the results of the jobs
    """
    if n_jobs <= 1 or len(jobs) < 2:
        return [func(*args, **kwargs) for func, args, kwargs in jobs]
    if _POOL.get('n_jobs') != n_jobs:
        if 'pool' in _POOL:
            _POOL['pool'].shutdown()
        _POOL.update(n_jobs = n_jobs, pool = ProcessPoolExecutor(max_workers = n_jobs, mp_context = multiprocessing.get_context('spawn'), initializer = _watch_parent))
    try:
        return list(_POOL['pool'].map(_run_job, jobs))
    except BrokenProcessPool:
        _POOL.clear()
        raise


def ranked_peaks(peaks, n = None, negated = False):
    """the n most intense (m/z, intensity) items of a peak dictionary (all with n None), most intense first and equal ones in dictionary order, as
    sorted(peaks.items(), key = lambda x: x[1], reverse = True)[:n] gives them (negated: as sorted(peaks.items(), key = lambda x: -x[1])[:n], which differs
    only for NaN intensities)"""
    items = list(peaks.items())
    # (numpy's stable sort of the negated intensities orders them alike, as long as float64 holds them exactly; it is faster from about 64 peaks on, and
    # NaN intensities keep Python's order)
    if len(items) > 64:
        ints = np.fromiter(peaks.values(), dtype = float, count = len(items))
        if not np.isnan(ints).any() and np.abs(ints).max() <= 2 ** 53:
            return [items[k] for k in np.argsort(-ints, kind = 'stable')[:n].tolist()]
    return sorted(items, key = lambda x: -x[1])[:n] if negated else sorted(items, key = lambda x: x[1], reverse = True)[:n]


# Bisecting GlcNAc of a released complex N-glycan by Harvey's D ion (Harvey et al. 2021, PMC8329908): in negative-mode CID the D ion, the 6-arm with the core b-Man after
# the 3-arm left (a B-type mass), is strong, while a bisected glycan sheds its bisecting GlcNAc with water from its own D ion (D-221), at the D-18 of the glycan without it.
# The share of D-18 in D + D-18 reads bisected at BISECT_D_SHARE or more, where the two hold BISECT_MIN_SHARE of the base peak. On the ion-trap CID spectra of the training
# snapshot full20261109 (negative, underivatized, a 6-arm of one Man with an antenna, no floating parts; 31,468 spectra of 83 projects, readable 80% of bisected and 46% of
# the others): bisected 95.1% of 4,992 read bisected, not bisected 7.3% of 11,687 (AUC 0.951); per structure (median share) 91.8% of 73 and 9.6% of 208; AUC above 0.5 in 30
# of the 31 projects with five spectra of each (median 0.957); the bisected isomer has the higher share in 94% of 68 same-run, same-composition pairs; z = 1 to 3 alike. Not
# read on hybrid, oligomannose and antenna-less 6-arms (a lone 6-Man: 10 bisected spectra, half read bisected); it fails on beam-type CID (3 readable bisected spectra, 86% of
# 119 others read bisected), and labs may assign bisects from these ions
BISECT_D_SHARE = 0.8
BISECT_MIN_SHARE = 0.05


def supporting_ions(glycan, peaks, charge = -1, candidates = (), mass_tolerance = 0.3, top_n_peaks = 20, mass_tag = None, sample_prep = 'underivatized',
                    reference_glycans = None, sialic_derivatization = None):
    """Ties a glycan structure to the MS2 peaks that support it, so a prediction can be checked instead of taken at face value: for each residue, the
    intense peaks that a single glycosidic cleavage of the structure explains and that no other placement of that residue could explain with up to
    two cleavages (other placements: the residue with everything attached to it on any other residue of the structure that it is linked to in known
    glycans of the same class, at a free position); and for each competing candidate structure, the peaks only one of the two explains. On the curated
    test spectra, such peaks point to the true placement in about 85% of cases, and 43% of residues with other placements get at least one\n
    | Arguments:
    | :-
    | glycan (string): glycan in IUPAC-condensed nomenclature
    | peaks (dict): MS2 spectrum as m/z : intensity
    | charge (int): signed precursor charge; default:-1
    | candidates (list): competing structures (e.g., the other predictions) to compare the glycan with; default:()
    | mass_tolerance (float): fragment tolerance in Da; default:0.3
    | top_n_peaks (int): how many of the most intense peaks can support a residue; default:20
    | mass_tag (float): mass of the glycan label or reducing end modification, as in CandyCrumbs; default:None (alditol)
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated
    | reference_glycans (list): known structures that define where a donor can attach; default:None (the CandyCrunch vocabulary)
    | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization, as in CandyCrumbs; the precursor mass then fixes how many sialic
    |                                          acids are a2-6 and how many a2-3/8/9, so placements and candidates with other counts are left out; default:None\n
    | Returns:
    | :-
    | Returns a dict with 'residues', one dict per residue with a fully specified linkage: 'residue' (index among the monosaccharides of the glycan
    | string, as GlycoDraw's per_residue), 'name' (donor, linkage and the residue it sits on), 'support' (peaks as (m/z, relative intensity, fragment
    | names, fragment IUPAC, the placements it rules out, indices of the residues in the fragment, index of the residue whose linkage was cleaved (as
    | GlycoDraw's highlight_linkages))), 'against' (peaks an alternative placement explains by one glycosidic cleavage and the
    | glycan cannot, as (m/z, relative intensity, fragment names, fragment IUPAC, placement)), 'open' (placements no peak rules out), and 'linkage'
    | (for the only sialic acid of an alditol with up to two antennae, Neu5Ac a2-3 or a2-6 on Gal, from a [M-2H]2- precursor: the singly charged
    | [M-H-Neu5Ac]- after charge separation as (m/z of its most intense peak, or of the ion if there is none, intensity relative to the base peak, the
    | linkage it reads as, whether that is the glycan's); measured on ion-trap CID only; else None); and
    | 'candidates', one dict per competing structure: 'structure', 'support', and 'against' (peaks only the glycan or only the candidate explains, by a
    | single glycosidic cleavage, as (m/z, relative intensity, fragment names, fragment IUPAC, residues in the fragment, residue of the cleaved
    | linkage), residue indices referring to the candidate for 'against'); and 'bisect' (for a complex N-glycan in negative mode, underivatized: whether a
    | bisecting GlcNAc sits on the core b-Man, read from Harvey's D ion as (m/z of the most intense D-18 peak, or of the ion if there is none, the share of
    | D-18 in D + D-18, 'bisected' or 'not bisected', whether that is the glycan's) where the two hold BISECT_MIN_SHARE of the base peak; measured on ion-trap
    | CID only; else None)
    """
    if not isinstance(glycan, str) or '{' in glycan or not peaks:
        return {'residues': [], 'candidates': []}
    # (a pair of products as a list, e.g. from JSON settings, would not fit the cache key below)
    sialic_derivatization = tuple(sialic_derivatization) if isinstance(sialic_derivatization, list) else sialic_derivatization
    glycan_class = get_class(glycan)
    key = ('default' if reference_glycans is None else hash(tuple(reference_glycans)), glycan_class)
    if key not in _PLACEMENTS:
        if reference_glycans is None:
            with open(os.path.join(os.path.dirname(__file__), 'glycans.pkl'), 'rb') as file:
                reference_glycans = pickle.load(file)
        triples = set()
        for g in reference_glycans:
            try:
                gr = glycan_to_glycangraph(g) if '{' not in g and (not glycan_class or get_class(g) == glycan_class) else None
            except Exception:
                gr = None
            if gr is not None:
                labels = {k: d['string_labels'] for k, d in gr.nodes.items()}
                triples.update((labels[next(iter(gr.succ[n]))], labels[n], labels[next(iter(gr.pred[n]))]) for n in gr if n % 2)
        _PLACEMENTS[key] = sorted(triples)
    # A glycan's residues and their other placements depend only on it and the reference glycans, and the same structures come up for many spectra
    residues = _RESIDUES.get((glycan, key))
    if residues is None:
        triples = _PLACEMENTS[key]
        slim = glycan_to_glycangraph(glycan)
        labels, paths, canonical = {k: d['string_labels'] for k, d in slim.nodes.items()}, {}, graph_to_string(slim)
        for n in sorted(slim, reverse = True):
            paths[n] = paths.get(next(iter(slim.pred[n]), None), ()) + (labels[n],)
        monos, root = [p for k, p in paths.items() if k % 2 == 0], max(slim)
        def node_name(q):
            # A residue is named by its path towards the reducing end, as far as it takes to tell it apart from every other residue
            if q == root:
                return f'reducing-end {labels[q]}'
            path, d = paths[q], 1
            while d < len(path) and sum(p[-d:] == path[-d:] for p in monos) > 1:
                d += 2
            return path[-1] + ''.join(f'({path[-k]}){path[-k - 1]}' for k in range(2, d + 1, 2))
        residues = []
        for n in sorted(slim):
            if not n % 2 or '?' in labels[n] or '/' in labels[n]:
                continue
            child, parent, donor = next(iter(slim.succ[n])), next(iter(slim.pred[n])), labels[n].split('-')[0]
            placements, subtree, stack = {}, set(), list(slim.succ[n])
            while stack:
                subtree.add(stack[-1])
                stack.extend(slim.succ[stack.pop()])
            for q in sorted(slim):
                if q % 2 or q in subtree:
                    continue
                used = {labels[s].split('-')[1] for s in slim.succ[q] if s != n}
                # Glycosidic fragments do not depend on the position on the new parent, so one free position this donor takes there is enough
                link = next((link for c, link, p in triples if c == labels[child] and p == labels[q] and link.startswith(donor + '-') and '?' not in link and
                             '/' not in link and link.split('-')[1] not in used), None)
                if link is None or q == parent:
                    continue
                # the glycan with the residue moved onto q, built as glycowork read the edited networkx copy this was before (edges in node order,
                # the moved one last among q's)
                variant = graph_to_string(_graph({k: _attrs(link if k == n else v) for k, v in labels.items()},
                                                 [(u, v) for u in slim for v in slim.succ[u] + ((n,) if u == q else ()) if (u, v) != (parent, n)]))
                if variant != canonical:
                    placements[variant] = f'{labels[child]} on {node_name(q)}'
            residues.append((child // 2, f'{labels[child]}({labels[n]}) on {node_name(parent)}', placements, (labels[child], labels[n], labels[parent])))
        if len(_RESIDUES) > 5000:
            _RESIDUES.clear()
        _RESIDUES[(glycan, key)] = residues
    # What explains each of the top peaks in every structure: the single glycosidic cleavages (names, IUPAC) and whether any fragment with up to two
    # cleavages (a cross-ring only alone) does. The other structures only matter at peaks the glycan explains by a single cleavage (could they
    # explain it too?) or not at all (do they?), so only those are searched, and the first fragment settles the former
    top = ranked_peaks(peaks, top_n_peaks, negated = True)
    observed, explained, alternatives = [(float(mz), intensity / (top[0][1] or 1)) for mz, intensity in top], {}, {v for _, _, p, _ in residues for v in p}
    for g in [glycan] + sorted(alternatives | {c for c in candidates if isinstance(c, str) and '{' not in c and c != glycan}):
        if glycan not in explained and g != glycan:
            break
        relevant = range(len(observed)) if g == glycan else [i for i, (single, any_fragment) in explained[glycan].items() if single or not any_fragment]
        # What a structure explains only depends on it, the masses asked for and the settings, and about a quarter of these come up again within a run
        # (the isomer override and finalise_predictions look at the same spectra, and placements and candidates of related structures overlap)
        needed = tuple(g == glycan or not explained[glycan][i][1] for i in relevant)
        key = (g, glycan if sialic_derivatization is not None else None, charge, mass_tolerance, mass_tag, sample_prep, sialic_derivatization,
               g in alternatives, tuple(observed[i][0] for i in relevant), needed)
        found = _EXPLAINED.get(key, False)
        if found is False:
            if len(_EXPLAINED) > 20000:
                _EXPLAINED.clear()
            # A structure asked for by many spectra (the runs of a cohort hold the same glycans: about 80 generations per structure over 134 serum runs) is
            # generated once without wanted masses, as a table of the masses at which it has a countable fragment, each with the most nodes of such a
            # fragment and its single glycosidic cleavages. A generation for these peaks keeps a fragment within mass_tolerance of one of them, on its
            # unrounded mass, which lies within 5e-6 of the table's: where the table's mass leaves that open, the generation is done. Unfiltered it costs
            # about 30 generations for 20 peaks (1-26 ms against 0.2-0.7 ms), so from the 30th request on
            table = _FRAGMENT_TABLES.get(key[:8], 0)
            if table is not None and not isinstance(table, tuple):
                if len(_FRAGMENT_TABLES) > 20000:
                    _FRAGMENT_TABLES.clear()
                _FRAGMENT_TABLES[key[:8]] = table = table + 1
                if table >= 30:
                    try:
                        if sialic_derivatization is not None and g != glycan and glycan_to_composition(g, sialic_linkage = True) != glycan_to_composition(glycan, sialic_linkage = True):
                            raise ValueError('other sialic acid linkages than the precursor mass allows')
                        structure = g if sialic_derivatization is None else derivatize_carboxyls(g, sialic_derivatization)
                        nx_mono, _ = input_to_graph(glycopeptide_string_to_input(structure))
                        global_mods, special_residues = get_initial_global_mods(nx_mono, charge, disable_global_mods = True)
                        subg_frags = generate_atomic_frags(nx_mono, global_mods, special_residues, [], max_cleavages = 2, threshold = mass_tolerance, mass_tag = mass_tag,
                                                           charge = charge, sample_prep = sample_prep, disable_A_cross_rings = charge > 0 or g in alternatives, max_cross_rings = 1)
                        graphs = [x for gs in subg_frags.values() for x in gs]
                        names = dict(zip(map(id, graphs), subgraphs_to_domon_costello(nx_mono, graphs, list(rank_chains(nx_mono)))))
                        table = ([], [], [])
                        for mass in sorted(subg_frags):
                            counted = [(frag.number_of_nodes(), (tuple(names[id(frag)]), mono_frag_to_string(frag.graph), tuple(sorted(frag)),
                                                                 next((u for u, v in nx_mono.edges() if (u in frag) != (v in frag)), None))
                                        if len(names[id(frag)]) == 1 and names[id(frag)][0].split('_')[0] in ('B', 'C', 'Y', 'Z') else None)
                                       for frag in subg_frags[mass] if names[id(frag)] and not (len(names[id(frag)]) > 1 and any(x.split('_')[0][-1] in 'AX' for x in names[id(frag)]))]
                            if counted:
                                table[0].append(mass)
                                table[1].append(max(n for n, _ in counted))
                                table[2].append([(n, s) for n, s in counted if s is not None])
                        table = (np.array(table[0], dtype = float),) + table[1:]
                    except Exception:
                        table = None
                    _FRAGMENT_TABLES[key[:8]] = table
            if isinstance(table, tuple) and relevant:
                masses, most_nodes, singles = table
                wanted = np.sort(extend_masses([observed[i][0] for i in relevant], charge))
                at = np.searchsorted(wanted, masses)
                dist = np.minimum(np.abs(masses - wanted[np.clip(at - 1, 0, len(wanted) - 1)]), np.abs(masses - wanted[np.clip(at, 0, len(wanted) - 1)]))
                if not (np.abs(dist - mass_tolerance) <= 1e-5).any():
                    targets = [observed[i][0] * z - (z - 1) * PROTON_MASS * (1 if charge > 0 else -1) for i in relevant for z in range(1, abs(charge) + 1)]
                    los, his = np.searchsorted(masses, np.array(targets) - mass_tolerance, 'left').tolist(), np.searchsorted(masses, np.array(targets) + mass_tolerance, 'right').tolist()
                    found = []
                    for n_i, names_needed in enumerate(needed):
                        single, any_fragment = [], False
                        for z in range(1, abs(charge) + 1):
                            w = n_i * abs(charge) + z - 1
                            for k in range(los[w], his[w]):
                                if dist[k] >= mass_tolerance:
                                    continue
                                any_fragment = any_fragment or most_nodes[k] >= z
                                if names_needed:
                                    single.extend(s for n, s in singles[k] if n >= z)
                                if any_fragment and not names_needed:
                                    break
                        found.append((tuple(single), any_fragment))
                    found = _EXPLAINED[key] = tuple(found)
        if found is False:
            try:
                if sialic_derivatization is not None and g != glycan and glycan_to_composition(g, sialic_linkage = True) != glycan_to_composition(glycan, sialic_linkage = True):
                    raise ValueError('other sialic acid linkages than the precursor mass allows')
                structure = g if sialic_derivatization is None else derivatize_carboxyls(g, sialic_derivatization)
                nx_mono, _ = input_to_graph(glycopeptide_string_to_input(structure))
                chain_rank = _CHAIN_RANKS.get(structure)
                if chain_rank is None:
                    if len(_CHAIN_RANKS) > 5000:
                        _CHAIN_RANKS.clear()
                    chain_rank = _CHAIN_RANKS[structure] = list(rank_chains(nx_mono))
                global_mods, special_residues = get_initial_global_mods(nx_mono, charge, disable_global_mods = True)
                subg_frags = generate_atomic_frags(nx_mono, global_mods, special_residues, [], max_cleavages = 2, fragment_masses = [observed[i][0] for i in relevant],
                                                   threshold = mass_tolerance, mass_tag = mass_tag, charge = charge, sample_prep = sample_prep,
                                                   disable_A_cross_rings = charge > 0 or g in alternatives, max_cross_rings = 1) if relevant else {}
            except Exception:
                _EXPLAINED[key] = None
                continue
            frag_keys, found, names = sorted(subg_frags), [], None
            for i, names_needed in zip(relevant, needed):
                single, any_fragment = [], False
                for z in range(1, abs(charge) + 1):
                    target = observed[i][0] * z - (z - 1) * PROTON_MASS * (1 if charge > 0 else -1)
                    for mass in frag_keys[bisect.bisect_left(frag_keys, target - mass_tolerance):bisect.bisect_right(frag_keys, target + mass_tolerance)]:
                        if names is None:
                            # every fragment is named once, at the first that is needed
                            graphs = [x for gs in subg_frags.values() for x in gs]
                            names = dict(zip(map(id, graphs), subgraphs_to_domon_costello(nx_mono, graphs, chain_rank)))
                        for frag in subg_frags[mass]:
                            if z > frag.number_of_nodes():
                                continue
                            types = [x.split('_')[0] for x in names[id(frag)]]
                            if not types or (len(types) > 1 and any(t[-1] in 'AX' for t in types)):
                                continue
                            any_fragment = True
                            if names_needed and len(types) == 1 and types[0] in ('B', 'C', 'Y', 'Z'):
                                single.append((tuple(names[id(frag)]), mono_frag_to_string(frag.graph), tuple(sorted(frag)),
                                               next((u for u, v in nx_mono.edges() if (u in frag) != (v in frag)), None)))
                        if any_fragment and not names_needed:
                            break
                found.append((tuple(single), any_fragment))
            found = _EXPLAINED[key] = tuple(found)
        if found is None:
            continue
        explained[g] = dict(zip(relevant, found))
    if glycan not in explained:
        return {'residues': [], 'candidates': []}
    out = {'residues': [], 'candidates': []}
    # The linkage of a lone Neu5Ac on Gal of an alditol, read from a [M-2H]2- precursor in ion-trap CID: after charge separation the singly charged
    # [M-H-Neu5Ac]- reaches 15% of the base peak for a2-3 and stays below it for a2-6 (ion-trap CID, 25 monosialylated isomer pairs: 44 of 50 structures,
    # 25 of 27 projects with both isomers in that direction; curated test GTs 52/60 rows on Thermo, 58/63 on Bruker traps). It fails on free reducing
    # ends, Neu5Gc, and three or more antennae, and HCD has no labeled data; an intensity reading, so it is reported beside the peaks and never counted as support
    sialic = sum(v for k, v in glycan_to_composition(glycan).items() if k in ('Neu5Ac', 'Neu5Gc', 'Kdn')) if charge == -2 and (mass_tag is None or abs(mass_tag - 2 * HYDROGEN_MASS) < 1e-3) and sample_prep == 'underivatized' and sialic_derivatization is None else 0
    for residue, name, placements, link in residues:
        linkage = None
        if sialic == 1 and link[0] == 'Neu5Ac' and link[1] in ('a2-3', 'a2-6') and link[2] == 'Gal':
            # (the antennae, as non-reducing ends other than Fuc, and the ion's m/z depend only on the glycan, which many spectra of a batch share)
            if glycan not in _SIALIC_IONS:
                if len(_SIALIC_IONS) > 5000:
                    _SIALIC_IONS.clear()
                gr = glycan_to_glycangraph(glycan)
                _SIALIC_IONS[glycan] = (sum(not gr.succ[n] and gr.nodes[n]['string_labels'] != 'Fuc' for n in gr if n % 2 == 0),
                                        get_fragment_mass(glycan, 'M', charge = -1) - composition_to_mass({'Neu5Ac': 1}) + WATER_MASS)
            antennae, target = _SIALIC_IONS[glycan]
            # a scan that stops below the ion cannot read it
            if antennae <= 2 and max(peaks) >= target - mass_tolerance:
                intensity, mz = max(((i, mz) for mz, i in peaks.items() if abs(mz - target) <= mass_tolerance), default = (0, target))
                rel = intensity / (max(peaks.values()) or 1)
                linkage = (round(float(mz), 2), round(rel, 3), 'a2-3' if rel >= 0.15 else 'a2-6', (rel >= 0.15) == (link[1] == 'a2-3'))
        placements = {v: p for v, p in placements.items() if v in explained}
        support, against, ruled_out = [], [], set()
        for i, (mz, rel) in enumerate(observed):
            beaten = [p for v, p in placements.items() if not explained[v][i][1]] if explained[glycan][i][0] else []
            # A fragment counts once, at its most intense peak
            if beaten and explained[glycan][i][0][0][0] not in [s[2] for s in support]:
                support.append((round(mz, 2), round(rel, 3)) + explained[glycan][i][0][0][:2] + (beaten,) + explained[glycan][i][0][0][2:])
            ruled_out.update(beaten)
            if not explained[glycan][i][1]:
                against += [(round(mz, 2), round(rel, 3), explained[v][i][0][0][0], explained[v][i][0][0][1], p) for v, p in placements.items() if explained[v][i][0]]
        out['residues'].append({'residue': residue, 'name': name, 'support': support, 'against': against,
                                'open': [p for p in placements.values() if p not in ruled_out], 'linkage': linkage})
    # Whether a complex N-glycan carries a bisecting GlcNAc, read from Harvey's D ion (see BISECT_D_SHARE); an intensity reading, so it is reported beside the
    # peaks and never counted as support
    out['bisect'] = None
    if charge < 0 and sample_prep == 'underivatized' and sialic_derivatization is None:
        if glycan not in _BISECT_IONS:
            if len(_BISECT_IONS) > 5000:
                _BISECT_IONS.clear()
            # the D ion of the glycan without a bisecting GlcNAc (B-type mass of the 6-arm with the core b-Man), and whether it has one, for a core b-Man with
            # a 3- and a 6-Man whose 6-arm holds no other Man and an antenna (complex), of plain residues, and nothing else on the core b-Man (a core Xyl(b1-2) stays on
            # the D ion, which the reading was not measured on)
            _BISECT_IONS[glycan] = None
            gr = glycan_to_glycangraph(glycan)
            labels = {n: d['string_labels'] for n, d in gr.nodes.items()}
            for n in gr:
                parent = next(iter(gr.pred[n]), None) if n % 2 == 0 and labels[n] == 'Man' else None
                if parent is None or labels[parent] != 'b1-4' or labels[next(iter(gr.pred[parent]))] != 'GlcNAc':
                    continue
                arms = {labels[l].split('-')[-1]: next(iter(gr.succ[l])) for l in gr.succ[n]}
                if labels.get(arms.get('3')) != 'Man' or labels.get(arms.get('6')) != 'Man' or set(arms) - {'3', '4', '6'}:
                    continue
                arm, stack = ['Man'], [arms['6']]
                while stack:
                    x = stack.pop()
                    arm.append(labels[x])
                    stack += [next(iter(gr.succ[l])) for l in gr.succ[x]]
                basic = Counter(map_to_basic(x, obfuscate_ptm = False) for x in arm)
                if arm.count('Man') == 2 and basic['HexNAc'] and set(basic) <= {'Hex', 'HexNAc', 'dHex', 'Neu5Ac', 'Neu5Gc'}:
                    _BISECT_IONS[glycan] = (composition_to_mass(basic) - WATER_MASS - PROTON_MASS, labels.get(arms.get('4')) == 'GlcNAc')
        ions = _BISECT_IONS[glycan]
        # a scan that stops below the D ion cannot read it
        if ions is not None and max(peaks) >= ions[0] - mass_tolerance:
            (d, _), (w, at) = (max(((i, mz) for mz, i in peaks.items() if abs(mz - t) <= mass_tolerance), default = (0, t)) for t in (ions[0], ions[0] - WATER_MASS))
            if d + w >= BISECT_MIN_SHARE * (max(peaks.values()) or 1):
                out['bisect'] = (round(float(at), 2), round(w / (d + w), 3), 'bisected' if w / (d + w) >= BISECT_D_SHARE else 'not bisected',
                                 (w / (d + w) >= BISECT_D_SHARE) == ions[1])
    for c in candidates:
        if c in explained and c != glycan:
            out['candidates'].append({'structure': c, 'support': [(round(mz, 2), round(rel, 3)) + explained[glycan][i][0][0] for i, (mz, rel) in enumerate(observed)
                                                               if explained[glycan][i][0] and not explained[c][i][1]],
                                      'against': [(round(mz, 2), round(rel, 3)) + explained[c][i][0][0] for i, (mz, rel) in enumerate(observed)
                                                  if not explained[glycan][i][1] and explained[c][i][0]]})
    return out


def hexnac_oxonium_ratio(fragment_masses, mass_threshold = 0.2, mass_threshold_ppm = 10):
    """The ratio of GlcNAc's to GalNAc's HexNAc oxonium ring fragments, (138 + 168) / (126 + 144), in a collisional MS2 spectrum\n
    | Arguments:
    | :-
    | fragment_masses (dict): a peak dictionary of m/z : intensity such as the peak_d of load_spectra_filepath
    | mass_threshold (float): fragment mass tolerance in Da, the tolerance of ion-trap spectra; default:0.2
    | mass_threshold_ppm (float): relative tolerance in ppm, applied on top of mass_threshold; None for low-resolution spectra; default:10\n
    | Returns:
    | :-
    | Returns the ratio (below 1 in 85% of one-HexNAc O-glycopeptides, GalNAc, median 0.56; above 2 in 77% of N-glycopeptides, GlcNAc, median 3.14), or None without 126 and 144
    """
    # The HexNAc oxonium ions of GlcNAc and GalNAc differ in their ring fragments: (138 + 168) / (126 + 144) was below 1 in 85% of the collisional spectra
    # of one-site O-glycopeptides with one HexNAc (GalNAc, median 0.56) and in 0.9% of N-glycopeptides (GlcNAc, median 3.14), above 2 in 77% of these and
    # 2% of those; electron-transfer spectra rarely record these ions
    mzs, ints = np.array(list(fragment_masses), dtype = float), np.array(list(fragment_masses.values()), dtype = float)
    ox = [ints[np.abs(mzs - m) <= (min(mass_threshold, m * mass_threshold_ppm / 1e6) if mass_threshold_ppm else mass_threshold)].sum()
          for m in (OXONIUM_IONS[k] for k in ('HexNAc-C2H4O2-H2O', 'HexNAc-CH2O-2H2O', 'HexNAc-C2H4O2', 'HexNAc-2H2O'))]
    return float((ox[1] + ox[3]) / (ox[0] + ox[2])) if ox[0] + ox[2] > 0 else None


# O-GlcNAc against O-GalNAc (Tn) on an O-glycopeptide with one HexNAc: its median hexnac_oxonium_ratio over its collisional spectra above GLCNAC_OXONIUM_RATIO calls GlcNAc,
# below GALNAC_OXONIUM_RATIO GalNAc, between them neither. Orbitrap HCD at 27-32% NCE: the 100 synthetic O-GlcNAc peptides of JPT SpikeMix PTM-Kit 57 in a budding-yeast digest
# (MSV000094604, stepped HCD 22.5/30/37.5), against Tn of HEK293 SimpleCells (COSMC knockout, PXD029885) and of purified mucin-domain glycoproteins (C1-INH, GP1b, TIM1, TIM3,
# TIM4; Malaker lab): per glycopeptide, GlcNAc median 2.15, 37 of 44 called GlcNAc and none GalNAc; Tn median 0.53, 158 of 174 called GalNAc and 2 GlcNAc (AUC 0.987)
GLCNAC_OXONIUM_RATIO = 1.5
GALNAC_OXONIUM_RATIO = 1.0


# Core fucose by its Y1 ion: a spectrum's ratio above CORE_FUCOSE_RATIO calls core fucose, on precursors of up to CORE_FUCOSE_MAX_CHARGE. On mouse brain Fut8
# knockouts (every fucose antennal) against the 594 fucosylated glycopeptides FUT8 makes (in the wild type, not the knockout, their defucosylated form in the knockout),
# HCD 20% / 33%: core called in 93.5% / 53.0% of decidable spectra, antennal in 0.9% / 1.0% (2+ 0.8% / 0.6%, 3+ 0.3% / 0.8%); at 4+ fucose migration calls antennal
# fucose core in 3.0% / 2.5%, at 5+ 6.7% / 2.6%. Lec1 Man(n)GlcNAc2Fuc (core by biology) at HCD 25%: 84% called. A glycopeptide's median over its spectra of up to 3+ at the
# lowest collision energy it was fragmented at: core 79.7% of 1,430 per run, antennal 0.76% of 1,840, Lec1 86% of 172
CORE_FUCOSE_RATIO = 0.1
CORE_FUCOSE_MAX_CHARGE = 3


def core_fucose_ratio(fragment_masses, peptide_mass, charge, mass_threshold_ppm = 20, min_share = 0.02):
    """The share of a glycopeptide's Y1 ion (peptide + HexNAc) that carries a fucose, Y1F / (Y1 + Y1F), in a collisional MS2 spectrum: core fucose's ion\n
    | Arguments:
    | :-
    | fragment_masses (dict): a peak dictionary of m/z : intensity such as the peak_d of load_spectra_filepath
    | peptide_mass (float): neutral mass of the peptide as its Y ions carry it (with its modifications, without labile side chains)
    | charge (int): precursor charge; Y1 and Y1F are summed over fragment charges 1+ to (charge - 1)+
    | mass_threshold_ppm (float): m/z tolerance in ppm; default:20
    | min_share (float): Y1 + Y1F as a share of the base peak below which the spectrum cannot tell; default:0.02\n
    | Returns:
    | :-
    | Returns the ratio, from 0 to 1 (above CORE_FUCOSE_RATIO for a core fucose, on precursors of up to CORE_FUCOSE_MAX_CHARGE), or None where Y1 + Y1F stay below min_share
    """
    # Antennal fucose migrates onto the Y1 ion in the collision cell, so Y1F alone is no core evidence (in 71% of a Fut8 knockout's fucosylated spectra at HCD 20%); its
    # share of the Y1 ion is: a core fucose sits on the Y1 ion itself, a migrated one on a small part of it
    mzs, ints = np.array(list(fragment_masses), dtype = float), np.array(list(fragment_masses.values()), dtype = float)
    if not len(ints) or ints.max() <= 0:
        return None
    charges = np.arange(1, max(int(charge), 2))
    hexnac, fucose = composition_to_mass({'HexNAc': 1}) - composition_to_mass({}), composition_to_mass({'dHex': 1}) - composition_to_mass({})
    def at(neutral):
        targets = (neutral + charges * PROTON_MASS) / charges
        return sum(ints[np.abs(mzs - t) <= t * mass_threshold_ppm * 1e-6].sum() for t in targets)
    y1, y1f = at(peptide_mass + hexnac), at(peptide_mass + hexnac + fucose)
    if y1 + y1f < min_share * ints.max():
        return None
    return float(y1f / (y1 + y1f))


# Bisecting GlcNAc by its Y ion: a glycopeptide's ratio above BISECTING_RATIO calls a bisecting GlcNAc, on precursors of up to BISECTING_MAX_CHARGE. Only a GlcNAc on the
# beta-Man makes peptide + HexNAc3Hex1, as an antenna's GlcNAc sits on an alpha-Man, so a Y ion that holds it holds two Hex. On IgG Fc, whose glycans are biantennary, so that
# HexNAc5 carries a bisecting GlcNAc and HexNAc4 none (pGlycoQuant IgG and serum runs, stepped HCD 30%, and Orbitrap Eclipse IgG runs, HCD 30%, of MSV000089484 and
# PXD039787; serum runs of PXD077279, HCD 28%), a glycopeptide's median over its spectra of up to 3+ that can tell, per run: bisected 94.6% of 148, not bisected 2.2% of 363,
# and the tri- and tetra-antennary glycans of liver-made plasma glycoproteins (transferrin, haptoglobin, alpha1-acid glycoprotein, and others), which carry no bisecting
# GlcNAc, 0 of 147. Per spectrum: 87.9% of 637, 1.4% of 2,968, and 0.7% of 414. A spectrum can tell where the four Y ions hold 2% of the base peak (bisected 61% of spectra
# of up to 3+, not bisected 78%, branched 31%)
BISECTING_RATIO = 0.2
BISECTING_MAX_CHARGE = 3


def bisecting_ratio(fragment_masses, peptide_mass, charge, mass_threshold_ppm = 20, min_share = 0.02):
    """The share of a glycopeptide's core Y ions that carry a bisecting GlcNAc, Y(HexNAc3Hex1) / (Y(HexNAc2Hex1) + Y(HexNAc3Hex1)), each with and without a core fucose, in a
    collisional MS2 spectrum\n
    | Arguments:
    | :-
    | fragment_masses (dict): a peak dictionary of m/z : intensity such as the peak_d of load_spectra_filepath
    | peptide_mass (float): neutral mass of the peptide as its Y ions carry it (with its modifications, without labile side chains)
    | charge (int): precursor charge; the Y ions are summed over fragment charges 1+ to (charge - 1)+
    | mass_threshold_ppm (float): m/z tolerance in ppm; default:20
    | min_share (float): the four Y ions as a share of the base peak below which the spectrum cannot tell; default:0.02\n
    | Returns:
    | :-
    | Returns the ratio, from 0 to 1 (above BISECTING_RATIO for a bisecting GlcNAc, on precursors of up to BISECTING_MAX_CHARGE), or None where the Y ions stay below min_share
    """
    mzs, ints = np.array(list(fragment_masses), dtype = float), np.array(list(fragment_masses.values()), dtype = float)
    if not len(ints) or ints.max() <= 0:
        return None
    charges = np.arange(1, max(int(charge), 2))
    water = composition_to_mass({})
    hexnac, hexose, fucose = (composition_to_mass({name: 1}) - water for name in ('HexNAc', 'Hex', 'dHex'))
    def at(neutral):
        targets = (neutral + charges * PROTON_MASS) / charges
        return sum(ints[np.abs(mzs - t) <= t * mass_threshold_ppm * 1e-6].sum() for t in targets)
    core = sum(at(peptide_mass + 2 * hexnac + hexose + f) for f in (0.0, fucose))
    bisected = sum(at(peptide_mass + 3 * hexnac + hexose + f) for f in (0.0, fucose))
    if core + bisected < min_share * ints.max():
        return None
    return float(bisected / (core + bisected))


# Antennal fucose by its B ion: a glycopeptide's ratio at or above ANTENNA_FUCOSE_RATIO calls antennal fucose, on a glycan with an antenna (three or more HexNAc) that holds
# two or more fucoses or whose one fucose is not called core (a single fucose sits on the core or on an antenna). On mouse brain Fut8 knockouts (every fucose antennal) against
# the single-fucose glycopeptides FUT8 makes (in the wild type, not the knockout, their defucosylated form in the knockout), a glycopeptide's median over its spectra of up to
# 3+ at the lowest collision energy it was fragmented at, per run: HCD 20% knockout single-fucose 77.2% of 689, two or more fucoses 94% of 124, core 0.30% of 665; HCD 33%
# knockout 5 of 1,054 and core 0 of 398 (the B ion falls apart at higher energy). IgG Fc single-fucose glycopeptides (core fucose only, by biology) at stepped HCD 30%: 0 of
# 534; Lec1 Man(n)GlcNAc2Fuc (core by biology) at HCD 25%: 0 of 136. Per spectrum at HCD 20% the ion's presence is no evidence (knockout 99.7%, core 94.9%: fucose migrates in
# the collision cell), its share is (AUC 0.973)
ANTENNA_FUCOSE_RATIO = 0.1


def antenna_fucose_ratio(fragment_masses, mass_threshold_ppm = 20, min_share = 0.02):
    """The share of a glycan's Hex-HexNAc B ion (an antenna's LacNAc, m/z 366.14) that carries a fucose, HexHexNAcdHex / (HexHexNAc + HexHexNAcdHex) (m/z 512.20), in a
    collisional MS2 spectrum: antennal fucose's ion\n
    | Arguments:
    | :-
    | fragment_masses (dict): a peak dictionary of m/z : intensity such as the peak_d of load_spectra_filepath
    | mass_threshold_ppm (float): m/z tolerance in ppm; default:20
    | min_share (float): the two B ions as a share of the base peak below which the spectrum cannot tell; default:0.02\n
    | Returns:
    | :-
    | Returns the ratio, from 0 to 1 (at or above ANTENNA_FUCOSE_RATIO for an antennal fucose), or None where the two B ions stay below min_share
    """
    # A core fucose migrates onto the antenna's B ion in the collision cell, so the ion alone is no antennal evidence (in 95% of core-fucosylated spectra at HCD 20%); its
    # share of the LacNAc B ion is: an antennal fucose sits on most of it, a migrated one on a small part
    mzs, ints = np.array(list(fragment_masses), dtype = float), np.array(list(fragment_masses.values()), dtype = float)
    if not len(ints) or ints.max() <= 0:
        return None
    at = lambda mz: ints[np.abs(mzs - mz) <= mz * mass_threshold_ppm * 1e-6].sum()
    lacnac, fucosylated = at(OXONIUM_IONS['HexHexNAc']), at(OXONIUM_IONS['HexHexNAcdHex'])
    if lacnac + fucosylated < min_share * ints.max():
        return None
    return float(fucosylated / (lacnac + fucosylated))


def alpha_gal_ratio(fragment_masses, mass_threshold_ppm = 20, min_share = 0.02):
    """The share of a glycan's LacNAc B ions that carry a second hexose, Hex2HexNAc / (HexHexNAc + Hex2HexNAc) (m/z 528.19 against 366.14), in a collisional MS2 spectrum: the
    alpha-Gal epitope's (Galalpha1-3Galbeta1-4GlcNAc) ion\n
    | Arguments:
    | :-
    | fragment_masses (dict): a peak dictionary of m/z : intensity such as the peak_d of load_spectra_filepath
    | mass_threshold_ppm (float): m/z tolerance in ppm; default:20
    | min_share (float): the two B ions as a share of the base peak below which the spectrum cannot tell; default:0.02\n
    | Returns:
    | :-
    | Returns the ratio, from 0 to 1, or None where the two B ions stay below min_share
    """
    # Gal-GlcNAc-Man, the B ion of a complex glycan's arm, has the mass of Gal-Gal-GlcNAc, so the ion alone is no alpha-Gal evidence: the function reads its share of the
    # LacNAc B ion
    mzs, ints = np.array(list(fragment_masses), dtype = float), np.array(list(fragment_masses.values()), dtype = float)
    if not len(ints) or ints.max() <= 0:
        return None
    at = lambda mz: ints[np.abs(mzs - mz) <= mz * mass_threshold_ppm * 1e-6].sum()
    lacnac, galactosylated = at(OXONIUM_IONS['HexHexNAc']), at(OXONIUM_IONS['Hex2HexNAc'])
    if lacnac + galactosylated < min_share * ints.max():
        return None
    return float(galactosylated / (lacnac + galactosylated))


# alpha2-3 sialic acid by its oxonium ions: a glycopeptide's share above ALPHA23_SIALIC_SHARE calls an alpha2-3-linked Neu5Ac, on precursors of SIALIC_LINKAGE_MIN_CHARGE
# and above (at 2+ the classes overlap on glycopeptides). Synthetic H5N4S2 on Asn, fully alpha2-3 against fully alpha2-6 (Reiding lab, MSV000091172; NCE 20-40%): median share
# at 2+ 0.41-0.43 against 0.17-0.31, per-spectrum AUC 1.000 on an Exploris 480, 0.80-0.87 on a Fusion; egg-yolk sialylglycopeptide (alpha2-6) 0.09-0.21. GLA from engineered
# CHO cells (Clausen lab, PXD013140; Fusion, HCD 27%): ST6GAL1 knock-in with St3gal4/6 knockout (alpha2-6) median 0.27, CHO without ST6GAL1 (alpha2-3 only) 0.50, higher in all
# 12 glycopeptides both carry. A glycopeptide's median over its spectra of 3+ and above, per run, above 0.4: GLA alpha2-3 85% of 88 called, GLA alpha2-6 2 of 20, IgG Fc
# (alpha2-6 by biology; stepped HCD 30%) 0 of 182. A glycan carrying one sialic acid of each linkage reads between the classes, so a call means it carries an alpha2-3 one
ALPHA23_SIALIC_SHARE = 0.4
SIALIC_LINKAGE_MIN_CHARGE = 3


def sialic_linkage_share(fragment_masses, mass_threshold_ppm = 20, min_share = 0.02):
    """The share of a sialylated glycan's oxonium signal that its Neu5Ac ions carry, (Neu5Ac-H2O + Neu5Ac) / (Neu5Ac-H2O + Neu5Ac + HexNAc + HexHexNAc) (m/z 274.09,
    292.10, 204.09, 366.14), in a collisional MS2 spectrum: alpha2-3-linked Neu5Ac yields more of its oxonium ions than alpha2-6-linked\n
    | Arguments:
    | :-
    | fragment_masses (dict): a peak dictionary of m/z : intensity such as the peak_d of load_spectra_filepath
    | mass_threshold_ppm (float): m/z tolerance in ppm; default:20
    | min_share (float): the four ions as a share of the base peak below which the spectrum cannot tell; default:0.02\n
    | Returns:
    | :-
    | Returns the share, from 0 to 1 (above ALPHA23_SIALIC_SHARE for an alpha2-3-linked Neu5Ac, on precursors of SIALIC_LINKAGE_MIN_CHARGE and above), or None where the four
    | ions stay below min_share
    """
    # The ratio of Neu5Ac-H2O to Neu5Ac does not tell the linkages apart (AUC 0.17-0.80 on the synthetic pair): a linkage changes how much sialic oxonium forms, not its water loss
    mzs, ints = np.array(list(fragment_masses), dtype = float), np.array(list(fragment_masses.values()), dtype = float)
    if not len(ints) or ints.max() <= 0:
        return None
    at = lambda mz: ints[np.abs(mzs - mz) <= mz * mass_threshold_ppm * 1e-6].sum()
    sialic = at(OXONIUM_IONS['Neu5Ac-H2O']) + at(OXONIUM_IONS['Neu5Ac'])
    total = sialic + at(OXONIUM_IONS['HexNAc']) + at(OXONIUM_IONS['HexHexNAc'])
    if total < min_share * ints.max():
        return None
    return float(sialic / total)


def rank_glycopeptide_structures(peptide, modification_str, fragment_masses, intensities = None, charge = 2, structures = None,
                                 fragmentation_method = None, mass_threshold = 0.2, mass_threshold_ppm = 10, kingdom = 'Animalia',
                                 top_n_peaks = 150, max_candidates = 100, o_glycan_root = 'GalNAc', hexnac_penalty = 0.5, **kwargs):
    """Ranks the candidate glycan structures of a glycoproteomics identification (peptide, modifications, glycan composition) by their fragment evidence in its MS2 spectrum\n
    | Arguments:
    | :-
    | peptide (string): amino acid sequence
    | modification_str (string): modifications as a search engine reports them, e.g., 'N5(HexNAc(4)Hex(5)Fuc(1));M2(Oxidation)' (see build_glycopeptide_input)
    | fragment_masses (list or dict): observed m/z values, or a peak dictionary of m/z : intensity such as the peak_d of load_spectra_filepath
    | intensities (list): intensities of the m/z values if fragment_masses is a list; default:None (all equal)
    | charge (int): precursor charge state; default:2
    | structures (list): candidate IUPAC-condensed structures, or one such list per glycan of a multiply glycosylated peptide; default:None (every glycowork database structure of each composition)
    | fragmentation_method (string): 'CID'/'HCD'/'ETD'/'ECD'/'EThcD'/'ETciD'/'EED'/'EDD'/'NETD'/'UVPD', e.g., the activation column of load_spectra_filepath; default:None (all peptide ion types)
    | mass_threshold (float): fragment mass tolerance in Da, the tolerance of ion-trap spectra; default:0.2
    | mass_threshold_ppm (float): relative tolerance in ppm, applied on top of mass_threshold; None for low-resolution spectra; default:10
    | kingdom (string): taxonomic kingdom of the database structures; default:'Animalia'
    | top_n_peaks (int): how many of the most intense peaks are scored; default:150
    | max_candidates (int): most candidates (structure combinations, for several glycans) to score, at ~1 s each for N-glycans; default:100
    | o_glycan_root (string): reducing-end residue the database candidates of an O-site need (GalNAc: mucin-type); a composition without such a candidate
    |                         keeps all; default:'GalNAc' (None for O-GlcNAc, O-Man or O-Fuc glycopeptides)
    | hexnac_penalty (float): factor on the score of candidates the HexNAc oxonium ions contradict (see 'oxonium_ratio'); default:0.5 (1 to ignore them)
    | **kwargs: passed on to CandyCrumbs, e.g., max_cleavages\n
    | Returns:
    | :-
    | Returns a dataframe with one row per candidate ('structures', one per glycan; candidates with residues CandyCrumbs has no tables for are left out),
    | best first, with 'score' (the product of the next three), 'rank' (candidates with identical fragment masses, such as linkage isomers, tie), 'explained'
    | (share of square-root intensity that CandyCrumbs annotates, weighted by the fragmentation prior of each annotation), 'direct_fragments' (share of the
    | candidate's single-cleavage fragments observed), 'hexnac_evidence' (hexnac_penalty for a candidate with GlcNAc when the oxonium ratio is below 1 and
    | for one without when it is above 2, among candidates that differ in having GlcNAc, else 1), 'oxonium_ratio' ((138 + 168) / (126 + 144) of the HexNAc
    | oxonium ions, None without 126 and 144), and 'missing_fragments' (singly protonated m/z of those the spectrum lacks at every charge)
    """
    if not isinstance(fragment_masses, dict):
        fragment_masses = dict(zip(fragment_masses, [1.0] * len(fragment_masses) if intensities is None else intensities))
    if not fragment_masses:
        raise ValueError("No peaks to score")
    oxonium_ratio = hexnac_oxonium_ratio(fragment_masses, mass_threshold = mass_threshold, mass_threshold_ppm = mass_threshold_ppm)
    hexnac = None if oxonium_ratio is None else 'GalNAc' if oxonium_ratio < 1 else 'GlcNAc' if oxonium_ratio > 2 else None
    # An accurate spectrum is scored deisotoped, as the app annotates it: the 13C peaks of the oxonium and Y ions are no fragments of their own, but took
    # chance labels from candidates with more residue kinds (ETD runs: database structures of every composition within 10 ppm and -1 to +2
    # isotopes of 516 spectra, the Byonic glycan ranked first 0.576 -> 0.584; CandyCrumbs told it from its isobar Neu5Gc + Fuc in HCD 0.45 -> 0.67)
    if mass_threshold_ppm:
        fragment_masses = deisotope_ms2(fragment_masses, max(abs(charge), 1), min(mass_threshold, 0.05), bound_isotope_ratio = True)
    peaks = sorted(fragment_masses.items(), key = lambda x: -x[1])[:top_n_peaks]
    # a spectrum without intensities (all zero) weighs its peaks equally
    weights = {float(mz): math.sqrt(i / peaks[0][1]) if peaks[0][1] > 0 else 1.0 for mz, i in peaks}
    observed = np.array(sorted(weights))
    input_dict = build_glycopeptide_input(peptide, modification_str)
    if not input_dict['glycans']:
        raise ValueError(f"'{modification_str}' contains no glycan")
    if structures is None:
        structures = []
        for comp, site in zip(input_dict['glycans'], input_dict['glycosites']):
            candidates = compositions_to_structures(comp, glycan_class = 'N' if peptide[site] == 'N' else 'O', kingdom = kingdom)
            candidates = list(candidates['glycan']) if len(candidates) else []
            # mucin-type O-glycans start with GalNAc; the database's other O-site candidates (Gal-rooted glycolipid-like ones, O-Man, O-Fuc, O-GlcNAc) were 7%
            # of those of the compositions of O-glycoprotease digests
            if o_glycan_root and peptide[site] != 'N':
                candidates = [g for g in candidates if re.sub(r'^.*[)\]]', '', g).startswith(o_glycan_root)] or candidates
            # a floating part would be placed at one arbitrary position, while its placed versions are candidates of their own
            structures.append([g for g in candidates if '{' not in g] or candidates)
    elif structures and isinstance(structures[0], str):
        structures = [structures]
    if len(structures) != len(input_dict['glycans']) or not all(structures):
        raise ValueError(f"Need candidate structures for each of the {len(input_dict['glycans'])} glycan(s) in '{modification_str}'")
    # every combination of the sites' candidates is scored, so two large sialylated N-glycans would take most of an hour
    if math.prod(len(x) for x in structures) > max_candidates:
        raise ValueError(f"{' x '.join(str(len(x)) for x in structures)} candidate combinations exceed max_candidates = {max_candidates}; pass "
                         f"fewer structures per glycan or raise max_candidates")
    # the peptide as its fragments carry it (fragment_residue_mass)
    pep_mass = sum(fragment_residue_mass(aa) for aa in input_dict['peptide']) + WATER_MASS
    rows = []
    for combo in product(*structures):
        graphs = [mono_graph_to_nx(glycan_to_graph_monos(g)) for g in combo]
        labels = [{n: map_to_basic(v, obfuscate_ptm = False) for n, v in node_attributes(gr, 'string_labels').items()} for gr in graphs]
        if any(v not in mono_attributes for lab in labels for v in lab.values()):
            continue
        res_masses = [{n: mono_attributes[v]['mass'][v] for n, v in lab.items()} for lab in labels]
        total = sum(sum(m.values()) for m in res_masses)
        # A structure predicts the products of each single glycosidic cleavage: the oxonium ion of a branch of up to three residues, and the
        # peptide with the rest at any charge. Absent ones count against it, as a LacdiNAc or Lewis x candidate then lacks 407 or 512
        expected = []
        for gr, m in zip(graphs, res_masses):
            for child, _ in gr.edges():
                branch = ancestors(gr, child) | {child}
                if len(branch) <= 3:
                    expected.append(np.array([sum(m[n] for n in branch) + PROTON_MASS]))
                expected.append((pep_mass + total - sum(m[n] for n in branch) + np.arange(1, abs(charge) + 1) * PROTON_MASS) /
                                np.arange(1, abs(charge) + 1))
        found = [check_masses(observed, mzs, np.minimum(mass_threshold, mzs * mass_threshold_ppm / 1e6) if mass_threshold_ppm else
                              mass_threshold).any() for mzs in expected]
        hits = CandyCrumbs({'peptide': input_dict['peptide'], 'glycans': list(combo), 'glycosites': input_dict['glycosites']},
                           list(weights), mass_threshold, charge = abs(charge), fragmentation_method = fragmentation_method,
                           mass_threshold_ppm = mass_threshold_ppm, **kwargs)
        annotations = {mz: hit['Domon-Costello nomenclatures'][0] for mz, hit in hits.items() if hit}
        # The Y ladder of a glycopeptide forms by consecutive glycosidic cleavages, so how many a Y ion needs is no evidence against a structure,
        # while an oxonium ion that needs more than its own cleavage is weaker evidence than a direct one
        explained = sum(weights[mz] * score_gp_prior(dc if 'No Peptide' in dc[0] else
                                                     [[y for y in sub if not re.fullmatch(r'[YZ]_\d+_[A-Za-z]+', y)] or ['M'] for sub in dc], charge)
                        for mz, dc in annotations.items()) / sum(weights.values())
        direct = np.mean(found) if found else 1.0
        rows.append([list(combo), explained * direct, explained, direct, sorted({round(float(mzs[0]), 4) for mzs, f in zip(expected, found) if not f})])
    if not rows:
        raise ValueError("None of the candidate structures consists of residues CandyCrumbs can fragment")
    # a generic HexNAc could be either, so the ratio only weighs candidates whose HexNAc are named
    glcnac = [None if any(re.search(r'HexNAc(?![a-z])', g) for g in row[0]) else any('GlcNAc' in g for g in row[0]) for row in rows]
    weighable = {x for x in glcnac if x is not None} == {True, False} and hexnac is not None
    for row, has_glcnac in zip(rows, glcnac):
        factor = hexnac_penalty if weighable and has_glcnac is not None and has_glcnac == (hexnac == 'GalNAc') else 1.0
        row[1] *= factor
        row[4:4] = [factor, oxonium_ratio]
    df_out = pd.DataFrame(rows, columns = ['structures', 'score', 'explained', 'direct_fragments', 'hexnac_evidence', 'oxonium_ratio', 'missing_fragments'])
    df_out = df_out.sort_values('score', ascending = False, kind = 'stable').reset_index(drop = True)
    df_out.insert(2, 'rank', df_out['score'].round(10).rank(ascending = False, method = 'min').astype(int))
    return df_out


def rank_glycopeptide_compositions(peptide, compositions, fragment_masses, intensities = None, charge = 2, glycosite = None, isotope_errors = None,
                                   fragmentation_method = None, mass_threshold = 0.2, mass_threshold_ppm = 10, top_n_peaks = 100, isotope_penalty = 0.2, **kwargs):
    """Ranks the glycan compositions that fit a glycopeptide's precursor (isobars such as Neu5Ac + Hex and Neu5Gc + Fuc, or compositions at other isotope
    errors of the precursor) by their fragment evidence in its MS2 spectrum\n
    | Arguments:
    | :-
    | peptide (string): amino acid sequence, in CandyCrunch's one-letter code (c, j, k, m, n, q for modified residues)
    | compositions (list): candidate compositions of the peptide's one glycan, as dicts or strings ('H5N4F1A1', 'Hex5HexNAc4Neu5Ac1')
    | fragment_masses (list or dict): observed m/z values, or a peak dictionary of m/z : intensity such as the peak_d of load_spectra_filepath
    | intensities (list): intensities of the m/z values if fragment_masses is a list; default:None (all equal)
    | charge (int): precursor charge state; default:2
    | glycosite (int): 0-based position of the glycosylated residue; default:None (the first site infer_glycosites finds). A peptide with several glycans
    |                  is ranked by its total composition on one of its sites: on 701 multi-site O-glycopeptide spectra that ranked the search engine's
    |                  composition first as often as scoring each candidate by its best distribution over the identified sites (two sites: ion-trap ETD
    |                  0.838 vs 0.848, EThcD 0.954 vs 0.949; three or four: equal), which costs one CandyCrumbs call per distribution (median 31, up to 1,620)
    | isotope_errors (list): per composition, how many isotope steps the precursor m/z is off for it (the m/z the instrument picked minus the composition's,
    |                        in 13C spacings); default:None (all 0)
    | fragmentation_method (string): 'CID'/'HCD'/'ETD'/'ECD'/'EThcD'/'ETciD', e.g., the activation column of load_spectra_filepath; default:None (all peptide ion types)
    | mass_threshold (float): fragment mass tolerance in Da, the tolerance of ion-trap spectra (at 0.5 Da a candidate one isotope heavier explains their
    |                         13C peaks and the 2+ ions); default:0.2
    | mass_threshold_ppm (float): relative tolerance in ppm, applied on top of mass_threshold; None for low-resolution spectra; default:10
    | top_n_peaks (int): how many of the most intense peaks are scored; default:100
    | isotope_penalty (float): what each isotope step of isotope_errors costs a candidate's score; default:0.2
    | **kwargs: passed on to CandyCrumbs; default max_cleavages 2\n
    | Returns:
    | :-
    | Returns a dataframe with one row per candidate, best first: 'composition', 'isotope_error', 'score' (explained x sialic_evidence, minus isotope_penalty
    | per isotope step), 'rank' (equal scores tie), 'explained' (share of the square-root intensity CandyCrumbs annotates), and 'sialic_evidence' (share of the candidate's
    | sialic acid kinds whose oxonium ion, B1 or B1 - H2O, is a peak; 1 without sialic acids)
    """
    if not isinstance(fragment_masses, dict):
        fragment_masses = dict(zip(fragment_masses, [1.0] * len(fragment_masses) if intensities is None else intensities))
    if not fragment_masses:
        raise ValueError("No peaks to score")
    # Accurate spectra are scored deisotoped, as the app annotates them: the 13C peaks of the oxonium and Y ions took chance labels from candidates with more
    # residue kinds; in ion-trap spectra deisotoping cost more than it gained
    # The sialic acid oxonium ions are looked up among the most intense peaks both as measured and deisotoped: deisotoping folds an intense peak into any
    # weak one an isotope spacing (of any charge up to the precursor's) below it, while it lifts a weak oxonium ion with its 13C peak into the top peaks
    raw_top = np.array(sorted(m for m, _ in sorted(fragment_masses.items(), key = lambda x: -x[1])[:top_n_peaks]))
    if mass_threshold_ppm:
        fragment_masses = deisotope_ms2(fragment_masses, max(abs(charge), 1), min(mass_threshold, 0.05), bound_isotope_ratio = True)
    peaks = sorted(fragment_masses.items(), key = lambda x: -x[1])[:top_n_peaks]
    weights = np.sqrt(np.maximum([i for _, i in peaks], 0)) if peaks[0][1] > 0 else np.ones(len(peaks))
    observed = np.array([m for m, _ in peaks])
    isotope_errors = [0] * len(compositions) if isotope_errors is None else list(isotope_errors)
    if len(isotope_errors) != len(compositions):
        raise ValueError(f"isotope_errors holds {len(isotope_errors)} values for {len(compositions)} compositions; give one per composition")
    kwargs.setdefault('max_cleavages', 2)
    rows = []
    for comp, isotope_error in zip(compositions, isotope_errors):
        comp = canonicalize_composition(comp) if isinstance(comp, str) else dict(comp)
        hits = CandyCrumbs({'peptide': peptide, 'glycans': [comp], 'glycosites': [] if glycosite is None else [glycosite]}, observed.tolist(), mass_threshold,
                           charge = abs(charge), intensities = [i for _, i in peaks], fragmentation_method = fragmentation_method,
                           mass_threshold_ppm = mass_threshold_ppm, **kwargs)
        explained = float(weights[[hits.get(m) is not None for m in observed]].sum() / weights.sum())
        # The explained share alone rewards compositions with more residue kinds (more fragments, more chance matches) and knows no missing ion: in
        # glycopeptide runs with search-engine identifications it chose Neu5Gc + Fuc over the identified glycan's isobar Neu5Ac + Hex in 55% (HCD) to 74% (EThcD) of spectra, while every
        # sialic acid kind there showed its oxonium ion (Neu5Ac 292/274 in 97% of HCD, 56% of EThcD and 85% of ion-trap ETD spectra of sialylated
        # glycopeptides, 1% of the others; Neu5Gc's never). Weighted by it, the identified glycan won 0.98 (HCD), 0.77 (EThcD) and 0.93 (ion-trap ETD) of
        # these isobars; Fuc and Hex oxonium ions are too rare (0 and 64% in HCD) to count. With candidates from the reader's precursor m/z at isotope errors
        # -1..+2 (1,206 spectra, 51 of them still on a 13C peak) the identified glycan came first in 0.948, against 0.890 by the isotope error alone and 0.865 by
        # explained share alone; the isotope penalty scanned 0-0.3 (0.05: 0.911, 0.1: 0.931, 0.2: 0.948, 0.3: 0.953, the 13C-picked spectra 0.745 from 0.1 on)
        sialic = [r for r in ('Neu5Ac', 'Neu5Gc', 'Neu5Az', 'Neu5Gly') if comp.get(r)]
        found = [check_masses(np.union1d(observed, raw_top), np.array([mono_attributes[r]['mass'][r] + PROTON_MASS - d for d in (0, WATER_MASS)]), np.minimum(
            mass_threshold, (mono_attributes[r]['mass'][r] + PROTON_MASS) * mass_threshold_ppm / 1e6) if mass_threshold_ppm else mass_threshold).any() for r in sialic]
        evidence = float(np.mean(found)) if sialic else 1.0
        rows.append([comp, isotope_error, explained * evidence - isotope_penalty * abs(isotope_error), explained, evidence])
    # best first, ties in the order given; a composition ranks behind those with a higher score at ten decimals
    rows.sort(key = lambda r: (-r[2], -r[3]))
    scores = np.round(np.array([r[2] for r in rows], dtype = float), 10)
    return pd.DataFrame({'composition': [r[0] for r in rows], 'isotope_error': [r[1] for r in rows], 'score': [r[2] for r in rows],
                         'rank': (1 + (scores[None, :] > scores[:, None]).sum(axis = 1)).astype(int), 'explained': [r[3] for r in rows], 'sialic_evidence': [r[4] for r in rows]})


# O-glycoproteases that cut N-terminal to a glycosylated Ser/Thr, so that their peptides carry a glycan on the first residue
N_TERMINAL_O_GLYCOPROTEASES = {'IMPa', 'OgpA', 'OpeRATOR', 'SmE'}
# How often each glycan sits on one Ser/Thr: the 3,352 localized sites of the Malaker lab's validated O-glycopeptides (TIM1, TIM3, TIM4, GP1b, and C1-INH; IMPa, OgpA, SmE,
# and trypsin digests, with and without sialidase). Mucin-type cores dominate (Tn, T, sialyl-T, core 2), so a split of a total composition into one glycan per site leans to
# them where the site ions leave it open; each glycan of a placement adds O_SITE_PRIOR_WEIGHT x its log frequency (a glycan never seen counted as half). Learned on four of
# the five proteins and tested on the fifth, at glycopeptide level, the validated placement came first in 0.717 of 449 glycopeptides (0.670 without it; chance 0.32)
O_SITE_GLYCANS = {'H1N1': 910, 'N1': 846, 'H1N1A1': 420, 'H2N2': 360, 'H1N1A2': 209, 'H2N2A2': 137, 'H2N2A1': 122, 'H2N2F1A1': 65, 'H1N2': 59, 'H1N2A1': 38, 'H2N2F1': 37,
                  'H1N1F1': 35, 'N2': 32, 'H2N2F1A2': 20, 'H1N3A1': 15, 'H2N3F1A1': 9, 'H2N2A3': 9, 'N1A1': 7, 'H1N2F1': 5, 'H1N3': 5, 'H2N3F1': 4, 'H1N3F1': 4, 'H1N3F1A1': 4}
O_SITE_PRIOR_WEIGHT = 0.01
# How often a Ser or Thr of these peptides carries a glycan at all (sites occupied, sites), from the same validated O-glycopeptides' fully localized placements. The site prior
# above is the frequency of a glycan given that its site is occupied, so alone it charged every further glycan its log frequency and an empty site nothing, and a total such as
# H2N2 stayed one core 2 where the paired scans' ions between two Thr sides with two T antigens (68 glycopeptides with one curated placement and two glycans, all read as one).
# Each occupied site adds O_OCCUPANCY_WEIGHT x the log odds of its residue. Learned on four of the five proteins and tested on the fifth (5,919 glycopeptides of 34 samples):
# the validated placement first in 0.759 of 903 glycopeptides with several placements (0.720 without; weight 0.01: 0.761, 0.02: 0.743), and the collisional HexNAc oxonium
# ratio at glycopeptide level (75th percentile < 0.6: no GlcNAc; 25th percentile > 5: a GlcNAc) contradicting the best placement's glycans in 28 glycopeptides (39 without;
# 0.01: 33, 0.02: 49); the O-glycoprotease cut, 0 either way. Thr with Pro at +3 (0.96-0.98 occupied) ranks as Thr alone
O_SITE_OCCUPANCY = {'S': (357, 1104), 'T': (2002, 2524)}
O_OCCUPANCY_WEIGHT = 0.005
# Oxonium ions only a glycan of two or more HexNAc makes (HexNAc2, HexHexNAc2, Hex2HexNAc2, and their Neu5Ac forms); two glycans of one HexNAc each, on two sites, never
# make them. In the collisional scans of the Malaker lab's 34 O-glycoprotein samples one of them above 1% of the base peak (10 ppm) sits in 29% of spectra whose total
# composition must hold such a glycan and in 1.0% of spectra with one HexNAc (HexNAc-only totals, Tn on several sites, 0.8-3.9%; adjacent Ser/Thr no more often); the
# electron-activated scans hold them in 7.1% of one-HexNAc spectra, so only collisional scans count
EXTENDED_OXONIUM = np.array(sorted(composition_to_mass(c) - calculate_adduct_mass('H2O') + PROTON_MASS for c in (
    {'HexNAc': 2}, {'Hex': 1, 'HexNAc': 2}, {'Hex': 2, 'HexNAc': 2}, {'HexNAc': 2, 'Neu5Ac': 1}, {'Hex': 1, 'HexNAc': 2, 'Neu5Ac': 1}, {'Hex': 2, 'HexNAc': 2, 'Neu5Ac': 1})))


# The glycans without HexNAc that start an O-glycan on a Ser/Thr: a single Hex (O-mannose, O-glucose) or a single Fuc (O-fucose); a single Hex on a Trp is C-mannose
INITIATING_MONOSACCHARIDES = [{'Hex': 1}, {'dHex': 1}]


def glycan_splits(composition, glycan_space, max_glycans = 4, glycan_class = 'O'):
    """Lists the ways a glycopeptide's total composition is made of glycans of a glycan space, one glycan per occupied site\n
    | Arguments:
    | :-
    | composition (dict or string): the total glycan composition, e.g., {'Hex': 2, 'HexNAc': 2} or 'H2N2'
    | glycan_space (list): the glycans a site can carry, as composition dicts
    | max_glycans (int): most glycans in a split; default:4
    | glycan_class (string): with 'O', only glycans holding a HexNAc (the GalNAc of mucin-type O-glycans) take part, as glycowork's mammalian O-glycans also hold
    |                        compositions without one (H2A2, H1), which otherwise made splits such as H2A2 + N1 + N1 for H2N2A2 and lifted localization by chance; a single
    |                        Hex or Fuc (INITIATING_MONOSACCHARIDES: O-mannose, C-mannose on a Trp, O-fucose) joins them only for a total they cannot make; default:'O'\n
    | Returns:
    | :-
    | Returns a list of splits, each a tuple of canonical composition strings in the order of glycan_space
    """
    total = canonicalize_composition(composition) if isinstance(composition, str) else dict(composition)
    keys = sorted(set(total) | {r for g in glycan_space for r in g})
    want = np.array([total.get(r, 0) for r in keys])
    parts = np.array([[g.get(r, 0) for r in keys] for g in glycan_space]).reshape(len(glycan_space), len(keys))
    usable = (parts <= want).all(axis = 1) & (parts.sum(axis = 1) > 0)
    initiating = np.array([{r: v for r, v in g.items() if v} in INITIATING_MONOSACCHARIDES for g in glycan_space], dtype = bool)
    if glycan_class == 'O':
        usable &= np.array([g.get('HexNAc', 0) > 0 for g in glycan_space], dtype = bool)
    names = {j: canonicalize_composition(dict(glycan_space[j]), as_string = True) for j in np.flatnonzero(usable | initiating)}
    out = []

    def grow(rest, start, chosen, fit):
        if not rest.any():
            out.append(tuple(names[j] for j in chosen))
            return
        if len(chosen) == max_glycans:
            return
        for j in fit[fit >= start]:
            if (parts[j] <= rest).all():
                grow(rest - parts[j], j, chosen + [j], fit)

    grow(want, 0, [], np.flatnonzero(usable))
    if glycan_class == 'O' and not out:
        grow(want, 0, [], np.flatnonzero(usable | (initiating & (parts <= want).all(axis = 1))))
    return out


def rank_glycopeptide_sites(peptide, glycans, fragment_masses, intensities = None, charge = 2, candidate_sites = None, glycan_class = None,
                            fragmentation_method = None, mass_threshold = 0.2, mass_threshold_ppm = 10, top_n_peaks = None, protease = None, prior_weight = 0.1,
                            glycan_space = None, site_prior_weight = None, collisional_masses = None, extended_weight = 0.2, margin = 0.02, max_placements = 200000,
                            n_term_modification = None, occupancy_weight = None):
    """Ranks the placements of a glycopeptide's glycans on its candidate sites by the site-determining ions of its MS2 spectra, the backbone ions (c/z with
    electron transfer, b/y with collisional activation) that carry every glycan whose site they cover, plus priors from the protease, from how often each glycan
    sits on a site, and from the oxonium ions of its collisional scans\n
    | Arguments:
    | :-
    | peptide (string): amino acid sequence, in CandyCrunch's one-letter code (b, c, j, k, m, n, o, q, u, x, z for modified residues)
    | glycans (list): the glycans to place, one per occupied site, as compositions (dicts or strings, 'H1N1A1') or IUPAC-condensed structures; with glycan_space,
    |                 their sum is the total composition, and every split of it into glycans of glycan_space is placed
    | fragment_masses (list or dict): observed m/z values, a peak dictionary of m/z : intensity such as the peak_d of load_spectra_filepath, or a list of peak
    |                                 dictionaries (several spectra of the glycopeptide, scored apart and averaged)
    | intensities (list): intensities of the m/z values if fragment_masses is a list of m/z; default:None (all equal)
    | charge (int or list): precursor charge state, one per spectrum with several; default:2
    | candidate_sites (list): 0-based positions the glycans can occupy; a Trp among them takes a single Hex (C-mannose) and no other glycan; default:None (those
    |                         infer_glycosites finds for glycan_class)
    | glycan_class (string): 'N' or 'O', for the default candidate sites and the site prior; default:None (both)
    | fragmentation_method (string or list): 'CID'/'HCD' (b/y ions), 'ETD'/'ECD' (c/z ions), 'EThcD'/'ETciD' (both), one per spectrum with several; default:None (both)
    | mass_threshold (float or list): fragment tolerance in Da, used where mass_threshold_ppm is None (ion-trap spectra); default:0.2
    | mass_threshold_ppm (float or list): fragment tolerance in ppm for accurate spectra, which are scored deisotoped; None for low-resolution spectra; default:10
    | top_n_peaks (int): how many of the most intense peaks are scored; default:None (100 of an accurate spectrum, 200 of a low-resolution one)
    | protease (string): the protease that made the peptide; with one of N_TERMINAL_O_GLYCOPROTEASES (IMPa, OgpA/OpeRATOR, SmE), a placement with a glycan
    |                    on the first residue gains prior_weight; default:None (no prior)
    | prior_weight (float): what the protease prior adds to a placement's score; default:0.1
    | glycan_space (list): the glycans a site can carry, as composition dicts; given, the glycans are split anew (glycan_splits); default:None
    | site_prior_weight (float): what each glycan of a placement adds per unit of its log frequency on a site (O_SITE_GLYCANS); default:None (O_SITE_PRIOR_WEIGHT for
    |                            glycan_class 'O', else 0)
    | occupancy_weight (float): what each occupied Ser or Thr adds per unit of the log odds that its residue carries a glycan (O_SITE_OCCUPANCY), where the glycans hold
    |                           two or more HexNAc between them (how many glycans they are is open); default:None (O_OCCUPANCY_WEIGHT for glycan_class 'O', else 0)
    | collisional_masses (list): peak dictionaries of the glycopeptide's collisional (HCD) scans; a placement with a glycan of two or more HexNAc gains extended_weight x
    |                            the share of them holding an oxonium ion only such a glycan makes (EXTENDED_OXONIUM, 1% of the base peak or more, 10 ppm); default:None
    | extended_weight (float): see collisional_masses; default:0.2
    | margin (float): how far the best placement's site ions must lead every other placement's for it to be localized; default:0.02
    | max_placements (int): most placements to score; with glycan_space, the splits with the fewest glycans that fit are kept; default:200000
    | n_term_modification (string or float): a modification of the peptide's N-terminal amine, by Unimod name (e.g., 'Dimethyl', 'Carbamidomethyl') or mass, which the
    |                                        N-terminal ions (b, c) and the precursor carry; default:None\n
    | Returns:
    | :-
    | Returns a dataframe with one row per placement, best first: 'glycosites' (0-based positions), 'glycans' (in the order of glycosites), 'score' (site_ions
    | plus prior), 'rank' (equal scores tie), 'site_ions' (share of the square-root intensity of the top peaks explained by backbone ions carrying every glycan whose
    | site they cover, averaged over the spectra), and 'prior'; its attrs hold 'gap' (the best score's lead over the next), 'evidence' (how far the best placement's
    | site ions lead every other placement's), and 'localization' ('single_site' with one placement, 'localized' where evidence exceeds margin, else 'ambiguous';
    | priors rank, only site ions localize)
    """
    # Every placement is scored at once, each distinct site ion matched once a spectrum (6,307 O-glycopeptides of six samples in 203 s, the slowest in 8.5 s; matching every
    # placement's own ions took 825 s and 68 s, identical placements), where annotating each placement with CandyCrumbs took 10-30 ms. On 1,764 spectra of the Malaker lab's O-glycopeptides whose curated placement is the only one (six IMPa, OgpA, and SmE samples, glycans given, at most 40
    # placements), the curated placement ranks first in 0.716 of orbitrap EThcD and 0.748 of ion-trap ETD spectra, 0.844 and 0.865 with the protease prior (CandyCrumbs
    # annotation: 0.717, 0.704, 0.848, 0.850); ion-trap spectra are scored on 200 peaks (100: 0.716 and 0.840, 300 as 200). Orbitrap spectra are deisotoped with bounded
    # isotope ratios: undeisotoped they rank 0.728 but localize less (0.383 of spectra at a margin of 0.02, 0.984 right) and localize another peptide's spectra more (2.5%,
    # deisotoped 2.2%), while bounded deisotoping localizes 0.455 at 0.978 (unbounded 0.456 at 0.976 and 1.5%, ranking 0.709). Held out by protein at glycopeptide level
    # 0.717 of 449 with the site prior. An ion within twice the tolerance of the charge-reduced precursor (1+ .. (z - 1)+, -1 to +2 H) minus any part
    # of the total composition is no site evidence, as that peak is the precursor's (C1-INH TSSSSQDPESLQDR: z11 with sialyl-T sits 19 ppm from the charge-reduced
    # precursor - Neu5Ac): placements an O-glycoprotease's cut decides right in 99.8% (98.3% without). Of 474 validated O-glycopeptides found at 1% glycopeptide FDR with
    # several placements, 25% are localized at a margin of 0.02, 0.901 of those right (another peptide's spectra localize 4.7%). The protease prior of 0.1 ranked 0.82 of
    # O-glycoprotease peptides first (0.05: 0.81, 0.2 as 0.1); StcE, which does not cut at the glycosite, gets none. The extended-oxonium prior of 0.2 took the placements
    # the collisional HexNAc oxonium ratio refutes (a GlcNAc, never a mucin-type core, split into Tn, T, and sialyl-T) from 293 to 155 spectra of 83,757 (0.1: 201, 0.5: 154)
    spectra = fragment_masses if isinstance(fragment_masses, list) and fragment_masses and isinstance(fragment_masses[0], dict) else [fragment_masses]
    n = len(spectra)
    charges, thresholds, thresholds_ppm, methods = [v if isinstance(v, list) else [v] * n for v in (charge, mass_threshold, mass_threshold_ppm, fragmentation_method)]
    spectra = [s if isinstance(s, dict) else dict(zip(s, [1.0] * len(s) if intensities is None else intensities)) for s in spectra]
    if not any(spectra):
        raise ValueError("No peaks to score")
    if not glycans:
        raise ValueError("No glycans to place")
    sites = sorted(infer_glycosites(peptide, glycan_class = glycan_class) if candidate_sites is None else candidate_sites)
    # a composition is placed by its canonical string, so that equal glycans swapped between sites are one placement
    keys = [canonicalize_composition(g if isinstance(g, dict) else canonicalize_composition(g), as_string = True) if isinstance(g, dict) or is_composition(g) else g for g in glycans]
    by_key = dict(zip(keys, glycans))
    composition_of = {k: canonicalize_composition(k) if isinstance(g, dict) or is_composition(g) else glycan_to_composition(g) for k, g in zip(keys, glycans)}
    if glycan_space is not None:
        total = Counter()
        for k in keys:
            total.update(composition_of[k])
        # a total of hexoses alone can be one O-mannose on each of up to seven Ser/Thr (cadherin repeats) or C-mannoses on Trp, each a glycan of its own
        most = min(int(total.get('Hex', 0)) if set(k for k, v in total.items() if v) == {'Hex'} else 4, len(sites))
        splits = sorted([s for s in glycan_splits(dict(total), glycan_space, max_glycans = max(most, min(4, len(sites))), glycan_class = glycan_class) if len(s) <= len(sites)], key = len)
    else:
        if len(sites) < len(glycans):
            raise ValueError(f"{len(glycans)} glycans do not fit on the {len(sites)} candidate sites of {peptide}")
        n_placements = math.comb(len(sites), len(keys)) * math.factorial(len(keys)) // math.prod(math.factorial(v) for v in Counter(keys).values())
        if n_placements > max_placements:
            raise ValueError(f"{n_placements} placements exceed max_placements = {max_placements}; pass fewer candidate_sites or raise max_placements")
        splits = [tuple(keys)]
    placements = []
    for split in splits:
        count = math.comb(len(sites), len(split)) * math.factorial(len(split)) // math.prod(math.factorial(v) for v in Counter(split).values())
        if len(placements) + count > max_placements and placements:
            break
        placements += sorted({tuple(sorted(zip(positions, order))) for positions in combinations(sites, len(split)) for order in permutations(split)})
    if not placements:
        raise ValueError(f"No placement of {glycans} on the candidate sites of {peptide}")
    placed = {k for p in placements for _, k in p}
    composition_of |= {k: canonicalize_composition(k) for k in placed - composition_of.keys()}
    # a Trp carries a C-mannose, a single Hex, and nothing else
    if any(peptide[s] == 'W' for s in sites):
        placements = [p for p in placements if all(peptide[s] != 'W' or composition_of[k] == {'Hex': 1} for s, k in p)]
        if not placements:
            raise ValueError(f"No placement of {glycans} on the candidate sites of {peptide}")
    mass = {k: composition_to_mass(composition_of[k]) - WATER_MASS for k in placed}
    on_residue = np.zeros((len(placements), len(peptide)))
    for i, placement in enumerate(placements):
        for site, k in placement:
            on_residue[i, site] = mass[k]
    total = Counter()
    for _, k in placements[0]:
        total.update(composition_of[k])
    names = [k for k, v in total.items() if v > 0]
    losses = np.unique(np.array(list(product(*[range(total[k] + 1) for k in names])), dtype = np.float64).reshape(-1, len(names)) @ np.array([composition_to_mass({k: 1}) - WATER_MASS for k in names]))
    n_term = peptide_modification_mass(n_term_modification) if n_term_modification is not None else 0.0
    ladder = backbone_ions([fragment_residue_mass(r) for r in peptide], n_term = n_term)
    b_ion, c_ion, y_ion, z_ion = (ladder[k] + PROTON_MASS for k in 'bcyz')
    # the charge-reduced precursor keeps every side chain, a labile one too
    neutral = sum(AA_masses[r] for r in peptide) + n_term + WATER_MASS + float(on_residue[0].sum())
    shares = np.zeros((n, len(placements)))
    # an ion depends only on its cleavage and the glycan mass on its side of it, which takes few values over all placements: each such ion is matched once a spectrum, and a
    # placement gathers its ions' peaks by the codes of its glycan masses (the same ions, peaks, and sums as matching every placement's ions)
    on_n = np.cumsum(on_residue, axis = 1)[:, :-1]
    on_c = on_residue.sum(axis = 1, keepdims = True) - on_n
    n_values, n_code = np.unique(on_n, return_inverse = True)
    c_values, c_code = np.unique(on_c, return_inverse = True)
    n_code, c_code = n_code.reshape(on_n.shape), c_code.reshape(on_c.shape)
    cleavages = np.arange(len(peptide) - 1)
    for s, (peaks, z, tolerance_da, ppm, method) in enumerate(zip(spectra, charges, thresholds, thresholds_ppm, methods)):
        z = max(abs(int(z)), 1)
        top = sorted((deisotope_ms2(peaks, z, 0.05, bound_isotope_ratio = True) if ppm else peaks).items(), key = lambda p: -p[1])[:top_n_peaks or (100 if ppm else 200)]
        if not top:
            continue
        mz = np.array([m for m, _ in top])
        weight = np.sqrt(np.maximum([i for _, i in top], 0.0))
        order = np.argsort(mz)
        mz, weight = mz[order], weight[order] / max(weight.sum(), 1e-300)
        electron, collisional = method not in ('CID', 'HCD'), method not in ('ETD', 'ECD')
        fragment_charges = np.arange(1, max(z - 1, 1) + 1)
        shadows = np.sort(((neutral - losses)[:, None, None] + fragment_charges[None, :, None] * PROTON_MASS + np.arange(-1, 3)[None, None, :] * HYDROGEN_MASS) / fragment_charges[None, :, None], axis = None)
        tolerance = ppm if ppm else tolerance_da
        peaks_of = []
        series = ([(c_ion, n_values, n_code)] if electron else []) + ([(b_ion, n_values, n_code)] if collisional else []) + \
                 ([(z_ion, c_values, c_code), (z_ion + HYDROGEN_MASS, c_values, c_code)] if electron else []) + ([(y_ion, c_values, c_code)] if collisional else [])
        for base, values, code in series:
            flat = (((base[:, None] + values[None, :])[:, :, None] + (fragment_charges - 1) * PROTON_MASS) / fragment_charges).ravel()
            # an ion that a charge-reduced precursor's peak explains matches nothing (NaN)
            flat[match_peaks(flat, shadows, 2 * tolerance, bool(ppm))[0]] = np.nan
            ok, nearest = match_peaks(flat, mz, tolerance, bool(ppm))
            peaks_of.append((np.where(ok, nearest, -1).reshape(len(base), len(values), len(fragment_charges)), code))
        for start in range(0, len(placements), 4000):
            found = np.sort(np.concatenate([table[cleavages, code[start:start + 4000]].reshape(len(code[start:start + 4000]), -1) for table, code in peaks_of], axis = 1), axis = 1)
            keep = (found >= 0) & np.concatenate([np.ones((len(found), 1), dtype = bool), found[:, 1:] != found[:, :-1]], axis = 1)
            rows_of = np.broadcast_to(np.arange(len(found))[:, None], found.shape)[keep]
            shares[s, start:start + 4000] = np.bincount(rows_of, weights = weight[found[keep]], minlength = len(found))
    site_ions = shares.mean(axis = 0)
    if site_prior_weight is None:
        site_prior_weight = O_SITE_PRIOR_WEIGHT if glycan_class == 'O' else 0.0
    seen = sum(O_SITE_GLYCANS.values())
    canonical = {k: canonicalize_composition(composition_of[k], as_string = True) for k in placed}
    prior = np.array([sum(math.log(O_SITE_GLYCANS.get(canonical[k], 0.5) / seen) for _, k in p) for p in placements]) * site_prior_weight
    if occupancy_weight is None:
        occupancy_weight = O_OCCUPANCY_WEIGHT if glycan_class == 'O' else 0.0
    if occupancy_weight and sum(composition_of[k].get('HexNAc', 0) for _, k in placements[0]) >= 2:
        odds = {r: math.log(occupied / (sites - occupied)) for r, (occupied, sites) in O_SITE_OCCUPANCY.items()}
        prior += occupancy_weight * np.array([sum(odds.get(peptide[s], 0.0) for s, _ in p) for p in placements])
    if protease in N_TERMINAL_O_GLYCOPROTEASES:
        prior += np.array([prior_weight if p[0][0] == 0 else 0.0 for p in placements])
    if collisional_masses:
        held = []
        for peaks in collisional_masses:
            mz, it = np.fromiter(peaks.keys(), dtype = np.float64, count = len(peaks)), np.fromiter(peaks.values(), dtype = np.float64, count = len(peaks))
            held.append(bool(len(it)) and any(it[np.abs(mz - m) <= m * 10e-6].sum() >= 0.01 * it.max() for m in EXTENDED_OXONIUM))
        held = float(np.mean(held))
        if held > 0:
            extended = {k for p in placements for _, k in p if composition_of[k].get('HexNAc', 0) >= 2}
            prior += extended_weight * held * np.array([any(k in extended for _, k in p) for p in placements], dtype = float)
    score = site_ions + prior
    order = np.argsort(-score, kind = 'stable')
    df_out = pd.DataFrame({'glycosites': [[s for s, _ in placements[i]] for i in order], 'glycans': [[by_key.get(k, k) for _, k in placements[i]] for i in order],
                           'score': score[order], 'site_ions': site_ions[order], 'prior': prior[order]})
    df_out.insert(3, 'rank', df_out['score'].round(10).rank(ascending = False, method = 'min').astype(int))
    evidence = float(site_ions[order[0]] - np.delete(site_ions, order[0]).max()) if len(order) > 1 else float('inf')
    df_out.attrs = {'gap': float(score[order[0]] - score[order[1]]) if len(order) > 1 else float('inf'), 'evidence': evidence,
                    'localization': 'single_site' if len(order) == 1 else 'localized' if evidence > margin else 'ambiguous'}
    return df_out


def get_fragment_mass(glycan, fragment, charge = -1, mass_tag = None, sample_prep = 'underivatized', max_cleavages = 3, sialic_derivatization = None):
    """Calculates the theoretical m/z of a named fragment; the inverse of CandyCrumbs\n
    | Arguments:
    | :-
    | glycan (string): glycan in IUPAC-condensed format
    | fragment (string/list): fragment in Domon-Costello nomenclature, either compact ("0,2A5a", "B1a/M-H2O", "Y1a/M+H", "M+2Na", "HSO4") or as the list
    |                         CandyCrumbs returns (['02A_5_Alpha'], ['Y_1_Alpha', 'M_+H'], ['I_HSO4'])
    | charge (int): charge state of the fragment ion, sign sets the ion mode; default:-1
    | mass_tag (float): mass of the glycan label or reducing end modification; default:None (alditol, 2 H)
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated
    | max_cleavages (int): maximum number of allowed concurrent fragmentations; default:3
    | sialic_derivatization (string or tuple): linkage-specific sialic acid derivatization, as in CandyCrumbs; default:None\n
    | Returns:
    | :-
    | Returns the m/z of the fragment, or None if it cannot exist on this glycan
    """
    if sialic_derivatization is not None:
        if sample_prep in ('permethylated', 'deuteropermethylated') and 'lactone' in (SIALIC_DERIVATIZATIONS.get(sialic_derivatization, ()) if isinstance(sialic_derivatization, str) else sialic_derivatization):
            raise ValueError(f"A lactone does not survive permethylation; give the product its sialic acids end up as, e.g., ('dimethylamide', 'methyl ester') instead of {sialic_derivatization!r}.")
        glycan = derivatize_carboxyls(glycan, sialic_derivatization)
    if isinstance(fragment, str):
        cuts = []
        # a + separates fragment names, except in front of an adduct (M+Na, M+2Na, or M_+Na as CandyCrumbs writes it) or a hydrogen atom (M+H)
        for part in re.split(r'[/;]|\+(?!\d*(?:' + '|'.join(x[1:] for x in ADDUCT_GLOBAL_MODS | HYDROGEN_ATOMS) + r')(?![a-z]))', fragment.replace(' ', '')):
            if part.removeprefix('I_') in SMALL_IONS:
                cuts.append('I_' + part.removeprefix('I_'))
                continue
            if part[0] in 'Mm':
                # a compact modification (M-H2O, M+2Na, M-H) becomes CandyCrumbs' token (H2O, 2+Na, -H), and one written as that token (M_2+Na) stays
                terms = re.findall(r'([+-])(\d*)([A-Z][A-Za-z0-9]*)', part[1:])
                if part[1:2] == '_' or not terms:
                    mod = part[2:] if part[1:2] == '_' else part[1:].lstrip('-')
                else:
                    mod = combine_global_mods([sign + name if sign == '+' or name == 'H' else name for sign, count, name in terms for _ in range(int(count or 1))])
                if mod:
                    cuts.append(f"M_{mod}")
                continue
            # (a cross-ring may end in the chains of the children it loses, '0,3A2a_b' or '03A_2_Alpha_Beta-Gamma')
            m = re.fullmatch(r'(\d),?(\d)?([ABCXYZabcxyz])_?(\d+)_?([A-Za-z]+)(?:_([A-Za-z]+(?:-[A-Za-z]+)*))?', part) if part[0].isdigit() else re.fullmatch(r'()()([ABCXYZabcxyz])_?(\d+)_?([A-Za-z]+)()', part)
            if not m:
                raise ValueError(f"Could not parse fragment name '{part}'")
            ring_1, ring_2, cut_type, cut_num, *chains = m.groups()
            named = []
            for chain in [chains[0]] + (chains[1].split('-') if chains[1] else []):
                chain = chain.capitalize()
                chain_idx = ord(chain.lower()) - 97 if len(chain) == 1 else -1
                if chain not in ranks and not 0 <= chain_idx < len(ranks):
                    raise ValueError(f"Could not parse fragment name '{part}'")
                named.append(chain if chain in ranks else ranks[chain_idx])
            cuts.append(f"{ring_1}{ring_2 or ''}{cut_type.upper()}_{cut_num}_{named[0]}" + (f"_{'-'.join(named[1:])}" if named[1:] else ''))
        fragment = cuts or ['M']
    fragment = sorted(fragment)
    nx_mono = mono_graph_to_nx(glycan_to_graph_monos(glycan), directed = True)
    if any(c.startswith('I_') for c in fragment):
        # an ion named without a graph (HSO4-, a label's reporter or open-chain ion) stands alone, if the glycan gives it
        labels = node_attributes(nx_mono, 'string_labels')
        root_label = labels[next(v for v, d in nx_mono.out_degree() if d == 0)]
        return (small_ions(labels.values(), charge, mass_tag) | chain_ions(root_label, charge, mass_tag, sample_prep)).get(fragment[0]) if len(fragment) == 1 else None
    chain_rank = list(rank_chains(nx_mono))
    try:
        skelly_dict, post_mono, global_mod, lost = domon_costello_to_node_labels(fragment, dict(chain_rank))
    # (ValueError: a cross-ring names a lost chain that does not run through its residue)
    except (IndexError, KeyError, ValueError):
        return None
    node_dict = node_attributes(nx_mono, 'string_labels')
    keep = set(nx_mono.nodes())
    for node, cut_type in skelly_dict.items():
        if cut_type[-1] in {'A', 'X'}:
            if cut_type[-1] == 'A':
                keep &= ancestors(nx_mono, node) | {node}
            retained_atoms = mono_attributes[map_to_basic(node_dict[node], obfuscate_ptm = False)]['atoms'].get(cut_type)
            # a cross-ring this residue has no table entry for (0,4A of Fuc) cannot exist on it
            if retained_atoms is None:
                return None
            # a cross-ring keeps the children on the ring atoms it retains, unless a cleavage of their own takes them, and silently loses the others; a
            # child at an ambiguous (3/4) or unknown (?) position stays if it may sit on a retained atom, unless the name lists it as lost
            for child, positions in child_positions(nx_mono, node).items():
                if child in lost or not set(retained_atoms) & set(positions):
                    keep -= ancestors(nx_mono, child) | {child}
        elif cut_type[-1] in {'B', 'C'}:
            keep &= ancestors(nx_mono, post_mono) | {post_mono}
        else:
            keep -= ancestors(nx_mono, node) | {node}
    if not keep:
        return None
    global_mods, special_residues = get_initial_global_mods(nx_mono, charge, disable_global_mods = global_mod is None,
                                                            max_global_mods = 2, sample_prep = sample_prep,
                                                            hydrogen_shifts = bool(HYDROGEN_ATOMS & set(parse_global_mod(global_mod))))
    subg_frags = generate_atomic_frags(nx_mono, global_mods, special_residues, X_cross_rings,
                                       max_cleavages = max(max_cleavages, len(fragment)), fragment_masses = [],
                                       subgraphs = [nx_mono.subgraph(keep)], mass_tag = mass_tag, charge = charge,
                                       sample_prep = sample_prep)
    for mass in sorted(subg_frags):
        if any(sorted(x) == fragment for x in subgraphs_to_domon_costello(nx_mono, subg_frags[mass], chain_rank)):
            return (mass + (abs(charge) - 1) * PROTON_MASS * np.sign(charge)) / abs(charge)
    return None


def get_unique_subgraphs(nx_mono1, nx_mono2):
    """Gets the subgraphs unique to each of two input graphs\n
    | Arguments:
    | :-
    | nx_mono1 (MonoGraph): a monosaccharide only graph
    | nx_mono2 (MonoGraph): a different monosaccharide only graph\n
    | Returns:
    | :-
    | Returns two lists of subgraphs (MonoGraph) of the inputs
    """
    # networkx's VF2 compares the subgraphs as undirected graphs, the one thing here still needing networkx, which only this imports
    import networkx as nx
    from networkx.algorithms.isomorphism import categorical_node_match

    def undirected(g):
        h = nx.Graph()
        h.add_nodes_from(g.nodes(data = True))
        h.add_edges_from(g.edges(data = True))
        return h

    # This is the criterion used to match nodes (it can also be something more general, i.e., Hex, HexNAc etc)
    nm = categorical_node_match("string_labels", None)
    all_unique_graphs1 = []
    all_unique_graphs2 = []
    # Only compare subgraphs of the same size, up to the proper subgraphs of the larger graph (those of a size the other lacks are all unique)
    for i in range(1, max(len(nx_mono1.nodes()), len(nx_mono2.nodes()))):
        graphs1 = set()
        graphs2 = set()
        first_graphs = enumerate_k_graphs(nx_mono1, i)
        second_graphs = enumerate_k_graphs(nx_mono2, i)
        undir1 = [undirected(g) for g in first_graphs]
        undir2 = [undirected(g) for g in second_graphs]
        for a, ua in enumerate(undir1):
            for b, ub in enumerate(undir2):
                if nx.is_isomorphic(ua, ub, node_match = nm):
                    graphs1.add(a)
                    graphs2.add(b)
        # Take only the subgraphs from each graph which are not isomorphic
        all_unique_graphs1.extend(g for x, g in enumerate(first_graphs) if x not in graphs1)
        all_unique_graphs2.extend(g for x, g in enumerate(second_graphs) if x not in graphs2)
    return all_unique_graphs1, all_unique_graphs2


def get_plots(df_sub, glycan_list, num_bins_plot, mz_range, ax):
    """averages and plots spectra for two glycans\n
    | Arguments:
    | :-
    | df_sub (dataframe): dataframe containing spectra of the two glycans and prediction confidences
    | glycan_list (list): list of two glycans in IUPAC-condensed nomenclature
    | num_bins_plot (int): number of bins to use for plotting the averaged spectra
    | mz_range (list): m/z values demarking bin edges across the whole m/z range
    | ax (viscose axes): axes to plot on\n
    | Returns:
    | :-
    | Returns a dictionary of form glycan : averaged intensities, after plotting them (the second glycan mirrored below the axis)
    """
    out_dic = {}
    colors = ax.pal.contrast(len(glycan_list))
    for g, color in zip(glycan_list, colors):
        out_dic[g] = [sum(col) / len(col) for col in
                      zip(*df_sub[df_sub.Prediction == g].binned_intensities.values.tolist())]
        # a glycan without spectra (in this confidence bracket) gets an empty line, which keeps its legend entry
        if len(glycan_list) == 2 and glycan_list.index(g) == 1:
            ax.plot(mz_range[:len(out_dic[g])], list(map(neg, out_dic[g]))[:num_bins_plot], color = color, label = g)
        else:
            ax.plot(mz_range[:len(out_dic[g])], out_dic[g][:num_bins_plot], color = color, label = g)
    ax.set_xlabel("m/z")
    ax.set_ylabel("Relative intensity")
    ax.legend('upper right')
    return out_dic


def get_averaged_spectra(df, glycan_list, max_mz = 3000, min_mz = 39.714, bin_num = 2048,
                         num_bins_plot = 500, conf_analysis = False, filepath = '', palette = None):
    """averages spectra for two glycans and plots the averaged spectra in comparison mode\n
    | Arguments:
    | :-
    | df (dataframe): dataframe containing predictions and prediction confidences for every spectrum
    | glycan_list (list): list of two glycans in IUPAC-condensed nomenclature
    | max_mz (float): maximum m/z value considered for model training; default:3000, do not change
    | min_mz (float): minimum m/z value considered for model training; default:39.714, do not change
    | bin_num (int): number of bins to bin m/z range, used for model training; default:2048, change if you binned differently
    | num_bins_plot (int): number of bins to use for plotting the averaged spectra; default:500
    | conf_analysis (bool): whether to plot the spectra comparisons separately for different levels of spectrum quality; default:False
    | filepath (string): where to save the plot, with conf_analysis one file per level of spectrum quality named after it; default:'' (not saved)
    | palette (string): viscose palette; default:None (one chosen with viscose.set_palette, else CandyCrunch's)\n
    | Returns:
    | :-
    | Returns comparison plots for the averaged spectra and a dictionary of form glycan : averaged intensities
    """
    from candycrunch.utils import figure, finish
    df_sub = df[df.Prediction.isin(glycan_list)].reset_index(drop = True)
    mz_range = [min_mz + ((max_mz - min_mz) / (bin_num - 1)) * k for k in range(num_bins_plot)]
    out_dic = {}
    if conf_analysis:
        conf_brackets = [(0.9, 1.0), (0.6, 0.9), (0.3, 0.6), (0, 0.3)]
        for bracket in conf_brackets:
            fig = figure(6.4, 4.8, palette)
            ax = fig.add_axes([0.11, 0.11, 0.86, 0.8])
            out_dic[bracket] = get_plots(df_sub[df_sub.Confidence.between(bracket[0], bracket[1])], glycan_list,
                                         num_bins_plot, mz_range, ax)
            ax.set_title("Confidence range: " + str(bracket))
            finish(fig, Path(filepath).with_stem(f'{Path(filepath).stem}_{bracket[0]}-{bracket[1]}') if filepath else '')
    else:
        fig = figure(6.4, 4.8, palette)
        out_dic = get_plots(df_sub, glycan_list, num_bins_plot, mz_range, fig.add_axes([0.11, 0.11, 0.86, 0.85]))
        finish(fig, filepath)
    return out_dic


def run_controls(df_a, df_b):
    """checks for systematic differences in tested glycans (length & branching)\n
    | Arguments:
    | :-
    | df_a (dataframe): dataframe containing spectra with predictions and prediction confidences
    | df_b (dataframe): dataframe containing spectra with predictions and prediction confidences\n
    | Returns:
    | :-
    | Returns printed p-values of comparing systematic differences in tested glycans (length & branching)
    """
    # glycowork's Welch test is scipy's ttest_ind(equal_var = False) p-value bit for bit, and its statistics module (scipy.special) loads only here
    from glycowork.glycan_data.stats import _ttest_pvalue
    len_comp = _ttest_pvalue([len(k) for k in df_a.Prediction], [len(k) for k in df_b.Prediction])
    print("p-value (Welch's t-test) for differences in glycan length: " + str(len_comp))
    branch_comp = _ttest_pvalue([k.count('[') for k in df_a.Prediction], [k.count('[') for k in df_b.Prediction])
    print("p-value (Welch's t-test) for differences in glycan branching: " + str(branch_comp))


def get_sig_bins(df, glycan_list, conf_range = None, mz_cap = 3000, max_mz = 3000, min_mz = 39.714, bin_num = 2048,
                 motif = None, motif2 = None, controls = False, min_spectra = 10):
    """searching diagnostic ions or ion ratios between two glycans in MS/MS spectra\n
    | Arguments:
    | :-
    | df (dataframe): dataframe containing spectra, predictions, and prediction confidences
    | glycan_list (list): list of two glycans in IUPAC-condensed nomenclature
    | conf_range (list): list of two confidence values that denote the confidence bracket used for spectra extraction, default uses all; default:None
    | mz_cap (float): maximum m/z value considered for analysis; default:3000
    | max_mz (float): maximum m/z value considered for model training; default:3000, do not change
    | min_mz (float): minimum m/z value considered for model training; default:39.714, do not change
    | bin_num (int): number of bins to bin m/z range, used for model training; default:2048, change if you binned differently
    | motif (string): if a glycan motif is specified in IUPAC-condensed, all glycans with and without will be compared; default:None
    | motif2 (string): if this and motif is specified, spectra of those motifs will be compared (with no spectra of molecules containing both motifs); default:None
    | controls (bool): whether to check for systematic differences in tested glycans (length & branching)
    | min_spectra (int): minimum number of spectra that need to be present for glycans in glycan_list; default:10\n
    | Returns:
    | :-
    | Returns a list of tuples of the form (peak m/z, corrected p-value, effect size via Cohen's d)
    """
    max_bin = round((mz_cap - min_mz) / ((max_mz - min_mz) / (bin_num - 1)))
    if motif is None:
        df_a = df[df.Prediction == glycan_list[0]].reset_index(drop = True)
        df_b = df[df.Prediction == glycan_list[1]].reset_index(drop = True)
    else:
        df_a = df[df.Prediction.str.contains(motif, regex = False)].reset_index(drop = True)
        if motif2 is None:
            df_b = df[~df.Prediction.str.contains(motif, regex = False)].reset_index(drop = True)
        else:
            df_a = df_a[~df_a.Prediction.str.contains(motif2, regex = False)].reset_index(drop = True)
            df_b = df[df.Prediction.str.contains(motif2, regex = False)].reset_index(drop = True)
            df_b = df_b[~df_b.Prediction.str.contains(motif, regex = False)].reset_index(drop = True)
    if conf_range is not None:
        df_a = df_a[df_a.Confidence.between(conf_range[0], conf_range[1])]
        df_b = df_b[df_b.Confidence.between(conf_range[0], conf_range[1])]
    if len(df_a) < min_spectra or len(df_b) < min_spectra:
        print(f"Fewer than {min_spectra} spectra for at least one of the two groups; lower min_spectra or widen conf_range")
        return []
    if controls:
        print("Number of spectra in df_a: " + str(len(df_a)))
        print("Number of spectra in df_b: " + str(len(df_b)))
        run_controls(df_a, df_b)
    df_r = pd.concat([df_a, df_b], axis = 0)
    remainder = [np.median([x for x in col if x] or [0]) for col in zip(*df_r.mz_remainder.values.tolist())]
    from glycowork.glycan_data.stats import _ttest_pvalue, cohen_d, correct_multiple_testing
    # Cohen's d of all bins at once (one contiguous row per bin, summed in the order a single bin's would be); Welch's test bin by bin, as numpy squares a
    # single value through pow but a whole array by multiplying, which moved a p-value in the last digit
    df_a = np.ascontiguousarray(np.array(df_a.binned_intensities.values.tolist())[:, :max_bin].T)
    df_b = np.ascontiguousarray(np.array(df_b.binned_intensities.values.tolist())[:, :max_bin].T)
    pvals = np.array([_ttest_pvalue(a, b) for a, b in zip(df_a, df_b)])
    tested = ~np.isnan(pvals)
    pvals[tested] = correct_multiple_testing(pvals[tested], 0.05)[0]
    cohensd = cohen_d(df_a, df_b)[0]
    sig_bins = [k for k in range(max_bin) if pvals[k] < 0.05]
    sig_bins = [(min_mz + ((max_mz - min_mz) / (bin_num - 1)) * k + remainder[k], pvals[k], cohensd[k]) for k in
                sig_bins]
    return sorted(sig_bins, key = lambda x: (x[1], 1 / abs(x[2])))


def follow_sigs(df, glycan_list, mz_cap = 3000, max_mz = 3000, min_mz = 39.714, bin_num = 2048,
                motif = None, motif2 = None, thresh = 0.5,
                conf_range = [(0.9, 1.0), (0.8, 0.9), (0.6, 0.8), (0.4, 0.6), (0.2, 0.4), (0, 0.2)], filepath = '', palette = None):
    """following diagnostic ions or ion ratios between two glycans across MS/MS spectra of different quality\n
    | Arguments:
    | :-
    | df (dataframe): dataframe containing binned spectra, predictions, and prediction confidences
    | glycan_list (list): list of two glycans in IUPAC-condensed nomenclature
    | mz_cap (float): maximum m/z value considered for analysis; default:3000
    | max_mz (float): maximum m/z value considered for model training; default:3000, do not change
    | min_mz (float): minimum m/z value considered for model training; default:39.714, do not change
    | bin_num (int): number of bins to bin the m/z range, used for model training; default:2048, change if you binned differently
    | motif (string): if a glycan motif is specified in IUPAC-condensed, all glycans with and without will be compared; default:None
    | motif2 (string): if this and motif is specified, spectra of those motifs will be compared (with no spectra of molecules containing both motifs); default:None
    | thresh (float): effect size threshold to exclude fragments with max value below thresh; default:0.5
    | conf_range(list): list of tuples with prediction confidence boundaries to bin the data according to prediction confidences
    | filepath (string): where to save the plot; default:'' (not saved)
    | palette (string): viscose palette; default:None (one chosen with viscose.set_palette, else CandyCrunch's)\n
    | Returns:
    | :-
    | Returns a plot of fragment effect size across prediction confidences and a dictionary of form peak : list of effect sizes across prediction confidences
    """
    from glycowork.glycan_data.stats import _ttest_pvalue, cohen_d, correct_multiple_testing
    max_bin = round((mz_cap - min_mz) / ((max_mz - min_mz) / (bin_num - 1)))
    if motif is None:
        df_a = df[df.Prediction == glycan_list[0]].reset_index(drop = True)
        df_b = df[df.Prediction == glycan_list[1]].reset_index(drop = True)
    else:
        df_a = df[df.Prediction.str.contains(motif, regex = False)].reset_index(drop = True)
        if motif2 is None:
            df_b = df[~df.Prediction.str.contains(motif, regex = False)].reset_index(drop = True)
        else:
            df_a = df_a[~df_a.Prediction.str.contains(motif2, regex = False)].reset_index(drop = True)
            df_b = df[df.Prediction.str.contains(motif2, regex = False)].reset_index(drop = True)
            df_b = df_b[~df_b.Prediction.str.contains(motif, regex = False)].reset_index(drop = True)
    df_r = pd.concat([df_a, df_b], axis = 0)
    if df_r.empty:
        raise ValueError(f"No spectra of {glycan_list[0]} or {glycan_list[1]} in df")
    remainder = [np.median([x for x in col if x] or [0]) for col in zip(*df_r.mz_remainder.values.tolist())]
    bins = {min_mz + ((max_mz - min_mz) / (bin_num - 1)) * k + remainder[k]: [] for k in range(max_bin)}
    bin_keys = list(bins)
    for conf in conf_range:
        df_a2 = df_a[df_a.Confidence.between(conf[0], conf[1])]
        df_b2 = df_b[df_b.Confidence.between(conf[0], conf[1])]
        df_a2 = np.array(df_a2.binned_intensities.values.tolist())
        df_b2 = np.array(df_b2.binned_intensities.values.tolist())
        if not len(df_a2) or not len(df_b2):
            # a confidence bracket without spectra of one of the glycans has no significant bins
            for k in bin_keys:
                bins[k].append(0)
            continue
        # one contiguous row per bin, as in get_sig_bins
        df_a2, df_b2 = np.ascontiguousarray(df_a2[:, :max_bin].T), np.ascontiguousarray(df_b2[:, :max_bin].T)
        cohensd = cohen_d(df_a2, df_b2)[0]
        pvals = np.array([_ttest_pvalue(a, b) for a, b in zip(df_a2, df_b2)])
        tested = ~np.isnan(pvals)
        pvals[tested] = correct_multiple_testing(pvals[tested], 0.05)[0]
        for c, cd in enumerate(cohensd):
            bins[bin_keys[c]].append(cd if pvals[c] < 0.05 else 0)
    bins = {k: v for k, v in bins.items() if
            max(abs(v2) for v2 in v) >= thresh and not any(math.isinf(v2) for v2 in v)}
    from candycrunch.utils import figure, finish
    conf_idx = [c[1] for c in conf_range]
    fig = figure(6.4, 4.8, palette)
    ax = fig.add_axes([0.11, 0.11, 0.7, 0.85])
    for key, data_list in bins.items():
        ax.plot(conf_idx, data_list, label = f'{key:.2f}')
    ax.set_xlabel('Prediction confidence (upper bound of the range)')
    ax.set_ylabel("Cohen's d (0 if not significant)")
    ax.legend('right')
    finish(fig, filepath)
    return bins


def domon_costello_to_label(dc_name):
    """Converts a Domon-Costello fragment name to a figure label, with its subscripts and superscripts as _{} and ^{}\n
    | Arguments:
    | :-
    | dc_name (list): a list of Domon-Costello cleavage names\n
    | Returns:
    | :-
    | Returns a string that viscose draws with correct superscript/subscript formatting; a cross-ring that loses children at an ambiguous position
    | names their chains after a minus, ^{0,3}A_{2\u03b1}(\u2212\u03b2)
    """
    greek = {'Alpha': '\u03b1', 'Beta': '\u03b2', 'Gamma': '\u03b3',
             'Delta': '\u03b4', 'Epsilon': '\u03b5', 'Zeta': '\u03b6',
             'Eta': '\u03b7', 'Theta': '\u03b8', 'Iota': '\u03b9',
             'Kappa': '\u03ba', 'Lambda': '\u03bb', 'Mu': '\u03bc'}
    label_parts = []
    for nom in dc_name:
        parts = nom.split('_')
        if len(parts) == 3 or (len(parts) == 4 and parts[0][-1:] in ('A', 'X')):
            frag_type, number, chain = parts[:3]
            chain_greek = greek.get(chain, chain)
            lost = f"(\u2212{','.join(greek.get(c, c) for c in parts[3].split('-'))})" if len(parts) == 4 else ''
            if len(frag_type) > 1:
                label_parts.append(f"^{{{frag_type[0]},{frag_type[1]}}}{frag_type[2]}_{{{number}{chain_greek}}}{lost}")
            else:
                label_parts.append(f"{frag_type}_{{{number}{chain_greek}}}")
        elif len(parts) == 2 and parts[0] in N_TERM_IONS | C_TERM_IONS:
            label_parts.append(f"{radical_ion(parts[0])}_{{{parts[1]}}}")
        elif len(parts) == 2 and parts[0] == 'I':
            label_parts.append(SMALL_IONS[parts[1]][2])
        elif len(parts) >= 2 and parts[0] == 'M':
            # Adducts (+Na) and hydrogen atoms (+H) are gains, everything else a loss; element counts become subscripts, a radical a superscript bullet
            terms = ''.join(f" {sign} {term}" for sign, term in global_mod_terms('_'.join(parts[1:])))
            label_parts.append('M' + re.sub(r'(?<=[A-Za-z])(\d+)', r'_{\1}', terms).replace('\u2022', '^{\u2022}'))
        elif parts[0] == 'M':
            label_parts.append('M')
        else:
            label_parts.append(nom)
    return "/".join(label_parts)


# Diagnostic oxonium ions as named in the glycoproteomics literature; masses are the singly-protonated ions
def _oxonium_mass(residues, losses = ()):
    return sum(mono_attributes[r]['mass'][r] for r in residues) - sum(losses) + PROTON_MASS


OXONIUM_IONS = {
    'HexNAc': _oxonium_mass(['HexNAc']),
    'HexNAc-H2O': _oxonium_mass(['HexNAc'], [WATER_MASS]),
    'HexNAc-2H2O': _oxonium_mass(['HexNAc'], [2 * WATER_MASS]),
    'HexNAc-C2H4O2': _oxonium_mass(['HexNAc'], [60.0211]),
    'HexNAc-CH2O-2H2O': _oxonium_mass(['HexNAc'], [30.0106, 2 * WATER_MASS]),
    'HexNAc-C2H4O2-H2O': _oxonium_mass(['HexNAc'], [60.0211, WATER_MASS]),
    'Hex': _oxonium_mass(['Hex']),
    'Hex-H2O': _oxonium_mass(['Hex'], [WATER_MASS]),
    'dHex': _oxonium_mass(['dHex']),
    'HexHexNAc': _oxonium_mass(['Hex', 'HexNAc']),
    'HexHexNAc-H2O': _oxonium_mass(['Hex', 'HexNAc'], [WATER_MASS]),
    'Neu5Ac': _oxonium_mass(['Neu5Ac']),
    'Neu5Ac-H2O': _oxonium_mass(['Neu5Ac'], [WATER_MASS]),
    'Neu5Gc': _oxonium_mass(['Neu5Gc']),
    'Neu5Gc-H2O': _oxonium_mass(['Neu5Gc'], [WATER_MASS]),
    'HexNAcdHex': _oxonium_mass(['HexNAc', 'dHex']),
    'HexNAc2': _oxonium_mass(['HexNAc', 'HexNAc']),
    'Neu5AcHex': _oxonium_mass(['Neu5Ac', 'Hex']),
    'HexHexNAcdHex': _oxonium_mass(['Hex', 'HexNAc', 'dHex']),
    'Hex2HexNAc': _oxonium_mass(['Hex', 'Hex', 'HexNAc']),
    'Neu5AcHexHexNAc': _oxonium_mass(['Neu5Ac', 'Hex', 'HexNAc']),
    'Neu5GcHexHexNAc': _oxonium_mass(['Neu5Gc', 'Hex', 'HexNAc']),
    # metabolic chemical reporters: azidoacetyl sugars, and the aminoacetyl ones a thiol or phosphine reduces them to
    'HexNAz': _oxonium_mass(['HexNAz']),
    'HexNGly': _oxonium_mass(['HexNGly']),
    'Neu5Az': _oxonium_mass(['Neu5Az']),
    'Neu5Az-H2O': _oxonium_mass(['Neu5Az'], [WATER_MASS]),
    'Neu5Gly': _oxonium_mass(['Neu5Gly']),
    'Neu5Gly-H2O': _oxonium_mass(['Neu5Gly'], [WATER_MASS]),
}
PEAK_COLORS = {'oxonium': 'b2', 'backbone_n': 'a0', 'backbone_c': 'a2',
               'glycopeptide': 'b1', 'glycan': 'b1'}
DIAGNOSTIC_COLOR = 'a1'


def identify_oxonium(mz, tolerance_ppm = 20):
    """Returns the conventional name of a diagnostic oxonium ion at this m/z, or None"""
    for name, theoretical in OXONIUM_IONS.items():
        if abs(mz - theoretical) <= theoretical * tolerance_ppm / 1e6:
            return name
    return None


def resolve_spectrum_input(input_string):
    """Splits any CandyCrumbs input into its peptide, glycan and glycosite components"""
    if isinstance(input_string, dict) and 'peptide' in input_string:
        glycans, sites = list(input_string.get('glycans', [])), list(input_string.get('glycosites', []))
        # in site order, as CandyCrumbs numbers them
        if None not in sites and len(sites) == len(glycans) > 1:
            sites, glycans = map(list, zip(*sorted(zip(sites, glycans), key = lambda x: x[0])))
        return input_string['peptide'], glycans, sites
    if isinstance(input_string, str) and '*' in input_string:
        parsed = glycopeptide_string_to_input(input_string)
        return parsed['peptide'], list(parsed['glycans']), list(parsed['glycosites'])
    return '', [input_string] if isinstance(input_string, str) else [], []


def classify_fragment(dc_name):
    """Labels a fragment as an oxonium, a peptide backbone, a glycan or an intact-peptide glycopeptide ion"""
    if not dc_name:
        return None
    if not isinstance(dc_name[0], list):
        return 'glycan'
    peptide_part = [str(x) for x in dc_name[0]]
    if 'No Peptide' in peptide_part:
        return 'oxonium'
    backbone = [x[0] for x in peptide_part if re.fullmatch(r'[abcwxyz](?:-1|\+1)?_\d+', x)]
    if backbone:
        return 'backbone_n' if backbone[0] in N_TERM_IONS else 'backbone_c'
    return 'glycopeptide'


_FRAG_IUPAC = {}


def fragment_cartoon(glycans, dc_name):
    """The IUPAC-condensed fragment a glycan-only ion's cartoon shows, or None; glycans as CandyCrumbs named the fragments (derivatized with
    derivatize_carboxyls, as heavier sialic acids or lighter lactones can reorder the chains), and an oxonium ion of a peptide with several
    glycans comes from the one glycan it does not lose, whose chains its cleavages name"""
    own = [(g, sub) for g, sub in zip(glycans, dc_name[1:]) if not str(sub[0]).startswith('loss of')] if len(glycans) > 1 else [(glycans[0], dc_name)]
    if len(own) != 1:
        return None
    flat = [y for sub in dc_name for y in sub] if dc_name and isinstance(dc_name[0], list) else list(dc_name)
    # a sulfate or phosphate the ion lost as SO3 or HPO3 (M-SO4, M-PO4) is not on it any more
    losses = Counter(m for cut in flat if str(cut).startswith('M_') for m in parse_global_mod(str(cut)[2:]))
    glycan, sub = own[0]
    if isinstance(glycan, str) and not is_composition(glycan):
        frag_iupac = fragment_to_fragIUPAC(glycan, sub)
        for loss, group in (('SO4', 'S'), ('PO4', 'P')):
            if frag_iupac is not None and losses[loss]:
                # with more of these groups on the fragment than it lost, which ones are left is unknown, so it gets no cartoon rather than a guessed one
                site = rf'\d?{group}(?=\d|[(\[\]]|$)'
                frag_iupac = re.sub(site, '', frag_iupac) if len(re.findall(site, frag_iupac)) <= losses[loss] else None
        return frag_iupac
    # an ion of a composition names its composition ('Y Hex(1)/HexNAc(2)/S(1)'), which GlycoDraw draws; a cross-ring ('02A Hex') keeps only part of a residue
    pieces = [str(p).split(' ', 1)[1] for p in flat if re.fullmatch(r'[BCYZM] \S+', str(p))]
    if len(pieces) != 1:
        return None
    composition = Counter({m: int(n) for m, n in re.findall(r'([^/(]+)\((\d+)\)', pieces[0])})
    composition.subtract({'S': losses['SO4'], 'P': losses['PO4']})
    return canonicalize_composition({m: n for m, n in composition.items() if n > 0}, as_string = True)


def fragment_to_fragIUPAC(glycan_string, dc_name):
    """Reduces the glycan part of a fragment label to the IUPAC-condensed structure it describes; cached, as every spectrum drawn asks for its cartoons"""
    key = (glycan_string, repr(dc_name))
    if key in _FRAG_IUPAC:
        return _FRAG_IUPAC[key]
    if len(_FRAG_IUPAC) > 5000:
        _FRAG_IUPAC.clear()
    flat = [y for sub in dc_name for y in sub] if dc_name and isinstance(dc_name[0], list) else list(dc_name)
    # an ion without a residue (HSO4-) has no structure to draw
    if any(str(cut).startswith('I_') for cut in flat):
        return None
    chain_lengths = {rank: len(chain) for rank, chain in
                     rank_chains(mono_graph_to_nx(glycan_to_graph_monos(glycan_string), directed = True))}
    cuts = []
    for cut in flat:
        parts = str(cut).split('_')
        if len(parts) not in (3, 4) or parts[2] not in ranks:
            continue
        # A cleavage at or beyond the end of a chain is the bond to the peptide, which the glycan alone lacks
        limit = chain_lengths.get(parts[2], 0)
        if parts[0][-1] in 'BCYZ' and int(parts[1]) >= limit:
            continue
        if parts[0][-1] in 'AX' and int(parts[1]) > limit:
            continue
        cuts.append(cut)
    try:
        _FRAG_IUPAC[key] = domon_costello_to_fragIUPAC(glycan_string, cuts) if cuts else glycan_string
    except Exception:
        _FRAG_IUPAC[key] = None
    return _FRAG_IUPAC[key]


def place_peak_label(px, py, label, placed, bounds, fontsize, attempts, pad = 1.5, lift = 0.0, downward = False, sticks = None, xbounds = None, lines = None,
                     home = None, reserved = (), extent = None, must = False):
    """Finds the place of a rotated label immediately above its peak's top (px, py), lifting it only as far as the neighbors require; if the
    axes run out of room above, the label is flipped to hang below the apex instead. All in page points; placed holds the boxes taken so far, and the
    label's goes in with it, and lift leaves that much room over the peak. downward: the peak points down (the lower spectrum of a mirror), so its label
    hangs below its tip, and is flipped to run up alongside it. sticks, given: (x, bottom, top) of the peaks of its spectrum, which the label does not run across
    (its own, at px, aside): where it would, or where its leader would run through another label, it moves up or sideways within xbounds (left, right), whichever
    is the shorter way with sideways counting double, its leader clear of other peaks and labels and no flatter than 45 degrees and, moved sideways, with no other
    peak reaching within 12 points of it (where it would read as that peak's label); a label that has no such place stays where labels avoid only each other.
    lines: segments ((x0, y0), (x1, y1)), such as cartoon leaders, that neither the label nor its leader crosses wherever there is room. home: what this
    function returned for the label where labels avoid only each other, which it takes where nothing else is free (or, taken, the nearest place beside its peak
    across other peaks), while a label without one is placed only where it is free; reserved: the boxes of such places of labels yet to come, kept clear. A label
    too long to stand where there is room (in the half of a mirror, a long name over a small peak) lies across its peak, ha 'center', to be drawn unrotated;
    extent: (width, height) of a box placed level over (under) its peak, or beside it from its top, in place of the label's text, such as a fragment's drawing.
    must: a label without a home that has no free place takes the nearest beside its peak, across other peaks if need be, rather than none; 'anywhere': across
    leaders too, so that only the labels placed keep it from a place.
    Returns (x offset, y offset, ha, va, box as (x0, y0, x1, y1)), or None where it does not fit"""
    from viscose.text import width
    length, thickness = width(label, fontsize) if extent is None else 0.0, 1.2 * fontsize
    # (direction, ha, va, x offset, the box's left edge from the peak, its width and height): standing over its peak (under it in a mirror), flipped to run
    # alongside it, and lying across it
    sign = -1 if downward else 1
    level = lambda w, h: (sign, 'center', 'bottom' if sign > 0 else 'top', 0.0, -w / 2, w, h)
    beside = lambda w, h: (-sign, 'right' if sign > 0 else 'left', 'top', 2.0, 2.0, w, h)
    options = (level(*extent), beside(*extent)) if extent is not None else ((sign, 'left' if sign > 0 else 'right', 'center', 0.0, -thickness / 2, thickness, length),
                                                                            beside(thickness, length), level(length, thickness))
    moves = sticks is not None
    sticks = np.empty((0, 3)) if sticks is None else np.asarray(sticks, dtype = float).reshape(-1, 3)
    sticks = sticks[np.abs(sticks[:, 0] - px) > 0.5]

    def meets(segments, ax, ay, bx, by):
        # For each segment from (ax, ay) to (bx, by), arrays of one value per segment, whether any of the segments properly crosses it: each has the ends of the
        # other on either side of its line
        x0, y0, x1, y1, dx, dy = segments
        ax, ay, bx, by = (np.asarray(v, dtype = float)[..., None] for v in (ax, ay, bx, by))
        if not len(x0):
            return np.zeros(np.broadcast_shapes(ax.shape, bx.shape)[:-1], dtype = bool)
        run, rise = bx - ax, by - ay
        return np.any(((run * (y0 - ay) - rise * (x0 - ax)) * (run * (y1 - ay) - rise * (x1 - ax)) < 0) &
                      ((dx * (ay - y0) - dy * (ax - x0)) * (dx * (by - y0) - dy * (bx - x0)) < 0), axis = -1)

    def cut(x0, y0, x1, y1):
        # For each box, columns of arrays, whether a line runs into it: ends inside it, or across either diagonal
        if not len(lines):
            return np.zeros(len(x0), dtype = bool)
        return np.any((ends[:, 0] > x0[:, None]) & (ends[:, 0] < x1[:, None]) & (ends[:, 1] > y0[:, None]) & (ends[:, 1] < y1[:, None]), axis = 1) | meets(
            walls, *(np.concatenate(pair) for pair in ((x0, x0), (y0, y1), (x1, x1), (y1, y0)))).reshape(2, -1).any(axis = 0)

    across = lambda box: bool(np.any((sticks[:, 0] > box[0]) & (sticks[:, 0] < box[2]) & (sticks[:, 1] < box[3]) & (sticks[:, 2] > box[1]))) or bool(cut(
        *np.asarray(box[:4], dtype = float)[:, None])[0])

    def leader_clear(x0, y0, x1, y1, y_offset, shift):
        # For each box, columns of arrays, with its y offset and shift: a label moved off its peak, sideways or far enough up for a leader, needs that leader,
        # from the peak's top to the middle of the label's near end, to pass no other peak, no label, and no line
        clear = (shift == 0) & (np.abs(y_offset) <= 8 + lift)
        if clear.all():
            return clear
        x0, y0, x1, y1, y_offset = (v[~clear] for v in (x0, y0, x1, y1, y_offset))
        end_x, end_y = (x0 + x1) / 2, np.where(y_offset > 0, y0, y1)
        with np.errstate(divide = 'ignore', invalid = 'ignore'):
            t = np.where((end_x != px)[:, None], (sticks[:, 0] - px) / (end_x - px)[:, None], np.inf)
            level = py + t * (end_y - py)[:, None]
        clear[~clear] = ~(np.any((t > 0) & (t < 1) & (sticks[:, 1] < level) & (sticks[:, 2] > level), axis = 1) | meets(blocks, px, py, end_x, end_y))
        return clear

    def stand(option):
        # find for one option without a shift or anything to avoid but the labels placed, in plain Python, as it runs for every label
        direction, _, _, x_offset, left, w, h = option
        y_offset = direction * max(3.0 + (lift if option is options[0] else 0.0), -thickness)
        for _ in range(attempts):
            x0 = px + left
            if left < 0 and xbounds is not None:
                x0 = min(max(x0, xbounds[0] - pad, px - w), xbounds[1] + pad - w, px)
            y0 = py + y_offset if direction > 0 else py + y_offset - h
            box = (x0, y0, x0 + w, y0 + h)
            if box[3] > bounds[1] or box[1] < bounds[0] or (xbounds is not None and (box[0] < xbounds[0] - pad - 1e-6 or box[2] > xbounds[1] + pad + 1e-6)):
                return None
            padded = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
            clashes = [other for other in placed + list(reserved) if padded[0] < other[2] and other[0] < padded[2] and padded[1] < other[3] and other[1] < padded[3]]
            if not clashes:
                return x_offset + x0 - px - left, y_offset, box, padded
            y_offset += max(other[3] for other in clashes) - box[1] + pad if direction > 0 else min(other[1] for other in clashes) - box[3] - pad
        return None

    def find(shifts, avoid):
        # The first place of every option at each of the shifts, points sideways, clear of the labels placed and, with avoid, of the lines with its leader clear of
        # labels and lines, and with avoid 2 also of the sticks, as (x offset, y offset, box, padded) or None, option by option; all at once, each lifted on its own
        n = len(shifts)
        shifts = np.tile(np.asarray(shifts, dtype = float), len(options))
        direction, x_offsets, lefts, widths, heights = (np.repeat([option[k] for option in options], n).astype(float) for k in (0, 3, 4, 5, 6))
        # A flipped label runs alongside its peak, so it is pushed off the line rather than centered on it; one moved sideways rises at least as far as it moved
        # beyond its width, so that its leader runs no flatter than 45 degrees and not along the axis
        y_offsets = direction * np.maximum(3.0 + np.repeat([lift] + [0.0] * (len(options) - 1), n), np.abs(shifts) - thickness)
        spots, rows = [None] * len(shifts), np.arange(len(shifts))
        for _ in range(2 * attempts if avoid else attempts):
            shift, y_offset, up, w, h, left = shifts[rows], y_offsets[rows], direction[rows] > 0, widths[rows], heights[rows], lefts[rows]
            x0 = px + left + shift
            if xbounds is not None:
                # a label over (under) its peak that would run more than its padding past a side of the axes slides in, as far as it still stands over its peak
                x0 = np.where((shift == 0) & (left < 0), np.minimum(np.minimum(np.maximum(np.maximum(x0, xbounds[0] - pad), px - w), xbounds[1] + pad - w), px), x0)
            y0 = np.where(up, py + y_offset, py + y_offset - h)
            x1, y1 = x0 + w, y0 + h
            keep = ~((y1 > bounds[1]) | (y0 < bounds[0]))
            if xbounds is not None:
                keep &= ~((x0 < xbounds[0] - pad - 1e-6) | (x1 > xbounds[1] + pad + 1e-6))
            if avoid > 1:
                column = (sticks[:, 0] > (x0 - pad)[:, None]) & (sticks[:, 0] < (x1 + pad)[:, None])
                keep &= ~((shift != 0) & np.any(column & ((sticks[:, 1] < (y1 + 12.0)[:, None]) if downward else (sticks[:, 2] > (y0 - 12.0)[:, None])), axis = 1))
            if avoid:
                keep[keep] = ~cut(x0[keep] - pad, y0[keep] - pad, x1[keep] + pad, y1[keep] + pad)
            rows, shift, y_offset, up, x0, y0, x1, y1 = (v[keep] for v in (rows, shift, y_offset, up, x0, y0, x1, y1))
            if avoid > 1:
                column = column[keep]
            if not len(rows):
                break
            padded = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
            clashes = (padded[0][:, None] < others[:, 2]) & (others[:, 0] < padded[2][:, None]) & (padded[1][:, None] < others[:, 3]) & (others[:, 1] < padded[3][:, None])
            stuck = column & (sticks[:, 1] < padded[3][:, None]) & (sticks[:, 2] > padded[1][:, None]) if avoid > 1 else np.zeros((len(rows), len(sticks)), dtype = bool)
            free = ~np.any(clashes, axis = 1) & ~np.any(stuck, axis = 1)
            done = free.copy()
            if avoid:
                done[free] = leader_clear(x0[free], y0[free], x1[free], y1[free], y_offset[free], shift[free])
            for k in np.flatnonzero(done):
                box = (float(x0[k]), float(y0[k]), float(x1[k]), float(y1[k]))
                spots[rows[k]] = (float(x_offsets[rows[k]]) + box[0] - px - float(lefts[rows[k]]), float(y_offset[k]), box, tuple(float(v[k]) for v in padded))
            # the others lift it past the highest of them (lower it past the lowest)
            top = np.maximum(np.max(np.where(clashes, others[:, 3], -np.inf), axis = 1, initial = -np.inf), np.max(np.where(stuck, sticks[:, 2], -np.inf), axis = 1, initial = -np.inf))
            bottom = np.minimum(np.min(np.where(clashes, others[:, 1], np.inf), axis = 1, initial = np.inf), np.min(np.where(stuck, sticks[:, 1], np.inf), axis = 1, initial = np.inf))
            y_offsets[rows] = np.where(up, y_offset + (top - y0 + pad), y_offset + (bottom - y1 - pad))
            rows = rows[~free]
        return [spots[k:k + n] for k in range(0, len(spots), n)]

    def nearest(avoid):
        # The nearest place, upright before flipped before lying, nearer shifts first until a shift alone costs more than the best place found
        shifts = [0.0] + [sign * k * thickness / 2 for k in range(1, 17) for sign in (1, -1)]
        for option, spots in zip(options, find(shifts, avoid)):
            best, home = None, option[0] * (3.0 + (lift if option is options[0] else 0.0))
            for shift, spot in zip(shifts, spots):
                if best is not None and 2 * abs(shift) >= best[0]:
                    break
                if spot is not None and (best is None or 2 * abs(shift) + abs(spot[1] - home) < best[0]):
                    best = (2 * abs(shift) + abs(spot[1] - home), option, spot)
            if best is not None:
                return best[1:]
        return None

    found = next(((option, spot) for option in options if (spot := stand(option)) is not None), None)
    if moves or home is not None or must:
        # lines and the diagonals of the boxes placed as rows of (x0, y0, x1, y1): through a box, a segment with both ends outside it crosses one of its diagonals;
        # the boxes a place keeps clear of, and the segments a label or leader crosses none of, as columns with each segment's extent in x and y, which stay as
        # they are while the label is placed (a label that only avoids the labels placed needs none of them)
        lines = np.asarray([(*a, *b) for a, b in lines or []], dtype = float).reshape(-1, 4)
        boxes = np.asarray([other[:4] for other in placed], dtype = float).reshape(-1, 4)
        columns = lambda rows: (*rows.T, rows[:, 2] - rows[:, 0], rows[:, 3] - rows[:, 1])
        walls, blocks = columns(lines), columns(np.concatenate([boxes, boxes[:, [0, 3, 2, 1]], lines]))
        others, ends = np.asarray([other[:4] for other in placed + list(reserved)], dtype = float).reshape(-1, 4), lines.reshape(-1, 2)
    # Across another peak or a line, or with its leader through one or through a label, it moves; a label without a home is only worth a free place
    if moves and (found is None or across(found[1][3]) or not leader_clear(*np.asarray(found[1][2], dtype = float)[:, None], np.array([found[1][1]]), np.zeros(1))[0]):
        found = nearest(2) or (found if home is not None else None)
    if found is None and home is not None:
        padded = (home[4][0] - pad, home[4][1] - pad, home[4][2] + pad, home[4][3] + pad)
        if not any(padded[0] < other[2] and other[0] < padded[2] and padded[1] < other[3] and other[1] < padded[3] for other in placed) and not cut(
                *np.asarray(padded, dtype = float)[:, None])[0]:
            placed.append(padded)
            return home
    if found is None and (home is not None or must):
        # its own place taken after all (by a label placed before it or a cartoon's leader), or none where it must be named: the nearest beside its peak,
        # across other peaks if need be, but never across a leader or a label
        found = nearest(1) or (nearest(0) if must == 'anywhere' else None)
    if found is None:
        return None
    (_, alignment, vertical, *_), (x_offset, y_offset, box, padded) = found
    placed.append(padded)
    return x_offset, y_offset, alignment, vertical, box


def draw_peptide_ladder(peptide, hit_dict, glycosites = (), *, ax, fontsize = 9):
    """Draws the peptide fragment ladder: N-terminal ions tick up-left, C-terminal ions tick down-right"""
    n_cuts, c_cuts = {}, {}
    for hit in hit_dict.values():
        if not hit:
            continue
        dc_name = hit['Domon-Costello nomenclatures'][0]
        if not dc_name or not isinstance(dc_name[0], list):
            continue
        for token in dc_name[0]:
            match = re.fullmatch(r'([abcwxyz](?:-1|\+1)?)_(\d+)', str(token))
            if not match:
                continue
            series, index = match.group(1), int(match.group(2))
            target = n_cuts if series in N_TERM_IONS else c_cuts
            target.setdefault(index if series in N_TERM_IONS else len(peptide) - index, set()).add(f'{radical_ion(series[0])}{index}{series[1:]}')
    # A label that would run into the one before it moves a row further out, and the ladder gets as many rows as that takes: the labels of EThcD and mirrored spectra name
    # two or three ion types per bond and ran into each other
    from viscose.text import width as text_width
    # axes not yet placed are laid out (plot_annotated_spectrum laid its figure out before it draws the ladder; a second layout took 8 ms a spectrum)
    if ax.rect == (0.0, 0.0, 1.0, 1.0):
        ax.figure.layout()
    per_point, rows = (len(peptide) + 1) / max(ax.rect[2], 1.0), 1
    for cuts, sign, align in ((n_cuts, 1, 'right'), (c_cuts, -1, 'left')):
        ends = []
        for bond in sorted(cuts):
            x, label = bond - 0.5, '/'.join(sorted(cuts[bond]))
            color = PEAK_COLORS['backbone_n' if sign > 0 else 'backbone_c']
            ax.plot([x, x, x - sign * 0.35], [sign * 0.22, sign * 0.55, sign * 0.55], color = color, lw = 1.1)
            span = text_width(label, fontsize - 3) * per_point
            left, right = (x - 0.4 - span, x - 0.4) if align == 'right' else (x + 0.4, x + 0.4 + span)
            row = next((r for r, end in enumerate(ends) if left > end + 0.1), len(ends))
            ends[row:row + 1] = [right]
            rows = max(rows, row + 1)
            ax.text(x - sign * 0.4, sign * (0.62 + 0.4 * row), label, ha = align, va = 'bottom' if sign > 0 else 'top', size = fontsize - 3, color = color)
    for i, aa in enumerate(peptide):
        ax.text(i, 0, aa, ha = 'center', va = 'center', size = fontsize, bold = i in glycosites,
                color = 'b0' if i in glycosites else 'ink')
    for site in glycosites:
        ax.plot([site, site], [0.25, 0.95], color = 'b0', lw = 0.8, dash = (3.0, 1.3))
    ax.text(0.0, 1.0, f'{len(set(n_cuts) | set(c_cuts))}/{len(peptide) - 1} backbone bonds',
            axes_fraction = True, ha = 'left', va = 'top', size = fontsize - 2, color = 'muted')
    ax.set_xlim(-1, len(peptide))
    ax.set_ylim(-1.25 - 0.4 * (rows - 1), 1.25 + 0.4 * (rows - 1))
    ax.off()
    return ax


def has_ion(peaks, ions, tolerance_ppm = 20.0, top_n_peaks = 100):
    """whether one of the ions, such as an oxonium ion, is among the most intense peaks of a spectrum as measured\n
    | Arguments:
    | :-
    | peaks (dict): m/z : intensity of a spectrum
    | ions (array-like): m/z values to look for
    | tolerance_ppm (float): m/z tolerance in ppm; default:20.0
    | top_n_peaks (int): how many of the most intense peaks count; default:100\n
    | Returns:
    | :-
    | Returns True if one of the ions is among them
    """
    if not peaks:
        return False
    mz = np.fromiter(peaks.keys(), dtype = np.float64, count = len(peaks))
    ions = np.asarray(ions, dtype = np.float64).ravel()
    near = np.flatnonzero((np.abs(mz - ions[:, None]) <= ions[:, None] * tolerance_ppm * 1e-6).any(axis = 0))
    if not len(near) or len(mz) <= top_n_peaks:
        return bool(len(near))
    # the place of the most intense of those peaks (the first of them at equal intensity) among all, as a stable sort by intensity gives it: the more intense
    # peaks, then the equally intense ones before it
    intensity = np.fromiter(peaks.values(), dtype = np.float64, count = len(peaks))
    i = near[np.argmax(intensity[near])]
    return bool((intensity > intensity[i]).sum() + (intensity[:i] == intensity[i]).sum() < top_n_peaks)


def intensity_share(peaks, neutral_mass, charge, tolerance_ppm = 20.0):
    """share of a spectrum's intensity at a neutral mass, at any charge from 1+ to charge+\n
    | Arguments:
    | :-
    | peaks (dict): m/z : intensity of a spectrum
    | neutral_mass (float): neutral mass to look for
    | charge (int): highest charge state
    | tolerance_ppm (float): m/z tolerance in ppm; default:20.0\n
    | Returns:
    | :-
    | Returns the share of the spectrum's intensity, from 0 to 1
    """
    mz, intensity = np.array(list(peaks.keys())), np.array(list(peaks.values()))
    ions = (neutral_mass + np.arange(1, charge + 1) * PROTON_MASS) / np.arange(1, charge + 1)
    if not intensity.sum():
        return 0.0
    return float(sum(intensity[np.abs(mz - t) <= t * tolerance_ppm * 1e-6].sum() for t in ions) / intensity.sum())


REPORTER_IONS = {
    'TMT6plex': [126.127726, 127.124761, 127.131081, 128.128116, 128.134436, 129.131471, 129.137790, 130.134825, 130.141145, 131.138180, 131.144500],
    'TMTpro': [126.127726, 127.124761, 127.131081, 128.128116, 128.134436, 129.131471, 129.137790, 130.134825,
               130.141145, 131.138180, 131.144500, 132.141535, 132.147855, 133.144890, 133.151210, 134.148245, 134.154565, 135.151600],
    'iTRAQ4plex': [114.110679, 115.107715, 116.111069, 117.114424],
    'iTRAQ8plex': [113.107324, 114.110679, 115.107715, 116.111069, 117.114424, 118.111459, 119.114814, 121.121524],
    }


def reporter_intensities(peaks, label = 'TMTpro', channels = None, tolerance_ppm = 10.0):
    """intensities of an isobaric label's reporter ions in one MS2 spectrum, in ascending reporter mass\n
    | Arguments:
    | :-
    | peaks (dict): m/z : intensity of a spectrum
    | label (string): key of REPORTER_IONS, or a list of reporter m/z values; default:'TMTpro'
    | channels (int): how many channels of the label were used, counted from the lightest (a TMT 6-plex kit skips some, so pass its m/z values as label); default:all of them
    | tolerance_ppm (float): m/z tolerance in ppm, small enough to resolve the N and C isotopologue of a nominal mass (they differ by ~6.3 mDa); default:10.0\n
    | Returns:
    | :-
    | Returns a numpy array of one intensity per channel, 0.0 where the channel has no peak within the tolerance
    """
    ions = np.asarray(REPORTER_IONS[label] if isinstance(label, str) else label, dtype = float)
    ions = ions[:channels] if channels else ions
    mz = np.fromiter(peaks.keys(), float, len(peaks))
    region = (mz >= ions.min() - 1.0) & (mz <= ions.max() + 1.0)
    if not region.any():
        return np.zeros(len(ions))
    keys = mz[region]
    order = np.argsort(keys)                                      # a spectrum's peaks are not sorted by m/z, and searchsorted on them is meaningless
    sub, intensity = keys[order], np.array([peaks[m] for m in keys], dtype = float)[order]
    out = np.zeros(len(ions))
    for c, target in enumerate(ions):
        j = np.searchsorted(sub, target)
        for k in (j - 1, j):                                      # the nearest peak is one of the two straddling the insertion point, not the first at or above it
            if 0 <= k < len(sub) and abs(sub[k] - target) <= target * tolerance_ppm * 1e-6 and intensity[k] > out[c]:
                out[c] = intensity[k]
    return out


def _match_peaks_loop(ions, charges, padded, tolerance, ppm):
    n, m = ions.shape[0], padded.shape[0]
    hit, best = np.empty(n * charges.shape[0], dtype = np.bool_), np.empty(n * charges.shape[0], dtype = np.int64)
    for k in range(charges.shape[0]):
        c = charges[k]
        shift = (c - 1) * PROTON_MASS
        for i in range(n):
            x = (ions[i] + shift) / c
            lo, hi = 0, m
            while lo < hi:
                mid = (lo + hi) >> 1
                if padded[mid] < x:
                    lo = mid + 1
                else:
                    hi = mid
            d_left, d_right = x - padded[lo - 1], padded[lo] - x
            tol = x * tolerance * 1e-6 if ppm else tolerance
            j = k * n + i
            if d_left <= d_right:
                hit[j], best[j] = d_left <= tol, lo - 2
            else:
                hit[j], best[j] = d_right <= tol, lo - 1
    return hit, best


# _match_peaks_loop compiled on the first call, or None without numba: importing numba takes as long as importing this module, and only many ions per spectrum need it
_MATCH_COMPILED = []


def match_peaks(ions, spec_mz, tolerance, ppm, charges = None):
    """closest-peak matching of many theoretical ions at once, compiled with numba when it is installed, where the charge states are never written out; numpy otherwise\n
    | Arguments:
    | :-
    | ions (array): theoretical m/z values or, with charges, neutral + H+ masses, matched at each charge c as (ion + (c - 1) H+) / c
    | spec_mz (array): m/z values of the spectrum, sorted
    | tolerance (float): m/z tolerance
    | ppm (bool): whether the tolerance is in ppm, or else in m/z
    | charges (array-like): charge states; default:None (ions are m/z values)\n
    | Returns:
    | :-
    | Returns (matched mask, index of the closest peak, the lower one at equal distance); with charges, charge-major (all ions at charges[0] first)
    """
    # The -inf / +inf sentinels give every ion both neighbors without clipping, and their distances need no abs
    padded = np.concatenate(([-np.inf], spec_mz, [np.inf]))
    one = charges is None
    charges = np.ones(1, dtype = np.int64) if one else np.asarray(charges, dtype = np.int64)
    if not _MATCH_COMPILED:
        try:
            from numba import njit
            _MATCH_COMPILED.append(njit(cache = True)(_match_peaks_loop))
        except ImportError:
            _MATCH_COMPILED.append(None)
    if _MATCH_COMPILED[0] is not None:
        return _MATCH_COMPILED[0](np.ascontiguousarray(ions, dtype = np.float64), charges, padded, float(tolerance), bool(ppm))
    mz = ions if one else ((ions[None, :] + (charges[:, None] - 1) * PROTON_MASS) / charges[:, None]).ravel()
    # a NaN ion sorts past the +inf sentinel and matches nothing, as an infinite one does
    pos = np.minimum(np.searchsorted(padded, mz), len(padded) - 1)
    with np.errstate(invalid = 'ignore'):
        d_left, d_right = mz - padded[pos - 1], padded[pos] - mz
        use_left = d_left <= d_right
        return np.where(use_left, d_left, d_right) <= (mz * tolerance * 1e-6 if ppm else tolerance), pos - 1 - use_left


def add_qvalues(df, score = 'score', decoy = 'is_decoy'):
    """target-decoy q-values of top hits, one row per spectrum: decoys / targets at or above each score, made monotone\n
    | Arguments:
    | :-
    | df (dataframe): top hits
    | score (string): column with the score; default:'score'
    | decoy (string): column saying whether a hit is a decoy; default:'is_decoy'\n
    | Returns:
    | :-
    | Returns df sorted by descending score, with the column q_value
    """
    df = df.sort_values(score, ascending = False, kind = 'stable').reset_index(drop = True)
    d = df[decoy].astype(bool).values
    fdr = (np.cumsum(d) / np.maximum(np.cumsum(~d), 1))[np.searchsorted(-df[score].values, -df[score].values, side = 'right') - 1]
    df['q_value'] = np.minimum.accumulate(fdr[::-1])[::-1]
    return df


def _qvalues_of(scores, decoy):
    """target-decoy q-values of scores (higher is better), as add_qvalues gives them (tied scores one FDR), in the order given"""
    scores, decoy = np.asarray(scores, dtype = float), np.asarray(decoy, dtype = bool)
    order = np.argsort(-scores, kind = 'stable')
    s, d = scores[order], decoy[order]
    fdr = (np.cumsum(d) / np.maximum(np.cumsum(~d), 1))[np.searchsorted(-s, -s, side = 'right') - 1]
    q = np.empty(len(s))
    q[order] = np.minimum.accumulate(fdr[::-1])[::-1]
    return q


def _targets_at(scores, decoy, fdr):
    return int(((_qvalues_of(scores, decoy) <= fdr) & ~np.asarray(decoy, dtype = bool)).sum())


def _linear_svm(X, positive, c_pos, c_ratio, signs = None):
    """weights and intercept of an L2-regularized linear SVM with squared hinge loss (liblinear's primal, the intercept regularized as a feature of value 1), each positive
    weighted c_pos and each negative c_pos x c_ratio; with signs, the weight of a feature with sign 1 is at least 0, with -1 at most 0, with 0 free"""
    from scipy.optimize import minimize
    sign = np.where(positive, 1.0, -1.0)
    c = np.where(positive, c_pos, c_pos * c_ratio)
    A = np.hstack([X, np.ones((len(X), 1))]) * sign[:, None]

    def loss(v):
        margin = np.maximum(0.0, 1.0 - A @ v)
        return 0.5 * v @ v + (c * margin * margin).sum(), v - 2.0 * A.T @ (c * margin)
    bounds = None if signs is None else [(0.0, None) if s > 0 else (None, 0.0) if s < 0 else (None, None) for s in signs] + [(None, None)]
    v = minimize(loss, np.zeros(A.shape[1]), jac = True, method = 'L-BFGS-B', bounds = bounds, options = {'maxiter': 2000, 'gtol': 1e-8}).x
    return v[:-1], v[-1]


def _deal(hashes, n, seed):
    """hits dealt into n folds by their key hashes (splitmix64 of each hash offset by the seed): a hit's fold depends on its key and the seed alone"""
    z = hashes + np.uint64(seed * 0x9E3779B97F4A7C15 % 2**64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> np.uint64(31))) % np.uint64(n)).astype(int)


def _semi_supervised_svm(Z, decoy, fdr, iterations, c_pos, c_ratios, seed, signs = None, hashes = None):
    """Percolator's model on standardized features Z: from the single feature that finds the most targets at fdr, SVMs of the targets at fdr against all decoys, each
    iteration's class weights chosen by an inner 3-fold cross-validation counting the targets found at fdr; signs as in _linear_svm, the starting feature taken with its sign;
    with hashes (of the hits' keys, rescore_psms), the inner folds are dealt by them, with the complement of the seed, which no outer dealing takes"""
    inner = np.random.default_rng(seed).integers(0, 3, len(Z)) if hashes is None else _deal(hashes, 3, ~seed)
    allowed = [0] * Z.shape[1] if signs is None else list(signs)
    _, j, sign = max((_targets_at(sign * Z[:, j], decoy, fdr), j, sign) for j in range(Z.shape[1]) for sign in (1, -1) if allowed[j] in (0, sign))
    scores, w, b = sign * Z[:, j], np.eye(Z.shape[1])[j] * sign, 0.0
    previous = None
    for iteration in range(iterations):
        positive = ~decoy & (_qvalues_of(scores, decoy) <= fdr)
        # the same positives as the iteration before train the same models, and every later iteration would repeat it
        if previous is not None and np.array_equal(positive, previous):
            break
        previous = positive
        train = positive | decoy
        best = (-1, None)
        for c in c_pos:
            for r in c_ratios:
                found = 0
                for k in range(3):
                    fit = train & (inner != k)
                    wk, bk = _linear_svm(Z[fit], positive[fit], c, r, signs)
                    found += _targets_at(Z[inner == k] @ wk + bk, decoy[inner == k], fdr)
                best = max(best, (found, (c, r)), key = lambda x: x[0])
        w_new, b_new = _linear_svm(Z[train], positive[train], *best[1], signs)
        new = Z @ w_new + b_new
        # an iteration that loses a tenth of the targets ends the training with the model before it
        if iteration and _targets_at(new, decoy, fdr) < 0.9 * _targets_at(scores, decoy, fdr):
            break
        scores, w, b = new, w_new, b_new
    return w, b


def _fold_model(Z, decoy, fdr, iterations, c_pos, c_ratios, seed, signs, hashes = None):
    """_semi_supervised_svm of one fold, in this process or a pool's, BLAS on one thread: the products of rescoring are small, so its threads cost more than they save
    (the results are the same)"""
    with threadpool_limits(1):
        return _semi_supervised_svm(Z, decoy, fdr, iterations, c_pos, c_ratios, seed, signs, hashes)


def rescore_psms(features, decoy, fdr = 0.01, fallback = 0, folds = 3, iterations = 10, c_pos = (0.1, 1.0, 10.0), c_ratios = (1.0, 3.0, 10.0), min_decoys = 100, seed = 1,
                 details = None, signs = None, pool_map = None, held = None, keys = None):
    """Percolator-style semi-supervised rescoring of top hits (one per spectrum; Kall et al., Nat Methods 2007): a linear SVM learns from the targets at fdr and all decoys
    which combination of features separates them, cross-validated so that no hit is scored by a model that saw it\n
    | Arguments:
    | :-
    | features (array or dataframe): hits x features, higher-is-better or not, any scale (standardized here)
    | decoy (array): whether each hit is a decoy
    | fdr (float): q-value of the targets each model learns from and is judged by; default:0.01
    | fallback (int): column of the search's own score; a fold whose model finds fewer targets at fdr on its training hits than this column keeps it; default:0
    | folds (int): hits are split at random into this many folds, each scored by a model trained on the others; default:3
    | iterations (int): training rounds per model; default:10
    | c_pos (tuple): SVM costs of positives tried; default:(0.1, 1.0, 10.0)
    | c_ratios (tuple): ratios of the cost of negatives to that of positives tried; default:(1.0, 3.0, 10.0)
    | min_decoys (int): with fewer decoys the hits are too few to learn from and None is returned; default:100
    | seed (int): seed of the fold assignment; default:1
    | details (list): if a list, receives one dict per fold: 'weights' (on standardized features), 'intercept', 'kept' (False where the fallback column was kept)
    | signs (list): per feature, 1 if it may only raise a score (evidence), -1 if it may only lower it (e.g., a mass error), 0 if free; without it every weight is free. A free
    |             feature that overlaps others (a count the score already holds) can take an inverted weight and reward a hit for missing evidence. With signs, each fold
    |             bounds every signed feature but the fallback column on its evidence side (the top with 1, the bottom with -1) at the most its confident targets (its
    |             training targets at fdr by the fallback column) reach; default:None
    | pool_map (callable): a map such as a process pool's map or imap, which trains the folds' models side by side, with the same results; default:None (one after the
    |             other in this process)
    | held (array): whether each hit is held out of training (a new kind of candidate): no model learns from it or from its features' scale, each held hit gets the mean of the
    |             folds' calibrated scores, and every other hit's score is the one it gets without the held hits; default:None (every hit trains)
    | keys (list): per hit, what identifies its spectrum (e.g., a (run, scan) tuple): with keys, each hit's fold, outer and inner, is dealt by a hash of its key and the seed,
    |             so that a hit added or taken elsewhere moves no other hit to another fold; default:None (folds dealt at random by row position, which a hit added or taken
    |             re-deals for every hit after it)\n
    | Returns:
    | :-
    | Returns an array of scores on one scale across folds (each fold's fdr cut at 0, its decoys' median at -1), or None with fewer than min_decoys decoys among the hits that train
    """
    X = np.asarray(features, dtype = float)
    decoy = np.asarray(decoy, dtype = bool)
    held = np.zeros(len(X), dtype = bool) if held is None else np.asarray(held, dtype = bool)
    fit = ~held
    if decoy[fit].sum() < min_decoys or (~decoy[fit]).sum() < min_decoys:
        return None
    X = np.where(np.isfinite(X), X, np.nanmedian(np.where(np.isfinite(X[fit]), X[fit], np.nan), axis = 0))
    sd = X[fit].std(axis = 0)
    Z = (X - X[fit].mean(axis = 0)) / np.where(sd > 0, sd, 1.0)
    # Dealt by row position, one hit added or taken re-deals every fold after it and retrains every model: on a serum run, 49 more hits of a new peptide form moved 87
    # spectra out of 1% FDR and 35 in, with every search score unchanged. Dealt by their keys' hashes, the other hits keep their folds
    # (a 64-bit hash of each key, a tuple's parts joined by a unit separator, the same in every process and session)
    from hashlib import blake2b
    hashes = None if keys is None else np.array([int.from_bytes(blake2b(('\x1f'.join(map(str, k)) if isinstance(k, tuple) else str(k)).encode(), digest_size = 8).digest(),
                                                                'little') for k in keys], dtype = np.uint64)[fit]
    fold = np.random.default_rng(seed).integers(0, folds, int(fit.sum())) if keys is None else _deal(hashes, folds, seed)
    held_scores = np.zeros(int(held.sum()))
    Zh, Z, decoy = Z[held], Z[fit], decoy[fit]
    # With signs, a weight says nothing beyond the values of the targets it learned from: each fold bounds its signed features (not the fallback column) on their evidence
    # side at the most its confident targets reach. Unbounded, a sparse feature with a small weight lifted a hit far out on it to the top: on an O-GlcNAc spike-in in yeast
    # (6,589 hits), a decoy 26 SD out on an explained-intensity share none of the 34 targets at 1% by the search score held ranked 20th among the glycopeptides and put 30
    # synthetic ones (search scores 13-43) behind it at q 0.022; over fold seeds 1-3, 105, 47, 121 spectra at 1% unbounded against 121, 120, 120 bounded
    side = np.where(np.arange(Z.shape[1]) == fallback, 0, 0 if signs is None else np.asarray(signs))
    Zs = []
    for k in range(folds):
        confident = (_qvalues_of(Z[fold != k, fallback], decoy[fold != k]) <= fdr) & ~decoy[fold != k]
        reach = Z[fold != k][confident] if confident.any() else np.zeros((1, Z.shape[1]))
        lo = np.where((side < 0) & confident.any(), reach.min(axis = 0), -np.inf)
        hi = np.where((side > 0) & confident.any(), reach.max(axis = 0), np.inf)
        Zs.append((np.clip(Z, lo, hi), np.clip(Zh, lo, hi)))
    jobs = [(_fold_model, (Zs[k][0][fold != k], decoy[fold != k], fdr, iterations, c_pos, c_ratios, seed + k, signs, None if keys is None else hashes[fold != k]), {})
            for k in range(folds)]
    models = list((pool_map or map)(_run_job, jobs))
    out = np.empty(len(Z))
    with threadpool_limits(1):
        for k, (w, b) in enumerate(models):
            train, test = fold != k, fold == k
            Zk, Zhk = Zs[k]
            kept = _targets_at(Zk[train] @ w + b, decoy[train], fdr) >= _targets_at(Zk[train, fallback], decoy[train], fdr)
            if not kept:
                w, b = np.eye(Z.shape[1])[fallback], 0.0
            trained = Zk[train] @ w + b
            q = _qvalues_of(trained, decoy[train])
            found = (q <= fdr) & ~decoy[train]
            cut = trained[found].min() if found.any() else np.median(trained[~decoy[train]])
            out[test] = (Zk[test] @ w + b - cut) / max(cut - np.median(trained[decoy[train]]), 1e-9)
            held_scores += (Zhk @ w + b - cut) / max(cut - np.median(trained[decoy[train]]), 1e-9) / folds
            if details is not None:
                details.append({'weights': w, 'intercept': b, 'kept': bool(kept)})
    full = np.empty(len(held))
    full[~held], full[held] = out, held_scores
    return full


def deisotope_ms2(peaks, precursor_charge, mass_tolerance = 0.2, sum_intensities = True, min_intensity = 0.0, min_isotope_count = 2,
                  validate_pattern = False, relabel = False, bound_isotope_ratio = False, return_charges = False):
    """collapses isotope patterns of an MS2 spectrum onto their monoisotopic peak\n
   | Arguments:
   | :-
   | peaks (dict): dictionary of form (fragment) m/z : intensity
   | precursor_charge (int): highest fragment charge whose isotope spacing is tested
   | mass_tolerance (float): m/z tolerance for isotope spacing and for peaks consumed by a pattern; a peak within it of a more intense one is that peak's
   |                         shoulder and dropped; default:0.2
   | sum_intensities (bool): whether a pattern's monoisotopic peak carries the summed intensity of the pattern; default:True
   | min_intensity (float): peaks below this intensity are ignored; default:0.0
   | min_isotope_count (int): minimum number of peaks of a pattern; default:2
   | validate_pattern (bool): whether a pattern only continues with peaks of 5-120% of the intensity of its previous peak; default:False
   | relabel (bool): whether a pattern whose first peak has less than half the intensity of its most intense peak is named by the latter; default:False
   | bound_isotope_ratio (bool): whether each peak of a pattern has at most max(1, 0.0011 x fragment mass) times the intensity of the previous one, as
   |                         isotope patterns of glycans and peptides do (used for glycopeptides); default:False
   | return_charges (bool): whether to also return the charge each isotope pattern's spacing shows, as a dictionary of form monoisotopic m/z : charge
   |                        (a peak without a pattern is not in it); default:False\n
   | Returns:
   | :-
   | Returns a dictionary of form (fragment) m/z : intensity, sorted by descending intensity, and with return_charges the charges of the patterns
   """
    # a NaN m/z is no peak (it used to make the whole spectrum one peak at NaN)
    items = [(m, i) for m, i in peaks.items() if i >= min_intensity and m == m]
    arr = np.array([m for m, _ in items], dtype = float)
    # Float masses (pooled spectra have numpy float64 ones, whose every comparison and subtraction in the loops below costs several times a float's) are
    # sorted with numpy and compared as floats; the peaks keep their own masses and intensities. As distinct keys, they sort as the (m/z, intensity) pairs
    plain = {type(m) for m, _ in items} <= {float, np.float64}
    order = np.argsort(arr, kind = 'stable') if plain else None
    sorted_peaks = [items[k] for k in order.tolist()] if plain else sorted(items)
    # plain lists and bisect, as indexing numpy arrays element by element in these loops was most of the time
    arr = arr[order] if plain else np.array([m for m, _ in sorted_peaks], dtype = float)
    masses = arr.tolist() if plain else [m for m, _ in sorted_peaks]
    ints = [float(i) if type(i) is np.float64 else i for _, i in sorted_peaks]
    # A peak within mass_tolerance of a more intense one (or of an equal one at lower m/z) is its shoulder or split centroid, no peak of its own: else,
    # first in the sweep by m/z, a shoulder 0.02 Da below an oxonium ion took up the ion and dropped its intensity
    # (compared k peaks apart for all peaks at once, k up to the most peaks within one tolerance window)
    lo, hi, idx, iv = np.searchsorted(arr, arr - mass_tolerance), np.searchsorted(arr, arr + mass_tolerance, side = 'right'), np.arange(len(arr)), np.array(ints, dtype = float)
    shoulder = np.zeros(len(arr), dtype = bool)
    for k in range(1, int((hi - lo).max(initial = 1))):
        above, below = idx + k < hi, idx - k >= lo
        shoulder[above] |= iv[idx[above] + k] > iv[above]
        shoulder[below] |= iv[idx[below] - k] >= iv[below]
    if shoulder.any():
        keep = np.flatnonzero(~shoulder)
        sorted_peaks, ints, arr = [sorted_peaks[k] for k in keep.tolist()], [ints[k] for k in keep.tolist()], arr[keep]
        masses = arr.tolist() if plain else [m for m, _ in sorted_peaks]
    consumed = [False] * len(sorted_peaks)
    swept, charges = {}, {}
    spacings = [1.0034 / z for z in range(1, precursor_charge + 1)]
    # Whether any peak lies one isotope spacing of a tested charge above a peak, for all peaks at once (with the bounds the search below computes): a peak
    # without one starts no pattern, which spares most peaks of a pooled orbitrap or TOF spectrum the search
    partner = np.zeros(len(arr), dtype = bool)
    for spacing in spacings:
        start = np.maximum(np.searchsorted(arr, arr + spacing - mass_tolerance), np.arange(1, len(arr) + 1))
        partner |= (start < len(arr)) & (arr[np.minimum(start, len(arr) - 1)] <= arr + spacing + mass_tolerance)
    # A peak takes up every peak within mass_tolerance of it, those after it found for all float masses at once as bisect finds them. One that takes up none
    # and starts no pattern stays as it is unless an earlier pattern takes it up, so the sweep leaves it out
    upper = np.searchsorted(arr, arr + mass_tolerance, side = 'right') if plain else None
    sweep = np.flatnonzero(partner | (upper > np.arange(1, len(arr) + 1))).tolist() if plain and min_isotope_count > 1 else range(len(masses))
    partner, upper = partner.tolist(), upper.tolist() if plain else None
    for i in sweep:
        current_mass = masses[i]
        # Skip if already processed
        if consumed[i]:
            continue
        if plain:
            consumed[i + 1:upper[i]] = [True] * (upper[i] - i - 1)
        else:
            lo, hi = bisect.bisect_left(masses, current_mass - mass_tolerance), bisect.bisect_right(masses, current_mass + mass_tolerance)
            consumed[lo:hi] = [True] * (hi - lo)
        best_pattern, best_charge = [i], None
        # Check all charge states
        for z, spacing in enumerate(spacings if partner[i] else [], 1):
            next_mass = current_mass
            charge_pattern = [i]
            # With bound_isotope_ratio, an isotope peak is at most max(1, 0.0011 x fragment mass) times the peak before it (twice the M+1 share of
            # glycans and peptides per Da): else a weak peak one isotope spacing below an oxonium or Y ion takes it up as its 13C peak
            bound = max(1.0, 0.0011 * current_mass * 1.0034 / spacing) if bound_isotope_ratio else math.inf
            # Fast-forward to relevant mass range
            start_idx = bisect.bisect_left(masses, next_mass + spacing - mass_tolerance, i + 1)
            for j in range(start_idx, len(masses)):
                candidate_mass = masses[j]
                if candidate_mass > next_mass + spacing + mass_tolerance:
                    break
                if consumed[j]:
                    continue
                if abs(candidate_mass - next_mass - spacing) <= mass_tolerance:
                    if validate_pattern and not (ints[charge_pattern[-1]] * 0.05 <= ints[j] <= ints[charge_pattern[-1]] * 1.20):
                        continue
                    if ints[j] > ints[charge_pattern[-1]] * bound:
                        continue
                    charge_pattern.append(j)
                    next_mass = candidate_mass
            if len(charge_pattern) > len(best_pattern):
                best_pattern, best_charge = charge_pattern, z
        if len(best_pattern) >= min_isotope_count:
            apex = max(best_pattern, key = ints.__getitem__)
            # With relabel, a pattern whose first peak is less than half its most intense one is named by the most intense: in spectra pooled from many
            # MS2, a noise peak 1-3 Da below a fragment starts its 'pattern'
            mono_mass = sorted_peaks[apex if relabel and ints[apex] > 2 * ints[i] else i][0]
            for j in best_pattern[1:]:
                lo, hi = max(bisect.bisect_left(masses, masses[j] - mass_tolerance), i), bisect.bisect_right(masses, masses[j] + mass_tolerance)
                consumed[lo:hi] = [True] * (hi - lo)
            swept[i] = (mono_mass, sum(sorted_peaks[j][1] for j in best_pattern) if sum_intensities else sorted_peaks[i][1])
            charges[mono_mass] = best_charge
        else:
            swept[i] = sorted_peaks[i]
    deisotoped = dict(ranked_peaks(dict(swept.get(i) or peak for i, (peak, taken) in enumerate(zip(sorted_peaks, consumed)) if i in swept or not taken)))
    return (deisotoped, charges) if return_charges else deisotoped


def spectrum_hits(input_string, peaks, charge, mass_threshold = 0.5, mass_threshold_ppm = None, mass_tag = None, sample_prep = 'underivatized', max_cleavages = 3, **kwargs):
    """CandyCrumbs of an MS2 spectrum as the app and the batch report draw it: on its monoisotopic peaks, so isotope peaks stay unlabeled\n
    | Arguments:
    | :-
    | input_string (string/dict): anything CandyCrumbs accepts, i.e., a glycan, a composition, a peptide*glycan* string, or an input dict
    | peaks (dict): MS2 spectrum as m/z : intensity
    | charge (int): signed precursor charge
    | mass_threshold (float): fragment tolerance in Da, also the window of deisotoping (at most 0.05); default:0.5
    | mass_threshold_ppm (float): fragment tolerance in ppm, which then bounds the matches alone; default:None
    | mass_tag (float): mass of the glycan label or reducing end modification, as in CandyCrumbs; default:None
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
    | max_cleavages (int): maximum concurrent fragmentations per mass; default:3
    | **kwargs: passed straight to CandyCrumbs, e.g., fragmentation_method, disable_X_cross_rings, sialic_derivatization\n
    | Returns:
    | :-
    | Returns the CandyCrumbs hit_dict, for plot_annotated_spectrum
    """
    # As the pipeline scores deisotoped spectra: offered to CandyCrumbs, the M+1 and M+2 of carbon-rich (permethylated) fragments took cross-ring or
    # three-cleavage labels. A pattern whose apex is more than twice its first peak keeps both: the first is a noise peak below a fragment as often as the
    # monoisotopic peak of a heavy fragment, whose M+1 is often the most intense one (and more so when the isolation window centered the precursor's M+1);
    # glycopeptides with bounded isotope ratios, as the glycopeptide functions score them
    glycopeptide = bool(resolve_spectrum_input(input_string)[0])
    readings = [deisotope_ms2(peaks, max(abs(charge), 1), min(mass_threshold, 0.05), relabel = relabel, bound_isotope_ratio = glycopeptide, return_charges = True)
                for relabel in (False, True)]
    mono = sorted({m for deisotoped, _ in readings for m in deisotoped})
    # Where isotopes are resolved (accurate MS2), a peak whose 13C peak lies 1.003 above it, with none at half or a third of that, is singly charged and only
    # takes singly charged fragments: else small peaks took doubly and triply charged fragments of three cleavages. A peak half a spacing away can be another
    # ion's by chance, so a multiply charged pattern restricts nothing
    masses = np.sort(np.fromiter(peaks, dtype = float, count = len(peaks)))
    between = lambda m: any(peaks[x] > peaks[m] for k in (2, 3) for x in masses[np.searchsorted(masses, m + 1.0034 / k - 0.01):np.searchsorted(masses, m + 1.0034 / k + 0.01)].tolist())
    seen = {m: z for _, charges in readings for m, z in charges.items() if z == 1 and (abs(charge) < 2 or not between(m))} if (
        mass_threshold_ppm is not None or mass_threshold <= 0.05) else None
    # (a ppm tolerance alone bounds the matches: CandyCrumbs' Da window, 0.5 by default, is then wider at any fragment m/z)
    return CandyCrumbs(input_string, mono, None if mass_threshold_ppm is not None else mass_threshold, mass_threshold_ppm = mass_threshold_ppm,
                       max_cleavages = max_cleavages, simplify = True, charge = charge, mass_tag = mass_tag, sample_prep = sample_prep,
                       intensities = [peaks[m] for m in mono], fragment_charges = seen, **kwargs)


def plot_annotated_spectrum(input_string, spectrum, intensities = None, mass_threshold = None,
                            max_cleavages = 3, mass_tag = None, sample_prep = 'underivatized',
                            disable_global_mods = False, prior_weight = 1.0, charge = None, ax = None,
                            annotate_top_n = None, annotation_threshold = 0.05, figsize = None,
                            draw_glycans = True, glycan_zoom = 0.25, max_glycan_cartoons = None,
                            label_fontsize = 6, max_label_levels = 6, filepath = '', hit_dict = None, mz_labels = False, diagnostic = None, cartoons = None,
                            palette = None, mirror = None, ladder_ax = None, title = None, **kwargs):
    """Plots an MS2 spectrum annotated with CandyCrumbs fragment assignments\n
    | Arguments:
    | :-
    | input_string (string/dict): anything CandyCrumbs accepts, i.e., a glycan, a peptide*glycan* string, or an input dict
    | spectrum (dataframe/list): either the prediction dataframe from wrap_inference, or the observed m/z values
    | intensities (list): the peak_d list from wrap_inference when spectrum is a dataframe, else the intensities
    | mass_threshold (float): maximum tolerated mass difference for fragment matching; default:None (see CandyCrumbs)
    | max_cleavages (int): maximum concurrent fragmentations per mass; default:3
    | mass_tag (float): mass of the glycan label or reducing end modification; default:None
    | sample_prep (string): underivatized/permethylated/deuteropermethylated/peracetylated/deuteroperacetylated; default:'underivatized'
    | disable_global_mods (bool): whether to disable global modifications; default:False
    | prior_weight (float): weighting of prior-informed scoring; default:1.0
    | charge (int): charge state of the precursor ion; taken from the dataframe when available; default:None
    | ax (viscose axes): axes at a fixed place (Figure.add_axes) to plot on, creates a new figure if None; default:None
    | annotate_top_n (int): only label the N most intense annotated peaks; default:None (label all)
    | annotation_threshold (float): minimum relative intensity (0-1) to label a peak, but diagnostic peaks and a glycopeptide's backbone ions (each ion its
    |                               peptide ladder counts, at its most intense peak) are labeled whatever their intensity; default:0.05
    | figsize (tuple): figure size if creating a new figure; default:None (chosen for the input type)
    | draw_glycans (bool): whether to add SNFG cartoons for glycan fragments, drawn as vector glyphs that stay sharp at any size and resolution; a composition's
    |                      cartoon, with any loss or charge written beside its symbols, names its peaks in place of a text label; default:True
    | glycan_zoom (float): scale of the SNFG cartoons, as a share of GlycoDraw's 30 points per symbol; default:0.25
    | max_glycan_cartoons (int): the most cartoons to draw; they are placed in this order wherever they fit without overlapping each other, the
    |                            title, or another cartoon's leader, near their peak: fragments of diagnostic peaks first, then single glycosidic
    |                            cleavages, then the rest, most intense first within each; default:None (as many as fit)
    | label_fontsize (int): font size of the peak labels; default:6
    | max_label_levels (int): how many times to push a label clear of its neighbors before dropping it; default:6
    | filepath (string): where to save the figure; default:'' (not saved)
    | hit_dict (dict): CandyCrumbs output for these peaks and settings if already computed (e.g., outside a drawing lock); default:None (computed here)
    | mz_labels (bool): whether each label also gives the peak's observed m/z, and unannotated peaks above annotation_threshold get their m/z in gray where
    |                   there is room; default:False
    | diagnostic (list): m/z (to 2 decimals or better) of peaks that tell this structure apart from its alternatives (e.g., the supporting peaks of
    |                    supporting_ions); they are labeled whatever their intensity, in lilac, and their fragments are drawn as cartoons first; default:None
    | cartoons (dict): fragment IUPAC (of a composition, followed by the loss or charge it shows, e.g., 'N1 -H2O') -> True to draw that fragment's cartoon
    |                  before all others, the last one in the dict first (beyond max_glycan_cartoons and max shift, across other leaders if need be, and smaller if
    |                  it is too tall for the room above the axes), its 'xy' from cartoon_boxes to draw it there as long as the spot is free, else as with True,
    |                  False to leave it out; or the m/z of an annotated peak (negative for the mirror's) -> True to name that peak whatever its intensity, after all
    |                  others, False to leave its label, or its composition's cartoon, undrawn with its room kept, so that nothing else moves; the axes'
    |                  cartoon_fragments maps every peak with a cartoon fragment to (fragment IUPAC, drawn), their peak_labels list every label as a dict of
    |                  'xy' (peak in data coordinates), 'text', and 'box' (its extent in points from its peak), and their cartoon_boxes every cartoon drawn as a dict
    |                  of 'xy' (m/z and fraction of the axes' height of its center), 'box' (its extent in points from there), 'fragment', 'peaks', and 'names' (whether
    |                  it stands in place of its peaks' labels, as a composition's does), and their hidden_labels the labels and cartoons left undrawn, in the same form; default:None
    | palette (string): viscose palette of a new figure; default:None (one chosen with viscose.set_palette, else CandyCrunch's)
    | mirror (dict): a second spectrum of the same precursor drawn below the axis, annotated with the same input, e.g., the EThcD or ETD scan an HCD scan
    |                triggered: 'mzs' and 'intensities', and optionally 'charge' (default: charge), 'mass_threshold', 'hit_dict' (its CandyCrumbs output), 'title'
    |                (named at its lower right), and 'kwargs' for its CandyCrumbs (e.g., {'fragmentation_method': 'EThcD', 'mass_threshold_ppm': 20}), which
    |                replace this spectrum's; its labels hang below its peaks, the peptide ladder shows the bonds either spectrum covers, and the axes' mirror_labels list its
    |                labels as peak_labels do; default:None
    | ladder_ax (viscose axes): axes for a glycopeptide's peptide ladder when ax is given, e.g., a band above it; default:None (an inset in ax)
    | title (string): title over the spectrum, '' for none; default:None (names the structure)
    | **kwargs: passed straight to CandyCrumbs, e.g., mass_threshold_ppm, fragmentation_method, max_global_mods, n_term_modification\n
    | Returns:
    | :-
    | (1) the CandyCrumbs hit_dict for downstream use
    | (2) the viscose axes, whose figure can be saved with ax.figure.save
    """
    if isinstance(spectrum, pd.DataFrame):
        top1_preds = [p[0][0] if p else '' for p in spectrum['predictions']]
        matches = [i for i, pred in enumerate(top1_preds) if pred == input_string]
        if not matches:
            raise ValueError(f"'{input_string}' not found as a top1 prediction in the prediction dataframe")
        if intensities is None:
            raise ValueError("intensities must be the peak_d list wrap_inference returns with spectra = True when spectrum is its dataframe")
        peak_d = intensities[matches[0]]
        charge = spectrum.iloc[matches[0]]['charge'] if charge is None else charge
        mz_values = np.array(sorted(peak_d.keys()), dtype = float)
        peak_intensities = np.array([peak_d[mz] for mz in mz_values], dtype = float)
    else:
        if intensities is None:
            raise ValueError("intensities must be given alongside a list of m/z values")
        mz_values, peak_intensities = np.asarray(spectrum, dtype = float), np.asarray(intensities, dtype = float)
        order = np.argsort(mz_values)
        mz_values, peak_intensities = mz_values[order], peak_intensities[order]
        if charge is None:
            raise ValueError("charge must be given when passing raw m/z values")
    if not len(mz_values):
        raise ValueError("The spectrum has no peaks to plot")
    rel_intensities = peak_intensities / peak_intensities.max() * 100 if peak_intensities.max() > 0 else peak_intensities
    hit_dict = hit_dict if hit_dict is not None else CandyCrumbs(input_string, mz_values.tolist(), mass_threshold, max_cleavages = max_cleavages,
                           simplify = True, charge = charge, mass_tag = mass_tag, sample_prep = sample_prep, intensities = peak_intensities.tolist(),
                           disable_global_mods = disable_global_mods, prior_weight = prior_weight, **kwargs)
    if mirror is not None:
        # the mirrored spectrum, scaled to its own base peak and annotated with the same input, its own CandyCrumbs settings in place of this one's
        mirror_mz = np.asarray(mirror['mzs'], dtype = float)
        order = np.argsort(mirror_mz)
        mirror_mz, mirror_int = mirror_mz[order], np.asarray(mirror['intensities'], dtype = float)[order]
        mirror_rel = mirror_int / mirror_int.max() * 100 if len(mirror_int) and mirror_int.max() > 0 else mirror_int
        mirror_charge = mirror.get('charge', charge)
        mirror_hits = mirror['hit_dict'] if mirror.get('hit_dict') is not None else CandyCrumbs(input_string, mirror_mz.tolist(), mirror.get('mass_threshold', mass_threshold),
                                                                                            max_cleavages = max_cleavages, simplify = True, charge = mirror_charge, mass_tag = mass_tag,
                                                                                            sample_prep = sample_prep, intensities = mirror_int.tolist(),
                                                                                            disable_global_mods = disable_global_mods, prior_weight = prior_weight,
                                                                                            **(kwargs | mirror.get('kwargs', {})))
    peptide, glycans, glycosites = resolve_spectrum_input(input_string)
    # every glycan as given, a composition dict written out (HexNAc(1)Hex(1)), joined in site order
    glycan_string = ' + '.join(g if isinstance(g, str) else ''.join(f'{k}({v})' for k, v in g.items()) for g in glycans)
    from candycrunch.utils import figure as new_figure
    from viscose.text import GLYPH_SYMBOL, glyph, width as text_width
    own_figure = ax is None
    if ax is None:
        page_width, page_height = figsize or ((13, 5.6) if peptide else (12, 4.6))
        figure = new_figure(page_width, page_height, palette)
        left, bottom, wide, room = 0.65 / page_width, 0.55 / page_height, 1 - 0.85 / page_width, 1 - 0.95 / page_height
        ladder = 0.22 * room if peptide else 0
        tall = room - ladder - (0.04 if peptide else 0)
        if draw_glycans and glycans:
            tall = tall / 1.4 if mirror is None else max(tall - 0.8 / page_height, tall / 1.4)
        ax = figure.add_axes([left, bottom, wide, tall])
        if peptide:
            ladder_ax = figure.add_axes([left, bottom + room - ladder, wide, ladder])
    elif peptide and ladder_ax is None:
        ax.figure.layout()
        ladder_ax = ax.figure.add_axes([(ax.rect[0] + 0.28 * ax.rect[2]) / ax.figure.width, (ax.rect[1] + 0.58 * ax.rect[3]) / ax.figure.height,
                                        0.70 * ax.rect[2] / ax.figure.width, 0.30 * ax.rect[3] / ax.figure.height])
    # Final limits before anything is placed in points: labels and cartoons are laid out for this data-to-page mapping
    if mirror is None:
        ax.set_xlim(mz_values.min() - 20, mz_values.max() + 20)
        ax.set_ylim(0, 104)
    else:
        ax.set_xlim(min(mz_values.min(), mirror_mz.min(initial = np.inf)) - 20, max(mz_values.max(), mirror_mz.max(initial = -np.inf)) + 20)
        ax.set_ylim(-104, 104)

    def annotated(mzs, rels, hits, z_precursor):
        """(m/z, relative intensity, label, kind, Domon-Costello name, rank) of a spectrum's annotated peaks"""
        found = []
        for mz, rel_int in zip(mzs, rels):
            hit = hits.get(mz)
            if not hit:
                continue
            dc_name = hit['Domon-Costello nomenclatures'][0]
            kind = classify_fragment(dc_name)
            oxonium = identify_oxonium(hit['Theoretical fragment masses'][0]) if kind in ('oxonium', 'glycan') and z_precursor > 0 else None
            flat = [y for sub in dc_name for y in sub] if dc_name and isinstance(dc_name[0], list) else list(dc_name)
            shown = [x for x in flat if x != 'No Peptide' and not str(x).startswith('loss of')]
            label = oxonium if oxonium else domon_costello_to_label(shown or ['M'])
            z = hit['Fragment charges'][0]
            if abs(z) > 1:
                label += f" [{'+' if z > 0 else ''}{z}]"
            rank = 0 if diagnostic is not None and np.any(np.isclose(np.asarray(diagnostic, dtype = float), mz, rtol = 0, atol = 0.0051)) else 1 if len(shown) == 1 and re.match(r'[BCYZ]_\d', str(shown[0])) else 2
            found.append((mz, rel_int, label, kind, dc_name, rank))
        if annotate_top_n is not None:
            keep = {id(p) for p in sorted(found, key = lambda x: -abs(x[1]))[:annotate_top_n]}
            found = [p for p in found if id(p) in keep]
        return found

    peaks = annotated(mz_values, rel_intensities, hit_dict, charge)
    mirror_peaks = annotated(mirror_mz, -mirror_rel, mirror_hits, mirror_charge) if mirror is not None else []
    # Every stick in gray, each annotated one named as its label reads, which an interactive SVG says under the mouse and lights up in both halves of a mirror
    ion_of = {p[0]: p[2] for p in peaks}
    ax.vlines(mz_values, 0, rel_intensities, color = 'muted', lw = 0.8, alpha = 0.4, names = [ion_of.get(mz) for mz in mz_values])
    if mirror is not None:
        mirror_ion_of = {p[0]: p[2] for p in mirror_peaks}
        ax.vlines(mirror_mz, 0, -mirror_rel, color = 'muted', lw = 0.8, alpha = 0.4, names = [mirror_ion_of.get(mz) for mz in mirror_mz])
        ax.axhline(0.0, color = 'muted', lw = 0.6, dash = None)
    # Each label sits directly above its peak (below it in a mirror), lifted only as far as its neighbors require, with a dotted
    # leader whenever it had to move; anything that cannot be placed at all is dropped rather than overlaid
    figure = ax.figure.layout()
    frame_x, frame_y, frame_width, frame_height = ax.rect
    placed, label_tops, ax.peak_labels, ax.cartoon_boxes, ax.mirror_labels, ax.hidden_labels, label_leaders, leaders = [], {}, [], [], [], [], [], []
    zero = float(ax.page(mz_values[0], 0.0)[1])
    # A structure's glycan-only ions get a cartoon; on a peptide-bearing fragment the picture would just repeat the intact glycan. One cartoon per distinct
    # structure, anchored on its most intense member with a leader from every peak it explains: an oxonium series shares a structure and differs only by a
    # neutral loss, so a box per loss repeats the same picture and drags them away from their peaks. A composition's cartoon is its peak's name instead of
    # text, with each loss or charge written beside its symbols (HexNAc - H2O: the HexNAc symbol with -H2O), and so is that of every ion keeping a whole
    # composition of the glycan, with its peptide written before it (Pep + the symbols of a Y ion): glycan-only ions in the band above the axes, and the
    # others, those the band has no room for, and a mirror's as their peaks' labels; text only where no drawing fits
    groups, pictures, cartoons = {}, {}, cartoons or {}
    # cartoons come from the glycans as CandyCrumbs named their fragments: derivatized (heavier sialic acids, or lighter lactones, can reorder the chains)
    drawn = [derivatize_carboxyls(g, kwargs['sialic_derivatization']) if kwargs.get('sialic_derivatization') is not None and isinstance(g, str) and
             not is_composition(g) else g for g in glycans] if draw_glycans else []
    composition = bool(drawn) and all(not isinstance(g, str) or is_composition(g) for g in drawn)

    drawings = {}

    def picture(peak, hits):
        """(key, fragment IUPAC, loss or charge written after it, peptide part written before it) of an ion's cartoon, or None: a glycan-only ion's, and with
        compositions that of every ion keeping a whole composition of the glycan, written 'Pep +' (Y and Z ions) or as its backbone ion and + before the
        symbols"""
        if id(peak) not in drawings:
            drawings[id(peak)] = make_picture(peak, hits)
        return drawings[id(peak)]

    def make_picture(peak, hits):
        mz, _, _, kind, dc_name, _ = peak
        glycan_only = kind in ('oxonium', 'glycan')
        frag_iupac = fragment_cartoon(drawn, dc_name) if drawn and (glycan_only or composition) else None
        if frag_iupac is None or glyph('fragment', frag_iupac) is None:
            return None
        extra, prefix = '', ''
        if composition:
            # a Z ion is Y - H2O and a C ion B + H2O; then its losses as the label names them, but a sulfate or phosphate lost, which fragment_cartoon takes off
            # the composition, and a charge above one
            flat = [y for sub in dc_name for y in (sub if isinstance(sub, list) else [sub])]
            ions = {str(cut)[0] for cut in flat if re.fullmatch(r'[BCYZ] \S+', str(cut))}
            extra = ('-H2O' if 'Z' in ions else '+H2O' if 'C' in ions else '') + ''.join(f'{sign}{term}' for cut in flat if str(cut).startswith('M_')
                                                                                          for sign, term in global_mod_terms(str(cut)[2:]) if term not in ('SO4', 'PO4'))
            z = hits[mz]['Fragment charges'][0]
            extra += f" [{'+' if z > 0 else ''}{z}]" if abs(z) > 1 else ''
            if not glycan_only:
                part = [str(t) for t in dc_name[0] if not str(t).startswith('M_')] if isinstance(dc_name[0], list) else []
                prefix = ('Pep' if part == ['Peptide'] else domon_costello_to_label(part)) + ' +' if part else ''
        return ' '.join(x for x in (prefix, frag_iupac, extra) if x), frag_iupac, extra, prefix

    # A peak is labeled at the label threshold, and a diagnostic peak and each backbone ion the peptide ladder counts whatever its intensity: the spectrum
    # names every ion the ladder shows, at its most intense peak of either spectrum (as a share of its own base peak)
    ions = {}
    for peak in peaks + mirror_peaks:
        for token in (peak[4][0] if peak[4] and isinstance(peak[4][0], list) else []):
            if re.fullmatch(r'[abcwxyz](?:-1|\+1)?_\d+', str(token)) and abs(peak[1]) > ions.get(str(token), (-1.0, None))[0]:
                ions[str(token)] = (abs(peak[1]), id(peak))
    ladder_ion = lambda peak, named = {i for _, i in ions.values()}: id(peak) in named
    worth = lambda peak: abs(peak[1]) >= annotation_threshold * 100 or peak[5] == 0 or ladder_ion(peak)
    switched = lambda mz, rel_int: cartoons.get(-mz if rel_int < 0 else mz)
    for peak in peaks:
        # A leader to a noise-level peak is a line across the plot for nothing, so a cartoon only claims the peaks that were worth labeling in the first place
        if worth(peak) and (shown := picture(peak, hit_dict)) is not None and not shown[3]:
            groups.setdefault(shown[0], []).append((peak[1], peak[0], peak[5]))
            pictures[shown[0]] = shown[1:]

    def peak_labels(found, hits = None):
        """(m/z, relative intensity, label, color, drawing) of a spectrum's annotated peaks worth a label, diagnostic peaks and then the ions the peptide ladder
        counts first, each group most intense first; with hits, the drawing (key,
        fragment IUPAC, loss or charge, peptide part) of each composition's peak whose cartoon is not switched off, drawn in place of its text where it fits;
        the peaks switched on by their m/z (cartoons) last, so that they take no other label's room"""
        return [(mz, rel_int, f'{mz:.2f}  {label}' if mz_labels else label, DIAGNOSTIC_COLOR if rank == 0 else PEAK_COLORS.get(kind, 'b1'),
                 shown if hits is not None and composition and (shown := picture(peak, hits)) is not None and cartoons.get(shown[0]) is not False else None)
                for peak in sorted(found, key = lambda x: (switched(*x[:2]) is True, x[5] > 0, not ladder_ion(x), -abs(x[1]))) if worth(peak) or switched(*peak[:2])
                for mz, rel_int, label, kind, _, rank in [peak]]

    # Vector glyphs (utils.fragment_glyph), in points per symbol, whose box includes the die-cut halo they are drawn on
    pts = 30 * glycan_zoom

    def extent(frag_iupac, extra, prefix, size):
        """(width, height, symbols' extent (left, bottom, right, top), loss or charge as drawn, its width with the gap before it, the peptide part's width with
        the gap after it) of a cartoon"""
        left, bottom, right, top = glyph('fragment', frag_iupac).extent(size, True)
        # a composition's loss or charge is written right of its symbols, and a peptide part left of them, as part of the cartoon
        extra = re.sub(r'(?<=[A-Za-z])(\d+)', r'_{\1}', extra).replace('\u2022', '^{\u2022}')
        beside = text_width(extra, label_fontsize) + 1.5 if extra else 0.0
        before = text_width(prefix, label_fontsize) + 1.5 if prefix else 0.0
        return right - left + beside + before, max(top - bottom, 1.2 * label_fontsize if extra or prefix else 0.0), (left, bottom, right, top), extra, beside, before

    def homes(found, downward, bounds, hits = None):
        """{m/z: (place, drawn)} of the labels that have a place where labels avoid only each other, with hits a composition's peak as its drawing where that fits:
        each keeps that place for itself, so that none loses its name to labels moved off other peaks"""
        taken, spots, xbounds = [], {}, (frame_x, frame_x + frame_width)
        for mz, rel_int, label, color, drawing in peak_labels(found, hits):
            if switched(mz, rel_int):
                continue
            px, py = (float(v) for v in ax.page(mz, rel_int))
            lift = 7.0 if color == DIAGNOSTIC_COLOR else 0.0
            spot = place_peak_label(px, py, label, taken, bounds, label_fontsize, max_label_levels, lift = lift, downward = downward, xbounds = xbounds,
                                    extent = extent(*drawing[1:], pts)[:2]) if drawing else None
            spot, drawn = (spot, True) if spot is not None else (place_peak_label(px, py, label, taken, bounds, label_fontsize, max_label_levels, lift = lift,
                                                                                    downward = downward, xbounds = xbounds), False)
            if spot is not None:
                spots[mz] = (spot, drawn)
        return spots

    def place_labels(found, mzs, rels, hits, downward, bounds, record, lines = None, keep = {}, pictured = False):
        """Places the labels of a spectrum's annotated peaks, most intense first; with mz_labels, unannotated peaks then get their m/z in gray wherever room is left.
        lines: the leaders of the cartoons drawn before, which the labels keep clear of, as of the labels' own leaders; keep: {m/z: (place, drawn)} of the labels
        that keep a place (homes), placed first; pictured: a composition's peak is labeled with its cartoon where that fits"""
        # the ions the peptide ladder counts, each at one peak, and the peaks of a composition's ions are named wherever a label fits at all
        required = {p[0] for p in found if ladder_ion(p) or (composition and picture(p, hits) is not None)}
        # each label, drawing, and leader lights up with its peak in an interactive SVG, by the name the peak's stick has
        named_ion = {p[0]: p[2] for p in found}
        # the peaks that keep their label first, so that the labels found room for anew only take the room left
        labels = sorted(peak_labels(found, hits if pictured else None), key = lambda label: (switched(*label[:2]) is True, label[0] not in keep))
        reserved = [(spot[4][0] - 1.5, spot[4][1] - 1.5, spot[4][2] + 1.5, spot[4][3] + 1.5) for mz, *_ in labels if (spot := keep.get(mz, (None,))[0]) is not None]
        if mz_labels:
            labels += [(mz, rel_int, f'{mz:.2f}', 'grey', None) for mz, rel_int in sorted(zip(mzs, rels), key = lambda x: -abs(x[1]))
                       if not hits.get(mz) and abs(rel_int) >= annotation_threshold * 100]
        # Every stick of the spectrum as (x, bottom, top) in points: a label moves off the sticks of other peaks wherever there is room
        x, y = ax.page(mzs, rels)
        sticks = np.column_stack([x, np.minimum(y, zero), np.maximum(y, zero)])
        for mz, rel_int, label, color, drawing in labels:
            px, py = (float(v) for v in ax.page(mz, rel_int))
            # The app marks diagnostic peaks right above their top
            lift = 7.0 if color == DIAGNOSTIC_COLOR else 0.0
            others = reserved[1:] if mz in keep else []
            # a composition's cartoon where it is free, else its name
            home, drawn = keep.get(mz, (None, False))
            must = 'anywhere' if switched(mz, rel_int) else mz in required
            spot = place_peak_label(px, py, label, placed, bounds, label_fontsize, max_label_levels, lift = lift, downward = downward, sticks = sticks,
                                    xbounds = (frame_x, frame_x + frame_width), lines = list(lines or []) + label_leaders, reserved = others,
                                    extent = extent(*drawing[1:], pts)[:2], home = home if drawn else None, must = must) if drawing else None
            if spot is None:
                drawing = None
                spot = place_peak_label(px, py, label, placed, bounds, label_fontsize, max_label_levels, lift = lift, downward = downward,
                                        sticks = None if color == 'grey' else sticks, xbounds = (frame_x, frame_x + frame_width),
                                        lines = None if color == 'grey' else list(lines or []) + label_leaders,
                                        home = None if drawn else home, reserved = others, must = must)
            if mz in keep:
                reserved.pop(0)
            if spot is None:
                continue
            x_offset, y_offset, alignment, vertical, box = spot
            if color == 'grey':
                # A bare m/z is only worth it where no taller peak runs through it
                (x0, x1), edge = ax.data(np.array(box[0::2]), box[1])[0], ax.data(box[0], box[3 if downward else 1])[1]
                if np.any((mzs >= x0) & (mzs <= x1) & ((rels < edge) if downward else (rels > edge)) & (mzs != mz)):
                    placed.pop()
                    continue
            off = switched(mz, rel_int) is False
            if off:
                pass
            elif drawing:
                # the peptide part, the symbols, centered in height, and the loss or charge right of them
                _, height, (left, bottom, right, top), extra, beside, before = extent(*drawing[1:], pts)
                ax.annotate(drawing[1], (mz, rel_int), offset = ((box[0] + box[2] - beside + before) / 2 - px, box[1] + (height - top + bottom) / 2 - py),
                            size = pts / GLYPH_SYMBOL, glyph = 'fragment', ha = 'center', va = 'bottom', clip = True, name = named_ion[mz])
                for text, at, side in ((drawing[3], box[0] + before - 1.5, 'right'), (extra, box[2] - beside + 1.5, 'left')):
                    if text:
                        ax.annotate(text, (mz, rel_int), offset = (at - px, (box[1] + box[3]) / 2 - py), size = label_fontsize, color = 'ink', ha = side, va = 'center',
                                    halo = 0.0, clip = True, name = named_ion[mz])
            else:
                ax.annotate(label, (mz, rel_int), offset = (x_offset, y_offset), size = label_fontsize, color = color, ha = alignment, va = vertical,
                            rotation = 0.0 if alignment == 'center' else 90.0, halo = 0.0, clip = True, name = named_ion.get(mz))
            record.append({'xy': (mz, rel_int), 'text': drawing[0] if drawing else label, 'box': (box[0] - px, box[1] - py, box[2] - px, box[3] - py)})
            if not downward and not off:
                label_tops[mz] = ((box[0] + box[2]) / 2, box[3])
            # A label moved off its peak, up or sideways, gets a leader from the peak's top to the middle of its near end
            # a label slid in from a side of the axes still stands over its peak
            shifted = x_offset != (2.0 if vertical == 'top' and alignment != 'center' else 0.0) and not (box[0] <= px <= box[2] and (box[0] <= frame_x - 1.5 + 1e-3 or
                                                                                                                     box[2] >= frame_x + frame_width + 1.5 - 1e-3))
            if abs(y_offset) > 8 + lift or shifted:
                end = ((box[0] + box[2]) / 2 - px if shifted else x_offset, (box[1] if y_offset > 0 else box[3]) - py - np.sign(y_offset))
                if not off:
                    ax.plot([mz, mz], [rel_int, rel_int], color = color, lw = 0.4, dash = (0.4, 0.7), offset = [(0.0, 0.0), end], z = 2, name = named_ion.get(mz))
                label_leaders.append(((px, py), (px + end[0], py + end[1])))

    above, below = (frame_y if mirror is None else zero, frame_y + frame_height), (frame_y, zero)
    cartoons_drawn, led, shown = False, set(), set()
    sticks_up = np.column_stack([ax.page(mz_values, rel_intensities)[0], np.full(len(mz_values), zero), ax.page(mz_values, rel_intensities)[1]])
    # In page points: cartoons fill the band between the axes and the title or the peptide ladder; the title sits at 1.4 axes heights, or, above the
    # taller axes of a mirror laid out here, in the 0.8 inches these leave
    gap = 5
    title_at = min(1.4, 1 + 57.6 / frame_height) if own_figure and mirror is not None and ladder_ax is None else 1.4
    band = (frame_y + frame_height + gap, min(frame_y + title_at * frame_height, figure.height) - gap)
    if ladder_ax is not None and ladder_ax.rect[1] > frame_y + frame_height:
        band = (band[0], min(band[1], ladder_ax.rect[1] - gap))
    to_mz = lambda px: float(ax.data(px, frame_y)[0])

    def draw_cartoon(key, frag_iupac, x, y, width, height, size, symbols, extra, beside, members, ends):
        """Draws a cartoon centered at x on y (page points) with its loss or charge beside its symbols and its leaders, from below the symbols to ends, the tops of
        its members' peaks or labels, or along an end given as a path of points from the cartoon, and records it; returns the leaders' segments"""
        nonlocal cartoons_drawn
        left, bottom, right, top = symbols
        names = list(dict.fromkeys(ion_of[mz] for _, mz, _ in members))
        ax.annotate(frag_iupac, (to_mz(x - beside / 2), (y + (height - top + bottom) / 2 - frame_y) / frame_height), size = size / GLYPH_SYMBOL, glyph = 'fragment',
                    ha = 'center', va = 'bottom', y_fraction = True, name = names)
        if extra:
            ax.annotate(extra, (to_mz(x + width / 2 - beside + 1.5), (y + height / 2 - frame_y) / frame_height), size = label_fontsize, color = 'ink', ha = 'left',
                        va = 'center', y_fraction = True, name = names)
        ax.cartoon_boxes.append({'xy': (to_mz(x), (y + height / 2 - frame_y) / frame_height), 'box': (-width / 2, -height / 2, width / 2, height / 2), 'y_fraction': True,
                                 'fragment': key, 'peaks': [m[1] for m in members], 'names': composition})
        drawn_leaders = []
        for end, (_, mz, _) in zip(ends, members):
            if end is not None:
                path = list(end) if isinstance(end, list) else [(x - beside / 2, y), end]
                ax.plot([to_mz(px) for px, _ in path], [(py - frame_y) / frame_height for _, py in path], color = 'muted', alpha = 0.5, lw = 0.5, dash = (2.0, 1.0),
                        clip = False, y_fraction = True, z = 2, name = ion_of[mz])
                drawn_leaders += list(zip(path, path[1:]))
                led.add(mz)
        cartoons_drawn = True
        shown.add(key)
        return drawn_leaders

    # A composition's cartoons are its peaks' names, so they come before the labels: one row along the band in the order of their peaks, each as near its
    # peak as the others leave room for (the nondecreasing centers nearest the peaks, by pooling adjacent violators). Their leaders rise straight from the
    # peaks to one knee above the tallest peak under the row, but no higher than 60% of the way to the band, so that they fan out rather than run along
    # it, and from there to the symbols; the labels then keep clear of them, and a cartoon the row has no room for, least intense first, becomes its peak's
    # label. Where all of them can stand nearer their peaks, as below, they do
    layout = {}
    if composition and groups:
        row = []
        for key, members in groups.items():
            if cartoons.get(key) is not False:
                members = sorted(members, reverse = True)
                ends = [tuple(float(v) for v in ax.page(mz, rel_int)) for rel_int, mz, _ in members]
                row.append((ends[0][0], key, members, ends, *extent(*pictures[key], pts)))
        row = sorted(row, key = lambda c: -c[2][0][0])[:max_glycan_cartoons]
        while row and (sum(c[4] for c in row) + gap * (len(row) - 1) > frame_width or max(c[5] for c in row) > band[1] - band[0]):
            row.remove(min(row, key = lambda c: c[2][0][0]))
        row.sort(key = lambda c: c[0])
        offsets = np.cumsum([0.0] + [(a[4] + b[4]) / 2 + gap for a, b in zip(row, row[1:])])
        pools = []
        for target in (c[0] - o for c, o in zip(row, offsets)):
            pools.append([target, 1])
            while len(pools) > 1 and pools[-2][0] > pools[-1][0]:
                (mean, n), (other, m) = pools[-2], pools.pop()
                pools[-1] = [(mean * n + other * m) / (n + m), n + m]
        fitted = [mean for mean, n in pools for _ in range(n)]
        centers = [min(max(t, frame_x + row[0][4] / 2), frame_x + frame_width - row[-1][4] / 2 - offsets[-1]) + o for o, t in zip(offsets, fitted)]
        if row:
            # the knee: 6 points over the tallest stick from the row's first peak or cartoon to its last, at most 60% of the way from the axis to the band
            reach = (min(centers[0] - row[0][4] / 2, *(e[0] for c in row for e in c[3])), max(centers[-1] + row[-1][4] / 2, *(e[0] for c in row for e in c[3])))
            under = (sticks_up[:, 0] >= reach[0]) & (sticks_up[:, 0] <= reach[1])
            knee = min(max([e[1] for c in row for e in c[3]] + list(sticks_up[under, 2])) + 6.0, zero + 0.6 * (band[0] - zero))
        for c, x in zip(row, centers):
            layout[c[1]] = ((x - c[4] / 2, band[0], x + c[4] / 2, band[0] + c[5]), [[(x - c[8] / 2, band[0])] + ([(e[0], knee)] if e[1] < knee else []) + [e] for e in c[3]], c)
            led.update(mz for _, mz, _ in c[2])
        leaders += [segment for _, paths, _ in layout.values() for path in paths for segment in zip(path, path[1:])]
    named_alone = homes([p for p in peaks if p[0] not in led], False, above, hit_dict)
    stair = None
    if layout:
        # Nearer their peaks, each cartoon stands in the free place nearest its peak: beside or above it in the axes, or in the band, on no stick and with no
        # other peak within 12 points below it (where it would read as that peak's name), off the peaks of the other cartoons (whose way up it would bar),
        # clear of the labels, the other cartoons, and every leader, its leader running from the peak's top straight to the nearest point of its box, or
        # straight up and across to the middle of its near side, past no other peak, cartoon, label, or leader. All are placed anew first: a dense run of
        # oxonium ions then steps up to the right of its peaks, those of its right peaks lowest, where the row had taken the oxonium ions of KDNTTVTR
        # H6N5F1A2 at m/z 126-366 out to m/z 1,300. Where that leaves a cartoon without a place, or names fewer peaks than the row, the row stays, and each
        # of its cartoons moves on its own where it can once the labels are placed

        def crossing(a, b):
            # For each segment of a (rows of x0, y0, x1, y1, in any shape), whether it properly crosses any segment of b
            a, b = np.asarray(a, dtype = float)[..., None, :], np.asarray(b, dtype = float).reshape(-1, 4)
            if not len(b):
                return np.zeros(a.shape[:-2], dtype = bool)
            # each has the ends of the other on either side of its line
            run, rise, b_run, b_rise = a[..., 2] - a[..., 0], a[..., 3] - a[..., 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
            return np.any(((run * (b[:, 1] - a[..., 1]) - rise * (b[:, 0] - a[..., 0])) * (run * (b[:, 3] - a[..., 1]) - rise * (b[:, 2] - a[..., 0])) < 0) &
                          ((b_run * (a[..., 1] - b[:, 1]) - b_rise * (a[..., 0] - b[:, 0])) * (b_run * (a[..., 3] - b[:, 1]) - b_rise * (a[..., 2] - b[:, 0])) < 0), axis = -1)

        # boxes stacked above one another keep 2 points apart, beside one another a gap
        stack = 2.0

        def place(px, py, width, height, boxes, drawn, keep_off = (), alone = False, rise = 2.0, waiting = (), walls = None, limit = np.inf):
            # The nearest place of a cartoon of width and height for the peak whose top is (px, py), clear of the boxes and the leaders drawn (rows of x0, y0, x1,
            # y1), off the x of keep_off, as (box, leader length, leader path from the box to the peak), or None; with alone, only the box boxes[0], clear of the rest;
            # rise: what a point of a leader's rise counts for against a point across; waiting: the x of peaks of cartoons yet to be placed, a place over one of which,
            # or with a leader past one, counts 30 points farther for each, as it would bar their way up; walls: the boxes its leader runs through none of (default:
            # boxes); limit: only places nearer than this count
            # The sticks on either side of the peak, nearest first: a straight leader passes over them where it is as steep as the steepest line from the peak's top
            # over one of them on its way, and a leader up and across where it crosses higher than the tallest of them
            other = sticks_up[np.abs(sticks_up[:, 0] - px) > 0.5]
            sides = []
            for keep in (other[:, 0] > px, other[:, 0] < px):
                near = other[keep][np.argsort(np.abs(other[keep, 0] - px))]
                distance = np.abs(near[:, 0] - px)
                sides.append((distance, np.r_[-np.inf, np.maximum.accumulate((near[:, 2] + 1.0 - py) / distance)], np.r_[-np.inf, np.maximum.accumulate(near[:, 2] + 1.0)]))
            if alone:
                (x0, y0, x1, y1), boxes = (np.array([v]) for v in boxes[0]), boxes[1:]
            else:
                lo, hi = frame_x + width / 2, frame_x + frame_width - width / 2
                if hi < lo or height > band[1] - zero - 3.0:
                    return None
                taken = np.asarray(boxes, dtype = float).reshape(-1, 4)
                # every 6 points, over the peak, and flush beside the boxes and beside the peaks it keeps off
                xs = np.unique(np.clip(np.r_[np.arange(lo, hi, 6.0), hi, px, np.column_stack([taken[:, 2] + gap + width / 2, taken[:, 0] - gap - width / 2]).ravel(),
                                             [v for k in keep_off for v in (k - width / 2 - gap / 2 - 0.01, k + width / 2 + gap / 2 + 0.01)]], lo, hi))
                # the lowest a box centered at each x may sit: 3 points over its own peak, 12 over any other within a gap of it
                near = np.abs(sticks_up[None, :, 0] - xs[:, None]) <= width / 2 + gap
                floor = np.max(np.where(near, sticks_up[None, :, 2] + np.where(np.abs(sticks_up[:, 0] - px) <= 0.5, 3.0, 12.0), zero + 3.0), axis = 1)
                # at each x the height nearest the peak and those whose middle (where a leader up and across meets it) passes just over the sticks on either side;
                # stacked just over and under each box where it would stand beside it, and with its middle just over or under the box beyond it (box by box, in
                # this order)
                levels = np.unique(np.r_[py - height / 2, np.concatenate([side[2][1:] for side in sides]) - height / 2])
                beside = np.abs(xs - (taken[:, [0]] + taken[:, [2]]) / 2) < (taken[:, [2]] - taken[:, [0]] + width) / 2 + gap + 6.0
                beyond = np.where(taken[:, [0]] > px, xs > taken[:, [0]], xs < taken[:, [2]])
                n, k, i = np.nonzero(np.stack([beside, beside, beyond, beyond], axis = 1))
                # each place's x as its index in xs, where what depends on x alone is computed once
                at = np.concatenate([np.repeat(np.arange(len(xs)), len(levels)), i])
                x = xs[at]
                y0 = np.maximum(np.concatenate([np.tile(levels, len(xs)), np.column_stack([taken[:, 3] + stack, taken[:, 1] - stack - height, taken[:, 3] + 1.0 - height / 2,
                                                                                           taken[:, 1] - 1.0 - height / 2])[n, k]]), floor[at])
                fits = (y0 + height <= band[1]) & ~np.any(np.abs(np.asarray(keep_off, dtype = float)[None, :] - xs[:, None]) < width / 2 + gap / 2, axis = 1)[at]
                # off the boxes: of those beside it in x (pairs of a place and a box), the ones it meets in y
                place_of, box = np.nonzero(((xs[:, None] - width / 2 - gap < taken[:, 2]) & (taken[:, 0] < xs[:, None] + width / 2 + gap))[at[fits]])
                place_of = np.flatnonzero(fits)[place_of]
                fits[place_of[(y0[place_of] - stack < taken[box, 3]) & (taken[box, 1] < y0[place_of] + height + stack)]] = False
                x, y0 = x[fits], y0[fits]
                x0, x1, y1 = x - width / 2, x + width / 2, y0 + height

            def passed(at, i):
                # (distance of each stick passed on the way to x at, steepest climb, tallest top) of the sticks between the peak and at
                right = at > px
                k = np.where(right, np.searchsorted(sides[0][0], at - px), np.searchsorted(sides[1][0], px - at))
                return np.where(right, sides[0][i][np.minimum(k, len(sides[0][i]) - 1)], sides[1][i][np.minimum(k, len(sides[1][i]) - 1)])

            ex, ey = np.clip(px, x0, x1), np.clip(py, y0, y1)
            straight = np.where((ex == px) | (ey - py >= passed(ex, 1) * np.maximum(np.abs(ex - px), 1e-9)), np.hypot(ex - px, rise * (ey - py)), np.inf)
            # or straight up and across to the middle of its near side, over the sticks on its way
            middle, edge = (y0 + y1) / 2, np.where(x0 > px, x0, x1)
            across = np.where(((x0 > px) | (x1 < px)) & (middle > py) & (middle >= passed(edge, 2)), rise * (middle - py) + np.abs(edge - px), np.inf)
            length = np.minimum(straight, across)
            waiting, reach = np.asarray(waiting, dtype = float), np.where(across < straight, edge, ex)
            cost = length + 30.0 * (((waiting[None, :] > x0[:, None] - gap) & (waiting[None, :] < x1[:, None] + gap)) |
                                    ((waiting[None, :] - px) * (waiting[None, :] - reach[:, None]) < 0)).sum(axis = 1)
            ranked = np.argsort(cost, kind = 'stable')
            ranked = ranked[cost[ranked] < limit]
            # a leader ends at the peak, so a peak inside a wall has none; it runs through none of the walls (ends in none, crosses no diagonal) and across no
            # leader drawn
            walls = np.asarray(boxes if walls is None else walls, dtype = float).reshape(-1, 4)
            inside = lambda x, y: np.any((walls[:, 0] < x[:, None]) & (x[:, None] < walls[:, 2]) & (walls[:, 1] < y[:, None]) & (y[:, None] < walls[:, 3]), axis = 1)
            if inside(np.array([px]), np.array([py]))[0]:
                return None
            blocking = np.concatenate([walls, walls[:, [0, 3, 2, 1]], drawn.reshape(-1, 4)])
            # the nearest places first, a few, then more at a time: a box no leader drawn runs into, with a leader of either shape (straight from the box, or up and
            # across, then down to the peak) clear, the shorter where both are; each test only for the places still in the running
            for start, stop in ((0, 16), (16, 80), (80, 336), (336, 1360)):
                j = ranked[start:stop]
                if not len(j):
                    break
                j = j[np.isfinite(straight[j]) | np.isfinite(across[j])]
                padded = np.column_stack([x0[j] - gap / 2, y0[j] - stack / 2, x1[j] + gap / 2, y1[j] + stack / 2])
                hit = crossing(np.stack([padded, padded[:, [0, 3, 2, 1]]], axis = 1), drawn).any(axis = 1)
                if len(drawn):
                    ends = drawn.reshape(-1, 2)
                    hit |= np.any((padded[:, None, 0] < ends[:, 0]) & (ends[:, 0] < padded[:, None, 2]) & (padded[:, None, 1] < ends[:, 1]) & (ends[:, 1] < padded[:, None, 3]), axis = 1)
                j = j[~hit]
                sizes = np.full((2, len(j)), np.inf)
                go = np.flatnonzero(np.isfinite(straight[j]))
                if len(go):
                    m = j[go]
                    # from its box to the peak
                    leader = np.empty((len(m), 4))
                    leader[:, 0], leader[:, 1], leader[:, 2], leader[:, 3] = ex[m], ey[m], px, py
                    sizes[0, go] = np.where(inside(ex[m], ey[m]) | crossing(leader, blocking), np.inf, straight[m])
                go = np.flatnonzero(np.isfinite(across[j]))
                if len(go):
                    m = j[go]
                    # across to over the peak, then down to it
                    leader = np.empty((2, len(m), 4))
                    leader[0, :, 0], leader[0, :, 1], leader[0, :, 2], leader[0, :, 3] = edge[m], middle[m], px, middle[m]
                    leader[1, :, 0], leader[1, :, 1], leader[1, :, 2], leader[1, :, 3] = px, middle[m], px, py
                    sizes[1, go] = np.where(inside(leader[:, :, 0].ravel(), leader[:, :, 1].ravel()).reshape(2, -1).any(axis = 0) | crossing(leader, blocking).any(axis = 0),
                                            np.inf, across[m])
                clear = np.flatnonzero(np.isfinite(sizes.min(axis = 0)))
                if len(clear):
                    first = clear[0]
                    i = j[first]
                    if sizes[0, first] <= sizes[1, first]:
                        return (x0[i], y0[i], x1[i], y1[i]), float(sizes[0, first]), [(ex[i], ey[i]), (px, py)]
                    return (x0[i], y0[i], x1[i], y1[i]), float(sizes[1, first]), [(edge[i], middle[i]), (px, middle[i]), (px, py)]
            return None

        segments = lambda paths: [(*a, *b) for path in paths if path is not None for a, b in zip(path, path[1:])]
        weigh = lambda path: sum(np.hypot(b[0] - a[0], 2.0 * (b[1] - a[1])) for a, b in zip(path, path[1:]))
        keys = list(layout)
        # the places of the labels sure of them: those that stand there clear of other peaks' sticks (the others move)
        crowded = lambda mz, b: bool(np.any((sticks_up[:, 0] > b[0]) & (sticks_up[:, 0] < b[2]) & (sticks_up[:, 2] > b[1]) &
                                            (np.abs(sticks_up[:, 0] - float(ax.page(mz, 0.0)[0])) > 0.5)))
        sure = [spot[4] for mz, (spot, _) in named_alone.items() if not crowded(mz, spot[4])]

        def lay_out(order, rise):
            # Every cartoon placed anew in this order, off the places of the labels sure of them, as {key: (box, leader paths, row entry)}, or None where one has
            # no place; its leaders may run through those, as a label keeps clear of the leaders
            found, boxes, crossed = {}, [], []
            for n, key in enumerate(order):
                c = layout[key][2]
                # off the peaks of the other cartoons where it can, else over them
                spot = next((spot for off in ([e[0] for k in keys if k != key for e in layout[k][2][3]], ()) if (spot := place(
                    *c[3][0], c[4], c[5], sure + boxes, np.reshape(crossed, (-1, 4)), keep_off = off, rise = rise, waiting = [layout[k][2][0] for k in order[n + 1:]],
                    walls = boxes)) is not None), None)
                if spot is None:
                    return None
                rest = [place(*e, c[4], c[5], [spot[0]] + boxes, np.reshape(crossed, (-1, 4)), alone = True) for e in c[3][1:]]
                found[key] = (spot[0], [spot[2]] + [r[2] if r is not None else None for r in rest], c)
                boxes.append(spot[0])
                crossed += segments(found[key][1])
            return found

        # From the right, as a cluster's cartoons then step up to the right of it, with a point of a leader's rise counting fifteen times a point across: height is
        # what the axes are short of, so each cartoon stands beside the one before, half its height higher, rather than over it (with the rise counting double,
        # which stacks them, 47 of 60 LAMP-1 spectra had a cartoon without a place); where every cartoon has a place, it is taken if its leaders are shorter
        # than the row's
        found, total = lay_out(sorted(keys, key = lambda k: -layout[k][2][0]), 15.0), lambda found: sum(weigh(v[1][0]) for v in found.values())
        if found is not None and total(found) < total(layout):
            stair = found
    # A composition's peak without a cartoon is labeled with its cartoon where that fits, else its name: around the cartoons placed anew, which are kept where
    # the labels name every peak worth it around them, or as many as around the row (those that must be named first), else around the row
    mark = (len(ax.artists), len(ax.peak_labels), len(placed), len(label_leaders))
    unnamed = [p for p in peaks if p[0] not in led]
    if stair is not None:
        required = {p[0] for p in peaks if ladder_ion(p) or picture(p, hit_dict) is not None}
        score = lambda: (sum(label['xy'][0] in required for label in ax.peak_labels[mark[1]:]), len(ax.peak_labels) - mark[1])

        def take():
            # What the labels added since mark, taken off the axes
            parts = (ax.artists[mark[0]:], ax.peak_labels[mark[1]:], placed[mark[2]:], label_leaders[mark[3]:])
            for found, start in zip((ax.artists, ax.peak_labels, placed, label_leaders), mark):
                del found[start:]
            return parts

        placed.extend((b[0] - 1.5, b[1] - 1.5, b[2] + 1.5, b[3] + 1.5) for b, _, _ in stair.values())
        place_labels(unnamed, mz_values, rel_intensities, hit_dict, False, above, ax.peak_labels, keep = named_alone, pictured = True,
                     lines = [((s[0], s[1]), (s[2], s[3])) for s in segments([p for v in stair.values() for p in v[1]])])
        if {mz for mz, *_ in peak_labels(unnamed, hit_dict)} - {label['xy'][0] for label in ax.peak_labels[mark[1]:]}:
            named, parts = score(), take()
            place_labels(unnamed, mz_values, rel_intensities, hit_dict, False, above, ax.peak_labels, lines = leaders, keep = named_alone, pictured = True)
            if score() <= named:
                take()
                for found, part in zip((ax.artists, ax.peak_labels, placed, label_leaders), parts):
                    found.extend(part)
            else:
                stair = None
        if stair is not None:
            layout = stair
    else:
        place_labels(unnamed, mz_values, rel_intensities, hit_dict, False, above, ax.peak_labels, lines = leaders, keep = named_alone, pictured = True)
    if layout and stair is None:
        labels_placed, label_lines = list(placed), [(*a, *b) for a, b in label_leaders]
        for _ in range(2):
            moved = False
            for key in sorted(layout, key = lambda k: -layout[k][2][0]):
                box, paths, c = layout[key]
                others = [v for k, v in layout.items() if k != key]
                boxes, crossed = labels_placed + [v[0] for v in others], np.reshape(label_lines + segments([p for v in others for p in v[1]]), (-1, 4))
                spot = place(*c[3][0], c[4], c[5], boxes, crossed, keep_off = [e[0] for v in others for e in v[2][3]], limit = weigh(paths[0]) - 1.0)
                if spot is None:
                    continue
                # the leaders to the cartoon's other peaks (neutral losses, other charges) must stay clear too
                rest = [place(*e, c[4], c[5], [spot[0]] + boxes, crossed, alone = True) if path is not None else None for e, path in zip(c[3][1:], paths[1:])]
                if any(path is not None and r is None for path, r in zip(paths[1:], rest)):
                    continue
                layout[key] = (spot[0], [spot[2]] + [r[2] if r is not None else None for r in rest], c)
                moved = True
            if not moved:
                break
    if layout:
        leaders = []
        for key, (box, paths, c) in layout.items():
            on = [(m, path) for m, path in zip(c[2], paths) if cartoons.get(m[1]) is not False]
            if on:
                leaders += draw_cartoon(key, pictures[key][0], (box[0] + box[2]) / 2, box[1], c[4], c[5], pts, c[6], c[7], c[8], *zip(*on))
            else:
                ax.hidden_labels.append({'xy': (to_mz((box[0] + box[2]) / 2), ((box[1] + box[3]) / 2 - frame_y) / frame_height), 'y_fraction': True, 'fragment': key,
                                         'box': (-c[4] / 2, -c[5] / 2, c[4] / 2, c[5] / 2), 'peaks': [m[1] for m in c[2]]})
    if composition and groups:
        ax.cartoon_fragments = {mz: (key, key in shown) for key, members in groups.items() for _, mz, _ in members}
    if mirror is not None:
        if mirror.get('title'):
            # its lower right corner, where the mirror's title goes, is kept free of labels
            corner = (frame_x + 0.99 * frame_width, frame_y + 0.02 * frame_height)
            placed.append((corner[0] - text_width(mirror['title'], 8) - 2.0, corner[1] - 2.0, corner[0] + 2.0, corner[1] + 1.2 * 8 + 2.0))
        place_labels(mirror_peaks, mirror_mz, -mirror_rel, mirror_hits, True, below, ax.mirror_labels, keep = homes(mirror_peaks, True, below, mirror_hits),
                     pictured = True)
        if mirror.get('title'):
            ax.text(0.99, 0.02, mirror['title'], axes_fraction = True, ha = 'right', va = 'bottom', size = 8, color = 'muted')
    if draw_glycans and glycans and not composition:
        # Cartoons the caller switched on first, then diagnostic fragments, then single glycosidic cleavages (the cartoons that say something), then
        # cross-rings and multiple cleavages; switched off ones never
        ranked = sorted([g for g in groups.items() if cartoons.get(g[0]) is not False], key = lambda group: (min(m[2] for m in group[1]), -max(group[1])[0]))
        ranked = [(f, groups[f]) for f, on in reversed(cartoons.items()) if on and f in groups] + [g for g in ranked if not cartoons.get(g[0])][:max_glycan_cartoons]
        # Each at the free spot of the band closest to its peak, lower rows preferred; a cartoon is left out rather than drawn more than max_shift from its
        # peak, over another one, or where a leader (box to the top of its peak's label) would cross a box, a label, or another leader
        max_shift = 0.08 * frame_width
        boxes = []
        # Boxes and labels block leaders through their diagonals, which any segment passing through a box with both ends outside it crosses
        blocking = [segment for b in placed for segment in (((b[0], b[1]), (b[2], b[3])), ((b[0], b[3]), (b[2], b[1])))] + label_leaders

        def crosses(a, b):
            # Whether any segment of a properly intersects any segment of b
            if not len(a) or not len(b):
                return False
            a, b = np.asarray(a, dtype = float)[:, None], np.asarray(b, dtype = float)[None]
            side = lambda p, q, r: (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
            return bool(np.any((side(b[..., 0, :], b[..., 1, :], a[..., 0, :]) * side(b[..., 0, :], b[..., 1, :], a[..., 1, :]) < 0) &
                               (side(a[..., 0, :], a[..., 1, :], b[..., 0, :]) * side(a[..., 0, :], a[..., 1, :], b[..., 1, :]) < 0)))

        for key, members in ranked:
            frag_iupac, extra, _ = pictures[key]
            drawing = glyph('fragment', frag_iupac)
            if drawing is None:
                continue
            forced = bool(cartoons.get(key))
            left, bottom, right, top = drawing.extent(pts, True)
            # One asked for that is too tall for the band fits it, drawn smaller
            fit = np.floor(20 * (band[1] - band[0]) / (top - bottom)) / 20
            size = pts * fit if forced and 0 < fit < 1 else pts
            width, height, (left, bottom, right, top), extra, beside, _ = extent(frag_iupac, extra, '', size)
            # Leaders end at the top of a peak's label (or of the peak), most intense peak first
            tops = []
            for rel_int, mz, _ in sorted(members, reverse = True):
                px, py = (float(v) for v in ax.page(mz, rel_int))
                tops.append(label_tops[mz] if label_tops.get(mz, (0.0, -np.inf))[1] > py else (px, py))
            anchor, lo, hi = tops[0][0], frame_x + width / 2, frame_x + frame_width - width / 2
            candidates = []
            for y in sorted({band[0]} | {b[3] + gap for b in boxes}):
                if y + height > band[1]:
                    continue
                # Box centers that would overlap a box already placed at this height
                blocked = [(b[0] - width / 2 - gap, b[2] + width / 2 + gap) for b in boxes if b[1] < y + height + gap and b[3] + gap > y]
                for x in {min(max(x, lo), hi) for x in [anchor, lo, hi] + [edge for interval in blocked for edge in interval]}:
                    if (forced or abs(x - anchor) <= max_shift) and not any(a < x < b for a, b in blocked):
                        candidates.append((abs(x - anchor) + 0.5 * (y - band[0]), x, y))
            # One that was placed before stays there while nothing placed ahead of it took the spot
            kept = cartoons.get(key)
            if isinstance(kept, tuple):
                x, y = float(ax.page(kept[0], 0.0)[0]), frame_y + kept[1] * frame_height - height / 2
                # A point of slack, as neighbors placed exactly one gap apart may not count as closer after the trip through m/z
                if band[0] - 1 <= y and y + height <= band[1] + 1 and not any(b[0] - gap + 1 < x + width / 2 and x - width / 2 < b[2] + gap - 1 and b[1] - gap + 1 < y + height and y < b[3] + gap - 1 for b in boxes):
                    candidates = [(0.0, x, y)]
            # The leader to the cartoon's most intense peak must be clear; those to its other peaks (neutral losses, other charges) are drawn where clear. One asked
            # for prefers a clear leader near its peak, and without one takes the closest spot there is, as a click must draw it
            cross = lambda x, y: [((x - width / 2 - gap, y - gap), (x + width / 2 + gap, y + height + gap)), ((x - width / 2 - gap, y + height + gap), (x + width / 2 + gap, y - gap))]
            # leaders leave from below the symbols, left of any loss written beside them
            spot = next((c for c in sorted(candidates) if (not forced or abs(c[1] - anchor) <= max_shift) and not crosses([((c[1] - beside / 2, c[2]), tops[0])], blocking)
                         and not crosses(leaders, cross(c[1], c[2]))), min(candidates, default = None) if forced else None)
            if spot is None:
                continue
            _, x, y = spot
            # the leaders to the cartoon's other peaks where clear
            ends = [top if top is tops[0] or not crosses([((x - beside / 2, y), top)], blocking + leaders) else None for top in tops]
            drawn_leaders = draw_cartoon(key, frag_iupac, x, y, width, height, size, (left, bottom, right, top), extra, beside, sorted(members, reverse = True), ends)
            leaders += drawn_leaders
            blocking += drawn_leaders
            boxes.append((x - width / 2, y, x + width / 2, y + height))
            blocking += cross(x, y)
        ax.cartoon_fragments = {mz: (key, key in shown) for key, members in groups.items() for _, mz, _ in members}
    # A peak carries its fragment's color where it is named, by its label or a cartoon's leader, and stays gray like an unannotated one where it is not: in glycopeptide HCD
    # spectra 70% of the annotated peaks lie below the label threshold and 10% find no room, and colored without a name they read as missing labels; the fragment table and the
    # summary list them all. One collection per spectrum, in the same order (a vlines call per peak took ~80 ms of every spectrum the app draws)
    hidden = [label for label in ax.peak_labels + ax.mirror_labels if switched(*label['xy']) is False]
    for labels in (ax.peak_labels, ax.mirror_labels):
        labels[:] = [label for label in labels if not any(label is h for h in hidden)]
    ax.hidden_labels += hidden
    named = {label['xy'][0] for label in ax.peak_labels} | {mz for mz in led if cartoons.get(mz) is not False}
    for found, names in ((peaks, named), (mirror_peaks, {label['xy'][0] for label in ax.mirror_labels})):
        found = [p for p in found if p[0] in names or p[5] == 0]
        if found:
            ax.vlines([p[0] for p in found], 0, [p[1] for p in found], color = [DIAGNOSTIC_COLOR if p[5] == 0 else PEAK_COLORS.get(p[3], 'b1') for p in found],
                      lw = 1.3, z = 4, names = [p[2] for p in found])
    ax.set_xlabel('m/z')
    ax.set_ylabel('Relative Intensity (%)')
    stage = f'MS\u00b3 spectrum of m/z {kwargs["ms3_precursor"]:.2f}' if kwargs.get('ms3_precursor') is not None else 'MS\u00b2 spectrum'
    if title is None:
        title = f'Annotated {stage}: {peptide + "*" + glycan_string if peptide else input_string}' + (f' (N-terminal {kwargs["n_term_modification"]})' if kwargs.get('n_term_modification') is not None else '')
    title_ax, title_y = (ladder_ax, 1.0) if ladder_ax is not None else (ax, title_at if cartoons_drawn else 1.0)
    center = title_ax.rect[0] + title_ax.rect[2] / 2
    room = 2 * min(center, figure.width - center)
    # A title too wide for one line at 12 points takes 9, as a long one does, before it breaks: two lines at 12 points ran off the top of a window's
    # spectrum, which the app lays out taller than its pane and shows at the pane's height
    title_size = 9 if len(title) > 90 or text_width(title, 12) > 0.95 * room else 12
    # A long structure made the title (centered on its axes, which may be an inset) wider than the figure, which cut it off at both ends, so it breaks
    # after a bracket where it would leave the figure; beyond two lines (more ran off the top of the figure) its middle is left out
    title_width = text_width(title, title_size)
    if title_width > 0.95 * room:
        chars, lines = int(len(title) * 0.95 * room / title_width), ['']
        for part in re.findall(r'[^)\]]*[)\]]|[^)\]]+', title):
            lines[-1:] = [lines[-1], part] if lines[-1] and len(lines[-1]) + len(part) > chars else [lines[-1] + part]
        title = '\n'.join(lines if len(lines) < 3 else [lines[0], '\u2026' + title[1 - chars:]])
    # Several lines run downward from the first, so the title's last line ends up where a single line would be
    if title:
        title_ax.text(0.5, title_y + (6.0 + title.count('\n') * 1.25 * title_size) / title_ax.rect[3], title, size = title_size, ha = 'center', va = 'baseline', axes_fraction = True)
    if mirror is None:
        ax.set_yticks([0, 25, 50, 75, 100])
    else:
        ax.set_yticks([-100, -50, 0, 50, 100], ['100', '50', '0', '50', '100'])
    if ladder_ax is not None:
        # with a mirror, the bonds either spectrum covers
        draw_peptide_ladder(peptide, hit_dict if mirror is None else dict(enumerate([*hit_dict.values(), *mirror_hits.values()])), glycosites, ax = ladder_ax)
    if filepath:
        figure.save(filepath)
    # As before in a notebook, and without a window per spectrum in a script
    if own_figure:
        figure.show(viewer = False)
    return hit_dict, ax


def plot_fragments_excel(df: pd.DataFrame | str | Path, # DataFrame or filepath with fragments
                         folder_filepath: str | Path, # Output folder path
                         glycan: str, # Glycan the fragments come from
                         fragment_col_num: int | str = 0, # Fragment column index, or its name
                         scaling_factor: float | None = None, # Image scaling; defaults to 0.2 if compact else 1.2
                         compact: bool = False, # Use compact style
                         **kwargs # Passed on to GlycoDraw, e.g., vertical, show_linkage
                         ) -> None:
    "Creates Excel file with SNFG images of glycan fragments in a new column"
    if Path(folder_filepath).suffix:
        raise ValueError(f"folder_filepath has to be a directory (got '{folder_filepath}').")
    if isinstance(df, (str, Path)):
        filename, suffix = Path(df).stem, Path(df).suffix.lower()
        df = pd.read_csv(df) if suffix == ".csv" else pd.read_csv(df, sep = "\t") if suffix == ".tsv" else pd.read_excel(df)
    else:
        filename, df = "fragments", df.copy()
    column = df[fragment_col_num] if isinstance(fragment_col_num, str) else df.iloc[:, fragment_col_num]
    iupacs = []
    for row, fragment in enumerate(column, start = 2):  # Excel row: 1-indexed plus a header row
        if isinstance(fragment, str):
            fragment = fragment.strip()
            if fragment.startswith("["):
                try:
                    fragment = ast.literal_eval(fragment)
                except (ValueError, SyntaxError) as e:
                    raise ValueError(f"Could not parse fragment list in row {row}: {fragment!r}") from e
            elif fragment:
                fragment = [fragment]
        # Empty cells (None, NaN, '', []) get no image
        if not isinstance(fragment, (list, tuple)) or not fragment:
            if not (fragment is None or fragment == '' or isinstance(fragment, (list, tuple)) or pd.isna(fragment)):
                raise ValueError(f"Unexpected fragment format in row {row}: {fragment!r}")
            iupacs.append(None)
            continue
        iupac = fragment_to_fragIUPAC(glycan, list(fragment))
        # Ions without a residue (I_...) correctly have no image
        flat = [y for sub in fragment for y in (sub if isinstance(sub, (list, tuple)) else [sub])]
        if iupac is None and not any(str(cut).startswith('I_') for cut in flat):
            warnings.warn(f"Could not convert the fragment in row {row}: {fragment!r}; it is left without an image")
        iupacs.append(iupac)
    df["fragment_IUPAC"] = iupacs
    plot_glycans_excel(df, 
                       Path(folder_filepath) / f"{filename}_SNFG.xlsx", 
                       glycan_col_num = "fragment_IUPAC",
                       scaling_factor = scaling_factor if scaling_factor is not None else (0.2 if compact else 1.2),
                       compact = compact, **kwargs)
