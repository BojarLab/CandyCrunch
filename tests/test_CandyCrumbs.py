import math
import pytest
import math
import re
import random
import time
from collections import Counter
import numpy as np
from pyteomics import mass
from candycrunch.analysis import CandyCrumbs, get_fragment_mass, glycan_to_graph_monos, map_to_basic, derivatization_sites, DERIVATIZATION_MASSES, \
    build_glycopeptide_input, rank_glycopeptide_structures, rank_glycopeptide_compositions, rank_glycopeptide_sites, glycan_splits, O_SITE_GLYCANS, O_SITE_OCCUPANCY, \
    O_OCCUPANCY_WEIGHT, supporting_ions, WATER_MASS, \
    mono_attributes, smiles_mono_attributes, \
    CHAIN_IONS, domon_costello_to_label, deisotope_ms2, spectrum_hits, \
    peptide_to_glycowork, infer_glycosites, AA_masses, fragment_residue_mass, backbone_ions, generate_atomic_frags, get_initial_global_mods, input_to_graph, glycopeptide_string_to_input, extend_masses, \
    subgraphs_to_domon_costello, rank_chains, X_cross_rings, peptide_to_RF_nomenclature, get_glycan_cleavages, max_fragment_charge, chance_fragment, relabel_graph
from glycowork.motif.tokenization import glycan_to_mass, composition_to_mass, calculate_adduct_mass, HYDROGEN_MASS, PROTON_MASS, modification_formula_dict, structure_to_basic

TEST_DICTS = [{'glycan_string':'GalNAc(b1-4)GlcNAc(b1-3)[GalNAc(b1-4)GlcNAc(b1-6)]Gal(b1-4)Glc',
'charge': -2,
'label_mass':2.0156,
'masses': [405.07,423.05,465.11,528.14,549.15,567.17,713.21,731.22,749.24,892.27,934.28,952.28,973.25,1095.31,1113.32],
'annotations': [['B_2_Alpha'],['C_2_Alpha'],['24A_3_Alpha'],['Z_2_Alpha','Y_3_Beta'],['C_3_Alpha','Z_2_Alpha'],['C_3_Alpha','Y_2_Alpha'],['Z_3_Alpha','Z_3_Beta'],['Z_2_Alpha'],['Y_2_Alpha'],[],['Z_3_Alpha'],['Y_3_Alpha'],['C_3_Alpha'],['M_C2H4O2'],['M_C2H2O']],
'ref': 'JC_Pygmy_Hippo_milk_(neutral)',
'max_cleavages':4
},
{'glycan_string': 'Gal(a1-3)Gal(b1-4)GlcNAc(b1-6)[GalNAc(b1-4)GlcNAc(b1-3)]Gal(b1-4)Glc',
'charge': -2,
'label_mass':2.0156,
'masses': [405.11,425.07,443.07,528.17,546.19,586.18,670.19,688.20,731.24,749.25,852.25,870.26,892.28,934.30,952.30,1013.27,1055.28,1073.30,1094.30,1114.31,1216.32,1234.33],
'annotations': [['B_2_Beta'],['02A_3_Alpha','M_H2O'],['02A_3_Alpha'],['Z_2_Alpha','Y_3_Beta'],['Y_2_Alpha','Y_3_Beta'],['04A_4_Alpha'],['C_3_Alpha','Z_2_Beta'],['C_3_Alpha','Y_2_Beta'],['Z_2_Alpha'],['Y_2_Alpha'],['Z_2_Beta'],['Y_2_Beta'],[],['Z_3_Alpha'],['Y_3_Alpha'],[],['Z_3_Beta'],['Y_3_Beta'],['C_4_Alpha'],['Y_4_Alpha'],['M_C2H4O2'],['M_C2H2O']],
'ref': 'JC_Pygmy_Hippo_milk_(neutral)'
},
{'glycan_string': 'Fuc(a1-2)Gal(b1-3)[Gal(a1-3)[Fuc(a1-2)]Gal(b1-4)GlcNAc(b1-6)]GalNAc',
'charge': -1,
'label_mass':2.0156,
'masses': [389.15,407.14,503.22,529.15,571.49,655.16,697.20,715.20,733.24,859.35,877.26,895.24,1005.26,1023.27,1041.33,1058.21,1143.45,1161.34],
'annotations': [['Z_2_Alpha','Z_1_Gamma'],['Y_2_Alpha','Z_1_Gamma'],['Z_3_Alpha','Z_3_Beta','Z_1_Gamma','M_H2O'],['24A_3_Alpha'],['02A_3_Alpha','M_H2O'],[],['Z_3_Alpha','Z_1_Gamma'],['Y_3_Alpha','Z_1_Gamma'],['Y_2_Alpha'],[],['Z_1_Gamma'],['Y_1_Gamma'],[],['Z_3_Alpha'],['Y_3_Alpha'],['Y_2_Gamma'],['M_C2H4O2'],['M_C2H2O']],
'ref': '10.1074/mcp.M116.067983'
},
{'glycan_string': 'Fuc(a1-2)[GalNAc(a1-3)]Gal(b1-3)[GalNAc(a1-3)[Fuc(a1-2)]Gal(b1-4)[Fuc(a1-2)]GlcNAc(b1-6)]GalNAc',
'charge': -2,
'label_mass':2.0156,
'masses': [246.99,306.87,510.14,540.75,553.26,694.70,733.22,766.26,861.36,900.13,919.09,1064.16,1082.30,1330.37,1372.21,1390.18],
'annotations': [['Y_3_Alpha','B_2_Alpha','M_C2H4O2'],['Y_3_Alpha','B_2_Alpha'],['B_2_Alpha'],['Y_1_Gamma'],['Y_2_Alpha','Z_1_Gamma'],['Y_2_Gamma'],['Y_1_Alpha'],[],['Y_3_Alpha','Z_1_Gamma'],['Z_2_Alpha','Z_2_Beta'],['04A_0_Alpha'],['Z_1_Gamma'],['Y_1_Gamma'],[],['Z_2_Gamma'],['Y_3_Gamma']],
'ref': '10.1074/mcp.M116.067983'
},
{'glycan_string': 'Neu5Ac(a2-6)GalNAc',
'charge': -1,
'label_mass':2.0156,
'masses': [170.03,204.07,222.12,276.10,290.11,308.12],
'annotations': [[],['Z_1_Alpha'],['Y_1_Alpha'],[],['B_1_Alpha'],['C_1_Alpha']],
'ref': '10.1074/mcp.M116.067983'
},
{'glycan_string': 'Fuc(a1-2)[Gal(b1-3)]Gal(b1-3)[Neu5Ac(a2-3)Gal(?1-?)[Fuc(?1-?)]GlcNAc(b1-6)]GalNAc',
'charge': -1,
'label_mass':2.0156,
'masses': [553.20,571.18,674.17,692.36,715.49,733.28,829.06,859.36,1023.38,1041.20,1057.28,1185.35,1203.34,1333.37,1416.40,1434.44],
'annotations': [['Y_2_Alpha','Z_1_Gamma'],['Y_2_Alpha','Y_1_Gamma'],['Z_1_Alpha'],['Y_1_Alpha'],['Y_3_Alpha','Z_1_Gamma'],[],['Z_2_Alpha','Z_2_Beta','M_CH2O'],['Y_2_Alpha','Z_2_Beta'],['Z_2_Alpha'],['Y_2_Alpha'],['Y_3_Alpha','Y_3_Beta'],['Z_3_Alpha'],['Y_3_Alpha'],['Y_2_Gamma'],[],['M_C2H4O2']],
'ref': '10.1074/mcp.M116.067983'
},
{'glycan_string':"AVAVT*Neu5Ac(a2-3)Gal(a1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]GalNAc*LQSH",
'charge':+3,
'label_mass':0,
'masses':[156.076, 204.086, 228.09, 243.108, 259.176, 274.092, 292.102, 355.148, 366.14, 425.178, 454.155, 468.232, 564.797, 657.234, 666.339, 747.365, 791.372, 828.393, 860.311, 892.912, 925.51, 973.939, 990.897, 1022.361, 1026.430, 1075.959, 1128.589, 1236.557, 1267.642, 1290.641, 1313.451, 1771.752, 1884.831, 1981.806],
'annotations':[[['y_1'],['loss of glycan 1']],[['No Peptide'], ['C_4_Alpha', 'Z_1_Beta', 'Z_1_Alpha']],[['z_2'],['loss of glycan 1']],[['y_2'],['loss of glycan 1']],[['c_3'],['loss of glycan 1']],[['No Peptide'], ['B_1_Beta', 'M_H2O']],[['No Peptide'], ['B_1_Beta']],[['z_3'], ['loss of glycan 1']],[['No Peptide'], ['Y_3_Alpha', 'B_3_Alpha']],[['w_4'], ['loss of glycan 1']],[['No Peptide'], ['B_2_Alpha']],[['z_4'], ['loss of glycan 1']],[['Peptide'], ['Y_1_Beta', 'Y_1_Alpha']],[['No Peptide'], ['B_3_Alpha']],[['Peptide'], ['Y_1_Beta', 'Y_2_Alpha']],[['Peptide'], ['Y_1_Beta', 'Y_3_Alpha']],[['Peptide'], ['Y_1_Alpha']],[['Peptide'], ['Y_2_Beta', 'Y_3_Alpha']],[['No Peptide'], ['Y_1_Beta']],[['Peptide'], ['Y_1_Beta']], [['Peptide'], ['Y_0_Alpha']],[['Peptide'], ['Y_3_Alpha']], [['z_6'], ['M']], [['No Peptide'], ['Y_3_Alpha']], [['z_7'], ['M']], [['z_8'], ['M']], [['Peptide'], ['Y_1_Beta', 'Y_1_Alpha']], [], [], [['Peptide'], ['Y_1_Alpha', 'Y_2_Beta']], [['No Peptide'], ['B_4_Alpha']], [['c_5'], ['M']], [['c_6'], ['M']], [['z_6'], ['M']]],
'ref':'https://doi.org/10.1007/s13361-018-1945-7'
}
]
# Correctly annotated peaks (top-1, top-5) of each TEST_DICTS spectrum as of 2026-11-02: fewer fails the accuracy tests, so that a lost annotation shows
# instead of passing under a common threshold; when a change annotates more (or deliberately fewer), these are updated with it. Since chance_filter
# (2026-11-02) four top-1 reference annotations are fragment kinds that match decoys as often as spectra at this tolerance, which simplify no longer
# picks (with chance_filter = False: 16, 10, 7, 9 for TEST_DICTS[1, 2, 3, 5]); the top-5 lists keep them
REFERENCE_CORRECT = [(8, 11), (15, 17), (9, 13), (6, 13), (4, 4), (8, 11), (25, 27)]
CHAIN_RANKS = {'Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon', 'Zeta', 'Eta', 'Theta', 'Iota', 'Kappa', 'Lambda', 'Mu'}

def strip_chain_rank(name):
    parts = name.split('_')
    if len(parts) == 3 and parts[2] in CHAIN_RANKS:
        return '_'.join(parts[:2])
    return name

def normalize_annotations(annotations):
    if not annotations:
        return []
    if isinstance(annotations[0], str):
        return sorted(strip_chain_rank(x) for x in annotations)
    return sorted(tuple(sorted(strip_chain_rank(y) for y in x)) for x in annotations)

@pytest.mark.parametrize("test_dict", TEST_DICTS)
def test_candycrumbs_accuracy(test_dict):
    result = CandyCrumbs(test_dict['glycan_string'], test_dict['masses'], mass_threshold = 0.4, charge = test_dict['charge'], mass_tag = test_dict['label_mass'], max_cleavages = test_dict.get('max_cleavages', 3))
    total_annotations = len(test_dict['annotations'])
    correct_annotations = 0
    assert len(result) == total_annotations
    for mz, expected_annotations in zip(test_dict['masses'], test_dict['annotations']):
        if not expected_annotations:
            total_annotations=total_annotations-1
            continue
        if mz in result:
            if result[mz]:
                predicted_annotations = result[mz]['Domon-Costello nomenclatures'][0]
                if normalize_annotations(predicted_annotations) == normalize_annotations(expected_annotations):
                    correct_annotations += 1
    score = correct_annotations / total_annotations
    floor = REFERENCE_CORRECT[TEST_DICTS.index(test_dict)][0]
    print(f"Score: {score:.2f} ({correct_annotations}/{total_annotations}), reference: {floor}/{total_annotations}")
    assert correct_annotations >= floor

@pytest.mark.parametrize("test_dict", TEST_DICTS)
def test_candycrumbs_accuracy_top5(test_dict):
    result = CandyCrumbs(test_dict['glycan_string'], test_dict['masses'], 0.4, charge = test_dict['charge'], mass_tag = test_dict['label_mass'], simplify = False)
    total_annotations = len(test_dict['annotations'])
    correct_annotations = 0
    assert len(result) == total_annotations
    for mz, expected_annotations in zip(test_dict['masses'], test_dict['annotations']):
        if not expected_annotations:
            total_annotations=total_annotations-1
            continue
        if mz in result:
            if result[mz]:
                predicted_annotations = result[mz]['Domon-Costello nomenclatures']
                exp_norm = normalize_annotations(expected_annotations)
                if any(normalize_annotations(pred) == exp_norm for pred in predicted_annotations):
                    correct_annotations += 1
    score = correct_annotations / total_annotations
    floor = REFERENCE_CORRECT[TEST_DICTS.index(test_dict)][1]
    print(f"Score: {score:.2f} ({correct_annotations}/{total_annotations}), reference: {floor}/{total_annotations}")
    assert correct_annotations >= floor


DERIVATIZATION_GLYCANS = ['Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc',
                          'Neu5Gc(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Kdn(a2-3)Gal(b1-4)Glc',
                          'Man6P(a1-2)Man(a1-2)Man',
                          'GalOS(b1-3)GalNAc', 'Neu5Ac9Ac(a2-3)Gal(b1-4)Glc', 'GlcNS6S(a1-4)IdoA2S(a1-4)GlcNS',
                          'Gal(b1-4)GlcN(a1-6)Glc', 'Xyl(b1-2)Man(b1-4)GlcNAc', 'Fuc(a1-2)Gal4S(b1-3)GalNAc',
                          'LDManHep(a1-3)LDManHep(a1-5)Kdo', 'Araf(a1-5)Araf(a1-5)Araf', 'QuiNAc(b1-3)GalNAc', 'Kdo4P(a2-4)Kdo', 'Gal3/6S(b1-3)GalNAc',
                          'GlcN6S(a1-4)GlcA']


@pytest.mark.parametrize("glycan", DERIVATIZATION_GLYCANS)
@pytest.mark.parametrize("sample_prep", ['underivatized', 'permethylated', 'deuteropermethylated', 'peracetylated', 'deuteroperacetylated'])
def test_candycrumbs_precursor_matches_glycowork(glycan, sample_prep):
    # The intact ion is the sum of every residue, substituent, derivatization and reducing-end table CandyCrumbs uses
    for mass_tag, modification in ((2 * HYDROGEN_MASS, 'reduced'), (0, None)):
        # (a deuteroperacetylated glycan is weighed without its sulfates, which leave in the source)
        expected = glycan_to_mass(glycan, sample_prep = sample_prep, modification = modification) - PROTON_MASS - (
            len(re.findall(r'(?:\d|O|N)S', glycan)) * calculate_adduct_mass('SO3') if sample_prep == 'deuteroperacetylated' else 0)
        assert abs(get_fragment_mass(glycan, 'M', charge = -1, mass_tag = mass_tag,
                                     sample_prep = sample_prep) - expected) < 1e-3


def test_candycrumbs_permethylated_amine_compositions():
    # glycowork's composition_to_mass takes a composition's sulfates to sit on the amines of its HexN first (heparan sulfate), N-sulfates with one N-H,
    # and the other HexN as trimethylammoniums
    for comp in ('HexN2HexA2S3', 'HexN2HexA2S1', 'HexN1HexA2'):
        precursor = round(composition_to_mass(comp, sample_prep = 'permethylated', modification = 'reduced') - PROTON_MASS, 4)
        result = CandyCrumbs(comp, [precursor], 0.005, charge = -1, sample_prep = 'permethylated', disable_global_mods = True)[precursor]
        assert result is not None and any(n[0].startswith('M ') for n in result['Domon-Costello nomenclatures']), comp


def test_derivatization_sites_match_glycowork():
    for prep, sites in derivatization_sites.items():
        for mono, positions in sites.items():
            # glycowork's residue masses assume one glycosidic bond taking a site
            n = (composition_to_mass({mono: 1}, sample_prep = prep) - composition_to_mass({}, sample_prep = prep) -
                 composition_to_mass({mono: 1}) + composition_to_mass({})) / DERIVATIZATION_MASSES[prep]
            assert len(positions) == round(n) + 1, (prep, mono)


def test_candycrumbs_permethylated_sialic_amides():
    # sialic acids amidated before permethylation end as dimethylamides, whatever their linkage: the B1 ion 13.03 above the methyl ester's 376.20
    out = CandyCrumbs('Neu5Ac(a2-?)Gal(b1-4)Glc', [389.23, 582.20], 0.5, charge = 1, mass_tag = calculate_adduct_mass('C6HNS'), sample_prep = 'permethylated',
                      sialic_derivatization = ('dimethylamide', 'dimethylamide'))
    assert 'B_1_Alpha' in out[389.23]['Domon-Costello nomenclatures'][0]
    assert abs(out[389.23]['Theoretical fragment masses'][0] - 389.2282) < 1e-3
    assert 'Y_2_Alpha' in out[582.20]['Domon-Costello nomenclatures'][0]


def test_candycrumbs_charge_zero():
    with pytest.raises(ValueError, match = 'not 0'):
        CandyCrumbs('Gal(b1-4)GlcNAc', [204.08], 0.5, charge = 0)
    with pytest.raises(ValueError, match = 'not 0'):
        CandyCrumbs('VQPFN*Gal(b1-4)GlcNAc*VTQGK', [204.087, 366.14], None, charge = 0, mass_threshold_ppm = 10)


def test_candycrumbs_losses_smaller_than_their_ion():
    # A neutral loss leaves an ion larger than itself: C3H8O4 (108.04) off Gal-GalNAc's B1 and Z1 ions (m/z 53.00, 96.05) is no annotation, the water off
    # its 0,3A ion and the C3H8O4 off the precursor still are
    out = CandyCrumbs('Gal(b1-3)GalNAc', [53.00, 71.01, 96.05, 276.11], 0.02, charge = -1)
    assert out[53.0] is None and out[96.05] is None
    assert out[71.01]['Domon-Costello nomenclatures'] == [['03A_1_Alpha', 'M_H2O']] and out[276.11]['Domon-Costello nomenclatures'] == [['M_C3H8O4']]


def test_candycrumbs_exd_of_sodiated_glycans():
    # EED of sodiated, permethylated, deutero-reduced LNFP isomers (GlycoPOST GPST000543, FTICR, < 1 ppm): the metal carries the charge, so the sodiated
    # internal ion at 268.116 (one GlcNAc, B/Y or C/Z), which only LNFP I, V, and VI make, is named in EED for those and not for LNFP II, and A cross-rings
    # (a 1,5A ion at 458.24) are kept; CID keeps one cleavage beside the metal and no A cross-rings in positive mode
    tag = composition_to_mass({}, sample_prep = 'permethylated', modification = 'reduced_D') - composition_to_mass({}, sample_prep = 'permethylated')
    lnfp_v, lnfp_ii = 'Gal(b1-3)GlcNAc(b1-3)Gal(b1-4)[Fuc(a1-3)]Glc', 'Gal(b1-3)[Fuc(a1-4)]GlcNAc(b1-3)Gal(b1-4)Glc'
    kwargs = dict(charge = 1, mass_tag = tag, sample_prep = 'permethylated', mass_threshold = 0.01, mass_threshold_ppm = 3, metal_cations = {'+Na'})
    eed = CandyCrumbs(lnfp_v, [268.1155, 458.2360, 654.3418], fragmentation_method = 'EED', **kwargs)
    assert {'B_2_Alpha', 'Y_3_Alpha', 'M_+Na'} == set(eed[268.1155]['Domon-Costello nomenclatures'][0])
    assert '15A_2_Alpha' in eed[458.2360]['Domon-Costello nomenclatures'][0] and eed[654.3418]['Domon-Costello nomenclatures'][0] == ['M_+Na', 'Y_2_Alpha']
    assert CandyCrumbs(lnfp_ii, [268.1155], fragmentation_method = 'EED', **kwargs)[268.1155] is None
    cid = CandyCrumbs(lnfp_v, [268.1155, 458.2360, 654.3418], **kwargs)
    assert cid[268.1155] is None and cid[458.2360] is None and cid[654.3418]['Domon-Costello nomenclatures'][0] == ['M_+Na', 'Y_2_Alpha']


def test_candycrumbs_deuteropermethylated():
    # CD3 caps weigh 3.0188 Da more than CH3 ones and methanol leaves as CD3OH, while a native O-methyl stays CH3: the B1 ion of GalOMe is 228.18, three
    # caps above permethylated Gal's 219.12 and three below deuteropermethylated Gal's 231.20
    masses = [309.29, 359.26, 394.31, 607.47]
    out = CandyCrumbs('Neu5Ac(a2-3)Gal(b1-3)GalNAc', masses, 0.02, charge = 1, sample_prep = 'deuteropermethylated')
    assert [out[m]['Domon-Costello nomenclatures'][0] for m in masses] == [['Y_1_Alpha'], ['B_1_Alpha', 'M_CD3OH'], ['B_1_Alpha'], ['B_2_Alpha']]
    out = CandyCrumbs('GalOMe(b1-3)GalNAc', [228.18, 231.20], 0.02, charge = 1, sample_prep = 'deuteropermethylated')
    assert out[228.18]['Domon-Costello nomenclatures'][0] == ['B_1_Alpha'] and out[231.20] is None


def test_candycrumbs_deuteroperacetylated():
    # One-step deuterated peracetylation of heparan sulfate: CD3CO on every hydroxyl and amine, the sulfates lost in the source from the sites they kept free (an
    # N-sulfate from an acetylated nitrogen), and each uronic acid but a 2-O-sulfated iduronic acid either a lactone (one acetic acid-d3 less) or a free carboxyl
    # that can hold a second sodium. Peaks of the LIFT spectra of two octasaccharide standards with a para-(6-azidohexanamido)phenyl aglycone
    out = CandyCrumbs('GlcNS(a1-4)GlcA(b1-4)GlcNS(a1-4)GlcA(b1-4)GlcNS(a1-4)GlcA(b1-4)GlcNS(a1-4)GlcA', [1084.47, 1362.72, 1583.65], mass_threshold = 0.5, charge = 1,
                      sample_prep = 'deuteroperacetylated', mass_tag = 185.087366, simplify = False)
    assert [out[m]['Domon-Costello nomenclatures'][0] for m in (1084.47, 1362.72, 1583.65)] == [
        ['C_4_Alpha', 'M_+Na|2C2HD3O2'], ['B_5_Alpha', 'M_+Na|2C2HD3O2'], ['C_6_Alpha', 'M_+Na|3C2HD3O2']]
    out = CandyCrumbs('GlcNAc(a1-4)GlcA(b1-4)GlcNS(a1-4)IdoA2S(a1-4)GlcNS(a1-4)IdoA2S(a1-4)GlcNS(a1-4)GlcA', [963.51], mass_threshold = 0.5, charge = 1,
                      sample_prep = 'deuteroperacetylated', mass_tag = 185.087366, simplify = False)
    assert out[963.51]['Domon-Costello nomenclatures'][0] == ['C_3_Alpha', 'M_2+Na']
    # 2,5-anhydromannose disaccharides (nitrous acid) labeled with ethyl 4-aminobenzoate, [M+Na]+ 690.28: a lactone of GlcA2S only, a sodium salt of either
    for glycan, lactone in (('IdoA2S(a1-4)2,5-Anhydro-Man6S', None), ('GlcA2S(b1-4)2,5-Anhydro-Man6S', [['M_+Na|C2HD3O2']])):
        out = CandyCrumbs(glycan, [627.24, 690.28, 712.26], mass_threshold = 0.05, charge = 1, sample_prep = 'deuteroperacetylated', mass_tag = 104.054669,
                          simplify = False)
        assert [out[m] and out[m]['Domon-Costello nomenclatures'] for m in (627.24, 690.28, 712.26)] == [lactone, [['M_+Na']], [['M_2+Na']]]


def test_smiles_mono_attributes_reproduce_hand_tables():
    # The atom-level tables behind every residue without a hand table rebuild each hand table entry they name: masses (to the tables'
    # rounding), retained carbons and derivatized groups; 0,1A and 2,5X have no cut_type_dict name and 1,2X breaks adjacent ring bonds
    bases = {'Hex': ['Glc', 'Gal', 'Man'], 'HexNAc': ['GlcNAc', 'GalNAc', 'ManNAc'], 'HexN': ['GlcN', 'GalN', 'ManN'], 'dHex': ['Fuc', 'Rha', 'Qui'],
             'Pen': ['Xyl', 'Ara', 'Rib', 'Lyx'], 'HexA': ['GlcA', 'GalA', 'IdoA', 'ManA'], 'Neu5Ac': ['Neu5Ac'], 'Neu5Gc': ['Neu5Gc'], 'Kdn': ['Kdn']}
    for base, residues in bases.items():
        hand = mono_attributes[base]
        for residue in residues:
            generated = smiles_mono_attributes(residue)
            for fragment in set(hand['mass']) - {'01A', '12X', '25X'}:
                assert abs(generated['mass'][fragment] - hand['mass'][fragment]) < 1e-4, (residue, fragment)
                assert [generated[prop][fragment] for prop in ('atoms', 'permethylated', 'peracetylated')] == [
                    sorted(hand['atoms'][fragment]), hand['permethylated'][fragment], hand['peracetylated'][fragment]], (residue, fragment)


def test_candycrumbs_smiles_residues():
    # A residue without a hand table or a composition (Kdo, heptoses, furanoses) gets one from its atoms instead of leaving the glycan unannotated
    result = CandyCrumbs('LDManHep(a1-3)LDManHep(a1-5)Kdo', [191.06, 209.07, 429.13], 0.02, charge = -1, mass_tag = 0)
    assert [result[m]['Domon-Costello nomenclatures'][0] for m in (191.06, 209.07, 429.13)] == [['B_1_Alpha'], ['C_1_Alpha'], ['Y_2_Alpha']]
    # an anhydro bridge keeps the ring in one piece across it, so 3,6-anhydrogalactose has no cleavage separating C3 from C6
    assert set(smiles_mono_attributes('3,6-Anhydro-L-Gal')['mass']) == {'3,6-Anhydro-L-Gal', '02X', '02A', '15X', '15A', '25A', '25X'}
    # and the bridge leaves it two hydroxyls to derivatize, so a derivatized glycan with one keeps its precursor
    for prep, precursor in (('permethylated', 473.1334), ('peracetylated', 613.108)):
        result = CandyCrumbs('Gal4S(b1-4)3,6-Anhydro-Gal', [precursor], 0.005, charge = -1, sample_prep = prep, mass_tag = 0, simplify = False, disable_global_mods = True)
        assert result[precursor]['Domon-Costello nomenclatures'] == [['M']]
    # a D-prefixed furanose keeps the furanose cross-rings (1,4A, no 3,5X), though glycowork's map_to_basic counts D-Galf as Hex
    masses = [59.0, 73.0, 103.0, 133.0, 207.0, 237.0, 267.0]
    plain, prefixed = (CandyCrumbs(g, masses, 0.26, charge = -1, mass_tag = 0) for g in ('Galf(b1-3)Man', 'D-Galf(b1-3)Man'))
    assert [prefixed[m] and prefixed[m]['Domon-Costello nomenclatures'] for m in masses] == [plain[m] and plain[m]['Domon-Costello nomenclatures'] for m in masses]
    assert plain[133.0]['Domon-Costello nomenclatures'] == [['14A_1_Alpha']] and plain[267.0] is None
    # only an aldopyranose has the cross-rings of its class, so a furanose, ketose, or branched sugar keeps its own label and the cross-rings of its own atoms
    for residue in ('Araf', 'D-Araf', 'Xylf', 'Fucf', 'Glcf', 'GlcAf', 'GlcNf', 'GalfNAc', 'Galf3S', 'Araf5P', 'Fruf', 'Fruf6P', 'Fru', 'Sor', 'Apif', 'Ins'):
        assert map_to_basic(residue, obfuscate_ptm = False) == residue
    assert [map_to_basic(r, obfuscate_ptm = False) for r in ('Glc', 'D-Ara', 'Rha', '6dTal', 'GalNAc', 'GlcA', 'Gal3S')] == ['Hex', 'Pen', 'dHex', 'dHex', 'HexNAc', 'HexA', 'Hex3S']
    for glycan in ('Araf(a1-5)Araf(a1-5)Araf', 'Fruf(b2-6)Fruf(b2-6)Fruf'):  # 1,4A of the furanose, which weighs what 1,5A of a pentopyranose and 2,5A of a hexopyranose do
        assert CandyCrumbs(glycan, [103.04], 0.02, charge = -1, mass_tag = 0)[103.04]['Domon-Costello nomenclatures'] == [['14A_1_Alpha']]


def test_get_unique_subgraphs():
    from candycrunch.analysis import get_unique_subgraphs, mono_graph_to_nx, node_attributes
    # H type 2 (Fuc on Gal) and Lewis x (Fuc on GlcNAc): each has the fucosylated pair the other lacks; a glycan has none the same glycan lacks
    h2, lex = (mono_graph_to_nx(glycan_to_graph_monos(g)) for g in ('Fuc(a1-2)Gal(b1-4)GlcNAc', 'Gal(b1-4)[Fuc(a1-3)]GlcNAc'))
    unique = [[sorted(node_attributes(s, 'string_labels').values()) for s in subgraphs] for subgraphs in get_unique_subgraphs(h2, lex)]
    assert unique == [[['Fuc', 'Gal']], [['Fuc', 'GlcNAc']]] and [len(s) for s in get_unique_subgraphs(h2, h2)] == [0, 0]


def test_candycrumbs_floating_parts():
    # Every floating part gets placed, so no linkage ends up as a monosaccharide node
    glycan = '{Fuc(a1-3)}{Neu5Ac(a2-3/6)}Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    assert all(v in {'Fuc', 'Neu5Ac', 'Gal', 'GlcNAc', 'Man'} for v in glycan_to_graph_monos(glycan)[0].values())
    result = CandyCrumbs(glycan, [290.09], 0.1, charge = -2)
    assert result[290.09]['Domon-Costello nomenclatures'][0] == ['B_1_Alpha']


def test_candycrumbs_composition_substituents():
    # A sulfate of a composition is a sulfate, not a serine residue, and can sit on any fragment
    result = CandyCrumbs('Hex1HexNAc1S1', [241.0, 282.03, 464.11], 0.02, charge = -1)
    assert [result[m]['Domon-Costello nomenclatures'][0] for m in (241.0, 282.03)] == [['B Hex(1)/S(1)'],
                                                                                       ['B HexNAc(1)/S(1)']]
    assert result[464.11]['Domon-Costello nomenclatures'][0] == ['M Hex(1)/HexNAc(1)/S(1)']

IGG_G0F = 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'


def test_glycopeptide_fragments():
    # HCD ions of the IgG1 Fc glycopeptide EEQYNSTYR with G0F at 3+, from pyteomics peptide masses and glycowork residue masses: the peptide + 0,2X
    # HexNAc ion (+83), the intact precursor at 3+ (one basic residue), b5 that lost the glycan, and y8 that kept one HexNAc
    pep = mass.calculate_mass(sequence = 'EEQYNSTYR')
    hexnac = composition_to_mass({'HexNAc': 1}) - composition_to_mass({})
    ions = {pep + calculate_adduct_mass('C4H5NO') + PROTON_MASS: ([['Peptide'], ['02X_1_Alpha']], [['Peptide'], ['02X HexNAc']], 1),
            (pep + glycan_to_mass(IGG_G0F) - composition_to_mass({}) + 3 * PROTON_MASS) / 3: ([['Peptide'], ['M']], [['Peptide'], ['M']], 3),
            mass.fast_mass('EEQYN', ion_type = 'b', charge = 1): ([['b_5'], ['Y_0_Alpha']], [['b_5'], ['loss of glycan 1']], 1),
            mass.fast_mass('EQYNSTYR', ion_type = 'y', charge = 1) + hexnac: ([['y_8'], ['Y_1_Alpha', 'Y_1_Gamma']], [['y_8'], ['Y HexNAc(1)']], 1)}
    ions = {round(mz, 4): v for mz, v in ions.items()}
    for i, glycan in enumerate([IGG_G0F, 'Hex3HexNAc4dHex1']):
        result = CandyCrumbs({'peptide': 'EEQYNSTYR', 'glycans': [glycan], 'glycosites': [4]}, list(ions), charge = 3, fragmentation_method = 'HCD')
        for mz, (*labels, z) in ions.items():
            assert result[mz]['Domon-Costello nomenclatures'][0] == labels[i], (glycan, mz)
            assert result[mz]['Fragment charges'][0] == z
            assert abs(result[mz]['Theoretical fragment masses'][0] - (mz * z - (z - 1) * PROTON_MASS)) < 2e-3


def test_glycopeptide_ethcd_charges():
    # EThcD c ions keep the glycan; without a basic residue in ETQ the glycan carries the second proton of c3 2+
    glycan = 'Neu5Ac(a2-3)Gal(b1-3)GalNAc'
    residues = glycan_to_mass(glycan) - composition_to_mass({})
    ions = {round((mass.fast_mass(seq, ion_type = 'c', charge = 1) + residues + PROTON_MASS) / 2, 4): f'c_{len(seq)}' for seq in ('ETQ', 'ETQPAT')}
    for g in (glycan, 'Hex1HexNAc1Neu5Ac1'):
        result = CandyCrumbs({'peptide': 'ETQPATSPAR', 'glycans': [g], 'glycosites': [2]}, list(ions), charge = 3, fragmentation_method = 'EThcD')
        for mz, name in ions.items():
            assert result[mz]['Domon-Costello nomenclatures'][0] == [[name], ['M']] and result[mz]['Fragment charges'][0] == 2


def test_glycopeptide_hydrogen_transfer_ions():
    # ETD-type spectra also hold c and z ions after a hydrogen atom moved between the two halves: c - H (c-1, as pyteomics names it) and z. + H (z+1, y - NH,
    # as CandyCrunch's z is the radical; pyteomics 4 calls it 'z+1', pyteomics 5 'z+2'), which only the ETD-type methods name
    glycan = 'Neu5Ac(a2-3)Gal(b1-3)GalNAc'
    ions = {round(mass.fast_mass('ETQ', ion_type = 'c-1', charge = 1) + glycan_to_mass(glycan) - composition_to_mass({}), 4): [['c-1_3'], ['M']],
            round(mass.fast_mass('PATSPAR', ion_type = 'y', charge = 1) - mass.calculate_mass(formula = 'NH'), 4): [['z+1_7'], ['loss of glycan 1']]}
    for g in (glycan, 'Hex1HexNAc1Neu5Ac1'):
        for method in ('ETD', 'EThcD', 'HCD', None):
            result = CandyCrumbs({'peptide': 'ETQPATSPAR', 'glycans': [g], 'glycosites': [2]}, list(ions), charge = 3, fragmentation_method = method)
            for mz, name in ions.items():
                assert (result[mz]['Domon-Costello nomenclatures'][0] if result[mz] else None) == (name if method in ('ETD', 'EThcD') else None), (g, method, mz)


def test_build_glycopeptide_input_modifications():
    # Met oxidation is a peptide residue, not a glycan; an unknown modification, or a known one on a residue without a token for it, raises instead of becoming a massless glycan
    gp = build_glycopeptide_input('EMTSPGTPAR', 'M2(Oxidation);T3(HexNAc(1)Hex(1))')
    assert gp == {'peptide': 'EmTSPGTPAR', 'glycans': [{'HexNAc': 1, 'Hex': 1}], 'glycosites': [2]}
    y0 = round(mass.calculate_mass(sequence = 'EMTSPGTPAR') + calculate_adduct_mass('O') + PROTON_MASS, 4)
    assert CandyCrumbs(gp, [y0], charge = 2)[y0]['Domon-Costello nomenclatures'][0] == [['Peptide'], ['loss of glycan 1']]
    for unknown in ('S4(NoSuchModification)', 'S4(Oxidation)'):
        with pytest.raises(ValueError):
            build_glycopeptide_input('EMTSPGTPAR', f'{unknown};T3(HexNAc(1)Hex(1))')
    # CandyCrunch's residue tokens in glycowork's notation weigh what AA_masses weighs
    assert peptide_to_glycowork('NcSmkj') == 'NC[Carbamidomethyl]SM[Oxidation]K[TMT6plex]K[Guanidinyl]'
    assert abs(composition_to_mass('H5N4', peptide = peptide_to_glycowork('EmNcSK')) - composition_to_mass('H5N4') - sum(AA_masses[aa] for aa in 'EmNcSK')) < 1e-9
    # N-X-C (also as c) and an N-X ending the peptide are sites too, after the canonical N-X-S/T
    assert infer_glycosites('NGcK', 'N') == [0] and infer_glycosites('NGTKNGcR', 'N') == [0, 4] and infer_glycosites('AANK', 'N') == [2] and infer_glycosites('ANPK', 'N') == [] and infer_glycosites('VDKYN', 'N') == [4]
    # deamidated Asn and Gln (PNGase F leaves released N-glycosites as Asp) are n and q, which weigh Asp and Glu and are no N-glycosite
    gp = build_glycopeptide_input('ITANTTDEP', 'N4(Deamidated);T5(HexNAc(1)Hex(1))')
    assert gp['peptide'] == 'ITAnTTDEP' and peptide_to_glycowork('nq') == 'N[Deamidated]Q[Deamidated]' and infer_glycosites('GLnSTK', 'N') == []
    assert abs(AA_masses['n'] - AA_masses['D']) < 1e-9 and abs(AA_masses['q'] - AA_masses['E']) < 1e-9
    # iodoacetamide's Met sulfonium (x) leaves every fragment as C3H7NOS: Y0 and b3 of WQxNFTVR sit 48.003 Da below WQMNFTVR's, the precursor carries the whole residue
    assert peptide_to_glycowork('WQxNFTVR') == 'WQM[Carbamidomethyl]NFTVR' and abs(AA_masses['x'] - AA_masses['M'] - calculate_adduct_mass('C2H3NO')) < 1e-9
    assert abs(AA_masses['M'] - fragment_residue_mass('x') - 48.003371) < 1e-5 and build_glycopeptide_input('WQMNFTVR', 'M3(Carbamidomethyl);N4(HexNAc(3)Hex(3))')['peptide'] == 'WQxNFTVR'
    pep = mass.calculate_mass(sequence = 'WQMNFTVR') - 48.003371
    y0, b3 = round(pep + PROTON_MASS, 4), round(mass.fast_mass('WQM', ion_type = 'b', charge = 1) - 48.003371, 4)
    precursor = round((pep + calculate_adduct_mass('C3H7NOS') + composition_to_mass({'Hex': 3, 'HexNAc': 3}) - composition_to_mass({}) + 2 * PROTON_MASS) / 2, 4)
    hits = CandyCrumbs({'peptide': 'WQxNFTVR', 'glycans': [{'Hex': 3, 'HexNAc': 3}], 'glycosites': [3]}, [y0, b3, precursor], 0.01, charge = 2, fragmentation_method = 'HCD')
    assert [hits[m]['Domon-Costello nomenclatures'][0] for m in (y0, b3, precursor)] == [[['Peptide'], ['loss of glycan 1']], [['b_3'], ['loss of glycan 1']], [['Peptide'], ['M']]]


def test_rank_glycopeptide_structures():
    # HCD of a 3-sialyl T antigen: its direct fragments are the NeuAc-Hex oxonium ion (454) and the peptide with HexNAc-Hex; the 6-sialyl isomer
    # predicts the peptide with HexNAc-NeuAc (loss of Gal) instead, which is absent
    pep = mass.calculate_mass(sequence = 'TPSAAYPTDR')
    res = {k: composition_to_mass({k: 1}) - composition_to_mass({}) for k in ('Hex', 'HexNAc', 'Neu5Ac')}
    peaks = {res['HexNAc'] + PROTON_MASS: 100, res['HexNAc'] - WATER_MASS + PROTON_MASS: 30, res['Neu5Ac'] + PROTON_MASS: 80,
             res['Neu5Ac'] - WATER_MASS + PROTON_MASS: 60, res['Hex'] + res['HexNAc'] + PROTON_MASS: 50, res['Neu5Ac'] + res['Hex'] + PROTON_MASS: 40,
             pep + PROTON_MASS: 70, pep + res['HexNAc'] + PROTON_MASS: 90, pep + res['HexNAc'] + res['Hex'] + PROTON_MASS: 50,
             mass.fast_mass('AAYPTDR', ion_type = 'y', charge = 1): 20, mass.fast_mass('YPTDR', ion_type = 'y', charge = 1): 15}
    structures = ['Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc']
    df = rank_glycopeptide_structures('TPSAAYPTDR', 'S3(Hex1HexNAc1NeuAc1)', peaks, charge = 2, structures = structures, fragmentation_method = 'HCD')
    assert df['structures'].tolist() == [[structures[1]], [structures[0]]] and df['rank'].tolist() == [1, 2]
    assert any(abs(mz - (pep + res['HexNAc'] + res['Neu5Ac'] + PROTON_MASS)) < 1e-3 for mz in df['missing_fragments'][1])
    # A list of m/z values with intensities is the same input as the peak dictionary
    df_list = rank_glycopeptide_structures('TPSAAYPTDR', 'S3(Hex1HexNAc1NeuAc1)', list(peaks), list(peaks.values()), charge = 2,
                                           structures = structures, fragmentation_method = 'HCD')
    assert df_list['score'].tolist() == df['score'].tolist()
    # All-zero intensities weigh the peaks equally, like a bare m/z list
    df_zero = rank_glycopeptide_structures('TPSAAYPTDR', 'S3(Hex1HexNAc1NeuAc1)', dict.fromkeys(peaks, 0), charge = 2, structures = structures,
                                           fragmentation_method = 'HCD')
    assert df_zero['score'].tolist() == rank_glycopeptide_structures('TPSAAYPTDR', 'S3(Hex1HexNAc1NeuAc1)', list(peaks), charge = 2,
                                                                      structures = structures, fragmentation_method = 'HCD')['score'].tolist()
    # No candidates, no glycan, or more structure combinations than max_candidates raise before anything is scored
    for pep_seq, mods, cands, message in (('TPSAAYPTDR', 'S3(Hex1HexNAc1NeuAc1)', [], 'candidate structures'),
                                          ('TPSAAYPMDR', 'M8(Oxidation)', None, 'no glycan'),
                                          ('TPSAAYPTDR', 'S3(Hex1HexNAc1NeuAc1);T8(Hex1HexNAc1NeuAc1)', [structures] * 2, 'max_candidates')):
        with pytest.raises(ValueError, match = message):
            rank_glycopeptide_structures(pep_seq, mods, peaks, charge = 2, structures = cands, max_candidates = 3)


def test_rank_glycopeptide_compositions():
    # Neu5Ac + Hex and Neu5Gc + Fuc weigh the same, so the sialic acid's oxonium ions (292/274 or 308/290) decide; and of two equal candidates, the one
    # that needs no isotope step off the precursor comes first
    pep = mass.calculate_mass(sequence = 'TPSAAYPTDR')
    res = {k: composition_to_mass({k: 1}) - composition_to_mass({}) for k in ('HexNAc', 'Neu5Ac', 'Neu5Gc')}
    peaks = {res['HexNAc'] + PROTON_MASS: 100, pep + PROTON_MASS: 70, pep + res['HexNAc'] + PROTON_MASS: 90}
    for sialic_acid in ('Neu5Ac', 'Neu5Gc'):
        spectrum = peaks | {res[sialic_acid] + PROTON_MASS: 80, res[sialic_acid] - WATER_MASS + PROTON_MASS: 60}
        df = rank_glycopeptide_compositions('TPSAAYPTDR', ['H1N1A1', 'N1F1G1'], spectrum, charge = 2, glycosite = 2, fragmentation_method = 'HCD')
        assert df['composition'][0].get(sialic_acid) == 1 and df['sialic_evidence'].tolist() == [1.0, 0.0] and df['rank'].tolist() == [1, 2]
    df = rank_glycopeptide_compositions('TPSAAYPTDR', ['H1N1', 'H1N1'], peaks, charge = 2, glycosite = 2, isotope_errors = [1, 0])
    assert df['isotope_error'].tolist() == [0, 1]


def test_rank_glycopeptide_compositions_folded_oxonium():
    # deisotoping folds Neu5Ac's 292/274 into weak peaks one 2+ isotope spacing below them, so their evidence is read from the peaks as measured too: else
    # Neu5Ac + Hex and its isobar Neu5Gc + Fuc both score 0 and the first-listed candidate wins
    pep = mass.calculate_mass(sequence = 'TPSAAYPTDR')
    res = {k: composition_to_mass({k: 1}) - composition_to_mass({}) for k in ('HexNAc', 'Neu5Ac')}
    oxonium = [res['Neu5Ac'] + PROTON_MASS, res['Neu5Ac'] - WATER_MASS + PROTON_MASS]
    spectrum = {res['HexNAc'] + PROTON_MASS: 100, pep + PROTON_MASS: 70, pep + res['HexNAc'] + PROTON_MASS: 90, oxonium[0]: 80, oxonium[1]: 60,
                oxonium[0] - 1.0033548 / 2: 2, oxonium[1] - 1.0033548 / 2: 2}
    df = rank_glycopeptide_compositions('TPSAAYPTDR', ['N1F1G1', 'H1N1A1'], spectrum, charge = 2, glycosite = 2, fragmentation_method = 'HCD')
    assert df['composition'][0].get('Neu5Ac') == 1 and df['sialic_evidence'].tolist() == [1.0, 0.0]


def test_deisotope_ms2_weak_neighbors():
    # A shoulder within the tolerance below an oxonium ion never takes it up and drops its intensity, nor (with bound_isotope_ratio) does a weak peak one
    # isotope spacing of any charge below it claim the ion as its 13C peak: HCD peaks of glycopeptides, as measured
    spectrum = {204.0691: 9046, 204.0862: 519685, 205.0896: 45723, 291.6010: 300, 292.1027: 30000, 293.1060: 4000, 365.1361: 800, 366.1395: 60000,
                367.1428: 9000, float('nan'): 5}
    assert deisotope_ms2(spectrum, 3, 0.05)[204.0862] == 519685 + 45723
    assert deisotope_ms2(spectrum, 3, 0.05, bound_isotope_ratio = True) == {204.0862: 519685 + 45723, 366.1395: 60000 + 9000, 292.1027: 30000 + 4000,
                                                                              365.1361: 800, 291.6010: 300}
    # an isotope pattern above 1 kDa, whose M+1 outweighs its monoisotopic peak, stays one peak
    assert deisotope_ms2({1500.70: 100, 1501.70: 110, 1502.71: 60}, 1, 0.05, bound_isotope_ratio = True) == {1500.70: 270}
    # and the charge its isotope spacing shows
    assert deisotope_ms2({344.1683: 17801, 345.1727: 3647}, 3, 0.05, return_charges = True) == ({344.1683: 21448}, {344.1683: 1})
    assert deisotope_ms2({344.1683: 17801, 344.5028: 3647}, 3, 0.05, return_charges = True)[1] == {344.1683: 3}


def test_the_bare_peptide_is_named_at_two_charges():
    from candycrunch.analysis import spectrum_hits, AA_masses
    from glycowork.motif.tokenization import PROTON_MASS
    bare = lambda peptide, z, n_term = 0.0: (sum(AA_masses[x] for x in peptide) + 18.010565 + n_term + z * PROTON_MASS) / z
    named = lambda structure, peaks, mz, **kwargs: (spectrum_hits(structure, peaks, 3, mass_threshold_ppm = 20, fragmentation_method = 'HCD', **kwargs)[mz] or {}).get('Domon-Costello nomenclatures')
    # A Lys that carries dimethyl or diethyl holds a proton as Lys does, a carbamylated one does not
    for lysine, shown in (('K', True), ('b', True), ('u', True), ('e', True), ('r', False)):
        mz = bare(f'VSSAEGAA{lysine}EEPA', 2, 28.0313)
        assert (named(f'VS*N1*SAEGAA{lysine}EEPA', {mz: 100.0, mz + 0.5017: 70.0}, mz, n_term_modification = 28.0313) == [[['Peptide'], ['loss of glycan 1']]]) is shown
    # An M+1 above its share, as an isolation window centered on the precursor's M+1 leaves it, does not make the pattern singly charged
    mz = bare('SPAVATSTAAPPPPSSPLPSK', 2)
    assert named('S*N1*PAVATSTAAPPPPSSPLPSK', {mz: 27.0, mz + 0.5017: 60.4, mz + 1.0034: 6.2}, mz) == [[['Peptide'], ['loss of glycan 1']]]


def test_spectrum_hits_isotope_charges_and_alternatives():
    # A peak whose 13C peak lies 1.003 above it is singly charged and takes no triply charged fragment, as it did without its isotope peak (EAD of a
    # permethylated N-glycan at z = 3, TOF); alternatives add the other candidates of its mass after the fragment picked, which stays the same
    glycan = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-3/6)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    kwargs = dict(sample_prep = 'permethylated', fragmentation_method = 'ECD')
    hit = spectrum_hits(glycan, {344.1683: 17801, 345.1727: 3647, 346.1724: 591}, 3, 0.05, **kwargs)[344.1683]
    assert hit['Domon-Costello nomenclatures'][0] == ['B_1_Alpha', 'M_CH4O'] and hit['Fragment charges'][0] == 1
    assert spectrum_hits(glycan, {344.1683: 17801}, 3, 0.05, **kwargs)[344.1683]['Fragment charges'][0] == 3
    more = spectrum_hits(glycan, {344.1683: 17801, 345.1727: 3647}, 3, 0.05, alternatives = 3, **kwargs)[344.1683]
    assert more['Domon-Costello nomenclatures'][0] == hit['Domon-Costello nomenclatures'][0] and len(more['Domon-Costello nomenclatures']) == 4


def test_glycopeptide_structure_chance_categories():
    # As for compositions, a glycopeptide structure's fragments of kinds that were annotated no more often than by chance are not matched: backbone ions
    # with part of a glycan other than an N-glycan's core HexNAc, glycan-only ions above 1+, metal adducts and NH3 on backbone ions
    pep, glycan = 'EEQYNSTYR', 'GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-6)]GlcNAc'
    hexnac, hexose = mono_attributes['HexNAc']['mass']['HexNAc'], mono_attributes['Hex']['mass']['Hex']
    y5 = sum(AA_masses[a] for a in pep[4:]) + WATER_MASS + PROTON_MASS
    b4 = sum(AA_masses[a] for a in pep[:4]) + PROTON_MASS
    peptide = sum(AA_masses[a] for a in pep) + WATER_MASS + PROTON_MASS
    peaks = {'y5 + HexNAc': y5 + hexnac, 'peptide + 0,2X HexNAc': peptide + 83.037114, 'y5 + HexNAc(2)': y5 + 2 * hexnac,
             'Hex(1)/HexNAc(1) 2+': (hexose + hexnac + 2 * PROTON_MASS) / 2, 'b4 - NH3': b4 - 17.026549, 'b4 + Na': b4 + 22.989218 - PROTON_MASS}
    hits = CandyCrumbs({'peptide': pep, 'glycans': [glycan], 'glycosites': [4]}, list(peaks.values()), charge = 3, fragmentation_method = 'HCD')
    found = {name: hits[m]['Domon-Costello nomenclatures'][0] if hits[m] else None for name, m in peaks.items()}
    assert found['y5 + HexNAc'][0] == ['y_5'] and found['y5 + HexNAc'][1][0].startswith('Y_1_')
    assert found['peptide + 0,2X HexNAc'][0] == ['Peptide'] and found['peptide + 0,2X HexNAc'][1][0].startswith('02X_1_')
    for name in ('y5 + HexNAc(2)', 'Hex(1)/HexNAc(1) 2+', 'b4 - NH3', 'b4 + Na'):
        assert found[name] is None, (name, found[name])


def test_backbone_ions():
    # b, c, y, and z. ions of every cleavage as pyteomics makes them; several peptides at once give each one's ladder, an N-terminal modification on b and c only
    ladder = backbone_ions([AA_masses[a] for a in 'PEPTIDE'])
    assert ladder['cleavage'].tolist() == [1, 2, 3, 4, 5, 6] and ladder['peptide'].tolist() == [0] * 6
    for k in range(1, 7):
        for ion, part, kind in (('b', 'PEPTIDE'[:k], 'b'), ('c', 'PEPTIDE'[:k], 'c'), ('y', 'PEPTIDE'[k:], 'y'), ('z', 'PEPTIDE'[k:], 'z-dot')):
            assert abs(ladder[ion][k - 1] + PROTON_MASS - mass.fast_mass(part, ion_type = kind, charge = 1)) < 5e-4
    many = backbone_ions([AA_masses[a] for a in 'PEPTIDEGLYK'], lengths = [7, 4], n_term = [57.021464, 0.0])
    assert many['peptide'].tolist() == [0] * 6 + [1] * 3 and many['cleavage'].tolist() == [1, 2, 3, 4, 5, 6, 1, 2, 3]
    assert np.allclose(many['b'][:6], ladder['b'] + 57.021464) and np.allclose(many['c'][:6], ladder['c'] + 57.021464) and np.allclose(many['y'][:6], ladder['y'])
    glyk = backbone_ions([AA_masses[a] for a in 'GLYK'])
    assert all(np.allclose(many[ion][6:], glyk[ion]) for ion in 'bcyz')


def test_rank_glycopeptide_sites():
    # c ions that carry the glycan only from its site on decide between the Ser/Thr; without them every placement ties, and an O-glycoprotease's prior puts
    # the glycan on the first residue
    pep, hexnac = 'TPSAAYPTDR', composition_to_mass({'HexNAc': 1}) - WATER_MASS
    cum = np.cumsum([AA_masses[a] for a in pep])
    c_ions = {cum[i - 1] + 17.026549 + PROTON_MASS + (hexnac if i > 7 else 0): 100.0 for i in range(2, 10)}
    df = rank_glycopeptide_sites(pep, ['HexNAc'], c_ions, charge = 2, glycan_class = 'O', fragmentation_method = 'ETD')
    assert df['glycosites'].tolist() == [[7], [2], [0]] and df['rank'].tolist() == [1, 2, 3] and df.attrs['localization'] == 'localized'
    flat = rank_glycopeptide_sites(pep, ['HexNAc'], {hexnac + PROTON_MASS: 100.0}, charge = 2, glycan_class = 'O', fragmentation_method = 'ETD', protease = 'IMPa')
    site = 0.01 * math.log(O_SITE_GLYCANS['N1'] / sum(O_SITE_GLYCANS.values()))
    assert flat['glycosites'][0] == [0] and flat['rank'].tolist() == [1, 2, 2] and flat['prior'].tolist() == pytest.approx([site + 0.1, site, site])
    assert flat.attrs['localization'] == 'ambiguous' and flat.attrs['gap'] == pytest.approx(0.1)


def test_rank_glycopeptide_sites_splits_and_priors():
    # with a glycan space the total composition is split into one O-glycan per Ser/Thr (each holding a HexNAc): one sialyl-T on the second Thr goes there, ions between
    # the sites tell two T antigens from one core 2 glycan, collisional scans holding HexHexNAc2 (which only a glycan of two HexNAc makes) favor the core 2 split in
    # proportion to how many of them hold it, the charge-reduced precursor minus part of its glycan is no site evidence, and one Ser/Thr leaves one placement
    space = [{'HexNAc': 1}, {'Hex': 1, 'HexNAc': 1}, {'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}, {'Hex': 2, 'HexNAc': 2}, {'Hex': 1}]
    assert glycan_splits('H2N2', space) == [('H1N1', 'H1N1'), ('H2N2',)] and ('N1', 'N1', 'H1', 'H1') in glycan_splits('H2N2', space, glycan_class = None)
    pep = 'TPATPGAPGK'
    residues = [AA_masses[r] for r in pep]
    glycan = {g: composition_to_mass(g) - WATER_MASS for g in ('H1N1A1', 'H1N1')}

    def spectrum(on, cleavages = range(1, len(pep))):
        peaks = {}
        for k in cleavages:
            n_side, c_side = sum(m for p, m in on.items() if p < k), sum(m for p, m in on.items() if p >= k)
            peaks[sum(residues[:k]) + PROTON_MASS + calculate_adduct_mass('NH3') + n_side] = 100.0
            peaks[sum(residues[k:]) + WATER_MASS + PROTON_MASS - calculate_adduct_mass('NH3') + HYDROGEN_MASS + c_side] = 80.0
        return peaks

    args = {'charge': 3, 'glycan_class': 'O', 'mass_threshold_ppm': 20, 'glycan_space': space}
    one = rank_glycopeptide_sites(pep, ['H1N1A1'], spectrum({3: glycan['H1N1A1']}), **args)
    assert one['glycosites'][0] == [3] and one['glycans'][0] == ['H1N1A1'] and one.attrs['localization'] == 'localized'
    between = spectrum({0: glycan['H1N1'], 3: glycan['H1N1']}, cleavages = [2, *range(5, len(pep))])
    plain = rank_glycopeptide_sites(pep, ['H2N2'], [between, between], **{**args, 'charge': [3, 3]})
    assert plain['glycans'][0] == ['H1N1', 'H1N1'] and plain.attrs['localization'] == 'localized' and plain.attrs['gap'] < 0.2
    hexhexnac2 = composition_to_mass({'Hex': 1, 'HexNAc': 2}) - WATER_MASS + PROTON_MASS
    held, faint, none = {204.087: 1e5, hexhexnac2: 2e4}, {204.087: 1e5, hexhexnac2: 5e2}, {204.087: 1e5, 366.14: 4e4}
    assert rank_glycopeptide_sites(pep, ['H2N2'], between, collisional_masses = [none, faint], **args)['glycans'][0] == ['H1N1', 'H1N1']
    assert rank_glycopeptide_sites(pep, ['H2N2'], between, collisional_masses = [held, none, none, none], **args)['glycans'][0] == ['H1N1', 'H1N1']
    core2 = rank_glycopeptide_sites(pep, ['H2N2'], between, collisional_masses = [held], **args)
    assert core2['glycans'][0] == ['H2N2'] and core2.attrs['localization'] == 'ambiguous'
    with pytest.raises(ValueError):
        rank_glycopeptide_sites(pep, ['H1A1'], between, **args)
    single = rank_glycopeptide_sites('APAGPGTPGK', ['H1N1A1'], spectrum({}), **args)
    assert single['glycosites'][0] == [6] and single.attrs['localization'] == 'single_site' and len(single) == 1
    # a single Hex or Fuc joins only a total that glycans holding a HexNAc cannot make (O-mannose, C-mannose, O-fucose): a mucin total keeps its splits, a total of
    # hexoses places one on each of up to seven sites, and a Trp carries a single Hex (C-mannose) and no other glycan
    initiating = space + [{'dHex': 1}]
    assert glycan_splits('H2N2', initiating) == [('H1N1', 'H1N1'), ('H2N2',)] and glycan_splits('H2', initiating) == [('H1', 'H1')]
    assert glycan_splits('N1F1', initiating) == [('N1', 'F1')] and ('N1', 'H1') in glycan_splits('H1N1', initiating, glycan_class = None)
    five = rank_glycopeptide_sites('STSTVTSTGK', ['H5'], {204.087: 1.0}, **args)
    assert len(five) == 21 and all(g == ['H1'] * 5 for g in five['glycans'])
    pep = 'GAWSDWQSPK'
    residues = [AA_masses[r] for r in pep]
    trp = [k for k, r in enumerate(pep) if r in 'STW']
    c_man = rank_glycopeptide_sites(pep, ['H1'], spectrum({5: composition_to_mass('H1') - WATER_MASS}, range(1, len(pep))), candidate_sites = trp, **args)
    assert c_man['glycosites'][0] == [5] and c_man.attrs['localization'] == 'localized'
    sialyl_t = rank_glycopeptide_sites(pep, ['H1N1A1'], spectrum({5: glycan['H1N1A1']}, range(1, len(pep))), candidate_sites = trp, **args)
    assert all(pep[k] in 'ST' for sites in sialyl_t['glycosites'] for k in sites)
    # C1-INH's TSSSSQDPESLQDR with sialyl-T on Thr1: c1 and c3 carry the glycan and z13 lacks it, but the charge-reduced precursor - Neu5Ac lies 19 ppm from z11 with
    # the glycan (Ser4); as the precursor's peak it is no evidence, and the backbone ions place the glycan on Thr1
    pep, gm = 'TSSSSQDPESLQDR', composition_to_mass({'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}) - WATER_MASS
    res = np.array([AA_masses[r] for r in pep])
    c = np.cumsum(res)[:-1] + PROTON_MASS + calculate_adduct_mass('NH3')
    z = res.sum() + WATER_MASS - np.cumsum(res)[:-1] + PROTON_MASS - calculate_adduct_mass('NH3') + HYDROGEN_MASS
    shed = res.sum() + WATER_MASS + gm + PROTON_MASS - (composition_to_mass({'Neu5Ac': 1}) - WATER_MASS)
    assert abs(shed - (z[2] + gm)) / shed * 1e6 < 20
    df = rank_glycopeptide_sites(pep, ['H1N1A1'], {c[0] + gm: 2e4, c[2] + gm: 2e4, z[0]: 4e4, shed: 1e6, 1000.0: 5e5}, charge = 3, glycan_class = 'O', mass_threshold_ppm = 20)
    assert df['glycosites'][0] == [0] and df.set_index(df['glycosites'].map(tuple))['site_ions'][(3,)] == 0


def test_rank_glycopeptide_sites_occupancy():
    # without ions to decide, an H2N2 on a peptide with two Thr is two T antigens, as a Thr mostly carries a glycan (O_SITE_OCCUPANCY), and on two Ser one core 2 glycan, as a
    # Ser mostly does not; without the occupancy both stay one glycan, as each further glycan costs its log frequency
    space = [{'HexNAc': 1}, {'Hex': 1, 'HexNAc': 1}, {'Hex': 2, 'HexNAc': 2}]
    flat = {composition_to_mass({'HexNAc': 1}) - WATER_MASS + PROTON_MASS: 100.0}
    args = {'charge': 3, 'glycan_class': 'O', 'mass_threshold_ppm': 20, 'glycan_space': space}
    assert rank_glycopeptide_sites('TPATPGAPGK', ['H2N2'], flat, **args)['glycans'][0] == ['H1N1', 'H1N1']
    assert rank_glycopeptide_sites('SPASPGAPGK', ['H2N2'], flat, **args)['glycans'][0] == ['H2N2']
    assert rank_glycopeptide_sites('TPATPGAPGK', ['H2N2'], flat, occupancy_weight = 0, **args)['glycans'][0] == ['H2N2']


def test_glycopeptide_nsite_pieces():
    # The reducing end of an N-glycan is HexNAc, so a piece of a composition still on the peptide has to contain one: the peptide + 0,2X Hex
    # mass is no longer the peptide with '02X Hex', and no Y/Z/X piece without HexNAc is offered
    m = round(mass.calculate_mass(sequence = 'EEQYNSTYR') + calculate_adduct_mass('C2H2O') + PROTON_MASS, 4)
    result = CandyCrumbs({'peptide': 'EEQYNSTYR', 'glycans': ['Hex3HexNAc4dHex1'], 'glycosites': [4]}, [m], charge = 3, simplify = False)
    pieces = [y for label in result[m]['Domon-Costello nomenclatures'] for y in label[1] if y[0] in 'YZ' or y[:3][-1] == 'X']
    assert pieces and all('HexNAc' in y for y in pieces)


def test_glycopeptide_chance_categories():
    # Fragment kinds that spectra of identified glycopeptides showed no more often than spectra shifted out of tolerance are not made for glycopeptide
    # compositions: backbone ions with part of a glycan other than an N-glycan's core HexNAc, glycan-only ions above 1+, metal adducts and NH3 on backbone ions
    pep, comp = 'EEQYNSTYR', {'Hex': 3, 'HexNAc': 4, 'dHex': 1}
    hexnac, hexose = mono_attributes['HexNAc']['mass']['HexNAc'], mono_attributes['Hex']['mass']['Hex']
    y5 = sum(AA_masses[a] for a in pep[4:]) + WATER_MASS + PROTON_MASS
    b4 = sum(AA_masses[a] for a in pep[:4]) + PROTON_MASS
    peptide = sum(AA_masses[a] for a in pep) + WATER_MASS + PROTON_MASS
    peaks = {'y5 + HexNAc': y5 + hexnac, 'peptide + 0,2X HexNAc': peptide + 83.037114, 'y5 + HexNAc(2)': y5 + 2 * hexnac,
             'Hex(1)/HexNAc(1) 2+': (hexose + hexnac + 2 * PROTON_MASS) / 2, 'b4 - NH3': b4 - 17.026549, 'b4 + Na': b4 + 22.989218 - PROTON_MASS}
    hits = CandyCrumbs({'peptide': pep, 'glycans': [comp], 'glycosites': [4]}, list(peaks.values()), charge = 3, fragmentation_method = 'HCD')
    found = {name: hits[m]['Domon-Costello nomenclatures'][0] if hits[m] else None for name, m in peaks.items()}
    assert found['y5 + HexNAc'] == [['y_5'], ['Y HexNAc(1)']]
    assert found['peptide + 0,2X HexNAc'] == [['Peptide'], ['02X HexNAc']]
    for name in ('y5 + HexNAc(2)', 'Hex(1)/HexNAc(1) 2+', 'b4 - NH3', 'b4 + Na'):
        assert found[name] is None, (name, found[name])


def test_glycopeptide_charge_reduced_ions():
    # Electron transfer leaves the intact glycopeptide charge-reduced with all its protons, and losing NH3 or acetamide from the radical; peaks no
    # fragment explains are named so for compositions and structures alike, and not with collisional activation
    pep, comp = 'TTNSATKI', {'Hex': 1, 'HexNAc': 1, 'Neu5Ac': 1}
    mass = sum(AA_masses[a] for a in pep) + WATER_MASS + 2 * (composition_to_mass(comp) - WATER_MASS)
    peaks = {(mass + 3 * PROTON_MASS) / 2: ('M_+H', 2), (mass + 3 * PROTON_MASS - 17.026549) / 2: ('M_+H|NH3', 2), mass + 3 * PROTON_MASS - 59.037114: ('M_2+H|C2H2O|NH3', 1)}
    for glycans in ([comp, comp], ['Neu5Ac(a2-3)Gal(b1-3)GalNAc'] * 2):
        for method in ('EThcD', 'HCD'):
            hits = CandyCrumbs({'peptide': pep, 'glycans': glycans, 'glycosites': [0, 1]}, list(peaks), charge = 3, fragmentation_method = method)
            for m, (mod, z) in peaks.items():
                if method == 'HCD':
                    assert hits[m] is None
                else:
                    assert hits[m]['Domon-Costello nomenclatures'][0] == [['Peptide', mod], ['M'], ['M']] and hits[m]['Fragment charges'][0] == z


def test_glycopeptide_met_sulfoxide_loss():
    # A Met sulfoxide loses methanesulfenic acid (CH3SOH) on collisional activation, from the intact peptide and from backbone ions that keep it (b_i: the
    # first i residues, y_i: the last i), not from those without it, nor on electron transfer alone
    pep, comp = 'SPmAELSHP', {'Hex': 1, 'HexNAc': 1}
    peptide = sum(AA_masses[a] for a in pep) + WATER_MASS + PROTON_MASS
    b4 = sum(AA_masses[a] for a in pep[:4]) + PROTON_MASS
    y4 = sum(AA_masses[a] for a in pep[-4:]) + WATER_MASS + PROTON_MASS
    peaks = {'peptide - CH3SOH': peptide - 63.998285, 'b4 - CH3SOH': b4 - 63.998285, 'y4 - CH3SOH': y4 - 63.998285}
    for method in ('HCD', 'ETD'):
        hits = CandyCrumbs({'peptide': pep, 'glycans': [comp], 'glycosites': [0]}, list(peaks.values()), charge = 2, fragmentation_method = method)
        found = {name: hits[m]['Domon-Costello nomenclatures'][0] if hits[m] else None for name, m in peaks.items()}
        assert found['y4 - CH3SOH'] is None
        if method == 'HCD':
            assert found['peptide - CH3SOH'] == [['Peptide', 'M_CH3SOH'], ['loss of glycan 1']]
            assert found['b4 - CH3SOH'] == [['b_4', 'M_CH3SOH'], ['loss of glycan 1']]
        else:
            assert found['peptide - CH3SOH'] is None and found['b4 - CH3SOH'] is None


def test_rank_glycopeptide_structures_published():
    # The published disialyl core 2 O-glycopeptide (doi:10.1007/s13361-018-1945-7) against every database structure of its composition: its
    # topology ranks first, tied only with its linkage isomers (a2-3 / a2-6 sialic acids, Gal(b1-3 / b1-4)GlcNAc), which have the same fragment masses
    gp = TEST_DICTS[6]
    df = rank_glycopeptide_structures('AVAVTLQSH', 'T5(Hex2HexNAc2NeuAc2)', gp['masses'], charge = gp['charge'], mass_threshold = 0.4,
                                      mass_threshold_ppm = None)
    top = [s[0] for s, r in zip(df['structures'], df['rank']) if r == 1]
    assert 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc' in top
    assert {structure_to_basic(s) for s in top} == {structure_to_basic('Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)[Neu5Ac(a2-3)Gal(b1-3)]GalNAc')}


def test_rank_glycopeptide_structures_hexnac_evidence():
    # The HexNAc oxonium ions decide between O-glycan candidates with and without GlcNAc: a ratio (138 + 168) / (126 + 144) below 1 favors GalNAc-only
    # ones, above 2 those with GlcNAc, and without these ions nothing is weighed; O-site candidates start with GalNAc unless o_glycan_root is None
    base = {204.0867: 100.0, 366.1395: 60.0, 274.0921: 30.0, 292.1027: 40.0}
    galnac = rank_glycopeptide_structures('TTNSATKI', 'T1(Hex(2)HexNAc(2)NeuAc(1))', base | {126.0550: 30.0, 144.0656: 40.0, 138.0550: 10.0, 168.0656: 5.0},
                                          charge = 2, fragmentation_method = 'HCD')
    assert galnac['oxonium_ratio'][0] < 1 and not any('GlcNAc' in s[0] for s in galnac[galnac['rank'] == 1]['structures'])
    glcnac = rank_glycopeptide_structures('TTNSATKI', 'T1(Hex(2)HexNAc(2)NeuAc(1))', base | {126.0550: 5.0, 144.0656: 5.0, 138.0550: 60.0, 168.0656: 20.0},
                                          charge = 2, fragmentation_method = 'HCD')
    assert glcnac['oxonium_ratio'][0] > 2 and all('GlcNAc' in s[0] for s in glcnac[glcnac['rank'] == 1]['structures'])
    plain = rank_glycopeptide_structures('TTNSATKI', 'T1(Hex(2)HexNAc(2)NeuAc(1))', base, charge = 2, fragmentation_method = 'HCD')
    assert plain['oxonium_ratio'][0] is None and (plain['hexnac_evidence'] == 1).all()
    rooted = rank_glycopeptide_structures('TTNSATKI', 'T1(Hex(1)HexNAc(1)NeuAc(1))', base, charge = 2, fragmentation_method = 'HCD')
    every = rank_glycopeptide_structures('TTNSATKI', 'T1(Hex(1)HexNAc(1)NeuAc(1))', base, charge = 2, fragmentation_method = 'HCD', o_glycan_root = None)
    assert all(s[0].endswith('GalNAc') for s in rooted['structures']) and len(every) > len(rooted)


def test_candycrumbs_ms3_precursor():
    # MS3 of the Neu5Ac B1 ion (290.09) of Neu5Ac(a2-6)GalNAc-ol: its water loss is a fragment of that fragment, while the GalNAc-ol Y1/Z1 ions
    # and the 0,3A cross-ring of GalNAc (also 272.08) are not; MS3 of the Y1 ion keeps Z1 (its water loss), not the 2,4X/3,5A reading of 204
    g = 'Neu5Ac(a2-6)GalNAc'
    out = CandyCrumbs(g, [204.07, 222.12, 272.1], charge = -1, simplify = False, ms3_precursor = 290.11)
    assert out[204.07] is None and out[222.12] is None and out[272.1]['Domon-Costello nomenclatures'] == [
        ['B_1_Alpha', 'M_H2O']]
    out = CandyCrumbs(g, [204.07], charge = -1, simplify = False, ms3_precursor = 222.12)
    assert out[204.07]['Domon-Costello nomenclatures'] == [['Z_1_Alpha'], ['M_H2O', 'Y_1_Alpha']]
    # A precursor that is no fragment of the glycan leaves its MS3 spectrum unexplained
    assert all(v is None for v in CandyCrumbs(g, [222.12, 272.1], charge = -1, ms3_precursor = 500.0).values())
    # MS3 of the sodiated B ion Man5 (833.25): MS2 already made one cleavage, so the loss of one Man in MS3 (671.20) is a second one that keeps the metal
    out = CandyCrumbs('Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', [671.20], charge = 1, simplify = False, ms3_precursor = 833.25,
                      disable_X_cross_rings = True)
    assert ['B_3_Alpha', 'M_+Na', 'Y_3_Gamma'] in out[671.20]['Domon-Costello nomenclatures']


def test_supporting_ions():
    # The B3 ion Fuc(a1-2)Gal(b1-4)GlcNAc places the Fuc on the 6-arm Gal, as no other placement of it forms that mass, and is the peak that only this
    # structure (not its isomer with the Fuc on the core 1 Gal) explains; the Z1 ion of the 6-arm places its Gal and GlcNAc
    g, isomer = 'Fuc(a1-2)Gal(b1-4)GlcNAc(b1-6)[Gal(b1-3)]GalNAc', 'Fuc(a1-2)Gal(b1-3)[Gal(b1-4)GlcNAc(b1-6)]GalNAc'
    out = supporting_ions(g, {510.19: 30.0, 715.27: 100.0}, candidates = [isomer])
    residues = {e['name']: e for e in out['residues']}
    fuc = residues['Fuc(a1-2) on Gal(b1-4)GlcNAc']
    assert fuc['residue'] == 0 and [(s[0], s[2], s[3]) for s in fuc['support']] == [(510.19, ('B_3_Alpha',), 'Fuc(a1-2)Gal(b1-4)GlcNAc')]
    assert 'Fuc on Gal(b1-3)GalNAc' in fuc['support'][0][4] and not fuc['against']
    assert [s[2] for s in residues['GlcNAc(b1-6) on reducing-end GalNAc']['support']] == [('Z_1_Beta',)]
    # Nothing here tells where the core 1 Gal sits, so its alternatives stay open
    assert not residues['Gal(b1-3) on reducing-end GalNAc']['support'] and residues['Gal(b1-3) on reducing-end GalNAc']['open']
    assert [(c['structure'], [s[0] for s in c['support']], c['against']) for c in out['candidates']] == [(isomer, [510.19], [])]


def test_supporting_ions_bisect():
    # Harvey's D ion of A2G2 (the 6-arm with the core b-Man, 688.23) against its D-18 (670.22): the non-bisected glycan keeps D, the bisected one sheds its
    # bisecting GlcNAc with water from its own D ion (891.31), which lands on 670.22; no reading where the two stay below 5% of the base peak, in positive
    # mode, derivatized, or on a hybrid or antenna-less 6-arm
    a2g2 = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    a2g2b = 'Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Gal(b1-4)GlcNAc(b1-2)Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    plain, shed = {688.23: 40.0, 670.22: 10.0, 1638.6: 100.0}, {688.23: 4.0, 670.22: 60.0, 1841.7: 100.0}
    assert supporting_ions(a2g2, plain, charge = -1)['bisect'] == (670.22, 0.2, 'not bisected', True)
    assert supporting_ions(a2g2b, shed, charge = -1)['bisect'] == (670.22, 0.938, 'bisected', True)
    assert supporting_ions(a2g2, shed, charge = -1)['bisect'][2:] == ('bisected', False)
    assert supporting_ions(a2g2b, {688.23: 2.0, 670.22: 2.0, 1841.7: 100.0}, charge = -1)['bisect'] is None
    assert supporting_ions(a2g2b, shed, charge = 1)['bisect'] is None and supporting_ions(a2g2b, shed, charge = -1, sample_prep = 'permethylated')['bisect'] is None
    assert supporting_ions('GlcNAc(b1-2)Man(a1-3)[Man(a1-3)[Man(a1-6)]Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc', shed, charge = -1)['bisect'] is None
    assert supporting_ions('GlcNAc(b1-2)Man(a1-3)[Man(a1-6)][GlcNAc(b1-4)]Man(b1-4)GlcNAc(b1-4)GlcNAc', {323.1: 5.0, 305.1: 60.0, 1100.0: 100.0}, charge = -1)['bisect'] is None
    assert supporting_ions('GlcNAc(b1-2)Man(a1-3)[GlcNAc(b1-2)Man(a1-6)][Xyl(b1-2)]Man(b1-4)GlcNAc(b1-4)[Fuc(a1-3)]GlcNAc', {658.22: 100.0, 640.21: 10.0, 508.17: 30.0},
                           charge = -1)['bisect'] is None


def test_candycrumbs_chance_filter():
    # At a wide tolerance simplify does not pick a cross-ring with a neutral loss (a chance match); the full option list (simplify = False) and
    # chance_filter = False keep it, and at an accurate tolerance the filter is off
    assert chance_fragment(['02A_3_Alpha', 'M_H2O']) and chance_fragment(['Z_2_Alpha', 'Z_1_Beta', 'Y_1_Gamma']) and chance_fragment(['Y_2_Alpha', 'Y_3_Beta', 'M_H2O'])
    assert not any(chance_fragment(n) for n in (['Y_2_Alpha', 'Y_3_Beta'], ['24A_3_Alpha'], ['M_C2H4O2'], ['B_1_Alpha', 'M_H2O']))
    d = TEST_DICTS[1]
    on = CandyCrumbs(d['glycan_string'], [425.07], 0.4, charge = d['charge'], mass_tag = d['label_mass'])[425.07]
    assert on is None or not any(chance_fragment(n) for n in on['Domon-Costello nomenclatures'])
    for kwargs in (dict(simplify = False), dict(chance_filter = False)):
        off = CandyCrumbs(d['glycan_string'], [425.07], 0.4, charge = d['charge'], mass_tag = d['label_mass'], **kwargs)[425.07]
        assert any(normalize_annotations(n) == normalize_annotations(['02A_3_Alpha', 'M_H2O']) for n in off['Domon-Costello nomenclatures'])
    assert CandyCrumbs(d['glycan_string'], [425.0712], 0.02, charge = d['charge'], mass_tag = d['label_mass']) == \
        CandyCrumbs(d['glycan_string'], [425.0712], 0.02, charge = d['charge'], mass_tag = d['label_mass'], chance_filter = False)


def test_candycrumbs_alditol_cross_ring_alone():
    # 493.17 is the Neu5Ac-HexNAc B ion, not a fragment of the reduced GalNAc: a cross-ring of an alditol reducing end stands alone (0,4A of a
    # 6-linked branch, 919.09 in TEST_DICTS[3]), never next to another cleavage (1,5A + 1,5X, or 1,3A - C2H4O2, of Neu5Ac on GalNAc-ol)
    for g, a_ring in (('Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', '15A_2_Alpha'), ('Neu5Ac(a2-3)Gal(b1-3)GalNAc', '13A_3_Alpha')):
        out = CandyCrumbs(g, [493.17], charge = -1, simplify = False)[493.17]
        assert not out or not any(a_ring in x for x in out['Domon-Costello nomenclatures'])


@pytest.mark.parametrize('glycan', ['Gal(b1-?)GlcNAc', 'Fuc(a1-3/4)[Gal(b1-3/4)]GlcNAc(b1-3)Gal(b1-4)Glc', 'Gal(?1-?)[Fuc(a1-?)]GlcNAc(b1-6)GalNAc'])
def test_candycrumbs_ambiguous_linkage_names(glycan):
    # A child at an ambiguous (3/4) or unknown (?) position is made at every position, and a cross-ring that loses such a child though it could keep it
    # names the child's chain, so each name stands for one mass, the one get_fragment_mass gives (Lewis a/x: 0,3A of the GlcNAc keeps the Gal or the Fuc)
    nx_mono, _ = input_to_graph(glycopeptide_string_to_input(glycan))
    global_mods, special_residues = get_initial_global_mods(nx_mono, -1, disable_global_mods = True)
    frags = generate_atomic_frags(nx_mono, global_mods, special_residues, X_cross_rings, max_cleavages = 1)
    graphs = [g for gs in frags.values() for g in gs]
    masses = {}
    for mass, name in zip([m for m, gs in frags.items() for _ in gs], subgraphs_to_domon_costello(nx_mono, graphs)):
        masses.setdefault(tuple(name), set()).add(round(mass, 4))
    assert all(len(m) == 1 for m in masses.values())
    assert all(abs(get_fragment_mass(glycan, list(name)) - m.pop()) < 1e-4 for name, m in masses.items() if name[0][:1].isdigit())
    if glycan.startswith('Fuc'):
        assert {('03A_2_Alpha_Beta',), ('03A_2_Alpha_Alpha',)} <= set(masses) and ('03A_2_Alpha',) not in masses
        # a lost chain that does not run through the cross-ring's residue names no fragment of this glycan
        assert get_fragment_mass(glycan, '03A_1_Alpha_Beta') is None


@pytest.mark.parametrize('modification', ['reduced', 'unreduced', '2AA', '2AB', 'procainamide', 'PA'])
def test_candycrumbs_label_chain_ions(modification):
    # A reductively aminated reducing end gives X cross-rings of its open chain in negative mode (2AB N-glycans, GPST000651: 173.07 = 2AB + C3H2O - H+,
    # ^{0,3}X_0 - C2H5NO - H2O, in 89% of the HCD spectra); an alditol or a free reducing end does not, nor positive mode, permethylation or disable_X_cross_rings
    mass_tag = 0 if modification == 'unreduced' else calculate_adduct_mass(modification_formula_dict[modification])
    aminated = modification in ('2AA', '2AB', 'procainamide', 'PA')
    for glycan, pieces in (('Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', {'I_02X0': 'C4H7NO2', 'I_03X0-C2H5NO-H2O': 'C3H2O', 'I_04X0': 'C6H11NO4'}),
                           ('Fuc(a1-2)Gal(b1-4)Glc', {'I_02X0': 'C2H4O2', 'I_03X0-H2O': 'C3H4O2', 'I_04X0-2H2O': 'C4H4O2'})):
        expected = {name: mass_tag + calculate_adduct_mass(formula) - PROTON_MASS for name, formula in pieces.items()}
        out = CandyCrumbs(glycan, list(expected.values()), 0.003, charge = -1, mass_tag = mass_tag, simplify = False)
        found = {name for v in out.values() if v for d in v['Domon-Costello nomenclatures'] for name in d if name[2:] in CHAIN_IONS}
        assert found == (set(expected) if aminated else set())
        assert all((abs(get_fragment_mass(glycan, name, -1, mass_tag) - m) < 1e-6) if aminated else get_fragment_mass(glycan, name, -1, mass_tag) is None
                   for name, m in expected.items())
        # the residue has no N-acetyl group to lose, so Glc gives no acetamide loss
        assert glycan.endswith('GlcNAc') or get_fragment_mass(glycan, 'I_03X0-C2H5NO-H2O', -1, mass_tag) is None
        for kwargs, masses in ((dict(charge = 1), [m + 2 * PROTON_MASS for m in expected.values()]), (dict(charge = -1, disable_X_cross_rings = True), list(expected.values())),
                               (dict(charge = -1, sample_prep = 'permethylated'), list(expected.values()))):
            out = CandyCrumbs(glycan, masses, 0.003, mass_tag = mass_tag, simplify = False, **kwargs)
            assert not any(name[2:] in CHAIN_IONS for v in out.values() if v for d in v['Domon-Costello nomenclatures'] for name in d)
    if modification == '2AB':
        assert abs(get_fragment_mass('GlcNAc(b1-4)GlcNAc', 'I_03X0-C2H5NO-H2O', -1, mass_tag) - 173.0720) < 1e-3
        assert domon_costello_to_label(['I_03X0-C2H5NO-H2O']) == '^{0,3}X_{0} - C_{2}H_{5}NO - H_{2}O'


def test_candycrumbs_rfms_reporters():
    # RapiFluor-MS's urea gives the protonated isocyanate of its amine (313.1659) and that minus diethylamine (240.0768) in positive mode, by mass_tag
    # (GPST000705's HCD spectra of FA2 at [M+2H]2+); a glycan without the label, negative mode and disable_global_mods give neither
    mass_tag = calculate_adduct_mass(modification_formula_dict['RFMS'])
    masses = [313.1659, 240.0768]
    reporters = lambda **kwargs: {name for v in CandyCrumbs(IGG_G0F, masses, 0.003, simplify = False, **kwargs).values() if v
                                  for d in v['Domon-Costello nomenclatures'] for name in d if name.startswith('I_')}
    assert reporters(charge = 1, mass_tag = mass_tag) == {'I_C17H21N4O2', 'I_C13H10N3O2'}
    assert not reporters(charge = 1, mass_tag = 0.0) and not reporters(charge = 1, mass_tag = mass_tag, disable_global_mods = True)
    assert not reporters(charge = -1, mass_tag = mass_tag)
    assert all(abs(get_fragment_mass(IGG_G0F, name, 1, mass_tag) - m) < 1e-4 for name, m in zip(('I_C17H21N4O2', 'I_C13H10N3O2'), masses))
    assert domon_costello_to_label(['I_C17H21N4O2']) == 'C_{17}H_{21}N_{4}O_{2}^{+}'


def test_candycrumbs_phosphorylcholine_loss():
    # A phosphorylcholine loses trimethylamine, the 59 Da loss that names a PC glycan and the most intense fragment of their negative-mode MALDI-TOF/TOF
    # spectra; a glycan without a PC loses nothing of the kind, and neither does disable_global_mods
    mass_tag = calculate_adduct_mass(modification_formula_dict['2AA'])
    pc, plain = 'Man6PCho(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', 'Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'
    names = lambda glycan, mass, **kwargs: {name for v in CandyCrumbs(glycan, [mass], 0.01, charge = -1, mass_tag = mass_tag, simplify = False, **kwargs).values() if v
                                            for d in v['Domon-Costello nomenclatures'] for name in d}
    assert names(pc, 1136.3552) == {'M_NMe3'}
    assert not names(pc, 1136.3552, disable_global_mods = True)
    assert not names(plain, 971.2997)
    # a composition is held to the same: it, and each of its pieces, loses trimethylamine only with a PC
    composed = lambda comp, mass: CandyCrumbs(comp, [mass], 0.01, charge = -1, simplify = False)[mass]
    assert composed({'Hex': 3, 'HexNAc': 2, 'PCho': 1}, 1017.3181)['Domon-Costello nomenclatures'] == [['M Hex(3)/HexNAc(2)/PCho(1)', 'M_NMe3']]
    assert composed({'Hex': 3, 'HexNAc': 2, 'PCho': 1}, 264.0249) is None and composed('Hex5HexNAc2', 1176.3683) is None
    # (nor does its diester lose HPO3, as a phosphate does)
    assert not names(pc, 1115.4624) and names(pc.replace('PCho', 'P'), 1030.3733) == {'M_PO4'}
    assert abs(get_fragment_mass(pc, 'M_NMe3', -1, mass_tag) - 1136.3552) < 1e-3
    assert domon_costello_to_label(['M_NMe3']) == 'M - NMe_{3}'
    # in positive mode it leaves as protonated phosphocholine and choline
    for name, mass in (('I_C5H15NO4P', 184.0733), ('I_C5H14NO', 104.1070)):
        ions = lambda glycan, **kwargs: {n for v in CandyCrumbs(glycan, [mass], 0.003, charge = 1, simplify = False, **kwargs).values() if v
                                         for d in v['Domon-Costello nomenclatures'] for n in d if n.startswith('I_')}
        assert ions(pc) == {name} and not ions(plain) and not ions(pc, disable_global_mods = True)
        assert abs(get_fragment_mass(pc, name, 1, 0) - mass) < 1e-3


# Settings that take generate_atomic_frags through its paths: cross-rings, global modifications (metal cation pairs, hydrogen shifts, CO2/SO4 of acidic
# residues), derivatization, mass tags (alditol, free reducing end, 2AB), multiply charged fragments, and positive mode's reducing-end A cross-rings
PRECHECK_CASES = [dict(glycan = 'Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', charge = -1, max_cleavages = 3),
                  dict(glycan = IGG_G0F, charge = -2, max_cleavages = 2, mass_tag = 0.0),
                  dict(glycan = 'Fuc(a1-2)Gal(b1-4)GlcNAc(b1-3)Gal(b1-4)Glc', charge = 1, max_cleavages = 3, sample_prep = 'permethylated'),
                  dict(glycan = 'Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc', charge = -2, max_cleavages = 2, x_rings = False,
                       mass_tag = calculate_adduct_mass(modification_formula_dict['2AB'])),
                  dict(glycan = 'GlcNS6S(a1-4)IdoA2S(a1-4)GlcNS', charge = -2, max_cleavages = 3),
                  dict(glycan = 'Neu5Ac(a2-3)Gal(b1-4)Glc', charge = 2, max_cleavages = 2, mass_tag = 0.0, max_global_mods = 2),
                  dict(glycan = 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', charge = -1, max_cleavages = 2, sample_prep = 'peracetylated', hydrogen_shifts = True)]


@pytest.mark.parametrize('case', PRECHECK_CASES)
def test_candycrumbs_precheck_matches_full_calculation(case):
    # generate_atomic_frags only makes the fragments near a wanted mass (all node sets checked at once in arrays, then the exact masses of the combinations
    # found), names them per terminal option and builds a fragment's graph only when asked: they have to be the fragments of the full calculation of every
    # fragment that are within the tolerance, with the names of their graphs
    glycan, charge, sample_prep, mass_tag = case['glycan'], case['charge'], case.get('sample_prep', 'underivatized'), case.get('mass_tag')
    nx_mono, _ = input_to_graph(glycopeptide_string_to_input(glycan))
    global_mods, special_residues = get_initial_global_mods(nx_mono, charge, max_global_mods = case.get('max_global_mods', 1), sample_prep = sample_prep,
                                                            hydrogen_shifts = case.get('hydrogen_shifts', False))
    x_rings = X_cross_rings if case.get('x_rings', True) else []
    kwargs = dict(max_cleavages = case['max_cleavages'], mass_tag = mass_tag, charge = charge, sample_prep = sample_prep,
                  disable_A_cross_rings = ('non_reducing' if mass_tag == 0 else True) if charge > 0 else False)
    full = generate_atomic_frags(nx_mono, global_mods, special_residues, x_rings, fragment_masses = [], **kwargs)
    rng = random.Random(0)
    masses = sorted(rng.uniform(150, max(full)) for _ in range(60))
    found = generate_atomic_frags(nx_mono, global_mods, special_residues, x_rings, fragment_masses = masses, threshold = 0.3, **kwargs)
    wanted, chain_rank = extend_masses(masses, charge), list(rank_chains(nx_mono))

    def named(fragments):
        # fragments by mass (rounded to 5 decimals) and name, without those this close to the tolerance's edge, which rounding can put on the other side
        return Counter((m, tuple(name)) for m, frags in fragments.items() if abs(np.abs(wanted - m).min() - 0.3) > 1e-4
                       for name in subgraphs_to_domon_costello(nx_mono, frags, chain_rank = chain_rank))
    assert found and named(found) == named({m: frags for m, frags in full.items() if np.abs(wanted - m).min() < 0.3})
    fragments = [f for frags in found.values() for f in frags]
    assert subgraphs_to_domon_costello(nx_mono, fragments, chain_rank = chain_rank) == subgraphs_to_domon_costello(nx_mono, [f.graph for f in fragments],
                                                                                                               chain_rank = chain_rank)


# Glycopeptides through the same precheck: an N-glycan on a short peptide at z = 3 with two global modifications, a sialylated core 2 with X cross-rings,
# and two O-glycans (node sets holding both reducing ends take the full calculation)
GLYCOPEPTIDE_PRECHECK_CASES = [dict(glycopeptide = f'EEQYN*{IGG_G0F}*STYR', charge = 3, max_cleavages = 2, max_global_mods = 2),
                               dict(glycopeptide = 'AVAVT*Neu5Ac(a2-3)Gal(b1-3)[Neu5Ac(a2-3)Gal(b1-4)GlcNAc(b1-6)]GalNAc*LQSH', charge = 3, max_cleavages = 2, x_rings = True),
                               dict(glycopeptide = 'T*Gal(b1-3)GalNAc*TPPT*Neu5Ac(a2-3)Gal(b1-3)GalNAc*TATPIR', charge = 2, max_cleavages = 3)]


@pytest.mark.parametrize('case', GLYCOPEPTIDE_PRECHECK_CASES)
def test_candycrumbs_glycopeptide_precheck(case):
    # as test_candycrumbs_precheck_matches_full_calculation for glycopeptides, whose node sets have two roots (the full calculation takes the C-terminal
    # residue of the peptide part) and gain the water of the peptide's termini once, also with the ppm tolerance CandyCrumbs uses for them; and the names
    # of the peptide and glycan parts and the charge cap read off a Fragment are those of its graph
    input_dict = glycopeptide_string_to_input(case['glycopeptide'])
    nx_mono, pep_gr = input_to_graph(input_dict)
    charge = case['charge']
    global_mods, special_residues = get_initial_global_mods(nx_mono, charge, max_global_mods = case.get('max_global_mods', 1))
    x_rings = X_cross_rings if case.get('x_rings') else []
    kwargs = dict(max_cleavages = case['max_cleavages'], charge = charge, disable_A_cross_rings = True)
    full = generate_atomic_frags(nx_mono, global_mods, special_residues, x_rings, fragment_masses = [], **kwargs)
    rng = random.Random(0)
    masses = sorted([rng.choice(sorted(full)) * (1 + rng.gauss(0, 3e-6)) for _ in range(60)] + [rng.uniform(150, max(full)) for _ in range(60)])
    wanted = extend_masses(masses, charge)
    chain_rank = {}
    for prefix in sorted({x.split('-')[0] for x in nx_mono} - {'0'}, key = int):
        glyc = [x for x in nx_mono if x.split('-')[0] == prefix]
        chain_rank[prefix] = [(rank, [f'{prefix}-{n}' for n in chain]) for rank, chain in
                              rank_chains(relabel_graph(nx_mono.subgraph(glyc), {x: int(x.split('-')[1]) for x in glyc}))]
    for threshold_ppm in (None, 10):
        found = generate_atomic_frags(nx_mono, global_mods, special_residues, x_rings, fragment_masses = masses, threshold = 0.02, threshold_ppm = threshold_ppm,
                                      **kwargs)

        def described(fragments):
            # fragments within the tolerance by mass and what they are, without those this close to its edge, which rounding can put on the other side
            out = Counter()
            for m, frags in fragments.items():
                d = np.abs(wanted - m).min()
                limit = 0.02 if threshold_ppm is None else min(0.02, m * threshold_ppm / 1e6)
                if d < limit and abs(d - limit) > 1e-4:
                    out.update((m, tuple(f.nodes), tuple(f.terminals), tuple(f.mono_mods), tuple(tuple(a.items()) for a in f.atom_mods), f.global_mod) for f in frags)
            return out

        assert found and described(found) == described(full)
        fragments = [f for frags in found.values() for f in frags]
        assert [peptide_to_RF_nomenclature(pep_gr, f) for f in fragments] == [peptide_to_RF_nomenclature(pep_gr, f.graph) for f in fragments]
        assert get_glycan_cleavages(nx_mono, fragments, input_dict['glycosites'], chain_rank) == get_glycan_cleavages(nx_mono, [f.graph for f in fragments],
                                                                                                                    input_dict['glycosites'], chain_rank)
        assert [max_fragment_charge(f, peptide = True) for f in fragments] == [max_fragment_charge(f.graph, peptide = True) for f in fragments]


def test_candycrumbs_speed(request):
    # CandyCrumbs as the app annotates a spectrum (simplify, three cleavages, cross-rings and global modifications), as the pipeline scores a candidate
    # (two cleavages, neither) and supporting_ions, over the reference spectra and a 150-peak N-glycan spectrum, timed against the fastest run on this
    # machine (pytest's cache, which --cache-clear resets): printed like the scores, failing only beyond 4x, as test workers share the cores and what ran
    # before in the process moves these by up to 2x (after rank_glycopeptide_structures, which loads glycowork's df_glycan, numpy allocates slower)
    rng = random.Random(0)
    spectra = [(d['glycan_string'], d['masses'], d['charge'], d['label_mass']) for d in TEST_DICTS[:6]]
    spectra.append((IGG_G0F, sorted(round(rng.uniform(150, 1800), 2) for _ in range(150)), -2, 2.0156))
    runs = {'app': lambda g, masses, charge, mass_tag: CandyCrumbs(g, masses, mass_threshold = 0.5, charge = charge, mass_tag = mass_tag),
            'pipeline': lambda g, masses, charge, mass_tag: CandyCrumbs(g, masses, mass_threshold = 0.5, charge = charge, mass_tag = mass_tag, max_cleavages = 2,
                                                                        disable_X_cross_rings = True, disable_global_mods = True, simplify = False),
            'supporting_ions': lambda g, masses, charge, mass_tag: supporting_ions(g, {m: 100.0 - i for i, m in enumerate(masses)}, charge = charge,
                                                                                    mass_tag = mass_tag)}
    cache = getattr(request.config, 'cache', None)
    for name, run in runs.items():
        # after a run that sets up what is kept across calls (vocabulary, node sets, fragment options), as in a session, three timed ones with the peaks
        # shifted, so that no result kept for the same peaks (supporting_ions) is reused
        times = []
        for shift in (0.0, 0.001, 0.002, 0.003):
            start = time.perf_counter()
            for glycan, masses, charge, mass_tag in spectra:
                run(glycan, [m + shift for m in masses], charge, mass_tag)
            times.append(time.perf_counter() - start)
        times = times[1:]
        best = cache.get(f'candycrumbs/speed/{name}', None) if cache else None
        print(f"CandyCrumbs speed, {name}: {min(times) * 1000:.0f} ms" + (f", fastest on this machine {best * 1000:.0f} ms" if best else ''))
        if cache and (best is None or min(times) < best):
            cache.set(f'candycrumbs/speed/{name}', min(times))
        assert best is None or min(times) < 4 * best, f"CandyCrumbs ({name}) is {min(times) / best:.1f}x slower than this machine's fastest run"


def test_n_terminal_modification():
    # An over-alkylated peptide's carbamidomethylated N-terminus rides on every N-terminal ion and on no C-terminal one; a mass works as a name does, and a glycan without a peptide has no N-terminus
    from candycrunch.analysis import AA_masses, WATER_MASS, peptide_modification_mass
    from glycowork.motif.tokenization import PROTON_MASS
    seq, cam = 'VQPFNVTQGK', peptide_modification_mass('Carbamidomethyl')
    b3, y3 = sum(AA_masses[x] for x in seq[:3]) + PROTON_MASS, sum(AA_masses[x] for x in seq[-3:]) + WATER_MASS + PROTON_MASS
    plain = CandyCrumbs('VQPFN*H3N4F1*VTQGK', [b3, b3 + cam, y3], None, charge = 2, mass_threshold_ppm = 10, fragmentation_method = 'HCD')
    modified = CandyCrumbs('VQPFN*H3N4F1*VTQGK', [b3, b3 + cam, y3], None, charge = 2, mass_threshold_ppm = 10, fragmentation_method = 'HCD', n_term_modification = 'Carbamidomethyl')
    assert plain[b3] and not plain[b3 + cam] and not modified[b3] and modified[b3 + cam]['Domon-Costello nomenclatures'][0][0] == ['b_3']
    assert plain[y3]['Domon-Costello nomenclatures'][0] == modified[y3]['Domon-Costello nomenclatures'][0]
    acetyl = CandyCrumbs('VQPFN*H3N4F1*VTQGK', [b3 + 42.010565], None, charge = 2, mass_threshold_ppm = 10, fragmentation_method = 'HCD', n_term_modification = 42.010565)
    assert acetyl[b3 + 42.010565]['Domon-Costello nomenclatures'][0][0] == ['b_3']
    with pytest.raises(ValueError):
        CandyCrumbs('Gal(b1-4)GlcNAc', [204.08], None, charge = 1, n_term_modification = 'Carbamidomethyl')
    with pytest.raises(ValueError):
        CandyCrumbs('VQPFN*H3N4F1*VTQGK', [b3], None, charge = 2, n_term_modification = 'Pepsinated')


def test_glycopeptide_strings():
    # An unfinished glycopeptide says so, a glycan without its closing asterisk sits on the peptide's sequon, and a derivatization reaches structures and compositions
    for text in ('NGT*', '*Hex5HexNAc2', '*Hex5HexNAc2*NGT', '**'):
        with pytest.raises(ValueError, match = 'no complete glycopeptide'):
            CandyCrumbs(text, [366.14], 0.5, charge = 1)
    ester = 671.25054
    for glycan in ('H5N4A2', 'Neu5Ac(a2-6)Gal(b1-4)GlcNAc(b1-2)Man(a1-3)[Man(a1-6)]Man(b1-4)GlcNAc(b1-4)GlcNAc'):
        placed, still_open, given = [CandyCrumbs(x, [ester], None, charge = 2, mass_threshold_ppm = 10, sialic_derivatization = ('methyl ester',) * 2) for x in
                                     (f'KN*{glycan}*GT', f'KNGT*{glycan}', {'peptide': 'KNGT', 'glycans': [glycan], 'glycosites': [1]})]
        assert placed[ester] and placed == still_open == given


def test_candycrumbs_nitrophenylhydrazide():
    # 3-Nitrophenylhydrazine and EDC make a hydrazide of every sialic acid ('3-NPH'): its B ion, the Y ion that keeps it, and the precursor carry the +135.0433,
    # the neutral branch and the reducing-end Y ion do not; a sialic acid methyl ester has no carboxyl left for it
    peaks = [204.091, 409.138, 415.148, 427.149, 618.226, 841.286, 1044.364]
    out = CandyCrumbs('GlcNAc(b1-3)[Neu5Ac(a2-6)]GalNAc', peaks, 0.02, charge = 1, mass_tag = 193.0487, sialic_derivatization = '3-NPH')
    assert {k: v['Domon-Costello nomenclatures'][0] for k, v in out.items()} == {
        204.091: ['B_1_Beta'], 409.138: ['B_1_Alpha', 'M_H2O'], 415.148: ['Y_1_Alpha', 'Y_1_Beta'], 427.149: ['B_1_Alpha'], 618.226: ['Y_1_Alpha'], 841.286: ['Y_1_Beta'],
        1044.364: ['M']}
    assert out[427.149]['Theoretical fragment masses'][0] == pytest.approx(292.10268 + 135.04326, abs = 1e-4)
    assert out[1044.364]['Theoretical fragment masses'][0] == pytest.approx(glycan_to_mass('GlcNAc(b1-3)[Neu5Ac(a2-6)]GalNAc', sialic_derivatization = '3-NPH') + 193.0487 + PROTON_MASS, abs = 1e-4)
    ester = CandyCrumbs('Neu1Me5Ac(a2-6)GalNAc', [306.118, 415.148], 0.02, charge = 1, mass_tag = 193.0487, sialic_derivatization = '3-NPH')
    assert ester[306.118]['Domon-Costello nomenclatures'][0] == ['B_1_Alpha'] and ester[415.148]['Domon-Costello nomenclatures'][0] == ['Y_1_Alpha']


def test_substituents_without_smiles():
    # A sulfate on the amine is an N-sulfate however it is written, and a residue glycowork writes no SMILES of keeps its mass from its composition
    from glycowork.motif.tokenization import PROTON_MASS, glycan_to_mass
    for plain, numbered in (('GlcNS(b1-4)Glc', 'GlcN2S(b1-4)Glc'), ('GlcNS6S(b1-4)Glc', 'GlcN2S6S(b1-4)Glc')):
        b1 = glycan_to_mass(plain, sample_prep = 'permethylated') - glycan_to_mass('Glc', sample_prep = 'permethylated') + PROTON_MASS + 14.01565
        hits = [CandyCrumbs(g, [b1], 0.01, max_cleavages = 1, charge = 1, sample_prep = 'permethylated', mass_tag = 0.0, simplify = False)[b1] for g in (plain, numbered)]
        assert hits[0] and ['B_1_Alpha'] in hits[0]['Domon-Costello nomenclatures'] and hits[0]['Theoretical fragment masses'] == hits[1]['Theoretical fragment masses']
    b1 = glycan_to_mass('Fru6P(b2-1)Glc') - glycan_to_mass('Glc') + PROTON_MASS
    assert CandyCrumbs('Fru6P(b2-1)Glc', [b1], 0.01, max_cleavages = 1, charge = 1, mass_tag = 0.0)[b1]['Domon-Costello nomenclatures'][0] == ['B_1_Alpha']


def test_dimethyl_labels():
    # The Lys of stable-isotope dimethyl labeling as tokens: their masses, their glycowork names, a named label parsed to its token, the label on every fragment holding its
    # Lys, and an N-terminal label on the b and c ions a site ranking reads
    from candycrunch.analysis import (AA_masses, BASIC_RESIDUES, CandyCrumbs, MODIFICATION_TOKENS, WATER_MASS, backbone_ions, build_glycopeptide_input, fragment_residue_mass,
                                      peptide_modification_mass, peptide_to_glycowork, rank_glycopeptide_sites)
    from glycowork.motif.tokenization import PROTON_MASS, PEPTIDE_MODIFICATIONS, composition_to_mass
    light = {token: AA_masses[token] - AA_masses['K'] for token in 'bouzeh'}
    assert [round(light[t], 6) for t in 'bouzeh'] == [28.0313, 32.056407, 34.063117, 36.07567, 56.0626, 60.076021]
    assert MODIFICATION_TOKENS['Diethyl']['K'] == 'e' and MODIFICATION_TOKENS['Diethyl:13C(4)']['K'] == 'h' and peptide_to_glycowork('SAPh') == 'SAPK[Diethyl:13C(4)]'
    # by its name where glycowork has it, else by its mass (glycowork 1.12.0)
    assert peptide_to_glycowork('SAPo') == ('SAPK[Dimethyl:2H(4)]' if 'Dimethyl:2H(4)' in PEPTIDE_MODIFICATIONS else 'SAPK[+32.056407]') and MODIFICATION_TOKENS['Dimethyl:2H(4)']['K'] == 'o'
    assert build_glycopeptide_input('VTGGIFSVTK', 'S7(HexNAc(1));K10(Dimethyl:2H(4))')['peptide'] == 'VTGGIFSVTo'
    assert build_glycopeptide_input('VTGGIFSVTK', 'K10(TMT6plex)')['peptide'] == 'VTGGIFSVTk'
    assert build_glycopeptide_input('VTGGIFSVTK', 'K10(TMTpro)')['peptide'] == 'VTGGIFSVTg' and peptide_to_glycowork('SAPg') == 'SAPK[TMTpro]'
    assert abs(AA_masses['g'] - AA_masses['K'] - 304.207146) < 1e-5
    assert [round(AA_masses[t] - AA_masses['C'], 6) for t in 'dv'] == [45.987721, 71.037114] and MODIFICATION_TOKENS['Methylthio']['C'] == 'd'
    assert build_glycopeptide_input('NCSK', 'C2(Propionamide)')['peptide'] == 'NvSK' and peptide_to_glycowork('NdSK') == 'NC[Methylthio]SK'
    assert round(AA_masses['J'] - AA_masses['c'], 6) == 0.984016 and MODIFICATION_TOKENS['Carboxymethyl']['C'] == 'J'
    assert [round(AA_masses[t] - AA_masses[t.upper()], 6) for t in 'st'] == [79.966332, 79.966332] and MODIFICATION_TOKENS['Phospho'] == {'S': 's', 'T': 't'}
    assert build_glycopeptide_input('NSSK', 'S2(Phospho)')['peptide'] == 'NsSK' and peptide_to_glycowork('NsSK') == 'NS[Phospho]SK'
    assert build_glycopeptide_input('NCSK', 'C2(Carboxymethyl)')['peptide'] == 'NJSK' and peptide_to_glycowork('NJSK') == 'NC[Carboxymethyl]SK'
    assert round(AA_masses['O'] - AA_masses['M'], 6) == 43.005814 == round(fragment_residue_mass('O') - AA_masses['M'], 6) and MODIFICATION_TOKENS['Carbamyl'] == {'K': 'r', 'M': 'O'}
    assert build_glycopeptide_input('WQMNFTVR', 'M3(Carbamyl);N4(HexNAc(3)Hex(3))')['peptide'] == 'WQONFTVR' and peptide_to_glycowork('WQONFTVR') == 'WQM[Carbamyl]NFTVR'
    assert all(round(AA_masses[k] - AA_masses[r], 6) == 57.021464 == round(fragment_residue_mass(k) - AA_masses[r], 6) for k, r in ('BK', 'ZH'))
    assert MODIFICATION_TOKENS['Carbamidomethyl'] == {'C': 'c', 'M': 'x', 'K': 'B', 'H': 'Z'} and {'B', 'Z', 'X'} <= BASIC_RESIDUES
    assert round(AA_masses['X'] - AA_masses['K'], 6) == 114.042928 == round(fragment_residue_mass('X') - AA_masses['K'], 6) and peptide_to_glycowork('NVSX') == 'NVSK[Dicarbamidomethyl]'
    assert build_glycopeptide_input('LHNVSK', 'N3(HexNAc(2)Hex(5));K6(Dicarbamidomethyl)')['peptide'] == 'LHNVSX'
    # a Met cleaved behind: its homoserine lactone weighs what a carbamidomethylated Met keeps in fragments, homoserine a water more
    assert abs(AA_masses['l'] - fragment_residue_mass('x')) < 1e-5 and abs(AA_masses['i'] - AA_masses['l'] - WATER_MASS) < 1e-5 and abs(AA_masses['i'] - AA_masses['T']) < 1e-5
    assert build_glycopeptide_input('GNASM', 'N2(HexNAc(2)Hex(5));M5(Met->Hsl)')['peptide'] == 'GNASl' and peptide_to_glycowork('GNASi') == 'GNASM[Met->Hse]'
    assert all(abs(composition_to_mass({'HexNAc': 1}, peptide = peptide_to_glycowork('GNAS' + t)) - composition_to_mass({'HexNAc': 1}, peptide = 'GNASM') - AA_masses[t] + AA_masses['M']) < 1e-5 for t in 'li')
    y2 = AA_masses['S'] + AA_masses['l'] + WATER_MASS + PROTON_MASS
    assert CandyCrumbs('G*N1*ASl', [y2], None, charge = 2, mass_threshold_ppm = 10, fragmentation_method = 'HCD')[y2]['Domon-Costello nomenclatures'][0][0] == ['y_2']
    assert build_glycopeptide_input('LHNVSK', 'H2(Carbamidomethyl);N3(HexNAc(2)Hex(5))')['peptide'] == 'LZNVSK' and peptide_to_glycowork('LZNVSB') == 'LH[Carbamidomethyl]NVSK[Carbamidomethyl]'
    from candycrunch.analysis import infer_glycosites
    assert all(infer_glycosites(p, 'N') == [0] for p in ('NAdK', 'NAvK', 'NAcK', 'NACK', 'NAJK', 'NAsK', 'NAtK')) and infer_glycosites('AsAtK', 'O') == []
    assert build_glycopeptide_input('NGWK', 'W3(Dioxidation)')['peptide'] == 'NGfK' and peptide_to_glycowork('NGf') == 'NGW[Dioxidation]' and abs(AA_masses['f'] - AA_masses['W'] - 31.98983) < 1e-5
    assert abs(composition_to_mass({'HexNAc': 1}, peptide = peptide_to_glycowork('VTGGIFSVTo')) - composition_to_mass({'HexNAc': 1}, peptide = 'VTGGIFSVTK') - light['o']) < 1e-6
    # every y ion holds the C-terminal Lys and its label, and with a labeled N-terminus every b ion holds that label
    seq, nterm = 'VTGGIFSVTo', peptide_modification_mass('Dimethyl:2H(4)')
    y3 = sum(AA_masses[x] for x in seq[-3:]) + WATER_MASS + PROTON_MASS
    b3 = sum(AA_masses[x] for x in seq[:3]) + nterm + PROTON_MASS
    out = CandyCrumbs('VTGGIFS*N1*VTo', [y3, b3, b3 - nterm], None, charge = 2, mass_threshold_ppm = 10, fragmentation_method = 'HCD', n_term_modification = 'Dimethyl:2H(4)')
    assert out[y3]['Domon-Costello nomenclatures'][0][0] == ['y_3'] and out[b3]['Domon-Costello nomenclatures'][0][0] == ['b_3'] and not out[b3 - nterm]
    # a HexNAc on Ser7, read from c ions that carry the N-terminal label: placed right with it, and the unlabeled ladder matches nothing
    ladder = backbone_ions([fragment_residue_mass(r) for r in seq], n_term = nterm)
    glcnac = composition_to_mass({'HexNAc': 1}) - WATER_MASS
    spectrum = {float(ladder['c'][k] + PROTON_MASS + (glcnac if k >= 6 else 0.0)): 100.0 for k in range(2, 9)}
    with_label = rank_glycopeptide_sites(seq, ['N1'], spectrum, charge = 2, fragmentation_method = 'ETD', glycan_class = 'O', n_term_modification = 'Dimethyl:2H(4)')
    without = rank_glycopeptide_sites(seq, ['N1'], spectrum, charge = 2, fragmentation_method = 'ETD', glycan_class = 'O')
    assert list(with_label['glycosites'].iloc[0]) == [6] and with_label.attrs['localization'] == 'localized' and without['site_ions'].max() == 0


def test_n_terminal_cyclization():
    # an N-terminal Gln cyclized to pyro-Glu and an N-terminal carbamidomethyl Cys to pyro-carbamidomethyl Cys, each less NH3: their tokens' masses, their glycowork names,
    # and a spectrum's b ions read with the loss while its y ions stay the plain peptide's
    from candycrunch.analysis import AA_masses, CandyCrumbs, MODIFICATION_TOKENS, WATER_MASS, peptide_to_glycowork
    from glycowork.motif.tokenization import PROTON_MASS, PEPTIDE_MODIFICATIONS, calculate_adduct_mass
    assert MODIFICATION_TOKENS['Gln->pyro-Glu']['Q'] == 'p' and MODIFICATION_TOKENS['Pyro-carbamidomethyl']['C'] == 'a'
    assert abs(AA_masses['Q'] - AA_masses['p'] - calculate_adduct_mass('NH3')) < 1e-9 and abs(AA_masses['c'] - AA_masses['a'] - calculate_adduct_mass('NH3')) < 1e-9
    assert peptide_to_glycowork('pQQHLFGSNVTDcSGNFcLFR').startswith('Q[Gln->pyro-Glu]QQ')
    assert peptide_to_glycowork('aGLVPVLAENYNK') == ('C[Pyro-carbamidomethyl]' if 'Pyro-carbamidomethyl' in PEPTIDE_MODIFICATIONS else 'C[+39.994915]') + 'GLVPVLAENYNK'
    seq = 'aGLVPVLAENYNK'
    b3 = sum(AA_masses[r] for r in seq[:3]) + PROTON_MASS
    y2 = sum(AA_masses[r] for r in seq[-2:]) + WATER_MASS + PROTON_MASS
    out = CandyCrumbs('aGLVPVLAEN*N1*YNK', [b3, y2, b3 + calculate_adduct_mass('NH3')], None, charge = 2, mass_threshold_ppm = 10, fragmentation_method = 'HCD')
    assert out[b3]['Domon-Costello nomenclatures'][0][0] == ['b_3'] and out[y2]['Domon-Costello nomenclatures'][0][0] == ['y_2']
    assert not out[b3 + calculate_adduct_mass('NH3')]


def test_glycan_on_peptide_fragments():
    # The compact fragments of a glycan on a peptide are those of _build_composition_fragments: every label, in order, and its mass
    from candycrunch.analysis import _build_composition_fragments, _glycan_on_peptide
    for composition in [{'Hex': 5, 'HexNAc': 4, 'Neu5Ac': 2, 'dHex': 1}, {'Hex': 6, 'HexNAc': 2, 'P': 1}, {'HexNAc': 1}, {'Hex': 2}]:
        for n_site in (True, False):
            frags = _build_composition_fragments(composition, 0, 'underivatized', False)
            total, states, only = _glycan_on_peptide(tuple(sorted(composition.items())), 'underivatized', False, n_site)
            assert total == pytest.approx(next(m for m, _, nc in frags if nc == 0))
            on_peptide = [(m, label) for m, label, nc in frags if nc and (label[0] in 'YZ' or (n_site and 'X ' in label)) and (not n_site or 'HexNAc' in label)]
            glycan_only = [(m, label) for m, label, nc in frags if nc and (label[0] in 'BC' or 'A ' in label)]
            for pieces, expected in ((states, on_peptide), (only, glycan_only)):
                assert [pieces.label(k) for k in range(len(pieces.masses()))] == [label for _, label in expected]
                assert pieces.masses().tolist() == pytest.approx([m for m, _ in expected])
            assert [states.label(k) for k in states.find_single('HexNAc')] == [label for _, label in on_peptide if label == 'Y HexNAc(1)']


def test_monosaccharide_names_stay_glycans():
    # The residue tokens spell some monosaccharides (Fuc: Phe, a dimethyl Lys, a carbamidomethyl Cys), which stay glycans; peptides of those tokens stay peptides
    for name in ['Fuc', 'Ko', 'Suc', 'FucNAc', 'Man']:
        assert glycopeptide_string_to_input(name)['glycans'] == [name]
    for peptide in ['AVAVTLQSHc', 'VTGGIFSVTo', 'Kbu']:
        assert glycopeptide_string_to_input(peptide)['peptide'] == peptide


def test_phospho_w_ions():
    # the w ion of phospho-Ser has lost the phosphate with the Ogamma, that of phospho-Thr only the methyl
    for token, lost in (('s', 'H2PO4'), ('t', 'CH3')):
        w1 = round(mass.fast_mass(token.upper(), ion_type = 'z-dot', charge = 1) + calculate_adduct_mass('HPO3') - calculate_adduct_mass(lost), 6)
        hits = CandyCrumbs({'peptide': f'TSAA{token}', 'glycans': [{'HexNAc': 1}], 'glycosites': [0]}, [w1], charge = 2,
                           fragmentation_method = 'EThcD', disable_global_mods = True)
        assert hits[w1] is not None and 'w_1' in str(hits[w1]['Domon-Costello nomenclatures'])


def test_reporter_intensities():
    # every reporter ion weighs its formula less an electron, with 13C and 15N in place of 12C and 14N
    from candycrunch.analysis import REPORTER_IONS, reporter_intensities
    heavy = {'iTRAQ8plex': ('C6H13N2', [(0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (6, 2)]), 'TMTpro': ('C8H16N', [(c, n) for c in range(9) for n in (0, 1)])}
    electron = calculate_adduct_mass('H') - PROTON_MASS
    for label, (formula, isotopes) in heavy.items():
        expected = [calculate_adduct_mass(formula) - electron + c * 1.0033548 + n * 0.9970349 for c, n in isotopes]
        assert REPORTER_IONS[label] == pytest.approx(sorted(expected), abs = 3e-6)
    assert REPORTER_IONS['iTRAQ4plex'] == REPORTER_IONS['iTRAQ8plex'][1:5] and REPORTER_IONS['TMT6plex'] == REPORTER_IONS['TMTpro'][:11]
    # peaks in any order; the N and C isotopologues of a nominal mass stay apart, and a channel without a peak is 0
    peaks = {500.2: 9.0, 127.131081: 3.0, 126.127726: 1.0, 127.124761: 2.0}
    assert reporter_intensities(peaks, channels = 4).tolist() == [1.0, 2.0, 3.0, 0.0] and not reporter_intensities({500.2: 9.0}).any()


def test_w_side_chain_loss_tryptophan():
    # Cbeta-Cgamma homolysis of a Trp z. ion loses the indolyl radical (C8H6N, 116.050024 Da), leaving the same dehydroalanine backbone as other non-beta-branched residues
    from candycrunch.analysis import W_SIDE_CHAIN_LOSSES
    expected_loss = calculate_adduct_mass('C8H6N')
    assert abs(W_SIDE_CHAIN_LOSSES['W'] - expected_loss) < 1e-5
    w1_exact = round(mass.fast_mass('W', ion_type = 'z-dot', charge = 1) - mass.calculate_mass(formula = 'C8H6N'), 6)
    hits = CandyCrumbs({'peptide': 'TSAAW', 'glycans': [{'HexNAc': 1}], 'glycosites': [0]}, [w1_exact], charge = 2,
                       fragmentation_method = 'EThcD', disable_global_mods = True)
    assert hits[w1_exact] is not None
    assert hits[w1_exact]['Domon-Costello nomenclatures'][0] == [['w_1'], ['loss of glycan 1']]
