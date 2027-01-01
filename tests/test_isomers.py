"""Isomers of small O-glycans told apart by their separating ions (candycrunch/isomers.py)"""
from glycowork.motif.tokenization import glycan_to_composition, glycan_to_mass

from candycrunch.isomers import ISOMER_IONS, VETO_ONLY, isomer_by_ions


def reference_spectrum(composition, glycan):
    return {ion * 1.00045: share for ion, share in ISOMER_IONS[composition][0][glycan].items()}


def test_references_recognize_themselves():
    for composition, (profiles, pairs) in ISOMER_IONS.items():
        for glycan in profiles:
            comp = glycan_to_composition(glycan)
            assert ''.join(f'{k}{v}' for k, v in sorted(comp.items())) == composition
            peaks, precursor = reference_spectrum(composition, glycan), glycan_to_mass(glycan) + 2.016 - 1.007
            # a reference stays what it is, and is found from each isomer it has separating ions against, unless another isomer's ions fit it too
            assert isomer_by_ions(glycan, list(profiles), comp, peaks, precursor) == glycan
            for a, b in pairs:
                if glycan in (a, b):
                    assert isomer_by_ions(b if glycan == a else a, [glycan], comp, peaks, precursor) in (a, b)


def test_sialyl_t_linkage():
    core1, sialyl_t = 'Gal(b1-3)[Neu5Ac(a2-6)]GalNAc', 'Neu5Ac(a2-3)Gal(b1-3)GalNAc'
    comp, key = glycan_to_composition(sialyl_t), 'Hex1HexNAc1Neu5Ac1'
    peaks = reference_spectrum(key, sialyl_t)
    assert isomer_by_ions(core1, [core1, sialyl_t], comp, peaks, 675.25) == sialyl_t
    # only candidates are named, a structure without references stays, and so does everything without fragments
    assert isomer_by_ions(core1, [core1], comp, peaks, 675.25) == core1
    assert isomer_by_ions('Neu5Ac(a2-6)Gal(b1-3)GalNAc', [sialyl_t], comp, peaks, 675.25) == 'Neu5Ac(a2-6)Gal(b1-3)GalNAc'
    assert isomer_by_ions(core1, [sialyl_t], comp, {675.25: 1.0}, 675.25) == core1
    # a mixture halfway between the two stays as it was
    mixed = dict(reference_spectrum(key, core1))
    for m, i in peaks.items():
        mixed[m] = mixed.get(m, 0) + 2 * i
    assert isomer_by_ions(sialyl_t, [core1], comp, mixed, 675.25) == sialyl_t


def test_veto_only_pairs_never_change_a_name():
    every = {pair for _, pairs in ISOMER_IONS.values() for pair in pairs}
    assert VETO_ONLY < every
    for composition, (profiles, pairs) in ISOMER_IONS.items():
        for a, b in pairs:
            if (a, b) in VETO_ONLY:
                for reported, other in ((a, b), (b, a)):
                    assert isomer_by_ions(reported, [other], glycan_to_composition(other), reference_spectrum(composition, other), glycan_to_mass(other) + 1.009) == reported
