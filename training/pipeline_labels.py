"""Training data from runs with known glycans: the inputs CandyCrunch builds from a run (pooled spectra of MS1-refined precursors, one per candidate
composition), labeled from a mapping of the run's glycans (e.g. a GlycoPOST map), so that the model is trained on what it gets at inference.

On 24 runs with audited ground truths (2026-10-20), these labels were as often right per spectrum as single scans matched to the same maps (90.7%), with 2
instead of 105 wrong compositions and 9% instead of 26% of spectra away from any ground-truth peak; as candidate sets (every structure of the input's
composition the map lists within the RT window) the right structure was in the label for 97.7% of the spectra.
"""
import contextvars
import re
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from glycowork.glycan_data.loader import stringify_dict
from glycowork.motif.processing import canonicalize_iupac
from glycowork.motif.tokenization import composition_to_mass, glycan_to_composition
from candycrunch.prediction import ISOTOPE_SPACING, PROTON_MASS, RUN_ANION, RUN_CENTER, acidic_count, bin_intensities, get_adduct_list, get_ion_mzs, load_spectra_filepath, plain_composition, wrap_inference

SPECTRUM_COLUMNS = ['spec_id', 'peak_d', 'RT', 'rt_range', 'intensity', 'num_spectra', 'model_input', 'RT2']
# Where a label's structure came from: its mapping row's RT as the mapping gives it (fewer than 5 anchors), shifted by the median offset, by the fitted
# drift model, a row without RT, or a row whose RT was dropped as the anchors disagreed
LABEL_COLUMNS = ['label_source', 'rt_error', 'mz_error']


def run_inputs(spectra_filepath, glycan_class, **inference_kwargs):
    """the model inputs of a run, as label_run labels them\n
   | Arguments:
   | :-
   | spectra_filepath (string): run file as wrap_inference reads it (.cc, .raw, .d, .mzML, .mzXML, ...)
   | glycan_class (string): glycan class of the run, as for wrap_inference
   | **inference_kwargs: further wrap_inference arguments, as for label_run\n
   | Returns:
   | :-
   | Returns wrap_inference(return_inputs = True)'s inputs (attrs: its settings) with the spectrum the model got as model_input (float32 rows of bin index,
   | binned intensity and m/z remainder of each non-empty bin) and, per pooled spectrum, its member spectra as member_inputs (the same rows, the intensity
   | unnormalized, for each spectrum the pool averages) and member_rts, instead of the dense binned_intensities and mz_remainder; a run of several
   | activations gives the inputs of each activation's spectra, with their activation as a column
   """
    loaded = load_spectra_filepath(spectra_filepath, extract_ms1 = True)
    activations = loaded['activation'].map(lambda a: a if isinstance(a, str) else '') if 'activation' in loaded.columns else pd.Series('', index = loaded.index)
    if activations.nunique() < 2:
        inputs = wrap_inference(spectra_filepath, glycan_class, return_inputs = True, _loaded = loaded, **inference_kwargs)
    else:
        # A run fragmenting its precursors by several activations (CID and HCD scans of each) would pool them into one input, so each activation's spectra
        # are processed on their own (inference pools them in one analyzer and takes the spectra of one analyzer where two read them), with the analyzer that read them where the file records it (CID in the ion trap,
        # HCD in the orbitrap), their pooled spectra numbered apart
        parts = []
        for activation in sorted(set(activations)):
            spectra = loaded[(activations == activation).values].reset_index(drop = True)
            if 'analyzer' in spectra.columns and spectra['analyzer'].notna().any():
                spectra.attrs['detected_trap'] = {'tof': 'other'}.get(spectra['analyzer'].mode().iloc[0], spectra['analyzer'].mode().iloc[0])
            part = wrap_inference(spectra_filepath, glycan_class, return_inputs = True, _loaded = spectra, **inference_kwargs)
            if len(part):
                parts.append(part.assign(activation = activation or None, spec_id = part['spec_id'] + (parts[-1]['spec_id'].max() + 1 if parts else 0)))
        if not parts:
            return part
        inputs = pd.concat(parts)
        inputs.attrs = dict(parts[0].attrs, activation = None)
    if inputs.empty:
        return inputs
    # The model gets the mean of the pooled spectra's binned intensities and m/z remainders, which the pooled peak_d cannot give back; kept sparse, as a
    # float32 array of the bin index, binned intensity and m/z remainder of each non-empty bin (dense, an input takes 32 KB)
    inputs['model_input'] = [np.vstack([np.flatnonzero(k), b[k], r[k]]).astype(np.float32) for b, r in zip(inputs['binned_intensities'], inputs['mz_remainder'])
                             for k in [(b != 0) | (r != 0)]]
    if 'member_peaks' in inputs.columns:
        # The pooled input is the members' summed binned intensities, normalized, and the plain mean of their m/z remainders (empty members included), so a
        # random subset of them re-pools as the cluster would have (training on such resampled pools served the pipeline better than the pooled inputs,
        # harness DEV 0.743 vs 0.677 over two seeds); one entry per spectrum, shared by its rows of other candidate compositions
        step = (3000 - 39.714) / (2048 - 1)
        frames = np.array([39.714 + step * i for i in range(2048)])
        members = {}
        for sid, peaks, rts in zip(inputs['spec_id'], inputs['member_peaks'], inputs['member_rts']):
            if sid not in members:
                binned = [bin_intensities(p, frames) for p in peaks]
                members[sid] = ([np.vstack([np.flatnonzero(k), b[k], r[k]]).astype(np.float32) for b, r in binned for k in [(b != 0) | (r != 0)]],
                                np.array(rts, dtype = np.float32))
        inputs['member_inputs'] = [members[s][0] for s in inputs['spec_id']]
        inputs['member_rts'] = [members[s][1] for s in inputs['spec_id']]
    return inputs.drop(columns = ['binned_intensities', 'mz_remainder', 'member_peaks'], errors = 'ignore')


def label_run(spectra_filepath, mapping, glycan_class, mz_tolerance = 0.5, rt_window = 1.0, ppm_tolerance = 20, **inference_kwargs):
    """labels the model inputs of a run from a mapping of its glycans\n
   | Arguments:
   | :-
   | spectra_filepath (string): run file as wrap_inference reads it (.cc, .raw, .d, .mzML, .mzXML, ...)
   | mapping (dataframe): the run's glycans, as for label_inputs
   | glycan_class (string): glycan class of the run, as for wrap_inference
   | mz_tolerance (float): as for label_inputs; default:0.5
   | rt_window (float): as for label_inputs; default:1.0
   | ppm_tolerance (float): as for label_inputs; default:20
   | **inference_kwargs: further wrap_inference arguments; modification (and sample_prep, lc, ... where they differ from the defaults) have to be given,
   |                     as its reducing-end and glycan-class checks are skipped\n
   | Returns:
   | :-
   | Returns label_inputs' labeled inputs and unlabelled pooled spectra of the run's inputs (run_inputs)
   """
    return label_inputs(run_inputs(spectra_filepath, glycan_class, **inference_kwargs), mapping, mz_tolerance = mz_tolerance, rt_window = rt_window,
                        crumbs_thresh = inference_kwargs.get('crumbs_thresh', 3), ppm_tolerance = ppm_tolerance)


def label_inputs(inputs, mapping, mz_tolerance = 0.5, rt_window = 1.0, crumbs_thresh = 3, ppm_tolerance = 20):
    """labels the model inputs of a run from a mapping of its glycans\n
   | Arguments:
   | :-
   | inputs (dataframe): the run's model inputs, from run_inputs
   | mapping (dataframe): the run's glycans, columns Mass (m/z of the observed ion), glycan (IUPAC), optionally adduct (the carrier of a row whose Mass is
   |                      an adduct ion, e.g., Na+; a row with RT and without it also labels its glycan's adduct ions where no row fits an input's own ion)
   |                      and optionally RT (min; missing or NaN: any RT, but
   |                      only on the composition's most intense inputs at each charge above crumbs_thresh, as many as the mapping has rows of that composition;
   |                      on PGC two such rows differing only in a2-3 / a2-6 sialic linkages split two of them by elution order, a2-6 first); a row
   |                      without glycan but with Mass and RT labels nothing, yet keeps the inputs nearer it than any structured row of their mass
   | mz_tolerance (float): maximum distance between an input's m/z and a mapping Mass; default:0.5 (mapping masses are literature values)
   | rt_window (float): maximum distance between an input's RT and a mapping RT, after shifting the mapping's RTs onto the run (median offset of at least
   |                    5 compositions it lists once; with at least 10 of them, as a function of RT (within their RT range) and of the number of charged
   |                    residues where that fits them better, each term only where it brings more of them closer than it pushes away, and with an intercept
   |                    per map file where several maps have >= 5 of them; if their median deviation from it exceeds 1 min, the mapping counts as RT-less,
   |                    unless at least 5 and 40% of them agree within 1 min, whose median then shifts it; a map file of several whose anchors, two or more
   |                    of them rows with rt_own, all lie within half of rt_window of their median offset from that adds it as an intercept of its own; the
   |                    plain median of them or no shift instead for
   |                    a map file's rows where that puts >= 10% more of them within rt_window of a passing input of their composition (rows with rt_own
   |                    and map_rt: of their own RT); rows with rt_own (RTs read in the run itself) neither move nor are dropped, and where the mapping
   |                    gives their map_rt (the map's RT) each composition and map RT of them anchors by its offset from it, before any input);
   |                    default:1.0 (2.0 only added labels away from the
   |                    glycans' peaks)
   | crumbs_thresh (float): annotation score an input needs to take a mapping row without RT, and to anchor the RT shift, as the pipeline's gate; default:3
   | ppm_tolerance (float): with accurate survey scans (the inputs' attrs accurate_ms1), the maximum distance in ppm of a mapping Mass, of its first two
   |                        13C peaks or of one 13C spacing below it at the input's charge instead of mz_tolerance, widened to half the last decimal the
   |                        mapping gives the Mass with (1171.58: 0.005) and at most mz_tolerance; also for a run without them whose precursors are
   |                        accurate all the same (a peak list exported without its survey scans: at least 10 labeled inputs at their row's own ion,
   |                        90% of them within ppm_tolerance of it or its 13C peaks, and no ion trap); default:20\n
   | Returns:
   | :-
   | (1) labeled inputs: index m/z, columns spec_id (pooled spectrum), peak_d, RT, rt_range, intensity, num_spectra, model_input (the spectrum as the model
   |     got it: float32 rows of bin index, binned intensity and m/z remainder of each non-empty bin), RT2 (the RT as the model got it), precursor_charge
   |     (the input's charge), composition, compositional_vector and glycan_type (as the model got them), annotation_score, glycan (structure of the
   |     nearest-RT mapping row), glycan_candidates (every structure of the input's composition the mapping lists within rt_window, nearest RT first: the
   |     label as a candidate set), glycan_match_status ('unique' or 'candidates'), label_source (the nearest row's RT: 'rt' as the mapping gives it,
   |     'rt_median' or 'rt_model' shifted onto the run, 'no_rt' a row without RT, 'rt_dropped' a mapping whose RTs disagreed with the run), rt_error
   |     (input RT minus the nearest row's shifted RT) and mz_error (input m/z minus its Mass), member_inputs and member_rts (the pooled spectra, where
   |     inputs has them), the settings the model encodes, as CandyCrunch passes them at inference: mode, trap, lc_type, modification, activation (the
   |     run's most frequent) and ms1_trap (survey scan analyzer), rival_compositions, rival_vectors, rival_scores and rival_mapped (the spectrum's other
   |     candidate compositions, their composition vectors and annotation scores, and whether the mapping lists them there too); attrs:
   |     rt_shift (the median shift applied to the mapping's RTs), rt_alignment ('none', 'median', 'model' or 'dropped'), rt_anchors (compositions
   |     the shift rests on), map_rows (records, one per mapping row: Mass, RT, glycan, any map_file / map_row columns of the mapping, status (labeled, or why
   |     not: no_structure, no_mass, unreadable, no_input_at_mass, other_composition, outside_rt, open_row_nearer (its inputs sit nearer a row
   |     without structure, at its Mass, another charge state, or an adduct ion of it), isobar_nearer (its inputs sit nearer a row of another composition
   |     of the same mass), precursor_only (its inputs hold the isolated precursor alone), not_strongest (a row without RT whose composition's
   |     strongest passing inputs were taken by its isomers or failed crumbs_thresh), spectrum_taken (its spectra kept another composition's label)),
   |     inputs (labeled inputs with it in their candidate set) and labels (of them, with it as the nearest row))
   | (2) unlabelled pooled spectra (for pretraining), one row per spectrum that got no label: index m/z, the spectrum columns of (1), compositions,
   |     compositional_vectors, glycan_types, charges and annotation_scores (per candidate composition of the spectrum), annotation_score (the highest of
   |     them, the confidence to select pretraining spectra by), annotated and fragments (of that best candidate: how many of the spectrum's 15 most intense
   |     fragments CandyCrumbs annotates, and how many of them stand above the noise; for singly charged spectra annotated also counts the weaker ones, so it
   |     can exceed fragments; NaN where the inputs lack them), and the settings columns
   """
    settings_columns = ['mode', 'trap', 'lc_type', 'modification', 'activation', 'ms1_trap']
    map_rows = mapping[[c for c in ['Mass', 'RT', 'glycan', 'map_file', 'map_row'] if c in mapping.columns]].assign(
        status = np.where(mapping['glycan'].isna(), 'no_structure', np.where(mapping['Mass'].isna(), 'no_mass', 'unreadable')), inputs = 0, labels = 0)
    if inputs.empty:
        # A run without inputs (no MS2 spectrum with a candidate composition, e.g. the GPI glycan infusions of GPST000193)
        empty = lambda columns: pd.DataFrame(columns = columns, index = pd.Index([], name = 'm/z'))
        labelled = empty(SPECTRUM_COLUMNS + ['precursor_charge', 'composition', 'compositional_vector', 'glycan_type', 'annotation_score', 'glycan', 'glycan_candidates',
                                             'glycan_match_status'] + LABEL_COLUMNS + settings_columns)
        map_rows.loc[map_rows['status'] == 'unreadable', 'status'] = 'no_input_at_mass'
        labelled.attrs.update(rt_shift = 0.0, rt_alignment = 'none', rt_anchors = 0, map_rows = map_rows.to_dict('records'))
        return labelled, empty(SPECTRUM_COLUMNS + ['compositions', 'compositional_vectors', 'glycan_types', 'charges', 'annotation_scores', 'annotation_score', 'annotated',
                                                   'fragments'] + settings_columns)
    settings, given = inputs.attrs, inputs
    inputs = inputs.copy()
    rows = mapping[mapping['glycan'].notna() & mapping['Mass'].notna()]
    rts = pd.to_numeric(rows['RT'], errors = 'coerce') if 'RT' in rows.columns else pd.Series(np.nan, index = rows.index)
    keys, structures, masses, map_rts, row_ids = [], [], [], [], []
    for row_id, glycan, mass, rt in zip(rows.index, rows['glycan'], rows['Mass'], rts):
        # Mapping rows glycowork cannot read cannot label anything
        try:
            key, structure = tuple(sorted(glycan_to_composition(glycan).items())), canonicalize_iupac(glycan)
        except Exception:
            continue
        keys.append(key)
        structures.append(structure)
        masses.append(float(mass))
        map_rts.append(float(rt))
        row_ids.append(row_id)
    masses, map_rts = np.array(masses), np.array(map_rts)
    # Rows without a structure but with a Mass (composition-level rows, isomers the mapping leaves open) still own the peaks at their RT
    open_rows = mapping[mapping['glycan'].isna() & mapping['Mass'].notna()]
    open_masses = open_rows['Mass'].to_numpy(dtype = float)
    open_rts = pd.to_numeric(open_rows['RT'], errors = 'coerce').to_numpy(dtype = float) if 'RT' in open_rows.columns else np.full(len(open_rows), np.nan)
    open_own = open_rows['rt_own'].fillna(False).to_numpy(bool) if 'rt_own' in open_rows.columns else np.zeros(len(open_rows), bool)
    # Which inputs fit which rows: within mz_tolerance of the Mass, with accurate survey scans within ppm_tolerance of it or of its first two 13C peaks at the
    # input's charge (13C picks: GPST000578 and 651 at z = 3), a Mass given with fewer decimals widened to half its last one (an integer Mass keeps
    # mz_tolerance). Further off is another ion, also with the row's composition among its candidates: at 0.5 m/z GPST000712's 720.321 took N3H3 [M+2Na]2+
    # 719.849, and in the audited test runs with accurate survey scans labels from their ground truths went to ions 42-660 ppm off its peaks within 1.5 min
    mz_values = inputs.index.to_numpy(dtype = float)

    def fit_matrix(masses):
        if not settings.get('accurate_ms1'):
            return np.abs(mz_values[:, None] - masses[None, :]) <= mz_tolerance
        decimals = np.array([next((d for d in range(7) if round(m, d) == m), 6) for m in masses])
        tolerances = np.minimum(mz_tolerance, np.maximum(ppm_tolerance * masses / 1e6, 0.5 * 10.0 ** -decimals))
        spacing = ISOTOPE_SPACING / np.nan_to_num(np.abs(inputs['charge'].to_numpy(dtype = float)), nan = 1.0)[:, None]
        fits = np.zeros((len(mz_values), len(masses)), bool)
        # One spacing below: the precursor picked one peak below the monoisotopic one (large z = 3-4 sialylated ions sit 1.00 Da light, with high annotation
        # scores and mostly a correct-mass input of the same glycan at the same RT)
        for k in range(-1, 3):
            fits |= np.abs(mz_values[:, None] - masses[None, :] - k * spacing) <= tolerances[None, :]
        return fits

    fits, open_fits = fit_matrix(masses), fit_matrix(open_masses)
    # A row with RT also fits its glycan's other charge states (maps often list one): an input whose neutral mass at its charge is the row's at a charge of
    # 1-4, within the row's tolerance at the input's m/z, where the composition, RT window and crumbs_thresh keep other glycans out (rows without RT keep
    # their own charge: there it took noise at other charges)
    sign = -1 if settings['mode'] == 'negative' else 1
    z_in = np.nan_to_num(np.abs(inputs['charge'].to_numpy(dtype = float)), nan = 1.0)[:, None]
    # (rows without structure too, in the columns after the structured rows': the other charge states and adduct ions of an open peak are that peak's)
    ion_masses = np.concatenate([masses, open_masses])
    other_charge = np.zeros((len(mz_values), len(ion_masses)), bool)
    decimals = np.array([next((d for d in range(7) if round(m, d) == m), 6) for m in ion_masses])
    for z in range(1, 5):
        at_z = ((ion_masses - sign * PROTON_MASS) * z)[None, :] / z_in + sign * PROTON_MASS
        tol = (np.minimum(mz_tolerance, np.maximum(ppm_tolerance * mz_values[:, None] / 1e6, 0.5 * 10.0 ** -decimals[None, :] * z / z_in))
               if settings.get('accurate_ms1') else mz_tolerance)
        other_charge |= np.abs(mz_values[:, None] - at_z) <= tol
    # ... and its glycan's adduct ions as wrap_inference reads them (the run's carriers, which the map's adduct rows name, and the mode's usual adducts;
    # not for adduct rows, whose Mass is no protonated ion): maps list a paper's ions, mostly (de)protonated ones, while DDA also fragments the [M+HCOO]-,
    # [M+H+Na]2+, [M+H+NH4]2+ ... ions of the same peak, which wrap_inference reads under the row's composition (they label, but do not place rows for the
    # RT shift: as placement evidence they switched the alignment of a few runs, which lost labels)
    carriers = mapping['adduct'].dropna().astype(str).str.strip() if 'adduct' in mapping.columns else pd.Series(dtype = object)
    # The mode's usual adducts are those of the inputs' own run (its mobile phase's anion and, with a calibration, the divalent cations), not of the run the
    # process read last, which is another one or none where cached inputs are labeled
    context = contextvars.copy_context()
    context.run(RUN_ANION.set, settings.get('run_anion'))
    context.run(RUN_CENTER.set, settings.get('run_center'))
    carriers = context.run(get_adduct_list, settings['mode'], adducts = sorted(set(carriers[carriers != ''])))
    adduct_fit = np.zeros_like(other_charge)
    plain_row = ((mapping.loc[[*row_ids, *open_rows.index], 'adduct'].fillna('').astype(str).str.strip() == '').to_numpy() if 'adduct' in mapping.columns
                 else np.ones(len(ion_masses), bool))
    for z in range(1, 5):
        for name, at_z in get_ion_mzs((ion_masses - sign * PROTON_MASS) * z, max_charge = sign * 4, adducts = carriers).items():
            z_ion = int(name.rsplit(']', 1)[1][:-1] or 1)
            if re.fullmatch(r'\[M[+-]\d*H\]\d*[+-]', name):
                continue
            tol = (np.minimum(mz_tolerance, np.maximum(ppm_tolerance * mz_values[:, None] / 1e6, 0.5 * 10.0 ** -decimals[None, :] * z / z_in))
                   if settings.get('accurate_ms1') else mz_tolerance)
            adduct_fit |= (z_in == z_ion) & (np.abs(mz_values[:, None] - np.atleast_1d(at_z)[None, :]) <= tol) & plain_row[None, :]
    open_ions = open_fits | (other_charge | adduct_fit)[:, len(masses):]
    other_charge, adduct_fit = other_charge[:, :len(masses)], adduct_fit[:, :len(masses)]
    input_keys = [tuple(sorted(plain_composition(c).items())) if isinstance(c, dict) else None for c in inputs['composition']]
    input_acid = [acidic_count(dict(k)) if k else 0 for k in input_keys]
    # Inputs from the most intense down (spectrum counts without precursor intensities); crumbs_thresh as the pipeline's gate
    by_intensity = np.lexsort((-inputs['num_spectra'].to_numpy(dtype = float), -inputs['intensity'].fillna(0).to_numpy(dtype = float)))
    passing = inputs['annotation_score'].to_numpy() > crumbs_thresh
    # Mapping RTs come from one run of a study, and its other runs drift (up to 1.4 min between replicates of GPST000315): the run's shift is the median
    # offset of the mapping's compositions with a single RT peak (one structure, its charge states within 1 min) to their most intense passing input near
    # one of those rows' Mass, if at least 5 agree within a
    # median deviation of 1 min (audited test runs: 16 more labels right, one fewer wrong; mappings shifted by 1.3 / 2.5 min kept 95% / 92% of the right labels
    # instead of 29% / 9%; a fitted RT line instead broke runs with few anchors)
    with_rt = defaultdict(list)
    for k in range(len(keys)):
        if not np.isnan(map_rts[k]):
            with_rt[keys[k]].append(k)
    single = Counter({key: 1 if len({structures[k] for k in ks}) == 1 and np.ptp(map_rts[ks]) <= 1.0 else len(ks) for key, ks in with_rt.items()})
    first = {}
    for i in by_intensity:
        if passing[i] and single.get(input_keys[i]) == 1:
            first.setdefault(input_keys[i], []).append(i)
    # RTs read in the run itself (rt_own, a map's RT_<run> column) are already on its time axis: they do not move (the drift fitted on the other rows moved
    # a run's own rows by up to 14 min)
    own = mapping.loc[row_ids, 'rt_own'].fillna(False).to_numpy(bool) if 'rt_own' in mapping.columns else np.zeros(len(row_ids), bool)
    # Unless they are not: RT_<run> columns copied from a publication's table can be on another clock than the deposited run (1-5 of ~105 rows of a run
    # within 0.5 min of a peak of their ion, the others up to 6 min after it), so they count as the run's own only if at least half of the rows that have a
    # passing input of their composition at their Mass have one within rt_window; else these rows anchor and move like any other
    input_rts = inputs['RT'].to_numpy(dtype = float)
    found = [np.abs(input_rts[passing & fits[:, k] & np.array([key == keys[k] for key in input_keys])] - map_rts[k]) for k in np.flatnonzero(own & ~np.isnan(map_rts))]
    found = [d.min() <= rt_window for d in found if len(d)]
    if len(found) >= 5 and np.mean(found) < 0.5:
        own, open_own, mapping = np.zeros(len(row_ids), bool), np.zeros(len(open_rows), bool), mapping.assign(rt_own = False)
    files = mapping.loc[row_ids, 'map_file'].astype(str).to_numpy() if 'map_file' in mapping.columns else np.full(len(row_ids), '')
    open_files = open_rows['map_file'].astype(str).to_numpy() if 'map_file' in open_rows.columns else np.full(len(open_rows), '')
    offsets, anchor_rts, anchor_acid, anchor_rows, anchored, drift, fixed = [], [], [], [], set(), None, {}
    # but they anchor the shift of the others, each composition and map RT (isomers are peaks of their own, charge states one) by its own RT minus the map's
    # RT (map_rt), before any input: such an RT is its ion's apex, confirmed by MS2, where a composition's strongest input can be another isomer's peak. As
    # anchors read only inputs of rows without such an RT, runs whose RT_<run> cells covered most rows kept under 5 and no shift, and every other row (charge
    # states and adduct ions without MS2 of their own, rows without a confirmed maximum) sat at its bare map RT, as far off as the run's drift
    map_given = pd.to_numeric(mapping.loc[row_ids, 'map_rt'], errors = 'coerce').to_numpy(float) if 'map_rt' in mapping.columns else np.full(len(row_ids), np.nan)
    for k in np.flatnonzero(own & ~np.isnan(map_rts) & ~np.isnan(map_given)):
        if (keys[k], map_given[k]) not in anchored:
            anchored |= {keys[k], (keys[k], map_given[k])}
            offsets.append(map_rts[k] - map_given[k])
            anchor_rts.append(map_given[k])
            anchor_acid.append(acidic_count(dict(keys[k])))
            anchor_rows.append(k)
    # (an own row's drift is read at its map RT, as its anchor's: at its own RT the RT term gave it, and the switch check below, another shift)
    map_x = np.where(own & ~np.isnan(map_given), map_given, map_rts)
    for k in range(len(keys)):
        if not np.isnan(map_rts[k]) and not own[k] and single[keys[k]] == 1 and keys[k] not in anchored:
            hit = next((i for i in first.get(keys[k], []) if fits[i, k]), None)
            if hit is not None:
                anchored.add(keys[k])
                offsets.append(inputs['RT'].iloc[hit] - map_rts[k])
                anchor_rts.append(map_rts[k])
                anchor_acid.append(acidic_count(dict(keys[k])))
                anchor_rows.append(k)
    rt_shift = float(np.median(offsets)) if len(offsets) >= 5 else 0.0
    alignment = 'median' if len(offsets) >= 5 else 'none'
    given_rts = map_rts.copy()
    n_acid = np.array([acidic_count(dict(k)) for k in keys], dtype = float)
    row_shift, past = np.full(len(map_rts), rt_shift), np.zeros(len(map_rts), bool)
    # Anchors that disagree mean the mapping's RTs come from another gradient or LC than the run, so its rows count as RT-less; with >= 10 anchors that is
    # judged after fitting the drift, as a gradient of another slope scatters the plain offsets as well
    scatter = float(np.median(np.abs(np.array(offsets) - np.median(offsets)))) if len(offsets) >= 5 else 0.0
    if len(offsets) >= 10:
        # On PGC the offset also moves with retention time and with every charged residue (on study maps, after the median shift, up to 88% of the
        # disialylated rows of a map sat over 1 min off), so with >= 10 anchors it is fitted as in wrap_inference_batch: a + b * RT + c * acidic residues,
        # each term only where the anchors span it, iteratively reweighted from the median (Huber, then Tukey's biweight), and used if its anchors scatter less
        y, x, a = np.array(offsets), np.array(anchor_rts), np.array(anchor_acid, dtype = float)
        # A run reading several maps (one per glycan class) has each map's RTs from that map's own reference runs, so every map with >= 5 anchors gets an
        # intercept of its own (maps with fewer share the one of the map with the most; from 3 anchors on, intercepts of maps whose anchors disagree moved
        # rows off): with one, the anchors of a run's N-glycan map pulled the rows of its O-glycan map 0.4 min off their peaks (rows within 0.5 min of an
        # MS1 maximum 33 -> 44 of 50)
        extra = [f for f, n in Counter(files[anchor_rows]).most_common()[1:] if n >= 5]
        per_map = np.column_stack([files == f for f in extra]).astype(float) if extra else np.zeros((len(row_ids), 0))

        def fit(with_rt, with_acid):
            X, r = np.column_stack([np.ones(len(y)), per_map[anchor_rows]] + [x] * with_rt + [a] * with_acid), y - np.median(y)
            for it in range(30):
                u = np.abs(r) / (1.4826 * np.median(np.abs(r)) + 0.01)
                w = np.sqrt(np.clip(1.345 / np.maximum(u, 1e-9), 0, 1) if it < 20 else np.clip(1 - (u / 4.685) ** 2, 0, None) ** 2)
                beta = np.linalg.lstsq(X * w[:, None], y * w, rcond = None)[0]
                r = y - X @ beta
            return beta, r

        use_rt, use_acid = bool(np.percentile(x, 90) - np.percentile(x, 10) >= 5), bool((a == 0).sum() >= 3 and (a > 0).sum() >= 3)
        if use_rt or use_acid or extra:
            beta, r = fit(use_rt, use_acid)
            # Each term then stays only where it brings more anchors closer than it pushes away, against the fit without it: the median |residual| hardly
            # sees a minority of anchors, so where the neutral ones sit tight, three acidic anchors whose composition's strongest input was another
            # isomer set an acid term that moved every sialylated row of a run 0.7 min off the peaks the median shift put them on
            closer = lambda r_without: bool((np.abs(r) < np.abs(r_without)).sum() > (np.abs(r) > np.abs(r_without)).sum())
            keep_rt = use_rt and closer(fit(False, use_acid)[1] if use_acid or extra else y - np.median(y))
            keep_acid = use_acid and closer(fit(use_rt, False)[1] if use_rt or extra else y - np.median(y))
            if (keep_rt or keep_acid or extra) and np.median(np.abs(r)) < np.median(np.abs(y - np.median(y))):
                if (keep_rt, keep_acid) != (use_rt, use_acid):
                    beta, r = fit(keep_rt, keep_acid)
                coefs = iter(beta[1 + len(extra):])
                b, c = float(next(coefs)) if keep_rt else 0.0, float(next(coefs)) if keep_acid else 0.0
                # The RT term only within the anchors' RT range: beyond it the slope of a few minutes of anchors moved rows 15 min later by 1-3 min
                row_shift = beta[0] + per_map @ beta[1:1 + len(extra)] + b * np.clip(map_x, x.min(), x.max()) + c * np.minimum(n_acid, a.max())
                # (rows without structure take the same drift at their own RT, with the acidic residues of the composition an input gives them)
                drift = lambda acid, beta = beta, b = b, c = c, lo = x.min(), hi = x.max(), amax = a.max(): (
                    beta[0] + sum(beta[1 + j] * (open_files == f) for j, f in enumerate(extra)) + b * np.clip(open_rts, lo, hi) + c * np.minimum(acid, amax))
                # Past that range the drift is not known (on PGC it went on at 0 to 0.6 times the slope: rows 15 min past it 0.5-1.5 min off the held RT,
                # 1.5-2 min off the line), so a row there takes the RT its labels found (below)
                past = ~own & ((map_rts < x.min()) | (map_rts > x.max())) & (b != 0)
                rt_shift = float(np.nanmedian(row_shift[~np.isnan(map_rts)]))
                alignment = 'model'
                scatter = float(np.median(np.abs(r - np.median(r))))
    if len(offsets) >= 5 and scatter > 1.0:
        # Unless enough anchors agree: in fraction runs and others with isomers the mapping does not list, a composition it lists once has its strongest
        # input at another isomer, 10-50 min off, while the rest still sit on the mapping's gradient
        o = np.array(offsets)
        agree = np.abs(o - o[np.argmax([np.sum(np.abs(o - x) <= 1.0) for x in o])]) <= 1.0
        if agree.sum() >= 5 and agree.mean() >= 0.4:
            rt_shift, alignment, drift = float(np.median(o[agree])), 'median', None
            row_shift, past = np.full(len(map_rts), rt_shift), np.zeros(len(map_rts), bool)
        else:
            rt_shift, map_rts, row_shift, past, alignment, drift = 0.0, np.where(own, map_rts, np.nan), np.zeros(len(map_rts)), np.zeros(len(map_rts), bool), 'dropped', None
    pre_switch = rt_shift
    # A run reading several map files has each map's RTs from that map's own reference runs, but one shift for all of them (an intercept per map only
    # from 5 anchors of it): a map file with two or more own rows among its anchors (MS2-confirmed apexes of its rows in this run) whose anchors all lie
    # within half of rt_window of their median offset from that shift takes the median as an intercept of its own, for its open rows too (an O-glycan
    # map whose two own rows sat on their map RTs was moved 0.9 min by the median of five anchors, three of them an N-glycan map's own rows, and its a2-6
    # isomer's peak took the a2-3 label; a file whose anchors scatter keeps the shift: own rows at a map RT carried over from another run sit at another
    # offset than the rest)
    own_intercepts = {}
    if len(offsets) >= 5 and alignment != 'dropped' and len(set(files)) > 1:
        rest = np.array(offsets) - row_shift[anchor_rows]
        for f in np.unique(files):
            mine = files[anchor_rows] == f
            if (mine & own[anchor_rows]).sum() >= 2 and np.abs(rest[mine] - np.median(rest[mine])).max() <= rt_window / 2:
                own_intercepts[f] = float(np.median(rest[mine]))
                row_shift = np.where(files == f, row_shift + own_intercepts[f], row_shift)
        if own_intercepts:
            shifts = row_shift[~np.isnan(given_rts)]
            rt_shift = float(np.median(shifts))
            alignment = 'model' if np.ptp(shifts) > 0 else 'none' if rt_shift == 0.0 else 'median'
    # Per input and row: the input passes, sits at the row's Mass, and has its composition (for the two checks of the shift that follow)
    ids, counted = {}, ~np.isnan(given_rts) & ~own
    row_key, input_key = np.array([ids.setdefault(k, len(ids)) for k in keys]), np.array([ids.get(k, -1) for k in input_keys])
    at_row = (fits | other_charge) & passing[:, None] & (input_key[:, None] == row_key[None, :])
    if len(offsets) >= 5 and alignment != 'dropped':
        # The whole map then checks the shift: each anchor is one input per composition, and where those inputs are other isomers' peaks (offsets in two
        # clusters, or a minority mode the agreeing anchors picked: 8 of 17 at -2.5 min against a plain median of 0.0) the shift moves the map off its
        # peaks. A structured row with RT (not rt_own) counts as placed where a passing input of its composition at its Mass sits within rt_window, and
        # the plain median of the anchors or no shift replaces the shift where it places >= 10% more rows, for each map file on its own rows (maps of
        # several classes come from reference runs of their own, so one map's rows can sit on their peaks while another's are off). On 320 runs scored
        # against their MS1 maxima with MS2: 33 better, 8 worse, rows within 1 / 0.5 min of a maximum 12283 / 10971 -> 12474 / 10984 (a 5% margin, or
        # only alternatives at least half the window away, did worse)
        # (an own row anchoring by its map RT counts as placed where the shift puts that RT within rt_window of its own RT, its peak: without it, the
        # inputs of the one or two other rows of a mostly own map decided against every own row, and shifts of 1-2.5 min that the own rows agreed on
        # went back to none; but only where its offset lies within rt_window of the shift the fit gives it, as one off the map's gradient is a map RT
        # carried over from another shift or another isomer's apex: three such rows 0.65 min before their map RT, against ten anchors 0.6 min after it,
        # put a run back to no shift and every other row 0.65 min off its peak; the fit's, not the anchors' median, as where the drift has an acid term
        # the median left out every sialylated own row and kept the own rows off the fit, and the plain median replaced a drift that had them on their peaks)
        own_at = own & ~np.isnan(map_given) & (np.abs(given_rts - map_given - row_shift) <= rt_window)
        switched = False
        for f in np.unique(files[counted]):
            placed = lambda shift: int((at_row & (np.abs(input_rts[:, None] - (given_rts + np.where(own, 0.0, shift))[None, :]) <= rt_window)).any(axis = 0)[counted & (files == f)].sum()
                                       + (np.abs(map_given + shift - given_rts) <= rt_window)[own_at & (files == f)].sum())
            best, now = max([float(np.median(offsets)), 0.0], key = placed), placed(row_shift)
            if placed(best) >= max(1.1 * now, now + 1):
                row_shift, past, switched, fixed[f] = np.where(files == f, best, row_shift), past & (files != f), True, best
        if switched:
            shifts = row_shift[~np.isnan(given_rts)]
            rt_shift = float(np.median(shifts))
            alignment = 'model' if np.ptp(shifts) > 0 else 'none' if rt_shift == 0.0 else 'median'
    if len(offsets) >= 5 and counted.any() and (alignment == 'dropped' or np.nanmedian(np.abs(row_shift[counted])) > rt_window / 10):
        # RTs read in the run itself are not always in an RT_<run> column (in a map whose every row names one run they are the RT column), and rt_window
        # cannot tell a shift under a minute from none: where a composition's strongest input is another isomer or anomer than its row's, the anchors'
        # median moved such a map 0.3-0.6 min off its peaks, or their scatter dropped its RTs. So no shift is applied where at least half of the rows
        # with a passing input have one within a tenth of rt_window of the RT as given, and >= 10% more of them than with the shift (rows with an RT of
        # their own in the run count neither here nor for the size of the shift)
        sharp = lambda rts: int((at_row & (np.abs(input_rts[:, None] - rts[None, :]) <= rt_window / 10)).any(axis = 0)[counted].sum())
        here, there = sharp(given_rts), sharp(map_rts + row_shift)
        if here >= max(5, 0.5 * at_row.any(axis = 0)[counted].sum(), 1.1 * there, there + 1):
            rt_shift, map_rts, row_shift, past, alignment, drift = 0.0, given_rts.copy(), np.zeros(len(map_rts)), np.zeros(len(map_rts), bool), 'none', None
            own_intercepts, fixed = {}, {}

    # Rows without structure move as the structured rows of their map file: by the drift (or the shift before a map file switched) with the acidic
    # residues of a composition, by a switched map file's own shift; elsewhere by the run's shift. With the median instead, where the drift has a
    # large RT or acid term, open rows sat minutes off their peaks (runs whose neutral rows moved 15-20 min, their disialylated ones 2-4 min, their
    # median 10 min: 6 of 481 FP-added rows' run-row pairs within 0.5 min of their apex, 467 so)
    def open_shift(acid):
        if alignment != 'model':
            return np.full(len(open_rows), rt_shift)
        shift = drift(acid) if drift is not None else np.full(len(open_rows), pre_switch)
        for f, v in own_intercepts.items():
            shift = np.where(open_files == f, shift + v, shift)
        for f, v in fixed.items():
            shift = np.where(open_files == f, v, shift)
        return shift
    map_rts = map_rts + np.where(own, 0.0, row_shift)
    # The mapping rows of the input's composition within the windows (a mapping row without RT fits any RT); rows at one of their adduct ions only where
    # none fits the input's own ion (among co-eluting isomers a map's formate row of one isomer is the formate ion of another; [M+Na]+ of one
    # composition is [M+K]+ of another within 20 ppm), as such an input's label then comes second to its spectrum's own-ion labels (below)
    near, via_adduct = [], np.zeros(len(inputs), bool)
    for i, (rt, key) in enumerate(zip(inputs['RT'], input_keys)):
        n = [k for k in np.flatnonzero(fits[i] | (other_charge[i] & ~np.isnan(map_rts) & passing[i])) if keys[k] == key and not abs(map_rts[k] - rt) > rt_window]
        if not n:
            n = [k for k in np.flatnonzero(adduct_fit[i] & ~np.isnan(map_rts) & passing[i]) if keys[k] == key and not abs(map_rts[k] - rt) > rt_window]
            via_adduct[i] = bool(n)
        near.append(n)
    windowed = {k for n in near for k in n}
    # An input nearer a same-mass row without structure (moved as above, with the acidic residues of the input's composition) than a structured row is the
    # open row's peak, not the structured row's: an isomer's composition-level row 0.3-0.8 min from a structured one otherwise gives its peak the
    # structured row's label. The same at the open row's other charge states and adduct ions: DDA fragments them too, and they took the label of a
    # structured row 0.3-0.8 min away
    if alignment != 'dropped' and len(open_masses):
        open_run = {n: open_rts + np.where(open_own, 0.0, open_shift(n)) for n in set(input_acid)}
        open_dist = np.array([np.nanmin(np.abs(open_run[n][f] - rt), initial = np.inf) for f, rt, n in zip(open_ions, inputs['RT'], input_acid)])
        near = [[k for k in n if not open_dist[i] < abs(map_rts[k] - rt)] for i, (n, rt) in enumerate(zip(near, inputs['RT']))]
    open_taken = windowed - {k for n in near for k in n}
    # ... and nearer a row of another composition of the same mass (Hex + Neu5Ac is HexNAc + Kdn, dHex + Neu5Gc is Hex + Neu5Ac), at its Mass or one of
    # its ions: the pipeline reads such a peak under both compositions, and the one whose row sits further away otherwise labels the other glycan's peak
    weights = {}
    for key in {*keys, *(key for key, n in zip(input_keys, near) if n)}:
        try:
            weights[key] = composition_to_mass(dict(key), sample_prep = settings.get('sample_prep') or 'underivatized')
        except Exception:
            weights[key] = np.nan
    at_ion = (fits | other_charge | adduct_fit) & ~np.isnan(map_rts)[None, :]
    for i in [i for i, n in enumerate(near) if n]:
        isobars = [k for k in np.flatnonzero(at_ion[i]) if keys[k] != input_keys[i] and abs(weights[keys[k]] - weights[input_keys[i]]) <= ppm_tolerance * weights[keys[k]] / 1e6]
        if isobars:
            isobar_dist = np.abs(map_rts[isobars] - input_rts[i]).min()
            near[i] = [k for k in near[i] if not isobar_dist < abs(map_rts[k] - input_rts[i])]
    isobar_taken = windowed - open_taken - {k for n in near for k in n}
    # An input without a peak more than 5 m/z from its precursor (nearer than any fragment or neutral loss of a glycan) holds the isolated precursor alone
    # and labels nothing: rows with RT label inputs below crumbs_thresh, and took such spectra (annotation score 0), most in runs whose activation left
    # the precursors whole, single ones in others
    bare = np.array([bool(d) and all(abs(m - p) <= 5 for m in d) for p, d in zip(mz_values, inputs['peak_d'])]) if 'peak_d' in inputs.columns else np.zeros(len(inputs), bool)
    bare_taken = {k for n, b in zip(near, bare) if b for k in n} - {k for n, b in zip(near, bare) if not b for k in n}
    near = [[] if b else n for n, b in zip(near, bare)]
    # A run holds about as many peaks of a composition as the mapping lists isomers of it, plus PGC tails, isotope picks and noise, so a row without RT only
    # labels the most intense inputs of its composition at each charge whose fragments pass the pipeline's crumbs_thresh, as many as the mapping has rows of
    # that composition (26 audited test runs with their mappings' RTs removed: 37% of labels off every ground-truth peak and 92% with the right structure in
    # the label; 10% and 97% with this rule; 6% and 97% with the RTs), counted per activation where a run's activations were processed apart (each holds
    # every peak once)
    isomers, seen = Counter(keys), Counter()
    acts = inputs['activation'].tolist() if 'activation' in inputs.columns else [None] * len(inputs)
    for i in by_intensity:
        kept = []
        for k in near[i]:
            if np.isnan(map_rts[k]):
                if not passing[i]:
                    continue
                seen[k, inputs['charge'].iloc[i], acts[i]] += 1
                if seen[k, inputs['charge'].iloc[i], acts[i]] > isomers[keys[k]]:
                    continue
            kept.append(k)
        near[i] = kept
    # Every structure of those rows, nearest RT first; among rows equally near (one peak's rows at several charges share its RT) the row of the input's
    # own ion first, so mz_error and the row's label count are the input's own
    nearest = [sorted(n, key = lambda k: (np.nan_to_num(abs(map_rts[k] - rt)), not fits[i, k])) for i, (n, rt) in enumerate(zip(near, inputs['RT']))]
    candidates = [list(dict.fromkeys(structures[k] for k in n)) for n in nearest]
    # On PGC a2-6 isomers elute before their a2-3 isomers (343 of 368 given pairs of the study maps), on HILIC after them (the a2-3 standard of the
    # 3,6-sialylated standard runs elutes first of their three peaks), so where an input's rows without RT are of structures that differ only in sialic
    # linkages (and the arm they sit on), each with another number of a2-3 linkages, as many kept inputs at a charge, each more than 0.5 min from the
    # next, split the structures in that order
    if settings.get('lc') in ('PGC', 'HILIC'):
        blank = lambda s: re.sub(r'Man\(a1-[36/]+\)', 'Man', re.sub(r'(Neu5[AG]c)\(a2-[36]\)', r'\1', s))
        groups = defaultdict(list)
        for i, n in enumerate(nearest):
            s = list(dict.fromkeys(structures[k] for k in n))
            if (len(s) >= 2 and np.isnan(map_rts[n]).all() and len({blank(x) for x in s}) == 1 and not re.search(r'Neu5[AG]c\(a2-(\?|\d/)', ''.join(s))
                    and len({x.count('(a2-3)') for x in s}) == len(s)):
                groups[tuple(sorted(s)), inputs['charge'].iloc[i], acts[i]].append(i)
        for (s, _, _), members in groups.items():
            members = sorted(members, key = lambda i: inputs['RT'].iloc[i])
            if len(members) == len(s) and (np.diff(inputs['RT'].iloc[members].to_numpy()) > 0.5).all():
                for i, g in zip(members, sorted(s, key = lambda x: x.count('(a2-3)'), reverse = settings['lc'] == 'HILIC')):
                    candidates[i] = [g]
    source = {'none': 'rt', 'median': 'rt_median', 'model': 'rt_model', 'dropped': 'rt_dropped'}[alignment]
    first_row = [n[0] if n else None for n in nearest]
    inputs = inputs.assign(glycan_candidates = candidates, precursor_charge = inputs['charge'], composition = [stringify_dict(c) for c in inputs['composition']],
                           label_source = [None if k is None else 'no_rt' if np.isnan(given_rts[k]) else source for k in first_row],
                           rt_error = [np.nan if k is None else rt - map_rts[k] for k, rt in zip(first_row, inputs['RT'])],
                           mz_error = [np.nan if k is None else mz - masses[k] for k, mz in zip(first_row, inputs.index)],
                           mode = settings['mode'], trap = settings['trap'], lc_type = settings['lc'], ms1_trap = settings.get('ms1_trap'),
                           activation = inputs['activation'] if 'activation' in inputs.columns else settings.get('activation'),
                           modification = 'permethylated' if settings['sample_prep'] in ('permethylated', 'deuteropermethylated') else (
                               'reduced' if settings['modification'] is None and not settings['mass_tag'] else settings['modification']),
                           via_adduct = via_adduct, order = np.arange(len(inputs)))
    labelled = inputs[[len(c) > 0 for c in candidates]]
    # A pooled spectrum labeled under several compositions keeps the one its fragments support best, a label at the row's own ion before one at its adduct ion
    labelled = labelled.sort_values(['via_adduct', 'annotation_score'], ascending = [True, False], kind = 'stable')
    labelled = labelled[~labelled['spec_id'].duplicated()].sort_values('order')
    labelled = labelled.assign(glycan = [c[0] for c in labelled['glycan_candidates']],
                               glycan_match_status = ['unique' if len(c) == 1 else 'candidates' for c in labelled['glycan_candidates']])
    # Precursors can be accurate without accurate survey scans (the peak list of a Q-TOF or orbitrap run, exported without them): where at least 10 labeled
    # inputs sit at their row's own ion, 90% of them within ppm_tolerance of it or its 13C peaks, the run is labeled again as one with accurate survey
    # scans, as at mz_tolerance its other ions took the rows' structures (an unfragmented ion 140 ppm from a glycan's [M+H+K]2+; the 13C peak of a 3+ ion,
    # labeled from its glycan's 2+ row instead of its own). MALDI-TOF/TOF precursors lie 100s of ppm off their rows, and ion traps stay as they are
    if not settings.get('accurate_ms1') and settings['trap'] not in ('linear', 'amazon'):
        own = labelled[labelled['mz_error'].abs() <= mz_tolerance]
        spacing = ISOTOPE_SPACING / np.nan_to_num(own['precursor_charge'].abs().to_numpy(dtype = float), nan = 1.0)
        off = np.min([np.abs(own['mz_error'].to_numpy(dtype = float) - k * spacing) for k in range(-1, 3)], axis = 0) / own.index.to_numpy(dtype = float) * 1e6
        if len(own) >= 10 and np.mean(off <= ppm_tolerance) >= 0.9:
            again = given.copy()
            again.attrs = dict(settings, accurate_ms1 = True)
            return label_inputs(again, mapping, mz_tolerance = mz_tolerance, rt_window = rt_window, crumbs_thresh = crumbs_thresh, ppm_tolerance = ppm_tolerance)
    # What became of each mapping row, from the first step it failed (rows with inputs at their mass but of other compositions are the mass-check
    # failures map curation looks for)
    kept_orders = set(labelled['order'])
    key_ids = {}
    input_ids = np.array([key_ids.setdefault(k, len(key_ids)) for k in input_keys])
    takes, labels = defaultdict(list), Counter()
    for i, n in enumerate(near):
        for k in n:
            takes[k].append(i)
    for i, k in enumerate(first_row):
        if k is not None and i in kept_orders:
            labels[k] += 1
    for k, row_id in enumerate(row_ids):
        at_mass = fits[:, k]
        if not at_mass.any():
            status = 'no_input_at_mass'
        elif not (at_mass & (input_ids == key_ids.get(keys[k], -1))).any():
            status = 'other_composition'
        elif k not in windowed:
            status = 'outside_rt'
        elif not takes[k] and k in open_taken:
            status = 'open_row_nearer'
        elif not takes[k] and k in isobar_taken:
            status = 'isobar_nearer'
        elif not takes[k] and k in bare_taken:
            status = 'precursor_only'
        elif not takes[k]:
            status = 'not_strongest'
        elif not any(i in kept_orders for i in takes[k]):
            status = 'spectrum_taken'
        else:
            status = 'labelled'
        map_rows.loc[row_id, ['status', 'inputs', 'labels']] = status, sum(i in kept_orders for i in takes[k]), labels[k]
    member_columns = [c for c in ['member_inputs', 'member_rts'] if c in labelled.columns]
    labelled = labelled[SPECTRUM_COLUMNS + ['precursor_charge', 'composition', 'compositional_vector', 'glycan_type', 'annotation_score', 'glycan', 'glycan_candidates',
                                            'glycan_match_status'] + LABEL_COLUMNS + member_columns + settings_columns]
    # The spectrum's other candidate compositions: negatives for a composition-level loss, unless rival_mapped (the mapping lists that composition there too)
    label_of = labelled.set_index('spec_id')['composition']
    rivals = inputs[inputs['spec_id'].isin(label_of.index)]
    rivals = dict(list(rivals[rivals['composition'].values != label_of.reindex(rivals['spec_id']).values].drop_duplicates(['spec_id', 'composition']).groupby('spec_id')))
    none = inputs.iloc[:0]
    labelled = labelled.assign(**{f'rival_{k}': [rivals.get(s, none)[c].tolist() for s in labelled['spec_id']] for k, c in
                                  [('compositions', 'composition'), ('vectors', 'compositional_vector'), ('scores', 'annotation_score')]},
                               rival_mapped = [[len(c) > 0 for c in rivals.get(s, none)['glycan_candidates']] for s in labelled['spec_id']])
    rest = inputs[~inputs['spec_id'].isin(labelled['spec_id'])].sort_values('order')
    unlabelled = rest.reset_index().groupby('spec_id', sort = False).agg(**{'m/z': ('m/z', 'first')}, **{c: (c, 'first') for c in SPECTRUM_COLUMNS[1:] + settings_columns},
                                                                       compositions = ('composition', list), compositional_vectors = ('compositional_vector', list),
                                                                       glycan_types = ('glycan_type', list), charges = ('precursor_charge', list),
                                                                       annotation_scores = ('annotation_score', list))
    # Each spectrum's best candidate (the highest annotation score; of equal ones the first input, as a labeled spectrum keeps the composition its fragments
    # support best above): its score, to select confident pretraining spectra by, and how many of the spectrum's 15 most intense fragments CandyCrumbs
    # annotates with it (annotated) and how many of them stand above the noise (fragments)
    best = rest.sort_values('annotation_score', ascending = False, kind = 'stable').drop_duplicates('spec_id').set_index('spec_id')
    unlabelled = unlabelled.assign(annotation_score = best['annotation_score'], **{c: best[c] if c in best.columns else np.nan for c in ['annotated', 'fragments']})
    unlabelled = unlabelled.reset_index().set_index('m/z')[SPECTRUM_COLUMNS + ['compositions', 'compositional_vectors', 'glycan_types', 'charges', 'annotation_scores',
                                                                               'annotation_score', 'annotated', 'fragments'] + settings_columns]
    # Each row's RT on the run's time axis as the labels used it (the shift per row where the drift was modeled, the median shift for rows without
    # structure elsewhere, none for rt_own rows), so a ground truth built from the mapping sits where the labels do: the median shift alone left late sialylated
    # rows of runs on a compressed gradient 1-3 min off their peaks
    own_rows = mapping['rt_own'].fillna(False).to_numpy(bool) if 'rt_own' in mapping.columns else np.zeros(len(mapping), bool)
    map_rows['run_rt'] = (pd.to_numeric(mapping['RT'], errors = 'coerce').to_numpy(float) + np.where(own_rows, 0.0, np.nan if alignment == 'dropped' else rt_shift)
                          if 'RT' in mapping.columns else np.nan)
    # (a row past the drift's RT range sits at its most intense labelled input, where its labels found its peak: the held RT left such rows 0.5-1.5 min off)
    found = {}
    for i in by_intensity:
        if first_row[i] is not None and past[first_row[i]] and i in kept_orders:
            found.setdefault(first_row[i], inputs['RT'].iloc[i])
    map_rows.loc[row_ids, 'run_rt'] = [found.get(k, v) for k, v in enumerate(map_rts)]
    if alignment == 'model' and len(open_masses):
        # A row without structure where the drift was modeled: moved with the acidic residues of the composition whose passing input at its Mass sits
        # nearest it so (inputs of several compositions fit most such Masses; taking the most intense one's put 681 instead of 887 of 908 run-row pairs
        # of FP-added rows within 0.5 min of their apex), or by the run's shift without such an input
        run_open, gap = open_rts + np.where(open_own, 0.0, rt_shift), np.full(len(open_rows), np.inf)
        for n in sorted(set(input_acid)):
            d = np.where(open_fits & passing[:, None] & (np.array(input_acid) == n)[:, None], np.abs(open_run[n][None, :] - input_rts[:, None]), np.inf).min(axis = 0, initial = np.inf)
            run_open, gap = np.where(d < gap, open_run[n], run_open), np.minimum(d, gap)
        map_rows.loc[open_rows.index, 'run_rt'] = run_open
    # map_rows as records: pandas compares attrs when it concatenates frames, which a dataframe in them would break
    labelled.attrs.update(rt_shift = rt_shift, rt_alignment = alignment, rt_anchors = len(offsets), map_rows = map_rows.to_dict('records'))
    return labelled, unlabelled
