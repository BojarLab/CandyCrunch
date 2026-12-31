"""Differential glycomics on CandyCrunch results: glycowork's differential expression (two groups of runs) and glycan ANOVA (three or more groups) on
the feature table of wrap_inference_batch"""
import contextlib
import io
import pandas as pd


def _row_label(structure, composition):
    from candycrunch.utils import format_composition
    if isinstance(structure, str) and structure:
        return structure
    return format_composition(composition) if isinstance(composition, dict) and composition else None


def abundance_table(features, runs, motifs = False, include_flagged = False):
    """the feature table in glycowork's layout: glycans in the first column, then one column of abundances per run\n
   | Arguments:
   | :-
   | features (dataframe): feature table of wrap_inference_batch (top1_pred, composition, one abundance column per run); rows whose 'excluded' column is True (curation in the app) are left out, and so are rows with a 'flag' (in-source fragment, peeling product, other class, glucose oligomer; see wrap_inference_batch) unless include_flagged takes them in
   | runs (list): runs (columns of features) to take, in this order
   | motifs (bool): only features with a structure, as motifs are found in structures; default:False
   | include_flagged (bool or list): True takes in all flagged rows, a list the rows all of whose flags it names (e.g., ['other class'] for the N-glycans of an O-glycan run); default:False\n
   | Returns:
   | :-
   | Returns the table (per row a structure, else the composition; features of the same one summed, as they are the same molecule as far as CandyCrunch can tell, where glycowork would average them; structures first, rows without signal dropped) and the number of features in each row
   """
    labels = pd.Series([_row_label(s, None if motifs else c) for s, c in zip(features['top1_pred'], features['composition'])], index = features.index)
    # flagged rows are not glycans of the samples' glycoconjugates as released, or not of the class the runs were set up for, and would shift every other
    # glycan's share with how much of them a run happens to hold
    flags = features['flag'].fillna('').astype(str) if 'flag' in features.columns else pd.Series('', index = features.index)
    taken = set() if isinstance(include_flagged, bool) else set(include_flagged)
    keep = (labels.notna() & ~features.get('excluded', pd.Series(False, index = features.index)).astype(bool)
            & flags.map(lambda f: include_flagged is True or not f or set(f.split('; ')) <= taken))
    values = features.loc[keep, runs].astype(float).fillna(0).groupby(labels[keep].values, sort = False)
    table, counts = values.sum(), values.size()
    table = table[(table > 0).any(axis = 1)]
    # Structures first: glycowork picks its default transform by the first row's glycan class
    order = sorted(table.index, key = lambda g: ('(' not in g, -table.loc[g].mean()))
    return table.loc[order].rename_axis('glycan').reset_index(), counts.loc[order]


def compare_groups(features, groups, pairs = None, motifs = False, transform = None, impute = True, min_samples = 0.1, covariates = None, include_flagged = False):
    """differential abundance between groups of runs of one batch: glycowork's get_differential_expression for two groups (moderated Welch's t-test,
    or paired, on log-ratio transformed abundances, with Benjamini-Hochberg correction at a sample-size adjusted alpha) and get_glycanova for three or
    more (moderated one-way ANOVA with Tukey's post-hoc test), or with covariates a linear model of group plus covariates (ANCOVA for three or more
    groups); glycowork tests a glycan or motif not found in any run of a group on its detection (Fisher's exact test, or for paired runs the exact McNemar
    test) instead\n
   | Arguments:
   | :-
   | features (dataframe): feature table of wrap_inference_batch (see abundance_table)
   | groups (dict): group of each run, {run: group}; runs without a group (None or '') or without glycan signal are left out; the first group named is the reference, so Log2FC is the second group over the first
   | pairs (dict): two groups only: the subject of each run, {run: subject}, for a paired test of runs of the same subject; default:None
   | motifs (bool): compare motifs (glycowork's known and exhaustive feature sets, counted on the features with a structure) instead of glycans; default:False
   | transform (string): 'CLR' or 'ALR'; default:None (glycowork chooses)
   | impute (bool): replace zeros by glycowork's biosynthetic imputation; default:True
   | min_samples (float): share of runs a glycan has to be found in to be tested; default:0.1
   | covariates (dict): a nuisance variable of each run, {run: value}, or several as {name: {run: value}} (such as secretor status, sex, age or batch; values that are all numbers are a slope, anything else a factor); the groups are compared within them; every compared run needs a value; not with pairs; default:None
   | include_flagged (bool or list): compare flagged features too (see abundance_table): True all of them, a list those all of whose flags it names; default:False\n
   | Returns:
   | :-
   | Returns a dictionary: groups (in order), members ({group: runs}), left_out (runs without glycan signal, and their pairs), paired, covariates ({name: {run: value}}), pairwise ({(group, later group): this dictionary of the two-group comparison of their runs}, for three or more groups), motifs, include_flagged, table (glycowork's results, plus 'Mean in <group>' columns of measured abundance, 'Found in' (runs per group) and, for glycans, the number of features in each row), posthoc ({glycan: Tukey's table}, three or more groups), values (measured abundance in % per row and run, before imputation), input (the abundance table of the runs compared), test, alpha, transform, and log (what glycowork printed)
   """
    from glycowork.motif.analysis import get_differential_expression, get_glycanova
    from glycowork.motif.annotate import quantify_motifs
    from glycowork.glycan_data import stats
    # glycowork before it had the detection test let a glycan missing from a whole group shift every other one, which made most glycans of split
    # replicates significant; such results are not given
    if not hasattr(stats, 'detection_test'):
        raise ImportError('Comparing groups needs the current glycowork (from its dev branch), whose tests handle glycans missing from a whole group')
    names = list(dict.fromkeys(g for g in groups.values() if g))
    members = {g: [r for r, x in groups.items() if x == g] for g in names}
    if len(names) < 2:
        raise ValueError('Give the runs at least two groups to compare')
    # a run without glycan signal (nothing found, or only excluded features) has no composition to compare, as its shares would be 0/0: it is left
    # out, and with pairs its partner too
    signal = abundance_table(features, [r for g in names for r in members[g]], motifs = motifs, include_flagged = include_flagged)[0]
    empty = [r for g in names for r in members[g] if not (signal[r] > 0).any()]
    lost = {(pairs or {}).get(r) for r in empty} - {None, ''}
    empty += [r for g in names for r in members[g] if r not in empty and (pairs or {}).get(r) in lost]
    members = {g: [r for r in members[g] if r not in empty] for g in names}
    small = [g for g in names if len(members[g]) < 2]
    if small:
        counts = ', '.join(g + (' has one' if members[g] else ' has none') for g in small)
        raise ValueError(f"Every group needs at least two runs with {'glycan structures, on which motifs are counted' if motifs else 'glycan signal'}, to estimate its variance: {counts}")
    pairs = {r: p for r, p in (pairs or {}).items() if p and groups.get(r) and r not in empty}
    if pairs and len(names) > 2:
        raise ValueError('Pairs only work for two groups (a paired t-test); clear them to compare three or more groups')
    if pairs:
        a, b = ({pairs.get(r): r for r in members[g]} for g in names)
        if None in a or None in b or len(a) != len(members[names[0]]) or len(b) != len(members[names[1]]) or set(a) != set(b):
            raise ValueError('For a paired comparison, every run needs a pair, and every pair one run in each group')
        members[names[1]] = [b[p] for p in a]
    runs = [r for g in names for r in members[g]]
    named = covariates if covariates and all(isinstance(v, dict) for v in covariates.values()) else {'covariate': covariates or {}}
    covariates = {name: {r: v for r, v in values.items() if r in runs and v not in (None, '')} for name, values in named.items()}
    covariates = {name: values for name, values in covariates.items() if values}
    if covariates and pairs:
        raise ValueError('Pairs and covariates do not go together: a paired test already compares each subject with itself; clear one of them')
    if covariates and not hasattr(stats, '_covariate_fit'):
        raise ImportError('Comparing groups with covariates needs the current glycowork (from its dev branch)')
    for name, values in covariates.items():
        missing = [r for r in runs if r not in values]
        if missing:
            raise ValueError(f'Give every compared run a value for {name}, or none: {", ".join(missing[:5])}{" ..." if len(missing) > 5 else ""} have none')
    # a covariate typed into a table arrives as text; one whose values are all numbers (an age) is a slope, anything else (a status, a batch) a factor
    cov = pd.DataFrame({name: (lambda v: v if v.notna().all() else pd.Series(values))(pd.to_numeric(pd.Series(values), errors = 'coerce'))
                        for name, values in covariates.items()}).loc[runs] if covariates else None
    table, counts = abundance_table(features, runs, motifs = motifs, include_flagged = include_flagged)
    log = io.StringIO()
    if empty:
        print(f'Left out, without glycan signal{" (or paired with such a run)" if lost else ""}: {", ".join(empty)}', file = log)
    if 'flag' in features.columns and include_flagged is not True:
        taken = set() if isinstance(include_flagged, bool) else set(include_flagged)
        kinds = pd.Series([k for f in features['flag'].fillna('').astype(str) for k in f.split('; ') if k and k not in taken]).value_counts()
        if len(kinds):
            print(f'Features left out as flagged by the pipeline (include_flagged takes them in): {", ".join(f"{n} {k}" for k, n in kinds.items())}', file = log)
    with contextlib.redirect_stdout(log):
        if len(names) == 2:
            results = get_differential_expression(table, group1 = members[names[0]], group2 = members[names[1]], motifs = motifs, paired = bool(pairs),
                                                  impute = impute, min_samples = min_samples, transform = transform, random_state = 0, covariates = cov)
            posthoc = {}
        else:
            results, posthoc = get_glycanova(table, groups = [groups[r] for r in runs], motifs = motifs, impute = impute, min_samples = min_samples,
                                             transform = transform, random_state = 0, covariates = cov)
        values = table.set_index('glycan')
        values = values / values.sum() * 100
        if motifs:
            values = quantify_motifs(values, feature_set = ['exhaustive', 'known'])
            values = values / values.sum() * 100
    attrs = dict(results.attrs)
    table_out = pd.DataFrame(results).reset_index(drop = True)
    table_out.attrs = {}
    position = table_out.columns.get_loc('Mean abundance') + 1 if 'Mean abundance' in table_out.columns else 1
    for k, g in enumerate(names):
        table_out.insert(position + k, f'Mean in {g}', values.reindex(table_out['Glycan'])[members[g]].mean(axis = 1).values)
    present = (values.reindex(table_out['Glycan']).fillna(0) > 0)
    table_out['Found in'] = [', '.join(f'{g} {present.iloc[i][members[g]].sum()}/{len(members[g])}' for g in names) for i in range(len(table_out))]
    if not motifs:
        table_out['Features'] = counts.reindex(table_out['Glycan']).values
    # With three or more groups, each pair of them also by the two-group test, as comparing only their runs gives it (a volcano plot per pair); a pair that
    # cannot be compared (a covariate constant within it) is named in the log
    pairwise = {}
    for k, a in enumerate(names if len(names) > 2 else []):
        for b in names[k + 1:]:
            try:
                pairwise[(a, b)] = compare_groups(features, {r: g for r, g in groups.items() if g in (a, b)}, motifs = motifs, transform = transform, impute = impute,
                                                  min_samples = min_samples, covariates = covariates or None, include_flagged = include_flagged)
            except Exception as error:
                print(f'{b} vs {a} not compared as a pair: {error}', file = log)
    return {'groups': names, 'members': members, 'left_out': empty, 'paired': bool(pairs), 'covariates': covariates, 'pairwise': pairwise, 'motifs': motifs, 'include_flagged': include_flagged, 'table': table_out,
            'posthoc': {k: pd.DataFrame(v).reset_index(drop = True) for k, v in posthoc.items()}, 'values': values.reindex(table_out['Glycan']),
            'input': table, 'test': attrs.get('test', ''), 'alpha': float(attrs.get('alpha', 0.05)), 'transform': attrs.get('transform', transform or ''),
            'log': log.getvalue()}


def save_volcano(result, path, interactive = False):
    """saves glycowork's volcano plot of a two-group comparison, with SNFG drawings of the significant glycans or motifs\n
   | Arguments:
   | :-
   | result (dict): output of compare_groups for two groups
   | path (string): file to write, in any format viscose writes (.png, .pdf, .svg, .tif, .eps, .pptx)
   | interactive (bool): an SVG answers the mouse, with each point's glycan and values; default:False
   """
    from glycowork.motif.analysis import get_volcano
    get_volcano(result['table'], y_thresh = result['alpha'], filepath = path, title = f'{result["groups"][1]} vs {result["groups"][0]}', interactive = interactive)
