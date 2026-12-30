#!/usr/bin/env python3

import argparse
import glob
import os
from candycrunch import __version__

def str_to_bool(value):
    if value.lower() in ('true', '1', 'yes'):
        return True
    if value.lower() in ('false', '0', 'no'):
        return False
    raise argparse.ArgumentTypeError(f"expected True or False, got '{value}'")

def build_parser():
    # The CLI's options, also the settings form of the in-browser page (web.py)
    parser = argparse.ArgumentParser(prog='candycrunch_predict', description='Run CandyCrunch prediction.')
    parser.add_argument('--version', action='version', version=f'CandyCrunch {__version__}')
    parser.add_argument('--spectra_filepath', help='Path(s) to spectra files (Thermo .raw, SCIEX .wiff (with its .wiff.scan), Bruker (timsTOF, Q-TOF, ion traps) and Agilent MassHunter .d folders, Waters .raw folders, .mzML, .mzXML, mzData (.mzdata/.mzdata.xml), .mgf, each also gzipped (.mzML.gz), .cc/.xlsx from extract_spectra; MALDI-TOF: Bruker flex folders, .t2d, .mzML, .mzXML, .txt) and/or folders of .raw/.wiff/.d/.mzML/.mzXML/.mzdata/.mgf/.cc files; several files are harmonized with wrap_inference_batch', type=str, nargs='+', required=True)
    parser.add_argument('--glycan_class', help='Glycan class, or several measured together in one run (e.g., N O)', type=str, nargs='+', choices=['O', 'N', 'free', 'lipid'], required=True)
    parser.add_argument('--mode', help='Ion mode; the polarity stored in the file overrides it; default: negative', type=str, choices=['negative', 'positive'], required=False)
    parser.add_argument('--max_charge', help='Maximum absolute precursor charge to consider; default: 3', type=int, required=False)
    parser.add_argument('--modification', help='Reducing-end modification: reduced (alditol), reduced_D (NaBD4), unreduced (free reducing end), a label, benzyl (benzyl glycoside), glycolate or lactate (O-glycans released oxidatively, on the glycolic acid of their Ser or the lactic acid of their Thr), or custom: a label of --mass_tag Da; several for glycans of several reducing ends side by side (e.g., glycolate lactate), the first being the run\'s own; default: reduced', type=str, nargs='+', choices=['reduced', 'reduced_D', 'unreduced', '2AA', '2AB', 'procainamide', 'PA', 'APTS', 'RFMS', 'InstantPC', 'aminoxyTMT', 'GirardP', 'benzyl', 'glycolate', 'lactate', 'custom'], required=False)
    parser.add_argument('--mass_tag', help='Mass in Da of a --modification custom label', type=float, required=False)
    parser.add_argument('--sample_prep', help='Sample preparation; default: underivatized', type=str, choices=['underivatized', 'permethylated', 'deuteropermethylated', 'peracetylated', 'deuteroperacetylated'], required=False)
    parser.add_argument('--sialic_derivatization', help='Linkage-specific sialic acid derivatization of underivatized samples (or of samples permethylated after it): EE (ethyl esterification), EEA (ethyl esterification + amidation), ME (methyl esterification), DMA (dimethylamidation), MA (methylamidation of every sialic acid), SALSA, GQ (glycoqueuing: aniline on every sialic acid, which tells no linkage; with GirardP), GQ-d5 (d5-aniline on a2-6, d0 on a2-3)', type=str, choices=['EE', 'EEA', 'ME', 'DMA', 'MA', 'SALSA', 'GQ', 'GQ-d5'], required=False)
    parser.add_argument('--adducts', help='Ions that carry the charge of the precursors in place of protons, e.g., Li+ for lithium salts in the mobile phase; the usual adducts (Na+, K+, and NH4+ in positive mode, with orbitrap survey scans also Ca2+ and Mg2+; acetate, formate, and HCO3- in negative mode) are always considered; default: none (Na+ for permethylated glycans in positive mode)', type=str, nargs='+', required=False)
    parser.add_argument('--run_anion', help='Anion of the mobile phase in negative mode: read before the other anion adducts, and its adduct ions count for abundances; default: all are considered, and with survey scans the anion that neutral glycans show counts for abundances', type=str, choices=['HCO3-', 'Formate', 'Acetate'], required=False)
    parser.add_argument('--reducing_end_variants', help='Other reducing ends the glycans may carry: free (glycans that escaped reduction or labeling, counted for their glycan), ethyl_glycoside (rows of their own), glycosylamine (PA glycans whose label was not reduced, counted for their glycan), glycosylaminitol (reduced N-glycans that were glycosylamines when reduced, counted for their glycan), free_glycosylamine (N-glycans with a free reducing end that are still glycosylamines, counted for their glycan); default: free, plus ethyl_glycoside for lipid, glycosylamine for PA, glycosylaminitol for reduced N-glycans, and free_glycosylamine for N-glycans with a free reducing end and accurate survey scans; give none of them to turn this off', type=str, nargs='*', choices=['free', 'ethyl_glycoside', 'glycosylamine', 'glycosylaminitol', 'free_glycosylamine'], required=False)
    parser.add_argument('--lc', help='Chromatography: PGC, C18, other (e.g., HILIC), or infusion (direct infusion, no LC; also taken for spectra without retention times); default: PGC', type=str, choices=['PGC', 'C18', 'other', 'infusion'], required=False)
    parser.add_argument('--trap', help='Mass analyzer of the MS2 spectra (the survey scan analyzer is read from the file); the instrument stored in the file overrides it; linear (linear ion trap), orbitrap, amazon (Bruker amaZon), or other (e.g., TOF); default: linear', type=str, choices=['linear', 'orbitrap', 'amazon', 'other'], required=False)
    parser.add_argument('--rt_min', help='Minimum retention time in minutes; default: 0 (runs longer than 20 min then skip their first 2 min)', type=float, required=False)
    parser.add_argument('--rt_max', help='Maximum retention time in minutes; default: 0 (all; in runs longer than 40 min, rows in the last 10%% need a peak of their own over a low background)', type=float, required=False)
    parser.add_argument('--rt_diff', help='Maximum retention time difference in minutes within one peak; default: 1.0', type=float, required=False)
    parser.add_argument('--spectra', help='Whether to output representative spectra; default: False', type=str_to_bool, required=False)
    parser.add_argument('--get_missing', help='Whether to output peaks without prediction; default: False', type=str_to_bool, required=False)
    parser.add_argument('--ppm_thresh', help='Mass tolerance in ppm for peak grouping, composition matching, and ppm error filtering (precursors), and for fragments of ion-trap MS2 unless a fragment tolerance is given; default: 300', type=float, required=False)
    parser.add_argument('--fragment_tolerance', help='Fragment (MS2) mass tolerance in Da; default: by MS2 analyzer (orbitrap 0.02 Da within 15 ppm, TOF 0.05 Da, ion traps and MALDI-TOF/TOF --ppm_thresh at m/z 1600)', type=float, required=False)
    parser.add_argument('--fragment_ppm', help='Fragment (MS2) mass tolerance in ppm, alone or on top of --fragment_tolerance; default: by MS2 analyzer', type=float, required=False)
    parser.add_argument('--pred_thresh', help='Minimum model probability of a structure among the isomers of its composition; default: 0.01', type=float, required=False)
    parser.add_argument('--crumbs_thresh', help='Fragment score (CandyCrumbs annotation score) a peak has to exceed to be kept; 2 lower for files with orbitrap or TOF survey scans; default: 3', type=float, required=False)
    parser.add_argument('--extra_thresh', help='Model probability from which structures of another glycan class are allowed; default: 0.2', type=float, required=False)
    parser.add_argument('--frag_num', help='Number of top fragments to report per spectrum; default: 100', type=int, required=False)
    parser.add_argument('--filter_out', help='Composition elements to filter out/ignore, space-separated; the list replaces the default (HexA), and giving none filters nothing', type=str, nargs='*', required=False)
    parser.add_argument('--supplement', help='Whether to impute biosynthetic intermediates from biosynthetic networks; default: True', type=str_to_bool, required=False)
    parser.add_argument('--experimental', help='Whether to search databases for structures of unexplained peaks; default: True', type=str_to_bool, required=False)
    parser.add_argument('--taxonomy_level', help='Taxonomic level to restrict database searches to; default: Class', type=str, choices=['Species', 'Genus', 'Family', 'Order', 'Class', 'Phylum', 'Kingdom', 'Domain'], required=False)
    parser.add_argument('--taxonomy_filter', help='Taxon at --taxonomy_level to restrict database searches to (e.g., Mammalia for Class, Homo_sapiens for Species); default: Mammalia', type=str, required=False)
    parser.add_argument('--glycan_database', help='Your own glycan database: .txt, .csv, .tsv, or .xlsx files of glycans, one per line or row, and/or glycans themselves, space-separated: structures (IUPAC-condensed, WURCS, GlycoCT, GlyTouCan IDs) and compositions (e.g., H5N4F1 or Hex5HexNAc4dHex1); also finds structures the model does not know, by their fragments; default: none (glycowork\'s database)', type=str, nargs='+', required=False)
    parser.add_argument('--database_mode', help='only: --glycan_database in place of glycowork\'s database, so that only its glycans are reported; add: beside it; default: only', type=str, choices=['only', 'add'], required=False)
    parser.add_argument('--transitions', help='Transition list of glycans you know are in the samples, each at a retention time: a .csv, .tsv, or .xlsx file (a Skyline transition list works) with a glycan (structure or composition, e.g., H5N4F1) or a precursor m/z with its charge, an RT in minutes, and optionally an RT window (default 1 min); each one a run does not report is quantified from its survey scans, as a row noted "from the transition list", and a run of survey scans only (full-MS profiling, no MS2 spectra) is the rows of its list', type=str, required=False)
    parser.add_argument('--intra_cat_thresh', help='Several files only: minutes the RT of a structure can differ from the mean of its group; default: 1.0', type=float, default=1.0)
    parser.add_argument('--top_n_isomers', help='Several files only: number of isomer groups to retain per composition in each file; default: 5', type=int, default=5)
    parser.add_argument('--n_jobs', help='Number of processes: files processed in parallel, and fragment scoring and supporting peaks within a file; default: 1', type=int, default=1)
    parser.add_argument('--plot_glycans', help='Whether to save the output as .xlsx with SNFG glycan images for all top1 predictions; default: False', type=str_to_bool, required=False)
    parser.add_argument('--composition_format', help="How the output tables write compositions: dict ({'Hex': 5, 'HexNAc': 4, 'dHex': 1}), names (Hex5HexNAc4dHex1), or letters (H5N4F1; A Neu5Ac, G Neu5Gc, S sulfate); default: dict", type=str, choices=['dict', 'names', 'letters'], default='dict')
    parser.add_argument('--report', help='Several files only: also write a report of the batch for the people whose samples it measured, an .xlsx workbook with the glycan profile of every sample (with SNFG drawings and the diagnostic ions of each structure), glycowork\'s motifs per sample, sample checks, every peak with what it is, and the annotated MS2 spectrum of each glycan', type=str, required=False)
    parser.add_argument('--internal_standard', help='With --report: internal standards spiked into every sample (measured in the MS1 survey scans, which .mgf files and .xlsx spectra tables do not hold), space-separated, each a composition, optionally with its charge and RT in minutes (e.g., H5N3A2 or H5N3A2,-2,17.1); the first is the reference of every sample\'s glycan amount, and of an ion that comes with it at a constant ratio only what a sample holds clearly above that background stays in the profile', type=str, nargs='+', required=False)
    parser.add_argument('--mirage', help="Also write the results as MIRAGE asks glycomics MS data to be reported, an .xlsx workbook for GlycoPOST (project type Glycomics MS 2025) and other MIRAGE repositories: the values of GlycoPOST's MIRAGE presets, every glycan peak with its m/z, charge, theoretical m/z, mass error, structure features, and evidence, and for several files each glycan's abundances across them with their variance and outliers", type=str, required=False)
    parser.add_argument('--output', help='Output file path ending in .csv or .xlsx', type=str, required=True)
    return parser

def main(argv=None):
    # argv: the options as a list (default: the command line)
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.output.endswith(('.csv', '.xlsx')):
        parser.error('--output has to end with .csv or .xlsx')
    if not os.path.isdir(os.path.dirname(os.path.abspath(args.output))):
        parser.error(f'the folder of --output {args.output} does not exist')
    if args.report and not args.report.endswith('.xlsx'):
        parser.error('--report has to end with .xlsx')
    if args.report and not os.path.isdir(os.path.dirname(os.path.abspath(args.report))):
        parser.error(f'the folder of --report {args.report} does not exist')
    if args.internal_standard and not args.report:
        parser.error('--internal_standard goes with --report')
    if args.mirage and not args.mirage.endswith('.xlsx'):
        parser.error('--mirage has to end with .xlsx')
    if args.mirage and not os.path.isdir(os.path.dirname(os.path.abspath(args.mirage))):
        parser.error(f'the folder of --mirage {args.mirage} does not exist')
    # A table or report open in Excel or a folder without write access is found now, not when the finished results are written
    for name in ('output', 'report', 'mirage'):
        path = getattr(args, name)
        if path is None:
            continue
        existed = os.path.exists(path)
        try:
            open(path, 'a').close()
        except OSError as e:
            parser.error(f'--{name} {path} cannot be written ({e.strerror}); close it if another program has it open, or choose another path')
        if not existed:
            os.remove(path)
    # Windows shells pass wildcards (data\*.mzML) on as typed; they are expanded here, as other shells do
    args.spectra_filepath = [q for p in args.spectra_filepath for q in (sorted(glob.glob(p)) or [p] if any(c in p for c in '*?[') and not os.path.exists(p) else [p])]
    # A .d or Waters .raw folder is one run (a shell completes it with a trailing separator); any other folder gives its runs, but not the ._ files of
    # metadata macOS writes beside every file it copies to a drive or share, and one of MALDI spectra (Bruker flex, a fid in a folder below it) is one run too
    filepaths = [f for p in map(os.path.normpath, args.spectra_filepath) for f in ([os.path.join(p, x) for x in sorted(os.listdir(p)) if x.lower().endswith(('.raw', '.wiff', '.d', '.mzml', '.mzxml', '.mzdata', '.mzdata.xml', '.mgf', '.cc', '.mzml.gz', '.mzxml.gz', '.mzdata.gz', '.mzdata.xml.gz', '.mgf.gz', '.t2d')) and not x.startswith('._')]
                                                                              if os.path.isdir(p) and not p.lower().endswith(('.d', '.raw')) else [p]) or ([p] if any('fid' in x for _, _, x in os.walk(p)) else [])]
    # A run given in several files is read once: from its .cc, else from its vendor file rather than a copy converted from it
    from candycrunch.utils import format_composition, one_file_per_run, write_excel
    filepaths = one_file_per_run(filepaths)
    if not filepaths:
        parser.error('no .raw/.wiff/.d/.mzML/.mzXML/.mzdata/.mgf/.cc files (or gzipped .mzML/.mzXML/.mzdata/.mgf) or MALDI-TOF spectra (Bruker flex, .t2d; text files are given one by one) found in --spectra_filepath')
    missing = [f for f in filepaths if not os.path.exists(f)]
    if missing:
        parser.error(f"not found: {', '.join(missing)}")
    if args.report and len(filepaths) < 2:
        parser.error('--report needs several files (a batch)')
    if args.internal_standard and any(f.lower().endswith(('.mgf', '.mgf.gz', '.xlsx')) for f in filepaths):
        parser.error('--internal_standard is measured in the MS1 survey scans, which .mgf files and .xlsx spectra tables do not hold')
    standards = []
    for value in args.internal_standard or []:
        from candycrunch.reporting import read_standard
        try:
            standards.append(read_standard(value))
        except ValueError as error:
            parser.error(f'--internal_standard {error}')
    # One reducing end is that end, several side by side a list (the first being the run's own, which --mass_tag belongs to)
    ends = args.modification or []
    if 'custom' in ends[1:]:
        parser.error("--modification custom has to come first, as --mass_tag is the label of the run's own reducing end (glycans with a free reducing end: unreduced)")
    if (args.mass_tag is not None) != (ends[:1] == ['custom']):
        parser.error('--mass_tag and --modification custom go together (glycans with a free reducing end: --modification unreduced)')
    if args.max_charge == 0:
        parser.error('--max_charge has to be at least 1 (the ion mode is set by --mode)')
    if args.rt_max and (args.rt_min or 0) >= args.rt_max:
        parser.error(f'--rt_min ({args.rt_min or 0:g}) has to be below --rt_max ({args.rt_max:g})')
    for name in ('ppm_thresh', 'fragment_tolerance', 'fragment_ppm', 'rt_diff'):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            parser.error(f'--{name} has to be above 0')
    if args.top_n_isomers < 1:
        parser.error('--top_n_isomers has to be at least 1')
    # Each --glycan_database value is a file of glycans or a glycan, read now, so that a glycan it cannot read ends the run before it starts
    if args.glycan_database:
        from candycrunch.utils import read_glycan_database
        try:
            args.glycan_database = [g for v in args.glycan_database for g in read_glycan_database(v if os.path.isfile(v) else [v])]
        except ValueError as e:
            parser.error(f'--glycan_database: {e}')
    # The transition list is read now, so that an entry it cannot read ends the run before it starts
    if args.transitions:
        from candycrunch.utils import read_transition_list
        try:
            args.transitions = read_transition_list(args.transitions)
        except ValueError as e:
            parser.error(f'--transitions: {e}')
    # wrap_inference takes a free reducing end as a custom label without mass, as the app does
    ends = ['custom' if m == 'unreduced' else m for m in ends]
    args.modification = (ends[0] if len(ends) == 1 else ends) if ends else None
    args_dict = {k:v for k, v in vars(args).items() if v is not None and k not in ('spectra_filepath', 'output', 'mode', 'filter_out', 'plot_glycans', 'composition_format', 'intra_cat_thresh', 'top_n_isomers', 'n_jobs', 'report', 'internal_standard', 'mirage')}
    # wrap_inference takes the ion mode from the sign of max_charge
    if args.mode or args.max_charge:
        args_dict['max_charge'] = abs(args.max_charge or 3) * (1 if args.mode == 'positive' else -1)
    if args.filter_out is not None:
        args_dict['filter_out'] = set(args.filter_out)
    if args.sialic_derivatization == 'MA':
        args_dict['sialic_derivatization'] = ('methylamide', 'methylamide')
    if args.reducing_end_variants is not None:
        args_dict['reducing_end_variants'] = {k: v for k, v in {'free': 0, 'ethyl glycoside': 'C2H4', 'glycosylamine': 'C5H4N2-O', 'glycosylaminitol': 'NH3-O', 'free glycosylamine': 'NH-O'}.items() if k.replace(' ', '_') in args.reducing_end_variants}
    # Imported only now: it loads the model, which --help and argument errors do not need, and every process of --n_jobs imports this module again
    from candycrunch.prediction import wrap_inference, wrap_inference_batch
    from candycrunch.references import add_references
    if len(filepaths) == 1:
        tables = [(args.output, wrap_inference(filepaths[0], n_jobs=args.n_jobs, **args_dict))]
        # (the settings the run's checks overrode, with the values it was processed with, for the MIRAGE report)
        args_dict |= (tables[0][1][0] if isinstance(tables[0][1], tuple) else tables[0][1]).attrs.get('overrides', {})
    else:
        # (a report annotates each glycan's spectrum, so it takes the batch's spectra, which the tables written keep only with --spectra)
        report_spectra = bool(args.report) and not args.spectra
        combined_batch, inference_dfs = wrap_inference_batch(filepaths, intra_cat_thresh=args.intra_cat_thresh, top_n_isomers=args.top_n_isomers, n_jobs=args.n_jobs,
                                                             **(args_dict | ({'spectra': True} if report_spectra else {})))
        # (the settings the batch's checks overrode, with the values its files were processed with, for the reports)
        args_dict |= combined_batch.attrs.get('overrides', {})
        stem, ext = os.path.splitext(args.output)
        tables = [(args.output, combined_batch)] + [(f'{stem}_{label}{ext}', df_out[0].drop(columns=['ms3', 'xic', 'confidence_terms'], errors='ignore') if report_spectra else df_out)
                                                    for label, df_out in inference_dfs.items()]
    for path, df_out in tables:
        if isinstance(df_out, tuple):
            # (without the MS1 integrations behind each abundance and the terms of each confidence, which only the app shows)
            df_out, spectra_out = df_out[0].drop(columns=['xic', 'confidence_terms'], errors='ignore'), df_out[1]
            # Rounded as in extract_spectra, which keeps every peak dictionary below Excel's 32,767-character cell limit
            df_out['peak_d'] = [{round(float(mz), 4): float(f'{i:.4g}') for mz, i in d.items()} if isinstance(d, dict) else d for d in spectra_out]
            if 'ms3' in df_out.columns:
                df_out['ms3'] = [[(round(p, 4), {round(float(mz), 4): float(f'{i:.4g}') for mz, i in d.items()}) for p, d in x] if isinstance(x, list) else x for x in df_out['ms3']]
        # Per-file tables are indexed by m/z; the combined feature table has a plain row index that is not worth writing
        df_flat = add_references(df_out.reset_index() if df_out.index.name else df_out)
        if 'composition' in df_flat.columns:
            df_flat['composition'] = [format_composition(c, args.composition_format) for c in df_flat['composition']]
        if path.endswith('.csv'):
            df_flat.to_csv(path, index=False)
        if args.plot_glycans and 'top1_pred' in df_flat.columns:
            from glycowork.motif.draw import plot_glycans_excel
            plot_glycans_excel(df_flat, os.path.splitext(path)[0] + '.xlsx', glycan_col_num='top1_pred')
        elif path.endswith('.xlsx'):
            write_excel(df_flat, path)
    if args.report and combined_batch.empty:
        print(f'No report written to {args.report}: no run of the batch has a glycan peak.')
    elif args.report:
        from candycrunch.reporting import glycan_report
        modification, sample_prep, classes = args_dict.get('modification') or 'reduced', args_dict.get('sample_prep') or 'underivatized', args_dict['glycan_class']
        ends = [(f"label of {args_dict['mass_tag']:g} Da" if args_dict.get('mass_tag') else 'unreduced') if e == 'custom' else e for e in (modification if isinstance(modification, list) else [modification])]
        settings = {'glycan class': ' and '.join(classes if isinstance(classes, list) else [classes]), 'reducing end': ' and '.join(ends), 'sample preparation': sample_prep,
                    'LC': args.lc or 'PGC'}
        glycan_report(combined_batch, inference_dfs, args.report, spectra_filepaths=filepaths, standards=standards, modification=modification,
                      sample_prep=sample_prep, settings=settings, mass_tag=args_dict.get('mass_tag'), sialic_derivatization=args_dict.get('sialic_derivatization'))
    if args.mirage:
        from candycrunch.reporting import mirage_report
        if len(filepaths) == 1:
            mirage_report({os.path.splitext(os.path.basename(filepaths[0].rstrip('/\\')))[0]: tables[0][1]}, args.mirage, settings=args_dict, files=filepaths)
        else:
            mirage_report(inference_dfs, args.mirage, features=combined_batch, settings=args_dict | {'intra_cat_thresh': args.intra_cat_thresh, 'top_n_isomers': args.top_n_isomers}, files=filepaths)

if __name__ == '__main__':
    main()
