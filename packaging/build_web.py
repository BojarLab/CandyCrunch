"""Builds the in-browser CandyCrunch (web/) into a folder for GitHub Pages: the page, the wheels it installs (this checkout's candycrunch, glycowork) and
the example run. Run by .github/workflows/pages.yml; locally, e.g. python packaging/build_web.py _site --glycowork ../glycowork, then serve _site"""
import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description = 'Build the in-browser CandyCrunch site')
parser.add_argument('out', help = 'folder to build the site into (replaced)')
# The glycowork CI tests against by default; a release builds PyPI's (--glycowork glycowork)
parser.add_argument('--glycowork', default = 'glycowork @ git+https://github.com/BojarLab/glycowork.git@dev', help = 'pip requirement or path of the glycowork to build')
args = parser.parse_args()
out = pathlib.Path(args.out)
# Replaced only if it is empty or an earlier build: a slip such as . would delete everything in it
if out.exists() and any(out.iterdir()) and not (out / 'wheels' / 'manifest.json').exists():
    sys.exit(f'{out} is neither empty nor an earlier site build; give a new folder')
shutil.rmtree(out, ignore_errors = True)
shutil.copytree(ROOT / 'web', out)
wheels = out / 'wheels'
subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--wheel-dir', str(wheels), str(ROOT), args.glycowork], check = True)
# Installed in this order by the page's worker (micropip takes their other dependencies from Pyodide and PyPI)
names = sorted((p.name for p in wheels.glob('*.whl')), key = lambda n: n.startswith('candycrunch'))
if len(names) != 2:
    sys.exit(f'expected the candycrunch and glycowork wheels, got {names}')
# micropip does not backtrack: it takes the newest release of each requirement as it meets it, which fails where that release needs a version of another
# package an earlier requirement excluded (viscose 0.4.2 needs glycorender>=0.7.0, which glycowork 1.12.1's glycorender~=0.6.1 excludes). pip resolves the
# wheels' dependencies here for Pyodide's Python, and the page's micropip takes the pure-Python packages that come from PyPI, not Pyodide, at pip's versions
# (as constraints, which apply only to the packages it reaches with the browser's markers: none of torch's, which pip resolves on this platform)
pyodide = re.search(r'pyodide/(v[\d.]+)/full/', (ROOT / 'web' / 'worker.js').read_text(encoding = 'utf-8')).group(1)
with urllib.request.urlopen(f'https://cdn.jsdelivr.net/pyodide/{pyodide}/full/pyodide-lock.json') as response:
    lock = json.load(response)
report = out / 'report.json'
subprocess.run([sys.executable, '-m', 'pip', 'install', '--dry-run', '--ignore-installed', '--quiet', '--only-binary', ':all:', '--python-version',
                '.'.join(lock['info']['python'].split('.')[:2]), '--report', str(report)] + [str(wheels / n) for n in names], check = True)
resolved = [(re.sub(r'[-_.]+', '-', p['metadata']['name']).lower(), p['metadata']['version'], p['download_info']['url']) for p in json.loads(report.read_text(encoding = 'utf-8'))['install']]
report.unlink()
constraints = sorted(f'{n}=={v}' for n, v, url in resolved if n not in lock['packages'] and n not in ('candycrunch', 'glycowork') and url.endswith('-none-any.whl'))
(wheels / 'manifest.json').write_text(json.dumps({'wheels': names, 'constraints': constraints}))
(out / 'example').mkdir()
shutil.copy(ROOT / 'packaging' / 'self_test.mzML', out / 'example')
print(f'built {out}: {", ".join(names)}; from PyPI {", ".join(constraints)}')
