"""Build the anonymous paper or the separate Chinese reading edition."""
import argparse
import os
from pathlib import Path
from shutil import copyfile
from subprocess import run

BASE = Path(__file__).resolve().parent
STEM = 'one_round_image_source_selection'


def build(chinese=False):
    env = dict(os.environ)
    local_packages = BASE / '.local-tex/tex'
    if local_packages.is_dir():
        env['TEXINPUTS'] = os.pathsep.join(['.', local_packages.as_posix() + '//',
                                             env.get('TEXINPUTS', '')])
    name = STEM + ('_zh' if chinese else '')
    target = BASE / '.build' / ('zh' if chinese else 'en')
    target.mkdir(parents=True, exist_ok=True)
    engine = 'xelatex' if chinese else 'pdflatex'
    cmd = ['latexmk', '-norc', '-xelatex' if chinese else '-pdf',
           '-interaction=nonstopmode', '-file-line-error', '-halt-on-error',
           f'-{engine}={engine} -no-shell-escape %O %S', f'-outdir={target}', name + '.tex']
    run(cmd, cwd=BASE, env=env, check=True)
    log = (target / (name + '.log')).read_text(errors='replace')
    for issue in ('Overfull', 'There were undefined', 'Missing character:',
                  'There were multiply-defined', 'Rerun to get cross-references right'):
        if issue in log:
            raise RuntimeError('Check typesetting log for ' + issue)
    if not chinese and '(6 pages,' not in log:
        print('Check the final PDF length. This draft was designed for six pages.')
    path = BASE / (name + '.pdf')
    copyfile(target / path.name, path)
    print('PDF:', path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zh', action='store_true', help='Typeset the Chinese companion with XeLaTeX')
    build(parser.parse_args().zh)
