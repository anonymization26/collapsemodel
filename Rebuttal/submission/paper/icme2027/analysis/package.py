"""Make the English-only LaTeX project for a standard TeX Live installation."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

BASE = Path(__file__).resolve().parent.parent
STEM = 'one_round_image_source_selection'


def collect():
    names = [STEM + '.tex', 'references.bib', 'IEEEtran.bst', 'ieeeconf.cls', 'IEEEtran.cls']
    for directory, suffix in [('figures', 'pdf'), ('tables', 'tex')]:
        parts = sorted((BASE / directory).glob('*.' + suffix))
        assert len(parts) == (5 if directory == 'figures' else 6)
        names.extend(f.relative_to(BASE).as_posix() for f in parts)
    return names


def package():
    files = collect()
    path = BASE / (STEM + '_latex.zip')
    with ZipFile(path, 'w', compression=ZIP_DEFLATED, compresslevel=9) as z:
        for name in files:
            meta = ZipInfo(name)
            meta.external_attr = 0o100644 << 16
            meta.compress_type = ZIP_DEFLATED
            z.writestr(meta, (BASE / name).read_bytes())
    with ZipFile(path) as z:
        assert z.testzip() is None and z.namelist() == files
        for name in files:
            assert z.read(name) == (BASE / name).read_bytes()
    print(f'English source archive verified ({len(files)} files).')


if __name__ == '__main__':
    package()
