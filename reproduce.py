"""Download or verify the canonical archive before reading any arrays."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

NAME = 'spatial_fields_fixed.npz'
URL = ('https://github.com/Sm-bello/Open-Benchmark-ML-Fidelity-Analysis-for-Rotating-Detonation-Engine'
       '/releases/download/v0.1.0-rc.1/' + NAME)
SHA = 'f98fc5ef8ad53b8ac7731c38de66a00a23f66dd5181d9ccc4b4118bb6e15ae81'
SIZE = 197768920


def verify(path):
    with path.open('rb') as source:
        if path.stat().st_size != SIZE or hashlib.file_digest(source, 'sha256').hexdigest() != SHA:
            raise ValueError(f'Incorrect archive size or SHA-256: {path}. Move it aside and retry.')


def download(path):
    print(f'Downloading {NAME} (198 MB)', flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / NAME
        with urlopen(URL, timeout=120) as response, partial.open('wb') as out:
            while block := response.read(1024 * 1024):
                if out.write(block) and out.tell() > SIZE:
                    raise ValueError('Download exceeds expected archive size')
        verify(partial)
        partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?', help='existing NPZ; omit for automatic download')
    args = parser.parse_args()
    path = args.archive or Path(NAME)
    try:
        if args.archive is None and not path.exists():
            download(path)
        else:
            verify(path)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\nManual download: {URL}\n')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    from rde_benchmarks import report
    report(path, real_only=12)


if __name__ == '__main__':
    main()
