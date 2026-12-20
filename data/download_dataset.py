"""Download official NuInsSeg ZIP files using Zenodo metadata and verify checksums."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile


def main():
    """Download and safely extract archives into the ignored raw-data directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).parent/'raw')
    args = parser.parse_args()
    root = args.root.resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Choose an empty download directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    with urlopen('https://zenodo.org/api/records/10518968', timeout=60) as response:
        record = json.load(response)
    files = [f for f in record['files'] if f['key'].lower().endswith('.zip')]
    if not files:
        raise RuntimeError('No ZIP archives in official record')
    for item in files:
        name = Path(item['key']).name
        target = root/name
        algorithm, expected = item['checksum'].split(':', 1)
        digest = hashlib.new(algorithm)
        partial = target.with_suffix('.zip.part')
        with urlopen(item['links']['self'], timeout=120) as response, partial.open('wb') as out:
            while chunk := response.read(1024*1024):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected or partial.stat().st_size != item['size']:
            partial.unlink()
            raise RuntimeError(f'Checksum or size mismatch: {name}')
        partial.replace(target)
        with zipfile.ZipFile(target) as archive:
            for member in archive.infolist():
                if not (root/member.filename).resolve().is_relative_to(root):
                    raise ValueError('Unsafe archive path')
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Archive symlink not allowed')
            archive.extractall(root)
        print(f'Verified and extracted {name}')


if __name__ == '__main__':
    main()
