"""Offline checks of the official dataset downloader using synthetic archives."""
import hashlib
import io
import json
import sys
import zipfile

import pytest
from data import download_dataset as downloader


def run_download(monkeypatch, root, member, corrupt=False):
    """Simulate metadata and archive responses without network access."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as archive:
        archive.writestr(member, b'example')
    payload = buf.getvalue()
    checksum = hashlib.md5(payload).hexdigest() if not corrupt else '0' * 32
    metadata = {'files': [{'key': 'NuInsSeg.zip', 'size': len(payload),
                          'checksum': 'md5:' + checksum,
                          'links': {'self': 'https://example.invalid/archive'}}]}
    monkeypatch.setattr(sys, 'argv', ['download_dataset.py', '--root', str(root)])
    monkeypatch.setattr(downloader, 'urlopen', lambda url, timeout: io.BytesIO(
        json.dumps(metadata).encode() if 'zenodo.org' in url else payload))
    downloader.main()


def test_valid_archive(monkeypatch, tmp_path):
    run_download(monkeypatch, tmp_path, 'NuInsSeg/sample.txt')
    assert (tmp_path / 'NuInsSeg/sample.txt').read_bytes() == b'example'


def test_bad_checksum(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match='Checksum'):
        run_download(monkeypatch, tmp_path, 'sample.txt', corrupt=True)
    assert not list(tmp_path.iterdir())


def test_unsafe_path(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='Unsafe'):
        run_download(monkeypatch, tmp_path, '../outside.txt')


def test_existing_data_preserved(monkeypatch, tmp_path):
    existing = tmp_path / 'existing.txt'
    existing.write_text('preserve')
    with pytest.raises(FileExistsError):
        run_download(monkeypatch, tmp_path, 'existing.txt')
    assert existing.read_text() == 'preserve'
