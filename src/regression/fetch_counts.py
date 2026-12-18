"""Retrieve the two machine count records for the archived Bell experiment."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import json


DATA = Path(__file__).resolve().parents[2] / 'data' / 'regression'


def fetch():
    protocol = json.loads((DATA / 'release_catalog' / 'grid_protocol.json').read_bytes())
    for device, expected in protocol['sha256_counts'].items():
        target = DATA / 'angles' / f'bell_sweep_{device}_raw.json'
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == expected:
            print(device, 'verified')
            continue
        url = protocol['source'] + 'data/' + target.name
        with urlopen(url, timeout=30) as response:
            content = response.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f'Unexpected checksum for {target.name}')
        with NamedTemporaryFile(dir=target.parent, delete=False, suffix='.partial') as temp:
            temp.write(content)
        Path(temp.name).replace(target)
        print(device, 'downloaded and verified')


if __name__ == '__main__':
    fetch()
