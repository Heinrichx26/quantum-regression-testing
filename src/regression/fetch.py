"""Deterministic sample of QOIN's released programs, preserving the exact QASM bytes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import random
import requests
import time

DATA = Path(__file__).resolve().parents[2] / 'data'
COMMIT = 'f973961663472f3685ed3717997964023fdb4343'
URL = 'https://raw.githubusercontent.com/AsmarMuqeet/QOIN/' + COMMIT + '/random_circuits/'
NUMBERS = random.Random(19764).sample(range(1000), 303)


def download(name):
    file = DATA / 'regression' / name
    if file.exists():
        return file
    for retry in range(4):
        try:
            response = requests.get(URL + name, timeout=18)
            response.raise_for_status()
            if not response.content.startswith(b'OPENQASM'):
                raise ValueError(name)
            file.write_bytes(response.content)
            return file
        except requests.RequestException:
            if retry == 3:
                raise
            time.sleep(1 + retry)


if __name__ == '__main__':
    count = {'smoke': 3, 'full': 103, 'holdout': 303}[sys.argv[1]]
    names = [f'P{i}{s}.qasm' for i in NUMBERS[:count] for s in ('', '_M1', '_M2', '_M3')]
    with ThreadPoolExecutor(6) as workers:
        downloaded = list(workers.map(download, names))
    with ZipFile(DATA / 'QOIN.tmp', 'w', ZIP_DEFLATED) as output:
        for path in downloaded:
            output.write(path, 'QOIN-main/random_circuits/' + path.name)
        output.comment = COMMIT.encode()
    (DATA / 'QOIN.tmp').replace(DATA / 'QOIN.zip')
    print(len(downloaded), 'files', NUMBERS[:3])
