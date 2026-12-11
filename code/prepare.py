"""Download public GSM8K files on demand, validate bytes and the frozen split."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
# Each method is (display name, updates per bank, training tasks).
ARMS = {
    'reuse-equal-updates': ('Reuse, equal updates', 4, 16),
    'reuse-equal-tasks': ('Reuse, equal tasks', 4, 64),
    'fresh': ('Fresh', 1, 64),
    'momentum': ('Momentum', 4, 16),
}
SEEDS = (651101, 651102, 651103)
BANK_TASKS = 4
ANSWERS_PER_TASK = 4
TEST_ANSWERS = 2
TEST_SEED = 64510000
TRAIN_HASH='17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'


def load_saved_data(name):
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    return json.loads(verify_file(ROOT/name,manifest[name]))


def check_splits():
    s=load_saved_data('data/splits.json')
    train,test=s['training_ids'],s['test_ids']
    for ids,count in [(train,64),(test,32)]:
        if len(ids)!=count or len(set(ids))!=count or any(type(i) is not int or not 0<=i<7473 for i in ids):
            raise ValueError('Invalid split IDs')
    if set(train)&set(test):
        raise ValueError('Training and held-out IDs overlap')
    return s


def verify_file(path,digest):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError(f'Checksum mismatch: {path}')
    return data


def load_dataset():
    path=ROOT/'workspace/dataset/train.jsonl'
    return [json.loads(line) for line in verify_file(path,TRAIN_HASH).splitlines()]


def check_questions(splits,rows):
    indices=splits['training_ids']+splits['test_ids']
    questions={' '.join(rows[i]['question'].casefold().split()) for i in indices}
    if len(questions)!=len(indices):
        raise ValueError('Duplicate question in the selected panels')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--download',action='store_true')
    a=p.parse_args()
    splits=check_splits()
    if a.download:
        dest=ROOT/'workspace/dataset'
        dest.mkdir(parents=True,exist_ok=True)
        path=dest/'train.jsonl'
        if not path.exists():
            url='https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl'
            with urllib.request.urlopen(url,timeout=60) as response:
                data=response.read()
            if hashlib.sha256(data).hexdigest()!=TRAIN_HASH:
                raise ValueError('Unexpected GSM8K training data')
            path.write_bytes(data)
        check_questions(splits,load_dataset())
    print('Split checks passed.')


if __name__=='__main__':main()
