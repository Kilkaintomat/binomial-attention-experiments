"""Select the published November checkpoints by provenance, then verify the backup."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')
    tmp.replace(path)


ROOT = Path('transfer_runs')
PROTOCOL = Path('configs/maze_transfer/protocol.json')
ORIGINAL = ROOT / 'stock' / 'data' / '3b11855ba2d50c0e'


def restore(backup):
    campaign = backup / 'backup/full-campaign'
    protocol = read(PROTOCOL)
    rows = list(csv.DictReader(Path('results/updates_20261129/new_controls_per_seed.csv').open()))
    runs = list(csv.DictReader(Path('results/updates_20261129/runs.csv').open()))
    weights = []
    ORIGINAL.mkdir(parents=True, exist_ok=True)
    source = backup / 'backup/initial-pilot/artifacts/data' / ORIGINAL.name
    mf = read(source/'manifest.json')
    assert mf['data_hash'] == protocol['original_data_hash']
    for name, checksum in mf['files'].items():
        assert sha(source/name) == checksum
        shutil.copy2(source/name, ORIGINAL/name)
    shutil.copy2(source/'manifest.json', ORIGINAL/'manifest.json')
    for seed in protocol['seeds']:
        for model, key in [('F4-graph','learned'), ('F4-uniform','uniform_trained'), ('R64-one','R64-one')]:
            recurrent = model == 'R64-one'
            group = f'maze-{"R64-" if recurrent else ""}seed{seed}'
            verified = read(backup / f'manifests/backup-group-{group}-completed.json')['files']
            evaluation = campaign / 'evaluations' / group.replace('-', '_')
            meta = evaluation / ('summary.json' if recurrent else f'{key}.json')
            recorded = read(meta)
            prov = recorded['provenance']
            cfg = prov['checkpoint_config']
            result = prov['training_result']
            publication = next(row for row in rows if row['task']=='maze' and row['method']==key and int(row['seed'])==seed)
            assert sha(evaluation/'summary.json') == publication['evidence_sha256']
            assert sha(meta) == verified[str(meta.relative_to(campaign))]['sha256']
            assert int(publication['best_step']) == prov['best_step']
            assert abs(float(publication['value_pct']) / 100 - recorded['solved_rate']) < 1e-10
            matches = [k for k,v in verified.items() if k.endswith('/checkpoint_best.pt') and v['sha256']==prov['checkpoint_sha256']]
            assert len(matches) == 1
            checkpoint = campaign/matches[0]
            orig_dir = checkpoint.parent
            assert sha(checkpoint) == prov['checkpoint_sha256']
            assert read(orig_dir/'config.json') == cfg == result['config'] and read(orig_dir/'result.json') == result
            run = next(r for r in runs if r['task']=='maze' and int(r['seed'])==seed and r['method']==('recurrent' if recurrent else 'binomial') and r['routing']==cfg.get('routing','learned'))
            assert sha(orig_dir/'result.json') == run['evidence_sha256']
            assert result['step']==30000 and result['status']=='completed' and result['data_hash']==mf['data_hash']
            assert cfg['seed']==seed and cfg['hops']==16 and cfg['size']==8 and cfg['data_seed']==20261009
            assert cfg.get('routing','learned') == ('uniform' if model=='F4-uniform' else 'learned')
            assert (not recurrent or cfg['recurrent_steps']==64)
            dest = ROOT/'origin'/model/f'seed_{seed}'
            dest.mkdir(parents=True, exist_ok=True)
            for name in ('checkpoint_best.pt','config.json','result.json'):
                shutil.copy2(orig_dir/name,dest/name)
            pred = evaluation / ('predictions.npz' if recurrent else f'{key}.npz')
            assert sha(pred)==verified[str(pred.relative_to(campaign))]['sha256']
            shutil.copy2(pred,dest/'predictions.npz')
            row = dict(model=model,seed=seed,source='november-20261129-restored',archived_path=matches[0],
                       checkpoint_sha256=sha(checkpoint),checkpoint_step=prov['best_step'],source_sha256=prov['source_sha256'],
                       training_commit=result['commit'],config_hash=result['config_hash'],data_hash=mf['data_hash'],
                       train_file_sha256=mf['files']['train.npz'],test_file_sha256=mf['files']['test.npz'],
                       historical_solved=recorded['solved_rate'],historical_vertex_f1=recorded['vertex_f1'],
                       archived_predictions_sha256=sha(pred),result_sha256=sha(orig_dir/'result.json'),
                       publication_evidence_sha256=publication['evidence_sha256'],routing=cfg.get('routing','learned'))
            save(dest/'provenance.json',row)
            weights.append(row)
    save(ROOT/'origin/weights.json',weights)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('backup',type=Path)
    restore(p.parse_args().backup)
