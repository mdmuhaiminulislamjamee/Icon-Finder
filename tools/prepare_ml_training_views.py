"""Prepare separate control/seek detectors and a content-form classifier.

This file is also shipped standalone at the root of each ML dataset ZIP.
Only the Python standard library is required to prepare the data.
"""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil


SPLITS = ('train', 'val', 'test')
SEEK_CLASSES = {'progress_bar', 'ad_progress_bar', 'playhead'}


def yaml_text(names):
    return 'train: images/train\nval: images/val\ntest: images/test\nnames:\n' + ''.join(
        f'  {i}: {name}\n' for i, name in enumerate(names))


def checked_path(root, value):
    path = (root/value).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path outside dataset root: {value}')
    return path


def read_inputs(root):
    classes = json.loads((root/'class_map.json').read_text(encoding='utf-8'))['classes']
    if len(classes) != len(set(classes)):
        raise ValueError('Duplicate class names')
    with (root/'split_manifest.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ids, groups, hashes, result = set(), {}, {}, []
    for row in rows:
        rid, split = row['record_id'], row['split']
        if rid in ids:
            raise ValueError(f'Duplicate record ID {rid}')
        ids.add(rid)
        if split not in SPLITS:
            continue
        if row['content_form'] not in {'full_video', 'short_video'}:
            raise ValueError(f'Unknown content form for {rid}')
        for mapping, key in ((groups, row['group_id']), (hashes, row['image_sha256'])):
            previous = mapping.setdefault(key, split)
            if previous != split:
                raise ValueError(f'Group or identical image crosses splits: {rid}')
        image = checked_path(root, row['image_path'])
        if sha256(image.read_bytes()).hexdigest() != row['image_sha256']:
            raise ValueError(f'Image checksum mismatch: {rid}')
        lines = checked_path(root, row['label_path']).read_text(encoding='utf-8').splitlines()
        labels = []
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f'Invalid YOLO line for {rid}')
            class_id = int(parts[0])
            x, y, width, height = map(float, parts[1:])
            if not 0 <= class_id < len(classes) or not all(math.isfinite(v) for v in (x,y,width,height)):
                raise ValueError(f'Invalid class or non-finite box for {rid}')
            if not (0 < width <= 1 and 0 < height <= 1 and
                    -1e-8 <= x-width/2 <= x+width/2 <= 1+1e-8 and
                    -1e-8 <= y-height/2 <= y+height/2 <= 1+1e-8):
                raise ValueError(f'Out-of-bounds box for {rid}')
            labels.append((class_id, parts[1:]))
        if len(labels) != int(row['boxes']):
            raise ValueError(f'Annotation count differs for {rid}')
        result.append((row, image, labels))
    if not result:
        raise ValueError('No eligible train/val/test images')
    return classes, result


def place_image(source, destination, *, copy_images):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not copy_images:
        try:
            os.link(source, destination)
            return 'hardlink'
        except OSError:
            pass
    shutil.copy2(source, destination)
    return 'copy'


def prepare(root, output, mode='all', *, copy_images=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    classes, entries = read_inputs(root)
    if output.exists():
        raise FileExistsError(f'Output exists; use a new directory: {output}')
    output.mkdir(parents=True)
    report = {'original_class_names': classes, 'views': {}}
    for role in ('controls', 'seek'):
        if mode not in {'all', role}:
            continue
        names = [name for name in classes if (name in SEEK_CLASSES) == (role == 'seek')]
        remap = {classes.index(name): i for i, name in enumerate(names)}
        folder = output/role
        folder.mkdir()
        for split in SPLITS:
            (folder/'images'/split).mkdir(parents=True)
            (folder/'labels'/split).mkdir(parents=True)
        (folder/'dataset.yaml').write_text(yaml_text(names), encoding='utf-8')
        mapping = [{'class_id':i,'class_name':name,'canonical_class_id':classes.index(name)}
                   for i, name in enumerate(names)]
        (folder/'class_map.json').write_text(json.dumps(mapping, indent=2)+'\n', encoding='utf-8')
        counts = Counter()
        for row, image, labels in entries:
            split, rid = row['split'], row['record_id']
            kind = place_image(image, folder/'images'/split/f'{rid}.png', copy_images=copy_images)
            filtered = [str(remap[class_id])+' '+' '.join(values)
                        for class_id, values in labels if class_id in remap]
            text = ''.join(line+'\n' for line in filtered)
            (folder/'labels'/split/f'{rid}.txt').write_text(text, encoding='utf-8')
            counts[f'{split}_images'] += 1
            counts[f'{split}_boxes'] += len(filtered)
            counts[f'{split}_empty_labels'] += not filtered
            counts[f'images_{kind}'] += 1
        report['views'][role] = {'classes':names, **dict(counts)}
    if mode in {'all', 'classifier'}:
        folder = output/'content_form'
        for split in SPLITS:
            for label in ('long', 'shorts'):
                (folder/split/label).mkdir(parents=True)
        counts = Counter()
        for row, image, _ in entries:
            label = 'long' if row['content_form']=='full_video' else 'shorts'
            kind = place_image(image, folder/row['split']/label/image.name, copy_images=copy_images)
            counts[f"{row['split']}_{label}"] += 1
            counts[f'images_{kind}'] += 1
        (folder/'class_map.json').write_text(json.dumps({'0':'long','1':'shorts'}, indent=2)+'\n',encoding='utf-8')
        report['views']['content_form'] = dict(counts)
        if len({row['content_form'] for row, _, _ in entries}) < 2:
            report['views']['content_form']['warning']='Only one content form is available; combine both forms before training a classifier.'
    (output/'preparation_report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--mode', choices=('all','controls','seek','classifier'), default='all')
    parser.add_argument('--copy-images', action='store_true', help='Make independent image copies instead of hardlinks')
    args = parser.parse_args()
    prepare(args.dataset, args.output or args.dataset/'training_views', args.mode, copy_images=args.copy_images)


if __name__=='__main__':
    main()
