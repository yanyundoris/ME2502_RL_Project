"""Export a completed packed EuroBERT epoch for full-context inference."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from laya.common import build_model
from laya.eurobert import prepare_tokenizer
from research.training.eurobert.data import save_checkpoint


def export(checkpoint, out):
    if out.exists():
        raise FileExistsError(out)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    if saved['format'] != 'laya-eurobert-packed-training-v1' or not saved['completed_epochs']:
        raise ValueError('Expected a completed packed EuroBERT epoch')
    config = dict(backbone='eurobert', encoder=saved['config']['base'], head_layers=2,
                  option_layout='sequential', context_policy='backbone', amp_dtype='fp16',
                  training_checkpoint=str(checkpoint.resolve()), temperature=[1., 1., 1.],
                  temperature_by_options={})
    model = build_model(config, pretrained=False)
    model.load_state_dict(saved['model'], strict=True)
    tokenizer = prepare_tokenizer(str(checkpoint.parent / 'tokenizer'))
    with TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / 'sdk'
        save_checkpoint(model, tokenizer, config, staging)
        staging.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.out)


if __name__ == '__main__':
    main()
