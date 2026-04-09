#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Sequence


DEFAULT_PREFIXES = [
    'model.qwen2_model.query_768',
    'model.qwen2_model.query_1024',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Verify that only the intended DeepSeek-OCR-2 causal learnable query parameters are trainable.')
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Model path or Hugging Face model id. Prefer the same value you pass to `swift sft --model`.')
    parser.add_argument(
        '--trainable-prefixes',
        nargs='+',
        default=DEFAULT_PREFIXES,
        help='Parameter prefixes to keep trainable. Matching follows ms-swift `trainable_parameters` semantics.')
    parser.add_argument(
        '--strict',
        action='store_true',
        help='Exit with non-zero status if any prefix does not match a parameter, or if extra parameters remain trainable.'
    )
    return parser.parse_args()


def set_requires_grad(named_params: Iterable, trainable_prefixes: Sequence[str]) -> List[str]:
    matched = []
    prefixes = tuple(trainable_prefixes)
    for _, param in named_params:
        param.requires_grad = False
    for name, param in named_params:
        if name.startswith(prefixes):
            param.requires_grad = True
            matched.append(name)
    return matched


def summarize_matches(param_names: Sequence[str], matched_names: Sequence[str], prefixes: Sequence[str]) -> int:
    print('Matched trainable parameters:')
    if matched_names:
        for name in matched_names:
            print(f'  - {name}')
    else:
        print('  - <none>')

    missing_prefixes = []
    for prefix in prefixes:
        if not any(name.startswith(prefix) for name in param_names):
            missing_prefixes.append(prefix)

    print('\nPrefix coverage:')
    for prefix in prefixes:
        status = 'OK' if prefix not in missing_prefixes else 'MISSING'
        print(f'  - {status}: {prefix}')

    return len(missing_prefixes)


def try_meta_model_verification(model_name_or_path: str, trainable_prefixes: Sequence[str]) -> int:
    try:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
    except Exception as exc:
        print(f'[warn] Unable to import verification dependencies: {type(exc).__name__}: {exc}')
        return 2

    try:
        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        auto_map = getattr(config, 'auto_map', None) or {}
        class_ref = auto_map.get('AutoModelForCausalLM') or auto_map.get('AutoModel')
        if isinstance(class_ref, (list, tuple)):
            class_ref = class_ref[0]

        if class_ref:
            model_cls = get_class_from_dynamic_module(class_ref, model_name_or_path)
            print(f'[info] Using dynamic model class: {model_cls.__name__}')
            with init_empty_weights():
                model = model_cls(config)
        else:
            print('[info] Using AutoModelForCausalLM.from_config fallback')
            with init_empty_weights():
                model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    except Exception as exc:
        print(f'[warn] Unable to build model on meta device: {type(exc).__name__}: {exc}')
        return 2

    named_params = list(model.named_parameters())
    param_names = [name for name, _ in named_params]
    matched_names = set_requires_grad(named_params, trainable_prefixes)
    missing_count = summarize_matches(param_names, matched_names, trainable_prefixes)

    trainable_names = [name for name, param in named_params if getattr(param, 'requires_grad', False)]
    extra_trainables = [name for name in trainable_names if not name.startswith(tuple(trainable_prefixes))]

    total_params = len(param_names)
    print('\nMeta-model verification:')
    print(f'  - Total parameters: {total_params}')
    print(f'  - Trainable parameters after freeze+unfreeze: {len(trainable_names)}')
    print(f'  - Extra trainable parameters: {len(extra_trainables)}')

    if extra_trainables:
        print('Extra trainable parameters:')
        for name in extra_trainables:
            print(f'  - {name}')

    return 0 if missing_count == 0 and not extra_trainables else 1


def find_index_json(model_name_or_path: str) -> Path | None:
    model_path = Path(model_name_or_path)
    if model_path.is_dir():
        candidate = model_path / 'model.safetensors.index.json'
        if candidate.exists():
            return candidate
        return None
    return None


def fallback_index_verification(model_name_or_path: str, trainable_prefixes: Sequence[str]) -> int:
    index_path = find_index_json(model_name_or_path)
    if index_path is None:
        print('[warn] Could not find local `model.safetensors.index.json` for fallback verification.')
        print('[warn] Run this script in the same environment where `swift sft` works for full verification.')
        return 2

    with index_path.open() as f:
        weight_map = json.load(f)['weight_map']

    param_names = list(weight_map.keys())
    matched_names = [name for name in param_names if name.startswith(tuple(trainable_prefixes))]
    missing_count = summarize_matches(param_names, matched_names, trainable_prefixes)

    print('\nIndex-only verification:')
    print('  - This confirms parameter names exist in the checkpoint index.')
    print('  - It does not instantiate the model, so it cannot inspect live `requires_grad` flags.')
    print(f'  - Indexed parameters: {len(param_names)}')

    return 0 if missing_count == 0 else 1


def main() -> int:
    args = parse_args()

    print('Target trainable prefixes:')
    for prefix in args.trainable_prefixes:
        print(f'  - {prefix}')
    print()

    result = try_meta_model_verification(args.model, args.trainable_prefixes)
    if result == 2:
        result = fallback_index_verification(args.model, args.trainable_prefixes)

    if result == 0:
        print('\nVerification passed.')
    elif result == 1:
        print('\nVerification failed.')
    else:
        print('\nVerification incomplete.')

    if args.strict:
        return 0 if result == 0 else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
