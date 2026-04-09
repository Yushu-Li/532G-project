import argparse
import gc
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault('MPLCONFIGDIR', '/tmp/mplconfig_deepseek_ocr2_attention')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset
from PIL import Image, ImageOps
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer


IMAGE_TOKEN = '<image>'
IMAGE_TOKEN_ID = 128815
BASE_MODEL_PATH = '/datasets/inference_scaling/hgface/hub/models--deepseek-ai--DeepSeek-OCR-2/snapshots/aaa02f3811945a91062062994c5c4a3f4c0af2b0'
FULL_MODEL_PATH = '/datasets/inference_scaling/532G/ms-swift/output/deepseek_ocr2_chartqa_full/v6-20260329-205933/checkpoint-884'
LORA_MODEL_PATH = '/datasets/inference_scaling/532G/ms-swift/output/deepseek_ocr2_chartqa_lora/v4-20260330-185444/checkpoint-884'
EVAL_RESULT_PATH = '/datasets/inference_scaling/532G/ms-swift/result/DeepSeek-OCR-2/eval_result/20260330-011041.jsonl'
CHARTQA_TEST_ARROW_PATH = '/datasets/inference_scaling/hgface/datasets/HuggingFaceM4___chart_qa/default/0.0.0/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5/chart_qa-test.arrow'


@dataclass
class PreparedSample:
    prompt: str
    pil_image: Image.Image
    image_np: np.ndarray
    input_ids: torch.Tensor
    images_seq_mask: torch.Tensor
    images_spatial_crop: torch.Tensor
    images_crop: torch.Tensor
    images_ori: torch.Tensor
    base_size: int
    image_size: int
    global_grid_size: int
    local_grid_size: int
    crop_width: int
    crop_height: int
    local_block_count: int
    global_token_count: int
    local_token_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval-result-jsonl', default=EVAL_RESULT_PATH)
    parser.add_argument('--base-model-path', default=BASE_MODEL_PATH)
    parser.add_argument('--full-model-path', default=FULL_MODEL_PATH)
    parser.add_argument('--lora-model-path', default=LORA_MODEL_PATH)
    parser.add_argument('--chartqa-test-arrow', default=CHARTQA_TEST_ARROW_PATH)
    parser.add_argument('--output-dir',
                        default='/datasets/inference_scaling/532G/ms-swift/result/deepseek_ocr2_chartqa_attention_compare')
    parser.add_argument('--num-samples', type=int, default=20)
    parser.add_argument('--attn-impl', choices=['eager', 'sdpa'], default='eager')
    parser.add_argument('--base-size', type=int, default=1024)
    parser.add_argument('--image-size', type=int, default=768)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--layer-index', type=int, default=-1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--model-order', default='vanilla,lora,full')
    parser.add_argument('--save-full-attentions', action='store_true')
    return parser.parse_args()


def ensure_writable_env(output_dir: Path) -> None:
    mpl_dir = output_dir / '.mplconfig'
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(mpl_dir))


def pil_to_model_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)


def find_closest_aspect_ratio(aspect_ratio: float,
                              target_ratios: List[Tuple[int, int]],
                              width: int,
                              height: int,
                              image_size: int) -> Tuple[int, int]:
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image: Image.Image,
                       min_num: int = 2,
                       max_num: int = 6,
                       image_size: int = 768) -> Tuple[List[Image.Image], Tuple[int, int]]:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    crop_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * crop_ratio[0]
    target_height = image_size * crop_ratio[1]
    blocks = crop_ratio[0] * crop_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    return processed_images, crop_ratio


def extract_question(record: Dict) -> str:
    content = record['infer_request']['messages'][0]['content']
    for item in content:
        if item['type'] == 'text':
            return item['text']
    raise ValueError('Failed to parse question from eval_result entry.')


def canonicalize_question(question: str) -> str:
    question = question.strip()
    marker = '\nAnswer the question using a single word or phrase.'
    if marker in question:
        question = question.split(marker, 1)[0]
    return question.strip()


def build_prompt(question: str) -> str:
    return f'{IMAGE_TOKEN}\n{question}'


def prepare_sample(tokenizer, question: str, image: Image.Image, base_size: int, image_size: int) -> PreparedSample:
    prompt = build_prompt(question)
    mean_color = (127, 127, 127)
    image_np = np.asarray(image, dtype=np.uint8)

    patch_size = 16
    downsample_ratio = 4
    local_grid_size = math.ceil((image_size // patch_size) / downsample_ratio)
    global_grid_size = math.ceil((base_size // patch_size) / downsample_ratio)

    if image.size[0] <= 768 and image.size[1] <= 768:
        crop_ratio = (1, 1)
        crop_images = []
    else:
        crop_images, crop_ratio = dynamic_preprocess(image, image_size=image_size)

    global_view = ImageOps.pad(image, (base_size, base_size), color=mean_color)
    global_tensor = pil_to_model_tensor(global_view).to(torch.bfloat16)

    local_block_count = 0
    if crop_ratio[0] > 1 or crop_ratio[1] > 1:
        local_block_count = len(crop_images)
        crop_tensors = [pil_to_model_tensor(crop).to(torch.bfloat16) for crop in crop_images]
        images_crop = torch.stack(crop_tensors, dim=0)
    else:
        images_crop = torch.zeros((1, 3, base_size, base_size), dtype=torch.bfloat16)

    global_token_count = global_grid_size * global_grid_size
    local_token_count = local_block_count * local_grid_size * local_grid_size

    text_splits = prompt.split(IMAGE_TOKEN)
    tokenized: List[int] = []
    images_seq_mask: List[bool] = []

    for text_sep in text_splits[:-1]:
        piece = tokenizer.encode(text_sep, add_special_tokens=False)
        tokenized.extend(piece)
        images_seq_mask.extend([False] * len(piece))

        image_tokens = [IMAGE_TOKEN_ID] * global_token_count + [IMAGE_TOKEN_ID]
        if local_block_count > 0:
            image_tokens += [IMAGE_TOKEN_ID] * local_token_count
        tokenized.extend(image_tokens)
        images_seq_mask.extend([True] * len(image_tokens))

    last_piece = tokenizer.encode(text_splits[-1], add_special_tokens=False)
    tokenized = [tokenizer.bos_token_id] + tokenized + last_piece
    images_seq_mask = [False] + images_seq_mask + [False] * len(last_piece)

    input_ids = torch.tensor(tokenized, dtype=torch.long)
    images_ori = global_tensor.unsqueeze(0)
    images_spatial_crop = torch.tensor([[crop_ratio[0], crop_ratio[1]]], dtype=torch.long)
    return PreparedSample(
        prompt=prompt,
        pil_image=image,
        image_np=image_np,
        input_ids=input_ids,
        images_seq_mask=torch.tensor(images_seq_mask, dtype=torch.bool),
        images_spatial_crop=images_spatial_crop,
        images_crop=images_crop,
        images_ori=images_ori,
        base_size=base_size,
        image_size=image_size,
        global_grid_size=global_grid_size,
        local_grid_size=local_grid_size,
        crop_width=crop_ratio[0],
        crop_height=crop_ratio[1],
        local_block_count=local_block_count,
        global_token_count=global_token_count,
        local_token_count=local_token_count,
    )


def load_records(jsonl_path: Path, limit: int) -> List[Dict]:
    records = []
    with jsonl_path.open('r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx >= limit:
                break
            records.append(json.loads(line))
    return records


def load_chartqa_test_dataset(arrow_path: Path) -> Dataset:
    return Dataset.from_file(str(arrow_path))


def build_chartqa_lookup(dataset: Dataset) -> Dict[str, List[Dict]]:
    lookup: Dict[str, List[Dict]] = {}
    for row in dataset:
        query = row['query']
        image = row['image']
        if image.mode != 'RGB':
            image = image.convert('RGB')
        lookup.setdefault(query, []).append({
            'query': query,
            'image': image,
            'label': row['label'],
            'human_or_machine': row['human_or_machine'],
        })
    return lookup


def resolve_layer_index(layer_index: int, num_layers: int) -> int:
    return layer_index if layer_index >= 0 else num_layers + layer_index


def load_variant(name: str, args: argparse.Namespace):
    common_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation=args.attn_impl,
    )
    if name == 'vanilla':
        model = AutoModel.from_pretrained(args.base_model_path, **common_kwargs)
    elif name == 'full':
        model = AutoModel.from_pretrained(args.full_model_path, **common_kwargs)
    elif name == 'lora':
        base_model = AutoModel.from_pretrained(args.base_model_path, **common_kwargs)
        model = PeftModel.from_pretrained(
            base_model,
            args.lora_model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        model = model.merge_and_unload()
    else:
        raise ValueError(f'Unsupported variant: {name}')

    model.eval()
    model.to(args.device)
    return model


def to_device(sample: PreparedSample, device: str):
    return dict(
        input_ids=sample.input_ids.unsqueeze(0).to(device),
        images=[(sample.images_crop.to(device), sample.images_ori.to(device))],
        images_seq_mask=sample.images_seq_mask.unsqueeze(0).to(device),
        images_spatial_crop=sample.images_spatial_crop.to(device),
    )


@torch.inference_mode()
def generate_answer(model, tokenizer, sample: PreparedSample, max_new_tokens: int, device: str) -> Tuple[str, torch.Tensor]:
    model_inputs = to_device(sample, device)
    output_ids = model.generate(
        model_inputs['input_ids'],
        images=model_inputs['images'],
        images_seq_mask=model_inputs['images_seq_mask'],
        images_spatial_crop=model_inputs['images_spatial_crop'],
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )[0]
    prompt_len = sample.input_ids.shape[0]
    generated_ids = output_ids[prompt_len:].detach().cpu()
    if generated_ids.numel() > 0 and generated_ids[-1].item() == tokenizer.eos_token_id:
        generated_ids = generated_ids[:-1]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=False).replace('<｜end▁of▁sentence｜>', '').strip()
    return answer, generated_ids


@torch.inference_mode()
def collect_attention(model,
                      sample: PreparedSample,
                      generated_ids: torch.Tensor,
                      layer_index: int,
                      device: str,
                      save_full_attentions: bool) -> Dict:
    full_input_ids = torch.cat([sample.input_ids, generated_ids], dim=0)
    full_images_seq_mask = torch.cat(
        [sample.images_seq_mask, torch.zeros(generated_ids.shape[0], dtype=torch.bool)], dim=0)

    outputs = model(
        input_ids=full_input_ids.unsqueeze(0).to(device),
        attention_mask=torch.ones((1, full_input_ids.shape[0]), dtype=torch.long, device=device),
        images=[(sample.images_crop.to(device), sample.images_ori.to(device))],
        images_seq_mask=full_images_seq_mask.unsqueeze(0).to(device),
        images_spatial_crop=sample.images_spatial_crop.to(device),
        output_attentions=True,
        use_cache=False,
        return_dict=True,
    )

    all_attentions = tuple(attn.detach().cpu() for attn in outputs.attentions)
    num_layers = len(all_attentions)
    resolved_layer = resolve_layer_index(layer_index, num_layers)
    layer_attn = all_attentions[resolved_layer][0]

    prompt_len = sample.input_ids.shape[0]
    full_len = full_input_ids.shape[0]
    query_positions = torch.arange(prompt_len, full_len, dtype=torch.long)
    image_positions = torch.nonzero(full_images_seq_mask, as_tuple=False).squeeze(-1)
    if query_positions.numel() == 0:
        raise ValueError('No generated tokens available to analyze.')

    raw_query_to_image = torch.stack(
        [attn_layer[0][:, query_positions][:, :, image_positions] for attn_layer in all_attentions], dim=0)
    selected = layer_attn[:, query_positions][:, :, image_positions]

    if sample.local_token_count > 0:
        local_scores = selected[:, :, :sample.local_token_count].mean(dim=(0, 1))
        global_start = sample.local_token_count
    else:
        local_scores = torch.empty(0, dtype=selected.dtype)
        global_start = 0

    global_end = global_start + sample.global_token_count
    global_scores = selected[:, :, global_start:global_end].mean(dim=(0, 1))
    separator_score = selected[:, :, global_end:].mean().item() if selected.shape[-1] > global_end else 0.0

    global_grid_scores = global_scores.reshape(sample.global_grid_size, sample.global_grid_size)
    if sample.local_token_count > 0:
        local_grid_scores = local_scores.reshape(sample.local_block_count, sample.local_grid_size, sample.local_grid_size)
    else:
        local_grid_scores = torch.zeros((0, sample.local_grid_size, sample.local_grid_size), dtype=selected.dtype)

    result = {
        'prompt_len': prompt_len,
        'resolved_layer': resolved_layer,
        'query_positions': query_positions,
        'image_positions': image_positions,
        'query_to_image_all_layers': raw_query_to_image,
        'selected_layer_attention': selected,
        'global_grid_scores': global_grid_scores,
        'local_grid_scores': local_grid_scores,
        'separator_score': separator_score,
    }
    if save_full_attentions:
        result['full_attentions'] = all_attentions
    return result


def normalize_map(attn_map: np.ndarray) -> np.ndarray:
    attn_map = attn_map.astype(np.float32)
    if np.allclose(attn_map.max(), attn_map.min()):
        return np.zeros_like(attn_map, dtype=np.float32)
    return (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min())


def tensor_to_numpy(grid_scores) -> np.ndarray:
    if isinstance(grid_scores, torch.Tensor):
        return grid_scores.detach().to(torch.float32).cpu().numpy()
    return np.asarray(grid_scores, dtype=np.float32)


def build_global_heat(image_np: np.ndarray, global_grid_scores: torch.Tensor) -> np.ndarray:
    attn = normalize_map(tensor_to_numpy(global_grid_scores))
    attn_uint8 = np.clip(attn * 255.0, 0, 255).astype(np.uint8)
    heat = Image.fromarray(attn_uint8, mode='L').resize((image_np.shape[1], image_np.shape[0]), resample=Image.BILINEAR)
    return np.asarray(heat).astype(np.float32) / 255.0


def build_local_merged_heat(image_np: np.ndarray, sample: PreparedSample, local_grid_scores: torch.Tensor) -> np.ndarray:
    if sample.local_block_count == 0:
        return np.zeros((image_np.shape[0], image_np.shape[1]), dtype=np.float32)

    local = normalize_map(tensor_to_numpy(local_grid_scores))
    canvas_h = sample.crop_height * sample.local_grid_size
    canvas_w = sample.crop_width * sample.local_grid_size
    canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    for block_idx in range(sample.local_block_count):
        x_idx = block_idx % sample.crop_width
        y_idx = block_idx // sample.crop_width
        y0 = y_idx * sample.local_grid_size
        y1 = y0 + sample.local_grid_size
        x0 = x_idx * sample.local_grid_size
        x1 = x0 + sample.local_grid_size
        canvas[y0:y1, x0:x1] = local[block_idx]

    canvas_uint8 = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    heat = Image.fromarray(canvas_uint8, mode='L').resize((image_np.shape[1], image_np.shape[0]), resample=Image.BILINEAR)
    return np.asarray(heat).astype(np.float32) / 255.0


def build_overlay(image_np: np.ndarray, heat: np.ndarray, cmap_name: str = 'jet', alpha_scale: float = 0.45) -> np.ndarray:
    heat = np.asarray(heat, dtype=np.float32)
    if heat.shape != image_np.shape[:2]:
        raise ValueError('Heatmap size must match image size.')
    cmap = plt.get_cmap(cmap_name)
    colored = cmap(heat)[..., :3]
    image_float = image_np.astype(np.float32) / 255.0
    alpha = alpha_scale * np.abs(heat)[..., None]
    overlay = image_float * (1.0 - alpha) + colored * alpha
    return np.clip(overlay, 0.0, 1.0)


def build_delta_heat(local_heat: np.ndarray, global_heat: np.ndarray) -> np.ndarray:
    return np.asarray(local_heat, dtype=np.float32) - np.asarray(global_heat, dtype=np.float32)


def build_delta_overlay(image_np: np.ndarray, delta_heat: np.ndarray) -> np.ndarray:
    delta = np.asarray(delta_heat, dtype=np.float32)
    max_abs = float(np.max(np.abs(delta)))
    if max_abs < 1e-8:
        delta_norm = np.full_like(delta, 0.5, dtype=np.float32)
        magnitude = np.zeros_like(delta, dtype=np.float32)
    else:
        delta_norm = (delta / max_abs + 1.0) / 2.0
        magnitude = np.abs(delta) / max_abs
    cmap = plt.get_cmap('coolwarm')
    colored = cmap(delta_norm)[..., :3]
    image_float = image_np.astype(np.float32) / 255.0
    alpha = 0.55 * magnitude[..., None]
    overlay = image_float * (1.0 - alpha) + colored * alpha
    return np.clip(overlay, 0.0, 1.0)


def save_variant_comparison(output_path: Path,
                            sample_idx: int,
                            question: str,
                            image_np: np.ndarray,
                            overlays: Dict[str, np.ndarray],
                            title_suffix: str) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    axes[0].imshow(image_np)
    axes[0].set_title(f'Sample {sample_idx:02d}\nOriginal')
    axes[0].axis('off')

    ordered = ['vanilla', 'lora', 'full']
    for axis, variant in zip(axes[1:], ordered):
        axis.imshow(overlays[variant])
        axis.set_title(f'{variant}\n{title_suffix}'[:120])
        axis.axis('off')

    fig.suptitle(question[:220], fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_visual_comparisons(sample_dir: Path,
                            sample_idx: int,
                            question: str,
                            sample: PreparedSample,
                            variant_results: Dict[str, Dict]) -> None:
    global_overlays = {}
    local_overlays = {}
    delta_overlays = {}

    for variant, result in variant_results.items():
        global_heat = build_global_heat(sample.image_np, result['attention']['global_grid_scores'])
        local_heat = build_local_merged_heat(sample.image_np, sample, result['attention']['local_grid_scores'])
        delta_heat = build_delta_heat(local_heat, global_heat)

        global_overlays[variant] = build_overlay(sample.image_np, global_heat, cmap_name='jet', alpha_scale=0.45)
        local_overlays[variant] = build_overlay(sample.image_np, local_heat, cmap_name='jet', alpha_scale=0.45)
        delta_overlays[variant] = build_delta_overlay(sample.image_np, delta_heat)

    save_variant_comparison(sample_dir / 'compare_global.png', sample_idx, question, sample.image_np, global_overlays,
                            'global heatmap')
    save_variant_comparison(sample_dir / 'compare_local.png', sample_idx, question, sample.image_np, local_overlays,
                            'local merged heatmap')
    save_variant_comparison(sample_dir / 'compare_delta.png', sample_idx, question, sample.image_np, delta_overlays,
                            'local - global delta')


def save_raw_artifacts(output_dir: Path,
                       sample_idx: int,
                       question: str,
                       prompt: str,
                       variant_results: Dict[str, Dict]) -> None:
    sample_dir = output_dir / f'sample_{sample_idx:02d}'
    sample_dir.mkdir(parents=True, exist_ok=True)
    meta = {'question': question, 'prompt': prompt}
    (sample_dir / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    for variant, result in variant_results.items():
        artifact = {
            'answer': result['answer'],
            'generated_ids': result['generated_ids'],
            'prompt_len': result['attention']['prompt_len'],
            'resolved_layer': result['attention']['resolved_layer'],
            'query_positions': result['attention']['query_positions'],
            'image_positions': result['attention']['image_positions'],
            'query_to_image_all_layers': result['attention']['query_to_image_all_layers'],
            'selected_layer_attention': result['attention']['selected_layer_attention'],
            'global_grid_scores': result['attention']['global_grid_scores'],
            'local_grid_scores': result['attention']['local_grid_scores'],
            'separator_score': result['attention']['separator_score'],
        }
        if 'full_attentions' in result['attention']:
            artifact['full_attentions'] = result['attention']['full_attentions']
        torch.save(artifact, sample_dir / f'{variant}_raw_attention.pt')


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_writable_env(output_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path, trust_remote_code=True, local_files_only=True)
    variant_names = [item.strip() for item in args.model_order.split(',') if item.strip()]
    records = load_records(Path(args.eval_result_jsonl), args.num_samples)
    chartqa_lookup = build_chartqa_lookup(load_chartqa_test_dataset(Path(args.chartqa_test_arrow)))

    prepared_records = []
    for record in records:
        question = extract_question(record)
        lookup_key = canonicalize_question(question)
        matches = chartqa_lookup.get(lookup_key, [])
        if not matches:
            raise KeyError(f'Failed to find ChartQA image for question: {lookup_key}')
        match = matches.pop(0)
        prepared_records.append((question, prepare_sample(tokenizer, question, match['image'], args.base_size, args.image_size)))

    ordered = ['vanilla', 'lora', 'full']
    for sample_idx, (question, sample) in enumerate(prepared_records):
        sample_dir = output_dir / f'sample_{sample_idx:02d}'
        sample_dir.mkdir(parents=True, exist_ok=True)
        print(f'Processing sample {sample_idx + 1}/{len(prepared_records)}')

        for variant in variant_names:
            state_path = sample_dir / f'{variant}_state.pt'
            if state_path.exists():
                continue

            print(f'  Loading {variant} model...')
            model = load_variant(variant, args)
            try:
                print(f'  [{variant}] collecting attention')
                answer, generated_ids = generate_answer(model, tokenizer, sample, args.max_new_tokens, args.device)
                attention = collect_attention(
                    model,
                    sample,
                    generated_ids,
                    args.layer_index,
                    args.device,
                    args.save_full_attentions,
                )
                torch.save(
                    {
                        'question': question,
                        'prompt': sample.prompt,
                        'answer': answer,
                        'generated_ids': generated_ids,
                        'attention': attention,
                    },
                    state_path,
                )
            finally:
                del model
                torch.cuda.empty_cache()
                gc.collect()

        variant_results = {}
        for variant in ordered:
            state_path = sample_dir / f'{variant}_state.pt'
            if not state_path.exists():
                continue
            variant_results[variant] = torch.load(state_path, map_location='cpu')
        if set(variant_results) != set(ordered):
            print(f'Skipping sample {sample_idx:02d}: incomplete variant set.')
            continue
        save_raw_artifacts(output_dir, sample_idx, question, sample.prompt, variant_results)
        save_visual_comparisons(sample_dir, sample_idx, question, sample, variant_results)
        print(f'  Wrote plots for sample {sample_idx:02d}')

    print(f'Finished. Outputs saved to: {output_dir}')


if __name__ == '__main__':
    main()
