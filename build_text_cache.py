import argparse
import json
import os
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--descriptions", help="JSON: image key -> reviewed description")
    source.add_argument("--text-dir", help="Directory containing semantic description TXT files")
    parser.add_argument("--model", required=True, help="Explicit CLIP model ID or local directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--feature-type", choices=("eos_hidden", "projected"), default="eos_hidden",
                        help="eos_hidden matches the original cliptxt.py representation")
    args = parser.parse_args()
    os.environ.setdefault("USE_TF", "0")
    from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_class = CLIPTextModel if args.feature_type == "eos_hidden" else CLIPTextModelWithProjection
    model = model_class.from_pretrained(args.model).eval().requires_grad_(False)
    source_path = Path(args.text_dir or args.descriptions)
    if args.text_dir:
        descriptions = {path.name: path.read_text(encoding="utf-8-sig")
                        for path in sorted(source_path.glob("*.txt"))}
    else:
        descriptions = json.loads(source_path.read_text(encoding="utf-8"))
    cache = {}
    with torch.inference_mode():
        for key, text in descriptions.items():
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid description: {key}")
            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                               max_length=model.config.max_position_embeddings, padding=True)
            outputs = model(**inputs)
            if args.feature_type == "eos_hidden":
                positions = inputs["attention_mask"].sum(-1) - 1
                features = outputs.last_hidden_state[torch.arange(len(positions)), positions]
            else:
                features = outputs.text_embeds
            feature = torch.nn.functional.normalize(features, dim=-1)[0].cpu()
            if feature.shape != (512,):
                raise ValueError("Use a CLIP model/feature type with 512-dimensional text features.")
            cache[str(key)] = feature
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output)
    output.with_suffix(".metadata.json").write_text(json.dumps(dict(
        model=args.model, feature_type=args.feature_type,
        max_tokens=model.config.max_position_embeddings, count=len(cache),
        descriptions=str(source_path.resolve())), indent=2), encoding="utf-8")
    print(f"Saved {len(cache)} semantic features to {output}")


if __name__ == "__main__":
    main()
