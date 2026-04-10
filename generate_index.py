"""
Generate model.safetensors.index.json by reading the safetensor shard headers.
This is needed when Google Drive splits the download into separate files.
"""
import json
from pathlib import Path
from safetensors import safe_open

MODEL_DIR = Path(__file__).parent / "backend" / "medquad_flan_t5_finetuned"

shards = sorted(MODEL_DIR.glob("model-*.safetensors"))
print(f"Found {len(shards)} shards: {[s.name for s in shards]}")

weight_map = {}
total_size = 0

for shard in shards:
    with safe_open(str(shard), framework="pt") as f:
        keys = f.keys()
        for key in keys:
            weight_map[key] = shard.name
            tensor = f.get_tensor(key)
            total_size += tensor.numel() * tensor.element_size()
    print(f"  {shard.name}: {len(keys)} tensors")

index = {
    "metadata": {"total_size": total_size},
    "weight_map": weight_map,
}

out_path = MODEL_DIR / "model.safetensors.index.json"
with open(out_path, "w") as f:
    json.dump(index, f, indent=2)

print(f"\n✓ Created {out_path}")
print(f"  Total tensors: {len(weight_map)}")
print(f"  Total size: {total_size / 1e9:.2f} GB")
