from pathlib import Path

from defectslerp.diffusion.lora import prompt_for_defect
from defectslerp.orchestration.lora_stage import split_path_for_seed


def test_prompt_for_defect_uses_class_name() -> None:
    prompt = prompt_for_defect("broken_large")

    assert "bottle" in prompt
    assert "broken_large defect" in prompt


def test_split_path_for_seed() -> None:
    cfg = {"paths": {"data_root": "data"}, "data": {"category": "bottle"}}

    assert split_path_for_seed(cfg, 42) == Path("data/splits/bottle/seed_42.json")
