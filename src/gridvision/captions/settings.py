"""Small typed caption configuration and protected source destinations."""

from dataclasses import asdict, dataclass, fields

REPOSITORIES = {
    "blip-base": "Salesforce/blip-image-captioning-base",
    "florence-base": "microsoft/Florence-2-base",
    "florence-large": "microsoft/Florence-2-large",
    "qwen-3b": "Qwen/Qwen2.5-VL-3B-Instruct",
}
QWEN_PROMPT = (
    "Describe the visible racing car in English, focusing on colors, patterns, bodywork "
    "and visible aerodynamic components. Describe only what is visible; omit names, brands "
    "and identities."
)


@dataclass(frozen=True)
class CaptionSettings:
    release_dir: str = "data/manifests/2e499524895fae75035d0722"
    work_dir: str = "data/interim/captions"
    manifest_dir: str = "data/manifests/captions"
    asset_dir: str = ".cache/huggingface"
    rules_file: str = "configs/caption-identifiers.yaml"
    review_file: str = "data/reviews/captions/pilot.jsonl"
    per_stratum: int = 5
    max_new_tokens: int = 96
    max_batch_size: int = 4
    task: str = "<DETAILED_CAPTION>"

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.keys() - {f.name for f in fields(cls)}:
            raise ValueError("Invalid/unknown captioning fields")
        for key, value in data.items():
            if key in ("per_stratum", "max_new_tokens", "max_batch_size"):
                if type(value) is not int or value < 1:
                    raise ValueError(f"Invalid captioning.{key}")
            elif not isinstance(value, str) or not value:
                raise ValueError(f"Invalid captioning.{key}")
        result = cls(**data)
        if result.max_batch_size not in (1, 2, 4) or result.max_new_tokens > 512:
            raise ValueError("Unsupported caption batch size or generation limit")
        if result.task not in ("<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>", "<CAPTION>"):
            raise ValueError("Unsupported captioning.task")
        return result

    def as_dict(self):
        return asdict(self)


def output_path(config, value):
    import json

    output = config.output_path(value)
    source = (config.project_root / config.captioning.release_dir).resolve()
    protected = [source]
    if (source / "release.json").exists():
        record = json.loads((source / "release.json").read_text())
        protected.append((config.project_root / record["artifact_root"]).resolve())
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError("Caption output intersects frozen dataset release")
    return output


def paths(config):
    settings = config.captioning
    if settings is None:
        raise ValueError("Captioning requires configs/captions.yaml")
    output_path(config, config.run_root)
    return {
        name: output_path(config, getattr(settings, name))
        for name in ("work_dir", "manifest_dir", "asset_dir")
    }
