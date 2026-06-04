import argparse

from huggingface_hub import snapshot_download


DEFAULT_REPO_ID = "Qwen/Qwen3-14B-AWQ"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--local-dir", default="weights")
    args = parser.parse_args()

    path = snapshot_download(
        repo_id=args.repo_id,
        local_dir=args.local_dir,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "tokenizer*",
            "*.jinja",
        ],
    )
    print(f"{args.repo_id} weights downloaded to: {path}")


if __name__ == "__main__":
    main()
