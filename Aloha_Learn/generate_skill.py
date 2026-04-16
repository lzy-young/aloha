import os
from pathlib import Path

from skill_generator import SkillGenerator


def _default_output_path(trace_path: str) -> Path:
    trace_file = Path(trace_path)
    base = trace_file.stem
    if base.endswith("_trace"):
        base = base[: -len("_trace")]
    out_name = f"{base}_skill.json"

    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "Aloha_Act" / "skill_data" / out_name


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate a skill JSON from an existing trace JSON.")
    parser.add_argument("--trace", required=True, help="Path to *_trace.json file")
    parser.add_argument("--out", default="", help="Output path for skill JSON (optional)")
    parser.add_argument("--task", default="", help="Optional overall task hint")
    parser.add_argument("--provider", default="openai", choices=["openai", "claude"])
    parser.add_argument("--openai_model", default="gpt-4o")
    parser.add_argument("--claude_model", default="claude-sonnet-4-20250514")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else _default_output_path(args.trace)

    sg = SkillGenerator(
        api_provider=args.provider,
        openai_model=args.openai_model,
        claude_model=args.claude_model,
        api_keys_path="config/api_keys.json",
    )

    sg.generate_skill(
        trace_json_path=args.trace,
        output_skill_path=str(out_path),
        overall_task=args.task,
    )

    print(f"Skill saved to: {out_path}")


if __name__ == "__main__":
    main()
