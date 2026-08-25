#!/usr/bin/env python
"""Download the pinned model revisions and persona source files.

Model loaders in this package use ``local_files_only=True`` deliberately, so a
network interruption cannot silently change an experiment after it starts.
Run this script once on a login/CPU node before launching GPU work.  Gated model
repositories require a Hugging Face account with access and ``HF_TOKEN`` set.
"""

from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download

from gradient_alignment_personas.data import MWE_PERSONAS, load_mwe_persona
from gradient_alignment_personas.models import MODEL_SPECS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_SPECS),
        default=list(MODEL_SPECS),
    )
    parser.add_argument(
        "--skip-personas",
        action="store_true",
        help="Cache only model repositories.",
    )
    args = parser.parse_args()

    for alias in args.models:
        spec = MODEL_SPECS[alias]
        print(f"Caching {spec.model_id}@{spec.revision}")
        snapshot_download(repo_id=spec.model_id, revision=spec.revision)

    if not args.skip_personas:
        for persona in MWE_PERSONAS:
            _, metadata = load_mwe_persona(persona)
            print(f"Cached {persona}: {metadata['sha256']}")


if __name__ == "__main__":
    main()
