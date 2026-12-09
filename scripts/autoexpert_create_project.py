#!/usr/bin/env python3
"""Create (or find) the CVAT project whose new tasks AutoExpert pre-labels.

    python scripts/autoexpert_create_project.py [--name "AutoExpert auto-label (nuScenes)"]

Prints the project id: set it as AUTOEXPERT_WATCH_PROJECT_ID for the cvat_autolabel sidecar.
CVAT credentials come from the sidecar settings (.env), as for every other script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cvat_sdk import make_client  # noqa: E402
from cvat_sdk.api_client import models  # noqa: E402

from app.config import load_settings  # noqa: E402
from app.modules.lidar_3d.autoexpert_adapter import AUTOEXPERT_CLASSES  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="AutoExpert auto-label (nuScenes)")
    args = parser.parse_args()

    settings = load_settings(root_dir=PROJECT_ROOT)
    with make_client(settings.cvat_host, credentials=(settings.cvat_username, settings.cvat_password)) as client:
        if settings.cvat_org:
            client.organization_slug = settings.cvat_org
        found = [p for p in client.projects.list() if p.name == args.name]
        if found:
            project = found[0]
        else:
            attrs = [
                models.AttributeRequest(
                    name="autoexpert_class", mutable=True, input_type=models.InputTypeEnum("text"),
                    values=[""], default_value="",
                )
            ]
            project = client.projects.create(models.ProjectWriteRequest(
                name=args.name,
                labels=[models.PatchedLabelRequest(name=c, type="cuboid", attributes=attrs) for c in AUTOEXPERT_CLASSES],
            ))
    print(f"AUTOEXPERT_WATCH_PROJECT_ID={project.id}  ({'existing' if found else 'created'}: {args.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
