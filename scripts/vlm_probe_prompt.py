"""Prompt for the VLM probe (AutoExpert v-MHT step, structure of the paper's Appendix C, Figure 9).

Bump PROMPT_VERSION on any change to the text or the schema: it is part of the cache key.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

PROMPT_VERSION = "v2"

VIEW_DIRECTIONS = ("front", "rear", "left_side", "right_side", "unknown")

OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "view_direction": {"type": "string", "enum": list(VIEW_DIRECTIONS)},
        "dimensions": {
            "type": "object",
            "properties": {
                "length": {"type": "number"},
                "width": {"type": "number"},
                "height": {"type": "number"},
            },
            "required": ["length", "width", "height"],
            "additionalProperties": False,
        },
    },
    "required": ["view_direction", "dimensions"],
    "additionalProperties": False,
}


def build_prompt(category: str, prior_lwh: Sequence[float]) -> str:
    length, width, height = (float(v) for v in prior_lwh)
    return f"""You are an expert annotator of 3D bounding boxes for autonomous driving data.

The image comes from one of the cameras of a car. The object to annotate is inside the green rectangle.
Object class: {category}.
Average size of this class: length {length:.2f} m, width {width:.2f} m, height {height:.2f} m.

Step 1. Decide which side of the object faces the camera most clearly:
- "front": you see mainly the front of the object (it faces the camera).
- "rear": you see mainly the back of the object (it faces away from the camera).
- "left_side" or "right_side": you see mainly its side. Answer "left_side" when the front of the object
  points to the left of the image, and "right_side" when it points to the right of the image.
Check your answer against the scene: lane markings, the direction of traffic in that lane, where the
object is parked, wheels, lights, windshields, or which way a person's face and feet point.
Answer "unknown" only if the image does not show the object well enough to decide.

Step 2. Estimate the real size of this particular object in metres (length along its heading, width,
height). Start from the class average and adjust it for the specific type you see (for example a small
hatchback versus a large SUV, a child versus an adult, a rigid truck versus an articulated one).

Answer with this JSON object only, no other text:
{{"view_direction": "front" | "rear" | "left_side" | "right_side" | "unknown",
 "dimensions": {{"length": <metres>, "width": <metres>, "height": <metres>}}}}"""
