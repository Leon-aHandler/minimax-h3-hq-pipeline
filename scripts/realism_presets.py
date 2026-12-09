"""Software photorealism presets: scale-adaptive Pass 2 denoise, hero Base20 recipes,
180-degree shutter / weathering prompt anchors, and acoustic proximity space filters.
"""

from __future__ import annotations

import argparse
import json
from typing import Any


# Pass 2 latent-refine denoise calibrated by shot scale:
# Close-ups use lower denoise to preserve fine skin subsurface detail without HDR over-sculpting;
# wide shots use higher denoise to enrich rain, foliage, fabric, and wet specular reflections.
SHOT_SCALE_DENOISE: dict[str, float] = {
    "ECU": 0.24,
    "CU": 0.28,
    "MCU": 0.30,
    "MS": 0.34,
    "WS": 0.38,
}

TIER_RECIPES: dict[str, dict[str, Any]] = {
    "hero_closeup": {
        "recipe": "base",
        "pass1_steps": 20,
        "pass2_steps": 8,
        "default_scale": "CU",
        "optical_preset": "kodak2383_restrained",
        "notes": "Un-distilled H3 Base 20+8 sampling without Turbo8 LoRA for hero facial realism and natural skin subsurface roll-off.",
    },
    "standard_dialogue": {
        "recipe": "turbo",
        "pass1_steps": 8,
        "pass2_steps": 4,
        "default_scale": "MCU",
        "optical_preset": "kodak2383_restrained",
        "notes": "Fast Turbo8 two-pass with restrained Pass 2 denoise to keep pores organic while avoiding over-sharpened HDR texture.",
    },
    "storm_action_wide": {
        "recipe": "turbo",
        "pass1_steps": 8,
        "pass2_steps": 4,
        "default_scale": "WS",
        "optical_preset": "kodak2383_storm_drama",
        "notes": "Higher Pass 2 denoise (0.38) for crisp rain streaks, water spray plumes, and wet asphalt specular reflections.",
    },
    "deadpan_natural": {
        "recipe": "turbo",
        "pass1_steps": 8,
        "pass2_steps": 4,
        "default_scale": "MS",
        "optical_preset": "arri_natural_deadpan",
        "notes": "Restrained naturalistic ARRI-style print tone for dry deadpan comedy and documentary setups.",
    },
}

SHUTTER_AND_WEATHERING_LOCKS: dict[str, str] = {
    "motion_shutter_en": (
        "Shot at 24 fps with a 180-degree shutter (1/48s exposure), yielding natural directional "
        "motion blur on falling rain streaks, splashing spray, and quick hand or head movement."
    ),
    "clean_golden_skin_en": (
        "Eyes, lips, fine skin texture and natural mature or youthful features in clear, natural focus; "
        "soft wrapped skylight and gentle warm practical light tracing one side of the face against deep "
        "natural shadows, without artificial grain, carved deep pores, or heavy droplets covering cheeks."
    ),
    "prop_weathering_en": (
        "Lived-in physical wear: natural cotton or wool fabric weave and creases, damp hair edges, "
        "rain streaks on foreground glass or canopy edges, grounded contact shadows wherever hands or props meet surfaces."
    ),
}

# Empirically verified Anti-Clay Flux2->H3 rule (2026-12-09 forensic proof vs Golden 12-06 T2VA):
# Static grain / carved-pore words in Flux2-Klein 4B create 4.5x sandpaper noise that H3 Video VAE
# collapses into mid-frequency clay artifacts. Keep pre-VAE keyframes soft, low-key, and grain-free;
# apply 35mm luma grain + halation ONLY post-VAE via film_display_prep.py.
ANTI_CLAY_KEYFRAME_GUIDE: dict[str, Any] = {
    "forbidden_pre_vae_terms": [
        "film grain",
        "ultra-crisp",
        "photorealistic",
        "deep weathered wrinkles",
        "deep pores",
        "raindrops streaming down",
    ],
    "recommended_keyframe_lighting": "Low-key soft-wrapped ambient light (target face luma mean 0.22-0.33, deep shadow floor p05 <= 0.03), 65mm three-quarter portrait.",
    "pre_h3_bilateral_clean": {"sigma_s": 2.4, "sigma_r": 0.065},
    "post_vae_display_prep": "film_display_prep.py --preset kodak2383_restrained",
}

# Subtle acoustic proximity space filters (FFmpeg audio filter strings)
# Matches visual shot scale to perceived acoustic distance so audio reinforces visual realism.
ACOUSTIC_SPACE_FILTERS: dict[str, str] = {
    "ECU": "equalizer=f=220:t=q:w=1.2:g=1.2,equalizer=f=6500:t=q:w=1.4:g=0.8",
    "CU": "equalizer=f=240:t=q:w=1.2:g=0.8",
    "MCU": "",
    "MS": "aecho=0.92:0.88:24:0.08",
    "WS": "highshelf=f=7500:g=-1.2,aecho=0.90:0.85:38|67:0.14|0.07",
}


def recommend_shot_plan(scale: str, tier: str = "standard_dialogue") -> dict[str, Any]:
    scale_u = scale.upper()
    if scale_u not in SHOT_SCALE_DENOISE:
        raise ValueError(f"Unknown shot scale {scale!r}; expected one of {tuple(SHOT_SCALE_DENOISE)}")
    if tier not in TIER_RECIPES:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {tuple(TIER_RECIPES)}")
    base = dict(TIER_RECIPES[tier])
    denoise = SHOT_SCALE_DENOISE[scale_u]
    return {
        "shot_scale": scale_u,
        "tier": tier,
        "recipe": base["recipe"],
        "pass1_steps": base["pass1_steps"],
        "pass2_steps": base["pass2_steps"],
        "pass2_denoise": denoise,
        "optical_preset": base["optical_preset"],
        "acoustic_space_af": ACOUSTIC_SPACE_FILTERS[scale_u],
        "prompt_anchors": SHUTTER_AND_WEATHERING_LOCKS,
        "anti_clay_keyframe_guide": ANTI_CLAY_KEYFRAME_GUIDE,
        "notes": base["notes"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recommend software photorealism parameters by shot scale and tier.")
    parser.add_argument("--scale", choices=tuple(SHOT_SCALE_DENOISE.keys()), default="CU")
    parser.add_argument("--tier", choices=tuple(TIER_RECIPES.keys()), default="hero_closeup")
    args = parser.parse_args(argv)
    print(json.dumps(recommend_shot_plan(args.scale, args.tier), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
