"""Optical-physics Film Display Prep engine (CPU-only, 12-bit cinema RGB FFmpeg).

Deconstructs the live-action cinema camera + photochemical print look into
reproducible physical stages (inspired by Steve Yedlin's Display Prep):
  1. Black Pro-Mist highlight diffusion (tames AI HDR plastic/sculpted skin)
  2. True red-orange spatial halation (film-base scatter around bright practicals)
  3. Mathematically generated 33x33x33 3D Print Film LUT (.cube, tetrahedral)
     with subtractive color density crosstalk and skin-tone axis protection
  4. Peripheral lens optical softness + micro lateral chromatic aberration
     (applied ONLY via radial mask so center eyes stay crisp)
  5. Organic luma-only temporal 35mm film grain + restrained corner vignette

Note: Uses gbrp12le (12-bit planar RGB, 0..4095) intentionally so FFmpeg's
blend=screen never hits signed int32 overflow (which occurs at 65535^2 in gbrp16le)
while maintaining full 12-bit cinema precision with zero 8-bit banding.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
LUTS_DIR = REPO_ROOT / "config" / "luts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import load_config, resolve_binary

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class OpticalPreset:
    name: str
    lut_name: str
    promist_thresh: float      # normalized 0..1 highlight threshold
    promist_sigma: float       # Gaussian diffusion radius in px (at ~1440w)
    promist_opacity: float     # screen blend opacity
    halation_thresh: float     # normalized 0..1 extreme highlight threshold
    halation_sigma: float      # Gaussian scatter radius in px
    halation_opacity: float    # addition blend opacity
    edge_blur_sigma: float     # peripheral lens blur sigma
    edge_ca_px: int            # peripheral lateral CA pixel shift (0 or 1)
    luma_grain: float          # luma-only grain strength (0..10)
    vignette_rad: float        # subtle corner vignette angle in rad


PRESETS: dict[str, OpticalPreset] = {
    "kodak2383_restrained": OpticalPreset(
        name="kodak2383_restrained",
        lut_name="kodak2383_restrained.cube",
        promist_thresh=0.65,
        promist_sigma=17.0,
        promist_opacity=0.20,
        halation_thresh=0.76,
        halation_sigma=10.0,
        halation_opacity=0.26,
        edge_blur_sigma=0.85,
        edge_ca_px=1,
        luma_grain=3.2,
        vignette_rad=0.36,
    ),
    "kodak2383_storm_drama": OpticalPreset(
        name="kodak2383_storm_drama",
        lut_name="kodak2383_storm_drama.cube",
        promist_thresh=0.62,
        promist_sigma=19.0,
        promist_opacity=0.22,
        halation_thresh=0.74,
        halation_sigma=11.0,
        halation_opacity=0.30,
        edge_blur_sigma=0.95,
        edge_ca_px=1,
        luma_grain=3.5,
        vignette_rad=0.40,
    ),
    "arri_natural_deadpan": OpticalPreset(
        name="arri_natural_deadpan",
        lut_name="arri_natural_deadpan.cube",
        promist_thresh=0.72,
        promist_sigma=14.0,
        promist_opacity=0.14,
        halation_thresh=0.80,
        halation_sigma=8.5,
        halation_opacity=0.18,
        edge_blur_sigma=0.65,
        edge_ca_px=1,
        luma_grain=2.8,
        vignette_rad=0.30,
    ),
}


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power(np.clip((x + 0.055) / 1.055, 0.0, 1.0), 2.4))


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def _film_print_transform(rgb_srgb: np.ndarray, mode: str) -> np.ndarray:
    """Photochemical subtractive print-film color transform (Kodak 2383 / ARRI Reveal inspired).

    Key physical properties over naive RGB sliders:
      1. Subtractive density: high-saturation colors darken gently instead of glowing neon.
      2. Smooth toe & highlight shoulder roll-off in linear light (prevents harsh digital clipping).
      3. Restrained cool shadow bias + protected warm flesh-tone hue axis.
      4. Yellow-to-ochre convergence (stops synthetic electric-yellow plastic raincoats).
    """
    lin = _srgb_to_linear(rgb_srgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

    # 1. Subtractive saturation density: deeply saturated hues gain natural film density
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-4)
    if mode == "arri_natural_deadpan":
        sub_strength = 0.08
        crosstalk = np.array([
            [0.985, 0.018, -0.003],
            [0.010, 0.985, 0.005],
            [0.002, 0.012, 0.986],
        ], dtype=np.float64)
        shadow_tint = np.array([-0.002, 0.000, 0.004])
        hi_tint = np.array([0.006, 0.002, -0.006])
        contrast_k = 1.04
        toe_lift = 0.012
        shoulder_ceil = 0.968
    elif mode == "kodak2383_storm_drama":
        sub_strength = 0.16
        crosstalk = np.array([
            [0.965, 0.040, -0.005],
            [0.020, 0.968, 0.012],
            [0.004, 0.022, 0.974],
        ], dtype=np.float64)
        shadow_tint = np.array([-0.005, 0.001, 0.009])
        hi_tint = np.array([0.012, 0.004, -0.012])
        contrast_k = 1.11
        toe_lift = 0.013
        shoulder_ceil = 0.955
    else:  # kodak2383_restrained
        sub_strength = 0.13
        crosstalk = np.array([
            [0.972, 0.032, -0.004],
            [0.016, 0.974, 0.010],
            [0.003, 0.018, 0.979],
        ], dtype=np.float64)
        shadow_tint = np.array([-0.004, 0.000, 0.007])
        hi_tint = np.array([0.009, 0.003, -0.009])
        contrast_k = 1.07
        toe_lift = 0.012
        shoulder_ceil = 0.960

    density = 1.0 - sub_strength * (sat ** 1.6) * np.clip(luma * 1.4, 0.0, 1.0)
    lin = lin * density[..., None]

    # 2. Gentle yellow/neon-highlight convergence toward warm filmic ochre (protects skin!)
    yellow_mask = np.clip((r - b) * 1.3, 0.0, 1.0) * np.clip((g - b) * 1.3, 0.0, 1.0)
    lin[..., 1] -= 0.035 * yellow_mask * lin[..., 1]  # slightly deepen green component of neon yellow -> warm ochre
    lin[..., 0] -= 0.012 * yellow_mask * lin[..., 0]

    # 3. Print-film dye crosstalk matrix (in linear light)
    lin = np.einsum("ij,...j->...i", crosstalk, lin)
    lin = np.clip(lin, 0.0, 4.0)

    # 4. Filmic S-curve with smooth highlight shoulder roll-off (Reinhard-inspired soft knee above 0.55)
    # Pivot around 0.18 middle gray in linear light
    lin_c = 0.18 * np.power(np.clip(lin / 0.18, 1e-6, 10.0), contrast_k)
    # Smooth highlight shoulder compression
    knee = 0.58
    over = np.maximum(0.0, lin_c - knee)
    compressed = knee + (1.0 - knee) * (over / (over + (1.0 - knee)))
    lin_s = np.where(lin_c > knee, compressed, lin_c)

    # 5. Back to display sRGB + split-tone shadow/highlight print dye nuance + subtle toe lift
    out = _linear_to_srgb(lin_s)
    luma_s = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    sh_w = np.clip(1.0 - luma_s / 0.45, 0.0, 1.0) ** 1.6
    hi_w = np.clip((luma_s - 0.55) / 0.45, 0.0, 1.0) ** 1.4
    out = out + sh_w[..., None] * shadow_tint + hi_w[..., None] * hi_tint

    # Gentle desaturation in deep shadows and extreme highlights (like physical film emulsion)
    sat_roll = 1.0 - 0.22 * (sh_w ** 1.3) - 0.18 * (hi_w ** 1.5)
    luma_f = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    out = luma_f[..., None] + (out - luma_f[..., None]) * sat_roll[..., None]

    # Map [0, 1] -> [toe_lift, shoulder_ceil] softly so blacks stay rich & whites never hard-clip
    out = toe_lift + np.clip(out, 0.0, 1.0) * (shoulder_ceil - toe_lift)
    return np.clip(out, 0.0, 1.0)


def generate_cube_lut(out_path: Path, mode: str, size: int = 33) -> Path:
    """Deterministically generate a 33x33x33 .cube 3D LUT file."""
    grid = np.linspace(0.0, 1.0, size, dtype=np.float64)
    # Standard .cube order: R fastest, then G, then B
    b, g, r = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    mapped = _film_print_transform(rgb, mode)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'TITLE "{mode}"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    lines.extend(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}" for row in mapped)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def ensure_luts(lut_dir: Path = LUTS_DIR) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for preset in PRESETS.values():
        p = lut_dir / preset.lut_name
        if not p.is_file():
            generate_cube_lut(p, preset.name, size=33)
        paths[preset.name] = p
    return paths


def ensure_radial_edge_mask(out_path: Path, width: int, height: int, inner_r: float = 0.56, max_edge_weight: float = 0.52) -> Path:
    """Generate a smooth grayscale radial mask (0 in center = crisp eyes, up to max_edge_weight at corners)."""
    if out_path.is_file():
        with Image.open(out_path) as im:
            if im.size == (width, height):
                return out_path
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - width * 0.5) / (width * 0.5)
    ny = (yy - height * 0.5) / (height * 0.5)
    dist = np.sqrt(nx * nx + ny * ny)
    t = np.clip((dist - inner_r) / (1.42 - inner_r), 0.0, 1.0)
    # Smoothstep falloff toward outer corners
    w = (3.0 * t * t - 2.0 * t * t * t) * max_edge_weight
    arr = np.clip(np.round(w * 255.0), 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(out_path)
    return out_path


def _ffmpeg_escape_path(path: Path) -> str:
    """Escape Windows path for FFmpeg filter options (single-quoted)."""
    s = str(path.resolve()).replace("\\", "/")
    return s.replace(":", r"\:").replace("'", r"\'")


def build_optical_filtergraph(
    preset: OpticalPreset,
    lut_path: Path,
    in_label: str = "0:v",
    mask_label: str | None = "1:v",
    out_label: str = "opt_out",
    letterbox_bar_px: int = 0,
) -> str:
    """Build a fast 12-bit planar RGB optical display-prep FFmpeg filtergraph.

    Uses gbrp12le (0..4095) + lutrgb (LUT-accelerated, zero 8-bit banding,
    and avoids FFmpeg's int32 overflow bug in 16-bit blend=screen).
    """
    max12 = 4095
    pm_t = int(round(preset.promist_thresh * max12))
    pm_span = max(1, max12 - pm_t)
    hal_t = int(round(preset.halation_thresh * max12))
    hal_span = max(1, max12 - hal_t)

    # Smooth quadratic highlight extractor expressions for 12-bit lutrgb
    pm_expr = f"if(gt(val,{pm_t}),(val-{pm_t})*(val-{pm_t})/{pm_span},0)"
    hal_r_expr = f"if(gt(val,{hal_t}),(val-{hal_t})*(val-{hal_t})/{hal_span},0)"
    # Warm red-orange emulsion scatter (22% green bleed gives natural tangerine-red, not neon crimson)
    hal_g_expr = f"if(gt(val,{hal_t}),0.22*(val-{hal_t})*(val-{hal_t})/{hal_span},0)"
    lut_esc = _ffmpeg_escape_path(lut_path)

    chains = [
        # Lift to 12-bit planar RGB cinema working space (4096 levels/channel)
        f"[{in_label}]format=gbrp12le,split=2[opt_base0][opt_pm_src]",
        # 1. Black Pro-Mist 1/8 highlight bloom
        (
            f"[opt_pm_src]lutrgb=r='{pm_expr}':g='{pm_expr}':b='{pm_expr}',"
            f"gblur=sigma={preset.promist_sigma:.2f}[opt_pm_blur]"
        ),
        (
            f"[opt_base0][opt_pm_blur]blend=all_mode=screen:all_opacity={preset.promist_opacity:.3f},"
            f"split=2[opt_base1][opt_hal_src]"
        ),
        # 2. True spatial warm red-orange film halation
        (
            f"[opt_hal_src]lutrgb=r='{hal_r_expr}':g='{hal_g_expr}':b=0,"
            f"gblur=sigma={preset.halation_sigma:.2f}[opt_hal_blur]"
        ),
        (
            f"[opt_base1][opt_hal_blur]blend=all_mode=addition:all_opacity={preset.halation_opacity:.3f},"
            # 3. Photochemical 3D Print Film LUT (tetrahedral interpolation)
            f"lut3d=file='{lut_esc}':interp=tetrahedral[opt_graded]"
        ),
    ]

    # 4. Peripheral spherical lens edge softening & micro lateral CA (only outside center via radial mask)
    if mask_label is not None and (preset.edge_blur_sigma > 0 or preset.edge_ca_px > 0):
        ca_filter = f",rgbashift=rh={preset.edge_ca_px}:bh=-{preset.edge_ca_px}" if preset.edge_ca_px > 0 else ""
        chains.append("[opt_graded]format=rgb24,split=2[opt_sharp][opt_edge_src]")
        chains.append(f"[opt_edge_src]gblur=sigma={preset.edge_blur_sigma:.2f}{ca_filter}[opt_edge_soft]")
        chains.append(f"[{mask_label}]format=gray[opt_rmask]")
        chains.append("[opt_sharp][opt_edge_soft][opt_rmask]maskedmerge[opt_lens]")
        tail_in = "opt_lens"
    else:
        tail_in = "opt_graded"

    # 5. Organic luma-only 35mm film grain + gentle optical vignette + optional theatrical matte
    tail_parts = [f"format=yuv420p"]
    if preset.luma_grain > 0:
        tail_parts.append(f"noise=c0s={preset.luma_grain:.2f}:c0f=t+u:c1s=0:c2s=0")
    if preset.vignette_rad > 0:
        tail_parts.append(f"vignette=angle={preset.vignette_rad:.3f}")
    if letterbox_bar_px > 0:
        tail_parts.append(f"drawbox=x=0:y=0:w=iw:h={letterbox_bar_px}:color=black:t=fill")
        tail_parts.append(f"drawbox=x=0:y=ih-{letterbox_bar_px}:w=iw:h={letterbox_bar_px}:color=black:t=fill")
    chains.append(f"[{tail_in}]" + ",".join(tail_parts) + f"[{out_label}]")
    return ";\n".join(chains)


def run_ff(binary: Path, args: list[Any]):
    res = subprocess.run(
        [str(binary), *map(str, args)],
        capture_output=True, check=False, creationflags=FLAGS,
    )
    if res.returncode:
        raise RuntimeError(
            f"{binary.name} failed ({res.returncode}):\n"
            f"{res.stderr.decode('utf-8', 'replace')[-4000:]}"
        )
    return res


def probe_video_size(ffprobe: Path, path: Path) -> tuple[int, int]:
    out = run_ff(ffprobe, [
        "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", path,
    ]).stdout
    stream = json.loads(out)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def process_video(
    input_path: Path,
    output_path: Path,
    preset_name: str = "kodak2383_restrained",
    letterbox_bar_px: int = 0,
    crf: int = 15,
) -> dict[str, Any]:
    cfg = load_config()
    ffmpeg = resolve_binary(cfg["ffmpeg"], "ffmpeg")
    ffprobe = resolve_binary(cfg["ffprobe"], "ffprobe")

    preset = PRESETS[preset_name]
    luts = ensure_luts()
    lut_path = luts[preset_name]

    width, height = probe_video_size(ffprobe, input_path)
    mask_path = output_path.parent / f"_radial_edge_mask_{width}x{height}.png"
    ensure_radial_edge_mask(mask_path, width, height)

    fg = build_optical_filtergraph(
        preset=preset,
        lut_path=lut_path,
        in_label="0:v",
        mask_label="1:v",
        out_label="video",
        letterbox_bar_px=letterbox_bar_px,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_ff(ffmpeg, [
        "-hide_banner", "-nostdin", "-y", "-xerror",
        "-hwaccel", "none", "-threads", "4",
        "-i", input_path,
        "-loop", "1", "-i", mask_path,
        "-filter_complex", fg,
        "-map", "[video]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        output_path,
    ])
    mask_path.unlink(missing_ok=True)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "preset": preset_name,
        "lut": str(lut_path),
        "size": [width, height],
        "letterbox_bar_px": letterbox_bar_px,
    }


def clean_keyframe_pre_h3(
    input_path: Path,
    output_path: Path,
    sigma_s: float = 2.4,
    sigma_r: float = 0.065,
) -> dict[str, Any]:
    """Strip residual Flux2-Klein 4B high-frequency sandpaper noise before H3 Video VAE.

    Preserves eyes, eyebrows, lips, and structural outlines via edge-preserving
    bilateral filtering so high-frequency static grain never collapses into
    mid-frequency clay artifacts during H3 latent compression.
    """
    cfg = load_config()
    ffmpeg = resolve_binary(cfg["ffmpeg"], "ffmpeg")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vf = f"format=rgb24,bilateral=sigmaS={sigma_s:.3f}:sigmaR={sigma_r:.4f}"
    run_ff(ffmpeg, [
        "-hide_banner", "-nostdin", "-y", "-xerror",
        "-i", input_path,
        "-vf", vf,
        output_path,
    ])
    with Image.open(output_path) as im:
        size = list(im.size)
    return {
        "mode": "clean_keyframe_pre_h3",
        "input": str(input_path),
        "output": str(output_path),
        "size": size,
        "sigma_s": sigma_s,
        "sigma_r": sigma_r,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply 12-bit optical film display prep (Pro-Mist + Halation + 3D LUT + edge optics + luma grain) to an MP4, or bilateral pre-clean a Flux2 keyframe PNG."
    )
    parser.add_argument("--generate-luts", action="store_true", help="Generate all built-in .cube 3D LUT files into config/luts/ and exit")
    parser.add_argument("--clean-keyframe", action="store_true", help="Pre-clean a Flux2 keyframe PNG with edge-preserving bilateral filter before H3 I2VA/FL2VA")
    parser.add_argument("--sigma-s", type=float, default=2.4, help="Bilateral spatial sigma for --clean-keyframe (default 2.4)")
    parser.add_argument("--sigma-r", type=float, default=0.065, help="Bilateral range sigma for --clean-keyframe (default 0.065)")
    parser.add_argument("--input", type=Path, default=None, help="Input MP4 (or PNG with --clean-keyframe)")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 (or PNG with --clean-keyframe)")
    parser.add_argument("--preset", choices=tuple(PRESETS.keys()), default="kodak2383_restrained")
    parser.add_argument("--letterbox-bar-px", type=int, default=0, help="Top/bottom matte bar height in px (e.g. 27 for 1.85:1 inside 1440x832)")
    parser.add_argument("--crf", type=int, default=15)
    args = parser.parse_args(argv)

    if args.clean_keyframe:
        if args.input is None or args.output is None:
            parser.error("--input and --output are required with --clean-keyframe")
        result = clean_keyframe_pre_h3(
            args.input.resolve(strict=True),
            args.output,
            sigma_s=args.sigma_s,
            sigma_r=args.sigma_r,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    luts = ensure_luts()
    if args.generate_luts and args.input is None:
        print(json.dumps({"generated_luts": {k: str(v) for k, v in luts.items()}}, ensure_ascii=False, indent=2))
        return 0
    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --generate-luts is specified alone")

    result = process_video(
        args.input.resolve(strict=True),
        args.output,
        preset_name=args.preset,
        letterbox_bar_px=args.letterbox_bar_px,
        crf=args.crf,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
