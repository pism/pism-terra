#!/usr/bin/env python
"""
Render a scene written by ``blender_export.py`` with Blender's Cycles.

Runs inside Blender, on its bundled Python (NumPy and the standard library
only). Everything after ``--`` is for this script. All frames are rendered in one
session, with the same camera and light, to ``<scene>/render``. The pictures have
a transparent background; ``blender_export.py annotate`` puts them on white with a
color bar.

An interrupted run continues with ``--skip-existing``. Leave it out after changing
the look or the export, or the old pictures are kept.

Lighting changes the colors of the ice, so part of its color is self-lit
(``--self-lit``): 1 matches the color bar exactly but shows no relief, 0 is
fully shaded.

Examples
--------
    blender --background --python-exit-code 1 --python blender_render.py -- scene
    # a quick look at the first ten frames:
    blender --background --python blender_render.py -- scene --frames 0 9 --samples 16 --resolution 960 540
    # continue an interrupted run:
    blender --background --python blender_render.py -- scene --skip-existing
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy  # pylint: disable=import-error
import numpy as np
from mathutils import Vector  # pylint: disable=import-error


def parse_args() -> argparse.Namespace:
    """
    Parse the arguments after ``--`` on Blender's command line.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(
        prog="blender --background --python blender_render.py --",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("scene", help="Scene directory written by blender_export.py export.")
    p.add_argument(
        "--frames", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"), help="Frames to render (default: all)."
    )
    p.add_argument("--skip-existing", action="store_true", help="Keep pictures that are already there.")
    p.add_argument("--save-blend", default=None, help="Also save the first frame as a .blend file.")
    p.add_argument("--resolution", type=int, nargs=2, default=(1920, 1080), metavar=("W", "H"), help="Picture size.")
    p.add_argument("--samples", type=int, default=128, help="Cycles samples per pixel (default 128).")
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "metal", "optix", "cuda"],
        default="auto",
        help="Render device; auto is metal on a Mac, else cpu.",
    )
    p.add_argument("--z-exaggeration", type=float, default=3.0, help="Vertical exaggeration (default 3).")
    p.add_argument("--azimuth", type=float, default=235.0, help="Direction the camera looks from, degrees from north.")
    p.add_argument("--elevation", type=float, default=30.0, help="Camera angle above the horizon, degrees.")
    p.add_argument("--zoom", type=float, default=1.0, help="Zoom; 1 fits the whole scene (default 1).")
    p.add_argument("--light-azimuth", type=float, default=315.0, help="Direction of the sun, degrees from north.")
    p.add_argument("--light-altitude", type=float, default=35.0, help="Height of the sun, degrees.")
    p.add_argument("--self-lit", type=float, default=0.35, help="Self-lit share of the ice colors, 0 to 1.")
    return p.parse_args(argv)


def direction(azimuth: float, altitude: float) -> Vector:
    """
    Return the unit vector pointing toward a compass direction and altitude.

    Parameters
    ----------
    azimuth : float
        Degrees clockwise from grid north (+y).
    altitude : float
        Degrees above the horizon.

    Returns
    -------
    mathutils.Vector
        The unit vector.
    """
    az, alt = math.radians(azimuth), math.radians(altitude)
    return Vector((math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)))


def make_material(
    name: str,
    color: tuple[float, float, float],
    roughness: float,
    *,
    attribute: str | None = None,
    self_lit: float = 0.0,
) -> bpy.types.Material:
    """
    Create a material of one color, or colored by a vertex attribute.

    Parameters
    ----------
    name : str
        Material name.
    color : tuple of float
        Linear RGB, used without ``attribute``.
    roughness : float
        Surface roughness, 0 (mirror) to 1 (matte).
    attribute : str or None, optional
        Color attribute to use in place of ``color``.
    self_lit : float, optional
        Share of the color emitted regardless of the light; needs ``attribute``.

    Returns
    -------
    bpy.types.Material
        The material.
    """
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    surface = nodes.new("ShaderNodeBsdfPrincipled")
    surface.inputs["Base Color"].default_value = (*color, 1.0)
    surface.inputs["Roughness"].default_value = roughness
    if attribute is None:
        links.new(surface.outputs["BSDF"], output.inputs["Surface"])
        return material

    source = nodes.new("ShaderNodeAttribute")
    source.attribute_name = attribute
    emission = nodes.new("ShaderNodeEmission")
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = self_lit
    links.new(source.outputs["Color"], surface.inputs["Base Color"])
    links.new(source.outputs["Color"], emission.inputs["Color"])
    links.new(surface.outputs["BSDF"], mix.inputs[1])
    links.new(emission.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])
    return material


def add_solid(
    data: np.lib.npyio.NpzFile, name: str, materials: list[bpy.types.Material], z_exaggeration: float
) -> None:
    """
    Add one exported mesh to the scene.

    Parameters
    ----------
    data : numpy.lib.npyio.NpzFile
        The exported meshes of one frame.
    name : str
        Mesh name: ``bed``, ``ice`` or ``water``.
    materials : list of bpy.types.Material
        Material of the top surface and, if different, of the sides and bottom.
    z_exaggeration : float
        Factor applied to the heights.
    """
    vertices = data[f"{name}_vertices"] * np.array([1.0, 1.0, z_exaggeration], dtype=np.float32)
    faces = data[f"{name}_faces"]
    if len(faces) == 0:
        return
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    is_top = np.arange(len(faces)) < int(data[f"{name}_n_top"])
    # Smooth on top, with a sharp edge to the walls.
    mesh.polygons.foreach_set("use_smooth", is_top)
    for material in materials:
        mesh.materials.append(material)
    if len(materials) > 1:
        mesh.polygons.foreach_set("material_index", np.where(is_top, 0, 1).astype(np.int32))
    if f"{name}_colors" in data:
        rgb = data[f"{name}_colors"]
        rgba = np.column_stack([rgb, np.ones(len(rgb), dtype=np.float32)]).astype(np.float32)
        attribute = mesh.color_attributes.new(name="overlay", type="FLOAT_COLOR", domain="POINT")
        attribute.data.foreach_set("color", rgba.ravel())
    mesh.update()
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))


def add_camera(bounds: np.ndarray, args: argparse.Namespace) -> None:
    """
    Add a camera that has the whole scene in view.

    Parameters
    ----------
    bounds : numpy.ndarray
        Lowest and highest corner of the box to keep in view, shape ``(2, 3)``.
    args : argparse.Namespace
        Arguments with ``azimuth``, ``elevation`` and ``zoom``.
    """
    scene = bpy.context.scene
    toward = direction(args.azimuth, args.elevation)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.lens = 50.0
    camera.data.clip_start, camera.data.clip_end = 0.01, 1.0e5
    camera.rotation_euler = (-toward).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(camera)
    scene.camera = camera
    bpy.context.view_layer.update()
    low, high = bounds
    box = [float(c) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2]) for c in (x, y, z)]
    location, _ = camera.camera_fit_coords(bpy.context.evaluated_depsgraph_get(), box)
    camera.location = location
    # A margin for the labels; the zoom narrows the view and keeps the perspective.
    distance = (location - Vector([float(c) for c in (low + high) / 2.0])).length
    camera.location = location + 0.12 * distance * toward
    camera.data.lens *= args.zoom


def add_light(azimuth: float, altitude: float) -> None:
    """
    Add the sun and an even skylight that fills its shadows.

    Parameters
    ----------
    azimuth : float
        Direction of the sun, degrees from north.
    altitude : float
        Height of the sun, degrees.
    """
    sun = bpy.data.lights.new("sun", type="SUN")
    sun.energy = 2.8
    sun.angle = math.radians(1.0)
    lamp = bpy.data.objects.new("sun", sun)
    lamp.rotation_euler = (-direction(azimuth, altitude)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(lamp)

    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    nodes.clear()
    background = nodes.new("ShaderNodeBackground")
    background.inputs["Color"].default_value = (0.85, 0.92, 1.0, 1.0)
    background.inputs["Strength"].default_value = 0.4
    links.new(background.outputs["Background"], nodes.new("ShaderNodeOutputWorld").inputs["Surface"])
    bpy.context.scene.world = world


def setup_render(args: argparse.Namespace) -> None:
    """
    Configure Cycles, the picture and the color management.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments with ``device``, ``samples`` and ``resolution``.

    Raises
    ------
    SystemExit
        If the requested GPU is not available.
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    device = args.device
    if device == "auto":
        device = "metal" if sys.platform == "darwin" else "cpu"
    if device != "cpu":
        preferences = bpy.context.preferences.addons["cycles"].preferences
        preferences.compute_device_type = device.upper()
        preferences.get_devices()
        gpus = [d for d in preferences.devices if d.type == device.upper()]
        if not gpus:
            raise SystemExit(f"No {device} device found; use --device cpu.")
        for d in preferences.devices:
            d.use = d in gpus
        scene.cycles.device = "GPU"
    print(f"Rendering on {device}")

    scene.render.resolution_x, scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    # The default tone mapping (AgX) would change the colors of the data.
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"


def remove_solids() -> None:
    """Delete the meshes of the previous frame."""
    for mesh in list(bpy.data.meshes):
        for user in [o for o in bpy.data.objects if o.data == mesh]:
            bpy.data.objects.remove(user)
        bpy.data.meshes.remove(mesh)


def main() -> None:
    """Set the scene once, then swap the meshes and render, frame by frame."""
    args = parse_args()
    folder = Path(args.scene).expanduser().resolve()
    meta = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
    total = len(meta["frames"])
    first, last = args.frames if args.frames else (0, total - 1)
    if not 0 <= first <= last < total:
        raise SystemExit(f"--frames must lie within 0 and {total - 1}.")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_render(args)
    rock = make_material("rock", (0.13, 0.10, 0.08), 0.95)
    ice_top = make_material("ice_top", (0.8, 0.8, 0.8), 0.6, attribute="overlay", self_lit=args.self_lit)
    ice_wall = make_material("ice_wall", (0.45, 0.68, 0.80), 0.4)
    ocean = make_material("ocean", (0.01, 0.05, 0.09), 0.15)
    add_light(args.light_azimuth, args.light_altitude)
    add_camera(np.array(meta["bounds"]) * np.array([1.0, 1.0, args.z_exaggeration]), args)

    for frame in range(first, last + 1):
        output = folder / "render" / f"{frame:04d}.png"
        if args.skip_existing and output.exists():
            continue
        start = time.perf_counter()
        remove_solids()
        with np.load(folder / "meshes" / f"{frame:04d}.npz") as data:
            add_solid(data, "bed", [rock], args.z_exaggeration)
            add_solid(data, "ice", [ice_top, ice_wall], args.z_exaggeration)
            add_solid(data, "water", [ocean], args.z_exaggeration)
        if args.save_blend and frame == first:
            bpy.ops.wm.save_as_mainfile(filepath=str(Path(args.save_blend).expanduser().resolve()))
        # Render beside the target and move it there, so that a picture cut
        # short is never taken for a finished one.
        partial = output.with_name(f"partial_{frame:04d}.png")
        bpy.context.scene.render.filepath = str(partial)
        bpy.ops.render.render(write_still=True)
        partial.replace(output)
        print(f"[{frame + 1}/{total}] {output} ({time.perf_counter() - start:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
