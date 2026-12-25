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
    p.add_argument(
        "--pan",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("X", "Y"),
        help="Shift the picture right by X and up by Y, in frame heights (default 0 0).",
    )
    p.add_argument("--outline-width", type=float, default=1.5, help="Width of the outlines, pixels (default 1.5).")
    p.add_argument("--trail-width", type=float, default=1.5, help="Width of the flow trails, pixels (default 1.5).")
    p.add_argument("--light-azimuth", type=float, default=315.0, help="Direction of the sun, degrees from north.")
    p.add_argument("--light-altitude", type=float, default=35.0, help="Height of the sun, degrees.")
    p.add_argument(
        "--light-strength", type=float, default=1.0, help="Brightness of the sun and the sky; 1 is the default."
    )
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


def make_line_material(name: str, color: tuple[float, float, float]) -> bpy.types.Material:
    """
    Create an unlit material whose opacity is the vertex attribute ``fade``.

    Parameters
    ----------
    name : str
        Material name.
    color : tuple of float
        Linear RGB.

    Returns
    -------
    bpy.types.Material
        The material.
    """
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    fade = nodes.new("ShaderNodeAttribute")
    fade.attribute_name = "fade"
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (*color, 1.0)
    mix = nodes.new("ShaderNodeMixShader")
    links.new(fade.outputs["Fac"], mix.inputs[0])
    links.new(nodes.new("ShaderNodeBsdfTransparent").outputs["BSDF"], mix.inputs[1])
    links.new(emission.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return material


def add_image_node(nodes: bpy.types.Nodes, name: str, pixels: np.ndarray, extension: str) -> bpy.types.Node:
    """
    Add a texture that shows an array as it is, without color management.

    Parameters
    ----------
    nodes : bpy.types.Nodes
        Nodes of the material.
    name : str
        Name of the image.
    pixels : numpy.ndarray
        Values of shape ``(ny, nx, 4)``, the first row at the bottom.
    extension : str
        What lies outside: ``CLIP`` (zero) or ``EXTEND`` (the edge).

    Returns
    -------
    bpy.types.Node
        The texture node.
    """
    node = nodes.new("ShaderNodeTexImage")
    node.extension = extension
    set_image(node, name, pixels)
    return node


def set_image(node: bpy.types.Node, name: str, pixels: np.ndarray) -> None:
    """
    Replace the image of a texture.

    Parameters
    ----------
    node : bpy.types.Node
        The texture node.
    name : str
        Name of the image.
    pixels : numpy.ndarray
        Values of shape ``(ny, nx, 4)``, the first row at the bottom.
    """
    old = node.image
    image = bpy.data.images.new(name, pixels.shape[1], pixels.shape[0], alpha=True, float_buffer=True, is_data=True)
    image.alpha_mode = "CHANNEL_PACKED"  # the fourth channel is not an opacity
    image.pixels.foreach_set(np.ascontiguousarray(pixels, dtype=np.float32).ravel())
    image.update()
    node.image = image
    if old is not None:
        bpy.data.images.remove(old)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """
    Convert sRGB colors to the linear colors Blender computes with.

    Parameters
    ----------
    rgb : numpy.ndarray
        Values in sRGB, in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        Linear values, same shape.
    """
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def make_landscape(meta: dict, self_lit: float, z_exaggeration: float) -> tuple[bpy.types.Material, bpy.types.Node]:
    """
    Create the material of a DEM: terrain, with the ice painted on it.

    Parameters
    ----------
    meta : dict
        Content of ``scene.json``.
    self_lit : float
        Share of the ice colors emitted regardless of the light.
    z_exaggeration : float
        Factor applied to the heights.

    Returns
    -------
    material : bpy.types.Material
        The material.
    skin : bpy.types.Node
        The texture to give the ice of each frame, see :func:`set_skin`.
    """
    material = bpy.data.materials.new("landscape")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    position = nodes.new("ShaderNodeTexCoord").outputs["Object"]

    ground = nodes.new("ShaderNodeBsdfPrincipled")
    ground.inputs["Base Color"].default_value = (0.13, 0.10, 0.08, 1.0)
    ground.inputs["Roughness"].default_value = 0.95
    if meta["base"]:
        colors = srgb_to_linear(np.array(meta["base"]["colormap"]))
        low, high = (c / meta["m_per_unit"] * z_exaggeration for c in meta["base"]["clim"])
        split = nodes.new("ShaderNodeSeparateXYZ")
        scaled = nodes.new("ShaderNodeMapRange")
        scaled.inputs["From Min"].default_value, scaled.inputs["From Max"].default_value = low, high
        # Centers of the first and the last pixel of the colormap.
        scaled.inputs["To Min"].default_value = 0.5 / len(colors)
        scaled.inputs["To Max"].default_value = 1.0 - 0.5 / len(colors)
        across = nodes.new("ShaderNodeCombineXYZ")
        across.inputs["Y"].default_value = 0.5
        pixels = np.column_stack([colors, np.ones(len(colors))])[None]
        elevation = add_image_node(nodes, "elevation", pixels, "EXTEND")
        links.new(position, split.inputs["Vector"])
        links.new(split.outputs["Z"], scaled.inputs["Value"])
        links.new(scaled.outputs["Result"], across.inputs["X"])
        links.new(across.outputs["Vector"], elevation.inputs["Vector"])
        links.new(elevation.outputs["Color"], ground.inputs["Base Color"])

    place = nodes.new("ShaderNodeMapping")
    place.vector_type = "TEXTURE"  # location and size of the picture on the map
    place.inputs["Location"].default_value = (*meta["surface"]["skin_low"], 0.0)
    place.inputs["Scale"].default_value = (*meta["surface"]["skin_size"], 1.0)
    skin = add_image_node(nodes, "skin", np.zeros((1, 1, 4)), "CLIP")
    ice = nodes.new("ShaderNodeBsdfPrincipled")
    ice.inputs["Roughness"].default_value = 0.6
    glow = nodes.new("ShaderNodeEmission")
    lit = nodes.new("ShaderNodeMixShader")
    lit.inputs[0].default_value = self_lit
    is_ice = nodes.new("ShaderNodeMath")
    is_ice.operation = "GREATER_THAN"
    is_ice.inputs[1].default_value = 0.5
    both = nodes.new("ShaderNodeMixShader")
    links.new(position, place.inputs["Vector"])
    links.new(place.outputs["Vector"], skin.inputs["Vector"])
    links.new(skin.outputs["Color"], ice.inputs["Base Color"])
    links.new(skin.outputs["Color"], glow.inputs["Color"])
    links.new(skin.outputs["Alpha"], is_ice.inputs[0])
    links.new(ice.outputs["BSDF"], lit.inputs[1])
    links.new(glow.outputs["Emission"], lit.inputs[2])
    links.new(is_ice.outputs["Value"], both.inputs[0])
    links.new(ground.outputs["BSDF"], both.inputs[1])
    links.new(lit.outputs["Shader"], both.inputs[2])
    links.new(both.outputs["Shader"], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return material, skin


def set_skin(node: bpy.types.Node, skin: np.ndarray) -> None:
    """
    Show the ice of one frame.

    Parameters
    ----------
    node : bpy.types.Node
        The texture returned by :func:`make_landscape`.
    skin : numpy.ndarray
        The exported picture, 8 bit, shape ``(ny, nx, 4)``.
    """
    linear = srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)
    pixels = np.empty(skin.shape, dtype=np.float32)
    pixels[..., :3] = linear[skin[..., :3]]
    pixels[..., 3] = skin[..., 3] / 255.0
    set_image(node, "skin", pixels)


def add_landscape(
    data: np.lib.npyio.NpzFile,
    floor: float,
    top: bpy.types.Material,
    walls: bpy.types.Material,
    z_exaggeration: float,
) -> None:
    """
    Add the surface of a DEM, and the walls of the block below it.

    Parameters
    ----------
    data : numpy.lib.npyio.NpzFile
        The exported surface.
    floor : float
        Elevation of the lower end of the walls, scene units.
    top : bpy.types.Material
        Material of the surface.
    walls : bpy.types.Material
        Material of the walls.
    z_exaggeration : float
        Factor applied to the heights.
    """
    height = data["height"] * np.float32(z_exaggeration)
    ny, nx = height.shape
    xx, yy = np.meshgrid(data["x"], data["y"])
    vertices = np.stack([xx, yy, height], axis=-1).reshape(-1, 3)
    nodes = np.arange(ny * nx, dtype=np.int32).reshape(ny, nx)
    faces = np.stack([nodes[:-1, :-1], nodes[:-1, 1:], nodes[1:, 1:], nodes[1:, :-1]], axis=-1).reshape(-1, 4)
    surface = new_mesh("landscape", vertices, faces)
    surface.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    surface.materials.append(top)

    # Around the edge, counter-clockwise from above.
    rim = vertices[np.concatenate([nodes[0], nodes[1:, -1], nodes[-1, -2::-1], nodes[-2:0:-1, 0]])]
    foot = rim.copy()
    foot[:, 2] = floor * z_exaggeration
    here = np.arange(len(rim))
    after = np.roll(here, -1)
    sides = new_mesh(
        "walls",
        np.concatenate([rim, foot]),
        np.column_stack([here + len(rim), after + len(rim), after, here]),
    )
    sides.materials.append(walls)
    for mesh in (surface, sides):
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(mesh.name, mesh))


def new_mesh(name: str, vertices: np.ndarray, faces: np.ndarray) -> bpy.types.Mesh:
    """
    Create a mesh from arrays; much faster than ``from_pydata`` for large ones.

    Parameters
    ----------
    name : str
        Mesh name.
    vertices : numpy.ndarray
        Vertices, shape ``(n, 3)``.
    faces : numpy.ndarray
        Vertex indices of the faces, all with the same number of corners.

    Returns
    -------
    bpy.types.Mesh
        The mesh.
    """
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, faces.shape[1], dtype=np.int32))
    mesh.update(calc_edges=True)
    return mesh


def add_lines(
    data: np.lib.npyio.NpzFile, name: str, material: bpy.types.Material, radius: float, z_exaggeration: float
) -> None:
    """
    Add exported lines as thin tubes that touch the surface.

    Parameters
    ----------
    data : numpy.lib.npyio.NpzFile
        The exported meshes of one frame.
    name : str
        Name of the lines: ``outlines`` or ``trails``.
    material : bpy.types.Material
        Their material.
    radius : float
        Radius of the tubes, scene units.
    z_exaggeration : float
        Factor applied to the heights.
    """
    if f"{name}_points" not in data or len(data[f"{name}_points"]) == 0:
        return
    sides = 6
    points = data[f"{name}_points"].astype(float) * (1.0, 1.0, z_exaggeration) + (0.0, 0.0, radius)
    line = np.repeat(np.arange(len(data[f"{name}_counts"])), data[f"{name}_counts"])
    joined = np.flatnonzero(line[1:] == line[:-1])  # points with a next one on the same line
    before, after = np.arange(len(points)), np.arange(len(points))
    after[joined] += 1
    before[joined + 1] -= 1
    along = points[after] - points[before]
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
    across = np.column_stack([along[:, 1], -along[:, 0], np.zeros(len(along))])
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
    up = np.cross(across, along)
    angle = 2.0 * np.pi * np.arange(sides) / sides
    ring = np.cos(angle)[None, :, None] * across[:, None] + np.sin(angle)[None, :, None] * up[:, None]
    vertices = (points[:, None] + radius * ring).reshape(-1, 3)
    k = np.arange(sides)
    first, second = joined[:, None] * sides + k, joined[:, None] * sides + (k + 1) % sides
    faces = np.stack([first, second, second + sides, first + sides], axis=-1).reshape(-1, 4)
    mesh = new_mesh(name, vertices, faces)
    mesh.materials.append(material)
    fade = mesh.attributes.new(name="fade", type="FLOAT", domain="POINT")
    fade.data.foreach_set("value", np.repeat(data[f"{name}_fade"], sides).astype(np.float32))
    tubes = bpy.data.objects.new(name, mesh)
    # Drawn on the picture, not part of the landscape: no shadows, no glow.
    tubes.visible_shadow = tubes.visible_diffuse = tubes.visible_glossy = False
    bpy.context.scene.collection.objects.link(tubes)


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
    mesh = new_mesh(name, vertices, faces)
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


def add_camera(bounds: np.ndarray, args: argparse.Namespace) -> float:
    """
    Add a camera that has the whole scene in view.

    Parameters
    ----------
    bounds : numpy.ndarray
        Lowest and highest corner of the box to keep in view, shape ``(2, 3)``.
    args : argparse.Namespace
        Arguments with ``azimuth``, ``elevation``, ``zoom``, ``pan`` and ``resolution``.

    Returns
    -------
    float
        Size of a pixel at the center of the scene, scene units.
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
    # Shifts are in units of the longer side; moving the frame moves the picture the other way.
    width, height = args.resolution
    camera.data.shift_x, camera.data.shift_y = (-p * height / max(width, height) for p in args.pan)
    return 1.12 * distance * camera.data.sensor_width / camera.data.lens / max(width, height)


def add_light(azimuth: float, altitude: float, strength: float) -> None:
    """
    Add the sun and an even skylight that fills its shadows.

    Parameters
    ----------
    azimuth : float
        Direction of the sun, degrees from north.
    altitude : float
        Height of the sun, degrees.
    strength : float
        Factor applied to the brightness of both.
    """
    sun = bpy.data.lights.new("sun", type="SUN")
    sun.energy = 2.8 * strength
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
    background.inputs["Strength"].default_value = 0.4 * strength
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


def remove_meshes(keep: set[str]) -> None:
    """
    Delete the meshes of the previous frame.

    Parameters
    ----------
    keep : set of str
        Names of the meshes that all frames share.
    """
    for mesh in [m for m in bpy.data.meshes if m.name not in keep]:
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
    terrain = make_material("terrain", (0.8, 0.8, 0.8), 0.95, attribute="overlay")
    black, white = make_line_material("outlines", (0.0, 0.0, 0.0)), make_line_material("trails", (1.0, 1.0, 1.0))
    ice_top = make_material("ice_top", (0.8, 0.8, 0.8), 0.6, attribute="overlay", self_lit=args.self_lit)
    ice_wall = make_material("ice_wall", (0.45, 0.68, 0.80), 0.4)
    ocean = make_material("ocean", (0.01, 0.05, 0.09), 0.15)
    add_light(args.light_azimuth, args.light_altitude, args.light_strength)
    pixel = add_camera(np.array(meta["bounds"]) * np.array([1.0, 1.0, args.z_exaggeration]), args)

    skin = None
    if "surface" in meta:
        landscape, skin = make_landscape(meta, args.self_lit, args.z_exaggeration)
        with np.load(folder / "surface.npz") as data:
            add_landscape(data, meta["surface"]["floor"], landscape, rock, args.z_exaggeration)
            add_lines(data, "outlines", black, 0.5 * args.outline_width * pixel, args.z_exaggeration)
        # Only the colors and the trails change: keep the rest between frames.
        bpy.context.scene.render.use_persistent_data = True
    shared = {mesh.name for mesh in bpy.data.meshes}

    for frame in range(first, last + 1):
        output = folder / "render" / f"{frame:04d}.png"
        if args.skip_existing and output.exists():
            continue
        start = time.perf_counter()
        remove_meshes(shared)
        with np.load(folder / "meshes" / f"{frame:04d}.npz") as data:
            if skin is not None:
                set_skin(skin, data["skin"])
            else:
                add_solid(data, "bed", [terrain, rock] if "bed_colors" in data else [rock], args.z_exaggeration)
                add_solid(data, "ice", [ice_top, ice_wall], args.z_exaggeration)
                add_solid(data, "water", [ocean], args.z_exaggeration)
            add_lines(data, "trails", white, 0.5 * args.trail_width * pixel, args.z_exaggeration)
            add_lines(data, "outlines", black, 0.5 * args.outline_width * pixel, args.z_exaggeration)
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
