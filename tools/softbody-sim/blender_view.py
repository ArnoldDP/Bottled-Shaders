"""Loads one exported frame (sim.py export) into Blender and frames the camera on the opening.

In Blender's Python console or a text block:  exec(open(r"E:/bottled shaders/tools/softbody-sim/blender_view.py").read())
with FRAME_DIR and FRAME set below (or set them in the console first). Each mesh gets its own colour: the body grey, the
vagina pink, the rest pose (when exported) a faint wire, the shafts blue.
"""
import math
from pathlib import Path

import bpy
from mathutils import Vector

FRAME_DIR = globals().get("FRAME_DIR", r"E:/bottled shaders/build/softbody-sim")
FRAME = globals().get("FRAME", None)  # None: the newest exported frame


def material(name, rgba, wire=False):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = rgba
    m.use_nodes = False
    return m


def load(frame_dir: Path, frame):
    objs = sorted(frame_dir.glob("*.obj"))
    if frame is None:
        frame = max(int(p.stem.rsplit("_f", 1)[1]) for p in objs)
    tag = f"_f{frame:04}"
    for o in [o for o in bpy.data.objects if o.get("softbody_sim")]:
        bpy.data.objects.remove(o, do_unlink=True)
    colours = {"3BA": (0.55, 0.5, 0.47, 1), "Vagina": (0.85, 0.45, 0.5, 1), "Canal": (0.8, 0.4, 0.45, 1), "shafts": (0.3, 0.5, 0.9, 1)}
    for p in objs:
        if not p.stem.endswith(tag):
            continue
        bpy.ops.wm.obj_import(filepath=str(p), forward_axis="Y", up_axis="Z")
        o = bpy.context.selected_objects[0]
        o["softbody_sim"] = True
        key = next((k for k in colours if k in p.stem), "3BA")
        o.data.materials.append(material("sbsim_" + key, colours[key]))
        if "_rest_" in p.stem:
            o.display_type = "WIRE"
            o.hide_render = True
    c = Vector(map(float, (frame_dir / "centre.txt").read_text().split()))
    cam = bpy.data.objects.get("sbsim_cam")
    if not cam:
        cam = bpy.data.objects.new("sbsim_cam", bpy.data.cameras.new("sbsim_cam"))
        bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return c, cam


def look(cam, centre, yaw_deg=0.0, pitch_deg=10.0, dist=14.0):
    """the camera dist units from the opening, turned yaw about up and pitch above; the body faces +Y in the game's frame
    here only roughly, so try yaws 0/90/180/270 the first time"""
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    off = Vector((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch))) * dist
    cam.location = centre + off
    cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()


centre, cam = load(Path(FRAME_DIR), FRAME)
look(cam, centre)
