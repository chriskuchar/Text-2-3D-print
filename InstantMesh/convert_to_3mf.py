"""
Convert OBJ + MTL + PNG (texture-mapped mesh) to a colored OBJ for Bambu Studio.

Steps:
  1. Bake texture colors onto vertices
  2. Light mesh cleanup (remove degenerate/duplicate faces, fix normals)
  3. Fill small holes to avoid Bambu's edge repair
  4. Export as OBJ with vertex colors ("v x y z r g b")

Usage:
    python convert_to_3mf.py outputs/instant-mesh-large/meshes/jesus.obj
    python convert_to_3mf.py outputs/instant-mesh-large/meshes/jesus.obj --scale 50
"""

import argparse
import os
import sys
import numpy as np
from PIL import Image
import trimesh


def parse_obj(obj_path):
    vertices, uvs, face_v, face_vt = [], [], [], []
    with open(obj_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == 'v' and len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == 'vt' and len(parts) >= 3:
                uvs.append([float(parts[1]), float(parts[2])])
            elif parts[0] == 'f':
                fv, ft = [], []
                for p in parts[1:]:
                    idx = p.split('/')
                    fv.append(int(idx[0]) - 1)
                    if len(idx) > 1 and idx[1]:
                        ft.append(int(idx[1]) - 1)
                face_v.append(fv)
                if ft:
                    face_vt.append(ft)
    return (
        np.array(vertices, dtype=np.float64),
        np.array(uvs, dtype=np.float64) if uvs else None,
        np.array(face_v, dtype=np.int64),
        np.array(face_vt, dtype=np.int64) if face_vt else None,
    )


def bake_vertex_colors(vertices, uvs, face_v, face_vt, tex):
    h, w = tex.shape[:2]
    new_verts, new_colors, new_faces = [], [], []
    seen = {}
    for fi in range(len(face_v)):
        tri = []
        for vi in range(3):
            key = (face_v[fi][vi], face_vt[fi][vi])
            if key not in seen:
                seen[key] = len(new_verts)
                new_verts.append(vertices[key[0]])
                u, v = uvs[key[1]]
                px = int(np.clip(u * (w - 1), 0, w - 1))
                py = int(np.clip((1.0 - v) * (h - 1), 0, h - 1))
                new_colors.append(tex[py, px])
            tri.append(seen[key])
        new_faces.append(tri)
    return np.array(new_verts), np.array(new_faces, dtype=np.int64), np.array(new_colors)


def light_cleanup(verts, faces, colors):
    """Gentle cleanup: remove degenerate faces, fix normals. Preserves shape."""
    colors_rgba = np.zeros((len(colors), 4), dtype=np.uint8)
    colors_rgba[:, :3] = (colors * 255).clip(0, 255).astype(np.uint8)
    colors_rgba[:, 3] = 255

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=colors_rgba, process=False)

    before = len(mesh.faces)

    # Remove zero-area faces
    mask = mesh.area_faces > 0
    if not mask.all():
        mesh.update_faces(mask)
        mesh.remove_unreferenced_vertices()

    # Remove degenerate and duplicate faces
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()

    # Fix normals to be consistent
    mesh.fix_normals()

    # Fill holes
    trimesh.repair.fill_holes(mesh)

    after = len(mesh.faces)
    print(f"  Cleanup: {before:,} → {after:,} faces")

    out_colors = np.array(mesh.visual.vertex_colors[:, :3], dtype=np.float64) / 255.0
    return np.array(mesh.vertices), np.array(mesh.faces), out_colors


def write_colored_obj(vertices, faces, vertex_colors, path):
    with open(path, 'w') as f:
        f.write('# OBJ with vertex colors for Bambu Studio\n')
        for i, v in enumerate(vertices):
            c = vertex_colors[i]
            f.write(f'v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n')
        for face in faces:
            f.write(f'f {face[0]+1} {face[1]+1} {face[2]+1}\n')


def convert(obj_path, scale):
    base = os.path.splitext(obj_path)[0]
    directory = os.path.dirname(obj_path)
    name = os.path.splitext(os.path.basename(obj_path))[0]

    png_path = base + '.png'
    if not os.path.exists(png_path):
        print(f"Error: texture not found at {png_path}")
        sys.exit(1)

    print(f"Loading {obj_path} ...")
    vertices, uvs, face_v, face_vt = parse_obj(obj_path)
    tex = np.array(Image.open(png_path).convert('RGB'), dtype=np.float64) / 255.0

    if uvs is None or face_vt is None or len(face_vt) == 0:
        print("Error: no UV data found — cannot bake colors.")
        sys.exit(1)

    print("Baking texture into vertex colors ...")
    verts, faces, colors = bake_vertex_colors(vertices, uvs, face_v, face_vt, tex)
    print(f"  {len(verts):,} verts, {len(faces):,} faces")

    print("Light mesh cleanup ...")
    verts, faces, colors = light_cleanup(verts, faces, colors)

    # Check mesh health
    test = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    print(f"  Watertight: {test.is_watertight}")
    print(f"  Winding consistent: {test.is_winding_consistent}")

    # Scale
    verts_scaled = verts * scale

    obj_out = os.path.join(directory, f'{name}_colored.obj')
    print(f"Writing → {obj_out}")
    write_colored_obj(verts_scaled, faces, colors, obj_out)
    obj_size = os.path.getsize(obj_out) / 1024
    print(f"  {obj_size:.0f} KB")
    print(f"\nDone! Load {obj_out} in Bambu Studio.")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Convert textured OBJ to colored OBJ for Bambu Studio')
    p.add_argument('obj', help='Path to .obj file (must have matching .png texture)')
    p.add_argument('--scale', type=float, default=50.0,
                   help='Scale factor (default 50 ≈ 100mm across)')
    args = p.parse_args()
    convert(args.obj, args.scale)
