from src.utils.typing_utils import *

import os
import numpy as np
from PIL import Image
import trimesh
from trimesh.transformations import rotation_matrix
import pyrender
from diffusers.utils import export_to_video
# from diffusers.utils.loading_utils import load_video
import torch
from torchvision.utils import make_grid

# os.environ['PYOPENGL_PLATFORM'] = 'glx'
# os.environ['PYOPENGL_PLATFORM'] = 'egl'
# os.environ["PYOPENGL_PLATFORM"] = "osmesa"
# os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"

def render(
    scene: pyrender.Scene,
    renderer: pyrender.Renderer,
    camera: pyrender.Camera,
    pose: np.ndarray,
    light: Optional[pyrender.Light] = None,
    normalize_depth: bool = False,
    flags: int = pyrender.constants.RenderFlags.NONE,
    return_type: Literal['pil', 'ndarray'] = 'pil'
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[Image.Image, Image.Image]]:
    camera_node = scene.add(camera, pose=pose)
    if light is not None:
        light_node = scene.add(light, pose=pose)
    image, depth = renderer.render(
        scene, 
        flags=flags
    )
    scene.remove_node(camera_node)
    if light is not None:
        scene.remove_node(light_node)
    if normalize_depth or return_type == 'pil':
        print(depth.min(), depth.max())
        # assert depth.max() - depth.min() >= 1e-6, "Depth map has no variation."
        depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    if return_type == 'pil':
        image = Image.fromarray(image)
        depth = Image.fromarray(depth.astype(np.uint8))
    return image, depth

def rotation_matrix_from_vectors(vec1, vec2):
    a, b = vec1 / np.linalg.norm(vec1), vec2 / np.linalg.norm(vec2)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    if s == 0:
        return np.eye(3) if c > 0 else -np.eye(3)
    kmat = np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])
    return np.eye(3) + kmat + kmat @ kmat * ((1 - c) / (s ** 2))

def create_circular_camera_positions(
    num_views: int,
    radius: float,
    axis: np.ndarray = np.array([0.0, 1.0, 0.0])
) -> List[np.ndarray]:
    # Create a list of positions for a circular camera trajectory
    # around the given axis with the given radius.
    positions = []
    axis = axis / np.linalg.norm(axis)
    for i in range(num_views):
        theta = 2 * np.pi * i / num_views
        position = np.array([
            np.sin(theta) * radius,
            0.0,
            np.cos(theta) * radius
        ])
        if not np.allclose(axis, np.array([0.0, 1.0, 0.0])):
            R = rotation_matrix_from_vectors(np.array([0.0, 1.0, 0.0]), axis)
            position = R @ position
        positions.append(position)
    return positions

def create_circular_camera_poses(
    num_views: int,
    radius: float,
    axis: np.ndarray = np.array([0.0, 1.0, 0.0])
) -> List[np.ndarray]:
    # Create a list of poses for a circular camera trajectory
    # around the given axis with the given radius.
    # The camera always looks at the origin.
    # The up vector is always [0, 1, 0].
    canonical_pose = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, radius],
        [0.0, 0.0, 0.0, 1.0]
    ])
    poses = []
    for i in range(num_views):
        theta = 2 * np.pi * i / num_views
        R = rotation_matrix(
            angle=theta,
            direction=axis,
            point=[0, 0, 0]
        )
        pose = R @ canonical_pose
        poses.append(pose)
    return poses

def render_views_around_mesh(
    mesh: Union[trimesh.Trimesh, trimesh.Scene],
    num_views: int = 36,
    radius: float = 3.5,
    axis: np.ndarray = np.array([0.0, 1.0, 0.0]),
    image_size: tuple = (512, 512),
    fov: float = 40.0,
    light_intensity: Optional[float] = 5.0,
    znear: float = 0.1,
    zfar: float = 10.0, 
    normalize_depth: bool = False,
    flags: int = pyrender.constants.RenderFlags.NONE,
    return_depth: bool = False, 
    return_type: Literal['pil', 'ndarray'] = 'pil'
) -> Union[
        List[Image.Image], 
        List[np.ndarray], 
        Tuple[List[Image.Image], List[Image.Image]], 
        Tuple[List[np.ndarray], List[np.ndarray]]
    ]:
    
    if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
        raise ValueError("mesh must be a trimesh.Trimesh or trimesh.Scene object")
    if isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.Scene(mesh)

    scene = pyrender.Scene.from_trimesh_scene(mesh)
    light = pyrender.DirectionalLight(
        color=np.ones(3), 
        intensity=light_intensity
    ) if light_intensity is not None else None
    camera = pyrender.PerspectiveCamera(
        yfov=np.deg2rad(fov),
        aspectRatio=image_size[0]/image_size[1],
        znear=znear,
        zfar=zfar
    )
    # renderer = pyrender.OffscreenRenderer(*image_size)
    # renderer = pyrender.OffscreenRenderer(*image_size, use_egl=True)
    # renderer = pyrender.OffscreenRenderer(*image_size, use_osmesa=True)
    # renderer = pyrender.OffscreenRenderer(width=image_size[0],
    #                                   height=image_size[1],
    #                                   use_osmesa=True)
    renderer = pyrender.OffscreenRenderer(
        image_size[0],
        image_size[1],
    )
    
    if os.environ.get("PYOPENGL_PLATFORM") == "egl":
        # EGL auto-selected internally
        pass
    elif hasattr(pyrender.platforms, "osmesa"):
        renderer._platform = pyrender.platforms.osmesa.OSMesaPlatform()

    renderer._platform.init_context()

    camera_poses = create_circular_camera_poses(
        num_views, 
        radius, 
        axis = axis
    )

    images, depths = [], []
    for pose in camera_poses:
        image, depth = render(
            scene, renderer, camera, pose, light, 
            normalize_depth=normalize_depth,
            flags=flags,
            return_type=return_type
        )
        images.append(image)
        depths.append(depth)

    renderer.delete()

    if return_depth:
        return images, depths
    return images

def render_normal_views_around_mesh(
    mesh: Union[trimesh.Trimesh, trimesh.Scene],
    num_views: int = 36,
    radius: float = 3.5,
    axis: np.ndarray = np.array([0.0, 1.0, 0.0]),
    image_size: tuple = (512, 512),
    fov: float = 40.0,
    light_intensity: Optional[float] = 5.0,
    znear: float = 0.1,
    zfar: float = 10.0,
    normalize_depth: bool = False,
    flags: int = pyrender.constants.RenderFlags.NONE,
    return_depth: bool = False, 
    return_type: Literal['pil', 'ndarray'] = 'pil'
) -> Union[
        List[Image.Image], 
        List[np.ndarray], 
        Tuple[List[Image.Image], List[Image.Image]], 
        Tuple[List[np.ndarray], List[np.ndarray]]
    ]:
    
    if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
        raise ValueError("mesh must be a trimesh.Trimesh or trimesh.Scene object")
    if isinstance(mesh, trimesh.Scene):
        if hasattr(mesh, 'to_geometry'):
            mesh = mesh.to_geometry()
        else:
            mesh = trimesh.util.concatenate(mesh.geometry.values())
    normals = mesh.vertex_normals
    colors = ((normals + 1.0) / 2.0 * 255).astype(np.uint8)
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=colors
    )
    mesh = trimesh.Scene(mesh)
    return render_views_around_mesh(
        mesh, num_views, radius, axis, 
        image_size, fov, light_intensity, znear, zfar, 
        normalize_depth, flags,
        return_depth, return_type
    )

def create_camera_pose_on_sphere(
    azimuth: float = 0.0, # in degrees
    elevation: float = 0.0, # in degrees
    radius: float = 3.5,
) -> np.ndarray:
    # Create a camera pose for a given azimuth and elevation
    # with the given radius.
    # The camera always looks at the origin.
    # The up vector is always [0, 1, 0].
    canonical_pose = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, radius],
        [0.0, 0.0, 0.0, 1.0]
    ])
    azimuth = np.deg2rad(azimuth)
    elevation = np.deg2rad(elevation)
    position = np.array([
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation),
        np.cos(elevation) * np.cos(azimuth),
    ])
    R = np.eye(4)
    R[:3, :3] = rotation_matrix_from_vectors(
        np.array([0.0, 0.0, 1.0]), 
        position
    )
    pose = R @ canonical_pose
    return pose

def render_single_view(
    mesh: Union[trimesh.Trimesh, trimesh.Scene],
    azimuth: float = 0.0, # in degrees
    elevation: float = 0.0, # in degrees
    radius: float = 3.5,
    image_size: tuple = (512, 512),
    fov: float = 40.0,
    light_intensity: Optional[float] = 5.0,
    num_env_lights: int = 0, 
    znear: float = 0.1,
    zfar: float = 10.0,
    normalize_depth: bool = False,
    flags: int = pyrender.constants.RenderFlags.NONE,
    return_depth: bool = False, 
    return_type: Literal['pil', 'ndarray'] = 'pil'
) -> Union[
        Image.Image, 
        np.ndarray, 
        Tuple[Image.Image, Image.Image], 
        Tuple[np.ndarray, np.ndarray]
    ]:
    
    if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
        raise ValueError("mesh must be a trimesh.Trimesh or trimesh.Scene object")
    if isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.Scene(mesh)

    scene = pyrender.Scene.from_trimesh_scene(mesh)
    light = pyrender.DirectionalLight(
        color=np.ones(3), 
        intensity=light_intensity
    ) if light_intensity is not None else None
    camera = pyrender.PerspectiveCamera(
        yfov=np.deg2rad(fov),
        aspectRatio=image_size[0]/image_size[1],
        znear=znear,
        zfar=zfar
    )
    renderer = pyrender.OffscreenRenderer(*image_size)

    camera_pose = create_camera_pose_on_sphere(
        azimuth,
        elevation,
        radius
    )

    if num_env_lights > 0:
        env_light_poses = create_circular_camera_poses(
            num_env_lights,
            radius,
            axis = np.array([0.0, 1.0, 0.0])
        )
        for pose in env_light_poses:
            scene.add(pyrender.DirectionalLight(
                color=np.ones(3),
                intensity=light_intensity
            ), pose=pose)
        # set light to None
        light = None

    image, depth = render(
        scene, renderer, camera, camera_pose, light,
        normalize_depth=normalize_depth,
        flags=flags,
        return_type=return_type
    )
    renderer.delete()

    if return_depth:
        return image, depth
    return image

def render_normal_single_view(
    mesh: Union[trimesh.Trimesh, trimesh.Scene],
    azimuth: float = 0.0, # in degrees
    elevation: float = 0.0, # in degrees
    radius: float = 3.5,
    image_size: tuple = (512, 512),
    fov: float = 40.0,
    light_intensity: Optional[float] = 5.0,
    znear: float = 0.1,
    zfar: float = 10.0,
    normalize_depth: bool = False,
    flags: int = pyrender.constants.RenderFlags.NONE,
    return_depth: bool = False,
    return_type: Literal['pil', 'ndarray'] = 'pil'
) -> Union[
        Image.Image,
        np.ndarray,
        Tuple[Image.Image, Image.Image],
        Tuple[np.ndarray, np.ndarray]
    ]:

    if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
        raise ValueError("mesh must be a trimesh.Trimesh or trimesh.Scene object")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.to_geometry()
    normals = mesh.vertex_normals
    colors = ((normals + 1.0) / 2.0 * 255).astype(np.uint8)
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=colors
    )
    mesh = trimesh.Scene(mesh)
    return render_single_view(
        mesh, azimuth, elevation, radius, 
        image_size, fov, light_intensity, znear, zfar,
        normalize_depth, flags, 
        return_depth, return_type
    )

def export_renderings(
    images: List[Image.Image],
    export_path: str,
    fps: int = 36, 
    loop: int = 0
): 
    export_type = export_path.split('.')[-1]
    if export_type == 'mp4':
        export_to_video(
            images,
            export_path,
            fps=fps,
        )
    elif export_type == 'gif':
        duration = 1000 / fps
        images[0].save(
            export_path,
            save_all=True,
            append_images=images[1:],
            duration=duration,
            loop=loop
        )
    else:
        raise ValueError(f'Unknown export type: {export_type}')
    
def make_grid_for_images_or_videos(
    images_or_videos: Union[List[Image.Image], List[List[Image.Image]]],
    nrow: int = 4, 
    padding: int = 0, 
    pad_value: int = 0, 
    image_size: tuple = (512, 512),
    return_type: Literal['pil', 'ndarray'] = 'pil'
) -> Union[Image.Image, List[Image.Image], np.ndarray]:
    if isinstance(images_or_videos[0], Image.Image):
        images = [np.array(image.resize(image_size).convert('RGB')) for image in images_or_videos]
        images = np.stack(images, axis=0).transpose(0, 3, 1, 2) # [N, C, H, W]
        images = torch.from_numpy(images)
        image_grid = make_grid(
            images,
            nrow=nrow,
            padding=padding,
            pad_value=pad_value,
            normalize=False
        ) # [C, H', W']
        image_grid = image_grid.cpu().numpy()
        if return_type == 'pil':
            image_grid = Image.fromarray(image_grid.transpose(1, 2, 0))
        return image_grid
    elif isinstance(images_or_videos[0], list) and isinstance(images_or_videos[0][0], Image.Image):
        image_grids = []
        for i in range(len(images_or_videos[0])):
            images = [video[i] for video in images_or_videos]
            image_grid = make_grid_for_images_or_videos(
                images,
                nrow=nrow,
                padding=padding,
                return_type=return_type
            )
            image_grids.append(image_grid)
        if return_type == 'ndarray':
            image_grids = np.stack(image_grids, axis=0)
        return image_grids
    else:
        raise ValueError(f'Unknown input type: {type(images_or_videos[0])}')


# from src.utils.typing_utils import *

# import os
# import numpy as np
# from PIL import Image
# import trimesh
# from trimesh.transformations import rotation_matrix
# import pyrender
# from diffusers.utils import export_to_video
# from diffusers.utils.loading_utils import load_video
# import torch
# from torchvision.utils import make_grid

# # os.environ['PYOPENGL_PLATFORM'] = 'osmesa'

# def render(
#     scene: pyrender.Scene,
#     renderer: pyrender.Renderer,
#     camera: pyrender.Camera,
#     pose: np.ndarray,
#     light: Optional[pyrender.Light] = None,
#     normalize_depth: bool = False,
#     flags: int = pyrender.constants.RenderFlags.NONE,
#     return_type: Literal['pil', 'ndarray'] = 'pil'
# ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[Image.Image, Image.Image]]:
#     camera_node = scene.add(camera, pose=pose)
#     if light is not None:
#         light_node = scene.add(light, pose=pose)
#     image, depth = renderer.render(
#         scene, 
#         flags=flags
#     )
#     scene.remove_node(camera_node)
#     if light is not None:
#         scene.remove_node(light_node)
#     if normalize_depth or return_type == 'pil':
#         depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
#     if return_type == 'pil':
#         image = Image.fromarray(image)
#         depth = Image.fromarray(depth.astype(np.uint8))
#     return image, depth

# def rotation_matrix_from_vectors(vec1, vec2):
#     a, b = vec1 / np.linalg.norm(vec1), vec2 / np.linalg.norm(vec2)
#     v = np.cross(a, b)
#     c = np.dot(a, b)
#     s = np.linalg.norm(v)
#     if s == 0:
#         return np.eye(3) if c > 0 else -np.eye(3)
#     kmat = np.array([
#         [0, -v[2], v[1]],
#         [v[2], 0, -v[0]],
#         [-v[1], v[0], 0]
#     ])
#     return np.eye(3) + kmat + kmat @ kmat * ((1 - c) / (s ** 2))

# def create_circular_camera_positions(
#     num_views: int,
#     radius: float,
#     axis: np.ndarray = np.array([0.0, 1.0, 0.0])
# ) -> List[np.ndarray]:
#     # Create a list of positions for a circular camera trajectory
#     # around the given axis with the given radius.
#     positions = []
#     axis = axis / np.linalg.norm(axis)
#     for i in range(num_views):
#         theta = 2 * np.pi * i / num_views
#         position = np.array([
#             np.sin(theta) * radius,
#             0.0,
#             np.cos(theta) * radius
#         ])
#         if not np.allclose(axis, np.array([0.0, 1.0, 0.0])):
#             R = rotation_matrix_from_vectors(np.array([0.0, 1.0, 0.0]), axis)
#             position = R @ position
#         positions.append(position)
#     return positions

# def create_circular_camera_poses(
#     num_views: int,
#     radius: float,
#     axis: np.ndarray = np.array([0.0, 1.0, 0.0])
# ) -> List[np.ndarray]:
#     # Create a list of poses for a circular camera trajectory
#     # around the given axis with the given radius.
#     # The camera always looks at the origin.
#     # The up vector is always [0, 1, 0].
#     canonical_pose = np.array([
#         [1.0, 0.0, 0.0, 0.0],
#         [0.0, 1.0, 0.0, 0.0],
#         [0.0, 0.0, 1.0, radius],
#         [0.0, 0.0, 0.0, 1.0]
#     ])
#     poses = []
#     for i in range(num_views):
#         theta = 2 * np.pi * i / num_views
#         R = rotation_matrix(
#             angle=theta,
#             direction=axis,
#             point=[0, 0, 0]
#         )
#         pose = R @ canonical_pose
#         poses.append(pose)
#     return poses

# def render_views_around_mesh(
#     mesh: Union[trimesh.Trimesh, trimesh.Scene],
#     num_views: int = 36,
#     radius: float = 3.5,
#     axis: np.ndarray = np.array([0.0, 1.0, 0.0]),
#     image_size: tuple = (512, 512),
#     fov: float = 40.0,
#     light_intensity: Optional[float] = 5.0,
#     znear: float = 0.1,
#     zfar: float = 10.0, 
#     normalize_depth: bool = False,
#     flags: int = pyrender.constants.RenderFlags.NONE,
#     return_depth: bool = False, 
#     return_type: Literal['pil', 'ndarray'] = 'pil'
# ) -> Union[
#         List[Image.Image], 
#         List[np.ndarray], 
#         Tuple[List[Image.Image], List[Image.Image]], 
#         Tuple[List[np.ndarray], List[np.ndarray]]
#     ]:
    
#     if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
#         raise ValueError("mesh must be a trimesh.Trimesh or trimesh.Scene object")
#     if isinstance(mesh, trimesh.Trimesh):
#         mesh = trimesh.Scene(mesh)

#     scene = pyrender.Scene.from_trimesh_scene(mesh)
#     light = pyrender.DirectionalLight(
#         color=np.ones(3), 
#         intensity=light_intensity
#     ) if light_intensity is not None else None
#     camera = pyrender.PerspectiveCamera(
#         yfov=np.deg2rad(fov),
#         aspectRatio=image_size[0]/image_size[1],
#         znear=znear,
#         zfar=zfar
#     )
#     renderer = pyrender.OffscreenRenderer(width=image_size[0],
#                                       height=image_size[1],
#                                       use_osmesa=True)


#     camera_poses = create_circular_camera_poses(
#         num_views, 
#         radius, 
#         axis = axis
#     )

#     images, depths = [], []
#     for pose in camera_poses:
#         image, depth = render(
#             scene, renderer, camera, pose, light, 
#             normalize_depth=normalize_depth,
#             flags=flags,
#             return_type=return_type
#         )
#         images.append(image)
#         depths.append(depth)

#     renderer.delete()

#     if return_depth:
#         return images, depths
#     return images

# def render_normal_views_around_mesh(
#     mesh: Union[trimesh.Trimesh, trimesh.Scene],
#     num_views: int = 36,
#     radius: float = 3.5,
#     axis: np.ndarray = np.array([0.0, 1.0, 0.0]),
#     image_size: tuple = (512, 512),
#     fov: float = 40.0,
#     light_intensity: Optional[float] = 5.0,
#     znear: float = 0.1,
#     zfar: float = 10.0,
#     normalize_depth: bool = False,
#     flags: int = pyrender.constants.RenderFlags.NONE,
#     return_depth: bool = False, 
#     return_type: Literal['pil', 'ndarray'] = 'pil'
# ) -> Union[
#         List[Image.Image], 
#         List[np.ndarray], 
#         Tuple[List[Image.Image], List[Image.Image]], 
#         Tuple[List[np.ndarray], List[np.ndarray]]
#     ]:
    
#     if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
#         raise ValueError("mesh must be a trimesh.Trimesh or trimesh.Scene object")
#     if isinstance(mesh, trimesh.Scene):
#         mesh = mesh.to_geometry()
#     normals = mesh.vertex_normals
#     colors = ((normals + 1.0) / 2.0 * 255).astype(np.uint8)
#     mesh.visual = trimesh.visual.ColorVisuals(
#         mesh=mesh,
#         vertex_colors=colors
#     )
#     mesh = trimesh.Scene(mesh)
#     return render_views_around_mesh(
#         mesh, num_views, radius, axis, 
#         image_size, fov, light_intensity, znear, zfar, 
#         normalize_depth, flags,
#         return_depth, return_type
#     )

# def create_camera_pose_on_sphere(
#     azimuth: float = 0.0, # in degrees
#     elevation: float = 0.0, # in degrees
#     radius: float = 3.5,
# ) -> np.ndarray:
#     # Create a camera pose for a given azimuth and elevation
#     # with the given radius.
#     # The camera always looks at the origin.
#     # The up vector is always [0, 1, 0].
#     canonical_pose = np.array([
#         [1.0, 0.0, 0.0, 0.0],
#         [0.0, 1.0, 0.0, 0.0],
#         [0.0, 0.0, 1.0, radius],
#         [0.0, 0.0, 0.0, 1.0]
#     ])
#     azimuth = np.deg2rad(azimuth)
#     elevation = np.deg2rad(elevation)
#     position = np.array([
#         np.cos(elevation) * np.sin(azimuth),
#         np.sin(elevation),
#         np.cos(elevation) * np.cos(azimuth),
#     ])
#     R = np.eye(4)
#     R[:3, :3] = rotation_matrix_from_vectors(
#         np.array([0.0, 0.0, 1.0]), 
#         position
#     )
#     pose = R @ canonical_pose
#     return pose

# def render_single_view(
#     mesh: Union[trimesh.Trimesh, trimesh.Scene],
#     azimuth: float = 0.0, # in degrees
#     elevation: float = 0.0, # in degrees
#     radius: float = 3.5,
#     image_size: tuple = (512, 512),
#     fov: float = 40.0,
#     light_intensity: Optional[float] = 5.0,
#     num_env_lights: int = 0, 
#     znear: float = 0.1,
#     zfar: float = 10.0,
#     normalize_depth: bool = False,
#     flags: int = pyrender.constants.RenderFlags.NONE,
#     return_depth: bool = False, 
#     return_type: Literal['pil', 'ndarray'] = 'pil'
# ) -> Union[
#         Image.Image, 
#         np.ndarray, 
#         Tuple[Image.Image, Image.Image], 
#         Tuple[np.ndarray, np.ndarray]
#     ]:
    
#     if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
#         raise ValueError("mesh must be a trimesh.Trimesh or trimesh.Scene object")
#     if isinstance(mesh, trimesh.Trimesh):
#         mesh = trimesh.Scene(mesh)

#     scene = pyrender.Scene.from_trimesh_scene(mesh)
#     light = pyrender.DirectionalLight(
#         color=np.ones(3), 
#         intensity=light_intensity
#     ) if light_intensity is not None else None
#     camera = pyrender.PerspectiveCamera(
#         yfov=np.deg2rad(fov),
#         aspectRatio=image_size[0]/image_size[1],
#         znear=znear,
#         zfar=zfar
#     )
#     renderer = pyrender.OffscreenRenderer(*image_size)

#     camera_pose = create_camera_pose_on_sphere(
#         azimuth,
#         elevation,
#         radius
#     )

#     if num_env_lights > 0:
#         env_light_poses = create_circular_camera_poses(
#             num_env_lights,
#             radius,
#             axis = np.array([0.0, 1.0, 0.0])
#         )
#         for pose in env_light_poses:
#             scene.add(pyrender.DirectionalLight(
#                 color=np.ones(3),
#                 intensity=light_intensity
#             ), pose=pose)
#         # set light to None
#         light = None

#     image, depth = render(
#         scene, renderer, camera, camera_pose, light,
#         normalize_depth=normalize_depth,
#         flags=flags,
#         return_type=return_type
#     )
#     renderer.delete()

#     if return_depth:
#         return image, depth
#     return image

# def render_normal_single_view(
#     mesh: Union[trimesh.Trimesh, trimesh.Scene],
#     azimuth: float = 0.0, # in degrees
#     elevation: float = 0.0, # in degrees
#     radius: float = 3.5,
#     image_size: tuple = (512, 512),
#     fov: float = 40.0,
#     light_intensity: Optional[float] = 5.0,
#     znear: float = 0.1,
#     zfar: float = 10.0,
#     normalize_depth: bool = False,
#     flags: int = pyrender.constants.RenderFlags.NONE,
#     return_depth: bool = False,
#     return_type: Literal['pil', 'ndarray'] = 'pil'
# ) -> Union[
#         Image.Image,
#         np.ndarray,
#         Tuple[Image.Image, Image.Image],
#         Tuple[np.ndarray, np.ndarray]
#     ]:

#     if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
#         raise ValueError("mesh must be a trimesh.Trimesh or trimesh.Scene object")
#     if isinstance(mesh, trimesh.Scene):
#         mesh = mesh.to_geometry()
#     normals = mesh.vertex_normals
#     colors = ((normals + 1.0) / 2.0 * 255).astype(np.uint8)
#     mesh.visual = trimesh.visual.ColorVisuals(
#         mesh=mesh,
#         vertex_colors=colors
#     )
#     mesh = trimesh.Scene(mesh)
#     return render_single_view(
#         mesh, azimuth, elevation, radius, 
#         image_size, fov, light_intensity, znear, zfar,
#         normalize_depth, flags, 
#         return_depth, return_type
#     )

# def export_renderings(
#     images: List[Image.Image],
#     export_path: str,
#     fps: int = 36, 
#     loop: int = 0
# ): 
#     export_type = export_path.split('.')[-1]
#     if export_type == 'mp4':
#         export_to_video(
#             images,
#             export_path,
#             fps=fps,
#         )
#     elif export_type == 'gif':
#         duration = 1000 / fps
#         images[0].save(
#             export_path,
#             save_all=True,
#             append_images=images[1:],
#             duration=duration,
#             loop=loop
#         )
#     else:
#         raise ValueError(f'Unknown export type: {export_type}')
    
# def make_grid_for_images_or_videos(
#     images_or_videos: Union[List[Image.Image], List[List[Image.Image]]],
#     nrow: int = 4, 
#     padding: int = 0, 
#     pad_value: int = 0, 
#     image_size: tuple = (512, 512),
#     return_type: Literal['pil', 'ndarray'] = 'pil'
# ) -> Union[Image.Image, List[Image.Image], np.ndarray]:
#     if isinstance(images_or_videos[0], Image.Image):
#         images = [np.array(image.resize(image_size).convert('RGB')) for image in images_or_videos]
#         images = np.stack(images, axis=0).transpose(0, 3, 1, 2) # [N, C, H, W]
#         images = torch.from_numpy(images)
#         image_grid = make_grid(
#             images,
#             nrow=nrow,
#             padding=padding,
#             pad_value=pad_value,
#             normalize=False
#         ) # [C, H', W']
#         image_grid = image_grid.cpu().numpy()
#         if return_type == 'pil':
#             image_grid = Image.fromarray(image_grid.transpose(1, 2, 0))
#         return image_grid
#     elif isinstance(images_or_videos[0], list) and isinstance(images_or_videos[0][0], Image.Image):
#         image_grids = []
#         for i in range(len(images_or_videos[0])):
#             images = [video[i] for video in images_or_videos]
#             image_grid = make_grid_for_images_or_videos(
#                 images,
#                 nrow=nrow,
#                 padding=padding,
#                 return_type=return_type
#             )
#             image_grids.append(image_grid)
#         if return_type == 'ndarray':
#             image_grids = np.stack(image_grids, axis=0)
#         return image_grids
#     else:
#         raise ValueError(f'Unknown input type: {type(images_or_videos[0])}')

# # def render_single_view_software(mesh, image_size=(512, 512), camera_transform=None):
# def render_single_view_software(
#     mesh: Union[trimesh.Trimesh, trimesh.Scene],
#     azimuth: float = 0.0,        # in degrees
#     elevation: float = 0.0,      # in degrees
#     radius: float = 3.5,
#     image_size: tuple = (512, 512),
#     fov: float = 40.0,
#     light_intensity: Optional[float] = 5.0,
#     num_env_lights: int = 0, 
#     znear: float = 0.1,
#     zfar: float = 10.0,
#     normalize_depth: bool = False,
#     flags: int = 0,              # ignored in software version
#     return_depth: bool = False, 
#     return_type: Literal['pil', 'ndarray'] = 'pil'
# ) -> Union[
#         Image.Image, 
#         np.ndarray, 
#         Tuple[Image.Image, Image.Image], 
#         Tuple[np.ndarray, np.ndarray]
#     ]:
    
#     if not isinstance(mesh, (trimesh.Trimesh, trimesh.Scene)):
#         raise ValueError("mesh must be a trimesh.Trimesh or trimesh.Scene object")
#     if isinstance(mesh, trimesh.Trimesh):
#         mesh = trimesh.Scene(mesh)

#     # # Position camera on a sphere
#     # def create_camera_pose_on_sphere(az, el, r):
#     #     az_rad = np.deg2rad(az)
#     #     el_rad = np.deg2rad(el)
#     #     x = r * np.cos(el_rad) * np.sin(az_rad)
#     #     y = r * np.sin(el_rad)
#     #     z = r * np.cos(el_rad) * np.cos(az_rad)
#     #     camera_transform = np.eye(4)
#     #     camera_transform[:3, 3] = [x, y, z]
#     #     # point camera to origin
#     #     # from trimesh.geometry import look_at
#     #     camera_transform[:3, :3] = look_at([x, y, z], [0, 0, 0], [0, 1, 0])
#     #     return camera_transform

#     def create_camera_pose_on_sphere(az, el, r):
#         az_rad = np.deg2rad(az)
#         el_rad = np.deg2rad(el)
#         x = r * np.cos(el_rad) * np.sin(az_rad)
#         y = r * np.sin(el_rad)
#         z = r * np.cos(el_rad) * np.cos(az_rad)
        
#         # camera position
#         camera_pos = np.array([x, y, z])
#         target = np.array([0.0, 0.0, 0.0])
#         up = np.array([0.0, 1.0, 0.0])

#         # compute forward, right, up vectors
#         forward = (target - camera_pos)
#         forward /= np.linalg.norm(forward)
#         right = np.cross(up, forward)
#         right /= np.linalg.norm(right)
#         true_up = np.cross(forward, right)

#         # construct 4x4 camera transform
#         camera_transform = np.eye(4)
#         camera_transform[:3, 0] = right
#         camera_transform[:3, 1] = true_up
#         camera_transform[:3, 2] = forward
#         camera_transform[:3, 3] = camera_pos
#         return camera_transform

#     camera_pose = create_camera_pose_on_sphere(azimuth, elevation, radius)

#     # Software render with trimesh
#     scene = mesh
#     scene.camera.transform = camera_pose
#     scene.camera.resolution = image_size

#     png_bytes = scene.save_image(resolution=image_size, visible=True)
#     image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
#     image_np = np.array(image)

#     depth_bytes = scene.save_image(resolution=image_size, visible=True,
#                                    flags=trimesh.rendering.RenderFlags.DEPTH_ONLY)
#     if depth_bytes is not None:
#         depth = np.array(Image.open(io.BytesIO(depth_bytes)))
#         if normalize_depth:
#             depth = depth / (np.max(depth) + 1e-8)
#     else:
#         depth = np.zeros(image_size[::-1])

#     if return_type == 'ndarray':
#         if return_depth:
#             return image_np, depth
#         return image_np
#     else:
#         if return_depth:
#             return image, Image.fromarray(depth)
#         return image

# def render_single_view_t3d(
#     mesh: Union[trimesh.Trimesh, trimesh.Scene],
#     azimuth: float = 0.0, # in degrees
#     elevation: float = 0.0, # in degrees
#     radius: float = 3.5,
#     image_size: tuple = (512, 512),
#     fov: float = 40.0,
#     light_intensity: Optional[float] = 5.0,
#     num_env_lights: int = 0, 
#     znear: float = 0.1,
#     zfar: float = 10.0,
#     normalize_depth: bool = False,
#     flags: int = pyrender.constants.RenderFlags.NONE,
#     return_depth: bool = False, 
#     return_type: Literal['pil', 'ndarray'] = 'pil',
#     device : str = "cuda" if torch.cuda.is_available() else "cpu",
# ) -> Union[
#         Image.Image, 
#         np.ndarray, 
#         Tuple[Image.Image, Image.Image], 
#         Tuple[np.ndarray, np.ndarray]
#     ]:
#     from pytorch3d.renderer import (
#         PerspectiveCameras,
#         RasterizationSettings,
#         MeshRenderer,
#         MeshRasterizer,
#         HardPhongShader,
#         TexturesVertex,
#         PointLights,
#         look_at_view_transform,
#     )
#     from pytorch3d.structures import Meshes
#     device = torch.device(device)

#     # ----------------------------------------
#     # Convert trimesh.Scene → trimesh.Trimesh
#     # ----------------------------------------
#     if isinstance(mesh, trimesh.Scene):
#         mesh = mesh.dump(concatenate=True)

#     verts = torch.tensor(mesh.vertices, dtype=torch.float32, device=device)
#     faces = torch.tensor(mesh.faces, dtype=torch.int64, device=device)

#     # Normalize mesh: center + scale to unit sphere
#     verts = verts - verts.mean(0)
#     scale = verts.norm(dim=1).max()
#     verts = verts / scale

#     # Simple white vertex color
#     verts_rgb = torch.ones_like(verts)[None, ...]
#     meshes = Meshes(
#         verts=[verts],
#         faces=[faces],
#         textures=TexturesVertex(verts_rgb),
#     )

#     # ----------------------------------------
#     # Camera
#     # ----------------------------------------
#     R, T = look_at_view_transform(
#         dist=radius,
#         elev=elevation,
#         azim=azimuth,
#         device=device
#     )

#     # cameras = PerspectiveCameras(
#     #     device=device,
#     #     R=R, T=T,
#     #     fov=fov,
#     #     znear=znear,
#     #     zfar=zfar
#     # )
#     # Convert FOV (degrees) → focal length (PyTorch3D expects this)
#     import math
#     fov_rad = math.radians(fov)
#     focal_length = 1.0 / math.tan(fov_rad / 2.0)

#     cameras = PerspectiveCameras(
#         device=device,
#         R=R,
#         T=T,
#         focal_length=((focal_length, focal_length),),
#         principal_point=((0.0, 0.0),),
#         # znear=znear,
#         # zfar=zfar,
#     )

#     # ----------------------------------------
#     # Lights
#     # ----------------------------------------
#     if light_intensity is None:
#         lights = None
#     else:
#         # Main directional or point light
#         lights = PointLights(
#             device=device,
#             location=[[0.0, 2.0, 2.5]],
#             ambient_color=[[0.3, 0.3, 0.3]],
#             diffuse_color=[[light_intensity / 5] * 3],
#             specular_color=[[0.2, 0.2, 0.2]],
#         )

#         # Add extra environment lights
#         if num_env_lights > 0:
#             locs = []
#             for i in range(num_env_lights):
#                 angle = 360 * i / num_env_lights
#                 rad = np.deg2rad(angle)
#                 x = np.sin(rad) * radius
#                 z = np.cos(rad) * radius
#                 locs.append([x, 1.0, z])

#             lights = PointLights(
#                 device=device,
#                 location=locs,
#                 ambient_color=[[0.4] * 3] * num_env_lights,
#                 diffuse_color=[[light_intensity / 10] * 3] * num_env_lights,
#                 specular_color=[[0.1] * 3] * num_env_lights,
#             )

#     # ----------------------------------------
#     # Rasterization + Shader
#     # ----------------------------------------
#     raster_settings = RasterizationSettings(
#         image_size=image_size,
#         blur_radius=0.0,
#         faces_per_pixel=1,
#     )

#     renderer = MeshRenderer(
#         rasterizer=MeshRasterizer(
#             cameras=cameras,
#             raster_settings=raster_settings,
#         ),
#         shader=HardPhongShader(
#             device=device,
#             cameras=cameras,
#             lights=lights
#         ),
#     )

#     # ----------------------------------------
#     # Render RGB
#     # ----------------------------------------
#     with torch.no_grad():
#         output = renderer(meshes)

#     rgb = output[0, ..., :3]
#     rgb = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

#     if not return_depth:
#         return Image.fromarray(rgb) if return_type == "pil" else rgb

#     # ----------------------------------------
#     # Render depth map
#     # ----------------------------------------
#     with torch.no_grad():
#         fragments = renderer.rasterizer(meshes, cameras=cameras)
#         depth = fragments.zbuf[0, ..., 0].cpu().numpy()

#     # Normalize depth if needed
#     if normalize_depth:
#         mask = depth > 0
#         if np.any(mask):
#             dmin, dmax = depth[mask].min(), depth[mask].max()
#             depth = (depth - dmin) / (dmax - dmin + 1e-6)

#     depth_out = depth if return_type == "ndarray" else Image.fromarray((depth * 255).astype(np.uint8))

#     img_out = Image.fromarray(rgb) if return_type == "pil" else rgb
#     if return_depth:
#         return img_out, depth_out
#     return image_out
