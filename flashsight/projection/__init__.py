from flashsight.projection.mapping import (
    apply_camera_coverage_mask,
    apply_camera_view_crop,
    build_camera_coverage_mask_from_homography,
    build_camera_coverage_mask_from_projection3d,
    build_camera_projector_coverage_mask,
    build_projector_red_mask,
    compute_camera_view_crop_rect,
    map_view_xy_to_source_xy,
    project_mask_to_projector_u8,
)
from flashsight.projection.rendering import (
    blend_projector_gradient_overlay,
    blend_projector_overlay,
    compose_projector_layers,
    draw_dashed_contour_from_mask,
    make_depth_arctic_view,
    paint_depth_target_red,
)

__all__ = [
    "build_camera_coverage_mask_from_homography",
    "build_camera_coverage_mask_from_projection3d",
    "build_camera_projector_coverage_mask",
    "apply_camera_coverage_mask",
    "compute_camera_view_crop_rect",
    "apply_camera_view_crop",
    "map_view_xy_to_source_xy",
    "project_mask_to_projector_u8",
    "build_projector_red_mask",
    "blend_projector_overlay",
    "blend_projector_gradient_overlay",
    "draw_dashed_contour_from_mask",
    "compose_projector_layers",
    "make_depth_arctic_view",
    "paint_depth_target_red",
]
