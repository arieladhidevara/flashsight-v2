def build_projector_dot_grid_points(*args, **kwargs):
    from flashsight.runtime import build_projector_dot_grid_points as _impl

    return _impl(*args, **kwargs)


def render_projector_dot_frame(*args, **kwargs):
    from flashsight.runtime import render_projector_dot_frame as _impl

    return _impl(*args, **kwargs)


def detect_projected_dot_center(*args, **kwargs):
    from flashsight.runtime import detect_projected_dot_center as _impl

    return _impl(*args, **kwargs)


def run_auto_3d_projector_calibration(*args, **kwargs):
    from flashsight.runtime import run_auto_3d_projector_calibration as _impl

    return _impl(*args, **kwargs)


def run_startup_projector_3d_calibration(*args, **kwargs):
    from flashsight.runtime import run_startup_projector_3d_calibration as _impl

    return _impl(*args, **kwargs)


__all__ = [
    "build_projector_dot_grid_points",
    "render_projector_dot_frame",
    "detect_projected_dot_center",
    "run_auto_3d_projector_calibration",
    "run_startup_projector_3d_calibration",
]

