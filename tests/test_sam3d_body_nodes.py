"""SAM3D Body schemas remain discoverable without the tensor runtime."""

import subprocess
import sys

from dinkster_api.v1 import AssetWidget
from dinkster_vision_sam3d_body.sam3d_body import SAM3DBody_Loader


def test_sam3d_loader_uses_detection_model_asset() -> None:
    widget = SAM3DBody_Loader.define_schema().inputs[0].widget
    assert isinstance(widget, AssetWidget) and widget.kind == "model/detection"


def test_sam3d_discovery_is_tensor_runtime_free() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['scipy'] = None\n"
            "sys.modules['dinkster_inference'] = None\n"
            "from dinkster_vision_sam3d_body import (\n"
            "    sam3d_body, sam3d_export, sam3d_expression, sam3d_prediction\n"
            ")\n"
            "prefix = 'dinkster.vision.sam3d.body.'\n"
            "classes = (sam3d_body.SAM3DBody_Loader, sam3d_prediction.SAM3DBody_Predict,\n"
            "           sam3d_expression.SAM3DBody_FaceExpression, sam3d_body.SAM3DBody_Smooth,\n"
            "           sam3d_export.BuildPoseFile)\n"
            "assert tuple(node.define_schema().node_type for node in classes) == (\n"
            "    prefix + 'sam3_d_body_loader', prefix + 'sam3_d_body_predict',\n"
            "    prefix + 'sam3_d_body_face_expression', prefix + 'sam3_d_body_smooth',\n"
            "    prefix + 'build_pose_file')\n",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
