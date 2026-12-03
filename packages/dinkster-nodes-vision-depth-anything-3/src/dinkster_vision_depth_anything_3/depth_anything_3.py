"""Depth Anything 3 loading, geometry prediction, visualization and meshing."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    ASSET_TYPE,
    CORE_COMBO,
    CORE_INT,
    DA3_MODEL_TYPE,
    GEOMETRY_TYPE,
    IMAGE_TYPE,
    AssetRef,
    AssetWidget,
    ComboWidget,
    DynamicComboOption,
    DynamicComboSpec,
    InputSpec,
    LocalAssetRef,
    Node,
    NodeSchema,
    NumberWidget,
    OutputSpec,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)


class LoadDA3Model(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.depth.anything.3.load_da3_model",
            display_name="Load Depth Anything 3",
            category="model/loaders",
            inputs=(
                InputSpec(
                    "model_name",
                    TypeExpr.concrete(ASSET_TYPE),
                    widget=AssetWidget(
                        kind="model/geometry-estimation", accept=("application/octet-stream",)
                    ),
                ),
                InputSpec(
                    "weight_dtype",
                    TypeExpr.concrete(CORE_COMBO),
                    default="default",
                    widget=ComboWidget(("default", "fp16", "bf16", "fp32")),
                ),
            ),
            outputs=(OutputSpec("DA3_MODEL", TypeExpr.concrete(DA3_MODEL_TYPE)),),
        )
        return with_identity_replacement(schema, "LoadDA3Model")

    @classmethod
    def execute(cls, *, model_name: object, weight_dtype: str) -> Mapping[str, object]:
        if not isinstance(model_name, (AssetRef, LocalAssetRef)):
            raise TypeError("model_name must be an AssetRef or LocalAssetRef")
        path = str(model_name.local_path())
        initialize_inference_process()
        torch = importlib.import_module("torch")
        sd = importlib.import_module("dinkster_inference.sd")
        options: dict[str, object] = {}
        if weight_dtype == "fp16":
            options["dtype"] = torch.float16
        elif weight_dtype == "bf16":
            options["dtype"] = torch.bfloat16
        elif weight_dtype == "fp32":
            options["dtype"] = torch.float32
        return cls.outputs(DA3_MODEL=sd.load_diffusion_model(path, model_options=options))


class DA3Inference(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.depth.anything.3.da3_inference",
            display_name="Run Depth Anything 3",
            category="image/geometry estimation",
            description="Run Depth Anything 3 on an image. In multi-view mode each image is "
            "treated as a separate view of the same scene.",
            search_terms=(
                "depth",
                "geometry",
                "da3",
                "depth anything",
                "monocular",
                "pointmap",
                "sky",
                "3d",
                "metric depth",
                "disparity",
            ),
            inputs=(
                InputSpec("da3_model", TypeExpr.concrete(DA3_MODEL_TYPE)),
                InputSpec("image", TypeExpr.concrete(IMAGE_TYPE)),
                InputSpec(
                    "resolution",
                    TypeExpr.concrete(CORE_INT),
                    default=504,
                    widget=NumberWidget(min=140, max=2520, step=14),
                    doc="Model processing resolution; output returns to the original size.",
                ),
                InputSpec(
                    "resize_method",
                    TypeExpr.concrete(CORE_COMBO),
                    default="upper_bound_resize",
                    widget=ComboWidget(("upper_bound_resize", "lower_bound_resize")),
                    doc="Scale the longest side (upper) or shortest side (lower) to resolution.",
                ),
            ),
            combos=(
                DynamicComboSpec(
                    "mode",
                    (
                        DynamicComboOption("mono"),
                        DynamicComboOption(
                            "multiview",
                            (
                                InputSpec(
                                    "ref_view_strategy",
                                    TypeExpr.concrete(CORE_COMBO),
                                    default="saddle_balanced",
                                    widget=ComboWidget(
                                        ("saddle_balanced", "saddle_sim_range", "first", "middle")
                                    ),
                                ),
                                InputSpec(
                                    "pose_method",
                                    TypeExpr.concrete(CORE_COMBO),
                                    default="cam_dec",
                                    widget=ComboWidget(("cam_dec", "ray_pose")),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            input_order=("da3_model", "image", "resolution", "resize_method", "mode"),
            outputs=(
                OutputSpec(
                    "da3_geometry", TypeExpr.concrete(GEOMETRY_TYPE), display_name="geometry"
                ),
            ),
        )
        return with_identity_replacement(schema, "DA3Inference")

    @classmethod
    def execute(
        cls,
        *,
        da3_model: Any,
        image: Any,
        resolution: int = 504,
        resize_method: str = "upper_bound_resize",
        mode: str = "mono",
        **inputs: Any,
    ) -> Mapping[str, object]:
        image = materialize_image(image)
        assert image.ndim == 4 and image.shape[-1] == 3, (
            f"expected (B,H,W,3) IMAGE; got {tuple(image.shape)}"
        )
        diffusion = da3_model.model.diffusion_model
        if mode != "mono":
            pose_method = inputs["mode.pose_method"]
            has_camera = diffusion.cam_dec is not None
            has_dualdpt = diffusion.head_type == "dualdpt"
            if not has_camera and not has_dualdpt:
                raise ValueError(
                    "multi-view mode requires Small or Base model. The loaded model "
                    f"(head_type='{diffusion.head_type}') does not support cross-view "
                    "attention or camera pose estimation. Switch mode to 'mono', or "
                    "load Small or Base model for mult-view."
                )
            if pose_method == "cam_dec" and not has_camera:
                raise ValueError(
                    "pose_method='cam_dec' requires a camera decoder, but the loaded "
                    f"model (head_type='{diffusion.head_type}') does not have one. "
                    "Use pose_method='ray_pose' instead."
                )
            if pose_method == "ray_pose" and not has_dualdpt:
                raise ValueError(
                    "pose_method='ray_pose' requires a DualDPT head, but the loaded "
                    f"model has a '{diffusion.head_type}' head. Use pose_method='cam_dec' instead."
                )
        initialize_inference_process()
        torch = importlib.import_module("torch")
        mm = importlib.import_module("dinkster_inference.model_management")
        preprocess = importlib.import_module("dinkster_inference.ldm.depth_anything_3.preprocess")
        mm.load_model_gpu(da3_model)
        device = mm.get_torch_device()
        dtype = diffusion.dtype if diffusion.dtype is not None else torch.float32
        batch, height, width, _ = image.shape
        geometry: dict[str, Any] = {"image": image.cpu()}
        cameras: list[Any] = []
        poses: list[Any] = []
        collected: dict[str, list[Any]] = {key: [] for key in ("depth", "confidence", "sky")}
        for start in range(batch if mode == "mono" else 1):
            pixels = image[start : start + 1] if mode == "mono" else image
            x = preprocess.preprocess_image(
                pixels.to(device), process_res=resolution, method=resize_method
            ).to(dtype=dtype)
            with torch.no_grad():
                output = (
                    diffusion(x)
                    if mode == "mono"
                    else diffusion(
                        x.unsqueeze(0),
                        use_ray_pose=inputs["mode.pose_method"] == "ray_pose",
                        ref_view_strategy=inputs["mode.ref_view_strategy"],
                    )
                )
            for source, target in (
                ("depth", "depth"),
                ("depth_conf", "confidence"),
                ("sky", "sky"),
            ):
                if source in output:
                    values = (
                        torch.nn.functional.interpolate(
                            output[source].unsqueeze(1).float(),
                            size=(height, width),
                            mode="bilinear",
                            align_corners=False,
                        )
                        .squeeze(1)
                        .cpu()
                    )
                    collected[target].append(values)
            if "intrinsics" in output:
                camera = output["intrinsics"].float().cpu().reshape(-1, 3, 3).clone()
                camera[:, 0] *= width / x.shape[-1]
                camera[:, 1] *= height / x.shape[-2]
            else:
                # Monocular DA3 does not estimate a camera; retain its 60-degree approximation.
                focal = float(width) * 0.7
                camera = (
                    torch.tensor(
                        [
                            [focal, 0.0, (width - 1) / 2],
                            [0.0, focal, (height - 1) / 2],
                            [0.0, 0.0, 1.0],
                        ]
                    )
                    .unsqueeze(0)
                    .expand(len(pixels), 3, 3)
                    .clone()
                )
            cameras.append(camera)
            if "extrinsics" in output:
                poses.append(output["extrinsics"].float().cpu().reshape(-1, 3, 4))
        geometry["depth"] = torch.cat(collected.pop("depth"), dim=0).contiguous()
        geometry["intrinsics"] = torch.cat(cameras).contiguous()
        if poses:
            geometry["extrinsics"] = torch.cat(poses).contiguous()
        for key, values in collected.items():
            if values:
                geometry[key] = torch.cat(values, dim=0).contiguous()
        return cls.outputs(da3_geometry=geometry)
