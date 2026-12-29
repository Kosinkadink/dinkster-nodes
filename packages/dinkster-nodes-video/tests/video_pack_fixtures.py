"""Install the video provider's codecs without transferring type ownership."""

import tomllib
from pathlib import Path

from dinkster_api.v1 import TypeRegistry
from dinkster_video import register_types

from dinkster.compose import PackInfo, PackSpec, ServingComposer


def register_video_types(registry: TypeRegistry) -> None:
    with registry.registering_pack(
        "dinkster-video", ("INTERP_MODEL", "OPTICAL_FLOW"), allow_bare=True
    ):
        register_types(registry)


async def compose_video_packs(
    composer: ServingComposer,
    native: Path,
    fixture: Path,
    *,
    in_process: bool,
    worker_group: str,
) -> None:
    # The video pack saves animated images with the image pack's encoders.
    image = native.parents[1] / "dinkster-nodes-image" / "dinkster-pack.toml"
    utilities = native.parents[1] / "dinkster-nodes-utilities" / "dinkster-pack.toml"
    published = {
        image: {
            "dinkster-image": PackInfo(
                "Image", version=tomllib.loads(image.read_text())["pack"]["version"]
            )
        },
        utilities: {"dinkster-utilities": PackInfo("Utilities", version="0.0.27")},
        native: {"dinkster-video": PackInfo("Video", version="0.0.1")},
    }
    manifests = (image, utilities, native, fixture)
    for manifest in manifests:
        await composer.add_pack(
            PackSpec(
                manifest,
                in_process=in_process,
                trust_reserved=True,
                packs=published.get(manifest),
                worker_group=None if in_process else worker_group,
                group_manifests=() if in_process else manifests,
            )
        )
