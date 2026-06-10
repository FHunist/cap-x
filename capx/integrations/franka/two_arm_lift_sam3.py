"""SAM3-port of `FrankaTwoArmLiftApi`.

The original `FrankaTwoArmLiftApi` (see `two_arm_lift.py`) is the only task
API in the CaP-X repo that was *not* migrated to SAM3 — it still uses the
legacy two-stage OWL-ViT (detect) + SAM2 (segment) pipeline. This subclass
swaps that out for a single SAM3 text-prompted segmentation call, matching
the pattern used everywhere else (e.g. `control.py` with `use_sam3=True`).

It overrides only:
- `__init__` — replace OWL-ViT + SAM2 init with SAM3 init; keep GraspNet/PyRoki.
- `_get_handle_pose_with_graspnet` — single SAM3 call returns box + mask + score
  in one shot, so we skip the separate detect → segment-from-box → instance-
  selection dance.

All pose math (depth → world transform) is reused verbatim from the parent.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import viser.transforms as vtf

from capx.envs.base import BaseEnv
from capx.integrations.franka.two_arm_lift import FrankaTwoArmLiftApi, _draw_boxes
from capx.integrations.motion.pyroki_context import get_pyroki_context
from capx.integrations.vision.graspnet import init_contact_graspnet
from capx.integrations.vision.sam3 import init_sam3
from capx.utils.camera_utils import obs_get_rgb
from capx.utils.depth_utils import depth_to_pointcloud


class FrankaTwoArmLiftSam3Api(FrankaTwoArmLiftApi):
    """Two-arm lift API using SAM3 for grounded segmentation."""

    def __init__(self, env: BaseEnv) -> None:
        # NOTE: deliberately bypass FrankaTwoArmLiftApi.__init__ (which loads
        # OWL-ViT + SAM2). Re-do the lightweight parent-of-parent setup, then
        # add SAM3 + GraspNet (and pyroki context) ourselves.
        # Equivalent of `ApiBase.__init__`:
        from capx.integrations.base_api import ApiBase
        ApiBase.__init__(self, env)

        from capx.integrations.motion import pyroki_snippets as pks  # type: ignore
        import viser.transforms as vtf_mod  # type: ignore

        ctx = get_pyroki_context("panda_description", target_link_name="panda_hand")
        self._robot = ctx.robot
        self._target_link_name = ctx.target_link_name
        self._pks = pks
        self._vtf = vtf_mod
        self.cfg = None
        self.cfg_1 = None
        self._debug = False

        print("init franka two arm lift api (SAM3 port)")
        self.sam3_seg_fn = init_sam3()
        print("init sam3 seg fn")
        self.grasp_net_plan_fn = init_contact_graspnet(device="cuda")
        print("init grasp net plan fn")

    # ------------------------------------------------------------------
    # Perception override
    # ------------------------------------------------------------------

    def _get_handle_pose_with_graspnet(
        self, object_name: str, index: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """SAM3 returns box + mask + score per detection in one call — so we
        don't need a separate detect → segment-from-box → instance-selection
        chain like the OWL-ViT + SAM2 path does.
        """
        start_time = time.time()

        obs = self._env.get_observation()
        rgb_imgs = obs_get_rgb(obs)
        rgb_image = rgb_imgs["agentview"]
        rgb = rgb_image.copy()

        # One call: get all SAM3 detections matching the text prompt.
        results = self.sam3_seg_fn(rgb, text_prompt=object_name)
        if len(results) == 0:
            raise ValueError(
                f"No SAM3 detections for '{object_name}'; perception failure"
            )

        # Sort by confidence; pick the `index`-th candidate.
        results.sort(key=lambda r: r.get("score", 0.0), reverse=True)
        candidate_limit = 5
        candidates = results[:candidate_limit]
        if index >= len(candidates):
            raise ValueError(
                f"Requested index {index} for '{object_name}', but SAM3 returned "
                f"only {len(candidates)} candidates."
            )
        target = candidates[index]
        mask = np.asarray(target["mask"], dtype=bool)
        box = target["box"]

        if self._debug:
            from PIL import Image
            Image.fromarray(rgb_image).save(
                f"vision_det_sam3_original_{object_name}_{index}.jpg"
            )
            _draw_boxes(rgb, [box], [object_name], scores=[target.get("score", 0.0)]).save(
                f"vision_det_sam3_{object_name}_{index}.jpg"
            )

        # Depth → 3D point cloud, masked to the selected instance.
        depth_raw = obs["agentview"]["images"]["depth"]
        depth = np.asarray(depth_raw).copy()
        if depth.ndim == 3:
            depth_2d = depth[:, :, 0]
        else:
            depth_2d = depth

        valid_depth = ~np.isnan(depth_2d)
        # If the mask doesn't line up with rgb shape (rare), bail out.
        if mask.shape != depth_2d.shape:
            try:
                mask = mask.reshape(depth_2d.shape)
            except ValueError as exc:
                raise RuntimeError(
                    f"SAM3 mask shape {mask.shape} does not match depth shape "
                    f"{depth_2d.shape}"
                ) from exc

        valid_mask = valid_depth & mask
        valid_indices = np.where(valid_mask.flatten())[0]
        if len(valid_indices) == 0:
            raise ValueError(
                f"No valid depth points inside SAM3 mask for '{object_name}'"
            )

        all_points_3d = depth_to_pointcloud(depth_2d, obs["agentview"]["intrinsics"])
        points_3d = all_points_3d[valid_indices]
        bbox_center_cam = np.mean(points_3d, axis=0)

        # Camera → world transform (identical to the parent).
        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs["agentview"]["pose"][3:]),
            translation=obs["agentview"]["pose"][:3],
        )
        bbox_center_cam_tf = vtf.SE3.from_translation(bbox_center_cam)
        bbox_center_world_tf = cam_extr_tf @ bbox_center_cam_tf
        bbox_center_world = bbox_center_world_tf.translation()

        del start_time  # kept for parity with parent signature; not used here
        return None, None, bbox_center_world
