# UV unwrap plan for Dust GLB textures

Status: plan only, nothing implemented yet.

## Problem
Dust GLBs have no UV coordinates. Automatic unwrap (smart project, xatlas) cuts the mesh into
islands that are rescaled independently, so the texture stretches or shows seams.

## Decision
Choose the unwrap per part with a deterministic classifier, not an LLM.

| Part shape (from its bounds and normals) | Method |
|---|---|
| Body of revolution (belly, lid) | Profile unroll: u = angle x radius, v = arc length along the profile. Lid on top uses planar projection. |
| Elongated (legs, arms, spout, handle) | Cylinder projection along the long axis. |
| Flat panel (seat, back) | Cube projection. |
| Anything else | Fallback: xatlas per part. |

An LLM is optional and only names parts (for example seat, leg) so wood and fabric can be assigned.

## Open points
- Seam placement: keep the seam on the back, away from the default view.
- Shoulder band between the planar zone and the profile zone: visible line, not solved yet.
- Texture repeat: body repeated twice around; check tiling at the seam.

## Checks
- Teapot (porcelain): profile unroll on body, planar on lid, cylinder on spout and handle.
- Armchair: cube on seat and back, cylinder on legs and arms.
