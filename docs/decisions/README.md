# Architecture decision records (ADRs)

Every decision that changes the structure, a tool or the marks on generated meshes becomes an ADR here. Copy `0000-template.md`, number it in sequence and never rewrite an accepted ADR: create a new one that supersedes it.

| ADR | Decision | Status |
|---|---|---|
| `0001-one-extension-per-stage.md` | Each stage is an independent extension | Superseded by 0008 |
| `0002-layers-within-a-stage.md` | core, services, operators and ui layers | Accepted |
| `0003-bpy-from-pypi-for-tests.md` | Tests and builds with `bpy` from PyPI, pytest and ruff | Accepted |
| `0004-blender-5-2-lts-minimum.md` | Blender 5.2 LTS as the minimum version | Accepted |
| `0005-english-for-code-and-docs.md` | Code and documentation in English, README also in Portuguese | Accepted |
| `0006-superpowers-plugin.md` | Superpowers plugin for the development workflow | Accepted |
| `0007-managed-comfyui-engine.md` | Managed ComfyUI engine | Accepted |
| `0008-one-plugin.md` | One plugin instead of one extension per stage | Accepted |
| `0009-bundled-retopology-engine.md` | Retopology engine compiled from pinned sources and shipped in the zip | Accepted |
| `0010-retopology-panel-and-background-blender.md` | Retopology in a panel, its geometry in a background Blender | Accepted |
| `0011-mirror-by-making-one-part.md` | Mirror by making one part of the mesh | Accepted |
| `0012-heat-map-and-quad-sizes.md` | A heat map decides the size of the quads | Accepted |
| `0013-lines-drawn-over-the-mesh.md` | Lines drawn over the mesh guide the edges | Accepted |
| `0014-retopology-settings.md` | Settings that fine-tune the retopology before it is made | Accepted |
| `0015-retopology-card-and-one-texture.md` | A Retopology card, and one texture for both meshes | Accepted |
| `0016-clean-dense-then-fewer-quads.md` | Clean the mesh, start with many quads and take out the ones the shape does not need | Accepted |
| `0017-nearly-symmetric-meshes.md` | A mesh with two nearly alike sides is made from one of them, and only what differs gets quads of its own | Accepted |
| `0018-strong-corners-hold-the-rows.md` | Strong corners get close rows on both sides | Accepted |
