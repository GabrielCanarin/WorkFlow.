# ADR 0017: One layout for the two sides of a nearly symmetric mesh

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

An armor is the same on both sides except for the end of its belt. The mirror of ADR 0011 cannot make it, because it loses that end or puts it on both sides. Without the mirror the engine gives each side its own layout: on that armor only 17% of the surface had the same quads on the other side, although a person sees two equal shoulders and two equal halves of the chest.

## Decision

When no mirror is on and nothing was painted or drawn on the mesh, the first step after cleaning it compares its sides. If they are nearly alike the mesh is made this way, and otherwise exactly as before:

1. **Compare.** `services/symmetry.py` tries every upright plane, also between the axes. From a match of 90% on, `services/surface_twin.py` lays one side on the other and finds the places without a counterpart. A side that only leans or bends takes its surroundings along and does not count. If more than 15% of the surface has no counterpart, the sides are not alike: hair with 18% was made twice, because the quads of one side did not fit the other in the end.
2. **Make one side.** `services/surface_even.py` takes out what differs, closes the place with a calm surface and reflects the rest. Both sides are made at the same time and reflected as in ADR 0011, and the one with the fewest irregular and folded places stays. A small part of the shape that only one side keeps, like a nozzle beside the middle, counts more: each quad of it is worth 15 of those places.
3. **Bring it back.** The reflected quads move onto the real surface of their side. The other side is not touched.
4. **Fill in what differs.** `services/surface_patch.py` takes the quads over each part out in whole rows and cuts the same part out of the real surface. The engine makes quads for it with a fixed number of them along its border (`WF_BORDER`), so they meet the ones around it vertex by vertex. Several densities are tried, and the one with the fewest flaws is sewn in (`services/surface_sew.py`). A part has to bring back more quads of the shape than the flaws it adds; if it does not, the reflected quads stay. A loose object always gets its own quads.

If any of these steps fails, or more than 3% of the shape would be lost, the mesh is made in the old way.

## Alternatives considered

### Ask the engine for a symmetric flow over the whole mesh

- **Pros:** no seam and nothing to sew.
- **Cons:** the engine places its singular points and rounds the number of quads on each side by itself, so a flow that is symmetric does not give the same quads.
- **Why not:** it gives similar sides, not equal ones.

### Mirror as in ADR 0011 and move the vertices onto the other side

- **Pros:** half of the work, and no part to fill in.
- **Cons:** the end of a belt has no quads to be made of. They stretch or fold over it.
- **Why not:** what exists on one side only is the reason not to use the mirror.

## Consequences

- **Positive:** the two sides have the same quads wherever they have the same shape, without the user choosing anything. On the armor the share of the surface with the same quads on the other side went from 17% to 76%, on a body from 18% to 95% and on a helmet from 30% to 95%, with as many quads and about as many irregular vertices as before.
- **Negative:** what differs has irregular vertices around it, as any patch has. A mesh with many parts that differ takes longer. Detail that is smaller than about two quads and exists on one side only is smoothed over. A mesh that was painted or drawn on is not made this way, because a stroke is meant for the side it is on.

## How to undo

Remove `runtime/twin_run.py`, `services/twin_steps.py`, `services/surface_twin.py`, `services/surface_even.py`, `services/surface_rim.py`, `services/surface_patch.py` and `services/surface_sew.py`, `_twin` and `_twin_quads` in `runtime/retopology.py`, `upright_match` in `services/symmetry.py`, `held` in `services/surface_coarse.py` and `fixedBorder` in `retopology_engine/patches/quadwild.patch`.
