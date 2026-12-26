# ADR 0018: Strong corners get close rows on both sides

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

An artist holds a hard corner with rows of quads that come closer on both sides of it, and leaves the quads even and relaxed everywhere else. Our flow was right, but the rows crossed the sole of a boot or the frame of a visor near the corner and not on it, and the same large quads went over it (ADR 0016).

Holding every corner in the flow itself was tried several times. The flow then goes from one corner to the next and is worse everywhere else. So the plan of the flow stays as it was, and only what is made of it changes.

## Decision

- **Tell a corner from a mark** (`services/surface_corners.py`). The lines where the surface bends most are read closer than the ones that guide the flow, because the two corners of a plate are less than a quad apart. Both sides of a scratch are at the same height and face the same way, however deep it is, so a short line stays only when the surface turns or steps across it. A corner rounded over more than a quad is found by reading again with wider quads. Quads are here those of a mesh of 12,000. It runs in a second Blender while the engine prepares the surface.
- **Make the mesh in two ways, from one plan of the engine** (`runtime/corner_run.py`), at the same time:
  1. **Plain quads with thinner rows added** (`services/surface_reinforce.py`). The rows that already run along a corner slide onto it, and the strips of quads beside them are split, 0.25 and 0.6 of a quad from it. A strip is split from end to end, so no vertex gets another number of edges, and only when half of it runs beside corners. One that goes on where the quads are narrow already, like the grip of a sword, is left out. Nothing else moves.
  2. **Quads that follow the corners from the start** (`services/surface_follow.py`). The dense quads of the engine are straightened along the plan (`services/surface_align.py`) and their rows put on the corners (`services/surface_settle.py`), so those are the last ones to be taken out. What is left stays close to square. Thin rows go beside the corners (`services/surface_support.py`), or close around one that ends in the middle of the mesh (`services/surface_ringed.py`), and all the rows are eased together (`services/surface_relax.py`).
- **Keep the second one when its rows stay on the long corners** as far as those of the first, or nearly, and it folds no more quads. The first one keeps the flow of a boot, and the second is calmer on a helmet or a gas bottle. A corner is long from 25 quads on, when it turns by more than 35 degrees.
- **Do not try the second way on hair, feathers and torn cloth.** Their corners are many and short. It needs long ones that make up at least 15% of all.
- **Never pay with the flow.** When the user typed a number of quads, the thinner rows take their share out of the plain ones: fewer are left in the last step, on the same plan. In Auto they come on top, at most 20%.
- **Put loops in the small rings of the shape** (`rings_apart` in `services/surface_drawn.py`), like the rim of a disc, as in a circle the user draws (ADR 0013). Only the second way does it.
- **Leave what the user drew alone.** The rows along a drawn line stay where the flow put them.

## Alternatives considered

### Hold an edge of the flow on every corner

- **Pros:** each corner gets its row for sure.
- **Cons:** the irregular vertices of a helmet went from 1.2% to 5.2%, and those of a boot from 3.4% to 11.3%.
- **Why not:** crooked rows are worse than a soft corner.

### A plan of its own for the second way, on a shape with its corners back

- **Pros:** the toe and the collar of a boot come out better.
- **Cons:** the engine runs three times, and a piece took two to four minutes instead of less than one. On a helmet and a gas bottle nobody could tell the result from this one.
- **Why not:** the time is felt on every piece, and the gain was seen on one.

### Only move the rows closer

- **Pros:** no quad is added.
- **Cons:** the rows further away stretch or bend to make room, and a corner gets small squares instead of thin rows.
- **Why not:** it did not look like the mesh of an artist, and was turned down.

### Fewer quads for the whole engine to make room

- **Pros:** the number typed comes out without a second pass of the last step.
- **Cons:** the engine finds another plan for another number, and small faces lost their eyes and ears.
- **Why not:** the plan is what must not change.

### A slider for how strong a corner has to be

- **Pros:** the user decides about each mark.
- **Cons:** an option for creases was tried and taken out, because nobody could tell what it did.
- **Why not:** it has to work by itself.

## Consequences

- **Positive:** the corners of soles, plates, rims and frames come out where they are, with closer rows on both sides, and the flow stays.
- **Positive:** nothing in it knows what the piece is.
- **Negative:** in Auto a mesh has up to 20% more quads than before.
- **Negative:** a corner no row runs along stays as soft as it was, and so do the soft folds of a body.
- **Negative:** a scratch longer than 18 quads is taken for a corner.
- **Negative:** one more Blender is open while a mesh is made.
- **Time**, on four cores at 2.3 GHz: 33 to 61 seconds for most of 25 pieces. Cloth and hair in shreds take 63 to 85, because their tears are closed with three more rounds of voxels, and a thin necklace whose sides do not fit each other takes 100.

## How to undo

Remove `runtime/corner_run.py` and `services/corner_steps.py`, with the services only they use, and read `fitted.npz` in `_finished` of `runtime/retopology.py`.
