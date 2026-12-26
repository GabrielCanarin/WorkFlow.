# Pipeline: from one image to textured meshes

The plugin works on a canvas, a node editor of its own. Each card is one step.

```text
Image ──► Parts ──► Part ──► Views ──► 3D ──► Retopology ──► Texture
  │                            ▲              │                  ▲
  │                            │              └──────────────────┘   without a low poly
  └────────────────────────────┘   an image that is not taken apart goes in whole
```

## Cards

| Card | Receives | Delivers |
|---|---|---|
| Image | An image file, or an image pasted with Ctrl+V | The picture, with or without its background |
| Parts | The Image card | A list of parts, suggested by the AI or typed, and one Part card for each |
| Part | A row of the Parts card | The part alone and complete on white, in 1 to 8 variations to choose from |
| Views | An Image or a Part card | Drawings of the other sides, so the back is not guessed |
| 3D | An Image, a Part or a Views card | A mesh at the typed height, refined with Hi3D up to 1,000,000 faces |
| Retopology | The 3D card | A low poly of clean quads in the place of the mesh, which is only hidden |
| Texture | The 3D or the Retopology card | UVs and a material with color, metal, roughness and AO maps, up to 4K. A low poly gets a copy of them and a normal map with the detail of the high poly, so the AI paints once |

Every card runs from its own Generate button. Play, on the canvas header, runs all of them in order. The Retopology card is optional, and has only the settings that need nothing to look at (ADR 0015); the Low Poly tick of the Parts card, on by default, puts one in the flow of each part. Deleting a card with X or Delete wires the card before it to the one after, when one takes what the other gives.

## Retopology

The **Retopology** panel, in the `WorkFlow` tab of the 3D view, makes a clean mesh of quads from the selected mesh, whether the plugin made it or not (ADR 0010). It does not need the AI engine. One mesh at a time: the original is only hidden, and generating again replaces the last result. Creases and corners become edges of the new mesh, loops close instead of winding into spirals, small tears are closed, a cloth that came out in shreds is mended, and laces, wires and engraving do not turn the quads. The strong corners are found by themselves, told from scratches, and the rows of quads come closer on both sides of them (ADR 0018). Plain areas get large quads and rims small ones, and with **Auto** the shape decides how many there are; a mesh that needs more quads than were typed keeps them (ADR 0016). **Mirror** makes one side and reflects it across X, Y or Z, so both are identical; an axis turns on by itself when the mesh matches its own reflection (ADR 0011). With no axis on, a mesh whose sides are nearly alike still gets the same quads on both of them, and other ones only where the sides differ, like the end of a belt (ADR 0017). **Heat Map** shows on the mesh where the quads will be small (red) and large (blue): **Detail** sets how far apart the sizes are and **Relief** how high a detail must stand to deserve quads instead of a normal map. Two brushes correct it by hand: **Paint** asks for more quads, or for fewer with Shift, and **Blend** makes a place like what is around it (ADR 0012). **Flow** draws lines over the mesh, and each one becomes a row of edges with the quads beside it running along; a circle on an elbow or a knee, or lines around the eyes, the nose and the mouth, become loops of edges there; Shift erases a line (ADR 0013). **Settings** fine-tunes the mesh before it is made: how much to smooth, and whether the corners stay crisp in the shading and under a Subdivision modifier (ADR 0014).

## Marks on the meshes

Generated meshes go to the `High Poly` collection, standing on the ground, and carry these custom properties:

| Mark | Value | In `core/contract.py` |
|---|---|---|
| `wf_stage` | `"create"`: this mesh came from the plugin | `STAGE_KEY`, `STAGE` |
| `wf_source_image` | The image the mesh was made from | `SOURCE_IMAGE_KEY` |
| `wf_card` | The 3D card that made it | `CARD_KEY` |

Meshes made by the Retopology panel or card go to the `Low Poly` collection, in the place of the original:

| Mark | Value | In the code |
|---|---|---|
| `wf_stage` | `"retopology"` | `RETOPOLOGY_STAGE` in `core/contract.py` |
| `wf_create_retopology.source` | The original mesh | `properties.py` |

The original points back through `wf_create_retopology.result`. When the heat map was painted, both carry the vertex attribute `wf_create_heat` (`HEAT_PAINT` in `core/contract.py`): the share of the map that is covered and the heat laid on it. The lines drawn over it are in `wf_create_retopology.lines` of the original, in its own space.

A script or another add-on can find the meshes by `wf_stage`. Names are the user's to change.

## Changing a mark

Files people already saved carry these marks. A new value needs:

1. An ADR in `docs/decisions/`.
2. An update to this page and to `tests/wf_create/test_contract.py`.
3. A major `version` bump.
