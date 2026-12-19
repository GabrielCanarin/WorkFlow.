# Create 3D stage (`wf_create`) design

- **Status:** Approved by the maintainer on 2026-12-13 (development plan reviewed in the project thread)
- **Plan for phase 1:** `docs/superpowers/plans/2026-12-13-create-3d-phase-1-engine-installer.md`
- **Plan for phase 2:** `docs/superpowers/plans/2026-12-13-create-3d-phase-2-image-to-mesh.md`
- **Engine decision:** `docs/decisions/0007-managed-comfyui-engine.md`

This is a plan. Nothing described here exists in the code until the matching phase is merged.

## Goal

Stage 2 of the collection takes one image to a textured 3D model with PBR materials, using only local AI models that download without an account. On an RTX 5070 with 12 GB, one part takes about 3.5 minutes without refinement and about 9.5 minutes with Hi3D refinement (measured in the maintainer's tests).

## Principles

| Principle | What it means for the code |
|---|---|
| Ready to use | The extension installs a hidden ComfyUI engine and the models by itself. No account, token or license click on any website. |
| Faithful by default | The "Faithful" mode is the default: AI completes only what the crop hides and keeps what is visible. |
| Automatic by default | The extension picks refiner, profile and texture engine. Every automatic choice shows its reason and can be overridden. |
| One image is enough | One image is required. Extra views (side, back, top) are optional. |
| See before running | Before running, the user sees the flow, the models and the estimated time and disk. |
| Clean memory | The engine unloads models before every heavy step. |
| Support | Only NVIDIA is promised. AMD and Mac are shown as untested. |
| Public, non-commercial | Non-commercial model licenses (FLUX.2 Klein 9B, UltraTex) are acceptable. |

## Models

Every model below downloads directly, without an account. Times were measured on the RTX 5070 12 GB.

| Step | Default model | Automatic fallback | Measured time | License |
|---|---|---|---|---|
| Remove background | BiRefNet (Comfy-Org) | none | seconds | MIT |
| Split parts | Native `SAM3_Detect` + `CPT_IsolatePart` | none | about 6 s per image | SAM (Meta), to check |
| Complete part and variations | FLUX.2 Klein 9B base int8 + distillation LoRA, 4 steps | Klein 4B on weak GPUs (about 5 s) | 7 to 14 s per image | FLUX Non-Commercial (4B: Apache 2.0) |
| Extra views | Qwen-Image-Edit 2511 int8 + Lightning 4 steps + angles LoRA | none | about 20 s per view | Apache 2.0 |
| Base mesh | Pixal3D (TRELLIS.2 nodes) | none | about 63 s | to check |
| Organic refinement | Hi3D fp8, 1024, 300k faces | Hi3D 512 on weak GPUs | plus 6 min | own license, to read |
| Hard-surface refinement | Direct3D-V3 (Comfy-Org weights) + decimation | none | to measure | MIT |
| Texture | UltraTex 9B (albedo + metallic/roughness) | TRELLIS.2 texture on weak GPUs | 13 to 27 s | FLUX Non-Commercial (TRELLIS: MIT) |

Discarded in the tests: VecShape, Qwen 4-bit (nunchaku), the gated Klein 9B distilled model, Klein 9B base at 28 steps, Klein 4B for textures, the research-only Qwen-Image UltraTex, Hunyuan3D-Paint (regional restriction) and four generated views as mesh input.

## Flow

The flow has six steps, each one a card on the canvas.

| # | Card | Always present | Output |
|---|---|---|---|
| 1 | Image | Yes | Clean image (BiRefNet when there is no alpha) and detected type: character, object, vehicle or animal |
| 2 | Parts | Only when wired | One crop per part, found by name or click with SAM3. Vehicles are generated whole and split later on the mesh |
| 3 | Variations (complete) | Only when wired | Klein 9B completes the hidden areas in Faithful mode; 4 variations by default, the user picks one. "Create anew" is optional |
| 4 | Views | Only when wired | Uses views the user uploaded; Qwen 2511 generates back and sides only on request |
| 5 | 3D | Yes | Pixal3D base mesh, automatic refiner, decimation to the profile's face count |
| 6 | Texture and scene | Yes | UltraTex paints albedo and metallic/roughness, bakes to UV, imports the mesh with a PBR material at the 3D card height |

## Automatic choices

| Decision | How it decides | Default on 12 GB |
|---|---|---|
| Refiner | Qwen3-VL judge per part: metal, glass, wood and machines are hard; cloth, skin, hair and creatures are organic; simple parts get none. When unsure, measure the Pixal3D mesh (flat area and sharp edges count as hard). The Type control is a hint for the judge | Hi3D fp8 1024 or Direct3D |
| Part model | VRAM below 10 GB uses Klein 4B | Klein 9B + LoRA |
| Texture | VRAM below 10 GB uses TRELLIS.2 | UltraTex 9B |
| Views | Uses uploaded views; never generates views on its own | Chosen image only |
| Remove background | On when the image has no transparency | On |
| Decimate | Always after Direct3D; after Hi3D when above the face limit | By profile |
| Free memory | Before every heavy step | On |
| Profile | Reads the GPU and VRAM on first run | Standard |

Below 10 GB, Hi3D runs at 512 and Direct3D is skipped with a warning when it does not fit. Each part card shows the choice and the reason ("Direct3D: metal and glass") with a menu to override it. The exact "hard" threshold comes out of phase 4 tests.

## User parameters

Top bar, valid for the whole flow: Quality (Light, Standard, Strong; detected from the GPU), Fidelity (Faithful, Create anew; Faithful), Type (Auto, Character, Clothing, Object, Vehicle, Animal; Auto), Final use (Mobile game, PC game, Render; PC game).

| Card | Parameter | Range | Default |
|---|---|---|---|
| Image | Extra views | 0 to 3 images | 0 |
| Image | Remove background | on, off | on |
| Parts | Parts | names or clicks | none (whole piece) |
| Variations | Variations | 1 to 8 | 4 |
| Variations | Extra prompt | free text | empty |
| Variations | Seed | number or random | random, lockable |
| Views | Generate views with AI | back, sides | off |
| 3D | Refiner | Auto, Hi3D, Direct3D, None | Auto |
| 3D | Final faces | 5k to 300k | by final use (PC game: 30k) |
| Texture | Engine | Auto, UltraTex, TRELLIS.2 | Auto |
| Texture | Size | 1K, 2K, 4K | 2K |
| Texture | Metallic and roughness | on, off | on |

| Profile | VRAM | Parts | Refinement | Texture |
|---|---|---|---|---|
| Light | below 10 GB | Klein 4B | Hi3D 512 | TRELLIS.2 |
| Standard | 10 to below 16 GB | Klein 9B + LoRA | Hi3D fp8 1024 (300k faces) or Direct3D | UltraTex 9B |
| Strong | 16 GB or more | Klein 9B + LoRA | Hi3D 1024 full or Direct3D | UltraTex 9B |

Only Standard was measured. Light and Strong need tests on other GPUs before promising times. Every value has a "reset to default" button.

## UI

One canvas, in the style of a design board: the whole flow as cards linked by wires, built on the card canvas of the maintainer's previous add-on.

- A "Create 3D" button in the `WorkFlow` sidebar tab opens the canvas.
- Image, 3D and Texture cards are always present; Parts, Variations and Views appear when the user drags a wire to them. Dropping a wire on empty space, from an output or a free input, opens "Add and Wire" with the cards that take it; the picked card comes in already wired. Dropped on a card, the wire goes to its matching socket.
- Each card shows the result thumbnail, the model used, automatic choices with their reason and the estimated time. Clicking a card opens its settings; the top bar stays visible.
- Dropping an image on the canvas creates an Image card; dropping one on an existing Image card adds an extra view.
- Variations sit side by side; the chosen one is highlighted, the others are dimmed. Each part becomes its own branch with its own refiner. Duplicating a card creates a branch to compare settings side by side.
- Three buttons centred on the canvas header run the flow, one card at a time, top to bottom. **Play** takes each image apart (a Parts card replaces the untouched 3D and Texture cards; one variation per part; an image with nothing to take apart goes whole into Views), then runs every Views, 3D and Texture card. **Next Step** runs every card of the type after the last type that ran, by Play or by hand (Parts → Views → 3D → Texture, then back to Parts). **Pause** cancels the running card and frees the graphics card; Play or Next Step carries on, starting the interrupted card over. A running card shows progress; cancel works and Blender stays responsive. A changed source marks its views out of date.
- Generating parts wires each new Part card into its own Views, 3D and Texture cards; Views asks for the back view only.
- Cards show only errors, warnings and progress: no hints or captions. There is no history; meshes land in the scene and the user deletes what they do not want.
- First run: shows disk space, downloads engine and models with per-file progress, resumes after a dropped connection, shows the detected GPU and warns on non-NVIDIA cards.
- Errors appear on the failing card in plain language with an action ("Out of video memory. Try the Light profile?").
- The canvas is saved in the `.blend` with its meshes and parameters. On save, the chosen image of each part and each pasted image are copied to `references/` beside the `.blend`; textures live in `textures/<object>/`. Everything else the engine makes (variations, views, run folders) and the textures of meshes no longer in any scene wait in a temporary folder beside the engine and are deleted after 7 days, when Blender starts. A mesh whose refinement failed or tore falls back on the clean mesh cut to the refined face count (1M).
- UI text is English only.
- Advanced mode (later): same canvas with more options, such as swapping a card's model.

## Architecture

- Extension `addons/wf_create/`, following the existing layers and contract.
- `core/` (no `bpy`): graph builders, decision rules, engine manifest, profiles, install plan. Tested with pytest.
- `runtime/` (no `bpy`): the operating-system edge for the engine (downloads, processes, HTTP to the engine). See ADR 0007.
- Engine: ComfyUI installed by the extension in the extension's user data folder, started on a free port the first time it is needed and stopped with Blender. Custom nodes are pinned to fixed commits in a manifest.
- Models: a manifest lists public URL, size, SHA-256 and license of every file. Downloads resume and are verified. An existing ComfyUI model folder can be read, never changed.
- Graphs: built in code and sent through the ComfyUI API; results come back through the engine output folder.
- Disk: about 85 GB for Standard or Strong, about 40 GB for Light, shown before downloading.
- Contract: output in the `High Poly` collection (the high-poly source for later stages, which find it through `wf_stage`) with `wf_stage = "create"` and `wf_source_image`.
- Tests: pytest and ruff in CI for `core/` and `runtime/`. On the GPU, a fixed set (shark, car, lantern, witch, dress) runs on the maintainer's PC on every model or graph change and produces a comparison board.

## Phase 1 decisions (engine and installer)

Decided with the maintainer on 2026-12-13, in the brainstorming for phase 1.

| Topic | Decision |
|---|---|
| Install folder | Automatic, nothing to choose: `%LOCALAPPDATA%\WorkFlow\Engine` on Windows (`~/AppData/Local/WorkFlow/Engine` if the variable is missing), `$XDG_DATA_HOME/WorkFlow/Engine` or `~/.local/share/WorkFlow/Engine` elsewhere. The disk check uses the nearest existing parent of that folder |
| Machine check | Runs once by itself after the extension loads (a one-shot timer, never inside the panel redraw) and again before every install |
| Panel | Plain status only: Checking your computer, Not installed (Install button with the download size), Installing with progress and Cancel, Paused with Resume, Ready, background model downloads with a small Pause or Resume, Engine update available with Update, and one-line errors. Requirements show only when something is not OK. Starting and stopping the engine have no buttons; the engine starts on demand |
| Download order | The core set (engine plus the Image, 3D and Texture models) downloads first and unlocks the stage. The rest keeps downloading in the background until done. A card wired to a model that is not there yet moves it to the front of the queue and shows what is left. Downloads resume after Blender restarts |
| Models already on the machine | Before downloading, the extension looks in common places (ComfyUI Desktop, ComfyUI portable, `Documents/ComfyUI`) and in folders the user adds. A file matches by name and size, then SHA-256. Matches are used in place, read-only, never copied. If a used file disappears later, it is queued for download again |
| Updates | A new extension version that changes models or nodes updates them in the background. Old files are deleted only after the new ones are downloaded and verified, and only while the engine is idle. Only files the extension downloaded are ever deleted |
| Remove | The extension preferences have "Remove engine and models", with confirmation; it deletes only what the extension installed |
| Minimum requirements | Shown before installing. Below minimum, the install button stays locked until the user ticks "I understand it may not work" |
| Install method | `uv` installs a private Python with PyTorch CUDA, ComfyUI and pinned custom nodes (ADR 0007) |

| Requirement | Minimum (locks install) | Recommended |
|---|---|---|
| GPU | NVIDIA with 8 GB | NVIDIA with 12 GB or more |
| NVIDIA driver | 580 or newer (CUDA 13) | latest |
| RAM | 16 GB | 32 GB |
| Free disk where the engine is installed | 40 GB | 100 GB |
| System | Windows 10 or 11, 64-bit | Windows 11 |

Only the RTX 5070 12 GB with 32 GB RAM was measured; the minimum values are estimates until a test on an 8 GB card.

## Phase 2 decisions (image to basic 3D)

Decided with the maintainer on 2026-12-13, in the brainstorming for phase 2. Phase 2 builds the first version of the canvas, so the stage is usable end to end before texture.

| Topic | Decision |
|---|---|
| Entry point | A "Create 3D" button in the `WorkFlow` sidebar tab switches to a "Create 3D" workspace, created on first use: the canvas on the left and a 3D viewport on the right |
| Canvas base | A custom Blender node tree (`WF_CreateTree`) with custom sockets and node classes, like the previous add-on's canvas. Cards are nodes, wires are links. One tree per `.blend`, saved with it |
| Cards in phase 2 | Image and 3D, created and wired on first open. Texture arrives in phase 3; Parts, Variations and Views in phase 5 |
| Image card | Always an image file: the file path with a load button, its thumbnail and "Remove background" (on by default, skipped when the image already has transparency). It does not pick a stage 1 reference and has no height |
| Paste image | Ctrl+V with the mouse over the canvas pastes the image from the system clipboard on the active Image card, or the first Image card when none is active. The image is saved as a PNG in a `Pasted` folder beside the engine folder (`%LOCALAPPDATA%\WorkFlow\Pasted`), outside the `.blend`, and the card points to it; the temporary image datablock is removed. Without an image on the clipboard it warns and changes nothing. The shortcut only applies on the canvas, so Blender's node paste keeps working in other node editors. The card shows a one-line hint |
| Scale | The 3D card's "Height (m)" is the real height of the mesh. The generated mesh is scaled to that height and stands on the ground (z = 0) at the 3D cursor location taken when Generate is pressed. The size lives only on the 3D card because later phases put Parts and Views cards between Image and 3D |
| 3D card | Shows "Final faces" (default from Final use, PC game 30k), "Height (m)" under it (default 1.0, above 0; always typed by the user, never estimated), a Generate button (or progress with Cancel while a run is going) and the last error |
| Generated meshes | Each Generate adds a new mesh to the `High Poly` collection and leaves the earlier ones untouched; the user shows, hides or deletes meshes in the outliner. The add-on does not track versions. The mesh is named after the image; Blender's own `.001` suffix handles repeats |
| Engine | Starts in the background as soon as the Create 3D canvas opens, so it is usually ready before Generate; Generate also starts it when it is off, and a run waits for a start already under way (the panel has no Start button). Generate is locked with a short reason while the core models are not ready |
| Speed | The samplers use 8, 12 and 8 steps (structure, shape, upsample) instead of the template's 12, 20 and 12: on a real PC the meshes matched and a run went from about 29 s to 22 s. About 75 % of a run is sampling |
| Graph | Built in `core/` as ComfyUI API JSON: load image, BiRefNet when needed (otherwise the inverted image alpha is the subject mask), crop to the subject and save the crop for the thumbnail, Pixal3D conditioning, TRELLIS.2 shape stage, shape decode, simplify to the face target, save GLB. No mask is saved, since the height is typed and not measured. Node and input names are checked against a captured `/object_info` of the pinned engine in tests |
| Run | A worker thread uploads the image, queues the graph, follows progress and fetches the GLB; Cancel interrupts the prompt and deletes it from the queue. Blender stays responsive; only the main thread imports the result, and only into the card that holds the run's token, so a run never lands in another `.blend` |
| Import | glTF import on the main thread, then the contract: collection `High Poly` (not `WF Create`: these meshes are the high-poly source for later stages, which find them through `wf_stage`, not the collection name; an existing `WF Create` collection is left alone), `wf_stage = "create"`, `wf_source_image`, plus the card that made it |
| Files | Results are written under the engine output folder, one subfolder per run. Meshes live in the `.blend` after import, so the file does not depend on that folder |
| Errors | Shown on the card in one plain line with an action, for example out of video memory or engine not ready |

Out of phase 2: texture, refinement, judge, parts, variations, views, Run all, time estimates, branches and pt-BR text.

## Phase 3 decisions (texture)

Decided with the maintainer on 2026-12-13, in the brainstorming for phase 3. They replace the texture rows above where the two differ.

| Topic | Decision |
|---|---|
| Texture card | Its own card, wired after the 3D card (`3D -> Texture`). The 3D card still makes only the mesh. Created and wired on first open, and added to canvases saved by phase 2 |
| Trigger | Only the Texture card's own Generate. It paints the newest mesh made by the 3D card wired into it (the 3D card keeps a pointer to it; the card shows its name), never the scene selection. Revised by the maintainer on 2026-12-13 after the first review. Generate is locked with a short reason when that card has no mesh in the scene yet, no map is ticked, the mesh is in Edit Mode, or a mesh without UVs is shared with other objects |
| Result | The texture goes on that mesh itself, with no copy. Generating again replaces the earlier texture and its files. The object keeps its name, transform and collection. A mesh without UVs is swapped for the UV-unwrapped copy; a mesh that already has a UV keeps its mesh data and UV, and maps that were not ticked keep their earlier images |
| Settings on the card | Size (1K, 2K, 4K; default 2K) and one checkbox per map: Color, Metal, Roughness, AO, all on by default. There is no PBR switch and no engine choice |
| Maps | Color, metal and roughness come from UltraTex. AO is baked from the mesh itself (ComfyUI `BakeAmbientOcclusion`). The normal map waits for the low-poly stage, where it carries the high-poly detail. Branches for unticked maps are left out of the graph, so AO alone never loads the image model |
| Engine | UltraTex (FLUX.2 Klein 9B base int8 + distill LoRA + albedo and metallic/roughness LoRAs) on every profile; ComfyUI offloads on cards under 12 GB. TRELLIS.2 texture is not used in phase 3: it bakes from the voxels of its own shape run and cannot paint a mesh picked later in the scene |
| Painting image | The image that made the mesh (`wf_source_image`). A mesh without one uses the image of the Image card wired upstream |
| Graph | Built in `core/`: `Load3DAdvanced` of the exported mesh, `UnwrapMesh` (pec, at the texture size; left out when the mesh already has a UV), orbit of 4 cameras plus top and bottom, `RenderMesh` world normals, `UltraTexConditioning` with the reference image and BiRefNet mask, `KSampler` 4 steps for color and 8 for metal/roughness, `BakeTextureFromViews` with fill, `SplitImageChannels` for metal and roughness, `BakeAmbientOcclusion`, `SaveImage` per ticked map and `SaveGLB` of the unwrapped mesh. Seeds are random, so a new Generate gives a new texture |
| Run | The main thread exports that mesh as GLB (base mesh before modifiers, local coordinates, centred on its bounds, no material) into the run folder; the worker uploads it to the engine's `input/3d`, uploads the image, queues the graph and fetches the PNGs and the GLB; Cancel works as on the 3D card |
| Files | PNGs in `textures/<object name>/` beside the `.blend`, named `T_<object>_<Map>.png`. A name that is not already path safe is cleaned and gets a short hash of the real name, so two objects never share files. Image paths are relative (`//textures/...`) so the folder moves with the `.blend`. When the `.blend` was never saved the maps are packed into it and stay packed. A new Generate overwrites the same files |
| Material | One Principled BSDF material named `M_<object>`: Color to Base Color, Metal to Metallic, Roughness to Roughness (both Non-Color), AO into a `glTF Material Output` group's Occlusion so engines receive it in glTF export without darkening the viewport. Maps left out keep the BSDF defaults |
| Models | The six UltraTex files (about 12.7 GB) join the core set from `Comfy-Org/UltraTex`, pinned by commit, verified by size and SHA-256, reused from an existing ComfyUI folder when found |

Out of phase 3: TRELLIS.2 texture fallback, extra reference views, normal map, emission, hand painting and texture history.

## Phase 4 decisions (refinement)

Decided with the maintainer on 2026-12-13, in the brainstorming for phase 4. They replace the refiner and decimation rows of "Automatic choices" where the two differ.

| Topic | Decision |
|---|---|
| Where | A **Refine** checkbox on the 3D card, on by default. There is no Refine card. With Refine off the 3D card works as in phase 2 (Pixal3D, then decimation to Final Faces) |
| Faces | With Refine on, Final Faces is hidden: the mesh keeps the refiner's detail, capped at 1,000,000 faces for both refiners. Both refiners leave holes in thin parts, so the refined mesh is closed again as one solid (`RemeshMesh` solid as in AZE, closed at Hi3D's own grid, Direct3D at the profile's base grid). Hi3D runs at 1024 (fp8) on Standard and Strong and 512 on Light. Every remesh smooths 2 passes: 20 left a refined dress like putty, its lacing and seams gone. Hi3D refines the raw 512 Pixal3D mesh, which graph 1 also saves, as Hi3D's own example workflow does: given the closed mesh it tears thin cloth, and given the mesh rebuilt as an open surface (`RemeshMesh` udf) its 1024 pass shreds thick bodies such as a sitting dog and then decimated to the cap |
| Judge | Automatic and hidden. A vision-language model looks at the cleaned image and answers `HARD` (rigid manufactured parts: vehicles, tools, furniture, lamps, weapons, armor) or `ORGANIC` (people, animals, creatures, cloth, plants). HARD uses Direct3D, ORGANIC uses Hi3D. Anything else, or no answer, counts as ORGANIC. No menu to override; the card only shows which refiner ran |
| Judge model | `qwen3vl_4b_fp8_scaled` from `Comfy-Org/Qwen3-VL` (Apache-2.0, 5.2 GB), run by ComfyUI's native `TextGenerate` with sampling off and at most 8 tokens. Measured on a real Windows PC with the 4 test images: 4 of 4 right, about 10 s each |
| Profiles | Light: no judge, Hi3D 512. Standard and Strong: judge, Hi3D 1024 (fp8 transformers) or Direct3D 1024 then 1536 |
| Run | Two engine graphs in one job. Graph 1: background removal, Pixal3D, RemeshMesh, `SaveGLB` of the clean mesh, and the judge's text (`PreviewAny`). The engine then frees its models (`POST /free` with `unload_models` and `free_memory`). Graph 2: the clean mesh uploaded to `input/3d`, `Load3DAdvanced` + `Get3DComponents`, the refiner, `RemeshMesh` solid, `DecimateMesh` to the cap, `SaveGLB`. Progress covers both graphs; Cancel works in either |
| Hi3D | Custom node `ComfyUI-Hi3D` (github.com/Susanoo1337/ComfyUi-Hi3Dv1.0, pinned by commit, needs `pyfqmr`). Conditioning with DINOv2-large and CLIP ViT-L/14 through `CLIPVisionLoader`; `Hi3DRefineMesh` with 25 steps, heun, `output_frame` "match input", `remove_debris` 0.005, `target_faces` 1,000,000 |
| Direct3D | Native ComfyUI nodes. `Direct3DV3Conditioning` with DINOv3 ViT-H, `KSampler` 8 steps, cfg 4, euler simple at 1024, `Direct3DV3UpsampleStage` to 1536 and the same sampler, `Direct3DV3Decode` |
| Result | Only the refined mesh goes to `High Poly`; the Pixal3D mesh is discarded. If the refiner fails (out of memory, missing model, timeout), the Pixal3D mesh is imported instead and the card says why. The object carries `obj["wf_refiner"]` (`hi3d` or `direct3d`, local to `wf_create`). The 3D card shows "Refined with Hi3D" or "Refined with Direct3D" after the run |
| Models | Core tier: Hi3D transformer 512, VAE and their configs (hi3d-official/Hi3Dv1.0, own licence, not gated), DINOv2-large (Apache-2.0), CLIP ViT-L/14 (MIT) on every profile; Direct3D 1024 and 1536 int8 and DINOv3 ViT-H (MIT) and the judge on Standard and Strong; Hi3D transformer 1024 and its config on Strong. About 19 GB on Strong |
| Texture | The Texture card works unchanged on refined meshes. Measured: 2K, all maps, on a 1M-face mesh in 159 s with a cold engine and 49 s with a warm one |
| Measured | On a real Windows PC (RTX 5070 12 GB, Standard profile, warm engine) the judge chose right on all 4 test images: lantern and car with Direct3D (car 346 s, about 1M faces), witch and shark with Hi3D (51 s and 61 s). Direct3D-V3 1.1 weights need ComfyUI with Comfy-Org/ComfyUI#18397, so the engine pin moved to that commit |

Out of phase 4: a judge per part (parts arrive in phase 5), measuring the mesh when the judge is unsure, and a menu to override the judge.

## Phase 5a decisions (parts)

Decided with the maintainer on 2026-12-14, in the brainstorming for phase 5. Phase 5 ships in three pull requests: 5a Parts, 5b Variations and choice on the whole image, 5c Qwen views. These rows replace the parts rows above where the two differ. The flow follows the canvas of the maintainer's earlier add-on (Image, Parts, one Part card per part, wired by hand to 3D), with a cleaner look, code and speed.

| Topic | Decision |
|---|---|
| Parts card | Takes an Image card. A list of rows, one part name per row, each with an on/off box, a generate-only-this-part button and a remove button; **Add Part** adds an empty row. **Suggest Parts** asks the AI for the list and fills the rows, which the user then edits or removes. **Variations** (1 to 8, default 2). **Generate N Parts** makes every ticked row |
| Marking | Removed after the real PC review (2026-12-14): parts are found by name only. An earlier draft clicked points on a copy of the image |
| Drawing a part | FLUX.2 Klein 9B base + distill LoRA, 4 steps, edits the **whole image** (`ReferenceLatent` on the image itself, same size) so the part keeps the pose, place and proportions of the reference, then BiRefNet cuts it out and `ImageCropToMask` frames it on white (1024, 10 % margin). Nothing is cropped before the AI sees it, so it never invents the part from a fragment. The variations are one latent batch (`RepeatLatentBatch`), so N variations cost one model load |
| Roles | Read from the row's name. **Body** (body, base body, corpo): the same character with every other clothing or accessory row and anything held removed, bald with the same face, barefoot, plain light gray sports top and shorts, arms and legs where they are in the reference (without that line one variation in two dropped the T-pose). **Head** (head, face, cabeça): head and neck, bald, no accessories, same face. **Anything else** (clothing, hair, accessories, wheels, glass): the part alone as if worn or held by an invisible body, with every other row of the card named for removal and the hidden areas filled in. Naming the other rows is what makes the model drop them: without it the lantern glass kept its frame and the boots kept the dress |
| Part cards | Generate creates one Part card per part, wired from the Parts card's Parts output, stacked to its right; generating again refreshes the same cards. A Part card shows the chosen variation at card width over a strip of numbered thumbnails (a number chooses), with **Redo This One**, **Open Image** (full size in the system viewer), **+** (one more variation, up to 8) and **Redo All**. Its Image output is the chosen variation, wired by hand to a 3D card (or Views in 5c) |
| 3D from a part | The 3D card accepts an Image or a Part card. A part image is on white, so its background is always removed; the mesh's `wf_source_image` is the chosen part image, so the Texture card paints with it |
| Suggest | Qwen3-VL 4B (the phase 4 judge) through `TextGenerate`, sampling off, 96 tokens. The first line says PERSON or OBJECT, then at most 8 short English names, one per line. The model skipped body, head and hair even when asked, so for a PERSON the add-on itself puts Body, Head and Hair first and drops its own body-part names |
| Runs | One engine job at a time, as before. Generate makes all ticked parts in one graph (one image upload, Klein and BiRefNet loaded once). Files stay in the engine output folder (`wf_create/<run>/`) |
| Models | Core tier, every profile: the Klein 9B text encoder `qwen_3_8b_fp8mixed` (`Comfy-Org/Flux-2-Klein-9B`, 8.7 GB). Klein 9B, its distill LoRA, the Flux.2 VAE and BiRefNet are already in the core set. The judge model moves to every profile, because Suggest needs it on Light too. SAM 3.1 is no longer needed |
| Measured | Real Windows PC, RTX 5070 12 GB: witch body, head, hair, dress and hat in one run, 67 s with a cold engine; 6 parts with 2 variations each (witch, car wheel, lantern glass) in 108 s. Every part came out alone, whole and in the reference pose in one pass |

Out of phase 5a: marking parts with points, the Variations card for the whole image (5b), the Views card (5c), a part type menu, an automatic judge that redoes weak parts, and putting parts back on the whole model.

### Phase 5c: Views card

Decided with the maintainer on 2026-12-16, after a test on the real PC. These rows replace the Views rows above where the two differ.

| Topic | Decision |
|---|---|
| Test | Dress and car, Qwen views against one image (Pixal3D, same seed). Four generated views lost the front: the dress's diagonal drape went, the car's grille smeared, and the two side views both faced the same way. Front plus a generated back kept the front, cleaned the back and left fewer holes (dress 227 against 266), for about 6 s more |
| Card | Wired between an Image or Part card and the 3D card. **Your image shows the** Front, Right, Back or Left. Below, one cell per side: the user's side shows the image; each other side has a tick and its picture (or "Not made yet"), with Redo and Clear once it has one. Images of your own cannot be loaded here (maintainer, 2026-12-16). **Generate N Views** draws every ticked side. A new card ticks only the back, the side the AI drew best |
| Drawing | Qwen Image Edit 2511 int8 + Lightning 4 steps + the camera angles LoRA (`fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA`, Apache 2.0, 0.9) on the user's image scaled to 1 MP. The prompt turns the camera from the side the image shows (front, right side, back or left side view). Every ticked side is one graph, so the editor loads once |
| 3D from views | The 3D card wired to a Views card sends the user's image and every ticked view that has a picture. Each view is cut out on black and all are framed by one box around all of them, so the object keeps one scale; Pixal3D's multi-view conditioning takes them in walking order (front, right, back, left), the first one is the pose, and MoGe measures the camera on it. Without ready views the 3D card uses the image alone |
| Right and left | "Right" is the viewer's right when facing the object's front, which is the object's own left for Pixal3D |
| Measured | Real Windows PC: the back of the dress in 51 s with a cold engine; dress mesh from front and back with Hi3D refine in 86 s |

Out of phase 5c: views from any angle in between, a judge that checks the generated views, and views as extra references for the texture.

## Delivery phases

Each phase ships in its own pull requests and closes only when it meets its done criterion.

| # | Phase | Done when |
|---|---|---|
| 1 | Engine and installer: install ComfyUI, download models from the manifest, start and stop the engine with Blender, detect the profile | Installs from scratch on the maintainer's PC without login, resumes a cut download and stops the engine when Blender quits |
| 2 | Image to basic 3D: one image, background removal, Pixal3D, decimation, import at the right scale | The 4 test images become meshes in under 2 min each |
| 3 | Texture: a Texture card paints the 3D card's mesh with UltraTex (color, metal, roughness) and baked AO | The car comes out black and the lantern with its brass, as in the tests |
| 4 | Automatic refinement: judge per part, Hi3D and Direct3D, decimation and memory release | The judge gets hard and organic right on the test set and nothing freezes on 12 GB |
| 5 | Split and complete: SAM3, Klein 9B + LoRA in Faithful mode, variations and choice, optional Qwen views | Dress, hat, chain and wheel score 8 or more, as in the tests |
| 6 | Run the canvas: each part wired into its own flow, Play, Next Step and Pause on the header, cards with less text, only what the project needs kept beside the `.blend` | One image becomes textured parts with a single Play, and a pause in the middle carries on cleanly |

## Risks and open items

- Licenses to check: Hi3D, Pixal3D, SAM3 and the Qwen angles LoRA; whether FLUX Non-Commercial limits use of generated images and meshes.
- Only the RTX 5070 12 GB was measured.
- PyTorch with CUDA 13 covers RTX 50 cards; coverage of older cards is unknown.
- Hi3D inherits a Pixal3D defect in the dress slit; it must be handled before refinement.
- Joining separated parts back on the body has no solution yet.
- The "hard" threshold comes from phase 4 tests.
- Target engine is not defined yet; it changes face counts and texture formats.
