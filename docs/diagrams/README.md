# Diagrams

The system-design diagrams are drawn in [Excalidraw](https://excalidraw.com). Each one
comes as three files:

| Editable source | Rendered | Preview | Shows |
| --- | --- | --- | --- |
| [`architecture.excalidraw`](architecture.excalidraw) | [`architecture.svg`](architecture.svg) | [`architecture.png`](architecture.png) | Clients, the FastAPI middleware chain, routers, the pipeline runtime, the analysis axes, scoring and the external services |
| [`image-pipeline.excalidraw`](image-pipeline.excalidraw) | [`image-pipeline.svg`](image-pipeline.svg) | [`image-pipeline.png`](image-pipeline.png) | One `POST /analyze/image` request end to end: upload checks, cache, parallel axes with timeouts and fallbacks, synthesis, response, background save |
| [`detection-math.excalidraw`](detection-math.excalidraw) | [`detection-math.svg`](detection-math.svg) | [`detection-math.png`](detection-math.png) | VAE reconstruction, the HF classifier and the vision LLM, log-odds fusion, the noisy-OR visual axis, axis weights, risk level, trust score and the independent-detector rule |
| [`deployment.excalidraw`](deployment.excalidraw) | [`deployment.svg`](deployment.svg) | [`deployment.png`](deployment.png) | The three-stage Docker build, docker compose, the CI jobs, CodeQL and Dependabot |
| [`lens-extension.excalidraw`](lens-extension.excalidraw) | [`lens-extension.svg`](lens-extension.svg) | [`lens-extension.png`](lens-extension.png) | **Planned**: the TrustCheck Lens browser extension and its four-tier cascade ([roadmap 2.5](../ROADMAP.md)) |

The README embeds the SVGs. The PNGs are 2x previews for places that do not show SVG.

## Editing a diagram

1. Open [excalidraw.com](https://excalidraw.com), then *Menu* > *Open* (or drag the
   `.excalidraw` file onto the canvas).
2. Edit it. Labels are bound to their boxes and arrows are bound to the boxes they
   connect, so moving a box keeps everything attached. Text uses Excalifont, the
   default hand-drawn font.
3. Save it back over the same `.excalidraw` file (*Menu* > *Save to...*).
4. *Menu* > *Export image* > *SVG*, with *Background* on (so the diagram stays readable
   in GitHub's dark mode) and *Embed scene* off, and replace the matching `.svg`.
   Export a PNG at 2x the same way if you want the preview to match.

Exported SVGs carry the font inline, so they render with the hand-drawn lettering
without loading anything from the network.

When you change code that a diagram describes (a timeout, a weight, a new axis),
update the diagram in the same pull request.
