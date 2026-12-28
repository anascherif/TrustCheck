# Diagrams

Each diagram comes in two files:

| Editable source | Rendered for the README | Shows |
| --- | --- | --- |
| [`architecture.excalidraw`](architecture.excalidraw) | [`architecture.svg`](architecture.svg) | Clients, FastAPI middleware, routers, the pipeline runtime, the analysis axes, scoring and external services |
| [`image-pipeline.excalidraw`](image-pipeline.excalidraw) | [`image-pipeline.svg`](image-pipeline.svg) | What happens during `POST /analyze/image`, with the per-axis timeouts and fallbacks |
| [`detection-math.excalidraw`](detection-math.excalidraw) | [`detection-math.svg`](detection-math.svg) | ELA, VAE reconstruction, the HF classifier and the vision LLM, and how they are fused into a verdict |
| [`deployment.excalidraw`](deployment.excalidraw) | [`deployment.svg`](deployment.svg) | The multi-stage Docker build, docker compose hardening, and the GitHub Actions, CodeQL and Dependabot setup |

The `.excalidraw` files are the sources. To change a diagram, open the file at
[excalidraw.com](https://excalidraw.com) (menu, then *Open*, or drag the file onto the
canvas), edit it, and save it back over the same file. Then export a new SVG with
*Export image*, *SVG*, with *Background* on so the diagram stays readable in GitHub's
dark mode, and replace the matching `.svg`.

The SVGs in this folder draw their text as glyph outlines, so they look the same on
GitHub, which does not load web fonts inside SVG images. An SVG exported from
excalidraw.com embeds the font instead; GitHub may then show a fallback font. That is
harmless but looks less hand-drawn.

When you change code that a diagram describes (a timeout, a weight, a new axis), update
the diagram in the same pull request.
