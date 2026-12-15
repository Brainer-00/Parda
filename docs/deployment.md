# Deployment plan

Status: proposed, not deployed. Updated 16 December 2026.

## Local and hosted modes

Use the same Python inference and policy package for a local browser application and a hosted demonstration. Keep the Gradio interface and CSS in `web/`. The local app runs on localhost with local inference after model setup. Actual offline behavior must be verified.

The hosted app runs the Python package on a separate CPU service. Link to its HTTPS URL from the repository README only after deployment and an external-device test. Hosted processing transmits media to the server; it is not equivalent to local inference. The public landing/demo samples may be open, but uploads and camera tests initially require controlled access and fictional or non-sensitive authorized media. Do not submit real identity documents to the public demo. No permanent uptime is promised.

## Hosting candidates

GitHub Pages serves static files and cannot run the Python backend. Azure for Students is a candidate if account eligibility, credits, region and sufficient CPU/RAM are verified. Render and Hugging Face Spaces are alternatives; free compute availability, sleep policies and account restrictions must be checked before selection. A browser-only ONNX Runtime Web port is a later option for processing media on the user's device without installing Python; it requires a new inference/media compatibility effort. Colab and temporary share URLs are development tools, not persistent production hosting.

## Release checks

- Use HTTPS and verify camera permission, start/stop, and processed-only preview.
- Disable unnecessary analytics and raw-content logging. Validate media type, decoded size, duration and concurrency; restrict served paths.
- Use short-lived request files and test cleanup, cancellation and session/file isolation. Gradio cache cleanup is not an access-control guarantee.
- Prevent raw fallback, verify audio-free video export and explain that detectors can miss regions.
- Verify dependencies and model weights on the host, record model hashes, select compatible licenses and document costs/limits before provisioning.
- Publish separate local/hosted privacy notices; verify the live URL and all three modes on a second device.

## References

- GitHub Pages: https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site
- Gradio streaming: https://www.gradio.app/guides/streaming-inputs
- Gradio file access: https://www.gradio.app/guides/file-access
- Gradio resource cleanup: https://www.gradio.app/guides/resource-cleanup
- Azure for Students: https://azure.microsoft.com/en-us/resources/students
- Render free limitations: https://render.com/docs/free
- Hugging Face Spaces: https://huggingface.co/docs/hub/en/spaces-overview
- ONNX Runtime Web: https://onnxruntime.ai/docs/tutorials/web/
