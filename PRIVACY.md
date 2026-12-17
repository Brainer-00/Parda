# Privacy notice

Version 0.2 · Prototype notice · 17 December 2026

This notice describes the current local visual-redaction prototype and its intended safeguards. Image redaction, category controls, recorded surveillance review, sampled document camera and presenter camera workspaces are implemented. Earlier local demonstrations used fictional or authorized fixtures; the latest hardware/browser integration still needs native validation. The application has not undergone a privacy audit. Review this notice against actual behavior before any release or personal-data use.

## What Parda processes

Parda is designed to process visual content selected by the operator: photographs, video files and camera frames. Depending on the active policy, the software may detect faces, identity cards, vehicle plates or readable personal information. It does not need to identify a person, verify a document or maintain a database of identities.

## Where processing occurs

The intended runtime is local on the operator's device. No cloud inference, external analytics or telemetry is planned. Installing dependencies or downloading weights may require an internet connection. Training in a separate environment will use only permitted, non-sensitive training material; personal media must not be uploaded there. Hosted processing is outside the current scope. See [local setup notes](docs/deployment.md).

## Retention and disclosure

| Data | Intended handling |
| --- | --- |
| Input media | Read locally; original files remain under operator control. No permanent application-managed raw copy by default. |
| Live frames and OCR text | Transient processing; no intentional persistent raw-frame or text logs. |
| Temporary video files | Temporary output directory beside the requested export; contains processed frames only. Removed on success, cancellation and handled errors. Abnormal termination may leave processed temporary files; manually delete leftover .parda-video-* directories after confirming no job is active. |
| Output media | Processing in the browser workspace creates a permitted PNG or MP4 in outputs/workspace; completed files remain under operator control. |
| Policy settings | Local settings; do not contain personal field values. |
| Audit summaries | Planned in-memory session summary of categories, counts, policy, overrides and processing errors. No images, raw text, names, numbers or source paths. No persistent audit history is planned. |

The planned application should provide a clear session reset control. Deleting an application record does not delete user-owned inputs or exported media. Operating-system caches, backups, crash dumps and downstream recipients are outside the application's direct control.

## Operator choices

A protective policy is selected by default. The operator can choose which categories to redact or retain when authorized, review processed output and choose whether to save it. Keeping a field visible may disclose it to anyone who sees the output. The software cannot withdraw previously shared media or determine consent automatically.

## Known limitations

Automated detection can miss small, obstructed, blurred, handwritten or unsupported text and objects. Value-only masking is provisional: character geometry and a pixel-gap check may preserve a supported label, otherwise a full-line mask is used. A selected recognized label without a localized value stops still-image processing; in sampled live document review it is reported. Nearby separate label/value boxes are associated when geometry supports it; the expanded rules are not a general name detector or Urdu OCR. This does not guarantee that every field was detected or fully covered. Blur may preserve information that can be inferred or reconstructed; opaque raster masking is the default for sensitive fields. Faces may remain identifiable through voice, clothing or context. No audio protection is provided; the provisional recorded-video exporter encodes video frames only, without copying audio. Independent track and metadata inspection is pending. A local preview does not protect unrelated camera or screen-sharing applications. Parda does not guarantee anonymity or legal compliance.

## Development and reporting

Only fictional or explicitly authorized sample data may be used for development. Never attach real IDs, personal media or raw OCR text to public issues. Follow [SECURITY.md](SECURITY.md) for reporting. The repository maintainer will establish a private reporting route before public release.

## Changes

Update this notice whenever storage, processing, sharing, logging or dependency behavior changes. Release documentation must reflect tested behavior, not planned behavior.

## Experimental presenter session

Explicit consent is required before enrolling a single clear face. A reference embedding exists in process memory only and is cleared on session reset or CLI exit. No embedding, identity name, score or reference image is logged or intentionally persisted by the application. The operator controls original reference files and exported media. Memory erasure is best effort; OS caches and crash dumps are outside this guarantee. Matching is experimental and can wrongly retain or conceal faces. No identity authentication or liveness detection is provided.

An explicitly selected local-review video draft can contain original visible content in successfully scanned frames where neither detector found anything. Such drafts are marked unverified, may contain missed sensitive content and are not release-ready. Temporary review-copy files therefore may also contain missed sensitive details; keep the output folder local and restricted.


The initial local browser camera tab acquires frames through native OpenCV and sends only processed JPEG previews to the browser as a local multipart JPEG stream, without application-created preview files. It does not record audio or video. A matched presenter may be visible in the processed preview, and missed faces remain a risk. Browser/OS memory and framework behavior are outside an absolute no-retention guarantee. Use one local tab, stop the camera and close the server when finished; camera release on browser disconnect is not yet verified.

Live document review displays each successfully scanned sample with detected regions masked, even when no sensitive text was found. Unresolved labels are reported and other detections still masked. Missed fields may remain visible; this is not a protected release. The private framing snapshot has been removed. Presenter enrollment uses one explicit self-authorization button, not a separate checkbox. No automatic raw fallback on processing errors. Still-image exports with unresolved selected labels remain withheld. With assessment off, already-masked partial results may appear as watermarked local reviews only; framework preview caches may retain them temporarily.


The browser workspace has private original image upload and before/after comparison; the comparison is not a release view. File uploads and component previews may create local Gradio cache files, separate from application outputs/workspace. A periodic one-hour age cache cleanup is configured, not a guarantee of immediate deletion. Only processed image/video files are offered as explicit exports. Switching workspace does not stop a running camera or media job. Explicit cancellation, confirmed replacement, or session stop clears the camera and its enrollment. Review video may contain missed details; do not publish without checking. Theme and logo are local assets, no remote font or theme fetch.

Browser video playback uses a temporary H.264 copy of the already verified redacted export, not the original upload; FFmpeg maps only its video stream and removes metadata and other streams. The temporary staging directory is removed on normal completion or handled failure; Gradio may retain a separate local preview cache subject to periodic cleanup. If playback conversion fails, only the previously verified processed download remains available. Still surveillance photos use the same face/plate policy as recorded surveillance; empty results remain withheld, not silently exported. Camera backend startup and failure handling do not introduce raw browser preview or recordings.

Cancelled processing stops cooperatively after the current inference call. Incomplete video staging files and unpresented application-created exports are discarded on handled cancellation; Reset and upload replacement invalidate pending UI results, not previously completed exports. A cancelled browser preview conversion terminates its FFmpeg process and removes its temporary staging copy.

## Public sample media

The repository contains fictional document fixtures and two short, silent surveillance excerpts explicitly authorized by the maintainer for public detector testing. The full source clips are not distributed. These test clips can contain readable license plates and are not anonymized outputs. No real identity cards or student documents are bundled. Keep all other personal uploads, processed drafts and exports local.
