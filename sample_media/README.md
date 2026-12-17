# Public test samples

Ready to upload directly into Parda. The documents are generated fixtures; no real student ID, identity scan, personal portrait, signature or residential account is included. The illustrated portraits are decorative, not face-detector benchmarks.

## Documents

| Sample | What to test |
| --- | --- |
| [Student card — front](documents/student-card-front.png) | Student and guardian names, registration number; keep department and validity visible. |
| [Student card — back](documents/student-card-back.png) | Residential address, landline, mobile, CNIC, emergency contact and email; check DOB and blood group remain visible. |
| [CNIC-style fictional card](documents/identity-card.png) | Split name, guardian and 13-digit identity-number fields; preserve labels. Not an official ID. |
| [Jane Doe biodata](documents/jane-doe-biodata.png) | Name, guardian, CNIC, registration ID, phone, email, address and emergency contact. |

All values are fictional; CNIC numbers start with an intentionally invalid region prefix, phone numbers are placeholders, and emails use example.com. Addresses follow a Karachi-style format with fictional street/property details. Regenerate the four files with `python -m support.fixtures.make_public_samples`.

Upload under **Images → Documents & portraits**, leave all categories enabled, keep Risk assessment off for the expanded layouts, and inspect the result. Native OCR tests compare value glyphs and label glyphs against the generator's annotations. This verifies these exact layouts only, not arbitrary real IDs. The generated portraits are illustrations; use a consenting participant to validate YuNet/SFace.

## Video

| Sample | What to test |
| --- | --- |
| [Parking CCTV](video/parking-cctv.mp4) | Vehicle distance, motion, changing angle and plate localization. |
| [Pakistan traffic](video/pakistan-traffic.mp4) | Multiple road vehicles, smaller/local plate formats and changing lighting. |

Both are eight-second, silent, 960×540, 15 FPS CFR H.264 excerpts, supplied by the repository maintainer with explicit permission to include them publicly with visible plates for detector testing. Original full-length clips, audio and metadata are not included. These excerpts contain real vehicles; use them for local testing and do not republish without appropriate rights. The maintainer's permission is not a blanket license to any third-party source footage.

Upload under **Video**, choose RT-DETR or YOLOX (download the corresponding weights), optionally enable stabilization, and inspect the entire output. Clip decoding is regression-tested; native accuracy on these excerpts is not certified. No raw input fallback is permitted when inference fails.
