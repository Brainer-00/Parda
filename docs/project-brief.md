# Project brief

Version 0.1 · Proposed scope · 8 December 2026

## Problem

Visual material often includes information unrelated to its intended audience. A registration tutorial can reveal a student number, a recording can expose a parcel's address, and a campus photograph can identify people or vehicles. Manual redaction is possible but becomes tedious with repeated frames or numerous files. The problem is unintended disclosure during visual communication, not identity verification or surveillance.

## Aim

Develop and evaluate a local, policy-driven redaction prototype that detects sensitive visual objects and text and automatically masks the selected categories while retaining the useful portions of photographs, videos and camera frames. Give the operator control over which information is retained for a legitimate purpose.

## Primary scenario

A university media team is preparing a public tutorial on registration. It needs the university logo and form instructions, but does not need a student's name, phone number or CNIC. In a different authorized internal workflow the student identifier may be essential. The team selects a disclosure policy, processes the media, checks the result and shares the appropriate version. The same detection and masking pipeline handles images, video and a live camera preview.

Secondary scenarios include creator recordings, journalism and document demonstrations. These are potential applications rather than confirmed customers.

## Research question

How reliably can lightweight neural detectors and OCR redact selected personal information in visual media on a consumer CPU, while preserving the non-sensitive parts of the scene?

## Objectives

1. Implement a reusable detection and redaction pipeline for the three media types.
2. Train or fine-tune one object detector using documented, permitted data; compare it with its starting baseline where practical.
3. Combine neural OCR coordinates with Pakistan-aware pattern and contextual rules.
4. Implement default protective policies and explicit, category-specific overrides.
5. Measure detection quality, redaction coverage, unnecessary masking and latency on held-out samples.

## Scope boundaries

The first prototype targets faces, plates, cards and structured English text. Name and address recognition is constrained to tested layouts and labelled fields. Open-ended Urdu text recognition, audio anonymization, screen interception, production CCTV integration, face identification, identity verification and legal certification are out of scope. A virtual camera is optional after the core pipeline is stable.

## Deliverables

A runnable local prototype, training notebook and dataset provenance, sample synthetic media, test results, governance and privacy documentation, installation instructions and a reproducible demonstration. Success is measured from actual tests rather than assumed perfect protection.
