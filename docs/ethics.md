# Ethics and deployment safeguards

Industrial Vision Monitor is designed for safety assistance and human-reviewed operational analytics. It is not a certified safety system, a worker identity system, or an automated disciplinary authority.

## Acceptable framing

- Accident-prevention research and offline safety review.
- PPE compliance assistance with visible uncertainty.
- Triage of footage for qualified reviewers.
- Camera-specific zone and logistics analysis after validation.
- Aggregate learning used to improve environments, training, and processes.

## Prohibited or unsupported framing

- Face recognition, biometric identification, or cross-camera identity linkage.
- Automated punishment, termination, compensation, scheduling, or promotion decisions.
- Worker productivity scoring or continuous individual surveillance.
- Inferring intent, negligence, health, protected traits, or legal liability.
- Claiming that a model alert proves a violation or that no alert proves safety.
- Unattended control of safety-critical machinery or emergency response.

Track IDs are temporary per-run labels. Do not join them to employee records or present them as identity.

Short-track and probable-fragmentation diagnostics are anonymous geometry/time heuristics. They must not be used to infer identity, link a person across runs or cameras, or reconstruct attendance. `identity_switches: null` means the system lacks identity ground truth; it is not evidence of zero switches.

## Human review

Every actionable alert should be reviewed against original footage and site context by a trained, authorized person. Review interfaces and procedures should allow the reviewer to mark false positives, missed context, and uncertainty. Consequential action must use independent evidence and an appeal/correction path.

Communicate these distinctions consistently:

- `current_observation` describes one frame; `track_conclusion` is a persistent historical conclusion. Do not present either as direct observation of intent or misconduct.
- `present` means repeated compatible detections met the configured association and temporal gates; it does not prove correct fit or safe use.
- `missing` means explicit negative evidence, or detector-authorized absence evidence, met the temporal gates; the checked-in real specialist does not treat silence as absence, and a missing conclusion does not prove misconduct.
- `unknown` is an honest abstention and should not be converted to non-compliance. It includes insufficient evidence and same-frame positive/negative conflict; the system must not choose the more convenient polarity or treat unknown as resolution.
- `stale` means a prior conclusion was not recently verified. It must remain visibly qualified and must not be represented as a current observation.
- “No confirmed violation” in an operator overlay means no missing conclusion met its gates; it does not prove every PPE item was present or that the scene was safe.
- Raw events and grouped incidents serve different review purposes. An incident is derived continuity, not independent proof; reviewers must retain access to its contributing raw events and original footage.
- Mock mode is deterministic test data and must never be represented as model inference.

## Privacy and governance

Before using real workplace footage:

- establish a lawful basis, purpose limitation, and clear worker notice/consultation;
- collect only necessary views and avoid private or break areas;
- prefer edge/local processing and avoid recording audio unless separately justified;
- restrict access by role and log access/export where appropriate;
- encrypt data at rest and in transit for any non-local deployment;
- define short upload, result, screenshot, log, and backup retention periods;
- provide deletion, correction, incident response, and audit procedures;
- document whether data can be used for training and prevent unapproved reuse;
- assess applicable labor, privacy, biometric, AI, and workplace-safety law with qualified counsel.

The current application stores uploads and artifacts locally without authentication or automatic deletion. That is acceptable only for controlled local development; it is a deployment gap, not a privacy control.

The PPE exporter and trainer require explicit acknowledgement flags, but those flags are procedural guards, not proof of consent, lawful authorization, acceptable licensing, or a completed privacy review. Keep export and training blocked until the responsible reviewer has verified those conditions and the retention/deletion plan.

## Bias and performance

Performance can vary with lighting, camera position, image quality, body size, mobility aids, skin tone, clothing/PPE style, work practice, occlusion, and crowd density. Overall accuracy can hide unsafe disparity.

QA and any later evaluation should use representative, lawfully obtained footage; report false-positive and false-negative behavior by relevant environment and demographic slices where collection is ethical/legal; include `unknown`, stale, and conflict rates; and measure alert delay, crop truncation, association errors, and tracking failures. Investigate disparity before expanding use. The checked-in PPE class thresholds, 20% worker-crop padding, 896 input, three-evaluable-positive initial-present gate, eight-evaluable/six-missing/`0.70` missing gate, eight-present/`0.75` resolution gate, and unknown-grace limits are TE7 calibration starting points, not validated guarantees for other workers, PPE styles, cameras, or environments.

## Safety engineering

- Do not replace physical controls, supervision, training, signage, PPE programs, or emergency procedures with model output.
- Calibrate zones per camera and revalidate after camera/model/config changes.
- Define who monitors failures, stale jobs, unavailable cameras, low disk, and model drift.
- Prefer fail-visible behavior. This code records processing failures and does not silently substitute mock results.
- Version weights, prompts, thresholds, dependencies, and rule configuration with evaluation evidence.
- Treat frame/window thresholds, incident merge windows, short-track thresholds, zone geometry, and proximity pixels as calibration inputs. Short clips can end before a conclusion or resolution matures; absence of an alert is not evidence of safety.
- Keep raw events available when presenting grouped incident counts, and preserve a correction/false-alert workflow for both layers.
- Review the [SafeSight model card](https://huggingface.co/killuminati1/construction-ppe-yolov8) and all upstream terms before use. Its repository declares Apache-2.0, but the applicable Ultralytics/base-model obligations and complete training-data lineage still require independent legal and provenance review.
- Run a documented trial with workers and safety representatives before consequential use.

## Release gate

Deployment should remain blocked until representative QA, privacy/security review, legal and license review, human-oversight procedures, retention/deletion controls, authentication, operational monitoring, and rollback/change-management plans are complete. Passing the repository's automated tests does not satisfy this gate.

## Deferred live-monitoring safeguards

RTSP/IP-camera ingestion, push notifications, acknowledgement, escalation, and incident assignment are future ideas only; the current application does not implement them. A live trial would require, at minimum:

- camera outage, reconnect, backpressure, offline-queue, and delayed-delivery handling;
- explicit notification ownership, delivery status, acknowledgement, escalation, expiration, and duplicate-suppression semantics;
- role-based access to live feeds, incidents, acknowledgements, exports, and corrections, with auditable access and change history;
- purpose-specific retention and deletion periods for streams, clips, screenshots, raw events, incidents, notification payloads, acknowledgements, logs, and backups;
- workplace notice and meaningful labor/worker consultation covering who receives alerts, what acknowledgement means, and how records may and may not be used;
- measured false-positive and false-negative behavior, uncertainty display, notification-fatigue limits, and a human-review path before any consequential response;
- a correction/appeal process and clear rules preventing a missed acknowledgement, unresolved incident, or model output from becoming automatic disciplinary evidence.

Live tracking must remain anonymous. The roadmap must not introduce face recognition, biometric identification, cross-camera identity linkage, covert surveillance, productivity scoring, or automatic discipline. Human review and independent evidence remain mandatory even if notification delivery and acknowledgement are later automated.
