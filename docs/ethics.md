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

## Human review

Every actionable alert should be reviewed against original footage and site context by a trained, authorized person. Review interfaces and procedures should allow the reviewer to mark false positives, missed context, and uncertainty. Consequential action must use independent evidence and an appeal/correction path.

Communicate these distinctions consistently:

- `present` means a compatible detection was associated with a region; it does not prove correct fit or safe use.
- `missing` is a temporally gated model/geometry result; it does not prove misconduct.
- `unknown` is a valid abstention and should not be converted to non-compliance.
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

## Bias and performance

Performance can vary with lighting, camera position, image quality, body size, mobility aids, skin tone, clothing/PPE style, work practice, occlusion, and crowd density. Overall accuracy can hide unsafe disparity.

QA and any later evaluation should use representative, lawfully obtained footage; report false-positive and false-negative behavior by relevant environment and demographic slices where collection is ethical/legal; include `unknown` rates; and measure alert delay and tracking failures. Investigate disparity before expanding use.

## Safety engineering

- Do not replace physical controls, supervision, training, signage, PPE programs, or emergency procedures with model output.
- Calibrate zones per camera and revalidate after camera/model/config changes.
- Define who monitors failures, stale jobs, unavailable cameras, low disk, and model drift.
- Prefer fail-visible behavior. This code records processing failures and does not silently substitute mock results.
- Version weights, prompts, thresholds, dependencies, and rule configuration with evaluation evidence.
- Run a documented trial with workers and safety representatives before consequential use.

## Release gate

Deployment should remain blocked until representative QA, privacy/security review, legal and license review, human-oversight procedures, retention/deletion controls, authentication, operational monitoring, and rollback/change-management plans are complete. Passing the repository's automated tests does not satisfy this gate.
