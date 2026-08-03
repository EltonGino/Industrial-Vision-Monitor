import {
  AlertTriangle,
  ChevronDown,
  FileVideo,
  Play,
  Upload,
} from "lucide-react";
import { useId, useRef } from "react";

import type {
  AnnotationModeChoice,
  CameraProfileChoice,
  DetectorChoice,
  PersonPresetChoice,
  TrackerChoice,
} from "../types/api";

export interface AdvancedAccuracyFormState {
  cameraProfile: CameraProfileChoice;
  personConfidence: string;
  personImageSize: string;
  enableTiledPersonDetection: boolean;
  tileSize: string;
  tileOverlap: string;
  enableDetectionDiagnostics: boolean;
  diagnosticFrame: string;
}

interface UploadPanelProps {
  file: File | null;
  detector: DetectorChoice;
  tracker: TrackerChoice;
  maxFrames: string;
  personPreset: PersonPresetChoice;
  annotationMode: AnnotationModeChoice;
  advancedAccuracy: AdvancedAccuracyFormState;
  disabled: boolean;
  error: string | null;
  onFileChange: (file: File | null) => void;
  onDetectorChange: (detector: DetectorChoice) => void;
  onTrackerChange: (tracker: TrackerChoice) => void;
  onMaxFramesChange: (value: string) => void;
  onPersonPresetChange: (preset: PersonPresetChoice) => void;
  onAnnotationModeChange: (mode: AnnotationModeChoice) => void;
  onAdvancedAccuracyChange: (value: AdvancedAccuracyFormState) => void;
  onSubmit: () => void;
}

const PRESET_GUIDANCE: Record<PersonPresetChoice, string> = {
  fast: "Uses a lower-compute person-detection profile for speed-sensitive runs.",
  balanced:
    "Uses the default trade-off between processing cost and detector detail.",
  accuracy:
    "Uses a higher-compute profile and may be substantially slower. Measure its results on labeled footage before drawing conclusions.",
};

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) {
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function UploadPanel({
  file,
  detector,
  tracker,
  maxFrames,
  personPreset,
  annotationMode,
  advancedAccuracy,
  disabled,
  error,
  onFileChange,
  onDetectorChange,
  onTrackerChange,
  onMaxFramesChange,
  onPersonPresetChange,
  onAnnotationModeChange,
  onAdvancedAccuracyChange,
  onSubmit,
}: UploadPanelProps) {
  const fileInputId = useId();
  const detectorId = useId();
  const trackerId = useId();
  const maxFramesId = useId();
  const personPresetId = useId();
  const annotationModeId = useId();
  const cameraProfileId = useId();
  const personConfidenceId = useId();
  const personImageSizeId = useId();
  const tiledDetectionId = useId();
  const tileSizeId = useId();
  const tileOverlapId = useId();
  const diagnosticsId = useId();
  const diagnosticFrameId = useId();
  const errorId = useId();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const slowerModeSelected =
    personPreset === "accuracy" || advancedAccuracy.enableTiledPersonDetection;

  const updateAdvancedAccuracy = (update: Partial<AdvancedAccuracyFormState>) =>
    onAdvancedAccuracyChange({ ...advancedAccuracy, ...update });

  return (
    <section className="panel upload-panel" aria-labelledby="upload-title">
      <form
        className="grid gap-5"
        aria-describedby={error ? errorId : undefined}
        onSubmit={(event) => {
          event.preventDefault();
          onSubmit();
        }}
      >
        <div className="upload-heading">
          <div>
            <p className="eyebrow">Local processing</p>
            <h2 id="upload-title">Analyze an industrial video</h2>
            <p className="muted">
              The selected file is uploaded to this API run only.
            </p>
          </div>
          <div className="upload-actions">
            <input
              ref={fileInputRef}
              id={fileInputId}
              className="sr-only"
              type="file"
              accept="video/*,.mp4,.avi,.mov,.mkv,.webm"
              disabled={disabled}
              onChange={(event) =>
                onFileChange(event.target.files?.[0] ?? null)
              }
            />
            <button
              type="button"
              className="secondary-button focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
              disabled={disabled}
              onClick={() => fileInputRef.current?.click()}
            >
              <Upload size={17} aria-hidden="true" />
              Select video
            </button>
            <button
              type="submit"
              className="primary-button focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-200"
              disabled={disabled || file === null}
            >
              <Play size={17} aria-hidden="true" />
              {disabled ? "Processing…" : "Process"}
            </button>
          </div>
        </div>

        <div
          className={`selected-file ${file ? "has-file" : ""}`}
          aria-live="polite"
        >
          <FileVideo size={22} aria-hidden="true" />
          <div>
            <strong>{file?.name ?? "No video selected"}</strong>
            <span>
              {file
                ? `${formatBytes(file.size)} · ${file.type || "video file"}`
                : "MP4, MOV, AVI, MKV, or WebM"}
            </span>
          </div>
        </div>

        <div className="processing-controls">
          <label htmlFor={detectorId}>
            <span>Detector</span>
            <select
              id={detectorId}
              value={detector}
              disabled={disabled}
              onChange={(event) =>
                onDetectorChange(event.target.value as DetectorChoice)
              }
            >
              <option value="yolo">YOLO model</option>
              <option value="mock">Synthetic demo detector</option>
            </select>
          </label>
          <label htmlFor={trackerId}>
            <span>Tracker</span>
            <select
              id={trackerId}
              value={tracker}
              disabled={disabled}
              onChange={(event) =>
                onTrackerChange(event.target.value as TrackerChoice)
              }
            >
              <option value="bytetrack">ByteTrack</option>
              <option value="simple_iou">Simple IoU tracker</option>
            </select>
          </label>
          <label htmlFor={maxFramesId}>
            <span>
              Frame limit <em>optional</em>
            </span>
            <input
              id={maxFramesId}
              type="number"
              min="1"
              max="1000000"
              step="1"
              inputMode="numeric"
              placeholder="Entire video"
              value={maxFrames}
              disabled={disabled}
              onChange={(event) => onMaxFramesChange(event.target.value)}
            />
          </label>
          <label htmlFor={personPresetId}>
            <span>Person preset</span>
            <select
              id={personPresetId}
              value={personPreset}
              disabled={disabled}
              aria-describedby={`${personPresetId}-guidance`}
              onChange={(event) =>
                onPersonPresetChange(event.target.value as PersonPresetChoice)
              }
            >
              <option value="fast">Fast</option>
              <option value="balanced">Balanced (default)</option>
              <option value="accuracy">Accuracy (slower)</option>
            </select>
            <small id={`${personPresetId}-guidance`} className="field-hint">
              {PRESET_GUIDANCE[personPreset]}
            </small>
          </label>
          <label htmlFor={annotationModeId}>
            <span>Video annotation</span>
            <select
              id={annotationModeId}
              value={annotationMode}
              disabled={disabled}
              aria-describedby={`${annotationModeId}-guidance`}
              onChange={(event) =>
                onAnnotationModeChange(
                  event.target.value as AnnotationModeChoice,
                )
              }
            >
              <option value="operator">Operator (recommended)</option>
              <option value="diagnostic">Diagnostic</option>
            </select>
            <small id={`${annotationModeId}-guidance`} className="field-hint">
              {annotationMode === "operator"
                ? "Shows concise confirmed conclusions and suppresses raw detector clutter."
                : "Shows raw boxes and model details for engineering review."}
            </small>
          </label>
        </div>

        <details className="advanced-accuracy">
          <summary>
            <span>
              <strong>Advanced accuracy</strong>
              <small>Optional person-inference and diagnostic overrides</small>
            </span>
            <ChevronDown
              className="details-chevron"
              size={18}
              aria-hidden="true"
            />
          </summary>
          <div className="advanced-accuracy-content">
            <p className="advanced-intro">
              Blank numeric fields use the selected preset. These controls
              change processing behavior; they do not guarantee better
              detections.
            </p>
            <div className="advanced-controls">
              <label htmlFor={cameraProfileId}>
                <span>Camera profile</span>
                <select
                  id={cameraProfileId}
                  value={advancedAccuracy.cameraProfile}
                  disabled={disabled}
                  onChange={(event) =>
                    updateAdvancedAccuracy({
                      cameraProfile: event.target.value as CameraProfileChoice,
                    })
                  }
                >
                  <option value="none">No camera profile</option>
                  <option value="mendeley_te7">
                    Mendeley TE7 fixed camera
                  </option>
                </select>
                <small className="field-hint">
                  Warning: camera profiles are view-specific. Select Mendeley
                  TE7 only for footage from the matching fixed camera.
                </small>
              </label>

              <label htmlFor={personConfidenceId}>
                <span>
                  Person confidence <em>optional</em>
                </span>
                <input
                  id={personConfidenceId}
                  type="number"
                  min="0"
                  max="1"
                  step="any"
                  inputMode="decimal"
                  placeholder="Preset default"
                  value={advancedAccuracy.personConfidence}
                  disabled={disabled}
                  onChange={(event) =>
                    updateAdvancedAccuracy({
                      personConfidence: event.target.value,
                    })
                  }
                />
                <small className="field-hint">
                  Detection threshold from 0 to 1.
                </small>
              </label>

              <label htmlFor={personImageSizeId}>
                <span>
                  Person image size <em>optional</em>
                </span>
                <input
                  id={personImageSizeId}
                  type="number"
                  min="320"
                  max="4096"
                  step="1"
                  inputMode="numeric"
                  placeholder="Preset default"
                  value={advancedAccuracy.personImageSize}
                  disabled={disabled}
                  onChange={(event) =>
                    updateAdvancedAccuracy({
                      personImageSize: event.target.value,
                    })
                  }
                />
                <small className="field-hint">
                  Inference size in pixels, 320–4096.
                </small>
              </label>

              <label className="checkbox-control" htmlFor={tiledDetectionId}>
                <input
                  id={tiledDetectionId}
                  type="checkbox"
                  checked={advancedAccuracy.enableTiledPersonDetection}
                  disabled={disabled}
                  onChange={(event) =>
                    updateAdvancedAccuracy({
                      enableTiledPersonDetection: event.target.checked,
                    })
                  }
                />
                <span>
                  <strong>Enable tiled person detection</strong>
                  <small>
                    Processes overlapping image regions and can be substantially
                    slower.
                  </small>
                </span>
              </label>

              <label htmlFor={tileSizeId}>
                <span>
                  Tile size <em>optional</em>
                </span>
                <input
                  id={tileSizeId}
                  type="number"
                  min="128"
                  max="4096"
                  step="1"
                  inputMode="numeric"
                  placeholder="Preset default"
                  value={advancedAccuracy.tileSize}
                  disabled={
                    disabled || !advancedAccuracy.enableTiledPersonDetection
                  }
                  onChange={(event) =>
                    updateAdvancedAccuracy({ tileSize: event.target.value })
                  }
                />
                <small className="field-hint">
                  Tile edge length in pixels, 128–4096.
                </small>
              </label>

              <label htmlFor={tileOverlapId}>
                <span>
                  Tile overlap <em>optional</em>
                </span>
                <input
                  id={tileOverlapId}
                  type="number"
                  min="0"
                  max="0.9"
                  step="any"
                  inputMode="decimal"
                  placeholder="Preset default"
                  value={advancedAccuracy.tileOverlap}
                  disabled={
                    disabled || !advancedAccuracy.enableTiledPersonDetection
                  }
                  onChange={(event) =>
                    updateAdvancedAccuracy({ tileOverlap: event.target.value })
                  }
                />
                <small className="field-hint">
                  Fraction shared by adjacent tiles, 0–0.9.
                </small>
              </label>

              <label className="checkbox-control" htmlFor={diagnosticsId}>
                <input
                  id={diagnosticsId}
                  type="checkbox"
                  checked={advancedAccuracy.enableDetectionDiagnostics}
                  disabled={disabled}
                  onChange={(event) =>
                    updateAdvancedAccuracy({
                      enableDetectionDiagnostics: event.target.checked,
                      diagnosticFrame:
                        event.target.checked &&
                        !advancedAccuracy.diagnosticFrame.trim()
                          ? "0"
                          : advancedAccuracy.diagnosticFrame,
                    })
                  }
                />
                <span>
                  <strong>Enable detection diagnostics</strong>
                  <small>
                    Records detailed detector information for one selected
                    frame.
                  </small>
                </span>
              </label>

              <label htmlFor={diagnosticFrameId}>
                <span>
                  Diagnostic frame <em>optional</em>
                </span>
                <input
                  id={diagnosticFrameId}
                  type="number"
                  min="0"
                  max="999999"
                  step="1"
                  inputMode="numeric"
                  placeholder="0"
                  value={advancedAccuracy.diagnosticFrame}
                  disabled={
                    disabled || !advancedAccuracy.enableDetectionDiagnostics
                  }
                  onChange={(event) =>
                    updateAdvancedAccuracy({
                      diagnosticFrame: event.target.value,
                    })
                  }
                />
                <small className="field-hint">
                  Zero-based frame index, up to 999,999.
                </small>
              </label>
            </div>
          </div>
        </details>

        {error ? (
          <p id={errorId} className="inline-error" role="alert">
            {error}
          </p>
        ) : null}
        {slowerModeSelected ? (
          <div className="performance-warning" role="note">
            <AlertTriangle size={18} aria-hidden="true" />
            <p>
              Accuracy-oriented and tiled processing can be substantially
              slower. These settings do not guarantee better detection quality;
              compare them on labeled, representative footage.
            </p>
          </div>
        ) : null}
        {detector === "mock" ? (
          <p className="mode-disclosure" role="note">
            Synthetic demo mode is selected. Its detections are deterministic
            test data, not model inference. Person-inference controls do not
            change the synthetic detections.
          </p>
        ) : null}
      </form>
    </section>
  );
}
