import { FileVideo, Play, Upload } from "lucide-react";
import { useId, useRef } from "react";

import type { DetectorChoice, TrackerChoice } from "../types/api";

interface UploadPanelProps {
  file: File | null;
  detector: DetectorChoice;
  tracker: TrackerChoice;
  maxFrames: string;
  disabled: boolean;
  error: string | null;
  onFileChange: (file: File | null) => void;
  onDetectorChange: (detector: DetectorChoice) => void;
  onTrackerChange: (tracker: TrackerChoice) => void;
  onMaxFramesChange: (value: string) => void;
  onSubmit: () => void;
}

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
  disabled,
  error,
  onFileChange,
  onDetectorChange,
  onTrackerChange,
  onMaxFramesChange,
  onSubmit,
}: UploadPanelProps) {
  const fileInputId = useId();
  const detectorId = useId();
  const trackerId = useId();
  const maxFramesId = useId();
  const errorId = useId();
  const fileInputRef = useRef<HTMLInputElement>(null);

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
        </div>

        {error ? (
          <p id={errorId} className="inline-error" role="alert">
            {error}
          </p>
        ) : null}
        {detector === "mock" ? (
          <p className="mode-disclosure" role="note">
            Synthetic demo mode is selected. Its detections are deterministic
            test data, not model inference.
          </p>
        ) : null}
      </form>
    </section>
  );
}
