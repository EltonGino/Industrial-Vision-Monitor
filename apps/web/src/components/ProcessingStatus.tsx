import {
  AlertOctagon,
  CheckCircle2,
  Cpu,
  Database,
  Gauge,
  LoaderCircle,
  RefreshCw,
  ScanSearch,
  ShieldCheck,
} from "lucide-react";

import type {
  AnnotationModeChoice,
  CameraProfileChoice,
  DetectorChoice,
  PersonPresetChoice,
  ProcessingMetrics,
  RunStatus,
  TrackerChoice,
} from "../types/api";

export type DisplayRunStatus = RunStatus | "idle";

interface ProcessingStatusProps {
  status: DisplayRunStatus;
  videoId: string | null;
  detector: DetectorChoice;
  tracker: TrackerChoice;
  personPreset: PersonPresetChoice;
  cameraProfile: CameraProfileChoice;
  annotationMode: AnnotationModeChoice;
  tiledPersonDetection: boolean;
  detectionDiagnostics: boolean;
  metrics: ProcessingMetrics | null;
  error: string | null;
  lastUpdated: Date | null;
  refreshing: boolean;
  onRefresh: () => void;
}

const statusCopy: Record<DisplayRunStatus, { title: string; detail: string }> =
  {
    idle: { title: "Ready", detail: "Select a video to create a run." },
    queued: {
      title: "Queued",
      detail: "The API accepted the upload and is waiting to process it.",
    },
    processing: {
      title: "Processing",
      detail: "Detection, tracking, and event analysis are running.",
    },
    completed: {
      title: "Completed",
      detail: "Run artifacts are ready for review.",
    },
    failed: {
      title: "Failed",
      detail: "The run stopped before results were produced.",
    },
  };

function statusIcon(status: DisplayRunStatus) {
  if (status === "completed") {
    return <CheckCircle2 size={20} aria-hidden="true" />;
  }
  if (status === "failed") {
    return <AlertOctagon size={20} aria-hidden="true" />;
  }
  return (
    <LoaderCircle
      className={status === "queued" || status === "processing" ? "spin" : ""}
      size={20}
      aria-hidden="true"
    />
  );
}

export function ProcessingStatus({
  status,
  videoId,
  detector,
  tracker,
  personPreset,
  cameraProfile,
  annotationMode,
  tiledPersonDetection,
  detectionDiagnostics,
  metrics,
  error,
  lastUpdated,
  refreshing,
  onRefresh,
}: ProcessingStatusProps) {
  const copy = statusCopy[status];
  const detectorName = metrics?.detector ?? detector;
  const trackerName = metrics?.tracker ?? tracker;

  return (
    <section
      className="panel status-panel"
      aria-labelledby="status-title"
      aria-live="polite"
    >
      <div className="status-summary">
        <div className={`status-symbol ${status}`}>{statusIcon(status)}</div>
        <div>
          <p className="eyebrow">Processing status</p>
          <h2 id="status-title">{copy.title}</h2>
          <p className="muted">{copy.detail}</p>
        </div>
        <button
          type="button"
          className="icon-button focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
          disabled={status !== "completed" || refreshing}
          aria-label="Refresh run results"
          title="Refresh run results"
          onClick={onRefresh}
        >
          <RefreshCw
            className={refreshing ? "spin" : ""}
            size={17}
            aria-hidden="true"
          />
        </button>
      </div>

      <div className="status-details">
        <div className="status-row">
          <Cpu size={17} aria-hidden="true" />
          <span>Detector</span>
          <strong>{detectorName.replaceAll("_", " ")}</strong>
        </div>
        <div className="status-row">
          <ShieldCheck size={17} aria-hidden="true" />
          <span>Tracker</span>
          <strong>{trackerName.replaceAll("_", " ")}</strong>
        </div>
        <div className="status-row">
          <Gauge size={17} aria-hidden="true" />
          <span>Person preset</span>
          <strong>{personPreset}</strong>
        </div>
        <div className="status-row">
          <ScanSearch size={17} aria-hidden="true" />
          <span>Annotation</span>
          <strong>{annotationMode}</strong>
        </div>
        <div className="status-row">
          <Database size={17} aria-hidden="true" />
          <span>Run</span>
          <strong title={videoId ?? undefined}>
            {videoId ?? "Not started"}
          </strong>
        </div>
      </div>

      {tiledPersonDetection ||
      detectionDiagnostics ||
      cameraProfile !== "none" ||
      annotationMode === "diagnostic" ? (
        <div className="run-option-summary" role="note">
          {cameraProfile === "mendeley_te7" ? (
            <span>Camera profile: Mendeley TE7 fixed camera</span>
          ) : null}
          {tiledPersonDetection ? (
            <span>Tiled person detection enabled</span>
          ) : null}
          {detectionDiagnostics ? (
            <span>Single-frame diagnostics enabled</span>
          ) : null}
          {annotationMode === "diagnostic" ? (
            <span>Diagnostic video overlay enabled</span>
          ) : null}
        </div>
      ) : null}

      {lastUpdated ? (
        <p className="updated-at">
          Results refreshed at {lastUpdated.toLocaleTimeString()}
        </p>
      ) : null}
      {metrics && metrics.notes.length > 0 ? (
        <div className="run-notes" role="note">
          <strong>Run notes</strong>
          <ul>
            {metrics.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {error ? (
        <div className="error-banner compact" role="alert">
          <AlertOctagon size={18} aria-hidden="true" />
          <div>
            <strong>
              {status === "failed"
                ? "Processing failed"
                : "Results unavailable"}
            </strong>
            <p>{error}</p>
          </div>
        </div>
      ) : null}
    </section>
  );
}
