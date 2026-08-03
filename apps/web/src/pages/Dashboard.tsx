import { AlertTriangle, Wifi, WifiOff } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { AlertsTable } from "../components/AlertsTable";
import { EventTimeline } from "../components/EventTimeline";
import { IncidentTimeline } from "../components/IncidentTimeline";
import { MetricsCards } from "../components/MetricsCards";
import {
  ProcessingStatus,
  type DisplayRunStatus,
} from "../components/ProcessingStatus";
import { ScreenshotGallery } from "../components/ScreenshotGallery";
import { TrackingQualityPanel } from "../components/TrackingQualityPanel";
import {
  UploadPanel,
  type AdvancedAccuracyFormState,
} from "../components/UploadPanel";
import { VideoPlayer } from "../components/VideoPlayer";
import { WorkerPpeCards } from "../components/WorkerPpeCards";
import {
  ApiError,
  annotatedVideoUrl,
  checkApiHealth,
  getVideoRun,
  loadDashboardData,
  processVideo,
} from "../services/api";
import type {
  AnnotationModeChoice,
  CameraProfileChoice,
  DashboardData,
  DetectorChoice,
  PersonPresetChoice,
  TrackerChoice,
  VideoRun,
} from "../types/api";

type ConnectionState = "checking" | "online" | "offline";

const DEFAULT_ADVANCED_ACCURACY: AdvancedAccuracyFormState = {
  cameraProfile: "none",
  personConfidence: "",
  personImageSize: "",
  enableTiledPersonDetection: false,
  tileSize: "",
  tileOverlap: "",
  enableDetectionDiagnostics: false,
  diagnosticFrame: "",
};

interface NumericRange {
  label: string;
  min: number;
  max: number;
  integer?: boolean;
}

interface SubmittedOptions {
  detector: DetectorChoice;
  tracker: TrackerChoice;
  personPreset: PersonPresetChoice;
  annotationMode: AnnotationModeChoice;
  cameraProfile: CameraProfileChoice;
  tiledPersonDetection: boolean;
  detectionDiagnostics: boolean;
}

function messageFrom(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "An unexpected error occurred.";
}

function connectionStateFor(error: unknown): ConnectionState {
  return error instanceof ApiError && error.status !== null
    ? "online"
    : "offline";
}

function isPollingStatus(status: DisplayRunStatus): boolean {
  return status === "queued" || status === "processing";
}

function optionalNumber(
  value: string,
  range: NumericRange,
): number | undefined {
  if (!value.trim()) return undefined;
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) {
    throw new Error(`${range.label} must be a number.`);
  }
  if (range.integer && !Number.isInteger(parsed)) {
    throw new Error(`${range.label} must be a whole number.`);
  }
  if (parsed < range.min || parsed > range.max) {
    throw new Error(
      `${range.label} must be from ${range.min} to ${range.max}.`,
    );
  }
  return parsed;
}

export function Dashboard() {
  const [file, setFile] = useState<File | null>(null);
  const [detector, setDetector] = useState<DetectorChoice>("yolo");
  const [tracker, setTracker] = useState<TrackerChoice>("bytetrack");
  const [maxFrames, setMaxFrames] = useState("");
  const [personPreset, setPersonPreset] =
    useState<PersonPresetChoice>("balanced");
  const [annotationMode, setAnnotationMode] =
    useState<AnnotationModeChoice>("operator");
  const [advancedAccuracy, setAdvancedAccuracy] =
    useState<AdvancedAccuracyFormState>(DEFAULT_ADVANCED_ACCURACY);
  const [submittedOptions, setSubmittedOptions] =
    useState<SubmittedOptions | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  const [connection, setConnection] = useState<ConnectionState>("checking");
  const [run, setRun] = useState<VideoRun | null>(null);
  const [status, setStatus] = useState<DisplayRunStatus>("idle");
  const [data, setData] = useState<DashboardData | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [resultError, setResultError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void checkApiHealth(controller.signal)
      .then(() => setConnection("online"))
      .catch((error: unknown) => {
        if (!(error instanceof DOMException && error.name === "AbortError")) {
          setConnection("offline");
        }
      });
    return () => controller.abort();
  }, []);

  const loadResults = useCallback(async (targetRun: VideoRun) => {
    setRefreshing(true);
    setResultError(null);
    try {
      const nextData = await loadDashboardData(
        targetRun.video_id,
        targetRun.links,
      );
      setData(nextData);
      setLastUpdated(new Date());
      setConnection("online");
    } catch (error) {
      setResultError(messageFrom(error));
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    if (!run || !isPollingStatus(status)) return;

    let cancelled = false;
    let requestInFlight = false;
    const controller = new AbortController();

    const poll = async () => {
      if (requestInFlight) return;
      requestInFlight = true;
      try {
        const nextRun = await getVideoRun(run.video_id, controller.signal);
        if (cancelled) return;
        const mergedRun = {
          ...nextRun,
          links: { ...run.links, ...nextRun.links },
        };
        setConnection("online");
        setResultError(null);
        setRun(mergedRun);
        setStatus(mergedRun.status);
        if (mergedRun.status === "failed") {
          setRunError(
            mergedRun.error || "The backend reported that processing failed.",
          );
        } else if (mergedRun.status === "completed") {
          setRunError(null);
          void loadResults(mergedRun);
        }
      } catch (error) {
        if (error instanceof DOMException && error.name === "AbortError")
          return;
        if (!cancelled) {
          setConnection(connectionStateFor(error));
          setResultError(
            `${messageFrom(error)} Polling will retry automatically.`,
          );
        }
      } finally {
        requestInFlight = false;
      }
    };

    void poll();
    const interval = window.setInterval(() => void poll(), 1200);
    return () => {
      cancelled = true;
      controller.abort();
      window.clearInterval(interval);
    };
  }, [loadResults, run?.video_id, status]);

  const handleProcess = async () => {
    if (!file) {
      setFormError("Select a video before starting processing.");
      return;
    }

    let frameLimit: number | undefined;
    if (maxFrames.trim()) {
      frameLimit = Number(maxFrames);
      if (
        !Number.isInteger(frameLimit) ||
        frameLimit < 1 ||
        frameLimit > 1_000_000
      ) {
        setFormError("Frame limit must be a whole number from 1 to 1,000,000.");
        return;
      }
    }

    let personConfidence: number | undefined;
    let personImageSize: number | undefined;
    let tileSize: number | undefined;
    let tileOverlap: number | undefined;
    let diagnosticFrame: number | undefined;
    try {
      personConfidence = optionalNumber(advancedAccuracy.personConfidence, {
        label: "Person confidence",
        min: 0,
        max: 1,
      });
      personImageSize = optionalNumber(advancedAccuracy.personImageSize, {
        label: "Person image size",
        min: 320,
        max: 4096,
        integer: true,
      });
      if (advancedAccuracy.enableTiledPersonDetection) {
        tileSize = optionalNumber(advancedAccuracy.tileSize, {
          label: "Tile size",
          min: 128,
          max: 4096,
          integer: true,
        });
        tileOverlap = optionalNumber(advancedAccuracy.tileOverlap, {
          label: "Tile overlap",
          min: 0,
          max: 0.9,
        });
      }
      if (advancedAccuracy.enableDetectionDiagnostics) {
        diagnosticFrame = optionalNumber(advancedAccuracy.diagnosticFrame, {
          label: "Diagnostic frame",
          min: 0,
          max: 999_999,
          integer: true,
        });
        if (
          diagnosticFrame !== undefined &&
          frameLimit !== undefined &&
          diagnosticFrame >= frameLimit
        ) {
          throw new Error(
            "Diagnostic frame must be lower than the frame limit because frame indexes start at 0.",
          );
        }
      }
    } catch (error) {
      setFormError(messageFrom(error));
      return;
    }

    setFormError(null);
    setRunError(null);
    setResultError(null);
    setRun(null);
    setData(null);
    setLastUpdated(null);
    setSubmittedOptions({
      detector,
      tracker,
      personPreset,
      annotationMode,
      cameraProfile: advancedAccuracy.cameraProfile,
      tiledPersonDetection: advancedAccuracy.enableTiledPersonDetection,
      detectionDiagnostics: advancedAccuracy.enableDetectionDiagnostics,
    });
    setStatus("processing");

    try {
      const nextRun = await processVideo({
        file,
        detector,
        tracker,
        maxFrames: frameLimit,
        personPreset,
        annotationMode,
        cameraProfile: advancedAccuracy.cameraProfile,
        personConfidence,
        personImageSize,
        enableTiledPersonDetection: advancedAccuracy.enableTiledPersonDetection,
        tileSize,
        tileOverlap,
        enableDetectionDiagnostics: advancedAccuracy.enableDetectionDiagnostics,
        diagnosticFrame,
      });
      setConnection("online");
      setRun(nextRun);
      setStatus(nextRun.status);
      if (nextRun.status === "failed") {
        setRunError(
          nextRun.error || "The backend reported that processing failed.",
        );
      } else if (nextRun.status === "completed") {
        await loadResults(nextRun);
      }
    } catch (error) {
      setConnection(connectionStateFor(error));
      setStatus("failed");
      setRunError(messageFrom(error));
    }
  };

  const handleRefresh = async () => {
    if (!run) return;
    setRefreshing(true);
    setResultError(null);
    try {
      const summary = await getVideoRun(run.video_id);
      const nextRun = { ...summary, links: { ...run.links, ...summary.links } };
      setRun(nextRun);
      setStatus(nextRun.status);
      setConnection("online");
      if (nextRun.status === "failed") {
        setRunError(
          nextRun.error || "The backend reported that processing failed.",
        );
      } else if (nextRun.status === "completed") {
        const nextData = await loadDashboardData(
          nextRun.video_id,
          nextRun.links,
        );
        setData(nextData);
        setLastUpdated(new Date());
        setRunError(null);
      }
    } catch (error) {
      setResultError(messageFrom(error));
    } finally {
      setRefreshing(false);
    }
  };

  const videoSrc = useMemo(() => {
    if (!run || status !== "completed" || !data) return null;
    if (
      !run.links.annotated_video &&
      data.metrics.annotated_video_path === null
    )
      return null;
    return annotatedVideoUrl(run.video_id, run.links);
  }, [data, run, status]);

  const resultsReady = status === "completed" && data !== null;
  const busy = isPollingStatus(status) || refreshing;
  const visibleError = runError ?? resultError;

  return (
    <main className="dashboard-shell min-h-screen">
      <header className="topbar flex flex-col items-start gap-5 md:flex-row md:items-center md:justify-between">
        <div>
          <p className="eyebrow">Industrial safety analytics</p>
          <h1>Industrial Vision Monitor</h1>
          <p className="topbar-subtitle">
            Upload, process, and review worker safety events in one run-scoped
            workspace.
          </p>
        </div>
        <div
          className={`run-state ${connection}`}
          role="status"
          aria-live="polite"
        >
          {connection === "offline" ? (
            <WifiOff size={16} aria-hidden="true" />
          ) : (
            <Wifi size={16} aria-hidden="true" />
          )}
          {connection === "checking"
            ? "Checking API"
            : connection === "online"
              ? "API online"
              : "API offline"}
        </div>
      </header>

      {connection === "offline" && status === "idle" ? (
        <div className="error-banner connection-banner" role="alert">
          <AlertTriangle size={19} aria-hidden="true" />
          <div>
            <strong>The processing API is unavailable</strong>
            <p>
              Start the FastAPI service before submitting a video. No sample or
              mock results have been substituted.
            </p>
          </div>
        </div>
      ) : null}

      <UploadPanel
        file={file}
        detector={detector}
        tracker={tracker}
        maxFrames={maxFrames}
        personPreset={personPreset}
        annotationMode={annotationMode}
        advancedAccuracy={advancedAccuracy}
        disabled={busy}
        error={formError}
        onFileChange={(nextFile) => {
          setFile(nextFile);
          setFormError(null);
        }}
        onDetectorChange={setDetector}
        onTrackerChange={setTracker}
        onMaxFramesChange={(value) => {
          setMaxFrames(value);
          setFormError(null);
        }}
        onPersonPresetChange={(value) => {
          setPersonPreset(value);
          setAdvancedAccuracy((current) => ({
            ...current,
            enableTiledPersonDetection: value === "accuracy",
          }));
          setFormError(null);
        }}
        onAnnotationModeChange={(value) => {
          setAnnotationMode(value);
          setFormError(null);
        }}
        onAdvancedAccuracyChange={(value) => {
          setAdvancedAccuracy(value);
          setFormError(null);
        }}
        onSubmit={() => void handleProcess()}
      />

      <ProcessingStatus
        status={status}
        videoId={run?.video_id ?? null}
        detector={submittedOptions?.detector ?? detector}
        tracker={submittedOptions?.tracker ?? tracker}
        personPreset={submittedOptions?.personPreset ?? personPreset}
        annotationMode={submittedOptions?.annotationMode ?? annotationMode}
        cameraProfile={
          submittedOptions?.cameraProfile ?? advancedAccuracy.cameraProfile
        }
        tiledPersonDetection={
          submittedOptions?.tiledPersonDetection ??
          advancedAccuracy.enableTiledPersonDetection
        }
        detectionDiagnostics={
          submittedOptions?.detectionDiagnostics ??
          advancedAccuracy.enableDetectionDiagnostics
        }
        metrics={data?.metrics ?? null}
        error={visibleError}
        lastUpdated={lastUpdated}
        refreshing={refreshing}
        onRefresh={() => void handleRefresh()}
      />

      {data && data.compatibilityMessages.length > 0 ? (
        <div className="compatibility-banner" role="status">
          <AlertTriangle size={19} aria-hidden="true" />
          <div>
            <strong>Compatibility notice</strong>
            <ul>
              {data.compatibilityMessages.map((message) => (
                <li key={message}>{message}</li>
              ))}
            </ul>
          </div>
        </div>
      ) : null}

      <MetricsCards metrics={data?.metrics ?? null} />

      <IncidentTimeline
        key={`incidents-${run?.video_id ?? "none"}`}
        incidents={data?.incidents ?? []}
        availability={
          data?.artifactAvailability.incidents ?? "legacy_unavailable"
        }
        hasRun={resultsReady}
      />

      <section className="main-grid">
        <div className="left-stack">
          <VideoPlayer
            videoSrc={videoSrc}
            status={status}
            videoId={run?.video_id ?? null}
          />
          <ScreenshotGallery
            key={`evidence-${run?.video_id ?? "none"}`}
            screenshots={data?.screenshots ?? []}
            events={data?.events ?? []}
            incidents={data?.incidents ?? []}
            incidentAvailability={
              data?.artifactAvailability.incidents ?? "legacy_unavailable"
            }
            hasRun={resultsReady}
          />
        </div>
        <div className="right-stack">
          <WorkerPpeCards
            key={`workers-${run?.video_id ?? "none"}`}
            workers={data?.workers ?? []}
            hasRun={resultsReady}
          />
          <TrackingQualityPanel
            diagnostics={data?.trackingDiagnostics ?? null}
            availability={
              data?.artifactAvailability.trackingDiagnostics ??
              "legacy_unavailable"
            }
            hasRun={resultsReady}
          />
          <EventTimeline events={data?.events ?? []} hasRun={resultsReady} />
        </div>
      </section>

      <AlertsTable
        key={run?.video_id ?? "no-run"}
        events={data?.events ?? []}
        hasRun={resultsReady}
      />
    </main>
  );
}
