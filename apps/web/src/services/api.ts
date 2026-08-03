import type {
  ArtifactAvailability,
  DashboardData,
  EventRecord,
  IncidentsArtifact,
  ProcessVideoInput,
  ProcessingMetrics,
  RunStatus,
  ScreenshotRecord,
  TrackingDiagnosticsArtifact,
  VideoLinks,
  VideoRun,
  WorkerProfile,
} from "../types/api";

const configuredApiBase =
  import.meta.env.VITE_API_BASE_URL?.trim().replace(/\/$/, "") ?? "";

export class ApiError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function apiUrl(path: string): string {
  if (/^https?:\/\//i.test(path)) {
    return path;
  }

  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${configuredApiBase}${normalizedPath}`;
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as {
      detail?: unknown;
      error?: unknown;
      message?: unknown;
    };
    const detail = payload.detail ?? payload.error ?? payload.message;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
    if (Array.isArray(detail)) {
      const validationMessages = detail.flatMap((item) => {
        if (!item || typeof item !== "object") return [];
        const issue = item as { loc?: unknown; msg?: unknown };
        if (typeof issue.msg !== "string") return [];
        const field = Array.isArray(issue.loc)
          ? issue.loc.filter((part) => part !== "body").join(".")
          : "";
        return [`${field ? `${field}: ` : ""}${issue.msg}`];
      });
      if (validationMessages.length > 0) {
        return validationMessages.join(" ");
      }
    }
  } catch {
    // The status text below is more useful than a JSON parse error.
  }
  return response.statusText || `Request failed with status ${response.status}`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), {
      ...init,
      headers: { Accept: "application/json", ...init?.headers },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }
    throw new ApiError(
      "Unable to reach the processing API. Confirm that the backend is running.",
    );
  }

  if (!response.ok) {
    throw new ApiError(await errorMessage(response), response.status);
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError(
      "The API returned an invalid JSON response.",
      response.status,
    );
  }
}

function normalizeStatus(value: unknown): RunStatus {
  if (value === "processed") {
    return "completed";
  }
  if (
    value === "queued" ||
    value === "processing" ||
    value === "completed" ||
    value === "failed"
  ) {
    return value;
  }
  throw new ApiError(
    `The API returned an unsupported processing status: ${String(value)}.`,
  );
}

function normalizeRun(payload: unknown): VideoRun {
  if (!payload || typeof payload !== "object") {
    throw new ApiError("The API returned an invalid run response.");
  }

  const record = payload as Record<string, unknown>;
  if (typeof record.video_id !== "string" || !record.video_id.trim()) {
    throw new ApiError("The API response did not include a video ID.");
  }

  const links =
    record.links && typeof record.links === "object"
      ? (record.links as VideoLinks)
      : {};
  return {
    video_id: record.video_id,
    status: normalizeStatus(record.status),
    links,
    error: typeof record.error === "string" ? record.error : null,
  };
}

function resultPath(
  videoId: string,
  links: VideoLinks,
  key: keyof VideoLinks,
): string {
  const linkedPath = links[key];
  if (typeof linkedPath === "string" && linkedPath.trim()) {
    return linkedPath;
  }
  const routeName: Record<keyof VideoLinks, string> = {
    self: "",
    events: "events",
    workers: "workers",
    metrics: "metrics",
    screenshots: "screenshots",
    annotated_video: "annotated-video",
    detection_diagnostics: "detection-diagnostics",
    incidents: "incidents",
    tracking_diagnostics: "tracking-diagnostics",
  };
  return `/videos/${encodeURIComponent(videoId)}/${routeName[key]}`;
}

function unwrapArray<T>(
  payload: unknown,
  key: "events" | "workers" | "screenshots",
): T[] {
  if (Array.isArray(payload)) {
    return payload as T[];
  }
  if (payload && typeof payload === "object") {
    const value = (payload as Record<string, unknown>)[key];
    if (Array.isArray(value)) {
      return value as T[];
    }
  }
  throw new ApiError(`The API returned an invalid ${key} payload.`);
}

function normalizeScreenshots(payload: unknown): ScreenshotRecord[] {
  return unwrapArray<Record<string, unknown>>(payload, "screenshots").map(
    (record, index) => {
      const url = record.url;
      const filename = record.filename;
      if (typeof url !== "string" || !url.trim()) {
        throw new ApiError(
          `Screenshot ${index + 1} does not include a browser URL.`,
        );
      }
      return {
        filename:
          typeof filename === "string" ? filename : `screenshot-${index + 1}`,
        event_id: typeof record.event_id === "string" ? record.event_id : null,
        url: apiUrl(url),
        size_bytes:
          typeof record.size_bytes === "number" ? record.size_bytes : 0,
        event_type:
          typeof record.event_type === "string" ? record.event_type : null,
        severity:
          typeof record.severity === "string"
            ? (record.severity as ScreenshotRecord["severity"])
            : null,
        track_id: typeof record.track_id === "number" ? record.track_id : null,
        frame: typeof record.frame === "number" ? record.frame : null,
        time_seconds:
          typeof record.time_seconds === "number" ? record.time_seconds : null,
      };
    },
  );
}

function normalizeIncidents(payload: unknown): IncidentsArtifact {
  if (!payload || typeof payload !== "object") {
    throw new ApiError("The API returned an invalid incidents payload.");
  }
  const artifact = payload as Partial<IncidentsArtifact>;
  if (
    !Array.isArray(artifact.incidents) ||
    typeof artifact.video_id !== "string" ||
    typeof artifact.raw_event_count !== "number"
  ) {
    throw new ApiError("The API returned an invalid incidents payload.");
  }
  return artifact as IncidentsArtifact;
}

function normalizeTrackingDiagnostics(
  payload: unknown,
): TrackingDiagnosticsArtifact {
  if (!payload || typeof payload !== "object") {
    throw new ApiError(
      "The API returned an invalid tracking diagnostics payload.",
    );
  }
  const artifact = payload as Partial<TrackingDiagnosticsArtifact>;
  if (
    typeof artifact.video_id !== "string" ||
    typeof artifact.enabled !== "boolean" ||
    !artifact.summary ||
    !Array.isArray(artifact.tracks) ||
    !Array.isArray(artifact.probable_fragmentations)
  ) {
    throw new ApiError(
      "The API returned an invalid tracking diagnostics payload.",
    );
  }
  return artifact as TrackingDiagnosticsArtifact;
}

export async function checkApiHealth(signal?: AbortSignal): Promise<void> {
  await requestJson<{ status: string }>("/health", { signal });
}

export async function processVideo(
  input: ProcessVideoInput,
): Promise<VideoRun> {
  const formData = new FormData();
  formData.append("file", input.file);
  formData.append("detector", input.detector);
  formData.append("tracker", input.tracker);
  formData.append("person_preset", input.personPreset);
  if (input.cameraProfile !== "none") {
    formData.append("camera_profile", input.cameraProfile);
  }
  formData.append("annotation_mode", input.annotationMode);
  formData.append(
    "enable_tiled_person_detection",
    String(input.enableTiledPersonDetection),
  );
  formData.append(
    "enable_detection_diagnostics",
    String(input.enableDetectionDiagnostics),
  );
  if (input.maxFrames !== undefined) {
    formData.append("max_frames", String(input.maxFrames));
  }
  if (input.personConfidence !== undefined) {
    formData.append("person_confidence", String(input.personConfidence));
  }
  if (input.personImageSize !== undefined) {
    formData.append("person_image_size", String(input.personImageSize));
  }
  if (input.tileSize !== undefined) {
    formData.append("tile_size", String(input.tileSize));
  }
  if (input.tileOverlap !== undefined) {
    formData.append("tile_overlap", String(input.tileOverlap));
  }
  if (input.diagnosticFrame !== undefined) {
    formData.append("diagnostic_frame", String(input.diagnosticFrame));
  }

  const payload = await requestJson<unknown>("/videos/process", {
    method: "POST",
    body: formData,
  });
  return normalizeRun(payload);
}

export async function getVideoRun(
  videoId: string,
  signal?: AbortSignal,
): Promise<VideoRun> {
  const payload = await requestJson<unknown>(
    `/videos/${encodeURIComponent(videoId)}`,
    { signal },
  );
  return normalizeRun(payload);
}

export async function loadDashboardData(
  videoId: string,
  links: VideoLinks,
): Promise<DashboardData> {
  const auxiliaryResults = Promise.allSettled([
    requestJson<unknown>(resultPath(videoId, links, "incidents")),
    requestJson<unknown>(resultPath(videoId, links, "tracking_diagnostics")),
  ]);
  const [metricsPayload, workersPayload, eventsPayload, screenshotsPayload] =
    await Promise.all([
      requestJson<ProcessingMetrics | { metrics: ProcessingMetrics }>(
        resultPath(videoId, links, "metrics"),
      ),
      requestJson<unknown>(resultPath(videoId, links, "workers")),
      requestJson<unknown>(resultPath(videoId, links, "events")),
      requestJson<unknown>(resultPath(videoId, links, "screenshots")),
    ]);
  const [incidentsResult, trackingDiagnosticsResult] = await auxiliaryResults;

  const metrics =
    "metrics" in metricsPayload ? metricsPayload.metrics : metricsPayload;
  if (
    !metrics ||
    typeof metrics !== "object" ||
    typeof metrics.video_id !== "string"
  ) {
    throw new ApiError("The API returned an invalid metrics payload.");
  }

  let incidents: IncidentsArtifact | null = null;
  let trackingDiagnostics: TrackingDiagnosticsArtifact | null = null;
  let incidentsAvailability: ArtifactAvailability = "error";
  let trackingAvailability: ArtifactAvailability = "error";
  const compatibilityMessages: string[] = [];

  if (incidentsResult.status === "fulfilled") {
    try {
      incidents = normalizeIncidents(incidentsResult.value);
      incidentsAvailability = "available";
    } catch (error) {
      compatibilityMessages.push(
        `Grouped incidents could not be loaded: ${messageFromUnknown(error)}`,
      );
    }
  } else if (
    incidentsResult.reason instanceof ApiError &&
    incidentsResult.reason.status === 404
  ) {
    incidentsAvailability = "legacy_unavailable";
    compatibilityMessages.push(
      "This legacy run has no grouped incident artifact. Raw audit events remain available; reprocess the video for operator incident views.",
    );
  } else {
    compatibilityMessages.push(
      `Grouped incidents could not be loaded: ${messageFromUnknown(incidentsResult.reason)}`,
    );
  }

  if (trackingDiagnosticsResult.status === "fulfilled") {
    try {
      trackingDiagnostics = normalizeTrackingDiagnostics(
        trackingDiagnosticsResult.value,
      );
      trackingAvailability = "available";
    } catch (error) {
      compatibilityMessages.push(
        `Tracking diagnostics could not be loaded: ${messageFromUnknown(error)}`,
      );
    }
  } else if (
    trackingDiagnosticsResult.reason instanceof ApiError &&
    trackingDiagnosticsResult.reason.status === 404
  ) {
    trackingAvailability = "legacy_unavailable";
    compatibilityMessages.push(
      "This run has no tracking-quality artifact. It may be a legacy run or diagnostics may have been disabled; track profiles remain available.",
    );
  } else {
    compatibilityMessages.push(
      `Tracking diagnostics could not be loaded: ${messageFromUnknown(trackingDiagnosticsResult.reason)}`,
    );
  }

  const workers = unwrapArray<WorkerProfile>(workersPayload, "workers");
  const events = unwrapArray<EventRecord>(eventsPayload, "events");
  if (incidents && incidents.raw_event_count !== events.length) {
    compatibilityMessages.push(
      `Artifact integrity notice: incidents.json references ${incidents.raw_event_count} raw events, while the API returned ${events.length}.`,
    );
  }

  return {
    metrics,
    workers,
    events,
    screenshots: normalizeScreenshots(screenshotsPayload),
    incidents: incidents?.incidents ?? [],
    incidentRawEventCount: incidents?.raw_event_count ?? null,
    trackingDiagnostics,
    artifactAvailability: {
      incidents: incidentsAvailability,
      trackingDiagnostics: trackingAvailability,
    },
    compatibilityMessages,
  };
}

function messageFromUnknown(error: unknown): string {
  return error instanceof Error ? error.message : "Unknown API error.";
}

export function annotatedVideoUrl(videoId: string, links: VideoLinks): string {
  return apiUrl(resultPath(videoId, links, "annotated_video"));
}
