export type PpeStatus = "present" | "missing" | "unknown";
export type Severity = "info" | "low" | "medium" | "high" | "critical";
export type RunStatus = "queued" | "processing" | "completed" | "failed";
export type DetectorChoice = "mock" | "yolo";
export type TrackerChoice = "simple_iou" | "bytetrack";
export type PersonPresetChoice = "fast" | "balanced" | "accuracy";
export type CameraProfileChoice = "none" | "mendeley_te7";
export type AnnotationModeChoice = "operator" | "diagnostic";
export type IncidentState = "pending" | "active" | "resolved" | "closed";
export type ArtifactAvailability = "available" | "legacy_unavailable" | "error";

export interface PpeCurrentObservation {
  status: PpeStatus;
  confidence: number | null;
  frame: number | null;
  time_seconds: number | null;
  reason: string | null;
  evaluable: boolean;
}

export interface PpeTrackConclusion {
  status: PpeStatus;
  confidence: number | null;
  confirmed: boolean;
  stale: boolean;
  first_confirmed_frame: number | null;
  first_confirmed_time_seconds: number | null;
  first_missing_confirmed_frame: number | null;
  first_missing_confirmed_time_seconds: number | null;
  last_verified_frame: number | null;
  last_verified_time_seconds: number | null;
  resolved_frame: number | null;
  resolved_time_seconds: number | null;
  ever_confirmed_missing: boolean;
  resolved_after_missing: boolean;
  track_ended: boolean;
  end_reason: string | null;
}

export interface PpeEvidenceStats {
  evaluable_frames: number;
  present_frames: number;
  missing_frames: number;
  unknown_frames: number;
  missing_ratio: number | null;
  present_ratio: number | null;
}

export interface PpeIncidentReference {
  state: IncidentState | "none";
  incident_id: string | null;
  incident_ids: string[];
  active_at_track_end: boolean;
}

export interface PpeState {
  status: PpeStatus;
  confidence: number;
  last_seen_frame: number | null;
  current_observation?: PpeCurrentObservation | null;
  track_conclusion?: PpeTrackConclusion | null;
  evidence?: PpeEvidenceStats | null;
  incident?: PpeIncidentReference | null;
}

export interface WorkerAlert {
  event_type: string;
  start_frame: number;
  end_frame: number | null;
  severity: Severity;
  incident_id?: string | null;
  incident_state?: IncidentState | "none" | null;
}

export interface WorkerProfile {
  track_id: number;
  first_seen_frame: number;
  last_seen_frame: number;
  person_bbox: number[];
  ppe_profile: Partial<Record<string, PpeState>>;
  alerts: WorkerAlert[];
  duration_frames?: number | null;
  duration_seconds?: number | null;
  short_track?: boolean;
  probable_fragment_source?: boolean;
  probable_fragment_target?: boolean;
  incident_ids?: string[];
}

export interface IncidentRecord {
  incident_id: string;
  incident_type: string;
  severity: Severity;
  state: IncidentState;
  track_id: number | null;
  ppe_item: string | null;
  zone_name: string | null;
  vehicle_class: string | null;
  start_frame: number;
  end_frame: number | null;
  start_time_seconds: number;
  end_time_seconds: number | null;
  duration_seconds: number | null;
  event_count: number;
  representative_screenshot_ids: string[];
  raw_event_ids: string[];
  resolution_reason: string | null;
  metadata: Record<string, unknown>;
}

export interface IncidentsArtifact {
  schema_version: number;
  video_id: string;
  raw_event_count: number;
  incidents: IncidentRecord[];
}

export interface TrackingQualitySummary {
  frames_observed: number;
  peak_confirmed_tracks_visible: number;
  total_track_ids: number;
  confirmed_track_ids_total: number;
  expired_track_ids_total: number;
  short_confirmed_tracks: number;
  average_track_duration_frames: number;
  median_track_duration_frames: number;
  average_track_duration_seconds: number;
  median_track_duration_seconds: number;
  probable_fragmentation_count: number;
  probable_fragmented_zone_reentry_count?: number;
  identity_switches: number | null;
  [key: string]: number | null | undefined;
}

export interface TrackDiagnostic {
  track_id: number;
  state: string;
  confirmed: boolean;
  first_seen_frame: number;
  first_observed_frame: number;
  confirmed_at_frame: number | null;
  last_seen_frame: number;
  expired_at_frame: number | null;
  duration_frames: number;
  duration_seconds: number;
  observed_frames: number;
  confirmed_observed_frames: number;
  first_bbox: number[];
  last_bbox: number[];
  short_confirmed_track: boolean;
  probable_fragment_source: boolean;
  probable_fragment_target: boolean;
}

export interface ProbableFragmentation {
  from_track_id: number;
  to_track_id: number;
  gap_frames: number;
  center_distance_ratio: number;
  [key: string]: unknown;
}

export interface TrackingDiagnosticsArtifact {
  schema_version: number;
  video_id: string;
  enabled: boolean;
  configuration: Record<string, number | boolean>;
  summary: TrackingQualitySummary;
  tracks: TrackDiagnostic[];
  probable_fragmentations: ProbableFragmentation[];
  probable_fragmented_zone_reentries?: Record<string, unknown>[];
  notes: string[];
}

export interface EventRecord {
  event_id: string;
  video_id: string;
  timestamp: string;
  frame: number;
  time_seconds: number;
  event_type: string;
  severity: Severity;
  track_id: number | null;
  confidence: number;
  person_bbox: number[] | null;
  ppe_item: string | null;
  ppe_status: PpeStatus | null;
  screenshot_path: string | null;
  metadata: Record<string, unknown>;
}

export interface ProcessingMetrics {
  video_id: string;
  input_path: string;
  annotated_video_path: string | null;
  frame_count: number;
  source_fps: number;
  duration_seconds: number;
  processing_fps: number;
  detector: string;
  tracker: string;
  confirmed_track_ids_total?: number;
  peak_confirmed_tracks?: number;
  total_workers_detected: number;
  total_events: number;
  severity_counts: Record<string, number>;
  ppe_status_counts: Record<string, number>;
  incidents_total?: number;
  total_incidents?: number;
  active_incidents?: number;
  confirmed_missing_ppe_incidents?: number;
  restricted_zone_incidents?: number;
  incident_severity_counts?: Record<string, number>;
  incident_type_counts?: Record<string, number>;
  tracking_quality?: TrackingQualitySummary;
  notes: string[];
}

export interface ScreenshotRecord {
  filename: string;
  event_id: string | null;
  url: string;
  size_bytes: number;
  event_type?: string | null;
  severity?: Severity | null;
  track_id?: number | null;
  frame?: number | null;
  time_seconds?: number | null;
}

export interface VideoLinks {
  self?: string;
  events?: string;
  workers?: string;
  metrics?: string;
  screenshots?: string;
  annotated_video?: string;
  detection_diagnostics?: string;
  incidents?: string;
  tracking_diagnostics?: string;
}

export interface VideoRun {
  video_id: string;
  status: RunStatus;
  links: VideoLinks;
  error?: string | null;
}

export interface ProcessVideoInput {
  file: File;
  detector: DetectorChoice;
  tracker: TrackerChoice;
  maxFrames?: number;
  personPreset: PersonPresetChoice;
  cameraProfile: CameraProfileChoice;
  annotationMode: AnnotationModeChoice;
  personConfidence?: number;
  personImageSize?: number;
  enableTiledPersonDetection: boolean;
  tileSize?: number;
  tileOverlap?: number;
  enableDetectionDiagnostics: boolean;
  diagnosticFrame?: number;
}

export interface DashboardData {
  metrics: ProcessingMetrics;
  workers: WorkerProfile[];
  events: EventRecord[];
  screenshots: ScreenshotRecord[];
  incidents: IncidentRecord[];
  incidentRawEventCount: number | null;
  trackingDiagnostics: TrackingDiagnosticsArtifact | null;
  artifactAvailability: {
    incidents: ArtifactAvailability;
    trackingDiagnostics: ArtifactAvailability;
  };
  compatibilityMessages: string[];
}
