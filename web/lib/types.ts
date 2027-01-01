/** Типы ответов backend-API (зеркалят Pydantic-схемы interfaces/api/schemas.py). */

export interface UserResponse {
  city_name: string;
  id: number;
  email: string;
  email_verified: boolean;
  is_active: boolean;
  city: string | null;
  preferred_format: string | null;
}

export interface AuthResponse {
  user: UserResponse;
  access_token: string;
  token_type: string;
}

export interface MessageResponse {
  status: string;
  detail: string | null;
}

interface EventLabels {
  city: string;
  format: string;
  event_type: string;
  level: string;
  topics: string[];
}

export interface EventTime {
  date: string;
  start_at: string | null;
  end_at: string | null;
  time_precision: "unknown" | "day" | "time";
  utc_offset_minutes: number | null;
}

export interface Recommendation extends EventTime {
  labels: EventLabels;
  event_id: number;
  title: string;
  description: string;
  city: string;
  format: string;
  event_type: string | null;
  source_url: string | null;
  score: number;
  feed_id: string;
  reasons: string[];
  topics: string[];
}

export interface EventDetail extends EventTime {
  labels: EventLabels;
  id: number;
  source: string;
  title: string;
  description: string;
  format: string;
  city: string;
  level: string;
  event_type: string | null;
  target_audience: string | null;
  source_url: string | null;
  summary: string | null;
  tech_stack: string[];
  seniority: string | null;
  quality_score: number | null;
  hype_score: number | null;
  series_slug: string | null;
  topics: string[];
}

export interface NlSearchResponse {
  notice?: string | null;
  relaxed: boolean;
  filters: Record<string, unknown>;
  results: EventDetail[];
}

export interface NotificationItem {
  id: number;
  type: string;
  title: string;
  body: string;
  payload: Record<string, unknown>;
  read: boolean;
}

export interface InboxResponse {
  unread: number;
  items: NotificationItem[];
}

/** Текстовый профиль «о себе» + как его поняла система (LLM-выжимка). */
export interface UserProfile {
  labels: Record<string, string>;
  about: string;
  role: string;
  level: string;
  stack: string[];
  interests: string[];
  anti_interests: string[];
  goals: string[];
  /** Чего не хватает для целей — по этим темам подбираются события. */
  skill_gaps: string[];
  has_embedding: boolean;
  is_empty: boolean;
}

export interface Preferences {
  digest_frequency: string;
  email_enabled: boolean;
  telegram_enabled: boolean;
  quiet_hours_start: number | null;
  quiet_hours_end: number | null;
}

export interface TelegramLinkToken {
  token: string;
  deep_link: string;
}

export interface SavedPage {
  items: EventDetail[];
  total: number;
  offset: number;
}

/** «Подробнее»: пересказ события + почему рекомендовано (для вас). */
export interface Explanation {
  event: EventDetail;
  summary: string;
  summary_source: "llm" | "description";
  reasons: string[];
  reason_source: "current" | "feed" | "unavailable" | "none";
  order_reasons: string[];
  /** Доля от суммы модулей, знак берётся из value. */
  contributions: { component: string; label: string; value: number; share: number }[];
}

/** Диалоговый агент: предложенное изменение профиля / настроек. */
export interface AgentPending {
  id: string;
  description: string;
}

export interface AgentReply {
  text: string;
  events: EventDetail[];
  pending: AgentPending | null;
  stop_reason: string;
  degraded: boolean;
}

export interface AgentHistory {
  messages: { role: "user" | "assistant"; text: string }[];
  pending: AgentPending | null;
}

export interface ApiErrorBody {
  error: { code: string; message: string };
}

export interface WeekRequest {
  windows: { start: string; end: string }[];
  skills: string[];
  budget_minutes: number;
  break_minutes: number;
}

export interface WeekResponse {
  detail: string;
  steps: {
    event_id: number;
    title: string;
    when: string;
    location: string;
    reason: string;
    source_url: string | null;
  }[];
}
