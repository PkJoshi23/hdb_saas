const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const API_KEY = process.env.NEXT_PUBLIC_API_KEY;

export type MissingField = {
  field: string;
  label: string;
  type: "select" | "number" | "text";
  options?: string[];
};

// Same shape as MissingField, plus the value resolved live (e.g. town auto-derived from the
// postal code) for the user to review and, if needed, correct before it's priced.
export type ConfirmField = MissingField & { value: string | number };

export type ConfirmFields = {
  fields: ConfirmField[];
  address?: string | null;
  warnings?: string[];
};

export type Source = {
  title: string;
  url?: string | null;
};

export type PriceDriver = {
  feature: string;
  label: string;
  approx_impact: number;
};

export type Amenity = {
  name: string;
  lat: number;
  lon: number;
  distance_m: number;
  duration_s?: number | null;
  route_geometry?: string | null;
};

export type PriceResult = {
  estimated_price?: number;
  price_low?: number;
  price_high?: number;
  warnings?: string[];
  verdict?: "good deal" | "fair" | "overpriced";
  price_drivers?: PriceDriver[];
  latitude?: number;
  longitude?: number;
  nearby_amenities?: { mrt?: Amenity | null; mall?: Amenity | null; school?: Amenity | null };
  error?: string;
};

// One town's change in median price per sqm between two windows - see
// backend/app/trends/query.py's TownTrend, which this must stay in sync with by hand.
export type TownTrend = {
  town: string;
  recent_median_price_per_sqm: number;
  prior_median_price_per_sqm: number;
  pct_change: number;
  recent_transactions: number;
};

export type TrendResult = {
  window_months: number;
  latest_month: string;
  rising: TownTrend[];
  cooling: TownTrend[];
  error?: string;
};

export type AskResult = {
  status: "done" | "needs_input" | "needs_confirmation";
  session_id: string;
  missing_fields?: MissingField[];
  confirm_fields?: ConfirmFields;
  price?: PriceResult;
  policy?: { answer?: string; sources?: Source[]; source?: "hdb" | "web"; error?: string };
  trends?: TrendResult;
};

export type HistoryMessage = {
  role: "user" | "assistant";
  content: string;
};

async function postJson<T>(path: string, body: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(API_KEY ? { "X-API-Key": API_KEY } : {}),
      },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the backend. Check it's running.");
  }
  if (!res.ok) {
    const detail = await res.json().then(
      (body) => body?.detail as string | undefined,
      () => undefined
    );
    throw new Error(detail ?? `Request failed (${res.status}).`);
  }
  return res.json() as Promise<T>;
}

export function ask(question: string, history: HistoryMessage[] = []): Promise<AskResult> {
  return postJson("/ask", { question, history });
}

export function resumeAsk(
  sessionId: string,
  answers: Record<string, string | number>
): Promise<AskResult> {
  return postJson("/ask/resume", { session_id: sessionId, answers });
}
