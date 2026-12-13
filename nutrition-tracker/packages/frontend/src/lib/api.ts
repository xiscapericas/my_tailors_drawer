import type {
  ActivityEntry,
  ActivityInput,
  ConfirmExtraction,
  DailyAssessment,
  DailyRecord,
  ExtractionRecord,
  Goals,
  NutritionEntry,
  NutritionInput,
  Profile,
  UploadRequest,
  UploadResponse,
} from '@nutrition/shared';

const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://localhost:3001';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: {
      'content-type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  const data = text ? JSON.parse(text) : undefined;
  if (!res.ok) {
    throw new Error(data?.error ?? `Request failed (${res.status})`);
  }
  return data as T;
}

export const api = {
  getProfile: () => request<Profile>('/me'),
  putProfile: (body: Partial<Profile>) =>
    request<Profile>('/me', { method: 'PUT', body: JSON.stringify(body) }),
  getGoals: () => request<Goals>('/goals'),
  putGoals: (body: Goals) =>
    request<Goals>('/goals', { method: 'PUT', body: JSON.stringify(body) }),
  getDay: (date: string) => request<DailyRecord>(`/days/${date}`),
  listDays: (from: string, to: string) =>
    request<DailyRecord[]>(`/days?from=${from}&to=${to}`),
  addNutrition: (date: string, body: NutritionInput) =>
    request<NutritionEntry>(`/days/${date}/nutrition`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  updateNutrition: (id: string, body: Partial<NutritionInput>) =>
    request<NutritionEntry>(`/nutrition/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  deleteNutrition: (id: string) =>
    request<void>(`/nutrition/${id}`, { method: 'DELETE' }),
  addActivity: (date: string, body: ActivityInput) =>
    request<ActivityEntry>(`/days/${date}/activity`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  updateActivity: (id: string, body: Partial<ActivityInput>) =>
    request<ActivityEntry>(`/activity/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    }),
  deleteActivity: (id: string) =>
    request<void>(`/activity/${id}`, { method: 'DELETE' }),
  recalculate: (date: string) =>
    request<DailyAssessment>(`/days/${date}/recalculate`, { method: 'POST' }),
  createUpload: (body: UploadRequest) =>
    request<UploadResponse>('/uploads', { method: 'POST', body: JSON.stringify(body) }),
  getExtraction: (id: string) => request<ExtractionRecord>(`/extractions/${id}`),
  simulateExtraction: (id: string) =>
    request<ExtractionRecord>(`/extractions/${id}/simulate`, { method: 'POST' }),
  confirmExtraction: (id: string, body: ConfirmExtraction) =>
    request<DailyRecord>(`/extractions/${id}/confirm`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),
};

export function todayInTz(timeZone = 'Europe/Madrid'): string {
  return new Intl.DateTimeFormat('en-CA', {
    timeZone,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(new Date());
}

export function shiftDate(date: string, deltaDays: number): string {
  const d = new Date(`${date}T12:00:00Z`);
  d.setUTCDate(d.getUTCDate() + deltaDays);
  return d.toISOString().slice(0, 10);
}

export function weekRange(anchor: string): { from: string; to: string } {
  const d = new Date(`${anchor}T12:00:00Z`);
  const day = d.getUTCDay();
  const mondayOffset = day === 0 ? -6 : 1 - day;
  const monday = new Date(d);
  monday.setUTCDate(d.getUTCDate() + mondayOffset);
  const sunday = new Date(monday);
  sunday.setUTCDate(monday.getUTCDate() + 6);
  return {
    from: monday.toISOString().slice(0, 10),
    to: sunday.toISOString().slice(0, 10),
  };
}
