import {
  assessDay,
  computeTotals,
  defaultGoals,
  defaultProfile,
  type ActivityEntry,
  type ActivityInput,
  type ConfirmExtraction,
  type DailyAssessment,
  type DailyRecord,
  type ExtractionRecord,
  type Goals,
  type NutritionEntry,
  type NutritionInput,
  type Profile,
  type UploadRequest,
  AiExtractionResultSchema,
} from '@nutrition/shared';
import { newId, nowIso } from './ids.js';
import { extractFromImage } from '../ai/extract.js';

export interface PresignResult {
  uploadId: string;
  extractionId: string;
  uploadUrl: string;
  expiresInSeconds: number;
}

export interface NutritionStore {
  getProfile(subjectId: string): Promise<Profile>;
  putProfile(subjectId: string, profile: Profile): Promise<Profile>;
  getGoals(subjectId: string): Promise<Goals>;
  putGoals(subjectId: string, goals: Goals): Promise<Goals>;
  getDay(subjectId: string, date: string): Promise<DailyRecord>;
  listDays(subjectId: string, from: string, to: string): Promise<DailyRecord[]>;
  addNutrition(subjectId: string, date: string, input: NutritionInput): Promise<NutritionEntry>;
  updateNutrition(
    subjectId: string,
    entryId: string,
    patch: Partial<NutritionInput>,
  ): Promise<NutritionEntry>;
  deleteNutrition(subjectId: string, entryId: string): Promise<void>;
  addActivity(subjectId: string, date: string, input: ActivityInput): Promise<ActivityEntry>;
  updateActivity(
    subjectId: string,
    entryId: string,
    patch: Partial<ActivityInput>,
  ): Promise<ActivityEntry>;
  deleteActivity(subjectId: string, entryId: string): Promise<void>;
  recalculate(subjectId: string, date: string): Promise<DailyAssessment>;
  createUpload(subjectId: string, req: UploadRequest): Promise<PresignResult>;
  getExtraction(subjectId: string, extractionId: string): Promise<ExtractionRecord | null>;
  processUploadedObject(subjectId: string, uploadId: string, objectKey: string): Promise<ExtractionRecord>;
  confirmExtraction(
    subjectId: string,
    extractionId: string,
    body: ConfirmExtraction,
  ): Promise<DailyRecord>;
  /** Local/dev helper: simulate file already uploaded */
  simulateUploadComplete?(subjectId: string, extractionId: string): Promise<ExtractionRecord>;
}

type DayBucket = {
  notes?: string;
  nutrition: NutritionEntry[];
  activity: ActivityEntry[];
  assessment?: DailyAssessment;
};

type MemoryState = {
  profiles: Map<string, Profile>;
  goals: Map<string, Goals>;
  days: Map<string, DayBucket>;
  extractions: Map<string, ExtractionRecord>;
  uploads: Map<string, { subjectId: string; date: string; kind: UploadRequest['kind']; objectKey: string }>;
  idempotency: Map<string, string>;
};

function dayKey(subjectId: string, date: string): string {
  return `${subjectId}#${date}`;
}

function ensureDay(state: MemoryState, subjectId: string, date: string): DayBucket {
  const key = dayKey(subjectId, date);
  let day = state.days.get(key);
  if (!day) {
    day = { nutrition: [], activity: [] };
    state.days.set(key, day);
  }
  return day;
}

function toDailyRecord(date: string, day: DayBucket): DailyRecord {
  const totals = computeTotals(day.nutrition, day.activity);
  return {
    date,
    notes: day.notes,
    nutrition: day.nutrition,
    activity: day.activity,
    assessment: day.assessment,
    totals,
  };
}

export function createMemoryStore(): NutritionStore {
  const state: MemoryState = {
    profiles: new Map(),
    goals: new Map(),
    days: new Map(),
    extractions: new Map(),
    uploads: new Map(),
    idempotency: new Map(),
  };

  const store: NutritionStore = {
    async getProfile(subjectId) {
      return state.profiles.get(subjectId) ?? defaultProfile(subjectId);
    },
    async putProfile(subjectId, profile) {
      const next = { ...profile, subjectId, updatedAt: nowIso() };
      state.profiles.set(subjectId, next);
      return next;
    },
    async getGoals(subjectId) {
      return state.goals.get(subjectId) ?? defaultGoals();
    },
    async putGoals(subjectId, goals) {
      const next = { ...goals, updatedAt: nowIso() };
      state.goals.set(subjectId, next);
      return next;
    },
    async getDay(subjectId, date) {
      const day = ensureDay(state, subjectId, date);
      return toDailyRecord(date, day);
    },
    async listDays(subjectId, from, to) {
      const results: DailyRecord[] = [];
      for (const [key, day] of state.days.entries()) {
        if (!key.startsWith(`${subjectId}#`)) continue;
        const date = key.slice(subjectId.length + 1);
        if (date >= from && date <= to) {
          results.push(toDailyRecord(date, day));
        }
      }
      return results.sort((a, b) => a.date.localeCompare(b.date));
    },
    async addNutrition(subjectId, date, input) {
      const day = ensureDay(state, subjectId, date);
      const now = nowIso();
      const entry: NutritionEntry = {
        id: newId('nut'),
        date,
        name: input.name,
        meal: input.meal ?? 'other',
        calories: input.calories,
        proteinG: input.proteinG ?? 0,
        carbsG: input.carbsG ?? 0,
        fatG: input.fatG ?? 0,
        fiberG: input.fiberG ?? 0,
        servingNote: input.servingNote,
        source: input.source ?? 'manual',
        extractionId: input.extractionId,
        createdAt: now,
        updatedAt: now,
      };
      day.nutrition.push(entry);
      day.assessment = undefined;
      return entry;
    },
    async updateNutrition(subjectId, entryId, patch) {
      for (const [key, day] of state.days.entries()) {
        if (!key.startsWith(`${subjectId}#`)) continue;
        const idx = day.nutrition.findIndex((n) => n.id === entryId);
        if (idx >= 0) {
          const updated = {
            ...day.nutrition[idx],
            ...patch,
            id: entryId,
            date: day.nutrition[idx].date,
            updatedAt: nowIso(),
          } as NutritionEntry;
          day.nutrition[idx] = updated;
          day.assessment = undefined;
          return updated;
        }
      }
      throw new Error('Nutrition entry not found');
    },
    async deleteNutrition(subjectId, entryId) {
      for (const [key, day] of state.days.entries()) {
        if (!key.startsWith(`${subjectId}#`)) continue;
        const before = day.nutrition.length;
        day.nutrition = day.nutrition.filter((n) => n.id !== entryId);
        if (day.nutrition.length !== before) {
          day.assessment = undefined;
          return;
        }
      }
      throw new Error('Nutrition entry not found');
    },
    async addActivity(subjectId, date, input) {
      const day = ensureDay(state, subjectId, date);
      const now = nowIso();
      const entry: ActivityEntry = {
        id: newId('act'),
        date,
        type: input.type,
        durationMin: input.durationMin,
        intensity: input.intensity ?? 'moderate',
        caloriesBurned: input.caloriesBurned,
        steps: input.steps,
        distanceKm: input.distanceKm,
        notes: input.notes,
        source: input.source ?? 'manual',
        createdAt: now,
        updatedAt: now,
      };
      day.activity.push(entry);
      day.assessment = undefined;
      return entry;
    },
    async updateActivity(subjectId, entryId, patch) {
      for (const [key, day] of state.days.entries()) {
        if (!key.startsWith(`${subjectId}#`)) continue;
        const idx = day.activity.findIndex((a) => a.id === entryId);
        if (idx >= 0) {
          const updated = {
            ...day.activity[idx],
            ...patch,
            id: entryId,
            date: day.activity[idx].date,
            updatedAt: nowIso(),
          } as ActivityEntry;
          day.activity[idx] = updated;
          day.assessment = undefined;
          return updated;
        }
      }
      throw new Error('Activity entry not found');
    },
    async deleteActivity(subjectId, entryId) {
      for (const [key, day] of state.days.entries()) {
        if (!key.startsWith(`${subjectId}#`)) continue;
        const before = day.activity.length;
        day.activity = day.activity.filter((a) => a.id !== entryId);
        if (day.activity.length !== before) {
          day.assessment = undefined;
          return;
        }
      }
      throw new Error('Activity entry not found');
    },
    async recalculate(subjectId, date) {
      const day = ensureDay(state, subjectId, date);
      const goals = await store.getGoals(subjectId);
      const assessment = assessDay({
        date,
        nutrition: day.nutrition,
        activity: day.activity,
        goals,
      });
      day.assessment = assessment;
      return assessment;
    },
    async createUpload(subjectId, req) {
      const uploadId = newId('upl');
      const extractionId = newId('ext');
      const objectKey = `uploads/${subjectId}/${uploadId}`;
      const now = nowIso();
      state.uploads.set(uploadId, {
        subjectId,
        date: req.date,
        kind: req.kind,
        objectKey,
      });
      state.extractions.set(extractionId, {
        id: extractionId,
        uploadId,
        date: req.date,
        kind: req.kind,
        status: 'awaiting_upload',
        createdAt: now,
        updatedAt: now,
      });
      return {
        uploadId,
        extractionId,
        // Local mode: pretend this is a presigned URL to our own API
        uploadUrl: `http://localhost:3001/local-upload/${uploadId}`,
        expiresInSeconds: 900,
      };
    },
    async getExtraction(subjectId, extractionId) {
      const ext = state.extractions.get(extractionId);
      if (!ext) return null;
      const upload = state.uploads.get(ext.uploadId);
      if (!upload || upload.subjectId !== subjectId) return null;
      return ext;
    },
    async processUploadedObject(subjectId, uploadId, _objectKey) {
      const upload = state.uploads.get(uploadId);
      if (!upload || upload.subjectId !== subjectId) {
        throw new Error('Upload not found');
      }
      let extraction: ExtractionRecord | undefined;
      for (const ext of state.extractions.values()) {
        if (ext.uploadId === uploadId) {
          extraction = ext;
          break;
        }
      }
      if (!extraction) throw new Error('Extraction not found');

      extraction.status = 'processing';
      extraction.updatedAt = nowIso();

      try {
        const raw = await extractFromImage({
          kind: upload.kind,
          // In local/memory mode we don't have bytes; the AI adapter uses a mock.
          imageBytes: Buffer.from(''),
          contentType: 'image/jpeg',
        });
        const result = AiExtractionResultSchema.parse(raw);
        extraction = {
          ...extraction,
          status: 'pending_review',
          result,
          model: process.env.AI_MODEL ?? 'mock-v1',
          updatedAt: nowIso(),
        };
        state.extractions.set(extraction.id, extraction);
        return extraction;
      } catch (err) {
        extraction = {
          ...extraction,
          status: 'failed',
          error: err instanceof Error ? err.message : 'Extraction failed',
          updatedAt: nowIso(),
        };
        state.extractions.set(extraction.id, extraction);
        return extraction;
      }
    },
    async confirmExtraction(subjectId, extractionId, body) {
      const existing = state.idempotency.get(`${subjectId}:${body.idempotencyKey}`);
      if (existing) {
        const date = existing;
        return store.getDay(subjectId, date);
      }

      const extraction = await store.getExtraction(subjectId, extractionId);
      if (!extraction) throw new Error('Extraction not found');
      if (extraction.status === 'confirmed') {
        return store.getDay(subjectId, extraction.date);
      }
      if (extraction.status !== 'pending_review') {
        throw new Error(`Extraction not ready for confirm (status=${extraction.status})`);
      }

      const items = body.items ?? extraction.result?.items ?? [];
      const activity = body.activity ?? extraction.result?.activity;

      for (const item of items) {
        await store.addNutrition(subjectId, extraction.date, {
          ...item,
          date: extraction.date,
          source: 'ai_import',
          extractionId,
        });
      }
      if (activity) {
        await store.addActivity(subjectId, extraction.date, {
          ...activity,
          date: extraction.date,
          source: 'manual',
        });
      }

      extraction.status = 'confirmed';
      extraction.updatedAt = nowIso();
      state.extractions.set(extractionId, extraction);
      state.idempotency.set(`${subjectId}:${body.idempotencyKey}`, extraction.date);

      await store.recalculate(subjectId, extraction.date);
      return store.getDay(subjectId, extraction.date);
    },
    async simulateUploadComplete(subjectId, extractionId) {
      const extraction = await store.getExtraction(subjectId, extractionId);
      if (!extraction) throw new Error('Extraction not found');
      return store.processUploadedObject(subjectId, extraction.uploadId, '');
    },
  };

  return store;
}
