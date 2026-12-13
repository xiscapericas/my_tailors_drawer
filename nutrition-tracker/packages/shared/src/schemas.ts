import { z } from 'zod';

const IsoDateTime = z.iso.datetime();

export const TrafficLightSchema = z.enum(['good', 'regular', 'bad']);
export type TrafficLight = z.infer<typeof TrafficLightSchema>;

export const DateStringSchema = z
  .string()
  .regex(/^\d{4}-\d{2}-\d{2}$/, 'Expected YYYY-MM-DD');

export const ProfileSchema = z.object({
  subjectId: z.string().min(1),
  displayName: z.string().min(1).max(80).default('Me'),
  timezone: z.string().default('Europe/Madrid'),
  units: z.enum(['metric', 'imperial']).default('metric'),
  wellnessDisclaimerAcceptedAt: IsoDateTime.optional(),
  updatedAt: IsoDateTime.optional(),
});
export type Profile = z.infer<typeof ProfileSchema>;

export const GoalsSchema = z.object({
  effectiveFrom: DateStringSchema,
  calorieTarget: z.number().int().min(800).max(6000),
  calorieTolerancePct: z.number().min(0).max(50).default(10),
  proteinG: z.number().min(0).max(400).optional(),
  carbsG: z.number().min(0).max(800).optional(),
  fatG: z.number().min(0).max(300).optional(),
  fiberG: z.number().min(0).max(100).optional(),
  activityCaloriesTarget: z.number().int().min(0).max(3000).default(300),
  activityTolerancePct: z.number().min(0).max(50).default(20),
  hydrationMl: z.number().int().min(0).max(10000).optional(),
  notes: z.string().max(500).optional(),
  updatedAt: IsoDateTime.optional(),
});
export type Goals = z.infer<typeof GoalsSchema>;

export const NutritionSourceSchema = z.enum(['manual', 'ai_import']);

export const NutritionEntrySchema = z.object({
  id: z.string().min(1),
  date: DateStringSchema,
  name: z.string().min(1).max(200),
  meal: z.enum(['breakfast', 'lunch', 'dinner', 'snack', 'other']).default('other'),
  calories: z.number().min(0).max(5000),
  proteinG: z.number().min(0).max(400).default(0),
  carbsG: z.number().min(0).max(800).default(0),
  fatG: z.number().min(0).max(300).default(0),
  fiberG: z.number().min(0).max(100).default(0),
  servingNote: z.string().max(200).optional(),
  source: NutritionSourceSchema.default('manual'),
  extractionId: z.string().optional(),
  createdAt: IsoDateTime,
  updatedAt: IsoDateTime,
});
export type NutritionEntry = z.infer<typeof NutritionEntrySchema>;

export const NutritionInputSchema = NutritionEntrySchema.omit({
  id: true,
  createdAt: true,
  updatedAt: true,
}).partial({ date: true }).extend({
  name: z.string().min(1).max(200),
  calories: z.number().min(0).max(5000),
});
export type NutritionInput = z.infer<typeof NutritionInputSchema>;

export const ActivityEntrySchema = z.object({
  id: z.string().min(1),
  date: DateStringSchema,
  type: z.string().min(1).max(100),
  durationMin: z.number().min(0).max(24 * 60),
  intensity: z.enum(['low', 'moderate', 'high']).default('moderate'),
  caloriesBurned: z.number().min(0).max(5000),
  steps: z.number().int().min(0).max(200000).optional(),
  distanceKm: z.number().min(0).max(500).optional(),
  notes: z.string().max(500).optional(),
  source: z.enum(['manual', 'device']).default('manual'),
  createdAt: IsoDateTime,
  updatedAt: IsoDateTime,
});
export type ActivityEntry = z.infer<typeof ActivityEntrySchema>;

export const ActivityInputSchema = ActivityEntrySchema.omit({
  id: true,
  createdAt: true,
  updatedAt: true,
}).partial({ date: true }).extend({
  type: z.string().min(1).max(100),
  caloriesBurned: z.number().min(0).max(5000),
  durationMin: z.number().min(0).max(24 * 60),
});
export type ActivityInput = z.infer<typeof ActivityInputSchema>;

export const MetricComparisonSchema = z.object({
  metric: z.string(),
  actual: z.number().nullable(),
  target: z.number().nullable(),
  tolerancePct: z.number().optional(),
  status: TrafficLightSchema,
  reason: z.string(),
});
export type MetricComparison = z.infer<typeof MetricComparisonSchema>;

export const DailyAssessmentSchema = z.object({
  date: DateStringSchema,
  trafficLight: TrafficLightSchema,
  comparisons: z.array(MetricComparisonSchema).max(50),
  recommendation: z.string().optional(),
  missingData: z.array(z.string().max(100)).max(20).default([]),
  computedAt: IsoDateTime,
});
export type DailyAssessment = z.infer<typeof DailyAssessmentSchema>;

export const DailyRecordSchema = z.object({
  date: DateStringSchema,
  notes: z.string().max(2000).optional(),
  nutrition: z.array(NutritionEntrySchema).max(200).default([]),
  activity: z.array(ActivityEntrySchema).max(100).default([]),
  assessment: DailyAssessmentSchema.optional(),
  totals: z
    .object({
      caloriesIn: z.number(),
      caloriesOut: z.number(),
      proteinG: z.number(),
      carbsG: z.number(),
      fatG: z.number(),
      fiberG: z.number(),
    })
    .optional(),
});
export type DailyRecord = z.infer<typeof DailyRecordSchema>;

export const UploadRequestSchema = z.object({
  date: DateStringSchema,
  contentType: z.enum(['image/jpeg', 'image/png', 'image/webp']),
  filename: z.string().min(1).max(200),
  kind: z.enum(['food', 'nutrition_report', 'activity']).default('food'),
});
export type UploadRequest = z.infer<typeof UploadRequestSchema>;

export const UploadResponseSchema = z.object({
  uploadId: z.string(),
  extractionId: z.string(),
  uploadUrl: z.url(),
  expiresInSeconds: z.number(),
});
export type UploadResponse = z.infer<typeof UploadResponseSchema>;

export const AiExtractionItemSchema = z.object({
  name: z.string().min(1).max(200),
  meal: z.enum(['breakfast', 'lunch', 'dinner', 'snack', 'other']).default('other'),
  calories: z.number().min(0).max(5000),
  proteinG: z.number().min(0).max(400).default(0),
  carbsG: z.number().min(0).max(800).default(0),
  fatG: z.number().min(0).max(300).default(0),
  fiberG: z.number().min(0).max(100).default(0),
  servingNote: z.string().max(200).optional(),
});

export const AiExtractionResultSchema = z.object({
  items: z.array(AiExtractionItemSchema).max(50).default([]),
  activity: z
    .object({
      type: z.string().min(1).max(100),
      durationMin: z.number().min(0).max(24 * 60),
      intensity: z.enum(['low', 'moderate', 'high']).default('moderate'),
      caloriesBurned: z.number().min(0).max(5000),
      steps: z.number().int().min(0).optional(),
      distanceKm: z.number().min(0).optional(),
    })
    .optional(),
  confidence: z.number().min(0).max(1),
  assumptions: z.array(z.string().max(500)).max(20).default([]),
  summary: z.string().max(1000).optional(),
});
export type AiExtractionResult = z.infer<typeof AiExtractionResultSchema>;

export const ExtractionRecordSchema = z.object({
  id: z.string(),
  uploadId: z.string(),
  date: DateStringSchema,
  kind: z.enum(['food', 'nutrition_report', 'activity']),
  status: z.enum([
    'awaiting_upload',
    'processing',
    'pending_review',
    'confirmed',
    'failed',
  ]),
  result: AiExtractionResultSchema.optional(),
  model: z.string().optional(),
  error: z.string().optional(),
  createdAt: IsoDateTime,
  updatedAt: IsoDateTime,
});
export type ExtractionRecord = z.infer<typeof ExtractionRecordSchema>;

export const ConfirmExtractionSchema = z.object({
  idempotencyKey: z.string().min(8).max(128),
  items: z.array(AiExtractionItemSchema).max(50).optional(),
  activity: AiExtractionResultSchema.shape.activity.optional(),
});
export type ConfirmExtraction = z.infer<typeof ConfirmExtractionSchema>;

export const WELLNESS_DISCLAIMER =
  'This app provides personal wellness tracking and educational recommendations only. It is not medical advice. Consult a qualified professional for health decisions.';
