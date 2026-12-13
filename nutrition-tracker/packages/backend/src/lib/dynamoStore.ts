import { DynamoDBClient } from '@aws-sdk/client-dynamodb';
import {
  DeleteCommand,
  DynamoDBDocumentClient,
  GetCommand,
  PutCommand,
  QueryCommand,
} from '@aws-sdk/lib-dynamodb';
import {
  GetObjectCommand,
  PutObjectCommand,
  S3Client,
} from '@aws-sdk/client-s3';
import { getSignedUrl } from '@aws-sdk/s3-request-presigner';
import {
  activitySk,
  assessDay,
  computeTotals,
  dayPrefix,
  dayRangeSk,
  daySk,
  defaultGoals,
  defaultProfile,
  extractionSk,
  goalsSk,
  nutritionSk,
  profileSk,
  uploadSk,
  userPk,
  AiExtractionResultSchema,
  type ActivityEntry,
  type ConfirmExtraction,
  type DailyAssessment,
  type ExtractionRecord,
  type Goals,
  type NutritionEntry,
  type Profile,
  type UploadRequest,
} from '@nutrition/shared';
import { extractFromImage } from '../ai/extract.js';
import { newId, nowIso } from './ids.js';
import type { NutritionStore, PresignResult } from './store.js';

type Item = Record<string, unknown>;

function requireEnv(name: string): string {
  const v = process.env[name];
  if (!v) throw new Error(`Missing env ${name}`);
  return v;
}

export function createDynamoStore(): NutritionStore {
  const tableName = requireEnv('TABLE_NAME');
  const uploadBucket = requireEnv('UPLOAD_BUCKET');
  const ddb = DynamoDBDocumentClient.from(new DynamoDBClient({}), {
    marshallOptions: { removeUndefinedValues: true },
  });
  const s3 = new S3Client({});

  async function putItem(item: Item): Promise<void> {
    await ddb.send(new PutCommand({ TableName: tableName, Item: item }));
  }

  async function getItem(pk: string, sk: string): Promise<Item | undefined> {
    const res = await ddb.send(
      new GetCommand({ TableName: tableName, Key: { pk, sk } }),
    );
    return res.Item as Item | undefined;
  }

  async function queryPk(pk: string, skPrefix?: string): Promise<Item[]> {
    const res = await ddb.send(
      new QueryCommand({
        TableName: tableName,
        KeyConditionExpression: skPrefix
          ? 'pk = :pk AND begins_with(sk, :sk)'
          : 'pk = :pk',
        ExpressionAttributeValues: skPrefix
          ? { ':pk': pk, ':sk': skPrefix }
          : { ':pk': pk },
      }),
    );
    return (res.Items ?? []) as Item[];
  }

  async function loadDayParts(subjectId: string, date: string) {
    const items = await queryPk(userPk(subjectId), dayPrefix(date));
    const nutrition: NutritionEntry[] = [];
    const activity: ActivityEntry[] = [];
    let assessment: DailyAssessment | undefined;
    let notes: string | undefined;
    for (const item of items) {
      if (item.entityType === 'nutrition') nutrition.push(item.data as NutritionEntry);
      else if (item.entityType === 'activity') activity.push(item.data as ActivityEntry);
      else if (item.entityType === 'assessment') assessment = item.data as DailyAssessment;
      else if (item.entityType === 'day') notes = (item.data as { notes?: string }).notes;
    }
    return { nutrition, activity, assessment, notes };
  }

  const store: NutritionStore = {
    async getProfile(subjectId) {
      const item = await getItem(userPk(subjectId), profileSk());
      return (item?.data as Profile) ?? defaultProfile(subjectId);
    },
    async putProfile(subjectId, profile) {
      const next = { ...profile, subjectId, updatedAt: nowIso() };
      await putItem({
        pk: userPk(subjectId),
        sk: profileSk(),
        entityType: 'profile',
        data: next,
      });
      return next;
    },
    async getGoals(subjectId) {
      const item = await getItem(userPk(subjectId), goalsSk());
      return (item?.data as Goals) ?? defaultGoals();
    },
    async putGoals(subjectId, goals) {
      const next = { ...goals, updatedAt: nowIso() };
      await putItem({
        pk: userPk(subjectId),
        sk: goalsSk(),
        entityType: 'goals',
        data: next,
      });
      return next;
    },
    async getDay(subjectId, date) {
      const parts = await loadDayParts(subjectId, date);
      return {
        date,
        notes: parts.notes,
        nutrition: parts.nutrition,
        activity: parts.activity,
        assessment: parts.assessment,
        totals: computeTotals(parts.nutrition, parts.activity),
      };
    },
    async listDays(subjectId, from, to) {
      const range = dayRangeSk(from, to);
      const res = await ddb.send(
        new QueryCommand({
          TableName: tableName,
          KeyConditionExpression: 'pk = :pk AND sk BETWEEN :from AND :to',
          ExpressionAttributeValues: {
            ':pk': userPk(subjectId),
            ':from': range.from,
            ':to': range.to,
          },
        }),
      );
      const byDate = new Map<string, { nutrition: NutritionEntry[]; activity: ActivityEntry[]; assessment?: DailyAssessment; notes?: string }>();
      for (const item of (res.Items ?? []) as Item[]) {
        const sk = String(item.sk);
        const dateMatch = sk.match(/^DAY#(\d{4}-\d{2}-\d{2})/);
        if (!dateMatch) continue;
        const date = dateMatch[1];
        if (!byDate.has(date)) byDate.set(date, { nutrition: [], activity: [] });
        const bucket = byDate.get(date)!;
        if (item.entityType === 'nutrition') bucket.nutrition.push(item.data as NutritionEntry);
        else if (item.entityType === 'activity') bucket.activity.push(item.data as ActivityEntry);
        else if (item.entityType === 'assessment') bucket.assessment = item.data as DailyAssessment;
        else if (item.entityType === 'day') bucket.notes = (item.data as { notes?: string }).notes;
      }
      return [...byDate.entries()]
        .map(([date, b]) => ({
          date,
          notes: b.notes,
          nutrition: b.nutrition,
          activity: b.activity,
          assessment: b.assessment,
          totals: computeTotals(b.nutrition, b.activity),
        }))
        .sort((a, b) => a.date.localeCompare(b.date));
    },
    async addNutrition(subjectId, date, input) {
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
      await putItem({
        pk: userPk(subjectId),
        sk: nutritionSk(date, entry.id),
        entityType: 'nutrition',
        gsi1pk: entry.id,
        data: entry,
      });
      await putItem({
        pk: userPk(subjectId),
        sk: daySk(date),
        entityType: 'day',
        data: { date },
      });
      return entry;
    },
    async updateNutrition(subjectId, entryId, patch) {
      const day = await findNutrition(subjectId, entryId);
      if (!day) throw new Error('Nutrition entry not found');
      const updated: NutritionEntry = {
        ...day.entry,
        ...patch,
        id: entryId,
        date: day.entry.date,
        updatedAt: nowIso(),
      };
      await putItem({
        pk: userPk(subjectId),
        sk: nutritionSk(updated.date, entryId),
        entityType: 'nutrition',
        gsi1pk: entryId,
        data: updated,
      });
      return updated;
    },
    async deleteNutrition(subjectId, entryId) {
      const found = await findNutrition(subjectId, entryId);
      if (!found) throw new Error('Nutrition entry not found');
      await ddb.send(
        new DeleteCommand({
          TableName: tableName,
          Key: { pk: userPk(subjectId), sk: nutritionSk(found.entry.date, entryId) },
        }),
      );
    },
    async addActivity(subjectId, date, input) {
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
      await putItem({
        pk: userPk(subjectId),
        sk: activitySk(date, entry.id),
        entityType: 'activity',
        gsi1pk: entry.id,
        data: entry,
      });
      await putItem({
        pk: userPk(subjectId),
        sk: daySk(date),
        entityType: 'day',
        data: { date },
      });
      return entry;
    },
    async updateActivity(subjectId, entryId, patch) {
      const found = await findActivity(subjectId, entryId);
      if (!found) throw new Error('Activity entry not found');
      const updated: ActivityEntry = {
        ...found.entry,
        ...patch,
        id: entryId,
        date: found.entry.date,
        updatedAt: nowIso(),
      };
      await putItem({
        pk: userPk(subjectId),
        sk: activitySk(updated.date, entryId),
        entityType: 'activity',
        gsi1pk: entryId,
        data: updated,
      });
      return updated;
    },
    async deleteActivity(subjectId, entryId) {
      const found = await findActivity(subjectId, entryId);
      if (!found) throw new Error('Activity entry not found');
      await ddb.send(
        new DeleteCommand({
          TableName: tableName,
          Key: { pk: userPk(subjectId), sk: activitySk(found.entry.date, entryId) },
        }),
      );
    },
    async recalculate(subjectId, date) {
      const parts = await loadDayParts(subjectId, date);
      const goals = await store.getGoals(subjectId);
      const assessment = assessDay({
        date,
        nutrition: parts.nutrition,
        activity: parts.activity,
        goals,
      });
      await putItem({
        pk: userPk(subjectId),
        sk: `DAY#${date}#ASSESSMENT`,
        entityType: 'assessment',
        data: assessment,
      });
      return assessment;
    },
    async createUpload(subjectId, req): Promise<PresignResult> {
      const uploadId = newId('upl');
      const extractionId = newId('ext');
      const objectKey = `uploads/${subjectId}/${uploadId}`;
      const now = nowIso();
      const expiresInSeconds = 900;

      await putItem({
        pk: userPk(subjectId),
        sk: uploadSk(uploadId),
        entityType: 'upload',
        data: {
          uploadId,
          extractionId,
          date: req.date,
          kind: req.kind,
          contentType: req.contentType,
          filename: req.filename,
          objectKey,
          status: 'awaiting_upload',
          createdAt: now,
        },
        ttl: Math.floor(Date.now() / 1000) + 60 * 60 * 24 * 7,
      });

      const extraction: ExtractionRecord = {
        id: extractionId,
        uploadId,
        date: req.date,
        kind: req.kind,
        status: 'awaiting_upload',
        createdAt: now,
        updatedAt: now,
      };
      await putItem({
        pk: userPk(subjectId),
        sk: extractionSk(extractionId),
        entityType: 'extraction',
        data: extraction,
        gsi1pk: uploadId,
      });

      const uploadUrl = await getSignedUrl(
        s3,
        new PutObjectCommand({
          Bucket: uploadBucket,
          Key: objectKey,
          ContentType: req.contentType,
        }),
        { expiresIn: expiresInSeconds },
      );

      return { uploadId, extractionId, uploadUrl, expiresInSeconds };
    },
    async getExtraction(subjectId, extractionId) {
      const item = await getItem(userPk(subjectId), extractionSk(extractionId));
      return (item?.data as ExtractionRecord) ?? null;
    },
    async processUploadedObject(subjectId, uploadId, objectKey) {
      const uploadItem = await getItem(userPk(subjectId), uploadSk(uploadId));
      if (!uploadItem) throw new Error('Upload not found');
      const upload = uploadItem.data as {
        extractionId: string;
        date: string;
        kind: UploadRequest['kind'];
        contentType: string;
      };

      let extraction = (await getItem(userPk(subjectId), extractionSk(upload.extractionId)))
        ?.data as ExtractionRecord;
      if (!extraction) throw new Error('Extraction not found');

      extraction = { ...extraction, status: 'processing', updatedAt: nowIso() };
      await putItem({
        pk: userPk(subjectId),
        sk: extractionSk(extraction.id),
        entityType: 'extraction',
        data: extraction,
        gsi1pk: uploadId,
      });

      try {
        const obj = await s3.send(
          new GetObjectCommand({ Bucket: uploadBucket, Key: objectKey }),
        );
        const bytes = Buffer.from(await obj.Body!.transformToByteArray());
        const raw = await extractFromImage({
          kind: upload.kind,
          imageBytes: bytes,
          contentType: upload.contentType,
        });
        const result = AiExtractionResultSchema.parse(raw);
        extraction = {
          ...extraction,
          status: 'pending_review',
          result,
          model: process.env.AI_MODEL ?? process.env.BEDROCK_MODEL_ID ?? 'unknown',
          updatedAt: nowIso(),
        };
      } catch (err) {
        extraction = {
          ...extraction,
          status: 'failed',
          error: err instanceof Error ? err.message : 'Extraction failed',
          updatedAt: nowIso(),
        };
      }

      await putItem({
        pk: userPk(subjectId),
        sk: extractionSk(extraction.id),
        entityType: 'extraction',
        data: extraction,
        gsi1pk: uploadId,
      });
      return extraction;
    },
    async confirmExtraction(subjectId, extractionId, body: ConfirmExtraction) {
      const idemKey = `IDEM#${body.idempotencyKey}`;
      const existing = await getItem(userPk(subjectId), idemKey);
      if (existing?.date) {
        return store.getDay(subjectId, String(existing.date));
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

      const confirmed: ExtractionRecord = {
        ...extraction,
        status: 'confirmed',
        updatedAt: nowIso(),
      };
      await putItem({
        pk: userPk(subjectId),
        sk: extractionSk(extractionId),
        entityType: 'extraction',
        data: confirmed,
      });
      await putItem({
        pk: userPk(subjectId),
        sk: idemKey,
        entityType: 'idempotency',
        date: extraction.date,
        ttl: Math.floor(Date.now() / 1000) + 60 * 60 * 24 * 30,
      });

      await store.recalculate(subjectId, extraction.date);
      return store.getDay(subjectId, extraction.date);
    },
  };

  async function findNutrition(subjectId: string, entryId: string) {
    // Scan via recent days query is expensive; use GSI1 if present, else prefix query fallback
    const items = await queryPk(userPk(subjectId), 'DAY#');
    for (const item of items) {
      if (item.entityType === 'nutrition') {
        const entry = item.data as NutritionEntry;
        if (entry.id === entryId) return { entry };
      }
    }
    return null;
  }

  async function findActivity(subjectId: string, entryId: string) {
    const items = await queryPk(userPk(subjectId), 'DAY#');
    for (const item of items) {
      if (item.entityType === 'activity') {
        const entry = item.data as ActivityEntry;
        if (entry.id === entryId) return { entry };
      }
    }
    return null;
  }

  return store;
}
