import type { APIGatewayProxyEventV2, APIGatewayProxyResultV2 } from 'aws-lambda';
import {
  ActivityInputSchema,
  ConfirmExtractionSchema,
  GoalsSchema,
  NutritionInputSchema,
  ProfileSchema,
  UploadRequestSchema,
  DateStringSchema,
} from '@nutrition/shared';
import { resolveSubject } from './auth.js';
import {
  badRequest,
  created,
  noContent,
  notFound,
  ok,
  parseJson,
  serverError,
} from './http.js';
import type { NutritionStore } from './store.js';

function query(event: APIGatewayProxyEventV2): Record<string, string | undefined> {
  return (event.queryStringParameters ?? {}) as Record<string, string | undefined>;
}

export async function routeRequest(
  event: APIGatewayProxyEventV2,
  store: NutritionStore,
): Promise<APIGatewayProxyResultV2> {
  const method = event.requestContext.http.method.toUpperCase();
  const path = event.rawPath.replace(/\/$/, '') || '/';

  if (method === 'OPTIONS') {
    return ok({});
  }

  try {
    const subjectId = resolveSubject(event);

    if (method === 'GET' && path === '/health') {
      return ok({ status: 'ok' });
    }

    if (method === 'GET' && path === '/me') {
      return ok(await store.getProfile(subjectId));
    }
    if (method === 'PUT' && path === '/me') {
      const body = ProfileSchema.partial().parse(parseJson(event.body));
      const current = await store.getProfile(subjectId);
      return ok(await store.putProfile(subjectId, { ...current, ...body, subjectId }));
    }

    if (method === 'GET' && path === '/goals') {
      return ok(await store.getGoals(subjectId));
    }
    if (method === 'PUT' && path === '/goals') {
      const body = GoalsSchema.parse(parseJson(event.body));
      return ok(await store.putGoals(subjectId, body));
    }

    if (method === 'GET' && path === '/days') {
      const from = DateStringSchema.parse(query(event).from);
      const to = DateStringSchema.parse(query(event).to);
      return ok(await store.listDays(subjectId, from, to));
    }

    const dayMatch = path.match(/^\/days\/(\d{4}-\d{2}-\d{2})$/);
    if (method === 'GET' && dayMatch) {
      return ok(await store.getDay(subjectId, dayMatch[1]));
    }

    const nutritionPost = path.match(/^\/days\/(\d{4}-\d{2}-\d{2})\/nutrition$/);
    if (method === 'POST' && nutritionPost) {
      const input = NutritionInputSchema.parse(parseJson(event.body));
      return created(await store.addNutrition(subjectId, nutritionPost[1], input));
    }

    const activityPost = path.match(/^\/days\/(\d{4}-\d{2}-\d{2})\/activity$/);
    if (method === 'POST' && activityPost) {
      const input = ActivityInputSchema.parse(parseJson(event.body));
      return created(await store.addActivity(subjectId, activityPost[1], input));
    }

    const recalculate = path.match(/^\/days\/(\d{4}-\d{2}-\d{2})\/recalculate$/);
    if (method === 'POST' && recalculate) {
      return ok(await store.recalculate(subjectId, recalculate[1]));
    }

    const nutritionItem = path.match(/^\/nutrition\/([^/]+)$/);
    if (method === 'PATCH' && nutritionItem) {
      const patch = NutritionInputSchema.partial().parse(parseJson(event.body));
      return ok(await store.updateNutrition(subjectId, nutritionItem[1], patch));
    }
    if (method === 'DELETE' && nutritionItem) {
      await store.deleteNutrition(subjectId, nutritionItem[1]);
      return noContent();
    }

    const activityItem = path.match(/^\/activity\/([^/]+)$/);
    if (method === 'PATCH' && activityItem) {
      const patch = ActivityInputSchema.partial().parse(parseJson(event.body));
      return ok(await store.updateActivity(subjectId, activityItem[1], patch));
    }
    if (method === 'DELETE' && activityItem) {
      await store.deleteActivity(subjectId, activityItem[1]);
      return noContent();
    }

    if (method === 'POST' && path === '/uploads') {
      const req = UploadRequestSchema.parse(parseJson(event.body));
      return created(await store.createUpload(subjectId, req));
    }

    const extractionGet = path.match(/^\/extractions\/([^/]+)$/);
    if (method === 'GET' && extractionGet) {
      const ext = await store.getExtraction(subjectId, extractionGet[1]);
      if (!ext) return notFound('Extraction not found');
      return ok(ext);
    }

    const extractionConfirm = path.match(/^\/extractions\/([^/]+)\/confirm$/);
    if (method === 'POST' && extractionConfirm) {
      const body = ConfirmExtractionSchema.parse(parseJson(event.body));
      return ok(await store.confirmExtraction(subjectId, extractionConfirm[1], body));
    }

    // Local-only helpers
    const localUpload = path.match(/^\/local-upload\/([^/]+)$/);
    if (method === 'PUT' && localUpload && store.simulateUploadComplete) {
      // Find extraction by upload id via process path
      // The memory store's createUpload stores uploadId; simulate via extraction lookup is awkward.
      // Instead processUploadedObject by uploadId directly.
      const result = await store.processUploadedObject(subjectId, localUpload[1], '');
      return ok(result);
    }

    const simulate = path.match(/^\/extractions\/([^/]+)\/simulate$/);
    if (method === 'POST' && simulate && store.simulateUploadComplete) {
      return ok(await store.simulateUploadComplete(subjectId, simulate[1]));
    }

    return notFound(`No route for ${method} ${path}`);
  } catch (err) {
    if (err && typeof err === 'object' && 'name' in err && err.name === 'ZodError') {
      return badRequest('Validation failed', err);
    }
    const message = err instanceof Error ? err.message : 'Unknown error';
    if (message.includes('not found') || message.includes('Not found')) {
      return notFound(message);
    }
    if (message.includes('not ready') || message.includes('Idempotency')) {
      return badRequest(message);
    }
    console.error(err);
    return serverError(message);
  }
}
