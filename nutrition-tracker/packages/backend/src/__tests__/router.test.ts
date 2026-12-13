import type { APIGatewayProxyEventV2 } from 'aws-lambda';
import { createMemoryStore } from '../lib/store.js';
import { routeRequest } from '../lib/router.js';

function event(
  method: string,
  path: string,
  body?: unknown,
  query?: Record<string, string>,
): APIGatewayProxyEventV2 {
  return {
    version: '2.0',
    routeKey: `${method} ${path}`,
    rawPath: path,
    rawQueryString: '',
    headers: { 'content-type': 'application/json' },
    queryStringParameters: query,
    requestContext: {
      accountId: 'local',
      apiId: 'local',
      domainName: 'localhost',
      domainPrefix: 'localhost',
      http: {
        method,
        path,
        protocol: 'HTTP/1.1',
        sourceIp: '127.0.0.1',
        userAgent: 'test',
      },
      requestId: '1',
      routeKey: `${method} ${path}`,
      stage: '$default',
      time: new Date().toISOString(),
      timeEpoch: Date.now(),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
    isBase64Encoded: false,
  };
}

describe('router + memory store', () => {
  it('creates nutrition, activity, and recalculates assessment', async () => {
    const store = createMemoryStore();
    const date = '2026-11-10';

    await routeRequest(
      event('PUT', '/goals', {
        effectiveFrom: '2026-11-01',
        calorieTarget: 2000,
        calorieTolerancePct: 10,
        proteinG: 120,
        activityCaloriesTarget: 300,
        activityTolerancePct: 20,
      }),
      store,
    );

    await routeRequest(
      event('POST', `/days/${date}/nutrition`, {
        name: 'Oatmeal',
        meal: 'breakfast',
        calories: 350,
        proteinG: 12,
        carbsG: 55,
        fatG: 8,
        fiberG: 6,
      }),
      store,
    );

    await routeRequest(
      event('POST', `/days/${date}/nutrition`, {
        name: 'Chicken bowl',
        meal: 'lunch',
        calories: 650,
        proteinG: 45,
        carbsG: 60,
        fatG: 20,
        fiberG: 8,
      }),
      store,
    );

    await routeRequest(
      event('POST', `/days/${date}/nutrition`, {
        name: 'Salmon dinner',
        meal: 'dinner',
        calories: 700,
        proteinG: 50,
        carbsG: 40,
        fatG: 30,
        fiberG: 5,
      }),
      store,
    );

    await routeRequest(
      event('POST', `/days/${date}/activity`, {
        type: 'walk',
        durationMin: 45,
        intensity: 'moderate',
        caloriesBurned: 280,
      }),
      store,
    );

    const assessRes = await routeRequest(event('POST', `/days/${date}/recalculate`), store);
    expect(typeof assessRes).not.toBe('string');
    if (typeof assessRes === 'string') return;
    expect(assessRes.statusCode).toBe(200);
    const assessment = JSON.parse(assessRes.body ?? '{}');
    expect(assessment.trafficLight).toBeDefined();
    expect(['good', 'regular', 'bad']).toContain(assessment.trafficLight);

    const dayRes = await routeRequest(event('GET', `/days/${date}`), store);
    if (typeof dayRes === 'string') return;
    const day = JSON.parse(dayRes.body ?? '{}');
    expect(day.nutrition).toHaveLength(3);
    expect(day.activity).toHaveLength(1);
    expect(day.totals.caloriesIn).toBe(1700);
  });

  it('runs AI mock upload -> simulate -> confirm flow', async () => {
    const store = createMemoryStore();
    const date = '2026-11-10';

    const uploadRes = await routeRequest(
      event('POST', '/uploads', {
        date,
        contentType: 'image/jpeg',
        filename: 'lunch.jpg',
        kind: 'food',
      }),
      store,
    );
    if (typeof uploadRes === 'string') return;
    expect(uploadRes.statusCode).toBe(201);
    const upload = JSON.parse(uploadRes.body ?? '{}');

    const simRes = await routeRequest(
      event('POST', `/extractions/${upload.extractionId}/simulate`),
      store,
    );
    if (typeof simRes === 'string') return;
    expect(simRes.statusCode).toBe(200);
    const extraction = JSON.parse(simRes.body ?? '{}');
    expect(extraction.status).toBe('pending_review');
    expect(extraction.result.items.length).toBeGreaterThan(0);

    const confirmRes = await routeRequest(
      event('POST', `/extractions/${upload.extractionId}/confirm`, {
        idempotencyKey: 'test-key-12345678',
      }),
      store,
    );
    if (typeof confirmRes === 'string') return;
    expect(confirmRes.statusCode).toBe(200);
    const day = JSON.parse(confirmRes.body ?? '{}');
    expect(day.nutrition.length).toBeGreaterThan(0);
    expect(day.nutrition[0].source).toBe('ai_import');

    // Idempotent confirm
    const confirm2 = await routeRequest(
      event('POST', `/extractions/${upload.extractionId}/confirm`, {
        idempotencyKey: 'test-key-12345678',
      }),
      store,
    );
    if (typeof confirm2 === 'string') return;
    const day2 = JSON.parse(confirm2.body ?? '{}');
    expect(day2.nutrition.length).toBe(day.nutrition.length);
  });
});
