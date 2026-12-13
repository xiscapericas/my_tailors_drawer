import type { APIGatewayProxyResultV2 } from 'aws-lambda';

const DEFAULT_HEADERS = {
  'content-type': 'application/json',
  'access-control-allow-origin': process.env.CORS_ORIGIN ?? '*',
  'access-control-allow-headers': 'content-type,authorization,x-idempotency-key',
  'access-control-allow-methods': 'GET,POST,PUT,PATCH,DELETE,OPTIONS',
};

export function json(
  statusCode: number,
  body: unknown,
  headers: Record<string, string> = {},
): APIGatewayProxyResultV2 {
  return {
    statusCode,
    headers: { ...DEFAULT_HEADERS, ...headers },
    body: JSON.stringify(body),
  };
}

export function ok(body: unknown): APIGatewayProxyResultV2 {
  return json(200, body);
}

export function created(body: unknown): APIGatewayProxyResultV2 {
  return json(201, body);
}

export function noContent(): APIGatewayProxyResultV2 {
  return { statusCode: 204, headers: DEFAULT_HEADERS, body: '' };
}

export function badRequest(message: string, details?: unknown): APIGatewayProxyResultV2 {
  return json(400, { error: message, details });
}

export function notFound(message = 'Not found'): APIGatewayProxyResultV2 {
  return json(404, { error: message });
}

export function conflict(message: string): APIGatewayProxyResultV2 {
  return json(409, { error: message });
}

export function serverError(message = 'Internal server error'): APIGatewayProxyResultV2 {
  return json(500, { error: message });
}

export function parseJson<T>(raw: string | undefined): T {
  if (!raw) throw new Error('Missing request body');
  return JSON.parse(raw) as T;
}
