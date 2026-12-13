import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import type { APIGatewayProxyEventV2 } from 'aws-lambda';
import { createMemoryStore } from './lib/store.js';
import { routeRequest } from './lib/router.js';
import { ensureSeeded } from './lib/seed.js';

const PORT = Number(process.env.PORT ?? 3001);
const store = createMemoryStore();
await ensureSeeded(store);

async function readBody(req: IncomingMessage): Promise<string | undefined> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk) : chunk);
  }
  if (chunks.length === 0) return undefined;
  return Buffer.concat(chunks).toString('utf8');
}

function toEvent(
  req: IncomingMessage,
  body: string | undefined,
  url: URL,
): APIGatewayProxyEventV2 {
  const headers: Record<string, string> = {};
  for (const [k, v] of Object.entries(req.headers)) {
    if (typeof v === 'string') headers[k.toLowerCase()] = v;
    else if (Array.isArray(v)) headers[k.toLowerCase()] = v.join(',');
  }

  const query: Record<string, string> = {};
  url.searchParams.forEach((value, key) => {
    query[key] = value;
  });

  return {
    version: '2.0',
    routeKey: `${req.method} ${url.pathname}`,
    rawPath: url.pathname,
    rawQueryString: url.search.replace(/^\?/, ''),
    headers,
    queryStringParameters: query,
    requestContext: {
      accountId: 'local',
      apiId: 'local',
      domainName: 'localhost',
      domainPrefix: 'localhost',
      http: {
        method: req.method ?? 'GET',
        path: url.pathname,
        protocol: 'HTTP/1.1',
        sourceIp: '127.0.0.1',
        userAgent: headers['user-agent'] ?? 'local',
      },
      requestId: `local-${Date.now()}`,
      routeKey: `${req.method} ${url.pathname}`,
      stage: '$default',
      time: new Date().toISOString(),
      timeEpoch: Date.now(),
    },
    body,
    isBase64Encoded: false,
  };
}

const server = createServer(async (req: IncomingMessage, res: ServerResponse) => {
  try {
    const host = req.headers.host ?? 'localhost';
    const url = new URL(req.url ?? '/', `http://${host}`);
    const body = await readBody(req);
    const event = toEvent(req, body, url);
    const result = await routeRequest(event, store);
    const status = typeof result === 'string' ? 200 : (result.statusCode ?? 200);
    const headers =
      typeof result === 'string' ? { 'content-type': 'application/json' } : (result.headers ?? {});
    const responseBody = typeof result === 'string' ? result : (result.body ?? '');

    for (const [k, v] of Object.entries(headers)) {
      if (typeof v === 'string') res.setHeader(k, v);
    }
    res.statusCode = status;
    res.end(responseBody);
  } catch (err) {
    console.error(err);
    res.statusCode = 500;
    res.setHeader('content-type', 'application/json');
    res.end(JSON.stringify({ error: err instanceof Error ? err.message : 'error' }));
  }
});

server.listen(PORT, () => {
  console.log(`Nutrition API (memory store) listening on http://localhost:${PORT}`);
});
