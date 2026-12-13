import type { APIGatewayProxyEventV2 } from 'aws-lambda';
import { DEFAULT_SUBJECT_ID } from '@nutrition/shared';

/**
 * Resolve the authenticated subject. In local/dev without Cognito,
 * falls back to DEFAULT_SUBJECT_ID or X-Subject-Id header.
 */
export function resolveSubject(event: APIGatewayProxyEventV2): string {
  const authorizer = (
    event.requestContext as APIGatewayProxyEventV2['requestContext'] & {
      authorizer?: { jwt?: { claims?: Record<string, string> } };
    }
  ).authorizer;
  const claims = authorizer?.jwt?.claims;
  if (claims?.sub) return claims.sub;

  const header =
    event.headers?.['x-subject-id'] ?? event.headers?.['X-Subject-Id'];
  if (header) return header;

  return process.env.DEFAULT_SUBJECT_ID ?? DEFAULT_SUBJECT_ID;
}
