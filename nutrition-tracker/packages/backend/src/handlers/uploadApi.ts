import type { APIGatewayProxyHandlerV2 } from 'aws-lambda';
import { routeRequest } from '../lib/router.js';
import { getStore } from '../lib/storeFactory.js';

/** Same router; IAM role for this Lambda is limited to upload + DynamoDB write. */
export const handler: APIGatewayProxyHandlerV2 = async (event) => {
  const store = getStore();
  return routeRequest(event, store);
};
