import { createMemoryStore, type NutritionStore } from './store.js';
import { createDynamoStore } from './dynamoStore.js';

let cached: NutritionStore | undefined;

export function getStore(): NutritionStore {
  if (cached) return cached;
  const mode = process.env.STORE_MODE ?? 'memory';
  cached = mode === 'dynamo' ? createDynamoStore() : createMemoryStore();
  return cached;
}

export function resetStoreCache(): void {
  cached = undefined;
}
