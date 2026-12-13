import type { S3Handler } from 'aws-lambda';
import { getStore } from '../lib/storeFactory.js';

/**
 * S3 ObjectCreated trigger.
 * Object key format: uploads/{subjectId}/{uploadId}
 */
export const handler: S3Handler = async (event) => {
  const store = getStore();
  for (const record of event.Records) {
    const key = decodeURIComponent(record.s3.object.key.replace(/\+/g, ' '));
    const parts = key.split('/');
    if (parts.length < 3 || parts[0] !== 'uploads') {
      console.warn('Unexpected object key', key);
      continue;
    }
    const subjectId = parts[1];
    const uploadId = parts[2];
    await store.processUploadedObject(subjectId, uploadId, key);
  }
};
